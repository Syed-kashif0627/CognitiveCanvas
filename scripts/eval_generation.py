"""
Evaluation for generated EEG-to-image results.

Computes:
- FID (Frechet Inception Distance) against ground-truth test images
- CLIP image-image cosine similarity between generated and original images

Usage examples:
  python scripts/eval_generation.py
  python scripts/eval_generation.py --generated_dirs outputs/generated_images_improved/retrieval outputs/generated_images_improved/hybrid
  python scripts/eval_generation.py --generated_dirs outputs/generated_images_improved --suffix from_eeg

Notes:
- FID is computed on paired sets: generated images vs the matching original test images
  for the same sample indices.
- CLIP score is image-image similarity, not image-text alignment, because this project
  reconstructs a target image from EEG rather than generating from captions.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy import linalg
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


INDEX_PATTERN = re.compile(r"sample_(\d+)")


def _load_test_images(test_pt_path: Path) -> torch.Tensor:
    data = torch.load(test_pt_path, weights_only=False)
    images = data["images"]
    if not torch.is_tensor(images):
        images = torch.tensor(images)
    return images


def _tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    image = image_tensor.detach().cpu()
    if image.ndim == 3 and image.shape[0] in (1, 3):
        image = image.permute(1, 2, 0)
    image_np = image.numpy()
    if image_np.max() <= 1.0:
        image_np = np.clip(image_np * 255.0, 0, 255)
    image_np = image_np.astype(np.uint8)
    return Image.fromarray(image_np)


def _infer_suffix(folder: Path) -> str:
    folder_name = folder.name.lower()
    if "retrieval" in folder_name:
        return "retrieved"
    if "hybrid" in folder_name:
        return "hybrid"
    return "from_eeg"


def _collect_generated_images(folder: Path, suffix: str) -> List[Tuple[int, Path]]:
    pattern = f"sample_*_{suffix}.png"
    matches: List[Tuple[int, Path]] = []
    for path in sorted(folder.glob(pattern)):
        match = INDEX_PATTERN.search(path.name)
        if match is None:
            continue
        matches.append((int(match.group(1)), path))
    return matches


def _extract_pairs_from_composite(
    image_path: Path,
    generated_col_index: int = 1,
    min_area: int = 50_000,
    expected_num_cols: int = 2,
) -> List[Tuple[Image.Image, Image.Image]]:
    """Extract original/generated image pairs from a saved comparison grid.

    This is used as a fallback when individual sample PNGs are not saved.
    The function relies on connected components to isolate the large subplot images.
    """
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)

    # Treat non-white pixels as content.
    mask = (arr < 245).any(axis=2)
    labels, num_labels = ndimage.label(mask)
    objects = ndimage.find_objects(labels)

    boxes: List[Tuple[int, int, int, int, int]] = []
    for label_id, slc in enumerate(objects, start=1):
        if slc is None:
            continue
        y0, y1 = slc[0].start, slc[0].stop
        x0, x1 = slc[1].start, slc[1].stop
        area = int((labels[slc] == label_id).sum())
        if area >= min_area:
            boxes.append((area, x0, y0, x1, y1))

    if len(boxes) < expected_num_cols:
        return []

    # The large image panels are already isolated as the biggest connected components.
    # Sort top-to-bottom, then left-to-right to reconstruct rows.
    boxes.sort(key=lambda item: (item[2], item[1]))

    usable = (len(boxes) // expected_num_cols) * expected_num_cols
    boxes = boxes[:usable]
    if usable == 0:
        return []

    pairs: List[Tuple[Image.Image, Image.Image]] = []
    for i in range(0, usable, expected_num_cols):
        row_boxes = sorted(boxes[i : i + expected_num_cols], key=lambda item: item[1])
        if len(row_boxes) <= generated_col_index:
            continue

        ref_box = row_boxes[0]
        gen_box = row_boxes[generated_col_index]

        ref_img = img.crop((ref_box[1], ref_box[2], ref_box[3], ref_box[4]))
        gen_img = img.crop((gen_box[1], gen_box[2], gen_box[3], gen_box[4]))
        pairs.append((ref_img, gen_img))

    return pairs


def _build_inception_feature_extractor(device: str) -> Tuple[nn.Module, transforms.Compose]:
    weights = Inception_V3_Weights.IMAGENET1K_V1
    # torchvision's pretrained Inception-V3 expects aux_logits=True at construction time.
    model = inception_v3(weights=weights, aux_logits=True)
    model.fc = nn.Identity()
    model.eval().to(device)

    # torchvision already exposes the canonical preprocessing pipeline for this weight set.
    preprocess = weights.transforms()
    return model, preprocess


@torch.no_grad()
def _compute_inception_features(
    images: List[Image.Image],
    model: nn.Module,
    preprocess: transforms.Compose,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    features: List[np.ndarray] = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        batch_tensor = torch.stack([preprocess(img) for img in batch], dim=0).to(device)
        preds = model(batch_tensor)
        preds = preds.reshape(preds.shape[0], -1)
        features.append(preds.detach().cpu().numpy())
    return np.concatenate(features, axis=0)


def _compute_fid_from_features(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    if real_features.shape[0] < 2 or fake_features.shape[0] < 2:
        return float("nan")

    mu1 = np.mean(real_features, axis=0)
    mu2 = np.mean(fake_features, axis=0)
    sigma1 = np.cov(real_features, rowvar=False)
    sigma2 = np.cov(fake_features, rowvar=False)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(np.real(fid))


@torch.no_grad()
def _load_clip_model(device: str):
    try:
        import clip as clip_model  # type: ignore

        model, preprocess = clip_model.load("ViT-B/32", device=device)
        model.eval()
        return model, preprocess, "clip"
    except Exception:
        try:
            import open_clip  # type: ignore

            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32",
                pretrained="laion2b_s34b_b79k",
                device=device,
            )
            model.eval()
            return model, preprocess, "open_clip"
        except Exception as exc:
            raise RuntimeError(
                "Could not load CLIP or OpenCLIP. Install the CLIP dependency first."
            ) from exc


@torch.no_grad()
def _compute_clip_similarity(
    pairs: List[Tuple[Image.Image, Image.Image]],
    clip_model,
    clip_preprocess,
    device: str,
) -> float:
    similarities: List[float] = []
    for ref_img, gen_img in pairs:
        ref_tensor = clip_preprocess(ref_img).unsqueeze(0).to(device)
        gen_tensor = clip_preprocess(gen_img).unsqueeze(0).to(device)

        ref_feat = clip_model.encode_image(ref_tensor)
        gen_feat = clip_model.encode_image(gen_tensor)
        ref_feat = F.normalize(ref_feat, p=2, dim=-1)
        gen_feat = F.normalize(gen_feat, p=2, dim=-1)

        sim = (ref_feat * gen_feat).sum(dim=-1).item()
        similarities.append(float(sim))

    return float(np.mean(similarities)) if similarities else float("nan")


def _evaluate_folder(
    folder: Path,
    test_images: torch.Tensor,
    inception_model: nn.Module,
    inception_preprocess: transforms.Compose,
    clip_model,
    clip_preprocess,
    device: str,
    suffix: str | None,
    batch_size: int,
) -> Dict[str, object]:
    chosen_suffix = suffix or _infer_suffix(folder)
    generated = _collect_generated_images(folder, chosen_suffix)

    if len(generated) == 0:
        composite_candidates = [
            (folder / "retrieval_grid.png", 1),
            (folder / "presentation_pack.png", 1),
            (folder / "hybrid_grid.png", 1),
            (folder / "comparison_improved.png", 1),
        ]
        for composite_path, generated_col_index in composite_candidates:
            if composite_path.exists():
                pairs = _extract_pairs_from_composite(
                    composite_path,
                    generated_col_index=generated_col_index,
                    expected_num_cols=2,
                )
                if len(pairs) > 0:
                    real_images = [ref for ref, _ in pairs]
                    fake_images = [gen for _, gen in pairs]

                    real_features = _compute_inception_features(
                        real_images,
                        inception_model,
                        inception_preprocess,
                        device,
                        batch_size=batch_size,
                    )
                    fake_features = _compute_inception_features(
                        fake_images,
                        inception_model,
                        inception_preprocess,
                        device,
                        batch_size=batch_size,
                    )
                    fid = _compute_fid_from_features(real_features, fake_features)
                    clip_similarity = _compute_clip_similarity(
                        pairs, clip_model, clip_preprocess, device
                    )

                    return {
                        "folder": str(folder),
                        "suffix": chosen_suffix,
                        "num_pairs": int(len(pairs)),
                        "matched_indices": None,
                        "fid": float(fid),
                        "clip_similarity": float(clip_similarity),
                        "note": f"Evaluated from composite image: {composite_path.name}",
                    }

    if len(generated) == 0:
        return {
            "folder": str(folder),
            "suffix": chosen_suffix,
            "num_pairs": 0,
            "fid": None,
            "clip_similarity": None,
            "note": "No matching generated images found.",
        }

    pairs: List[Tuple[Image.Image, Image.Image]] = []
    matched_indices: List[int] = []
    for idx, gen_path in generated:
        if idx < 0 or idx >= len(test_images):
            continue
        ref_img = _tensor_to_pil(test_images[idx])
        gen_img = Image.open(gen_path).convert("RGB")
        pairs.append((ref_img, gen_img))
        matched_indices.append(idx)

    if len(pairs) == 0:
        return {
            "folder": str(folder),
            "suffix": chosen_suffix,
            "num_pairs": 0,
            "fid": None,
            "clip_similarity": None,
            "note": "Generated files existed, but none matched valid test indices.",
        }

    real_images = [ref for ref, _ in pairs]
    fake_images = [gen for _, gen in pairs]

    real_features = _compute_inception_features(
        real_images, inception_model, inception_preprocess, device, batch_size=batch_size
    )
    fake_features = _compute_inception_features(
        fake_images, inception_model, inception_preprocess, device, batch_size=batch_size
    )
    fid = _compute_fid_from_features(real_features, fake_features)
    clip_similarity = _compute_clip_similarity(pairs, clip_model, clip_preprocess, device)

    return {
        "folder": str(folder),
        "suffix": chosen_suffix,
        "num_pairs": int(len(pairs)),
        "matched_indices": matched_indices,
        "fid": float(fid),
        "clip_similarity": float(clip_similarity),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated EEG-to-image results")
    parser.add_argument(
        "--test_pt",
        type=str,
        default="data/processed/test.pt",
        help="Path to processed test.pt file containing reference images",
    )
    parser.add_argument(
        "--generated_dirs",
        nargs="+",
        default=[
            "outputs/generated_images_improved/retrieval",
            "outputs/generated_images_improved/hybrid",
            "outputs/generated_images_improved",
        ],
        help="One or more directories with generated PNG files",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default=None,
        help="Optional filename suffix override: from_eeg, retrieved, hybrid, from_clip",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="outputs/evaluation/generation_metrics.json",
        help="Where to save the evaluation summary",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for feature extraction",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Evaluation device",
    )
    args = parser.parse_args()

    test_pt_path = Path(args.test_pt)
    if not test_pt_path.exists():
        raise FileNotFoundError(f"Missing reference dataset: {test_pt_path}")

    generated_dirs = [Path(p) for p in args.generated_dirs]
    for folder in generated_dirs:
        if not folder.exists():
            raise FileNotFoundError(f"Missing generated directory: {folder}")

    print("=" * 72)
    print("📊 Generation Evaluation: FID + CLIP Similarity")
    print("=" * 72)
    print(f"Device: {args.device}")
    print(f"Reference: {test_pt_path}")

    print("\n📦 Loading reference test images...")
    test_images = _load_test_images(test_pt_path)
    print(f"   Reference images: {len(test_images)}")

    print("\n📥 Loading Inception feature extractor...")
    inception_model, inception_preprocess = _build_inception_feature_extractor(args.device)
    print("   ✅ Inception ready")

    print("\n📥 Loading CLIP model...")
    clip_model, clip_preprocess, clip_backend = _load_clip_model(args.device)
    print(f"   ✅ CLIP ready ({clip_backend})")

    results: Dict[str, object] = {
        "reference": str(test_pt_path),
        "device": args.device,
        "metrics": {},
    }

    for folder in generated_dirs:
        print(f"\n🔎 Evaluating: {folder}")
        metrics = _evaluate_folder(
            folder=folder,
            test_images=test_images,
            inception_model=inception_model,
            inception_preprocess=inception_preprocess,
            clip_model=clip_model,
            clip_preprocess=clip_preprocess,
            device=args.device,
            suffix=args.suffix,
            batch_size=args.batch_size,
        )
        results["metrics"][str(folder)] = metrics

        if metrics.get("num_pairs", 0) > 0:
            print(f"   Pairs: {metrics['num_pairs']}")
            print(f"   FID: {metrics['fid']:.4f}")
            print(f"   CLIP similarity: {metrics['clip_similarity']:.4f}")
            print(f"   Suffix used: {metrics['suffix']}")
        else:
            print(f"   Skipped: {metrics.get('note', 'no usable pairs found')}")

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="ascii") as f:
        json.dump(results, f, indent=2)

    print(f"\n💾 Saved evaluation summary to: {output_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
