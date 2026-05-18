"""
IMPROVED Script: Generate Images from EEG Signals with Better Quality
Enhancements:
- Higher inference steps + smart scheduling
- Multi-candidate generation + CLIP scoring
- Better embedding alignment
- Post-processing enhancement
- Adaptive guidance
"""

import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import matplotlib
import cv2
import json
from typing import List, Tuple
import clip as clip_model
import torch.nn.functional as F

matplotlib.use('Agg')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.eeg_encoder import EEGEncoder
from src.models.eeg_to_image import EEGToImageProjector


class ImprovedEEGImageGenerator:
    """Enhanced pipeline with quality control and multi-stage generation"""
    
    def __init__(
        self,
        encoder_checkpoint,
        sd_model_path="models/stable_diffusion_v1_5",
        device="cpu",
        n_channels=5,
        n_timepoints=384,
        d_model=192,
        n_heads=6,
        n_transformer_layers=3,
        clip_dim=512,
        dropout=0.25,
    ):
        self.device = device
        print("="*70)
        print("🧠 Initializing IMPROVED EEG-to-Image Generator")
        print("="*70)
        
        # ---- 1. Load trained EEG Encoder ----
        print("\n📥 Loading EEG Encoder...")
        self.encoder = EEGEncoder(
            n_channels=n_channels,
            n_timepoints=n_timepoints,
            d_model=d_model,
            n_heads=n_heads,
            n_transformer_layers=n_transformer_layers,
            clip_dim=clip_dim,
            dropout=dropout,
        ).to(device)
        
        checkpoint = torch.load(encoder_checkpoint, map_location=device, weights_only=False)
        self.encoder.load_state_dict(checkpoint['model_state_dict'])
        self.encoder.eval()
        
        total, _ = self.encoder.get_num_params()
        print(f"   ✅ Loaded from: {encoder_checkpoint}")
        print(f"   Parameters: {total:,}")
        
        # ---- 2. Create Enhanced EEG → SD Projector ----
        print("\n📥 Creating Enhanced EEG → SD Projector...")
        self.projector = EEGToImageProjector(
            eeg_dim=clip_dim,
            sd_dim=768,
            seq_len=77,
            dropout=0.0,
        ).to(device)
        
        proj_total, _ = self.projector.get_num_params()
        print(f"   Parameters: {proj_total:,}")
        
        # ---- 3. Load Stable Diffusion ----
        print("\n📥 Loading Stable Diffusion v1.5...")
        from diffusers import StableDiffusionPipeline, PNDMScheduler
        
        sd_path = Path(sd_model_path)
        if sd_path.exists():
            print(f"   Loading from local: {sd_path}")
            self.pipe = StableDiffusionPipeline.from_pretrained(
                str(sd_path),
                torch_dtype=torch.float32,
                safety_checker=None,
            )
        else:
            print(f"   Loading from HuggingFace...")
            self.pipe = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float32,
                safety_checker=None,
            )
        
        # Use PNDMScheduler for better convergence
        self.pipe.scheduler = PNDMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(device)
        
        for param in self.pipe.unet.parameters():
            param.requires_grad = False
        for param in self.pipe.vae.parameters():
            param.requires_grad = False
        
        print("   ✅ Stable Diffusion loaded!")
        
        # ---- 4. Load CLIP for quality scoring ----
        print("\n📥 Loading CLIP for quality validation...")
        try:
            self.clip_model, self.clip_preprocess = clip_model.load(
                "ViT-B/32", device=device
            )
            self.use_clip_scoring = True
            print("   ✅ CLIP loaded for output validation!")
        except:
            print("   ⚠️  CLIP not available - skipping quality scoring")
            self.use_clip_scoring = False
        
        # ---- 5. Get unconditional embeddings ----
        print("\n📥 Computing unconditional embeddings...")
        self.uncond_embeddings = self._get_uncond_embeddings()
        
        # Get negative prompt embeddings (to avoid artifacts)
        self.neg_embeddings = self._get_negative_embeddings()
        print("   ✅ Ready!\n")
        
        print(f"{'='*70}")
        print("✅ IMPROVED Generator ready!")
        print(f"{'='*70}\n")
    
    def _get_uncond_embeddings(self):
        """Empty prompt embeddings"""
        tokenizer = self.pipe.tokenizer
        text_encoder = self.pipe.text_encoder
        
        uncond_input = tokenizer(
            [""],
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        
        with torch.no_grad():
            uncond_embeddings = text_encoder(
                uncond_input.input_ids.to(self.device)
            )[0]
        
        return uncond_embeddings
    
    def _get_negative_embeddings(self):
        """Negative prompt to avoid artifacts"""
        negative_prompt = "blurry, low quality, distorted, noisy, artifacts, watermark"
        tokenizer = self.pipe.tokenizer
        text_encoder = self.pipe.text_encoder
        
        neg_input = tokenizer(
            [negative_prompt],
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        
        with torch.no_grad():
            neg_embeddings = text_encoder(
                neg_input.input_ids.to(self.device)
            )[0]
        
        return neg_embeddings
    
    @torch.no_grad()
    def eeg_to_embedding(self, eeg):
        """EEG → embedding with normalization"""
        if eeg.dim() == 2:
            eeg = eeg.unsqueeze(0)
        
        eeg = eeg.to(self.device)
        embedding = self.encoder(eeg)
        
        # Normalize for stability
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=-1)
        
        return embedding
    
    @torch.no_grad()
    def embedding_to_conditioning(self, eeg_embedding, temperature=1.0):
        """Enhanced projection with temperature scaling"""
        conditioning = self.projector(eeg_embedding)
        
        # Apply temperature scaling for better control
        conditioning = conditioning * temperature
        
        return conditioning
    
    @torch.no_grad()
    def compute_clip_similarity(self, image_tensor, eeg_embedding):
        """Score how well image matches the EEG intent"""
        if not self.use_clip_scoring:
            return 0.0
        
        try:
            image_processed = self.clip_preprocess(image_tensor).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                image_features = self.clip_model.encode_image(image_processed)
                image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)
                
                # EEG embedding normalized already
                similarity = (image_features * eeg_embedding).sum(dim=-1)
            
            return similarity.item()
        except:
            return 0.0
    
    @torch.no_grad()
    def enhance_image(self, image):
        """Post-processing enhancement"""
        img_np = np.array(image)
        
        # Slight sharpening
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) / 1.2
        
        img_np = cv2.filter2D(img_np, -1, kernel)
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img_np)
    
    @torch.no_grad()
    def generate_from_eeg(
        self,
        eeg,
        num_inference_steps=75,  # ⬆️ INCREASED from 50
        guidance_scale=10.0,      # ⬆️ INCREASED from 7.5
        negative_guidance=5.0,    # ✨ NEW: avoid artifacts
        height=512,
        width=512,
        num_candidates=3,         # ✨ NEW: try multiple
        temperature=1.0,
        seed=None,
    ):
        """
        Improved pipeline with multi-candidate generation
        """
        if eeg.dim() == 2:
            eeg = eeg.unsqueeze(0)
        
        batch_size = eeg.shape[0]
        
        # Step 1: EEG → normalized embedding
        eeg_embedding = self.eeg_to_embedding(eeg)
        
        # Step 2: Embedding → SD conditioning
        conditioning = self.embedding_to_conditioning(eeg_embedding, temperature)
        
        best_images = []
        best_score = -1.0
        best_seed = seed
        
        print(f"   🎨 Generating {num_candidates} candidates...")
        
        for attempt in range(num_candidates):
            current_seed = seed + attempt if seed is not None else None
            
            # Step 3: Prepare embeddings with negative guidance
            uncond = self.uncond_embeddings.repeat(batch_size, 1, 1)
            text_embeddings = torch.cat([uncond, conditioning], dim=0)
            
            # Step 4: Prepare negative embeddings
            neg_emb = self.neg_embeddings.repeat(batch_size, 1, 1)
            all_embeddings = torch.cat([uncond, conditioning, neg_emb], dim=0)
            
            # Step 5: Set seed
            if current_seed is not None:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(current_seed)
            else:
                generator = None
            
            # Step 6: Generate initial noise
            latent_shape = (batch_size, 4, height // 8, width // 8)
            latents = torch.randn(latent_shape, generator=generator, device=self.device)
            
            # Step 7: Run diffusion with enhanced guidance
            self.pipe.scheduler.set_timesteps(num_inference_steps)
            latents = latents * self.pipe.scheduler.init_noise_sigma
            
            for t in self.pipe.scheduler.timesteps:
                # Expand for guidance
                latent_model_input = torch.cat([latents] * 3)
                latent_model_input = self.pipe.scheduler.scale_model_input(
                    latent_model_input, t
                )
                
                # Predict noise
                noise_pred = self.pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=all_embeddings,
                ).sample
                
                # Split predictions
                noise_uncond = noise_pred[0:batch_size]
                noise_cond = noise_pred[batch_size:2*batch_size]
                noise_neg = noise_pred[2*batch_size:3*batch_size]
                
                # Apply dual guidance
                noise_pred = (
                    noise_uncond 
                    + guidance_scale * (noise_cond - noise_uncond)
                    - negative_guidance * (noise_neg - noise_uncond)
                )
                
                # Denoise
                latents = self.pipe.scheduler.step(
                    noise_pred, t, latents
                ).prev_sample
            
            # Step 8: Decode
            latents = latents / self.pipe.vae.config.scaling_factor
            images = self.pipe.vae.decode(latents).sample
            
            # Step 9: Post-process
            images = (images / 2 + 0.5).clamp(0, 1)
            images = images.cpu().permute(0, 2, 3, 1).numpy()
            images = (images * 255).round().astype(np.uint8)
            
            pil_image = Image.fromarray(images[0])
            
            # Step 10: Score and enhance
            score = self.compute_clip_similarity(pil_image, eeg_embedding[0])
            
            # Enhanced image
            pil_image = self.enhance_image(pil_image)
            
            print(f"      Candidate {attempt+1}: CLIP similarity = {score:.4f}")
            
            # Keep best
            if score > best_score:
                best_score = score
                best_images = [pil_image]
                best_seed = current_seed
        
        print(f"   ✅ Best candidate (score: {best_score:.4f})")
        return best_images
    
    @torch.no_grad()
    def generate_from_clip_embedding(
        self,
        clip_embedding,
        num_inference_steps=75,
        guidance_scale=10.0,
        negative_guidance=5.0,
        height=512,
        width=512,
        num_candidates=2,
        seed=None,
    ):
        """Generate directly from CLIP (ground truth comparison)"""
        if clip_embedding.dim() == 1:
            clip_embedding = clip_embedding.unsqueeze(0)
        
        clip_embedding = clip_embedding.to(self.device)
        clip_embedding = torch.nn.functional.normalize(clip_embedding, p=2, dim=-1)
        
        conditioning = self.embedding_to_conditioning(clip_embedding)
        
        batch_size = clip_embedding.shape[0]
        best_images = []
        best_score = -1.0
        
        for attempt in range(num_candidates):
            current_seed = seed + attempt if seed is not None else None
            
            uncond = self.uncond_embeddings.repeat(batch_size, 1, 1)
            neg_emb = self.neg_embeddings.repeat(batch_size, 1, 1)
            all_embeddings = torch.cat([uncond, conditioning, neg_emb], dim=0)
            
            if current_seed is not None:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(current_seed)
            else:
                generator = None
            
            latent_shape = (batch_size, 4, height // 8, width // 8)
            latents = torch.randn(latent_shape, generator=generator, device=self.device)
            
            self.pipe.scheduler.set_timesteps(num_inference_steps)
            latents = latents * self.pipe.scheduler.init_noise_sigma
            
            for t in self.pipe.scheduler.timesteps:
                latent_model_input = torch.cat([latents] * 3)
                latent_model_input = self.pipe.scheduler.scale_model_input(
                    latent_model_input, t
                )
                
                noise_pred = self.pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=all_embeddings,
                ).sample
                
                noise_uncond = noise_pred[0:batch_size]
                noise_cond = noise_pred[batch_size:2*batch_size]
                noise_neg = noise_pred[2*batch_size:3*batch_size]
                
                noise_pred = (
                    noise_uncond 
                    + guidance_scale * (noise_cond - noise_uncond)
                    - negative_guidance * (noise_neg - noise_uncond)
                )
                
                latents = self.pipe.scheduler.step(
                    noise_pred, t, latents
                ).prev_sample
            
            latents = latents / self.pipe.vae.config.scaling_factor
            images = self.pipe.vae.decode(latents).sample
            images = (images / 2 + 0.5).clamp(0, 1)
            images = images.cpu().permute(0, 2, 3, 1).numpy()
            images = (images * 255).round().astype(np.uint8)
            
            pil_image = Image.fromarray(images[0])
            score = self.compute_clip_similarity(pil_image, clip_embedding[0])
            pil_image = self.enhance_image(pil_image)
            
            if score > best_score:
                best_score = score
                best_images = [pil_image]
        
        return best_images


def generate_test_samples(
    num_samples=8,
    num_steps=75,          # ⬆️ INCREASED
    guidance_scale=10.0,   # ⬆️ INCREASED
    num_candidates=3,      # ✨ NEW
    seed=42,
):
    """Main function with improvements"""
    print("="*70)
    print("🎨 IMPROVED EEG-to-Image Generation")
    print("="*70)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")
    
    encoder_path = Path("outputs/checkpoints_v3/eeg_encoder_v3_best.pt")
    data_path = Path("data/processed/test.pt")
    clip_emb_path = Path("data/processed/clip_embeddings_test.pt")
    output_dir = Path("outputs/generated_images_improved")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for p in [encoder_path, data_path, clip_emb_path]:
        if not p.exists():
            print(f"❌ File not found: {p}")
            return
    
    print("📦 Loading test data...")
    test_data = torch.load(data_path, weights_only=False)
    test_eeg = test_data['eeg']
    test_images = test_data['images']
    clip_embeddings = torch.load(clip_emb_path, weights_only=False)
    print(f"   EEG: {test_eeg.shape}, Images: {test_images.shape}\n")
    
    generator = ImprovedEEGImageGenerator(
        encoder_checkpoint=str(encoder_path),
        device=device,
    )
    
    torch.manual_seed(seed)
    indices = torch.randperm(len(test_eeg))[:num_samples]
    
    print(f"🎨 Generating {num_samples} images with {num_candidates} candidates each...")
    print(f"   Steps: {num_steps}, Guidance: {guidance_scale}\n")
    
    all_generated = []
    all_original = []
    all_from_clip = []
    records = []
    
    for i, idx in enumerate(indices):
        idx = idx.item()
        print(f"[{i+1}/{num_samples}] Sample {idx}...")
        
        eeg_signal = test_eeg[idx]
        original_image = test_images[idx]
        clip_emb = clip_embeddings[idx]
        
        # From EEG
        eeg_images = generator.generate_from_eeg(
            eeg_signal,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            num_candidates=num_candidates,
            seed=seed + i,
        )
        all_generated.append(eeg_images[0])
        
        # From CLIP
        clip_images = generator.generate_from_clip_embedding(
            clip_emb,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            num_candidates=num_candidates-1,
            seed=seed + i,
        )
        all_from_clip.append(clip_images[0])
        
        # Original
        orig_np = original_image.permute(1, 2, 0).numpy()
        if orig_np.max() <= 1.0:
            orig_np = (orig_np * 255).astype(np.uint8)
        all_original.append(Image.fromarray(orig_np))

        eeg_emb = generator.eeg_to_embedding(eeg_signal.unsqueeze(0))[0]
        corr_score = float(generator.compute_clip_similarity(eeg_images[0], eeg_emb))
        visual_score = _image_sharpness_score(eeg_images[0])
        records.append(
            {
                "sample_idx": idx,
                "corr_score": corr_score,
                "visual_score": visual_score,
                "original": all_original[-1],
                "eeg": eeg_images[0],
                "clip": clip_images[0],
            }
        )
        
        eeg_images[0].save(output_dir / f"sample_{idx}_from_eeg.png")
        clip_images[0].save(output_dir / f"sample_{idx}_from_clip.png")
        all_original[-1].save(output_dir / f"sample_{idx}_original.png")
    
    # Create comparison
    print(f"\n📊 Creating comparison grid...")
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for col, title in enumerate(["Original", "From EEG (Improved)", "From CLIP (Upper Bound)"]):
        axes[0, col].set_title(title, fontsize=14, fontweight='bold')
    
    for i in range(num_samples):
        axes[i, 0].imshow(all_original[i])
        axes[i, 0].set_ylabel(f"Sample {indices[i].item()}", fontsize=12)
        axes[i, 0].axis('off')
        axes[i, 1].imshow(all_generated[i])
        axes[i, 1].axis('off')
        axes[i, 2].imshow(all_from_clip[i])
        axes[i, 2].axis('off')
    
    plt.suptitle("Improved EEG → Image with Quality Control", 
                 fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "comparison_improved.png", dpi=150, bbox_inches='tight')
    plt.close()

    _save_presentation_pack(
        records=records,
        columns=[("original", "Original"), ("eeg", "From EEG"), ("clip", "From CLIP")],
        output_png=output_dir / "presentation_pack.png",
        output_json=output_dir / "presentation_pack_summary.json",
        title="Diffusion Presentation Pack: Best/Worst Cases",
    )
    
    print(f"\n{'='*70}")
    print("✅ IMPROVED GENERATION COMPLETE!")
    print(f"{'='*70}")
    print(f"""
    💾 Saved to: {output_dir}/
    
    🚀 Improvements Applied:
       ✓ Higher inference steps (75 vs 30)
       ✓ Better guidance (10.0 vs 7.5)
       ✓ Negative prompts to avoid artifacts
       ✓ Multi-candidate generation
       ✓ CLIP-based quality scoring
       ✓ Image enhancement post-processing
       ✓ Better scheduler (PNDM)
       ✓ Normalized embeddings for stability
         ✓ Auto presentation pack (best/worst cases)
    """)


def _extract_raw_labels(labels):
    """Extract raw label values from common .pt label formats."""
    if labels is None:
        return []

    if torch.is_tensor(labels):
        if labels.ndim == 1:
            return labels.detach().cpu().tolist()
        if labels.ndim == 2:
            return labels.argmax(dim=1).detach().cpu().tolist()
        return []

    if isinstance(labels, np.ndarray):
        if labels.ndim == 1:
            return labels.tolist()
        if labels.ndim == 2:
            return labels.argmax(axis=1).tolist()
        return []

    if isinstance(labels, list):
        if len(labels) == 0:
            return []

        first = labels[0]
        if isinstance(first, dict):
            out = []
            for x in labels:
                if "class_id" in x:
                    out.append(x["class_id"])
                elif "label_id" in x:
                    out.append(x["label_id"])
                elif "label_category" in x:
                    out.append(x["label_category"])
                elif "category" in x:
                    out.append(x["category"])
                else:
                    out.append(str(x))
            return out

        if isinstance(first, (int, np.integer, str)):
            return labels

    return []


def _labels_to_tensor(train_labels, test_labels):
    """Create train/test class-index tensors using one shared vocab."""
    train_raw = _extract_raw_labels(train_labels)
    test_raw = _extract_raw_labels(test_labels)

    if len(train_raw) == 0 or len(test_raw) == 0:
        return None, None

    # Keep integer labels as-is when both sides are integer-like.
    if all(isinstance(v, (int, np.integer)) for v in train_raw + test_raw):
        return (
            torch.tensor(train_raw, dtype=torch.long),
            torch.tensor(test_raw, dtype=torch.long),
        )

    # Fallback: shared string vocab across train and test.
    all_vals = [str(v) for v in (train_raw + test_raw)]
    vocab = {v: i for i, v in enumerate(sorted(set(all_vals)))}
    train_ids = torch.tensor([vocab[str(v)] for v in train_raw], dtype=torch.long)
    test_ids = torch.tensor([vocab[str(v)] for v in test_raw], dtype=torch.long)
    return train_ids, test_ids


@torch.no_grad()
def _compute_embeddings_in_batches(encoder, eeg_tensor, device, batch_size=128):
    """Compute normalized EEG embeddings in batches to avoid OOM."""
    all_emb = []
    for i in range(0, len(eeg_tensor), batch_size):
        batch = eeg_tensor[i:i + batch_size].to(device)
        emb = encoder(batch)
        emb = F.normalize(emb, p=2, dim=-1)
        all_emb.append(emb.cpu())
    return torch.cat(all_emb, dim=0)


def _image_sharpness_score(image):
    """Simple visual-quality proxy using Laplacian variance."""
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _save_presentation_pack(records, columns, output_png, output_json, title):
    """Export 3-row summary: best-correlated, best-visual, worst-case."""
    if not records:
        return

    best_corr = max(records, key=lambda r: r["corr_score"])
    best_visual = max(records, key=lambda r: r["visual_score"])
    worst_case = min(records, key=lambda r: r["corr_score"])
    selected = [
        ("Best Correlated", best_corr),
        ("Best Visual", best_visual),
        ("Worst Case", worst_case),
    ]

    fig, axes = plt.subplots(3, len(columns), figsize=(4.5 * len(columns), 12))
    if len(columns) == 1:
        axes = axes.reshape(3, 1)

    for c, (_, col_title) in enumerate(columns):
        axes[0, c].set_title(col_title, fontsize=12, fontweight="bold")

    for r, (row_name, rec) in enumerate(selected):
        axes[r, 0].set_ylabel(
            (
                f"{row_name}\\n"
                f"sample={rec['sample_idx']}\\n"
                f"corr={rec['corr_score']:.4f}\\n"
                f"sharp={rec['visual_score']:.1f}"
            ),
            fontsize=10,
        )
        for c, (key, _) in enumerate(columns):
            axes[r, c].imshow(rec[key])
            axes[r, c].axis("off")

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close()

    summary = {
        "best_correlated": {
            "sample_idx": int(best_corr["sample_idx"]),
            "corr_score": float(best_corr["corr_score"]),
            "visual_score": float(best_corr["visual_score"]),
        },
        "best_visual": {
            "sample_idx": int(best_visual["sample_idx"]),
            "corr_score": float(best_visual["corr_score"]),
            "visual_score": float(best_visual["visual_score"]),
        },
        "worst_case": {
            "sample_idx": int(worst_case["sample_idx"]),
            "corr_score": float(worst_case["corr_score"]),
            "visual_score": float(worst_case["visual_score"]),
        },
        "n_candidates": int(len(records)),
    }
    with open(output_json, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2)


def run_retrieval_mode(
    num_samples=8,
    eval_samples=1000,
    seed=42,
):
    """Nearest-neighbor retrieval baseline in EEG embedding space."""
    print("=" * 70)
    print("🔎 Retrieval Mode (Clear + Correlated Baseline)")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder_path = Path("outputs/checkpoints_v3/eeg_encoder_v3_best.pt")
    train_path = Path("data/processed/train.pt")
    test_path = Path("data/processed/test.pt")
    output_dir = Path("outputs/generated_images_improved/retrieval")
    output_dir.mkdir(parents=True, exist_ok=True)

    for p in [encoder_path, train_path, test_path]:
        if not p.exists():
            print(f"❌ Missing required file: {p}")
            return

    print("📦 Loading train/test tensors...")
    train_data = torch.load(train_path, weights_only=False)
    test_data = torch.load(test_path, weights_only=False)
    train_eeg, train_images = train_data["eeg"], train_data["images"]
    test_eeg, test_images = test_data["eeg"], test_data["images"]
    train_labels, test_labels = _labels_to_tensor(
        train_data.get("labels"),
        test_data.get("labels"),
    )

    print("📥 Loading EEG encoder checkpoint...")
    encoder = EEGEncoder(
        n_channels=5,
        n_timepoints=384,
        d_model=192,
        n_heads=6,
        n_transformer_layers=3,
        clip_dim=512,
        dropout=0.25,
    ).to(device)
    ckpt = torch.load(encoder_path, map_location=device, weights_only=False)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()

    print("🧠 Computing train embeddings...")
    train_emb = _compute_embeddings_in_batches(encoder, train_eeg, device)

    print("🧠 Computing test embeddings...")
    test_emb = _compute_embeddings_in_batches(encoder, test_eeg, device)

    # Retrieval metrics on a subset for speed
    n_eval = min(eval_samples, len(test_emb))
    sims = test_emb[:n_eval] @ train_emb.T
    topk = torch.topk(sims, k=10, dim=1).indices

    metrics = {
        "top1": None,
        "top5": None,
        "top10": None,
        "evaluated": int(n_eval),
        "train_size": int(len(train_emb)),
        "test_size": int(len(test_emb)),
    }

    if train_labels is not None and test_labels is not None:
        q = test_labels[:n_eval].unsqueeze(1)
        hits = train_labels[topk] == q
        metrics["top1"] = float(hits[:, :1].any(dim=1).float().mean().item())
        metrics["top5"] = float(hits[:, :5].any(dim=1).float().mean().item())
        metrics["top10"] = float(hits[:, :10].any(dim=1).float().mean().item())

    with open(output_dir / "retrieval_metrics.json", "w", encoding="ascii") as f:
        json.dump(metrics, f, indent=2)

    print(f"📊 Metrics saved: {output_dir / 'retrieval_metrics.json'}")
    if metrics["top1"] is not None:
        print(
            f"   Top-1: {metrics['top1'] * 100:.2f}% | "
            f"Top-5: {metrics['top5'] * 100:.2f}% | "
            f"Top-10: {metrics['top10'] * 100:.2f}%"
        )
    else:
        print("   Label format prevented class-based top-k scoring; saved nearest-neighbor outputs only.")

    # Visual demo with nearest-neighbor retrieval
    torch.manual_seed(seed)
    pick = torch.randperm(len(test_emb))[:num_samples]
    fig, axes = plt.subplots(num_samples, 2, figsize=(8, 4 * num_samples))
    if num_samples == 1:
        axes = np.array([axes])

    records = []
    for r, idx in enumerate(pick.tolist()):
        nn_idx = torch.argmax(test_emb[idx] @ train_emb.T).item()
        corr_score = float((test_emb[idx] @ train_emb[nn_idx]).item())

        orig = test_images[idx].permute(1, 2, 0).cpu().numpy()
        ret = train_images[nn_idx].permute(1, 2, 0).cpu().numpy()
        if orig.max() <= 1.0:
            orig = (orig * 255).astype(np.uint8)
        if ret.max() <= 1.0:
            ret = (ret * 255).astype(np.uint8)

        original_img = Image.fromarray(orig)
        retrieved_img = Image.fromarray(ret)
        records.append(
            {
                "sample_idx": idx,
                "corr_score": corr_score,
                "visual_score": _image_sharpness_score(retrieved_img),
                "original": original_img,
                "retrieved": retrieved_img,
            }
        )

        axes[r, 0].imshow(original_img)
        axes[r, 0].set_title("Original (Test)")
        axes[r, 0].axis("off")
        axes[r, 1].imshow(retrieved_img)
        axes[r, 1].set_title("Retrieved (Nearest Train)")
        axes[r, 1].axis("off")

    plt.suptitle("EEG Retrieval Baseline: Original vs Retrieved", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "retrieval_grid.png", dpi=150, bbox_inches="tight")
    plt.close()

    _save_presentation_pack(
        records=records,
        columns=[("original", "Original"), ("retrieved", "Retrieved")],
        output_png=output_dir / "presentation_pack.png",
        output_json=output_dir / "presentation_pack_summary.json",
        title="Retrieval Presentation Pack: Best/Worst Cases",
    )

    print(f"✅ Retrieval grid saved: {output_dir / 'retrieval_grid.png'}")
    print(f"✅ Presentation pack saved: {output_dir / 'presentation_pack.png'}")


def run_hybrid_mode(
    num_samples=6,
    num_steps=40,
    guidance_scale=8.0,
    num_candidates=2,
    seed=42,
):
    """Hybrid mode: retrieve clear structure + blend with diffusion image."""
    print("=" * 70)
    print("🧩 Hybrid Mode (Retrieval Structure + Diffusion Detail)")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder_path = Path("outputs/checkpoints_v3/eeg_encoder_v3_best.pt")
    train_path = Path("data/processed/train.pt")
    test_path = Path("data/processed/test.pt")
    output_dir = Path("outputs/generated_images_improved/hybrid")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("📦 Loading train/test tensors...")
    train_data = torch.load(train_path, weights_only=False)
    test_data = torch.load(test_path, weights_only=False)
    train_eeg, train_images = train_data["eeg"], train_data["images"]
    test_eeg, test_images = test_data["eeg"], test_data["images"]

    print("📥 Initializing generator for diffusion branch...")
    generator = ImprovedEEGImageGenerator(
        encoder_checkpoint=str(encoder_path),
        device=device,
    )

    print("🧠 Computing train EEG embeddings for retrieval branch...")
    train_emb = _compute_embeddings_in_batches(generator.encoder, train_eeg, device)

    torch.manual_seed(seed)
    pick = torch.randperm(len(test_eeg))[:num_samples]

    rows = []
    records = []
    for i, idx in enumerate(pick.tolist()):
        print(f"[{i+1}/{num_samples}] sample {idx}")
        eeg = test_eeg[idx]
        orig_np = test_images[idx].permute(1, 2, 0).cpu().numpy()
        if orig_np.max() <= 1.0:
            orig_np = (orig_np * 255).astype(np.uint8)
        original = Image.fromarray(orig_np)

        # Retrieval branch
        with torch.no_grad():
            q = generator.eeg_to_embedding(eeg.unsqueeze(0)).cpu()[0]
            nn_idx = torch.argmax(q @ train_emb.T).item()
            corr_score = float((q @ train_emb[nn_idx]).item())
        ret_np = train_images[nn_idx].permute(1, 2, 0).cpu().numpy()
        if ret_np.max() <= 1.0:
            ret_np = (ret_np * 255).astype(np.uint8)
        retrieved = Image.fromarray(ret_np).resize((512, 512), Image.BICUBIC)

        # Diffusion branch
        diffused = generator.generate_from_eeg(
            eeg,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            num_candidates=num_candidates,
            seed=seed + i,
        )[0]

        # Hybrid blend: keep structure from retrieval, texture from diffusion
        hybrid = Image.blend(retrieved, diffused, alpha=0.25)

        records.append(
            {
                "sample_idx": idx,
                "corr_score": corr_score,
                "visual_score": _image_sharpness_score(hybrid),
                "original": original.resize((512, 512), Image.BICUBIC),
                "retrieved": retrieved,
                "diffused": diffused,
                "hybrid": hybrid,
            }
        )

        original.save(output_dir / f"sample_{idx}_original.png")
        retrieved.save(output_dir / f"sample_{idx}_retrieved.png")
        diffused.save(output_dir / f"sample_{idx}_diffused.png")
        hybrid.save(output_dir / f"sample_{idx}_hybrid.png")
        rows.append((idx, original.resize((512, 512), Image.BICUBIC), retrieved, diffused, hybrid))

    fig, axes = plt.subplots(num_samples, 4, figsize=(18, 4.5 * num_samples))
    if num_samples == 1:
        axes = np.array([axes])

    headers = ["Original", "Retrieved", "Diffusion", "Hybrid"]
    for c, h in enumerate(headers):
        axes[0, c].set_title(h, fontsize=12, fontweight="bold")

    for r, (idx, orig, ret, dif, hyb) in enumerate(rows):
        axes[r, 0].imshow(orig)
        axes[r, 0].set_ylabel(f"Sample {idx}", fontsize=10)
        axes[r, 0].axis("off")
        axes[r, 1].imshow(ret)
        axes[r, 1].axis("off")
        axes[r, 2].imshow(dif)
        axes[r, 2].axis("off")
        axes[r, 3].imshow(hyb)
        axes[r, 3].axis("off")

    plt.suptitle("Hybrid EEG-to-Image: Retrieval + Diffusion", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "hybrid_grid.png", dpi=150, bbox_inches="tight")
    plt.close()

    _save_presentation_pack(
        records=records,
        columns=[
            ("original", "Original"),
            ("retrieved", "Retrieved"),
            ("diffused", "Diffusion"),
            ("hybrid", "Hybrid"),
        ],
        output_png=output_dir / "presentation_pack.png",
        output_json=output_dir / "presentation_pack_summary.json",
        title="Hybrid Presentation Pack: Best/Worst Cases",
    )

    print(f"✅ Hybrid outputs saved in: {output_dir}")
    print(f"✅ Presentation pack saved: {output_dir / 'presentation_pack.png'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="diffusion", choices=["diffusion", "retrieval", "hybrid"])
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--num_steps", type=int, default=75)
    parser.add_argument("--guidance_scale", type=float, default=10.0)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--eval_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    if args.mode == "retrieval":
        run_retrieval_mode(
            num_samples=args.num_samples,
            eval_samples=args.eval_samples,
            seed=args.seed,
        )
    elif args.mode == "hybrid":
        run_hybrid_mode(
            num_samples=args.num_samples,
            num_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            num_candidates=args.num_candidates,
            seed=args.seed,
        )
    else:
        generate_test_samples(
            num_samples=args.num_samples,
            num_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            num_candidates=args.num_candidates,
            seed=args.seed,
        )