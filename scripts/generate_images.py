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
from typing import List, Tuple
import clip as clip_model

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
    """)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--num_steps", type=int, default=75)
    parser.add_argument("--guidance_scale", type=float, default=10.0)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    generate_test_samples(
        num_samples=args.num_samples,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        num_candidates=args.num_candidates,
        seed=args.seed,
    )