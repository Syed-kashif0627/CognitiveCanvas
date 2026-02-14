"""
Training Script: EEG Encoder + CLIP Alignment
Phase 1 Training: Align EEG embeddings with CLIP image embeddings
"""

import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import time

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.eeg_encoder import EEGEncoder
from src.models.clip_alignment import CLIPAlignmentLoss


# ==========================================
# CONFIG
# ==========================================
class TrainConfig:
    # Data
    data_dir = Path("data/processed")
    output_dir = Path("outputs/checkpoints")
    log_dir = Path("outputs/logs")
    
    # Model
    n_channels = 5
    n_timepoints = 384
    d_model = 256
    n_heads = 8
    n_transformer_layers = 4
    clip_dim = 512
    dropout = 0.1
    
    # Training
    batch_size = 64
    learning_rate = 3e-4
    weight_decay = 0.01
    num_epochs = 100
    warmup_epochs = 5
    
    # CLIP
    clip_model_name = "ViT-B-32"
    clip_pretrained = "laion2b_s34b_b79k"
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Save
    save_every = 10
    log_every = 5


# ==========================================
# DATASET
# ==========================================
class EEGImageDataset(Dataset):
    """Dataset for EEG-Image pairs"""
    
    def __init__(self, data_path):
        print(f"  📥 Loading {data_path}...")
        data = torch.load(data_path, weights_only=False)
        self.eeg = data['eeg']          # (N, 5, 384)
        self.images = data['images']    # (N, 3, 150, 150)
        self.labels = data['labels']    # (N,)
        print(f"     EEG: {self.eeg.shape}, Images: {self.images.shape}")
    
    def __len__(self):
        return len(self.eeg)
    
    def __getitem__(self, idx):
        return {
            'eeg': self.eeg[idx],         # (5, 384)
            'image': self.images[idx],    # (3, 150, 150)
            'label': self.labels[idx],
        }


# ==========================================
# CLIP IMAGE ENCODER (Pre-extract embeddings)
# ==========================================
def extract_clip_embeddings(dataset, config):
    """Pre-extract CLIP image embeddings for all images"""
    
    clip_cache = config.data_dir / "clip_embeddings_train.pt"
    
    if clip_cache.exists():
        print(f"  ✅ Loading cached CLIP embeddings...")
        embeddings = torch.load(clip_cache, weights_only=False)
        print(f"     Shape: {embeddings.shape}")
        return embeddings
    
    print(f"  🔄 Extracting CLIP image embeddings...")
    print(f"     Model: {config.clip_model_name} ({config.clip_pretrained})")
    print(f"     This is a one-time process...")
    
    import open_clip
    from torchvision import transforms
    
    # Load OpenCLIP model
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        config.clip_model_name, 
        pretrained=config.clip_pretrained
    )
    clip_model = clip_model.to(config.device)
    clip_model.eval()
    
    print(f"     ✅ CLIP model loaded!")
    
    # Transform: resize to 224x224 + CLIP normalization
    clip_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        ),
    ])
    
    all_embeddings = []
    batch_size = 128
    
    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            batch_images = []
            end = min(i + batch_size, len(dataset))
            
            for j in range(i, end):
                img = dataset[j]['image']  # (3, 150, 150)
                img = clip_transform(img)
                batch_images.append(img)
            
            batch_tensor = torch.stack(batch_images).to(config.device)
            embeddings = clip_model.encode_image(batch_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            all_embeddings.append(embeddings.cpu().float())
            
            if (i // batch_size) % 10 == 0:
                print(f"     Processed {end}/{len(dataset)} images")
    
    all_embeddings = torch.cat(all_embeddings, dim=0)
    print(f"     CLIP embeddings shape: {all_embeddings.shape}")
    
    # Cache for future use
    torch.save(all_embeddings, clip_cache)
    print(f"     ✅ Cached to {clip_cache}")
    
    return all_embeddings


# ==========================================
# EXTRACT TEST CLIP EMBEDDINGS TOO
# ==========================================
def extract_test_clip_embeddings(config):
    """Pre-extract CLIP embeddings for test set"""
    
    clip_cache = config.data_dir / "clip_embeddings_test.pt"
    
    if clip_cache.exists():
        print(f"  ✅ Loading cached test CLIP embeddings...")
        return torch.load(clip_cache, weights_only=False)
    
    print(f"  🔄 Extracting test CLIP embeddings...")
    
    test_dataset = EEGImageDataset(config.data_dir / "test.pt")
    
    import open_clip
    from torchvision import transforms
    
    clip_model, _, _ = open_clip.create_model_and_transforms(
        config.clip_model_name,
        pretrained=config.clip_pretrained
    )
    clip_model = clip_model.to(config.device)
    clip_model.eval()
    
    clip_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        ),
    ])
    
    all_embeddings = []
    batch_size = 128
    
    with torch.no_grad():
        for i in range(0, len(test_dataset), batch_size):
            batch_images = []
            end = min(i + batch_size, len(test_dataset))
            for j in range(i, end):
                img = test_dataset[j]['image']
                img = clip_transform(img)
                batch_images.append(img)
            
            batch_tensor = torch.stack(batch_images).to(config.device)
            embeddings = clip_model.encode_image(batch_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            all_embeddings.append(embeddings.cpu().float())
    
    all_embeddings = torch.cat(all_embeddings, dim=0)
    torch.save(all_embeddings, clip_cache)
    print(f"     ✅ Test CLIP embeddings: {all_embeddings.shape}")
    
    return all_embeddings


# ==========================================
# TRAINING DATASET (with CLIP embeddings)
# ==========================================
class EEGCLIPDataset(Dataset):
    """Dataset with EEG + pre-extracted CLIP embeddings"""
    
    def __init__(self, eeg_data, clip_embeddings):
        self.eeg = eeg_data
        self.clip_emb = clip_embeddings
    
    def __len__(self):
        return len(self.eeg)
    
    def __getitem__(self, idx):
        return self.eeg[idx], self.clip_emb[idx]


# ==========================================
# LEARNING RATE SCHEDULER
# ==========================================
def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    """Cosine annealing with linear warmup"""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ==========================================
# VALIDATION
# ==========================================
@torch.no_grad()
def validate(model, val_loader, criterion, device):
    """Run validation"""
    model.eval()
    total_loss = 0
    total_acc = 0
    num_batches = 0
    
    for eeg, clip_emb in val_loader:
        eeg = eeg.to(device)
        clip_emb = clip_emb.to(device)
        
        eeg_embeddings = model(eeg)
        loss, accuracy = criterion(eeg_embeddings, clip_emb)
        
        total_loss += loss.item()
        total_acc += accuracy.item()
        num_batches += 1
    
    return total_loss / num_batches, total_acc / num_batches


# ==========================================
# TRAINING LOOP
# ==========================================
def train(config):
    """Main training function"""
    
    print("="*60)
    print("🚀 Phase 1 Training: EEG Encoder + CLIP Alignment")
    print("="*60)
    
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    
    # ---- Load Data ----
    print("\n📦 Loading data...")
    train_dataset = EEGImageDataset(config.data_dir / "train.pt")
    test_dataset = EEGImageDataset(config.data_dir / "test.pt")
    
    # ---- Extract CLIP Embeddings ----
    print("\n🖼️  Preparing CLIP embeddings...")
    clip_embeddings_train = extract_clip_embeddings(train_dataset, config)
    clip_embeddings_test = extract_test_clip_embeddings(config)
    
    # ---- Create DataLoaders ----
    train_clip_dataset = EEGCLIPDataset(train_dataset.eeg, clip_embeddings_train)
    test_clip_dataset = EEGCLIPDataset(test_dataset.eeg, clip_embeddings_test)
    
    train_loader = DataLoader(
        train_clip_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        test_clip_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    
    # ---- Create Model ----
    print(f"\n🧠 Creating EEG Encoder...")
    model = EEGEncoder(
        n_channels=config.n_channels,
        n_timepoints=config.n_timepoints,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_transformer_layers=config.n_transformer_layers,
        clip_dim=config.clip_dim,
        dropout=config.dropout,
    ).to(config.device)
    
    total, trainable = model.get_num_params()
    print(f"   Total params:     {total:,}")
    print(f"   Trainable params: {trainable:,}")
    print(f"   Device: {config.device}")
    
    # ---- Loss, Optimizer, Scheduler ----
    criterion = CLIPAlignmentLoss(temperature=0.07).to(config.device)
    
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    
    total_steps = len(train_loader) * config.num_epochs
    warmup_steps = len(train_loader) * config.warmup_epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    
    print(f"\n📋 Training Config:")
    print(f"   Epochs:          {config.num_epochs}")
    print(f"   Batch size:      {config.batch_size}")
    print(f"   Train batches:   {len(train_loader)}")
    print(f"   Val batches:     {len(val_loader)}")
    print(f"   Total steps:     {total_steps}")
    print(f"   Warmup steps:    {warmup_steps}")
    print(f"   Learning rate:   {config.learning_rate}")
    
    # ---- Training Loop ----
    print(f"\n{'='*60}")
    print("🏋️ Starting Training...")
    print(f"{'='*60}\n")
    
    best_val_loss = float('inf')
    training_log = []
    
    for epoch in range(1, config.num_epochs + 1):
        model.train()
        epoch_loss = 0
        epoch_acc = 0
        num_batches = 0
        start_time = time.time()
        
        for batch_idx, (eeg, clip_emb) in enumerate(train_loader):
            eeg = eeg.to(config.device)
            clip_emb = clip_emb.to(config.device)
            
            # Forward
            eeg_embeddings = model(eeg)
            loss, accuracy = criterion(eeg_embeddings, clip_emb)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            epoch_loss += loss.item()
            epoch_acc += accuracy.item()
            num_batches += 1
        
        # Epoch stats
        avg_train_loss = epoch_loss / num_batches
        avg_train_acc = epoch_acc / num_batches
        elapsed = time.time() - start_time
        lr = optimizer.param_groups[0]['lr']
        temp = criterion.temperature.item()
        
        # Validation
        val_loss, val_acc = validate(model, val_loader, criterion, config.device)
        
        training_log.append({
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'train_acc': avg_train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': lr,
            'temperature': temp,
        })
        
        # Print progress
        if epoch % config.log_every == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{config.num_epochs} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Train Acc: {avg_train_acc*100:.1f}% | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc*100:.1f}% | "
                  f"LR: {lr:.6f} | "
                  f"Time: {elapsed:.1f}s")
        
        # Save checkpoint
        if epoch % config.save_every == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': val_loss,
                'train_acc': avg_train_acc,
                'val_acc': val_acc,
                'config': {k: str(v) if isinstance(v, Path) else v 
                          for k, v in vars(config).items()},
            }
            torch.save(checkpoint, config.output_dir / f"eeg_encoder_epoch{epoch}.pt")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'train_loss': avg_train_loss,
                'train_acc': avg_train_acc,
            }, config.output_dir / "eeg_encoder_best.pt")
            if epoch % config.log_every == 0 or epoch == 1:
                print(f"         ⭐ New best model saved! (val_loss: {val_loss:.4f})")
    
    # ---- Save Final ----
    torch.save({
        'epoch': config.num_epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': val_loss,
        'val_acc': val_acc,
    }, config.output_dir / "eeg_encoder_final.pt")
    
    torch.save(training_log, config.log_dir / "training_log.pt")
    
    print(f"\n{'='*60}")
    print("✅ TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"""
    📊 Results:
       Best Val Loss:    {best_val_loss:.4f} (epoch {best_epoch})
       Final Train Loss: {avg_train_loss:.4f}
       Final Train Acc:  {avg_train_acc*100:.1f}%
       Final Val Loss:   {val_loss:.4f}
       Final Val Acc:    {val_acc*100:.1f}%
    
    💾 Saved:
       Best model:  {config.output_dir}/eeg_encoder_best.pt
       Final model: {config.output_dir}/eeg_encoder_final.pt
       Log:         {config.log_dir}/training_log.pt
    
    📌 Next: Module 4 - Stable Diffusion Integration
    """)


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    config = TrainConfig()
    train(config)