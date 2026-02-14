"""
Training Script V2: EEG Encoder + CLIP Alignment
FIXED: Heavy regularization to prevent overfitting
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
# CONFIG V2 - ANTI-OVERFITTING
# ==========================================
class TrainConfig:
    # Data
    data_dir = Path("data/processed")
    output_dir = Path("outputs/checkpoints_v2")
    log_dir = Path("outputs/logs")
    
    # Model - SMALLER
    n_channels = 5
    n_timepoints = 384
    d_model = 128          # ← Reduced from 256
    n_heads = 4            # ← Reduced from 8
    n_transformer_layers = 2  # ← Reduced from 4
    clip_dim = 512
    dropout = 0.4          # ← Increased from 0.1
    
    # Training
    batch_size = 128       # ← Increased from 64 (more negatives for contrastive)
    learning_rate = 1e-4   # ← Reduced from 3e-4
    weight_decay = 0.05    # ← Increased from 0.01
    num_epochs = 200       # ← More epochs with lower LR
    warmup_epochs = 10
    
    # CLIP
    clip_model_name = "ViT-B-32"
    clip_pretrained = "laion2b_s34b_b79k"
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Save
    save_every = 20
    log_every = 5
    
    # Early stopping
    patience = 30          # ← NEW: stop if val loss doesn't improve for 30 epochs


# ==========================================
# EEG DATA AUGMENTATION
# ==========================================
class EEGAugmentation:
    """Data augmentation for EEG signals to prevent overfitting"""
    
    def __init__(self, 
                 noise_std=0.1,
                 time_shift_max=10,
                 channel_drop_prob=0.1,
                 amplitude_scale_range=(0.8, 1.2)):
        self.noise_std = noise_std
        self.time_shift_max = time_shift_max
        self.channel_drop_prob = channel_drop_prob
        self.amplitude_scale_range = amplitude_scale_range
    
    def __call__(self, eeg):
        """
        Args:
            eeg: (5, 384) tensor
        Returns:
            augmented eeg: (5, 384) tensor
        """
        eeg = eeg.clone()
        
        # 1. Add Gaussian noise
        if np.random.random() < 0.5:
            noise = torch.randn_like(eeg) * self.noise_std
            eeg = eeg + noise
        
        # 2. Random time shift
        if np.random.random() < 0.5:
            shift = np.random.randint(-self.time_shift_max, self.time_shift_max + 1)
            eeg = torch.roll(eeg, shifts=shift, dims=-1)
        
        # 3. Random channel dropout
        if np.random.random() < 0.3:
            n_channels = eeg.shape[0]
            for ch in range(n_channels):
                if np.random.random() < self.channel_drop_prob:
                    eeg[ch, :] = 0.0
        
        # 4. Random amplitude scaling
        if np.random.random() < 0.5:
            scale = np.random.uniform(*self.amplitude_scale_range)
            eeg = eeg * scale
        
        # 5. Random channel permutation (swap two channels)
        if np.random.random() < 0.2:
            idx = list(range(eeg.shape[0]))
            i, j = np.random.choice(len(idx), 2, replace=False)
            eeg[[i, j]] = eeg[[j, i]]
        
        return eeg


# ==========================================
# DATASET WITH AUGMENTATION
# ==========================================
class EEGCLIPDataset(Dataset):
    """Dataset with EEG + CLIP embeddings + optional augmentation"""
    
    def __init__(self, eeg_data, clip_embeddings, augment=False):
        self.eeg = eeg_data
        self.clip_emb = clip_embeddings
        self.augment = augment
        self.augmentation = EEGAugmentation() if augment else None
    
    def __len__(self):
        return len(self.eeg)
    
    def __getitem__(self, idx):
        eeg = self.eeg[idx]
        if self.augment and self.augmentation:
            eeg = self.augmentation(eeg)
        return eeg, self.clip_emb[idx]


# ==========================================
# DATASET LOADER
# ==========================================
class EEGImageDataset(Dataset):
    def __init__(self, data_path):
        print(f"  📥 Loading {data_path}...")
        data = torch.load(data_path, weights_only=False)
        self.eeg = data['eeg']
        self.images = data['images']
        self.labels = data['labels']
        print(f"     EEG: {self.eeg.shape}, Images: {self.images.shape}")
    
    def __len__(self):
        return len(self.eeg)
    
    def __getitem__(self, idx):
        return {'eeg': self.eeg[idx], 'image': self.images[idx], 'label': self.labels[idx]}


# ==========================================
# LOAD CACHED CLIP EMBEDDINGS
# ==========================================
def load_clip_embeddings(config):
    """Load pre-extracted CLIP embeddings"""
    train_cache = config.data_dir / "clip_embeddings_train.pt"
    test_cache = config.data_dir / "clip_embeddings_test.pt"
    
    print(f"  ✅ Loading cached CLIP embeddings...")
    train_emb = torch.load(train_cache, weights_only=False)
    test_emb = torch.load(test_cache, weights_only=False)
    print(f"     Train: {train_emb.shape}, Test: {test_emb.shape}")
    return train_emb, test_emb


# ==========================================
# LEARNING RATE SCHEDULER
# ==========================================
def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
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
# TRAINING LOOP V2
# ==========================================
def train(config):
    print("="*60)
    print("🚀 Training V2: EEG Encoder + CLIP (Anti-Overfitting)")
    print("="*60)
    
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    
    # ---- Load Data ----
    print("\n📦 Loading data...")
    train_dataset = EEGImageDataset(config.data_dir / "train.pt")
    test_dataset = EEGImageDataset(config.data_dir / "test.pt")
    
    # ---- Load CLIP Embeddings ----
    print("\n🖼️  Loading CLIP embeddings...")
    clip_emb_train, clip_emb_test = load_clip_embeddings(config)
    
    # ---- Create DataLoaders (WITH AUGMENTATION for train) ----
    train_clip_dataset = EEGCLIPDataset(train_dataset.eeg, clip_emb_train, augment=True)
    test_clip_dataset = EEGCLIPDataset(test_dataset.eeg, clip_emb_test, augment=False)
    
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
    
    # ---- Create SMALLER Model ----
    print(f"\n🧠 Creating EEG Encoder (V2 - smaller)...")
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
    
    print(f"\n📋 Training Config V2 (Anti-Overfitting):")
    print(f"   Epochs:          {config.num_epochs}")
    print(f"   Batch size:      {config.batch_size} (↑ more negatives)")
    print(f"   d_model:         {config.d_model} (↓ smaller model)")
    print(f"   Transformer:     {config.n_transformer_layers} layers (↓ reduced)")
    print(f"   Dropout:         {config.dropout} (↑ more regularization)")
    print(f"   Weight decay:    {config.weight_decay} (↑ more regularization)")
    print(f"   LR:              {config.learning_rate} (↓ slower learning)")
    print(f"   Augmentation:    ✅ Enabled")
    print(f"   Early stopping:  patience={config.patience}")
    print(f"   Train batches:   {len(train_loader)}")
    print(f"   Val batches:     {len(val_loader)}")
    
    # ---- Training ----
    print(f"\n{'='*60}")
    print("🏋️ Starting Training V2...")
    print(f"{'='*60}\n")
    
    best_val_loss = float('inf')
    best_epoch = 0
    no_improve_count = 0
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
            
            eeg_embeddings = model(eeg)
            loss, accuracy = criterion(eeg_embeddings, clip_emb)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            epoch_loss += loss.item()
            epoch_acc += accuracy.item()
            num_batches += 1
        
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
        
        # Print
        if epoch % config.log_every == 0 or epoch == 1:
            gap = avg_train_acc - val_acc
            print(f"  Epoch {epoch:3d}/{config.num_epochs} | "
                  f"Train: {avg_train_loss:.4f} ({avg_train_acc*100:.1f}%) | "
                  f"Val: {val_loss:.4f} ({val_acc*100:.1f}%) | "
                  f"Gap: {gap*100:.1f}% | "
                  f"LR: {lr:.6f} | "
                  f"Time: {elapsed:.1f}s")
        
        # Save checkpoint
        if epoch % config.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': val_loss,
                'train_acc': avg_train_acc,
                'val_acc': val_acc,
            }, config.output_dir / f"eeg_encoder_v2_epoch{epoch}.pt")
        
        # Best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_val_acc = val_acc
            no_improve_count = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'train_loss': avg_train_loss,
                'train_acc': avg_train_acc,
            }, config.output_dir / "eeg_encoder_v2_best.pt")
            if epoch % config.log_every == 0 or epoch == 1:
                print(f"         ⭐ New best! val_loss: {val_loss:.4f}, val_acc: {val_acc*100:.1f}%")
        else:
            no_improve_count += 1
        
        # Early stopping
        if no_improve_count >= config.patience:
            print(f"\n  ⏹️ Early stopping at epoch {epoch} (no improvement for {config.patience} epochs)")
            break
    
    # ---- Save Final ----
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'val_loss': val_loss,
        'val_acc': val_acc,
    }, config.output_dir / "eeg_encoder_v2_final.pt")
    
    torch.save(training_log, config.log_dir / "training_log_v2.pt")
    
    print(f"\n{'='*60}")
    print("✅ TRAINING V2 COMPLETE!")
    print(f"{'='*60}")
    print(f"""
    📊 Results:
       Best Val Loss:    {best_val_loss:.4f} (epoch {best_epoch})
       Best Val Acc:     {best_val_acc*100:.1f}%
       Final Train Loss: {avg_train_loss:.4f}
       Final Train Acc:  {avg_train_acc*100:.1f}%
       Final Val Loss:   {val_loss:.4f}
       Final Val Acc:    {val_acc*100:.1f}%
    
    💾 Saved:
       Best:  {config.output_dir}/eeg_encoder_v2_best.pt
       Final: {config.output_dir}/eeg_encoder_v2_final.pt
       Log:   {config.log_dir}/training_log_v2.pt
    """)


if __name__ == "__main__":
    config = TrainConfig()
    train(config)