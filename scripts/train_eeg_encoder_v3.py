"""
Training Script V3: EEG Encoder + CLIP Alignment
BALANCED: Between V1 (overfit) and V2 (underfit)
"""

import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import time

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.eeg_encoder import EEGEncoder
from src.models.clip_alignment import CLIPAlignmentLoss


# ==========================================
# CONFIG V3 - BALANCED
# ==========================================
class TrainConfig:
    # Data
    data_dir = Path("data/processed")
    output_dir = Path("outputs/checkpoints_v3")
    log_dir = Path("outputs/logs")
    
    # Model - MEDIUM SIZE (between V1 and V2)
    n_channels = 5
    n_timepoints = 384
    d_model = 192          # V1=256, V2=128 → V3=192
    n_heads = 6            # V1=8, V2=4 → V3=6
    n_transformer_layers = 3  # V1=4, V2=2 → V3=3
    clip_dim = 512
    dropout = 0.25         # V1=0.1, V2=0.4 → V3=0.25
    
    # Training
    batch_size = 64        # Back to 64 (larger batches hurt with small data)
    learning_rate = 2e-4   # V1=3e-4, V2=1e-4 → V3=2e-4
    weight_decay = 0.02    # V1=0.01, V2=0.05 → V3=0.02
    num_epochs = 150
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
    patience = 40          # More patience


# ==========================================
# LIGHTER EEG AUGMENTATION
# ==========================================
class EEGAugmentationLight:
    """Lighter augmentation - V2 was too aggressive"""
    
    def __init__(self):
        self.noise_std = 0.05          # Reduced from 0.1
        self.time_shift_max = 5        # Reduced from 10
        self.amplitude_range = (0.9, 1.1)  # Reduced from (0.8, 1.2)
    
    def __call__(self, eeg):
        eeg = eeg.clone()
        
        # 1. Light Gaussian noise (30% chance)
        if np.random.random() < 0.3:
            noise = torch.randn_like(eeg) * self.noise_std
            eeg = eeg + noise
        
        # 2. Small time shift (30% chance)
        if np.random.random() < 0.3:
            shift = np.random.randint(-self.time_shift_max, self.time_shift_max + 1)
            eeg = torch.roll(eeg, shifts=shift, dims=-1)
        
        # 3. Light amplitude scaling (30% chance)
        if np.random.random() < 0.3:
            scale = np.random.uniform(*self.amplitude_range)
            eeg = eeg * scale
        
        return eeg


# ==========================================
# DATASET
# ==========================================
class EEGCLIPDataset(Dataset):
    def __init__(self, eeg_data, clip_embeddings, augment=False):
        self.eeg = eeg_data
        self.clip_emb = clip_embeddings
        self.augment = augment
        self.augmentation = EEGAugmentationLight() if augment else None
    
    def __len__(self):
        return len(self.eeg)
    
    def __getitem__(self, idx):
        eeg = self.eeg[idx]
        if self.augment and self.augmentation:
            eeg = self.augmentation(eeg)
        return eeg, self.clip_emb[idx]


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


def load_clip_embeddings(config):
    train_cache = config.data_dir / "clip_embeddings_train.pt"
    test_cache = config.data_dir / "clip_embeddings_test.pt"
    print(f"  ✅ Loading cached CLIP embeddings...")
    train_emb = torch.load(train_cache, weights_only=False)
    test_emb = torch.load(test_cache, weights_only=False)
    print(f"     Train: {train_emb.shape}, Test: {test_emb.shape}")
    return train_emb, test_emb


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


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


@torch.no_grad()
def compute_topk_accuracy(model, val_loader, device, k_values=[1, 5, 10]):
    """Compute top-k retrieval accuracy"""
    model.eval()
    
    all_eeg_emb = []
    all_clip_emb = []
    
    for eeg, clip_emb in val_loader:
        eeg = eeg.to(device)
        eeg_embeddings = model(eeg)
        all_eeg_emb.append(eeg_embeddings.cpu())
        all_clip_emb.append(clip_emb)
    
    all_eeg_emb = torch.cat(all_eeg_emb, dim=0)
    all_clip_emb = torch.cat(all_clip_emb, dim=0)
    
    # Compute similarity matrix
    similarity = all_eeg_emb @ all_clip_emb.T  # (N, N)
    
    results = {}
    N = similarity.shape[0]
    labels = torch.arange(N)
    
    for k in k_values:
        topk_preds = similarity.topk(k, dim=1).indices
        correct = (topk_preds == labels.unsqueeze(1)).any(dim=1).float().mean()
        results[f'top{k}'] = correct.item()
    
    return results


def train(config):
    print("="*60)
    print("🚀 Training V3: EEG Encoder (Balanced)")
    print("="*60)
    
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Data
    print("\n📦 Loading data...")
    train_dataset = EEGImageDataset(config.data_dir / "train.pt")
    test_dataset = EEGImageDataset(config.data_dir / "test.pt")
    
    print("\n🖼️  Loading CLIP embeddings...")
    clip_emb_train, clip_emb_test = load_clip_embeddings(config)
    
    # DataLoaders
    train_clip_dataset = EEGCLIPDataset(train_dataset.eeg, clip_emb_train, augment=True)
    test_clip_dataset = EEGCLIPDataset(test_dataset.eeg, clip_emb_test, augment=False)
    
    train_loader = DataLoader(
        train_clip_dataset, batch_size=config.batch_size,
        shuffle=True, num_workers=0, pin_memory=True, drop_last=True,
    )
    
    val_loader = DataLoader(
        test_clip_dataset, batch_size=config.batch_size,
        shuffle=False, num_workers=0, pin_memory=True, drop_last=True,
    )
    
    # Model
    print(f"\n🧠 Creating EEG Encoder V3 (Balanced)...")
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
    
    # Loss, Optimizer
    criterion = CLIPAlignmentLoss(temperature=0.07).to(config.device)
    
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    
    total_steps = len(train_loader) * config.num_epochs
    warmup_steps = len(train_loader) * config.warmup_epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    
    print(f"\n📋 V3 Config (Balanced between V1 & V2):")
    print(f"   d_model:         {config.d_model} (V1=256, V2=128)")
    print(f"   Layers:          {config.n_transformer_layers} (V1=4, V2=2)")
    print(f"   Heads:           {config.n_heads} (V1=8, V2=4)")
    print(f"   Dropout:         {config.dropout} (V1=0.1, V2=0.4)")
    print(f"   LR:              {config.learning_rate} (V1=3e-4, V2=1e-4)")
    print(f"   Weight Decay:    {config.weight_decay} (V1=0.01, V2=0.05)")
    print(f"   Batch Size:      {config.batch_size}")
    print(f"   Augmentation:    ✅ Light (reduced)")
    print(f"   Parameters:      {total:,}")
    
    # Training
    print(f"\n{'='*60}")
    print("🏋️ Starting Training V3...")
    print(f"{'='*60}\n")
    
    best_val_loss = float('inf')
    best_val_acc = 0
    best_epoch = 0
    no_improve_count = 0
    training_log = []
    
    for epoch in range(1, config.num_epochs + 1):
        model.train()
        epoch_loss = 0
        epoch_acc = 0
        num_batches = 0
        start_time = time.time()
        
        for eeg, clip_emb in train_loader:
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
            # Compute top-k accuracy
            topk = compute_topk_accuracy(model, val_loader, config.device)
            print(f"         📊 Top-1: {topk['top1']*100:.1f}% | Top-5: {topk['top5']*100:.1f}% | Top-10: {topk['top10']*100:.1f}%")
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': val_loss,
                'train_acc': avg_train_acc,
                'val_acc': val_acc,
                'topk': topk,
            }, config.output_dir / f"eeg_encoder_v3_epoch{epoch}.pt")
        
        # Best model (by val accuracy, not loss)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve_count = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'train_loss': avg_train_loss,
                'train_acc': avg_train_acc,
            }, config.output_dir / "eeg_encoder_v3_best.pt")
            if epoch % config.log_every == 0 or epoch == 1:
                print(f"         ⭐ New best! val_acc: {val_acc*100:.1f}%")
        else:
            no_improve_count += 1
        
        # Early stopping
        if no_improve_count >= config.patience:
            print(f"\n  ⏹️ Early stopping at epoch {epoch} (no improvement for {config.patience} epochs)")
            break
    
    # Final evaluation
    topk_final = compute_topk_accuracy(model, val_loader, config.device)
    
    # Save Final
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'val_loss': val_loss,
        'val_acc': val_acc,
        'topk': topk_final,
    }, config.output_dir / "eeg_encoder_v3_final.pt")
    
    torch.save(training_log, config.log_dir / "training_log_v3.pt")
    
    print(f"\n{'='*60}")
    print("✅ TRAINING V3 COMPLETE!")
    print(f"{'='*60}")
    print(f"""
    📊 Results:
       Best Val Acc:     {best_val_acc*100:.1f}% (epoch {best_epoch})
       Best Val Loss:    {best_val_loss:.4f}
       Final Train Loss: {avg_train_loss:.4f}
       Final Train Acc:  {avg_train_acc*100:.1f}%
       Final Val Acc:    {val_acc*100:.1f}%
    
    📊 Top-K Retrieval (Final):
       Top-1:  {topk_final['top1']*100:.1f}%
       Top-5:  {topk_final['top5']*100:.1f}%
       Top-10: {topk_final['top10']*100:.1f}%
    
    💾 Saved:
       Best:  {config.output_dir}/eeg_encoder_v3_best.pt
       Final: {config.output_dir}/eeg_encoder_v3_final.pt
       Log:   {config.log_dir}/training_log_v3.pt
    
    📌 Comparison:
       V1: Train 98.8%, Val 2.7% (Gap 96%) — Overfit
       V2: Train 2.6%, Val 1.7% (Gap 0.9%) — Underfit
       V3: Train {avg_train_acc*100:.1f}%, Val {val_acc*100:.1f}% (Gap {(avg_train_acc-val_acc)*100:.1f}%) — Balanced
    """)


if __name__ == "__main__":
    config = TrainConfig()
    train(config)