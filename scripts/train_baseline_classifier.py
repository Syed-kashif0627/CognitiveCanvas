"""
Train Baseline EEG Classifier
Phase 1: Simple classification to verify pipeline
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import h5py
from pathlib import Path
import sys
import matplotlib.pyplot as plt

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.encoders.eegnet import EEGNet

class SimpleEEGDataset(Dataset):
    """Simple dataset loader for EEG data"""
    
    def __init__(self, h5_path):
        self.h5_path = Path(h5_path)
        with h5py.File(self.h5_path, 'r') as f:
            self.length = f['eeg'].shape[0]
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        with h5py.File(self.h5_path, 'r') as f:
            eeg = torch.FloatTensor(f['eeg'][idx])
            label = torch.LongTensor([f['labels'][idx]]).squeeze()
        return eeg, label

def train_baseline():
    """Train a simple EEG classifier"""
    
    print("\n" + "="*60)
    print("🚀 Training Baseline EEG Classifier")
    print("="*60)
    
    # Hyperparameters
    BATCH_SIZE = 32
    EPOCHS = 10
    LEARNING_RATE = 0.001
    NUM_CLASSES = 10
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Using device: {device}")
    
    # Check if data exists
    train_path = Path("data/processed/train_data.h5")
    if not train_path.exists():
        print(f"\n❌ Data not found at {train_path}")
        print("Please run: python data/DOWNLOAD_GUIDE.py --generate")
        return
    
    # Load data
    print("\n📊 Loading data...")
    train_dataset = SimpleEEGDataset("data/processed/train_data.h5")
    val_dataset = SimpleEEGDataset("data/processed/val_data.h5")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"✓ Train samples: {len(train_dataset)}")
    print(f"✓ Val samples: {len(val_dataset)}")
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}")
    
    # Model
    print("\n🧠 Initializing model...")
    model = EEGNet(
        n_channels=14,
        n_timepoints=128,
        output_dim=512,
        dropout=0.5
    ).to(device)
    
    # Replace final layer for classification
    model.fc2 = nn.Linear(1024, NUM_CLASSES).to(device)
    
    print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, verbose=True)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    # Training loop
    print("\n🏋️  Training...\n")
    
    best_val_acc = 0
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (eeg, labels) in enumerate(train_loader):
            eeg, labels = eeg.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(eeg)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            if (batch_idx + 1) % 10 == 0:
                current_acc = 100. * train_correct / train_total
                print(f"  Epoch [{epoch+1}/{EPOCHS}] Batch [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f} Acc: {current_acc:.2f}%")
        
        train_acc = 100. * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for eeg, labels in val_loader:
                eeg, labels = eeg.to(device), labels.to(device)
                outputs = model(eeg)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        # Save history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"\n{'='*60}")
        print(f"Epoch [{epoch+1}/{EPOCHS}] Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"{'='*60}\n")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = Path("checkpoints/baseline_classifier_best.pth")
            save_path.parent.mkdir(exist_ok=True, parents=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, save_path)
            print(f"💾 Best model saved! (Val Acc: {val_acc:.2f}%)")
    
    # Save final model
    final_path = Path("checkpoints/baseline_classifier_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"\n✓ Final model saved to: {final_path}")
    
    # Plot training curves
    print("\n📊 Creating training curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs = range(1, EPOCHS + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    curve_path = Path("results/metrics/baseline_training_curves.png")
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(curve_path, dpi=150, bbox_inches='tight')
    print(f"✓ Training curves saved to: {curve_path}")
    
    try:
        plt.show()
    except:
        print("   (Display not available, but image saved)")
    
    print("\n" + "="*60)
    print("✅ Training complete!")
    print(f"\n📈 Final Results:")
    print(f"   Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"   Final Train Accuracy: {history['train_acc'][-1]:.2f}%")
    print(f"   Final Val Accuracy: {history['val_acc'][-1]:.2f}%")
    print("\n🎯 Next Steps:")
    print("   1. Move to Phase 2: Train EEG encoder with CLIP")
    print("   2. Run: python src/training/train_encoder.py")
    print("   3. Implement image decoder with Stable Diffusion")
    print("="*60)

if __name__ == "__main__":
    train_baseline()
