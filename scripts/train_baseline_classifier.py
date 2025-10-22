"""
Train Baseline EEG Classifier
Phase 1: Simple classification to verify pipeline
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import sys
import json
from tqdm import tqdm

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.encoders.eegnet import EEGNet
from src.data.dataset import EEGImageDataset

def train_baseline():
    """Train a simple EEG classifier"""
    
    print("\n" + "="*60)
    print("🚀 Training Baseline EEG Classifier")
    print("="*60)
    
    # Hyperparameters (hardcoded for now since config is having issues)
    BATCH_SIZE = 32
    EPOCHS = 10
    LEARNING_RATE = 0.001
    NUM_CLASSES = 10
    N_CHANNELS = 14
    N_TIMEPOINTS = 128
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Using device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data
    print("\n📊 Loading data...")
    train_dataset = EEGImageDataset(
        h5_path=Path("data/processed/train_data.h5"),
        transform=None
    )
    val_dataset = EEGImageDataset(
        h5_path=Path("data/processed/val_data.h5"),
        transform=None
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True if torch.cuda.is_available() else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"✓ Train samples: {len(train_dataset)}")
    print(f"✓ Val samples: {len(val_dataset)}")
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}")
    
    # Model
    print("\n🧠 Initializing model...")
    model = EEGNet(
        n_channels=N_CHANNELS,
        n_timepoints=N_TIMEPOINTS,
        n_classes=NUM_CLASSES,
        dropout_rate=0.5
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model parameters: {total_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max',  # Maximize validation accuracy
        patience=3, 
        factor=0.5
    )
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_acc': [],
        'learning_rate': []
    }
    
    best_val_acc = 0.0
    
    # Training loop
    print("\n🏋️  Training...\n")
    
    for epoch in range(EPOCHS):
        print(f"{'='*60}")
        print(f"Epoch [{epoch+1}/{EPOCHS}]")
        print(f"{'='*60}")
        
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        # Progress bar for training
        train_pbar = tqdm(train_loader, desc="Training", ncols=100)
        
        for batch_idx, (eeg, _, labels) in enumerate(train_pbar):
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
            
            # Update progress bar
            train_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        train_acc = 100. * train_correct / train_total
        avg_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        
        val_pbar = tqdm(val_loader, desc="Validation", ncols=100)
        
        with torch.no_grad():
            for eeg, _, labels in val_pbar:
                eeg, labels = eeg.to(device), labels.to(device)
                outputs = model(eeg)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                val_pbar.set_postfix({
                    'acc': f'{100.*val_correct/val_total:.2f}%'
                })
        
        val_acc = 100. * val_correct / val_total
        
        # Update learning rate
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(avg_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['learning_rate'].append(current_lr)
        
        # Print epoch summary
        print(f"\n📊 Epoch Summary:")
        print(f"   Train Loss: {avg_loss:.4f}")
        print(f"   Train Acc:  {train_acc:.2f}%")
        print(f"   Val Acc:    {val_acc:.2f}%")
        print(f"   LR:         {current_lr:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = Path("checkpoints/baseline_classifier_best.pth")
            checkpoint_path.parent.mkdir(exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
            }, checkpoint_path)
            print(f"   💾 Best model saved! (Val Acc: {val_acc:.2f}%)")
        
        print()
    
    # Save final model
    final_path = Path("checkpoints/baseline_classifier_final.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
        'config': {
            'n_channels': N_CHANNELS,
            'n_timepoints': N_TIMEPOINTS,
            'n_classes': NUM_CLASSES,
        }
    }, final_path)
    
    # Save training history
    history_path = Path("checkpoints/training_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print("="*60)
    print("🎉 Training Complete!")
    print("="*60)
    print(f"\n📈 Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"\n💾 Saved models:")
    print(f"   • Best: checkpoints/baseline_classifier_best.pth")
    print(f"   • Final: checkpoints/baseline_classifier_final.pth")
    print(f"   • History: checkpoints/training_history.json")
    print(f"\n🔜 Next step: python scripts/test_trained_model.py")
    print("="*60)

if __name__ == "__main__":
    train_baseline()
