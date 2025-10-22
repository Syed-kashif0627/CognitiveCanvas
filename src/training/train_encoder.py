"""
Training script for EEG Encoder (Phase 2)
This script trains the EEGNet encoder to map EEG signals to CLIP embedding space
"""

import sys
sys.path.append('..')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import clip

from src.utils.config import Config
from src.utils.logger import ExperimentLogger
from src.utils.dataset import create_dataloaders
from src.models.encoders.eegnet import EEGNet


class ContrastiveLoss(nn.Module):
    """Contrastive loss for aligning EEG embeddings with CLIP image embeddings"""
    
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, eeg_embeddings, image_embeddings):
        """
        Args:
            eeg_embeddings: (batch_size, embedding_dim)
            image_embeddings: (batch_size, embedding_dim)
        """
        # Normalize embeddings
        eeg_embeddings = nn.functional.normalize(eeg_embeddings, dim=1)
        image_embeddings = nn.functional.normalize(image_embeddings, dim=1)
        
        # Compute similarity matrix
        logits = torch.matmul(eeg_embeddings, image_embeddings.T) / self.temperature
        
        # Labels are diagonal (positive pairs)
        labels = torch.arange(logits.size(0)).to(logits.device)
        
        # Symmetric loss
        loss_i2e = nn.functional.cross_entropy(logits, labels)
        loss_e2i = nn.functional.cross_entropy(logits.T, labels)
        
        return (loss_i2e + loss_e2i) / 2


def train_epoch(model, clip_model, dataloader, optimizer, criterion, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for eeg, images, labels in pbar:
        eeg = eeg.to(device)
        images = images.to(device)
        
        # Get EEG embeddings
        eeg_embeddings = model(eeg)
        
        # Get CLIP image embeddings
        with torch.no_grad():
            image_embeddings = clip_model.encode_image(images)
        
        # Compute loss
        loss = criterion(eeg_embeddings, image_embeddings)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)


def validate(model, clip_model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for eeg, images, labels in tqdm(dataloader, desc="Validation"):
            eeg = eeg.to(device)
            images = images.to(device)
            
            # Get embeddings
            eeg_embeddings = model(eeg)
            image_embeddings = clip_model.encode_image(images)
            
            # Compute loss
            loss = criterion(eeg_embeddings, image_embeddings)
            total_loss += loss.item()
            
            # Compute retrieval accuracy (simple metric)
            similarity = torch.matmul(eeg_embeddings, image_embeddings.T)
            predictions = similarity.argmax(dim=1)
            correct += (predictions == torch.arange(len(eeg)).to(device)).sum().item()
            total += len(eeg)
    
    accuracy = 100 * correct / total
    return total_loss / len(dataloader), accuracy


def main(args):
    # Load config
    config = Config(args.config)
    device = config.set_device()
    
    # Initialize logger
    logger = ExperimentLogger(config.config, use_wandb=args.wandb)
    
    # Load CLIP model
    print("Loading CLIP model...")
    clip_model, preprocess = clip.load("ViT-B/32", device=device)
    clip_model.eval()
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(config.config)
    
    # Create model
    n_channels = config.get('data', 'eeg', 'num_channels')
    n_timepoints = int(config.get('data', 'eeg', 'sampling_rate') * 
                       config.get('data', 'eeg', 'epoch_duration'))
    
    model = EEGNet(
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        output_dim=512,
        dropout=config.get('model', 'encoder', 'dropout')
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = ContrastiveLoss(temperature=0.07)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.get('training', 'learning_rate'),
        weight_decay=1e-4
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.get('training', 'num_epochs')
    )
    
    # Training loop
    best_accuracy = 0
    num_epochs = config.get('training', 'num_epochs')
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*50}")
        
        # Train
        train_loss = train_epoch(model, clip_model, train_loader, optimizer, criterion, device, epoch)
        
        # Validate
        val_loss, val_accuracy = validate(model, clip_model, val_loader, criterion, device)
        
        # Log metrics
        metrics = {
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_accuracy': val_accuracy,
            'learning_rate': optimizer.param_groups[0]['lr']
        }
        logger.log_metrics(metrics, step=epoch)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.2f}%")
        
        # Save checkpoint
        if epoch % config.get('logging', 'save_checkpoint_every') == 0:
            logger.save_checkpoint(model, optimizer, epoch, metrics)
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            logger.save_checkpoint(model, optimizer, epoch, metrics)
            print(f"✓ New best model! Accuracy: {best_accuracy:.2f}%")
        
        scheduler.step()
    
    # Final test
    test_loss, test_accuracy = validate(model, clip_model, test_loader, criterion, device)
    print(f"\n{'='*50}")
    print(f"Final Test Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print(f"{'='*50}")
    
    logger.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EEG Encoder")
    parser.add_argument('--config', type=str, default='../configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--wandb', action='store_true',
                       help='Use Weights & Biases logging')
    
    args = parser.parse_args()
    main(args)
