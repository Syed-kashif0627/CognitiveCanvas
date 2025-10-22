"""
Dataset loader for EEG-Image paired data
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import h5py

class EEGImageDataset(Dataset):
    """
    Dataset class for paired EEG-Image data
    """
    
    def __init__(self, 
                 data_path: str,
                 split: str = 'train',
                 transform=None,
                 target_transform=None):
        """
        Args:
            data_path: Path to processed data directory
            split: 'train', 'val', or 'test'
            transform: Transform to apply to EEG data
            target_transform: Transform to apply to images
        """
        self.data_path = Path(data_path)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        
        # Load data index
        self.data_file = self.data_path / f"{split}_data.h5"
        
        if not self.data_file.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_file}")
        
        with h5py.File(self.data_file, 'r') as f:
            self.length = f['eeg'].shape[0]
            print(f"Loaded {split} split: {self.length} samples")
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Returns:
            eeg: EEG data (channels, time_points)
            image: Image data (C, H, W)
            label: Class label
        """
        with h5py.File(self.data_file, 'r') as f:
            eeg = f['eeg'][idx]
            image = f['images'][idx]
            label = f['labels'][idx]
        
        # Convert to tensors
        eeg = torch.FloatTensor(eeg)
        image = torch.FloatTensor(image)
        label = torch.LongTensor([label]).squeeze()
        
        # Apply transforms
        if self.transform:
            eeg = self.transform(eeg)
        
        if self.target_transform:
            image = self.target_transform(image)
        
        return eeg, image, label


def create_dataloaders(config: dict, 
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders
    
    Args:
        config: Configuration dictionary
        num_workers: Number of workers for data loading
        
    Returns:
        train_loader, val_loader, test_loader
    """
    data_path = config.get('data', {}).get('processed_root', './data/processed')
    batch_size = config.get('training', {}).get('batch_size', 32)
    
    # Create datasets
    train_dataset = EEGImageDataset(data_path, split='train')
    val_dataset = EEGImageDataset(data_path, split='val')
    test_dataset = EEGImageDataset(data_path, split='test')
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"✓ Dataloaders created:")
    print(f"  Train: {len(train_loader)} batches")
    print(f"  Val: {len(val_loader)} batches")
    print(f"  Test: {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader
