"""
EEG-Image Dataset for CognitiveCanvas
"""

import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
from pathlib import Path

class EEGImageDataset(Dataset):
    """
    Dataset for EEG signals paired with images and labels
    """
    
    def __init__(self, h5_path, transform=None, preload=True):
        """
        Args:
            h5_path (str or Path): Path to HDF5 file containing data
            transform (callable, optional): Optional transform to apply to images
            preload (bool): If True, load all data into memory (faster but uses more RAM)
        """
        self.h5_path = Path(h5_path)
        self.transform = transform
        self.preload = preload
        
        if not self.h5_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self.h5_path}")
        
        # Load metadata
        with h5py.File(self.h5_path, 'r') as f:
            self.length = len(f['eeg'])
            self.eeg_shape = f['eeg'].shape[1:]
            self.image_shape = f['images'].shape[1:]
            
            # Preload data if requested
            if self.preload:
                self.eeg_data = f['eeg'][:]
                self.image_data = f['images'][:]
                self.label_data = f['labels'][:]
            else:
                self.eeg_data = None
                self.image_data = None
                self.label_data = None
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        """
        Returns:
            eeg (torch.Tensor): EEG signal of shape (n_channels, n_timepoints)
            image (torch.Tensor): Image of shape (3, H, W)
            label (int): Class label
        """
        if self.preload:
            # Use preloaded data
            eeg = self.eeg_data[idx]
            image = self.image_data[idx]
            label = self.label_data[idx]
        else:
            # Load from disk
            with h5py.File(self.h5_path, 'r') as f:
                eeg = f['eeg'][idx]
                image = f['images'][idx]
                label = f['labels'][idx]
        
        # Convert to torch tensors
        eeg = torch.from_numpy(eeg).float()
        image = torch.from_numpy(image).float()
        label = torch.tensor(label, dtype=torch.long)
        
        # Apply image transforms if provided
        if self.transform is not None:
            image = self.transform(image)
        
        return eeg, image, label
    
    def get_info(self):
        """Get dataset information"""
        return {
            'num_samples': self.length,
            'eeg_shape': self.eeg_shape,
            'image_shape': self.image_shape,
            'preloaded': self.preload
        }


class EEGOnlyDataset(Dataset):
    """
    Dataset for EEG signals only (for unsupervised learning)
    """
    
    def __init__(self, h5_path, preload=True):
        """
        Args:
            h5_path (str or Path): Path to HDF5 file containing data
            preload (bool): If True, load all data into memory
        """
        self.h5_path = Path(h5_path)
        self.preload = preload
        
        if not self.h5_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self.h5_path}")
        
        with h5py.File(self.h5_path, 'r') as f:
            self.length = len(f['eeg'])
            self.eeg_shape = f['eeg'].shape[1:]
            
            if self.preload:
                self.eeg_data = f['eeg'][:]
            else:
                self.eeg_data = None
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        if self.preload:
            eeg = self.eeg_data[idx]
        else:
            with h5py.File(self.h5_path, 'r') as f:
                eeg = f['eeg'][idx]
        
        eeg = torch.from_numpy(eeg).float()
        return eeg


class ImageOnlyDataset(Dataset):
    """
    Dataset for images only (for generative model training)
    """
    
    def __init__(self, h5_path, transform=None, preload=True):
        """
        Args:
            h5_path (str or Path): Path to HDF5 file containing data
            transform (callable, optional): Optional transform to apply
            preload (bool): If True, load all data into memory
        """
        self.h5_path = Path(h5_path)
        self.transform = transform
        self.preload = preload
        
        if not self.h5_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self.h5_path}")
        
        with h5py.File(self.h5_path, 'r') as f:
            self.length = len(f['images'])
            self.image_shape = f['images'].shape[1:]
            
            if self.preload:
                self.image_data = f['images'][:]
                self.label_data = f['labels'][:] if 'labels' in f else None
            else:
                self.image_data = None
                self.label_data = None
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        if self.preload:
            image = self.image_data[idx]
            label = self.label_data[idx] if self.label_data is not None else -1
        else:
            with h5py.File(self.h5_path, 'r') as f:
                image = f['images'][idx]
                label = f['labels'][idx] if 'labels' in f else -1
        
        image = torch.from_numpy(image).float()
        
        if self.transform is not None:
            image = self.transform(image)
        
        if label == -1:
            return image
        else:
            return image, torch.tensor(label, dtype=torch.long)