"""
Module 4: EEG-to-Image Generation Pipeline
Uses trained EEG Encoder + Stable Diffusion to reconstruct images from brain signals
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class EEGToImageProjector(nn.Module):
    """
    Projects EEG embeddings (512-dim) to Stable Diffusion's 
    text encoder space (77 tokens × 768-dim) so it can condition the U-Net.
    
    This replaces the text prompt — instead of words guiding the image,
    brain signals guide the image.
    """
    
    def __init__(self, eeg_dim=512, sd_dim=768, seq_len=77, dropout=0.1):
        super().__init__()
        
        self.seq_len = seq_len
        self.sd_dim = sd_dim
        
        # Project EEG embedding to SD conditioning space
        self.projector = nn.Sequential(
            nn.Linear(eeg_dim, sd_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(sd_dim * 4, sd_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(sd_dim * 4, seq_len * sd_dim),
        )
        
        # Layer norm for stable conditioning
        self.norm = nn.LayerNorm(sd_dim)
    
    def forward(self, eeg_embedding):
        """
        Args:
            eeg_embedding: (batch, 512) from trained EEG encoder
        Returns:
            sd_conditioning: (batch, 77, 768) — same shape as text encoder output
        """
        batch_size = eeg_embedding.shape[0]
        
        # Project: (batch, 512) → (batch, 77*768)
        projected = self.projector(eeg_embedding)
        
        # Reshape: (batch, 77*768) → (batch, 77, 768)
        conditioning = projected.view(batch_size, self.seq_len, self.sd_dim)
        
        # Normalize
        conditioning = self.norm(conditioning)
        
        return conditioning
    
    def get_num_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable