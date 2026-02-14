"""
Module 3: CLIP Alignment Training
Train EEG Encoder to produce embeddings aligned with CLIP image embeddings

Loss: Contrastive Loss (InfoNCE / CLIP-style)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPAlignmentLoss(nn.Module):
    """
    CLIP-style contrastive loss (InfoNCE)
    
    Pulls EEG embeddings close to corresponding image embeddings,
    pushes them away from non-corresponding embeddings.
    """
    
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor([temperature]))
    
    def forward(self, eeg_embeddings, image_embeddings):
        """
        Args:
            eeg_embeddings:   (batch, 512) - L2 normalized
            image_embeddings: (batch, 512) - L2 normalized
            
        Returns:
            loss: scalar contrastive loss
            accuracy: top-1 matching accuracy
        """
        # Cosine similarity matrix
        # (batch, 512) @ (512, batch) → (batch, batch)
        logits = (eeg_embeddings @ image_embeddings.T) / self.temperature
        
        # Labels: diagonal elements are positive pairs
        batch_size = logits.shape[0]
        labels = torch.arange(batch_size, device=logits.device)
        
        # Symmetric loss (EEG→Image + Image→EEG)
        loss_eeg_to_img = F.cross_entropy(logits, labels)
        loss_img_to_eeg = F.cross_entropy(logits.T, labels)
        loss = (loss_eeg_to_img + loss_img_to_eeg) / 2
        
        # Accuracy
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            accuracy = (preds == labels).float().mean()
        
        return loss, accuracy


class ProjectionHead(nn.Module):
    """
    Optional: Additional projection after CLIP image encoder
    (useful if CLIP dim != our target dim)
    """
    
    def __init__(self, clip_dim=512, proj_dim=512):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(clip_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
    
    def forward(self, x):
        x = self.projection(x)
        return x / x.norm(dim=-1, keepdim=True)