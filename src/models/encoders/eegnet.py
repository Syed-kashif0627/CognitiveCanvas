"""
EEGNet: Compact Convolutional Neural Network for EEG-based BCIs
Based on: Lawhern et al., 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGNet(nn.Module):
    """
    EEGNet model for EEG classification
    
    Architecture:
        - Temporal convolution
        - Depthwise spatial convolution
        - Separable convolution
        - Classification head
    """
    
    def __init__(
        self,
        n_channels=14,
        n_timepoints=128,
        n_classes=10,
        dropout_rate=0.5,
        f1=8,
        f2=16,
        d=2,
        kernel_length=64
    ):
        """
        Args:
            n_channels (int): Number of EEG channels
            n_timepoints (int): Number of time points
            n_classes (int): Number of output classes
            dropout_rate (float): Dropout probability
            f1 (int): Number of temporal filters
            f2 (int): Number of pointwise filters
            d (int): Depth multiplier for depthwise conv
            kernel_length (int): Length of temporal kernels
        """
        super(EEGNet, self).__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        
        # Block 1: Temporal Convolution
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=f1,
            kernel_size=(1, kernel_length),
            padding=(0, kernel_length // 2),
            bias=False
        )
        self.batchnorm1 = nn.BatchNorm2d(f1)
        
        # Block 2: Depthwise Spatial Convolution
        self.depthwise_conv = nn.Conv2d(
            in_channels=f1,
            out_channels=f1 * d,
            kernel_size=(n_channels, 1),
            groups=f1,
            bias=False
        )
        self.batchnorm2 = nn.BatchNorm2d(f1 * d)
        self.activation = nn.ELU()
        self.pooling1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Block 3: Separable Convolution
        self.separable_conv = nn.Conv2d(
            in_channels=f1 * d,
            out_channels=f2,
            kernel_size=(1, 16),
            padding=(0, 8),
            bias=False
        )
        self.batchnorm3 = nn.BatchNorm2d(f2)
        self.pooling2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Calculate flattened size
        self.feature_size = self._get_feature_size()
        
        # Classification head
        self.fc = nn.Linear(self.feature_size, n_classes)
    
    def _get_feature_size(self):
        """Calculate the size of flattened features"""
        with torch.no_grad():
            x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            x = self._forward_features(x)
            return x.view(1, -1).size(1)
    
    def _forward_features(self, x):
        """Forward pass through feature extraction layers"""
        # Block 1
        x = self.conv1(x)
        x = self.batchnorm1(x)
        
        # Block 2
        x = self.depthwise_conv(x)
        x = self.batchnorm2(x)
        x = self.activation(x)
        x = self.pooling1(x)
        x = self.dropout1(x)
        
        # Block 3
        x = self.separable_conv(x)
        x = self.batchnorm3(x)
        x = self.activation(x)
        x = self.pooling2(x)
        x = self.dropout2(x)
        
        return x
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input EEG data of shape (batch, n_channels, n_timepoints)
        
        Returns:
            torch.Tensor: Class logits of shape (batch, n_classes)
        """
        # Add channel dimension if needed
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (batch, 1, n_channels, n_timepoints)
        
        # Feature extraction
        x = self._forward_features(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Classification
        x = self.fc(x)
        
        return x
    
    def get_features(self, x):
        """
        Extract features without classification
        
        Args:
            x (torch.Tensor): Input EEG data
        
        Returns:
            torch.Tensor: Feature vector
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)
        
        return x


class EEGNetEncoder(nn.Module):
    """
    EEGNet encoder for embedding extraction (without classification head)
    Used for downstream tasks like image reconstruction
    """
    
    def __init__(
        self,
        n_channels=14,
        n_timepoints=128,
        embedding_dim=512,
        dropout_rate=0.5,
        f1=8,
        f2=16,
        d=2
    ):
        """
        Args:
            n_channels (int): Number of EEG channels
            n_timepoints (int): Number of time points
            embedding_dim (int): Dimension of output embedding
            dropout_rate (float): Dropout probability
            f1 (int): Number of temporal filters
            f2 (int): Number of pointwise filters
            d (int): Depth multiplier
        """
        super(EEGNetEncoder, self).__init__()
        
        # Use EEGNet as backbone
        self.backbone = EEGNet(
            n_channels=n_channels,
            n_timepoints=n_timepoints,
            n_classes=embedding_dim,  # Reuse as embedding dimension
            dropout_rate=dropout_rate,
            f1=f1,
            f2=f2,
            d=d
        )
        
        # Replace classification head with embedding projection
        self.backbone.fc = nn.Sequential(
            nn.Linear(self.backbone.feature_size, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input EEG data of shape (batch, n_channels, n_timepoints)
        
        Returns:
            torch.Tensor: Embedding of shape (batch, embedding_dim)
        """
        return self.backbone(x)
