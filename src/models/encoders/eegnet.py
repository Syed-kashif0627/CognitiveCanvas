"""EEGNet architecture for EEG feature extraction"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGNet(nn.Module):
    """
    EEGNet architecture adapted for visual reconstruction
    Maps EEG signals to CLIP embedding space
    
    Reference: Lawhern et al. 2018 - EEGNet: a compact convolutional neural network for EEG-based BCIs
    """
    
    def __init__(self, 
                 n_channels: int = 14,
                 n_timepoints: int = 128,
                 output_dim: int = 512,
                 dropout: float = 0.5,
                 F1: int = 8,
                 F2: int = 16,
                 D: int = 2,
                 kernel_length: int = 64):
        """
        Args:
            n_channels: Number of EEG channels
            n_timepoints: Number of time points in each sample
            output_dim: Output embedding dimension (512 for CLIP)
            dropout: Dropout rate
            F1: Number of temporal filters
            F2: Number of pointwise filters
            D: Depth multiplier for depthwise convolution
            kernel_length: Length of temporal convolution kernel
        """
        super(EEGNet, self).__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.output_dim = output_dim
        
        # Block 1: Temporal convolution
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        
        # Depthwise convolution
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.activation1 = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout)
        
        # Block 2: Separable convolution
        self.separable_conv = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.activation2 = nn.ELU()
        self.pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout)
        
        # Calculate the flattened size
        self._calculate_flatten_size()
        
        # Fully connected layers to CLIP embedding space
        self.fc1 = nn.Linear(self.flatten_size, 1024)
        self.fc2 = nn.Linear(1024, output_dim)
        self.dropout3 = nn.Dropout(dropout)
        
    def _calculate_flatten_size(self):
        """Calculate size after convolutions and pooling"""
        # Simulate forward pass to get size
        x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
        x = self.conv1(x)
        x = self.depthwise(x)
        x = self.pool1(x)
        x = self.separable_conv(x)
        x = self.pool2(x)
        self.flatten_size = x.numel()
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input EEG (batch_size, n_channels, n_timepoints)
            
        Returns:
            Embedding vector (batch_size, output_dim)
        """
        # Add channel dimension: (B, C, T) -> (B, 1, C, T)
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = self.activation1(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.separable_conv(x)
        x = self.bn3(x)
        x = self.activation2(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Flatten and project to embedding space
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout3(x)
        x = self.fc2(x)
        
        # L2 normalize (important for CLIP alignment)
        x = F.normalize(x, p=2, dim=1)
        
        return x

    def get_embedding_dim(self):
        """Return output embedding dimension"""
        return self.output_dim


if __name__ == "__main__":
    # Test the model
    model = EEGNet(n_channels=14, n_timepoints=128, output_dim=512)
    print(f"Model created: {model}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(4, 14, 128)  # Batch of 4 samples
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output norm: {output.norm(dim=1)}")  # Should be ~1.0 due to L2 normalization
