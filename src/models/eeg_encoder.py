"""
Module 2: EEG Feature Encoder
Architecture: 1D CNN + Multi-Head Self-Attention + Projection

Input:  (batch, 5, 384)  → 5 EEG channels, 384 timepoints
Output: (batch, 512)     → CLIP-aligned embedding vector
"""

import torch
import torch.nn as nn
import math


class TemporalConvBlock(nn.Module):
    """1D Conv block to extract temporal features from EEG"""
    
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, padding=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(out_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        # Residual connection
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x):
        return self.conv(x) + self.residual(x)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer"""
    
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        return x + self.pe[:, :x.size(1), :]


class ChannelAttention(nn.Module):
    """Attention across EEG channels to learn inter-channel dependencies"""
    
    def __init__(self, n_channels=5, d_model=128):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # x shape: (batch, channels, d_model)
        attn_out, _ = self.attention(x, x, x)
        return self.norm(x + attn_out)


class EEGEncoder(nn.Module):
    """
    Full EEG Encoder: CNN → Transformer → Projection
    
    Architecture:
        1. Temporal Conv Blocks: Extract local patterns from each timepoint
        2. Positional Encoding: Add position info
        3. Transformer Encoder: Capture long-range dependencies
        4. Channel Attention: Learn cross-channel relationships
        5. Projection Head: Map to CLIP embedding space (512-dim)
    """
    
    def __init__(self, 
                 n_channels=5, 
                 n_timepoints=384,
                 d_model=256,
                 n_heads=8,
                 n_transformer_layers=4,
                 clip_dim=512,
                 dropout=0.1):
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.d_model = d_model
        self.clip_dim = clip_dim
        
        # =============================================
        # Stage 1: Temporal Feature Extraction (1D CNN)
        # =============================================
        self.temporal_cnn = nn.Sequential(
            TemporalConvBlock(n_channels, 32, kernel_size=7, padding=3),
            nn.MaxPool1d(2),  # 384 → 192
            TemporalConvBlock(32, 64, kernel_size=5, padding=2),
            nn.MaxPool1d(2),  # 192 → 96
            TemporalConvBlock(64, 128, kernel_size=3, padding=1),
            nn.MaxPool1d(2),  # 96 → 48
            TemporalConvBlock(128, d_model, kernel_size=3, padding=1),
            nn.MaxPool1d(2),  # 48 → 24
        )
        
        self.seq_len = n_timepoints // 16  # 384 / 16 = 24
        
        # =============================================
        # Stage 2: Positional Encoding
        # =============================================
        self.pos_encoding = PositionalEncoding(d_model, max_len=self.seq_len)
        
        # =============================================
        # Stage 3: Transformer Encoder
        # =============================================
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_transformer_layers)
        
        # =============================================
        # Stage 4: Global Pooling + Projection to CLIP space
        # =============================================
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        self.projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, clip_dim),
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: (batch, 5, 384) raw EEG signals
            
        Returns:
            embeddings: (batch, 512) CLIP-aligned embeddings
        """
        batch_size = x.shape[0]
        
        # Stage 1: Temporal CNN
        # (batch, 5, 384) → (batch, 256, 24)
        x = self.temporal_cnn(x)
        
        # Reshape: (batch, d_model, seq_len) → (batch, seq_len, d_model)
        x = x.transpose(1, 2)  # (batch, 24, 256)
        
        # Stage 2: Add positional encoding
        x = self.pos_encoding(x)
        
        # Stage 3: Prepend CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (batch, 1, 256)
        x = torch.cat([cls_tokens, x], dim=1)  # (batch, 25, 256)
        
        # Stage 4: Transformer
        x = self.transformer(x)  # (batch, 25, 256)
        
        # Stage 5: Take CLS token output → project to CLIP space
        cls_output = x[:, 0, :]  # (batch, 256)
        embeddings = self.projection(cls_output)  # (batch, 512)
        
        # L2 normalize (same as CLIP)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        
        return embeddings
    
    def get_num_params(self):
        """Count total and trainable parameters"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# ==========================================
# MODEL SUMMARY
# ==========================================
if __name__ == "__main__":
    print("="*60)
    print("🧠 EEG Encoder - Model Summary")
    print("="*60)
    
    # Create model
    model = EEGEncoder(
        n_channels=5,
        n_timepoints=384,
        d_model=256,
        n_heads=8,
        n_transformer_layers=4,
        clip_dim=512,
        dropout=0.1,
    )
    
    # Test forward pass
    dummy_input = torch.randn(4, 5, 384)  # batch=4
    output = model(dummy_input)
    
    total, trainable = model.get_num_params()
    
    print(f"""
    📐 Architecture:
       Input:  (batch, 5, 384)    → 5 EEG channels, 384 timepoints
       Output: (batch, 512)       → CLIP-aligned embedding
    
    🔧 Stages:
       1. Temporal CNN:     (5, 384) → (256, 24)
       2. Positional Enc:   (24, 256) + position info
       3. CLS Token:        prepend learnable token
       4. Transformer:      4 layers, 8 heads, d=256
       5. Projection:       256 → 512 (CLIP space)
       6. L2 Normalize:     unit norm embeddings
    
    📊 Parameters:
       Total:     {total:,}
       Trainable: {trainable:,}
    
    ✅ Forward pass test:
       Input shape:  {dummy_input.shape}
       Output shape: {output.shape}
       Output norm:  {output.norm(dim=-1).mean():.4f} (should be ~1.0)
    """)
    
    # Detailed layer breakdown
    print("📋 Layer Breakdown:")
    print("-"*50)
    for name, param in model.named_parameters():
        print(f"   {name:45s} → {str(param.shape):20s} ({param.numel():,})")
    print("-"*50)
    print(f"   {'TOTAL':45s} → {total:,}")