"""
Test EEGNet Model Architecture
"""

import torch
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.encoders.eegnet import EEGNet

def test_model():
    """Test the EEGNet model"""
    
    print("\n" + "="*60)
    print("🧪 Testing EEGNet Model")
    print("="*60)
    
    # Create model
    print("\n🔧 Creating model...")
    model = EEGNet(
        n_channels=14,
        n_timepoints=128,
        output_dim=512,
        dropout=0.5
    )
    
    print(f"✓ Model created successfully")
    
    # Model summary
    print(f"\n📊 Model Architecture:")
    print(model)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n🔢 Model Statistics:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Non-trainable parameters: {total_params - trainable_params:,}")
    
    # Test forward pass
    print(f"\n🔄 Testing forward pass...")
    
    # Single sample
    x_single = torch.randn(1, 14, 128)
    print(f"   Input shape (single): {x_single.shape}")
    
    model.eval()
    with torch.no_grad():
        output_single = model(x_single)
    
    print(f"   Output shape (single): {output_single.shape}")
    print(f"   Output norm: {output_single.norm(dim=1).item():.4f}")
    print(f"   ✓ Single sample passed")
    
    # Batch
    x_batch = torch.randn(32, 14, 128)
    print(f"\n   Input shape (batch): {x_batch.shape}")
    
    with torch.no_grad():
        output_batch = model(x_batch)
    
    print(f"   Output shape (batch): {output_batch.shape}")
    print(f"   Output norms (first 5): {output_batch[:5].norm(dim=1).tolist()}")
    print(f"   ✓ Batch processing passed")
    
    # Check gradient flow
    print(f"\n🔍 Testing gradient flow...")
    model.train()
    x = torch.randn(4, 14, 128, requires_grad=True)
    output = model(x)
    loss = output.sum()
    loss.backward()
    
    print(f"   Input gradient shape: {x.grad.shape}")
    print(f"   ✓ Gradient flow working")
    
    # Memory test
    print(f"\n💾 Memory usage:")
    model_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size = (model_size + buffer_size) / (1024**2)
    print(f"   Model size: {total_size:.2f} MB")
    
    # Test on GPU if available
    if torch.cuda.is_available():
        print(f"\n🖥️  Testing on GPU...")
        device = torch.device('cuda')
        model_gpu = model.to(device)
        x_gpu = torch.randn(8, 14, 128).to(device)
        
        with torch.no_grad():
            output_gpu = model_gpu(x_gpu)
        
        print(f"   GPU output shape: {output_gpu.shape}")
        print(f"   ✓ GPU processing passed")
        
        # Benchmark speed
        import time
        
        model_gpu.eval()
        x_gpu = torch.randn(64, 14, 128).to(device)
        
        # Warmup
        for _ in range(10):
            with torch.no_grad():
                _ = model_gpu(x_gpu)
        
        # Benchmark
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            with torch.no_grad():
                _ = model_gpu(x_gpu)
        torch.cuda.synchronize()
        end = time.time()
        
        avg_time = (end - start) / 100
        samples_per_sec = 64 / avg_time
        
        print(f"\n⚡ Performance:")
        print(f"   Avg inference time: {avg_time*1000:.2f} ms")
        print(f"   Throughput: {samples_per_sec:.0f} samples/sec")
    else:
        print(f"\n⚠️  GPU not available")
    
    print("\n" + "="*60)
    print("✅ All model tests passed!")
    print("\nNext steps:")
    print("  1. Run: python scripts/explore_data.py")
    print("  2. Run: python scripts/test_preprocessing.py")
    print("  3. Run: python scripts/train_baseline_classifier.py")
    print("="*60)

if __name__ == "__main__":
    test_model()
