"""
Test EEG Preprocessing Pipeline
"""

import numpy as np
import h5py
from pathlib import Path
import sys
import matplotlib.pyplot as plt

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.eeg_preprocessor import EEGPreprocessor
from src.utils.config import Config

def test_preprocessing():
    """Test the EEG preprocessing pipeline"""
    
    print("\n" + "="*60)
    print("🧪 Testing EEG Preprocessing Pipeline")
    print("="*60)
    
    # Load sample data
    train_path = Path("data/processed/train_data.h5")
    
    if not train_path.exists():
        print(f"\n❌ Data not found at {train_path}")
        print("Please run: python data/DOWNLOAD_GUIDE.py --generate")
        return False
    
    with h5py.File(train_path, 'r') as f:
        eeg_sample = f['eeg'][:5]  # Load 5 samples
    
    print(f"\n✓ Loaded {len(eeg_sample)} samples")
    print(f"  Shape: {eeg_sample.shape}")
    print(f"  Value range: [{eeg_sample.min():.3f}, {eeg_sample.max():.3f}]")
    
    # Load config
    config = Config('configs/config.yaml')
    
    # Initialize preprocessor
    print("\n🔧 Initializing preprocessor...")
    preprocessor = EEGPreprocessor(config.config)
    
    # Test preprocessing on single sample
    print("\n🔄 Applying preprocessing to single sample...")
    single_sample = eeg_sample[0]
    processed_single = preprocessor.preprocess(single_sample, apply_ica=False)
    
    print(f"✓ Single sample preprocessing complete")
    print(f"  Input shape: {single_sample.shape}")
    print(f"  Output shape: {processed_single.shape}")
    print(f"  Value range: [{processed_single.min():.3f}, {processed_single.max():.3f}]")
    
    # Verify no NaNs
    if np.isnan(processed_single).any():
        print("❌ WARNING: NaN values detected!")
        return False
    else:
        print("✓ No NaN values")
    
    # Visualize before/after
    print("\n📊 Creating comparison visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Before preprocessing - signal
    axes[0, 0].plot(single_sample[:3, :].T)
    axes[0, 0].set_title("Before Preprocessing (First 3 Channels)")
    axes[0, 0].set_xlabel("Time")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].grid(True)
    
    # Before preprocessing - heatmap
    im1 = axes[0, 1].imshow(single_sample, aspect='auto', cmap='RdBu_r')
    axes[0, 1].set_title("Before Preprocessing (All Channels)")
    axes[0, 1].set_xlabel("Time")
    axes[0, 1].set_ylabel("Channel")
    plt.colorbar(im1, ax=axes[0, 1])
    
    # After preprocessing - signal
    axes[1, 0].plot(processed_single[:3, :].T)
    axes[1, 0].set_title("After Preprocessing (First 3 Channels)")
    axes[1, 0].set_xlabel("Time")
    axes[1, 0].set_ylabel("Normalized Amplitude")
    axes[1, 0].grid(True)
    
    # After preprocessing - heatmap
    im2 = axes[1, 1].imshow(processed_single, aspect='auto', cmap='RdBu_r')
    axes[1, 1].set_title("After Preprocessing (All Channels)")
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].set_ylabel("Channel")
    plt.colorbar(im2, ax=axes[1, 1])
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path("data/processed/preprocessing_comparison.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"📊 Visualization saved to: {output_path}")
    
    try:
        plt.show()
    except:
        print("   (Display not available, but image saved)")
    
    print("\n" + "="*60)
    print("✅ Preprocessing pipeline working correctly!")
    print("\nNext steps:")
    print("  1. Run: python scripts/train_baseline_classifier.py")
    print("  2. Train full EEG encoder: python src/training/train_encoder.py")
    print("="*60)
    
    return True

if __name__ == "__main__":
    test_preprocessing()
