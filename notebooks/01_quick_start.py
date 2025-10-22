"""
Quick Start: Explore Your Synthetic Data
"""

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def explore_data():
    """Explore the generated synthetic data"""
    
    print("\n" + "="*60)
    print("🔍 CognitiveCanvas Quick Start")
    print("="*60)
    
    print("\n📊 Loading synthetic data...")
    
    # Load training data
    train_path = Path("data/processed/train_data.h5")
    
    if not train_path.exists():
        print(f"❌ Data not found at {train_path}")
        print("\nPlease run: python data/DOWNLOAD_GUIDE.py --generate")
        return
    
    with h5py.File(train_path, 'r') as f:
        eeg = f['eeg'][:]
        images = f['images'][:]
        labels = f['labels'][:]
    
    print(f"\n✅ Data loaded successfully!")
    print(f"   EEG shape: {eeg.shape}")
    print(f"   Images shape: {images.shape}")
    print(f"   Labels shape: {labels.shape}")
    
    # Data statistics
    print("\n📈 Data Statistics:")
    print(f"   Training samples: {len(eeg)}")
    print(f"   EEG channels: {eeg.shape[1]}")
    print(f"   EEG timepoints: {eeg.shape[2]}")
    print(f"   Image size: {images.shape[2]}x{images.shape[3]}")
    print(f"   Number of classes: {len(np.unique(labels))}")
    print(f"   Label distribution: {np.bincount(labels)}")
    
    # Visualize sample
    print("\n📊 Creating visualization...")
    sample_idx = 0
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot EEG signal (first 3 channels)
    axes[0].plot(eeg[sample_idx, :3, :].T)
    axes[0].set_title(f"EEG Signal (Sample {sample_idx})\nFirst 3 Channels")
    axes[0].set_xlabel("Time (samples)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend([f"Ch {i+1}" for i in range(3)])
    axes[0].grid(True)
    
    # Plot EEG heatmap (all channels)
    im = axes[1].imshow(eeg[sample_idx], aspect='auto', cmap='RdBu_r')
    axes[1].set_title("EEG Heatmap\n(All 14 Channels)")
    axes[1].set_xlabel("Time (samples)")
    axes[1].set_ylabel("Channel")
    plt.colorbar(im, ax=axes[1])
    
    # Plot corresponding image
    img = np.transpose(images[sample_idx], (1, 2, 0))  # CHW -> HWC
    # Clip values to [0, 1] range for display
    img = np.clip(img, 0, 1)
    axes[2].imshow(img)
    axes[2].set_title(f"Corresponding Image\nLabel: {labels[sample_idx]}")
    axes[2].axis('off')
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path("data/processed/sample_visualization.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Visualization saved to: {output_path}")
    
    print("\n" + "="*60)
    print("✅ Quick start complete!")
    print("\nNext steps:")
    print("  1. Open: data/processed/sample_visualization.png")
    print("  2. Run: python scripts/test_preprocessing.py")
    print("  3. Run: python scripts/train_baseline_classifier.py")
    print("="*60)

if __name__ == "__main__":
    explore_data()


