"""
Data Verification Script
Checks integrity of generated/downloaded data
"""

import h5py
import numpy as np
from pathlib import Path
import sys

def verify_h5_file(h5_path):
    """Verify a single HDF5 file"""
    print(f"\n📁 Verifying: {h5_path.name}")
    
    if not h5_path.exists():
        print(f"   ❌ File not found: {h5_path}")
        return False
    
    try:
        with h5py.File(h5_path, 'r') as f:
            # Check required datasets
            required_keys = ['eeg', 'images', 'labels']
            for key in required_keys:
                if key not in f:
                    print(f"   ❌ Missing dataset: {key}")
                    return False
            
            # Get data info
            eeg = f['eeg']
            images = f['images']
            labels = f['labels']
            
            print(f"   ✓ Datasets found: {list(f.keys())}")
            print(f"   ✓ EEG shape: {eeg.shape}")
            print(f"   ✓ Images shape: {images.shape}")
            print(f"   ✓ Labels shape: {labels.shape}")
            
            # Check for NaN values
            if np.isnan(eeg[0]).any():
                print(f"   ⚠️  Warning: NaN values in EEG data")
            
            if np.isnan(images[0]).any():
                print(f"   ⚠️  Warning: NaN values in image data")
            
            # Check value ranges
            print(f"   ✓ EEG range: [{eeg[0].min():.3f}, {eeg[0].max():.3f}]")
            print(f"   ✓ Image range: [{images[0].min():.3f}, {images[0].max():.3f}]")
            print(f"   ✓ Unique labels: {len(np.unique(labels[:]))}")
            
            # Check dimensions match
            if eeg.shape[0] != images.shape[0] or eeg.shape[0] != labels.shape[0]:
                print(f"   ❌ Dimension mismatch!")
                return False
            
            print(f"   ✅ File is valid!")
            return True
            
    except Exception as e:
        print(f"   ❌ Error reading file: {e}")
        return False

def verify_all_data():
    """Verify all data files"""
    print("\n" + "="*60)
    print("🔍 CognitiveCanvas Data Verification")
    print("="*60)
    
    data_dir = Path("data/processed")
    
    if not data_dir.exists():
        print(f"\n❌ Data directory not found: {data_dir}")
        print("\nPlease run: python data/DOWNLOAD_GUIDE.py --generate")
        return False
    
    # Check each split
    splits = ['train', 'val', 'test']
    all_valid = True
    
    for split in splits:
        h5_path = data_dir / f"{split}_data.h5"
        if not verify_h5_file(h5_path):
            all_valid = False
    
    print("\n" + "="*60)
    if all_valid:
        print("✅ All data files are valid!")
        print("\nNext steps:")
        print("  1. Run: python notebooks/01_quick_start.py")
        print("  2. Run: python scripts/test_preprocessing.py")
    else:
        print("❌ Some data files have issues")
        print("\nTry regenerating: python data/DOWNLOAD_GUIDE.py --generate")
    print("="*60)
    
    return all_valid

if __name__ == "__main__":
    verify_all_data()
