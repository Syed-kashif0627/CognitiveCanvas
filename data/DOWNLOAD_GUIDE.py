"""
Data Download Guide for CognitiveCanvas

This script provides instructions and utilities for downloading EEG-Visual datasets.
"""

print("""
╔════════════════════════════════════════════════════════════════╗
║         CognitiveCanvas Dataset Download Guide 🧠              ║
╚════════════════════════════════════════════════════════════════╝

You need paired EEG-Image data for this project. Here are your options:

─────────────────────────────────────────────────────────────────
📊 OPTION 1: MindBigData (Recommended for Beginners)
─────────────────────────────────────────────────────────────────
Website: http://www.mindbigdata.com/opendb/

Description:
- 1.2 million EEG recordings
- 10 digit classes (0-9)
- Single subject
- Easy to download and process

Download Steps:
1. Visit http://www.mindbigdata.com/opendb/
2. Download the dataset files
3. Extract to: CognitiveCanvas/data/raw/mindbigdata/

File Structure:
data/raw/mindbigdata/
├── EP1.01.txt
├── EP1.02.txt
└── ...

─────────────────────────────────────────────────────────────────
📊 OPTION 2: THINGS-EEG (Recommended for Research)
─────────────────────────────────────────────────────────────────
Website: https://osf.io/3jk45/

Description:
- High-quality EEG data
- 1,854 image concepts
- 10 subjects
- Well-preprocessed
- Published in Nature Scientific Data

Download Steps:
1. Visit https://osf.io/3jk45/
2. Register for OSF account (free)
3. Download preprocessed data
4. Extract to: CognitiveCanvas/data/raw/things_eeg/

File Structure:
data/raw/things_eeg/
├── sub-01/
│   ├── eeg/
│   └── images/
├── sub-02/
└── ...

─────────────────────────────────────────────────────────────────
📊 OPTION 3: ImageNet-EEG (Advanced)
─────────────────────────────────────────────────────────────────
Description:
- Custom collected data
- Requires lab equipment
- Best for custom research

This requires:
- EEG recording equipment
- Experiment design
- IRB approval

─────────────────────────────────────────────────────────────────
📊 OPTION 4: Synthetic Data (For Testing Only)
─────────────────────────────────────────────────────────────────

Use this for initial development and testing:

    python generate_synthetic_data.py

This will create fake EEG-Image pairs for testing your pipeline.
NOT suitable for actual research or publication.

─────────────────────────────────────────────────────────────────
🚀 QUICK START RECOMMENDATION
─────────────────────────────────────────────────────────────────

For MTech Project Timeline:

Phase 1 (Months 1-2): Use Synthetic Data
- Test your pipeline
- Debug preprocessing
- Verify model architecture

Phase 2 (Months 3-4): Use MindBigData
- Simple classification task
- Prove concept works
- Fast iteration

Phase 3 (Months 5-9): Use THINGS-EEG
- Full reconstruction pipeline
- Research-quality results
- Thesis material

─────────────────────────────────────────────────────────────────
📝 AFTER DOWNLOADING
─────────────────────────────────────────────────────────────────

1. Verify data structure:
   python src/preprocessing/verify_data.py

2. Preprocess data:
   python src/preprocessing/preprocess_eeg.py

3. Check data quality:
   jupyter notebook notebooks/02_data_exploration.ipynb

─────────────────────────────────────────────────────────────────
❓ NEED HELP?
─────────────────────────────────────────────────────────────────

- Check README.md for more details
- Open an issue on GitHub
- Contact your supervisor

═════════════════════════════════════════════════════════════════
                  Good luck with your research! 🎓
═════════════════════════════════════════════════════════════════
""")


def generate_synthetic_data(num_samples=1000, num_classes=10):
    """
    Generate synthetic EEG-Image pairs for testing
    
    Args:
        num_samples: Number of samples to generate
        num_classes: Number of image classes
    """
    import numpy as np
    import h5py
    from pathlib import Path
    
    print("\n🔧 Generating synthetic data...")
    
    # Create directories
    data_dir = Path("data/processed")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Parameters
    n_channels = 14
    n_timepoints = 128
    image_size = 64
    
    # Generate data for each split
    splits = {'train': 0.8, 'val': 0.1, 'test': 0.1}
    
    for split, ratio in splits.items():
        n_samples = int(num_samples * ratio)
        
        # Generate synthetic EEG
        eeg_data = np.random.randn(n_samples, n_channels, n_timepoints).astype(np.float32)
        
        # Generate synthetic images
        images = np.random.rand(n_samples, 3, image_size, image_size).astype(np.float32)
        
        # Generate labels
        labels = np.random.randint(0, num_classes, n_samples)
        
        # Save to HDF5
        h5_path = data_dir / f"{split}_data.h5"
        with h5py.File(h5_path, 'w') as f:
            f.create_dataset('eeg', data=eeg_data)
            f.create_dataset('images', data=images)
            f.create_dataset('labels', data=labels)
        
        print(f"✓ Created {split} split: {n_samples} samples -> {h5_path}")
    
    print("\n✅ Synthetic data generation complete!")
    print("⚠️  Remember: This is for testing only. Use real data for research.")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic data for testing")
    parser.add_argument('--samples', type=int, default=1000,
                       help='Number of samples to generate')
    parser.add_argument('--classes', type=int, default=10,
                       help='Number of classes')
    parser.add_argument('--generate', action='store_true',
                       help='Generate synthetic data')
    
    args = parser.parse_args()
    
    if args.generate:
        generate_synthetic_data(args.samples, args.classes)
