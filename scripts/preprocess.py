"""
Phase 2: Data Preprocessing Pipeline
MindBigData 2022 ImageNet → Ready for EEG-to-Image Model
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path
from scipy.signal import butter, filtfilt
import warnings
import time
warnings.filterwarnings('ignore')


# ==========================================
# CONFIG
# ==========================================
EEG_CHANNELS = ['AF3', 'AF4', 'T7', 'T8', 'PZ']
NUM_TIMEPOINTS = 384
SAMPLING_RATE = 128
IMG_SIZE = 150
BATCH_SIZE = 500

DATA_DIR = Path("data/processed")
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# EEG PREPROCESSING FUNCTIONS
# ==========================================
def bandpass_filter(data, lowcut=0.5, highcut=50.0, fs=128, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    filtered = filtfilt(b, a, data, axis=-1)
    return filtered


def normalize_eeg(eeg_data):
    mean = eeg_data.mean(axis=-1, keepdims=True)
    std = eeg_data.std(axis=-1, keepdims=True)
    std[std == 0] = 1
    return (eeg_data - mean) / std


def remove_artifacts(eeg_data, threshold=5.0):
    z_scores = np.abs((eeg_data - eeg_data.mean(axis=-1, keepdims=True)) / 
                       (eeg_data.std(axis=-1, keepdims=True) + 1e-8))
    max_z = z_scores.max(axis=(1, 2))
    valid_mask = max_z < threshold
    removed = (~valid_mask).sum()
    if removed > 0:
        print(f"    ⚠️ Removed {removed} artifact samples (z > {threshold})")
    return valid_mask


# ==========================================
# EXTRACT DATA FROM RAW CSV
# ==========================================
def extract_eeg(df):
    n_samples = len(df)
    eeg_data = np.zeros((n_samples, len(EEG_CHANNELS), NUM_TIMEPOINTS))
    for ch_idx, ch in enumerate(EEG_CHANNELS):
        cols = [f"{ch}-{t}" for t in range(NUM_TIMEPOINTS)]
        eeg_data[:, ch_idx, :] = df[cols].values
    return eeg_data


def extract_images(df):
    n_samples = len(df)
    images = np.zeros((n_samples, 3, IMG_SIZE, IMG_SIZE))
    channels = ['r', 'g', 'b']
    for c_idx, c in enumerate(channels):
        for x in range(IMG_SIZE):
            for y in range(IMG_SIZE):
                col = f"image_x{x}_y{y}_{c}"
                if col in df.columns:
                    images[:, c_idx, y, x] = df[col].values
    return images


def extract_labels(df):
    if 'label_category' in df.columns:
        return df['label_category'].values
    return np.zeros(len(df))


# ==========================================
# RETRY WRAPPER FOR NETWORK CALLS
# ==========================================
def read_csv_with_retry(url, max_retries=5, **kwargs):
    """Read CSV with automatic retry on connection errors"""
    for attempt in range(max_retries):
        try:
            return pd.read_csv(url, **kwargs)
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 10 * (attempt + 1)
                print(f"    ⚠️ Connection error (attempt {attempt+1}/{max_retries}). Retrying in {wait}s...")
                print(f"       Error: {str(e)[:80]}")
                time.sleep(wait)
            else:
                print(f"    ❌ Failed after {max_retries} attempts")
                raise


# ==========================================
# MAIN PREPROCESSING PIPELINE
# ==========================================
def preprocess_split(split_name, split_file):
    """Full preprocessing pipeline for one split"""
    
    # Skip if already processed
    output_file = DATA_DIR / f"{split_name}.pt"
    if output_file.exists():
        file_size = output_file.stat().st_size / (1024*1024)
        print(f"\n  ✅ {split_name}.pt already exists ({file_size:.1f} MB) - SKIPPING!")
        data = torch.load(output_file, weights_only=False)
        return data['eeg'].numpy(), data['images'].numpy(), data['labels']
    
    print(f"\n{'='*60}")
    print(f"🔄 Processing {split_name} split: {split_file}")
    print(f"{'='*60}")
    
    url = f"hf://datasets/DavidVivancos/MindBigData2022_Imagenet_IN/{split_file}"
    
    # Count total rows
    print(f"\n  📊 Counting rows...")
    df_count = read_csv_with_retry(url, usecols=[0])
    total_rows = len(df_count)
    del df_count
    print(f"     Total rows: {total_rows}")
    
    # Process in batches
    all_eeg = []
    all_images = []
    all_labels = []
    all_valid = []
    
    num_batches = (total_rows + BATCH_SIZE - 1) // BATCH_SIZE
    
    for batch_idx in range(num_batches):
        start = batch_idx * BATCH_SIZE
        nrows = min(BATCH_SIZE, total_rows - start)
        
        print(f"\n  📦 Batch {batch_idx+1}/{num_batches} (rows {start} to {start+nrows-1})")
        
        # Load batch with retry
        print(f"    📥 Loading...")
        df_batch = read_csv_with_retry(url, skiprows=range(1, start+1), nrows=nrows)
        
        print(f"    🧠 Extracting EEG...")
        eeg = extract_eeg(df_batch)
        
        print(f"    🖼️  Extracting Images...")
        images = extract_images(df_batch)
        
        print(f"    🏷️  Extracting Labels...")
        labels = extract_labels(df_batch)
        
        print(f"    🔧 Bandpass filtering EEG (0.5-50 Hz)...")
        eeg = bandpass_filter(eeg, lowcut=0.5, highcut=50.0, fs=SAMPLING_RATE)
        
        print(f"    🔧 Removing artifacts...")
        valid_mask = remove_artifacts(eeg)
        
        print(f"    🔧 Normalizing EEG (z-score)...")
        eeg = normalize_eeg(eeg)
        
        print(f"    🔧 Normalizing images (0-1)...")
        images = images / 255.0
        
        all_eeg.append(eeg)
        all_images.append(images)
        all_labels.append(labels)
        all_valid.append(valid_mask)
        
        del df_batch
        print(f"    ✅ Batch {batch_idx+1} done! Valid: {valid_mask.sum()}/{len(valid_mask)}")
    
    # Combine all batches
    print(f"\n  📦 Combining all batches...")
    all_eeg = np.concatenate(all_eeg, axis=0)
    all_images = np.concatenate(all_images, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_valid = np.concatenate(all_valid, axis=0)
    
    all_eeg = all_eeg[all_valid]
    all_images = all_images[all_valid]
    all_labels = all_labels[all_valid]
    
    print(f"\n  📊 Final {split_name} data:")
    print(f"     EEG shape:    {all_eeg.shape}")
    print(f"     Images shape: {all_images.shape}")
    print(f"     Labels shape: {all_labels.shape}")
    print(f"     Valid samples: {all_valid.sum()}/{len(all_valid)}")
    
    print(f"\n  📊 EEG Stats (after preprocessing):")
    for ch_idx, ch in enumerate(EEG_CHANNELS):
        ch_data = all_eeg[:, ch_idx, :]
        print(f"     {ch}: mean={ch_data.mean():.4f}, std={ch_data.std():.4f}, "
              f"min={ch_data.min():.4f}, max={ch_data.max():.4f}")
    
    print(f"\n  📊 Image Stats (after preprocessing):")
    print(f"     Range: [{all_images.min():.4f}, {all_images.max():.4f}]")
    print(f"     Mean:  {all_images.mean():.4f}")
    
    # Save
    print(f"\n  💾 Saving to {DATA_DIR}...")
    torch.save({
        'eeg': torch.tensor(all_eeg, dtype=torch.float32),
        'images': torch.tensor(all_images, dtype=torch.float32),
        'labels': all_labels,
        'channels': EEG_CHANNELS,
        'sampling_rate': SAMPLING_RATE,
        'num_timepoints': NUM_TIMEPOINTS,
        'img_size': IMG_SIZE,
    }, output_file)
    
    file_size = output_file.stat().st_size / (1024*1024)
    print(f"     ✅ Saved: {split_name}.pt ({file_size:.1f} MB)")
    
    return all_eeg, all_images, all_labels


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    print("="*60)
    print("🚀 Phase 2: Data Preprocessing Pipeline")
    print("="*60)
    
    # Process train (will SKIP if already exists)
    train_eeg, train_images, train_labels = preprocess_split("train", "train.csv")
    
    # Process test (with retry logic)
    test_eeg, test_images, test_labels = preprocess_split("test", "test.csv")
    
    # Final summary
    print(f"\n{'='*60}")
    print("✅ PREPROCESSING COMPLETE!")
    print(f"{'='*60}")
    print(f"""
    📁 Saved files:
       data/processed/train.pt  → {len(train_labels)} samples
       data/processed/test.pt   → {len(test_labels)} samples
    
    🔧 Preprocessing applied:
       ✓ Bandpass filter (0.5-50 Hz)
       ✓ Artifact removal (z > 5.0)
       ✓ Z-score normalization (per channel)
       ✓ Image normalization (0-1)
    
    📌 Next Step: Phase 3 - EEG Encoder Training
    """)