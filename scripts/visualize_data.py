"""
Data Visualization - Preprocessed MindBigData 2022
Generates plots for PPT and understanding the data
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import welch

# ==========================================
# CONFIG
# ==========================================
DATA_DIR = Path("data/processed")
VIS_DIR = Path("outputs/visualizations")
VIS_DIR.mkdir(parents=True, exist_ok=True)

EEG_CHANNELS = ['AF3', 'AF4', 'T7', 'T8', 'PZ']
SAMPLING_RATE = 128


def load_data():
    """Load preprocessed data"""
    print("Loading preprocessed data...")
    train = torch.load(DATA_DIR / "train.pt", weights_only=False)
    test = torch.load(DATA_DIR / "test.pt", weights_only=False)
    print(f"   Train: EEG {train['eeg'].shape}, Images {train['images'].shape}")
    print(f"   Test:  EEG {test['eeg'].shape}, Images {test['images'].shape}")
    return train, test


# ==========================================
# 1. SAMPLE IMAGES FROM DATASET
# ==========================================
def plot_sample_images(train_data, n=16):
    """Show grid of sample images from the dataset"""
    print("\n Plotting sample images...")
    
    images = train_data['images'].numpy()
    labels = train_data['labels']
    
    # Pick random samples
    np.random.seed(42)
    indices = np.random.choice(len(images), n, replace=False)
    
    rows = 4
    cols = n // rows
    fig, axes = plt.subplots(rows, cols, figsize=(16, 16))
    fig.suptitle('Sample Images from MindBigData 2022 ImageNet', fontsize=18, fontweight='bold')
    
    for i, idx in enumerate(indices):
        ax = axes[i // cols, i % cols]
        # Convert (3, 150, 150) → (150, 150, 3)
        img = images[idx].transpose(1, 2, 0)
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.set_title(f"#{idx}\n{labels[idx]}", fontsize=9)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(VIS_DIR / "01_sample_images.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: 01_sample_images.png")


# ==========================================
# 2. EEG SIGNALS - RAW WAVEFORMS
# ==========================================
def plot_eeg_waveforms(train_data, n_samples=3):
    """Plot EEG waveforms for multiple samples"""
    print("\n Plotting EEG waveforms...")
    
    eeg = train_data['eeg'].numpy()
    labels = train_data['labels']
    images = train_data['images'].numpy()
    
    np.random.seed(42)
    indices = np.random.choice(len(eeg), n_samples, replace=False)
    
    fig, axes = plt.subplots(n_samples, 2, figsize=(18, 4 * n_samples),
                              gridspec_kw={'width_ratios': [3, 1]})
    fig.suptitle('EEG Signals & Corresponding Images', fontsize=18, fontweight='bold')
    
    time_axis = np.arange(384) / SAMPLING_RATE  # seconds
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    for i, idx in enumerate(indices):
        # EEG plot
        ax_eeg = axes[i, 0] if n_samples > 1 else axes[0]
        for ch_idx, ch in enumerate(EEG_CHANNELS):
            offset = ch_idx * 4  # Offset for visibility
            ax_eeg.plot(time_axis, eeg[idx, ch_idx, :] + offset, 
                       color=colors[ch_idx], linewidth=0.8, label=ch)
        
        ax_eeg.set_xlabel('Time (seconds)', fontsize=11)
        ax_eeg.set_ylabel('Amplitude (z-scored) + offset', fontsize=11)
        ax_eeg.set_title(f'Sample #{idx} | Label: {labels[idx]}', fontsize=12)
        ax_eeg.legend(loc='upper right', fontsize=9)
        ax_eeg.set_xlim([0, 3])
        ax_eeg.grid(True, alpha=0.3)
        
        # Corresponding image
        ax_img = axes[i, 1] if n_samples > 1 else axes[1]
        img = images[idx].transpose(1, 2, 0)
        img = np.clip(img, 0, 1)
        ax_img.imshow(img)
        ax_img.set_title(f'Target Image', fontsize=12)
        ax_img.axis('off')
    
    plt.tight_layout()
    plt.savefig(VIS_DIR / "02_eeg_waveforms.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: 02_eeg_waveforms.png")


# ==========================================
# 3. EEG FREQUENCY SPECTRUM (PSD)
# ==========================================
def plot_frequency_spectrum(train_data, n_samples=100):
    """Plot Power Spectral Density of EEG channels"""
    print("\n Plotting frequency spectrum (PSD)...")
    
    eeg = train_data['eeg'].numpy()
    
    # Average PSD over multiple samples
    np.random.seed(42)
    indices = np.random.choice(len(eeg), min(n_samples, len(eeg)), replace=False)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('EEG Power Spectral Density (PSD)', fontsize=18, fontweight='bold')
    
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    # Per-channel PSD
    ax = axes[0]
    for ch_idx, ch in enumerate(EEG_CHANNELS):
        all_psd = []
        for idx in indices:
            freqs, psd = welch(eeg[idx, ch_idx, :], fs=SAMPLING_RATE, nperseg=128)
            all_psd.append(psd)
        avg_psd = np.mean(all_psd, axis=0)
        ax.semilogy(freqs, avg_psd, color=colors[ch_idx], linewidth=2, label=ch)
    
    ax.set_xlabel('Frequency (Hz)', fontsize=12)
    ax.set_ylabel('Power Spectral Density (log)', fontsize=12)
    ax.set_title('Average PSD per Channel', fontsize=14)
    ax.legend(fontsize=11)
    ax.set_xlim([0, 50])
    ax.grid(True, alpha=0.3)
    
    # Add brain wave band annotations
    bands = {
        'Delta\n(0.5-4 Hz)': (0.5, 4, '#e74c3c'),
        'Theta\n(4-8 Hz)': (4, 8, '#f39c12'),
        'Alpha\n(8-13 Hz)': (8, 13, '#2ecc71'),
        'Beta\n(13-30 Hz)': (13, 30, '#3498db'),
        'Gamma\n(30-50 Hz)': (30, 50, '#9b59b6'),
    }
    
    ax2 = axes[1]
    # Band power comparison
    band_powers = {band: [] for band in bands}
    for ch_idx, ch in enumerate(EEG_CHANNELS):
        all_psd = []
        for idx in indices:
            freqs, psd = welch(eeg[idx, ch_idx, :], fs=SAMPLING_RATE, nperseg=128)
            all_psd.append(psd)
        avg_psd = np.mean(all_psd, axis=0)
        
        for band_name, (low, high, color) in bands.items():
            mask = (freqs >= low) & (freqs <= high)
            band_powers[band_name].append(np.mean(avg_psd[mask]))
    
    x = np.arange(len(EEG_CHANNELS))
    width = 0.15
    for i, (band_name, (low, high, color)) in enumerate(bands.items()):
        ax2.bar(x + i * width, band_powers[band_name], width, 
                label=band_name.replace('\n', ' '), color=color, alpha=0.8)
    
    ax2.set_xlabel('EEG Channel', fontsize=12)
    ax2.set_ylabel('Average Band Power', fontsize=12)
    ax2.set_title('Power by Frequency Band per Channel', fontsize=14)
    ax2.set_xticks(x + width * 2)
    ax2.set_xticklabels(EEG_CHANNELS)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(VIS_DIR / "03_frequency_spectrum.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: 03_frequency_spectrum.png")


# ==========================================
# 4. EEG CHANNEL CORRELATION HEATMAP
# ==========================================
def plot_channel_correlation(train_data, n_samples=500):
    """Plot correlation between EEG channels"""
    print("\n Plotting channel correlation...")
    
    eeg = train_data['eeg'].numpy()
    
    np.random.seed(42)
    indices = np.random.choice(len(eeg), min(n_samples, len(eeg)), replace=False)
    
    # Flatten each channel across samples and timepoints
    n_ch = len(EEG_CHANNELS)
    corr_matrix = np.zeros((n_ch, n_ch))
    
    for i in range(n_ch):
        for j in range(n_ch):
            ch_i = eeg[indices, i, :].flatten()
            ch_j = eeg[indices, j, :].flatten()
            corr_matrix[i, j] = np.corrcoef(ch_i, ch_j)[0, 1]
    
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    
    # Add text annotations
    for i in range(n_ch):
        for j in range(n_ch):
            ax.text(j, i, f'{corr_matrix[i,j]:.3f}', ha='center', va='center', 
                   fontsize=14, fontweight='bold',
                   color='white' if abs(corr_matrix[i,j]) > 0.5 else 'black')
    
    ax.set_xticks(range(n_ch))
    ax.set_yticks(range(n_ch))
    ax.set_xticklabels(EEG_CHANNELS, fontsize=13)
    ax.set_yticklabels(EEG_CHANNELS, fontsize=13)
    ax.set_title('EEG Channel Correlation Matrix', fontsize=16, fontweight='bold')
    
    plt.colorbar(im, ax=ax, label='Pearson Correlation')
    plt.tight_layout()
    plt.savefig(VIS_DIR / "04_channel_correlation.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: 04_channel_correlation.png")


# ==========================================
# 5. EEG AMPLITUDE DISTRIBUTION
# ==========================================
def plot_amplitude_distribution(train_data):
    """Plot distribution of EEG amplitudes per channel"""
    print("\n Plotting amplitude distributions...")
    
    eeg = train_data['eeg'].numpy()
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle('EEG Amplitude Distribution per Channel (after Z-score)', 
                 fontsize=16, fontweight='bold')
    
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    for ch_idx, (ch, ax) in enumerate(zip(EEG_CHANNELS, axes)):
        data = eeg[:, ch_idx, :].flatten()
        ax.hist(data, bins=100, color=colors[ch_idx], alpha=0.7, edgecolor='black', linewidth=0.3)
        ax.set_title(f'{ch}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Amplitude', fontsize=10)
        ax.set_ylabel('Count', fontsize=10)
        ax.axvline(0, color='black', linestyle='--', linewidth=1)
        
        # Stats
        ax.text(0.95, 0.95, f'μ={data.mean():.2f}\nσ={data.std():.2f}',
                transform=ax.transAxes, va='top', ha='right', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(VIS_DIR / "05_amplitude_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: 05_amplitude_distribution.png")


# ==========================================
# 6. IMAGE COLOR DISTRIBUTION
# ==========================================
def plot_image_stats(train_data):
    """Plot image pixel distribution and average image"""
    print("\n Plotting image statistics...")
    
    images = train_data['images'].numpy()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Image Statistics', fontsize=16, fontweight='bold')
    
    # RGB histogram
    ax = axes[0]
    colors_rgb = ['red', 'green', 'blue']
    for c_idx, (c_name, c_color) in enumerate(zip(['Red', 'Green', 'Blue'], colors_rgb)):
        data = images[:, c_idx, :, :].flatten()
        ax.hist(data, bins=50, color=c_color, alpha=0.5, label=c_name, edgecolor='black', linewidth=0.3)
    ax.set_title('Pixel Value Distribution (RGB)', fontsize=13)
    ax.set_xlabel('Pixel Value (0-1)', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.legend(fontsize=11)
    
    # Average image
    ax = axes[1]
    avg_img = images.mean(axis=0).transpose(1, 2, 0)
    avg_img = np.clip(avg_img, 0, 1)
    ax.imshow(avg_img)
    ax.set_title(f'Average Image (n={len(images)})', fontsize=13)
    ax.axis('off')
    
    # Std image
    ax = axes[2]
    std_img = images.std(axis=0).transpose(1, 2, 0)
    std_img = std_img / std_img.max()  # Normalize for display
    ax.imshow(std_img)
    ax.set_title('Pixel Std Deviation (normalized)', fontsize=13)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(VIS_DIR / "06_image_statistics.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: 06_image_statistics.png")


# ==========================================
# 7. LABEL / CATEGORY DISTRIBUTION
# ==========================================
def plot_label_distribution(train_data):
    """Plot distribution of categories"""
    print("\n  Plotting label distribution...")
    
    labels = train_data['labels']
    
    # Count unique labels
    unique, counts = np.unique(labels, return_counts=True)
    
    # Sort by count
    sorted_idx = np.argsort(-counts)
    unique = unique[sorted_idx]
    counts = counts[sorted_idx]
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle('Category / Label Distribution', fontsize=16, fontweight='bold')
    
    # Top 20 categories
    ax = axes[0]
    top_n = min(20, len(unique))
    ax.barh(range(top_n), counts[:top_n], color='#3498db', edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([str(u)[:20] for u in unique[:top_n]], fontsize=9)
    ax.set_xlabel('Number of Samples', fontsize=11)
    ax.set_title(f'Top {top_n} Categories', fontsize=13)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # Overall distribution
    ax = axes[1]
    ax.hist(counts, bins=30, color='#2ecc71', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Samples per Category', fontsize=11)
    ax.set_ylabel('Number of Categories', fontsize=11)
    ax.set_title(f'Category Size Distribution\n({len(unique)} unique categories)', fontsize=13)
    ax.grid(True, alpha=0.3)
    
    # Stats text
    ax.text(0.95, 0.95, f'Total categories: {len(unique)}\n'
            f'Max samples: {counts.max()}\nMin samples: {counts.min()}\n'
            f'Mean: {counts.mean():.1f}\nMedian: {np.median(counts):.1f}',
            transform=ax.transAxes, va='top', ha='right', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(VIS_DIR / "07_label_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: 07_label_distribution.png")


# ==========================================
# 8. EEG SPECTROGRAM (TIME-FREQUENCY)
# ==========================================
def plot_spectrogram(train_data, sample_idx=0):
    """Plot spectrogram for one sample across all channels"""
    print("\n Plotting EEG spectrogram...")
    
    eeg = train_data['eeg'].numpy()
    labels = train_data['labels']
    images = train_data['images'].numpy()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'EEG Spectrogram - Sample #{sample_idx} | Label: {labels[sample_idx]}', 
                 fontsize=16, fontweight='bold')
    
    for ch_idx, ch in enumerate(EEG_CHANNELS):
        ax = axes[ch_idx // 3, ch_idx % 3]
        ax.specgram(eeg[sample_idx, ch_idx, :], NFFT=64, Fs=SAMPLING_RATE, 
                    noverlap=32, cmap='viridis')
        ax.set_title(f'{ch}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Time (s)', fontsize=10)
        ax.set_ylabel('Frequency (Hz)', fontsize=10)
        ax.set_ylim([0, 50])
    
    # Show corresponding image
    ax = axes[1, 2]
    img = images[sample_idx].transpose(1, 2, 0)
    img = np.clip(img, 0, 1)
    ax.imshow(img)
    ax.set_title('Target Image', fontsize=13, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(VIS_DIR / "08_spectrogram.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: 08_spectrogram.png")


# ==========================================
# 9. TRAIN vs TEST COMPARISON
# ==========================================
def plot_train_test_comparison(train_data, test_data):
    """Compare train and test distributions"""
    print("\n Plotting train vs test comparison...")
    
    train_eeg = train_data['eeg'].numpy()
    test_eeg = test_data['eeg'].numpy()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Train vs Test Distribution Comparison', fontsize=16, fontweight='bold')
    
    # EEG amplitude comparison
    ax = axes[0]
    ax.hist(train_eeg.flatten(), bins=100, alpha=0.5, color='#3498db', label=f'Train (n={len(train_eeg)})', density=True)
    ax.hist(test_eeg.flatten(), bins=100, alpha=0.5, color='#e74c3c', label=f'Test (n={len(test_eeg)})', density=True)
    ax.set_title('EEG Amplitude Distribution', fontsize=13)
    ax.set_xlabel('Amplitude', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.legend(fontsize=11)
    
    # Per-channel mean comparison
    ax = axes[1]
    train_means = [train_eeg[:, i, :].std() for i in range(5)]
    test_means = [test_eeg[:, i, :].std() for i in range(5)]
    x = np.arange(5)
    ax.bar(x - 0.2, train_means, 0.4, label='Train', color='#3498db')
    ax.bar(x + 0.2, test_means, 0.4, label='Test', color='#e74c3c')
    ax.set_xticks(x)
    ax.set_xticklabels(EEG_CHANNELS)
    ax.set_title('EEG Std per Channel', fontsize=13)
    ax.set_ylabel('Standard Deviation', fontsize=11)
    ax.legend(fontsize=11)
    
    # Image mean comparison
    ax = axes[2]
    train_img = train_data['images'].numpy()
    test_img = test_data['images'].numpy()
    ax.hist(train_img.mean(axis=(1, 2, 3)), bins=50, alpha=0.5, color='#3498db', label='Train', density=True)
    ax.hist(test_img.mean(axis=(1, 2, 3)), bins=50, alpha=0.5, color='#e74c3c', label='Test', density=True)
    ax.set_title('Image Mean Brightness', fontsize=13)
    ax.set_xlabel('Mean Pixel Value', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(VIS_DIR / "09_train_test_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: 09_train_test_comparison.png")


# ==========================================
# 10. DATASET SUMMARY CARD
# ==========================================
def plot_summary_card(train_data, test_data):
    """Create a visual summary card for PPT"""
    print("\n📋 Creating dataset summary card...")
    
    train_eeg = train_data['eeg'].numpy()
    test_eeg = test_data['eeg'].numpy()
    
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    
    summary_text = f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║          MindBigData 2022 ImageNet (IN) Dataset             ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  📊 Dataset Size                                             ║
    ║     Total Size:        3.66 GB                               ║
    ║     Train Samples:     {train_eeg.shape[0]:,} (after artifact removal)     ║
    ║     Test Samples:      {test_eeg.shape[0]:,} (after artifact removal)      ║
    ║                                                              ║
    ║  🧠 EEG Data                                                 ║
    ║     Channels:          5 (AF3, AF4, T7, T8, PZ)              ║
    ║     Timepoints:        384 per channel                       ║
    ║     Duration:          3.0 seconds                           ║
    ║     Sampling Rate:     128 Hz                                ║
    ║     Device:            Emotiv EPOC+                          ║
    ║     Shape:             ({train_eeg.shape[0]}, 5, 384)                      ║
    ║                                                              ║
    ║  🖼️  Image Data                                               ║
    ║     Resolution:        150 × 150 pixels (RGB)                ║
    ║     Shape:             ({train_eeg.shape[0]}, 3, 150, 150)                 ║
    ║                                                              ║
    ║  🔧 Preprocessing Applied                                    ║
    ║     ✓ Bandpass Filter (0.5-50 Hz)                            ║
    ║     ✓ Artifact Removal (z > 5.0)                             ║
    ║     ✓ Z-score Normalization                                  ║
    ║     ✓ Image Normalization (0-1)                              ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    
    ax.text(0.5, 0.5, summary_text, transform=ax.transAxes,
            fontsize=12, fontfamily='monospace',
            verticalalignment='center', horizontalalignment='center',
            bbox=dict(boxstyle='round,pad=1', facecolor='#f0f4f8', edgecolor='#2c3e50', linewidth=2))
    
    plt.savefig(VIS_DIR / "10_dataset_summary.png", dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close()
    print(f"   ✅ Saved: 10_dataset_summary.png")


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    print("="*60)
    print("📊 Data Visualization - MindBigData 2022")
    print("="*60)
    
    # Load data
    train_data, test_data = load_data()
    
    # Generate all visualizations
    plot_sample_images(train_data)
    plot_eeg_waveforms(train_data)
    plot_frequency_spectrum(train_data)
    plot_channel_correlation(train_data)
    plot_amplitude_distribution(train_data)
    plot_image_stats(train_data)
    plot_label_distribution(train_data)
    plot_spectrogram(train_data)
    plot_train_test_comparison(train_data, test_data)
    plot_summary_card(train_data, test_data)
    
    print(f"\n{'='*60}")
    print(f"✅ ALL VISUALIZATIONS SAVED!")
    print(f"{'='*60}")
    print(f"""
    📁 Output folder: {VIS_DIR}/
    
    01_sample_images.png          → 16 sample images grid
    02_eeg_waveforms.png          → EEG signals + target images
    03_frequency_spectrum.png     → PSD & frequency band power
    04_channel_correlation.png    → Channel correlation heatmap
    05_amplitude_distribution.png → EEG amplitude histograms
    06_image_statistics.png       → RGB distribution + avg image
    07_label_distribution.png     → Category distribution
    08_spectrogram.png            → Time-frequency spectrogram
    09_train_test_comparison.png  → Train vs Test distributions
    10_dataset_summary.png        → Dataset summary card
    
    📌 Use these in your PPT!
    """)