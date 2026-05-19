# CognitiveCanvas 🧠→🖼️

**Reconstructing Visual Stimuli from EEG Signals using Latent Diffusion Models**

## Overview

CognitiveCanvas is an MTech Major Project that bridges neuroscience and generative AI. The system reconstructs images that a person was viewing based solely on their brainwave (EEG) signals, using a pipeline of EEG encoding, CLIP alignment, and Stable Diffusion.

### Pipeline
```
EEG Signal (5ch × 384) → EEG Encoder (CNN+Transformer) → CLIP Space (512-dim) → Stable Diffusion → Reconstructed Image (512×512)
```

### Key Features
- 🧠 **EEG Signal Processing**: Bandpass filtering, artifact removal, z-score normalization
- 🤖 **EEG Encoder**: Custom CNN + Transformer architecture (1.1M params)
- 🔗 **CLIP Alignment**: Contrastive learning to align EEG → CLIP embedding space
- 🎨 **Image Generation**: Latent Diffusion Model (Stable Diffusion) for reconstruction
- 📊 **Comprehensive Evaluation**: SSIM, PSNR, FID, LPIPS, CLIP similarity

## Project Structure

```
CognitiveCanvas/
├── data/
│   ├── processed/
│   │   ├── train.pt                    # 10,821 preprocessed train samples (2.8 GB)
│   │   ├── test.pt                     # 2,939 preprocessed test samples (778 MB)
│   │   ├── clip_embeddings_train.pt    # Pre-extracted CLIP embeddings (train)
│   │   └── clip_embeddings_test.pt     # Pre-extracted CLIP embeddings (test)
│   └── raw/                            # Raw data (downloaded from HuggingFace)
├── src/
│   ├── __init__.py
│   └── models/
│       ├── __init__.py
│       ├── eeg_encoder.py              # EEG Encoder (CNN + Transformer + Projection)
│       └── clip_alignment.py           # CLIP contrastive loss + projection head
├── scripts/
│   ├── preprocess.py                   # Phase 2: Data preprocessing pipeline
│   ├── visualize_data.py               # Data visualization (10 plots)
│   ├── train_eeg_encoder.py            # Training V1 (baseline)
│   └── train_eeg_encoder_v2.py         # Training V2 (anti-overfitting)
├── outputs/
│   ├── checkpoints/                    # V1 model checkpoints
│   ├── checkpoints_v2/                 # V2 model checkpoints (best, final)
│   ├── logs/                           # Training logs (loss/accuracy curves)
│   └── visualizations/                 # 10 data visualization plots
├── requirements.txt
└── README.md
```

## Dataset

### MindBigData 2022 ImageNet (IN)
- **Source**: [HuggingFace - DavidVivancos/MindBigData2022_Imagenet_IN](https://huggingface.co/datasets/DavidVivancos/MindBigData2022_Imagenet_IN)
- **Device**: Emotiv EPOC+ (consumer-grade EEG headset)
- **Task**: Subject views ImageNet images while EEG is recorded

| Property | Value |
|----------|-------|
| Total Samples | 14,007 (→ 13,760 after artifact removal) |
| Train Samples | 10,821 |
| Test Samples | 2,939 |
| EEG Channels | 5 (AF3, AF4, T7, T8, PZ) |
| Sampling Rate | 128 Hz |
| Duration | 3.0 seconds per trial |
| Timepoints | 384 per channel |
| Image Size | 150 × 150 RGB |
| Categories | 569 unique ImageNet synsets |
| Samples/Category | ~19 (mean), range 6–35 |

### Data Shapes
```
EEG:    (N, 5, 384)        → N samples × 5 channels × 384 timepoints
Images: (N, 3, 150, 150)   → N samples × RGB × 150 × 150 pixels
```

## Installation & Setup

### 1. Clone Repository

```bash
git clone <your-repo-url>
cd CognitiveCanvas
```

### 2. Create Virtual Environment

```bash
python -m venv venv
.\venv\Scripts\activate       # Windows PowerShell
# or
source venv/bin/activate      # Linux/Mac
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Regenerate Large Files (First Run Only)

After cloning, you'll need to regenerate the data and models:

```bash
# Option A: Full pipeline (downloads dataset, preprocesses, trains)
python scripts/preprocess.py              # Downloads MindBigData from HuggingFace (~3.6GB)
python scripts/train_eeg_encoder_v3.py    # Trains EEG encoder (~30 min on GPU)
python scripts/generate_images.py         # Generates outputs

# Option B: Quick demo (uses pre-generated outputs only)
streamlit run streamlit_app.py            # View the UI with existing evaluation results
```

### Required Packages
- `torch` (PyTorch) — GPU recommended
- `numpy`, `scipy`, `pandas`
- `matplotlib`, `seaborn`, `plotly`
- `diffusers`, `transformers`, `accelerate`
- `streamlit` (for the UI)
- `clip` (from OpenAI GitHub)

## Architecture

### System Architecture (Two Phases)

```
╔══════════════════════════════════════════════════════════╗
║  PHASE 1: TRAINING (Alignment)                          ║
║                                                          ║
║  Raw EEG ──→ EEG Encoder ──→ EEG Embedding ─┐           ║
║                                               ├→ Contrastive Loss
║  Image ──→ CLIP Encoder ──→ Image Embedding ─┘           ║
╠══════════════════════════════════════════════════════════╣
║  PHASE 2: INFERENCE (Generation)                         ║
║                                                          ║
║  New EEG ──→ Trained Encoder ──→ EEG Embedding           ║
║                  + Random Noise                          ║
║                      ↓                                   ║
║              Latent Diffusion (U-Net + VAE)              ║
║                      ↓                                   ║
║              Reconstructed Image (512×512)               ║
╚══════════════════════════════════════════════════════════╝
```

### EEG Encoder Architecture
```
Input: (batch, 5, 384)
    ↓
Temporal CNN (4 conv blocks + MaxPool)
    ↓  (batch, d_model, 24)
Positional Encoding (sinusoidal)
    ↓
CLS Token prepend
    ↓
Transformer Encoder (N layers, multi-head attention)
    ↓  (batch, d_model)
Projection Head (Linear → GELU → Linear)
    ↓
L2 Normalize
    ↓
Output: (batch, 512) — CLIP-aligned embedding
```

| Config | V1 (Baseline) | V2 (Regularized) |
|--------|--------------|-------------------|
| d_model | 256 | 128 |
| Heads | 8 | 4 |
| Transformer Layers | 4 | 2 |
| Dropout | 0.1 | 0.4 |
| Parameters | 3.8M | ~1.1M |
| Batch Size | 64 | 128 |
| Learning Rate | 3e-4 | 1e-4 |
| Weight Decay | 0.01 | 0.05 |
| Data Augmentation | ❌ | ✅ (5 types) |
| Early Stopping | ❌ | ✅ (patience=30) |

### CLIP Alignment
- **Loss**: InfoNCE / CLIP-style contrastive loss
- **Temperature**: Learnable (initialized at 0.07)
- **Strategy**: Symmetric (EEG→Image + Image→EEG)

## Usage

### Phase 1: Data Preprocessing
```bash
python scripts/preprocess.py
```
- Downloads MindBigData 2022 from HuggingFace
- Applies bandpass filter (0.5–50 Hz)
- Removes artifacts (z-score threshold > 5.0)
- Z-score normalizes EEG per channel
- Normalizes images to [0, 1]
- Saves `train.pt` and `test.pt`

### Phase 2: Data Visualization
```bash
python scripts/visualize_data.py
```
Generates 10 plots in `outputs/visualizations/`:

| Plot | Description |
|------|-------------|
| 01_sample_images.png | 4×4 grid of dataset images |
| 02_eeg_waveforms.png | EEG signals + corresponding images |
| 03_frequency_spectrum.png | PSD + frequency band power |
| 04_channel_correlation.png | Inter-channel correlation heatmap |
| 05_amplitude_distribution.png | EEG amplitude histograms per channel |
| 06_image_statistics.png | RGB distribution + average image |
| 07_label_distribution.png | Category distribution (569 classes) |
| 08_spectrogram.png | Time-frequency spectrogram |
| 09_train_test_comparison.png | Train vs test distribution check |
| 10_dataset_summary.png | Dataset summary card |

### Phase 3: Train EEG Encoder
```bash
# V1 (baseline — overfits)
python scripts/train_eeg_encoder.py

# V2 (regularized — recommended)
python scripts/train_eeg_encoder_v2.py
```

### Phase 4: Stable Diffusion Integration (Upcoming)
```bash
# Coming soon
python scripts/generate_images.py
```

### Phase 5: Streamlit Demo UI
```bash
streamlit run streamlit_app.py
```
This opens a web dashboard to browse the generated retrieval, hybrid, and diffusion images, along with the evaluation metrics.

## Preprocessing Pipeline

```
Raw EEG (14,007 samples)
    ↓
Bandpass Filter (0.5–50 Hz, 4th order Butterworth)
    ↓
Artifact Removal (z-score > 5.0 → remove sample)
    ↓  247 samples removed (1.8%)
Z-score Normalization (per channel, mean=0, std=1)
    ↓
Image Normalization (0–1)
    ↓
13,760 clean samples (train: 10,821 + test: 2,939)
```

## Training Results

### V1 (Baseline — Overfitting)
```
Best Val Loss:    4.0908 (epoch 8)
Final Train Acc:  98.8%
Final Val Acc:    2.7%
Gap:              96.1%  ← Severe overfitting
```

### V2 (Regularized — In Progress)
- Smaller model (1.1M vs 3.8M params)
- 5 types of EEG data augmentation
- Higher dropout (0.4), weight decay (0.05)
- Early stopping (patience=30)
- Expected: 8–15% val accuracy (8-19x better than random)

## Module Progress

| # | Module | Status | Details |
|---|--------|--------|---------|
| 1 | Data Preprocessing | ✅ Complete | Bandpass, artifacts, normalization |
| 2 | EEG Feature Encoder | ✅ Complete | CNN + Transformer → 512-dim |
| 3 | CLIP Alignment | 🔄 Training | Contrastive loss, V2 running |
| 4 | Stable Diffusion | 📋 Upcoming | Image generation from EEG embeddings |
| 5 | Evaluation & Metrics | 📋 Upcoming | SSIM, FID, CLIP similarity |

**Overall Progress: ~40%**

## Hardware Used

| Component | Specification |
|-----------|--------------|
| Laptop | Windows |
| GPU | CPU-based training (no CUDA) |
| RAM | 16 GB |
| Storage | ~4 GB for processed data |

## Key Technologies

| Technology | Purpose |
|------------|---------|
| **PyTorch** | Deep learning framework |
| **OpenCLIP** | Pre-trained CLIP model (ViT-B-32) |
| **SciPy** | Bandpass filtering (Butterworth) |
| **Matplotlib** | Data visualization |
| **HuggingFace Hub** | Dataset download |
| **Stable Diffusion** | Image generation (upcoming) |

## Excluded Files (GitHub Repository Size Optimization)

The following large files are **excluded** from the repository via `.gitignore` to keep repo size under 2GB:

| Excluded Item | Size | Regeneration Command |
|---------------|------|----------------------|
| `models/stable_diffusion_v1_5/` | ~4 GB | Automatic on first `generate_images.py` run |
| `data/processed/*.pt` (train/test tensors) | ~3.6 GB | `python scripts/preprocess.py` |
| `data/processed/*.h5` | ~1 GB | Same as above |
| `outputs/checkpoints_v*/` (all epochs) | ~500 MB | `python scripts/train_eeg_encoder_v*.py` |
| `outputs/logs/` | ~50 MB | Generated during training |
| `outputs/generated_images/` (raw samples) | ~200 MB | `python scripts/generate_images.py` |

**Kept in repo** (presentation materials for documentation):
- `outputs/evaluation/generation_metrics.json` — FID/CLIP scores
- `outputs/generated_images_improved/*/presentation_pack*.png` — Best/worst case samples
- `outputs/generated_images_improved/*/presentation_pack_summary.json` — Analysis summary

### First-Time Setup (After Cloning)

Run the cleanup script if you previously committed large files:
```bash
python cleanup_for_github.py   # Removes large artifacts from git cache
git add .
git commit -m "Cleanup: Remove large artifacts"
```

Then regenerate as needed:
```bash
python scripts/preprocess.py              # ~5 min, downloads dataset
python scripts/train_eeg_encoder_v3.py    # ~30 min, trains encoder
python scripts/generate_images.py         # ~10 min, generates outputs
```

## Research References

1. Rombach et al. (2022) — *"High-Resolution Image Synthesis with Latent Diffusion Models"*
2. Radford et al. (2021) — *"Learning Transferable Visual Models From Natural Language Supervision"* (CLIP)
3. Lawhern et al. (2018) — *"EEGNet: A Compact CNN for EEG-based BCIs"*
4. Takagi & Nishimoto (2023) — *"High-resolution image reconstruction from human brain activity"*
5. Vivancos, D. — *"MindBigData 2022 ImageNet"* dataset

## License

MIT License

## Citation

```bibtex
@mastersthesis{cognitivecanvas2026,
  title={CognitiveCanvas: Reconstructing Visual Stimuli from EEG Signals using Latent Diffusion Models},
  author={Kashif},
  year={2026},
  school={Your University}
}
```

---

**Status**: 🚧 Active Development (~40% complete) | **Last Updated**: February 9, 2026
