# CognitiveCanvas 🧠→🖼️

**Reconstructing Visual Stimuli from EEG Signals using Latent Diffusion Models**

## Overview

CognitiveCanvas is an MTech-level research project that bridges the gap between neuroscience and generative AI. The goal is to reconstruct images that a person is viewing based solely on their brainwave (EEG) signals.

### Key Features
- 🧠 **EEG Signal Processing**: Advanced preprocessing pipeline for noisy brain signals
- 🤖 **Deep Learning**: Custom EEGNet encoder architecture
- 🎨 **Generative AI**: Latent Diffusion Models for image reconstruction
- 🔗 **CLIP Alignment**: Contrastive learning to bridge modalities
- 📊 **Comprehensive Evaluation**: FID, IS, CLIP similarity metrics

## Project Structure

```
CognitiveCanvas/
├── data/                   # Dataset storage
│   ├── raw/               # Raw EEG and image data
│   ├── processed/         # Preprocessed data
│   ├── embeddings/        # CLIP embeddings
│   └── generated/         # Generated images
├── src/                   # Source code
│   ├── preprocessing/     # EEG preprocessing
│   ├── models/           # Neural network models
│   │   ├── encoders/     # EEG encoders
│   │   └── decoders/     # Image decoders
│   ├── training/         # Training scripts
│   ├── evaluation/       # Evaluation metrics
│   └── utils/            # Utilities
├── notebooks/            # Jupyter notebooks
├── configs/              # Configuration files
├── checkpoints/          # Model checkpoints
├── results/              # Results and visualizations
└── tests/                # Unit tests
```

## Installation

### 1. Create Virtual Environment

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Dataset

Download one of the following EEG-Visual datasets:
- **MindBigData**: [http://www.mindbigdata.com/](http://www.mindbigdata.com/)
- **THINGS-EEG**: [https://osf.io/3jk45/](https://osf.io/3jk45/)
- **ImageNet-EEG**: Custom collected data

Place raw data in `data/raw/`

## Quick Start

### Phase 1: Data Preprocessing

```bash
python src/preprocessing/preprocess_eeg.py --config configs/config.yaml
```

### Phase 2: Train EEG Encoder

```bash
python src/training/train_encoder.py --config configs/config.yaml
```

### Phase 3: Train Image Decoder

```bash
python src/training/train_decoder.py --config configs/config.yaml
```

### Phase 4: Generate Images

```bash
python src/evaluation/generate_images.py --checkpoint checkpoints/best_model.pt
```

## Development Roadmap

### ✅ Phase 1: Baseline (Months 1-2)
- [x] Project setup
- [ ] Dataset acquisition and exploration
- [ ] EEG preprocessing pipeline
- [ ] Simple classification baseline (10 categories)

### 🔄 Phase 2: EEG Encoder (Months 3-4)
- [ ] EEGNet implementation
- [ ] CLIP embedding extraction
- [ ] Contrastive learning training
- [ ] Encoder evaluation

### 📋 Phase 3: Image Generation (Months 5-7)
- [ ] Stable Diffusion integration
- [ ] EEG-conditioned generation
- [ ] Fine-tuning and optimization
- [ ] Quality evaluation (FID, IS)

### 🎯 Phase 4: Refinement (Months 8-9)
- [ ] Subject-specific adaptation
- [ ] Ablation studies
- [ ] Comparison with baselines
- [ ] Thesis writing

## Key Technologies

- **PyTorch**: Deep learning framework
- **Diffusers**: Stable Diffusion implementation
- **MNE-Python**: EEG signal processing
- **CLIP**: Multimodal embeddings
- **WandB**: Experiment tracking

## Research Papers

Key references for this project:

1. **Stable Diffusion**: Rombach et al. (2022) - "High-Resolution Image Synthesis with Latent Diffusion Models"
2. **EEGNet**: Lawhern et al. (2018) - "EEGNet: A Compact Convolutional Neural Network for EEG-based BCIs"
3. **CLIP**: Radford et al. (2021) - "Learning Transferable Visual Models From Natural Language Supervision"
4. **Brain2Image**: Takagi & Nishimoto (2023) - "High-resolution image reconstruction with latent diffusion models from human brain activity"

## Hardware Requirements

### Minimum
- GPU: NVIDIA GTX 1660 Ti (6GB VRAM)
- RAM: 16GB
- Storage: 50GB

### Recommended
- GPU: NVIDIA RTX 3090 (24GB VRAM)
- RAM: 32GB
- Storage: 100GB SSD

## Dataset Information

### Expected Data Format

```
data/raw/
├── subject_01/
│   ├── eeg/
│   │   ├── trial_001.fif
│   │   ├── trial_002.fif
│   │   └── ...
│   └── images/
│       ├── trial_001.png
│       ├── trial_002.png
│       └── ...
└── subject_02/
    └── ...
```

### EEG Specifications
- **Channels**: 14-64 channels (more is better)
- **Sampling Rate**: 128-512 Hz
- **Epoch Length**: 0.5-2 seconds
- **Subjects**: 5+ subjects minimum

## Evaluation Metrics

- **FID (Fréchet Inception Distance)**: Lower is better
- **Inception Score (IS)**: Higher is better
- **CLIP Similarity**: Semantic similarity with target
- **SSIM**: Structural similarity
- **Human Evaluation**: Subjective quality assessment

## Contributing

This is an MTech research project. For questions or collaboration:
- Email: [your-email@example.com]
- GitHub Issues: [Open an issue]

## License

MIT License - See LICENSE file for details

## Acknowledgments

- Supervisor: [Supervisor Name]
- Institution: [University/Institute Name]
- Funding: [If applicable]

## Citation

If you use this work, please cite:

```bibtex
@mastersthesis{cognitivecanvas2025,
  title={CognitiveCanvas: Reconstructing Visual Stimuli from EEG Signals using Latent Diffusion Models},
  author={Your Name},
  year={2025},
  school={Your University}
}
```

---

**Status**: 🚧 Active Development | **Last Updated**: October 22, 2025
