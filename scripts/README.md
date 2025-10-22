# CognitiveCanvas Scripts

This directory contains utility scripts for development and testing.

## Available Scripts

### 🔍 Data & Verification

- **`explore_data.py`**: Visualize synthetic data samples
  ```bash
  python scripts/explore_data.py
  ```

- **`../src/preprocessing/verify_data.py`**: Verify data integrity
  ```bash
  python src/preprocessing/verify_data.py
  ```

### 🧪 Testing

- **`test_model.py`**: Test EEGNet architecture
  ```bash
  python scripts/test_model.py
  ```

- **`test_preprocessing.py`**: Test EEG preprocessing pipeline
  ```bash
  python scripts/test_preprocessing.py
  ```

### 🏋️ Training

- **`train_baseline_classifier.py`**: Train simple EEG classifier (Phase 1)
  ```bash
  python scripts/train_baseline_classifier.py
  ```

- **`../src/training/train_encoder.py`**: Train EEG encoder with CLIP (Phase 2)
  ```bash
  python src/training/train_encoder.py --config configs/config.yaml
  ```

## Recommended Workflow

1. **Setup**: Generate synthetic data
   ```bash
   python data/DOWNLOAD_GUIDE.py --generate
   ```

2. **Verify**: Check data integrity
   ```bash
   python src/preprocessing/verify_data.py
   ```

3. **Explore**: Visualize data
   ```bash
   python scripts/explore_data.py
   ```

4. **Test**: Verify model and preprocessing
   ```bash
   python scripts/test_model.py
   python scripts/test_preprocessing.py
   ```

5. **Train**: Start with baseline classifier
   ```bash
   python scripts/train_baseline_classifier.py
   ```

## Output Locations

- **Visualizations**: `data/processed/*.png`
- **Checkpoints**: `checkpoints/*.pth`
- **Training curves**: `results/metrics/*.png`
- **Logs**: `results/logs/`
