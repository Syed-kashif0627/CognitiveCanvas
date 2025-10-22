"""EEG signal preprocessing pipeline"""

import numpy as np
import mne
from scipy import signal
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class EEGPreprocessor:
    """Preprocess raw EEG signals for deep learning"""
    
    def __init__(self, config: dict):
        self.config = config
        self.sfreq = config.get('data', {}).get('eeg', {}).get('sampling_rate', 128)
        self.n_channels = config.get('data', {}).get('eeg', {}).get('num_channels', 14)
        
        # Filter parameters
        filter_config = config.get('data', {}).get('eeg', {}).get('bandpass_filter', {})
        self.l_freq = filter_config.get('low', 0.5)
        self.h_freq = filter_config.get('high', 50.0)
        
    def bandpass_filter(self, data: np.ndarray) -> np.ndarray:
        """
        Apply bandpass filter to remove noise
        
        Args:
            data: EEG data (channels, time_points)
            
        Returns:
            Filtered EEG data
        """
        nyquist = self.sfreq / 2
        low = self.l_freq / nyquist
        high = self.h_freq / nyquist
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_data = signal.filtfilt(b, a, data, axis=1)
        
        return filtered_data
    
    def remove_baseline(self, data: np.ndarray, baseline_window: Tuple[float, float] = (-0.2, 0)) -> np.ndarray:
        """
        Remove baseline from epoched data
        
        Args:
            data: Epoched EEG data (epochs, channels, time_points)
            baseline_window: Time window for baseline (in seconds)
            
        Returns:
            Baseline-corrected data
        """
        baseline_samples = int(baseline_window[1] * self.sfreq) - int(baseline_window[0] * self.sfreq)
        baseline = data[:, :, :baseline_samples].mean(axis=2, keepdims=True)
        
        return data - baseline
    
    def apply_ica(self, data: np.ndarray, n_components: int = 10) -> np.ndarray:
        """
        Apply ICA for artifact removal
        
        Args:
            data: EEG data (channels, time_points)
            n_components: Number of ICA components
            
        Returns:
            Cleaned EEG data
        """
        # Create MNE info structure
        ch_names = [f'EEG_{i:03d}' for i in range(self.n_channels)]
        info = mne.create_info(ch_names=ch_names, sfreq=self.sfreq, ch_types='eeg')
        
        # Create Raw object
        raw = mne.io.RawArray(data, info, verbose=False)
        
        # Apply ICA
        ica = mne.preprocessing.ICA(n_components=n_components, random_state=42, verbose=False)
        ica.fit(raw)
        
        # Remove components (you can add automatic artifact detection here)
        raw_clean = ica.apply(raw, verbose=False)
        
        return raw_clean.get_data()
    
    def normalize(self, data: np.ndarray, method: str = 'zscore') -> np.ndarray:
        """
        Normalize EEG data
        
        Args:
            data: EEG data
            method: Normalization method ('zscore', 'minmax', 'robust')
            
        Returns:
            Normalized data
        """
        if method == 'zscore':
            mean = data.mean(axis=-1, keepdims=True)
            std = data.std(axis=-1, keepdims=True)
            return (data - mean) / (std + 1e-8)
        
        elif method == 'minmax':
            min_val = data.min(axis=-1, keepdims=True)
            max_val = data.max(axis=-1, keepdims=True)
            return (data - min_val) / (max_val - min_val + 1e-8)
        
        elif method == 'robust':
            median = np.median(data, axis=-1, keepdims=True)
            iqr = np.percentile(data, 75, axis=-1, keepdims=True) - \
                  np.percentile(data, 25, axis=-1, keepdims=True)
            return (data - median) / (iqr + 1e-8)
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def preprocess(self, raw_eeg: np.ndarray, apply_ica: bool = True) -> np.ndarray:
        """
        Complete preprocessing pipeline
        
        Args:
            raw_eeg: Raw EEG data (channels, time_points) or (epochs, channels, time_points)
            apply_ica: Whether to apply ICA
            
        Returns:
            Preprocessed EEG data
        """
        print("🔄 Starting EEG preprocessing...")
        
        # Handle both 2D and 3D input
        is_epoched = len(raw_eeg.shape) == 3
        
        if not is_epoched:
            # Bandpass filter
            data = self.bandpass_filter(raw_eeg)
            print("✓ Bandpass filter applied")
            
            # ICA (optional)
            if apply_ica:
                data = self.apply_ica(data)
                print("✓ ICA applied")
            
            # Normalize
            data = self.normalize(data, method=self.config.get('preprocessing', {}).get('normalization', 'zscore'))
            print("✓ Normalization applied")
        
        else:
            # Process each epoch
            processed_epochs = []
            for epoch in raw_eeg:
                epoch_data = self.bandpass_filter(epoch)
                if apply_ica:
                    epoch_data = self.apply_ica(epoch_data)
                epoch_data = self.normalize(epoch_data)
                processed_epochs.append(epoch_data)
            
            data = np.array(processed_epochs)
            print(f"✓ Processed {len(processed_epochs)} epochs")
        
        print("✅ Preprocessing complete!")
        return data
