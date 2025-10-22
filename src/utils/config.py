"""Configuration utilities for CognitiveCanvas"""

import yaml
from pathlib import Path
from typing import Dict, Any
import torch

class Config:
    """Configuration class to load and manage project settings"""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def get(self, *keys, default=None):
        """Get nested configuration value"""
        value = self.config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key, default)
            else:
                return default
        return value
    
    def set_device(self):
        """Set and return the computation device"""
        device_name = self.get('training', 'device', default='cuda')
        if device_name == 'cuda' and not torch.cuda.is_available():
            print("⚠️ CUDA not available, falling back to CPU")
            device = torch.device('cpu')
        else:
            device = torch.device(device_name)
        print(f"🖥️ Using device: {device}")
        return device
    
    def __repr__(self):
        return f"Config(path={self.config_path})"
    
    def __getitem__(self, key):
        """Allow dictionary-style access"""
        return self.config[key]
