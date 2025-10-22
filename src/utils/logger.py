"""Logging utilities for experiment tracking"""

import wandb
import torch
from pathlib import Path
from datetime import datetime
import json
import numpy as np
from typing import Dict, Any

class ExperimentLogger:
    """Logger for tracking experiments with WandB and local files"""
    
    def __init__(self, config: dict, use_wandb: bool = True):
        self.config = config
        self.use_wandb = use_wandb
        self.run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Create results directory
        self.results_dir = Path(config.get('logging', {}).get('results_dir', './results'))
        self.run_dir = self.results_dir / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize WandB if enabled
        if self.use_wandb:
            try:
                wandb.init(
                    project=config.get('logging', {}).get('wandb_project', 'CognitiveCanvas'),
                    name=self.run_name,
                    config=config
                )
                print(f"✓ WandB initialized: {self.run_name}")
            except Exception as e:
                print(f"⚠️ WandB initialization failed: {e}")
                self.use_wandb = False
        
        # Save config
        self._save_config()
    
    def _save_config(self):
        """Save configuration to run directory"""
        config_path = self.run_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
    
    def log_metrics(self, metrics: Dict[str, float], step: int):
        """Log metrics to WandB and console"""
        if self.use_wandb:
            wandb.log(metrics, step=step)
        
        # Console logging
        metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        print(f"Step {step}: {metrics_str}")
        
        # Save to local file
        metrics_file = self.run_dir / "metrics.jsonl"
        with open(metrics_file, 'a') as f:
            log_entry = {"step": step, **metrics}
            f.write(json.dumps(log_entry) + "\n")
    
    def log_images(self, images: Dict[str, Any], step: int):
        """Log images to WandB"""
        if self.use_wandb:
            wandb_images = {}
            for k, v in images.items():
                if isinstance(v, torch.Tensor):
                    v = v.detach().cpu().numpy()
                if isinstance(v, np.ndarray):
                    wandb_images[k] = wandb.Image(v)
                else:
                    wandb_images[k] = wandb.Image(v)
            wandb.log(wandb_images, step=step)
    
    def save_checkpoint(self, model, optimizer, epoch: int, metrics: dict):
        """Save model checkpoint"""
        checkpoint_dir = Path(self.config.get('logging', {}).get('checkpoint_dir', './checkpoints'))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }, checkpoint_path)
        
        print(f"✓ Checkpoint saved: {checkpoint_path}")
        
        # Save best model
        if 'best_metric' not in self.__dict__:
            self.best_metric = float('inf')
        
        current_metric = metrics.get('val_loss', float('inf'))
        if current_metric < self.best_metric:
            self.best_metric = current_metric
            best_path = checkpoint_dir / "best_model.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                'config': self.config
            }, best_path)
            print(f"✓ Best model saved: {best_path}")
    
    def finish(self):
        """Clean up logging"""
        if self.use_wandb:
            wandb.finish()
        print(f"✅ Experiment logging complete: {self.run_name}")
