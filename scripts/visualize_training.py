"""
Visualize Training History
"""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

def visualize_training():
    """Visualize training history"""
    
    print("\n" + "="*60)
    print("📊 Visualizing Training History")
    print("="*60)
    
    # Load history
    history_path = Path("checkpoints/training_history.json")
    
    if not history_path.exists():
        print(f"\n❌ Training history not found at {history_path}")
        print("Please train the model first: python scripts/train_baseline_classifier.py")
        return
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Training Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', linewidth=2, marker='o', markersize=4)
    axes[0, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Training vs Validation Accuracy
    axes[0, 1].plot(epochs, history['train_acc'], 'g-', linewidth=2, marker='o', markersize=4, label='Train Acc')
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', linewidth=2, marker='s', markersize=4, label='Val Acc')
    axes[0, 1].set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc='best')
    
    # Plot 3: Learning Rate
    axes[1, 0].plot(epochs, history['learning_rate'], 'purple', linewidth=2, marker='D', markersize=4)
    axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # Plot 4: Summary Statistics
    axes[1, 1].axis('off')
    
    best_epoch = np.argmax(history['val_acc']) + 1
    best_val_acc = max(history['val_acc'])
    
    summary_text = f"""
    📊 Training Summary
    ═══════════════════════════════════════
    
    Total Epochs: {len(epochs)}
    Best Epoch: {best_epoch}
    
    Best Validation Accuracy: {best_val_acc:.2f}%
    Final Training Accuracy: {history['train_acc'][-1]:.2f}%
    Final Validation Accuracy: {history['val_acc'][-1]:.2f}%
    
    Initial Learning Rate: {history['learning_rate'][0]:.6f}
    Final Learning Rate: {history['learning_rate'][-1]:.6f}
    
    Initial Train Loss: {history['train_loss'][0]:.4f}
    Best Train Loss: {min(history['train_loss']):.4f}
    Final Train Loss: {history['train_loss'][-1]:.4f}
    
    Overfitting Gap: {history['train_acc'][-1] - history['val_acc'][-1]:.2f}%
    
    ═══════════════════════════════════════
    """
    
    axes[1, 1].text(0.05, 0.5, summary_text, fontsize=10, family='monospace',
                    verticalalignment='center', bbox=dict(boxstyle='round', 
                    facecolor='wheat', alpha=0.3))
    
    plt.suptitle('CognitiveCanvas Training History', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    # Save figure
    output_dir = Path("results/metrics")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "training_history.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ Visualization saved to: {output_path}")
    
    # Print summary
    print("\n📈 Training Summary:")
    print(f"   Total Epochs: {len(epochs)}")
    print(f"   Best Epoch: {best_epoch}")
    print(f"   Best Val Acc: {best_val_acc:.2f}%")
    print(f"   Final Train Acc: {history['train_acc'][-1]:.2f}%")
    print(f"   Final Val Acc: {history['val_acc'][-1]:.2f}%")
    print(f"   Overfitting Gap: {history['train_acc'][-1] - history['val_acc'][-1]:.2f}%")
    
    print("\n" + "="*60)
    print("Next steps:")
    print("  1. Open: results/metrics/training_history.png")
    print("  2. Run: python scripts/test_trained_model.py")
    print("="*60)

if __name__ == "__main__":
    visualize_training()