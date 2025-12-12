"""
Test Trained EEG Classifier
Evaluates the trained baseline model on test data
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import json

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.encoders.eegnet import EEGNet
from src.data.dataset import EEGImageDataset

def plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Confusion matrix saved to: {save_path}")

def calculate_metrics(cm, num_classes):
    """Calculate per-class metrics from confusion matrix"""
    metrics = {}
    
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics[f'class_{i}'] = {
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'support': int(cm[i, :].sum())
        }
    
    return metrics

def test_trained_model():
    """Test the trained baseline classifier"""
    
    print("\n" + "="*60)
    print("🧪 Testing Trained EEG Classifier")
    print("="*60)
    
    # Hyperparameters
    BATCH_SIZE = 32
    NUM_CLASSES = 10
    N_CHANNELS = 14
    N_TIMEPOINTS = 128
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Using device: {device}")
    
    # Load test data
    print("\n📊 Loading test data...")
    test_path = Path("data/processed/test_data.h5")
    
    if not test_path.exists():
        print(f"❌ Test data not found at {test_path}")
        print("Please generate data: python data/DOWNLOAD_GUIDE.py --generate")
        return
    
    test_dataset = EEGImageDataset(h5_path=test_path, transform=None)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=0
    )
    
    print(f"✓ Test samples: {len(test_dataset)}")
    print(f"✓ Test batches: {len(test_loader)}")
    
    # Load model
    print("\n🧠 Loading trained model...")
    checkpoint_path = Path("checkpoints/baseline_classifier_best.pth")
    
    if not checkpoint_path.exists():
        print(f"❌ Model checkpoint not found at {checkpoint_path}")
        print("Please train model first: python scripts/train_baseline_classifier.py")
        return
    
    model = EEGNet(
        n_channels=N_CHANNELS,
        n_timepoints=N_TIMEPOINTS,
        n_classes=NUM_CLASSES,
        dropout_rate=0.5
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded from: {checkpoint_path}")
    print(f"✓ Checkpoint epoch: {checkpoint['epoch']+1}")
    print(f"✓ Checkpoint val acc: {checkpoint['val_acc']:.2f}%")
    
    # Test the model
    print("\n🔍 Running evaluation...")
    
    all_predictions = []
    all_labels = []
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for batch_idx, (eeg, _, labels) in enumerate(test_loader):
            eeg, labels = eeg.to(device), labels.to(device)
            
            outputs = model(eeg)
            _, predicted = outputs.max(1)
            
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx+1}/{len(test_loader)} batches...")
    
    test_acc = 100. * test_correct / test_total
    
    # Calculate confusion matrix
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for true, pred in zip(all_labels, all_predictions):
        cm[true, pred] += 1
    
    # Calculate metrics
    metrics = calculate_metrics(cm, NUM_CLASSES)
    
    # Print results
    print("\n" + "="*60)
    print("📊 Test Results")
    print("="*60)
    
    print(f"\n🎯 Overall Test Accuracy: {test_acc:.2f}%")
    print(f"   Correct predictions: {test_correct}/{test_total}")
    
    print(f"\n📈 Per-Class Performance:")
    print(f"{'Class':<8} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-" * 60)
    
    avg_precision = 0
    avg_recall = 0
    avg_f1 = 0
    
    for i in range(NUM_CLASSES):
        m = metrics[f'class_{i}']
        print(f"{i:<8} {m['precision']:.4f}       {m['recall']:.4f}       "
              f"{m['f1_score']:.4f}       {m['support']:<10}")
        avg_precision += m['precision']
        avg_recall += m['recall']
        avg_f1 += m['f1_score']
    
    print("-" * 60)
    print(f"{'Average':<8} {avg_precision/NUM_CLASSES:.4f}       "
          f"{avg_recall/NUM_CLASSES:.4f}       {avg_f1/NUM_CLASSES:.4f}")
    
    # Save confusion matrix plot
    print("\n📊 Generating visualizations...")
    results_dir = Path("results/metrics")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    class_names = [f"Class {i}" for i in range(NUM_CLASSES)]
    cm_path = results_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, class_names, cm_path)
    
    # Save detailed results (convert numpy types to Python types)
    results = {
        'test_accuracy': float(test_acc),
        'total_samples': int(test_total),
        'correct_predictions': int(test_correct),
        'per_class_metrics': metrics,
        'confusion_matrix': [[int(x) for x in row] for row in cm],  # Convert to Python int
        'checkpoint_info': {
            'path': str(checkpoint_path),
            'epoch': int(checkpoint['epoch']),
            'validation_accuracy': float(checkpoint['val_acc'])
        }
    }
    
    results_path = results_dir / "test_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved to: {results_path}")
    
    # Plot per-class accuracy
    plt.figure(figsize=(10, 6))
    class_accuracies = [cm[i, i] / cm[i, :].sum() * 100 if cm[i, :].sum() > 0 else 0 
                        for i in range(NUM_CLASSES)]
    plt.bar(range(NUM_CLASSES), class_accuracies, color='steelblue')
    plt.axhline(y=test_acc, color='r', linestyle='--', label=f'Overall Acc: {test_acc:.2f}%')
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Per-Class Test Accuracy', fontsize=14, fontweight='bold')
    plt.xticks(range(NUM_CLASSES))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    acc_plot_path = results_dir / "per_class_accuracy.png"
    plt.savefig(acc_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Per-class accuracy plot saved to: {acc_plot_path}")
    
    print("\n" + "="*60)
    print("✅ Testing complete!")
    print("\nGenerated files:")
    print(f"  • Confusion Matrix: {cm_path}")
    print(f"  • Per-Class Accuracy: {acc_plot_path}")
    print(f"  • Detailed Results: {results_path}")
    print("\nNext steps:")
    print("  1. Run: python scripts/visualize_training.py")
    print("  2. Review results in: results/metrics/")
    print("="*60)

if __name__ == "__main__":
    test_trained_model()