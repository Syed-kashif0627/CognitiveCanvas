"""
Standalone retrieval evaluation for EEG embeddings.

Usage:
  python scripts/eval_retrieval.py --num_samples 8 --eval_samples 1000
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.generate_images import run_retrieval_mode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EEG retrieval baseline evaluation")
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--eval_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_retrieval_mode(
        num_samples=args.num_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )
