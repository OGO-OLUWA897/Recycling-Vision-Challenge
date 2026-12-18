"""Re-evaluate a saved model on any split (e.g. robustness on noisy-test).

Usage:
    python evaluate.py --model outputs/task1/baseline_model.pkl \
        --task 1 --split noisy-test --out outputs/eval
"""

import argparse
from pathlib import Path

import joblib

from train_common import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a saved .pkl model")
    parser.add_argument("--task", type=int, choices=[1, 2], required=True,
                        help="1 = pixel features, 2 = HOG features")
    parser.add_argument("--split", default="test",
                        help="Dataset split to evaluate (train/val/test/noisy-test)")
    parser.add_argument("--out", default="outputs/eval", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = joblib.load(args.model)
    evaluate(model, task=args.task, split=args.split, out_dir=out_dir)
    print(f"Results written to {out_dir}/")


if __name__ == "__main__":
    main()
