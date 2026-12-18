"""Shared training/evaluation logic for Task 1 and Task 2."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from common import CLASSES, FEATURE_EXTRACTORS, load_split


def evaluate(model, task: int, split: str, out_dir: Path) -> float:
    """Evaluate a trained model on one split; save report + confusion matrix."""
    paths, y_true = load_split(split)
    features = FEATURE_EXTRACTORS[task](paths)
    y_pred = model.predict(features)

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
    (out_dir / f"report_{split}.txt").write_text(report)

    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="left")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Task {task} confusion matrix ({split})")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"confusion_matrix_{split}.png", dpi=150)
    plt.close(fig)

    accuracy = float((y_pred == y_true).mean())
    print(f"[{split}] accuracy: {accuracy:.3f}")
    print(report)
    return accuracy


def train_and_evaluate(task: int, model, model_name: str) -> None:
    """Train on the train split, then evaluate on val, test and noisy-test."""
    out_dir = Path(f"outputs/task{task}")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_paths, y_train = load_split("train")
    print(f"Task {task}: training on {len(train_paths)} images...")
    model.fit(FEATURE_EXTRACTORS[task](train_paths), y_train)

    model_path = out_dir / model_name
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")

    for split in ["val", "test", "noisy-test"]:
        try:
            evaluate(model, task, split, out_dir)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[{split}] skipped: {exc}")
