"""Shared utilities for the Recycling Vision Challenge.

Dataset layout (TrashNet, 6 classes):

    dataset/
    |-- train/        cardboard/ glass/ metal/ paper/ plastic/ trash/
    |-- val/          same structure
    |-- test/         same structure
    `-- noisy-test/   same structure
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_SIZE = (64, 64)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DATASET_ROOT = Path("dataset")


def load_split(split: str, root: Path = DATASET_ROOT):
    """Load one dataset split.

    Returns (paths, labels) where labels are integer class indices
    following CLASSES order. Raises FileNotFoundError with guidance
    if the split folder is missing.
    """
    split_dir = root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset split not found: {split_dir}\n"
            "Place the TrashNet dataset in ./dataset with train/, val/, "
            "test/ and noisy-test/ subfolders, each containing one folder "
            f"per class: {', '.join(CLASSES)}"
        )
    paths, labels = [], []
    for label, class_name in enumerate(CLASSES):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(path)
                labels.append(label)
    if not paths:
        raise ValueError(f"No images found under {split_dir}")
    return paths, np.array(labels)


def load_image(path: Path, size=IMAGE_SIZE) -> np.ndarray:
    """Load an image as a normalised RGB array of the given size."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize(size)
        return np.asarray(img, dtype=np.float32) / 255.0


def pixel_features(paths) -> np.ndarray:
    """Flattened pixel features (Task 1 baseline)."""
    return np.stack([load_image(p).ravel() for p in paths])


def hog_features(paths) -> np.ndarray:
    """HOG features on greyscale images (Task 2 improved model)."""
    features = []
    for path in paths:
        grey = load_image(path).mean(axis=2)
        features.append(
            hog(
                grey,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                feature_vector=True,
            )
        )
    return np.stack(features)


FEATURE_EXTRACTORS = {1: pixel_features, 2: hog_features}
