"""Explore the TrashNet dataset: class counts per split and sample stats.

Usage:
    python explore_dataset.py
Outputs:
    outputs/exploration/class_counts.csv
    outputs/exploration/summary.txt
"""

from pathlib import Path

import numpy as np

from common import CLASSES, load_image, load_split

SPLITS = ["train", "val", "test", "noisy-test"]
OUT_DIR = Path("outputs/exploration")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["Recycling Vision Challenge - dataset exploration", ""]
    csv_rows = ["split," + ",".join(CLASSES) + ",total"]

    for split in SPLITS:
        try:
            paths, labels = load_split(split)
        except (FileNotFoundError, ValueError) as exc:
            lines.append(f"{split}: SKIPPED ({exc})")
            continue
        counts = [int((labels == i).sum()) for i in range(len(CLASSES))]
        csv_rows.append(f"{split}," + ",".join(map(str, counts)) + f",{len(paths)}")
        lines.append(f"{split}: {len(paths)} images")
        for name, count in zip(CLASSES, counts):
            lines.append(f"  {name:<10} {count}")
        sample = load_image(paths[0])
        lines.append(
            f"  sample image shape {sample.shape}, "
            f"pixel mean {sample.mean():.3f}, std {sample.std():.3f}"
        )
        lines.append("")

    (OUT_DIR / "class_counts.csv").write_text("\n".join(csv_rows) + "\n")
    summary = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(summary + "\n")
    print(summary)
    print(f"Written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
