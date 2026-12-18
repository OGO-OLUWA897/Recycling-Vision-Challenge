# Recycling Vision Challenge

A smart recycling vision system that classifies waste images into six categories — **cardboard, glass, metal, paper, plastic, and trash** — using the TrashNet dataset. The project compares a baseline model against an improved model and tests robustness on noisy images.

## Approach

| Task | Model | Features |
| --- | --- | --- |
| Baseline | Random Forest | Flattened pixel features |
| Improved | SVM with RBF kernel | HOG (Histogram of Oriented Gradients) features |

Both models are evaluated on clean test data and on a noisy test set to measure robustness.

## Tech Stack

- Python 3.9–3.11
- scikit-learn
- TrashNet dataset

## Dataset Layout

Place the dataset folder in the project root:

```text
dataset/
├── train/        # cardboard/ glass/ metal/ paper/ plastic/ trash/
├── val/          # same structure
├── test/         # same structure
└── noisy-test/   # same structure
```

## Getting Started

```bash
git clone https://github.com/OGO-OLUWA897/Recycling-Vision-Challenge.git
cd Recycling-Vision-Challenge
pip install -r requirements.txt
```

## Usage

```bash
# Optional: explore the dataset
python explore_dataset.py

# Train and evaluate the baseline model (Task 1)
python task1_baseline.py

# Train and evaluate the improved model (Task 2)
python task2_improved.py

# Re-evaluate a saved model, e.g. on the noisy test set
python evaluate.py --model outputs/task1/baseline_model.pkl --task 1 --split noisy-test --out outputs/eval
```

## Outputs

Each run writes results to `outputs/`, including the trained model, confusion matrices, classification reports (precision/recall/F1 per class), and examples of misclassified images.

## Author

**Kolipe Ogo-Oluwa Emmanuel** — [GitHub](https://github.com/OGO-OLUWA897)
