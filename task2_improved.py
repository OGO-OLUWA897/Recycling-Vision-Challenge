"""Task 2 - Improved: SVM (RBF kernel) on HOG features.

Usage:
    python task2_improved.py
Outputs:
    outputs/task2/improved_model.pkl, reports and confusion matrices
"""

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_common import train_and_evaluate


def main() -> None:
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma="scale", random_state=42),
    )
    train_and_evaluate(task=2, model=model, model_name="improved_model.pkl")


if __name__ == "__main__":
    main()
