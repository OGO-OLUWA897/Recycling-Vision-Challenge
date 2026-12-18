"""Task 1 - Baseline: Random Forest on flattened pixel features.

Usage:
    python task1_baseline.py
Outputs:
    outputs/task1/baseline_model.pkl, reports and confusion matrices
"""

from sklearn.ensemble import RandomForestClassifier

from train_common import train_and_evaluate


def main() -> None:
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
    )
    train_and_evaluate(task=1, model=model, model_name="baseline_model.pkl")


if __name__ == "__main__":
    main()
