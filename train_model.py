"""Train the hand-gesture classifier and export a .joblib model.

The dataset is produced by ``collect_gestures.py``. This script validates the
data, runs a small cross-validated hyper-parameter search, reports test
accuracy, and saves the best RandomForest to ``gesture_model.joblib``.

Usage:
    python train_model.py
    python train_model.py --dataset dataset/gestures.csv --no-grid
"""

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

import gesture_utils as gu


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=gu.DATASET_PATH)
    parser.add_argument("--model", default=gu.MODEL_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Skip the cross-validated search and fit a single forest",
    )
    return parser.parse_args()


def load_dataset(path):
    df = pd.read_csv(path)
    if "label" not in df.columns:
        raise SystemExit(f"{path} is missing the 'label' column.")

    feature_cols = [c for c in df.columns if c != "label"]
    if len(feature_cols) != gu.FEATURE_COUNT:
        raise SystemExit(
            f"Expected {gu.FEATURE_COUNT} feature columns, found {len(feature_cols)}."
        )

    df = df.dropna()
    if df.empty:
        raise SystemExit("Dataset is empty after dropping rows with missing values.")

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].astype(str).to_numpy()
    return X, y


def check_class_balance(y):
    labels, counts = np.unique(y, return_counts=True)
    print("Class distribution:")
    for label, count in zip(labels, counts):
        print(f"  {label:<12} {count}")
    print()

    min_count = int(counts.min())
    if len(labels) < 2:
        raise SystemExit(
            "The dataset contains only one class. Record at least two "
            "different gestures with collect_gestures.py."
        )
    if min_count < 2:
        raise SystemExit(
            "Every class needs at least 2 samples for a stratified split. "
            "Record more samples with collect_gestures.py."
        )
    if min_count < 20:
        print(
            f"Warning: smallest class has only {min_count} samples. "
            "Aim for 150-300 per gesture for a reliable model.\n"
        )
    return min_count


def build_model(min_count, use_grid):
    if not use_grid:
        return RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )

    base = RandomForestClassifier(
        class_weight="balanced", n_jobs=-1, random_state=42
    )
    param_grid = {
        "n_estimators": [200, 400],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5],
    }
    n_splits = max(2, min(5, min_count))
    return GridSearchCV(
        base,
        param_grid,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )


def main():
    args = parse_args()
    X, y = load_dataset(args.dataset)
    min_count = check_class_balance(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=y,
    )

    model = build_model(min_count, use_grid=not args.no_grid)
    print("Training...")
    model.fit(X_train, y_train)

    if hasattr(model, "best_params_"):
        print(f"Best params: {model.best_params_}")
        print(f"Best CV accuracy: {model.best_score_:.4f}")
        estimator = model.best_estimator_
    else:
        estimator = model

    y_pred = estimator.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nTest accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion matrix (rows=true, cols=predicted):")
    print(confusion_matrix(y_test, y_pred, labels=estimator.classes_))

    joblib.dump(estimator, args.model)
    print(f"\nModel saved to {args.model}")


if __name__ == "__main__":
    main()
