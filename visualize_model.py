"""Visualize how well the trained gesture model performs.

Loads ``dataset/gestures.csv`` and ``gesture_model.joblib``, rebuilds the same
train/test split that ``train_model.py`` uses, and draws a one-page report:

  1. Confusion matrix (counts + % of each true class)
  2. Precision / recall / F1 per gesture
  3. Number of samples per gesture
  4. Which hand landmarks the model relies on most

The report is saved as ``model_report.png`` and shown in a window.

Usage:
    python visualize_model.py
    python visualize_model.py --no-show --output report.png
"""

import argparse

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

import gesture_utils as gu

LANDMARK_NAMES = [
    "Wrist",
    "Thumb CMC", "Thumb MCP", "Thumb IP", "Thumb tip",
    "Index MCP", "Index PIP", "Index DIP", "Index tip",
    "Middle MCP", "Middle PIP", "Middle DIP", "Middle tip",
    "Ring MCP", "Ring PIP", "Ring DIP", "Ring tip",
    "Pinky MCP", "Pinky PIP", "Pinky DIP", "Pinky tip",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=gu.DATASET_PATH)
    parser.add_argument("--model", default=gu.MODEL_PATH)
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Must match the value used in train_model.py")
    parser.add_argument("--output", default="model_report.png")
    parser.add_argument("--no-show", action="store_true",
                        help="Only save the image, do not open a window")
    return parser.parse_args()


def load_data(path):
    df = pd.read_csv(path).dropna()
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].astype(str).to_numpy()
    return X, y


def plot_confusion(ax, y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    for i in range(len(classes)):
        for j in range(len(classes)):
            color = "white" if pct[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0%}",
                    ha="center", va="center", color=color, fontsize=9)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_metrics(ax, y_true, y_pred, classes):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    x = np.arange(len(classes))
    w = 0.26
    ax.bar(x - w, p, w, label="Precision", color="#4C78A8")
    ax.bar(x, r, w, label="Recall", color="#F58518")
    ax.bar(x + w, f1, w, label="F1", color="#54A24B")
    ax.set_xticks(x, classes, rotation=30, ha="right")
    ax.set_ylim(0, 1.25)
    ax.set_title("Per-gesture metrics (test set)")
    ax.legend(loc="upper center", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(r):
        ax.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)


def plot_distribution(ax, y, classes):
    counts = [int((y == c).sum()) for c in classes]
    bars = ax.bar(classes, counts, color="#72B7B2")
    ax.set_title("Samples per gesture (whole dataset)")
    ax.set_ylabel("Samples")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c, str(c),
                ha="center", va="bottom", fontsize=9)


def plot_landmark_importance(ax, model):
    importances = getattr(model, "feature_importances_", None)
    if importances is None or len(importances) != gu.FEATURE_COUNT:
        ax.text(0.5, 0.5, "Feature importances not available",
                ha="center", va="center")
        ax.axis("off")
        return
    per_landmark = importances.reshape(21, 3).sum(axis=1)
    order = np.argsort(per_landmark)
    ax.barh([LANDMARK_NAMES[i] for i in order], per_landmark[order],
            color="#B279A2")
    ax.set_title("Landmark importance (x + y + z)")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", alpha=0.3)


def main():
    args = parse_args()
    X, y = load_data(args.dataset)
    try:
        model = joblib.load(args.model)
    except FileNotFoundError:
        raise SystemExit(f"Model not found at '{args.model}'. Run train_model.py first.")

    classes = [str(c) for c in model.classes_]

    # Same split as train_model.py, so the test rows are ones the model never saw.
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {accuracy:.2%} on {len(y_test)} samples")

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    plot_confusion(axes[0, 0], y_test, y_pred, classes)
    plot_metrics(axes[0, 1], y_test, y_pred, classes)
    plot_distribution(axes[1, 0], y, classes)
    plot_landmark_importance(axes[1, 1], model)
    fig.suptitle(f"Gesture model report - test accuracy {accuracy:.2%}",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    fig.savefig(args.output, dpi=150)
    print(f"Saved report to {args.output}")

    if not args.no_show:
        try:
            plt.show()
        except Exception as exc:  # noqa: BLE001 - headless environments
            print(f"Could not open a window ({exc}); see {args.output}.")


if __name__ == "__main__":
    main()
