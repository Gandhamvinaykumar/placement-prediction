"""
Student Placement Prediction - Logistic Regression

Predicts whether a student will be placed based on academic and
behavioral features (study hours, attendance, sleep, internet usage,
assignments completed, previous score, exam score).

Usage:
    python placement_prediction_model.py --data path/to/dataset.csv
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Class order used throughout: 0 = Not Placed, 1 = Placed.
# This must match sklearn's internal sorted label order [0, 1],
# so any display_labels / target_names lists below follow this order.
CLASS_LABELS = ["Not Placed", "Placed"]


def load_data(path: str) -> pd.DataFrame:
    """Load the dataset and encode the target column as 0/1."""
    df = pd.read_csv(path)
    df["placement_status"] = df["placement_status"].map({"Placed": 1, "Not Placed": 0})
    return df


def split_and_scale(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split into train/test sets and scale features using StandardScaler."""
    x = df.drop("placement_status", axis=1)
    y = df["placement_status"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train_scaled, y_train) -> LogisticRegression:
    """Fit a logistic regression model."""
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train_scaled, y_train)
    return model


def evaluate_at_default_threshold(model, x_test_scaled, y_test, output_dir: str):
    """Report accuracy/precision/recall/F1 and save a confusion matrix plot."""
    y_pred = model.predict(x_test_scaled)

    accuracy = model.score(x_test_scaled, y_test)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}\n")

    print(classification_report(y_test, y_pred, target_names=CLASS_LABELS))

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=CLASS_LABELS, cmap="Blues"
    )
    plt.title("Confusion Matrix (threshold = 0.5)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


def plot_roc_curve(model, x_test_scaled, y_test, output_dir: str) -> float:
    """Plot the ROC curve and return the AUC score."""
    y_prob = model.predict_proba(x_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, linewidth=2, label=f"ROC curve (AUC = {auc_score:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="grey", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=150)
    plt.close()

    return auc_score


def threshold_sweep(model, x_test_scaled, y_test, thresholds=None):
    """
    Print precision/recall/F1/FP/FN across a range of thresholds.

    Useful for asymmetric cost scenarios, e.g. if missing a student who
    would have been placed (a false negative) is more costly than
    flagging a student who ultimately isn't placed (a false positive) -
    lowering the threshold favors recall over precision.
    """
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    y_prob = model.predict_proba(x_test_scaled)[:, 1]

    print(f"\n{'threshold':<10}{'precision':>12}{'recall':>10}{'F1':>10}{'FP':>8}{'FN':>8}")
    print("-" * 60)

    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        p = precision_score(y_test, y_pred_t, zero_division=0)
        r = recall_score(y_test, y_pred_t, zero_division=0)
        f1_t = f1_score(y_test, y_pred_t, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_t).ravel()
        print(f"{t:<10.1f}{p:>12.4f}{r:>10.4f}{f1_t:>10.4f}{fp:>8}{fn:>8}")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a placement prediction model.")
    parser.add_argument(
        "--data",
        type=str,
        default="student_dataset_10000_rows.csv",
        help="Path to the student dataset CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save generated plots.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_data(args.data)
    x_train_scaled, x_test_scaled, y_train, y_test = split_and_scale(df)
    model = train_model(x_train_scaled, y_train)

    evaluate_at_default_threshold(model, x_test_scaled, y_test, args.output_dir)
    auc_score = plot_roc_curve(model, x_test_scaled, y_test, args.output_dir)
    print(f"ROC AUC score: {auc_score:.4f}")

    threshold_sweep(model, x_test_scaled, y_test)


if __name__ == "__main__":
    main()
