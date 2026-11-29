"""
Student Placement Prediction - Logistic Regression

Predicts whether a student will be placed from academic and behavioural
features. Includes a leakage check: in this dataset `exam_score` alone
separates the classes perfectly (placed == exam_score >= 70), so it is
excluded from training by default. Use --include-exam-score to see the
inflated result.

Usage:
    python placement_prediction_model.py --data student_dataset_10000_rows.csv
    python placement_prediction_model.py --class-weight balanced
    python placement_prediction_model.py --include-exam-score
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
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
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Class order: 0 = Not Placed, 1 = Placed (matches sklearn's sorted label order).
CLASS_LABELS = ["Not Placed", "Placed"]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["placement_status"] = df["placement_status"].map({"Placed": 1, "Not Placed": 0})
    return df


def leakage_check(df: pd.DataFrame) -> None:
    """Single-feature ROC AUC for every feature. A value near 1.0 signals leakage."""
    y = df["placement_status"]
    print("Single-feature ROC AUC (values near 1.0 suggest the feature leaks the label):")
    for col in df.columns.drop("placement_status"):
        print(f"  {col:<24}{roc_auc_score(y, df[col]):.3f}")
    placed_min = df.loc[y == 1, "exam_score"].min()
    not_placed_max = df.loc[y == 0, "exam_score"].max()
    print(f"\nexam_score: lowest among Placed = {placed_min:.2f}, "
          f"highest among Not Placed = {not_placed_max:.2f}\n")


def make_model(class_weight):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=class_weight))


def cross_validate_model(x, y, class_weight) -> None:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    base = cross_validate(DummyClassifier(strategy="most_frequent"), x, y, cv=cv, scoring=["accuracy"])
    res = cross_validate(make_model(class_weight), x, y, cv=cv, scoring=scoring)
    print(f"Majority-class baseline accuracy (5-fold CV): {base['test_accuracy'].mean():.3f}")
    print("5-fold stratified CV (mean +/- std):")
    for m in scoring:
        print(f"  {m:<10}{res[f'test_{m}'].mean():.3f} +/- {res[f'test_{m}'].std():.3f}")
    print()


def evaluate_at_default_threshold(model, x_test, y_test, output_dir: str):
    y_pred = model.predict(x_test)
    print(f"Accuracy:  {(y_pred == y_test).mean():.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1 score:  {f1_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred, target_names=CLASS_LABELS))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=CLASS_LABELS, cmap="Blues")
    plt.title("Confusion Matrix (threshold = 0.5)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


def plot_roc_curve(model, x_test, y_test, output_dir: str) -> float:
    y_prob = model.predict_proba(x_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    plt.figure(figsize=(6, 6))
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
    return auc_score # type: ignore


def threshold_sweep(model, x_test, y_test, thresholds=None):
    """Precision/recall/F1, false positives/negatives and Not-Placed recall per threshold."""
    thresholds = thresholds or [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    y_prob = model.predict_proba(x_test)[:, 1]
    print(f"\n{'threshold':<10}{'precision':>10}{'recall':>9}{'F1':>8}{'FP':>6}{'FN':>6}{'NotPlaced recall':>18}")
    print("-" * 67)
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        print(f"{t:<10.1f}{precision_score(y_test, pred, zero_division=0):>10.4f}"
              f"{recall_score(y_test, pred, zero_division=0):>9.4f}{f1_score(y_test, pred, zero_division=0):>8.4f}"
              f"{fp:>6}{fn:>6}{tn / (tn + fp):>18.3f}")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a placement prediction model.")
    parser.add_argument("--data", default="student_dataset_10000_rows.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--class-weight", default=None, choices=[None, "balanced"],
                        help="Use 'balanced' to up-weight the minority (Not Placed) class.")
    parser.add_argument("--include-exam-score", action="store_true",
                        help="Keep the leaking exam_score feature (inflates every metric).")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_data(args.data)
    print(f"Rows: {len(df)} | class balance: {df.placement_status.value_counts(normalize=True).round(3).to_dict()}\n")
    leakage_check(df)

    features = df.drop(columns=["placement_status"])
    if not args.include_exam_score:
        features = features.drop(columns=["exam_score"])
        print("Training WITHOUT exam_score (leakage removed).\n")
    y = df["placement_status"]

    cross_validate_model(features, y, args.class_weight)

    x_train, x_test, y_train, y_test = train_test_split(
        features, y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_model(args.class_weight).fit(x_train, y_train)

    evaluate_at_default_threshold(model, x_test, y_test, args.output_dir)
    print(f"ROC AUC score: {plot_roc_curve(model, x_test, y_test, args.output_dir):.4f}")
    threshold_sweep(model, x_test, y_test)


if __name__ == "__main__":
    main()