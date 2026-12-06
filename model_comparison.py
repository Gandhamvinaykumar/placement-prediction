"""
Student Placement Prediction - model comparison, tuning, explainability, clustering

Extends placement_prediction_model.py. exam_score is excluded (it leaks the
label, see README). Steps:

1. Compare logistic regression, random forest, XGBoost and LightGBM with
   5-fold stratified CV (F1, ROC-AUC, recall on the Not Placed class).
2. Tune logistic regression and XGBoost with GridSearchCV on the training
   split only, then score both once on the untouched 20% holdout.
3. Explain the tuned XGBoost model with SHAP (mean |SHAP| per feature).
4. Cluster the students with KMeans + PCA, ignoring the label, and check
   whether the clusters line up with placement.

Usage:
    python model_comparison.py
    python model_comparison.py --data student_dataset_10000_rows.csv --output-dir outputs
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, recall_score, roc_auc_score, silhouette_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from placement_prediction_model import load_data

SEED = 42
NOT_PLACED_RECALL = make_scorer(recall_score, pos_label=0)


def candidate_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3,
                                 eval_metric="logloss", random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                   random_state=SEED, n_jobs=-1, verbose=-1),
    }


def compare_models(x, y) -> None:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"f1": "f1", "roc_auc": "roc_auc", "not_placed_recall": NOT_PLACED_RECALL}
    print("1. Model comparison, 5-fold stratified CV (mean +/- std)")
    print(f"{'model':<22}{'F1':>16}{'ROC-AUC':>16}{'NotPlaced recall':>20}")
    for name, model in candidate_models().items():
        res = cross_validate(model, x, y, cv=cv, scoring=scoring)
        cells = [f"{res[f'test_{k}'].mean():.3f} +/- {res[f'test_{k}'].std():.3f}" for k in scoring]
        print(f"{name:<22}{cells[0]:>16}{cells[1]:>16}{cells[2]:>20}")
    print()


def tune_models(x_train, y_train, x_test, y_test):
    """GridSearchCV on the training split only; the holdout is scored once at the end."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = candidate_models()
    searches = {
        "Logistic Regression": (models["Logistic Regression"],
                                {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}),
        "XGBoost": (models["XGBoost"],
                    {"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1], "n_estimators": [100, 300]}),
    }
    print("2. GridSearchCV on the training split (scoring = ROC-AUC, 5-fold), then holdout")
    print(f"{'model':<22}{'best CV AUC':>12}{'holdout AUC':>13}{'holdout F1':>12}   best params")
    best = {}
    for name, (model, grid) in searches.items():
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(x_train, y_train)
        prob = search.predict_proba(x_test)[:, 1]
        pred = search.predict(x_test)
        print(f"{name:<22}{search.best_score_:>12.4f}{roc_auc_score(y_test, prob):>13.4f}"
              f"{f1_score(y_test, pred):>12.4f}   {search.best_params_}")
        best[name] = search.best_estimator_
    print()
    return best["XGBoost"]


def explain_with_shap(model, x_test, output_dir: str) -> None:
    shap_values = shap.TreeExplainer(model).shap_values(x_test)
    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=x_test.columns).sort_values(ascending=False)
    print("3. SHAP: mean |SHAP value| per feature (tuned XGBoost, holdout set)")
    for feature, value in importance.items():
        print(f"  {feature:<24}{value:.4f}")
    print()
    shap.summary_plot(shap_values, x_test, show=False)
    plt.title("SHAP summary (tuned XGBoost)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=150)
    plt.close()


def cluster_students(x, y, output_dir: str) -> None:
    """Unsupervised: the label is only used afterwards to describe the clusters."""
    scaled = StandardScaler().fit_transform(x)
    print("4. KMeans clustering (features only, label ignored)")
    scores = {}
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(scaled)
        scores[k] = silhouette_score(scaled, labels, sample_size=3000, random_state=SEED)
        print(f"  k={k}  silhouette={scores[k]:.3f}")
    best_k = max(scores, key=scores.get)
    labels = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit_predict(scaled)
    print(f"  chosen k = {best_k}\n")

    summary = x.assign(cluster=labels, placed=y.values).groupby("cluster").agg(
        students=("placed", "size"), placement_rate=("placed", "mean"), **{c: (c, "mean") for c in x.columns}
    )
    print(summary.round(2).to_string())

    pca = PCA(n_components=2, random_state=SEED).fit(scaled)
    coords = pca.transform(scaled)
    print(f"\n  PCA: 2 components explain {pca.explained_variance_ratio_.sum():.1%} of the variance")
    plt.figure(figsize=(6, 5))
    plt.scatter(coords[:, 0], coords[:, 1], c=labels, s=6, cmap="viridis", alpha=0.6)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"KMeans clusters (k={best_k}) on PCA projection")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "kmeans_pca.png"), dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare, tune, explain and cluster.")
    parser.add_argument("--data", default="student_dataset_10000_rows.csv")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_data(args.data)
    x = df.drop(columns=["placement_status", "exam_score"])  # exam_score leaks the label
    y = df["placement_status"]
    print(f"Rows: {len(df)} | features: {list(x.columns)}\n")

    compare_models(x, y)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=SEED, stratify=y)
    tuned_xgb = tune_models(x_train, y_train, x_test, y_test)
    explain_with_shap(tuned_xgb, x_test, args.output_dir)
    cluster_students(x, y, args.output_dir)


if __name__ == "__main__":
    main()
