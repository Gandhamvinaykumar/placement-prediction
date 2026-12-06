# Student Placement Prediction

A logistic regression model that predicts whether a student will be placed, using study hours, attendance, sleep hours, internet usage, assignments completed and previous score. Built to flag students who are unlikely to be placed.

## Dataset

`student_dataset_10000_rows.csv`: 10,000 rows, 7 numeric features and a `placement_status` target (`Placed` 83.6%, `Not Placed` 16.4%). There are no missing values.

## Key finding: label leakage in `exam_score`

`exam_score` alone gives a ROC AUC of 1.000. Every student with `exam_score >= 70` is Placed and every student below 70 is Not Placed, so the label is effectively a rule on that one column. A model trained with it reaches about 99.7% accuracy, but it is only reading the rule back. The script prints this check on every run and **excludes `exam_score` by default**. Use `--include-exam-score` to reproduce the inflated result.

## Results without `exam_score`

Stratified 80/20 holdout and 5-fold stratified CV, `random_state=42`. Scaling is fitted on training data only.

| Setup | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority-class baseline | 0.836 | n/a | n/a | n/a | n/a |
| Logistic Regression, 5-fold CV | 0.906 | 0.931 | 0.959 | 0.945 | 0.946 |
| Logistic Regression, class weighting, 5-fold CV | 0.862 | 0.977 | 0.855 | 0.912 | 0.946 |

Recall on the minority **Not Placed** class (holdout, threshold 0.5): 0.64 with the default model, 0.90 with `--class-weight balanced`. The trade-off is lower accuracy, because more placed students are flagged as at risk.

`threshold_sweep` prints precision, recall, F1, false positives, false negatives and Not Placed recall from 0.1 to 0.9, so the threshold can be chosen for the cost of each error type.

## Model comparison, tuning and explainability

`model_comparison.py` compares four models, tunes two of them, explains one with SHAP and clusters the students. `exam_score` is excluded, as above.

5-fold stratified CV:

| Model | F1 | ROC-AUC | Not Placed recall |
|---|---|---|---|
| Logistic Regression | 0.945 | 0.946 | 0.637 |
| Random Forest | 0.939 | 0.933 | 0.588 |
| XGBoost | 0.944 | 0.941 | 0.627 |
| LightGBM | 0.942 | 0.938 | 0.638 |

`GridSearchCV` (ROC-AUC, 5-fold, training split only) then scored once on the 20% holdout: logistic regression with `C=0.1` gets ROC-AUC 0.939 and F1 0.944; XGBoost with `max_depth=2`, `learning_rate=0.1`, 300 trees gets ROC-AUC 0.936 and F1 0.943. The boosted models do not beat logistic regression here, so it stays the main model: it is simpler and scores as well.

SHAP on the tuned XGBoost model (mean absolute value, holdout set): `study_hours` (1.97), `assignments_completed` (1.36) and `previous_score` (1.06) matter most; `internet_usage` (0.53) and `sleep_hours` (0.52) matter least. The plot is `outputs/shap_summary.png`.

KMeans on the scaled features, ignoring the label, found weak structure (silhouette 0.13 at k=2). The two clusters differ almost only in `sleep_hours` (about 5 vs 8 hours) and have placement rates of 0.80 and 0.87, so there are no strong natural student groups in this data. Two PCA components explain 34% of the variance (`outputs/kmeans_pca.png`).

## Usage

```bash
pip install -r requirements.txt
python placement_prediction_model.py --data student_dataset_10000_rows.csv
python placement_prediction_model.py --class-weight balanced
python placement_prediction_model.py --include-exam-score   # shows the leaked result
python model_comparison.py                                 # model comparison, tuning, SHAP, clustering
```

Plots are saved to `outputs/` (`confusion_matrix.png`, `roc_curve.png`).

## Limitations

- The label looks rule-generated from `exam_score`, so this dataset may be synthetic. Results show the modelling workflow, not real-world placement accuracy.
- The classification threshold is chosen by reading the sweep, not tuned on a separate validation set.
