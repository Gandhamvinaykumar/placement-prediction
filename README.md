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

## Usage

```bash
pip install -r requirements.txt
python placement_prediction_model.py --data student_dataset_10000_rows.csv
python placement_prediction_model.py --class-weight balanced
python placement_prediction_model.py --include-exam-score   # shows the leaked result
```

Plots are saved to `outputs/` (`confusion_matrix.png`, `roc_curve.png`).

## Limitations

- The label looks rule-generated from `exam_score`, so this dataset may be synthetic. Results show the modelling workflow, not real-world placement accuracy.
- Only logistic regression was tried. Other models and a tuned threshold have not been compared.