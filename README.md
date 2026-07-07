# Student Placement Prediction

A logistic regression model that predicts whether a student will be placed,
based on academic and behavioral features: study hours, attendance, sleep
hours, internet usage, assignments completed, previous score, and exam score.

## Dataset

`student_dataset_10000_rows.csv` — 10,000 rows, 8 columns (7 features +
`placement_status` target). Target is encoded as `Placed` / `Not Placed`.

## What it does

1. Loads the dataset and encodes `placement_status` as `1`/`0`.
2. Splits into train/test sets (80/20, stratified) and scales features with
   `StandardScaler`.
3. Trains a `LogisticRegression` model.
4. Evaluates at the default 0.5 threshold: accuracy, precision, recall, F1,
   classification report, and a confusion matrix plot.
5. Plots the ROC curve and reports AUC.
6. Sweeps thresholds from 0.1–0.9 to show the precision/recall trade-off —
   useful for deciding where to set the threshold when false positives and
   false negatives have different real-world costs.

## Usage

```bash
pip install -r requirements.txt
python placement_prediction_model.py --data student_dataset_10000_rows.csv
```

Plots are saved to `outputs/` (`confusion_matrix.png`, `roc_curve.png`).

## Results

On this dataset the model performs very well (accuracy ~99.7%, AUC ~1.0),
which suggests the features are strongly predictive of placement outcome.

## Notes on threshold choice

At threshold 0.5, precision and recall are both high but not perfectly
balanced. Lowering the threshold increases recall (catches more actually-placed
students) at the cost of more false positives; raising it does the opposite.
Which trade-off is preferable depends on the cost of each error type in a
real deployment — e.g., missing a student who would have been placed (false
negative) vs. flagging one who ultimately wasn't (false positive).
