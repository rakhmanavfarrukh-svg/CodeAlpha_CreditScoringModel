# Credit Scoring Model

CodeAlpha Machine Learning Internship, Task 1.

Predicts whether a loan applicant is a good or bad credit risk from their financial history, using the German Credit dataset (1,000 applicants, 30% bad risks).

## Results

Held-out test set of 200 applicants. The positive class is "bad risk".

| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 | Cost |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.771 | 0.812 | 0.371 | 0.883 | 0.522 | 125 |
| Decision Tree | 0.718 | 0.758 | 0.377 | 0.950 | 0.540 | 109 |
| **Random Forest (selected)** | **0.793** | **0.813** | **0.466** | **0.800** | **0.589** | **115** |

For comparison, approving everyone costs 300 and rejecting everyone costs 140.

The Random Forest finds 48 of the 60 bad risks, but it also flags 55 of the 140 good applicants. That is a consequence of the cost rule below. At the usual 0.5 threshold its F1 is 0.672.

![ROC curves](results/roc_curves.png)
![Confusion matrix](results/confusion_matrix.png)
![Feature importance](results/feature_importance.png)

## Watch it learn

![Random Forest training](results/training.gif)

Each dot is a test applicant. With one tree the scores are close to guesswork (ROC-AUC 0.570). As trees are added, their votes average out and the two groups separate, reaching 0.813. After about 75 trees, more trees barely help.

[MP4 version](results/training.mp4). Made by `visualize_training.py` from the saved model.

## How it works

1. **Feature engineering**: monthly payment, loan amount relative to age, a long-loan flag and a weak-checking-account flag.
2. **Models**: three classifiers tuned with 5-fold cross-validation on ROC-AUC.
3. **Decision threshold**: the dataset comes with a cost matrix in which approving a bad customer costs 5 and rejecting a good one costs 1. The threshold minimises that cost on out-of-fold training predictions, so the test set is never used for tuning.
4. **Model choice**: by cross-validated ROC-AUC. The Decision Tree happened to have a lower test cost, but choosing on the test score would be cheating.

`personal_status_sex` and `foreign_worker` are excluded on purpose, because a credit decision should not depend on them. Age is still used, so the model is not free of fairness concerns.

## Run it

```bash
pip install -r requirements.txt
python train.py      # downloads the data, trains, writes results/
python predict.py    # scores data/sample_applicants.csv
```

## Limitations

The data is small, German and from the 1970s. The risk score ranks applicants and is not a calibrated probability. This is a learning project, not a tool for real lending decisions.

## Data

Statlog (German Credit Data), UCI Machine Learning Repository, downloaded from a [GitHub copy](https://github.com/selva86/datasets).
