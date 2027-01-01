"""Train and evaluate credit scoring models on the German Credit dataset.

Positive class (1) = BAD credit risk, i.e. the applicant we want to catch.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import build_preprocessor, engineer

SEED = 42
DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
DATA = Path("data/german_credit.csv")
RESULTS, MODELS = Path("results"), Path("models")
# Cost matrix supplied with the dataset: approving a bad customer costs 5,
# rejecting a good customer costs 1.
COST_MISSED_BAD, COST_REJECTED_GOOD = 5, 1


def load_data():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(DATA, index=False)
    df = pd.read_csv(DATA)
    return df.drop(columns="credit_risk"), 1 - df["credit_risk"]


def cost(y, pred):
    missed = ((y == 1) & (pred == 0)).sum()
    rejected = ((y == 0) & (pred == 1)).sum()
    return int(COST_MISSED_BAD * missed + COST_REJECTED_GOOD * rejected)


def metrics(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {"threshold": round(float(threshold), 2),
            "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "cost": cost(y, pred)}


def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_te.head(8).to_csv("data/sample_applicants.csv", index=False)  # unseen applicants for predict.py
    X_tr, X_te = engineer(X_tr), engineer(X_te)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    candidates = {
        "Logistic Regression": (LogisticRegression(max_iter=3000, class_weight="balanced"),
                                {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                          {"clf__max_depth": [3, 4, 5, 7], "clf__min_samples_leaf": [5, 15, 30]}),
        "Random Forest": (RandomForestClassifier(400, class_weight="balanced", random_state=SEED, n_jobs=-1),
                          {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [1, 3, 8]}),
    }
    rows, fitted = [], {}
    for name, (clf, grid) in candidates.items():
        search = GridSearchCV(Pipeline([("prep", build_preprocessor(X_tr)), ("clf", clf)]),
                              grid, scoring="roc_auc", cv=cv)
        search.fit(X_tr, y_tr)
        # The threshold comes from out-of-fold training predictions, never from the test set.
        oof = cross_val_predict(search.best_estimator_, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        grid_t = np.arange(0.05, 0.96, 0.01)
        threshold = min(grid_t, key=lambda t: cost(y_tr, (oof >= t).astype(int)))
        proba = search.predict_proba(X_te)[:, 1]
        rows.append({"model": name, "cv_roc_auc": search.best_score_, **metrics(y_te, proba, threshold),
                     "f1_at_0.5": f1_score(y_te, proba >= 0.5), "best_params": str(search.best_params_)})
        fitted[name] = (search.best_estimator_, threshold, proba)
        print(rows[-1])

    table = pd.DataFrame(rows)
    table.round(3).to_csv(RESULTS / "metrics.csv", index=False)
    # The final model is selected on cross-validation, not on the test score.
    best = table.loc[table.cv_roc_auc.idxmax(), "model"]
    model, threshold, proba = fitted[best]
    joblib.dump({"model": model, "threshold": float(threshold), "name": best}, MODELS / "credit_model.joblib", compress=3)
    baseline = {"approve everyone": cost(y_te, np.zeros(len(y_te))), "reject everyone": cost(y_te, np.ones(len(y_te)))}
    (RESULTS / "summary.json").write_text(json.dumps({"best_model": best, "test_cost_baselines": baseline}, indent=2))
    print("Best:", best, baseline)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (_, _, p) in fitted.items():
        RocCurveDisplay.from_predictions(y_te, p, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_title("ROC curves (test set)")
    fig.tight_layout(); fig.savefig(RESULTS / "roc_curves.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_te, (proba >= threshold).astype(int),
                                            display_labels=["good", "bad"], cmap="Blues", ax=ax)
    ax.set_title(f"{best}, threshold {threshold:.2f}")
    fig.tight_layout(); fig.savefig(RESULTS / "confusion_matrix.png", dpi=140); plt.close(fig)

    imp = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=SEED)
    top = pd.Series(imp.importances_mean, X_te.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top.index, top.values, color="#2b6cb0")
    ax.set_xlabel("Drop in ROC-AUC when shuffled"); ax.set_title("Most important features")
    fig.tight_layout(); fig.savefig(RESULTS / "feature_importance.png", dpi=140)


if __name__ == "__main__":
    main()
