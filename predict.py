"""Score applicants from a CSV that has the same columns as the dataset.

Usage: python predict.py data/sample_applicants.csv
"""
import sys

import joblib
import pandas as pd

from features import engineer

bundle = joblib.load("models/credit_model.joblib")
applicants = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/sample_applicants.csv")
risk = bundle["model"].predict_proba(engineer(applicants))[:, 1]
for i, r in enumerate(risk, 1):
    decision = "HIGH RISK" if r >= bundle["threshold"] else "LOW RISK"
    print(f"Applicant {i}: risk score {r:.2f} -> {decision}")
