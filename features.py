"""Feature engineering shared by train.py and predict.py."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Left out on purpose: a credit decision should not depend on sex or nationality.
SENSITIVE = ["personal_status_sex", "foreign_worker"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=SENSITIVE, errors="ignore").copy()
    df["monthly_payment"] = df["amount"] / df["duration"]
    df["amount_per_age"] = df["amount"] / df["age"]
    df["long_loan"] = (df["duration"] > 24).astype(int)
    df["weak_checking"] = df["status"].isin(["... < 100 DM", "0 <= ... < 200 DM"]).astype(int)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
