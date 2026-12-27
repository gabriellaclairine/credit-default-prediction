"""Shared by the notebook and the API, so training and serving use exactly the same features and the same decision rule."""
import numpy as np
import pandas as pd

# Cost assumptions (arbitrary units per applicant): approving a defaulter, rejecting a good applicant, one manual review.
# The real costs are unknown; the notebook only uses them to place the two thresholds.
L, M, R = 10, 1, 0.5
REVIEW_CAP = 0.20  # at most 20% of applicants go to manual review


def prepare(df: pd.DataFrame, cats: dict) -> pd.DataFrame:
    """Raw application columns -> model features. Missing columns become NaN; text columns use the category lists fixed at training."""
    df = df.copy()
    for col, levels in cats.items():
        df[col] = pd.Categorical(df[col], categories=levels)
    num = [c for c in df.columns if c not in cats]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df = df.copy()  # defragment before adding columns

    def ratio(a, b):
        return df[a] / df[b].replace(0, np.nan)

    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)  # 365243 is a placeholder for "not employed"
    df["CREDIT_INCOME_RATIO"] = ratio("AMT_CREDIT", "AMT_INCOME_TOTAL")
    df["ANNUITY_INCOME_RATIO"] = ratio("AMT_ANNUITY", "AMT_INCOME_TOTAL")
    df["CREDIT_TERM"] = ratio("AMT_CREDIT", "AMT_ANNUITY")
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_PROD"] = ext.prod(axis=1, skipna=False)
    return df


def decide(p: float, t1: float, t2: float) -> str:
    """Two thresholds: approve below t1, reject from t2 upward, manual review in between."""
    if p < t1:
        return "approve"
    return "reject" if p >= t2 else "review"
