"""Data drift with the Population Stability Index (PSI): do new applicants still look like the training data?

Rule of thumb used in credit risk: below 0.10 stable, 0.10 to 0.25 watch, above 0.25 alert.
"""
import numpy as np
import pandas as pd

WATCH, ALERT = 0.10, 0.25


def make_reference(df: pd.DataFrame, bins: int = 10) -> dict:
    """Store only the share of applicants per bin, never the applicants themselves."""
    ref = {}
    for col in df:
        if pd.api.types.is_numeric_dtype(df[col]):
            edges = np.unique(np.nanquantile(df[col].astype(float), np.linspace(0, 1, bins + 1)[1:-1])).tolist()
            ref[col] = {"edges": edges}
        else:
            ref[col] = {"levels": sorted(df[col].dropna().unique().tolist())}
        ref[col]["share"] = shares(df[col], ref[col]).round(6).tolist()
    return ref


def shares(values: pd.Series, spec: dict) -> np.ndarray:
    """Share per bin. The last bin counts missing values, so a field that stops arriving is also drift."""
    missing = values.isna().to_numpy()
    if "edges" in spec:
        n = len(spec["edges"]) + 1
        codes = np.searchsorted(spec["edges"], pd.to_numeric(values, errors="coerce").to_numpy(float), side="right")
    else:
        n = len(spec["levels"]) + 1  # one extra bin for categories never seen in training
        codes = pd.Categorical(values, categories=spec["levels"]).codes.astype(int)
        codes = np.where(codes < 0, n - 1, codes)
    return np.bincount(np.where(missing, n, codes), minlength=n + 1) / len(values)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def report(batch: pd.DataFrame, ref: dict) -> pd.DataFrame:
    rows = [(col, psi(np.array(spec["share"]), shares(batch[col], spec))) for col, spec in ref.items()]
    out = pd.DataFrame(rows, columns=["field", "psi"]).sort_values("psi", ascending=False, ignore_index=True)
    out["status"] = np.select([out.psi >= ALERT, out.psi >= WATCH], ["alert", "watch"], "stable")
    return out
