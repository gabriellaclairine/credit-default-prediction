"""Compare models with 3-fold cross-validation and log every run to MLflow.

    python experiments.py            # then: mlflow ui

Only the 80% development part is used. The test set of the notebook stays out of every choice made here.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.credit import prepare

SEED, FOLDS, SEARCH_RUNS = 42, 3, 8
ENGINEERED = ["CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM", "EXT_SOURCE_MEAN", "EXT_SOURCE_PROD"]
EXTERNAL = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN", "EXT_SOURCE_PROD"]
SERVED = dict(learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.5, reg_lambda=5)  # the settings of the served model


def load_dev():
    app = pd.read_csv("data/raw/application_train.csv")
    y = app.pop("TARGET").to_numpy()
    app = app.drop(columns=["SK_ID_CURR", "CODE_GENDER"])
    cats = {c: sorted(app[c].dropna().unique().tolist()) for c in app.select_dtypes("object")}
    X_dev, _, y_dev, _ = train_test_split(prepare(app, cats), y, test_size=0.2, stratify=y, random_state=SEED)
    return X_dev, y_dev, list(cats)


def fit_logistic(X, y, cats, _params):
    num = [c for c in X.columns if c not in cats]
    model = make_pipeline(
        ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                           ("cat", OneHotEncoder(handle_unknown="ignore"), cats)]),
        LogisticRegression(max_iter=300))
    model.fit(X.astype({c: object for c in cats}), y)
    return lambda Z: model.predict_proba(Z.astype({c: object for c in cats}))[:, 1], None


def fit_lightgbm(X, y, _cats, params):
    # early stopping uses a slice of the training folds, so the scoring fold is never seen during training
    X_fit, X_stop, y_fit, y_stop = train_test_split(X, y, test_size=0.1, stratify=y, random_state=SEED)
    model = lgb.LGBMClassifier(n_estimators=2000, random_state=SEED, verbose=-1, n_jobs=8, **params)
    model.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], eval_metric="auc", callbacks=[lgb.early_stopping(100, verbose=False)])
    return lambda Z: model.predict_proba(Z)[:, 1], model.best_iteration_


def candidates():
    yield "logistic regression", "model", fit_logistic, {}, []
    yield "lightgbm default", "model", fit_lightgbm, {}, []
    yield "lightgbm served", "model", fit_lightgbm, SERVED, []
    yield "served without ratios", "features", fit_lightgbm, SERVED, ENGINEERED
    yield "served without external scores", "features", fit_lightgbm, SERVED, EXTERNAL
    yield "served without age", "features", fit_lightgbm, SERVED, ["DAYS_BIRTH"]
    # class weights distort the probabilities, so log loss gets worse from the first trees and would stop training: watch AUC only
    yield "served + class weights", "imbalance", fit_lightgbm, {**SERVED, "is_unbalance": True, "metric": "auc"}, []
    rng = np.random.default_rng(SEED)
    for i in range(1, SEARCH_RUNS + 1):
        yield f"random search {i}", "search", fit_lightgbm, dict(
            learning_rate=0.03, num_leaves=int(rng.integers(8, 64)), min_child_samples=int(rng.integers(20, 400)),
            subsample=round(float(rng.uniform(0.6, 1)), 2), subsample_freq=1,
            colsample_bytree=round(float(rng.uniform(0.2, 0.8)), 2), reg_lambda=round(float(10 ** rng.uniform(-1, 2)), 2)), []


def main():
    X, y, cats = load_dev()
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y))
    mlflow.set_experiment("credit-default")
    rows = []
    for name, group, fit, params, dropped in candidates():
        t, scores, trees = time.time(), [], []
        Xc = X.drop(columns=dropped)
        for tr, te in folds:
            predict, n_trees = fit(Xc.iloc[tr], y[tr], [c for c in cats if c in Xc], params)
            p = predict(Xc.iloc[te])
            scores.append((roc_auc_score(y[te], p), average_precision_score(y[te], p), brier_score_loss(y[te], p)))
            trees.append(n_trees)
        s = np.array(scores)
        row = {"run": name, "group": group, "auc": s[:, 0].mean(), "auc_std": s[:, 0].std(ddof=1), "pr_auc": s[:, 1].mean(),
               "brier": s[:, 2].mean(), "seconds": time.time() - t, **{f"auc_fold{i}": a for i, a in enumerate(s[:, 0], 1)}}
        rows.append({**row, "params": json.dumps(params)})
        with mlflow.start_run(run_name=name, tags={"group": group}):
            mlflow.log_params({**params, "dropped": ",".join(dropped) or "none", "features": Xc.shape[1], "trees": trees})
            mlflow.log_metrics({k: v for k, v in row.items() if isinstance(v, float)})
        print(f"{name:32s} AUC {row['auc']:.4f} +/- {row['auc_std']:.4f}  Brier {row['brier']:.4f}  {row['seconds']:.0f}s", flush=True)
        Path("reports").mkdir(exist_ok=True)
        pd.DataFrame(rows).round(5).to_csv("reports/experiments.csv", index=False)


if __name__ == "__main__":
    main()
