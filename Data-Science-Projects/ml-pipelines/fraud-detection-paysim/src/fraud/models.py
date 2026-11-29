"""Baselines and the gradient-boosted model."""
from __future__ import annotations

import inspect

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def rule_flag(df: pd.DataFrame) -> np.ndarray:
    """The incumbent rule shipped with the data (isFlaggedFraud)."""
    return df["isFlaggedFraud"].to_numpy().astype(float)


def rule_drain(df: pd.DataFrame) -> np.ndarray:
    """Analyst heuristic: a TRANSFER / CASH_OUT that empties the account."""
    t = df["type"].astype(str)
    hit = t.isin(["TRANSFER", "CASH_OUT"]) & (df["oldbalanceOrg"] > 0) & (df["amount"] >= df["oldbalanceOrg"])
    return hit.to_numpy().astype(float)


def fit_logistic(X, y, params: dict, seed: int):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=params["C"], max_iter=params["max_iter"],
                           class_weight="balanced", random_state=seed),
    )
    return model.fit(X, y)


def fit_lightgbm(X_tr, y_tr, X_val, y_val, params: dict, seed: int) -> lgb.LGBMClassifier:
    """LightGBM with early stopping on validation PR-AUC.

    Classes are deliberately not re-weighted: that keeps the scores close to
    probabilities, and the operating point is set by the cost model instead.
    """
    params = dict(params)
    patience = params.pop("early_stopping_rounds")
    model = lgb.LGBMClassifier(objective="binary", metric="None", random_state=seed, n_jobs=-1,
                               verbose=-1, **params)
    # LightGBM >= 4.7 renamed eval_set to eval_X / eval_y.
    if "eval_X" in inspect.signature(model.fit).parameters:
        eval_kw = {"eval_X": X_val, "eval_y": y_val}
    else:
        eval_kw = {"eval_set": [(X_val, y_val)]}
    model.fit(X_tr, y_tr, eval_metric="average_precision",
              callbacks=[lgb.early_stopping(patience, verbose=False)], **eval_kw)
    return model
