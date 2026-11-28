"""Nested logistic models, cross-validated discrimination and average marginal effects."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def cv_logit(df: pd.DataFrame, formula: str, y: str, n_folds: int, seed: int) -> dict:
    """Out-of-fold AUC and log loss for a logistic formula."""
    p = np.zeros(len(df))
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(df, df[y]):
        fit = smf.logit(formula, df.iloc[tr]).fit(disp=0, maxiter=200)
        p[te] = fit.predict(df.iloc[te]).to_numpy()
    return {"auc": roc_auc_score(df[y], p), "logloss": log_loss(df[y], p), "pred": p}


def ame_sd(fit, df: pd.DataFrame, var: str) -> float:
    """Average change in predicted probability for a one-SD increase in `var` (others as observed)."""
    sd = df[var].std()
    hi = df.copy()
    hi[var] = hi[var] + sd
    return float(np.mean(fit.predict(hi) - fit.predict(df)))


def ame_binary(fit, df: pd.DataFrame, var: str) -> float:
    one, zero = df.copy(), df.copy()
    one[var], zero[var] = 1, 0
    return float(np.mean(fit.predict(one) - fit.predict(zero)))
