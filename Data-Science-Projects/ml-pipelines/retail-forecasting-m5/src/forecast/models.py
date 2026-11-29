"""Baselines every forecast must beat, and the global LightGBM model."""
from __future__ import annotations

import inspect

import lightgbm as lgb
import numpy as np

from .features import CATEGORICAL


def baselines(history: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    """Classical forecasts from ``history`` (series x days, ending at the cutoff)."""
    reps = -(-horizon // 7)
    last_week = history[:, -7:]
    weekday_mean = history[:, -56:].reshape(len(history), 8, 7).mean(axis=1)
    return {
        "Naive (last day)": np.repeat(history[:, -1:], horizon, axis=1),
        "Seasonal naive (last week)": np.tile(last_week, reps)[:, :horizon],
        "Weekday mean (8 weeks)": np.tile(weekday_mean, reps)[:, :horizon],
        "Moving average (28 days)": np.repeat(history[:, -28:].mean(axis=1, keepdims=True), horizon, axis=1),
    }


def quantile_baseline(history: np.ndarray, horizon: int, q: float) -> np.ndarray:
    """Per-series empirical quantile of the last 56 days, held flat."""
    return np.repeat(np.quantile(history[:, -56:], q, axis=1, keepdims=True), horizon, axis=1)


def fit_lgbm(X_tr, y_tr, params: dict, seed: int, X_val=None, y_val=None,
             quantile: float | None = None) -> lgb.LGBMRegressor:
    """Fit LightGBM. With a validation set, stop early; without one, use
    ``n_estimators`` as given (used when refitting on all history)."""
    params = dict(params)
    patience = params.pop("early_stopping_rounds", None)
    if quantile is not None:
        params.pop("tweedie_variance_power", None)
        params.update(objective="quantile", alpha=quantile)
    model = lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, **params)
    kw = {"categorical_feature": CATEGORICAL}
    if X_val is not None:
        # LightGBM >= 4.7 renamed eval_set to eval_X / eval_y.
        if "eval_X" in inspect.signature(model.fit).parameters:
            kw.update(eval_X=X_val, eval_y=y_val)
        else:
            kw.update(eval_set=[(X_val, y_val)])
        kw["callbacks"] = [lgb.early_stopping(patience, verbose=False)]
    return model.fit(X_tr, y_tr, **kw)


def n_trees(model: lgb.LGBMRegressor) -> int:
    return int(model.best_iteration_ or model.n_estimators)
