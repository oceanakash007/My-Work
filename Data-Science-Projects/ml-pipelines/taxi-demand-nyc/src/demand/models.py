"""Baselines every forecast must beat, and the global LightGBM model."""
from __future__ import annotations

import inspect

import lightgbm as lgb
import numpy as np

from .features import CATEGORICAL


def baselines(counts: np.ndarray, first: int, last: int) -> dict[str, np.ndarray]:
    """Day-ahead baselines for hours ``first..last``; each uses data at least 24 h old."""
    def lag(k):
        return counts[:, first - k: last + 1 - k]
    return {
        "Same hour yesterday": lag(24),
        "Same hour last week": lag(168),
        "Same hour, mean of 4 weeks": np.mean([lag(k) for k in (168, 336, 504, 672)], axis=0),
    }


def fit_lgbm(X_tr, y_tr, params: dict, seed: int, X_val=None, y_val=None,
             quantile: float | None = None) -> lgb.LGBMRegressor:
    """Fit LightGBM. With a validation set, stop early; without one, use
    ``n_estimators`` as given (used when refitting on all history)."""
    params = dict(params)
    patience = params.pop("early_stopping_rounds", None)
    if quantile is not None:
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
