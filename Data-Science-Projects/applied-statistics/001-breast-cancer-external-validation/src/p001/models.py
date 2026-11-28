"""Prediction models. Each exposes fit(X, time, event), risk(X, t) and lp(X).

``risk(X, t)`` is the predicted probability of an RFS event by time t.
``lp(X)`` is a linear-predictor-like score on the log cumulative hazard scale,
used for the calibration slope (for the forest it is log(-log S(t)) at the horizon).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import k_fold_cross_validation
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv


class Cox:
    def __init__(self, penalizer: float = 0.0, columns: list[str] | None = None, name: str = "Cox"):
        self.penalizer, self.columns, self.name = penalizer, columns, name

    def fit(self, X: pd.DataFrame, time, event):
        cols = self.columns or list(X.columns)
        d = X[cols].assign(time=np.asarray(time), event=np.asarray(event))
        self.m = CoxPHFitter(penalizer=self.penalizer, l1_ratio=0.0).fit(d, "time", "event")
        self.cols = cols
        return self

    def lp(self, X):
        return np.asarray(self.m.predict_log_partial_hazard(X[self.cols])).ravel()

    def risk(self, X, t):
        s = self.m.predict_survival_function(X[self.cols], times=[t])
        return 1 - np.asarray(s).ravel()

    def survival(self, X, times):
        return np.asarray(self.m.predict_survival_function(X[self.cols], times=times)).T


def choose_penalizer(X, time, event, grid, folds: int, seed: int) -> tuple[float, dict]:
    """Ridge penalty by k-fold cross-validated concordance on the development data."""
    scores = {}
    d = X.assign(time=np.asarray(time), event=np.asarray(event))
    for pen in grid:
        np.random.seed(seed)
        s = k_fold_cross_validation(CoxPHFitter(penalizer=pen, l1_ratio=0.0), d, "time", "event",
                                    k=folds, scoring_method="concordance_index", seed=seed)
        scores[pen] = float(np.mean(s))
    best = max(scores, key=scores.get)
    return best, scores


class Forest:
    name = "Random survival forest"

    def __init__(self, seed: int, **params):
        self.seed, self.params = seed, params

    def fit(self, X, time, event):
        self.m = RandomSurvivalForest(random_state=self.seed, n_jobs=-1, **self.params)
        self.m.fit(X.values, Surv.from_arrays(np.asarray(event).astype(bool), np.asarray(time)))
        return self

    def survival(self, X, times):
        fns = self.m.predict_survival_function(X.values)
        lo, hi = fns[0].x[0], fns[0].x[-1]
        return np.array([[f(min(max(t, lo), hi)) for t in times] for f in fns])

    def risk(self, X, t):
        return 1 - self.survival(X, [t])[:, 0]

    def lp(self, X, t: float | None = None):
        s = np.clip(self.survival(X, [t or self.horizon])[:, 0], 1e-6, 1 - 1e-6)
        return np.log(-np.log(s))
