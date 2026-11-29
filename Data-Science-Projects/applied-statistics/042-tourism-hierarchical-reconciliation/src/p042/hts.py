"""Hierarchical time series: summing matrix, base ETS forecasts and linear reconciliation (BU, TD, OLS, WLS, MinT-shrink)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def summing_matrix(bottom: pd.DataFrame, levels: list[str]) -> tuple[np.ndarray, list]:
    """bottom: one row per bottom series with columns for each grouping level (e.g. State). Returns S (n x m) and labels."""
    m = len(bottom)
    rows, labels = [np.ones(m)], [("Total", "Total")]
    for lv in levels:
        for g in sorted(bottom[lv].unique()):
            rows.append((bottom[lv] == g).to_numpy().astype(float))
            labels.append((lv, g))
    rows += list(np.eye(m))
    labels += [("Bottom", b) for b in bottom.index]
    return np.vstack(rows), labels


def ets_forecast(y: np.ndarray, h: int, m: int = 4):
    """Additive damped ETS with additive seasonality on sqrt scale (handles zeros); returns forecast and in-sample residuals."""
    z = np.sqrt(np.maximum(y, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = ExponentialSmoothing(z, trend="add", damped_trend=True, seasonal="add", seasonal_periods=m, initialization_method="estimated").fit()
    fc = np.maximum(f.forecast(h), 0) ** 2
    fitted = np.maximum(f.fittedvalues, 0) ** 2
    return fc, y - fitted


def reconcile(S: np.ndarray, yhat: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Trace-minimisation reconciliation: y_tilde = S (S' W^-1 S)^-1 S' W^-1 y_hat  (yhat: n x h)."""
    Wi = np.linalg.pinv(W)
    G = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
    return S @ (G @ yhat)


def bottom_up(S, yhat):
    m = S.shape[1]
    return S @ yhat[-m:]


def top_down_proportions(S, yhat, hist_bottom: np.ndarray):
    """Top-down with average historical proportions of the bottom series in the total."""
    p = (hist_bottom / hist_bottom.sum(0, keepdims=True)).mean(1)
    return S @ np.outer(p, yhat[0])


def shrink_cov(E: np.ndarray) -> np.ndarray:
    """Schafer-Strimmer shrinkage of the residual covariance towards its diagonal (E: T x n)."""
    T = E.shape[0]
    Ec = E - E.mean(0)
    s = Ec.T @ Ec / T
    sd = np.sqrt(np.diag(s))
    sd[sd == 0] = 1e-8
    Z = Ec / sd
    R = Z.T @ Z / T
    W = (Z ** 2).T @ (Z ** 2) / T - R ** 2
    off = ~np.eye(R.shape[0], dtype=bool)
    lam = np.clip(W[off].sum() * T / (T - 1) ** 2 / max((R[off] ** 2).sum(), 1e-12), 0, 1)
    Rs = (1 - lam) * R
    np.fill_diagonal(Rs, 1.0)
    return Rs * np.outer(sd, sd), lam
