"""Functional demographic forecasting: Lee-Carter and Hyndman-Ullah-style FPCA models."""
from __future__ import annotations

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def smooth_ages(L: np.ndarray, ages: np.ndarray, bw: float) -> np.ndarray:
    """Gaussian-kernel smoothing of each year's log-rate curve across age (rows = years)."""
    if bw <= 0:
        return L
    W = np.exp(-0.5 * ((ages[:, None] - ages[None, :]) / bw) ** 2)
    W /= W.sum(1, keepdims=True)
    return L @ W.T


def rwd(x: np.ndarray, h: int) -> np.ndarray:
    """Random walk with drift forecasts, 1..h steps."""
    drift = (x[-1] - x[0]) / (len(x) - 1)
    return x[-1] + drift * np.arange(1, h + 1)


def damped(x: np.ndarray, h: int) -> np.ndarray:
    try:
        return np.asarray(ExponentialSmoothing(x, trend="add", damped_trend=True, initialization_method="estimated").fit().forecast(h))
    except Exception:
        return rwd(x, h)


def fpca(L: np.ndarray, k: int):
    """Mean curve, k basis functions (ages) and scores (years) from an SVD of centred log rates."""
    mu = L.mean(0)
    U, s, Vt = np.linalg.svd(L - mu, full_matrices=False)
    scores = U[:, :k] * s[:k]
    var = s ** 2 / np.sum(s ** 2)
    return mu, Vt[:k], scores, var[:k]


def forecast_fdm(L: np.ndarray, h: int, k: int, method: str = "rwd") -> np.ndarray:
    mu, phi, sc, _ = fpca(L, k)
    f = rwd if method == "rwd" else damped
    fs = np.column_stack([f(sc[:, j], h) for j in range(k)])
    return mu + fs @ phi


def forecast_lee_carter(L: np.ndarray, h: int) -> np.ndarray:
    """Lee-Carter: log m(x,t) = a(x) + b(x) k(t); k(t) a random walk with drift; b normalised to sum 1."""
    a = L.mean(0)
    U, s, Vt = np.linalg.svd(L - a, full_matrices=False)
    b = Vt[0] / Vt[0].sum()
    kt = U[:, 0] * s[0] * Vt[0].sum()
    return a + np.outer(rwd(kt, h), b)


def forecast_agewise_rwd(L: np.ndarray, h: int) -> np.ndarray:
    return np.column_stack([rwd(L[:, j], h) for j in range(L.shape[1])])


def tfr(rates_per_1000: np.ndarray) -> np.ndarray:
    """Total fertility rate from single-year age-specific rates per 1000 women."""
    return rates_per_1000.sum(-1) / 1000.0
