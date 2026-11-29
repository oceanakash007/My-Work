"""Volatility models, Value-at-Risk forecasts and backtests (Kupiec, Christoffersen), quantile and QLIKE losses."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def parkinson(high, low):
    """Parkinson (1980) daily variance estimate from the log range (in squared percent)."""
    return (100 * np.log(high / low)) ** 2 / (4 * np.log(2))


def ewma_variance(r: np.ndarray, lam: float, init: float) -> np.ndarray:
    """One-step-ahead EWMA variance: s2[t] uses returns up to t-1."""
    s2 = np.empty(len(r))
    s2[0] = init
    for t in range(1, len(r)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2
    return s2


def har_design(rv: pd.Series) -> pd.DataFrame:
    """HAR regressors (Corsi 2009) on log realised measure: daily, weekly and monthly averages, lagged one day."""
    lrv = np.log(rv.clip(lower=1e-6))
    return pd.DataFrame({"d": lrv.shift(1), "w": lrv.rolling(5).mean().shift(1), "m": lrv.rolling(22).mean().shift(1)})


def kupiec(hits: np.ndarray, alpha: float) -> tuple[float, float]:
    n, x = len(hits), int(hits.sum())
    pi = x / n
    if x == 0:
        ll1 = n * np.log(1 - alpha)
        lr = -2 * (ll1 - 0)
    else:
        lr = -2 * ((n - x) * np.log(1 - alpha) + x * np.log(alpha) - (n - x) * np.log(1 - pi) - x * np.log(pi))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray) -> tuple[float, float]:
    """Independence test of violations (first-order Markov)."""
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00, n01 = np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))
    n10, n11 = np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    def ll(k, q):
        return k * np.log(q) if k > 0 and q > 0 else 0.0
    l0 = ll(n00 + n10, 1 - p) + ll(n01 + n11, p)
    l1 = ll(n00, 1 - p01) + ll(n01, p01) + ll(n10, 1 - p11) + ll(n11, p11)
    lr = -2 * (l0 - l1)
    return float(lr), float(stats.chi2.sf(lr, 1))


def tick_loss(r, q, alpha):
    """Quantile (pinball) loss for a VaR forecast q (a return quantile, negative for losses)."""
    u = r - q
    return float(np.mean((alpha - (u < 0)) * u))


def qlike(r2, s2):
    """QLIKE loss for variance forecasts s2 against a squared-return proxy r2 (Patton 2011)."""
    return float(np.mean(np.log(s2) + r2 / s2))
