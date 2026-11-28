"""Day-ahead forecasts of 5-minute call arrivals."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def same_weekday(hist: np.ndarray, wd: np.ndarray, target_wd: int, k: int) -> np.ndarray:
    """Mean intraday profile of the last k days with the target weekday (hist: days x slots)."""
    idx = np.flatnonzero(wd == target_wd)[-k:]
    return hist[idx].mean(0)


def glm_design(wd: np.ndarray, n_slots: int, block: int) -> pd.DataFrame:
    days = len(wd)
    slot = np.tile(np.arange(n_slots), days)
    w = np.repeat(wd, n_slots)
    t = np.repeat(np.arange(days), n_slots) / max(days - 1, 1)
    X = pd.DataFrame({"slot": slot.astype(str), "wd": w.astype(str), "wdblock": (w.astype(str) + "_" + (slot // block).astype(str)), "trend": t})
    return X


def glm_forecast(hist, wd, target_wd, block=6):
    """Poisson GLM: slot + weekday x half-hour block + linear trend, fitted to recent days."""
    n_days, n_slots = hist.shape
    X = glm_design(np.r_[wd, target_wd], n_slots, block)
    D = pd.get_dummies(X[["slot", "wdblock"]], drop_first=True, dtype=float)
    D["trend"] = X.trend.to_numpy()
    D.insert(0, "const", 1.0)
    Xtr, Xte = D.iloc[: n_days * n_slots], D.iloc[n_days * n_slots:]
    y = hist.ravel()
    fit = sm.GLM(y, Xtr, family=sm.families.Poisson()).fit()
    mu_tr = fit.fittedvalues.to_numpy()
    # NB2 dispersion by moments on in-sample residuals
    alpha = max(np.mean(((y - mu_tr) ** 2 - mu_tr) / mu_tr ** 2), 1e-6)
    return fit.predict(Xte).to_numpy(), alpha, float(fit.pearson_chi2 / fit.df_resid)


def nb_quantile(mu, alpha, q):
    """Quantile of a negative binomial with mean mu and variance mu + alpha mu^2."""
    n = 1.0 / alpha
    p = n / (n + mu)
    return stats.nbinom.ppf(q, n, p)
