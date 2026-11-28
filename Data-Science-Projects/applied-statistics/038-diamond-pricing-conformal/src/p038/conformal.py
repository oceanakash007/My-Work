"""Split conformal, locally weighted (normalised) conformal and conformalised quantile regression (CQR)."""
from __future__ import annotations

import numpy as np


def qhat(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(k, n) - 1])


def split_conformal(y_cal, f_cal, f_test, alpha):
    q = qhat(np.abs(y_cal - f_cal), alpha)
    return f_test - q, f_test + q


def normalised_conformal(y_cal, f_cal, s_cal, f_test, s_test, alpha):
    """Scores |y - f| / s with a fitted scale s (e.g. predicted absolute residual)."""
    q = qhat(np.abs(y_cal - f_cal) / s_cal, alpha)
    return f_test - q * s_test, f_test + q * s_test


def cqr(y_cal, lo_cal, hi_cal, lo_test, hi_test, alpha):
    """Romano, Patterson and Candes (2019): scores max(lo - y, y - hi)."""
    q = qhat(np.maximum(lo_cal - y_cal, y_cal - hi_cal), alpha)
    return lo_test - q, hi_test + q


def coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))
