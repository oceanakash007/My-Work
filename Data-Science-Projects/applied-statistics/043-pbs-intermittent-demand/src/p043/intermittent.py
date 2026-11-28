"""Intermittent-demand forecasting methods, demand classification and scaled error measures."""
from __future__ import annotations

import numpy as np


def croston(y, h, alpha=0.1, variant="croston"):
    """Croston's method; variant 'sba' applies the Syntetos-Boylan (1 - alpha/2) debiasing.

    Returns a flat forecast of length h. Series with no demand get a zero forecast.
    """
    y = np.asarray(y, float)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    z = y[nz[0]]
    p = nz[0] + 1.0
    q = 1
    for t in range(nz[0] + 1, len(y)):
        if y[t] > 0:
            z = z + alpha * (y[t] - z)
            p = p + alpha * (q - p)
            q = 1
        else:
            q += 1
    f = z / p
    if variant == "sba":
        f *= 1 - alpha / 2
    return np.full(h, f)


def tsb(y, h, alpha=0.1, beta=0.1):
    """Teunter-Syntetos-Babai: smooth demand probability every period, size only on demand."""
    y = np.asarray(y, float)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    z = y[nz[0]]
    p = len(nz) / len(y)
    for t in range(len(y)):
        d = float(y[t] > 0)
        p = p + beta * (d - p)
        if d:
            z = z + alpha * (y[t] - z)
    return np.full(h, p * z)


def ses(y, h, alpha):
    y = np.asarray(y, float)
    level = y[0]
    for v in y[1:]:
        level = level + alpha * (v - level)
    return np.full(h, level)


def ses_opt(y, h, grid):
    """SES with alpha chosen from a grid by in-sample one-step squared error."""
    y = np.asarray(y, float)
    best, best_a = np.inf, grid[0]
    for a in grid:
        level, sse = y[0], 0.0
        for v in y[1:]:
            sse += (v - level) ** 2
            level = level + a * (v - level)
        if sse < best:
            best, best_a = sse, a
    return ses(y, h, best_a), best_a


def classify(y, adi_cut=1.32, cv2_cut=0.49):
    """Syntetos-Boylan-Croston classification from the average inter-demand interval (ADI)
    and the squared coefficient of variation of non-zero demand sizes (CV^2)."""
    y = np.asarray(y, float)
    nz = y[y > 0]
    if len(nz) < 2:
        return "lumpy", np.inf, np.nan
    adi = len(y) / len(nz)
    cv2 = (nz.std() / nz.mean()) ** 2
    if adi < adi_cut:
        cls = "smooth" if cv2 < cv2_cut else "erratic"
    else:
        cls = "intermittent" if cv2 < cv2_cut else "lumpy"
    return cls, adi, cv2


def scales(y, m=1):
    """In-sample scale for MASE (mean absolute lag-m difference) and RMSSE (mean squared)."""
    y = np.asarray(y, float)
    d = y[m:] - y[:-m]
    return np.mean(np.abs(d)), np.mean(d ** 2)


def errors(actual, fc, y_train):
    mae_s, mse_s = scales(y_train)
    e = np.asarray(actual, float) - np.asarray(fc, float)
    return {
        "mase": np.mean(np.abs(e)) / mae_s if mae_s > 0 else np.nan,
        "rmsse": np.sqrt(np.mean(e ** 2) / mse_s) if mse_s > 0 else np.nan,
        "sbias": -np.mean(e) / mae_s if mae_s > 0 else np.nan,  # positive = over-forecast
    }
