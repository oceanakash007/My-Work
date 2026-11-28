"""Direct multi-horizon global model: one LightGBM trained on windows from all series, normalised by recent level."""
from __future__ import annotations

import numpy as np
import pandas as pd


def windows(logy: np.ndarray, months: np.ndarray, n_lags: int, h_max: int, end: int):
    """Training rows from a single log series using data up to index `end` (inclusive).

    For each anchor t (needs n_lags history) and horizon h with t + h <= end: features = last n_lags values minus the
    level (mean of last 12), month of the target, horizon; target = y[t+h] - level."""
    X, Y = [], []
    for t in range(n_lags - 1, end):
        lv = logy[t - 11:t + 1].mean()
        lags = logy[t - n_lags + 1:t + 1][::-1] - lv
        for h in range(1, h_max + 1):
            if t + h > end:
                break
            X.append(np.r_[lags, months[t + h], h])
            Y.append(logy[t + h] - lv)
    return np.array(X), np.array(Y)


def forecast_rows(logy: np.ndarray, months_future: np.ndarray, n_lags: int, h_max: int):
    t = len(logy) - 1
    lv = logy[t - 11:t + 1].mean()
    lags = logy[t - n_lags + 1:t + 1][::-1] - lv
    X = np.array([np.r_[lags, months_future[h - 1], h] for h in range(1, h_max + 1)])
    return X, lv
