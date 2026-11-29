"""Seasonal naive, damped ETS, airline SARIMA and Theta forecasts on log scale, with MASE."""
from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def snaive(y: np.ndarray, h: int, m: int = 12) -> np.ndarray:
    return np.array([y[len(y) - m + (i % m)] for i in range(h)])


def ets(y, h, m=12):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=m, initialization_method="estimated").fit()
    return f.forecast(h)


def airline(y, h, m=12):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, m)).fit(disp=False)
    return f.forecast(h)


def theta(y, h, m=12):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = ThetaModel(y, period=m, deseasonalize=True, method="additive").fit()
    return np.asarray(f.forecast(h))


def mase(actual, fc, insample, m=12):
    scale = np.mean(np.abs(insample[m:] - insample[:-m]))
    return np.abs(actual - fc) / scale if scale > 0 else np.full(len(actual), np.nan)
