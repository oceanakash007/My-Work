"""Forecasting models for annual sunspot numbers (all on the square-root scale)."""
from __future__ import annotations

import numpy as np
import statsmodels.api as sm
from sklearn.neural_network import MLPRegressor
from statsmodels.tsa.ar_model import AutoReg, ar_select_order


def back(z):
    return np.maximum(z, 0) ** 2


def climatology(z, h):
    return np.full(h, z.mean())


def naive(z, h):
    return np.full(h, z[-1])


def ar_aic(z, h, max_lag):
    sel = ar_select_order(z, maxlag=max_lag, ic="aic", trend="c")
    lags = sel.ar_lags or [1]
    fit = AutoReg(z, lags=lags, trend="c").fit()
    return np.asarray(fit.predict(start=len(z), end=len(z) + h - 1)), max(lags)


def harmonic(z, h, period, K=2):
    """Fixed-period Fourier regression with AR(2) errors."""
    t = np.arange(len(z) + h)
    X = np.column_stack([f(2 * np.pi * k * t / period) for k in range(1, K + 1) for f in (np.sin, np.cos)])
    mod = sm.tsa.SARIMAX(z, exog=X[: len(z)], order=(2, 0, 0), trend="c").fit(disp=False)
    return np.asarray(mod.forecast(h, exog=X[len(z):]))


def nnar(z, h, p, size, reps, seed):
    """Neural network autoregression NNAR(p, size): average of `reps` networks, iterated forecasts."""
    s = z.std()
    m = z.mean()
    u = (z - m) / s
    X = np.column_stack([u[i: len(u) - p + i] for i in range(p)])
    y = u[p:]
    out = np.zeros(h)
    for r in range(reps):
        net = MLPRegressor(hidden_layer_sizes=(size,), alpha=1e-3, max_iter=3000, random_state=seed + r).fit(X, y)
        hist = list(u[-p:])
        for j in range(h):
            v = net.predict(np.array(hist[-p:])[None, :])[0]
            hist.append(v)
            out[j] += v
    return out / reps * s + m


def analog(z, h, w, k):
    """Nearest-neighbour analog: average continuation of the k past windows closest to the last w values."""
    last = z[-w:]
    cands = []
    for s in range(0, len(z) - w - h + 1):
        cands.append((np.sum((z[s: s + w] - last) ** 2), s))
    cands.sort()
    picks = [s for _, s in cands[:k]]
    return np.mean([z[s + w: s + w + h] for s in picks], axis=0)
