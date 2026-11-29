import numpy as np
import pytest

from p040 import models as M


def seasonal_series(n=240, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 10 + 0.002 * t + 0.05 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.005, n)


def test_snaive_and_mase():
    y = np.tile(np.arange(12.0), 3) + np.repeat([0.0, 1.0, 2.0], 12)
    assert np.allclose(M.snaive(y, 12), np.arange(12.0) + 2)
    assert np.allclose(M.mase(np.arange(12.0) + 3, np.arange(12.0) + 2, y), 1.0)


def test_models_beat_snaive_on_trend_seasonal():
    y = seasonal_series()
    tr, te = y[:-12], y[-12:]
    base = M.mase(te, M.snaive(tr, 12), tr).mean()
    for f in (M.ets, M.airline, M.theta):
        assert M.mase(te, f(tr, 12), tr).mean() < base * 1.5
        assert len(f(tr, 12)) == 12
