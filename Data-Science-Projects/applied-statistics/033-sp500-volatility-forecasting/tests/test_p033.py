import numpy as np
import pandas as pd
import pytest

from p033 import var as V


def test_kupiec_and_christoffersen():
    rng = np.random.default_rng(0)
    hits = rng.random(5000) < 0.01
    lr, p = V.kupiec(hits, 0.01)
    assert p > 0.01
    lr2, p2 = V.kupiec(rng.random(5000) < 0.03, 0.01)
    assert p2 < 1e-6
    clustered = np.zeros(5000, bool)
    clustered[100:150] = True
    assert V.christoffersen(clustered)[1] < 1e-6
    assert V.christoffersen(hits)[1] > 0.01


def test_ewma_and_parkinson():
    r = np.ones(50)
    s2 = V.ewma_variance(r, 0.9, 0.0)
    assert s2[1] == pytest.approx(0.1) and s2[-1] < 1
    assert V.parkinson(np.array([101.0]), np.array([100.0]))[0] == pytest.approx((100 * np.log(1.01)) ** 2 / (4 * np.log(2)))


def test_tick_loss_minimised_at_true_quantile():
    rng = np.random.default_rng(1)
    r = rng.normal(size=20000)
    q_true = -2.326
    assert V.tick_loss(r, q_true, 0.01) < V.tick_loss(r, -1.5, 0.01)
    assert V.tick_loss(r, q_true, 0.01) < V.tick_loss(r, -3.2, 0.01)


def test_har_design():
    rv = pd.Series(np.arange(1, 40, dtype=float))
    X = V.har_design(rv)
    assert np.isclose(X.d.iloc[30], np.log(30)) and np.isclose(X.w.iloc[30], np.log(np.arange(26, 31)).mean())
