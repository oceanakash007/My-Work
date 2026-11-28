import numpy as np
import pandas as pd
import pytest

from p016 import causal


def confounded(n=6000, effect=0.2, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.4, n)
    p = 1 / (1 + np.exp(-(0.3 + 1.0 * x1 + 0.8 * x2)))
    t = rng.binomial(1, p)
    y = 3 + effect * t + 0.5 * x1 + 0.4 * x2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2}), np.ones(n)


def test_adjusted_estimators_recover_effect_unadjusted_does_not():
    d, w = confounded()
    covs = ["x1", "x2"]
    ps = causal.propensity(d, covs, "t", w, 0.01)
    assert causal.ate_unadjusted(d.y.to_numpy(), d.t.to_numpy(), w) > 0.4
    for est in [causal.ate_regression(d, "y", "t", covs, w), causal.ate_ipw(d.y.to_numpy(), d.t.to_numpy(), ps, w),
                causal.ate_aipw(d, "y", "t", covs, ps, w), causal.ate_entropy(d, "y", "t", covs, w)]:
        assert est == pytest.approx(0.2, abs=0.06)


def test_entropy_balance_hits_targets():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 3))
    target = np.array([0.2, -0.1, 0.3])
    wts = causal.entropy_balance(X, target, np.ones(500))
    assert np.allclose(wts @ X, target, atol=1e-6) and np.isclose(wts.sum(), 1)


def test_smd_and_weighted_moments():
    x = np.array([0, 1, 1, 2.0])
    t = np.array([0, 0, 1, 1])
    assert causal.smd(x, t, np.ones(4)) == pytest.approx(2.0)
    assert causal.wmean(np.array([1, 3.0]), np.array([3, 1.0])) == pytest.approx(1.5)


def test_oster_no_movement_means_no_adjustment():
    d, w = confounded(effect=0.2)
    o = causal.oster(d, "y", "t", ["x1", "x2"], w)
    assert o["beta_short"] > o["beta_long"]
    assert o["beta_star"] < o["beta_long"]
    assert o["delta_zero"] > 0
