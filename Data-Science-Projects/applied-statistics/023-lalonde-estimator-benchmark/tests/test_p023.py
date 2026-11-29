import numpy as np
import pandas as pd
import pytest

from p023 import estimators as E


def sim(n1=300, n0=5000, att=1.5, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(1.0, 1.0, n0)
    x1 = rng.normal(0.0, 1.0, n1)          # treated are lower on x (like NSW vs CPS)
    x = np.r_[x1, x0]
    t = np.r_[np.ones(n1), np.zeros(n0)]
    y = 2 + 3 * x + att * t + rng.normal(0, 1, n1 + n0)
    return y, t, x[:, None]


def test_estimators_recover_att_naive_does_not():
    y, t, X = sim()
    e = E.pscore(X, t, 1e-4)
    assert E.naive(y, t) < -1
    for est in [E.ols(y, t, X), E.ipw_att(y, t, e), E.aipw_att(y, t, X, e), E.nn_match_att(y, t, e)[0], E.entropy_att(y, t, X)[0]]:
        assert est == pytest.approx(1.5, abs=0.4)


def test_entropy_balances():
    y, t, X = sim(seed=1)
    _, imb = E.entropy_att(y, t, X)
    assert imb < 1e-3


def test_features_dw():
    d = pd.DataFrame({c: [1.0, 0.0] for c in E.BASIC})
    d["re74"] = [0.0, 5000.0]
    X = E.features(d, "dw")
    assert X.u74.tolist() == [1, 0] and "educ_re74" in X
