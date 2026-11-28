import numpy as np
import pandas as pd
import pytest

from p028 import ordinal as O


def sim(n=6000, seed=0, b1=0.8, b2=0.8):
    rng = np.random.default_rng(seed)
    x = rng.binomial(1, 0.4, n).astype(float)
    z = rng.normal(size=n)
    # generalised ordered logit: different effect of x at each cutpoint
    p1 = 1 / (1 + np.exp(-(1.5 + b1 * x + 0.3 * z)))
    p2 = 1 / (1 + np.exp(-(-0.8 + b2 * x + 0.3 * z)))
    u = rng.random(n)
    y = (u < p1).astype(int) + (u < np.minimum(p2, p1)).astype(int)
    return y, pd.DataFrame({"x": x, "z": z})


def test_ordered_logit_recovers_common_effect():
    y, X = sim()
    f = O.ordered_logit(y, X)
    assert f.params["x"] == pytest.approx(0.8, abs=0.15)


def test_brant_detects_non_proportional():
    y, X = sim(b1=0.1, b2=1.2, seed=1)
    diff, z, stat, _ = O.brant(y, X, 60, 0)
    assert abs(z["x"]) > 3
    y, X = sim(seed=2)
    diff, z, stat, _ = O.brant(y, X, 60, 0)
    assert abs(z["x"]) < 3


def test_ame_sign():
    y, X = sim()
    f = O.ordered_logit(y, X)
    assert O.ame_ordered(f, X, "x", 2) > 0 and O.ame_ordered(f, X, "x", 0) < 0
