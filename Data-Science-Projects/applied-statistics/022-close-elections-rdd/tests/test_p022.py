import numpy as np
import pandas as pd
import pytest

from p022 import decompose as D


def sim(n=20000, seed=0, gamma=40, pi1=0.5, affect=0.0):
    rng = np.random.default_rng(seed)
    lag = rng.uniform(0.2, 0.8, n)
    lagwin = (lag > 0.5).astype(float)
    p_win = 0.25 + pi1 * lagwin + 0.4 * (lag - 0.5)
    win = (rng.random(n) < p_win).astype(float)
    vs = np.where(win == 1, rng.uniform(0.5, 0.8, n), rng.uniform(0.2, 0.5, n))
    score = 30 + gamma * win + affect * lagwin + 20 * (vs - 0.5) + rng.normal(0, 10, n)
    return pd.DataFrame({"demvoteshare": vs, "lagdemvoteshare": lag, "democrat": win, "score": score, "cluster": np.arange(n) // 2})


def test_pure_elect_effect():
    d = sim()
    r = D.lmb(d, 0.1)
    assert r["gamma"]["estimate"] == pytest.approx(40, abs=4)
    assert r["pi1"]["estimate"] == pytest.approx(0.5, abs=0.07)
    assert abs(r["affect"]) < 5
    assert r["elect"] + r["affect"] == pytest.approx(r["total"]["estimate"])


def test_affect_detected():
    d = sim(affect=10, seed=1)
    r = D.lmb(d, 0.1)
    assert r["affect"] == pytest.approx(10, abs=5)


def test_density_flat():
    rng = np.random.default_rng(2)
    r = D.density_jump(rng.uniform(-0.5, 0.5, 50000), 0.01, 0.2)
    assert abs(r["estimate"]) < 3 * r["se"] + 0.05
