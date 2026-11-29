import numpy as np
import pandas as pd
import pytest

from p019 import rdd


def sim(n=60000, jump_d=-0.3, effect=0.2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(-20, 20, n) + 0.5
    above = x >= 0
    pd_ = 0.6 - 0.005 * x + jump_d * above
    d = (rng.random(n) < pd_).astype(float)
    y = 0.3 - 0.01 * x + effect * d + rng.normal(0, 0.3, n)
    return x, d, y


def test_sharp_recovers_jump():
    x, d, y = sim()
    r = rdd.sharp(d, x, 12)
    assert r["estimate"] == pytest.approx(-0.3, abs=0.03)
    r2 = rdd.sharp(d, x, 12, cluster=x)
    assert r2["estimate"] == pytest.approx(r["estimate"])


def test_fuzzy_ratio_and_se():
    x, d, y = sim()
    f = rdd.fuzzy(y, d, x, 12, cluster=x)
    assert f["estimate"] == pytest.approx(0.2, abs=0.06)
    assert f["estimate"] == pytest.approx(f["reduced_form"] / f["first_stage"])
    assert 0 < f["se"] < 0.1


def test_no_jump_when_none():
    x, d, y = sim(jump_d=0.0, effect=0.0, seed=2)
    r = rdd.sharp(y, x, 12, cluster=x)
    assert abs(r["estimate"]) < 3 * r["se"]


def test_kernel():
    assert np.allclose(rdd.kernel_weights(np.array([0, 5, 10, 12]), 10), [1, 0.5, 0, 0])


def test_kink_recovers_slope_change():
    rng = np.random.default_rng(5)
    x = rng.integers(-20, 20, 50000) + 0.5
    y = 0.5 - 0.01 * x - 0.02 * x * (x >= 0) + rng.normal(0, 0.1, len(x))
    r = rdd.kink(y, x, 15, cluster=x)
    assert r["estimate"] == pytest.approx(-0.02, abs=0.004)
