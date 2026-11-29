import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from p017 import models as M


def test_prepare_race_and_bmi():
    raw = pd.DataFrame({"physically_active_7d": [7, 0], "gender": ["female", "male"], "grade": ["9", "other"],
                        "race": [np.nan, "White"], "hispanic": ["hispanic", "not"], "weight": [50, 500], "height": [1.6, 1.7],
                        "hours_tv_per_school_day": ["<1", "5+"], "school_night_hours_sleep": ["10+", "<5"],
                        "strength_training_7d": [1, 2], "text_while_driving_30d": ["did not drive", "3-5"]})
    d = M.prepare(raw, (12, 60))
    assert d.race_eth.tolist() == ["Hispanic", "White"]
    assert np.isclose(d.bmi.iloc[0], 50 / 1.6 ** 2) and np.isnan(d.bmi.iloc[1])
    assert np.isnan(d.grade.iloc[1]) and d.tv.tolist() == [0.5, 5] and d.sleep.tolist() == [10, 4.5]
    assert np.isnan(d.texting.iloc[0]) and d.texting.iloc[1] == 1


def test_betabinomial_recovers_parameters_and_pmf_sums_to_one():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=n)
    X = np.c_[np.ones(n), x]
    mu = special.expit(-0.2 + 0.6 * x)
    phi = 2.0
    p = rng.beta(mu * phi, (1 - mu) * phi)
    y = rng.binomial(7, p)
    f = M.fit_betabinomial(X, y)
    assert f["params"][1] == pytest.approx(0.6, abs=0.1)
    assert np.exp(f["params"][-1]) == pytest.approx(2.0, rel=0.2)
    pm = M.bb_pmf(np.array([0.3, 0.7]), 2.0)
    assert np.allclose(pm.sum(1), 1)
    # beta-binomial with huge precision approaches the binomial
    assert np.allclose(M.bb_pmf(np.array([0.4]), 1e7)[0], stats.binom.pmf(np.arange(8), 7, 0.4), atol=1e-4)


def test_rubin_no_between_variance():
    est = np.tile([1.0, 2.0], (5, 1))
    var = np.tile([0.04, 0.09], (5, 1))
    r = M.rubin(est, var, 1000, 2)
    assert np.allclose(r["estimate"], [1, 2]) and np.allclose(r["se"], [0.2, 0.3]) and np.allclose(r["fmi"], 0)


def test_mice_fills_with_plausible_values():
    rng = np.random.default_rng(3)
    n = 600
    x = rng.integers(0, 8, n).astype(float)
    g = np.where(rng.random(n) < 0.5, "a", "b").astype(object)
    z = x + rng.normal(0, 1, n)
    d = pd.DataFrame({"x": x, "g": g, "z": z})
    d.loc[rng.random(n) < 0.2, "x"] = np.nan
    d.loc[rng.random(n) < 0.2, "g"] = np.nan
    out = M.mice(d, {"x": "pmm", "g": "cat", "z": "pmm"}, rng, n_iter=3)
    assert out.notna().all().all()
    assert set(out.x.unique()) <= set(range(8)) and set(out.g.unique()) <= {"a", "b"}
    assert np.corrcoef(out.x.astype(float), out.z)[0, 1] > 0.8
