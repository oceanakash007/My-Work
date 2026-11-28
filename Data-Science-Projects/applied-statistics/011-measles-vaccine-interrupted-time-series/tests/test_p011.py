import numpy as np
import pandas as pd
import pytest

from p011 import its


def fake(effect=0.3, seed=0, trend=-0.1, n_states=20):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_states):
        base = rng.normal(np.log(300), 0.3)
        for y in range(1940, 1981):
            t = (y - 1963) / 10
            post = y >= 1965
            mu = np.exp(base + trend * t + (np.log(effect) if post else 0)) * 1e-5 * 1e6
            rows.append({"disease": "Measles", "state": f"S{s}", "year": y, "weeks_reporting": 52,
                         "count": rng.negative_binomial(5, 5 / (5 + mu)), "population": 1e6})
    return pd.DataFrame(rows)


def test_prepare_exposure_and_rates():
    raw = fake().assign(weeks_reporting=26)
    d = its.prepare(raw, "measles", 1940, 1980, 10)
    assert np.allclose(d.exposure, 0.5e6) and np.allclose(d.rate, d["count"] / 0.5e6 * 1e5)
    assert its.prepare(raw.assign(weeks_reporting=5), "measles", 1940, 1980, 10).empty


def test_level_change_recovered():
    d = its.prepare(fake(effect=0.3), "measles", 1940, 1980, 10)
    res, _ = its.fit(d, 1963, 2)
    rr, lo, hi = its.effect_at(res, 2)
    assert lo < 0.3 * np.exp(0) < hi or rr == pytest.approx(0.3, rel=0.25)


def test_null_effect_not_detected_with_correct_trend():
    d = its.prepare(fake(effect=1.0, seed=1), "measles", 1940, 1980, 10)
    res, _ = its.fit(d, 1963, 2)
    rr, lo, hi = its.effect_at(res, 5)
    assert lo < 1 < hi


def test_counterfactual_exceeds_fitted_when_effect_protective():
    d = its.prepare(fake(effect=0.3, seed=2), "measles", 1940, 1980, 10)
    res, _ = its.fit(d, 1963, 2)
    post = d[d.year >= 1965]
    assert its.predict(res, post, 1963, 2, True).sum() > 2 * its.predict(res, post, 1963, 2, False).sum()
