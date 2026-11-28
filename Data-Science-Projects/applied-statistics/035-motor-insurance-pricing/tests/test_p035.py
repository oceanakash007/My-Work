import numpy as np
import pandas as pd
import pytest

from p035 import pricing as Pr


def fake(n=100000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"veh_value": rng.gamma(2, 0.8, n), "exposure": rng.uniform(0.1, 1, n), "veh_body": rng.choice(["SEDAN", "HBACK", "UTE"], n),
                      "veh_age": rng.integers(1, 5, n), "gender": rng.choice(["F", "M"], n), "area": rng.choice(list("ABCDEF"), n),
                      "agecat": rng.integers(1, 7, n)})
    lam = 0.08 * np.exp(0.4 * (d.agecat == 1) - 0.2 * (d.area == "A"))
    d["numclaims"] = rng.poisson(lam * d.exposure)
    d["clm"] = (d.numclaims > 0).astype(int)
    d["claimcst0"] = np.where(d.numclaims > 0, rng.gamma(2, 1000, n) * d.numclaims, 0.0)
    return Pr.prepare(d)


def test_frequency_glm_recovers_effect():
    d = fake()
    X, lv = Pr.glm_design(d)
    m = Pr.fit_frequency(d, X)
    assert m.params["agecat=1"] == pytest.approx(0.4, abs=0.12)


def test_gini_properties():
    rng = np.random.default_rng(1)
    risk = rng.gamma(1, 1, 5000)
    y = rng.poisson(risk)
    w = np.ones(5000)
    assert Pr.gini(y, risk, w) > 0.2
    assert abs(Pr.gini(y, rng.random(5000), w)) < 0.05


def test_lift_table_bins():
    rng = np.random.default_rng(2)
    t = Pr.lift_table(rng.random(1000), rng.random(1000), np.ones(1000))
    assert len(t) == 10 and np.isclose(t.exp.sum(), 1000)
