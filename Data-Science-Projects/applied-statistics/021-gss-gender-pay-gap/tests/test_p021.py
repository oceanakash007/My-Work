import numpy as np
import pandas as pd
import pytest

from p021 import oaxaca as O


def fake(n=5000, seed=0, disc=0.2):
    rng = np.random.default_rng(seed)
    female = rng.binomial(1, 0.45, n)
    edu = np.where(rng.random(n) < 0.3 + 0.2 * (1 - female), "Bachelor", "High School")
    d = pd.DataFrame({"year": rng.choice([2000, 2002], n), "realrinc": 1.0, "age": rng.integers(25, 65, n),
                      "occrecode": rng.choice(["Professional", "Service", "Office and Administrative Support"], n),
                      "prestg10": rng.normal(45, 10, n), "childs": rng.integers(0, 4, n), "wrkstat": "Full-Time",
                      "gender": np.where(female, "Female", "Male"), "educcat": edu, "maritalcat": "Married"})
    d["realrinc"] = np.exp(10 + 0.5 * (edu == "Bachelor") - disc * female + rng.normal(0, 0.3, n))
    return O.prepare(d, (25, 64))


def test_decomposition_adds_up_and_recovers_discrimination():
    d = fake()
    X, g = O.design(d)
    r = O.decompose(d.lninc.to_numpy(), X, d.female.to_numpy(), g)
    assert r["explained"] + r["unexplained"] == pytest.approx(r["gap"])
    assert sum(r["detail"].values()) == pytest.approx(r["explained"])
    assert r["unexplained"] == pytest.approx(0.2, abs=0.04)
    assert r["detail"]["Education"] == pytest.approx(0.5 * 0.2, abs=0.03)


def test_no_gap_when_equal():
    d = fake(disc=0.0, seed=3)
    X, g = O.design(d, occupation=False)
    r = O.decompose(d.lninc.to_numpy(), X, d.female.to_numpy(), g)
    assert abs(r["unexplained"]) < 0.04
    assert "Occupation" not in r["detail"]
