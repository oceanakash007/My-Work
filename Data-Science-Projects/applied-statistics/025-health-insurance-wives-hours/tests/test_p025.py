import numpy as np
import pandas as pd
import pytest

from p025 import models as M


def test_tobit_recovers_parameters():
    rng = np.random.default_rng(0)
    n = 6000
    x = rng.normal(size=n)
    d = rng.binomial(1, 0.5, n)
    ystar = 10 + 5 * x - 8 * d + rng.normal(0, 12, n)
    y = np.maximum(ystar, 0)
    X = pd.DataFrame({"const": 1.0, "x": x, "d": d.astype(float)})
    f = M.tobit(X, y)
    assert f["params"]["d"] == pytest.approx(-8, abs=1.2)
    assert f["sigma"] == pytest.approx(12, rel=0.06)
    ame = M.tobit_ame(f, X, "d")
    # simulated average effect on the observed (censored) outcome
    sim = np.mean(np.maximum(10 + 5 * x - 8 + rng.normal(0, 12, n), 0) - np.maximum(10 + 5 * x + rng.normal(0, 12, n), 0))
    assert ame == pytest.approx(sim, abs=0.8)
    assert -8 < ame < 0


def test_prepare_and_controls():
    raw = pd.DataFrame({"whrswk": [0, 40], "hhi": ["no", "yes"], "whi": ["no", "no"], "hhi2": ["no", "yes"], "education": ["12years", "<9years"],
                        "race": ["white", "black"], "hispanic": ["no", "no"], "experience": [10.0, 20.0], "kidslt6": [1, 0], "kids618": [0, 2],
                        "husby": [20.0, 50.0], "region": ["south", "other"], "wght": [1, 1]})
    d = M.prepare(raw)
    assert d.works.tolist() == [0, 1] and d["edu_12years"].tolist() == [1, 0] and d.black.tolist() == [0, 1]
    X = M.controls(d)
    assert "husby_10k" in X and X.const.eq(1).all()
