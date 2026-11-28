import numpy as np
import pandas as pd
import pytest

from p020 import qr


def fake(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"education": rng.integers(8, 19, n), "experience": rng.integers(0, 40, n),
                      "ethnicity": np.where(rng.random(n) < 0.1, "afam", "cauc"), "smsa": np.where(rng.random(n) < 0.7, "yes", "no"),
                      "region": rng.choice(["northeast", "midwest", "south", "west"], n), "parttime": np.where(rng.random(n) < 0.1, "yes", "no")})
    # heteroskedastic: education raises both location and spread
    u = rng.normal(size=n)
    d["lw"] = 5 + 0.08 * d.education + 0.03 * d.experience - 0.0005 * d.experience ** 2 + (0.3 + 0.02 * d.education) * u
    return d


def test_design_columns():
    X = qr.design(fake(10))
    assert list(X.columns) == ["const", "education", "experience", "experience2", "afam", "smsa", "parttime", "midwest", "south", "west"]


def test_qr_education_slope_increases_with_quantile_under_heteroskedasticity():
    d = fake()
    X = qr.design(d)
    lo = qr.fit_qr(d.lw, X, 0.1).params["education"]
    md = qr.fit_qr(d.lw, X, 0.5).params["education"]
    hi = qr.fit_qr(d.lw, X, 0.9).params["education"]
    assert lo < md < hi
    assert md == pytest.approx(0.08, abs=0.01)
    # theory: slope at tau = 0.08 + 0.02 * z_tau
    assert hi - lo == pytest.approx(0.02 * 2 * 1.2816, abs=0.015)


def test_machado_mata_identity():
    d = fake(3000)
    X = qr.design(d, ethnicity=False).to_numpy()
    rng = np.random.default_rng(1)
    own_a, own_b, cf = qr.machado_mata(d.lw.to_numpy(), X, d.lw.to_numpy(), X, np.linspace(0.05, 0.95, 19), 20000, rng)
    # same data for both groups -> counterfactual equals own distribution
    assert np.median(cf) == pytest.approx(np.median(own_a), abs=0.03)
    assert np.median(own_a) == pytest.approx(np.median(d.lw), abs=0.05)
