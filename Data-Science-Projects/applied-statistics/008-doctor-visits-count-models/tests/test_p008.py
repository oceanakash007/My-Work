import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from p008 import models as M
from p008.pipeline import person_ids


def sim_nb(n=3000, seed=0, alpha=1.0):
    rng = np.random.default_rng(seed)
    X = sm.add_constant(pd.DataFrame({"x": rng.normal(size=n)}))
    mu = np.exp(0.5 + 0.4 * X.x)
    lam = rng.gamma(1 / alpha, alpha * mu)
    return X, pd.Series(rng.poisson(lam))


def test_nb_recovers_parameters_and_beats_poisson():
    X, y = sim_nb()
    nb, po = M.NegBin().fit(X, y), M.Poisson().fit(X, y)
    assert nb.alpha == pytest.approx(1.0, abs=0.15) and nb.beta["x"] == pytest.approx(0.4, abs=0.06)
    assert nb.logpmf(X, y).sum() > po.logpmf(X, y).sum()


def test_pmf_matrices_are_distributions():
    X, y = sim_nb(800)
    for cls in (M.Poisson, M.NegBin, M.ZIP, M.HurdleNB):
        f = cls().fit(X, y)
        P = f.pmf_matrix(X, 200)
        assert np.allclose(P.sum(axis=1), 1, atol=1e-3), cls.name
        assert np.allclose((P * np.arange(200)).sum(axis=1), f.mean(X), rtol=0.02), cls.name


def test_latent_class_finds_two_groups():
    rng = np.random.default_rng(1)
    n = 3000
    X = sm.add_constant(pd.DataFrame({"x": rng.normal(size=n)}))
    high = rng.random(n) < 0.3
    mu = np.where(high, np.exp(2.0 + 0.3 * X.x), np.exp(-0.5 + 0.3 * X.x))
    y = pd.Series(rng.poisson(rng.gamma(2.0, mu / 2.0)))
    lc = M.LatentClassNB().fit(X, y)
    assert lc.pi == pytest.approx(0.7, abs=0.08)
    m1, m2 = lc.class_means(X)
    assert np.mean(m2) > 4 * np.mean(m1)


def test_vuong_sign():
    l1, l2 = np.full(100, -1.0) + np.random.default_rng(0).normal(0, 0.1, 100), np.full(100, -1.2)
    assert M.vuong(l1, l2, 2, 2)["statistic"] > 0


def test_person_ids_follow_consecutive_ages():
    raw = pd.DataFrame({"lc": 0.0, "idp": True, "lpi": 1.0, "fmde": 0.0, "linc": [9.0, 9.0, 9.0, 8.0], "lfam": 1.0,
                        "educdec": 12.0, "sex": "male", "black": False, "ndisease": 5.0, "physlim": False,
                        "health": "good", "age": [30.0, 31.0, 32.0, 10.0]})
    assert list(person_ids(raw)) == [1, 1, 1, 2]
