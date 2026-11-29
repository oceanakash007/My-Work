import numpy as np
import pandas as pd
import pytest

from p006 import models as M


def simulate(n=1500, sigma=1.5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        g = "F" if rng.random() < 0.5 else "M"
        base = rng.choice([6, 8, 10, 12, 14])
        b = rng.normal(0, sigma)
        for occ in range(3):
            age = base + 2 * occ
            a = (age - 12) / 2
            eta = -1.2 + 0.3 * (g == "F") + 0.1 * a - 0.05 * a ** 2 + b
            rows.append({"id": i, "gender": g, "age": age, "occasion": occ + 1,
                         "y": int(rng.random() < 1 / (1 + np.exp(-eta)))})
    return pd.DataFrame(rows)


def test_glmm_recovers_parameters():
    d = simulate()
    m = M.RandomInterceptLogit(30).fit(d)
    assert m.sigma == pytest.approx(1.5, abs=0.25)
    assert m.beta["const"] == pytest.approx(-1.2, abs=0.25)
    assert m.beta["female"] == pytest.approx(0.3, abs=0.3)
    assert np.all(m.se > 0)


def test_glmm_with_tiny_variance_matches_logistic_regression():
    d = simulate(sigma=0.0, n=800, seed=1)
    m = M.RandomInterceptLogit(20).fit(d)
    import statsmodels.api as sm
    glm = sm.GLM(d.y, M.design(d), family=sm.families.Binomial()).fit()
    assert m.sigma < 0.4
    assert np.allclose(m.beta.values, glm.params.values, atol=0.08)


def test_marginal_probability_is_attenuated_towards_half():
    d = simulate(n=400)
    m = M.RandomInterceptLogit(30).fit(d)
    X = M.design(d.iloc[:5])
    cond = 1 / (1 + np.exp(-(X.to_numpy() @ m.beta.to_numpy())))
    marg = m.marginal_prob(X)
    assert np.all(np.abs(marg - 0.5) <= np.abs(cond - 0.5) + 1e-12)


def test_gee_marginal_coefficients_are_attenuated():
    d = simulate()
    g = M.gee(d, "exchangeable")
    m = M.RandomInterceptLogit(30).fit(d)
    ratio = g.params["const"] / m.beta["const"]
    assert ratio == pytest.approx(M.attenuation_factor(m.sigma), abs=0.1)


def test_attenuation_factor():
    assert M.attenuation_factor(0) == 1
    assert 0.6 < M.attenuation_factor(2.0) < 0.7
