import numpy as np
import pytest

from p037 import credibility as C


def sim(n=40000, k=0.8, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.05, 0.3, n)
    theta = rng.gamma(k, 1 / k, n)
    N = rng.poisson((mu * theta)[:, None] * np.ones(3))
    return mu, N


def test_shape_recovered():
    mu, N = sim()
    k = C.fit_shape(N[:, :2].sum(1), 2 * mu)
    assert k == pytest.approx(0.8, rel=0.15)


def test_posterior_beats_prior_and_naive():
    mu, N = sim(seed=1)
    k = C.fit_shape(N[:, :2].sum(1), 2 * mu)
    post = C.posterior_mean(mu, N[:, :2].sum(1), 2 * mu, k)
    y = N[:, 2]
    assert C.poisson_deviance(y, post) < C.poisson_deviance(y, mu)
    assert C.poisson_deviance(y, post) < C.poisson_deviance(y, np.maximum(N[:, :2].mean(1), 0.01))
    from scipy import stats
    assert C.nb_logpmf_predictive(y, mu, N[:, :2].sum(1), 2 * mu, k).mean() > stats.poisson.logpmf(y, mu).mean()


def test_gini_order():
    rng = np.random.default_rng(2)
    r = rng.gamma(1, 1, 5000)
    y = rng.poisson(r)
    assert C.gini(y, r) > C.gini(y, rng.random(5000))
