import numpy as np
import pytest
from scipy import special

from p026 import logit as Lg


def sim(n=8000, seed=0, beta=-6.0, asc=(0.0, -0.3, -0.8), lam=None):
    rng = np.random.default_rng(seed)
    P = rng.uniform(0.4, 0.9, (n, 3))
    v = np.array(asc)[None, :] + beta * P
    g = rng.gumbel(size=(n, 3))
    y = np.argmax(v + g, axis=1)
    return P, np.zeros_like(P), y


def test_mnl_recovers():
    P, L, y = sim()
    f = Lg.fit(Lg.mnl_negll, np.zeros(3), (P, L, y, False))
    assert f["theta"][2] == pytest.approx(-6.0, abs=0.5)
    assert f["theta"][0] == pytest.approx(-0.3, abs=0.1)


def test_nested_with_lambda_one_equals_mnl():
    P, L, y = sim(n=500)
    theta = np.r_[-0.3, -0.8, -6.0]
    nest_of = np.array([0, 0, 1])
    big = np.r_[theta, 20.0, 20.0]  # expit(20) ~ 1 -> lambda ~ 1
    pr_nl, lam = Lg.nested_probs(big, P, L, nest_of, False)
    pr_mnl = Lg.mnl_probs(theta, P, L, False)
    assert np.allclose(pr_nl, pr_mnl, atol=1e-3)
    assert np.allclose(pr_nl.sum(1), 1)


def test_elasticity_signs():
    P, L, y = sim(n=1000)
    theta = np.r_[-0.3, -0.8, -6.0]
    E = Lg.elasticities(lambda Q: Lg.mnl_probs(theta, Q, L, False), P)
    assert (np.diag(E) < 0).all() and (E[~np.eye(3, dtype=bool)] > 0).all()


def test_cluster_se_runs():
    P, L, y = sim(n=600)
    f = Lg.fit(Lg.mnl_negll, np.zeros(3), (P, L, y, False), cluster=np.arange(600) // 3)
    assert np.all(f["se"] > 0)
