import numpy as np
import pytest

from p034 import hmm


def sim(T=3000, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[0.98, 0.02], [0.05, 0.95]])
    mu, sd = np.array([0.3, -0.5]), np.array([1.0, 3.0])
    s = np.zeros(T, int)
    for t in range(1, T):
        s[t] = rng.choice(2, p=A[s[t - 1]])
    return rng.normal(mu[s], sd[s]), s


def test_em_recovers_two_state_model():
    x, s = sim()
    m = hmm.fit(x, 2, np.random.default_rng(1), n_starts=3)
    assert m["sd"][0] == pytest.approx(1.0, abs=0.15) and m["sd"][1] == pytest.approx(3.0, abs=0.4)
    assert m["A"][0, 0] == pytest.approx(0.98, abs=0.015)
    path = hmm.viterbi(x, m)
    assert np.mean(path == s) > 0.9


def test_bic_prefers_two_states_and_predictive():
    x, _ = sim(seed=2)
    m1 = hmm.fit(x[:2000], 1, np.random.default_rng(0), n_starts=1)
    m2 = hmm.fit(x[:2000], 2, np.random.default_rng(0), n_starts=3)
    assert m2["bic"] < m1["bic"]
    assert hmm.predictive_loglik(x[2000:], m2, x[:2000]).mean() > hmm.predictive_loglik(x[2000:], m1, x[:2000]).mean()
