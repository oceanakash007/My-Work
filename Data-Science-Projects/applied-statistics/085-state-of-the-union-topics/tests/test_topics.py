import numpy as np

from p085.topics import bh, fit_nmf, match, shares, stability, top_terms


def _synthetic(seed=0):
    rng = np.random.default_rng(seed)
    H = np.zeros((3, 30))
    for k in range(3):
        H[k, 10 * k:10 * k + 10] = rng.uniform(1, 2, 10)
    W = rng.dirichlet(np.ones(3) * 0.3, size=200)
    return W @ H + rng.uniform(0, 0.01, (200, 30)), H


def test_match_recovers_permutation():
    _, H = _synthetic()
    perm, sims = match(H, H[[2, 0, 1]])
    assert list(perm) == [1, 2, 0]
    np.testing.assert_allclose(sims, 1)


def test_nmf_recovers_planted_topics_and_is_stable():
    X, H = _synthetic()
    Hs = [fit_nmf(X, 3, s)[1] for s in range(3)]
    _, sims = match(H, Hs[0])
    assert sims.min() > 0.95
    assert stability(Hs).min() > 0.95


def test_shares_and_terms():
    W = np.array([[1.0, 3.0], [0, 0]])
    np.testing.assert_allclose(shares(W), [[0.25, 0.75], [0, 0]])
    assert top_terms(np.array([[0.1, 0.9, 0.5]]), ["a", "b", "c"], 2) == [["b", "c"]]


def test_bh():
    q = bh(np.array([0.01, 0.04, 0.03, 0.5]))
    np.testing.assert_allclose(q, [0.04, 0.0533333, 0.0533333, 0.5], rtol=1e-4)
