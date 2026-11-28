import numpy as np
import pandas as pd

from p042 import hts as H


def toy():
    bottom = pd.DataFrame({"State": ["A", "A", "B"]}, index=["a1", "a2", "b1"])
    S, labels = H.summing_matrix(bottom, ["State"])
    return S, labels


def test_summing_matrix():
    S, labels = toy()
    assert S.shape == (6, 3)
    assert np.allclose(S[0], 1) and np.allclose(S[1], [1, 1, 0]) and np.allclose(S[3:], np.eye(3))


def test_reconciliation_is_coherent_and_preserves_coherent_input():
    S, _ = toy()
    rng = np.random.default_rng(0)
    yhat = rng.normal(10, 2, (6, 4))
    yt = H.reconcile(S, yhat, np.eye(6))
    assert np.allclose(yt[0], yt[3:].sum(0)) and np.allclose(yt[1], yt[3] + yt[4])
    coherent = S @ rng.normal(5, 1, (3, 4))
    assert np.allclose(H.reconcile(S, coherent, np.diag(rng.uniform(1, 2, 6))), coherent)
    assert np.allclose(H.bottom_up(S, yhat)[3:], yhat[3:])


def test_shrinkage_bounds():
    E = np.random.default_rng(1).normal(size=(40, 6))
    C, lam = H.shrink_cov(E)
    assert 0 <= lam <= 1 and np.all(np.linalg.eigvalsh(C) > 0)
