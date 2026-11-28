import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from p015 import net


def toy_edges():
    rows = []
    for d in ["ALLERGY TO EGGS", "ALLERGY TO FRUIT", "ADDICTED TO COCAINE", "FAILURE TO THRIVE", "INDIFFERENCE TO PAIN"]:
        rows += [(g, d) for g in [f"G{i}" for i in range(60)]]
    rows += [("G1", "CYSTIC FIBROSIS"), ("CFTR", "CYSTIC FIBROSIS")]
    return pd.DataFrame(rows, columns=["Gene", "Disease"])


def test_templates_found_with_driving_word():
    t = net.find_templates(toy_edges(), 5, 50)
    assert len(t) == 5 and t.word.iloc[0] == "TO" and t.n_genes.iloc[0] == 60
    assert "CYSTIC FIBROSIS" not in set(t.Disease)
    assert net.find_templates(toy_edges(), 6, 50).empty


def test_split_holds_out_and_keeps_rest():
    rng = np.random.default_rng(0)
    A = sparse.random(30, 40, density=0.3, random_state=1, format="csr")
    A.data[:] = 1
    T, test = net.split(A, 0.2, 5, rng)
    for i, held in test.items():
        assert A[i, held].sum() == len(held) and T[i, held].sum() == 0
    assert T.sum() + sum(len(v) for v in test.values()) == A.sum()


def test_evaluate_perfect_and_reverse():
    T = sparse.csr_matrix(np.array([[1, 0, 0, 0, 0]], np.float32))
    test = {0: np.array([1])}
    good = np.array([[9, 5, 1, 1, 1]], float)
    bad = np.array([[9, 0, 1, 2, 3]], float)
    g = net.evaluate(good, T, test, 1).iloc[0]
    b = net.evaluate(bad, T, test, 1).iloc[0]
    assert g.auc == 1 and g.recall == 1 and g.rr == 1
    assert b.auc == 0 and b.recall == 0 and b.rr == pytest.approx(1 / 4)


def test_models_recover_block_structure():
    # two communities of diseases with shared genes; a held-out gene should rank high
    A = np.zeros((20, 30), np.float32)
    A[:10, :15] = 1
    A[10:, 15:] = 1
    T = A.copy()
    T[0, 3] = 0
    T = sparse.csr_matrix(T)
    test = {0: np.array([3])}
    for f in [lambda t: net.scores_disease_knn(t, 5), net.scores_gene_cosine,
              net.scores_resource_allocation, lambda t: net.scores_svd(t, 2)]:
        r = net.evaluate(np.asarray(f(T)), T, test, 3).iloc[0]
        assert r.auc > 0.5


def test_duplicate_clusters_and_jaccard():
    e = toy_edges()
    c = net.duplicate_clusters(e)
    assert c.cluster.nunique() == 2
    assert (c[c.Disease != "CYSTIC FIBROSIS"].cluster_size == 5).all()
    assert (c.groupby("cluster").representative.nunique() == 1).all()
    A = sparse.csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], np.float32))
    assert np.allclose(net.nearest_jaccard(A), [1, 1, 0])
