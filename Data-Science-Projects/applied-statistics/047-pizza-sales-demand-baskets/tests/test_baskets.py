import numpy as np

from p047 import baskets as B


def test_incidence_presence_and_pairs():
    oid = np.array(["o1", "o1", "o1", "o2", "o3", "o3"])
    it = np.array(["x", "x", "y", "x", "y", "z"])
    idx = {"x": 0, "y": 1, "z": 2}
    M = B.incidence(oid, it, idx)
    assert M.toarray().tolist() == [[1, 1, 0], [1, 0, 0], [0, 1, 1]]
    T = B.pair_table(M, ["x", "y", "z"]).set_index(["a", "b"])
    assert T.loc[("x", "y"), "n_ab"] == 1 and np.isclose(T.loc[("x", "y"), "lift"], 1 * 3 / (2 * 2))


def test_planted_association_detected_and_null_not():
    rng = np.random.default_rng(0)
    oid, it = [], []
    for o in range(3000):
        k = rng.integers(1, 4)
        items = list(rng.choice(10, k))
        if 0 in items:
            items.append(1)  # planted rule 0 -> 1
        oid += [o] * len(items)
        it += items
    idx = {i: i for i in range(10)}
    T = B.pair_table(B.incidence(np.array(oid), np.array(it), idx), list(range(10)))
    rej = B.bh(T.p_fisher.to_numpy(), 0.05)
    planted = (T.a == 0) & (T.b == 1)
    assert rej[planted.to_numpy()].all() and rej.sum() <= 3


def test_bh_monotone():
    p = np.array([0.001, 0.02, 0.03, 0.5])
    assert B.bh(p, 0.05).tolist() == [True, True, True, False]
