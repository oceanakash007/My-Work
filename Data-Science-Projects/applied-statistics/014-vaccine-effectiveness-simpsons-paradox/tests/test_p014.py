import numpy as np
import pandas as pd
import pytest

from p014 import strat


def T():
    return pd.DataFrame({"stratum": ["old", "young"], "a": [460, 21], "n1": [27307, 89807], "c": [205, 48], "n0": [3440, 147612]})


def test_table_counts():
    d = pd.DataFrame({"age": ["o", "o", "y", "y", "y"], "v": ["v", "u", "v", "u", "u"], "y": ["d", "s", "s", "d", "s"]})
    t = strat.table(d, "age", "v", "y", "v", "d")
    assert t.loc[t.stratum == "o", ["a", "n1", "c", "n0"]].values.tolist() == [[1, 1, 0, 1]]
    assert t.loc[t.stratum == "y", ["a", "n1", "c", "n0"]].values.tolist() == [[0, 1, 1, 2]]


def test_rr_and_mh_known_values():
    r, lo, hi = strat.rr(10, 100, 5, 100)
    assert r == pytest.approx(2.0) and lo < 2 < hi
    t = pd.DataFrame({"a": [10, 20], "n1": [100, 200], "c": [5, 10], "n0": [100, 200]})
    assert strat.mantel_haenszel_rr(t)[0] == pytest.approx(2.0)
    q, p = strat.homogeneity(t)
    assert q == pytest.approx(0, abs=1e-9) and p == pytest.approx(1)


def test_paradox_in_the_data():
    t = T()
    crude = strat.rr(t.a.sum(), t.n1.sum(), t.c.sum(), t.n0.sum())[0]
    assert crude > 2
    assert all(strat.rr(*row)[0] < 1 for row in t[["a", "n1", "c", "n0"]].itertuples(index=False))
    assert strat.mantel_haenszel_rr(t)[0] < 1


def test_kitagawa_adds_up_and_standardisation():
    k = strat.kitagawa(T())
    assert k["rate"] + k["composition"] == pytest.approx(k["crude"])
    assert k["rate"] < 0 < k["composition"]
    s = strat.standardised(T(), [1, 1])
    assert s["rr"] < 1 and s["lo"] < s["rr"] < s["hi"]


def test_bias_and_evalue():
    assert strat.age_shift_adjusted(0.5, 0, 0.1) == 0.5
    assert strat.age_shift_adjusted(0.5, 5, 0.1) < 0.5
    assert strat.evalue(2.0) == pytest.approx(2 + np.sqrt(2))
    assert strat.evalue(0.5) == pytest.approx(strat.evalue(2.0))


def test_simulation_reproduces_paradox():
    crude, so, sy = strat.simulate_paradox(np.random.default_rng(1))
    assert crude > 1 and so < 1 and sy < 1
