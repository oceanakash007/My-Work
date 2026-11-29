import numpy as np
import pandas as pd
import pytest

from p005 import methods as M


def data(n=600, seed=0, missing=True):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"pregnancies": rng.integers(0, 10, n), "glucose": rng.normal(120, 30, n).clip(50, 199),
                      "bp": rng.normal(72, 12, n).clip(40, 120), "skin": rng.normal(29, 10, n).clip(7, 60),
                      "insulin": rng.lognormal(4.8, 0.6, n), "bmi": rng.normal(32, 7, n).clip(18, 60),
                      "pedigree": rng.uniform(0.08, 2.0, n), "age": rng.integers(21, 70, n)})
    eta = -8 + 0.035 * d.glucose + 0.09 * d.bmi + 0.8 * d.pedigree
    d["diabetes"] = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    if missing:
        d.loc[rng.random(n) < 0.4, "insulin"] = 0
        d.loc[rng.random(n) < 0.25, "skin"] = 0
    return d


def test_zero_handling():
    d = data()
    dn = M.with_nan(d)
    assert dn.insulin.isna().sum() == (d.insulin == 0).sum() and dn.pregnancies.isna().sum() == 0
    assert (dn.pregnancies == 0).sum() == (d.pregnancies == 0).sum()            # zero pregnancies is real


def test_strategies_agree_without_missing_data():
    d = data(missing=False)
    ref = M.fit_strategy(d, "zeros").set_index("term").coef
    for s in ("complete", "mean", "indicator", "mi"):
        est = M.fit_strategy(d, s, m=3).set_index("term").coef
        assert np.allclose(est, ref, atol=1e-6), s


def test_mi_recovers_known_effects():
    d = data(1500)
    mi = M.fit_strategy(d, "mi", m=10).set_index("term")
    assert mi.loc["glucose", "lo"] < 0.35 < mi.loc["glucose", "hi"]             # 0.035 per mg/dl x 10
    assert mi.loc["insulin", "lo"] < 0 < mi.loc["insulin", "hi"]                # no true insulin effect


def test_rubin_vectorised():
    est = np.array([[1.0, 2.0], [1.0, 2.0]])
    var = np.array([[0.04, 0.01], [0.04, 0.01]])
    q, lo, hi = M.rubin(est, var)
    assert np.allclose(q, [1, 2]) and np.allclose(hi - lo, [2 * 1.96 * 0.2, 2 * 1.96 * 0.1], rtol=0.01)


def test_prediction_never_uses_test_outcomes():
    d = data(400)
    tr, te = d.iloc[:300], d.iloc[300:]
    for s in ("zeros", "mean", "indicator", "mi"):
        p1 = M.predict_strategy(tr, te.assign(diabetes=0), s, m=2, seed=0)
        p2 = M.predict_strategy(tr, te.assign(diabetes=1), s, m=2, seed=0)
        assert np.allclose(p1, p2) and ((p1 > 0) & (p1 < 1)).all(), s
