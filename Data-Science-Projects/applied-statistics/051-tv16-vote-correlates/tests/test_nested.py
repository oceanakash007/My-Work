import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from p051 import nested as N


def sim(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    b = rng.integers(0, 2, n)
    p = 1 / (1 + np.exp(-(0.2 + 1.0 * x + 0.0 * z + 0.8 * b)))
    return pd.DataFrame({"y": rng.binomial(1, p), "x": x, "z": z, "b": b})


def test_cv_auc_improves_with_true_predictor_only():
    df = sim()
    m0 = N.cv_logit(df, "y ~ b", "y", 5, 0)
    m1 = N.cv_logit(df, "y ~ b + x", "y", 5, 0)
    m2 = N.cv_logit(df, "y ~ b + x + z", "y", 5, 0)
    assert m1["auc"] > m0["auc"] + 0.1
    assert abs(m2["auc"] - m1["auc"]) < 0.01


def test_ame_signs_and_magnitude():
    df = sim()
    fit = smf.logit("y ~ b + x + z", df).fit(disp=0)
    assert 0.15 < N.ame_sd(fit, df, "x") < 0.25
    assert abs(N.ame_sd(fit, df, "z")) < 0.03
    assert 0.1 < N.ame_binary(fit, df, "b") < 0.22
