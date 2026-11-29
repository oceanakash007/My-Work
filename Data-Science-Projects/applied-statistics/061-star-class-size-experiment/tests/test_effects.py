import numpy as np
import pandas as pd

from p061 import effects as E


def test_fe_effect_recovers_planted_effect():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(40):
        u = rng.normal(0, 0.5)
        for c in range(6):
            arm = c % 3
            v = rng.normal(0, 0.2)
            for i in range(20):
                rows.append({"sch": s, "tch": s * 10 + c, "small": int(arm == 0), "aide": int(arm == 2),
                             "y": u + v + 0.2 * (arm == 0) + rng.normal()})
    df = pd.DataFrame(rows)
    est, lo, hi = E.fe_effect(df, "y")
    assert lo < 0.2 < hi and abs(est - 0.2) < 0.1


def test_standardise_reference_units():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 10.0], "ref": [True, True, True, False]})
    z = E.standardise(df, "x", df.ref)
    assert np.isclose(z[:3].mean(), 0) and np.isclose(z[:3].std(), 1)
