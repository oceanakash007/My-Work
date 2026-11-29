import numpy as np
import pandas as pd

from p067 import aging as A


def test_delta_curve_recovers_quadratic_without_attrition():
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(400):
        skill = rng.normal(0.7, 0.05)
        start = rng.integers(21, 26)
        for k, age in enumerate(range(start, start + 10)):
            rows.append({"playerID": pid, "yearID": 2000 + k, "age": age, "PA": 500,
                         "OPS": skill - 0.002 * (age - 28) ** 2 + rng.normal(0, 0.01)})
    s = pd.DataFrame(rows)
    c = A.delta_curve(s, (22, 34), 200)
    assert c.idxmax() in (27, 28, 29)


def test_seasons_ops_and_age():
    bat = pd.DataFrame({"playerID": ["x", "x"], "yearID": [2000, 2000], "AB": [100, 100], "H": [30, 30], "X2B": [5, 5], "X3B": [0, 0],
                        "HR": [5, 5], "BB": [10, 10], "HBP": [0, 0], "SF": [0, 0], "SH": [0, 0]})
    ppl = pd.DataFrame({"playerID": ["x"], "birthYear": [1975], "birthMonth": [8]})
    s = A.seasons(bat, ppl)
    assert s.age.iloc[0] == 24 and s.PA.iloc[0] == 220
    assert np.isclose(s.OPS.iloc[0], 80 / 220 + (60 + 10 + 30) / 200)
