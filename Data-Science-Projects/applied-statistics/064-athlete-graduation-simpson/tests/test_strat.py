import numpy as np
import pandas as pd

from p064 import strat as S


def make():
    rows = []
    # stratum A: exposed 80/100, unexposed 70/100 ; stratum B: exposed 30/100, unexposed 20/900
    for s, e, ev, n in [("A", 1, 80, 100), ("A", 0, 700, 1000), ("B", 1, 300, 1000), ("B", 0, 20, 100)]:
        rows += [{"s": s, "e": e, "y": 1}] * ev + [{"s": s, "e": e, "y": 0}] * (n - ev)
    return pd.DataFrame(rows)


def test_paradox_and_adjustment():
    d = make()
    crude = d[d.e == 1].y.mean() - d[d.e == 0].y.mean()
    t = S.cell_table(d, "e", "s", "y")
    rd, se = S.mh_rd(t, 1, 0)
    assert crude < 0 < rd and abs(rd - 0.1) < 1e-9 and se > 0
    w = pd.Series({"A": 0.5, "B": 0.5})
    assert np.isclose(S.standardised_rd(t, 1, 0, w), 0.1)
