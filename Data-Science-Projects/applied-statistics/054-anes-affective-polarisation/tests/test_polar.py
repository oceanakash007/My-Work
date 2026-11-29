import numpy as np
import pandas as pd

from p054 import polar as P


def test_partisan_frame_codes_in_and_out_party():
    d = pd.DataFrame({"pid7": [1, 7, 4, 3], "therm_dem": [90, 10, 50, 70], "therm_gop": [20, 80, 50, 40]})
    x = P.partisan_frame(d)
    assert len(x) == 3
    assert x.gap.tolist() == [70, 70, 30]
    assert x.strength.tolist() == ["Strong", "Strong", "Leaner"]


def test_shift_share_adds_up_and_isolates_parts():
    e = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "gap": [10.0] * 50 + [30.0] * 50})
    l_comp = pd.DataFrame({"g": ["a"] * 20 + ["b"] * 80, "gap": [10.0] * 20 + [30.0] * 80})
    r = P.shift_share(e, l_comp, "g")
    assert np.isclose(r["total"], r["composition"] + r["within"]) and np.isclose(r["within"], 0)
    l_with = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "gap": [20.0] * 50 + [40.0] * 50})
    r2 = P.shift_share(e, l_with, "g")
    assert np.isclose(r2["composition"], 0) and np.isclose(r2["within"], 10)
