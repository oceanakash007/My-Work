import numpy as np
import pandas as pd

from p032 import growth as G


def test_aggregate_filter():
    for n in ["World", "High income", "Euro area", "Sub-Saharan Africa", "East Asia & Pacific", "Small states", "OECD members"]:
        assert G.is_aggregate(n)
    for n in ["France", "India", "United States", "Korea, Rep.", "Bahamas, The", "Solomon Islands"]:
        assert not G.is_aggregate(n)


def test_panel_lags_and_world():
    raw = pd.DataFrame({"Country": ["A"] * 4 + ["B"] * 4, "Code": "x", "Year": [2000, 2001, 2002, 2003] * 2,
                        "GDP": 1e9, "Growth": [1.0, 2, 30, 4, 3, 3, 3, 3], "CPI": [100, 102, 104, 106] * 2,
                        "Imports": 20.0, "Exports": 20.0, "Population": 1e6})
    d = G.panel(raw, (-15, 20))
    a = d[d.Country == "A"].set_index("Year")
    assert a.loc[2003, "lag1"] == 20  # winsorised
    assert a.loc[2002, "lag2"] == 1
    assert np.isclose(d.set_index(["Country", "Year"]).loc[("B", 2002), "world_l1"], np.median([2, 3]))
