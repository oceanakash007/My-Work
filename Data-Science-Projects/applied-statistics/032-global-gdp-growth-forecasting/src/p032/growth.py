"""Country panel of GDP growth with lagged features, aggregate filtering and simple forecasting baselines."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

AGGREGATE_PATTERNS = [r"World", r"income", r"IDA", r"IBRD", r"area", r"states", r"dividend", r"&", r"members", r"Fragile",
                      r"Heavily indebted", r"Least developed", r"North America", r"South Asia", r"Sub-Saharan", r"OECD",
                      r"European Union", r"Central Europe and the Baltics", r"Not classified", r"Pacific island"]


def is_aggregate(name: str) -> bool:
    return any(re.search(p, name) for p in AGGREGATE_PATTERNS)


def panel(raw: pd.DataFrame, winsor) -> pd.DataFrame:
    d = raw[~raw.Country.map(is_aggregate)].copy()
    d = d.sort_values(["Country", "Year"])
    d["g"] = d.Growth
    d["g_w"] = d.g.clip(*winsor)
    g = d.groupby("Country")
    for k in (1, 2, 3):
        d[f"lag{k}"] = g.g_w.shift(k)
    d["trade"] = (d.Imports + d.Exports)
    d["trade_l1"] = g.trade.shift(1)
    d["infl_l1"] = np.log(d.CPI).groupby(d.Country).diff().groupby(d.Country).shift(1) * 100
    d["infl_l1"] = d.infl_l1.clip(-20, 100)
    d["lpop_l1"] = np.log(d.Population).groupby(d.Country).shift(1)
    d["lgdppc_l1"] = (np.log(d.GDP / d.Population)).groupby(d.Country).shift(1)
    world = d.groupby("Year").g_w.median()
    d["world_l1"] = d.Year.map(world.shift(1))
    d["world_l2"] = d.Year.map(world.shift(2))
    return d


FEATS = ["lag1", "lag2", "lag3", "trade_l1", "infl_l1", "lpop_l1", "lgdppc_l1", "world_l1", "world_l2"]
