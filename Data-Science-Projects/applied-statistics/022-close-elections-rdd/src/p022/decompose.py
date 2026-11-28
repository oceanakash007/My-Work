"""Lee-Moretti-Butler decomposition of the effect of party control on roll-call voting into 'elect' and 'affect' parts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rdd


def lmb(d: pd.DataFrame, h: float, order: int = 1, cluster: str | None = "cluster") -> dict:
    """gamma: jump in ADA score at the current election (party effect on behaviour).
    pi1: jump in P(Democrat wins t+1) at the previous election (incumbency effect on winning).
    total: jump in the ADA score at the previous election.
    elect = gamma * pi1 (voters choose a different party); affect = total - elect (same party behaves differently)."""
    x1 = (d.demvoteshare - 0.5).to_numpy()
    x0 = (d.lagdemvoteshare - 0.5).to_numpy()
    cl = d[cluster].to_numpy() if cluster else None
    ok1, ok0 = ~np.isnan(x1), ~np.isnan(x0)
    g = rdd.sharp(d.score.to_numpy()[ok1], x1[ok1], h, order, cluster=None if cl is None else cl[ok1])
    p = rdd.sharp(d.democrat.to_numpy(float)[ok0], x0[ok0], h, order, cluster=None if cl is None else cl[ok0])
    t = rdd.sharp(d.score.to_numpy()[ok0], x0[ok0], h, order, cluster=None if cl is None else cl[ok0])
    elect = g["estimate"] * p["estimate"]
    return {"gamma": g, "pi1": p, "total": t, "elect": elect, "affect": t["estimate"] - elect}


def cluster_bootstrap(d: pd.DataFrame, h: float, n_boot: int, seed: int, cluster: str = "cluster") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ids = d[cluster].unique()
    groups = {k: v.index.to_numpy() for k, v in d.groupby(cluster)}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        s = d.loc[np.concatenate([groups[i] for i in pick])].reset_index(drop=True)
        s[cluster] = np.repeat(np.arange(len(pick)), [len(groups[i]) for i in pick])
        r = lmb(s, h, cluster=None)
        out.append({"gamma": r["gamma"]["estimate"], "pi1": r["pi1"]["estimate"], "total": r["total"]["estimate"],
                    "elect": r["elect"], "affect": r["affect"]})
    return pd.DataFrame(out)


def density_jump(x: np.ndarray, binw: float, h: float) -> dict:
    """McCrary-style check: local linear jump in the log histogram density at zero."""
    x = x[~np.isnan(x)]
    edges = np.arange(-h, h + binw / 2, binw)
    cnt, e = np.histogram(x, edges)
    mid = (e[:-1] + e[1:]) / 2
    keep = cnt > 0
    r = rdd.sharp(np.log(cnt[keep] / (len(x) * binw)), mid[keep], h)
    return r
