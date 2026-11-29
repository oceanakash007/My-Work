"""Storm-track features at synoptic times with strictly past information, and 24-hour targets."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["time"] = pd.to_datetime(dict(year=d.year, month=d.month, day=d.day, hour=d.hour))
    d["sid"] = d.name + "_" + d.year.astype(str)
    d = d[d.hour.isin([0, 6, 12, 18])].drop_duplicates(["sid", "time"]).sort_values(["sid", "time"])
    out = []
    for sid, g in d.groupby("sid"):
        g = g.set_index("time")
        idx = g.index
        def at(h, col):
            return g[col].reindex(idx + pd.Timedelta(hours=h)).to_numpy()
        f = pd.DataFrame(index=idx)
        f["sid"] = sid
        f["year"] = g.year.to_numpy()
        f["wind"] = g.wind.to_numpy()
        f["pressure"] = g.pressure.to_numpy()
        f["lat"] = g.lat.to_numpy()
        f["long"] = g.long.to_numpy()
        f["month"] = g.month.to_numpy()
        f["dw6"] = f.wind - at(-6, "wind")
        f["dw12"] = f.wind - at(-12, "wind")
        f["dw24"] = f.wind - at(-24, "wind")
        f["dp12"] = f.pressure - at(-12, "pressure")
        f["dlat6"] = f.lat - at(-6, "lat")
        f["dlon6"] = f.long - at(-6, "long")
        f["age_h"] = (idx - idx.min()).total_seconds() / 3600
        f["target"] = at(24, "wind") - f.wind
        out.append(f.reset_index())
    return pd.concat(out, ignore_index=True)
