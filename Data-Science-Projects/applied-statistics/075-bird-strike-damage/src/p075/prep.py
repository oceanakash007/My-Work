"""Clean strike records and derive bird-size and flock-size categories."""
from __future__ import annotations

import numpy as np
import pandas as pd

LARGE = ["GOOSE", "GEESE", "SWAN", "PELICAN", "CRANE", "HERON", "EAGLE", "VULTURE", "TURKEY", "LARGE"]
MEDIUM = ["GULL", "HAWK", "DUCK", "OWL", "PIGEON", "DOVE", "CROW", "KESTREL", "FALCON", "MEDIUM", "EGRET", "TERN"]


def bird_size(species: pd.Series) -> pd.Series:
    s = species.fillna("").str.upper()
    out = np.where(s.str.contains("|".join(LARGE)), "large", np.where(s.str.contains("|".join(MEDIUM)), "medium",
                   np.where(s == "", "unknown", "small/other")))
    return pd.Series(out, index=species.index)


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    x = d.copy()
    x["year"] = pd.to_datetime(x.date, format="%m/%d/%Y %H:%M:%S").dt.year
    x["disrupted"] = x.effect.notna().astype(int)
    x["size"] = bird_size(x.species)
    x["flock"] = x.birds_struck.fillna("1").replace({"0": "1"})
    x["phase"] = x.phase_of_flt.fillna("Unknown")
    x["log_height"] = np.log1p(x.height)
    x["mass"] = x.ac_mass.fillna(-1).astype(int).astype(str)
    x["tod"] = x.time_of_day.fillna("Unknown")
    return x
