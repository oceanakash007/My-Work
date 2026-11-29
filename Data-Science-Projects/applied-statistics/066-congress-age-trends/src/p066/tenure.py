"""Service counts and newcomer flags from a member-by-congress panel."""
from __future__ import annotations

import pandas as pd


def add_service(d: pd.DataFrame) -> pd.DataFrame:
    """Prior congresses served (within the data, either chamber) and a first-appearance flag.

    Members already serving in the first congress of the data are left-censored (flagged).
    """
    d = d.sort_values(["bioguide", "congress"]).copy()
    d = d.drop_duplicates(["bioguide", "congress", "chamber"])
    first = d.groupby("bioguide").congress.transform("min")
    d["prior"] = d.groupby("bioguide").congress.rank(method="dense").astype(int) - 1
    d["newcomer"] = (d.congress == first).astype(int)
    d["left_censored"] = (first == d.congress.min()).astype(int)
    return d
