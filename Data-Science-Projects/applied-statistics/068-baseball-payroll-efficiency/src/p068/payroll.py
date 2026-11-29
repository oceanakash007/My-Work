"""Team payroll construction and relative payroll."""
from __future__ import annotations

import numpy as np
import pandas as pd


def team_payroll(sal: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    p = sal.groupby(["yearID", "teamID"]).salary.sum().rename("payroll").reset_index()
    t = teams[["yearID", "teamID", "lgID", "franchID", "W", "L", "R", "RA"]].merge(p, on=["yearID", "teamID"])
    t["wpct"] = t.W / (t.W + t.L)
    t["rel_pay"] = t.payroll / t.groupby("yearID").payroll.transform("mean")
    t["log_rel"] = np.log(t.rel_pay)
    t["pyth"] = t.R ** 2 / (t.R ** 2 + t.RA ** 2)
    return t
