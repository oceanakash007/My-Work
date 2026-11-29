"""Cohort construction: harmonise Rotterdam (development) and GBSG (validation).

Decisions, each stated in the paper's Methods:

* GBSG enrolled only node-positive patients, so the development cohort is
  restricted to Rotterdam patients with at least one positive node.
* Outcome is recurrence-free survival (RFS): recurrence or death, whichever
  comes first. In Rotterdam, a patient without recurrence who died is an event
  at the time of death; otherwise time is the recurrence or censoring time.
* Follow-up is administratively censored at 7 years in both cohorts, the
  longest follow-up they share.
* Tumour size is recorded in mm in GBSG and in three bands in Rotterdam; GBSG
  is mapped to the same bands. Grade 1 and 2 are combined because Rotterdam
  records no grade 1 tumours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dsr.fetch import read_rd

PREDICTORS = ["age", "meno", "size_20_50", "size_gt50", "grade3", "nodes", "pgr", "er", "hormon"]


def load(cfg: dict, data_dir="data") -> tuple[pd.DataFrame, pd.DataFrame]:
    rot = read_rd(cfg["data"]["development"], data_dir)
    gb = read_rd(cfg["data"]["validation"], data_dir)
    admin = cfg["data"]["admin_censor_days"]
    return harmonise_rotterdam(rot, admin), harmonise_gbsg(gb, admin)


def _censor(time: pd.Series, event: pd.Series, admin: int) -> tuple[pd.Series, pd.Series]:
    over = time > admin
    return time.where(~over, admin), event.where(~over, 0)


def harmonise_rotterdam(df: pd.DataFrame, admin: int) -> pd.DataFrame:
    df = df[df["nodes"] > 0].copy()
    time = np.where(df["recur"] == 1, df["rtime"], df["dtime"])
    event = ((df["recur"] == 1) | (df["death"] == 1)).astype(int)
    out = pd.DataFrame({
        "age": df["age"], "meno": df["meno"],
        "size_20_50": (df["size"] == "20-50").astype(int), "size_gt50": (df["size"] == ">50").astype(int),
        "grade3": (df["grade"] == 3).astype(int), "nodes": df["nodes"], "pgr": df["pgr"], "er": df["er"],
        "hormon": df["hormon"], "time": time, "event": event,
    })
    out["time"], out["event"] = _censor(out["time"], out["event"], admin)
    return _check(out.reset_index(drop=True), "Rotterdam")


def harmonise_gbsg(df: pd.DataFrame, admin: int) -> pd.DataFrame:
    out = pd.DataFrame({
        "age": df["age"], "meno": df["meno"],
        "size_20_50": ((df["size"] > 20) & (df["size"] <= 50)).astype(int),
        "size_gt50": (df["size"] > 50).astype(int),
        "grade3": (df["grade"] == 3).astype(int), "nodes": df["nodes"], "pgr": df["pgr"], "er": df["er"],
        "hormon": df["hormon"], "time": df["rfstime"], "event": df["status"],
    })
    out["time"], out["event"] = _censor(out["time"], out["event"], admin)
    return _check(out.reset_index(drop=True), "GBSG")


def _check(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if df[PREDICTORS + ["time", "event"]].isna().any().any():
        raise ValueError(f"{name}: missing values after harmonisation")
    if (df["time"] <= 0).any():
        raise ValueError(f"{name}: non-positive follow-up time")
    if not set(df["event"].unique()) <= {0, 1}:
        raise ValueError(f"{name}: event must be 0/1")
    if (df["nodes"] < 1).any():
        raise ValueError(f"{name}: node-negative patients present")
    return df


def design(df: pd.DataFrame) -> pd.DataFrame:
    """Model matrix with the transformations used by every model.

    Positive nodes enter as log(nodes); hormone receptors as log(1 + fmol/l);
    age as a centred quadratic to allow higher risk at young and old ages.
    """
    X = pd.DataFrame({
        "age_c": (df["age"] - 55) / 10, "age_c2": ((df["age"] - 55) / 10) ** 2, "meno": df["meno"],
        "size_20_50": df["size_20_50"], "size_gt50": df["size_gt50"], "grade3": df["grade3"],
        "log_nodes": np.log(df["nodes"]), "log_pgr": np.log1p(df["pgr"]), "log_er": np.log1p(df["er"]),
        "hormon": df["hormon"],
    }, index=df.index)
    return X.astype(float)


def table_one(dev: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Case-mix comparison: medians (IQR) and percentages."""
    def med(s):
        q = s.quantile([0.25, 0.5, 0.75])
        return f"{q[0.5]:.0f} ({q[0.25]:.0f}-{q[0.75]:.0f})"

    def pct(s):
        return f"{100 * s.mean():.1f}%"

    rows = [
        ("Patients", f"{len(dev):,}", f"{len(val):,}"),
        ("RFS events within 7 years", f"{dev.event.sum():,} ({pct(dev.event)})", f"{val.event.sum():,} ({pct(val.event)})"),
        ("Age, years, median (IQR)", med(dev.age), med(val.age)),
        ("Postmenopausal", pct(dev.meno), pct(val.meno)),
        ("Tumour size 20-50 mm", pct(dev.size_20_50), pct(val.size_20_50)),
        ("Tumour size >50 mm", pct(dev.size_gt50), pct(val.size_gt50)),
        ("Grade 3", pct(dev.grade3), pct(val.grade3)),
        ("Positive nodes, median (IQR)", med(dev.nodes), med(val.nodes)),
        ("Progesterone receptor, fmol/l, median (IQR)", med(dev.pgr), med(val.pgr)),
        ("Oestrogen receptor, fmol/l, median (IQR)", med(dev.er), med(val.er)),
        ("Hormonal therapy", pct(dev.hormon), pct(val.hormon)),
        ("Follow-up, days, median (IQR)", med(dev.time), med(val.time)),
    ]
    return pd.DataFrame(rows, columns=["Characteristic", "Rotterdam (development)", "GBSG (validation)"])
