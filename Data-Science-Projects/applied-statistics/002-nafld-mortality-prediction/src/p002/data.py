"""Cohort assembly for the NAFLD community cohort.

Structure of the source data (R ``survival`` package, ``nafld1/2/3``):

* ``nafld1`` - one row per person: age, sex, weight, height, BMI, follow-up
  time and vital status from the index date. Each NAFLD case has up to four
  age- and sex-matched controls sharing ``case.id``.
* ``nafld2`` - laboratory and vital-sign measurements with days relative to
  the index date.
* ``nafld3`` - dated diagnoses of metabolic and cardiovascular conditions.

Data-quality rules, all reported in the paper:

* ``chol`` duplicates ``hdl`` row for row in this release, so it is unusable.
* Blood pressure and smoking are recorded at baseline for too few people
  (about 13% and 5%) and blood pressure contains impossible values; neither is used.
* ``fib4`` is recorded only for NAFLD cases; using it would leak case status.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dsr.fetch import read_rd

COMORBIDITIES = ["diabetes", "htn", "dyslipidemia", "cvd"]


def load(cfg: dict, data_dir="data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = cfg["data"]
    return (read_rd(d["subjects"], data_dir), read_rd(d["labs"], data_dir), read_rd(d["events"], data_dir))


def quality_checks(labs: pd.DataFrame) -> dict:
    """Facts about the lab table that justify excluding variables."""
    h = labs[labs.test == "hdl"].set_index(["id", "days"])["value"]
    c = labs[labs.test == "chol"].set_index(["id", "days"])["value"]
    common = h.index.intersection(c.index)
    sbp = labs[labs.test == "sbp"]["value"]
    return {
        "chol_equals_hdl_share": float((h.loc[common] == c.loc[common]).mean()),
        "chol_hdl_pairs": int(len(common)),
        "sbp_implausible": int(((sbp < 60) | (sbp > 260)).sum()),
        "sbp_records": int(len(sbp)),
    }


def build_cohort(subjects: pd.DataFrame, labs: pd.DataFrame, events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = subjects.dropna(subset=["case.id"]).copy()
    s["matched_set"] = s["case.id"].astype(int)
    s["nafld"] = (s["case.id"] == s["id"]).astype(int)

    # baseline comorbidity: any diagnosis on or before the index date
    ev = events[events["days"] <= 0].copy()
    ev["event"] = ev["event"].where(~ev["event"].isin(cfg["cohort"]["cvd_events"]), "cvd")
    flags = (ev[ev["event"].isin(COMORBIDITIES)].assign(v=1)
             .pivot_table(index="id", columns="event", values="v", aggfunc="max"))
    s = s.merge(flags, left_on="id", right_index=True, how="left")
    for c in COMORBIDITIES:
        s[c] = s[c].fillna(0).astype(int) if c in s else 0

    # baseline HDL: most recent value in the window before the index date
    w = cfg["data"]["lab_window_days"]
    h = labs[(labs.test == "hdl") & (labs.days <= 0) & (labs.days >= -w)].sort_values("days")
    s = s.merge(h.groupby("id")["value"].last().rename("hdl"), left_on="id", right_index=True, how="left")

    s["bmi"] = s["bmi"].where((s["bmi"] >= 12) & (s["bmi"] <= 80))       # implausible BMI -> missing
    s["n_comorbid"] = s[COMORBIDITIES].sum(axis=1)
    s = s.rename(columns={"futime": "time", "status": "event"})
    keep = ["id", "matched_set", "nafld", "age", "male", "bmi", "hdl", *COMORBIDITIES, "n_comorbid", "time", "event"]
    out = s[keep].reset_index(drop=True)
    if (out["time"] <= 0).any():
        raise ValueError("non-positive follow-up")
    return out


def table_one(c: pd.DataFrame) -> pd.DataFrame:
    def summ(d):
        q = d["age"].quantile([0.25, 0.5, 0.75])
        b = d["bmi"].dropna().quantile([0.25, 0.5, 0.75])
        h = d["hdl"].dropna().quantile([0.25, 0.5, 0.75])
        return [f"{len(d):,}", f"{q[.5]:.0f} ({q[.25]:.0f}-{q[.75]:.0f})", f"{100 * d.male.mean():.1f}%",
                f"{b[.5]:.1f} ({b[.25]:.1f}-{b[.75]:.1f})", f"{100 * d.bmi.isna().mean():.1f}%",
                f"{h[.5]:.0f} ({h[.25]:.0f}-{h[.75]:.0f})", f"{100 * d.hdl.isna().mean():.1f}%",
                *[f"{100 * d[k].mean():.1f}%" for k in COMORBIDITIES],
                f"{d.time.median() / 365.25:.1f}", f"{d.event.sum():,} ({100 * d.event.mean():.1f}%)"]
    labels = ["People", "Age, median (IQR)", "Male", "BMI, median (IQR)", "BMI missing", "HDL mg/dl, median (IQR)",
              "HDL missing", "Diabetes", "Hypertension", "Dyslipidaemia", "Cardiovascular disease",
              "Follow-up, years, median", "Deaths"]
    return pd.DataFrame({"Characteristic": labels, "NAFLD": summ(c[c.nafld == 1]),
                         "Matched controls": summ(c[c.nafld == 0])})
