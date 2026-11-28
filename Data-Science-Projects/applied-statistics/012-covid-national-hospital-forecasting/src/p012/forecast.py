"""Weekly country panel and two-week-ahead forecasts of COVID-19 hospital occupancy."""
from __future__ import annotations

import numpy as np
import pandas as pd

USE = ["location", "date", "new_cases", "hosp_patients", "people_fully_vaccinated_per_hundred", "population", "stringency_index"]


def weekly_panel(raw: pd.DataFrame, min_reports: int, exclude: list[str]) -> pd.DataFrame:
    """Country x ISO week: mean occupancy per million, cases per 100k, vaccination, stringency."""
    d = raw[~raw["location"].isin(exclude)]
    counts = d.dropna(subset=["hosp_patients"]).groupby("location").size()
    keep = counts[counts >= min_reports].index
    d = d[d["location"].isin(keep)].copy()
    d["week"] = d["date"].dt.to_period("W-SUN").dt.start_time
    w = d.groupby(["location", "week"]).agg(hosp=("hosp_patients", "mean"), cases=("new_cases", "sum"),
                                           vax=("people_fully_vaccinated_per_hundred", "max"),
                                           stringency=("stringency_index", "mean"), pop=("population", "first")).reset_index()
    w["hosp_pm"] = w["hosp"] / w["pop"] * 1e6
    w["cases_p100k"] = w["cases"] / w["pop"] * 1e5
    w["vax"] = w.groupby("location")["vax"].ffill().fillna(0)
    return w.sort_values(["location", "week"]).reset_index(drop=True)


def features(w: pd.DataFrame, h: int) -> pd.DataFrame:
    """Features known at week t and the target log(1 + occupancy per million) at t + h."""
    out = []
    for loc, g in w.groupby("location"):
        g = g.set_index("week").asfreq("W-MON")
        g["location"] = loc
        lh = np.log1p(g["hosp_pm"])
        lc = np.log1p(g["cases_p100k"].clip(lower=0))
        f = pd.DataFrame(index=g.index)
        f["location"] = loc
        for k in range(4):
            f[f"lhosp_{k}"] = lh.shift(k)
            f[f"lcases_{k}"] = lc.shift(k)
        f["hosp_growth_1"] = lh - lh.shift(1)
        f["hosp_growth_2"] = lh - lh.shift(2)
        f["cases_growth_1"] = lc - lc.shift(1)
        f["vax"] = g["vax"].ffill()
        f["stringency"] = g["stringency"].ffill()
        woy = f.index.isocalendar().week.astype(float)
        f["woy_sin"], f["woy_cos"] = np.sin(2 * np.pi * woy / 52.18), np.cos(2 * np.pi * woy / 52.18)
        f["target"] = lh.shift(-h)
        f["current"] = lh
        f["pop"] = g["pop"].ffill()
        out.append(f.reset_index().rename(columns={"index": "week"}))
    F = pd.concat(out, ignore_index=True)
    return F.dropna(subset=["lhosp_0", "lhosp_1", "lhosp_2", "lhosp_3", "lcases_0"]).reset_index(drop=True)


FEATS = [*(f"lhosp_{k}" for k in range(4)), *(f"lcases_{k}" for k in range(4)), "hosp_growth_1", "hosp_growth_2",
         "cases_growth_1", "vax", "stringency", "woy_sin", "woy_cos"]


def naive(F: pd.DataFrame) -> np.ndarray:
    return F["lhosp_0"].to_numpy()


def trend(F: pd.DataFrame, h: int) -> np.ndarray:
    """Continue the last week's log growth for h weeks, damped by half to avoid runaway extrapolation."""
    return (F["lhosp_0"] + 0.5 * h * F["hosp_growth_1"].fillna(0)).to_numpy()
