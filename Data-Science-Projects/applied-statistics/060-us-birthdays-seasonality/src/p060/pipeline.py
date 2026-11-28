"""Weekday, holiday and seasonal effects in US daily births, 1969-1988.

    python -m p060.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import calendar as C

LABELS = {"new_year": "New Year's Day", "july4": "Independence Day", "thanksgiving": "Thanksgiving", "christmas": "Christmas Day",
          "memorial": "Memorial Day", "labor": "Labor Day", "xmas_eve": "Christmas Eve", "xmas_week": "26-31 December",
          "halloween": "Halloween", "valentine": "Valentine's Day", "fri13": "Friday the 13th", "day13": "Other 13ths", "leap": "29 February"}


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["date"] = pd.to_datetime(d.date).dt.tz_localize(None) if pd.to_datetime(d.date).dt.tz is None else pd.to_datetime(d.date).dt.tz_convert(None)
    y = d.groupby("date").births.sum().sort_index()
    R.scalar("n_days", len(y), "{:,d}")
    R.scalar("total_births", y.sum() / 1e6, "{:.1f}")
    R.scalar("mean_daily", y.mean(), "{:,.0f}")
    dates = y.index
    X = C.features(dates, a["fourier_k"])
    X["year"] = dates.year.astype(str)
    X["dow"] = dates.dayofweek.astype(str)
    X["era"] = np.where(dates.year >= 1979, "late", "early")
    X["dow_era"] = X.dow + "_" + X.era
    D = pd.get_dummies(X[["year", "dow_era"]], drop_first=True, dtype=float)
    feats = [c for c in X.columns if c not in ("year", "dow", "era", "dow_era")]
    M = pd.concat([D, X[feats].astype(float)], axis=1)
    M.insert(0, "const", 1.0)
    fit = sm.GLM(y.to_numpy(), M, family=sm.families.Poisson()).fit(scale="X2")
    R.scalar("dispersion", fit.scale, "{:.1f}")
    pr = fit.predict(M)
    R.scalar("mape_fit", 100 * np.mean(np.abs(y - pr) / y), "{:.1f}")

    # weekday effects by era relative to Monday... compute from the model as percentage vs weekday mean
    rows = []
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for era in ["early", "late"]:
        eff = []
        for k in range(7):
            col = f"dow_era_{k}_{era}"
            eff.append(fit.params[col] if col in fit.params else 0.0)
        eff = np.array(eff)
        if era == "late":  # reference column is 0_early; late effects are relative to the same reference
            pass
        eff_rel = 100 * (np.exp(eff - eff[:5].mean()) - 1)
        for k in range(7):
            rows.append({"era": era, "day": names[k], "pct": eff_rel[k]})
    W = pd.DataFrame(rows).pivot(index="day", columns="era", values="pct").reindex(names)
    W.columns = ["1969-1978 (% vs weekday mean)", "1979-1988 (% vs weekday mean)"]
    W.insert(0, "Day", W.index)
    R.table("weekday", W.reset_index(drop=True), "Day-of-week effects on births relative to the Monday-Friday mean, by decade",
            {c: "{:+.1f}" for c in W.columns if c != "Day"}, note="From a quasi-Poisson model with year, decade-specific weekday, 10-pair Fourier seasonality and special-day effects.")
    R.scalar("sun_early", W.iloc[6, 1], "{:+.1f}")
    R.scalar("sun_late", W.iloc[6, 2], "{:+.1f}")
    R.scalar("sat_early", W.iloc[5, 1], "{:+.1f}")
    R.scalar("sat_late", W.iloc[5, 2], "{:+.1f}")

    # special days
    ci = fit.conf_int()
    sp = []
    for k, lab in LABELS.items():
        sp.append({"Day": lab, "Days in data": int(X[k].sum()), "Effect (%)": 100 * (np.exp(fit.params[k]) - 1),
                   "95% CI": f"{100 * (np.exp(ci.loc[k, 0]) - 1):+.1f} to {100 * (np.exp(ci.loc[k, 1]) - 1):+.1f}"})
        R.scalar(f"sp_{k}", 100 * (np.exp(fit.params[k]) - 1), "{:+.1f}")
        R.scalar(f"spci_{k}", f"{100 * (np.exp(ci.loc[k, 0]) - 1):+.1f} to {100 * (np.exp(ci.loc[k, 1]) - 1):+.1f}", "{}")
    SP = pd.DataFrame(sp).sort_values("Effect (%)")
    R.table("special", SP, "Special-day effects on births (percentage difference from an otherwise similar day)", {"Days in data": "{:d}", "Effect (%)": "{:+.1f}"},
            note="Adjusted for year, decade-specific weekday and smooth seasonality; quasi-Poisson standard errors.")

    # seasonal profile
    doy = np.arange(1, 366)
    S = np.zeros(365)
    for k in range(1, a["fourier_k"] + 1):
        S += fit.params[f"s{k}"] * np.sin(2 * np.pi * k * doy / 365.25) + fit.params[f"c{k}"] * np.cos(2 * np.pi * k * doy / 365.25)
    S = 100 * (np.exp(S - S.mean()) - 1)
    R.scalar("season_peak_day", pd.Timestamp("1987-01-01") + pd.Timedelta(days=int(np.argmax(S))), "{:%d %B}")
    R.scalar("season_trough_day", pd.Timestamp("1987-01-01") + pd.Timedelta(days=int(np.argmin(S))), "{:%d %B}")
    R.scalar("season_amp", S.max() - S.min(), "{:.1f}")

    # figure
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].plot(pd.date_range("1987-01-01", periods=365), S, color=plots.SERIES[0])
    axs[0].axhline(0, color=plots.MUTED, linewidth=0.8)
    axs[0].set_ylabel("Seasonal effect (%)")
    axs[0].xaxis.set_major_formatter(__import__("matplotlib.dates", fromlist=["DateFormatter"]).DateFormatter("%b"))
    axs[0].tick_params(axis="x", labelsize=7)
    yy = np.arange(len(SP))
    axs[1].barh(yy, SP["Effect (%)"], color=[plots.SERIES[1] if v < 0 else plots.SERIES[0] for v in SP["Effect (%)"]], height=0.6)
    axs[1].axvline(0, color=plots.MUTED, linewidth=0.8)
    axs[1].set_yticks(yy, SP.Day, fontsize=6.5)
    axs[1].set_xlabel("Effect on births (%)")
    fig.tight_layout()
    R.figure("season_special", plots.save(fig, root / "reports/figures/season_special"))

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.meta.update({"config": cfg, "versions": env.versions(), "timing": timing})
    R.write()
    print((root / "reports/results.md").read_text())
    print(json.dumps(timing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
