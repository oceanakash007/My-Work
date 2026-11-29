"""Racial disparities in Minneapolis police stops (2017): search rates and a veil-of-darkness test.

    python -m p055.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import sun as S

RACES = ["White", "Black", "East African", "Latino", "Native American", "Other"]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["utc"] = pd.to_datetime(d.date).dt.tz_localize(None) if pd.to_datetime(d.date).dt.tz is None else pd.to_datetime(d.date).dt.tz_convert("UTC").dt.tz_localize(None)
    d["local"] = d.utc.dt.tz_localize("UTC").dt.tz_convert(a["tz"]).dt.tz_localize(None)
    R.scalar("n_stops", len(d), "{:,d}")
    R.scalar("pct_traffic", 100 * (d.problem == "traffic").mean(), "{:.0f}")
    R.scalar("n_nonmdc", int((d.MDC == "other").sum()), "{:,d}")
    m = d[d.MDC == "MDC"].copy()
    R.scalar("n_mdc", len(m), "{:,d}")
    R.scalar("pct_race_unknown", 100 * (m.race == "Unknown").mean(), "{:.0f}")
    k = m[m.race.isin(RACES)].copy()
    R.scalar("n_known", len(k), "{:,d}")
    k["search"] = ((k.personSearch == "YES") | (k.vehicleSearch == "YES")).astype(int)
    k["hour"] = k.local.dt.hour
    k["hourband"] = pd.cut(k.hour, [-1, 5, 11, 17, 23], labels=["night", "morning", "afternoon", "evening"]).astype(str)
    k["race"] = pd.Categorical(k.race, categories=RACES)
    k["gender"] = k.gender.fillna("Unknown")
    shares = k.race.value_counts(normalize=True)
    for r_ in ["White", "Black", "East African"]:
        R.scalar(f"share_{r_.split()[0].lower()}", 100 * shares[r_], "{:.0f}")

    # ---- search rates: raw and adjusted
    rows = []
    adj = smf.logit("search ~ C(race, Treatment('White')) + problem + C(gender) + C(hourband) + C(neighborhood)", k).fit(disp=0, maxiter=200)
    ci = adj.conf_int()
    for r_ in RACES:
        s = k[k.race == r_]
        row = {"Group": r_, "Stops": len(s), "Search rate (%)": 100 * s.search.mean(),
               "Traffic-stop search rate (%)": 100 * s[s.problem == "traffic"].search.mean(),
               "Suspicious-person search rate (%)": 100 * s[s.problem == "suspicious"].search.mean()}
        if r_ == "White":
            row["Adjusted OR vs White"], row["95% CI"] = 1.0, "reference"
        else:
            t = f"C(race, Treatment('White'))[T.{r_}]"
            row["Adjusted OR vs White"], row["95% CI"] = np.exp(adj.params[t]), f"{np.exp(ci.loc[t, 0]):.2f}-{np.exp(ci.loc[t, 1]):.2f}"
            R.estimate(f"or_{r_.split()[0].lower()}", {"estimate": np.exp(adj.params[t]), "ci_low": np.exp(ci.loc[t, 0]), "ci_high": np.exp(ci.loc[t, 1])}, "{:.2f}")
        rows.append(row)
        R.scalar(f"srate_{r_.split()[0].lower()}", row["Search rate (%)"], "{:.1f}")
    T = pd.DataFrame(rows)
    R.table("search", T, f"Search rates by officer-recorded race in stops with recorded race (n = {len(k):,})",
            {"Stops": "{:,d}", "Search rate (%)": "{:.1f}", "Traffic-stop search rate (%)": "{:.1f}", "Suspicious-person search rate (%)": "{:.1f}", "Adjusted OR vs White": "{:.2f}"},
            note="Search: person or vehicle search. Adjusted odds ratios from logistic regression with stop type, gender, time of day and neighbourhood fixed effects.")

    # ---- veil of darkness (traffic stops, Black vs White drivers)
    v = k[(k.problem == "traffic") & k.race.isin(["Black", "White"])].copy()
    days = v.local.dt.normalize().unique()
    st = {dd: S.sunset_utc(dd, a["lat"], a["lon"]) for dd in days}
    du = {dd: S.dusk_utc(dd, a["lat"], a["lon"]) for dd in days}
    v["day"] = v.local.dt.normalize()
    v["sunset"] = v.day.map(st)
    v["dusk"] = v.day.map(du)
    v["clock"] = v.local.dt.hour + v.local.dt.minute / 60
    v = v[(v.clock >= a["window_start_hour"]) & (v.clock <= a["window_end_hour"])]
    v = v[~((v.utc > v.sunset) & (v.utc < v.dusk))]  # drop ambiguous twilight
    v["dark"] = (v.utc >= v.dusk).astype(int)
    v["black"] = (v.race == "Black").astype(int)
    v["dow"] = v.local.dt.dayofweek
    R.scalar("n_vod", len(v), "{:,d}")
    R.scalar("pct_dark", 100 * v.dark.mean(), "{:.0f}")
    R.scalar("black_light", 100 * v[v.dark == 0].black.mean(), "{:.0f}")
    R.scalar("black_dark", 100 * v[v.dark == 1].black.mean(), "{:.0f}")
    vrows = []
    for nm, f in [("Clock-time spline", "black ~ dark + bs(clock, df=6)"),
                  ("+ day of week", "black ~ dark + bs(clock, df=6) + C(dow)"),
                  ("+ neighbourhood", "black ~ dark + bs(clock, df=6) + C(dow) + C(neighborhood)")]:
        fit = smf.logit(f, v).fit(disp=0, maxiter=300)
        c = fit.conf_int().loc["dark"]
        vrows.append({"Model": nm, "OR (dark vs light)": np.exp(fit.params["dark"]), "95% CI": f"{np.exp(c[0]):.2f}-{np.exp(c[1]):.2f}",
                      "p-value": fit.pvalues["dark"]})
        last = (fit, c)
    VT = pd.DataFrame(vrows)
    R.table("vod", VT, f"Veil-of-darkness test: odds that a stopped driver is Black in darkness vs daylight (traffic stops {a['window_start_hour']:g}-{a['window_end_hour']:g} h, n = {len(v):,})",
            {"OR (dark vs light)": "{:.2f}", "p-value": "{:.3f}"},
            note="Comparisons at the same clock time across the year; stops between sunset and the end of civil twilight excluded. OR < 1 would indicate Black drivers are stopped more often when race is easier to see.")
    for i, k_ in enumerate(["base", "dow", "nbhd"]):
        R.scalar(f"vod_or_{k_}", VT.iloc[i]["OR (dark vs light)"], "{:.2f}")
        R.scalar(f"vod_ci_{k_}", VT.iloc[i]["95% CI"], "{}")
        R.scalar(f"vod_p_{k_}", VT.iloc[i]["p-value"], "{:.2f}")

    # ---- figure
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    TT = T.sort_values("Search rate (%)")
    se = np.sqrt(TT["Search rate (%)"] * (100 - TT["Search rate (%)"]) / TT.Stops)
    yy = np.arange(len(TT))
    axs[0].barh(yy, TT["Search rate (%)"], xerr=1.96 * se, color=plots.SERIES[0], height=0.6, error_kw={"elinewidth": 0.8})
    axs[0].set_yticks(yy, TT.Group, fontsize=7)
    axs[0].set_xlabel("Stops with a search (%)")
    v["bin"] = (v.clock * 2).round() / 2
    for dk, c, lab in [(0, plots.SERIES[2], "Daylight"), (1, plots.SERIES[1], "Dark")]:
        g = v[v.dark == dk].groupby("bin").black.agg(["mean", "size"])
        g = g[g["size"] >= 40]
        axs[1].plot(g.index, 100 * g["mean"], marker="o", markersize=3, color=c, label=lab)
    axs[1].set_xlabel("Local clock time (hours)")
    axs[1].set_ylabel("Stopped drivers who are Black (%)")
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    R.figure("search_vod", plots.save(fig, root / "reports/figures/search_vod"))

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
