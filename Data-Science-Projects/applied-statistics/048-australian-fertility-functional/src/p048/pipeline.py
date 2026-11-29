"""Forecasting age-specific fertility for Australia and its states with functional data models.

    python -m p048.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import fdm as F

METHODS = ["Naive (last year's curve)", "Age-wise random walk with drift", "Lee-Carter", "FDM (random walk with drift)", "FDM (damped trend)"]
SHORT = dict(zip(METHODS, ["naive", "agerwd", "lc", "fdmrwd", "fdmdamp"]))


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    H, K = a["max_h"], a["n_components"]

    d = read_rd(cfg["data"]["source"], root / "data")
    regions = list(d.Region.unique())
    ages = np.sort(d.Age.unique()).astype(float)
    years = np.sort(d.Year.unique())
    R.scalar("n_regions", len(regions), "{:d}")
    R.scalar("first_year", int(years[0]), "{:d}")
    R.scalar("last_year", int(years[-1]), "{:d}")
    R.scalar("age_min", int(ages[0]), "{:d}")
    R.scalar("age_max", int(ages[-1]), "{:d}")
    cubes = {r: d[d.Region == r].pivot(index="Year", columns="Age", values="Rate").loc[years].to_numpy(float) for r in regions}

    # descriptive: Australia
    A = cubes["Australia"]
    tf = F.tfr(A)
    mab = (A * ages).sum(1) / A.sum(1)
    for y in [1975, 2001, 2008, int(years[-1])]:
        R.scalar(f"tfr_{y}", float(tf[years == y][0]), "{:.2f}")
    R.scalar("tfr_min_year", int(years[np.argmin(tf)]), "{:d}")
    R.scalar("mab_first", float(mab[0]), "{:.1f}")
    R.scalar("mab_last", float(mab[-1]), "{:.1f}")
    LA = F.smooth_ages(np.log(np.maximum(A, a["floor"])), ages, a["smooth_bandwidth"])
    _, _, _, var = F.fpca(LA, K)
    R.scalar("var_pc_one", 100 * var[0], "{:.1f}")
    R.scalar("var_pc_k", 100 * var.sum(), "{:.1f}")

    rows = []
    with env.timer(timing, "fit_seconds"):
        for r in regions:
            Y = cubes[r]
            Lraw = np.log(np.maximum(Y, a["floor"]))
            for o in a["origins"]:
                tr = years <= o
                hh = min(H, int(years[-1] - o))
                L = F.smooth_ages(Lraw[tr], ages, a["smooth_bandwidth"])
                fc = {
                    "Naive (last year's curve)": np.repeat(Lraw[tr][-1:], hh, 0),
                    "Age-wise random walk with drift": F.forecast_agewise_rwd(Lraw[tr], hh),
                    "Lee-Carter": F.forecast_lee_carter(L, hh),
                    "FDM (random walk with drift)": F.forecast_fdm(L, hh, K, "rwd"),
                    "FDM (damped trend)": F.forecast_fdm(L, hh, K, "damped"),
                }
                actual = Y[(years > o) & (years <= o + hh)]
                for m, f in fc.items():
                    rate = np.exp(f)
                    for h in range(hh):
                        rows.append({"region": r, "origin": o, "h": h + 1, "method": m,
                                     "mae": np.mean(np.abs(rate[h] - actual[h])),
                                     "tfr_err": F.tfr(rate[h]) - F.tfr(actual[h])})
    E = pd.DataFrame(rows)
    E["tfr_abs"] = E.tfr_err.abs()
    E.to_csv(root / "reports/errors.csv", index=False)
    R.scalar("n_forecasts", len(E[E.method == METHODS[0]]), "{:,d}")

    tab = []
    for m in METHODS:
        s = E[E.method == m]
        tab.append({"Method": m, "MAE h=1": s[s.h == 1].mae.mean(), "MAE h=5": s[s.h == 5].mae.mean(), "MAE h=10": s[s.h == 10].mae.mean(),
                    "MAE (all h)": s.mae.mean(), "TFR abs. error (all h)": s.tfr_abs.mean(), "TFR bias (all h)": s.tfr_err.mean()})
    T = pd.DataFrame(tab)
    R.table("accuracy", T, f"Accuracy of age-specific fertility forecasts ({len(regions)} regions, {len(a['origins'])} origins {a['origins'][0]}-{a['origins'][-1]}, horizons 1-{H} years)",
            {c: "{:.2f}" for c in T.columns if c.startswith("MAE")} | {"TFR abs. error (all h)": "{:.3f}", "TFR bias (all h)": "{:+.3f}"},
            note="MAE: mean absolute error of births per 1000 women, averaged over single years of age 15-49. TFR: total fertility rate (births per woman).")
    t = T.set_index("Method")
    for m, s in SHORT.items():
        R.scalar(f"mae_{s}", t.loc[m, "MAE (all h)"], "{:.2f}")
        R.scalar(f"maeone_{s}", t.loc[m, "MAE h=1"], "{:.2f}")
        R.scalar(f"maeten_{s}", t.loc[m, "MAE h=10"], "{:.2f}")
        R.scalar(f"tfr_{s}", t.loc[m, "TFR abs. error (all h)"], "{:.3f}")
        R.scalar(f"tfrbias_{s}", t.loc[m, "TFR bias (all h)"], "{:+.3f}")
    R.scalar("best_mae", t["MAE (all h)"].idxmin(), "{}")
    R.scalar("best_tfr", t["TFR abs. error (all h)"].idxmin(), "{}")

    # by origin period: before vs after the 2001 trough (trend reversal)
    E["period"] = np.where(E.origin <= 2003, "early", "late")
    per = E.groupby(["period", "method"]).mae.mean().unstack(0)
    for m, s in SHORT.items():
        R.scalar(f"maeearly_{s}", per.loc[m, "early"], "{:.2f}")
        R.scalar(f"maelate_{s}", per.loc[m, "late"], "{:.2f}")

    # by region table (MAE all h)
    bt = E.groupby(["region", "method"]).mae.mean().unstack()[METHODS]
    bt.insert(0, "Region", bt.index)
    R.table("by_region", bt.reset_index(drop=True), "Mean absolute error (births per 1000 women) by region, all horizons", {m: "{:.2f}" for m in METHODS})
    R.scalar("n_regions_fdmdamp_best", int((bt[METHODS].idxmin(axis=1) == "FDM (damped trend)").sum()), "{:d}")
    R.scalar("n_regions_naive_best", int((bt[METHODS].idxmin(axis=1) == "Naive (last year's curve)").sum()), "{:d}")

    # paired bootstrap over region-origin blocks
    P = E.pivot_table(index=["region", "origin", "h"], columns="method", values="mae")
    blocks = P.index.get_level_values(0) + "_" + P.index.get_level_values(1).astype(str)
    ub = np.unique(blocks)
    ix = {u: np.flatnonzero(blocks == u) for u in ub}
    for nm, m1, m2 in [("d_rwd_naive", "FDM (random walk with drift)", "Naive (last year's curve)"), ("d_damp_rwd", "FDM (damped trend)", "FDM (random walk with drift)"),
                       ("d_lc_naive", "Lee-Carter", "Naive (last year's curve)")]:
        v = (P[m1] - P[m2]).to_numpy()
        bs = [np.mean(np.concatenate([v[ix[u]] for u in rng.choice(ub, len(ub))])) for _ in range(a["n_boot"])]
        R.estimate(nm, {"estimate": float(v.mean()), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.2f}")

    Pt = E.pivot_table(index=["region", "origin", "h"], columns="method", values="tfr_abs")
    v = (Pt["FDM (random walk with drift)"] - Pt["Naive (last year's curve)"]).to_numpy()
    bs = [np.mean(np.concatenate([v[ix[u]] for u in rng.choice(ub, len(ub))])) for _ in range(a["n_boot"])]
    R.estimate("d_tfr_rwd_naive", {"estimate": float(v.mean()), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.3f}")
    R.scalar("n_regions_fdmrwd_best", int((bt[METHODS].idxmin(axis=1) == "FDM (random walk with drift)").sum()), "{:d}")

    # ---- figure
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    for j, y in enumerate([1975, 1990, 2005, int(years[-1])]):
        axs[0].plot(ages, A[years == y][0], color=plots.SERIES[j], linewidth=1.3, label=str(y))
    axs[0].set_xlabel("Age")
    axs[0].set_ylabel("Births per 1000 women")
    axs[0].legend(fontsize=7, frameon=False, title="Australia", title_fontsize=7)
    hz = E.groupby(["method", "h"]).mae.mean().unstack(0)
    for m, c, mk in [("Naive (last year's curve)", plots.NEUTRAL, "s"), ("Age-wise random walk with drift", plots.SERIES[3], "v"), ("Lee-Carter", plots.SERIES[2], "^"),
                     ("FDM (random walk with drift)", plots.SERIES[1], "D"), ("FDM (damped trend)", plots.SERIES[0], "o")]:
        axs[1].plot(hz.index, hz[m], marker=mk, markersize=3, color=c, linewidth=1, label=m)
    axs[1].set_xlabel("Forecast horizon (years)")
    axs[1].set_ylabel("MAE (births per 1000 women)")
    axs[1].legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    R.figure("curves_horizon", plots.save(fig, root / "reports/figures/curves_horizon"))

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
