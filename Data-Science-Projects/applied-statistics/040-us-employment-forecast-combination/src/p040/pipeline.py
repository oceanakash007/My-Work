"""Do simple forecast combinations beat the best individual method? 148 US employment series, 12-month horizon.

    python -m p040.pipeline --config config.yaml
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
from . import models as M

INDIV = ["Seasonal naive", "Damped ETS", "Airline SARIMA", "Theta"]
COMBOS = ["Mean (ETS, SARIMA, Theta)", "Median (ETS, SARIMA, Theta)", "Selection (best at previous origin)"]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h = a["horizon"]

    d = read_rd(cfg["data"]["source"], root / "data")
    d["date"] = pd.to_datetime(d.Month, format="%Y %b")
    d = d[(d.date >= a["start"])].dropna(subset=["Employed"])
    W = d.pivot(index="date", columns="Series_ID", values="Employed").sort_index()
    titles = d.drop_duplicates("Series_ID").set_index("Series_ID").Title
    W = W.loc[:, W.notna().all() & (W > 0).all()]
    R.scalar("n_series", W.shape[1], "{:d}")
    R.scalar("first", str(W.index[0].date())[:7], "{}")
    R.scalar("last", str(W.index[-1].date())[:7], "{}")

    rows = []
    prev_best = {}
    with env.timer(timing, "fit_seconds"):
        for o in a["origins"]:
            o = pd.Timestamp(o)
            for sid in W.columns:
                y = W[sid]
                tr = np.log(y[y.index <= o].to_numpy())
                te = np.log(y[(y.index > o)].to_numpy()[:h])
                if len(te) < h:
                    continue
                fc = {"Seasonal naive": M.snaive(tr, h), "Damped ETS": M.ets(tr, h), "Airline SARIMA": M.airline(tr, h), "Theta": M.theta(tr, h)}
                core = np.vstack([fc["Damped ETS"], fc["Airline SARIMA"], fc["Theta"]])
                fc["Mean (ETS, SARIMA, Theta)"] = core.mean(0)
                fc["Median (ETS, SARIMA, Theta)"] = np.median(core, 0)
                fc["Selection (best at previous origin)"] = fc[prev_best.get(sid, "Damped ETS")]
                errs = {k: M.mase(te, v, tr) for k, v in fc.items()}
                for k, e in errs.items():
                    for i, v in enumerate(e):
                        rows.append({"origin": o, "series": sid, "model": k, "h": i + 1, "mase": v})
                prev_best[sid] = min(["Damped ETS", "Airline SARIMA", "Theta"], key=lambda k: errs[k].mean())
            print(o.date(), f"{time.time() - t0:.0f}s", flush=True)
    E = pd.DataFrame(rows)
    R.scalar("n_forecasts", E[E.model == "Theta"].groupby(["origin", "series"]).ngroups, "{:,}")

    per = E.groupby(["model", "series", "origin"]).mase.mean().reset_index()
    tab = []
    models = INDIV + COMBOS
    piv = per.pivot_table(index=["series", "origin"], columns="model", values="mase")
    for m in models:
        v = piv[m].to_numpy()
        boots = [np.nanmean(v[rng.integers(0, len(v), len(v))]) for _ in range(a["n_boot"])]
        rank = piv[INDIV[1:] + COMBOS[:2]].rank(axis=1).mean()[m] if m in INDIV[1:] + COMBOS[:2] else np.nan
        tab.append({"Method": m, "Mean MASE": np.nanmean(v), "Lower 95%": np.percentile(boots, 2.5), "Upper 95%": np.percentile(boots, 97.5),
                    "Median MASE": np.nanmedian(v), "Mean rank (5 methods)": rank,
                    "MASE h=1-3": E[(E.model == m) & (E.h <= 3)].mase.mean(), "MASE h=10-12": E[(E.model == m) & (E.h >= 10)].mase.mean()})
    T = pd.DataFrame(tab)
    R.table("accuracy", T, f"Forecast accuracy over {W.shape[1]} series and {len(a['origins'])} origins (12-month horizon)",
            {"Mean MASE": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}", "Median MASE": "{:.3f}",
             "Mean rank (5 methods)": lambda v: "" if pd.isna(v) else f"{v:.2f}", "MASE h=1-3": "{:.3f}", "MASE h=10-12": "{:.3f}"},
            note="MASE scaled by in-sample seasonal naive MAE on the log scale. Rank among damped ETS, SARIMA, Theta, mean and median combinations. Intervals: bootstrap over series-origins.")
    keys = dict(zip(models, ["snaive", "ets", "sarima", "theta", "mean", "median", "select"]))
    for m in models:
        r = T.set_index("Method").loc[m]
        R.scalar(f"mase_{keys[m]}", r["Mean MASE"], "{:.3f}")
        R.scalar(f"mdmase_{keys[m]}", r["Median MASE"], "{:.3f}")
    best_ind = T[T.Method.isin(INDIV)].sort_values("Mean MASE").Method.iloc[0]
    R.scalar("best_ind", best_ind, "{}")
    d1 = piv["Mean (ETS, SARIMA, Theta)"] - piv[best_ind]
    boots = [np.nanmean(d1.to_numpy()[rng.integers(0, len(d1), len(d1))]) for _ in range(a["n_boot"])]
    R.estimate("comb_vs_best", {"estimate": float(np.nanmean(d1)), "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)}, "{:+.3f}")
    R.scalar("pct_comb_beats_best", 100 * float(np.nanmean(d1 < 0)), "{:.0f}")
    worst = piv[["Damped ETS", "Airline SARIMA", "Theta"]].max(axis=1)
    R.scalar("pct_comb_beats_worst", 100 * float(np.nanmean(piv["Mean (ETS, SARIMA, Theta)"] < worst)), "{:.0f}")
    R.scalar("comb_tail_p90", float(np.nanpercentile(piv["Mean (ETS, SARIMA, Theta)"], 90)), "{:.2f}")
    R.scalar("best_tail_p90", float(np.nanpercentile(piv[best_ind], 90)), "{:.2f}")

    # ---- figure: MASE by horizon
    hz = E.groupby(["model", "h"]).mase.mean().unstack(0)
    fig, ax = plots.figure(5.8, 3.0)
    for m, c, mk in [("Seasonal naive", plots.NEUTRAL, "s"), ("Damped ETS", plots.SERIES[1], "^"), ("Airline SARIMA", plots.SERIES[2], "v"),
                     ("Theta", plots.SERIES[3], "D"), ("Mean (ETS, SARIMA, Theta)", plots.SERIES[0], "o")]:
        ax.plot(hz.index, hz[m], marker=mk, markersize=3.5, color=c, label=m, linewidth=2 if m.startswith("Mean") else 1.2)
    ax.set_xlabel("Forecast horizon (months)")
    ax.set_ylabel("Mean MASE")
    ax.legend(fontsize=7, frameon=False)
    R.figure("horizon", plots.save(fig, root / "reports/figures/horizon"))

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
