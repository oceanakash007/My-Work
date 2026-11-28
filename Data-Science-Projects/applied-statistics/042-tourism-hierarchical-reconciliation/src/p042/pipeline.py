"""Hierarchical and grouped reconciliation of Australian domestic overnight trips (Total / State / Purpose / Region).

    python -m p042.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import hts as H

METHODS = ["Base (incoherent)", "Bottom-up", "Top-down (historical proportions)", "OLS", "WLS (structural)", "MinT (shrinkage)"]


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h = a["horizon"]

    d = read_rd(cfg["data"]["source"], root / "data")
    d["key"] = d.Region + " | " + d.Purpose
    Y = d.pivot_table(index="Quarter", columns="key", values="Trips", aggfunc="sum").sort_index()
    bottom = d.drop_duplicates("key").set_index("key").loc[Y.columns, ["State", "Purpose", "Region"]]
    bottom["StatePurpose"] = bottom.State + " | " + bottom.Purpose
    S, labels = H.summing_matrix(bottom, ["State", "Purpose", "StatePurpose", "Region"])
    level = np.array([l[0] for l in labels])
    R.scalar("n_bottom", S.shape[1], "{:d}")
    R.scalar("n_total", S.shape[0], "{:d}")
    R.scalar("n_quarters", len(Y), "{:d}")
    R.scalar("pct_zero_bottom", 100 * float((Y.to_numpy() == 0).mean()), "{:.1f}")
    Yall = (S @ Y.to_numpy().T)            # n x T
    q = list(Y.index)

    rows = []
    with env.timer(timing, "fit_seconds"):
        for o in a["origins"]:
            oi = q.index(o)
            tr, te = Yall[:, : oi + 1], Yall[:, oi + 1: oi + 1 + h]
            base, resid = np.zeros((S.shape[0], h)), np.zeros((tr.shape[1], S.shape[0]))
            for i in range(S.shape[0]):
                fc, e = H.ets_forecast(tr[i], h)
                base[i], resid[:, i] = fc, e
            Wmint, lam = H.shrink_cov(resid[4:])
            rec = {"Base (incoherent)": base, "Bottom-up": H.bottom_up(S, base),
                   "Top-down (historical proportions)": H.top_down_proportions(S, base, tr[-S.shape[1]:]),
                   "OLS": H.reconcile(S, base, np.eye(S.shape[0])), "WLS (structural)": H.reconcile(S, base, np.diag(S.sum(1))),
                   "MinT (shrinkage)": H.reconcile(S, base, Wmint)}
            scale = np.array([np.mean(np.abs(tr[i, 4:] - tr[i, :-4])) for i in range(S.shape[0])])
            scale[scale == 0] = np.nan
            for mth, f in rec.items():
                err = np.abs(te - f) / scale[:, None]
                for lv in np.unique(level):
                    rows.append({"origin": o, "method": mth, "level": lv, "mase": float(np.nanmean(err[level == lv])),
                                 "coherent": float(np.max(np.abs(f[0] - f[-S.shape[1]:].sum(0))))})
            R.scalar(f"lambda_{o}", lam, "{:.2f}")
            print(o, f"{time.time() - t0:.0f}s", flush=True)
    E = pd.DataFrame(rows)
    lvl_order = ["Total", "State", "Purpose", "StatePurpose", "Region", "Bottom"]
    T = E.groupby(["method", "level"]).mase.mean().unstack().reindex(index=METHODS, columns=lvl_order)
    nser = {lv: int((level == lv).sum()) for lv in lvl_order}
    T.columns = [f"{c.replace('StatePurpose', 'State x purpose').replace('Bottom', 'Region x purpose')} ({nser[c]})" for c in lvl_order]
    T["Average over levels"] = T.mean(axis=1)
    T = T.reset_index().rename(columns={"method": "Method"})
    R.table("accuracy", T, f"Mean MASE by level of the hierarchy ({len(a['origins'])} origins, horizons 1-{h} quarters)",
            {c: "{:.3f}" for c in T.columns if c != "Method"},
            note="Number of series per level in parentheses. Base forecasts are additive damped ETS on the square-root scale for every series.")
    t = T.set_index("Method")
    keys = dict(zip(METHODS, ["base", "bu", "td", "ols", "wls", "mint"]))
    for m in METHODS:
        R.scalar(f"avg_{keys[m]}", t.loc[m, "Average over levels"], "{:.3f}")
        R.scalar(f"tot_{keys[m]}", t.loc[m].iloc[0], "{:.3f}")
        R.scalar(f"bot_{keys[m]}", t.loc[m].iloc[5], "{:.3f}")
    R.scalar("best_avg", t["Average over levels"].idxmin(), "{}")
    # does MinT improve on base at every level?
    better = (t.loc["MinT (shrinkage)"].iloc[:6] <= t.loc["Base (incoherent)"].iloc[:6]).sum()
    R.scalar("mint_levels_better", int(better), "{:d}")
    R.scalar("base_incoherence", E[(E.method == "Base (incoherent)")].coherent.mean(), "{:,.0f}")

    # ---- figure
    fig, ax = plots.figure(6.4, 3.0)
    cols = [c for c in T.columns if c not in ("Method", "Average over levels")]
    base_row = t.loc["Base (incoherent)", cols].to_numpy()
    xs = np.arange(len(cols))
    for m, c, mk in [("Bottom-up", plots.SERIES[1], "s"), ("Top-down (historical proportions)", plots.SERIES[2], "v"),
                     ("OLS", plots.SERIES[4], "D"), ("WLS (structural)", plots.SERIES[3], "^"), ("MinT (shrinkage)", plots.SERIES[0], "o")]:
        ax.plot(xs, 100 * (t.loc[m, cols].to_numpy() / base_row - 1), marker=mk, color=c, label=m)
    ax.axhline(0, color=plots.MUTED, linewidth=0.8)
    ax.set_xticks(xs, [c.split(" (")[0] for c in cols], fontsize=7, rotation=15)
    ax.set_ylabel("MASE relative to base forecasts (%)")
    ax.legend(fontsize=7, frameon=False)
    R.figure("relative", plots.save(fig, root / "reports/figures/relative"))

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
