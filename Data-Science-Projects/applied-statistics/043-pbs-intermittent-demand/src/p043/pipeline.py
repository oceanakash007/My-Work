"""Intermittent demand forecasting for Australian PBS prescription counts.

    python -m p043.pipeline --config config.yaml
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
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import intermittent as I

METHODS = ["Zero", "Naive", "Seasonal naive", "Mean of last 12", "SES", "Damped ETS (seasonal)", "Croston", "SBA", "TSB"]
CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]


def ets(y, h):
    try:
        f = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12,
                                 initialization_method="estimated").fit().forecast(h)
        return np.clip(f, 0, None)
    except Exception:
        return np.full(h, np.mean(y[-12:]))


def forecasts(y, h, a):
    return {
        "Zero": np.zeros(h),
        "Naive": np.full(h, y[-1]),
        "Seasonal naive": np.resize(y[-12:], h),
        "Mean of last 12": np.full(h, y[-12:].mean()),
        "SES": I.ses_opt(y, h, a["ses_grid"])[0],
        "Damped ETS (seasonal)": ets(y, h),
        "Croston": I.croston(y, h, a["croston_alpha"]),
        "SBA": I.croston(y, h, a["croston_alpha"], "sba"),
        "TSB": I.tsb(y, h, a["tsb_alpha"], a["tsb_beta"]),
    }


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
    d["key"] = d.Concession + "|" + d.Type + "|" + d.ATC2
    W = d.pivot_table(index="date", columns="key", values="Scripts", aggfunc="sum").sort_index().fillna(0)
    R.scalar("n_keys", W.shape[1], "{:d}")
    R.scalar("n_months", W.shape[0], "{:d}")
    R.scalar("first", W.index[0].strftime("%b %Y"), "{}")
    R.scalar("last", W.index[-1].strftime("%b %Y"), "{}")

    rows, kept = [], set()
    excl = {"never": 0, "late_start": 0, "ended": 0, "short": 0}
    with env.timer(timing, "fit_seconds"):
        for o in a["origins"]:
            oi = int(np.flatnonzero(W.index == pd.Timestamp(o))[0])
            for k in W.columns:
                y = W[k].to_numpy(float)
                tr, te = y[: oi + 1], y[oi + 1: oi + 1 + h]
                nz = np.flatnonzero(tr > 0)
                if len(nz) == 0:
                    excl["never"] += 1
                    continue
                if nz[0] > 0:
                    excl["late_start"] += 1
                tr = tr[nz[0]:]  # leading zeros = not yet listed, not demand
                # eligible: some demand in the last year, enough history, non-degenerate scale
                if (tr[-12:] > 0).sum() == 0:
                    excl["ended"] += 1
                    continue
                if len(tr) < a["class_window"] or I.scales(tr)[0] == 0:
                    excl["short"] += 1
                    continue
                kept.add(k)
                cls, adi, cv2 = I.classify(tr[-a["class_window"]:], a["adi_cut"], a["cv2_cut"])
                for m, f in forecasts(tr, h, a).items():
                    rows.append({"origin": o, "key": k, "cls": cls, "adi": adi, "pzero": float((tr == 0).mean()),
                                 "type": k.split("|")[1], "method": m, **I.errors(te, f, tr)})
    E = pd.DataFrame(rows)
    E.to_csv(root / "reports/errors.csv", index=False)
    cases = E[E.method == "Zero"]
    for kx, v in excl.items():
        R.scalar(f"excl_{kx}", v, "{:d}")
    R.scalar("n_series", len(kept), "{:d}")
    R.scalar("n_cases", len(cases), "{:d}")
    for c in CLASSES:
        R.scalar(f"n_{c}", int((cases.cls == c).sum()), "{:d}")
    R.scalar("pct_il", 100 * cases.cls.isin(["intermittent", "lumpy"]).mean(), "{:.0f}")
    ilc = cases[cases.cls.isin(["intermittent", "lumpy"])]
    R.scalar("pct_il_safety", 100 * (ilc.type == "Safety net").mean(), "{:.0f}")
    R.scalar("pct_safety_all", 100 * (cases.type == "Safety net").mean(), "{:.0f}")

    # ---- accuracy table: all cases and intermittent+lumpy cases
    IL = E.cls.isin(["intermittent", "lumpy"])
    tab = []
    for m in METHODS:
        s, si = E[E.method == m], E[(E.method == m) & IL]
        tab.append({"Method": m, "MASE (all)": s.mase.mean(), "RMSSE (all)": s.rmsse.mean(),
                    "MASE (int./lumpy)": si.mase.mean(), "Median MASE (int./lumpy)": si.mase.median(), "RMSSE (int./lumpy)": si.rmsse.mean(),
                    "Scaled bias (int./lumpy)": si.sbias.mean()})
    T = pd.DataFrame(tab)
    R.table("accuracy", T, f"Accuracy of 12-month-ahead forecasts ({len(cases)} series-origins; {int(IL[E.method=='Zero'].sum())} intermittent or lumpy)",
            {c: "{:.3f}" for c in T.columns if c != "Method"} | {"Scaled bias (int./lumpy)": "{:+.3f}"},
            note="MASE and RMSSE scale errors by the in-sample one-step naive error; scaled bias is the mean forecast minus actual over the MASE scale (positive = over-forecast). Lower MASE/RMSSE is better.")
    t = T.set_index("Method")
    short = {"Zero": "zero", "Naive": "naive", "Seasonal naive": "snaive", "Mean of last 12": "mean", "SES": "ses",
             "Damped ETS (seasonal)": "ets", "Croston": "croston", "SBA": "sba", "TSB": "tsb"}
    for m, s in short.items():
        R.scalar(f"mase_all_{s}", t.loc[m, "MASE (all)"], "{:.3f}")
        R.scalar(f"rmsse_all_{s}", t.loc[m, "RMSSE (all)"], "{:.3f}")
        R.scalar(f"mase_il_{s}", t.loc[m, "MASE (int./lumpy)"], "{:.3f}")
        R.scalar(f"mdmase_il_{s}", t.loc[m, "Median MASE (int./lumpy)"], "{:.3f}")
        R.scalar(f"rmsse_il_{s}", t.loc[m, "RMSSE (int./lumpy)"], "{:.3f}")
        R.scalar(f"bias_il_{s}", t.loc[m, "Scaled bias (int./lumpy)"], "{:+.3f}")
    R.scalar("best_mase_il", t["MASE (int./lumpy)"].idxmin(), "{}")
    R.scalar("best_mdmase_il", t["Median MASE (int./lumpy)"].idxmin(), "{}")
    R.scalar("best_rmsse_il", t["RMSSE (int./lumpy)"].idxmin(), "{}")
    R.scalar("best_mase_all", t["MASE (all)"].idxmin(), "{}")
    R.scalar("best_rmsse_all", t["RMSSE (all)"].idxmin(), "{}")

    # ---- paired differences with series-clustered bootstrap
    P = E.pivot_table(index=["origin", "key"], columns="method", values=["mase", "rmsse"])
    clsP = E.drop_duplicates(["origin", "key"]).set_index(["origin", "key"]).cls.reindex(P.index)
    ilP = clsP.isin(["intermittent", "lumpy"]).to_numpy()
    keys = P.index.get_level_values("key").to_numpy()

    def cboot(v, g):
        ug = np.unique(g)
        idx = {u: np.flatnonzero(g == u) for u in ug}
        bs = []
        for _ in range(a["n_boot"]):
            pick = rng.choice(ug, len(ug))
            bs.append(np.nanmean(np.concatenate([v[idx[u]] for u in pick])))
        return {"estimate": float(np.nanmean(v)), "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5))}

    for name, met, m1, m2, mask in [("d_tsb_sba_rmsse", "rmsse", "TSB", "SBA", ilP), ("d_sba_croston_rmsse", "rmsse", "SBA", "Croston", ilP),
                                    ("d_zero_sba_mase", "mase", "Zero", "SBA", ilP), ("d_zero_sba_rmsse", "rmsse", "Zero", "SBA", ilP),
                                    ("d_ets_sba_rmsse", "rmsse", "Damped ETS (seasonal)", "SBA", ilP),
                                    ("d_ets_ses_rmsse_smooth", "rmsse", "Damped ETS (seasonal)", "SES", ~ilP)]:
        v = (P[(met, m1)] - P[(met, m2)]).to_numpy()[mask]
        R.estimate(name, cboot(v, keys[mask]), "{:+.3f}")

    # zero-forecast trap: share of intermittent/lumpy cases where Zero has lowest MASE / RMSSE
    Pm, Pr = P["mase"][METHODS][ilP], P["rmsse"][METHODS][ilP]
    R.scalar("zero_best_mase_pct", 100 * (Pm.idxmin(axis=1) == "Zero").mean(), "{:.0f}")
    R.scalar("zero_best_rmsse_pct", 100 * (Pr.idxmin(axis=1) == "Zero").mean(), "{:.0f}")

    # ---- by class table (MASE and RMSSE for selected methods)
    sel = ["Zero", "Seasonal naive", "SES", "Damped ETS (seasonal)", "SBA", "TSB"]
    cl = []
    for c in CLASSES:
        s = E[E.cls == c]
        row = {"Class": c.capitalize(), "N": int((s.method == "Zero").sum())}
        for m in sel:
            row[m] = f"{s[s.method == m].mase.mean():.2f} / {s[s.method == m].rmsse.mean():.2f}"
        cl.append(row)
    R.table("by_class", pd.DataFrame(cl), "Mean MASE / RMSSE by demand class (Syntetos-Boylan-Croston)", {"N": "{:d}"},
            note=f"Classes from the training data at each origin: ADI cut-off {a['adi_cut']}, CV$^2$ cut-off {a['cv2_cut']}.")

    # ---- figure: rank of each method under MASE vs RMSSE, intermittent+lumpy
    rk = pd.DataFrame({"MASE": t["MASE (int./lumpy)"].rank(), "RMSSE": t["RMSSE (int./lumpy)"].rank()})
    fig, axs = plots.figure(6.4, 3.0, ncols=2) if "ncols" in plots.figure.__code__.co_varnames else (None, None)
    if fig is None:
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    order = t["RMSSE (int./lumpy)"].sort_values().index
    yy = np.arange(len(order))
    for ax, col, lab in [(axs[0], "MASE (int./lumpy)", "Mean MASE"), (axs[1], "RMSSE (int./lumpy)", "Mean RMSSE")]:
        vals = t.loc[order, col].to_numpy()
        cols = [plots.SERIES[1] if m == "Zero" else plots.SERIES[0] for m in order]
        ax.scatter(vals, yy, color=cols, s=28, zorder=3)
        ax.hlines(yy, vals.min() * 0.95, vals, color=plots.MUTED, linewidth=0.6)
        ax.set_xlabel(lab + " (intermittent/lumpy)", fontsize=8)
        ax.set_yticks(yy, order, fontsize=7)
        ax.invert_yaxis()
    axs[1].tick_params(labelleft=False)
    fig.tight_layout()
    R.figure("metrics", plots.save(fig, root / "reports/figures/metrics"))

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
