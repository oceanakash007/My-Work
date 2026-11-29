"""Global LightGBM versus per-series ETS/SARIMA for 152 Australian retail turnover series.

    python -m p041.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import global_model as G, local as L

MODELS = ["Seasonal naive", "Damped ETS (local)", "Airline SARIMA (local)", "LightGBM (global)", "Mean of ETS and LightGBM"]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h, nl = a["horizon"], a["n_lags"]

    d = read_rd(cfg["data"]["source"], root / "data")
    d["date"] = pd.to_datetime(d.Month, format="%Y %b")
    d = d[d.date >= a["start"]]
    W = d.pivot(index="date", columns="Series ID", values="Turnover").sort_index()
    W = W.loc[:, W.notna().all() & (W > 0).all()]
    meta = d.drop_duplicates("Series ID").set_index("Series ID")[["State", "Industry"]]
    R.scalar("n_series", W.shape[1], "{:d}")
    R.scalar("first", str(W.index[0].date())[:7], "{}")
    R.scalar("last", str(W.index[-1].date())[:7], "{}")
    months = W.index.month.to_numpy()
    LY = np.log(W.to_numpy())
    size = W.iloc[-24:].mean()

    rows = []
    with env.timer(timing, "fit_seconds"):
        for o in a["origins"]:
            oi = int(np.flatnonzero(W.index == pd.Timestamp(o))[0])
            if oi + h >= len(W):
                h_eff = len(W) - 1 - oi
            else:
                h_eff = h
            Xs, Ys = [], []
            for j in range(W.shape[1]):
                X, Y = G.windows(LY[:, j], months, nl, h, oi)
                Xs.append(X)
                Ys.append(Y)
            gbm = lgb.LGBMRegressor(random_state=seed, verbose=-1, **a["lightgbm"]).fit(np.vstack(Xs), np.concatenate(Ys))
            mf = months[oi + 1: oi + 1 + h_eff]
            mf = np.r_[mf, ((mf[-1] + np.arange(1, h - len(mf) + 1) - 1) % 12) + 1] if len(mf) < h else mf
            for j, sid in enumerate(W.columns):
                tr, te = LY[: oi + 1, j], LY[oi + 1: oi + 1 + h_eff, j]
                Xf, lv = G.forecast_rows(tr, mf, nl, h)
                fg = (gbm.predict(Xf) + lv)[:h_eff]
                fe = L.ets(tr, h)[:h_eff]
                fc = {"Seasonal naive": L.snaive(tr, h)[:h_eff], "Damped ETS (local)": fe, "Airline SARIMA (local)": L.airline(tr, h)[:h_eff],
                      "LightGBM (global)": fg, "Mean of ETS and LightGBM": (fe + fg) / 2}
                for k, f in fc.items():
                    e = L.mase(te, f, tr)
                    for i, v in enumerate(e):
                        rows.append({"origin": o, "series": sid, "model": k, "h": i + 1, "mase": v})
            print(o, h_eff, f"{time.time() - t0:.0f}s", flush=True)
    E = pd.DataFrame(rows)
    per = E.groupby(["series", "origin", "model"]).mase.mean().unstack()
    tab = []
    for m in MODELS:
        v = per[m].to_numpy()
        boots = [np.nanmean(v[rng.integers(0, len(v), len(v))]) for _ in range(a["n_boot"])]
        tab.append({"Method": m, "Mean MASE": np.nanmean(v), "Lower 95%": np.percentile(boots, 2.5), "Upper 95%": np.percentile(boots, 97.5),
                    "Median MASE": np.nanmedian(v), "Share of series-origins best": float(np.mean(per[MODELS[1:]].idxmin(axis=1) == m)) if m != MODELS[0] else np.nan})
    T = pd.DataFrame(tab)
    R.table("accuracy", T, f"Accuracy of 12-month-ahead retail turnover forecasts ({W.shape[1]} series, {len(a['origins'])} origins)",
            {"Mean MASE": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}", "Median MASE": "{:.3f}",
             "Share of series-origins best": lambda v: "" if pd.isna(v) else f"{100 * v:.0f}%"},
            note="MASE on log turnover scaled by in-sample seasonal naive error.")
    keys = dict(zip(MODELS, ["snaive", "ets", "sarima", "gbm", "comb"]))
    for m in MODELS:
        R.scalar(f"mase_{keys[m]}", T.set_index("Method").loc[m, "Mean MASE"], "{:.3f}")
    for k, (m1, m2) in {"gbm_ets": ("LightGBM (global)", "Damped ETS (local)"), "comb_ets": ("Mean of ETS and LightGBM", "Damped ETS (local)"),
                        "gbm_sarima": ("LightGBM (global)", "Airline SARIMA (local)")}.items():
        dd = (per[m1] - per[m2]).to_numpy()
        boots = [np.nanmean(dd[rng.integers(0, len(dd), len(dd))]) for _ in range(a["n_boot"])]
        R.estimate(f"diff_{k}", {"estimate": float(np.nanmean(dd)), "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)}, "{:+.3f}")

    # when does global win? by series size tercile and volatility
    per2 = per.reset_index()
    per2["size"] = per2.series.map(size)
    per2["tercile"] = pd.qcut(per2["size"], 3, labels=["Small", "Medium", "Large"])
    vol = pd.Series(np.std(np.diff(LY, axis=0)[-60:], axis=0), index=W.columns)
    per2["noisy"] = pd.qcut(per2.series.map(vol), 3, labels=["Smooth", "Medium noise", "Noisy"])
    rows = []
    for col, labels in [("tercile", ["Small", "Medium", "Large"]), ("noisy", ["Smooth", "Medium noise", "Noisy"])]:
        for lb in labels:
            s = per2[per2[col] == lb]
            rows.append({"Grouping": "Turnover size" if col == "tercile" else "Month-to-month volatility", "Group": lb,
                         **{m: s[m].mean() for m in MODELS[1:4]}, "Global better (%)": 100 * np.mean(s["LightGBM (global)"] < s["Damped ETS (local)"])})
    G_ = pd.DataFrame(rows)
    R.table("by_group", G_, "Mean MASE by series size and volatility tercile", {m: "{:.3f}" for m in MODELS[1:4]} | {"Global better (%)": "{:.0f}"})
    gb = G_.set_index("Group")
    R.scalar("gbm_win_noisy", gb.loc["Noisy", "Global better (%)"], "{:.0f}")
    R.scalar("gbm_win_smooth", gb.loc["Smooth", "Global better (%)"], "{:.0f}")
    R.scalar("gbm_win_small", gb.loc["Small", "Global better (%)"], "{:.0f}")
    R.scalar("gbm_win_large", gb.loc["Large", "Global better (%)"], "{:.0f}")

    # ---- figure
    hz = E.groupby(["model", "h"]).mase.mean().unstack(0)
    fig, ax = plots.figure(5.8, 3.0)
    for m, c, mk in [("Seasonal naive", plots.NEUTRAL, "s"), ("Damped ETS (local)", plots.SERIES[1], "^"), ("Airline SARIMA (local)", plots.SERIES[2], "v"),
                     ("LightGBM (global)", plots.SERIES[3], "D"), ("Mean of ETS and LightGBM", plots.SERIES[0], "o")]:
        ax.plot(hz.index, hz[m], marker=mk, markersize=3.5, color=c, label=m)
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
