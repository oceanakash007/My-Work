"""Week-ahead hourly footfall forecasting for four Melbourne pedestrian sensors.

    python -m p046.pipeline --config config.yaml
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
from . import features as F

FEATS = ["sensor", "hour", "dow", "doy", "holiday", "xmas_period", "lag_week", "lag_2week", "mean4", "holiday_lagweek"]
NOHOL = [f for f in FEATS if f not in ("holiday", "xmas_period", "holiday_lagweek")]
METHODS = ["Same hour last week", "Mean of last 4 weeks", "LightGBM (no holiday features)", "LightGBM (global, with holidays)"]
SHORT = dict(zip(METHODS, ["sn", "mean", "gbmnh", "gbm"]))


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["local"] = pd.to_datetime(d.Date) + pd.to_timedelta(d.Time, unit="h")
    d = d.drop_duplicates(["Sensor", "local"])  # daylight-saving fall-back hour
    R.scalar("n_obs", len(d), "{:,d}")
    R.scalar("n_sensors", d.Sensor.nunique(), "{:d}")
    G = F.complete_grid(d[["Sensor", "local", "Count"]])
    R.scalar("pct_missing", 100 * G.Count.isna().mean(), "{:.1f}")
    G = pd.concat([F.add_features(g, [2015, 2016]) for _, g in G.groupby("Sensor")], ignore_index=True)
    sensors = sorted(G.Sensor.unique())
    G["sensor"] = pd.Categorical(G.Sensor, categories=sensors)
    for s in sensors:
        R.scalar(f"missing_{s.split()[0].lower()}", 100 * G[G.Sensor == s].Count.isna().mean(), "{:.1f}")
    # MASE scale: in-sample mean absolute seasonal (weekly) naive error in 2015
    y15 = G[G.local < "2016-01-01"]
    scale = (y15.Count - y15.lag_week).abs().groupby(y15.Sensor).mean()

    start = pd.Timestamp(a["test_start"])
    out = []
    with env.timer(timing, "fit_seconds"):
        for w in range(a["n_weeks"]):
            o = start + pd.Timedelta(weeks=w)
            tr = G[(G.local < o) & G.Count.notna() & G.lag_week.notna()]
            te = G[(G.local >= o) & (G.local < o + pd.Timedelta(weeks=1)) & G.Count.notna() & G.lag_week.notna() & G.mean4.notna()].copy()
            if te.empty:
                continue
            for name, feats in [("LightGBM (global, with holidays)", FEATS), ("LightGBM (no holiday features)", NOHOL)]:
                m = lgb.LGBMRegressor(random_state=seed, **a["lightgbm"]).fit(tr[feats], tr.Count)
                te[name] = m.predict(te[feats])
            te["Same hour last week"] = te.lag_week
            te["Mean of last 4 weeks"] = te.mean4
            te["origin"] = o
            out.append(te)
    T = pd.concat(out, ignore_index=True)
    T["scale"] = T.Sensor.map(scale)
    T["day"] = T.local.dt.normalize()
    special = (T.holiday == 1) | (T.holiday_lagweek == 1) | (T.xmas_period == 1)
    R.scalar("n_test", len(T), "{:,d}")
    R.scalar("n_special_days", T[special].day.nunique(), "{:d}")

    rows = []
    for m in METHODS:
        e = (T.Count - T[m]).abs()
        rows.append({"Method": m, "MAE (counts)": e.mean(), "RMSE (counts)": np.sqrt(((T.Count - T[m]) ** 2).mean()),
                     "MASE": (e / T.scale).mean(), "MASE (ordinary days)": (e / T.scale)[~special].mean(),
                     "MASE (holiday-affected days)": (e / T.scale)[special].mean()})
    A = pd.DataFrame(rows)
    R.table("accuracy", A, f"Week-ahead accuracy of hourly footfall forecasts (4 sensors, {a['n_weeks']} weekly origins, July-December 2016)",
            {"MAE (counts)": "{:.0f}", "RMSE (counts)": "{:.0f}", "MASE": "{:.3f}", "MASE (ordinary days)": "{:.3f}", "MASE (holiday-affected days)": "{:.3f}"},
            note="Holiday-affected days: public holidays, days one week after a public holiday (when the weekly lag is a holiday), and 24 December to 2 January. MASE scales by each sensor's 2015 mean absolute week-on-week change.")
    t = A.set_index("Method")
    for m, s in SHORT.items():
        R.scalar(f"mae_{s}", t.loc[m, "MAE (counts)"], "{:.0f}")
        R.scalar(f"mase_{s}", t.loc[m, "MASE"], "{:.3f}")
        R.scalar(f"maseord_{s}", t.loc[m, "MASE (ordinary days)"], "{:.3f}")
        R.scalar(f"masehol_{s}", t.loc[m, "MASE (holiday-affected days)"], "{:.3f}")

    # by sensor
    bs_rows = []
    for s in sensors:
        g = T[T.Sensor == s]
        row = {"Sensor": s, "Mean hourly count": g.Count.mean(), "Hours": len(g)}
        for m in METHODS:
            row[m] = ((g.Count - g[m]).abs() / g.scale).mean()
        bs_rows.append(row)
    S = pd.DataFrame(bs_rows)
    R.table("by_sensor", S, "MASE by sensor", {"Mean hourly count": "{:,.0f}", "Hours": "{:,d}"} | {m: "{:.3f}" for m in METHODS})
    for _, r in S.iterrows():
        k = r.Sensor.split()[0].lower()
        R.scalar(f"sens_gbm_{k}", r["LightGBM (global, with holidays)"], "{:.3f}")
        R.scalar(f"sens_sn_{k}", r["Same hour last week"], "{:.3f}")
        R.scalar(f"sens_mean_{k}", r["Mean of last 4 weeks"], "{:.3f}")
        R.scalar(f"count_{k}", r["Mean hourly count"], "{:,.0f}")

    # paired differences (daily MASE, bootstrap over days)
    for m in METHODS:
        T[f"se_{SHORT[m]}"] = (T.Count - T[m]).abs() / T.scale
    D = T.groupby("day")[[f"se_{s}" for s in SHORT.values()]].mean()
    Ds = T[special].groupby("day")[[f"se_{s}" for s in SHORT.values()]].mean()
    for nm, s1, s2, DD in [("d_gbm_mean", "gbm", "mean", D), ("d_gbm_gbmnh", "gbm", "gbmnh", D), ("d_gbm_gbmnh_hol", "gbm", "gbmnh", Ds),
                           ("d_mean_sn", "mean", "sn", D)]:
        v = (DD[f"se_{s1}"] - DD[f"se_{s2}"]).to_numpy()
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(a["n_boot"])]
        R.estimate(nm, {"estimate": v.mean(), "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)}, "{:+.3f}")

    # ---- figure: (a) MASE by sensor; (b) Melbourne Cup week at Bourke Street Mall
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    yy = np.arange(len(sensors))
    for j, (m, c, mk) in enumerate([("Same hour last week", plots.NEUTRAL, "s"), ("Mean of last 4 weeks", plots.SERIES[2], "^"),
                                    ("LightGBM (no holiday features)", plots.SERIES[1], "D"), ("LightGBM (global, with holidays)", plots.SERIES[0], "o")]):
        axs[0].scatter(S[m], yy + (j - 1.5) * 0.15, color=c, marker=mk, s=18, label=m.replace("LightGBM (global, with holidays)", "LightGBM (with holidays)"))
    axs[0].set_yticks(yy, [s.replace(" (North)", "").replace(" (West)", "") for s in S.Sensor], fontsize=7)
    axs[0].set_xlabel("MASE")
    axs[0].legend(fontsize=6, frameon=False, loc="lower right")
    cup = pd.Timestamp("2016-11-01")
    k = T[(T.Sensor == "Bourke Street Mall (North)") & (T.local >= cup - pd.Timedelta(days=2)) & (T.local < cup + pd.Timedelta(days=2))].sort_values("local")
    axs[1].plot(k.local, k.Count, color="black", linewidth=1.1, label="Observed")
    axs[1].plot(k.local, k["Same hour last week"], color=plots.NEUTRAL, linewidth=0.9, label="Same hour last week")
    axs[1].plot(k.local, k["LightGBM (no holiday features)"], color=plots.SERIES[1], linewidth=0.9, label="LightGBM (no holidays)")
    axs[1].plot(k.local, k["LightGBM (global, with holidays)"], color=plots.SERIES[0], linewidth=0.9, label="LightGBM (with holidays)")
    axs[1].set_ylabel("Pedestrians per hour")
    axs[1].set_title("Bourke Street Mall, Melbourne Cup 2016", fontsize=8)
    axs[1].tick_params(axis="x", labelrotation=30, labelsize=6.5)
    axs[1].legend(fontsize=6, frameon=False, loc="upper left")
    axs[1].set_ylim(top=axs[1].get_ylim()[1] * 1.3)
    fig.tight_layout()
    R.figure("sensors_cup", plots.save(fig, root / "reports/figures/sensors_cup"))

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
