"""Two-week-ahead forecasting of national COVID-19 hospital occupancy with rolling origins.

    python -m p012.pipeline --config config.yaml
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
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsr import env, plots, report, stats as S
from dsr.fetch import fetch
from . import forecast as Fc

MODELS = ["Naive (last week)", "Damped trend", "Ridge (global)", "LightGBM (global)"]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h = a["horizon_weeks"]

    raw = pd.read_csv(fetch(cfg["data"]["source"], root / "data"), usecols=Fc.USE, parse_dates=["date"])
    w = Fc.weekly_panel(raw, cfg["data"]["min_daily_reports"], cfg["data"]["exclude"])
    F = Fc.features(w, h)
    R.scalar("n_countries", F.location.nunique(), "{:d}")
    R.scalar("countries", ", ".join(sorted(F.location.unique())), "{}")
    R.scalar("n_rows", len(F), "{:,}")

    origins = pd.date_range(a["first_origin"], a["last_origin"], freq=f"{a['origin_every_weeks']}W-MON")
    preds = []
    with env.timer(timing, "rolling_seconds"):
        for o in origins:
            train = F[(F.week <= o - pd.Timedelta(weeks=h)) & F.target.notna()]
            test = F[(F.week >= o) & (F.week < o + pd.Timedelta(weeks=a["origin_every_weeks"])) & F.target.notna()]
            if len(test) == 0:
                continue
            Xtr, Xte = train[Fc.FEATS].fillna(0), test[Fc.FEATS].fillna(0)
            ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))).fit(Xtr, train.target)
            gbm = lgb.LGBMRegressor(random_state=seed, verbose=-1, **a["lightgbm"]).fit(Xtr, train.target)
            qs = {q: lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=seed, verbose=-1, **a["lightgbm"]).fit(Xtr, train.target)
                  for q in a["quantiles"]}
            p = test[["location", "week", "target", "current", "pop"]].copy()
            p["origin"] = o
            p[MODELS[0]] = Fc.naive(test)
            p[MODELS[1]] = Fc.trend(test, h)
            p[MODELS[2]] = ridge.predict(Xte)
            p[MODELS[3]] = gbm.predict(Xte)
            p["q_lo"] = np.minimum(qs[a["quantiles"][0]].predict(Xte), p[MODELS[3]])
            p["q_hi"] = np.maximum(qs[a["quantiles"][1]].predict(Xte), p[MODELS[3]])
            preds.append(p)
    P = pd.concat(preds, ignore_index=True)
    R.scalar("n_forecasts", len(P), "{:,}")
    R.scalar("n_origins", P.origin.nunique(), "{:d}")
    R.scalar("first_week", str(P.week.min().date()), "{}")
    R.scalar("last_week", str(P.week.max().date()), "{}")

    # ---- accuracy: MAE on the log scale (~ relative error) and WAPE on occupancy per million
    weeks = P.week.to_numpy()
    rows = []
    for m in MODELS:
        e = np.abs(P[m] - P.target).to_numpy()
        res = S.bootstrap(np.mean, e, n_boot=500, seed=seed, groups=weeks)
        y, f = np.expm1(P.target), np.expm1(P[m])
        rows.append({"Model": m, "MAE (log scale)": res["estimate"], "Lower 95%": res["ci_low"], "Upper 95%": res["ci_high"],
                     "WAPE": S.wape(y, f), "Median relative error": float(np.median(np.abs(f / y.clip(lower=1e-9) - 1)))})
        key = ["naive", "trend", "ridge", "gbm"][MODELS.index(m)]
        R.estimate(f"mae_{key}", res, "{:.3f}")
        R.scalar(f"wape_{key}", 100 * S.wape(y, f), "{:.1f}")
    acc = pd.DataFrame(rows)
    R.table("accuracy", acc, f"Two-week-ahead forecast accuracy across {P.location.nunique()} countries ({len(P):,} forecasts)",
            {"MAE (log scale)": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}", "WAPE": lambda v: f"{100 * v:.1f}%",
             "Median relative error": lambda v: f"{100 * v:.1f}%"},
            note="MAE on log(1 + occupancy per million); intervals from a bootstrap over forecast weeks (all countries in a week resampled together).")

    # paired comparison vs naive and Diebold-Mariano on weekly mean absolute errors
    wk = P.groupby("week")
    for m, key in [(MODELS[3], "gbm"), (MODELS[2], "ridge"), (MODELS[1], "trend")]:
        d = (np.abs(P[m] - P.target) - np.abs(P[MODELS[0]] - P.target)).to_numpy()
        res = S.bootstrap(np.mean, d, n_boot=500, seed=seed, groups=weeks)
        R.estimate(f"diff_{key}", res, "{:+.3f}")
        e1 = wk.apply(lambda g: np.mean(np.abs(g[m] - g.target)), include_groups=False).to_numpy()
        e0 = wk.apply(lambda g: np.mean(np.abs(g[MODELS[0]] - g.target)), include_groups=False).to_numpy()
        dm = S.diebold_mariano(e1, e0, h=h, power=1)
        R.scalar(f"dm_{key}", dm["statistic"], "{:.2f}")
        R.scalar(f"dm_p_{key}", dm["p_value"], "{:.3f}")

    # ---- by epidemic phase
    change = P.target - P.current
    phase = np.where(change > 0.2, "Rising (> +22% in 2 weeks)", np.where(change < -0.2, "Falling (> -18% in 2 weeks)", "Stable"))
    prow = []
    for ph in ["Rising (> +22% in 2 weeks)", "Stable", "Falling (> -18% in 2 weeks)"]:
        msk = phase == ph
        row = {"Phase": ph, "Forecasts": int(msk.sum())}
        for m in MODELS:
            row[m] = float(np.mean(np.abs(P.loc[msk, m] - P.loc[msk, "target"])))
        prow.append(row)
    R.table("by_phase", pd.DataFrame(prow), "MAE (log scale) by epidemic phase at the forecast target",
            {m: "{:.3f}" for m in MODELS})
    pr = pd.DataFrame(prow).set_index("Phase")
    R.scalar("rising_naive", pr.loc["Rising (> +22% in 2 weeks)", MODELS[0]], "{:.3f}")
    R.scalar("rising_gbm", pr.loc["Rising (> +22% in 2 weeks)", MODELS[3]], "{:.3f}")
    R.scalar("stable_naive", pr.loc["Stable", MODELS[0]], "{:.3f}")
    R.scalar("stable_gbm", pr.loc["Stable", MODELS[3]], "{:.3f}")
    R.scalar("pct_rising", 100 * np.mean(phase == "Rising (> +22% in 2 weeks)"), "{:.0f}")

    # ---- intervals
    cov = S.coverage(P.target, P.q_lo, P.q_hi)
    R.scalar("coverage_80", 100 * cov, "{:.1f}")
    R.scalar("coverage_below", 100 * np.mean(P.target < P.q_lo), "{:.1f}")
    R.scalar("coverage_above", 100 * np.mean(P.target > P.q_hi), "{:.1f}")
    rcov = [100 * S.coverage(P.target[phase == ph], P.q_lo[phase == ph], P.q_hi[phase == ph]) for ph in
            ["Rising (> +22% in 2 weeks)", "Stable", "Falling (> -18% in 2 weeks)"]]
    R.scalar("coverage_rising", rcov[0], "{:.0f}")
    R.scalar("coverage_stable", rcov[1], "{:.0f}")
    R.scalar("coverage_falling", rcov[2], "{:.0f}")

    # ---- per-country skill: LightGBM vs naive
    cs = P.groupby("location").apply(lambda g: 1 - np.mean(np.abs(g[MODELS[3]] - g.target)) / np.mean(np.abs(g[MODELS[0]] - g.target)),
                                     include_groups=False)
    R.scalar("countries_gbm_better", int((cs > 0).sum()), "{:d}")
    R.scalar("skill_median", 100 * cs.median(), "{:.0f}")

    # ---- figures
    fig, ax = plots.figure(5.8, 2.8)
    plots.bar_ci(ax, list(acc.Model), acc["MAE (log scale)"], acc["Lower 95%"], acc["Upper 95%"], fmt="{:.3f}")
    ax.set_xlabel("Mean absolute error of log(1 + occupancy per million), two weeks ahead")
    R.figure("accuracy", plots.save(fig, root / "reports/figures/accuracy"))

    shown = [c for c in ["Italy", "United States", "Canada", "Malaysia"] if c in set(P.location)]
    fig, axes = plots.figure(6.8, 4.6, ncols=2, nrows=2)
    for ax, c in zip(axes.ravel(), shown):
        g = P[P.location == c].sort_values("week")
        tw = g.week + pd.Timedelta(weeks=h)
        ax.fill_between(tw, np.expm1(g.q_lo), np.expm1(g.q_hi), color=plots.SEQ[0], linewidth=0, label="80% interval")
        ax.plot(tw, np.expm1(g.target), color=plots.NEUTRAL, linewidth=1.4, label="Observed")
        ax.plot(tw, np.expm1(g[MODELS[3]]), color=plots.SERIES[0], linewidth=1.4, label="LightGBM")
        ax.plot(tw, np.expm1(g[MODELS[0]]), color=plots.SERIES[1], linewidth=1.0, linestyle="--", label="Naive")
        ax.set_title(c, loc="left")
        ax.tick_params(axis="x", labelsize=7)
    axes[0, 0].set_ylabel("Patients per million")
    axes[1, 0].set_ylabel("Patients per million")
    axes[0, 0].legend(fontsize=6.5, loc="upper right")
    fig.autofmt_xdate()
    R.figure("examples", plots.save(fig, root / "reports/figures/examples"))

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
