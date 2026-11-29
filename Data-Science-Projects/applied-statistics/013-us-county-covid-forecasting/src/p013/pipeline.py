"""Two-week-ahead forecasts of weekly COVID-19 cases for every US county, with hierarchical evaluation.

    python -m p013.pipeline --config config.yaml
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

from dsr import env, plots, report, stats as S
from dsr.fetch import fetch
from . import forecast as Fc

MODELS = ["Naive (last week)", "Four-week mean", "State-growth trend", "LightGBM (global)"]
KEYS = ["naive", "meanfour", "stgrowth", "gbm"]


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h = a["horizon_weeks"]

    with env.timer(timing, "data_seconds"):
        raw = pd.read_csv(fetch(cfg["data"]["source"], root / "data"), parse_dates=["date"],
                          usecols=["date", "county", "state", "cases"])
        R.scalar("n_raw", len(raw), "{:,}")
        w = Fc.weekly_counties(raw, cfg["data"]["min_weeks"])
        F = Fc.features(w, h)
    R.scalar("n_counties", w.key.nunique(), "{:,}")
    R.scalar("n_states", w.state.nunique(), "{:d}")
    R.scalar("n_county_weeks", len(F), "{:,}")
    R.scalar("total_cases_m", w.new.sum() / 1e6, "{:.1f}")

    origins = pd.date_range(a["first_origin"], a["last_origin"], freq=f"{a['origin_every_weeks']}W-MON")
    preds, importances = [], []
    qpar = {**a["lightgbm"], "n_estimators": a["quantile_estimators"]}
    with env.timer(timing, "rolling_seconds"):
        for o in origins:
            train = F[(F.week <= o - pd.Timedelta(weeks=h)) & F.target.notna()]
            test = F[(F.week >= o) & (F.week < o + pd.Timedelta(weeks=a["origin_every_weeks"])) & F.target.notna()]
            if len(test) == 0:
                continue
            Xtr, Xte = train[Fc.FEATS], test[Fc.FEATS]
            gbm = lgb.LGBMRegressor(random_state=seed, verbose=-1, **a["lightgbm"]).fit(Xtr, train.target)
            importances.append(pd.Series(gbm.booster_.feature_importance("gain"), index=Fc.FEATS))
            lo = lgb.LGBMRegressor(objective="quantile", alpha=a["quantiles"][0], random_state=seed, verbose=-1, **qpar).fit(Xtr, train.target)
            hi = lgb.LGBMRegressor(objective="quantile", alpha=a["quantiles"][1], random_state=seed, verbose=-1, **qpar).fit(Xtr, train.target)
            p = test[["key", "state", "week", "target", "current", "mean_8", "zero_weeks_8"]].copy()
            p["origin"] = o
            p[MODELS[0]] = Fc.naive(test)
            p[MODELS[1]] = Fc.mean4(test)
            p[MODELS[2]] = Fc.state_growth_scaled(test, h)
            p[MODELS[3]] = np.maximum(gbm.predict(Xte), 0)
            p["q_lo"] = np.minimum(lo.predict(Xte), p[MODELS[3]])
            p["q_hi"] = np.maximum(hi.predict(Xte), p[MODELS[3]])
            preds.append(p)
            print(o.date(), len(train), len(test), f"{time.time() - t0:.0f}s", flush=True)
    P = pd.concat(preds, ignore_index=True)
    R.scalar("n_forecasts", len(P), "{:,}")
    R.scalar("n_origins", P.origin.nunique(), "{:d}")
    R.scalar("first_week", str(P.week.min().date()), "{}")
    R.scalar("last_week", str(P.week.max().date()), "{}")
    weeks = P.week.to_numpy()

    # ---- county-level accuracy
    rows = []
    for m, k in zip(MODELS, KEYS):
        e = np.abs(P[m] - P.target).to_numpy()
        res = S.bootstrap(np.mean, e, n_boot=300, seed=seed, groups=weeks)
        y, f = np.expm1(P.target), np.expm1(P[m])
        rows.append({"Model": m, "MAE (log scale)": res["estimate"], "Lower 95%": res["ci_low"], "Upper 95%": res["ci_high"],
                     "WAPE": S.wape(y, f)})
        R.estimate(f"mae_{k}", res, "{:.3f}")
        R.scalar(f"wape_{k}", 100 * S.wape(y, f), "{:.1f}")
    acc = pd.DataFrame(rows)
    R.table("accuracy", acc, f"County-level two-week-ahead accuracy ({P.key.nunique():,} counties, {len(P):,} forecasts)",
            {"MAE (log scale)": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}", "WAPE": lambda v: f"{100 * v:.1f}%"},
            note="MAE on log(1 + weekly cases). WAPE on weekly case counts (dominated by large counties). Intervals: bootstrap over forecast weeks.")
    for m, k in zip(MODELS[1:], KEYS[1:]):
        d = (np.abs(P[m] - P.target) - np.abs(P[MODELS[0]] - P.target)).to_numpy()
        R.estimate(f"diff_{k}", S.bootstrap(np.mean, d, n_boot=300, seed=seed, groups=weeks), "{:+.3f}")
    d = (np.abs(P[MODELS[3]] - P.target) - np.abs(P[MODELS[2]] - P.target)).to_numpy()
    R.estimate("diff_gbm_vs_trend", S.bootstrap(np.mean, d, n_boot=300, seed=seed, groups=weeks), "{:+.3f}")
    wk = P.assign(e1=np.abs(P[MODELS[3]] - P.target), e0=np.abs(P[MODELS[0]] - P.target)).groupby("week")[["e1", "e0"]].mean()
    dm = S.diebold_mariano(wk.e1.to_numpy(), wk.e0.to_numpy(), h=h, power=1)
    R.scalar("dm_gbm", dm["statistic"], "{:.2f}")
    R.scalar("dm_p_gbm", dm["p_value"], "{:.3f}")

    # ---- where does it fail? by county size, reporting regularity, period
    size = pd.qcut(P.mean_8.rank(method="first"), 5, labels=["Smallest", "2", "3", "4", "Largest"])
    srow = []
    for q in size.cat.categories:
        msk = (size == q).to_numpy()
        srow.append({"County size quintile": q, "Median weekly cases": float(np.median(np.expm1(P.current[msk]))),
                     **{m: mae(P.loc[msk, m], P.loc[msk, "target"]) for m in MODELS}})
    SZ = pd.DataFrame(srow)
    R.table("by_size", SZ, "MAE (log scale) by county size (quintiles of recent eight-week mean)",
            {"Median weekly cases": "{:.0f}", **{m: "{:.3f}" for m in MODELS}})
    R.scalar("mae_gbm_small", SZ.iloc[0][MODELS[3]], "{:.3f}")
    R.scalar("mae_gbm_large", SZ.iloc[-1][MODELS[3]], "{:.3f}")
    R.scalar("mae_naive_small", SZ.iloc[0][MODELS[0]], "{:.3f}")
    R.scalar("mae_naive_large", SZ.iloc[-1][MODELS[0]], "{:.3f}")

    irregular = (P.zero_weeks_8 >= 2).to_numpy()
    R.scalar("pct_irregular", 100 * irregular.mean(), "{:.1f}")
    R.scalar("mae_gbm_irregular", mae(P.loc[irregular, MODELS[3]], P.target[irregular]), "{:.3f}")
    R.scalar("mae_gbm_regular", mae(P.loc[~irregular, MODELS[3]], P.target[~irregular]), "{:.3f}")
    R.scalar("mae_mean_irregular", mae(P.loc[irregular, MODELS[1]], P.target[irregular]), "{:.3f}")

    prow = []
    for name, (lo_, hi_) in a["periods"].items():
        msk = ((P.week >= lo_) & (P.week <= hi_)).to_numpy()
        if msk.sum() == 0:
            continue
        cov = S.coverage(P.target[msk], P.q_lo[msk], P.q_hi[msk])
        prow.append({"Period": name, "Forecasts": int(msk.sum()), **{m: mae(P.loc[msk, m], P.loc[msk, "target"]) for m in MODELS},
                     "80% coverage": cov})
    PR = pd.DataFrame(prow)
    R.table("by_period", PR, "MAE (log scale) and LightGBM interval coverage by pandemic period",
            {"Forecasts": "{:,}", **{m: "{:.3f}" for m in MODELS}, "80% coverage": lambda v: f"{100 * v:.0f}%"})
    om = PR[PR.Period.str.startswith("Omicron")].iloc[0]
    R.scalar("omicron_gbm", om[MODELS[3]], "{:.3f}")
    R.scalar("omicron_cov", 100 * om["80% coverage"], "{:.0f}")
    best = PR.set_index("Period")[MODELS[3]]
    R.scalar("best_period", best.idxmin(), "{}")
    R.scalar("best_period_gbm", best.min(), "{:.3f}")

    # ---- intervals overall
    R.scalar("coverage_80", 100 * S.coverage(P.target, P.q_lo, P.q_hi), "{:.1f}")
    R.scalar("coverage_below", 100 * np.mean(P.target < P.q_lo), "{:.1f}")
    R.scalar("coverage_above", 100 * np.mean(P.target > P.q_hi), "{:.1f}")

    # ---- hierarchical: bottom-up state totals
    agg = P.assign(**{m: np.expm1(P[m]) for m in MODELS}, y=np.expm1(P.target)).groupby(["state", "week"])[[*MODELS, "y"]].sum()
    hrow = []
    for m, k in zip(MODELS, KEYS):
        e = np.abs(np.log1p(agg[m]) - np.log1p(agg.y))
        hrow.append({"Model": m, "State-level MAE (log scale)": float(e.mean()), "State-level WAPE": S.wape(agg.y, agg[m])})
        R.scalar(f"state_mae_{k}", float(e.mean()), "{:.3f}")
    R.table("state_level", pd.DataFrame(hrow), "Accuracy of state totals obtained by summing county forecasts (bottom-up)",
            {"State-level MAE (log scale)": "{:.3f}", "State-level WAPE": lambda v: f"{100 * v:.1f}%"})
    st_skill = agg.reset_index().groupby("state").apply(
        lambda g: 1 - np.mean(np.abs(np.log1p(g[MODELS[3]]) - np.log1p(g.y))) / np.mean(np.abs(np.log1p(g[MODELS[0]]) - np.log1p(g.y))),
        include_groups=False)
    R.scalar("states_gbm_better", int((st_skill > 0).sum()), "{:d}")
    R.scalar("n_states_eval", len(st_skill), "{:d}")
    R.scalar("worst_state", st_skill.idxmin(), "{}")
    R.scalar("worst_state_skill", 100 * st_skill.min(), "{:.0f}")

    imp = pd.concat(importances, axis=1).mean(axis=1)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    R.scalar("top_feature", imp.index[0], "{}")
    R.scalar("top_feature_share", 100 * imp.iloc[0], "{:.0f}")
    labels = {"ly_0": "County, current week", "ly_1": "County, lag 1", "ly_2": "County, lag 2", "ly_3": "County, lag 3",
              "growth_1": "County growth (1 wk)", "growth_2": "County growth (2 wk)", "mean_8": "County 8-week mean",
              "zero_weeks_8": "Zero-report weeks (8)", "ly_state": "State, current week", "state_growth": "State growth",
              "ly_nat": "National, current week", "nat_growth": "National growth", "woy_sin": "Season (sine)", "woy_cos": "Season (cosine)"}

    # ---- figures
    fig, ax = plots.figure(5.8, 2.8)
    plots.bar_ci(ax, list(acc.Model), acc["MAE (log scale)"], acc["Lower 95%"], acc["Upper 95%"], fmt="{:.3f}")
    ax.set_xlabel("Mean absolute error of log(1 + weekly cases), county level, two weeks ahead")
    R.figure("accuracy", plots.save(fig, root / "reports/figures/accuracy"))

    fig, ax = plots.figure(5.8, 3.0)
    top = imp.head(8)[::-1]
    ax.barh([labels[i] for i in top.index], 100 * top.values, color=plots.SERIES[0], height=0.6)
    for yv, v in enumerate(100 * top.values):
        ax.text(v + 0.5, yv, f"{v:.0f}%", va="center", fontsize=7, color=plots.INK)
    ax.set_xlabel("Share of total gain (%), averaged over origins")
    R.figure("importance", plots.save(fig, root / "reports/figures/importance"))

    fig, ax = plots.figure(5.8, 3.0)
    xs = np.arange(len(SZ))
    for j, (m, ls) in enumerate(zip([MODELS[0], MODELS[1], MODELS[3]], ["--", ":", "-"])):
        ax.plot(xs, SZ[m], marker="o", linestyle=ls, color=plots.SERIES[[1, 2, 0][j]], label=m, markersize=5)
    ax.set_xticks(xs, [f"{q}\n(median {c:.0f})" for q, c in zip(SZ["County size quintile"], SZ["Median weekly cases"])], fontsize=7)
    ax.set_ylabel("MAE (log scale)")
    ax.legend(fontsize=7)
    R.figure("by_size", plots.save(fig, root / "reports/figures/by_size"))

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
