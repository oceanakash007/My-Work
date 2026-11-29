"""Predicting the average daily rate of a Lisbon resort hotel at booking time: time-based validation and leakage audit.

    python -m p039.pipeline --config config.yaml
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
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from dsr import env, plots, report, stats as S
from dsr.fetch import read_rd
from . import features as F


def fit_gbm(A, y, cats, a, seed):
    return lgb.LGBMRegressor(objective="l1", random_state=seed, verbose=-1, **a["lightgbm"]).fit(A, y, categorical_feature=cats)


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = F.prepare(read_rd(cfg["data"]["source"], root / "data"))
    R.scalar("n", len(d), "{:,}")
    R.scalar("first", str(d.arrival_date.min().date()), "{}")
    R.scalar("last", str(d.arrival_date.max().date()), "{}")
    R.scalar("adr_med", d.avg_price_per_room.median(), "{:.0f}")
    R.scalar("adr_p90", d.avg_price_per_room.quantile(0.9), "{:.0f}")
    R.scalar("pct_upgraded", 100 * d.upgraded.mean(), "{:.0f}")
    test = d.arrival_date >= a["test_from"]
    tr, te = d[~test].reset_index(drop=True), d[test].reset_index(drop=True)
    R.scalar("n_train", len(tr), "{:,}")
    R.scalar("n_test", len(te), "{:,}")
    y_tr, y_te = tr.avg_price_per_room.to_numpy(), te.avg_price_per_room.to_numpy()
    days = te.arrival_date.to_numpy()

    preds = {}
    # baseline: last year's rate on the same date, rescaled by the training ratio
    ratio = np.median(y_tr / tr.historical_adr)
    preds["Last year's rate for the date (rescaled)"] = te.historical_adr.to_numpy() * ratio
    R.scalar("hist_ratio", ratio, "{:.3f}")
    # ridge with one-hot and seasonal splines
    A, B, cats, nums = F.design(tr, te, a["post_booking"], a["min_count"])
    ct = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                            ("doy", SplineTransformer(n_knots=12, degree=3, extrapolation="periodic"), ["doy"]),
                            ("num", StandardScaler(), [n for n in nums if n != "doy"])])
    ridge = make_pipeline(ct, RidgeCV(alphas=np.logspace(-2, 3, 15))).fit(A.astype({c: str for c in cats}), np.log(y_tr))
    preds["Ridge (log rate; one-hot + seasonal splines)"] = np.exp(ridge.predict(B.astype({c: str for c in cats})))
    with env.timer(timing, "gbm_seconds"):
        g = fit_gbm(A, y_tr, cats, a, seed)
        preds["LightGBM (booking-time features)"] = g.predict(B)
        A2, B2, cats2, _ = F.design(tr, te, [], a["min_count"])
        g2 = fit_gbm(A2, y_tr, cats2, a, seed)
        preds["LightGBM + post-booking fields (leaky)"] = g2.predict(B2)

    rows = []
    keys = ["hist", "ridge", "gbm", "leak"]
    for (name, p), k in zip(preds.items(), keys):
        e = np.abs(p - y_te)
        res = S.bootstrap(np.mean, e, n_boot=a["n_boot"], seed=seed, groups=days)
        rows.append({"Model": name, "MAE (EUR)": res["estimate"], "Lower 95%": res["ci_low"], "Upper 95%": res["ci_high"],
                     "RMSE (EUR)": float(np.sqrt(np.mean((p - y_te) ** 2))), "MAPE (%)": float(100 * np.mean(e / y_te))})
        R.estimate(f"mae_{k}", res, "{:.2f}")
        R.scalar(f"mape_{k}", 100 * np.mean(e / y_te), "{:.1f}")
    T = pd.DataFrame(rows)
    R.table("accuracy", T, f"Prediction of the average daily rate for arrivals from {a['test_from']} ({len(te):,} bookings), models trained on earlier arrivals",
            {"MAE (EUR)": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}", "RMSE (EUR)": "{:.2f}", "MAPE (%)": "{:.1f}"},
            note="Intervals: bootstrap over arrival dates. Post-booking fields: assigned room type and number of booking changes, unknown when a quote is made.")
    d_ = np.abs(preds["LightGBM (booking-time features)"] - y_te) - np.abs(preds["Ridge (log rate; one-hot + seasonal splines)"] - y_te)
    R.estimate("diff_gbm_ridge", S.bootstrap(np.mean, d_, n_boot=a["n_boot"], seed=seed, groups=days), "{:+.2f}")

    # optimism of a random split
    u = rng.random(len(d)) < 0.25
    trr, ter = d[~u].reset_index(drop=True), d[u].reset_index(drop=True)
    Ar, Br, catr, _ = F.design(trr, ter, a["post_booking"], a["min_count"])
    gr = fit_gbm(Ar, trr.avg_price_per_room, catr, a, seed)
    R.scalar("mae_random", float(np.mean(np.abs(gr.predict(Br) - ter.avg_price_per_room))), "{:.2f}")
    R.scalar("mape_random", float(100 * np.mean(np.abs(gr.predict(Br) - ter.avg_price_per_room) / ter.avg_price_per_room)), "{:.1f}")

    # permutation importance (booking-time LightGBM, test set)
    base = np.mean(np.abs(preds["LightGBM (booking-time features)"] - y_te))
    imp = []
    for c in B.columns:
        Bp = B.copy()
        Bp[c] = Bp[c].sample(frac=1, random_state=seed).to_numpy()
        if isinstance(B[c].dtype, pd.CategoricalDtype):
            Bp[c] = pd.Categorical(Bp[c], categories=B[c].cat.categories)
        imp.append({"Feature": c, "Increase in MAE (EUR)": float(np.mean(np.abs(g.predict(Bp) - y_te)) - base)})
    IMP = pd.DataFrame(imp).sort_values("Increase in MAE (EUR)", ascending=False)
    R.table("importance", IMP.head(10), "Permutation importance on the test set (booking-time LightGBM), top ten features", {"Increase in MAE (EUR)": "{:.2f}"})
    R.scalar("top_feat", IMP.Feature.iloc[0], "{}")
    R.scalar("top_feat_imp", IMP.iloc[0, 1], "{:.1f}")
    R.scalar("second_feat", IMP.Feature.iloc[1], "{}")

    # ---- figure: daily mean actual vs predicted on the test period
    fig, ax = plots.figure(6.4, 2.8)
    dd = te.assign(gbm=preds["LightGBM (booking-time features)"], hist=preds["Last year's rate for the date (rescaled)"]).groupby("arrival_date")[["avg_price_per_room", "gbm", "hist"]].mean()
    ax.plot(dd.index, dd.avg_price_per_room, color=plots.NEUTRAL, linewidth=1.4, label="Observed (daily mean)")
    ax.plot(dd.index, dd.gbm, color=plots.SERIES[0], linewidth=1.1, label="LightGBM")
    ax.plot(dd.index, dd["hist"], color=plots.SERIES[1], linewidth=1.0, linestyle="--", label="Last year's rate (rescaled)")
    ax.set_ylabel("Average daily rate (EUR)")
    ax.legend(fontsize=7, frameon=False)
    fig.autofmt_xdate()
    R.figure("test_period", plots.save(fig, root / "reports/figures/test_period"))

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
