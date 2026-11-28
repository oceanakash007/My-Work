"""Hedonic pricing of diamonds and calibrated prediction intervals (ggplot2 diamonds data).

    python -m p038.pipeline --config config.yaml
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
import statsmodels.api as sm
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import conformal as C

CUT = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]


def hedonic_design(d):
    X = pd.DataFrame({"const": 1.0, "lcarat": np.log(d.carat)}, index=d.index)
    for name, levels in [("cut", CUT), ("color", COLOR), ("clarity", CLARITY)]:
        for lv in levels[1:]:
            X[f"{name}={lv}"] = (d[name] == lv).astype(float)
    return X


def gbm_frame(d):
    X = d[["carat", "depth", "table", "x", "y", "z"]].copy()
    X["cut"] = d.cut.map({v: i for i, v in enumerate(CUT)})
    X["color"] = d.color.map({v: i for i, v in enumerate(COLOR)})
    X["clarity"] = d.clarity.map({v: i for i, v in enumerate(CLARITY)})
    return X


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    R.scalar("n_raw", len(raw), "{:,}")
    bad = (raw[["x", "y", "z"]] == 0).any(axis=1) | (raw.y > 20) | (raw.z > 20)
    R.scalar("n_bad_dims", int(bad.sum()), "{:d}")
    dup = raw.drop(columns=[c for c in ["rownames"] if c in raw]).duplicated()
    R.scalar("n_dup", int(dup.sum()), "{:d}")
    d = raw[~bad & ~dup].reset_index(drop=True)
    d["lprice"] = np.log(d.price)
    R.scalar("n", len(d), "{:,}")
    R.scalar("price_med", d.price.median(), "{:,.0f}")
    R.scalar("price_max", d.price.max(), "{:,.0f}")

    u = rng.random(len(d))
    s0, s1 = a["split"][0], a["split"][0] + a["split"][1]
    tr, ca, te = d[u < s0].reset_index(drop=True), d[(u >= s0) & (u < s1)].reset_index(drop=True), d[u >= s1].reset_index(drop=True)
    R.scalar("n_train", len(tr), "{:,}")
    R.scalar("n_cal", len(ca), "{:,}")
    R.scalar("n_test", len(te), "{:,}")

    # ---- hedonic model
    hm = sm.OLS(tr.lprice, hedonic_design(tr)).fit(cov_type="HC1")
    R.scalar("hed_r2", hm.rsquared, "{:.3f}")
    R.estimate("elast_carat", {"estimate": hm.params["lcarat"], "ci_low": hm.conf_int().loc["lcarat", 0], "ci_high": hm.conf_int().loc["lcarat", 1]}, "{:.3f}")
    rows = []
    for name, levels in [("Cut", CUT), ("Color", COLOR), ("Clarity", CLARITY)]:
        for lv in levels[1:]:
            k = f"{name.lower()}={lv}"
            rows.append({"Attribute": name, "Level (vs worst)": lv, "Price premium (%)": 100 * (np.exp(hm.params[k]) - 1),
                         "95% CI": f"{100 * (np.exp(hm.conf_int().loc[k, 0]) - 1):.1f} to {100 * (np.exp(hm.conf_int().loc[k, 1]) - 1):.1f}"})
    H = pd.DataFrame(rows)
    R.table("hedonic", H, "Hedonic log-price model: price premium of each grade relative to the lowest grade, holding carat fixed",
            {"Price premium (%)": "{:.1f}"}, note=f"OLS of log price on log carat (elasticity {hm.params['lcarat']:.2f}) and grade indicators; HC1 CIs; R2 = {hm.rsquared:.3f}.")
    R.scalar("prem_if", 100 * (np.exp(hm.params["clarity=IF"]) - 1), "{:.0f}")
    R.scalar("prem_d", 100 * (np.exp(hm.params["color=D"]) - 1), "{:.0f}")
    R.scalar("prem_ideal", 100 * (np.exp(hm.params["cut=Ideal"]) - 1), "{:.0f}")
    # variance decomposition (Shapley-like via sequential R2 is order dependent; report partial R2 drops)
    for grp in ["cut", "color", "clarity"]:
        Xd = hedonic_design(tr).drop(columns=[c for c in hedonic_design(tr).columns if c.startswith(grp + "=")])
        R.scalar(f"r2drop_{grp}", hm.rsquared - sm.OLS(tr.lprice, Xd).fit().rsquared, "{:.3f}")
    Xd = hedonic_design(tr)[["const", "lcarat"]]
    R.scalar("r2_carat_only", sm.OLS(tr.lprice, Xd).fit().rsquared, "{:.3f}")

    # ---- LightGBM point and quantile models on log price
    Gtr, Gca, Gte = gbm_frame(tr), gbm_frame(ca), gbm_frame(te)
    with env.timer(timing, "gbm_seconds"):
        gm = lgb.LGBMRegressor(random_state=seed, verbose=-1, **a["lightgbm"]).fit(Gtr, tr.lprice)
        ql = lgb.LGBMRegressor(objective="quantile", alpha=a["alpha"] / 2, random_state=seed, verbose=-1, **a["lightgbm"]).fit(Gtr, tr.lprice)
        qh = lgb.LGBMRegressor(objective="quantile", alpha=1 - a["alpha"] / 2, random_state=seed, verbose=-1, **a["lightgbm"]).fit(Gtr, tr.lprice)
        # scale model for normalised conformal: predict |residual| from out-of-fold residuals on train
        res_tr = np.abs(tr.lprice - gm.predict(Gtr))
        sm_ = lgb.LGBMRegressor(random_state=seed, verbose=-1, n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=2).fit(Gtr, res_tr)
    f_hed = lambda df: hm.predict(hedonic_design(df))
    pt = {"Hedonic OLS": (f_hed(ca), f_hed(te)), "LightGBM": (gm.predict(Gca), gm.predict(Gte))}
    for name, (fc, ft) in pt.items():
        key = "hed" if name.startswith("Hed") else "gbm"
        R.scalar(f"rmse_{key}", float(np.sqrt(np.mean((te.lprice - ft) ** 2))), "{:.3f}")
        R.scalar(f"mape_{key}", float(100 * np.mean(np.abs(np.exp(ft) / te.price - 1))), "{:.1f}")

    # ---- intervals on the price scale (computed on log scale, exponentiated)
    y_c, y_t = ca.lprice.to_numpy(), te.lprice.to_numpy()
    ints = {}
    ints["Hedonic OLS, normal theory"] = (pt["Hedonic OLS"][1] - 1.645 * np.sqrt(hm.scale), pt["Hedonic OLS"][1] + 1.645 * np.sqrt(hm.scale))
    ints["Hedonic OLS, split conformal"] = C.split_conformal(y_c, pt["Hedonic OLS"][0], pt["Hedonic OLS"][1], a["alpha"])
    ints["LightGBM, split conformal"] = C.split_conformal(y_c, pt["LightGBM"][0], pt["LightGBM"][1], a["alpha"])
    s_c, s_t = np.clip(sm_.predict(Gca), 0.01, None), np.clip(sm_.predict(Gte), 0.01, None)
    ints["LightGBM, normalised conformal"] = C.normalised_conformal(y_c, pt["LightGBM"][0], s_c, pt["LightGBM"][1], s_t, a["alpha"])
    ints["LightGBM quantiles (uncalibrated)"] = (ql.predict(Gte), qh.predict(Gte))
    ints["LightGBM quantiles + CQR"] = C.cqr(y_c, ql.predict(Gca), qh.predict(Gca), ql.predict(Gte), qh.predict(Gte), a["alpha"])

    carat_bin = pd.cut(te.carat, [0, 0.5, 1, 1.5, 2, 10], labels=["<0.5", "0.5-1", "1-1.5", "1.5-2", "2+"])
    rows = []
    for name, (lo, hi) in ints.items():
        cov = C.coverage(y_t, lo, hi)
        width = np.median(np.exp(hi) - np.exp(lo))
        rel = np.median(np.exp(hi - lo) - 1)
        by = {f"Coverage, {b} ct": C.coverage(y_t[carat_bin == b], lo[carat_bin == b], hi[carat_bin == b]) for b in carat_bin.cat.categories}
        rows.append({"Method": name, "Coverage": cov, "Median width ($)": width, "Median relative width": rel, **by,
                     "Worst carat-band coverage": min(by.values())})
    I = pd.DataFrame(rows)
    R.table("intervals", I[["Method", "Coverage", "Median width ($)", "Median relative width", "Worst carat-band coverage"]],
            f"90% prediction intervals for price on the test set ({len(te):,} diamonds)",
            {"Coverage": lambda v: f"{100 * v:.1f}%", "Median width ($)": "{:,.0f}", "Median relative width": lambda v: f"{100 * v:.0f}%",
             "Worst carat-band coverage": lambda v: f"{100 * v:.1f}%"},
            note="Intervals constructed for log price and exponentiated. Calibration set used only for conformal methods. Carat bands: <0.5, 0.5-1, 1-1.5, 1.5-2, 2+.")
    R.table("bands", I[["Method"] + [c for c in I.columns if c.startswith("Coverage, ")]], "Coverage of 90% intervals by carat band",
            {c: (lambda v: f"{100 * v:.0f}%") for c in I.columns if c.startswith("Coverage, ")})
    keys = ["normal", "hedsc", "gbmsc", "gbmnc", "qraw", "cqr"]
    for k, r in zip(keys, I.itertuples()):
        R.scalar(f"cov_{k}", 100 * r.Coverage, "{:.1f}")
        R.scalar(f"w_{k}", r[3], "{:,.0f}")
        R.scalar(f"rw_{k}", 100 * r[4], "{:.0f}")
        R.scalar(f"worst_{k}", 100 * r[-1], "{:.1f}")

    # ---- figure
    fig, ax = plots.figure(6.0, 3.0)
    o = np.argsort(te.carat.to_numpy())
    sel = o[:: max(1, len(o) // 600)]
    lo, hi = ints["LightGBM quantiles + CQR"]
    ax.vlines(te.carat.to_numpy()[sel], np.exp(lo[sel]), np.exp(hi[sel]), color=plots.SEQ[0], linewidth=1.2, label="90% CQR interval")
    ax.scatter(te.carat.to_numpy()[sel], te.price.to_numpy()[sel], s=4, color=plots.SERIES[0], zorder=3, label="Observed price")
    ax.set_yscale("log")
    plots.log_axis(ax, "y")
    ax.set_xlabel("Carat")
    ax.set_ylabel("Price (US$, log scale)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    R.figure("intervals", plots.save(fig, root / "reports/figures/intervals"))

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
