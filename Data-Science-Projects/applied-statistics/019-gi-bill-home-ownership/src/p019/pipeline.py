"""Mortgage subsidies (Korean War GI Bill) and home ownership: fuzzy regression discontinuity in quarter of birth.

    python -m p019.pipeline --config config.yaml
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
from . import rdd


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h = a["bandwidth"]

    d = read_rd(cfg["data"]["source"], root / "data")
    x = d["qob_minus_kw"].to_numpy(float)
    vet = d["vet_wwko"].to_numpy(float)
    own = d["home_ownership"].to_numpy(float)
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_states", d.bpl.nunique(), "{:d}")
    R.scalar("n_quarters", d.qob_minus_kw.nunique(), "{:d}")
    R.scalar("x_min", x.min(), "{:.1f}")
    R.scalar("x_max", x.max(), "{:.1f}")
    R.scalar("pct_vet", 100 * vet.mean(), "{:.1f}")
    R.scalar("pct_own", 100 * own.mean(), "{:.1f}")
    R.scalar("pct_vet_early", 100 * vet[x < -26].mean(), "{:.0f}")
    R.scalar("pct_vet_late", 100 * vet[x > 16].mean(), "{:.0f}")
    win = np.abs(x) <= h
    R.scalar("n_window", int(win.sum()), "{:,}")
    R.scalar("vet_left", 100 * vet[(x < 0) & (x > -2)].mean(), "{:.0f}")
    R.scalar("vet_right", 100 * vet[(x > 0) & (x < 2)].mean(), "{:.0f}")

    # ---- main estimates
    fs = rdd.sharp(vet, x, h, cluster=x)
    rf = rdd.sharp(own, x, h, cluster=x)
    fz = rdd.fuzzy(own, vet, x, h, cluster=x)
    fs_hc = rdd.sharp(vet, x, h)
    rf_hc = rdd.sharp(own, x, h)
    fz_hc = rdd.fuzzy(own, vet, x, h)
    ci = lambda r, s=1: {"estimate": s * r["estimate"], "ci_low": s * (r["estimate"] - 1.96 * r["se"]), "ci_high": s * (r["estimate"] + 1.96 * r["se"])}
    R.estimate("fs", ci(fs, 100), "{:.1f}")
    R.estimate("rf", ci(rf, 100), "{:.1f}")
    R.estimate("fz", ci(fz, 100), "{:.1f}")
    R.scalar("fs_t", fs["estimate"] / fs["se"], "{:.1f}")
    R.scalar("fz_se_ratio", fz["se"] / fz_hc["se"], "{:.1f}")

    # state fixed effects and nonwhite as covariates (precision check)
    extra = pd.get_dummies(d["bpl"], drop_first=True, dtype=float).assign(nonwhite=d["nonwhite"].astype(float))
    fz_cov = rdd.fuzzy(own, vet, x, h, cluster=x, extra=extra)
    R.estimate("fz_cov", ci(fz_cov, 100), "{:.1f}")

    # covariate balance at the cutoff
    bal = rdd.sharp(d["nonwhite"].to_numpy(float), x, h, cluster=x)
    R.estimate("bal_nonwhite", ci(bal, 100), "{:.1f}")
    cnt = d.groupby("qob_minus_kw").size()
    cx = cnt.index.to_numpy(float)
    dens = rdd.sharp(np.log(cnt.to_numpy(float)), cx, h)
    R.estimate("dens", ci(dens, 100), "{:.1f}")

    # regression kink: the veteran rate mainly changes slope at the cutoff
    kv = rdd.kink(vet, x, h, cluster=x)
    ko = rdd.kink(own, x, h, cluster=x)
    R.scalar("kink_vet", 100 * kv["estimate"], "{:.2f}")
    R.scalar("kink_vet_t", kv["estimate"] / kv["se"], "{:.1f}")
    R.estimate("kink_own", ci(ko, 100), "{:.2f}")
    b1, b2 = sorted([100 * (ko["estimate"] - 1.96 * ko["se"]) / kv["estimate"], 100 * (ko["estimate"] + 1.96 * ko["se"]) / kv["estimate"]])
    R.scalar("rkd_lo", b1, "{:.0f}")
    R.scalar("rkd_hi", b2, "{:.0f}")
    R.scalar("rkd", 100 * ko["estimate"] / kv["estimate"], "{:.1f}")
    R.scalar("slope_vet_left", 100 * rdd.sharp(vet, x, h, cluster=x)["fit"].params["x1"], "{:.2f}")

    # ---- robustness table
    rows = []
    def add(label, r_fs, r_fz):
        rows.append({"Specification": label, "n": r_fz["n"], "First stage (pp)": 100 * r_fs["estimate"],
                     "Effect of veteran status (pp)": 100 * r_fz["estimate"], "Lower 95%": 100 * (r_fz["estimate"] - 1.96 * r_fz["se"]),
                     "Upper 95%": 100 * (r_fz["estimate"] + 1.96 * r_fz["se"])})
    add(f"Main: linear, triangular, h = {h}", fs, fz)
    add("Main + state fixed effects and race", fs, fz_cov)
    add(f"Quadratic, h = {h}", rdd.sharp(vet, x, h, 2, cluster=x), rdd.fuzzy(own, vet, x, h, 2, cluster=x))
    add(f"Uniform kernel, h = {h}", rdd.sharp(vet, x, h, cluster=x, kind="uniform"), rdd.fuzzy(own, vet, x, h, cluster=x, kind="uniform"))
    dn = np.abs(x) > a["donut"]
    sub = lambda arr: arr[dn]
    add(f"Donut: drop |x| < {a['donut']}", rdd.sharp(sub(vet), sub(x), h, cluster=sub(x)), rdd.fuzzy(sub(own), sub(vet), sub(x), h, cluster=sub(x)))
    for grp, lab in [(0, "White men"), (1, "Nonwhite men")]:
        m = d["nonwhite"].to_numpy() == grp
        add(lab, rdd.sharp(vet[m], x[m], h, cluster=x[m]), rdd.fuzzy(own[m], vet[m], x[m], h, cluster=x[m]))
    RB = pd.DataFrame(rows)
    R.table("robustness", RB, "Fuzzy RD estimates of the effect of veteran status on home ownership",
            {"n": "{:,}", "First stage (pp)": "{:.1f}", "Effect of veteran status (pp)": "{:.1f}", "Lower 95%": "{:.1f}", "Upper 95%": "{:.1f}"},
            note="Running variable: quarter of birth relative to the cutoff. Standard errors clustered by quarter of birth.")
    rb = RB.set_index("Specification")
    R.scalar("quad", rb.iloc[2]["Effect of veteran status (pp)"], "{:.1f}")
    R.scalar("donut_est", rb.iloc[4]["Effect of veteran status (pp)"], "{:.1f}")
    R.scalar("white_est", rb.loc["White men", "Effect of veteran status (pp)"], "{:.1f}")
    R.scalar("nonwhite_est", rb.loc["Nonwhite men", "Effect of veteran status (pp)"], "{:.1f}")
    R.scalar("nonwhite_lo", rb.loc["Nonwhite men", "Lower 95%"], "{:.1f}")
    R.scalar("nonwhite_hi", rb.loc["Nonwhite men", "Upper 95%"], "{:.1f}")

    # bandwidth sensitivity
    bw = []
    for b in a["bandwidths"]:
        f1, f2 = rdd.sharp(vet, x, b, cluster=x), rdd.fuzzy(own, vet, x, b, cluster=x)
        bw.append({"h": b, "fs": 100 * f1["estimate"], "est": 100 * f2["estimate"], "lo": 100 * (f2["estimate"] - 1.96 * f2["se"]),
                   "hi": 100 * (f2["estimate"] + 1.96 * f2["se"])})
    BW = pd.DataFrame(bw)
    R.scalar("bw_min", BW.est.min(), "{:.1f}")
    R.scalar("bw_max", BW.est.max(), "{:.1f}")
    R.scalar("bw_small_lo", BW.lo.iloc[0], "{:.1f}")
    R.scalar("bw_small_fs", BW.fs.iloc[0], "{:.1f}")
    R.scalar("bw_small_est", BW.est.iloc[0], "{:.1f}")
    big = BW[BW.h >= 12]
    R.scalar("bw_big_min", big.est.min(), "{:.1f}")
    R.scalar("bw_big_max", big.est.max(), "{:.1f}")
    R.scalar("bw_small_hi", BW.hi.iloc[0], "{:.1f}")

    # placebo cutoffs (reduced form for ownership, using data on one side of the true cutoff only)
    pl = []
    for c in a["placebo_cutoffs"]:
        side = (x < 0) if c < 0 else (x >= 0)
        r = rdd.sharp(own[side], x[side] - c, min(h, abs(c)), cluster=x[side])
        pl.append({"Placebo cutoff": c, "Jump in ownership (pp)": 100 * r["estimate"], "Lower 95%": 100 * (r["estimate"] - 1.96 * r["se"]),
                   "Upper 95%": 100 * (r["estimate"] + 1.96 * r["se"])})
    PL = pd.DataFrame(pl)
    R.table("placebo", PL, "Reduced-form jumps in home ownership at placebo cutoffs",
            {"Placebo cutoff": "{:+d}", "Jump in ownership (pp)": "{:.1f}", "Lower 95%": "{:.1f}", "Upper 95%": "{:.1f}"},
            note="Each placebo uses only cohorts on one side of the true cutoff, with bandwidth min(12, distance to the true cutoff).")
    PL["sig"] = (PL["Lower 95%"] > 0) | (PL["Upper 95%"] < 0)
    R.scalar("n_placebo_sig", int(PL.sig.sum()), "{:d}")
    R.scalar("n_placebo", len(PL), "{:d}")
    R.scalar("placebo_max_abs", PL["Jump in ownership (pp)"].abs().max(), "{:.1f}")

    # ---- figures
    g = d.groupby("qob_minus_kw").agg(vet=("vet_wwko", "mean"), own=("home_ownership", "mean")).reset_index()
    fig, axes = plots.figure(6.6, 2.8, ncols=2)
    for ax, col, r, lab in [(axes[0], "vet", fs, "Korean War or WWII veteran (%)"), (axes[1], "own", rf, "Owns a home (%)")]:
        ax.scatter(g.qob_minus_kw, 100 * g[col], s=8, color=plots.NEUTRAL, zorder=2)
        fit = r["fit"]
        for side in (-1, 1):
            xs = np.linspace(0 if side > 0 else -h, h if side > 0 else -0.01, 50)
            ab = (xs >= 0).astype(float)
            X = pd.DataFrame({"const": 1.0, "above": ab, "x1": xs, "x1_above": ab * xs})
            ax.plot(xs, 100 * fit.predict(X), color=plots.SERIES[0], linewidth=2, zorder=3)
        ax.axvline(0, color=plots.MUTED, linestyle="--", linewidth=0.8)
        ax.axvspan(-h, h, color=plots.SEQ[0], alpha=0.35, zorder=0, linewidth=0)
        ax.set_xlabel("Quarter of birth relative to cutoff")
        ax.set_ylabel(lab)
    R.figure("rd_plots", plots.save(fig, root / "reports/figures/rd_plots"))

    fig, ax = plots.figure(5.4, 2.8)
    ax.fill_between(BW.h, BW.lo, BW.hi, color=plots.SEQ[0], linewidth=0)
    ax.plot(BW.h, BW.est, marker="o", color=plots.SERIES[0], markersize=4)
    ax.axhline(0, color=plots.MUTED, linewidth=0.8, linestyle="--")
    ax.set_xlabel("Bandwidth (quarters either side)")
    ax.set_ylabel("Effect on home ownership (pp)")
    R.figure("bandwidth", plots.save(fig, root / "reports/figures/bandwidth"))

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
