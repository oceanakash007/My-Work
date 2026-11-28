"""How stable are college earnings outcomes? Variance components, noise and empirical-Bayes prediction (College Scorecard).

    python -m p024.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from dsr import env, plots, report, stats as St
from dsr.fetch import read_rd
from . import stability as S

LEVELS = ["Less than two-year", "Two-year", "Four-year"]


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = S.prepare(raw)
    R.scalar("n_raw", len(raw), "{:,}")
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_inst", d.unitid.nunique(), "{:,}")
    R.scalar("years", ", ".join(str(y) for y in sorted(d.year.unique())), "{}")
    R.scalar("median_n", d.n.median(), "{:,.0f}")
    R.scalar("n_level_changed", int(d.groupby("unitid").level_changed.first().sum()), "{:,}")
    R.scalar("pct_small", 100 * (d.n < 100).mean(), "{:.0f}")
    R.scalar("min_n", d.n.min(), "{:,.0f}")

    # ---- descriptive by level
    rows = []
    for lev in LEVELS:
        s = d[d.level == lev]
        vc = S.variance_components(s)
        a_, b_ = S.noise_model(s)
        noise_med = b_ / s.n.median()
        rows.append({"Institution type": lev, "Institutions": s.unitid.nunique(), "Median earnings ($)": s.earnings_med.median(),
                     "Median cohort size": s.n.median(), "Between SD (log)": np.sqrt(vc["between"]), "Within SD (log)": np.sqrt(vc["within"]),
                     "Single-year reliability": vc["icc"], "Noise share of within variance": noise_med / (a_ + noise_med)})
        key = {"Less than two-year": "lt", "Two-year": "two", "Four-year": "four"}[lev]
        R.scalar(f"icc_{key}", vc["icc"], "{:.2f}")
        R.scalar(f"med_{key}", s.earnings_med.median(), "{:,.0f}")
        R.scalar(f"bsd_{key}", 100 * np.sqrt(vc["between"]), "{:.0f}")
    L = pd.DataFrame(rows)
    R.table("components", L, "Earnings ten years after entry: between- and within-institution variation by institution type",
            {"Institutions": "{:,}", "Median earnings ($)": "{:,.0f}", "Median cohort size": "{:,.0f}", "Between SD (log)": "{:.3f}",
             "Within SD (log)": "{:.3f}", "Single-year reliability": "{:.2f}", "Noise share of within variance": lambda v: f"{100 * v:.0f}%"},
            note="Log median earnings after removing year means. Reliability = between / (between + within) variance. Noise share from regressing within-institution squared deviations on 1 / cohort size, evaluated at the median cohort.")
    vc_all = S.variance_components(d)
    a_all, b_all = S.noise_model(d)
    R.scalar("icc_all", vc_all["icc"], "{:.2f}")
    R.scalar("noise_a", a_all, "{:.4f}")
    R.scalar("noise_b", b_all, "{:.2f}")
    R.scalar("sd_small", 100 * np.sqrt(a_all + b_all / 50), "{:.0f}")
    R.scalar("sd_large", 100 * np.sqrt(a_all + b_all / 2000), "{:.0f}")

    # ---- year-to-year rank stability
    w = d.pivot_table(index="unitid", columns="year", values="lnearn")
    yrs = sorted(d.year.unique())
    rc = [stats.spearmanr(w[y0], w[y1], nan_policy="omit")[0] for y0, y1 in zip(yrs[:-1], yrs[1:])]
    R.scalar("rank_corr_min", min(rc), "{:.2f}")
    R.scalar("rank_corr_max", max(rc), "{:.2f}")
    # decile persistence for four-year colleges, 2013 -> 2014
    f = d[d.level == "Four-year"].pivot_table(index="unitid", columns="year", values="lnearn")[[2013, 2014]].dropna()
    dq = f.rank(pct=True).apply(lambda c: np.ceil(10 * c).clip(1, 10))
    R.scalar("top_decile_stay", 100 * ((dq[2014] == 10) & (dq[2013] == 10)).sum() / (dq[2013] == 10).sum(), "{:.0f}")

    # who is at the extremes? small cohorts over-represented
    last = d[d.year == 2014].copy()
    last["z"] = last.lnearn - last.groupby("level").lnearn.transform("mean")
    ext = last.z.abs() >= last.z.abs().quantile(0.95)
    R.scalar("pct_small_extreme", 100 * (last.n[ext] < 100).mean(), "{:.0f}")
    R.scalar("pct_small_all", 100 * (last.n < 100).mean(), "{:.0f}")

    # ---- out-of-sample prediction of the test year
    tr = d[d.year.isin(a["train_years"])]
    te = d[d.year == a["test_year"]].set_index("unitid")
    te_z = te.lnearn - te.lnearn.mean()
    a_tr, b_tr = S.noise_model(tr)
    tau2 = {lev: S.variance_components(tr[tr.level == lev])["between"] for lev in LEVELS}
    EB = S.eb_predict(tr, a_tr, b_tr, tau2)
    # level effect relative to the overall mean: add back type means
    trz = tr.lnearn - tr.groupby("year").lnearn.transform("mean")
    type_mean = trz.groupby(tr.level).mean()
    EB["eb_full"] = EB.eb  # already includes type mean via mu
    last_tr = tr[tr.year == max(a["train_years"])].set_index("unitid")
    lz = last_tr.lnearn - last_tr.lnearn.mean()
    mean_z = trz.groupby(tr.unitid).mean()
    common = te_z.index.intersection(EB.index).intersection(lz.index)
    preds = {"Last year only": lz.loc[common], "Mean of all training years": mean_z.loc[common],
             "Empirical Bayes (noise-weighted, shrunk)": EB.eb.loc[common],
             "Last year shrunk towards own mean": None,
             "Institution-type mean": EB.level.loc[common].map(type_mean)}
    # last year shrunk towards the institution's own multi-year mean, with weight from its sampling noise vs drift
    nl = last_tr.n.loc[common]
    wl = a_tr / (a_tr + b_tr / nl)
    preds["Last year shrunk towards own mean"] = wl * lz.loc[common] + (1 - wl) * mean_z.loc[common]
    y_te = te_z.loc[common]
    size_te = te.n.loc[common]
    prow = []
    for name, p in preds.items():
        e = np.abs(p - y_te)
        small = size_te < 100
        res = St.bootstrap(np.mean, e.to_numpy(), n_boot=500, seed=seed)
        prow.append({"Predictor": name, "MAE (log)": e.mean(), "Lower 95%": res["ci_low"], "Upper 95%": res["ci_high"],
                     "MAE, cohorts < 100": e[small].mean(), "MAE, cohorts >= 100": e[~small].mean(), "Correlation": np.corrcoef(p, y_te)[0, 1]})
    P = pd.DataFrame(prow)
    R.table("prediction", P, f"Predicting {a['test_year']} institution earnings (relative to the year mean) from earlier years ({len(common):,} institutions)",
            {"MAE (log)": "{:.4f}", "Lower 95%": "{:.4f}", "Upper 95%": "{:.4f}", "MAE, cohorts < 100": "{:.4f}", "MAE, cohorts >= 100": "{:.4f}", "Correlation": "{:.3f}"})
    pr = P.set_index("Predictor")
    R.scalar("mae_last", pr.iloc[0]["MAE (log)"], "{:.3f}")
    R.scalar("mae_mean", pr.iloc[1]["MAE (log)"], "{:.3f}")
    R.scalar("mae_eb", pr.iloc[2]["MAE (log)"], "{:.3f}")
    R.scalar("mae_shrunk", pr.iloc[3]["MAE (log)"], "{:.3f}")
    R.scalar("mae_type", pr.iloc[4]["MAE (log)"], "{:.3f}")
    R.scalar("mae_last_small", pr.iloc[0]["MAE, cohorts < 100"], "{:.3f}")
    R.scalar("mae_shrunk_small", pr.iloc[3]["MAE, cohorts < 100"], "{:.3f}")
    R.scalar("mae_mean_small", pr.iloc[1]["MAE, cohorts < 100"], "{:.3f}")
    R.scalar("n_small_pred", int((size_te < 100).sum()), "{:,}")

    R.scalar("n_pred", len(common), "{:,}")
    R.scalar("shrink_median", EB.shrink.median(), "{:.2f}")

    # employment rate reliability
    vce = S.variance_components(d, "emp")
    R.scalar("icc_emp", vce["icc"], "{:.2f}")

    # ---- figures
    fig, ax = plots.figure(5.6, 2.9)
    z = d.lnearn - d.groupby("year").lnearn.transform("mean")
    dev = z - z.groupby(d.unitid).transform("mean")
    bins = np.logspace(np.log10(d.n.min()), np.log10(d.n.max()), 20)
    idx = np.digitize(d.n, bins)
    g = pd.DataFrame({"b": idx, "dev2": dev ** 2, "n": d.n}).groupby("b").agg(sd=("dev2", lambda v: np.sqrt(v.mean())), n=("n", "median"))
    ax.scatter(g.n, g.sd, color=plots.SERIES[0], s=18, zorder=3, label="Observed (binned)")
    nn = np.logspace(np.log10(d.n.min()), np.log10(d.n.max()), 100)
    k = d.groupby("unitid").size().mean()
    ax.plot(nn, np.sqrt((a_all + b_all / nn) * (k - 1) / k), color=plots.SERIES[1], label="Model: year shock + sampling noise")
    ax.set_xscale("log")
    ticks = [30, 100, 300, 1000, 3000, 10000, 30000, 100000]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Cohort size (students)")
    ax.set_ylabel("Within-institution SD (log earnings)")
    ax.legend(fontsize=7, frameon=False)
    R.figure("noise", plots.save(fig, root / "reports/figures/noise"))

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
