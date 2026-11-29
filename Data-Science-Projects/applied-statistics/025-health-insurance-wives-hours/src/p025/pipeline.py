"""Spousal health insurance and wives' weekly hours (CPS 1993; Olson 1998 data).

    python -m p025.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from linearmodels.iv import IV2SLS

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import models as M


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = M.prepare(read_rd(cfg["data"]["source"], root / "data"))
    X = M.controls(d)
    y = d.hours.to_numpy()
    R.scalar("n", len(d), "{:,}")
    R.scalar("pct_zero", 100 * (y == 0).mean(), "{:.0f}")
    R.scalar("mean_hours", y.mean(), "{:.1f}")
    R.scalar("pct_hhi", 100 * d.hhi.mean(), "{:.0f}")
    R.scalar("pct_hhi2", 100 * d.hhi2.mean(), "{:.0f}")
    R.scalar("hours_hhi", y[d.hhi == 1].mean(), "{:.1f}")
    R.scalar("hours_nohhi", y[d.hhi == 0].mean(), "{:.1f}")
    R.scalar("work_hhi", 100 * d.works[d.hhi == 1].mean(), "{:.0f}")
    R.scalar("work_nohhi", 100 * d.works[d.hhi == 0].mean(), "{:.0f}")
    R.scalar("pct_hhi_given_hhi2", 100 * d.hhi[d.hhi2 == 1].mean(), "{:.0f}")
    R.scalar("pct_hhi_given_nohhi2", 100 * d.hhi[d.hhi2 == 0].mean(), "{:.0f}")

    Xh = X.assign(hhi=d.hhi)
    rows = []

    def add(label, est, se, note=""):
        rows.append({"Model": label, "Effect of spousal coverage (hours/week)": est, "Lower 95%": est - 1.96 * se, "Upper 95%": est + 1.96 * se, "Notes": note})

    ols0 = sm.OLS(y, sm.add_constant(d.hhi)).fit(cov_type="HC1")
    add("Difference in means", ols0.params["hhi"], ols0.bse["hhi"])
    ols = sm.OLS(y, Xh).fit(cov_type="HC1")
    add("OLS with controls", ols.params["hhi"], ols.bse["hhi"])
    wls = sm.WLS(y, Xh, weights=d.weight).fit(cov_type="HC1")
    add("Weighted OLS (survey weights)", wls.params["hhi"], wls.bse["hhi"])
    # extensive and intensive margins
    lpm = sm.OLS(d.works, Xh).fit(cov_type="HC1")
    pos = y > 0
    intens = sm.OLS(y[pos], Xh[pos]).fit(cov_type="HC1")
    R.estimate("ext", {"estimate": 100 * lpm.params["hhi"], "ci_low": 100 * lpm.conf_int().loc["hhi", 0], "ci_high": 100 * lpm.conf_int().loc["hhi", 1]}, "{:.1f}")
    R.estimate("int", {"estimate": intens.params["hhi"], "ci_low": intens.conf_int().loc["hhi", 0], "ci_high": intens.conf_int().loc["hhi", 1]}, "{:.1f}")
    # Tobit
    with env.timer(timing, "tobit_seconds"):
        tb = M.tobit(Xh, y)
        ame = M.tobit_ame(tb, Xh, "hhi")
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(a["n_boot"] // 4):
            i = rng.integers(0, len(y), len(y))
            fb = M.tobit(Xh.iloc[i].reset_index(drop=True), y[i])
            bs.append(M.tobit_ame(fb, Xh.iloc[i].reset_index(drop=True), "hhi"))
    add("Tobit (average effect on hours)", ame, np.std(bs), f"latent coefficient {tb['params']['hhi']:.2f}")
    R.scalar("tobit_latent", tb["params"]["hhi"], "{:.2f}")
    R.scalar("tobit_converged", "yes" if tb["converged"] else "no", "{}")

    # IV: husband's own-job coverage as instrument for spousal coverage
    iv = IV2SLS(y, X, d[["hhi"]], d[["hhi2"]]).fit(cov_type="robust")
    fs = sm.OLS(d.hhi, X.assign(hhi2=d.hhi2)).fit(cov_type="HC1")
    F = float(fs.tvalues["hhi2"] ** 2)
    add("2SLS (instrument: husband insured through own job)", iv.params["hhi"], iv.std_errors["hhi"], f"first-stage F = {F:,.0f}")
    R.scalar("fs_coef", 100 * fs.params["hhi2"], "{:.1f}")
    R.scalar("fs_f", F, "{:,.0f}")
    R.scalar("hausman_p", iv.wu_hausman().pval, "{:.3f}" if iv.wu_hausman().pval >= 0.001 else "{:.1e}")
    # control-function Tobit
    v = d.hhi - fs.fittedvalues
    cf = M.tobit(Xh.assign(v=v), y)
    R.scalar("cf_v_t", cf["params"]["v"] / cf["se"]["v"], "{:.1f}")
    cf_ame = M.tobit_ame(cf, Xh.assign(v=v), "hhi")
    R.scalar("cf_ame", cf_ame, "{:.1f}")

    T = pd.DataFrame(rows)
    R.table("estimates", T, "Effect of being covered by the husband's health insurance on the wife's weekly hours",
            {"Effect of spousal coverage (hours/week)": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"},
            note="Controls: race, Hispanic, education, potential experience (quadratic), children under 6 and 6-18, husband's income, region. Robust SEs; Tobit SE from a bootstrap.")
    keys = ["raw", "ols", "wls", "tobit", "iv"]
    for k, r in zip(keys, T.itertuples()):
        R.estimate(k, {"estimate": r[2], "ci_low": r[3], "ci_high": r[4]}, "{:.1f}")

    # ---- heterogeneity by family structure
    hrow = []
    for lab, m in [("No children", (d.kidslt6 == 0) & (d.kids618 == 0)), ("Children 6-18 only", (d.kidslt6 == 0) & (d.kids618 > 0)),
                   ("Child under 6", d.kidslt6 > 0)]:
        s = d[m]
        Xs = M.controls(s).assign(hhi=s.hhi)
        Xs = Xs.loc[:, Xs.std() > 0].assign(const=1.0)
        r = sm.OLS(s.hours, Xs).fit(cov_type="HC1")
        r2 = sm.OLS(s.works, Xs).fit(cov_type="HC1")
        hrow.append({"Family structure": lab, "n": len(s), "Mean hours": s.hours.mean(), "Effect on hours": r.params["hhi"],
                     "Lower 95%": r.conf_int().loc["hhi", 0], "Upper 95%": r.conf_int().loc["hhi", 1], "Effect on working (pp)": 100 * r2.params["hhi"]})
    H = pd.DataFrame(hrow)
    R.table("heterogeneity", H, "OLS effect of spousal coverage on weekly hours by family structure",
            {"n": "{:,}", "Mean hours": "{:.1f}", "Effect on hours": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}", "Effect on working (pp)": "{:.1f}"})
    for r, k in zip(H.itertuples(), ["none", "older", "young"]):
        R.scalar(f"het_{k}", r[4], "{:.1f}")

    # ---- figure
    fig, ax = plots.figure(6.0, 2.8)
    bins = np.arange(0, 92, 4)
    for lab, m, c in [("Covered by husband's insurance", d.hhi == 1, plots.SERIES[0]), ("Not covered by husband", d.hhi == 0, plots.SERIES[1])]:
        h, _ = np.histogram(y[m], bins=bins)
        ax.step(bins[:-1], 100 * h / m.sum(), where="post", color=c, linewidth=1.6, label=lab)
    ax.set_xlabel("Wife's usual weekly hours")
    ax.set_ylabel("Share of wives (%)")
    ax.legend(fontsize=7, frameon=False)
    R.figure("hours", plots.save(fig, root / "reports/figures/hours"))

    fig, ax = plots.figure(5.8, 2.8)
    plots.forest(ax, list(T.Model), T.iloc[:, 1].to_numpy(), T["Lower 95%"].to_numpy(), T["Upper 95%"].to_numpy(), ref=0.0,
                 xlabel="Effect on weekly hours (95% CI)")
    ax.tick_params(axis="y", labelsize=7)
    R.figure("estimates", plots.save(fig, root / "reports/figures/estimates"))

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
