"""Correlates of physical activity among US high school students (YRBSS): count-model choice and multiple imputation.

    python -m p017.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from scipy import special, stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import models as M

MICE_COLS = {"days": "pmm", "female": "pmm", "grade": "pmm", "race_eth": "cat", "bmi": "pmm", "tv": "pmm", "sleep": "pmm",
             "strength": "pmm", "drives": "pmm"}
LABEL_ROWS = ["Female", "Grade 10", "Grade 11", "Grade 12", "Black", "Hispanic", "Asian", "Other", "BMI (per 5 kg/m2)",
              "TV (per hour)", "Sleep (per hour)"]


def fit_all(d):
    """Beta-binomial (mean model) and logistic (all 7 days) on one data set; returns estimates and variances."""
    X = M.design(d)
    y = d["days"].to_numpy(float)
    bb = M.fit_betabinomial(X.to_numpy(), y)
    k = X.shape[1]
    lg = sm.GLM((y == 7).astype(float), X, family=sm.families.Binomial()).fit()
    return (bb["params"][:k], np.diag(bb["cov"])[:k], lg.params.to_numpy(), np.diag(lg.cov_params().to_numpy()), bb)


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
    d = M.prepare(raw, a["bmi_plausible"])
    R.scalar("n", len(d), "{:,}")
    R.scalar("pct_race_missing_raw", 100 * raw.race.isna().mean(), "{:.1f}")
    R.scalar("pct_race_missing_hisp", 100 * raw.race[raw.hispanic == "hispanic"].isna().mean(), "{:.0f}")
    R.scalar("pct_raceeth_missing", 100 * d.race_eth.isna().mean(), "{:.1f}")
    R.scalar("n_bmi_implausible", int((raw.weight / raw.height ** 2).notna().sum() - d.bmi.notna().sum()), "{:d}")
    model_vars = ["days", "female", "grade", "race_eth", "bmi", "tv", "sleep"]
    cc = d.dropna(subset=model_vars)
    R.scalar("n_cc", len(cc), "{:,}")
    R.scalar("pct_cc", 100 * len(cc) / len(d), "{:.0f}")
    miss = pd.DataFrame({"Variable": ["Days active (outcome)", "Sex", "Grade", "Race/ethnicity", "BMI", "TV hours", "Sleep hours",
                                      "Strength training days", "Drives"],
                         "Missing (%)": [100 * d[c].isna().mean() for c in MICE_COLS]})
    R.table("missing", miss, "Missing data by variable", {"Missing (%)": "{:.1f}"},
            note="Race/ethnicity combines the Hispanic item with race; race alone was missing for "
                 f"{100 * raw.race.isna().mean():.1f}% of students, mostly Hispanic students.")

    # ---- descriptive
    days = d.days.dropna()
    R.scalar("pct_zero", 100 * (days == 0).mean(), "{:.0f}")
    R.scalar("pct_seven", 100 * (days == 7).mean(), "{:.0f}")
    R.scalar("mean_days", days.mean(), "{:.2f}")
    R.scalar("pct_seven_f", 100 * (d.days[d.female == 1] == 7).mean(), "{:.0f}")
    R.scalar("pct_seven_m", 100 * (d.days[d.female == 0] == 7).mean(), "{:.0f}")
    R.scalar("r_strength", d[["days", "strength"]].corr().iloc[0, 1], "{:.2f}")

    # ---- model comparison on complete cases
    X = M.design(cc)
    y = cc.days.to_numpy(float)
    yb = np.c_[y, 7 - y]
    binm = sm.GLM(yb, X, family=sm.families.Binomial()).fit()
    bb = M.fit_betabinomial(X.to_numpy(), y)
    om = OrderedModel(y.astype(int), X.drop(columns="const"), distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
    k = X.shape[1]
    ll_bin = float(binm.llf)
    comp = pd.DataFrame([
        {"Model": "Binomial", "Parameters": k, "Log-likelihood": ll_bin, "AIC": 2 * k - 2 * ll_bin},
        {"Model": "Beta-binomial", "Parameters": k + 1, "Log-likelihood": bb["loglik"], "AIC": 2 * (k + 1) - 2 * bb["loglik"]},
        {"Model": "Proportional-odds logit", "Parameters": len(om.params), "Log-likelihood": float(om.llf), "AIC": float(om.aic)},
    ])
    R.table("model_comparison", comp, f"Models for days physically active (0-7), complete cases (n = {len(cc):,})",
            {"Parameters": "{:d}", "Log-likelihood": "{:,.0f}", "AIC": "{:,.0f}"})
    for _, r in comp.iterrows():
        key = {"Binomial": "bin", "Beta-binomial": "bb", "Proportional-odds logit": "po"}[r.Model]
        R.scalar(f"aic_{key}", r.AIC, "{:,.0f}")
    R.scalar("rho_bb", bb["rho"], "{:.2f}")
    R.scalar("binom_disp", float(binm.pearson_chi2 / binm.df_resid), "{:.1f}")

    # expected frequencies
    mu = special.expit(X.to_numpy() @ bb["params"][:k])
    exp_bb = M.bb_pmf(mu, np.exp(bb["params"][-1])).sum(0)
    p_bin = binm.predict(X)
    exp_bin = np.array([stats.binom.pmf(j, 7, p_bin).sum() for j in range(8)])
    exp_po = om.predict(X.drop(columns="const")).sum(0)
    obs = np.bincount(y.astype(int), minlength=8)
    R.scalar("obs_zero", obs[0], "{:,}")
    R.scalar("exp_zero_bin", exp_bin[0], "{:,.0f}")
    R.scalar("exp_zero_bb", exp_bb[0], "{:,.0f}")
    R.scalar("obs_seven", obs[7], "{:,}")
    R.scalar("exp_seven_bin", exp_bin[7], "{:,.0f}")
    R.scalar("exp_seven_bb", exp_bb[7], "{:,.0f}")

    # ---- complete-case estimates
    cc_bb, cc_bbv, cc_lg, cc_lgv, _ = fit_all(cc)

    # ---- multiple imputation
    m = a["n_imputations"]
    ests_bb, vars_bb, ests_lg, vars_lg = [], [], [], []
    with env.timer(timing, "mi_seconds"):
        base = d[list(MICE_COLS)].copy()
        for i in range(m):
            imp = M.mice(base, MICE_COLS, rng)
            imp["race_eth"] = imp["race_eth"].astype(str)
            imp["days"] = imp["days"].round().clip(0, 7)
            e1, v1, e2, v2, _ = fit_all(imp)
            ests_bb.append(e1); vars_bb.append(v1); ests_lg.append(e2); vars_lg.append(v2)
            print("imputation", i + 1, f"{time.time() - t0:.0f}s", flush=True)
    pb = M.rubin(np.array(ests_bb), np.array(vars_bb), len(d), k)
    pl = M.rubin(np.array(ests_lg), np.array(vars_lg), len(d), k)
    R.scalar("n_imp", m, "{:d}")
    R.scalar("fmi_max", float(np.max(pb["fmi"][1:])), "{:.2f}")

    names = list(X.columns)
    rows = []
    for j, nm in enumerate(names):
        if nm == "const":
            continue
        rows.append({"Characteristic": nm,
                     "Mean-days OR (MI)": np.exp(pb["estimate"][j]), "95% CI": f"{np.exp(pb['lo'][j]):.2f} to {np.exp(pb['hi'][j]):.2f}",
                     "Complete cases": np.exp(cc_bb[j]),
                     "Active all 7 days OR (MI)": np.exp(pl["estimate"][j]), "95% CI ": f"{np.exp(pl['lo'][j]):.2f} to {np.exp(pl['hi'][j]):.2f}",
                     "FMI": pb["fmi"][j]})
        key = nm.split(" (")[0].replace(" ", "").lower()
        R.estimate(f"bb_{key}", {"estimate": np.exp(pb["estimate"][j]), "ci_low": np.exp(pb["lo"][j]), "ci_high": np.exp(pb["hi"][j])}, "{:.2f}")
        R.estimate(f"lg_{key}", {"estimate": np.exp(pl["estimate"][j]), "ci_low": np.exp(pl["lo"][j]), "ci_high": np.exp(pl["hi"][j])}, "{:.2f}")
        R.scalar(f"cc_{key}", np.exp(cc_bb[j]), "{:.2f}")
    OR = pd.DataFrame(rows)
    R.table("estimates", OR, "Adjusted associations with physical activity: beta-binomial mean model and logistic model for activity on all seven days",
            {"Mean-days OR (MI)": "{:.2f}", "Complete cases": "{:.2f}", "Active all 7 days OR (MI)": "{:.2f}", "FMI": "{:.2f}"},
            note=f"Odds ratios; references: male, grade 9, White. BMI centred at 22, sleep at 7 hours. MI: {m} imputations by chained equations, Rubin's rules. FMI: fraction of missing information.")
    R.scalar("max_cc_mi_diff", float(np.max(np.abs(np.log(OR["Mean-days OR (MI)"]) - np.log(OR["Complete cases"])))), "{:.2f}")

    # predicted mean days by sex and grade (MI pooled coefficients, other covariates at reference/centre)
    pred = []
    for f_ in (0, 1):
        for g in (9, 10, 11, 12):
            x = np.zeros(k)
            x[0] = 1
            x[names.index("Female")] = f_
            if g > 9:
                x[names.index(f"Grade {g}")] = 1
            pred.append({"female": f_, "grade": g, "days": 7 * special.expit(x @ pb["estimate"])})
    PD = pd.DataFrame(pred)
    R.scalar("pred_m9", PD.query("female==0 & grade==9").days.iloc[0], "{:.1f}")
    R.scalar("pred_f12", PD.query("female==1 & grade==12").days.iloc[0], "{:.1f}")

    # ---- figures
    fig, ax = plots.figure(6.0, 3.0)
    xs = np.arange(8)
    ax.bar(xs, obs, 0.7, color=plots.NEUTRAL, alpha=0.35, label="Observed", zorder=1)
    ax.plot(xs, exp_bin, marker="o", color=plots.SERIES[1], linewidth=1.4, markersize=4, label="Binomial", zorder=3)
    ax.plot(xs, exp_bb, marker="s", color=plots.SERIES[0], linewidth=1.4, markersize=4, label="Beta-binomial", zorder=3)
    ax.plot(xs, exp_po, marker="^", color=plots.SERIES[2], linewidth=1.0, linestyle="--", markersize=4, label="Proportional odds", zorder=3)
    ax.set_xticks(xs)
    ax.set_xlabel("Days physically active for at least 60 minutes in the past week")
    ax.set_ylabel("Students")
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=1)
    R.figure("fit", plots.save(fig, root / "reports/figures/fit"))

    fig, ax = plots.figure(5.6, 3.4)
    lo = np.array([float(s.split(" to ")[0]) for s in OR["95% CI"]])
    hi = np.array([float(s.split(" to ")[1]) for s in OR["95% CI"]])
    ax.set_xscale("log")
    plots.forest(ax, list(OR.Characteristic), OR["Mean-days OR (MI)"].to_numpy(), lo, hi, ref=1.0, log=True,
                 xlabel="Odds ratio for the mean proportion of active days (95% CI)")
    R.figure("forest", plots.save(fig, root / "reports/figures/forest"))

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
