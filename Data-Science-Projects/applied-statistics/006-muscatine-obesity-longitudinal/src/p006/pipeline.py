"""Obesity across childhood in the Muscatine study: missingness, GEE and mixed models.

    python -m p006.pipeline --config config.yaml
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

from dsr import env, plots, report, stats as S
from dsr.fetch import read_rd
from . import models as M

LABELS = {"const": "Intercept (boys, age 12)", "female": "Female", "age": "Age (per 2 years from 12)",
          "age2": "Age squared", "female_age": "Female x age", "female_age2": "Female x age squared"}


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    raw["y"] = raw["numobese"]
    obs = raw.dropna(subset=["y"]).copy()
    obs["y"] = obs["y"].astype(int)
    R.scalar("n_children", raw.id.nunique(), "{:,}")
    R.scalar("n_obs", len(obs), "{:,}")
    R.scalar("pct_missing", 100 * raw.y.isna().mean(), "{:.1f}")
    R.scalar("prev_obs", 100 * obs.y.mean(), "{:.1f}")

    # ---- missing-data patterns
    wide = raw.pivot(index="id", columns="occasion", values="y")
    pat = wide.notna().astype(int).astype(str).agg("".join, axis=1)
    pt = pat.value_counts().rename_axis("Pattern").reset_index(name="Children")
    pt["Share"] = pt["Children"] / pt["Children"].sum()
    pt["Pattern"] = pt["Pattern"].map(lambda s: " ".join("O" if c == "1" else "-" for c in s))
    R.table("patterns", pt, "Missing-data patterns across the three surveys (O observed, - missing)", {"Share": "{:.1%}"})
    R.scalar("pct_complete", 100 * (pat == "111").mean(), "{:.1f}")

    # ---- mechanism: is missingness at survey t related to obesity at survey t-1?
    rows = []
    g = raw.set_index(["id", "occasion"])
    for t in (2, 3):
        prev = g.xs(t - 1, level="occasion")
        cur = g.xs(t, level="occasion")
        ok = prev["y"].notna()
        dfm = pd.DataFrame({"missing": cur.loc[ok, "y"].isna().astype(int), "prev_obese": prev.loc[ok, "y"],
                            "female": (prev.loc[ok, "gender"] == "F").astype(int),
                            "age": (prev.loc[ok, "age"] - 12) / 2})
        f = sm.GLM(dfm["missing"], sm.add_constant(dfm[["prev_obese", "female", "age"]]), family=sm.families.Binomial()).fit()
        ci = f.conf_int().loc["prev_obese"]
        rows.append({"Survey": t, "Children observed at previous survey": int(ok.sum()),
                     "Missing at this survey": f"{100 * dfm.missing.mean():.1f}%",
                     "OR for missing if obese before": np.exp(f.params["prev_obese"]),
                     "Lower 95%": np.exp(ci[0]), "Upper 95%": np.exp(ci[1]), "p": f.pvalues["prev_obese"]})
        R.estimate(f"miss_or_t{t}", {"estimate": np.exp(f.params["prev_obese"]), "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1])}, "{:.2f}")
    R.table("mechanism", pd.DataFrame(rows),
            "Does earlier obesity predict missing the next survey? Logistic regression adjusted for sex and age",
            {"OR for missing if obese before": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}",
             "p": lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"})

    # ---- models
    with env.timer(timing, "gee_seconds"):
        gees = {s: M.gee(obs, s) for s in ("independence", "exchangeable", "ar1")}
    with env.timer(timing, "glmm_seconds"):
        glmm = M.RandomInterceptLogit(a["quadrature_nodes"]).fit(obs)
    exch = gees["exchangeable"]
    R.scalar("gee_exch_corr", float(exch.cov_struct.dep_params), "{:.2f}")
    R.scalar("ar1_corr", float(gees["ar1"].cov_struct.dep_params), "{:.2f}")
    R.estimate("sigma", {"estimate": glmm.sigma, "ci_low": glmm.sigma - 1.96 * glmm.sigma_se,
                         "ci_high": glmm.sigma + 1.96 * glmm.sigma_se}, "{:.2f}")
    icc = glmm.sigma ** 2 / (glmm.sigma ** 2 + np.pi ** 2 / 3)
    R.scalar("icc_latent", icc, "{:.2f}")
    att = M.attenuation_factor(glmm.sigma)
    R.scalar("attenuation_theory", att, "{:.2f}")

    rows = []
    for term in M.design(obs.head(1)).columns:
        row = {"Term": LABELS[term]}
        for s, lab in [("independence", "GEE independence"), ("exchangeable", "GEE exchangeable"), ("ar1", "GEE AR(1)")]:
            f = gees[s]
            row[lab] = f"{f.params[term]:.3f} ({f.bse[term]:.3f})"
        row["GLMM (subject-specific)"] = f"{glmm.beta[term]:.3f} ({glmm.se[term]:.3f})"
        row["Ratio GEE/GLMM"] = exch.params[term] / glmm.beta[term]
        rows.append(row)
    R.table("coefficients", pd.DataFrame(rows),
            "Log-odds coefficients (robust or model-based SE): marginal GEE models and the random-intercept logistic model",
            {"Ratio GEE/GLMM": "{:.2f}"},
            note=f"GLMM random-intercept SD {glmm.sigma:.2f}; the approximate theoretical ratio of marginal to "
                 f"subject-specific coefficients is {att:.2f}.")
    R.scalar("ratio_female", exch.params["female"] / glmm.beta["female"], "{:.2f}")
    R.scalar("ratio_age", exch.params["age"] / glmm.beta["age"], "{:.2f}")
    R.estimate("or_female_gee", {"estimate": np.exp(exch.params["female"]), "ci_low": np.exp(exch.params["female"] - 1.96 * exch.bse["female"]),
                                 "ci_high": np.exp(exch.params["female"] + 1.96 * exch.bse["female"])}, "{:.2f}")
    R.estimate("or_female_glmm", {"estimate": np.exp(glmm.beta["female"]), "ci_low": np.exp(glmm.beta["female"] - 1.96 * glmm.se["female"]),
                                  "ci_high": np.exp(glmm.beta["female"] + 1.96 * glmm.se["female"])}, "{:.2f}")
    wald = (exch.params[["female_age", "female_age2"]].to_numpy() @ np.linalg.inv(exch.cov_params().loc[["female_age", "female_age2"], ["female_age", "female_age2"]].to_numpy())
            @ exch.params[["female_age", "female_age2"]].to_numpy())
    from scipy.stats import chi2
    R.scalar("wald_sex_age_chi2", wald, "{:.1f}")
    R.scalar("wald_sex_age_p", chi2.sf(wald, 2), "{:.3f}")

    # ---- complete-case sensitivity
    cc_ids = pat[pat == "111"].index
    cc = obs[obs.id.isin(cc_ids)]
    gcc = M.gee(cc, "exchangeable")
    R.scalar("n_cc_children", len(cc_ids), "{:,}")
    ages = np.array([6, 8, 10, 12, 14, 16, 18])
    grid = pd.DataFrame({"age": np.tile(ages, 2), "gender": np.repeat(["M", "F"], len(ages))})
    Xg = M.design(grid)

    def gee_curve(fit):
        eta = Xg.to_numpy() @ fit.params.to_numpy()
        V = fit.cov_params().to_numpy()
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xg.to_numpy(), V, Xg.to_numpy()))
        ex = lambda v: 1 / (1 + np.exp(-v))
        return ex(eta), ex(eta - 1.96 * se), ex(eta + 1.96 * se)
    p, lo, hi = gee_curve(exch)
    pcc, _, _ = gee_curve(gcc)
    pg = glmm.marginal_prob(Xg)
    pcond = 1 / (1 + np.exp(-(Xg.to_numpy() @ glmm.beta.to_numpy())))
    prev = grid.assign(**{"GEE (available data)": p, "Lower 95%": lo, "Upper 95%": hi, "GEE (complete cases)": pcc,
                          "GLMM population-averaged": pg, "GLMM typical child (b = 0)": pcond})
    obs_prop = obs.groupby(["gender", "age"]).y.agg(["sum", "size"]).reset_index()
    prev = prev.merge(obs_prop, on=["gender", "age"], how="left")
    prev["Observed"] = prev["sum"] / prev["size"]
    prev["Sex"] = prev.gender.map({"M": "Boys", "F": "Girls"})
    show = prev[["Sex", "age", "Observed", "GEE (available data)", "Lower 95%", "Upper 95%", "GEE (complete cases)",
                 "GLMM population-averaged", "GLMM typical child (b = 0)"]].rename(columns={"age": "Age"})
    R.table("prevalence", show, "Prevalence of obesity by age and sex: observed and model-based",
            {c: (lambda v: f"{100 * v:.1f}%") for c in show.columns[2:]})
    for sex in ("M", "F"):
        for ag in (6, 12, 18):
            r = prev[(prev.gender == sex) & (prev.age == ag)].iloc[0]
            R.scalar(f"prev_{sex}_{ag}", 100 * r["GEE (available data)"], "{:.1f}")
            R.scalar(f"cond_{sex}_{ag}", 100 * r["GLMM typical child (b = 0)"], "{:.1f}")
            R.scalar(f"prevcc_{sex}_{ag}", 100 * r["GEE (complete cases)"], "{:.1f}")

    fig, axes = plots.figure(6.6, 3.2, ncols=2, sharey=True)
    for ax, sex, name in zip(axes, ["M", "F"], ["Boys", "Girls"]):
        s = prev[prev.gender == sex]
        k, n = s["sum"].to_numpy(), s["size"].to_numpy()
        wl = np.array([S.wilson(int(kk), int(nn)) for kk, nn in zip(k, n)])
        ax.errorbar(s.age, s.Observed, yerr=[s.Observed - wl[:, 0], wl[:, 1] - s.Observed], fmt="o", color=plots.NEUTRAL,
                    markersize=4, capsize=2, label="Observed (95% CI)")
        ax.plot(s.age, s["GEE (available data)"], color=plots.SERIES[0], linewidth=1.8, label="GEE, marginal")
        ax.plot(s.age, s["GLMM population-averaged"], color=plots.SERIES[2], linewidth=1.4, linestyle="--", label="GLMM, population-averaged")
        ax.plot(s.age, s["GLMM typical child (b = 0)"], color=plots.SERIES[1], linewidth=1.8, label="GLMM, typical child")
        ax.set_title(name, loc="left")
        ax.set_xlabel("Age (years)")
        ax.yaxis.set_major_formatter(__import__("matplotlib.ticker", fromlist=["PercentFormatter"]).PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Proportion obese")
    axes[0].legend(fontsize=7, loc="upper left")
    R.figure("prevalence", plots.save(fig, root / "reports/figures/prevalence"))

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.scalar("glmm_loglik", glmm.loglik, "{:.1f}")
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
