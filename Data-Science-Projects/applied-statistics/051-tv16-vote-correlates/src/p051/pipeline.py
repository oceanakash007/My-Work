"""Correlates of the 2016 Trump vote among white CCES respondents: nested models and prediction.

    python -m p051.pipeline --config config.yaml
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
import statsmodels.formula.api as smf
import yaml
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import nested as N

CONT = ["age", "famincr", "lrelig", "pid7na", "ideo", "lcograc", "lemprac"]
LABEL = {"age": "Age", "female": "Woman", "collegeed": "College degree", "famincr": "Household income", "lrelig": "Religiosity",
         "pid7na": "Partisanship (Republican)", "ideo": "Ideology (conservative)", "lcograc": "Cognitive racism (latent)",
         "lemprac": "Empathetic racism (latent)"}
BLOCKS = [("Demographics", "age + female + collegeed + famincr"), ("+ Religiosity", "lrelig"), ("+ Partisanship and ideology", "pid7na + ideo"),
          ("+ Racial attitudes", "lcograc + lemprac")]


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
    R.scalar("n_all", len(d), "{:,d}")
    R.scalar("pct_vote_missing", 100 * d.votetrump.isna().mean(), "{:.0f}")
    w = d[(d.racef == a["race"]) & d.votetrump.notna()].copy()
    R.scalar("n_white_voters", len(w), "{:,d}")
    vars_ = ["age", "female", "collegeed", "famincr", "lrelig", "pid7na", "ideo", "lcograc", "lemprac"]
    miss_att = w[["lcograc", "lemprac"]].isna().any(axis=1)
    R.scalar("pct_missing_attitudes", 100 * miss_att.mean(), "{:.0f}")
    R.scalar("pct_missing_income", 100 * w.famincr.isna().mean(), "{:.0f}")
    R.scalar("pct_missing_pid", 100 * w.pid7na.isna().mean(), "{:.0f}")
    R.scalar("pct_missing_ideo", 100 * w.ideo.isna().mean(), "{:.0f}")
    df = w.dropna(subset=vars_).copy()
    R.scalar("trump_share_excluded", 100 * w.loc[~w.index.isin(df.index), "votetrump"].mean(), "{:.0f}")
    R.scalar("n_analysis", len(df), "{:,d}")
    R.scalar("trump_share", 100 * df.votetrump.mean(), "{:.0f}")
    R.scalar("n_states", df.state.nunique(), "{:d}")
    raw_sd = {v: df[v].std() for v in CONT}
    for v in CONT:
        df[v] = (df[v] - df[v].mean()) / df[v].std()
    df["y"] = df.votetrump.astype(int)

    # ---- nested models with state fixed effects
    rows, fits, rhs = [], {}, "C(state)"
    prev = None
    with env.timer(timing, "fit_seconds"):
        for name, block in BLOCKS:
            rhs = rhs + " + " + block
            f = "y ~ " + rhs
            fit = smf.logit(f, df).fit(disp=0, maxiter=300)
            cv = N.cv_logit(df, f, "y", a["n_folds"], seed)
            fits[name] = (fit, cv)
            rows.append({"Model": name, "Parameters": int(fit.df_model) + 1, "McFadden R2": fit.prsquared, "CV AUC": cv["auc"], "CV log loss": cv["logloss"],
                         "AIC": fit.aic})
        # gradient boosting with all predictors
        X = df[vars_].copy()
        X["state"] = df.state.astype("category")
        p = np.zeros(len(df))
        for tr, te in StratifiedKFold(a["n_folds"], shuffle=True, random_state=seed).split(X, df.y):
            m = lgb.LGBMClassifier(random_state=seed, **a["lightgbm"]).fit(X.iloc[tr], df.y.iloc[tr])
            p[te] = m.predict_proba(X.iloc[te])[:, 1]
        rows.append({"Model": "LightGBM (all predictors)", "Parameters": np.nan, "McFadden R2": np.nan, "CV AUC": roc_auc_score(df.y, p),
                     "CV log loss": log_loss(df.y, p), "AIC": np.nan})
    T = pd.DataFrame(rows)
    R.table("nested", T, f"Nested logistic models of reported Trump vote among white respondents (n = {len(df):,}; all include state fixed effects)",
            {"Parameters": "{:.0f}", "McFadden R2": "{:.3f}", "CV AUC": "{:.3f}", "CV log loss": "{:.3f}", "AIC": "{:,.0f}"},
            note=f"Cross-validated (CV) metrics from {a['n_folds']}-fold stratified cross-validation. Each block adds variables to the previous model.")
    keys = ["demo", "relig", "party", "race"]
    for (name, _), k in zip(BLOCKS, keys):
        R.scalar(f"auc_{k}", fits[name][1]["auc"], "{:.3f}")
        R.scalar(f"rtwo_{k}", fits[name][0].prsquared, "{:.3f}")
    R.scalar("auc_gbm", T.iloc[-1]["CV AUC"], "{:.3f}")
    # bootstrap the AUC gain of racial attitudes over partisanship model (OOF predictions fixed)
    y = df.y.to_numpy()
    pa, pb = fits["+ Partisanship and ideology"][1]["pred"], fits["+ Racial attitudes"][1]["pred"]
    pd_ = fits["Demographics"][1]["pred"]
    bs, bs2 = [], []
    for _ in range(a["n_boot"]):
        i = rng.integers(0, len(y), len(y))
        bs.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
        bs2.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], p[i]))
    R.estimate("dauc_race", {"estimate": roc_auc_score(y, pb) - roc_auc_score(y, pa), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.3f}")
    R.estimate("dauc_logit_gbm", {"estimate": roc_auc_score(y, pb) - roc_auc_score(y, p), "ci_low": np.percentile(bs2, 2.5), "ci_high": np.percentile(bs2, 97.5)}, "{:+.3f}")

    # racial attitudes model without partisanship (to show overlap)
    f_np = "y ~ C(state) + age + female + collegeed + famincr + lrelig + lcograc + lemprac"
    R.scalar("auc_race_nopid", N.cv_logit(df, f_np, "y", a["n_folds"], seed)["auc"], "{:.3f}")

    # ---- full model: odds ratios and AMEs
    full = fits["+ Racial attitudes"][0]
    ci = full.conf_int()
    orow = []
    for v in vars_:
        ame = N.ame_binary(full, df, v) if v in ("female", "collegeed") else N.ame_sd(full, df, v)
        orow.append({"Predictor": LABEL[v], "Unit": "yes vs no" if v in ("female", "collegeed") else f"1 SD ({raw_sd[v]:.2f})",
                     "Odds ratio": np.exp(full.params[v]), "95% CI": f"{np.exp(ci.loc[v, 0]):.2f}-{np.exp(ci.loc[v, 1]):.2f}",
                     "AME (pp)": 100 * ame, "var": v})
    O = pd.DataFrame(orow)
    R.table("effects", O.drop(columns="var"), "Odds ratios and average marginal effects (AME, percentage points) from the full model",
            {"Odds ratio": "{:.2f}", "AME (pp)": "{:+.1f}"}, note="Continuous predictors standardised; SDs on the original scales in parentheses. State fixed effects included.")
    for _, r in O.iterrows():
        R.scalar(f"or_{r['var']}", r["Odds ratio"], "{:.2f}")
        R.scalar(f"ame_{r['var']}", r["AME (pp)"], "{:+.1f}")
    # attenuation of the college gap across models
    for (name, _), k in zip(BLOCKS, keys):
        fit = fits[name][0]
        R.scalar(f"orcol_{k}", np.exp(fit.params["collegeed"]), "{:.2f}")
        R.scalar(f"amecol_{k}", 100 * N.ame_binary(fit, df, "collegeed"), "{:+.1f}")
    R.scalar("raw_college_gap", 100 * (df[df.collegeed == 1].y.mean() - df[df.collegeed == 0].y.mean()), "{:+.0f}")

    # ---- figure: (a) AMEs from full model; (b) college gap across models
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    Os = O.iloc[::-1]
    yy = np.arange(len(Os))
    axs[0].barh(yy, Os["AME (pp)"], color=[plots.SERIES[1] if v in ("lcograc", "lemprac") else plots.SERIES[0] for v in Os["var"]], height=0.6)
    axs[0].axvline(0, color=plots.MUTED, linewidth=0.8)
    axs[0].set_yticks(yy, Os.Predictor, fontsize=6.5)
    axs[0].set_xlabel("Average marginal effect (percentage points)")
    cg = [100 * N.ame_binary(fits[n][0], df, "collegeed") for n, _ in BLOCKS]
    axs[1].plot(range(len(BLOCKS)), cg, marker="o", color=plots.SERIES[0])
    axs[1].axhline(0, color=plots.MUTED, linewidth=0.8)
    axs[1].set_xticks(range(len(BLOCKS)), ["Demo-\ngraphics", "+ Religio-\nsity", "+ Party,\nideology", "+ Racial\nattitudes"], fontsize=6.5)
    axs[1].set_ylabel("College-degree AME (pp)")
    fig.tight_layout()
    R.figure("effects", plots.save(fig, root / "reports/figures/effects"))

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
