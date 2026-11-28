"""Motor insurance pricing: frequency-severity GLM, Tweedie GLM and Tweedie/Poisson gradient boosting (de Jong & Heller car data).

    python -m p035.pipeline --config config.yaml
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
from . import pricing as Pr

FEATS = ["veh_value_c", "veh_body_g", "veh_age", "gender", "area", "agecat"]


def lgb_frame(d, cats=None):
    X = d[FEATS].copy()
    for c in ["veh_body_g", "gender", "area"]:
        X[c] = pd.Categorical(X[c], categories=cats[c] if cats else sorted(X[c].unique()))
    return X


def poisson_deviance(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.mean(t - (y - mu)))


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = Pr.prepare(read_rd(cfg["data"]["source"], root / "data"))
    R.scalar("n", len(d), "{:,}")
    R.scalar("exposure", d.exposure.sum(), "{:,.0f}")
    R.scalar("n_claims", int(d.numclaims.sum()), "{:,}")
    R.scalar("freq", d.numclaims.sum() / d.exposure.sum(), "{:.3f}")
    R.scalar("mean_sev", d.claimcst0.sum() / d.numclaims.sum(), "{:,.0f}")
    R.scalar("loss_cost", d.claimcst0.sum() / d.exposure.sum(), "{:,.0f}")
    R.scalar("pct_claim", 100 * d.clm.mean(), "{:.1f}")
    R.scalar("sev_p99", d.claimcst0[d.claimcst0 > 0].quantile(0.99), "{:,.0f}")
    R.scalar("sev_max", d.claimcst0.max(), "{:,.0f}")

    test = rng.random(len(d)) < a["test_fraction"]
    tr, te = d[~test].reset_index(drop=True), d[test].reset_index(drop=True)
    R.scalar("n_train", len(tr), "{:,}")
    R.scalar("n_test", len(te), "{:,}")

    # ---- GLMs
    Xtr, lv = Pr.glm_design(tr)
    Xte, _ = Pr.glm_design(te, lv)
    fq = Pr.fit_frequency(tr, Xtr)
    sv = Pr.fit_severity(tr, Xtr)
    freq_glm = fq.predict(Xte, offset=np.zeros(len(te)))
    sev_glm = sv.predict(Xte)
    pp_glm = freq_glm * sev_glm
    tw = sm.GLM(tr.claimcst0 / tr.exposure, Xtr, family=sm.families.Tweedie(var_power=a["tweedie_power"], link=sm.families.links.Log()),
                var_weights=tr.exposure).fit()
    pp_tw = tw.predict(Xte)

    # ---- boosting
    cats = {c: sorted(tr[c].unique()) for c in ["veh_body_g", "gender", "area"]}
    Ltr, Lte = lgb_frame(tr, cats), lgb_frame(te, cats)
    with env.timer(timing, "gbm_seconds"):
        gt = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=a["tweedie_power"], random_state=seed, verbose=-1, **a["lightgbm"])
        gt.fit(Ltr, tr.claimcst0 / tr.exposure, sample_weight=tr.exposure)
        pp_gbm = gt.predict(Lte)
        gp = lgb.LGBMRegressor(objective="poisson", random_state=seed, verbose=-1, **a["lightgbm"])
        gp.fit(Ltr, tr.numclaims / tr.exposure, sample_weight=tr.exposure)
        freq_gbm = gp.predict(Lte)
    pp_gbm_fs = freq_gbm * sev_glm

    preds = {"GLM frequency x GLM severity": pp_glm, "Tweedie GLM": pp_tw, "LightGBM Tweedie": pp_gbm, "LightGBM frequency x GLM severity": pp_gbm_fs}
    keys = dict(zip(preds, ["glmfs", "tweglm", "gbm", "gbmfs"]))
    y, w = te.claimcst0.to_numpy(), te.exposure.to_numpy()
    rows = []
    for name, p in preds.items():
        g = Pr.gini(y, p, w)
        boots = []
        for _ in range(a["n_boot"]):
            i = rng.integers(0, len(y), len(y))
            boots.append(Pr.gini(y[i], p[i], w[i]))
        lt = Pr.lift_table(y, p, w)
        rows.append({"Model": name, "Gini": g, "Lower 95%": np.percentile(boots, 2.5), "Upper 95%": np.percentile(boots, 97.5),
                     "Predicted / observed losses": float((p * w).sum() / y.sum()),
                     "Top / bottom decile observed loss cost": float(lt["Observed loss cost"].iloc[-1] / max(lt["Observed loss cost"].iloc[0], 1e-9))})
        R.estimate(f"gini_{keys[name]}", {"estimate": g, "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)}, "{:.3f}")
        R.scalar(f"ae_{keys[name]}", float((p * w).sum() / y.sum()), "{:.2f}")
    T = pd.DataFrame(rows)
    R.table("ranking", T, f"Out-of-sample risk ranking of pure-premium models (test set: {len(te):,} policies)",
            {"Gini": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}", "Predicted / observed losses": "{:.2f}", "Top / bottom decile observed loss cost": "{:.1f}"},
            note="Gini from the exposure-weighted ordered Lorenz curve of claim costs. Bootstrap over policies.")
    # paired Gini difference GBM - GLM
    diffs = []
    for _ in range(a["n_boot"]):
        i = rng.integers(0, len(y), len(y))
        diffs.append(Pr.gini(y[i], pp_gbm[i], w[i]) - Pr.gini(y[i], pp_glm[i], w[i]))
    R.estimate("gini_diff", {"estimate": Pr.gini(y, pp_gbm, w) - Pr.gini(y, pp_glm, w), "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5)}, "{:+.3f}")
    # frequency deviance
    R.scalar("dev_glm", poisson_deviance(te.numclaims, freq_glm * te.exposure), "{:.4f}")
    R.scalar("dev_gbm", poisson_deviance(te.numclaims, freq_gbm * te.exposure), "{:.4f}")
    R.scalar("dev_null", poisson_deviance(te.numclaims, tr.numclaims.sum() / tr.exposure.sum() * te.exposure), "{:.4f}")

    # ---- GLM relativities (frequency)
    rel = []
    for c in fq.params.index[1:]:
        rel.append({"Factor level (vs reference)": c, "Frequency relativity": np.exp(fq.params[c]),
                    "95% CI": f"{np.exp(fq.conf_int().loc[c, 0]):.2f} to {np.exp(fq.conf_int().loc[c, 1]):.2f}", "p": fq.pvalues[c]})
    REL = pd.DataFrame(rel)
    sig = REL[REL.p < 0.05].sort_values("Frequency relativity")
    R.table("relativities", REL[REL.p < 0.05].drop(columns="p"), "Statistically significant frequency relativities from the Poisson GLM (training data)",
            {"Frequency relativity": "{:.2f}"},
            note="References: vehicle value $10,000-15,000, sedan, vehicle age 2, female, area C, driver age category 3. Only levels with p < 0.05 shown.")
    R.scalar("rel_age1", float(np.exp(fq.params.get("agecat=1", np.nan))), "{:.2f}")
    R.scalar("rel_age6", float(np.exp(fq.params.get("agecat=6", np.nan))), "{:.2f}")
    R.scalar("n_sig_rel", len(sig), "{:d}")
    R.scalar("sev_n_sig", int((sv.pvalues[1:] < 0.05).sum()), "{:d}")
    R.scalar("sev_n_par", len(sv.params) - 1, "{:d}")

    # ---- figure: lift charts
    fig, axes = plots.figure(6.4, 2.8, ncols=2)
    for ax, (name, p) in zip(axes, [("GLM frequency x GLM severity", pp_glm), ("LightGBM Tweedie", pp_gbm)]):
        lt = Pr.lift_table(y, p, w)
        xs = np.arange(1, 11)
        ax.bar(xs, lt["Observed loss cost"], color=plots.SERIES[0], width=0.7, label="Observed")
        ax.plot(xs, lt["Predicted loss cost"], color=plots.SERIES[1], marker="o", markersize=3.5, label="Predicted")
        ax.set_title(name, loc="left", fontsize=8)
        ax.set_xlabel("Decile of predicted risk")
        ax.set_xticks(xs)
    axes[0].set_ylabel("Loss cost per policy-year ($)")
    axes[0].legend(fontsize=7, frameon=False)
    R.figure("lift", plots.save(fig, root / "reports/figures/lift"))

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
