"""Experience rating with longitudinal claims: how much does claim history improve next-period prediction?

    python -m p037.pipeline --config config.yaml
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
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import credibility as C


def design(d):
    X = pd.get_dummies(d[["agecat", "valuecat"]].astype(str), drop_first=True, dtype=float)
    X.insert(0, "const", 1.0)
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

    d = read_rd(cfg["data"]["source"], root / "data").sort_values(["policyID", "period"]).reset_index(drop=True)
    R.scalar("n_pol", d.policyID.nunique(), "{:,}")
    R.scalar("n_rec", len(d), "{:,}")
    R.scalar("mean_claims", d.numclaims.mean(), "{:.3f}")
    R.scalar("pct_any", 100 * (d.numclaims > 0).mean(), "{:.1f}")
    R.scalar("max_claims", int(d.numclaims.max()), "{:d}")
    w = d.pivot(index="policyID", columns="period", values="numclaims")
    R.scalar("corr12", w[1].corr(w[2]), "{:.2f}")
    R.scalar("corr23", w[2].corr(w[3]), "{:.2f}")
    R.scalar("disp", d.numclaims.var() / d.numclaims.mean(), "{:.1f}")
    rank_corr = stats.spearmanr(w[1] + w[2], w[3])[0]
    R.scalar("spearman", rank_corr, "{:.2f}")

    tr, te = d[d.period <= 2].reset_index(drop=True), d[d.period == 3].reset_index(drop=True)
    X = design(d)
    Xtr, Xte = X.loc[d.period <= 2].reset_index(drop=True), X.loc[d.period == 3].reset_index(drop=True)
    glm = sm.GLM(tr.numclaims, Xtr, family=sm.families.Poisson()).fit()
    mu_tr = glm.predict(Xtr)
    mu3 = glm.predict(Xte).to_numpy()
    past = tr.assign(mu=mu_tr).groupby("policyID").agg(n=("numclaims", "sum"), mu=("mu", "sum"))
    past = past.loc[te.policyID]
    n12, mu12 = past.n.to_numpy(), past.mu.to_numpy()
    k = C.fit_shape(n12, mu12)
    R.scalar("k", k, "{:.3f}")
    R.scalar("cv_frailty", 1 / np.sqrt(k), "{:.2f}")
    # implied credibility weight on own experience for a typical policy
    Ztyp = np.median(mu12 / (mu12 + k))
    R.scalar("z_typ", Ztyp, "{:.2f}")

    y = te.numclaims.to_numpy()
    preds = {"Overall mean": np.full(len(y), tr.numclaims.mean()), "Rating factors only (Poisson GLM)": mu3,
             "Past claims only (mean of periods 1-2)": np.maximum((n12) / 2, 1e-3),
             "Credibility: rating factors + claim history": C.posterior_mean(mu3, n12, mu12, k)}
    rows = []
    for name, p in preds.items():
        if name.startswith("Credibility"):
            ls = C.nb_logpmf_predictive(y, mu3, n12, mu12, k)
        else:
            ls = stats.poisson.logpmf(y, p)
        rows.append({"Predictor": name, "Poisson deviance": C.poisson_deviance(y, p), "Mean log score": float(np.mean(ls)),
                     "Gini": C.gini(y, p), "Share of period-3 claims in top 10%": float(y[np.argsort(-p)[: len(y) // 10]].sum() / y.sum())})
    T = pd.DataFrame(rows)
    R.table("prediction", T, f"Predicting period-3 claim counts for {len(y):,} policies",
            {"Poisson deviance": "{:.4f}", "Mean log score": "{:.4f}", "Gini": "{:.3f}", "Share of period-3 claims in top 10%": lambda v: f"{100 * v:.0f}%"},
            note="Log score: Poisson predictive except for credibility, which uses the negative binomial posterior predictive.")
    keys = ["mean", "glm", "past", "cred"]
    for k_, r in zip(keys, T.itertuples()):
        R.scalar(f"dev_{k_}", r[2], "{:.4f}")
        R.scalar(f"ls_{k_}", r[3], "{:.4f}")
        R.scalar(f"gini_{k_}", r[4], "{:.3f}")
        R.scalar(f"top_{k_}", 100 * r[5], "{:.0f}")
    # bootstrap Gini difference credibility - GLM
    gd = []
    for _ in range(a["n_boot"]):
        i = rng.integers(0, len(y), len(y))
        gd.append(C.gini(y[i], preds["Credibility: rating factors + claim history"][i]) - C.gini(y[i], mu3[i]))
    R.estimate("gini_gain", {"estimate": T.Gini.iloc[3] - T.Gini.iloc[1], "ci_low": np.percentile(gd, 2.5), "ci_high": np.percentile(gd, 97.5)}, "{:.3f}")

    # bonus-malus style table: posterior factor by past claims for a typical policy
    mu_typ = float(np.median(mu12))
    bm = pd.DataFrame({"Claims in periods 1-2": [0, 1, 2, 3, 5]})
    bm["Premium factor (credibility)"] = (k + bm.iloc[:, 0]) / (k + mu_typ)
    bm["Observed period-3 frequency / expected"] = [float(y[n12 == c].sum() / mu3[n12 == c].sum()) if (n12 == c).sum() > 30 else np.nan for c in bm.iloc[:, 0]]
    bm["Policies"] = [int((n12 == c).sum()) for c in bm.iloc[:, 0]]
    R.table("bonus_malus", bm, f"Experience-rating factors for a policy with median expected claims ({mu_typ:.2f} over two periods)",
            {"Premium factor (credibility)": "{:.2f}", "Observed period-3 frequency / expected": lambda v: "" if pd.isna(v) else f"{v:.2f}", "Policies": "{:,}"})
    R.scalar("bm0", bm.iloc[0, 1], "{:.2f}")
    R.scalar("bm1", bm.iloc[1, 1], "{:.2f}")
    R.scalar("bm2", bm.iloc[2, 1], "{:.2f}")
    R.scalar("obs0", bm.iloc[0, 2], "{:.2f}")
    R.scalar("obs1", bm.iloc[1, 2], "{:.2f}")
    R.scalar("pct_claimfree", 100 * np.mean(n12 == 0), "{:.0f}")

    # GLM coefficients
    R.scalar("agecat1_rr", float(np.exp(glm.params.get("agecat_1", np.nan))) if "agecat_1" in glm.params else float("nan"), "{:.2f}")

    # ---- figure: calibration by past claims
    fig, ax = plots.figure(5.4, 2.9)
    grp = np.minimum(n12, 5)
    labels = ["0", "1", "2", "3", "4", "5+"]
    obs = [y[grp == g].mean() for g in range(6)]
    pg = [mu3[grp == g].mean() for g in range(6)]
    pc = [preds["Credibility: rating factors + claim history"][grp == g].mean() for g in range(6)]
    xs = np.arange(6)
    ax.bar(xs, obs, 0.6, color=plots.NEUTRAL, alpha=0.5, label="Observed")
    ax.plot(xs, pg, marker="s", color=plots.SERIES[1], label="Rating factors only")
    ax.plot(xs, pc, marker="o", color=plots.SERIES[0], label="Credibility")
    ax.set_yscale("log")
    plots.log_axis(ax, "y")
    ax.set_xticks(xs, labels)
    ax.set_xlabel("Claims in periods 1-2")
    ax.set_ylabel("Mean claims in period 3 (log scale)")
    ax.legend(fontsize=7, frameon=False)
    R.figure("calibration", plots.save(fig, root / "reports/figures/calibration"))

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
