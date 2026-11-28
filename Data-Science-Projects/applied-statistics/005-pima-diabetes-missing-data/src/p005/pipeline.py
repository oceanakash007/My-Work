"""Missing data in the Pima diabetes data: mechanism, coefficients, prediction, and a simulation study.

    python -m p005.pipeline --config config.yaml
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
from matplotlib.ticker import MaxNLocator, PercentFormatter
from sklearn.model_selection import RepeatedStratifiedKFold

from dsr import env, plots, report, stats as S
from dsr.fetch import fetch
from . import methods as M


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    rng = env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = M.load(fetch(cfg["data"]["source"], root / "data"))
    dn = M.with_nan(d)
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_cases", int(d.diabetes.sum()), "{:,}")
    R.scalar("n_complete", int(dn.dropna().shape[0]), "{:,}")
    R.scalar("pct_incomplete", 100 * dn.isna().any(axis=1).mean(), "{:.1f}")
    R.scalar("prev_all", 100 * d.diabetes.mean(), "{:.1f}")
    R.scalar("prev_complete", 100 * dn.dropna().diabetes.mean(), "{:.1f}")

    miss = pd.DataFrame([{"Variable": M.LABELS[c].split(" (")[0], "Missing (zero) n": int(dn[c].isna().sum()),
                          "Missing %": 100 * dn[c].isna().mean(),
                          "Missing % if diabetes": 100 * dn.loc[d.diabetes == 1, c].isna().mean(),
                          "Missing % if no diabetes": 100 * dn.loc[d.diabetes == 0, c].isna().mean()}
                         for c in M.ZERO_MEANS_MISSING])
    R.table("missingness", miss, "Recorded zeros treated as missing, overall and by diabetes status",
            {"Missing %": "{:.1f}", "Missing % if diabetes": "{:.1f}", "Missing % if no diabetes": "{:.1f}"})
    R.scalar("insulin_missing_pct", 100 * dn.insulin.isna().mean(), "{:.1f}")
    R.scalar("skin_missing_pct", 100 * dn.skin.isna().mean(), "{:.1f}")

    # ---- missingness mechanism: does missing insulin depend on observed data and on the outcome?
    obs = dn.dropna(subset=["glucose", "bmi"])
    Xm = M.scaled(obs[["pregnancies", "glucose", "bmi", "pedigree", "age"]]).assign(diabetes=obs.diabetes)
    fm = M.logit(Xm, obs.insulin.isna().astype(int))
    ci = fm.conf_int()
    mech = pd.DataFrame({"Predictor": [M.LABELS.get(c, "Diabetes") for c in Xm.columns],
                         "OR": np.exp(fm.params[Xm.columns]), "Lower 95%": np.exp(ci.loc[Xm.columns, 0]),
                         "Upper 95%": np.exp(ci.loc[Xm.columns, 1]), "p": fm.pvalues[Xm.columns]})
    R.table("mechanism", mech, "Predictors of missing insulin (logistic regression on observed variables)",
            {"OR": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}", "p": lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"})
    R.estimate("mech_or_diabetes", {"estimate": np.exp(fm.params["diabetes"]), "ci_low": np.exp(ci.loc["diabetes", 0]),
                                    "ci_high": np.exp(ci.loc["diabetes", 1])}, "{:.2f}")
    R.scalar("mech_p_age", fm.pvalues["age"], "{:.3f}")

    # ---- coefficients by strategy (real data)
    coefs = {s: M.fit_strategy(d, s, a["n_imputations"], seed) for s in M.STRATEGIES}
    rows = []
    for c in M.COLS:
        row = {"Predictor": M.LABELS[c]}
        for s in M.STRATEGIES:
            r = coefs[s].set_index("term").loc[c]
            row[M.NAMES[s]] = f"{np.exp(r.coef):.2f} ({np.exp(r.lo):.2f}-{np.exp(r.hi):.2f})"
        rows.append(row)
    R.table("coefficients", pd.DataFrame(rows), "Odds ratios (95% CI) for diabetes under five missing-data strategies",
            note=f"Multiple imputation: {a['n_imputations']} imputations by chained equations including the outcome, pooled with Rubin's rules. "
                 f"Complete cases: n = {dn.dropna().shape[0]}.")
    for s in M.STRATEGIES:
        for c in ("insulin", "skin", "bp", "glucose", "bmi"):
            r = coefs[s].set_index("term").loc[c]
            R.estimate(f"or_{c}_{s}", {"estimate": np.exp(r.coef), "ci_low": np.exp(r.lo), "ci_high": np.exp(r.hi)}, "{:.2f}")
    width = {s: float(np.mean((coefs[s].hi - coefs[s].lo))) for s in M.STRATEGIES}
    R.scalar("width_ratio_cc_mi", width["complete"] / width["mi"], "{:.2f}")

    fig, axes = plots.figure(7.0, 5.6, ncols=4, nrows=2, sharey=True, gridspec_kw={"hspace": 0.45, "wspace": 0.12})
    for ax, c in zip(axes.ravel(), M.COLS):
        for j, s in enumerate(M.STRATEGIES):
            r = coefs[s].set_index("term").loc[c]
            ax.errorbar(np.exp(r.coef), j, xerr=[[np.exp(r.coef) - np.exp(r.lo)], [np.exp(r.hi) - np.exp(r.coef)]],
                        fmt="o", color=plots.SERIES[j], ecolor=plots.SERIES[j], markersize=3.5, capsize=2, elinewidth=0.9)
        ax.axvline(1, color=plots.MUTED, linestyle=":", linewidth=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.set_title(M.LABELS[c].replace(" (", "\n("), loc="left", fontsize=7.5)
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_yticks(range(len(M.STRATEGIES)), [M.NAMES[s] for s in M.STRATEGIES])
    axes[1, 0].set_yticks(range(len(M.STRATEGIES)), [M.NAMES[s] for s in M.STRATEGIES])
    for ax in axes[1]:
        ax.set_xlabel("Odds ratio")
    R.figure("coefficients", plots.save(fig, root / "reports/figures/coefficients"))

    # ---- predictive performance, repeated cross-validation (all 768 women)
    strategies_pred = ["zeros", "mean", "indicator", "mi"]
    cv = RepeatedStratifiedKFold(n_splits=a["cv_folds"], n_repeats=a["cv_repeats"], random_state=seed)
    per_rep = {s: [] for s in strategies_pred}
    preds = {s: np.zeros(len(d)) for s in strategies_pred}
    with env.timer(timing, "cv_seconds"):
        for k, (tr, te) in enumerate(cv.split(d, d.diabetes)):
            for s in strategies_pred:
                preds[s][te] = M.predict_strategy(d.iloc[tr], d.iloc[te], s, a["n_imputations_pred"], seed + k)
            if (k + 1) % a["cv_folds"] == 0:
                y = d.diabetes.to_numpy()
                for s in strategies_pred:
                    p = preds[s]
                    per_rep[s].append({"auc": S.auc(y, p), "brier": S.brier(y, p), "slope": S.calibration(y, p)["slope"],
                                       "ece": S.expected_calibration_error(y, p)})
    prow = []
    for s in strategies_pred:
        df_ = pd.DataFrame(per_rep[s])
        prow.append({"Strategy": M.NAMES[s], "AUC": df_.auc.mean(), "AUC range": f"{df_.auc.min():.3f}-{df_.auc.max():.3f}",
                     "Brier": df_.brier.mean(), "Calibration slope": df_.slope.mean(), "ECE": df_.ece.mean()})
        R.scalar(f"auc_{s}", df_.auc.mean(), "{:.3f}")
        R.scalar(f"slope_{s}", df_.slope.mean(), "{:.2f}")
    R.table("prediction", pd.DataFrame(prow),
            f"Cross-validated predictive performance ({a['cv_repeats']} repeats of {a['cv_folds']}-fold CV; means over repeats)",
            {"AUC": "{:.3f}", "Brier": "{:.4f}", "Calibration slope": "{:.2f}", "ECE": "{:.3f}"},
            note="Imputation models inside each fold were fitted on training folds only and never used the outcome.")
    diffs = np.array([r["auc"] for r in per_rep["mi"]]) - np.array([r["auc"] for r in per_rep["zeros"]])
    R.scalar("auc_diff_mi_zeros_mean", diffs.mean(), "{:.4f}")
    R.scalar("auc_diff_mi_zeros_min", diffs.min(), "{:.4f}")
    R.scalar("auc_diff_mi_zeros_max", diffs.max(), "{:.4f}")

    # ---- simulation study: impose realistic missingness on the complete cases
    cc = dn.dropna().reset_index(drop=True)
    full = M.fit_strategy(cc, "zeros").set_index("term")           # no missing values: every strategy equals this
    # Missingness model for insulin estimated on the real data (fm), applied to the complete cases.
    Xsim = M.scaled(cc[["pregnancies", "glucose", "bmi", "pedigree", "age"]]).assign(diabetes=cc.diabetes)
    p_ins = np.asarray(fm.predict(sm.add_constant(Xsim, has_constant="add")))
    p_skin_given_ins = float(dn.loc[dn.insulin.isna(), "skin"].isna().mean())
    p_bp = float(dn.bp.isna().mean())
    sim_rows = []
    with env.timer(timing, "simulation_seconds"):
        for rep in range(a["sim_reps"]):
            # Plasmode design: draw a new sample from the complete-case "population", then impose missingness.
            idx = rng.integers(0, len(cc), len(cc))
            dd = cc.iloc[idx].reset_index(drop=True)
            m_ins = rng.random(len(dd)) < p_ins[idx]
            m_skin = m_ins & (rng.random(len(dd)) < p_skin_given_ins)
            m_bp = rng.random(len(dd)) < p_bp
            dd.loc[m_ins, "insulin"] = 0
            dd.loc[m_skin, "skin"] = 0
            dd.loc[m_bp, "bp"] = 0
            for s in M.STRATEGIES:
                try:
                    est = M.fit_strategy(dd, s, a["sim_imputations"], seed + rep).set_index("term")
                except Exception:
                    continue
                for c in M.COLS:
                    sim_rows.append({"rep": rep, "strategy": s, "term": c, "coef": est.loc[c, "coef"],
                                     "cover": est.loc[c, "lo"] <= full.loc[c, "coef"] <= est.loc[c, "hi"],
                                     "width": est.loc[c, "hi"] - est.loc[c, "lo"]})
    sim = pd.DataFrame(sim_rows)
    sim["bias"] = sim.coef - sim.term.map(full.coef)
    summ = sim.groupby(["strategy", "term"]).agg(bias=("bias", "mean"), rmse=("bias", lambda b: np.sqrt(np.mean(b ** 2))),
                                                cover=("cover", "mean"), width=("width", "mean")).reset_index()
    R.scalar("sim_missing_insulin_pct", 100 * p_ins.mean(), "{:.1f}")
    srow = []
    for s in M.STRATEGIES:
        for c in ("insulin", "skin", "glucose", "bmi"):
            r = summ[(summ.strategy == s) & (summ.term == c)].iloc[0]
            srow.append({"Strategy": M.NAMES[s], "Coefficient": M.LABELS[c], "Bias": r.bias, "RMSE": r.rmse,
                         "Coverage": r.cover, "CI width": r.width})
            R.scalar(f"sim_cover_{c}_{s}", 100 * r.cover, "{:.0f}")
            R.scalar(f"sim_bias_{c}_{s}", r.bias, "{:+.3f}")
    R.table("simulation", pd.DataFrame(srow),
            f"Simulation study ({a['sim_reps']} replications): bias, RMSE and 95% CI coverage of log-odds coefficients",
            {"Bias": "{:+.3f}", "RMSE": "{:.3f}", "Coverage": lambda v: f"{100 * v:.0f}%", "CI width": "{:.3f}"},
            note="Plasmode design: each replication resamples the 392 complete cases with replacement and then imposes missingness; "
                 "the estimand is the coefficient in the full 392-woman population. Missingness of insulin "
                 "follows the logistic model estimated on the real data (depends on observed variables and on diabetes); "
                 "skinfold is missing with insulin as observed; blood pressure is missing completely at random.")
    R.scalar("sim_reps", a["sim_reps"], "{:d}")

    fig, ax = plots.figure(6.0, 3.4)
    agg = summ[summ.term.isin(["insulin", "skin", "glucose", "bmi"])]
    x = np.arange(4)
    for j, s in enumerate(M.STRATEGIES):
        vals = [agg[(agg.strategy == s) & (agg.term == c)].cover.iloc[0] for c in ("insulin", "skin", "glucose", "bmi")]
        ax.bar(x + (j - 2) * 0.16, vals, 0.15, color=plots.SERIES[j], label=M.NAMES[s])
    ax.axhline(0.95, color=plots.MUTED, linestyle=":", linewidth=0.9)
    ax.set_xticks(x, ["Insulin", "Skinfold", "Glucose", "BMI"])
    ax.set_ylabel("Coverage of 95% CI")
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.legend(ncols=3, loc="upper center", fontsize=7)
    ax.grid(axis="x", visible=False)
    R.figure("simulation_coverage", plots.save(fig, root / "reports/figures/simulation_coverage"))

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
