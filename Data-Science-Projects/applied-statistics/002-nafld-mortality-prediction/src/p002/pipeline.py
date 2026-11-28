"""Full analysis for project 002.

    python -m p002.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.model_selection import GroupShuffleSplit

from dsr import env, plots, report
from . import analysis as A, data

MODELS = ["M0: age, sex", "M1: + BMI, HDL, comorbidities", "M2: + NAFLD", "Random survival forest (M2 inputs)"]
SLUG = {MODELS[0]: "m0", MODELS[1]: "m1", MODELS[2]: "m2", MODELS[3]: "rsf"}


def run(config_path="config.yaml", project_dir="."):
    import warnings
    from lifelines.exceptions import ConvergenceWarning
    warnings.simplefilter("error", ConvergenceWarning)      # a non-converged fit must never reach the results
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    H = a["horizon_days"]

    subjects, labs, events = data.load(cfg, root / "data")
    q = data.quality_checks(labs)
    R.scalar("chol_equals_hdl_pct", 100 * q["chol_equals_hdl_share"], "{:.1f}")
    R.scalar("chol_hdl_pairs", q["chol_hdl_pairs"], "{:,}")
    R.scalar("sbp_implausible", q["sbp_implausible"], "{:,}")
    R.scalar("sbp_records", q["sbp_records"], "{:,}")
    c = data.build_cohort(subjects, labs, events, cfg)
    R.table("table1", data.table_one(c), "Baseline characteristics of people with NAFLD and their matched controls")
    for k, v in {"n": len(c), "n_nafld": int(c.nafld.sum()), "n_controls": int((1 - c.nafld).sum()),
                 "n_sets": c.matched_set.nunique(), "deaths": int(c.event.sum())}.items():
        R.scalar(k, v, "{:,}")
    R.scalar("bmi_missing_pct", 100 * c.bmi.isna().mean(), "{:.1f}")
    R.scalar("hdl_missing_pct", 100 * c.hdl.isna().mean(), "{:.1f}")
    R.scalar("median_fu_years", c.time.median() / 365.25, "{:.1f}")

    # ---- association: matched Cox, multiple imputation
    with env.timer(timing, "association_seconds"):
        hr = A.matched_hazard_ratios(c, a["n_imputations"], seed)
    R.table("hazard_ratios", hr, f"Hazard ratio of death for NAFLD versus matched controls, stratified by matched set "
            f"and pooled over {a['n_imputations']} imputations", {"Hazard ratio": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"})
    for i, key in enumerate(["hr_matched", "hr_bmi", "hr_full"]):
        r = hr.iloc[i]
        R.estimate(key, {"estimate": r["Hazard ratio"], "ci_low": r["Lower 95%"], "ci_high": r["Upper 95%"]}, "{:.2f}")
    lr = logrank_test(c.time[c.nafld == 1], c.time[c.nafld == 0], c.event[c.nafld == 1], c.event[c.nafld == 0])
    R.scalar("logrank_p", lr.p_value, "{:.1e}")
    risk_n = A.km_risk(c.time[c.nafld == 1], c.event[c.nafld == 1], H)
    risk_c = A.km_risk(c.time[c.nafld == 0], c.event[c.nafld == 0], H)
    R.scalar("km10_nafld", 100 * risk_n, "{:.1f}")
    R.scalar("km10_control", 100 * risk_c, "{:.1f}")

    # ---- prediction: split by matched set, imputer fitted on training data without outcomes
    split = GroupShuffleSplit(1, test_size=a["test_fraction"], random_state=seed)
    tr_idx, te_idx = next(split.split(c, groups=c.matched_set))
    train, test = c.iloc[tr_idx].reset_index(drop=True), c.iloc[te_idx].reset_index(drop=True)
    train_i, test_i = A.impute(train, [test], seed, use_outcome=False)
    R.scalar("n_train", len(train), "{:,}")
    R.scalar("n_test", len(test), "{:,}")
    R.scalar("deaths_test", int(test.event.sum()), "{:,}")

    with env.timer(timing, "fit_seconds"):
        fitted = {MODELS[0]: A.CoxModel("M0").fit(train_i), MODELS[1]: A.CoxModel("M1").fit(train_i),
                  MODELS[2]: A.CoxModel("M2").fit(train_i)}
        rsf = A.ForestModel(seed, **a["rsf"]).fit(train_i)
        rsf.horizon = H
        fitted[MODELS[3]] = rsf
    pred = {n: (m.risk(test_i, H), m.lp(test_i)) for n, m in fitted.items()}
    point = {n: A.measures(train_i, test_i, *pred[n], H) for n in MODELS}

    groups = test["matched_set"].values
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    boot = []
    with env.timer(timing, "bootstrap_seconds"):
        for _ in range(a["n_boot"]):
            idx = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
            d = test_i.iloc[idx].reset_index(drop=True)
            try:
                boot.append({f"{n}|{k}": v for n in MODELS
                             for k, v in A.measures(train_i, d, pred[n][0][idx], pred[n][1][idx], H).items()})
            except (ValueError, ZeroDivisionError):
                continue
    B = pd.DataFrame(boot)
    R.scalar("n_boot_ok", len(B), "{:d}")

    labels = [("harrell_c", "Harrell C"), ("uno_c", "Uno C (10 y)"), ("auc_t", "AUC (10 y)"),
              ("brier_t", "Brier (10 y)"), ("oe_ratio", "O/E (10 y)"), ("cal_slope", "Calibration slope")]
    rows = []
    for n in MODELS:
        row = {"Model": n}
        for k, lab in labels:
            lo, hi = np.percentile(B[f"{n}|{k}"], [2.5, 97.5])
            row[lab] = f"{point[n][k]:.3f} ({lo:.3f}-{hi:.3f})"
            R.estimate(f"{SLUG[n]}_{k}", {"estimate": point[n][k], "ci_low": lo, "ci_high": hi})
        rows.append(row)
    perf = pd.DataFrame(rows)
    note = (f"Test set of {len(test):,} people ({int(test.event.sum())} deaths), disjoint matched sets from training. "
            f"Intervals from {len(B)} cluster-bootstrap resamples of matched sets.")
    R.table("discrimination", perf[["Model", "Harrell C", "Uno C (10 y)", "AUC (10 y)"]],
            "Discrimination for 10-year mortality on the held-out test set (95% intervals)", note=note)
    R.table("calibration_table", perf[["Model", "Brier (10 y)", "O/E (10 y)", "Calibration slope"]],
            "Overall accuracy and calibration for 10-year mortality on the held-out test set (95% intervals)", note=note)

    comps = [("m1_vs_m0", MODELS[1], MODELS[0]), ("m2_vs_m1", MODELS[2], MODELS[1]), ("rsf_vs_m2", MODELS[3], MODELS[2])]
    crow = []
    for key, x, y in comps:
        for k, lab in [("uno_c", "Uno C"), ("brier_t", "Brier")]:
            d = B[f"{x}|{k}"] - B[f"{y}|{k}"]
            est = point[x][k] - point[y][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            R.estimate(f"d_{key}_{k}", {"estimate": est, "ci_low": lo, "ci_high": hi})
            crow.append({"Comparison": f"{x.split(':')[0]} vs {y.split(':')[0]}", "Measure": lab,
                         "Difference": est, "Lower 95%": lo, "Upper 95%": hi})
    R.table("increments", pd.DataFrame(crow), "Incremental value: paired cluster-bootstrap differences on the test set",
            {"Difference": "{:+.4f}", "Lower 95%": "{:+.4f}", "Upper 95%": "{:+.4f}"},
            note="Positive Uno C differences and negative Brier differences favour the first model.")

    R.scalar("km10_train", 100 * A.km_risk(train.time, train.event, H), "{:.1f}")
    R.scalar("km10_test", 100 * A.km_risk(test.time, test.event, H), "{:.1f}")
    R.scalar("pred10_train_m2", 100 * fitted[MODELS[2]].risk(train_i, H).mean(), "{:.1f}")

    # ---- repeated-split sensitivity analysis (Cox models only)
    rep = []
    with env.timer(timing, "repeated_split_seconds"):
        splitter = GroupShuffleSplit(a["n_repeats"], test_size=a["test_fraction"], random_state=seed + 1)
        for k, (ti, vi) in enumerate(splitter.split(c, groups=c.matched_set)):
            trn, tst = c.iloc[ti].reset_index(drop=True), c.iloc[vi].reset_index(drop=True)
            trn_i, tst_i = A.impute(trn, [tst], seed + k, use_outcome=False)
            ms = {w: A.CoxModel(w).fit(trn_i) for w in ("M0", "M1", "M2")}
            r = {w: A.measures(trn_i, tst_i, m.risk(tst_i, H), m.lp(tst_i), H) for w, m in ms.items()}
            rep.append({"split": k, "dC_M1_M0": r["M1"]["uno_c"] - r["M0"]["uno_c"],
                        "dC_M2_M1": r["M2"]["uno_c"] - r["M1"]["uno_c"], "uno_c_M2": r["M2"]["uno_c"],
                        "oe_M2": r["M2"]["oe_ratio"], "slope_M2": r["M2"]["cal_slope"]})
    rep = pd.DataFrame(rep)
    summ = pd.DataFrame({"Quantity": ["Uno C, M2", "Uno C gain, M1 over M0", "Uno C gain, M2 (NAFLD) over M1",
                                      "O/E, M2", "Calibration slope, M2"],
                         "Median": [rep.uno_c_M2.median(), rep.dC_M1_M0.median(), rep.dC_M2_M1.median(),
                                    rep.oe_M2.median(), rep.slope_M2.median()],
                         "Minimum": [rep.uno_c_M2.min(), rep.dC_M1_M0.min(), rep.dC_M2_M1.min(), rep.oe_M2.min(), rep.slope_M2.min()],
                         "Maximum": [rep.uno_c_M2.max(), rep.dC_M1_M0.max(), rep.dC_M2_M1.max(), rep.oe_M2.max(), rep.slope_M2.max()]})
    R.table("repeated_splits", summ, f"Sensitivity to the train/test partition: {a['n_repeats']} repeated splits by matched set",
            {"Median": "{:.4f}", "Minimum": "{:.4f}", "Maximum": "{:.4f}"})
    R.scalar("n_repeats", a["n_repeats"], "{:d}")
    R.scalar("rep_oe_median", rep.oe_M2.median(), "{:.2f}")
    R.scalar("rep_oe_min", rep.oe_M2.min(), "{:.2f}")
    R.scalar("rep_oe_max", rep.oe_M2.max(), "{:.2f}")
    R.scalar("rep_dc_nafld_median", rep.dC_M2_M1.median(), "{:.4f}")
    R.scalar("rep_dc_nafld_max", rep.dC_M2_M1.max(), "{:.4f}")
    R.scalar("rep_dc_m1_median", rep.dC_M1_M0.median(), "{:.4f}")
    R.scalar("rep_dc_m1_min", rep.dC_M1_M0.min(), "{:.4f}")

    cox2 = fitted[MODELS[2]].m.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%"]].reset_index()
    cox2.columns = ["Term", "HR", "Lower 95%", "Upper 95%"]
    R.table("m2_coefficients", cox2, "Hazard ratios in prediction model M2 (training set, single imputation)",
            {"HR": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"})

    # ---- figures
    fig, ax = plots.figure(6.0, 3.3)
    for (name, m), color in zip([("NAFLD", c.nafld == 1), ("Matched controls", c.nafld == 0)], plots.SERIES):
        KaplanMeierFitter().fit(c.time[m] / 365.25, c.event[m], label=name).plot_cumulative_density(ax=ax, color=color, ci_alpha=0.15)
    ax.set_xlabel("Years since index date")
    ax.set_ylabel("Cumulative mortality")
    ax.set_xlim(0, 15)
    R.figure("km", plots.save(fig, root / "reports/figures/km"))

    fig, ax = plots.figure(5.6, 2.4)
    plots.forest(ax, list(hr["Model"]), hr["Hazard ratio"], hr["Lower 95%"], hr["Upper 95%"], ref=1.0,
                 xlabel="Hazard ratio for death, NAFLD vs controls (95% CI)")
    R.figure("hr_forest", plots.save(fig, root / "reports/figures/hr_forest"))

    fig, ax = plots.figure(5.2, 4.0)
    q5 = pd.qcut(pred[MODELS[2]][0], 10, labels=False)
    rows_cal = []
    from dsr.stats import wilson  # noqa: F401  (kept for readers; KM used because of censoring)
    for g in range(10):
        m = q5 == g
        km = KaplanMeierFitter().fit(test.time[m], test.event[m])
        s = float(km.survival_function_at_times(H).iloc[0])
        ci = km.confidence_interval_survival_function_
        row = ci[ci.index <= H].iloc[-1]
        rows_cal.append({"predicted": pred[MODELS[2]][0][m].mean(), "observed": 1 - s,
                         "obs_low": 1 - row.iloc[1], "obs_high": 1 - row.iloc[0]})
    plots.calibration_plot(ax, pd.DataFrame(rows_cal))
    ax.set_xlabel("Predicted 10-year mortality (M2)")
    ax.set_ylabel("Observed 10-year mortality (KM)")
    R.figure("calibration", plots.save(fig, root / "reports/figures/calibration"))

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.meta.update({"config": cfg, "versions": env.versions(), "timing": timing, "quality": q})
    R.write()
    print((root / "reports/results.md").read_text())
    print(json.dumps(timing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
