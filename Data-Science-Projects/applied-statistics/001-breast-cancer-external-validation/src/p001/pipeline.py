"""Full analysis: cohorts -> models -> internal and external validation -> figures, tables, paper numbers.

    python -m p001.pipeline --config config.yaml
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

from dsr import env, plots, report
from . import data, models, validation as V

MODEL_ORDER = ["Nodes only (Cox)", "Cox (full)", "Ridge Cox", "Random survival forest"]


def run(config_path: str = "config.yaml", project_dir: str = ".") -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    a = cfg["analysis"]
    seed = cfg["seed"]
    env.seed_everything(seed)
    timing: dict = {}
    t0 = time.time()
    R = report.Results(project_dir)
    H = a["horizon_days"]
    grid = np.array(a["ibs_grid_years"]) * 365.25
    grid = grid[grid <= H]

    # ---- cohorts
    dev, val = data.load(cfg, Path(project_dir) / "data")
    Xd, Xv = data.design(dev), data.design(val)
    R.table("table1", data.table_one(dev, val), "Characteristics of the development and validation cohorts")

    # ---- models
    with env.timer(timing, "fit_seconds"):
        pen, cv_scores = models.choose_penalizer(Xd, dev.time, dev.event, a["penalizers"], a["cv_folds"], seed)
        fitted = {
            "Nodes only (Cox)": models.Cox(columns=["log_nodes"]).fit(Xd, dev.time, dev.event),
            "Cox (full)": models.Cox().fit(Xd, dev.time, dev.event),
            "Ridge Cox": models.Cox(penalizer=pen).fit(Xd, dev.time, dev.event),
        }
        rsf = models.Forest(seed, **a["rsf"]).fit(Xd, dev.time, dev.event)
        rsf.horizon = H
        fitted["Random survival forest"] = rsf
    R.table("penalty_cv", pd.DataFrame({"Ridge penalty": list(cv_scores), "CV concordance": list(cv_scores.values())}),
            f"Five-fold cross-validated concordance of ridge-penalised Cox models on the development cohort",
            {"Ridge penalty": "{:g}", "CV concordance": "{:.4f}"})
    R.scalar("ridge_penalty", pen, "{:g}")

    cox = fitted["Cox (full)"].m
    hr = cox.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].reset_index()
    labels = {"age_c": "Age (per 10 years above 55)", "age_c2": "Age squared", "meno": "Postmenopausal",
              "size_20_50": "Size 20-50 mm (vs <=20)", "size_gt50": "Size >50 mm (vs <=20)", "grade3": "Grade 3",
              "log_nodes": "log(positive nodes)", "log_pgr": "log(1 + PgR)", "log_er": "log(1 + ER)",
              "hormon": "Hormonal therapy"}
    hr.columns = ["Predictor", "Hazard ratio", "Lower 95%", "Upper 95%", "p"]
    hr["Predictor"] = hr["Predictor"].map(labels)
    R.table("hazard_ratios", hr, "Hazard ratios of the full Cox model fitted on the Rotterdam cohort",
            {"Hazard ratio": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}",
             "p": lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"})

    # ---- internal validation (development cohort)
    with env.timer(timing, "optimism_seconds"):
        opt = V.optimism_corrected_c(lambda X, t, e: models.Cox().fit(X, t, e), Xd, dev.time, dev.event,
                                     a["n_boot_optimism"], seed)
    for k, v in opt.items():
        R.scalar(f"internal_c_{k}", v, "{:.3f}")

    # ---- predictions on validation
    pred = {}
    for name, m in fitted.items():
        risk = m.risk(Xv, H)
        lp = m.lp(Xv)
        surv = m.survival(Xv, grid)
        pred[name] = (risk, lp, surv)
    tv, ev = val.time.to_numpy(), val.event.to_numpy()
    td, ed = dev.time.to_numpy(), dev.event.to_numpy()

    point = {n: V.measures(td, ed, tv, ev, *pred[n][:2], pred[n][2], grid, H) for n in MODEL_ORDER}

    def all_models(idx):
        row = {}
        for n in MODEL_ORDER:
            r, lp, s = pred[n]
            mm = V.measures(td, ed, tv[idx], ev[idx], r[idx], lp[idx], s[idx], grid, H)
            row.update({f"{n}|{k}": v for k, v in mm.items()})
        return row

    with env.timer(timing, "bootstrap_seconds"):
        boots = V.bootstrap_measures(all_models, len(val), a["n_boot_validation"], seed)
    R.scalar("n_boot_valid", len(boots), "{:d}")

    keys = [("harrell_c", "Harrell C"), ("uno_c", "Uno C (5 y)"), ("auc_t", "AUC (5 y)"),
            ("brier_t", "Brier (5 y)"), ("ibs", "IBS (1-5 y)"), ("oe_ratio", "O/E (5 y)"), ("cal_slope", "Calibration slope")]
    rows = []
    for n in MODEL_ORDER:
        row = {"Model": n}
        for k, label in keys:
            b = boots[f"{n}|{k}"]
            lo, hi = np.percentile(b, [2.5, 97.5])
            row[label] = f"{point[n][k]:.3f} ({lo:.3f}-{hi:.3f})"
            slug = n.lower().replace(" ", "_").replace("(", "").replace(")", "")
            R.estimate(f"val_{slug}_{k}", {"estimate": point[n][k], "ci_low": lo, "ci_high": hi})
        rows.append(row)
    perf = pd.DataFrame(rows)
    R.table("performance", perf[["Model", "Harrell C", "Uno C (5 y)", "AUC (5 y)"]],
            "External validation on GBSG: discrimination (95% bootstrap intervals)",
            note=f"Intervals from {len(boots)} bootstrap resamples of validation patients.")
    R.table("calibration_table", perf[["Model", "Brier (5 y)", "IBS (1-5 y)", "O/E (5 y)", "Calibration slope"]],
            "External validation on GBSG: overall accuracy and calibration (95% bootstrap intervals)",
            note="O/E: Kaplan-Meier observed 5-year risk divided by mean predicted risk (ideal 1). Calibration slope: "
                 "Cox regression of the outcome on the model's linear predictor (ideal 1). IBS: integrated Brier score.")

    # paired comparisons against the full Cox model
    comp = []
    for n in ["Nodes only (Cox)", "Ridge Cox", "Random survival forest"]:
        for k, label in [("uno_c", "Uno C"), ("ibs", "IBS")]:
            d = boots[f"{n}|{k}"] - boots[f"Cox (full)|{k}"]
            est = point[n][k] - point["Cox (full)"][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            comp.append({"Model": n, "Measure": label, "Difference vs full Cox": est, "Lower 95%": lo, "Upper 95%": hi})
            R.estimate(f"diff_{n.split()[0].lower()}_{k}", {"estimate": est, "ci_low": lo, "ci_high": hi})
    R.table("paired", pd.DataFrame(comp), "Paired bootstrap differences against the full Cox model on GBSG",
            {"Difference vs full Cox": "{:+.3f}", "Lower 95%": "{:+.3f}", "Upper 95%": "{:+.3f}"},
            note="Positive differences in Uno C favour the comparator; negative differences in IBS favour the comparator.")

    obs, olo, ohi = V.km_risk_ci(tv, ev, H)
    R.estimate("val_observed_risk", {"estimate": obs, "ci_low": olo, "ci_high": ohi})
    dobs = V.km_risk(td, ed, H)
    R.scalar("dev_observed_risk", dobs)
    R.scalar("n_dev", len(dev), "{:,}")
    R.scalar("n_val", len(val), "{:,}")
    R.scalar("events_dev", int(dev.event.sum()), "{:,}")
    R.scalar("events_val", int(val.event.sum()), "{:,}")
    R.scalar("epp", dev.event.sum() / Xd.shape[1], "{:.0f}", "events per candidate parameter")

    # ---- figures
    fig, ax = plots.figure(6.0, 3.3)
    for (name, d), color in zip([("Rotterdam, node-positive (development)", dev), ("GBSG (validation)", val)], plots.SERIES):
        km = KaplanMeierFitter().fit(d.time / 365.25, d.event, label=name)
        km.plot_survival_function(ax=ax, color=color, ci_alpha=0.15)
    ax.set_xlabel("Years since surgery")
    ax.set_ylabel("Recurrence-free survival")
    ax.set_ylim(0, 1)
    R.figure("km_cohorts", plots.save(fig, Path(project_dir) / "reports/figures/km_cohorts"))

    fig, axes = plots.figure(6.4, 3.2, ncols=2)
    for ax, n, color in zip(axes, ["Cox (full)", "Random survival forest"], plots.SERIES):
        cal = V.risk_group_calibration(pred[n][0], tv, ev, H, a["risk_groups"])
        plots.calibration_plot(ax, cal, color=color)
        ax.set_title(n, loc="left")
        ax.set_xlabel("Predicted 5-year risk")
        ax.set_ylabel("Observed 5-year risk (KM)")
        R.table(f"calib_{n.split()[0].lower()}", cal, f"Calibration by risk quintile on GBSG: {n}",
                {"predicted": "{:.3f}", "observed": "{:.3f}", "obs_low": "{:.3f}", "obs_high": "{:.3f}"})
    R.figure("calibration", plots.save(fig, Path(project_dir) / "reports/figures/calibration"))

    th = np.arange(*a["dca_thresholds"])
    nb = {n: V.net_benefit_survival(pred[n][0], tv, ev, H, th) for n in ["Cox (full)", "Random survival forest", "Nodes only (Cox)"]}
    treat_all = obs - (1 - obs) * th / (1 - th)
    fig, ax = plots.figure(6.0, 3.4)
    plots.lines(ax, th, {**nb, "Treat all": treat_all}, ylabel="Net benefit", xlabel="Threshold 5-year risk")
    ax.axhline(0, color=plots.MUTED, linewidth=0.9)
    ax.set_ylim(-0.05, max(obs, 0.05) * 1.1)
    R.figure("decision_curve", plots.save(fig, Path(project_dir) / "reports/figures/decision_curve"))
    for t_ in (0.2, 0.3, 0.4):
        i = int(np.argmin(np.abs(th - t_)))
        R.scalar(f"nb_cox_{int(t_ * 100)}", nb["Cox (full)"][i], "{:.3f}")
        R.scalar(f"nb_all_{int(t_ * 100)}", treat_all[i], "{:.3f}")
        R.scalar(f"nb_rsf_{int(t_ * 100)}", nb["Random survival forest"][i], "{:.3f}")

    fig, ax = plots.figure(5.6, 3.4)
    h = hr.iloc[::-1] if False else hr
    plots.forest(ax, list(h["Predictor"]), h["Hazard ratio"], h["Lower 95%"], h["Upper 95%"], ref=1.0, log=True,
                 xlabel="Hazard ratio (95% CI), log scale")
    R.figure("hazard_ratios", plots.save(fig, Path(project_dir) / "reports/figures/hazard_ratios"))

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.meta.update({"config": cfg, "versions": env.versions(), "timing": timing})
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.write()
    print((Path(project_dir) / "reports/results.md").read_text())
    print(json.dumps(timing))
    return {"point": point, "timing": timing}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
