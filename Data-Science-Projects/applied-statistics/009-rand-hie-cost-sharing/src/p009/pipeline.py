"""Cost sharing and medical care use in the RAND Health Insurance Experiment.

    python -m p009.pipeline --config config.yaml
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

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import hie as H


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    rng = env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = H.prepare(read_rd(cfg["data"]["source"], root / "data"))
    R.scalar("n_obs", len(d), "{:,}")
    R.scalar("n_persons", d.zper.nunique(), "{:,}")
    R.scalar("n_sites", d.site.nunique(), "{:d}")

    # ---- descriptive: person-years, people and raw means by plan
    persons = d.groupby("zper").agg(plan=("plan_group", "first"), years=("year", "size"))
    rows = []
    for p in H.PLANS:
        s = d[d.plan_group == p]
        rows.append({"Plan": p, "People": int((persons.plan == p).sum()), "Person-years": len(s),
                     "Mean years observed": persons.loc[persons.plan == p, "years"].mean(),
                     "Any use": s.any_use.mean(), "Spending ($)": s.meddol.mean(), "Physician visits": s.mdvis.mean(),
                     "Any inpatient": s.any_inpatient.mean()})
    R.table("raw_means", pd.DataFrame(rows), "Participants and unadjusted annual outcomes by plan",
            {"Mean years observed": "{:.2f}", "Any use": lambda v: f"{100 * v:.1f}%", "Spending ($)": "{:.0f}",
             "Physician visits": "{:.2f}", "Any inpatient": lambda v: f"{100 * v:.1f}%"},
            note="Spending in nominal dollars of the study years, as distributed.")

    # ---- plan effects (vs Free), site and year fixed effects, covariates, clustered by person
    specs = [("any_use", None, "Any use (percentage points)", 100), ("meddol", None, "Spending ($)", 1),
             ("mdvis", sm.families.Poisson(), "Physician visits (rate ratio)", None), ("any_inpatient", None, "Any inpatient (pp)", 100)]
    erows = []
    with env.timer(timing, "regression_seconds"):
        for outcome, fam, label, scale in specs:
            fit = H.plan_effects(d, outcome, fam)
            for p in H.PLANS[1:]:
                b, se = fit.params[p], fit.bse[p]
                if scale is None:
                    est, lo, hi = np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se)
                else:
                    est, lo, hi = scale * b, scale * (b - 1.96 * se), scale * (b + 1.96 * se)
                erows.append({"Outcome": label, "Plan vs Free": p, "Estimate": est, "Lower 95%": lo, "Upper 95%": hi})
                key = f"{outcome}_{p.replace('%', '').replace('Individual deductible', 'idp')}"
                R.estimate(key, {"estimate": est, "ci_low": lo, "ci_high": hi}, "{:.2f}" if scale is None else "{:.1f}")
    eff = pd.DataFrame(erows)
    R.table("plan_effects", eff, "Effects of each plan relative to free care (site and year fixed effects, baseline covariates)",
            {"Estimate": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"},
            note="Linear models for any use, spending and any inpatient use; Poisson model for visits. Standard errors clustered by person.")
    # unadjusted spending effect of 95% vs free (no covariates) to show covariates only add precision
    f_unadj = H.plan_effects(d, "meddol", None, covariates=False)
    R.estimate("meddol_95_noadj", {"estimate": f_unadj.params["95%"], "ci_low": f_unadj.params["95%"] - 1.96 * f_unadj.bse["95%"],
                                   "ci_high": f_unadj.params["95%"] + 1.96 * f_unadj.bse["95%"]}, "{:.1f}")

    # ---- two-part models: predicted mean spending under each plan for the whole sample
    tp = {"gamma": H.TwoPart("gamma").fit(d), "logols": H.TwoPart("logols").fit(d)}
    pred = {k: {p: m.predict(d, p).mean() for p in H.PLANS} for k, m in tp.items()}
    persons_idx = d.groupby("zper").indices
    pids = np.array(list(persons_idx))
    boot = []
    with env.timer(timing, "bootstrap_seconds"):
        for _ in range(a["n_boot"]):
            pick = rng.choice(pids, len(pids))
            idx = np.concatenate([persons_idx[p] for p in pick])
            db = d.iloc[idx].reset_index(drop=True)
            try:
                m = H.TwoPart("gamma").fit(db)
                boot.append({p: m.predict(db, p).mean() for p in H.PLANS})
            except Exception:
                continue
    B = pd.DataFrame(boot)
    trow = []
    for p in H.PLANS:
        trow.append({"Plan": p, "Two-part, gamma GLM": pred["gamma"][p], "Lower 95%": B[p].quantile(.025),
                     "Upper 95%": B[p].quantile(.975), "Two-part, log-OLS + smearing": pred["logols"][p],
                     "Relative to Free (gamma)": pred["gamma"][p] / pred["gamma"]["Free"] - 1})
    R.table("two_part", pd.DataFrame(trow), "Predicted mean annual spending per person under each plan (two-part models, sample-averaged)",
            {"Two-part, gamma GLM": "{:.0f}", "Lower 95%": "{:.0f}", "Upper 95%": "{:.0f}",
             "Two-part, log-OLS + smearing": "{:.0f}", "Relative to Free (gamma)": lambda v: f"{100 * v:+.0f}%"},
            note=f"Intervals from {len(B)} bootstrap resamples of persons.")
    rel95 = B["95%"] / B["Free"] - 1
    R.estimate("rel_95_free", {"estimate": 100 * (pred["gamma"]["95%"] / pred["gamma"]["Free"] - 1),
                               "ci_low": 100 * rel95.quantile(.025), "ci_high": 100 * rel95.quantile(.975)}, "{:.0f}")
    R.scalar("pred_free", pred["gamma"]["Free"], "{:.0f}")
    R.scalar("pred_95", pred["gamma"]["95%"], "{:.0f}")
    R.scalar("pred_free_logols", pred["logols"]["Free"], "{:.0f}")
    R.scalar("pred_95_logols", pred["logols"]["95%"], "{:.0f}")

    arc = H.arc_elasticity(pred["gamma"]["25%"], pred["gamma"]["95%"], 0.25, 0.95)
    arc_b = np.array([H.arc_elasticity(r["25%"], r["95%"], 0.25, 0.95) for _, r in B.iterrows()])
    R.estimate("arc_25_95", {"estimate": arc, "ci_low": np.quantile(arc_b, .025), "ci_high": np.quantile(arc_b, .975)}, "{:.2f}")
    R.scalar("n_boot", len(B), "{:d}")

    # ---- figure: plan effects on spending and any use
    fig, axes = plots.figure(6.6, 3.0, ncols=2)
    for ax, (lab, unit) in zip(axes, [("Spending ($)", "Difference in annual spending vs free care ($)"),
                                      ("Any use (percentage points)", "Difference in any use vs free care (pp)")]):
        s = eff[eff.Outcome == lab]
        plots.forest(ax, list(s["Plan vs Free"]), s.Estimate, s["Lower 95%"], s["Upper 95%"], ref=0.0, xlabel=unit)
    R.figure("plan_effects", plots.save(fig, root / "reports/figures/plan_effects"))

    fig, ax = plots.figure(5.6, 3.2)
    est = [pred["gamma"][p] for p in H.PLANS]
    plots.bar_ci(ax, H.PLANS, est, [B[p].quantile(.025) for p in H.PLANS], [B[p].quantile(.975) for p in H.PLANS],
                 fmt="${:.0f}", sort=False)
    ax.set_xlabel("Predicted mean annual spending per person ($), two-part gamma model")
    R.figure("spending", plots.save(fig, root / "reports/figures/spending"))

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
