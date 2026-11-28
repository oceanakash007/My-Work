"""Project STAR: small-class effects by grade, heterogeneity, and balance.

    python -m p061.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import effects as E


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["gr"] = d.gr.astype(str)
    d["small"] = (d.cltype == "small").astype(int)
    d["aide"] = (d.cltype == "reg+A").astype(int)
    d["black"] = (d.eth == "B").astype(int)
    d["freelunch"] = (d.ses == "F").astype(int)
    d["girl"] = (d.sx == "F").astype(int)
    R.scalar("n_obs", len(d), "{:,d}")
    R.scalar("n_students", d.id.nunique(), "{:,d}")
    R.scalar("n_schools", d.sch.nunique(), "{:d}")
    R.scalar("n_teachers", d.tch.nunique(), "{:,d}")

    rows, bal = [], []
    for g in a["grades"]:
        s = d[d.gr == g].copy()
        ref = s.cltype == "reg"
        for sub in ["read", "math"]:
            s[f"z_{sub}"] = E.standardise(s, sub, ref)
        s["z_avg"] = s[["z_read", "z_math"]].mean(axis=1)
        s = s.dropna(subset=["z_avg", "tch"])
        row = {"Grade": g, "Students": len(s), "Classes": s.tch.nunique(), "Small-class share (%)": 100 * s.small.mean()}
        for sub, lab in [("z_read", "Reading"), ("z_math", "Mathematics"), ("z_avg", "Average")]:
            ss = s.dropna(subset=[sub])
            est, lo, hi = E.fe_effect(ss, sub)
            row[f"{lab} effect (SD)"] = est
            row[f"{lab} 95% CI"] = f"{lo:+.2f} to {hi:+.2f}"
            R.estimate(f"eff_{lab.lower()[:4]}_g{g.lower()}", {"estimate": est, "ci_low": lo, "ci_high": hi}, "{:+.2f}")
        est, lo, hi = E.fe_effect(s, "z_avg", " + girl + black + freelunch")
        row["Average, adjusted (SD)"] = est
        R.estimate(f"effadj_g{g.lower()}", {"estimate": est, "ci_low": lo, "ci_high": hi}, "{:+.2f}")
        rows.append(row)
        # balance in this grade (pre-determined characteristics)
        for v, lab in [("freelunch", "Free lunch"), ("black", "Black"), ("girl", "Girl")]:
            fit = smf.ols(f"{v} ~ small + aide + C(sch)", s.dropna(subset=[v])).fit(cov_type="cluster", cov_kwds={"groups": s.dropna(subset=[v]).tch})
            bal.append({"Grade": g, "Characteristic": lab, "Small minus regular (pp)": 100 * fit.params["small"], "p-value": fit.pvalues["small"]})
        if g == "K":
            het = []
            for grp, mask in [("Black", s.black == 1), ("White/other", s.black == 0), ("Free lunch", s.freelunch == 1), ("No free lunch", s.freelunch == 0),
                              ("Girls", s.girl == 1), ("Boys", s.girl == 0)]:
                e, l, h = E.fe_effect(s[mask], "z_avg")
                het.append({"Subgroup": grp, "Students": int(mask.sum()), "Effect (SD)": e, "95% CI": f"{l:+.2f} to {h:+.2f}"})
                R.scalar(f"het_{grp.split()[0].split('/')[0].lower()}", e, "{:+.2f}")
            fit = smf.ols("z_avg ~ small * black + aide + C(sch)", s).fit(cov_type="cluster", cov_kwds={"groups": s.tch})
            R.scalar("p_int_black", fit.pvalues["small:black"], "{:.2f}")
            fit = smf.ols("z_avg ~ small * freelunch + aide + C(sch)", s).fit(cov_type="cluster", cov_kwds={"groups": s.tch})
            R.scalar("p_int_lunch", fit.pvalues["small:freelunch"], "{:.2f}")
    T = pd.DataFrame(rows)
    R.table("effects", T[["Grade", "Students", "Classes", "Reading effect (SD)", "Reading 95% CI", "Mathematics effect (SD)", "Mathematics 95% CI", "Average effect (SD)", "Average 95% CI", "Average, adjusted (SD)"]],
            "Effect of small classes on achievement by grade (standard deviations of regular-class scores)",
            {"Students": "{:,d}", "Classes": "{:,d}", "Reading effect (SD)": "{:+.2f}", "Mathematics effect (SD)": "{:+.2f}", "Average effect (SD)": "{:+.2f}", "Average, adjusted (SD)": "{:+.2f}"},
            note="OLS with school fixed effects (randomisation was within schools) and an indicator for regular classes with an aide; standard errors clustered by teacher. Adjusted: plus sex, race and free-lunch status.")
    B = pd.DataFrame(bal)
    R.scalar("bal_max_p_k", B[B.Grade == "K"]["p-value"].min(), "{:.2f}")
    R.scalar("bal_min_p_all", B["p-value"].min(), "{:.3f}")
    R.table("balance", B, "Balance of pre-determined characteristics between small and regular classes", {"Small minus regular (pp)": "{:+.1f}", "p-value": "{:.2f}"})
    H = pd.DataFrame(het)
    R.table("het", H, "Kindergarten small-class effect on average score by subgroup", {"Students": "{:,d}", "Effect (SD)": "{:+.2f}"})
    # attrition / entry: share of grade-3 students who were in STAR since K
    g3 = d[d.gr == "3"]
    ids_k = set(d[d.gr == "K"].id)
    R.scalar("pct_g3_from_k", 100 * g3.id.isin(ids_k).mean(), "{:.0f}")

    fig, ax = plots.figure(4.6, 3.0)
    xs = np.arange(len(T))
    for lab, c, mk, off in [("Reading", plots.SERIES[0], "o", -0.1), ("Mathematics", plots.SERIES[1], "s", 0.1)]:
        est = T[f"{lab} effect (SD)"].to_numpy()
        ci = np.array([[float(v.split(" to ")[0]), float(v.split(" to ")[1])] for v in T[f"{lab} 95% CI"]])
        ax.errorbar(xs + off, est, yerr=[est - ci[:, 0], ci[:, 1] - est], fmt=mk, color=c, capsize=2, label=lab)
    ax.axhline(0, color=plots.MUTED, linewidth=0.8)
    ax.set_xticks(xs, ["K", "Grade 1", "Grade 2", "Grade 3"])
    ax.set_ylabel("Small-class effect (SD)")
    ax.legend(fontsize=7, frameon=False)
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
