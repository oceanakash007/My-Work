"""Effect of a third child on mothers' labour supply using sibling-sex composition as an instrument (1980 US Census).

    python -m p018.pipeline --config config.yaml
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

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import iv

OUTCOMES = {"weeks": "Weeks worked in 1979", "worked": "Worked at all in 1979"}


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = iv.prepare(raw)
    R.scalar("n", len(d), "{:,}")
    R.scalar("pct_more", 100 * d.morekids.mean(), "{:.1f}")
    R.scalar("mean_weeks", d.weeks.mean(), "{:.1f}")
    R.scalar("pct_worked", 100 * d.worked.mean(), "{:.1f}")
    R.scalar("pct_samesex", 100 * d.samesex.mean(), "{:.1f}")
    R.scalar("n_eth_conflict", int(((d.afam + d.hispanic + d.other) > 1).sum()), "{:,}")
    R.scalar("weeks_more", d.weeks[d.morekids == 1].mean(), "{:.1f}")
    R.scalar("weeks_two", d.weeks[d.morekids == 0].mean(), "{:.1f}")

    # ---- instrument balance
    brow = []
    for v, lab in [("age", "Age (years)"), ("afam", "African American"), ("hispanic", "Hispanic"), ("other", "Other ethnicity"),
                   ("boy1", "First child a boy")]:
        m1, m0 = d.loc[d.samesex == 1, v].mean(), d.loc[d.samesex == 0, v].mean()
        t = sm.OLS(d[v], d[["const", "samesex"]]).fit(cov_type="HC1")
        brow.append({"Characteristic": lab, "Same sex": m1, "Mixed sex": m0, "Difference": m1 - m0, "p-value": t.pvalues["samesex"]})
    B = pd.DataFrame(brow)
    R.table("balance", B, "Mother characteristics by sex composition of the first two children",
            {"Same sex": "{:.3f}", "Mixed sex": "{:.3f}", "Difference": "{:+.4f}", "p-value": "{:.2f}"})
    R.scalar("bal_min_p", B["p-value"].min(), "{:.2f}")

    # ---- first stage
    frow = []
    for name, zs in [("Same sex", ["samesex"]), ("Two boys, two girls", ["twoboys", "twogirls"])]:
        F, m = iv.first_stage_f(d, zs)
        for z in zs:
            frow.append({"Instrument set": name, "Instrument": {"samesex": "Same sex", "twoboys": "Two boys", "twogirls": "Two girls"}[z],
                         "Effect on P(third child)": m.params[z], "SE": m.bse[z], "Robust F": F})
    FS = pd.DataFrame(frow)
    R.table("first_stage", FS, "First stage: effect of sibling-sex composition on having a third child",
            {"Effect on P(third child)": "{:.4f}", "SE": "{:.4f}", "Robust F": "{:,.0f}"},
            note="Linear probability model with age, ethnicity indicators and sex of the first child; HC1 standard errors.")
    fs = FS.set_index("Instrument")
    R.scalar("fs_samesex", 100 * fs.loc["Same sex", "Effect on P(third child)"], "{:.1f}")
    R.scalar("fs_f", fs.loc["Same sex", "Robust F"], "{:,.0f}")
    R.scalar("fs_boys", 100 * fs.loc["Two boys", "Effect on P(third child)"], "{:.1f}")
    R.scalar("fs_girls", 100 * fs.loc["Two girls", "Effect on P(third child)"], "{:.1f}")
    R.scalar("p_more_same", 100 * d.morekids[d.samesex == 1].mean(), "{:.1f}")
    R.scalar("p_more_mixed", 100 * d.morekids[d.samesex == 0].mean(), "{:.1f}")

    # ---- OLS vs 2SLS
    erow = []
    for y, ylab in OUTCOMES.items():
        ols = sm.OLS(d[y], d[iv.CONTROLS + ["morekids"]]).fit(cov_type="HC1")
        r1 = iv.tsls(d, y, ["samesex"])
        r2 = iv.tsls(d, y, ["twoboys", "twogirls"])
        overid = r2.wooldridge_overid
        scale = 100 if y == "worked" else 1
        for est, lab in [((ols.params["morekids"], ols.bse["morekids"]), "OLS"),
                         ((r1.params["morekids"], r1.std_errors["morekids"]), "2SLS: same sex"),
                         ((r2.params["morekids"], r2.std_errors["morekids"]), "2SLS: two boys, two girls")]:
            b, se = est
            erow.append({"Outcome": ylab, "Estimator": lab, "Estimate": scale * b, "Lower 95%": scale * (b - 1.96 * se),
                         "Upper 95%": scale * (b + 1.96 * se)})
        key = "w" if y == "weeks" else "lfp"
        R.estimate(f"ols_{key}", {"estimate": scale * ols.params["morekids"], "ci_low": scale * ols.conf_int().loc["morekids", 0],
                                  "ci_high": scale * ols.conf_int().loc["morekids", 1]}, "{:.2f}" if y == "weeks" else "{:.1f}")
        ci1 = r1.conf_int().loc["morekids"]
        R.estimate(f"iv_{key}", {"estimate": scale * r1.params["morekids"], "ci_low": scale * ci1.iloc[0], "ci_high": scale * ci1.iloc[1]},
                   "{:.2f}" if y == "weeks" else "{:.1f}")
        ci2 = r2.conf_int().loc["morekids"]
        R.estimate(f"ivtwo_{key}", {"estimate": scale * r2.params["morekids"], "ci_low": scale * ci2.iloc[0], "ci_high": scale * ci2.iloc[1]},
                   "{:.2f}" if y == "weeks" else "{:.1f}")
        R.scalar(f"overid_stat_{key}", overid.stat, "{:.2f}")
        R.scalar(f"overid_p_{key}", overid.pval, "{:.2f}")
        R.scalar(f"wald_{key}", scale * iv.wald(d, y), "{:.2f}" if y == "weeks" else "{:.1f}")
        R.scalar(f"ratio_{key}", ols.params["morekids"] / r1.params["morekids"], "{:.1f}")
        R.scalar(f"hausman_p_{key}", r1.wu_hausman().pval, "{:.3f}" if r1.wu_hausman().pval >= 0.001 else "{:.1e}")
    E = pd.DataFrame(erow)
    R.table("estimates", E, "Effect of having a third child on mothers' labour supply",
            {"Estimate": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"},
            note="Weeks worked in weeks; worked at all in percentage points. All models control for age, ethnicity and sex of the first child. Robust standard errors.")

    for z, key in [("twoboys", "boys"), ("twogirls", "girls")]:
        r = iv.tsls(d, "weeks", [z])
        ci = r.conf_int().loc["morekids"]
        R.estimate(f"iv_{key}", {"estimate": r.params["morekids"], "ci_low": ci.iloc[0], "ci_high": ci.iloc[1]}, "{:.2f}")

    # ---- weak-IV robust interval
    lo, hi, bounded = iv.anderson_rubin(d, "weeks", "samesex", np.linspace(*a["ar_grid"][:2], int(a["ar_grid"][2])))
    R.scalar("ar_lo", lo, "{:.2f}")
    R.scalar("ar_hi", hi, "{:.2f}")
    R.scalar("ar_bounded", "bounded" if bounded else "unbounded", "{}")

    # ---- compliers
    crow = []
    for v, lab in [("age", "Age (years)"), ("afam", "African American"), ("hispanic", "Hispanic"), ("boy1", "First child a boy")]:
        crow.append({"Characteristic": lab, "All mothers": d[v].mean(), "Compliers": iv.complier_means(d, v),
                     "Mothers with a third child": d.loc[d.morekids == 1, v].mean()})
    CM = pd.DataFrame(crow)
    R.table("compliers", CM, "Characteristics of compliers (mothers induced to have a third child by a same-sex pair)",
            {"All mothers": "{:.3f}", "Compliers": "{:.3f}", "Mothers with a third child": "{:.3f}"})
    R.scalar("complier_share", 100 * (d.morekids[d.samesex == 1].mean() - d.morekids[d.samesex == 0].mean()), "{:.1f}")
    cmi = CM.set_index("Characteristic")
    R.scalar("complier_age", cmi.loc["Age (years)", "Compliers"], "{:.1f}")
    R.scalar("treated_age", cmi.loc["Age (years)", "Mothers with a third child"], "{:.1f}")
    R.scalar("all_age", cmi.loc["Age (years)", "All mothers"], "{:.1f}")
    R.scalar("complier_afam", 100 * cmi.loc["African American", "Compliers"], "{:.1f}")
    R.scalar("treated_afam", 100 * cmi.loc["African American", "Mothers with a third child"], "{:.1f}")

    # ---- heterogeneity
    hrow = []
    groups = [("Age 21-29", d.age < 30), ("Age 30-35", d.age >= 30),
              ("Non-Hispanic, not African American", (d.afam == 0) & (d.hispanic == 0)), ("African American", d.afam == 1),
              ("Hispanic", d.hispanic == 1)]
    for lab, msk in groups:
        s = d[msk]
        ctrl = [c for c in iv.CONTROLS if s[c].nunique() > 1 or c == "const"]
        r = iv.tsls(s, "weeks", ["samesex"], ctrl)
        F, _ = iv.first_stage_f(s, ["samesex"], ctrl)
        ci = r.conf_int().loc["morekids"]
        hrow.append({"Subgroup": lab, "n": len(s), "First-stage F": F, "2SLS weeks": r.params["morekids"], "Lower 95%": ci.iloc[0], "Upper 95%": ci.iloc[1]})
    H = pd.DataFrame(hrow)
    R.table("heterogeneity", H, "2SLS effect of a third child on weeks worked by subgroup (same-sex instrument)",
            {"n": "{:,}", "First-stage F": "{:,.0f}", "2SLS weeks": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"})
    hi_ = H.set_index("Subgroup")
    R.scalar("het_young", hi_.loc["Age 21-29", "2SLS weeks"], "{:.2f}")
    R.scalar("het_old", hi_.loc["Age 30-35", "2SLS weeks"], "{:.2f}")
    R.scalar("het_afam", hi_.loc["African American", "2SLS weeks"], "{:.2f}")
    R.scalar("het_afam_f", hi_.loc["African American", "First-stage F"], "{:.0f}")
    R.scalar("het_afam_lo", hi_.loc["African American", "Lower 95%"], "{:.2f}")
    R.scalar("het_afam_hi", hi_.loc["African American", "Upper 95%"], "{:.2f}")

    # ---- figures
    fig, axes = plots.figure(6.4, 2.6, ncols=2)
    for ax, (ylab, unit) in zip(axes, [("Weeks worked in 1979", "weeks"), ("Worked at all in 1979", "percentage points")]):
        sub = E[E.Outcome == ylab]
        plots.forest(ax, list(sub.Estimator), sub.Estimate.to_numpy(), sub["Lower 95%"].to_numpy(), sub["Upper 95%"].to_numpy(),
                     ref=0.0, xlabel=f"Effect of a third child ({unit})")
        ax.set_title(ylab, loc="left", fontsize=9)
    axes[1].set_yticklabels([])
    R.figure("estimates", plots.save(fig, root / "reports/figures/estimates"))

    fig, ax = plots.figure(5.6, 2.8)
    plots.forest(ax, [f"{r.Subgroup} (n={r.n:,})" for r in H.itertuples()], H["2SLS weeks"].to_numpy(), H["Lower 95%"].to_numpy(),
                 H["Upper 95%"].to_numpy(), ref=0.0, xlabel="2SLS effect on weeks worked (95% CI)")
    R.figure("heterogeneity", plots.save(fig, root / "reports/figures/heterogeneity"))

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
