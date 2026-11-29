"""Health insurance and self-reported health among married adults (NHIS 2009): selection bias and adjustment.

    python -m p016.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import causal as C

LABELS = {"hlth": "Health index (1-5)", "nwhite": "Non-white", "age": "Age (years)", "yedu": "Education (years)",
          "famsize": "Family size", "empl": "Employed", "inc": "Family income (US$)", "log_inc": "Log family income"}
SEXES = {0: "Husbands", 1: "Wives"}


def estimates(d, covs, clip):
    w = d.perweight.to_numpy(float)
    y, t = d.hlth.to_numpy(float), d.hi.to_numpy(float)
    ps = C.propensity(d, covs, "hi", w, clip)
    return {"Unadjusted": C.ate_unadjusted(y, t, w),
            "Regression adjustment": C.ate_regression(d, "hlth", "hi", covs, w),
            "Inverse probability weighting": C.ate_ipw(y, t, ps, w),
            "Augmented IPW (doubly robust)": C.ate_aipw(d, "hlth", "hi", covs, ps, w),
            "Entropy balancing": C.ate_entropy(d, "hlth", "hi", covs, w)}


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    covs = a["covariates"]

    d = read_rd(cfg["data"]["source"], root / "data")
    d["log_inc"] = np.log(d["inc"])
    d["good"] = (d["hlth"] >= 4).astype(float)
    R.scalar("n", len(d), "{:,}")
    R.scalar("pct_insured", 100 * C.wmean(d.hi, d.perweight), "{:.1f}")
    R.scalar("n_income_levels", d.inc.nunique(), "{:d}")
    R.scalar("pct_top_income", 100 * (d.inc == d.inc.max()).mean(), "{:.0f}")
    R.scalar("top_income", d.inc.max(), "{:,.0f}")

    # ---- Table 1.1-style comparison
    rows = []
    for sex, lab in SEXES.items():
        s = d[d.fml == sex]
        R.scalar(f"n_{lab.lower()}", len(s), "{:,}")
        for v in ["hlth", "nwhite", "age", "yedu", "famsize", "empl", "inc"]:
            out = {}
            for arm in (1, 0):
                g = s[s.hi == arm]
                w = g.perweight.to_numpy(float)
                m = C.wmean(g[v].to_numpy(float), w)
                neff = w.sum() ** 2 / (w ** 2).sum()
                out[arm] = (m, np.sqrt(C.wvar(g[v].to_numpy(float), w) / neff))
            diff = out[1][0] - out[0][0]
            se = np.sqrt(out[1][1] ** 2 + out[0][1] ** 2)
            rows.append({"Group": lab, "Variable": LABELS[v], "Insured": out[1][0], "Uninsured": out[0][0], "Difference": diff, "SE": se})
    T1 = pd.DataFrame(rows)
    fmt_mixed = lambda v: f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.2f}"
    R.table("selection", T1, "Characteristics of insured and uninsured married adults aged 26-59 (survey-weighted means)",
            {"Insured": fmt_mixed, "Uninsured": fmt_mixed, "Difference": fmt_mixed, "SE": fmt_mixed},
            note="Standard errors use Kish effective sample sizes. The health index runs from 1 (poor) to 5 (excellent).")
    for lab in SEXES.values():
        r = T1[(T1.Group == lab)].set_index("Variable")
        R.scalar(f"gap_{lab.lower()}", r.loc[LABELS["hlth"], "Difference"], "{:.2f}")
        R.scalar(f"edu_gap_{lab.lower()}", r.loc[LABELS["yedu"], "Difference"], "{:.1f}")
        R.scalar(f"inc_gap_{lab.lower()}", r.loc[LABELS["inc"], "Difference"] / 1000, "{:.0f}")
        R.scalar(f"empl_gap_{lab.lower()}", 100 * r.loc[LABELS["empl"], "Difference"], "{:.0f}")

    # ---- estimators with bootstrap CIs
    erow, bal_rows, store = [], [], {}
    for sex, lab in SEXES.items():
        s = d[d.fml == sex].reset_index(drop=True)
        with env.timer(timing, f"boot_{lab.lower()}_seconds"):
            point = estimates(s, covs, a["ps_clip"])
            B = C.bootstrap_rows(s, lambda b: list(estimates(b, covs, a["ps_clip"]).values()), a["n_boot"], seed + sex)
        for j, (name, est) in enumerate(point.items()):
            lo, hi = np.percentile(B[:, j], [2.5, 97.5])
            erow.append({"Group": lab, "Estimator": name, "Estimate": est, "Lower 95%": lo, "Upper 95%": hi})
            key = ["unadj", "reg", "ipw", "aipw", "eb"][j]
            R.estimate(f"{key}_{lab.lower()}", {"estimate": est, "ci_low": lo, "ci_high": hi}, "{:.3f}")
        store[lab] = point
        # balance and overlap
        w = s.perweight.to_numpy(float)
        tv = s.hi.to_numpy()
        ps = C.propensity(s, covs, "hi", w, a["ps_clip"])
        wi = w * np.where(tv == 1, 1 / ps, 1 / (1 - ps))
        for v in covs:
            bal_rows.append({"Group": lab, "Variable": LABELS[v], "Before": C.smd(s[v].to_numpy(float), tv, w),
                             "After IPW": C.smd(s[v].to_numpy(float), tv, wi)})
        R.scalar(f"ps_min_{lab.lower()}", ps.min(), "{:.3f}")
        R.scalar(f"ps_pct_low_{lab.lower()}", 100 * np.mean(ps < 0.2), "{:.1f}")
        R.scalar(f"ps_clipped_{lab.lower()}", 100 * np.mean((ps <= a["ps_clip"]) | (ps >= 1 - a["ps_clip"])), "{:.1f}")
    E = pd.DataFrame(erow)
    R.table("estimates", E, "Difference in mean health index, insured minus uninsured",
            {"Estimate": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}"},
            note=f"Survey-weighted. Adjusted estimators use {', '.join(LABELS[c].lower() for c in covs)}. Percentile bootstrap ({a['n_boot']} resamples).")
    BAL = pd.DataFrame(bal_rows)
    R.scalar("max_smd_before", BAL.Before.abs().max(), "{:.2f}")
    R.scalar("max_smd_after", BAL["After IPW"].abs().max(), "{:.3f}")
    for lab in SEXES.values():
        p = store[lab]
        R.scalar(f"pct_explained_{lab.lower()}", 100 * (1 - p["Augmented IPW (doubly robust)"] / p["Unadjusted"]), "{:.0f}")

    # ---- Oster sensitivity
    orow = []
    for sex, lab in SEXES.items():
        s = d[d.fml == sex]
        o = C.oster(s, "hlth", "hi", covs, s.perweight.to_numpy(float), a["oster_rmax_multiplier"])
        orow.append({"Group": lab, "Uncontrolled": o["beta_short"], "R2 uncontrolled": o["r_short"], "Controlled": o["beta_long"],
                     "R2 controlled": o["r_long"], "Bias-adjusted (delta = 1)": o["beta_star"], "Delta for zero effect": o["delta_zero"]})
        R.scalar(f"oster_star_{lab.lower()}", o["beta_star"], "{:.3f}")
        R.scalar(f"oster_delta_{lab.lower()}", o["delta_zero"], "{:.2f}")
        R.scalar(f"r2_long_{lab.lower()}", o["r_long"], "{:.3f}")
    R.table("oster", pd.DataFrame(orow), "Coefficient stability (Oster 2019) with R2max = 1.3 x controlled R2",
            {"Uncontrolled": "{:.3f}", "R2 uncontrolled": "{:.3f}", "Controlled": "{:.3f}", "R2 controlled": "{:.3f}",
             "Bias-adjusted (delta = 1)": "{:.3f}", "Delta for zero effect": "{:.2f}"})

    # ---- heterogeneity by income, and a binary outcome
    hrow = []
    for sex, lab in SEXES.items():
        s = d[d.fml == sex].reset_index(drop=True)
        for inc_lab, msk in [("Family income below $50,000", s.inc < a["low_income_threshold"]), ("Family income $50,000 or more", s.inc >= a["low_income_threshold"])]:
            g = s[msk].reset_index(drop=True)
            f = lambda b: C.ate_aipw(b, "hlth", "hi", covs, C.propensity(b, covs, "hi", b.perweight.to_numpy(float), a["ps_clip"]), b.perweight.to_numpy(float))
            est = f(g)
            Bt = C.bootstrap_rows(g, f, a["n_boot"] // 2, seed + 7)
            lo, hi = np.percentile(Bt, [2.5, 97.5])
            hrow.append({"Group": lab, "Subgroup": inc_lab, "n": len(g), "Uninsured (%)": 100 * (1 - C.wmean(g.hi, g.perweight)),
                         "AIPW estimate": est, "Lower 95%": lo, "Upper 95%": hi})
        fg = lambda b: C.ate_aipw(b, "good", "hi", covs, C.propensity(b, covs, "hi", b.perweight.to_numpy(float), a["ps_clip"]), b.perweight.to_numpy(float))
        eg = fg(s)
        Bg = C.bootstrap_rows(s, fg, a["n_boot"] // 2, seed + 11)
        R.estimate(f"good_{lab.lower()}", {"estimate": 100 * eg, "ci_low": 100 * np.percentile(Bg, 2.5), "ci_high": 100 * np.percentile(Bg, 97.5)}, "{:.1f}")
        R.scalar(f"good_base_{lab.lower()}", 100 * C.wmean(s.good[s.hi == 0], s.perweight[s.hi == 0]), "{:.0f}")
    H = pd.DataFrame(hrow)
    R.table("heterogeneity", H, "Doubly robust estimates by family income", {"n": "{:,}", "Uninsured (%)": "{:.0f}",
            "AIPW estimate": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}"})
    for _, r in H.iterrows():
        key = ("low" if "below" in r.Subgroup else "high") + "_" + r.Group.lower()
        R.scalar(f"het_{key}", r["AIPW estimate"], "{:.3f}")
        R.scalar(f"het_{key}_ci", f"{r['AIPW estimate']:.3f} (95% CI {r['Lower 95%']:.3f} to {r['Upper 95%']:.3f})", "{}")
        R.scalar(f"unins_{key}", r["Uninsured (%)"], "{:.0f}")

    # ---- figures
    fig, ax = plots.figure(6.0, 3.2)
    names = list(store["Husbands"].keys())
    ys = np.arange(len(names))
    for j, lab in enumerate(SEXES.values()):
        sub = E[E.Group == lab].set_index("Estimator").loc[names]
        yy = ys + (0.17 if j == 0 else -0.17)
        ax.errorbar(sub.Estimate, yy, xerr=[sub.Estimate - sub["Lower 95%"], sub["Upper 95%"] - sub.Estimate], fmt="o",
                    color=plots.SERIES[j], markersize=4, capsize=2, linewidth=1.2, label=lab)
    ax.axvline(0, color=plots.MUTED, linewidth=0.8, linestyle="--")
    ax.set_yticks(ys, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in health index (insured minus uninsured), 95% CI")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    R.figure("estimates", plots.save(fig, root / "reports/figures/estimates"))

    fig, ax = plots.figure(5.6, 3.0)
    vb = BAL[BAL.Group == "Husbands"]
    vw = BAL[BAL.Group == "Wives"]
    yy = np.arange(len(covs))
    for j, (df_, lab) in enumerate([(vb, "Husbands"), (vw, "Wives")]):
        off = 0.12 if j == 0 else -0.12
        ax.scatter(df_.Before.abs(), yy + off, color=plots.SERIES[j], marker="o", s=22, label=f"{lab}, before")
        ax.scatter(df_["After IPW"].abs(), yy + off, color=plots.SERIES[j], marker="x", s=26, label=f"{lab}, after IPW")
    ax.axvline(0.1, color=plots.MUTED, linewidth=0.8, linestyle="--")
    ax.set_yticks(yy, [LABELS[c] for c in covs], fontsize=8)
    ax.set_xlabel("Absolute standardised mean difference")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    R.figure("balance", plots.save(fig, root / "reports/figures/balance"))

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
