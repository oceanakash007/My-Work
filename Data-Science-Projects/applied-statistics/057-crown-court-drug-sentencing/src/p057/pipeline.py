"""Gender and custody in Crown Court drug sentencing (England and Wales, 2012-2015).

    python -m p057.pipeline --config config.yaml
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
from . import sensitivity as S


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["prev"] = d.prev_convictions.fillna("Not recorded")
    R.scalar("n_cases", len(d), "{:,d}")
    R.scalar("pct_male", 100 * d.male.mean(), "{:.0f}")
    R.scalar("custody_male", 100 * d[d.male == 1].custody.mean(), "{:.1f}")
    R.scalar("custody_female", 100 * d[d.male == 0].custody.mean(), "{:.1f}")
    R.scalar("raw_gap", 100 * (d[d.male == 1].custody.mean() - d[d.male == 0].custody.mean()), "{:+.1f}")
    R.scalar("pct_prev_missing", 100 * d.prev_convictions.isna().mean(), "{:.0f}")
    R.scalar("n_first_with_prev", int(((d.first_offense == 1) & d.prev_convictions.notna()).sum()), "{:,d}")
    factors = [c for c in d.columns if c.startswith("drg_increasing") or c.startswith("drg_reducing")]
    R.scalar("n_factors", len(factors), "{:d}")
    for c, k in [("drg_culpability", "culp"), ("drg_class", "class")]:
        pass
    R.scalar("pct_female_lesser", 100 * (d[d.male == 0].drg_culpability == "Lesser role").mean(), "{:.0f}")
    R.scalar("pct_male_lesser", 100 * (d[d.male == 1].drg_culpability == "Lesser role").mean(), "{:.0f}")

    blocks = [("Sex only", "custody ~ male"),
              ("+ offence, drug class, culpability", "custody ~ male + C(offense) + C(drg_class) + C(drg_culpability)"),
              ("+ age, first offence, previous convictions", "custody ~ male + C(offense) + C(drg_class) + C(drg_culpability) + C(age) + first_offense + C(prev)"),
              ("+ 37 aggravating and mitigating factors", "custody ~ male + C(offense) + C(drg_class) + C(drg_culpability) + C(age) + first_offense + C(prev) + " + " + ".join(factors))]
    rows, fits = [], {}
    for name, f in blocks:
        fit = smf.logit(f, d).fit(disp=0, maxiter=300)
        ame = S.ame_binary(fit, d, "male")
        b = []
        rng = np.random.default_rng(seed)
        for _ in range(a["n_boot"] if name.startswith("+ 37") else 0):
            s = d.sample(frac=1, replace=True, random_state=int(rng.integers(1e9)))
            fb = smf.logit(f, s).fit(disp=0, maxiter=300)
            b.append(S.ame_binary(fb, s, "male"))
        lp = smf.ols(f, d).fit(cov_type="HC1")
        rows.append({"Model": name, "Odds ratio (male)": np.exp(fit.params["male"]),
                     "95% CI": f"{np.exp(fit.conf_int().loc['male', 0]):.2f}-{np.exp(fit.conf_int().loc['male', 1]):.2f}",
                     "AME (pp)": 100 * ame, "LPM coefficient (pp)": 100 * lp.params["male"], "Pseudo R2": fit.prsquared})
        fits[name] = (fit, lp, b)
    T = pd.DataFrame(rows)
    R.table("models", T, f"Association between being male and immediate custody (n = {len(d):,})",
            {"Odds ratio (male)": "{:.2f}", "AME (pp)": "{:+.1f}", "LPM coefficient (pp)": "{:+.1f}", "Pseudo R2": "{:.3f}"},
            note="AME: average marginal effect of being male on the probability of custody, percentage points. LPM: linear probability model with robust standard errors. Previous convictions coded with a 'not recorded' category.")
    for i, k in enumerate(["raw", "offence", "record", "full"]):
        R.scalar(f"ame_{k}", T.iloc[i]["AME (pp)"], "{:+.1f}")
        R.scalar(f"or_{k}", T.iloc[i]["Odds ratio (male)"], "{:.2f}")
    full_fit, full_lp, bs = fits[blocks[-1][0]]
    R.estimate("ame_full_b", {"estimate": T.iloc[-1]["AME (pp)"], "ci_low": 100 * np.percentile(bs, 2.5), "ci_high": 100 * np.percentile(bs, 97.5)}, "{:+.1f}")
    R.scalar("pct_explained", 100 * (1 - T.iloc[-1]["AME (pp)"] / T.iloc[0]["AME (pp)"]), "{:.0f}")

    # ---- sensitivity (Cinelli-Hazlett) on the full LPM
    t, dof = full_lp.tvalues["male"], int(full_lp.df_resid)
    R.scalar("lpm_t", t, "{:.1f}")
    R.scalar("partial_rtwo", 100 * S.partial_r2(t, dof), "{:.2f}")
    R.scalar("rv_one", 100 * S.robustness_value(t, dof), "{:.1f}")
    R.scalar("rv_alpha", 100 * S.robustness_value(t, dof, alpha=0.05), "{:.1f}")
    # benchmark: partial R2 of the strongest observed covariate block (culpability) with the outcome
    noc = smf.ols(blocks[-1][1].replace(" + C(drg_culpability)", ""), d).fit()
    R.scalar("bench_culp_r2y", 100 * (full_lp.rsquared - noc.rsquared) / (1 - noc.rsquared), "{:.1f}")
    nop = smf.ols(blocks[-1][1].replace(" + C(prev)", "").replace(" + first_offense", ""), d).fit()
    R.scalar("bench_record_r2y", 100 * (full_lp.rsquared - nop.rsquared) / (1 - nop.rsquared), "{:.1f}")

    # ---- complete-case check for previous convictions
    cc = d[d.prev_convictions.notna()].copy()
    keep = [c for c in factors if cc[c].sum() >= 5]
    fcc = smf.logit(blocks[-1][1].split(" + drg_")[0] + " + " + " + ".join(keep), cc).fit(disp=0, maxiter=300, method="bfgs")
    R.scalar("n_cc", len(cc), "{:,d}")
    R.scalar("ame_cc", 100 * S.ame_binary(fcc, cc, "male"), "{:+.1f}")

    # ---- heterogeneity by culpability and drug class
    het = []
    for var in ["drg_culpability", "drg_class"]:
        for lev, g in d.groupby(var):
            if (g.male == 0).sum() < 80:
                continue
            f_ = blocks[-1][1].replace(f" + C({var})", "")
            try:
                kg = [c for c in factors if g[c].sum() >= 5]
                fg = smf.logit(f_.split(" + drg_")[0] + " + " + " + ".join(kg), g).fit(disp=0, maxiter=500, method="bfgs")
                het.append({"Subgroup": f"{'Culpability' if var == 'drg_culpability' else 'Drug'}: {lev}", "Cases": len(g), "Women": int((g.male == 0).sum()),
                            "Raw gap (pp)": 100 * (g[g.male == 1].custody.mean() - g[g.male == 0].custody.mean()), "Adjusted AME (pp)": 100 * S.ame_binary(fg, g, "male")})
            except Exception:
                continue
    H = pd.DataFrame(het)
    R.table("het", H, "Gender gap in custody by culpability and drug class", {"Cases": "{:,d}", "Women": "{:,d}", "Raw gap (pp)": "{:+.1f}", "Adjusted AME (pp)": "{:+.1f}"},
            note="Adjusted AME from the full model fitted within each subgroup (subgroups with at least 80 women).")
    hs = H.set_index("Subgroup")
    for lev, k in [("Culpability: Lesser role", "lesser"), ("Culpability: Significant role", "signif")]:
        if lev in hs.index:
            R.scalar(f"het_{k}", hs.loc[lev, "Adjusted AME (pp)"], "{:+.1f}")

    # ---- figure
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].plot(range(len(T)), T["AME (pp)"], marker="o", color=plots.SERIES[0])
    axs[0].set_xticks(range(len(T)), ["Sex\nonly", "+ offence,\ndrug, role", "+ age,\nrecord", "+ guideline\nfactors"], fontsize=7)
    axs[0].set_ylabel("Male - female custody (pp)")
    axs[0].set_ylim(0, T["AME (pp)"].max() * 1.15)
    Hs = H.sort_values("Adjusted AME (pp)")
    yy = np.arange(len(Hs))
    axs[1].scatter(Hs["Raw gap (pp)"], yy, color=plots.NEUTRAL, s=14, label="Raw")
    axs[1].scatter(Hs["Adjusted AME (pp)"], yy, color=plots.SERIES[1], s=14, label="Adjusted")
    axs[1].axvline(0, color=plots.MUTED, linewidth=0.8)
    axs[1].set_yticks(yy, [s.split(": ")[1] for s in Hs.Subgroup], fontsize=6.5)
    axs[1].set_xlabel("Male - female custody (pp)")
    axs[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    R.figure("gap", plots.save(fig, root / "reports/figures/gap"))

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
