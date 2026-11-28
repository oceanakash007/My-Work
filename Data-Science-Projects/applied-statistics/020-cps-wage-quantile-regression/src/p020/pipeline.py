"""Returns to education across the wage distribution: quantile regression on CPS 1988 men.

    python -m p020.pipeline --config config.yaml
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
from . import qr


def pct(b):
    """Log-point coefficient to percentage effect."""
    return 100 * (np.exp(b) - 1)


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["lw"] = np.log(d["wage"])
    X = qr.design(d)
    y = d["lw"].to_numpy()
    R.scalar("n", len(d), "{:,}")
    R.scalar("pct_afam", 100 * (d.ethnicity == "afam").mean(), "{:.1f}")
    R.scalar("n_negexp", int((d.experience < 0).sum()), "{:d}")
    R.scalar("median_wage", d.wage.median(), "{:.0f}")
    R.scalar("p10_wage", d.wage.quantile(0.1), "{:.0f}")
    R.scalar("p90_wage", d.wage.quantile(0.9), "{:.0f}")

    # ---- OLS and quantile regressions
    ols = sm.OLS(y, X).fit(cov_type="HC1")
    R.estimate("ols_edu", {"estimate": 100 * ols.params["education"], "ci_low": 100 * ols.conf_int().loc["education", 0],
                           "ci_high": 100 * ols.conf_int().loc["education", 1]}, "{:.1f}")
    rows = []
    fits = {}
    with env.timer(timing, "qr_seconds"):
        for q in a["quantiles"]:
            f = qr.fit_qr(y, X, q)
            fits[q] = f
            ci = f.conf_int()
            for c in ["education", "afam", "experience"]:
                rows.append({"q": q, "coef": c, "b": f.params[c], "lo": ci.loc[c, 0], "hi": ci.loc[c, 1]})
    Q = pd.DataFrame(rows)
    E = Q[Q.coef == "education"].set_index("q")
    A = Q[Q.coef == "afam"].set_index("q")
    tab = pd.DataFrame({"Quantile": E.index, "Education (log points x 100)": 100 * E.b, "Lower 95%": 100 * E.lo, "Upper 95%": 100 * E.hi,
                        "African American (% difference)": pct(A.b), "AA lower": pct(A.lo), "AA upper": pct(A.hi)})
    tab = pd.concat([tab, pd.DataFrame([{"Quantile": "OLS (mean)", "Education (log points x 100)": 100 * ols.params["education"],
                                         "Lower 95%": 100 * ols.conf_int().loc["education", 0], "Upper 95%": 100 * ols.conf_int().loc["education", 1],
                                         "African American (% difference)": pct(ols.params["afam"]), "AA lower": pct(ols.conf_int().loc["afam", 0]),
                                         "AA upper": pct(ols.conf_int().loc["afam", 1])}])], ignore_index=True)
    R.table("quantile_coefs", tab, "Return to a year of education and the African American wage gap across the conditional log-wage distribution",
            {"Quantile": lambda v: v if isinstance(v, str) else f"{v:.2f}", "Education (log points x 100)": "{:.2f}", "Lower 95%": "{:.2f}",
             "Upper 95%": "{:.2f}", "African American (% difference)": "{:.1f}", "AA lower": "{:.1f}", "AA upper": "{:.1f}"},
            note="Mincer specification with quadratic potential experience, SMSA, part-time and region. Quantile regression intervals use the kernel sandwich estimator.")
    for q, key in [(0.1, "ten"), (0.5, "fifty"), (0.9, "ninety")]:
        R.estimate(f"edu_{key}", {"estimate": 100 * E.loc[q, "b"], "ci_low": 100 * E.loc[q, "lo"], "ci_high": 100 * E.loc[q, "hi"]}, "{:.1f}")
        R.estimate(f"aa_{key}", {"estimate": pct(A.loc[q, "b"]), "ci_low": pct(A.loc[q, "lo"]), "ci_high": pct(A.loc[q, "hi"])}, "{:.1f}")
    R.estimate("aa_ols", {"estimate": pct(ols.params["afam"]), "ci_low": pct(ols.conf_int().loc["afam", 0]), "ci_high": pct(ols.conf_int().loc["afam", 1])}, "{:.1f}")

    # ---- bootstrap test: is the education return larger at the top?
    with env.timer(timing, "boot_seconds"):
        B = qr.boot_coef(y, X, [0.1, 0.5, 0.9], "education", a["n_boot"], seed)
    diff = 100 * (E.loc[0.9, "b"] - E.loc[0.1, "b"])
    bd = 100 * (B[:, 2] - B[:, 0])
    R.estimate("edu_diff", {"estimate": diff, "ci_low": np.percentile(bd, 2.5), "ci_high": np.percentile(bd, 97.5)}, "{:.1f}")
    R.scalar("edu_diff_p", min(1.0, 2 * min(np.mean(bd <= 0), np.mean(bd >= 0)) + 1 / a["n_boot"]), "{:.2f}")
    d2 = 100 * (E.loc[0.9, "b"] - E.loc[0.5, "b"])
    b2 = 100 * (B[:, 2] - B[:, 1])
    R.estimate("edu_diff_upper", {"estimate": d2, "ci_low": np.percentile(b2, 2.5), "ci_high": np.percentile(b2, 97.5)}, "{:.1f}")

    # ---- nonlinearity in schooling: credential effects at the median
    Xd = X.drop(columns="education").copy()
    edu = d["education"]
    Xd["education"] = edu.astype(float)
    Xd["hs_degree"] = (edu >= 12).astype(float)
    Xd["college_degree"] = (edu >= 16).astype(float)
    fmed = qr.fit_qr(y, Xd, 0.5)
    fo = sm.OLS(y, Xd).fit(cov_type="HC1")
    R.estimate("sheep_hs", {"estimate": pct(fmed.params["hs_degree"]), "ci_low": pct(fmed.conf_int().loc["hs_degree", 0]),
                            "ci_high": pct(fmed.conf_int().loc["hs_degree", 1])}, "{:.1f}")
    R.estimate("sheep_col", {"estimate": pct(fmed.params["college_degree"]), "ci_low": pct(fmed.conf_int().loc["college_degree", 0]),
                             "ci_high": pct(fmed.conf_int().loc["college_degree", 1])}, "{:.1f}")
    R.scalar("sheep_slope", 100 * fmed.params["education"], "{:.1f}")
    R.scalar("sheep_col_ols", pct(fo.params["college_degree"]), "{:.1f}")

    # ---- Machado-Mata decomposition of the African American - white gap
    w, b = d.ethnicity == "cauc", d.ethnicity == "afam"
    Xn = qr.design(d, ethnicity=False)
    grid = np.linspace(0.02, 0.98, a["mm_grid"])
    with env.timer(timing, "mm_seconds"):
        own_w, own_b, cf = qr.machado_mata(y[w], Xn[w].to_numpy(), y[b], Xn[b].to_numpy(), grid, a["mm_draws"], rng)
    mrow = []
    for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
        qw, qb, qc = np.quantile(own_w, q), np.quantile(own_b, q), np.quantile(cf, q)
        tot = qw - qb
        mrow.append({"Quantile": q, "Total gap (log points)": tot, "Characteristics": qw - qc, "Coefficients": qc - qb,
                     "Share due to coefficients": (qc - qb) / tot,
                     "Observed white": np.quantile(y[w], q) , "Observed AA": np.quantile(y[b], q)})
    MM = pd.DataFrame(mrow)
    R.table("decomposition", MM[["Quantile", "Total gap (log points)", "Characteristics", "Coefficients", "Share due to coefficients"]],
            "Machado-Mata decomposition of the white minus African American log-wage gap",
            {"Quantile": "{:.2f}", "Total gap (log points)": "{:.3f}", "Characteristics": "{:.3f}", "Coefficients": "{:.3f}",
             "Share due to coefficients": lambda v: f"{100 * v:.0f}%"},
            note=f"Counterfactual: African American characteristics paid with white quantile coefficients ({len(grid)} quantiles, {a['mm_draws']:,} draws).")
    for q, key in [(0.1, "ten"), (0.5, "fifty"), (0.9, "ninety")]:
        r = MM.set_index("Quantile").loc[q]
        R.scalar(f"mm_gap_{key}", r["Total gap (log points)"], "{:.3f}")
        R.scalar(f"mm_coef_{key}", 100 * r["Share due to coefficients"], "{:.0f}")
        R.scalar(f"mm_check_{key}", r["Observed white"] - r["Observed AA"], "{:.3f}")

    # ---- figures
    fig, axes = plots.figure(6.6, 2.8, ncols=2)
    for ax, (S, ttl, f, ref) in zip(axes, [(E, "Return to a year of education (%)", lambda v: 100 * v, 100 * ols.params["education"]),
                                           (A, "African American wage difference (%)", pct, pct(ols.params["afam"]))]):
        ax.fill_between(S.index, f(S.lo), f(S.hi), color=plots.SEQ[0], linewidth=0)
        ax.plot(S.index, f(S.b), color=plots.SERIES[0], marker="o", markersize=3.5)
        ax.axhline(ref, color=plots.SERIES[1], linestyle="--", linewidth=1, label="OLS")
        ax.set_xlabel("Quantile of conditional log wage")
        ax.set_title(ttl, loc="left", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False)
    R.figure("coefs", plots.save(fig, root / "reports/figures/coefs"))

    fig, ax = plots.figure(5.4, 2.8)
    qs = np.linspace(0.05, 0.95, 19)
    tot = np.quantile(own_w, qs) - np.quantile(own_b, qs)
    coef = np.quantile(cf, qs) - np.quantile(own_b, qs)
    ax.plot(qs, tot, color=plots.NEUTRAL, marker="o", markersize=3, label="Total gap")
    ax.plot(qs, tot - coef, color=plots.SERIES[0], marker="s", markersize=3, label="Characteristics")
    ax.plot(qs, coef, color=plots.SERIES[1], marker="^", markersize=3, label="Coefficients")
    ax.axhline(0, color=plots.MUTED, linewidth=0.8)
    ax.set_xlabel("Quantile of the log-wage distribution")
    ax.set_ylabel("Log points")
    ax.legend(fontsize=7, frameon=False)
    R.figure("decomposition", plots.save(fig, root / "reports/figures/decomposition"))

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
