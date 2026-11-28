"""Pharmacy visits in Vietnam: overdispersion, clustering, and within- versus between-commune associations.

    python -m p007.pipeline --config config.yaml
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
from . import models as M


def irr_text(fit, term):
    b, se = fit.params[term], fit.bse[term]
    return f"{np.exp(b):.2f} ({np.exp(b - 1.96 * se):.2f}-{np.exp(b + 1.96 * se):.2f})"


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = M.prepare(raw)
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_communes", d.commune.nunique(), "{:d}")
    R.scalar("median_commune_size", d.groupby("commune").size().median(), "{:.0f}")
    R.scalar("pct_zero", 100 * (d.y == 0).mean(), "{:.1f}")
    R.scalar("mean_y", d.y.mean(), "{:.2f}")
    R.scalar("var_y", d.y.var(), "{:.2f}")
    R.scalar("pct_insured", 100 * d.insurance.mean(), "{:.1f}")
    R.scalar("lnhhexp_min", raw.lnhhexp.min(), "{:.2f}")

    desc = pd.DataFrame({
        "Variable": ["Pharmacy visits, mean (variance)", "Zero visits", "Health insurance", "Illnesses, mean",
                     "Illness days, mean", "Age, years, median (IQR)", "Female", "Married", "Education level, mean"],
        "Value": [f"{d.y.mean():.2f} ({d.y.var():.2f})", f"{100 * (d.y == 0).mean():.1f}%", f"{100 * d.insurance.mean():.1f}%",
                  f"{d.illness.mean():.2f}", f"{10 * d.illdays10.mean():.1f}",
                  f"{d.age_years.median():.0f} ({d.age_years.quantile(.25):.0f}-{d.age_years.quantile(.75):.0f})",
                  f"{100 * d.female.mean():.1f}%", f"{100 * d.married.mean():.1f}%", f"{d.educ.mean():.2f}"]})
    R.table("table1", desc, f"Characteristics of {len(d):,} individuals in {d.commune.nunique()} communes")

    with env.timer(timing, "fit_seconds"):
        pois_naive = M.poisson(d, cluster=False)
        pois = M.poisson(d, cluster=True)
        nb = M.negbin(d)
        fe = M.fixed_effects_poisson(d)
        mk = M.mundlak(d)
        ri = M.PoissonRandomIntercept(a["quadrature_nodes"]).fit(d)
    od = M.overdispersion_test(d, pois_naive)
    R.scalar("od_alpha", od["alpha"], "{:.2f}")
    R.scalar("od_t", od["t"], "{:.1f}")
    alpha = float(nb.params["alpha"])
    R.scalar("nb_alpha", alpha, "{:.2f}")
    R.scalar("ri_sigma", ri.sigma, "{:.2f}")
    R.scalar("ri_ratio_iqr", np.exp(ri.sigma * 1.349), "{:.2f}")      # ratio of commune rates, 75th vs 25th percentile

    se_ratio = (pois.bse / pois_naive.bse)[M.COVS]
    R.scalar("se_ratio_median", float(se_ratio.median()), "{:.2f}")
    R.scalar("se_ratio_max", float(se_ratio.max()), "{:.2f}")
    R.scalar("se_ratio_insurance", float(se_ratio["insurance"]), "{:.2f}")
    R.scalar("se_ratio_lnhhexp", float(se_ratio["lnhhexp"]), "{:.2f}")

    rows = []
    for t in M.COVS:
        rows.append({"Covariate": M.LABELS[t], "Poisson, naive SE": irr_text(pois_naive, t), "Poisson, cluster SE": irr_text(pois, t),
                     "Negative binomial": irr_text(nb, t), "Commune fixed effects": irr_text(fe, t),
                     "Random intercept (point)": f"{np.exp(ri.beta[t]):.2f}"})
    R.table("irr", pd.DataFrame(rows), "Incidence rate ratios (95% CI) for pharmacy visits under five models",
            note="Cluster-robust intervals are clustered by commune. Random-intercept estimates are shown as point "
                 "estimates; their purpose here is the commune variance.")
    for t, key in [("insurance", "ins"), ("lnhhexp", "hhexp"), ("illness", "ill"), ("educ", "educ"), ("female", "female")]:
        for fit, tag in [(pois, "pool"), (nb, "nb"), (fe, "fe")]:
            b, se = fit.params[t], fit.bse[t]
            R.estimate(f"irr_{key}_{tag}", {"estimate": np.exp(b), "ci_low": np.exp(b - 1.96 * se), "ci_high": np.exp(b + 1.96 * se)}, "{:.2f}")
        R.scalar(f"irr_{key}_ri", np.exp(ri.beta[t]), "{:.2f}")

    # within / between
    wb = []
    V = mk.cov_params()
    for t in M.MUNDLAK:
        w, m_ = mk.params[t], mk.params[f"{t}_cmean"]
        between = w + m_
        se_b = np.sqrt(V.loc[t, t] + V.loc[f"{t}_cmean", f"{t}_cmean"] + 2 * V.loc[t, f"{t}_cmean"])
        z = m_ / mk.bse[f"{t}_cmean"]
        from scipy.stats import norm
        wb.append({"Covariate": M.LABELS[t], "Within-commune IRR": np.exp(w), "W lower": np.exp(w - 1.96 * mk.bse[t]),
                   "W upper": np.exp(w + 1.96 * mk.bse[t]), "Between-commune IRR": np.exp(between),
                   "B lower": np.exp(between - 1.96 * se_b), "B upper": np.exp(between + 1.96 * se_b),
                   "p (within = between)": 2 * norm.sf(abs(z))})
        key = {"insurance": "ins", "lnhhexp": "hhexp", "illness": "ill", "educ": "educ"}[t]
        R.estimate(f"within_{key}", {"estimate": np.exp(w), "ci_low": np.exp(w - 1.96 * mk.bse[t]), "ci_high": np.exp(w + 1.96 * mk.bse[t])}, "{:.2f}")
        R.estimate(f"between_{key}", {"estimate": np.exp(between), "ci_low": np.exp(between - 1.96 * se_b), "ci_high": np.exp(between + 1.96 * se_b)}, "{:.2f}")
        R.scalar(f"p_wb_{key}", 2 * norm.sf(abs(z)), "{:.3f}")
    R.table("within_between", pd.DataFrame(wb), "Within- and between-commune incidence rate ratios (correlated random effects / Mundlak)",
            {"Within-commune IRR": "{:.2f}", "W lower": "{:.2f}", "W upper": "{:.2f}", "Between-commune IRR": "{:.2f}",
             "B lower": "{:.2f}", "B upper": "{:.2f}", "p (within = between)": lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"})

    # fit to the count distribution
    k = a["max_count_plot"]
    observed = np.append(np.bincount(np.minimum(d.y, k), minlength=k + 1)[:k], (d.y >= k).sum())
    e_pois = M.expected_count_frequencies(np.asarray(pois.mu), k)
    e_nb = M.expected_count_frequencies(np.asarray(nb.predict()), k, alpha)
    labels = [str(i) for i in range(k)] + [f"{k}+"]
    R.table("count_fit", pd.DataFrame({"Visits": labels, "Observed": observed, "Poisson expected": e_pois, "NB expected": e_nb}),
            "Observed and expected frequencies of pharmacy visit counts",
            {"Poisson expected": "{:,.0f}", "NB expected": "{:,.0f}", "Observed": "{:,}"})
    R.scalar("obs_zero", observed[0], "{:,}")
    R.scalar("pois_zero", e_pois[0], "{:,.0f}")
    R.scalar("nb_zero", e_nb[0], "{:,.0f}")
    R.scalar("aic_pois", pois_naive.aic, "{:,.0f}")
    R.scalar("aic_nb", nb.aic, "{:,.0f}")

    fig, ax = plots.figure(6.0, 3.3)
    x = np.arange(len(labels))
    ax.bar(x, np.sqrt(observed), 0.7, color=plots.NEUTRAL, label="Observed")
    ax.plot(x, np.sqrt(e_pois), "o-", color=plots.SERIES[1], label="Poisson expected")
    ax.plot(x, np.sqrt(e_nb), "o-", color=plots.SERIES[0], label="Negative binomial expected")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Pharmacy visits")
    ax.set_ylabel("Square root of frequency")
    ax.grid(axis="x", visible=False)
    ax.legend()
    R.figure("count_fit", plots.save(fig, root / "reports/figures/count_fit"))

    fig, ax = plots.figure(6.0, 3.0)
    wbdf = pd.DataFrame(wb)
    labs, est, lo, hi = [], [], [], []
    for r in wbdf.itertuples():
        labs += [f"{r.Covariate}, within", f"{r.Covariate}, between"]
        est += [r[2], r[5]]
        lo += [r[3], r[6]]
        hi += [r[4], r[7]]
    plots.forest(ax, labs, est, lo, hi, ref=1.0, log=True, xlabel="Incidence rate ratio (95% CI), log scale")
    R.figure("within_between", plots.save(fig, root / "reports/figures/within_between"))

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
