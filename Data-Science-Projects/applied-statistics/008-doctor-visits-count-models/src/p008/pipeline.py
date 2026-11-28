"""Physician visits in the RAND Health Insurance Experiment: choosing a count model, and does it matter?

    python -m p008.pipeline --config config.yaml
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
from sklearn.model_selection import GroupKFold

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import models as M

COVS = ["lc", "idp", "lpi", "fmde", "physlim", "ndisease", "health_good", "health_fair", "health_poor",
        "linc", "lfam", "educdec", "age10", "female", "child", "female_child", "black"]


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({
        "y": raw["mdu"].astype(int), "lc": raw["lc"], "idp": raw["idp"].astype(float), "lpi": raw["lpi"],
        "fmde": raw["fmde"], "physlim": raw["physlim"].astype(float), "ndisease": raw["ndisease"] / 10,
        "health_good": (raw["health"] == "good").astype(float), "health_fair": (raw["health"] == "fair").astype(float),
        "health_poor": (raw["health"] == "poor").astype(float), "linc": raw["linc"], "lfam": raw["lfam"],
        "educdec": raw["educdec"] / 4, "age10": raw["age"] / 10, "female": (raw["sex"] == "female").astype(float),
        "child": raw["child"].astype(float), "black": raw["black"].astype(float)})
    d["female_child"] = d["female"] * d["child"]
    d["pid"] = person_ids(raw)
    return d


def person_ids(raw: pd.DataFrame) -> np.ndarray:
    """Reconstruct person identifiers: consecutive rows with identical time-invariant fields and age + 1."""
    inv = ["lc", "idp", "lpi", "fmde", "linc", "lfam", "educdec", "sex", "black", "ndisease", "physlim", "health"]
    same = raw[inv].eq(raw[inv].shift()).all(axis=1)
    step = (raw["age"] - raw["age"].shift()).round(2).between(0.99, 1.01)
    return (~(same & step)).cumsum().to_numpy()


def design(d):
    return sm.add_constant(d[COVS], has_constant="add")


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = prepare(raw)
    X, y = design(d), d["y"]
    sizes = d.groupby("pid").size()
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_persons", d.pid.nunique(), "{:,}")
    R.scalar("pct_size_3_5", 100 * sizes.isin([3, 5]).mean(), "{:.0f}")
    R.scalar("pct_zero", 100 * (y == 0).mean(), "{:.1f}")
    R.scalar("mean_y", y.mean(), "{:.2f}")
    R.scalar("var_y", y.var(), "{:.1f}")
    R.scalar("max_y", int(y.max()), "{:d}")

    # ---- fit all models on all data
    fits = {}
    with env.timer(timing, "fit_seconds"):
        for cls in M.ALL:
            fits[cls.name] = cls().fit(X, y)
    ll = {n: f.logpmf(X, y) for n, f in fits.items()}
    rows = []
    for n, f in fits.items():
        L = ll[n].sum()
        rows.append({"Model": n, "Parameters": f.n_params, "Log-likelihood": L, "AIC": -2 * L + 2 * f.n_params,
                     "BIC": -2 * L + np.log(len(y)) * f.n_params})
    fitdf = pd.DataFrame(rows)
    best_bic = fitdf.sort_values("BIC").Model.iloc[0]
    R.scalar("best_bic", best_bic, "{}")
    lc = fits["Latent class NB2 (2 classes)"]
    m1, m2 = lc.class_means(X)
    R.scalar("lc_pi_low", 100 * lc.pi, "{:.0f}")
    R.scalar("lc_mean_low", np.mean(m1), "{:.2f}")
    R.scalar("lc_mean_high", np.mean(m2), "{:.2f}")

    # ---- grouped cross-validation by person: out-of-sample log score
    cvll = {n: np.zeros(len(y)) for n in fits}
    with env.timer(timing, "cv_seconds"):
        for tr, te in GroupKFold(a["cv_folds"]).split(X, y, d.pid):
            for cls in M.ALL:
                f = cls().fit(X.iloc[tr], y.iloc[tr])
                cvll[cls.name][te] = f.logpmf(X.iloc[te], y.iloc[te])
    fitdf["CV log score per obs"] = [cvll[n].mean() for n in fitdf.Model]
    best_cv = fitdf.sort_values("CV log score per obs", ascending=False).Model.iloc[0]
    R.scalar("best_cv", best_cv, "{}")
    # paired difference in CV log score versus NB2, clustered bootstrap over persons
    rng = np.random.default_rng(seed)
    uniq = np.unique(d.pid)
    members = pd.Series(np.arange(len(d))).groupby(d.pid.values).apply(np.array).to_dict()
    boot_idx = [np.concatenate([members[p] for p in rng.choice(uniq, len(uniq))]) for _ in range(a["n_boot"])]
    base = cvll["Negative binomial (NB2)"]
    dif = []
    for n in fitdf.Model:
        diff = cvll[n] - base
        bs = [diff[i].mean() for i in boot_idx]
        dif.append((diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    fitdf["CV score vs NB2"] = [f"{e:+.4f} ({lo:+.4f} to {hi:+.4f})" for e, lo, hi in dif]
    R.table("model_fit", fitdf, "Fit of six count models: in-sample information criteria and person-grouped cross-validated log score",
            {"Log-likelihood": "{:,.0f}", "AIC": "{:,.0f}", "BIC": "{:,.0f}", "CV log score per obs": "{:.4f}"},
            note=f"{a['cv_folds']}-fold cross-validation grouped by reconstructed person; interval from {a['n_boot']} "
                 "cluster-bootstrap resamples of persons. Higher log score is better.")
    for n, (e, lo, hi) in zip(fitdf.Model, dif):
        key = {"Poisson": "pois", "Negative binomial (NB2)": "nb", "Zero-inflated Poisson": "zip", "Zero-inflated NB2": "zinb",
               "Hurdle NB2": "hnb", "Latent class NB2 (2 classes)": "lcnb"}[n]
        R.estimate(f"cvdiff_{key}", {"estimate": e, "ci_low": lo, "ci_high": hi}, "{:+.4f}")
        R.scalar(f"bic_{key}", fitdf.set_index("Model").loc[n, "BIC"], "{:,.0f}")
        R.scalar(f"cv_{key}", fitdf.set_index("Model").loc[n, "CV log score per obs"], "{:.4f}")

    v = M.vuong(ll["Hurdle NB2"], ll["Zero-inflated NB2"], fits["Hurdle NB2"].n_params, fits["Zero-inflated NB2"].n_params)
    R.scalar("vuong_hnb_zinb", v["statistic"], "{:.2f}")
    v2 = M.vuong(ll["Latent class NB2 (2 classes)"], ll["Hurdle NB2"], lc.n_params, fits["Hurdle NB2"].n_params)
    R.scalar("vuong_lc_hnb", v2["statistic"], "{:.2f}")

    # ---- distributional fit: observed vs expected frequencies
    bins = [0, 1, 2, 3, 4, 5, 6, 8, 11, 16, 21, 1000]
    labels = ["0", "1", "2", "3", "4", "5", "6-7", "8-10", "11-15", "16-20", "21+"]
    obs_counts = np.histogram(y, bins=bins)[0]
    kmax = int(y.max()) + 1
    exp = {}
    for n, f in fits.items():
        P = f.pmf_matrix(X, kmax)
        tot = P.sum(axis=0)
        tot[-1] += len(y) - tot.sum()
        exp[n] = np.array([tot[lo:min(hi, kmax)].sum() for lo, hi in zip(bins[:-1], bins[1:])])
    ftab = pd.DataFrame({"Visits": labels, "Observed": obs_counts, **{n: exp[n] for n in fits}})
    R.table("frequencies", ftab, "Observed and expected frequencies of physician visits",
            {n: "{:,.0f}" for n in fits} | {"Observed": "{:,}"})
    R.scalar("obs_zero", obs_counts[0], "{:,}")
    R.scalar("pois_zero", exp["Poisson"][0], "{:,.0f}")

    fig, ax = plots.figure(6.4, 3.4)
    xx = np.arange(len(labels))
    ax.bar(xx, np.sqrt(obs_counts), 0.7, color=plots.NEUTRAL, label="Observed")
    for (n, col) in zip(["Poisson", "Negative binomial (NB2)", "Hurdle NB2", "Latent class NB2 (2 classes)"], plots.SERIES):
        ax.plot(xx, np.sqrt(exp[n]), "o-", color=col, markersize=3, linewidth=1.4, label=n)
    ax.set_xticks(xx, labels)
    ax.set_xlabel("Physician visits per year")
    ax.set_ylabel("Square root of frequency")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7)
    R.figure("frequencies", plots.save(fig, root / "reports/figures/frequencies"))

    # ---- does the choice change the policy answer? Free care vs 95% coinsurance
    lc95 = float(np.log(96))
    X0, X95 = X.assign(lc=0.0), X.assign(lc=lc95)

    def policy(f):
        m0, m95 = f.mean(X0), f.mean(X95)
        return m0.mean(), m95.mean(), m95.mean() / m0.mean() - 1

    pol = {n: policy(f) for n, f in fits.items()}
    # cluster bootstrap of the policy effect for three models
    with env.timer(timing, "policy_bootstrap_seconds"):
        pb = {n: [] for n in ["Poisson", "Negative binomial (NB2)", "Hurdle NB2"]}
        for i in boot_idx[: a["n_boot_policy"]]:
            Xi, yi = X.iloc[i], y.iloc[i]
            for cls in (M.Poisson, M.NegBin, M.HurdleNB):
                try:
                    f = cls().fit(Xi, yi)
                    pb[cls.name].append(policy(f)[2])
                except Exception:
                    pass
    prow = []
    for n, (m0, m95, rel) in pol.items():
        ci = f"{100 * np.percentile(pb[n], 2.5):.1f} to {100 * np.percentile(pb[n], 97.5):.1f}" if n in pb and pb[n] else "not computed"
        prow.append({"Model": n, "Mean visits, free care": m0, "Mean visits, 95% coinsurance": m95,
                     "Change (%)": 100 * rel, "95% CI (%)": ci})
    R.table("policy", pd.DataFrame(prow), "Predicted annual physician visits under free care and 95% coinsurance, averaged over the sample",
            {"Mean visits, free care": "{:.2f}", "Mean visits, 95% coinsurance": "{:.2f}", "Change (%)": "{:+.1f}"},
            note=f"Intervals from {a['n_boot_policy']} cluster-bootstrap resamples of persons (computed for three models).")
    rels = np.array([100 * p[2] for p in pol.values()])
    R.scalar("policy_min", rels.min(), "{:.1f}")
    R.scalar("policy_max", rels.max(), "{:.1f}")
    for n, key in [("Poisson", "pois"), ("Negative binomial (NB2)", "nb"), ("Hurdle NB2", "hnb")]:
        R.estimate(f"policy_{key}", {"estimate": 100 * pol[n][2], "ci_low": 100 * np.percentile(pb[n], 2.5),
                                     "ci_high": 100 * np.percentile(pb[n], 97.5)}, "{:.1f}")
    R.scalar("n_boot_policy", a["n_boot_policy"], "{:d}")

    # coefficient table for the hurdle model (policy-relevant terms)
    hb = fits["Hurdle NB2"].r
    names = list(X.columns)
    par = hb.params
    keep = [i for i, nm in enumerate(par.index) if any(nm.endswith(t) for t in ["lc", "idp", "lpi", "physlim", "ndisease", "health_poor", "linc", "female", "child"])]
    hdf = pd.DataFrame({"Parameter": [par.index[i] for i in keep], "Estimate": par.iloc[keep].values, "SE": hb.bse.iloc[keep].values})
    R.table("hurdle_coefs", hdf, "Selected coefficients of the hurdle NB2 model (zero part and truncated count part)",
            {"Estimate": "{:.3f}", "SE": "{:.3f}"})

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.meta.update({"config": cfg, "versions": env.versions(), "timing": timing})
    R.write()
    print((root / "reports/results.md").read_text())
    print(json.dumps(timing))


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
