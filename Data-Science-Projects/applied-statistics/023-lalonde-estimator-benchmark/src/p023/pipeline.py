"""Can observational estimators recover the NSW experimental effect? LaLonde / Dehejia-Wahba benchmark.

    python -m p023.pipeline --config config.yaml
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
from . import estimators as E


def all_estimates(y, t, X, e, cfg, trim_mask=None):
    a = cfg["analysis"]
    if trim_mask is not None:
        y, t, X, e = y[trim_mask], t[trim_mask], X[trim_mask], e[trim_mask]
    cal = a["caliper_sd"] * np.std(np.log(e / (1 - e)))
    return {"Difference in means": E.naive(y, t), "Regression adjustment": E.ols(y, t, X),
            "Propensity score matching (1:1, caliper)": E.nn_match_att(y, t, e, cal)[0],
            "Inverse probability weighting (ATT)": E.ipw_att(y, t, e), "Doubly robust (AIPW, ATT)": E.aipw_att(y, t, X, e),
            "Entropy balancing": E.entropy_att(y, t, X)[0]}


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    nsw = read_rd(cfg["data"]["experiment"], root / "data")
    cps = read_rd(cfg["data"]["observational"], root / "data")
    R.scalar("n_treated", int((nsw.treat == 1).sum()), "{:,}")
    R.scalar("n_exp_controls", int((nsw.treat == 0).sum()), "{:,}")
    R.scalar("n_cps", len(cps), "{:,}")

    # ---- experimental benchmark
    tr = nsw[nsw.treat == 1]
    exp_y, exp_t = nsw.re78.to_numpy(), nsw.treat.to_numpy(float)
    bench = E.naive(exp_y, exp_t)
    bench_adj = E.ols(exp_y, exp_t, E.features(nsw, "basic").to_numpy())
    bb = []
    for _ in range(a["n_boot"]):
        i = rng.integers(0, len(nsw), len(nsw))
        bb.append(E.naive(exp_y[i], exp_t[i]))
    R.estimate("bench", {"estimate": bench, "ci_low": np.percentile(bb, 2.5), "ci_high": np.percentile(bb, 97.5)}, "{:,.0f}")
    R.scalar("bench_adj", bench_adj, "{:,.0f}")

    # ---- covariate comparison
    rows = []
    for c, lab in [("age", "Age"), ("educ", "Years of education"), ("black", "Black"), ("hisp", "Hispanic"), ("marr", "Married"),
                   ("nodegree", "No high-school degree"), ("re74", "Earnings 1974 ($)"), ("re75", "Earnings 1975 ($)")]:
        rows.append({"Characteristic": lab, "NSW treated": tr[c].mean(), "NSW controls": nsw[nsw.treat == 0][c].mean(), "CPS controls": cps[c].mean(),
                     "SMD treated vs CPS": (tr[c].mean() - cps[c].mean()) / np.sqrt((tr[c].var() + cps[c].var()) / 2)})
    C = pd.DataFrame(rows)
    fm = lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}"
    R.table("covariates", C, "Characteristics of NSW participants and the CPS comparison group", {"NSW treated": fm, "NSW controls": fm, "CPS controls": fm, "SMD treated vs CPS": "{:.2f}"})
    R.scalar("max_smd", C["SMD treated vs CPS"].abs().max(), "{:.1f}")
    R.scalar("re75_tr", tr.re75.mean(), "{:,.0f}")
    R.scalar("re75_cps", cps.re75.mean(), "{:,.0f}")

    # ---- observational sample: NSW treated + CPS controls
    obs = pd.concat([tr, cps], ignore_index=True)
    y, t = obs.re78.to_numpy(), obs.treat.to_numpy(float)
    res = []
    with env.timer(timing, "boot_seconds"):
        for spec, spec_lab in [("basic", "LaLonde covariates"), ("dw", "Dehejia-Wahba covariates")]:
            X = E.features(obs, spec).to_numpy()
            e = E.pscore(X, t, a["ps_clip"])
            trim = (e >= a["trim"][0]) & (e <= a["trim"][1])
            # experimental benchmark for the trimmed subpopulation: apply the same propensity model to NSW units
            Zo = sm.add_constant(X, has_constant="add")
            pm = sm.Logit(t, Zo).fit(disp=0, maxiter=500, method="bfgs")
            Xn = E.features(nsw, spec).to_numpy()
            en = pm.predict(sm.add_constant(Xn, has_constant="add"))
            keep = (en >= a["trim"][0]) & (en <= a["trim"][1])
            bt = E.naive(exp_y[keep], exp_t[keep])
            bts = []
            for _ in range(a["n_boot"]):
                i = rng.choice(np.flatnonzero(keep), keep.sum())
                bts.append(E.naive(exp_y[i], exp_t[i]))
            R.estimate(f"bench_trim_{spec}", {"estimate": bt, "ci_low": np.percentile(bts, 2.5), "ci_high": np.percentile(bts, 97.5)}, "{:,.0f}")
            R.scalar(f"n_bench_trim_{spec}", int(keep.sum()), "{:d}")
            if spec == "dw":
                R.scalar("pct_cps_low_ps", 100 * np.mean(e[t == 0] < 0.01), "{:.1f}")
                R.scalar("n_trim_treated", int((trim & (t == 1)).sum()), "{:d}")
                R.scalar("n_trim_controls", int((trim & (t == 0)).sum()), "{:,}")
                R.scalar("ps_median_tr", float(np.median(e[t == 1])), "{:.2f}")
                eb = E.entropy_att(y, t, X)
                R.scalar("eb_imbalance", eb[1], "{:.1e}")
                ps_for_fig = (e.copy(), t.copy())
            for trimmed in (False, True):
                mask = trim if trimmed else None
                pt = all_estimates(y, t, X, e, cfg, mask)
                draws = []
                for _ in range(a["n_boot"]):
                    i = np.r_[rng.choice(np.flatnonzero(t == 1), int((t == 1).sum())), rng.choice(np.flatnonzero(t == 0), int((t == 0).sum()))]
                    yb, tb, Xb = y[i], t[i], X[i]
                    eb_ = E.pscore(Xb, tb, a["ps_clip"])
                    mb = ((eb_ >= a["trim"][0]) & (eb_ <= a["trim"][1])) if trimmed else None
                    draws.append(all_estimates(yb, tb, Xb, eb_, cfg, mb))
                D = pd.DataFrame(draws)
                if trimmed:
                    R.scalar(f"boot_fail_{spec}", int(D.isna().any(axis=1).sum()), "{:d}")
                for k, v in pt.items():
                    res.append({"Covariates": spec_lab, "Common support trimming": "yes" if trimmed else "no", "Estimator": k, "Estimate": v,
                                "Lower 95%": np.nanpercentile(D[k], 2.5), "Upper 95%": np.nanpercentile(D[k], 97.5), "Bias vs experiment": v - bench})
                print(spec, trimmed, f"{time.time() - t0:.0f}s", flush=True)
    T = pd.DataFrame(res)
    R.table("estimates", T, f"Estimated effect of NSW on 1978 earnings (ATT, US$) using CPS controls; experimental benchmark ${bench:,.0f}",
            {"Estimate": "{:,.0f}", "Lower 95%": "{:,.0f}", "Upper 95%": "{:,.0f}", "Bias vs experiment": "{:+,.0f}"},
            note=f"Trimming keeps observations with propensity score in [{a['trim'][0]}, {a['trim'][1]}]. Percentile bootstrap ({a['n_boot']} resamples, stratified by group, propensity score re-estimated).")
    T["covers"] = (T["Lower 95%"] <= bench) & (T["Upper 95%"] >= bench)
    R.scalar("n_cover", int(T.covers.sum()), "{:d}")
    R.scalar("n_est", len(T), "{:d}")
    g = lambda spec, trim_, est: T[(T.Covariates == spec) & (T["Common support trimming"] == trim_) & (T.Estimator == est)].iloc[0]
    keys = {"Difference in means": "naive", "Regression adjustment": "ols", "Propensity score matching (1:1, caliper)": "psm",
            "Inverse probability weighting (ATT)": "ipw", "Doubly robust (AIPW, ATT)": "aipw", "Entropy balancing": "eb"}
    for spec, sk in [("LaLonde covariates", "b"), ("Dehejia-Wahba covariates", "d")]:
        for tr_, tk in [("no", "n"), ("yes", "t")]:
            for est, ek in keys.items():
                r = g(spec, tr_, est)
                R.estimate(f"{ek}_{sk}{tk}", {"estimate": r.Estimate, "ci_low": r["Lower 95%"], "ci_high": r["Upper 95%"]}, "{:,.0f}")
    sub = T[T.Estimator != "Difference in means"]
    R.scalar("mae_basic", sub[sub.Covariates == "LaLonde covariates"]["Bias vs experiment"].abs().mean(), "{:,.0f}")
    R.scalar("mae_dw", sub[sub.Covariates == "Dehejia-Wahba covariates"]["Bias vs experiment"].abs().mean(), "{:,.0f}")
    R.scalar("range_dw_min", sub[sub.Covariates == "Dehejia-Wahba covariates"].Estimate.min(), "{:,.0f}")
    R.scalar("range_dw_max", sub[sub.Covariates == "Dehejia-Wahba covariates"].Estimate.max(), "{:,.0f}")

    # ---- figures
    fig, ax = plots.figure(6.4, 4.2)
    lab = [f"{r.Estimator} | {'DW' if r.Covariates.startswith('Dehejia') else 'LaLonde'}{', trimmed' if r['Common support trimming'] == 'yes' else ''}"
           for _, r in T.iterrows()]
    plots.forest(ax, lab, T.Estimate.to_numpy(), T["Lower 95%"].to_numpy(), T["Upper 95%"].to_numpy(), ref=bench,
                 xlabel="Estimated effect on 1978 earnings (US$); dotted line = experimental benchmark")
    ax.tick_params(axis="y", labelsize=6)
    R.figure("estimates", plots.save(fig, root / "reports/figures/estimates"))

    e, tt = ps_for_fig
    fig, ax = plots.figure(5.4, 2.8)
    bins = np.linspace(0, 1, 41)
    ax.hist(e[tt == 0], bins=bins, color=plots.SERIES[1], label="CPS controls", alpha=0.9)
    ax.hist(e[tt == 1], bins=bins, color=plots.SERIES[0], label="NSW treated", alpha=0.9)
    ax.set_yscale("log")
    plots.log_axis(ax, "y")
    ax.set_xlabel("Estimated propensity score (Dehejia-Wahba specification)")
    ax.set_ylabel("Count (log scale)")
    ax.legend(fontsize=7, frameon=False)
    R.figure("overlap", plots.save(fig, root / "reports/figures/overlap"))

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
