"""Free light chains and all-cause mortality: association, dose-response, timing, causes, and prediction.

    python -m p004.pipeline --config config.yaml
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
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.model_selection import KFold
from sksurv.metrics import brier_score, concordance_index_ipcw
from sksurv.util import Surv

from dsr import env, plots, report, stats as S
from dsr.fetch import read_rd
from . import analysis as A


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = A.prepare(read_rd(cfg["data"]["source"], root / "data"))
    age_sp = A.SplineBasis(d["age"], a["spline_df"], "age")
    flc_sp = A.SplineBasis(d["log2_flc"], a["spline_df"], "flc")
    R.scalar("n", len(d), "{:,}")
    R.scalar("deaths", int(d.event.sum()), "{:,}")
    R.scalar("creat_missing_pct", 100 * d.creatinine.isna().mean(), "{:.1f}")
    R.scalar("median_fu_years", d.time.median() / 365.25, "{:.1f}")
    R.scalar("n_mgus", int(d.mgus.sum()), "{:,}")
    R.scalar("top_decile_cut", d.loc[d.top_decile == 1, "flc"].min(), "{:.2f}")
    R.scalar("corr_flc_creat", d[["log2_flc", "log_creat"]].corr().iloc[0, 1], "{:.2f}")

    def summ(x):
        q = lambda s: f"{s.median():.2f} ({s.quantile(.25):.2f}-{s.quantile(.75):.2f})"
        return [f"{len(x):,}", f"{x.age.median():.0f} ({x.age.quantile(.25):.0f}-{x.age.quantile(.75):.0f})",
                f"{100 * x.male.mean():.1f}%", q(x.flc), q(x.creatinine.dropna()), f"{100 * x.creatinine.isna().mean():.1f}%",
                f"{100 * x.mgus.mean():.1f}%", f"{x.event.sum():,} ({100 * x.event.mean():.1f}%)"]
    R.table("table1", pd.DataFrame({
        "Characteristic": ["People", "Age, median (IQR)", "Male", "FLC kappa+lambda mg/l, median (IQR)",
                           "Creatinine mg/dl, median (IQR)", "Creatinine missing", "MGUS", "Deaths"],
        "FLC deciles 1-9": summ(d[d.top_decile == 0]), "FLC top decile": summ(d[d.top_decile == 1]),
        "All": summ(d)}), "Characteristics by free light chain (FLC) group")

    # ---- multiple imputation, pooled association estimates
    m = a["n_imputations"]
    imps = [A.impute(d, seed + i) for i in range(m)]
    adjust_sets = {"Age, sex": (), "+ creatinine": ("log_creat",), "+ creatinine, MGUS": ("log_creat", "mgus")}
    rows = []
    with env.timer(timing, "association_seconds"):
        for exp, term, label in [("top_decile", "top_decile", "Top FLC decile vs deciles 1-9"),
                                 ("linear", "log2_flc", "Per doubling of FLC")]:
            for k, adj in adjust_sets.items():
                ests, vars_ = [], []
                for di in imps:
                    f = A.cox(A.design(di, age_sp, exp, adjust=adj), di.time, di.event)
                    ests.append(f.params_[term]); vars_.append(f.variance_matrix_.loc[term, term])
                b, lo, hi = A.rubin(np.array(ests), np.array(vars_))
                rows.append({"Exposure": label, "Adjustment": k, "HR": np.exp(b), "Lower 95%": np.exp(lo), "Upper 95%": np.exp(hi)})
                key = f"{'top' if exp == 'top_decile' else 'dbl'}_{['a', 'b', 'c'][list(adjust_sets).index(k)]}"
                R.estimate(f"hr_{key}", {"estimate": np.exp(b), "ci_low": np.exp(lo), "ci_high": np.exp(hi)}, "{:.2f}")
    assoc = pd.DataFrame(rows)
    R.table("association", assoc, f"Hazard ratios for death, pooled over {m} imputations of creatinine",
            {"HR": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"},
            note="All models include a natural cubic spline in age and sex.")

    # ---- dose-response curve (spline, fully adjusted), pooled pointwise over imputations
    grid = np.linspace(d.log2_flc.quantile(0.01), d.log2_flc.quantile(0.99), 60)
    ref = float(d.log2_flc.median())
    lhr, var = [], []
    for di in imps:
        f = A.cox(A.design(di, age_sp, "spline", flc_sp, ("log_creat", "mgus")), di.time, di.event)
        c = A.spline_curve(f, flc_sp, grid, ref)
        lhr.append(np.log(c.hr)); var.append(((np.log(c.hi) - np.log(c.hr)) / 1.96) ** 2)
    lhr, var = np.array(lhr), np.array(var)
    pooled = np.array([A.rubin(lhr[:, j], var[:, j]) for j in range(len(grid))])
    curve = pd.DataFrame({"flc": 2 ** grid, "hr": np.exp(pooled[:, 0]), "lo": np.exp(pooled[:, 1]), "hi": np.exp(pooled[:, 2])})
    i90 = int(np.argmin(np.abs(grid - d.log2_flc.quantile(0.9))))
    R.estimate("hr_p90_vs_median", {"estimate": curve.hr[i90], "ci_low": curve.lo[i90], "ci_high": curve.hi[i90]}, "{:.2f}")
    i10 = int(np.argmin(np.abs(grid - d.log2_flc.quantile(0.1))))
    R.estimate("hr_p10_vs_median", {"estimate": curve.hr[i10], "ci_low": curve.lo[i10], "ci_high": curve.hi[i10]}, "{:.2f}")
    R.scalar("median_flc", 2 ** ref, "{:.2f}")

    cc = d.dropna(subset=["log_creat"])
    lin = A.cox(A.design(cc, age_sp, "linear", adjust=("log_creat", "mgus")), cc.time, cc.event)
    spl = A.cox(A.design(cc, age_sp, "spline", flc_sp, ("log_creat", "mgus")), cc.time, cc.event)
    stat, df_, p = A.lr_test(spl, lin)
    R.scalar("nonlin_chi2", stat, "{:.1f}")
    R.scalar("nonlin_df", df_, "{:d}")
    R.scalar("nonlin_p", p, "{:.3f}")
    R.scalar("n_complete", len(cc), "{:,}")

    # ---- does the association fade with time? period-specific HRs (left truncation at period start)
    periods = a["periods_years"]
    prow = []
    for lo_y, hi_y in zip(periods[:-1], periods[1:]):
        lo_d, hi_d = lo_y * 365.25, hi_y * 365.25
        ests, vars_ = [], []
        for di in imps:
            at = di[di.time > lo_d]
            t = np.minimum(at.time, hi_d)
            e = ((at.event == 1) & (at.time <= hi_d)).astype(int)
            f = A.cox(A.design(at, age_sp, "top_decile", adjust=("log_creat", "mgus")), t, e, entry=np.full(len(at), lo_d))
            ests.append(f.params_["top_decile"]); vars_.append(f.variance_matrix_.loc["top_decile", "top_decile"])
        b, l_, h_ = A.rubin(np.array(ests), np.array(vars_))
        label = f"Years {lo_y}-{hi_y}"
        prow.append({"Period": label, "Deaths": int(((d.time > lo_d) & (d.time <= hi_d) & (d.event == 1)).sum()),
                     "HR": np.exp(b), "Lower 95%": np.exp(l_), "Upper 95%": np.exp(h_)})
        R.estimate(f"hr_period_{lo_y}_{hi_y}", {"estimate": np.exp(b), "ci_low": np.exp(l_), "ci_high": np.exp(h_)}, "{:.2f}")
    per = pd.DataFrame(prow)
    R.table("periods", per, "Hazard ratio for the top FLC decile by period of follow-up (fully adjusted, pooled)",
            {"HR": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"})

    # ---- cause-specific hazard ratios
    crow = []
    for cause in ["Circulatory", "Neoplasms", "Respiratory", "Other"]:
        ests, vars_ = [], []
        for di in imps:
            f = A.cox(A.design(di, age_sp, "top_decile", adjust=("log_creat", "mgus")), di.time, (di.cause == cause).astype(int))
            ests.append(f.params_["top_decile"]); vars_.append(f.variance_matrix_.loc["top_decile", "top_decile"])
        b, l_, h_ = A.rubin(np.array(ests), np.array(vars_))
        z = b / ((h_ - b) / 1.96)
        from scipy.stats import norm
        crow.append({"Cause of death": cause, "Deaths": int((d.cause == cause).sum()), "HR": np.exp(b),
                     "Lower 95%": np.exp(l_), "Upper 95%": np.exp(h_), "p": 2 * norm.sf(abs(z))})
    cs = pd.DataFrame(crow)
    cs["Holm p"] = S.holm(cs["p"])
    for r in cs.itertuples():
        R.estimate(f"hr_cause_{r[1].lower()}", {"estimate": r.HR, "ci_low": r[4], "ci_high": r[5]}, "{:.2f}")
    pfmt = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    R.table("causes", cs, "Cause-specific hazard ratios for the top FLC decile (fully adjusted, pooled)",
            {"HR": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}", "p": pfmt, "Holm p": pfmt})

    # ---- recruitment-period sensitivity
    ests, vars_ = [], []
    for di in imps:
        X = A.design(di, age_sp, "top_decile", adjust=("log_creat", "mgus"))
        X["late_recruit"] = (di.sample_yr >= 1997).astype(float).values
        f = A.cox(X, di.time, di.event)
        ests.append(f.params_["top_decile"]); vars_.append(f.variance_matrix_.loc["top_decile", "top_decile"])
    b, l_, h_ = A.rubin(np.array(ests), np.array(vars_))
    R.estimate("hr_top_recruit_adj", {"estimate": np.exp(b), "ci_low": np.exp(l_), "ci_high": np.exp(h_)}, "{:.2f}")

    # ---- incremental predictive value, 10-fold cross-validation
    H = a["horizon_days"]
    pred = {"base": np.zeros(len(d)), "flc": np.zeros(len(d))}
    with env.timer(timing, "cv_seconds"):
        for tr, te in KFold(a["cv_folds"], shuffle=True, random_state=seed).split(d):
            dtr, dte = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
            cols = ["age", "male", "log2_flc", "mgus", "log_creat"]          # no outcome in a prediction imputer
            imp = IterativeImputer(random_state=seed, max_iter=15).fit(dtr[cols])
            dtr = dtr.assign(log_creat=imp.transform(dtr[cols])[:, -1])
            dte = dte.assign(log_creat=imp.transform(dte[cols])[:, -1])
            for name, exp in [("base", "none"), ("flc", "spline")]:
                f = A.cox(A.design(dtr, age_sp, exp, flc_sp, ("log_creat", "mgus")), dtr.time, dtr.event)
                s = f.predict_survival_function(A.design(dte, age_sp, exp, flc_sp, ("log_creat", "mgus")), times=[H])
                pred[name][te] = 1 - np.asarray(s).ravel()
    y = Surv.from_arrays(d.event.astype(bool).values, d.time.values)

    def metrics(idx):
        yy = y[idx]
        out = {}
        for k in pred:
            out[f"c_{k}"] = concordance_index_ipcw(y, yy, pred[k][idx], tau=H)[0]
            out[f"b_{k}"] = brier_score(y, yy, 1 - pred[k][idx], [H])[1][0]
        return out
    point = metrics(np.arange(len(d)))
    rng = np.random.default_rng(seed)
    boot = []
    with env.timer(timing, "bootstrap_seconds"):
        for _ in range(a["n_boot"]):
            idx = rng.integers(0, len(d), len(d))
            try:
                boot.append(metrics(idx))
            except ValueError:
                continue
    B = pd.DataFrame(boot)
    for k in ("base", "flc"):
        R.estimate(f"c_{k}", {"estimate": point[f"c_{k}"], "ci_low": B[f"c_{k}"].quantile(.025), "ci_high": B[f"c_{k}"].quantile(.975)})
        R.estimate(f"brier_{k}", {"estimate": point[f"b_{k}"], "ci_low": B[f"b_{k}"].quantile(.025), "ci_high": B[f"b_{k}"].quantile(.975)}, "{:.4f}")
    dc = B.c_flc - B.c_base
    db = B.b_flc - B.b_base
    R.estimate("delta_c", {"estimate": point["c_flc"] - point["c_base"], "ci_low": dc.quantile(.025), "ci_high": dc.quantile(.975)}, "{:.4f}")
    R.estimate("delta_brier", {"estimate": point["b_flc"] - point["b_base"], "ci_low": db.quantile(.025), "ci_high": db.quantile(.975)}, "{:.4f}")
    km = KaplanMeierFitter().fit(d.time, d.event)
    obs = 1 - float(km.survival_function_at_times(H).iloc[0])
    R.scalar("oe_flc", obs / pred["flc"].mean(), "{:.3f}")
    R.scalar("oe_base", obs / pred["base"].mean(), "{:.3f}")
    R.scalar("obs_10y", 100 * obs, "{:.1f}")
    R.table("prediction", pd.DataFrame({
        "Model": ["Age, sex, creatinine, MGUS", "+ FLC (spline)"],
        "Uno C (10 y)": [f"{point['c_base']:.3f}", f"{point['c_flc']:.3f}"],
        "Brier (10 y)": [f"{point['b_base']:.4f}", f"{point['b_flc']:.4f}"],
        "O/E (10 y)": [f"{obs / pred['base'].mean():.3f}", f"{obs / pred['flc'].mean():.3f}"]}),
        f"Ten-fold cross-validated prediction of 10-year mortality",
        note=f"Change in Uno C {point['c_flc'] - point['c_base']:+.4f} (95% CI {dc.quantile(.025):+.4f} to {dc.quantile(.975):+.4f}); "
             f"{len(B)} bootstrap resamples of cross-validated predictions.")

    # ---- figures
    fig, ax = plots.figure(6.0, 3.6)
    ax.fill_between(curve.flc, curve.lo, curve.hi, color=plots.SEQ[0], linewidth=0)
    ax.plot(curve.flc, curve.hr, color=plots.SERIES[0], linewidth=1.8)
    ax.axhline(1, color=plots.MUTED, linestyle=":", linewidth=0.9)
    plots.log_axis(ax, "x", base=2)
    plots.log_axis(ax, "y", base=2)
    ax.set_xlabel("FLC, kappa + lambda (mg/l), log scale")
    ax.set_ylabel("Hazard ratio vs median (log scale)")
    ax2 = ax.twinx()
    ax2.hist(d.flc.clip(curve.flc.min(), curve.flc.max()), bins=np.geomspace(curve.flc.min(), curve.flc.max(), 40),
             color=plots.NEUTRAL, alpha=0.25)
    ax2.set_yticks([])
    ax2.grid(False)
    ax2.spines["right"].set_visible(False)
    ax.set_zorder(ax2.get_zorder() + 1)       # curve in front of the histogram
    ax.patch.set_visible(False)
    R.figure("dose_response", plots.save(fig, root / "reports/figures/dose_response"))

    fig, ax = plots.figure(6.0, 3.3)
    for (name, msk), color in zip([("FLC deciles 1-9", d.top_decile == 0), ("FLC top decile", d.top_decile == 1)], plots.SERIES):
        KaplanMeierFitter().fit(d.time[msk] / 365.25, d.event[msk], label=name).plot_survival_function(ax=ax, color=color, ci_alpha=0.15)
    ax.set_xlabel("Years since sample")
    ax.set_ylabel("Survival")
    ax.set_ylim(0, 1)
    R.figure("km", plots.save(fig, root / "reports/figures/km"))

    fig, ax = plots.figure(5.6, 3.0)
    lab = [f"{r.Period} ({r.Deaths} deaths)" for r in per.itertuples()] + [f"{r[1]} ({r.Deaths} deaths)" for r in cs.itertuples()]
    plots.forest(ax, lab, list(per.HR) + list(cs.HR), list(per["Lower 95%"]) + list(cs["Lower 95%"]),
                 list(per["Upper 95%"]) + list(cs["Upper 95%"]), ref=1.0, log=True,
                 xlabel="Hazard ratio, top FLC decile (95% CI), log scale")
    R.figure("forest", plots.save(fig, root / "reports/figures/forest"))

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
