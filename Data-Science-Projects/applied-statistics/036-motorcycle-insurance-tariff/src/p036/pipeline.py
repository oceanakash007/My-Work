"""Swedish motorcycle insurance tariff (Ohlsson & Johansson case study): GLM relativities and credibility for sparse cells.

    python -m p036.pipeline --config config.yaml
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
from . import tariff as T

LABEL = {"age_g": "Owner age", "kon": "Owner sex", "zon": "Zone", "mcklass": "MC class (EV ratio)", "vehage_g": "Vehicle age", "bonus_g": "Bonus class"}


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = T.classes(read_rd(cfg["data"]["source"], root / "data"), a["age_bins"], a["vehage_bins"])
    R.scalar("n", len(d), "{:,}")
    R.scalar("duration", d.duration.sum(), "{:,.0f}")
    R.scalar("claims", int(d.antskad.sum()), "{:,}")
    R.scalar("freq_pm", 1000 * d.antskad.sum() / d.duration.sum(), "{:.1f}")
    R.scalar("sev", d.skadkost.sum() / d.antskad.sum(), "{:,.0f}")
    R.scalar("pct_zero_dur", 100 * (d.duration == 0).mean(), "{:.1f}")
    cells = T.aggregate(d)
    R.scalar("n_cells", len(cells), "{:,}")
    R.scalar("n_cells_claims", int((cells.claims > 0).sum()), "{:,}")
    R.scalar("pct_cells_noclaim", 100 * (cells.claims == 0).mean(), "{:.0f}")

    X, lv = T.design(cells)
    fq = T.fit_freq(cells, X)
    sv = T.fit_sev(cells, X)
    rows = []
    for f in T.FACTORS:
        for l in lv[f]:
            k = f"{f}={l}"
            exp_f = cells.loc[cells[f] == l, "duration"].sum()
            ncl = int(cells.loc[cells[f] == l, "claims"].sum())
            rf = 1.0 if l == T.REF[f] else np.exp(fq.params[k])
            rs = 1.0 if l == T.REF[f] else np.exp(sv.params[k])
            rows.append({"Factor": LABEL[f], "Level": l, "Policy-years": exp_f, "Claims": ncl, "Frequency relativity": rf,
                         "Severity relativity": rs, "Pure premium relativity": rf * rs,
                         "Severity SE (log)": 0.0 if l == T.REF[f] else sv.bse[k]})
    TAR = pd.DataFrame(rows)
    R.table("tariff", TAR.drop(columns="Severity SE (log)"), "Multiplicative tariff: GLM relativities by rating factor (reference levels = 1)",
            {"Policy-years": "{:,.0f}", "Claims": "{:,d}", "Frequency relativity": "{:.2f}", "Severity relativity": "{:.2f}", "Pure premium relativity": "{:.2f}"},
            note="Frequency: Poisson GLM with log duration offset; severity: gamma GLM weighted by claim count; both on aggregated rating cells.")
    tz = TAR.set_index(["Factor", "Level"])
    R.scalar("zone1_pp", tz.loc[("Zone", "1"), "Pure premium relativity"], "{:.2f}")
    R.scalar("zone7_pp", tz.loc[("Zone", "7"), "Pure premium relativity"], "{:.2f}")
    R.scalar("class7_pp", tz.loc[("MC class (EV ratio)", "7"), "Pure premium relativity"], "{:.2f}")
    R.scalar("class6_pp", tz.loc[("MC class (EV ratio)", "6"), "Pure premium relativity"], "{:.2f}")
    R.scalar("class1_pp", tz.loc[("MC class (EV ratio)", "1"), "Pure premium relativity"], "{:.2f}")
    R.scalar("age1824_f", tz.loc[("Owner age", "18-24"), "Frequency relativity"], "{:.2f}")
    R.scalar("age65_f", tz.loc[("Owner age", "65+"), "Frequency relativity"], "{:.2f}")
    R.scalar("veh01_f", tz.loc[("Vehicle age", "0-1"), "Frequency relativity"], "{:.2f}")
    R.scalar("veh15_f", tz.loc[("Vehicle age", "15+"), "Frequency relativity"], "{:.2f}")
    R.scalar("female_f", tz.loc[("Owner sex", "K"), "Frequency relativity"], "{:.2f}")
    R.scalar("bonus12_f", tz.loc[("Bonus class", "1-2"), "Frequency relativity"], "{:.2f}")
    R.scalar("sev_se_max", TAR["Severity SE (log)"].max(), "{:.2f}")
    R.scalar("sev_n_sig", int((sv.pvalues[1:] < 0.05).sum()), "{:d}")
    R.scalar("freq_n_sig", int((fq.pvalues[1:] < 0.05).sum()), "{:d}")
    R.scalar("n_par", len(fq.params) - 1, "{:d}")

    # ---- out-of-sample: main effects vs zone x class interaction (raw) vs credibility-weighted interaction
    folds = rng.integers(0, a["n_folds"], len(d))
    dev = {"Main effects": 0.0, "Main effects + raw zone x class ratios": 0.0, "Main effects + credibility zone x class": 0.0, "Null (overall frequency)": 0.0}
    Zs = []
    with env.timer(timing, "cv_seconds"):
        for k in range(a["n_folds"]):
            trn, tst = d[folds != k], d[folds == k]
            ct, cs = T.aggregate(trn), T.aggregate(tst)
            Xt, lvt = T.design(ct)
            Xs, _ = T.design(cs, lvt)
            Xs = Xs.reindex(columns=Xt.columns, fill_value=0.0)
            m = T.fit_freq(ct, Xt)
            mu_t = np.exp(Xt.to_numpy() @ m.params.to_numpy()) * ct.duration
            mu_s = np.exp(Xs.to_numpy() @ m.params.to_numpy()) * cs.duration
            g_t = (ct.zon + "x" + ct.mcklass).to_numpy()
            g_s = (cs.zon + "x" + cs.mcklass).to_numpy()
            cr = T.buhlmann_straub(ct.claims.to_numpy(), mu_t.to_numpy(), g_t)
            Zs.append(cr.Z)
            raw_adj = pd.Series(g_s).map(cr.ratio).fillna(1.0).to_numpy()
            cred_adj = pd.Series(g_s).map(cr.cred_ratio).fillna(cr.attrs["Rbar"]).to_numpy()
            keep = cs.duration > 0
            y = cs.claims[keep]
            dev["Main effects"] += T.poisson_dev(y, mu_s[keep])
            dev["Main effects + raw zone x class ratios"] += T.poisson_dev(y, (mu_s * raw_adj)[keep].clip(lower=1e-9))
            dev["Main effects + credibility zone x class"] += T.poisson_dev(y, (mu_s * cred_adj)[keep])
            dev["Null (overall frequency)"] += T.poisson_dev(y, (trn.antskad.sum() / trn.duration.sum() * cs.duration)[keep])
    CV = pd.DataFrame({"Model": list(dev), "Out-of-sample Poisson deviance (5 folds)": list(dev.values())})
    CV["Difference vs main effects"] = CV.iloc[:, 1] - dev["Main effects"]
    R.table("cv", CV, "Cross-validated frequency deviance: does a zone x class interaction help, and does credibility weighting matter?",
            {"Out-of-sample Poisson deviance (5 folds)": "{:,.1f}", "Difference vs main effects": "{:+,.1f}"},
            note="Raw ratios: observed/expected claims per zone x class cell in training data. Credibility: Buhlmann-Straub weights shrink the ratios towards the overall ratio.")
    R.scalar("cv_raw_diff", dev["Main effects + raw zone x class ratios"] - dev["Main effects"], "{:+.1f}")
    R.scalar("cv_cred_diff", dev["Main effects + credibility zone x class"] - dev["Main effects"], "{:+.1f}")
    R.scalar("cv_null_diff", dev["Null (overall frequency)"] - dev["Main effects"], "{:+.1f}")
    Zall = pd.concat(Zs)
    R.scalar("z_median", Zall.median(), "{:.2f}")
    R.scalar("z_min", Zall.min(), "{:.2f}")
    R.scalar("z_max", Zall.max(), "{:.2f}")

    # ---- figure: pure premium relativities
    fig, axes = plots.figure(6.8, 3.6, ncols=3, nrows=2)
    for ax, f in zip(axes.ravel(), T.FACTORS):
        s = TAR[TAR.Factor == LABEL[f]]
        ax.bar(range(len(s)), s["Pure premium relativity"], color=[plots.NEUTRAL if l == T.REF[f] else plots.SERIES[0] for l in s.Level], width=0.7)
        ax.axhline(1, color=plots.MUTED, linewidth=0.7, linestyle=":")
        ax.set_xticks(range(len(s)), s.Level, fontsize=6.5, rotation=30)
        ax.set_title(LABEL[f], loc="left", fontsize=8)
        ax.set_yscale("log")
        plots.log_axis(ax, "y")
    axes[0, 0].set_ylabel("Pure premium relativity")
    axes[1, 0].set_ylabel("Pure premium relativity")
    R.figure("relativities", plots.save(fig, root / "reports/figures/relativities"))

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
