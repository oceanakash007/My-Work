"""Age, period and cohort in GSS vocabulary (WORDSUM) scores, 1978-2016.

    python -m p058.pipeline --config config.yaml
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
from . import apc as A


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d = d.dropna(subset=["vocab", "age", "educ"]).copy()
    d = A.add_cohort(d, a["cohort_width"])
    d["decade"] = (d.year - 1978) / 10
    d["female"] = (d.gender == "female").astype(int)
    d["native"] = (d.nativeBorn == "yes").astype(int)
    R.scalar("n", len(d), "{:,d}")
    R.scalar("n_years", d.year.nunique(), "{:d}")
    R.scalar("cohort_min", int(d.birth.min()), "{:d}")
    R.scalar("cohort_max", int(d.birth.max()), "{:d}")
    R.scalar("dep_check", A.linear_dependence(d), "{:.1e}")
    R.scalar("mean_vocab", d.vocab.mean(), "{:.2f}")
    R.scalar("sd_vocab", d.vocab.std(), "{:.2f}")

    # ---- descriptive by period
    d["period"] = pd.cut(d.year, [1977, 1989, 1999, 2009, 2016], labels=["1978-89", "1990-99", "2000-09", "2010-16"])
    D = d.groupby("period").agg(n=("vocab", "size"), vocab=("vocab", "mean"), educ=("educ", "mean"), college=("educ", lambda e: 100 * (e >= 16).mean()),
                                age=("age", "mean")).reset_index()
    D.columns = ["Period", "Respondents", "Mean vocabulary (0-10)", "Mean years of education", "16+ years of education (%)", "Mean age"]
    R.table("periods", D, "Vocabulary score, education and age by survey period", {"Respondents": "{:,d}", "Mean vocabulary (0-10)": "{:.2f}",
            "Mean years of education": "{:.1f}", "16+ years of education (%)": "{:.0f}", "Mean age": "{:.1f}"})
    R.scalar("educ_first", D.iloc[0, 3], "{:.1f}")
    R.scalar("educ_last", D.iloc[-1, 3], "{:.1f}")
    R.scalar("vocab_first", D.iloc[0, 2], "{:.2f}")
    R.scalar("vocab_last", D.iloc[-1, 2], "{:.2f}")

    # ---- period trends raw vs adjusted
    rows = []
    specs = [("Raw", "vocab ~ decade"),
             ("+ age, sex, nativity", "vocab ~ decade + bs(age, df=5) + female + native"),
             ("+ education", "vocab ~ decade + bs(age, df=5) + female + native + C(educ)")]
    for nm, f in specs:
        fit = smf.ols(f, d).fit(cov_type="HC1")
        c = fit.conf_int().loc["decade"]
        rows.append({"Model": nm, "Period trend per decade": fit.params["decade"], "95% CI": f"{c[0]:+.3f} to {c[1]:+.3f}", "R2": fit.rsquared})
    TT = pd.DataFrame(rows)
    for i, k in enumerate(["raw", "demo", "educ"]):
        R.scalar(f"trend_{k}", TT.iloc[i]["Period trend per decade"], "{:+.3f}")
        R.scalar(f"trendci_{k}", TT.iloc[i]["95% CI"], "{}")
    R.scalar("rtwo_educ", TT.iloc[2]["R2"], "{:.3f}")

    # ---- two-factor models: which pair fits best? (each drops one APC dimension)
    base = " + female + native + C(educ)"
    two = [("Age + period (no cohort)", "vocab ~ bs(age, df=6) + C(year)" + base),
           ("Age + cohort (no period)", "vocab ~ bs(age, df=6) + bs(birth, df=6)" + base),
           ("Period + cohort (no age)", "vocab ~ C(year) + bs(birth, df=6)" + base)]
    for nm, f in two:
        fit = smf.ols(f, d).fit()
        rows.append({"Model": nm, "Period trend per decade": np.nan, "95% CI": "", "R2": fit.rsquared, "AIC": fit.aic})
    M = pd.DataFrame(rows)
    M["AIC"] = M.get("AIC")
    aics = M.dropna(subset=["AIC"])
    R.scalar("best_two", aics.loc[aics.AIC.idxmin(), "Model"], "{}")
    R.scalar("daic_ap_ac", float(aics.iloc[0].AIC - aics.iloc[1].AIC), "{:+.0f}")
    R.scalar("daic_pc_ac", float(aics.iloc[2].AIC - aics.iloc[1].AIC), "{:+.0f}")
    R.table("models", M, "Period trends and two-factor age-period-cohort models (all two-factor models adjust for sex, nativity and education)",
            {"Period trend per decade": "{:+.3f}", "R2": "{:.3f}", "AIC": "{:,.0f}"},
            note="Trend models: OLS with robust SEs. Because cohort = period - age, only two of the three can enter freely; comparing two-factor fits is informative only under the assumption that the omitted dimension has no effect.")

    # ---- cohort profile within a fixed age band (30-49): period and cohort confounded, age roughly held
    mid = d[(d.age >= 30) & (d.age <= 49)]
    cp = smf.ols("vocab ~ C(cohort) + bs(age, df=3) + female + native + C(educ)", mid).fit()
    coh = sorted(mid.cohort.unique())
    pred = []
    ref = mid.assign(female=0, native=1, educ=12, age=40)
    for c in coh:
        pred.append(float(cp.predict(ref.iloc[:1].assign(cohort=c)).iloc[0]))
    raw = mid.groupby("cohort").vocab.mean().reindex(coh).to_numpy()
    R.scalar("cohort_adj_first", pred[0], "{:.2f}")
    R.scalar("cohort_adj_last", pred[-1], "{:.2f}")
    R.scalar("cohort_first", int(coh[0]), "{:d}")
    R.scalar("cohort_last", int(coh[-1]), "{:d}")

    # ---- figure
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    yr = d.groupby("year").agg(v=("vocab", "mean"), e=("educ", "mean"))
    adj = smf.ols("vocab ~ C(year) + bs(age, df=5) + female + native + C(educ)", d).fit()
    ref2 = d.assign(female=0, native=1, educ=12, age=45)
    ya = [float(adj.predict(ref2.iloc[:1].assign(year=y)).iloc[0]) for y in yr.index]
    axs[0].plot(yr.index, yr.v, marker="o", markersize=3, color=plots.NEUTRAL, label="Raw mean")
    axs[0].plot(yr.index, ya, marker="s", markersize=3, color=plots.SERIES[0], label="Education-adjusted (12 yrs)")
    axs[0].set_ylabel("Vocabulary score (0-10)")
    axs[0].set_xlabel("Survey year")
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    axs[1].plot(coh, raw, marker="o", markersize=3, color=plots.NEUTRAL, label="Raw mean")
    axs[1].plot(coh, pred, marker="s", markersize=3, color=plots.SERIES[1], label="Education-adjusted")
    axs[1].set_xlabel("Birth cohort (respondents aged 30-49)")
    axs[1].set_ylabel("Vocabulary score (0-10)")
    axs[1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    R.figure("period_cohort", plots.save(fig, root / "reports/figures/period_cohort"))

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
