"""Oaxaca-Blinder decomposition of the US gender gap in full-time annual income by period, GSS 1974-2018.

    python -m p021.pipeline --config config.yaml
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
from . import oaxaca as O


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = O.prepare(raw, a["age_range"])
    R.scalar("n_raw", len(raw), "{:,}")
    R.scalar("n", len(d), "{:,}")
    R.scalar("pct_female", 100 * d.female.mean(), "{:.1f}")
    R.scalar("n_years", d.year.nunique(), "{:d}")
    R.scalar("n_income_values", d.realrinc.nunique(), "{:,}")
    R.scalar("pct_top_value", 100 * (d.realrinc == d.groupby("year").realrinc.transform("max")).mean(), "{:.1f}")

    # ---- decomposition by period, with and without occupation
    rows, store = [], {}
    with env.timer(timing, "boot_seconds"):
        for name, (y0, y1) in a["periods"].items():
            s = d[d.year.between(y0, y1)].reset_index(drop=True)
            for occ in (False, True):
                def build(df, occ=occ):
                    X, g = O.design(df, occupation=occ)
                    return O.decompose(df.lninc.to_numpy(), X, df.female.to_numpy(), g)
                r = build(s)
                B = O.bootstrap(s, build, a["n_boot"], seed)
                key = (name, occ)
                store[key] = (r, B, len(s))
                rows.append({"Period": name, "Occupation controls": "yes" if occ else "no", "n": len(s),
                             "Gap": r["gap"], "Gap SE": B.gap.std(), "Explained": r["explained"], "Unexplained": r["unexplained"],
                             "Unexplained SE": B.unexplained.std(), "Explained share": r["explained"] / r["gap"]})
            print(name, f"{time.time() - t0:.0f}s", flush=True)
    T = pd.DataFrame(rows)
    R.table("decomposition", T, "Oaxaca-Blinder decomposition of the male minus female gap in log annual income, full-time workers aged 25-64",
            {"n": "{:,}", "Gap": "{:.3f}", "Gap SE": "{:.3f}", "Explained": "{:.3f}", "Unexplained": "{:.3f}", "Unexplained SE": "{:.3f}",
             "Explained share": lambda v: f"{100 * v:.0f}%"},
            note=f"Pooled (Neumark) reference coefficients; covariates: age (quadratic), education, marital status, children, survey year, and optionally occupation group and prestige. Bootstrap SEs ({a['n_boot']} resamples).")
    first, last = list(a["periods"])[0], list(a["periods"])[-1]
    for nm, key in [(first, "first"), (last, "last")]:
        for occ, ok in [(False, "noocc"), (True, "occ")]:
            r, B, n = store[(nm, occ)]
            ci = lambda v, col: {"estimate": 100 * v, "ci_low": 100 * (v - 1.96 * B[col].std()), "ci_high": 100 * (v + 1.96 * B[col].std())}
            R.estimate(f"gap_{key}", ci(r["gap"], "gap"), "{:.1f}")
            R.estimate(f"unexp_{key}_{ok}", ci(r["unexplained"], "unexplained"), "{:.1f}")
            R.scalar(f"share_{key}_{ok}", 100 * r["explained"] / r["gap"], "{:.0f}")
        R.scalar(f"pctgap_{key}", 100 * (1 - np.exp(-store[(nm, True)][0]["gap"])), "{:.0f}")
    # change in gap and unexplained part
    for occ, ok in [(False, "noocc"), (True, "occ")]:
        (r0, B0, _), (r1, B1, _) = store[(first, occ)], store[(last, occ)]
        for comp in ["gap", "explained", "unexplained"]:
            dv = r1[comp] - r0[comp]
            se = np.sqrt(B0[comp].var() + B1[comp].var())
            R.estimate(f"chg_{comp}_{ok}", {"estimate": 100 * dv, "ci_low": 100 * (dv - 1.96 * se), "ci_high": 100 * (dv + 1.96 * se)}, "{:+.1f}")

    # detailed contributions (with occupation)
    drow = []
    for name in a["periods"]:
        r, B, n = store[(name, True)]
        drow.append({"Period": name, **{k: v for k, v in r["detail"].items()}, "Unexplained": r["unexplained"]})
    D = pd.DataFrame(drow)
    R.table("detail", D, "Detailed explained contributions to the gap (log points), with occupation controls",
            {c: "{:.3f}" for c in D.columns if c != "Period"},
            note="Positive values widen the gap: men have more of a characteristic that is rewarded, or less of one that is penalised.")
    for col in ["Education", "Occupation", "Age", "Family"]:
        R.scalar(f"det_{col.lower()}_first", D.iloc[0][col], "{:.3f}")
        R.scalar(f"det_{col.lower()}_last", D.iloc[-1][col], "{:.3f}")

    # ---- year-by-year raw and adjusted gap (pooled regression coefficient on female)
    yr = []
    for y, s in d.groupby("year"):
        s = s.reset_index(drop=True)
        X, g = O.design(s, occupation=True, years=[y])
        raw_gap = s.lninc[s.female == 0].mean() - s.lninc[s.female == 1].mean()
        m = sm.OLS(s.lninc, X.assign(female=s.female)).fit(cov_type="HC1")
        yr.append({"year": y, "raw": raw_gap, "adj": -m.params["female"], "adj_se": m.bse["female"], "n": len(s)})
    Y = pd.DataFrame(yr)
    slope = np.polyfit(Y.year, Y.raw, 1, w=np.sqrt(Y.n))[0]
    slope_adj = np.polyfit(Y.year, Y.adj, 1, w=1 / Y.adj_se ** 2)[0]
    R.scalar("trend_raw", 100 * slope * 10, "{:.1f}")
    R.scalar("trend_adj", 100 * slope_adj * 10, "{:.1f}")
    R.scalar("raw_first_year", 100 * Y.raw.iloc[0], "{:.0f}")
    R.scalar("raw_last_year", 100 * Y.raw.iloc[-1], "{:.0f}")

    # ---- education composition reversal
    for nm, key in [(first, "first"), (last, "last")]:
        s = d[d.year.between(*a["periods"][nm])]
        ba = lambda f: 100 * s[s.female == f].educcat.isin(["Bachelor", "Graduate"]).mean()
        R.scalar(f"ba_men_{key}", ba(0), "{:.0f}")
        R.scalar(f"ba_women_{key}", ba(1), "{:.0f}")
        R.scalar(f"pct_female_{key}", 100 * s.female.mean(), "{:.0f}")

    # ---- figures
    fig, ax = plots.figure(5.8, 3.0)
    ax.plot(Y.year, 100 * Y.raw, color=plots.NEUTRAL, marker="o", markersize=3, label="Raw gap")
    ax.errorbar(Y.year, 100 * Y.adj, yerr=196 * Y.adj_se, color=plots.SERIES[0], marker="s", markersize=3, linewidth=1.2, capsize=1.5,
                label="Adjusted (all covariates incl. occupation)")
    ax.axhline(0, color=plots.MUTED, linewidth=0.8)
    ax.set_ylabel("Male minus female log income (x 100)")
    ax.set_xlabel("Survey year")
    ax.legend(fontsize=7, frameon=False)
    R.figure("trend", plots.save(fig, root / "reports/figures/trend"))

    fig, ax = plots.figure(6.0, 3.0)
    cols = ["Age", "Education", "Family", "Occupation", "Survey year", "Unexplained"]
    xs = np.arange(len(D))
    bottom_pos, bottom_neg = np.zeros(len(D)), np.zeros(len(D))
    colors = plots.SERIES[:5] + [plots.NEUTRAL]
    for c, col in zip(cols, colors):
        v = D[c].to_numpy()
        base = np.where(v >= 0, bottom_pos, bottom_neg)
        ax.bar(xs, v, 0.6, bottom=base, color=col, label=c, edgecolor="white", linewidth=0.8)
        bottom_pos += np.clip(v, 0, None)
        bottom_neg += np.clip(v, None, 0)
    ax.plot(xs, D[cols].sum(1), "k_", markersize=18, mew=2, label="Total gap")
    ax.axhline(0, color=plots.INK, linewidth=0.6)
    ax.set_xticks(xs, D.Period)
    ax.set_ylabel("Log points")
    ax.legend(fontsize=6.5, frameon=False, ncol=4, loc="upper right")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
    R.figure("detail", plots.save(fig, root / "reports/figures/detail"))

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
