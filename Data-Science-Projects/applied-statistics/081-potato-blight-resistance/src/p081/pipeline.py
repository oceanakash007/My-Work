"""Potato late-blight resistance trials (Pukekohe, 1983-2005).

    python -m p081.pipeline --config config.yaml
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
import statsmodels.formula.api as smf
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from .audpc import audpc


def icc_oneway(df, val, grp):
    g = df.groupby(grp)[val]
    n_i, m_i = g.size().to_numpy(), g.mean().to_numpy()
    N, k = len(df), len(n_i)
    msw = float(((df[val] - g.transform("mean")) ** 2).sum()) / (N - k)
    msb = float((n_i * (m_i - df[val].mean()) ** 2).sum()) / (k - 1)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    sb = max(0.0, (msb - msw) / n0)
    return sb, msw


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["date"] = pd.to_datetime(d.date)
    d["day"] = (d.date - d.groupby("year").date.transform("min")).dt.days
    R.scalar("n_obs", len(d), "{:,d}")
    R.scalar("n_years", d.year.nunique(), "{:d}")
    R.scalar("n_gen", d.gen.nunique(), "{:d}")
    key = ["year", "rep", "gen", "row", "col"]
    P = d.groupby(key).apply(lambda g: audpc(g.day.to_numpy(), g.y.to_numpy())).rename("audpc").reset_index()
    R.scalar("n_plots", len(P), "{:,d}")

    # within-year reliability: AUDPC vs single-date scores
    rows = []
    for yr, g in d.groupby("year"):
        pa = P[P.year == yr]
        sb, sw = icc_oneway(pa, "audpc", "gen")
        r = pa.rep.nunique()
        out = {"Year": int(yr), "Genotypes": pa.gen.nunique(), "Reps": r, "Dates": g.date.nunique(), "Mean disease (AUDPC)": pa.audpc.mean(),
               "AUDPC plot repeatability": sb / (sb + sw), "AUDPC entry-mean reliability": sb / (sb + sw / r)}
        best = 0.0
        last = None
        for dt, gd in g.groupby("date"):
            sb1, sw1 = icc_oneway(gd.assign(dis=9 - gd.y), "dis", "gen")
            rel = sb1 / (sb1 + sw1) if sb1 + sw1 > 0 else 0
            best = max(best, rel)
            last = rel
        out["Best single-date repeatability"] = best
        out["Last-date repeatability"] = last
        # spatial: share of residual explained by row and column within year
        f1 = smf.ols("audpc ~ C(gen)", pa).fit()
        f2 = smf.ols("audpc ~ C(gen) + C(row) + C(col)", pa).fit()
        out["Row/column share of residual (%)"] = 100 * (f1.ssr - f2.ssr) / f1.ssr
        rows.append(out)
    T = pd.DataFrame(rows)
    R.table("years", T, "Trial years: disease level and reliability of AUDPC versus single-date scores",
            {"Year": "{:d}", "Genotypes": "{:d}", "Reps": "{:d}", "Dates": "{:d}", "Mean disease (AUDPC)": "{:.2f}", "AUDPC plot repeatability": "{:.2f}",
             "AUDPC entry-mean reliability": "{:.2f}", "Best single-date repeatability": "{:.2f}", "Last-date repeatability": "{:.2f}", "Row/column share of residual (%)": "{:.0f}"},
            note="AUDPC: trapezoidal area under (9 - score) divided by the assessment span. Repeatability: intraclass correlation of plots of the same genotype.")
    R.scalar("rep_audpc_med", T["AUDPC plot repeatability"].median(), "{:.2f}")
    R.scalar("rep_best_med", T["Best single-date repeatability"].median(), "{:.2f}")
    R.scalar("rep_last_med", T["Last-date repeatability"].median(), "{:.2f}")
    R.scalar("rel_entry_med", T["AUDPC entry-mean reliability"].median(), "{:.2f}")
    R.scalar("rowcol_med", T["Row/column share of residual (%)"].median(), "{:.0f}")
    R.scalar("n_years_audpc_better", int((T["AUDPC plot repeatability"] > T["Best single-date repeatability"]).sum()), "{:d}")

    # across years
    gy = P.groupby(["gen", "year"]).audpc.mean().rename("a").reset_index()
    ny = gy.groupby("gen").year.nunique()
    R.scalar("n_gen_multi", int((ny >= a["min_years_gen"]).sum()), "{:d}")
    m = smf.mixedlm("a ~ C(year)", gy, groups=gy.gen).fit(reml=True)
    s2g, s2res = float(m.cov_re.iloc[0, 0]), float(m.scale)
    R.scalar("s2g", s2g, "{:.2f}")
    R.scalar("s2gy", s2res, "{:.2f}")
    R.scalar("rep_years", s2g / (s2g + s2res), "{:.2f}")
    blup = pd.Series({k: float(v.iloc[0]) for k, v in m.random_effects.items()})
    multi = blup[ny.reindex(blup.index) >= 4].sort_values()
    R.scalar("most_resistant", multi.index[0], "{}")
    R.scalar("most_susceptible", multi.index[-1], "{}")
    R.scalar("n_gen_four", len(multi), "{:d}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    x = np.arange(len(T))
    axs[0].plot(T.Year, T["AUDPC plot repeatability"], marker="o", color=plots.SERIES[0], label="AUDPC")
    axs[0].plot(T.Year, T["Best single-date repeatability"], marker="s", color=plots.SERIES[1], label="Best single date")
    axs[0].plot(T.Year, T["Last-date repeatability"], marker="^", color=plots.NEUTRAL, label="Last date")
    axs[0].set_ylabel("Plot repeatability")
    axs[0].set_ylim(0, 1)
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    sub = d[d.year == 1999]
    for gname, c in [(multi.index[0], plots.SERIES[0]), (multi.index[-1], plots.SERIES[1])]:
        s_ = sub[sub.gen == gname].groupby("day").y.mean()
        if len(s_):
            axs[1].plot(s_.index, s_.values, marker="o", color=c, label=str(gname))
    allm = sub.groupby("day").y.mean()
    axs[1].plot(allm.index, allm.values, color="black", linestyle="--", label="All genotypes")
    axs[1].set_xlabel("Days since first assessment (1999)")
    axs[1].set_ylabel("Mean resistance score (9 = no symptoms)")
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    R.figure("reliability", plots.save(fig, root / "reports/figures/reliability"))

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
