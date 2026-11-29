"""Otolith growth of juvenile inanga in two New Zealand rivers.

    python -m p077.pipeline --config config.yaml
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
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from .vb import fit_vb, vb


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    g = read_rd(cfg["data"]["growth"], root / "data")
    j = read_rd(cfg["data"]["fish"], root / "data")[["fish_code", "site"]]
    g = g.merge(j, on="fish_code")
    ages = g.groupby("fish_code").period.max()
    keep = ages[ages >= a["min_days"]].index
    g = g[g.fish_code.isin(keep)]
    R.scalar("n_fish", g.fish_code.nunique(), "{:d}")
    R.scalar("n_incr", len(g), "{:,d}")
    for s in g.site.unique():
        R.scalar(f"n_{s.lower()}", g[g.site == s].fish_code.nunique(), "{:d}")
    R.scalar("age_median", float(ages.loc[keep].median()), "{:.0f}")

    rows = []
    with env.timer(timing, "fit_seconds"):
        for f, h in g.groupby("fish_code"):
            r = fit_vb(h.period.to_numpy(float), h.position.to_numpy(float))
            if r is None:
                continue
            r.update({"fish": f, "site": h.site.iloc[0], "r100": float(np.interp(100, h.period, h.position)),
                      "w1_30": h[h.period <= 30].distance.mean(), "w61_90": h[h.period.between(61, 90)].distance.mean(),
                      "w_last30": h[h.period > h.period.max() - 30].distance.mean(), "age": h.period.max(), "rmax": h.position.max()})
            rows.append(r)
    F = pd.DataFrame(rows)
    R.scalar("n_fit", len(F), "{:d}")
    R.scalar("median_rmse", F.rmse.median(), "{:.2f}")
    upper = F.linf >= 0.99 * 20 * F.rmax
    R.scalar("pct_linf_bound", 100 * upper.mean(), "{:.0f}")
    R.scalar("rho_linf_k", stats.spearmanr(F.linf, F.k)[0], "{:.2f}")

    tab = []
    for v, lab, fmt in [("r100", "Otolith radius at day 100 (um)", 1), ("w1_30", "Mean increment, days 1-30 (um)", 2), ("w61_90", "Mean increment, days 61-90 (um)", 2),
                        ("w_last30", "Mean increment, last 30 days (um)", 2), ("age", "Age at capture (days)", 0), ("k", "VB growth coefficient k (per day)", 4)]:
        x = F[F.site == "Hutt"][v].dropna(); y = F[F.site == "Wainuiomata"][v].dropna()
        t = stats.ttest_ind(x, y, equal_var=False)
        tab.append({"Measure": lab, "Hutt (median)": x.median(), "Wainuiomata (median)": y.median(), "Difference in means": x.mean() - y.mean(), "Welch p": t.pvalue})
        R.scalar(f"hutt_{v}", x.median(), "{:.%df}" % fmt)
        R.scalar(f"wai_{v}", y.median(), "{:.%df}" % fmt)
        R.scalar(f"p_{v}", t.pvalue, "{:.3f}")
    T = pd.DataFrame(tab)
    R.table("sites", T, f"Otolith growth by river (n = {len(F)} fish)", {"Hutt (median)": "{:.3f}", "Wainuiomata (median)": "{:.3f}", "Difference in means": "{:+.3f}", "Welch p": "{:.3f}"},
            note="Otolith radius is a proxy for body size. VB k from per-fish von Bertalanffy fits to otolith radius by daily increment count.")

    # mixed model: log increment width ~ log age * site, random intercept and slope by fish
    m = g[(g.distance > 0) & (g.period >= 5)].copy()
    m["la"] = np.log(m.period)
    m["lw"] = np.log(m.distance)
    m["wai"] = (m.site == "Wainuiomata").astype(int)
    sub = m[m.fish_code.isin(rng.choice(m.fish_code.unique(), min(250, m.fish_code.nunique()), replace=False))]
    mm = smf.mixedlm("lw ~ la * wai", sub, groups=sub.fish_code, re_formula="~la").fit()
    R.scalar("mm_slope", mm.params["la"], "{:+.3f}")
    R.scalar("mm_slope_diff", mm.params["la:wai"], "{:+.3f}")
    R.scalar("mm_p_diff", mm.pvalues["la:wai"], "{:.3f}")
    R.scalar("mm_level_diff", mm.params["wai"], "{:+.3f}")
    R.scalar("mm_n", sub.fish_code.nunique(), "{:d}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    for s, c in [("Hutt", plots.SERIES[0]), ("Wainuiomata", plots.SERIES[1])]:
        h = g[g.site == s].groupby("period").agg(pos=("position", "mean"), w=("distance", "mean"), n=("position", "size"))
        h = h[h.n >= 20]
        axs[0].plot(h.index, h.pos, color=c, label=s)
        axs[1].plot(h.index, h.w.rolling(7, center=True).mean(), color=c, label=s)
    axs[0].set_xlabel("Age (daily increments)"); axs[0].set_ylabel("Mean otolith radius (um)")
    axs[0].legend(fontsize=7, frameon=False)
    axs[1].set_xlabel("Age (daily increments)"); axs[1].set_ylabel("Mean increment width (um, 7-day mean)")
    fig.tight_layout()
    R.figure("growth", plots.save(fig, root / "reports/figures/growth"))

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
