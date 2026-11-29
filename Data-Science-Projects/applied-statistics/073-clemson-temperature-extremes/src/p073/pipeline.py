"""Clemson, SC daily temperatures 1930-2020: anomaly quantile trends and extreme-day counts.

    python -m p073.pipeline --config config.yaml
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
from .anom import climatology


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
    d["year"] = d.date.dt.year
    base = d.year.between(*a["base"])
    for v in ["tmax", "tmin"]:
        d[f"{v}_c"] = (d[v] - 32) * 5 / 9
        d[f"{v}_a"] = d[f"{v}_c"] - climatology(d.date, d[f"{v}_c"], base)
    d["dtr"] = d.tmax_c - d.tmin_c
    d["t"] = (d.year - 1930) / 10
    R.scalar("n_days", len(d), "{:,d}")
    R.scalar("pct_missing", 100 * d.tmin.isna().mean(), "{:.2f}")

    rows = []
    for v, lab in [("tmax_a", "Daily maximum"), ("tmin_a", "Daily minimum")]:
        s = d.dropna(subset=[v])
        for q in a["quantiles"]:
            for per, mask in [("1930-2020", s.year >= 1930), ("1970-2020", s.year >= 1970)]:
                ss = s[mask]
                fit = smf.quantreg(f"{v} ~ t", ss).fit(q=q, max_iter=5000)
                ci = fit.conf_int().loc["t"]
                rows.append({"Variable": lab, "Quantile": q, "Period": per, "Trend (C/decade)": fit.params["t"], "95% CI": f"{ci[0]:+.2f} to {ci[1]:+.2f}"})
                R.scalar(f"qt_{v[:4]}_{int(q * 100)}_{per[:4]}", fit.params["t"], "{:+.2f}")
    T = pd.DataFrame(rows)
    R.table("quantiles", T, "Quantile-regression trends in daily temperature anomalies (C per decade)", {"Quantile": "{:.2f}", "Trend (C/decade)": "{:+.2f}"},
            note="Anomalies relative to a 1951-1980 harmonic day-of-year climatology. Confidence intervals ignore serial correlation and are too narrow.")

    # extreme-day counts per year
    Y = d.groupby("year").agg(hot=("tmax", lambda x: (x >= a["hot_f"]).sum()), frost=("tmin", lambda x: (x <= a["frost_f"]).sum()),
                              tmax=("tmax_c", "mean"), tmin=("tmin_c", "mean"), dtr=("dtr", "mean")).reset_index()
    Y["t"] = (Y.year - 1930) / 10
    ex = []
    for v, lab in [("hot", f"Days >= {a['hot_f']} F"), ("frost", f"Days <= {a['frost_f']} F")]:
        for per, m in [("1930-2020", Y.year >= 1930), ("1970-2020", Y.year >= 1970)]:
            ss = Y[m]
            fit = smf.glm(f"{v} ~ t", ss, family=sm.families.Poisson()).fit(scale="X2")
            ci = fit.conf_int().loc["t"]
            ex.append({"Count": lab, "Period": per, "Mean per year": ss[v].mean(), "Change per decade (%)": 100 * (np.exp(fit.params["t"]) - 1),
                       "95% CI": f"{100 * (np.exp(ci[0]) - 1):+.1f} to {100 * (np.exp(ci[1]) - 1):+.1f}"})
            R.scalar(f"cnt_{v}_{per[:4]}", 100 * (np.exp(fit.params["t"]) - 1), "{:+.1f}")
    E_ = pd.DataFrame(ex)
    R.table("extremes", E_, "Trends in annual counts of hot and frost days (quasi-Poisson)", {"Mean per year": "{:.1f}", "Change per decade (%)": "{:+.1f}"})
    for v in ["hot", "frost"]:
        R.scalar(f"{v}_early", Y[Y.year.between(1930, 1959)][v].mean(), "{:.1f}")
        R.scalar(f"{v}_late", Y[Y.year.between(1991, 2020)][v].mean(), "{:.1f}")
    for v in ["tmax", "tmin", "dtr"]:
        R.scalar(f"{v}_chg", Y[Y.year.between(1991, 2020)][v].mean() - Y[Y.year.between(1930, 1959)][v].mean(), "{:+.2f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    for v, c, lab in [("tmax", plots.SERIES[1], "Mean daily max"), ("tmin", plots.SERIES[0], "Mean daily min")]:
        z = Y[v] - Y[Y.year.between(*a["base"])][v].mean()
        axs[0].plot(Y.year, z, color=c, alpha=0.35, linewidth=0.8)
        axs[0].plot(Y.year, z.rolling(11, center=True).mean(), color=c, linewidth=1.6, label=lab)
    axs[0].axhline(0, color=plots.MUTED, linewidth=0.8)
    axs[0].set_ylabel("Anomaly vs 1951-80 (C)")
    axs[0].legend(fontsize=7, frameon=False, loc="upper left")
    axs[1].plot(Y.year, Y.hot.rolling(11, center=True).mean(), color=plots.SERIES[1], label=f"Days >= {a['hot_f']} F")
    axs[1].plot(Y.year, Y.frost.rolling(11, center=True).mean(), color=plots.SERIES[0], label=f"Days <= {a['frost_f']} F")
    axs[1].set_ylabel("Days per year (11-yr mean)")
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    R.figure("trends", plots.save(fig, root / "reports/figures/trends"))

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
