"""Payroll and wins in MLB, 1985-2016.

    python -m p068.pipeline --config config.yaml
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
from .payroll import team_payroll


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    sal = read_rd(cfg["data"]["salaries"], root / "data")
    teams = read_rd(cfg["data"]["teams"], root / "data")
    t = team_payroll(sal, teams)
    t = t[t.W + t.L > 120]  # drop strike-shortened partial records only if extreme
    R.scalar("n", len(t), "{:d}")
    R.scalar("year_min", int(t.yearID.min()), "{:d}")
    R.scalar("year_max", int(t.yearID.max()), "{:d}")
    R.scalar("n_teams", t.franchID.nunique(), "{:d}")
    R.scalar("pay_ratio_max", float(t.groupby("yearID").rel_pay.max().mean() / t.groupby("yearID").rel_pay.min().mean()), "{:.1f}")

    rows = []
    for lo, hi in a["eras"]:
        s = t[t.yearID.between(lo, hi)]
        fit = smf.ols("wpct ~ log_rel", s).fit(cov_type="cluster", cov_kwds={"groups": s.franchID})
        fe = smf.ols("wpct ~ log_rel + C(franchID)", s).fit(cov_type="cluster", cov_kwds={"groups": s.franchID})
        rows.append({"Era": f"{lo}-{hi}", "Team-seasons": len(s), "Payroll dispersion (SD log)": s.log_rel.std(),
                     "Win% per log payroll": fit.params["log_rel"], "R2": fit.rsquared,
                     "Win% per log payroll (team FE)": fe.params["log_rel"],
                     "Extra wins for doubling payroll": 162 * fit.params["log_rel"] * np.log(2)})
    T = pd.DataFrame(rows)
    R.table("eras", T, "Relationship between relative payroll and winning percentage by era",
            {"Team-seasons": "{:d}", "Payroll dispersion (SD log)": "{:.2f}", "Win% per log payroll": "{:.3f}", "R2": "{:.2f}",
             "Win% per log payroll (team FE)": "{:.3f}", "Extra wins for doubling payroll": "{:.1f}"},
            note="Relative payroll: team payroll divided by the league-season mean. Standard errors clustered by franchise (not shown).")
    for i, k in enumerate(["e1", "e2", "e3"]):
        R.scalar(f"slope_{k}", T.iloc[i]["Win% per log payroll"], "{:.3f}")
        R.scalar(f"rtwo_{k}", T.iloc[i]["R2"], "{:.2f}")
        R.scalar(f"wins_{k}", T.iloc[i]["Extra wins for doubling payroll"], "{:.1f}")
        R.scalar(f"sd_{k}", T.iloc[i]["Payroll dispersion (SD log)"], "{:.2f}")
        R.scalar(f"slopefe_{k}", T.iloc[i]["Win% per log payroll (team FE)"], "{:.3f}")
    # efficiency: residual wins and their persistence
    fit = smf.ols("wpct ~ log_rel + C(yearID)", t).fit()
    t["eff"] = 162 * fit.resid
    t = t.sort_values(["franchID", "yearID"])
    t["eff_next"] = t.groupby("franchID").eff.shift(-1)
    R.scalar("eff_persist", float(t[["eff", "eff_next"]].dropna().corr().iloc[0, 1]), "{:.2f}")
    eff3 = t.groupby("franchID").eff.mean().sort_values()
    R.scalar("best_team", eff3.index[-1], "{}")
    R.scalar("best_eff", float(eff3.iloc[-1]), "{:+.1f}")
    R.scalar("worst_team", eff3.index[0], "{}")
    R.scalar("worst_eff", float(eff3.iloc[0]), "{:+.1f}")
    # Pythagorean check: does payroll buy runs or luck?
    py = smf.ols("I(wpct - pyth) ~ log_rel", t).fit(cov_type="cluster", cov_kwds={"groups": t.franchID})
    R.scalar("luck_slope", py.params["log_rel"], "{:+.3f}")
    R.scalar("luck_p", py.pvalues["log_rel"], "{:.2f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    for (lo, hi), c in zip(a["eras"], [plots.SERIES[2], plots.SERIES[1], plots.SERIES[0]]):
        s = t[t.yearID.between(lo, hi)]
        axs[0].scatter(s.rel_pay, s.wpct, s=5, alpha=0.5, color=c, label=f"{lo}-{hi}")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Relative payroll (log scale)")
    axs[0].set_ylabel("Winning percentage")
    axs[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    yy = np.arange(len(eff3))
    axs[1].barh(yy, eff3.values, color=[plots.SERIES[1] if v < 0 else plots.SERIES[0] for v in eff3.values], height=0.7)
    axs[1].set_yticks(yy, eff3.index, fontsize=5)
    axs[1].set_xlabel("Mean wins above payroll expectation")
    fig.tight_layout()
    R.figure("payroll", plots.save(fig, root / "reports/figures/payroll"))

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
