"""Executions and county murder rates, 1980-1996: fixed effects, first differences, Poisson FE and inference with few treated clusters.

    python -m p029.pipeline --config config.yaml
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
from . import panel as Pn

CTRL = ["perc1019", "perc2029", "percblack", "percmale", "lincome", "unemins_100", "incmaint_100", "ldensity"]


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data").sort_values(["countyid", "year"]).reset_index(drop=True)
    d["lincome"] = np.log(d.rpcpersinc)
    d["unemins_100"] = d.rpcunemins / 100
    d["incmaint_100"] = d.rpcincmaint / 100
    d["ldensity"] = np.log(d.density)
    g = d.groupby("countyid")
    d["execs_l1"] = g.execs.shift(1)
    d["execs_f1"] = g.execs.shift(-1)
    d["state_execs_l1"] = d.groupby(["statefips", "year"]).execs.transform("sum")
    d["state_execs_l1"] = d.groupby("countyid").state_execs_l1.shift(1)
    s = d.dropna(subset=["execs_l1", "execs_f1"] + CTRL).reset_index(drop=True)
    R.scalar("n", len(s), "{:,}")
    R.scalar("n_counties", s.countyid.nunique(), "{:,}")
    R.scalar("n_states", s.statefips.nunique(), "{:d}")
    R.scalar("n_exec_years", int((d.execs > 0).sum()), "{:d}")
    R.scalar("total_execs", int(d.execs.sum()), "{:d}")
    R.scalar("n_exec_counties", int(d.groupby("countyid").execs.sum().gt(0).sum()), "{:d}")
    R.scalar("n_exec_states", int(d.groupby("statefips").execs.sum().gt(0).sum()), "{:d}")
    R.scalar("mean_rate", s.murdrate.mean(), "{:.2f}")

    rows = []
    def add(label, b, se, n, note, key, p=None):
        rows.append({"Model": label, "Executions (t-1)": b, "SE": se, "Lower 95%": b - 1.96 * se, "Upper 95%": b + 1.96 * se, "n": n, "Inference": note})
        R.estimate(key, {"estimate": b, "ci_low": b - 1.96 * se, "ci_high": b + 1.96 * se}, "{:.3f}")

    # pooled OLS
    X = sm.add_constant(s[["execs_l1"] + CTRL])
    b, se, _ = Pn.ols_cluster(s.murdrate, X, s.countyid)
    add("Pooled OLS", b[1], se[1], len(s), "clustered by county", "pooled")

    # two-way FE
    D = Pn.twoway_demean(s, ["murdrate", "execs_l1", "execs_f1", "state_execs_l1"] + CTRL, "countyid", "year")
    Xfe = D[["execs_l1"] + CTRL]
    nfe = s.countyid.nunique() + s.year.nunique() - 1
    b, se_c, _ = Pn.ols_cluster(D.murdrate, Xfe, s.countyid, nfe)
    add("County and year fixed effects", b[0], se_c[0], len(s), "clustered by county", "fe_county")
    b2, se_s, _ = Pn.ols_cluster(D.murdrate, Xfe, s.statefips, nfe)
    add("County and year fixed effects", b2[0], se_s[0], len(s), "clustered by state", "fe_state")
    with env.timer(timing, "wild_seconds"):
        p_wild, t_obs = Pn.wild_cluster_p(D.murdrate.to_numpy(), Xfe.to_numpy(), s.statefips.to_numpy(), 0, a["n_wild"], seed)
    R.scalar("p_wild", p_wild, "{:.3f}")
    R.scalar("t_state", t_obs, "{:.2f}")
    R.scalar("p_county", 2 * (1 - __import__("scipy").stats.norm.cdf(abs(b[0] / se_c[0]))), "{:.3f}")

    # state-level executions (deterrence via publicity in the state)
    Xst = D[["state_execs_l1"] + CTRL]
    b3, se3, _ = Pn.ols_cluster(D.murdrate, Xst, s.statefips, nfe)
    add("Fixed effects: state executions (t-1)", b3[0], se3[0], len(s), "clustered by state", "fe_stateexec")

    # first differences
    fd = s.groupby("countyid")[["murdrate", "execs_l1"] + CTRL].diff().assign(year=s.year, countyid=s.countyid, statefips=s.statefips).dropna()
    Xfd = pd.concat([fd[["execs_l1"] + CTRL], pd.get_dummies(fd.year, prefix="y", drop_first=True, dtype=float)], axis=1)
    Xfd = sm.add_constant(Xfd)
    b4, se4, _ = Pn.ols_cluster(fd.murdrate, Xfd, fd.statefips)
    add("First differences", b4[1], se4[1], len(fd), "clustered by state", "fd")

    # Poisson FE on counts with population exposure
    Xp = pd.concat([s[["execs_l1"] + CTRL], pd.get_dummies(s.year, prefix="y", drop_first=True, dtype=float)], axis=1)
    with env.timer(timing, "poisson_seconds"):
        bp, sep, n_p = Pn.poisson_fe(s.murders, Xp.to_numpy(), s.countyid, np.log(s.popul))
    rows.append({"Model": "Poisson fixed effects (murder counts)", "Executions (t-1)": bp[0], "SE": sep[0], "Lower 95%": bp[0] - 1.96 * sep[0],
                 "Upper 95%": bp[0] + 1.96 * sep[0], "n": n_p, "Inference": "clustered by county; log rate ratio"})
    R.estimate("ppml_rr", {"estimate": 100 * (np.exp(bp[0]) - 1), "ci_low": 100 * (np.exp(bp[0] - 1.96 * sep[0]) - 1), "ci_high": 100 * (np.exp(bp[0] + 1.96 * sep[0]) - 1)}, "{:.1f}")

    # placebo: future executions
    Xl = D[["execs_l1", "execs_f1"] + CTRL]
    b5, se5, _ = Pn.ols_cluster(D.murdrate, Xl, s.statefips, nfe)
    add("Fixed effects with lead (placebo: executions t+1)", b5[1], se5[1], len(s), "clustered by state; coefficient on lead", "lead")

    T = pd.DataFrame(rows)
    R.table("estimates", T, "Association of executions with the county murder rate (murders per 10,000)",
            {"Executions (t-1)": "{:.3f}", "SE": "{:.3f}", "Lower 95%": "{:.3f}", "Upper 95%": "{:.3f}", "n": "{:,}"},
            note="Controls: age structure, percent Black and male, log real income per capita, unemployment insurance and income maintenance per capita, log density; fixed-effects models include county and year effects. The Poisson row reports a log rate ratio per execution.")
    R.scalar("se_ratio", se_s[0] / se_c[0], "{:.1f}")
    # effect size in context
    R.scalar("fe_effect_pct", 100 * b[0] / s.murdrate.mean(), "{:.1f}")
    R.scalar("lincome_fe", b[CTRL.index("lincome") + 1], "{:.2f}")

    # ---- figure: murder rate in execution vs non-execution states (mean by year)
    st = d.groupby("statefips").execs.sum()
    d["exec_state"] = d.statefips.map(st > 0)
    y = d.groupby(["year", "exec_state"]).apply(lambda x: 10000 * x.murders.sum() / x.popul.sum(), include_groups=False).unstack()
    ex = d.groupby("year").execs.sum()
    fig, axes = plots.figure(6.4, 2.7, ncols=2)
    ax = axes[0]
    ax.plot(y.index, y[True], color=plots.SERIES[0], marker="o", markersize=3, label="States with any execution")
    ax.plot(y.index, y[False], color=plots.SERIES[1], marker="s", markersize=3, label="States with none")
    ax.set_ylabel("Murders per 10,000")
    ax.set_xlabel("Year")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("A. Murder rate", loc="left", fontsize=9)
    axes[1].bar(ex.index, ex.values, color=plots.SERIES[0], width=0.7)
    axes[1].set_ylabel("Executions")
    axes[1].set_xlabel("Year")
    axes[1].set_title("B. Executions per year", loc="left", fontsize=9)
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
