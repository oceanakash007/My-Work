"""The ageing of the US Congress, 1947-2013.

    python -m p066.pipeline --config config.yaml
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
from .tenure import add_service


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["year"] = pd.to_datetime(d.termstart).dt.year
    d = add_service(d)
    d["party2"] = np.where(d.party.isin(["D", "R"]), d.party, "Other")
    R.scalar("n", len(d), "{:,d}")
    R.scalar("n_members", d.bioguide.nunique(), "{:,d}")
    R.scalar("first_year", int(d.year.min()), "{:d}")
    R.scalar("last_year", int(d.year.max()), "{:d}")

    g = d.groupby(["congress", "chamber"]).age.mean().unstack()
    yr = d.groupby("congress").year.min()
    early = d[d.congress.between(*a["early"])]
    late = d[d.congress.between(*a["late"])]
    rows = []
    for ch in ["house", "senate"]:
        e, l = early[early.chamber == ch], late[late.chamber == ch]
        rows.append({"Chamber": ch.title(), "Mean age 1947-57": e.age.mean(), "Mean age 2005-13": l.age.mean(), "Change": l.age.mean() - e.age.mean(),
                     "Newcomer age 1947-57": e[(e.newcomer == 1) & (e.left_censored == 0)].age.mean(), "Newcomer age 2005-13": l[l.newcomer == 1].age.mean(),
                     "Prior congresses 2005-13": l.prior.mean(), "Aged 70+ 2005-13 (%)": 100 * (l.age >= 70).mean(), "Aged 70+ 1947-57 (%)": 100 * (e.age >= 70).mean()})
    T = pd.DataFrame(rows)
    R.table("summary", T, "Age of members of Congress, 1947-1957 (80th-84th) vs 2005-2013 (109th-113th Congresses)",
            {c: "{:.1f}" for c in T.columns if c != "Chamber"} | {"Change": "{:+.1f}", "Aged 70+ 2005-13 (%)": "{:.0f}", "Aged 70+ 1947-57 (%)": "{:.0f}"},
            note="Newcomers in 1947-57 exclude members already serving in 1947 (left-censored). Prior congresses counted within the data from 1947.")
    for _, r in T.iterrows():
        k = r.Chamber.lower()
        for col, nm in [("Mean age 1947-57", "early"), ("Mean age 2005-13", "late"), ("Change", "chg"), ("Newcomer age 1947-57", "newe"),
                        ("Newcomer age 2005-13", "newl"), ("Aged 70+ 2005-13 (%)", "seventyl"), ("Aged 70+ 1947-57 (%)", "seventye")]:
            R.scalar(f"{nm}_{k}", r[col], "{:+.1f}" if nm == "chg" else "{:.1f}")
    # trend models
    fit = smf.ols("age ~ I((year - 1947) / 10) + C(chamber) + C(party2)", d).fit(cov_type="cluster", cov_kwds={"groups": d.bioguide})
    R.scalar("trend_decade", fit.params["I((year - 1947) / 10)"], "{:+.2f}")
    c = fit.conf_int().loc["I((year - 1947) / 10)"]
    R.scalar("trend_ci", f"{c[0]:+.2f} to {c[1]:+.2f}", "{}")
    R.scalar("rep_vs_dem", fit.params["C(party2)[T.R]"], "{:+.1f}")
    fit2 = smf.ols("age ~ I((year - 1947) / 10) + C(chamber) + C(party2)", d[(d.newcomer == 1) & (d.left_censored == 0)]).fit(cov_type="HC1")
    R.scalar("trend_newcomer", fit2.params["I((year - 1947) / 10)"], "{:+.2f}")
    # decomposition: age = entry age + years served; mean prior service trend
    nc = d[d.left_censored == 0]
    R.scalar("prior_early", early[early.left_censored == 0].prior.mean(), "{:.2f}")
    R.scalar("prior_late", late.prior.mean(), "{:.2f}")
    R.scalar("pct_newcomers_early", 100 * early[early.congress > a["early"][0]].newcomer.mean(), "{:.0f}")
    R.scalar("pct_newcomers_late", 100 * late.newcomer.mean(), "{:.0f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    for ch, c_ in [("house", plots.SERIES[0]), ("senate", plots.SERIES[1])]:
        axs[0].plot(yr.reindex(g.index), g[ch], marker="o", markersize=2.5, color=c_, label=ch.title())
    axs[0].set_ylabel("Mean age at start of Congress")
    axs[0].set_xlabel("Year")
    axs[0].legend(fontsize=7, frameon=False)
    ne = d[(d.newcomer == 1) & (d.left_censored == 0)].groupby("congress").age.mean()
    pr = d.groupby("congress").prior.mean()
    axs[1].plot(yr.reindex(ne.index), ne, color=plots.SERIES[2], marker="s", markersize=2.5, label="Newcomers' age")
    ax2 = axs[1]
    ax2.set_ylabel("Mean age of newcomers")
    ax2.set_xlabel("Year")
    ax2.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    R.figure("ages", plots.save(fig, root / "reports/figures/ages"))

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
