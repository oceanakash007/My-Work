"""Minneapolis police use of force, 2016-2021.

    python -m p056.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import its as I


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["time"] = pd.to_datetime(d.response_datetime)
    R.scalar("n_actions", len(d), "{:,d}")
    R.scalar("first", d.time.min().strftime("%B %Y"), "{}")
    R.scalar("last", d.time.max().strftime("%B %Y"), "{}")
    inc = I.incidents(d)
    R.scalar("n_incidents", len(inc), "{:,d}")
    R.scalar("actions_per_incident", inc.n_actions.mean(), "{:.2f}")
    R.scalar("pct_bodily", 100 * (d.force_type == "Bodily Force").mean(), "{:.0f}")
    R.scalar("pct_chemical", 100 * (d.force_type == "Chemical Irritant").mean(), "{:.0f}")
    R.scalar("pct_taser", 100 * (d.force_type == "Taser").mean(), "{:.0f}")
    known = d[d.race.notna()]
    R.scalar("pct_race_missing", 100 * d.race.isna().mean(), "{:.0f}")
    R.scalar("pct_black", 100 * (known.race == "Black").mean(), "{:.0f}")
    R.scalar("pct_white", 100 * (known.race == "White").mean(), "{:.0f}")
    R.scalar("pct_native", 100 * (known.race == "Native American").mean(), "{:.0f}")

    # ---- monthly incidents and segmented NB regression
    inc["month"] = inc.time.dt.to_period("M").dt.to_timestamp()
    monthly = inc.groupby("month").size().rename("count").reset_index()
    full = pd.DataFrame({"month": pd.date_range(monthly.month.min(), monthly.month.max(), freq="MS")})
    monthly = full.merge(monthly, how="left").fillna({"count": 0})
    mo = monthly[~monthly.month.isin(pd.to_datetime(a["exclude_months"]))].reset_index(drop=True)
    fit, m, cf, alpha = I.two_break_nb(mo, a["break_month"], a["second_break"])
    ci = fit.conf_int()
    for term, k in [("p1", "summer"), ("p2", "later"), ("t", "pretrend")]:
        R.estimate(f"irr_{k}", {"estimate": np.exp(fit.params[term]), "ci_low": np.exp(ci.loc[term, 0]), "ci_high": np.exp(ci.loc[term, 1])}, "{:.2f}")
    R.scalar("nb_alpha", alpha, "{:.3f}")
    mc = monthly.set_index("month")["count"]
    R.scalar("mean_pre_year", mc["2019-06-01":"2020-04-01"].mean(), "{:.0f}")
    R.scalar("mean_summer", mc["2020-06-01":"2020-08-01"].mean(), "{:.0f}")
    R.scalar("mean_later", mc["2020-09-01":].mean(), "{:.0f}")
    R.scalar("may2020", float(mc["2020-05-01"]), "{:.0f}")
    R.scalar("aug2020", float(mc["2020-08-01"]), "{:.0f}")
    R.scalar("sep2020", float(mc["2020-09-01"]), "{:.0f}")
    # actions per incident before/after the second break (recording practice check)
    R.scalar("api_pre", inc[inc.time < "2020-05-01"].n_actions.mean(), "{:.2f}")
    R.scalar("api_later", inc[inc.time >= a["second_break"]].n_actions.mean(), "{:.2f}")

    # ---- annual table: incidents, force mix, race share
    d["year"] = d.time.dt.year
    inc["year"] = inc.time.dt.year
    rows = []
    for y, g in d.groupby("year"):
        gi = inc[inc.year == y]
        kn = g[g.race.notna()]
        rows.append({"Year": int(y), "Incidents": len(gi), "Force actions": len(g), "Bodily force (%)": 100 * (g.force_type == "Bodily Force").mean(),
                     "Chemical irritant (%)": 100 * (g.force_type == "Chemical Irritant").mean(), "Taser (%)": 100 * (g.force_type == "Taser").mean(),
                     "Black subjects (%)": 100 * (kn.race == "Black").mean(), "Race missing (%)": 100 * g.race.isna().mean()})
    Y = pd.DataFrame(rows)
    R.table("annual", Y, "Use of force by year (2021: January-August only)",
            {"Incidents": "{:,d}", "Force actions": "{:,d}"} | {c: "{:.0f}" for c in Y.columns if "%" in c},
            note="Incidents: force actions sharing a response time and location. Percentages of force actions; race share among actions with recorded race.")
    for _, r in Y.iterrows():
        R.scalar(f"taser_{int(r.Year)}", r["Taser (%)"], "{:.0f}")
        R.scalar(f"black_{int(r.Year)}", r["Black subjects (%)"], "{:.0f}")
        R.scalar(f"chem_{int(r.Year)}", r["Chemical irritant (%)"], "{:.0f}")

    # ---- concentration across neighbourhoods
    nb = inc.groupby("neighborhood").size().sort_values(ascending=False)
    R.scalar("n_nbhd", len(nb), "{:d}")
    R.scalar("gini_nbhd", I.gini(nb.values), "{:.2f}")
    R.scalar("top_ten_share", 100 * nb.head(10).sum() / nb.sum(), "{:.0f}")
    R.scalar("top_nbhd", nb.index[0], "{}")
    R.scalar("top_nbhd_share", 100 * nb.iloc[0] / nb.sum(), "{:.0f}")
    # stability of neighbourhood ranking pre vs post
    pre_n = inc[inc.time < "2020-05-01"].groupby("neighborhood").size()
    post_n = inc[inc.time >= "2020-06-01"].groupby("neighborhood").size()
    j = pd.concat([pre_n, post_n], axis=1).fillna(0)
    R.scalar("rho_nbhd_prepost", j.corr(method="spearman").iloc[0, 1], "{:.2f}")

    # ---- injury by force type (where recorded)
    inj = d[d.subject_injury.notna()]
    R.scalar("pct_injury_recorded", 100 * len(inj) / len(d), "{:.0f}")
    it = inj.groupby("force_type").subject_injury.agg(lambda s: 100 * (s == "Yes").mean())
    for ft, k in [("Bodily Force", "bodily"), ("Taser", "taser"), ("Chemical Irritant", "chemical")]:
        if ft in it:
            R.scalar(f"inj_{k}", it[ft], "{:.0f}")

    # ---- figure
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].plot(monthly.month, monthly["count"], color="black", linewidth=0.9, label="Observed")
    axs[0].plot(m.month, fit.mu, color=plots.SERIES[0], linewidth=1.1, label="Fitted")
    pm = m.month >= pd.Timestamp(a["break_month"])
    axs[0].plot(m.month[pm], cf[pm], color=plots.SERIES[1], linestyle="--", linewidth=1.1, label="Pre-2020 model extrapolated")
    for b in ["2020-05-25", a["second_break"]]:
        axs[0].axvline(pd.Timestamp(b), color=plots.MUTED, linewidth=0.8)
    axs[0].set_ylabel("Incidents per month")
    axs[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    axs[0].tick_params(axis="x", labelsize=7)
    axs[0].set_ylim(top=axs[0].get_ylim()[1] * 1.15)
    for col, c, mk in [("Taser (%)", plots.SERIES[0], "o"), ("Chemical irritant (%)", plots.SERIES[1], "s"), ("Black subjects (%)", plots.SERIES[2], "^")]:
        axs[1].plot(Y.Year, Y[col], marker=mk, markersize=3, color=c, label=col.replace(" (%)", ""))
    axs[1].set_ylabel("Percent")
    axs[1].set_xlabel("Year")
    axs[1].legend(fontsize=6.5, frameon=False, loc="center right")
    fig.tight_layout()
    R.figure("trend_mix", plots.save(fig, root / "reports/figures/trend_mix"))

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
