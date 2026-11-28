"""Restaurant inspection scores in Anchorage: data audit, variance components, weekend effect and regression to the mean.

    python -m p031.pipeline --config config.yaml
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
from . import rtm


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data").rename(columns={"inspection_score": "score", "Year": "year",
                                                                        "NumberofLocations": "nloc", "Weekend": "weekend"})
    d["weekend"] = d.weekend.astype(str).str.lower().isin(["true", "1"]).astype(float)
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_bus", d.business_name.nunique(), "{:,}")
    R.scalar("years", f"{d.year.min()}-{d.year.max()}", "{}")
    R.scalar("missing_years", ", ".join(str(y) for y in range(d.year.min(), d.year.max() + 1) if y not in set(d.year)), "{}")
    R.scalar("pct_perfect", 100 * (d.score == 100).mean(), "{:.0f}")
    R.scalar("mean_score", d.score.mean(), "{:.1f}")
    R.scalar("pct_below90", 100 * (d.score < 90).mean(), "{:.1f}")
    R.scalar("min_score", d.score.min(), "{:.0f}")
    R.scalar("n_weekend", int(d.weekend.sum()), "{:d}")

    # ---- audit of "NumberofLocations"
    g = d.groupby("business_name").agg(rows=("score", "size"), nloc=("nloc", "first"), years=("year", "nunique"))
    R.scalar("corr_nloc_rows", np.corrcoef(g.rows, g.nloc)[0, 1], "{:.2f}")
    R.scalar("ratio_nloc_rows", float((g.nloc / g.rows).median()), "{:.2f}")
    R.scalar("mcd_rows", int(g.loc["MCDONALD'S", "rows"]) if "MCDONALD'S" in g.index else 0, "{:d}")
    R.scalar("mcd_nloc", int(g.loc["MCDONALD'S", "nloc"]) if "MCDONALD'S" in g.index else 0, "{:d}")
    single = g[g.index.str.contains("PUB|ELEMENTARY|SENIOR CENTER|CAFETERIA", regex=True)]
    R.scalar("single_site_median_nloc", float(single.nloc.median()), "{:.0f}")
    aud = g.sort_values("rows", ascending=False).head(6).reset_index().rename(columns={"business_name": "Business name", "rows": "Inspections in data",
                                                                                       "nloc": "Reported 'number of locations'", "years": "Years observed"})
    R.table("audit", aud, "The six most frequently inspected business names: reported number of locations versus inspection records",
            {"Inspections in data": "{:,}", "Reported 'number of locations'": "{:,}", "Years observed": "{:d}"})

    # ---- trends
    yr = d.groupby("year").agg(mean=("score", "mean"), perfect=("score", lambda s: 100 * (s == 100).mean()), below90=("score", lambda s: 100 * (s < 90).mean()), n=("score", "size"))
    R.scalar("mean_early", d.score[d.year <= 2009].mean(), "{:.1f}")
    R.scalar("mean_late", d.score[d.year >= 2015].mean(), "{:.1f}")
    R.scalar("perfect_early", 100 * (d.score[d.year <= 2009] == 100).mean(), "{:.0f}")
    R.scalar("perfect_late", 100 * (d.score[d.year >= 2015] == 100).mean(), "{:.0f}")

    # ---- variance components
    z = d.score - d.groupby("year").score.transform("mean")
    vc = rtm.variance_components(z, d.business_name)
    R.scalar("vc_between_sd", np.sqrt(vc["between"]), "{:.2f}")
    R.scalar("vc_within_sd", np.sqrt(vc["within"]), "{:.2f}")
    R.scalar("icc", vc["icc"], "{:.2f}")
    R.scalar("rel_one", vc["between"] / (vc["between"] + vc["within"]), "{:.2f}")
    R.scalar("rel_five", vc["between"] / (vc["between"] + vc["within"] / 5), "{:.2f}")

    # ---- weekend effect with business and year fixed effects
    X = pd.get_dummies(d[["business_name", "year"]].astype(str), drop_first=True, dtype=float)
    Xw = pd.concat([d[["weekend"]], X], axis=1)
    Xw.insert(0, "const", 1.0)
    m = sm.OLS(d.score, Xw).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.business_name)[0]})
    R.estimate("weekend", {"estimate": m.params["weekend"], "ci_low": m.conf_int().loc["weekend", 0], "ci_high": m.conf_int().loc["weekend", 1]}, "{:.2f}")
    raw_w = d.score[d.weekend == 1].mean() - d.score[d.weekend == 0].mean()
    R.scalar("weekend_raw", raw_w, "{:.2f}")

    # ---- regression to the mean after a poor year
    d["rnk"] = 0
    pairs = rtm.rtm_pairs(d, "business_name", "year", "score").rename(columns={"next_year": "next_year"})
    pm = d.groupby("year").score.mean()
    pairs["pred"] = rtm.rtm_prediction(pairs, pm, vc["between"], vc["within"], "year")
    pairs["poor"] = pairs["mean"] < a["poor_threshold"]
    pairs["gap"] = (pairs["next_year"] - pairs["year"]).astype(int)
    R.scalar("n_pairs", len(pairs), "{:,}")
    R.scalar("n_poor", int(pairs.poor.sum()), "{:,}")
    rows = []
    bus = pairs.business_name.to_numpy()
    for lab, msk in [(f"Poor year (mean < {a['poor_threshold']})", pairs.poor), ("Other years", ~pairs.poor), ("All", pairs.poor | ~pairs.poor)]:
        s = pairs[msk]
        obs_change = (s.next_mean - s["mean"]).mean()
        pred_change = (s.pred - s["mean"]).mean()
        excess = (s.next_mean - s.pred)
        # cluster bootstrap by business
        ub = s.business_name.unique()
        idx = {b: np.flatnonzero(s.business_name.to_numpy() == b) for b in ub}
        boots = []
        for _ in range(a["n_boot"]):
            pick = rng.choice(ub, len(ub))
            ii = np.concatenate([idx[b] for b in pick])
            boots.append(excess.to_numpy()[ii].mean())
        rows.append({"Group": lab, "Business-years": len(s), "Current mean": s["mean"].mean(), "Next mean": s.next_mean.mean(),
                     "Observed change": obs_change, "Change expected from regression to the mean": pred_change,
                     "Excess improvement": excess.mean(), "Lower 95%": np.percentile(boots, 2.5), "Upper 95%": np.percentile(boots, 97.5)})
    RT = pd.DataFrame(rows)
    R.table("rtm", RT, "Score changes after a business-year compared with the change expected from regression to the mean",
            {"Business-years": "{:,}", "Current mean": "{:.1f}", "Next mean": "{:.1f}", "Observed change": "{:+.2f}",
             "Change expected from regression to the mean": "{:+.2f}", "Excess improvement": "{:+.2f}", "Lower 95%": "{:+.2f}", "Upper 95%": "{:+.2f}"},
            note="Expected next mean = next year's overall mean + reliability-shrunk current deviation, reliability = between / (between + within / n). Bootstrap over businesses.")
    pr = RT.iloc[0]
    R.scalar("poor_obs", pr["Observed change"], "{:.1f}")
    R.scalar("poor_pred", pr["Change expected from regression to the mean"], "{:.1f}")
    R.estimate("poor_excess", {"estimate": pr["Excess improvement"], "ci_low": pr["Lower 95%"], "ci_high": pr["Upper 95%"]}, "{:.2f}")
    R.scalar("pct_rtm", 100 * pr["Change expected from regression to the mean"] / pr["Observed change"], "{:.0f}")
    R.scalar("other_excess", RT.iloc[1]["Excess improvement"], "{:.2f}")
    # difference in excess between poor and other years (benchmark-bias corrected), bootstrap over businesses
    ex = (pairs.next_mean - pairs.pred).to_numpy()
    poor = pairs.poor.to_numpy()
    ub = pairs.business_name.unique()
    idx = {b: np.flatnonzero(bus == b) for b in ub}
    dd = []
    for _ in range(a["n_boot"]):
        ii = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        e_, p_ = ex[ii], poor[ii]
        dd.append(e_[p_].mean() - e_[~p_].mean())
    est = ex[poor].mean() - ex[~poor].mean()
    R.estimate("excess_diff", {"estimate": est, "ci_low": np.percentile(dd, 2.5), "ci_high": np.percentile(dd, 97.5)}, "{:.2f}")

    # ---- figures
    fig, axes = plots.figure(6.4, 2.7, ncols=2)
    ax = axes[0]
    vals = d.score.value_counts().sort_index()
    vals = vals[vals.index >= 70]
    ax.bar(vals.index, 100 * vals / len(d), color=plots.SERIES[0], width=0.8)
    ax.set_xlabel("Inspection score (scores below 70 not shown)")
    ax.set_ylabel("Share of inspections (%)")
    ax.set_title("A. Distribution", loc="left", fontsize=9)
    ax = axes[1]
    for seg in [(2000, 2009), (2015, 2019)]:
        s = yr.loc[seg[0]:seg[1]]
        ax.plot(s.index, s.perfect, color=plots.SERIES[0], marker="o", markersize=3)
        ax.plot(s.index, s.below90, color=plots.SERIES[1], marker="s", markersize=3)
    ax.plot([], [], color=plots.SERIES[0], marker="o", markersize=3, label="Perfect score (100)")
    ax.plot([], [], color=plots.SERIES[1], marker="s", markersize=3, label="Below 90")
    ax.set_ylabel("Share of inspections (%)")
    ax.set_xlabel("Year (no data 2010-2014)")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("B. Trends", loc="left", fontsize=9)
    R.figure("scores", plots.save(fig, root / "reports/figures/scores"))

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
