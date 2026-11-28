"""Affective polarisation in the US, 1978-2012: trends, decomposition, heterogeneity and panel stability.

    python -m p054.pipeline --config config.yaml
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
from . import polar as P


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
    R.scalar("n_rows", len(d), "{:,d}")
    R.scalar("n_years", d.year.nunique(), "{:d}")
    x = P.partisan_frame(d)
    R.scalar("n_partisans", len(x), "{:,d}")
    R.scalar("pct_pure_indep", 100 * (d.pid7 == 4).mean(), "{:.0f}")
    x["decade"] = (x.year - 1978) / 10.0
    x["college"] = (x.educat >= 6).astype(float)
    x["interested"] = (x.polint == 4).astype(float)
    x.loc[x.polint.isna(), "interested"] = np.nan

    # ---- yearly means with cluster bootstrap (respondents)
    Y = x.groupby("year").agg(in_party=("in_party", "mean"), out_party=("out_party", "mean"), gap=("gap", "mean"),
                              strong=("strength", lambda s: (s == "Strong").mean()), n=("gap", "size")).reset_index()
    for yr in [1978, 1980, 2008, 2012]:
        r = Y[Y.year == yr].iloc[0]
        R.scalar(f"gap_{yr}", r.gap, "{:.1f}")
        R.scalar(f"in_{yr}", r.in_party, "{:.1f}")
        R.scalar(f"out_{yr}", r.out_party, "{:.1f}")
        R.scalar(f"strong_{yr}", 100 * r.strong, "{:.0f}")
    early = x[x.year.isin(a["early_years"])]
    late = x[x.year.isin(a["late_years"])]
    for nm, col in [("d_gap", "gap"), ("d_in", "in_party"), ("d_out", "out_party")]:
        bs = [late[col].sample(frac=1, replace=True, random_state=int(rng.integers(1e9))).mean() -
              early[col].sample(frac=1, replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(a["n_boot"])]
        R.estimate(nm, {"estimate": late[col].mean() - early[col].mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.1f}")

    # trend regressions (cluster by respondent because of panel overlap)
    rows = []
    for nm, f in [("Gap (in minus out)", "gap ~ decade"), ("In-party rating", "in_party ~ decade"), ("Out-party rating", "out_party ~ decade")]:
        for party in ["All partisans", "Democrat", "Republican"]:
            s = x if party == "All partisans" else x[x.party == party]
            fit = smf.ols(f, s).fit(cov_type="cluster", cov_kwds={"groups": s.uid})
            rows.append({"Outcome": nm, "Group": party, "1978 level": fit.params["Intercept"], "Change per decade": fit.params["decade"],
                         "95% CI": f"{fit.conf_int().loc['decade', 0]:+.1f} to {fit.conf_int().loc['decade', 1]:+.1f}"})
    T = pd.DataFrame(rows)
    R.table("trends", T, f"Linear trends in party thermometer ratings among partisans, 1978-2012 (n = {len(x):,})",
            {"1978 level": "{:.1f}", "Change per decade": "{:+.1f}"}, note="OLS with standard errors clustered by respondent (panel respondents appear in several years). Thermometers range 0-100.")
    t = T.set_index(["Outcome", "Group"])
    R.scalar("trend_gap", t.loc[("Gap (in minus out)", "All partisans"), "Change per decade"], "{:+.1f}")
    R.scalar("trend_in", t.loc[("In-party rating", "All partisans"), "Change per decade"], "{:+.1f}")
    R.scalar("trend_out", t.loc[("Out-party rating", "All partisans"), "Change per decade"], "{:+.1f}")
    R.scalar("trend_gap_dem", t.loc[("Gap (in minus out)", "Democrat"), "Change per decade"], "{:+.1f}")
    R.scalar("trend_gap_rep", t.loc[("Gap (in minus out)", "Republican"), "Change per decade"], "{:+.1f}")
    R.scalar("pct_zero_out_early", 100 * (early.out_party == 0).mean(), "{:.0f}")
    R.scalar("pct_zero_out_late", 100 * (late.out_party == 0).mean(), "{:.0f}")
    R.scalar("pct_le_twenty_out_early", 100 * (early.out_party <= 20).mean(), "{:.0f}")
    R.scalar("pct_le_twenty_out_late", 100 * (late.out_party <= 20).mean(), "{:.0f}")

    # ---- shift-share: composition of partisan strength vs within-strength change
    ss = P.shift_share(early, late, "strength")
    R.scalar("ss_total", ss["total"], "{:+.1f}")
    R.scalar("ss_comp", ss["composition"], "{:+.1f}")
    R.scalar("ss_within", ss["within"], "{:+.1f}")
    R.scalar("ss_comp_pct", 100 * ss["composition"] / ss["total"], "{:.0f}")
    bs = []
    for _ in range(a["n_boot"]):
        e = early.sample(frac=1, replace=True, random_state=int(rng.integers(1e9)))
        l_ = late.sample(frac=1, replace=True, random_state=int(rng.integers(1e9)))
        bs.append(100 * P.shift_share(e, l_, "strength")["composition"] / P.shift_share(e, l_, "strength")["total"])
    R.scalar("ss_comp_pct_lo", np.percentile(bs, 2.5), "{:.0f}")
    R.scalar("ss_comp_pct_hi", np.percentile(bs, 97.5), "{:.0f}")
    gs = []
    for s in ["Strong", "Weak", "Leaner"]:
        gs.append({"Strength": s, "Share early (%)": 100 * (early.strength == s).mean(), "Share late (%)": 100 * (late.strength == s).mean(),
                   "Gap early": early[early.strength == s].gap.mean(), "Gap late": late[late.strength == s].gap.mean()})
    GS = pd.DataFrame(gs)
    GS["Change in gap"] = GS["Gap late"] - GS["Gap early"]
    R.table("shiftshare", GS, f"Partisan strength composition and affective gap, {'/'.join(map(str, a['early_years']))} vs {'/'.join(map(str, a['late_years']))}",
            {"Share early (%)": "{:.0f}", "Share late (%)": "{:.0f}", "Gap early": "{:.1f}", "Gap late": "{:.1f}", "Change in gap": "{:+.1f}"},
            note=f"Shift-share decomposition: total change {ss['total']:+.1f} = composition {ss['composition']:+.1f} + within-strength {ss['within']:+.1f} points.")
    for _, r in GS.iterrows():
        R.scalar(f"chg_{r.Strength.lower()}", r["Change in gap"], "{:+.1f}")

    # ---- heterogeneity: who polarised faster?
    h = x.dropna(subset=["college", "interested", "age"]).copy()
    h["age_c"] = (h.age - 45) / 10
    fit = smf.ols("gap ~ decade * (college + interested + age_c) + C(party) + C(strength)", h).fit(cov_type="cluster", cov_kwds={"groups": h.uid})
    for term, k in [("decade:college", "college"), ("decade:interested", "interest"), ("decade:age_c", "age")]:
        ci = fit.conf_int().loc[term]
        R.estimate(f"het_{k}", {"estimate": fit.params[term], "ci_low": ci[0], "ci_high": ci[1]}, "{:+.1f}")
    R.scalar("het_base", fit.params["decade"], "{:+.1f}")
    R.scalar("n_het", len(h), "{:,d}")

    # ---- panel: within-person stability of the gap
    pan = x[x.uid.duplicated(keep=False)].sort_values(["uid", "year"])
    pairs = []
    for uid, g in pan.groupby("uid"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            if g.party[i] == g.party[i - 1]:
                pairs.append({"g0": g.gap[i - 1], "g1": g.gap[i], "gap_years": g.year[i] - g.year[i - 1]})
    PP = pd.DataFrame(pairs)
    R.scalar("n_panel_pairs", len(PP), "{:,d}")
    R.scalar("panel_r", np.corrcoef(PP.g0, PP.g1)[0, 1], "{:.2f}")
    R.scalar("panel_abs_change", (PP.g1 - PP.g0).abs().mean(), "{:.1f}")
    R.scalar("panel_mean_change", (PP.g1 - PP.g0).mean(), "{:+.1f}")
    R.scalar("panel_pct_party_switch", 100 * (1 - len(PP) / max(1, sum(len(g) - 1 for _, g in pan.groupby("uid")))), "{:.0f}")

    # ---- figure
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].plot(Y.year, Y.in_party, marker="o", markersize=3, color=plots.SERIES[0], label="In-party")
    axs[0].plot(Y.year, Y.out_party, marker="s", markersize=3, color=plots.SERIES[1], label="Out-party")
    axs[0].set_ylabel("Mean thermometer rating (0-100)")
    axs[0].set_xlabel("Survey year")
    axs[0].set_ylim(20, 80)
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    for s, c, mk in [("Strong", plots.SERIES[0], "o"), ("Weak", plots.SERIES[2], "^"), ("Leaner", plots.SERIES[3], "s")]:
        ys = x[x.strength == s].groupby("year").gap.mean()
        axs[1].plot(ys.index, ys.values, marker=mk, markersize=3, color=c, label=f"{s} partisans")
    axs[1].set_ylabel("Affective gap (in minus out)")
    axs[1].set_xlabel("Survey year")
    axs[1].legend(fontsize=7, frameon=False, loc="upper left")
    axs[1].set_ylim(top=axs[1].get_ylim()[1] * 1.12)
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
