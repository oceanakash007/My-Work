"""Immigration-policy attitudes across 80 countries (WVS waves 3-6): variance decomposition and trends.

    python -m p052.pipeline --config config.yaml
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
import yaml
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import varcomp as V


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
    R.scalar("n_cw_all", d.dropna(subset=["country"]).groupby(["country", "s002"]).ngroups, "{:d}")
    x = d.dropna(subset=["e143", "country"]).copy()
    cw_all = d.dropna(subset=["country"]).groupby(["country", "s002"]).e143.apply(lambda s: s.notna().mean())
    R.scalar("n_cw_not_asked", int((cw_all == 0).sum()), "{:d}")
    R.scalar("n_resp", len(x), "{:,d}")
    R.scalar("n_countries", x.country.nunique(), "{:d}")
    R.scalar("n_cw", x.groupby(["country", "s002"]).ngroups, "{:d}")
    R.scalar("year_min", int(x.s020.min()), "{:d}")
    R.scalar("year_max", int(x.s020.max()), "{:d}")
    x["score"] = x.e143.astype(float)
    x["restrict"] = (x.score >= 3).astype(float)
    x["cw"] = x.country + "_" + x.s002.astype(str)
    for k in range(1, 5):
        R.scalar(f"pct_cat_{k}", 100 * (x.score == k).mean(), "{:.0f}")
    R.scalar("pct_restrict", 100 * x.restrict.mean(), "{:.0f}")

    # ---- variance decomposition
    vs = V.nested(x.score.to_numpy(), x.country.to_numpy(), x.cw.to_numpy())
    tot = sum(vs.values())
    vb = V.nested(x.restrict.to_numpy(), x.country.to_numpy(), x.cw.to_numpy())
    totb = sum(vb.values())
    rows = [{"Outcome": "Policy score (1-4)", "Country (%)": 100 * vs["country"] / tot, "Wave within country (%)": 100 * vs["wave_in_country"] / tot,
             "Individual (%)": 100 * vs["individual"] / tot, "Total variance": tot},
            {"Outcome": "Restrictive (strict limits or prohibit)", "Country (%)": 100 * vb["country"] / totb, "Wave within country (%)": 100 * vb["wave_in_country"] / totb,
             "Individual (%)": 100 * vb["individual"] / totb, "Total variance": totb}]
    # bootstrap over countries
    countries = x.country.unique()
    gidx = {c: np.flatnonzero(x.country.to_numpy() == c) for c in countries}
    bs = []
    with env.timer(timing, "boot_seconds"):
        for _ in range(200):
            pick = rng.choice(countries, len(countries))
            idx = np.concatenate([gidx[c] for c in pick])
            lab = np.concatenate([np.full(len(gidx[c]), i) for i, c in enumerate(pick)])
            cwl = np.char.add(lab.astype(str), np.char.add("_", x.s002.to_numpy()[idx].astype(str)))
            r = V.nested(x.score.to_numpy()[idx], lab, cwl)
            t = sum(r.values())
            bs.append([100 * r["country"] / t, 100 * r["wave_in_country"] / t])
    bs = np.array(bs)
    D = pd.DataFrame(rows)
    R.table("variance", D, f"Decomposition of variance in immigration-policy attitudes ({x.country.nunique()} countries, {x.cw.nunique()} country-waves, {len(x):,} respondents)",
            {"Country (%)": "{:.1f}", "Wave within country (%)": "{:.1f}", "Individual (%)": "{:.1f}", "Total variance": "{:.3f}"},
            note="Method-of-moments estimates for a three-level random-effects model. Policy score: 1 = let anyone come, 2 = as long as jobs are available, 3 = strict limits, 4 = prohibit.")
    R.estimate("pct_country", {"estimate": rows[0]["Country (%)"], "ci_low": np.percentile(bs[:, 0], 2.5), "ci_high": np.percentile(bs[:, 0], 97.5)}, "{:.1f}")
    R.estimate("pct_wave", {"estimate": rows[0]["Wave within country (%)"], "ci_low": np.percentile(bs[:, 1], 2.5), "ci_high": np.percentile(bs[:, 1], 97.5)}, "{:.1f}")
    R.scalar("pct_indiv", rows[0]["Individual (%)"], "{:.1f}")
    R.scalar("pct_country_bin", rows[1]["Country (%)"], "{:.1f}")
    R.scalar("pct_wave_bin", rows[1]["Wave within country (%)"], "{:.1f}")
    R.scalar("icc_cw", 100 * (vs["country"] + vs["wave_in_country"]) / tot, "{:.1f}")

    # ---- country-wave means
    cwm = x.groupby(["country", "s002", "s020"]).agg(mean=("score", "mean"), restrict=("restrict", "mean"), n=("score", "size")).reset_index()
    R.scalar("cw_mean_min", cwm["mean"].min(), "{:.2f}")
    R.scalar("cw_mean_max", cwm["mean"].max(), "{:.2f}")
    R.scalar("cw_restrict_min", 100 * cwm.restrict.min(), "{:.0f}")
    R.scalar("cw_restrict_max", 100 * cwm.restrict.max(), "{:.0f}")
    R.scalar("corr_mean_restrict", stats.spearmanr(cwm["mean"], cwm.restrict)[0], "{:.2f}")
    latest = cwm.sort_values("s020").groupby("country").tail(1).sort_values("mean")
    ext = pd.concat([latest.head(6), latest.tail(6)])
    ext = ext.assign(**{"Restrictive (%)": 100 * ext.restrict})[["country", "s020", "mean", "Restrictive (%)", "n"]]
    ext.columns = ["Country", "Survey year", "Mean score", "Restrictive (%)", "Respondents"]
    R.table("extremes", ext, "Least and most restrictive countries at their latest survey", {"Survey year": "{:d}", "Mean score": "{:.2f}", "Restrictive (%)": "{:.0f}", "Respondents": "{:,d}"})
    R.scalar("least_country", latest.iloc[0].country, "{}")
    R.scalar("most_country", latest.iloc[-1].country, "{}")

    # ---- within-country trends (countries with >= 2 waves)
    tr = []
    for c, g in x.groupby("country"):
        if g.s002.nunique() < a["min_waves_for_trend"]:
            continue
        # trend from country-wave means weighted by their precision (2-4 waves per country)
        m = g.groupby("s020").score.agg(["mean", "var", "size"])
        Xm = sm.add_constant((m.index.to_numpy() - 2000) / 10.0)
        wls = sm.WLS(m["mean"].to_numpy(), Xm, weights=(m["size"] / m["var"]).to_numpy()).fit()
        se = float(np.sqrt(1.0 / np.sum((m["size"] / m["var"]).to_numpy() * (Xm[:, 1] - np.average(Xm[:, 1], weights=(m["size"] / m["var"]).to_numpy())) ** 2)))
        tr.append({"country": c, "slope": wls.params[1], "se": se, "waves": g.s002.nunique(), "span": g.s020.max() - g.s020.min()})
    Tr = pd.DataFrame(tr)
    ma = V.dersimonian_laird(Tr.slope.to_numpy(), Tr.se.to_numpy())
    R.scalar("n_trend_countries", len(Tr), "{:d}")
    R.estimate("trend_mu", {"estimate": ma["mu"], "ci_low": ma["mu"] - 1.96 * ma["se"], "ci_high": ma["mu"] + 1.96 * ma["se"]}, "{:+.2f}")
    R.scalar("trend_tau", ma["tau"], "{:.2f}")
    R.scalar("trend_itwo", 100 * ma["i2"], "{:.0f}")
    z = Tr.slope / Tr.se
    R.scalar("n_sig_up", int((z > 1.96).sum()), "{:d}")
    R.scalar("n_sig_down", int((z < -1.96).sum()), "{:d}")
    R.scalar("pred_lo", ma["mu"] - 1.96 * ma["tau"], "{:+.2f}")
    R.scalar("pred_hi", ma["mu"] + 1.96 * ma["tau"], "{:+.2f}")

    # ---- figure
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    ls = latest.reset_index(drop=True)
    axs[0].scatter(ls["mean"], np.arange(len(ls)), s=8, color=plots.SERIES[0])
    for i in [0, len(ls) - 1]:
        axs[0].annotate(ls.country[i], (ls["mean"][i], i), fontsize=6.5, xytext=(5, -2), textcoords="offset points")
    axs[0].set_yticks([])
    axs[0].set_xlabel("Mean score, latest wave (1 open, 4 prohibit)", fontsize=8)
    axs[0].set_ylabel("Countries (sorted)")
    axs[0].set_xlim(right=ls["mean"].max() + 0.55)
    axs[1].hist(Tr.slope, bins=18, color=plots.SERIES[0], alpha=0.8)
    axs[1].axvline(0, color=plots.MUTED, linewidth=0.8)
    axs[1].axvline(ma["mu"], color=plots.SERIES[1], linewidth=1.4, label=f"Pooled mean")
    axs[1].set_xlabel("Change per decade (score points)", fontsize=8)
    axs[1].set_ylabel("Countries")
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    R.figure("countries_trends", plots.save(fig, root / "reports/figures/countries_trends"))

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
