"""Christmas Bird Count species trends, 1970-2017, with effort offsets.

    python -m p078.pipeline --config config.yaml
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
from .trend import bh, eb_shrink, nb_trend


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    R.scalar("n_species_all", d.species.nunique(), "{:d}")
    R.scalar("year_min", int(d.year.min()), "{:d}")
    R.scalar("year_max", int(d.year.max()), "{:d}")
    eff = d.drop_duplicates("year").set_index("year").hours
    R.scalar("hours_early", float(eff.loc[1921:1940].mean()), "{:.0f}")
    R.scalar("hours_late", float(eff.loc[1998:2017].mean()), "{:.0f}")
    x = d[d.year >= a["start"]]
    pres = x[x["count"] > 0].groupby("species").year.nunique()
    sp = pres[pres >= a["min_years_present"]].index
    R.scalar("n_species", len(sp), "{:d}")
    rows = []
    for s in sp:
        g = x[x.species == s]
        try:
            b, se = nb_trend(g)
        except Exception:
            continue
        rows.append({"species": s, "b": b, "se": se, "mean_count": g["count"].mean()})
    T = pd.DataFrame(rows)
    T["p"] = 2 * stats.norm.sf(np.abs(T.b / T.se))
    T["sig"] = bh(T.p.to_numpy(), a["fdr"])
    T["post"], tau = eb_shrink(T.b.to_numpy(), T.se.to_numpy())
    T["pct_decade"] = 100 * (np.exp(T.b) - 1)
    T["pct_post"] = 100 * (np.exp(T.post) - 1)
    R.scalar("n_fit", len(T), "{:d}")
    R.scalar("n_up", int((T.sig & (T.b > 0)).sum()), "{:d}")
    R.scalar("n_down", int((T.sig & (T.b < 0)).sum()), "{:d}")
    R.scalar("median_trend", float(T.pct_decade.median()), "{:+.1f}")
    R.scalar("tau", 100 * tau, "{:.0f}")
    # effort elasticity check on total count
    tot = x.groupby("year").agg(count=("count", "sum"), hours=("hours", "first")).reset_index()
    X = sm.add_constant(pd.DataFrame({"t": (tot.year - 2000) / 10, "lh": np.log(tot.hours)}))
    fit = sm.GLM(tot["count"], X, family=sm.families.NegativeBinomial(alpha=0.05)).fit()
    R.scalar("effort_elasticity", fit.params["lh"], "{:.2f}")
    ci = fit.conf_int().loc["lh"]
    R.scalar("effort_elasticity_ci", f"{ci[0]:.2f} to {ci[1]:.2f}", "{}")
    # sensitivity: log(hours) as a covariate instead of an offset
    alt = []
    for sname in T.species:
        g = x[x.species == sname]
        Xs = sm.add_constant(pd.DataFrame({"t": (g.year - 2000) / 10, "lh": np.log(g.hours)}))
        try:
            ff = sm.GLM(g["count"].to_numpy(), Xs, family=sm.families.NegativeBinomial(alpha=0.5)).fit()
            alt.append(ff.params["t"])
        except Exception:
            alt.append(np.nan)
    T["b_alt"] = alt
    R.scalar("median_trend_alt", float(100 * (np.exp(np.nanmedian(T.b_alt)) - 1)), "{:+.1f}")
    R.scalar("rho_alt", float(stats.spearmanr(T.b, T.b_alt, nan_policy="omit")[0]), "{:.2f}")
    hrs = x.drop_duplicates("year")
    R.scalar("hours_1970", float(hrs[hrs.year.between(1970, 1979)].hours.mean()), "{:.0f}")
    R.scalar("hours_2010", float(hrs[hrs.year.between(2008, 2017)].hours.mean()), "{:.0f}")
    top = pd.concat([T.sort_values("post").head(8), T.sort_values("post").tail(8)])
    tab = top[["species", "mean_count", "pct_decade", "pct_post", "p"]].copy()
    tab["FDR significant"] = np.where(top.sig, "yes", "no")
    tab.columns = ["Species", "Mean count per year", "Trend (% per decade)", "Shrunken trend (%)", "p", "FDR significant"]
    R.table("trends", tab, f"Steepest declines and increases, {a['start']}-{int(d.year.max())} (negative binomial with log-hours offset)",
            {"Mean count per year": "{:.1f}", "Trend (% per decade)": "{:+.0f}", "Shrunken trend (%)": "{:+.0f}", "p": "{:.4f}"},
            note="Shrunken: normal empirical-Bayes posterior mean across species. FDR: Benjamini-Hochberg at 5%.")
    for name, k in [(T.sort_values("post").iloc[0].species, "worst"), (T.sort_values("post").iloc[-1].species, "best")]:
        R.scalar(f"{k}_species", name, "{}")
        R.scalar(f"{k}_pct", float(T.set_index("species").loc[name, "pct_post"]), "{:+.0f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].hist(T.pct_decade.clip(-80, 300), bins=30, color=plots.SERIES[0], alpha=0.8)
    axs[0].axvline(0, color="black", linewidth=0.6)
    axs[0].set_xlabel("Trend (% per decade, clipped)")
    axs[0].set_ylabel("Species")
    axs[1].scatter(T.pct_decade.clip(-80, 300), T.pct_post.clip(-80, 300), s=np.clip(np.log1p(T.mean_count) * 6, 3, 40), color=plots.SERIES[1], alpha=0.6)
    axs[1].plot([-80, 300], [-80, 300], color=plots.MUTED, linestyle="--", linewidth=0.8)
    axs[1].set_xlabel("Raw trend (%/decade)")
    axs[1].set_ylabel("Shrunken trend (%/decade)")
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
