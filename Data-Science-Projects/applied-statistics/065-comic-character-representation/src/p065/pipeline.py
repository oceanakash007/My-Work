"""Gender representation among Marvel and DC characters, 1939-2013.

    python -m p065.pipeline --config config.yaml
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
from .dates import first_year


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["year"] = d.first_appear.map(lambda s: first_year(s, a["century_pivot"]))
    R.scalar("n", len(d), "{:,d}")
    R.scalar("pct_year_missing", 100 * d.year.isna().mean(), "{:.1f}")
    R.scalar("pct_gender_missing", 100 * d.gender.isna().mean(), "{:.1f}")
    x = d[d.gender.isin(["Male", "Female"]) & d.year.notna()].copy()
    x["female"] = (x.gender == "Female").astype(int)
    x["decade"] = (x.year // 10 * 10).astype(int)
    x["dc"] = (x.publisher == "dc").astype(int)
    x["t"] = (x.year - 1980) / 10
    R.scalar("n_analysis", len(x), "{:,d}")
    R.scalar("pct_female", 100 * x.female.mean(), "{:.0f}")
    R.scalar("year_min", int(x.year.min()), "{:d}")
    R.scalar("year_max", int(x.year.max()), "{:d}")

    # female share by decade and publisher
    T = x.groupby(["decade", "publisher"]).female.agg(["mean", "size"]).unstack()
    tab = pd.DataFrame({"Decade": [f"{int(dd)}s" for dd in T.index],
                        "Marvel characters": T[("size", "marvel")].fillna(0).astype(int).to_numpy(),
                        "Marvel female (%)": 100 * T[("mean", "marvel")].to_numpy(),
                        "DC characters": T[("size", "dc")].fillna(0).astype(int).to_numpy(),
                        "DC female (%)": 100 * T[("mean", "dc")].to_numpy()})
    R.table("decades", tab, "Female share of new characters by decade of first appearance", {"Marvel characters": "{:,d}", "DC characters": "{:,d}", "Marvel female (%)": "{:.0f}", "DC female (%)": "{:.0f}"})
    for dd in [1960, 2000]:
        R.scalar(f"fem_{dd}", 100 * x[x.decade == dd].female.mean(), "{:.0f}")
    fit = smf.logit("female ~ t * dc", x).fit(disp=0)
    R.scalar("or_decade", np.exp(fit.params["t"]), "{:.2f}")
    c = fit.conf_int().loc["t"]
    R.scalar("or_decade_ci", f"{np.exp(c[0]):.2f}-{np.exp(c[1]):.2f}", "{}")
    R.scalar("p_pub_trend", fit.pvalues["t:dc"], "{:.2f}")
    fit2 = smf.logit("female ~ t + dc", x).fit(disp=0)
    R.scalar("or_dc", np.exp(fit2.params["dc"]), "{:.2f}")

    # alignment, survival and prominence by gender
    al = x[x["align"].isin(["Good", "Bad", "Neutral"])].copy()
    al["bad"] = (al["align"] == "Bad").astype(int)
    R.scalar("bad_male", 100 * al[al.female == 0].bad.mean(), "{:.0f}")
    R.scalar("bad_female", 100 * al[al.female == 1].bad.mean(), "{:.0f}")
    fb = smf.logit("bad ~ female + t + dc", al).fit(disp=0)
    x["dead"] = (x.alive == "Deceased Characters").astype(int)
    fd = smf.logit("dead ~ female + t + dc + np.log(appearances.fillna(1))", x.assign(appearances=x.appearances.fillna(1))).fit(disp=0)
    ap = x.dropna(subset=["appearances"])
    nb = smf.glm("appearances ~ female + C(decade) + dc", ap, family=sm.families.NegativeBinomial(alpha=2.0)).fit()
    rows = []
    for nm, f_, k in [("Villain (vs hero/neutral)", fb, "female"), ("Deceased", fd, "female"), ("Appearances (rate ratio)", nb, "female")]:
        ci = f_.conf_int().loc[k]
        rows.append({"Outcome": nm, "Female vs male": np.exp(f_.params[k]), "95% CI": f"{np.exp(ci[0]):.2f}-{np.exp(ci[1]):.2f}", "p-value": f_.pvalues[k]})
    O = pd.DataFrame(rows)
    R.table("outcomes", O, "Character outcomes for female vs male characters (adjusted for first-appearance year and publisher)",
            {"Female vs male": "{:.2f}", "p-value": "{:.3f}"}, note="Odds ratios from logistic regression (villain, deceased; deceased also adjusted for log appearances) and a rate ratio from negative binomial regression (appearances, decade effects).")
    for i, k in enumerate(["bad", "dead", "app"]):
        R.scalar(f"eff_{k}", O.iloc[i]["Female vs male"], "{:.2f}")
        R.scalar(f"effci_{k}", O.iloc[i]["95% CI"], "{}")
    R.scalar("dead_male", 100 * x[x.female == 0].dead.mean(), "{:.0f}")
    R.scalar("dead_female", 100 * x[x.female == 1].dead.mean(), "{:.0f}")
    R.scalar("med_app_male", float(ap[ap.female == 0].appearances.median()), "{:.0f}")
    R.scalar("med_app_female", float(ap[ap.female == 1].appearances.median()), "{:.0f}")

    yr = x[(x.year >= 1940) & (x.year <= 2012)].groupby(["year", "publisher"]).female.mean().unstack().rolling(5, center=True, min_periods=3).mean()
    fig, ax = plots.figure(5.0, 3.0)
    for p, c in [("marvel", plots.SERIES[1]), ("dc", plots.SERIES[0])]:
        ax.plot(yr.index, 100 * yr[p], color=c, label=p.upper() if p == "dc" else "Marvel")
    ax.set_xlabel("Year of first appearance")
    ax.set_ylabel("Female share of new characters (%, 5-yr mean)")
    ax.legend(fontsize=7, frameon=False)
    R.figure("trend", plots.save(fig, root / "reports/figures/trend"))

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
