"""Simpson's paradox in athletes' graduation rates (2004 cohort data).

    python -m p064.pipeline --config config.yaml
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

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import strat as S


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
    d["ath"] = (d.Student == "Athlete").astype(int)
    R.scalar("n", len(d), "{:,d}")
    R.scalar("n_ath", int(d.ath.sum()), "{:,d}")
    t = S.cell_table(d, "ath", "Race", "Grad")
    rows = []
    for race in ["Black", "White"]:
        for e, lab in [(1, "Athlete"), (0, "Non-athlete")]:
            ev, n = t.loc[(race, e)]
            rows.append({"Race": race, "Group": lab, "Students": int(n), "Graduated within 6 years (%)": 100 * ev / n})
    for e, lab in [(1, "Athlete"), (0, "Non-athlete")]:
        s = d[d.ath == e]
        rows.append({"Race": "All", "Group": lab, "Students": len(s), "Graduated within 6 years (%)": 100 * s.Grad.mean()})
    T = pd.DataFrame(rows)
    R.table("cells", T, "Six-year graduation rates of male students by race and athletic status", {"Students": "{:,d}", "Graduated within 6 years (%)": "{:.1f}"})
    g = T.set_index(["Race", "Group"])["Graduated within 6 years (%)"]
    for race in ["Black", "White", "All"]:
        R.scalar(f"ath_{race.lower()}", g[(race, "Athlete")], "{:.1f}")
        R.scalar(f"non_{race.lower()}", g[(race, "Non-athlete")], "{:.1f}")
        R.scalar(f"diff_{race.lower()}", g[(race, "Athlete")] - g[(race, "Non-athlete")], "{:+.1f}")
    pb_ath = 100 * (d[d.ath == 1].Race == "Black").mean()
    pb_non = 100 * (d[d.ath == 0].Race == "Black").mean()
    R.scalar("pct_black_ath", pb_ath, "{:.0f}")
    R.scalar("pct_black_non", pb_non, "{:.0f}")

    rd, se = S.mh_rd(t, 1, 0)
    R.estimate("mh_rd", {"estimate": 100 * rd, "ci_low": 100 * (rd - 1.96 * se), "ci_high": 100 * (rd + 1.96 * se)}, "{:+.1f}")
    w_ath = d[d.ath == 1].Race.value_counts(normalize=True)
    w_all = d.Race.value_counts(normalize=True)
    R.scalar("std_rd_ath", 100 * S.standardised_rd(t, 1, 0, w_ath), "{:+.1f}")
    R.scalar("std_rd_all", 100 * S.standardised_rd(t, 1, 0, w_all), "{:+.1f}")
    # crude RD with CI
    p1, p0 = d[d.ath == 1].Grad.mean(), d[d.ath == 0].Grad.mean()
    se_c = np.sqrt(p1 * (1 - p1) / d.ath.sum() + p0 * (1 - p0) / (len(d) - d.ath.sum()))
    R.estimate("crude_rd", {"estimate": 100 * (p1 - p0), "ci_low": 100 * (p1 - p0 - 1.96 * se_c), "ci_high": 100 * (p1 - p0 + 1.96 * se_c)}, "{:+.1f}")
    # odds ratios and homogeneity
    tabs = [np.array([[t.loc[(r, 1)].events, t.loc[(r, 1)].n - t.loc[(r, 1)].events], [t.loc[(r, 0)].events, t.loc[(r, 0)].n - t.loc[(r, 0)].events]]) for r in ["Black", "White"]]
    st = sm.stats.StratifiedTable(tabs)
    ci = st.oddsratio_pooled_confint()
    R.estimate("mh_or", {"estimate": st.oddsratio_pooled, "ci_low": ci[0], "ci_high": ci[1]}, "{:.2f}")
    R.scalar("bd_p", st.test_equal_odds().pvalue, "{:.3f}")
    # logistic model with interaction
    fit = sm.Logit(d.Grad, sm.add_constant(pd.DataFrame({"ath": d.ath, "black": (d.Race == "Black").astype(int),
                                                          "ath_black": d.ath * (d.Race == "Black")}))).fit(disp=0)
    R.scalar("p_interaction", fit.pvalues["ath_black"], "{:.3f}")
    # race composition at which the crude difference would vanish
    rb = {e: t.loc[("Black", e)].events / t.loc[("Black", e)].n for e in [0, 1]}
    rw = {e: t.loc[("White", e)].events / t.loc[("White", e)].n for e in [0, 1]}
    # crude(athletes with Black share x) - non-athletes overall = 0
    x0 = (p0 - rw[1]) / (rb[1] - rw[1])
    R.scalar("breakeven_black_share", 100 * x0, "{:.0f}")

    fig, ax = plots.figure(4.8, 3.0)
    for i, (race, c) in enumerate([("Black", plots.SERIES[1]), ("White", plots.SERIES[0])]):
        ax.plot([0, 1], [g[(race, "Non-athlete")], g[(race, "Athlete")]], marker="o", color=c, label=f"{race} students")
    ax.plot([0, 1], [g[("All", "Non-athlete")], g[("All", "Athlete")]], marker="s", color="black", linestyle="--", label="All students")
    ax.set_xticks([0, 1], ["Non-athletes", "Athletes"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("Graduated within 6 years (%)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    R.figure("simpson", plots.save(fig, root / "reports/figures/simpson"))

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
