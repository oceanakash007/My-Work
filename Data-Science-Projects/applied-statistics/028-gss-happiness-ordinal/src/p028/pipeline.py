"""Income, marital history and happiness in the GSS 1994-2006: ordered and generalised ordered logit.

    python -m p028.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import ordinal as O

LABELS = {"inc_lt10": "Family income < $10,000", "inc_10_20": "Family income $10,000-19,999", "inc_20_25": "Family income $20,000-24,999",
          "ever_married": "Married or widowed (asked divorce item)", "ever_divorced": "Previously divorced or separated", "widowed": "Ever widowed", "unemployed_now": "Unemployed, laid off",
          "retired": "Retired", "attend_weekly": "Attends religious services weekly", "attend_never": "Never attends",
          "female": "Female", "black": "Black", "educ_c": "Years of education (per year)", "kids": "Children under 18 in household",
          "lived_both_parents": "Lived with both parents at 16"}


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = O.prepare(raw)
    R.scalar("n_raw", len(d), "{:,}")
    R.scalar("pct_income_top", 100 * (raw.income == "$25000 or more").mean() / raw.income.notna().mean(), "{:.0f}")
    d = d[d.inc_known & d.attend_known & d.y.notna() & d.educ.notna() & raw[["babies", "preteen", "teens", "mothfath16"]].notna().all(axis=1)].reset_index(drop=True)
    R.scalar("n", len(d), "{:,}")
    for k, lab in [(0, "not"), (1, "pretty"), (2, "very")]:
        R.scalar(f"pct_{lab}", 100 * (d.y == k).mean(), "{:.0f}")
    R.scalar("very_low_inc", 100 * (d.y[d.inc_lt10 == 1] == 2).mean(), "{:.0f}")
    R.scalar("very_high_inc", 100 * (d.y[(d.inc_lt10 + d.inc_10_20 + d.inc_20_25) == 0] == 2).mean(), "{:.0f}")
    R.scalar("not_low_inc", 100 * (d.y[d.inc_lt10 == 1] == 0).mean(), "{:.0f}")
    R.scalar("not_high_inc", 100 * (d.y[(d.inc_lt10 + d.inc_10_20 + d.inc_20_25) == 0] == 0).mean(), "{:.0f}")

    X = O.design(d)
    y = d.y.to_numpy().astype(int)
    with env.timer(timing, "fit_seconds"):
        po = O.ordered_logit(y, X)
        diff, z, stat, (m1, m2) = O.brant(y, X, a["n_boot"], seed)
    df_ = len(diff)
    R.scalar("brant_stat", stat, "{:.1f}")
    R.scalar("brant_df", df_, "{:d}")
    R.scalar("brant_p", stats.chi2.sf(stat, df_), "{:.3f}" if stats.chi2.sf(stat, df_) >= 0.001 else "{:.1e}")

    rows = []
    for c in O.COVARS:
        rows.append({"Characteristic": LABELS[c], "Ordered logit OR": np.exp(po.params[c]),
                     "95% CI": f"{np.exp(po.conf_int().loc[c, 0]):.2f} to {np.exp(po.conf_int().loc[c, 1]):.2f}",
                     "OR: at least pretty happy": np.exp(m1.params[c]), "OR: very happy": np.exp(m2.params[c]),
                     "Brant z": z[c]})
    T = pd.DataFrame(rows)
    R.table("ordinal", T, "Ordered logit and cutpoint-specific odds ratios for happiness",
            {"Ordered logit OR": "{:.2f}", "OR: at least pretty happy": "{:.2f}", "OR: very happy": "{:.2f}", "Brant z": "{:.1f}"},
            note="All models include survey-year indicators. Reference: income $25,000 or more, not asked the divorce item (never married, or currently divorced or separated). Previously divorced is relative to married or widowed respondents never divorced. Brant z: difference between cutpoint-specific log odds ratios divided by its bootstrap SE.")
    for c in O.COVARS:
        k = c.replace("_", "")
        R.estimate(f"po_{k}", {"estimate": np.exp(po.params[c]), "ci_low": np.exp(po.conf_int().loc[c, 0]), "ci_high": np.exp(po.conf_int().loc[c, 1])}, "{:.2f}")
        R.scalar(f"lo_{k}", np.exp(m1.params[c]), "{:.2f}")
        R.scalar(f"hi_{k}", np.exp(m2.params[c]), "{:.2f}")
        R.scalar(f"z_{k}", z[c], "{:.1f}")
    R.scalar("n_nonprop", int((np.abs(z[O.COVARS]) > 1.96).sum()), "{:d}")

    # average marginal effects on P(very happy) and P(not too happy)
    mrow = []
    for c in ["inc_lt10", "ever_married", "ever_divorced", "widowed", "unemployed_now", "attend_weekly", "female", "black"]:
        mrow.append({"Characteristic": LABELS[c], "Change in P(very happy), pp": 100 * O.ame_ordered(po, X, c, 2),
                     "Change in P(not too happy), pp": 100 * O.ame_ordered(po, X, c, 0)})
        R.scalar(f"ame_very_{c.replace('_', '')}", 100 * O.ame_ordered(po, X, c, 2), "{:.1f}")
        R.scalar(f"ame_not_{c.replace('_', '')}", 100 * O.ame_ordered(po, X, c, 0), "{:.1f}")
    R.table("ame", pd.DataFrame(mrow), "Average marginal effects from the ordered logit", {"Change in P(very happy), pp": "{:+.1f}", "Change in P(not too happy), pp": "{:+.1f}"})

    # ---- figure: cutpoint-specific ORs
    fig, ax = plots.figure(6.0, 4.0)
    yy = np.arange(len(O.COVARS))[::-1]
    ax.scatter(T["OR: at least pretty happy"], yy + 0.15, color=plots.SERIES[1], s=22, label="At least pretty happy vs not too happy")
    ax.scatter(T["OR: very happy"], yy - 0.15, color=plots.SERIES[0], s=22, marker="s", label="Very happy vs less")
    ax.scatter(T["Ordered logit OR"], yy, color=plots.INK, s=14, marker="|", label="Proportional odds")
    ax.axvline(1, color=plots.MUTED, linestyle=":")
    ax.set_xscale("log")
    plots.log_axis(ax, "x")
    ax.set_yticks(yy, [LABELS[c] for c in O.COVARS], fontsize=7)
    ax.set_xlabel("Odds ratio")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    R.figure("cutpoints", plots.save(fig, root / "reports/figures/cutpoints"))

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
