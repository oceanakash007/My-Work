"""School value-added in A-level chemistry (England, 1997).

    python -m p062.pipeline --config config.yaml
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
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import va as V


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["female"] = (d.gender == "F").astype(int)
    R.scalar("n", len(d), "{:,d}")
    R.scalar("n_schools", d.school.nunique(), "{:,d}")
    R.scalar("n_lea", d.lea.nunique(), "{:d}")
    sz = d.groupby("school").size()
    R.scalar("median_size", float(sz.median()), "{:.0f}")
    R.scalar("pct_small", 100 * (sz < 10).mean(), "{:.0f}")
    R.scalar("mean_score", d.score.mean(), "{:.2f}")
    R.scalar("corr_gcse", np.corrcoef(d.score, d.gcsescore)[0, 1], "{:.2f}")

    rows, effs = [], {}
    for nm, f in [("Raw (no adjustment)", "score ~ 1"), ("Value-added (prior GCSE)", "score ~ gcsecnt + I(gcsecnt**2) + female + age"),
                  ("Contextual (prior GCSE + school mean GCSE)", "score ~ gcsecnt + I(gcsecnt**2) + female + age + school_gcse")]:
        if "school_gcse" in f:
            d["school_gcse"] = d.groupby("school").gcsecnt.transform("mean")
        fit, eff, tau2, s2 = V.school_effects(d, f)
        effs[nm] = eff
        sig = (np.abs(eff.u) > 1.96 * eff.sd).mean()
        rows.append({"Model": nm, "School variance": tau2, "Pupil variance": s2, "ICC (%)": 100 * tau2 / (tau2 + s2),
                     "Schools distinguishable from average (%)": 100 * sig})
    T = pd.DataFrame(rows)
    R.table("models", T, f"School random-intercept models of A-level chemistry score (0-10; {len(d):,} pupils, {d.school.nunique():,} schools)",
            {"School variance": "{:.2f}", "Pupil variance": "{:.2f}", "ICC (%)": "{:.1f}", "Schools distinguishable from average (%)": "{:.0f}"},
            note="REML random-intercept models. Distinguishable: posterior school effect more than 1.96 posterior SDs from zero.")
    for i, k in enumerate(["raw", "va", "ctx"]):
        R.scalar(f"icc_{k}", T.iloc[i]["ICC (%)"], "{:.1f}")
        R.scalar(f"sig_{k}", T.iloc[i]["Schools distinguishable from average (%)"], "{:.0f}")
    raw, va = effs["Raw (no adjustment)"], effs["Value-added (prior GCSE)"]
    j = raw.join(va, lsuffix="_raw", rsuffix="_va")
    R.scalar("rho_raw_va", stats.spearmanr(j.u_raw, j.u_va)[0], "{:.2f}")
    R.scalar("rho_va_ctx", stats.spearmanr(va.u, effs["Contextual (prior GCSE + school mean GCSE)"].u.reindex(va.index))[0], "{:.2f}")
    q = a["top_share"]
    top_raw = set(j.index[j.u_raw.rank(ascending=False) <= q * len(j)])
    top_va = set(j.index[j.u_va.rank(ascending=False) <= q * len(j)])
    R.scalar("pct_top_overlap", 100 * len(top_raw & top_va) / len(top_raw), "{:.0f}")
    # rank uncertainty: width of 95% interval of rank among large schools via simulation
    big = va[va.n >= 20]
    rng = np.random.default_rng(seed)
    sims = rng.normal(big.u.to_numpy()[None, :], big.sd.to_numpy()[None, :], size=(1000, len(big)))
    ranks = sims.argsort(axis=1).argsort(axis=1) + 1
    lo, hi = np.percentile(ranks, 2.5, axis=0), np.percentile(ranks, 97.5, axis=0)
    R.scalar("n_big", len(big), "{:d}")
    R.scalar("median_rank_width_pct", 100 * np.median((hi - lo) / len(big)), "{:.0f}")
    R.scalar("pct_big_sig", 100 * (np.abs(big.u) > 1.96 * big.sd).mean(), "{:.0f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].scatter(j.u_raw, j.u_va, s=3, alpha=0.3, color=plots.SERIES[0])
    axs[0].set_xlabel("Raw school effect (score points)")
    axs[0].set_ylabel("Value-added effect (score points)")
    o = np.argsort(big.u.to_numpy())
    xs = np.arange(len(big))
    axs[1].errorbar(xs, big.u.to_numpy()[o], yerr=1.96 * big.sd.to_numpy()[o], fmt="none", ecolor=plots.MUTED, elinewidth=0.4)
    axs[1].scatter(xs, big.u.to_numpy()[o], s=2, color=plots.SERIES[1])
    axs[1].axhline(0, color="black", linewidth=0.6)
    axs[1].set_xlabel("Schools with 20+ pupils, ranked")
    axs[1].set_ylabel("Value-added (95% interval)")
    fig.tight_layout()
    R.figure("va", plots.save(fig, root / "reports/figures/va"))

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
