"""Students, lecturers and noise in 73,421 ETH Zurich lecture evaluations.

    python -m p063.pipeline --config config.yaml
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
from . import crossed as C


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
    y = d.y.to_numpy(float)
    R.scalar("n", len(d), "{:,d}")
    R.scalar("n_students", d.s.nunique(), "{:,d}")
    R.scalar("n_lecturers", d.d.nunique(), "{:,d}")
    R.scalar("n_depts", d.dept.nunique(), "{:d}")
    R.scalar("mean_y", y.mean(), "{:.2f}")
    R.scalar("med_per_lect", float(d.groupby("d").size().median()), "{:.0f}")
    R.scalar("med_per_stud", float(d.groupby("s").size().median()), "{:.0f}")
    for k in range(1, 6):
        R.scalar(f"pct_y{k}", 100 * (y == k).mean(), "{:.0f}")

    m = C.moments(y, d.s.to_numpy(), d.d.to_numpy())
    tot = m["sa2"] + m["sb2"] + m["se2"]
    comp = pd.DataFrame([{"Component": "Student (rater)", "Variance": m["sa2"], "Share (%)": 100 * m["sa2"] / tot},
                         {"Component": "Lecturer (ratee)", "Variance": m["sb2"], "Share (%)": 100 * m["sb2"] / tot},
                         {"Component": "Residual (student x lecturer, noise)", "Variance": m["se2"], "Share (%)": 100 * m["se2"] / tot}])
    # bootstrap over lecturers (whole lecturers resampled)
    lects = d.d.unique()
    gi = d.groupby("d").indices
    bs = []
    with env.timer(timing, "boot_seconds"):
        for _ in range(a["n_boot"]):
            pick = rng.choice(lects, len(lects))
            idx = np.concatenate([gi[l] for l in pick])
            lab = np.concatenate([np.full(len(gi[l]), i) for i, l in enumerate(pick)])
            mb = C.moments(y[idx], d.s.to_numpy()[idx], lab)
            t = mb["sa2"] + mb["sb2"] + mb["se2"]
            bs.append([100 * mb["sa2"] / t, 100 * mb["sb2"] / t])
    bs = np.array(bs)
    # resampling lecturers duplicates students' ratings across copies, so only the lecturer share gets an interval
    comp["95% CI (share)"] = ["", f"{np.percentile(bs[:, 1], 2.5):.1f}-{np.percentile(bs[:, 1], 97.5):.1f}", ""]
    R.table("components", comp, "Variance components of a 1-5 lecture rating (crossed students x lecturers)",
            {"Variance": "{:.3f}", "Share (%)": "{:.1f}"}, note="Unbiased moment (U-statistic) estimators for crossed random effects; interval for the lecturer share from 200 bootstrap resamples of lecturers.")
    R.scalar("share_student", 100 * m["sa2"] / tot, "{:.1f}")
    R.scalar("share_lect", 100 * m["sb2"] / tot, "{:.1f}")
    R.scalar("share_resid", 100 * m["se2"] / tot, "{:.1f}")
    R.estimate("share_lect_b", {"estimate": 100 * m["sb2"] / tot, "ci_low": np.percentile(bs[:, 1], 2.5), "ci_high": np.percentile(bs[:, 1], 97.5)}, "{:.1f}")

    # reliability of a lecturer's mean rating from n different students
    rel = lambda n: m["sb2"] / (m["sb2"] + (m["sa2"] + m["se2"]) / n)
    for n_ in [10, 25, 50]:
        R.scalar(f"rel_{n_}", rel(n_), "{:.2f}")
    n80 = 0.8 / 0.2 * (m["sa2"] + m["se2"]) / m["sb2"]
    R.scalar("n_for_eighty", n80, "{:.0f}")
    R.scalar("pct_lect_ge_n80", 100 * (d.groupby("d").size() >= n80).mean(), "{:.0f}")

    # covariates: service course, lecture age, student semester, department
    X = pd.get_dummies(d[["service"]].astype(str).assign(lectage=d.lectage.astype(str), studage=d.studage.astype(str), dept=d.dept.astype(str)),
                       drop_first=True, dtype=float)
    mu, ua, ub, beta = C.backfit(y, d.s.to_numpy(), d.d.to_numpy(), m["sa2"], m["sb2"], m["se2"], X.to_numpy(), a["backfit_iter"])
    coef = pd.Series(beta, index=X.columns)
    R.scalar("beta_service", coef["service_1"], "{:+.2f}")
    R.scalar("raw_service", float(d[d.service == 1].y.mean() - d[d.service == 0].y.mean()), "{:+.2f}")
    la = coef[[c for c in coef.index if c.startswith("lectage")]]
    R.scalar("lectage_range", float(max(la.max(), 0) - min(la.min(), 0)), "{:.2f}")
    sa = coef[[c for c in coef.index if c.startswith("studage")]]
    R.scalar("studage_range", float(max(sa.max(), 0) - min(sa.min(), 0)), "{:.2f}")

    # lecturer ranking uncertainty
    big = ub[ub.n >= 50]
    R.scalar("n_big", len(big), "{:d}")
    R.scalar("pct_big_sig", 100 * (np.abs(big.u) > 1.96 * big.sd).mean(), "{:.0f}")
    sims = rng.normal(big.u.to_numpy()[None, :], big.sd.to_numpy()[None, :], size=(1000, len(big)))
    ranks = sims.argsort(axis=1).argsort(axis=1) + 1
    lo, hi = np.percentile(ranks, 2.5, axis=0), np.percentile(ranks, 97.5, axis=0)
    R.scalar("rank_width", 100 * np.median((hi - lo) / len(big)), "{:.0f}")
    raw_mean = d.groupby("d").y.mean().reindex(big.index)
    R.scalar("rho_raw_blup", stats.spearmanr(raw_mean, big.u)[0], "{:.2f}")
    # rater leniency: how much does controlling for students change lecturer rankings?
    naive = d.groupby("d").y.mean()
    R.scalar("rho_raw_all", stats.spearmanr(naive.reindex(ub.index), ub.u)[0], "{:.2f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    ns = np.arange(1, 151)
    axs[0].plot(ns, [rel(n_) for n_ in ns], color=plots.SERIES[0])
    axs[0].axhline(0.8, color=plots.MUTED, linewidth=0.8, linestyle="--")
    axs[0].set_xlabel("Ratings per lecturer (different students)")
    axs[0].set_ylabel("Reliability of mean rating")
    o = np.argsort(big.u.to_numpy())
    xs = np.arange(len(big))
    axs[1].errorbar(xs, big.u.to_numpy()[o], yerr=1.96 * big.sd.to_numpy()[o], fmt="none", ecolor=plots.MUTED, elinewidth=0.4)
    axs[1].scatter(xs, big.u.to_numpy()[o], s=2, color=plots.SERIES[1])
    axs[1].axhline(0, color="black", linewidth=0.6)
    axs[1].set_xlabel("Lecturers with 50+ ratings, ranked")
    axs[1].set_ylabel("Lecturer effect (95% interval)")
    fig.tight_layout()
    R.figure("rel_rank", plots.save(fig, root / "reports/figures/rel_rank"))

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
