"""Do voters affect or elect policies? Close US House elections 1948-1990 (Lee, Moretti and Butler 2004 data).

    python -m p022.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import decompose as D, rdd


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h = a["bandwidth"]

    d = read_rd(cfg["data"]["source"], root / "data")
    d = d.dropna(subset=["demvoteshare", "lagdemvoteshare"]).reset_index(drop=True)
    d["cluster"] = d.state.astype(str) + "-" + d.district.astype(str)
    x1, x0 = (d.demvoteshare - 0.5).to_numpy(), (d.lagdemvoteshare - 0.5).to_numpy()
    cl = d.cluster.to_numpy()
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_districts", d.cluster.nunique(), "{:,}")
    R.scalar("year_min", d.year.min(), "{:d}")
    R.scalar("year_max", d.year.max(), "{:d}")
    R.scalar("n_close", int((np.abs(x1) < h).sum()), "{:,}")
    R.scalar("pct_dem", 100 * d.democrat.mean(), "{:.0f}")

    # ---- main LMB decomposition
    r = D.lmb(d, h)
    with env.timer(timing, "boot_seconds"):
        B = D.cluster_bootstrap(d, h, a["n_boot"], seed)
    ci = lambda v, col: {"estimate": v, "ci_low": np.percentile(B[col], 2.5), "ci_high": np.percentile(B[col], 97.5)}
    R.estimate("gamma", ci(r["gamma"]["estimate"], "gamma"), "{:.1f}")
    R.estimate("pi", {k: 100 * v for k, v in ci(r["pi1"]["estimate"], "pi1").items()}, "{:.1f}")
    R.estimate("total", ci(r["total"]["estimate"], "total"), "{:.1f}")
    R.estimate("elect", ci(r["elect"], "elect"), "{:.1f}")
    R.estimate("affect", ci(r["affect"], "affect"), "{:.1f}")
    R.scalar("elect_share", 100 * r["elect"] / r["total"]["estimate"], "{:.0f}")

    # incumbency advantage in vote share and in winning
    vs = rdd.sharp(d.demvoteshare.to_numpy(), x0, h, cluster=cl)
    R.estimate("inc_vs", {"estimate": 100 * vs["estimate"], "ci_low": 100 * (vs["estimate"] - 1.96 * vs["se"]),
                          "ci_high": 100 * (vs["estimate"] + 1.96 * vs["se"])}, "{:.1f}")

    # ---- validity: density and placebo outcome
    dj = D.density_jump(x1, a["density_bin"], 0.2)
    R.estimate("dens", {"estimate": dj["estimate"], "ci_low": dj["estimate"] - 1.96 * dj["se"], "ci_high": dj["estimate"] + 1.96 * dj["se"]}, "{:.2f}")
    pl = rdd.sharp(d.lagdemvoteshare.to_numpy(), x1, h, cluster=cl)
    R.estimate("placebo_lagvs", {"estimate": 100 * pl["estimate"], "ci_low": 100 * (pl["estimate"] - 1.96 * pl["se"]),
                                 "ci_high": 100 * (pl["estimate"] + 1.96 * pl["se"])}, "{:.1f}")
    pl2 = rdd.sharp(d.lagdemocrat.to_numpy(float), x1, h, cluster=cl)
    R.estimate("placebo_lagwin", {"estimate": 100 * pl2["estimate"], "ci_low": 100 * (pl2["estimate"] - 1.96 * pl2["se"]),
                                  "ci_high": 100 * (pl2["estimate"] + 1.96 * pl2["se"])}, "{:.1f}")

    # ---- sensitivity
    rows = []
    for b in a["bandwidths"]:
        rr = D.lmb(d, b)
        rows.append({"Bandwidth": b, "Elections in window": int((np.abs(x1) < b).sum()), "gamma (ADA points)": rr["gamma"]["estimate"],
                     "pi1 (pp)": 100 * rr["pi1"]["estimate"], "Total": rr["total"]["estimate"], "Elect": rr["elect"], "Affect": rr["affect"]})
    rq = D.lmb(d, 0.25, order=2)
    rows.append({"Bandwidth": "0.25, quadratic", "Elections in window": int((np.abs(x1) < 0.25).sum()), "gamma (ADA points)": rq["gamma"]["estimate"],
                 "pi1 (pp)": 100 * rq["pi1"]["estimate"], "Total": rq["total"]["estimate"], "Elect": rq["elect"], "Affect": rq["affect"]})
    S = pd.DataFrame(rows)
    R.table("sensitivity", S, "Local linear estimates by bandwidth (vote-share margin)",
            {"Bandwidth": lambda v: v if isinstance(v, str) else f"{v:.3f}", "Elections in window": "{:,}", "gamma (ADA points)": "{:.1f}",
             "pi1 (pp)": "{:.1f}", "Total": "{:.1f}", "Elect": "{:.1f}", "Affect": "{:.1f}"})
    R.scalar("affect_min", S.Affect.min(), "{:.1f}")
    R.scalar("affect_max", S.Affect.max(), "{:.1f}")
    R.scalar("gamma_min", S["gamma (ADA points)"].min(), "{:.1f}")
    R.scalar("gamma_max", S["gamma (ADA points)"].max(), "{:.1f}")

    # ---- by era
    erow = []
    for lab, (y0, y1) in [("1948-1968", (1948, 1968)), ("1970-1990", (1970, 1990))]:
        s = d[d.year.between(y0, y1)].reset_index(drop=True)
        rr = D.lmb(s, h)
        Bs = D.cluster_bootstrap(s, h, a["n_boot"] // 2, seed + 1)
        erow.append({"Era": lab, "n": len(s), "gamma": rr["gamma"]["estimate"], "gamma CI": f"{np.percentile(Bs.gamma, 2.5):.1f} to {np.percentile(Bs.gamma, 97.5):.1f}",
                     "pi1 (pp)": 100 * rr["pi1"]["estimate"], "Affect": rr["affect"], "Affect CI": f"{np.percentile(Bs.affect, 2.5):.1f} to {np.percentile(Bs.affect, 97.5):.1f}"})
        R.scalar(f"gamma_{'early' if y0 == 1948 else 'late'}", rr["gamma"]["estimate"], "{:.1f}")
    E = pd.DataFrame(erow)
    R.table("eras", E, "Estimates by era (bandwidth 0.10)", {"n": "{:,}", "gamma": "{:.1f}", "pi1 (pp)": "{:.1f}", "Affect": "{:.1f}"})

    # ---- figures
    def binned(x, y, w=0.02, lim=0.5):
        edges = np.arange(-lim, lim + w / 2, w)
        idx = np.digitize(x, edges) - 1
        df = pd.DataFrame({"b": idx, "y": y})[(idx >= 0) & (idx < len(edges) - 1)]
        g = df.groupby("b").y.mean()
        return (edges[g.index] + w / 2), g.to_numpy()

    fig, axes = plots.figure(6.8, 2.6, ncols=3)
    for ax, (x, y, lab) in zip(axes, [(x1, d.score.to_numpy(), "ADA score, current term"),
                                      (x0, d.democrat.to_numpy(float) * 100, "Democrat wins next election (%)"),
                                      (x0, d.score.to_numpy(), "ADA score, next term")]):
        bx, by = binned(x, y)
        ax.scatter(bx, by, s=7, color=plots.NEUTRAL, zorder=2)
        fit = rdd.sharp(y, x, h)["fit"]
        for side in (-1, 1):
            xs = np.linspace(0, h, 30) if side > 0 else np.linspace(-h, -1e-4, 30)
            ab = (xs >= 0).astype(float)
            ax.plot(xs, fit.predict(pd.DataFrame({"const": 1.0, "above": ab, "x1": xs, "x1_above": ab * xs})), color=plots.SERIES[0], linewidth=2)
        ax.axvline(0, color=plots.MUTED, linestyle="--", linewidth=0.8)
        ax.set_title(lab, loc="left", fontsize=8)
        ax.set_xlabel("Democratic margin", fontsize=8)
    R.figure("rd", plots.save(fig, root / "reports/figures/rd"))

    fig, ax = plots.figure(5.4, 2.8)
    Sn = S[S.Bandwidth.apply(lambda v: not isinstance(v, str))]
    ax.plot(Sn.Bandwidth.astype(float), Sn.Total, marker="o", color=plots.NEUTRAL, label="Total", markersize=4)
    ax.plot(Sn.Bandwidth.astype(float), Sn.Elect, marker="s", color=plots.SERIES[0], label="Elect", markersize=4)
    ax.plot(Sn.Bandwidth.astype(float), Sn.Affect, marker="^", color=plots.SERIES[1], label="Affect", markersize=4)
    ax.axhline(0, color=plots.MUTED, linewidth=0.8)
    ax.set_xscale("log")
    plots.log_axis(ax, "x")
    ax.set_xlabel("Bandwidth (vote-share margin)")
    ax.set_ylabel("ADA points")
    ax.legend(fontsize=7, frameon=False)
    R.figure("bandwidth", plots.save(fig, root / "reports/figures/bandwidth"))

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
