"""Aging curves for MLB hitters (OPS), 1980 onwards: cross-section, delta method, within-player, survivor bias.

    python -m p067.pipeline --config config.yaml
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
from . import aging as A


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    bat = read_rd(cfg["data"]["batting"], root / "data")
    ppl = read_rd(cfg["data"]["people"], root / "data")
    s = A.seasons(bat[bat.yearID >= a["first_year"]], ppl)
    a0, a1 = a["ages"]
    q = s[(s.PA >= a["min_pa"]) & s.age.between(a0, a1)].copy()
    R.scalar("n_seasons", len(q), "{:,d}")
    R.scalar("n_players", q.playerID.nunique(), "{:,d}")
    R.scalar("year_max", int(s.yearID.max()), "{:d}")
    R.scalar("mean_ops", np.average(q.OPS, weights=q.PA), "{:.3f}")

    # 1) cross-section
    cs = q.groupby("age").apply(lambda g: np.average(g.OPS, weights=g.PA))
    cs = cs - cs.loc[a0]
    # 2) delta method
    dc = A.delta_curve(s, (a0, a1), a["min_pa"])
    # 3) within-player (player fixed effects, PA-weighted)
    w = s[(s.PA >= 100) & s.age.between(a0, a1)].copy()
    D = pd.get_dummies(w.age, prefix="a", dtype=float).drop(columns=f"a_{a0}")
    Z = pd.concat([w[["playerID", "OPS", "PA"]], D], axis=1)
    def demean(col):
        m = (Z[col] * Z.PA).groupby(Z.playerID).transform("sum") / Z.PA.groupby(Z.playerID).transform("sum")
        return Z[col] - m
    y = demean("OPS").to_numpy()
    X = np.column_stack([demean(c).to_numpy() for c in D.columns])
    sw = np.sqrt(Z.PA.to_numpy())
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    fe = pd.Series(np.r_[0.0, beta], index=[a0] + [int(c[2:]) for c in D.columns]).sort_index()
    R.scalar("n_fe", len(w), "{:,d}")

    curves = pd.DataFrame({"Cross-section": cs, "Delta method": dc, "Within-player (fixed effects)": fe})
    for nm, k in [("Cross-section", "cs"), ("Delta method", "delta"), ("Within-player (fixed effects)", "fe")]:
        c = curves[nm]
        R.scalar(f"peak_{k}", int(c.idxmax()), "{:d}")
        R.scalar(f"drop_{k}", float(c.loc[35] - c.max()), "{:+.3f}")
        R.scalar(f"gain_{k}", float(c.max() - c.loc[a0]), "{:+.3f}")
    tab = pd.DataFrame({"Method": curves.columns, "Peak age": [int(curves[c].idxmax()) for c in curves.columns],
                        "Gain from 21 to peak": [curves[c].max() - curves[c].loc[a0] for c in curves.columns],
                        "Change peak to 35": [curves[c].loc[35] - curves[c].max() for c in curves.columns],
                        "Change peak to 38": [curves[c].loc[a1] - curves[c].max() for c in curves.columns]})
    R.table("curves", tab, f"Aging curves for OPS among MLB hitters, {a['first_year']}-{int(s.yearID.max())}",
            {"Peak age": "{:d}", "Gain from 21 to peak": "{:+.3f}", "Change peak to 35": "{:+.3f}", "Change peak to 38": "{:+.3f}"},
            note=f"Cross-section and delta method use seasons with at least {a['min_pa']} plate appearances; within-player uses seasons with at least 100, weighted by plate appearances.")

    # survivor bias: who has a qualifying next season?
    qq = s[s.PA >= a["min_pa"]].sort_values(["playerID", "yearID"]).copy()
    nxt = s.set_index(["playerID", "yearID"])
    key = list(zip(qq.playerID, qq.yearID + 1))
    nxt_pa = nxt.PA.reindex(key).to_numpy()
    qq["cont"] = (np.nan_to_num(nxt_pa) >= a["min_pa"]).astype(int)
    prev = s.set_index(["playerID", "yearID"]).OPS.reindex(list(zip(qq.playerID, qq.yearID - 1))).to_numpy()
    qq["dlast"] = qq.OPS.to_numpy() - prev
    qq = qq[qq.yearID < s.yearID.max()]
    m = qq.dropna(subset=["dlast"])
    m = m[m.age.between(a0, a1)]
    fit = smf.logit("cont ~ dlast + OPS + age + I(age**2)", m.assign(dlast=m.dlast * 10, OPS=m.OPS * 10)).fit(disp=0)
    R.scalar("or_dlast", np.exp(fit.params["dlast"]), "{:.2f}")
    R.scalar("or_ops", np.exp(fit.params["OPS"]), "{:.2f}")
    R.scalar("pct_cont_30", 100 * m[m.age == 30].cont.mean(), "{:.0f}")
    R.scalar("pct_cont_35", 100 * m[m.age == 35].cont.mean(), "{:.0f}")

    fig, ax = plots.figure(5.2, 3.2)
    for nm, c, mk in [("Cross-section", plots.NEUTRAL, "s"), ("Delta method", plots.SERIES[1], "D"), ("Within-player (fixed effects)", plots.SERIES[0], "o")]:
        ax.plot(curves.index, curves[nm], marker=mk, markersize=3, color=c, label=nm)
    ax.axhline(0, color=plots.MUTED, linewidth=0.8)
    ax.set_xlabel("Age")
    ax.set_ylabel("OPS relative to age 21")
    ax.legend(fontsize=7, frameon=False)
    R.figure("curves", plots.save(fig, root / "reports/figures/curves"))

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
