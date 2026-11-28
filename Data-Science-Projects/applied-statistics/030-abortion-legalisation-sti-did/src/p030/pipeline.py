"""Early abortion repeal and gonorrhoea among Black teenage women: event-study DiD, DDD and few-cluster inference.

    python -m p030.pipeline --config config.yaml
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
from . import panel as Pn


def event_design(s, years, base, with_younger=False):
    X = pd.DataFrame(index=s.index)
    for y in years:
        if y == base:
            continue
        z = (s.repeal == 1) & (s.year == y)
        if with_younger:
            z = z & (s.younger == 1)
        X[f"e{y}"] = z.astype(float)
    return X


def window_design(s, win, with_younger=False):
    z = (s.repeal == 1) & s.year.between(*win)
    if with_younger:
        z = z & (s.younger == 1)
    return pd.DataFrame({"treat": z.astype(float)}, index=s.index)


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    ctrl = a["controls"]

    d = read_rd(cfg["data"]["source"], root / "data")
    d = d.dropna(subset=["lnr"])
    d = d[d.totpop > 0].reset_index(drop=True)
    years = sorted(d.year.unique())
    R.scalar("n_states", d.fip.nunique(), "{:d}")
    R.scalar("n_repeal", d[d.repeal == 1].fip.nunique(), "{:d}")
    R.scalar("year_min", years[0], "{:d}")
    R.scalar("year_max", years[-1], "{:d}")

    # ---- DiD: Black women aged 15-19
    s = d[(d.race == 2) & (d.sex == 2) & (d.age == 15)].reset_index(drop=True)
    R.scalar("n_did", len(s), "{:,}")
    E = event_design(s, years, a["base_year"])
    cols = list(E.columns)
    S = pd.concat([s, E], axis=1)
    D = Pn.demean(S, ["lnr"] + cols + ctrl, ["fip", "year"], weights=s.totpop)
    b, se, _ = Pn.wls_cluster(D.lnr, D[cols + ctrl], s.totpop, s.fip, s.fip.nunique() + len(years) - 1)
    ev = pd.DataFrame({"year": [int(c[1:]) for c in cols], "b": b[: len(cols)], "se": se[: len(cols)]})
    W = window_design(s, a["window"])
    Sw = pd.concat([s, W], axis=1)
    Dw = Pn.demean(Sw, ["lnr", "treat"] + ctrl, ["fip", "year"], weights=s.totpop)
    bw, sew, _ = Pn.wls_cluster(Dw.lnr, Dw[["treat"] + ctrl], s.totpop, s.fip, s.fip.nunique() + len(years) - 1)
    R.estimate("did", {"estimate": bw[0], "ci_low": bw[0] - 1.96 * sew[0], "ci_high": bw[0] + 1.96 * sew[0]}, "{:.3f}")
    R.scalar("did_pct", 100 * (np.exp(bw[0]) - 1), "{:.0f}")
    sw = np.sqrt(s.totpop.to_numpy())
    with env.timer(timing, "wild_seconds"):
        p_w, t_w = Pn.wild_cluster_p(Dw.lnr.to_numpy() * sw, Dw[["treat"] + ctrl].to_numpy() * sw[:, None], s.fip.to_numpy(), 0, a["n_wild"], seed)
    R.scalar("did_t", t_w, "{:.2f}")
    R.scalar("did_p_wild", p_w, "{:.3f}")

    # randomisation inference: reassign repeal status to 5 random states
    states = s.fip.unique()
    n_rep = s[s.repeal == 1].fip.nunique()
    perm = []
    with env.timer(timing, "perm_seconds"):
        for _ in range(a["n_perm"]):
            fake = set(rng.choice(states, n_rep, replace=False))
            z = (s.fip.isin(fake) & s.year.between(*a["window"])).astype(float)
            Sp = s.assign(treat=z)
            Dp = Pn.demean(Sp, ["treat"], ["fip", "year"], weights=s.totpop)
            Xp = np.column_stack([Dp.treat.to_numpy(), Dw[ctrl].to_numpy()]) * sw[:, None]
            bp = np.linalg.lstsq(Xp, Dw.lnr.to_numpy() * sw, rcond=None)[0][0]
            perm.append(bp)
    perm = np.array(perm)
    R.scalar("did_p_ri", float(np.mean(np.abs(perm) >= abs(bw[0]))), "{:.3f}")
    R.scalar("n_perm", a["n_perm"], "{:,}")

    # pre-trends: none before 1986 available (base year only) -> report post-window convergence instead
    late = ev[ev.year > a["window"][1]]
    R.scalar("late_mean", late.b.mean(), "{:.3f}")
    early = ev[ev.year.between(*a["window"])]
    R.scalar("n_window_neg", int((early.b < 0).sum()), "{:d}")
    R.scalar("n_window", len(early), "{:d}")
    R.scalar("n_window_sig", int(((early.b + 1.96 * early.se) < 0).sum()), "{:d}")

    # ---- DDD: Black women 15-19 vs 25-29
    t = d[(d.race == 2) & (d.sex == 2) & (d.age.isin([15, 25]))].reset_index(drop=True)
    t["younger"] = (t.age == 15).astype(int)
    t["st"] = t.fip * 10000 + t.year
    t["sa"] = t.fip * 100 + t.age
    t["ta"] = t.year * 100 + t.age
    R.scalar("n_ddd", len(t), "{:,}")
    Et = event_design(t, years, a["base_year"], with_younger=True)
    colt = list(Et.columns)
    T = pd.concat([t, Et], axis=1)
    DT = Pn.demean(T, ["lnr"] + colt, ["st", "sa", "ta"], weights=t.totpop)
    bt, set_, _ = Pn.wls_cluster(DT.lnr, DT[colt], t.totpop, t.fip, 0)
    ev3 = pd.DataFrame({"year": [int(c[1:]) for c in colt], "b": bt, "se": set_})
    Wt = window_design(t, a["window"], with_younger=True)
    DTw = Pn.demean(pd.concat([t, Wt], axis=1), ["lnr", "treat"], ["st", "sa", "ta"], weights=t.totpop)
    b3, se3, _ = Pn.wls_cluster(DTw.lnr, DTw[["treat"]], t.totpop, t.fip, 0)
    R.estimate("ddd", {"estimate": b3[0], "ci_low": b3[0] - 1.96 * se3[0], "ci_high": b3[0] + 1.96 * se3[0]}, "{:.3f}")
    R.scalar("ddd_pct", 100 * (np.exp(b3[0]) - 1), "{:.0f}")
    swt = np.sqrt(t.totpop.to_numpy())
    p3, t3 = Pn.wild_cluster_p(DTw.lnr.to_numpy() * swt, DTw[["treat"]].to_numpy() * swt[:, None], t.fip.to_numpy(), 0, a["n_wild"], seed + 1)
    R.scalar("ddd_p_wild", p3, "{:.3f}")

    tab = pd.concat([ev.assign(Design="DiD"), ev3.assign(Design="DDD")])
    tab["Lower 95%"], tab["Upper 95%"] = tab.b - 1.96 * tab.se, tab.b + 1.96 * tab.se
    wide = tab.pivot(index="year", columns="Design", values=["b", "Lower 95%", "Upper 95%"])
    out = pd.DataFrame({"Year": wide.index, "DiD": wide[("b", "DiD")].values,
                        "DiD 95% CI": [f"{l:.2f} to {h:.2f}" for l, h in zip(wide[("Lower 95%", "DiD")], wide[("Upper 95%", "DiD")])],
                        "DDD": wide[("b", "DDD")].values,
                        "DDD 95% CI": [f"{l:.2f} to {h:.2f}" for l, h in zip(wide[("Lower 95%", "DDD")], wide[("Upper 95%", "DDD")])]})
    R.table("event", out, "Event-study coefficients: log gonorrhoea rate, repeal states relative to 1985",
            {"Year": "{:d}", "DiD": "{:.3f}", "DDD": "{:.3f}"},
            note="DiD: Black women aged 15-19, state and year fixed effects and controls. DDD: relative to Black women aged 25-29, with state-year, state-age and year-age fixed effects. Population-weighted; state-clustered CIs.")

    # ---- figure
    fig, ax = plots.figure(6.2, 3.0)
    for j, (e_, lab) in enumerate([(ev, "DiD (15-19)"), (ev3, "DDD (15-19 vs 25-29)")]):
        off = -0.15 if j == 0 else 0.15
        ax.errorbar(e_.year + off, e_.b, yerr=1.96 * e_.se, fmt="o", color=plots.SERIES[j], markersize=3.5, capsize=2, linewidth=1, label=lab)
    ax.axhline(0, color=plots.MUTED, linewidth=0.8)
    ax.axvspan(a["window"][0] - 0.5, a["window"][1] + 0.5, color=plots.SEQ[0], alpha=0.4, linewidth=0, zorder=0)
    ax.set_xlabel("Year (shaded: years in which exposed cohorts were aged 15-19)")
    ax.set_ylabel("Effect on log gonorrhoea rate")
    ax.legend(fontsize=7, frameon=False)
    R.figure("event", plots.save(fig, root / "reports/figures/event"))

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
