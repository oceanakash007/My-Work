"""Bundesliga 2000-2008: base rates vs Elo vs Poisson vs Dixon-Coles, evaluated by RPS.

    python -m p069.pipeline --config config.yaml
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
from scipy import optimize
from statsmodels.miscmodels.ordinal_model import OrderedModel

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import football as F


def fit_poisson(tr, ref_date, xi):
    teams = sorted(set(tr.HomeTeam) | set(tr.AwayTeam))
    w = np.exp(-xi * (ref_date - tr.Date).dt.days.to_numpy())
    rows = pd.concat([pd.DataFrame({"g": tr.HomeGoals, "att": tr.HomeTeam, "def": tr.AwayTeam, "home": 1, "w": w}),
                      pd.DataFrame({"g": tr.AwayGoals, "att": tr.AwayTeam, "def": tr.HomeTeam, "home": 0, "w": w})])
    X = pd.concat([pd.get_dummies(rows.att, prefix="a", dtype=float), pd.get_dummies(rows["def"], prefix="d", dtype=float)], axis=1)
    X = X.drop(columns=[f"a_{teams[0]}", f"d_{teams[0]}"])
    X.insert(0, "home", rows.home.to_numpy(dtype=float))
    X.insert(0, "const", 1.0)
    fit = sm.GLM(rows.g.to_numpy(), X, family=sm.families.Poisson(), freq_weights=rows.w.to_numpy()).fit()
    p = fit.params
    att = {t: p.get(f"a_{t}", 0.0) for t in teams}
    dfn = {t: p.get(f"d_{t}", 0.0) for t in teams}
    return p["const"], p["home"], att, dfn


def dc_rho(tr, mu_h, mu_a, w):
    hg, ag = tr.HomeGoals.to_numpy(), tr.AwayGoals.to_numpy()

    def nll(rho):
        tau = np.ones(len(hg))
        tau[(hg == 0) & (ag == 0)] = 1 - mu_h[(hg == 0) & (ag == 0)] * mu_a[(hg == 0) & (ag == 0)] * rho
        tau[(hg == 0) & (ag == 1)] = 1 + mu_h[(hg == 0) & (ag == 1)] * rho
        tau[(hg == 1) & (ag == 0)] = 1 + mu_a[(hg == 1) & (ag == 0)] * rho
        tau[(hg == 1) & (ag == 1)] = 1 - rho
        return -np.sum(w * np.log(np.clip(tau, 1e-9, None)))
    return optimize.minimize_scalar(nll, bounds=(-0.25, 0.25), method="bounded").x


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
    d["Date"] = pd.to_datetime(d.Date).dt.tz_localize(None) if pd.to_datetime(d.Date).dt.tz is None else pd.to_datetime(d.Date).dt.tz_convert(None)
    d = d.sort_values("Date", kind="mergesort").reset_index(drop=True)
    d["res"] = np.select([d.HomeGoals > d.AwayGoals, d.HomeGoals == d.AwayGoals], [0, 1], 2)
    R.scalar("n_matches", len(d), "{:,d}")
    R.scalar("first_year", int(d.Year.min()), "{:d}")
    R.scalar("last_year", int(d.Year.max()), "{:d}")

    # Elo through history
    elo, pre = {}, []
    for r in d.itertuples():
        rh, ra = elo.get(r.HomeTeam, 1500.0), elo.get(r.AwayTeam, 1500.0)
        pre.append(rh + a["elo_home"] - ra)
        e = F.elo_expect(rh, ra, a["elo_home"])
        s = 1.0 if r.res == 0 else 0.5 if r.res == 1 else 0.0
        gd = abs(r.HomeGoals - r.AwayGoals)
        k = a["elo_k"] * (1 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8)
        elo[r.HomeTeam], elo[r.AwayTeam] = rh + k * (s - e), ra - k * (s - e)
    d["elo_diff"] = np.array(pre) / 100
    y0, y1 = a["test_years"]
    cal = d[d.Year.between(y0 - 10, y0 - 1)]
    om = OrderedModel(2 - cal.res.to_numpy(), cal[["elo_diff"]], distr="logit").fit(method="bfgs", disp=0)  # 0=away,1=draw,2=home

    out = []
    with env.timer(timing, "fit_seconds"):
        for (yr, rnd), g in d[d.Year.between(y0, y1)].groupby(["Year", "Round"], sort=True):
            ref = g.Date.min()
            tr = d[(d.Date < ref) & (d.Year >= yr - a["train_seasons"])]
            base = np.bincount(tr.res, minlength=3) / len(tr)
            c, h, att, dfn = fit_poisson(tr, ref, a["xi"])
            if rnd == 1 or "rho" not in locals():
                w = np.exp(-a["xi"] * (ref - tr.Date).dt.days.to_numpy())
                lam_h = np.exp(c + h + tr.HomeTeam.map(att).to_numpy() + tr.AwayTeam.map(dfn).to_numpy())
                lam_a = np.exp(c + tr.AwayTeam.map(att).to_numpy() + tr.HomeTeam.map(dfn).to_numpy())
                rho = dc_rho(tr, lam_h, lam_a, w)
            qa, qd = np.percentile(list(att.values()), 20), np.percentile(list(dfn.values()), 80)
            pe = om.model.predict(om.params, exog=g[["elo_diff"]].to_numpy())
            for i, r in enumerate(g.itertuples()):
                lh = np.exp(c + h + att.get(r.HomeTeam, qa) + dfn.get(r.AwayTeam, qd))
                la = np.exp(c + att.get(r.AwayTeam, qa) + dfn.get(r.HomeTeam, qd))
                probs = {"Base rates": base, "Elo (ordered logit)": pe[i][::-1],
                         "Independent Poisson": F.outcome_probs(F.score_matrix(lh, la, 0.0, a["max_goals"])),
                         "Dixon-Coles": F.outcome_probs(F.score_matrix(lh, la, rho, a["max_goals"]))}
                for m, p in probs.items():
                    out.append({"year": yr, "round": rnd, "method": m, "rps": F.rps(p, r.res), "ll": -np.log(p[r.res]),
                                "hit": int(np.argmax(p) == r.res), "pd": p[1], "draw": int(r.res == 1)})
    E_ = pd.DataFrame(out)
    R.scalar("rho_last", rho, "{:+.3f}")
    R.scalar("n_test", int(E_[E_.method == "Base rates"].shape[0]), "{:,d}")
    R.scalar("pct_home", 100 * (d[d.Year.between(y0, y1)].res == 0).mean(), "{:.0f}")
    R.scalar("pct_draw", 100 * (d[d.Year.between(y0, y1)].res == 1).mean(), "{:.0f}")
    meths = ["Base rates", "Elo (ordered logit)", "Independent Poisson", "Dixon-Coles"]
    T = E_.groupby("method").agg(rps=("rps", "mean"), ll=("ll", "mean"), hit=("hit", "mean"), pd=("pd", "mean")).reindex(meths).reset_index()
    T.columns = ["Method", "RPS", "Log loss", "Accuracy (%)", "Mean P(draw)"]
    T["Accuracy (%)"] *= 100
    R.table("accuracy", T, f"Out-of-sample accuracy for {int(E_[E_.method == 'Base rates'].shape[0]):,} Bundesliga matches, {y0}-{y1}",
            {"RPS": "{:.4f}", "Log loss": "{:.4f}", "Accuracy (%)": "{:.1f}", "Mean P(draw)": "{:.3f}"},
            note="Ranked probability score (lower is better). Models refitted before each round using only earlier matches.")
    t = T.set_index("Method")
    for m, k in zip(meths, ["base", "elo", "pois", "dc"]):
        R.scalar(f"rps_{k}", t.loc[m, "RPS"], "{:.4f}")
        R.scalar(f"acc_{k}", t.loc[m, "Accuracy (%)"], "{:.1f}")
        R.scalar(f"ll_{k}", t.loc[m, "Log loss"], "{:.3f}")
    P = E_.pivot_table(index=["year", "round"], columns="method", values="rps")
    for nm, m1, m2 in [("d_dc_pois", "Dixon-Coles", "Independent Poisson"), ("d_dc_elo", "Dixon-Coles", "Elo (ordered logit)"), ("d_elo_base", "Elo (ordered logit)", "Base rates")]:
        v = (P[m1] - P[m2]).to_numpy()
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(a["n_boot"])]
        R.estimate(nm, {"estimate": v.mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.4f}")
    R.scalar("skill_dc", 100 * (1 - t.loc["Dixon-Coles", "RPS"] / t.loc["Base rates", "RPS"]), "{:.1f}")

    # calibration of draw probabilities
    dc = E_[E_.method == "Dixon-Coles"].copy()
    dc["bin"] = pd.qcut(dc.pd, 5, duplicates="drop")
    cal_t = dc.groupby("bin").agg(pred=("pd", "mean"), obs=("draw", "mean"))
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    yrs = E_.groupby(["year", "method"]).rps.mean().unstack()[meths]
    for m, c in zip(meths, [plots.NEUTRAL, plots.SERIES[2], plots.SERIES[1], plots.SERIES[0]]):
        axs[0].plot(yrs.index, yrs[m], marker="o", markersize=3, color=c, label=m)
    axs[0].set_xlabel("Season")
    axs[0].set_ylabel("Mean RPS")
    axs[0].legend(fontsize=6, frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axs[1].plot(cal_t.pred, cal_t.obs, marker="o", color=plots.SERIES[0])
    lim = [0.18, 0.32]
    axs[1].plot(lim, lim, color=plots.MUTED, linestyle="--", linewidth=0.8)
    axs[1].set_xlabel("Predicted P(draw), Dixon-Coles")
    axs[1].set_ylabel("Observed draw frequency")
    fig.tight_layout()
    R.figure("rps", plots.save(fig, root / "reports/figures/rps"))
    R.scalar("draw_pred_range", f"{cal_t.pred.min():.2f}-{cal_t.pred.max():.2f}", "{}")
    R.scalar("draw_obs_range", f"{cal_t.obs.min():.2f}-{cal_t.obs.max():.2f}", "{}")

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
