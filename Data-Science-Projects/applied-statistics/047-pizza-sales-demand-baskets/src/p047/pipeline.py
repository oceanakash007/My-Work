"""Demand forecasting and basket-association audit of the synthetic gt::pizzaplace dataset.

    python -m p047.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yaml
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import baskets as B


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
    d["date"] = pd.to_datetime(d.date)
    d["hour"] = pd.to_datetime(d.time, format="%H:%M:%S").dt.hour
    R.scalar("n_lines", len(d), "{:,d}")
    R.scalar("n_orders", d.id.nunique(), "{:,d}")
    R.scalar("n_pizzas", d.name.nunique(), "{:d}")
    R.scalar("revenue", d.price.sum() / 1000, "{:,.0f}")
    R.scalar("n_open_days", d.date.nunique(), "{:d}")
    osize = d.groupby("id").size()
    R.scalar("mean_order_size", osize.mean(), "{:.2f}")
    R.scalar("pct_single", 100 * (osize == 1).mean(), "{:.0f}")

    # ================= demand =================
    daily = d.groupby("date").size().rename("y").to_frame()
    hol = holidays.US(years=2015)
    daily["dow"] = daily.index.dayofweek
    daily["month"] = daily.index.month
    daily["t"] = np.arange(len(daily)) / len(daily)
    daily["holiday"] = [int(x.date() in hol) for x in daily.index]
    R.scalar("mean_daily", daily.y.mean(), "{:.0f}")
    full = smf.glm("y ~ C(dow) + C(month) + holiday + t", daily, family=sm.families.Poisson()).fit()
    base = smf.glm("y ~ C(dow) + holiday + t", daily, family=sm.families.Poisson()).fit()
    lr = 2 * (full.llf - base.llf)
    R.scalar("lr_month", lr, "{:.1f}")
    R.scalar("p_month", stats.chi2.sf(lr, full.df_model - base.df_model), "{:.3f}")
    R.scalar("disp_daily", full.pearson_chi2 / full.df_resid, "{:.2f}")
    dowfx = np.exp(base.params[[c for c in base.params.index if c.startswith("C(dow)")]])
    R.scalar("fri_vs_mon", 100 * (dowfx["C(dow)[T.4]"] - 1), "{:+.0f}")
    R.scalar("sun_vs_mon", 100 * (dowfx["C(dow)[T.6]"] - 1), "{:+.0f}")

    n = len(daily)
    rows = []
    for i in range(n - a["test_days"], n):
        h, y = daily.iloc[:i], daily.y.iloc[i]
        wd = daily.dow.iloc[i]
        same = h[h.dow == wd].y
        g = smf.glm("y ~ C(dow) + holiday + t", h, family=sm.families.Poisson()).fit()
        rows.append({"date": daily.index[i], "y": y,
                     "Same weekday last week": same.iloc[-1], "Mean of last 4 same weekdays": same.iloc[-4:].mean(),
                     "Mean of last 28 days": h.y.iloc[-28:].mean(), "Poisson GLM (weekday, holiday, trend)": float(g.predict(daily.iloc[[i]]).iloc[0])})
    F = pd.DataFrame(rows)
    meths = ["Same weekday last week", "Mean of last 4 same weekdays", "Mean of last 28 days", "Poisson GLM (weekday, holiday, trend)"]
    scale = np.mean(np.abs(np.diff(daily.y.iloc[: n - a["test_days"]].to_numpy(), 7)[7:])) if False else \
        np.mean(np.abs(daily.y.iloc[7: n - a["test_days"]].to_numpy() - daily.y.iloc[: n - a["test_days"] - 7].to_numpy()))
    tab = []
    for m in meths:
        e = F.y - F[m]
        tab.append({"Method": m, "MAE (pizzas/day)": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "MASE": e.abs().mean() / scale,
                    "MAPE (%)": 100 * (e.abs() / F.y).mean()})
    T = pd.DataFrame(tab)
    R.table("demand", T, f"One-day-ahead forecasts of daily pizzas sold ({a['test_days']} test days)",
            {"MAE (pizzas/day)": "{:.1f}", "RMSE": "{:.1f}", "MASE": "{:.3f}", "MAPE (%)": "{:.1f}"},
            note="MASE scales by the in-sample mean absolute difference between days one week apart (training period only, ignoring closures).")
    t = T.set_index("Method")
    for m, s in zip(meths, ["sn", "meanfour", "meanmonth", "glm"]):
        R.scalar(f"mae_{s}", t.loc[m, "MAE (pizzas/day)"], "{:.1f}")
        R.scalar(f"mape_{s}", t.loc[m, "MAPE (%)"], "{:.1f}")
    # Poisson noise floor: expected MAE if the GLM mean were exactly right
    mu = F["Poisson GLM (weekday, holiday, trend)"].to_numpy()
    sim = rng.poisson(mu[None, :], size=(2000, len(mu)))
    R.scalar("mae_poisson_floor", np.mean(np.abs(sim - mu[None, :])), "{:.1f}")
    e1 = (F.y - F["Poisson GLM (weekday, holiday, trend)"]).abs().to_numpy()
    e2 = (F.y - F["Mean of last 4 same weekdays"]).abs().to_numpy()
    v = e1 - e2
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(a["n_boot"])]
    R.estimate("d_glm_meanfour", {"estimate": v.mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.1f}")

    # ================= baskets =================
    names = sorted(d.name.unique())
    idx = {x: i for i, x in enumerate(names)}
    M = B.incidence(d.id.to_numpy(), d.name.to_numpy(), idx)
    P = B.pair_table(M, names)
    with env.timer(timing, "perm_seconds"):
        null = B.permutation_counts(d.id.to_numpy(), d.name.to_numpy(), idx, a["n_perm"], rng)
    obs = P.n_ab.to_numpy()
    P["p_perm"] = ((null >= obs[None, :]).sum(0) + 1) / (a["n_perm"] + 1)
    P["p_perm_low"] = ((null <= obs[None, :]).sum(0) + 1) / (a["n_perm"] + 1)
    P["null_mean"] = null.mean(0)
    P["rej_fisher"] = B.bh(P.p_fisher.to_numpy(), a["fdr"])
    P["rej_perm"] = B.bh(np.minimum(1, 2 * np.minimum(P.p_perm, P.p_perm_low)).to_numpy(), a["fdr"])
    P.to_csv(root / "reports/pairs.csv", index=False)
    n_pairs = len(P)
    R.scalar("n_pairs", n_pairs, "{:d}")
    R.scalar("n_rej_fisher", int(P.rej_fisher.sum()), "{:d}")
    R.scalar("n_rej_perm", int(P.rej_perm.sum()), "{:d}")
    R.scalar("n_p_nominal", int((P.p_fisher < 0.05).sum()), "{:d}")
    R.scalar("expected_nominal", 0.05 * n_pairs, "{:.0f}")
    # "naive" association rules at min support: how many look interesting by lift > 1.1?
    sup = P[P.support >= a["min_support"]]
    R.scalar("n_rules_support", len(sup), "{:d}")
    R.scalar("n_rules_lift", int((sup.lift > 1.1).sum()), "{:d}")
    R.scalar("max_lift", P.lift.max(), "{:.2f}")
    R.scalar("min_lift", P.lift.min(), "{:.2f}")
    # null distribution of maximum lift (Westfall-Young-style)
    nM = M.shape[0]
    f = np.asarray(M.sum(0)).ravel()
    iu = np.triu_indices(len(names), 1)
    lift_null = null * nM / (f[iu[0]] * f[iu[1]])[None, :]
    R.scalar("max_lift_null_p", float(np.mean(lift_null.max(1) >= P.lift.max())), "{:.2f}")
    indep = (f[iu[0]] * f[iu[1]]) / nM
    R.scalar("null_lift_mean", float(np.mean(null.mean(0) / indep)), "{:.3f}")
    R.scalar("obs_lift_mean", float(P.lift.mean()), "{:.3f}")
    R.scalar("lift_sd_obs", P.lift.std(), "{:.3f}")
    R.scalar("lift_sd_null", float(lift_null.std(1).mean()), "{:.3f}")
    # Kolmogorov-Smirnov test of uniformity of permutation p-values
    ks = stats.kstest(P.p_fisher, "uniform")
    R.scalar("ks_p", ks.pvalue, "{:.2f}")
    top = P.sort_values("lift", ascending=False).head(8).copy()
    top["Pair"] = top.a + " + " + top.b
    TT = top[["Pair", "n_ab", "support", "lift", "p_fisher", "p_perm", "rej_perm"]].rename(columns={
        "n_ab": "Orders", "support": "Support (%)", "lift": "Lift", "p_fisher": "Fisher p", "p_perm": "Permutation p", "rej_perm": "Significant (FDR 5%)"})
    TT["Support (%)"] *= 100
    TT["Significant (FDR 5%)"] = TT["Significant (FDR 5%)"].map({True: "yes", False: "no"})
    R.table("pairs", TT, f"The eight pizza pairs with the highest lift ({n_pairs} pairs tested; {nM:,} orders)",
            {"Orders": "{:d}", "Support (%)": "{:.2f}", "Lift": "{:.2f}", "Fisher p": "{:.3f}", "Permutation p": "{:.3f}"},
            note=f"Permutation null: pizza names shuffled across order lines {a['n_perm']} times, preserving order sizes and pizza totals. FDR: Benjamini-Hochberg over all pairs.")

    # ================= figures =================
    fig, axs = plots.figure(6.4, 2.8, ncols=2)
    hp = d.groupby(["date", "hour"]).size().unstack(fill_value=0).mean()
    axs[0].bar(hp.index, hp.values, color=plots.SERIES[0], width=0.8)
    axs[0].set_xticks(range(9, 24, 2))
    axs[0].set_xlabel("Hour of day")
    axs[0].set_ylabel("Mean pizzas per day")
    pe = np.sort(P.p_fisher.to_numpy())
    ex = (np.arange(1, n_pairs + 1) - 0.5) / n_pairs
    band = np.sort(rng.uniform(size=(500, n_pairs)), axis=1)
    lo, hi = np.percentile(band, 2.5, axis=0), np.percentile(band, 97.5, axis=0)
    axs[1].fill_between(-np.log10(ex), -np.log10(lo), -np.log10(hi), color=plots.MUTED, alpha=0.3, linewidth=0, label="95% band under no association")
    axs[1].scatter(-np.log10(ex), -np.log10(pe), s=6, color=plots.SERIES[1], label="Observed pairs")
    mx = max(-np.log10(ex).max(), -np.log10(pe).max())
    axs[1].plot([0, mx], [0, mx], color=plots.NEUTRAL, linewidth=0.8, linestyle="--")
    axs[1].set_xlabel("Expected $-\\log_{10} p$")
    axs[1].set_ylabel("Observed $-\\log_{10} p$")
    axs[1].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    R.figure("hours_qq", plots.save(fig, root / "reports/figures/hours_qq"))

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
