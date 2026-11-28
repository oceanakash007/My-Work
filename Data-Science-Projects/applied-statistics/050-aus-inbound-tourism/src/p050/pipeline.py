"""Visitor arrivals to Australia by origin country: seasonality, Lunar New Year effects and forecasting.

    python -m p050.pipeline --config config.yaml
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
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import calendar as C

METHODS = ["Seasonal naive", "Holt-Winters (damped)", "Airline SARIMA", "Airline SARIMA + Lunar New Year"]
SHORT = dict(zip(METHODS, ["snaive", "hw", "sarima", "lny"]))
SHORTC = {"China (excl SARs and Taiwan province)": "China", "Hong Kong (SAR of China)": "Hong Kong"}


def airline(y, X=None):
    return sm.tsa.SARIMAX(y, exog=X, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    h = a["horizon"]

    d = read_rd(cfg["data"]["source"], root / "data")
    d["month"] = pd.to_datetime(d.Month, format="%Y %b")
    W = d.groupby(["month", "Country"]).Count.sum().unstack().sort_index()
    W = W.loc[: "2019-12-01"]  # exclude 2020: COVID-19 travel restrictions began on 1 February 2020
    months = W.index
    R.scalar("n_countries", W.shape[1], "{:d}")
    R.scalar("n_purposes", d.Purpose.nunique(), "{:d}")
    R.scalar("first", months[0].strftime("%B %Y"), "{}")
    R.scalar("last", months[-1].strftime("%B %Y"), "{}")
    R.scalar("total_2019", W.loc["2019"].sum().sum() / 1e6, "{:.1f}")
    R.scalar("china_share_2019", 100 * W.loc["2019", "China (excl SARs and Taiwan province)"].sum() / W.loc["2019"].sum().sum(), "{:.0f}")
    lny = C.lny_share(months, tuple(a["lny_window"]))
    L = np.log(W)

    # ---- features and in-sample Lunar New Year effect per country
    feat = []
    for c in W.columns:
        y = L[c].to_numpy()
        stl = STL(L[c], period=12, robust=True).fit()
        fs = max(0, 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
        ft = max(0, 1 - np.var(stl.resid) / np.var(stl.trend + stl.resid))
        prof = W[c].loc["2015":"2019"].groupby(W.loc["2015":"2019"].index.month).mean()
        fit = airline(y, lny[:, None])
        b, se = fit.params[0], fit.bse[0]
        cagr = 100 * ((W[c].loc["2019"].sum() / W[c].loc["2010"].sum()) ** (1 / 9) - 1)
        feat.append({"Country": SHORTC.get(c, c), "full": c, "Seasonal strength": fs, "Trend strength": ft, "Peak month": pd.Timestamp(2000, int(prof.idxmax()), 1).strftime("%b"),
                     "Growth 2010-19 (%/yr)": cagr, "LNY effect (%)": 100 * (np.exp(b) - 1), "LNY lo": 100 * (np.exp(b - 1.96 * se) - 1), "LNY hi": 100 * (np.exp(b + 1.96 * se) - 1),
                     "LNY z": b / se})
    Fe = pd.DataFrame(feat).sort_values("LNY effect (%)", ascending=False)
    Ft = Fe[["Country", "Seasonal strength", "Trend strength", "Peak month", "Growth 2010-19 (%/yr)", "LNY effect (%)"]].copy()
    Ft["LNY 95% CI"] = [f"{lo:+.0f} to {hi:+.0f}" for lo, hi in zip(Fe["LNY lo"], Fe["LNY hi"])]
    R.table("features", Ft, "Seasonality, trend, growth and Lunar New Year effect by country of residence, 2005-2019",
            {"Seasonal strength": "{:.2f}", "Trend strength": "{:.2f}", "Growth 2010-19 (%/yr)": "{:+.1f}", "LNY effect (%)": "{:+.0f}"},
            note="Strengths from robust STL decomposition of log arrivals. LNY effect: percentage change in arrivals for a month containing the whole 15-day Spring Festival window, from an airline SARIMA model with the regressor.")
    fx = Fe.set_index("full")
    for c in W.columns:
        k = SHORTC.get(c, c).split()[0].lower().replace("(", "")
        if c in a["lny_markets"] or c in ["New Zealand", "United Kingdom", "Japan", "USA"]:
            R.scalar(f"lny_{k}", fx.loc[c, "LNY effect (%)"], "{:+.0f}")
            R.estimate(f"lnyci_{k}", {"estimate": fx.loc[c, "LNY effect (%)"], "ci_low": fx.loc[c, "LNY lo"], "ci_high": fx.loc[c, "LNY hi"]}, "{:+.0f}")
            R.scalar(f"growth_{k}", fx.loc[c, "Growth 2010-19 (%/yr)"], "{:+.1f}")
    R.scalar("n_lny_sig", int((Fe["LNY z"].abs() > 1.96).sum()), "{:d}")
    R.scalar("n_lny_sig_markets", int((fx.loc[a["lny_markets"], "LNY z"] > 1.96).sum()), "{:d}")
    R.scalar("n_lny_markets", len(a["lny_markets"]), "{:d}")
    R.scalar("seas_max_country", Fe.loc[Fe["Seasonal strength"].idxmax(), "Country"], "{}")
    R.scalar("seas_min_country", Fe.loc[Fe["Seasonal strength"].idxmin(), "Country"], "{}")
    R.scalar("seas_max", Fe["Seasonal strength"].max(), "{:.2f}")
    R.scalar("seas_min", Fe["Seasonal strength"].min(), "{:.2f}")

    # ---- rolling forecasts
    rows = []
    with env.timer(timing, "fit_seconds"):
        for o in a["origins"]:
            oi = int(np.flatnonzero(months == pd.Timestamp(o))[0])
            hh = min(h, len(months) - oi - 1)
            for c in W.columns:
                y = L[c].to_numpy()
                tr, te = y[: oi + 1], W[c].to_numpy()[oi + 1: oi + 1 + hh]
                yo = W[c].to_numpy()[: oi + 1]
                scale = np.mean(np.abs(yo[12:] - yo[:-12]))
                fc = {"Seasonal naive": tr[-12:][:hh]}
                fc["Holt-Winters (damped)"] = np.asarray(ExponentialSmoothing(tr, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12,
                                                                             initialization_method="estimated").fit().forecast(hh))
                fc["Airline SARIMA"] = np.asarray(airline(tr).forecast(hh))
                fc["Airline SARIMA + Lunar New Year"] = np.asarray(airline(tr, lny[: oi + 1, None]).forecast(hh, exog=lny[oi + 1: oi + 1 + hh, None]))
                tm = months[oi + 1: oi + 1 + hh].month
                for m, f in fc.items():
                    e = np.abs(np.exp(f) - te) / scale
                    for j in range(hh):
                        rows.append({"origin": o, "country": c, "method": m, "h": j + 1, "month": tm[j], "se": e[j],
                                     "lnyg": c in a["lny_markets"]})
    E = pd.DataFrame(rows)
    E["janfeb"] = E.month.isin([1, 2])
    tab = []
    for m in METHODS:
        s = E[E.method == m]
        tab.append({"Method": m, "MASE (all)": s.se.mean(), "MASE (LNY markets)": s[s.lnyg].se.mean(), "MASE (LNY markets, Jan-Feb)": s[s.lnyg & s.janfeb].se.mean(),
                    "MASE (other markets)": s[~s.lnyg].se.mean(), "MASE (other, Jan-Feb)": s[~s.lnyg & s.janfeb].se.mean()})
    T = pd.DataFrame(tab)
    R.table("accuracy", T, f"12-month-ahead forecast accuracy ({W.shape[1]} countries, {len(a['origins'])} origins)", {c: "{:.3f}" for c in T.columns if c != "Method"},
            note=f"MASE scaled by in-sample seasonal naive error. LNY markets: China, Hong Kong, Singapore, Malaysia, South Korea.")
    t = T.set_index("Method")
    for m, s in SHORT.items():
        for col, k in [("MASE (all)", "all"), ("MASE (LNY markets)", "lnym"), ("MASE (LNY markets, Jan-Feb)", "lnyjf"), ("MASE (other markets)", "oth"), ("MASE (other, Jan-Feb)", "othjf")]:
            R.scalar(f"mase_{k}_{s}", t.loc[m, col], "{:.3f}")
    R.scalar("best_all", t["MASE (all)"].idxmin(), "{}")
    P = E.pivot_table(index=["origin", "country", "h"], columns="method", values="se").reset_index()
    P["lnyg"] = P.country.isin(a["lny_markets"])
    P["janfeb"] = E.drop_duplicates(["origin", "country", "h"]).set_index(["origin", "country", "h"]).loc[list(zip(P.origin, P.country, P.h)), "janfeb"].to_numpy()
    for nm, mask in [("d_lny_sarima_lnyjf", P.lnyg & P.janfeb), ("d_lny_sarima_othjf", ~P.lnyg & P.janfeb), ("d_lny_sarima_lnym", P.lnyg)]:
        S = P[mask]
        v = (S["Airline SARIMA + Lunar New Year"] - S["Airline SARIMA"]).to_numpy()
        g = (S.country + S.origin).to_numpy()
        ug = np.unique(g)
        ix = {u: np.flatnonzero(g == u) for u in ug}
        bs = [np.mean(np.concatenate([v[ix[u]] for u in rng.choice(ug, len(ug))])) for _ in range(a["n_boot"])]
        R.estimate(nm, {"estimate": v.mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.3f}")
    v = (P["Airline SARIMA"] - P["Seasonal naive"]).to_numpy()
    g = (P.country + P.origin).to_numpy(); ug = np.unique(g); ix = {u: np.flatnonzero(g == u) for u in ug}
    bs = [np.mean(np.concatenate([v[ix[u]] for u in rng.choice(ug, len(ug))])) for _ in range(a["n_boot"])]
    R.estimate("d_sarima_snaive", {"estimate": v.mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.3f}")

    # ---- figure: (a) LNY effect by country with CI; (b) Jan/Feb share for China vs festival timing
    fig, axs = plots.figure(6.6, 3.4, ncols=2)
    Fs = Fe.sort_values("LNY effect (%)")
    yy = np.arange(len(Fs))
    cols = [plots.SERIES[1] if f in a["lny_markets"] else plots.SERIES[0] for f in Fs.full]
    axs[0].hlines(yy, Fs["LNY lo"], Fs["LNY hi"], color=cols, linewidth=1)
    axs[0].scatter(Fs["LNY effect (%)"], yy, color=cols, s=14, zorder=3)
    axs[0].axvline(0, color=plots.MUTED, linewidth=0.8)
    axs[0].set_yticks(yy, Fs.Country, fontsize=6.5)
    axs[0].set_xlabel("Lunar New Year effect on arrivals (%)")
    ch = W["China (excl SARs and Taiwan province)"]
    yrs = range(2006, 2020)
    jan_share = [ch.loc[f"{y}-01"].sum() / (ch.loc[f"{y}-01"].sum() + ch.loc[f"{y}-02"].sum()) for y in yrs]
    lny_jan = [lny[(months.year == y) & (months.month == 1)][0] / (lny[(months.year == y) & (months.month <= 2)].sum()) for y in yrs]
    axs[1].scatter(lny_jan, jan_share, color=plots.SERIES[1], s=16)
    for y, xv, yv in zip(yrs, lny_jan, jan_share):
        if y in (2006, 2009, 2012, 2014, 2017, 2019, 2015):
            axs[1].annotate(str(y), (xv, yv), fontsize=6, xytext=(3, 2), textcoords="offset points")
    axs[1].set_xlabel("Share of festival window in January")
    axs[1].set_ylabel("January share of Jan+Feb arrivals (China)")
    fig.tight_layout()
    R.figure("lny", plots.save(fig, root / "reports/figures/lny"))
    r = np.corrcoef(lny_jan, jan_share)[0, 1]
    R.scalar("china_corr", r, "{:.2f}")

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
