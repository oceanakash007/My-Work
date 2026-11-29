"""Day-ahead call-arrival forecasting and Erlang C staffing for a US bank call centre.

    python -m p044.pipeline --config config.yaml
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
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import erlang as Q, forecast as F

METHODS = ["Same weekday last week", "Mean of last 4 same weekdays", "Daily total x profile", "Poisson GLM"]
SHORT = dict(zip(METHODS, ["lastweek", "avgfour", "profile", "glm"]))


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    aht, T, tgt = a["aht_seconds"], a["answer_seconds"], a["target_sl"]

    d = read_rd(cfg["data"]["source"], root / "data")
    d["t"] = pd.to_datetime(d.DateTime).dt.tz_localize(None)
    d = d[d.t.dt.hour < 21]  # drop the single 21:00 slot
    d["day"] = d.t.dt.normalize()
    d["slot"] = (d.t.dt.hour - 7) * 12 + d.t.dt.minute // 5
    M = d.pivot(index="day", columns="slot", values="Calls").sort_index()
    M = M[M.notna().all(axis=1)]
    days = M.index
    wd = days.dayofweek.to_numpy()
    Y = M.to_numpy(float)
    n_days, n_slots = Y.shape
    R.scalar("n_days", n_days, "{:d}")
    R.scalar("n_slots", n_slots, "{:d}")
    R.scalar("first", days[0].strftime("%d %B %Y"), "{}")
    R.scalar("last", days[-1].strftime("%d %B %Y"), "{}")
    R.scalar("mean_daily", Y.sum(1).mean(), "{:,.0f}")
    # missing business days
    bdays = pd.bdate_range(days[0], days[-1])
    R.scalar("n_missing_days", len(bdays.difference(days)), "{:d}")

    win = a["window_weeks"] * 5
    test_idx = range(n_days - a["test_days"], n_days)
    rows, hh_rows, disp, alphas = [], [], [], []
    with env.timer(timing, "fit_seconds"):
        for i in test_idx:
            hist, hwd, y = Y[:i], wd[:i], Y[i]
            fc = {}
            fc["Same weekday last week"] = F.same_weekday(hist, hwd, wd[i], 1)
            fc["Mean of last 4 same weekdays"] = F.same_weekday(hist, hwd, wd[i], 4)
            tot = hist.sum(1)
            hw = ExponentialSmoothing(tot, trend="add", damped_trend=True, seasonal="add", seasonal_periods=5,
                                      initialization_method="estimated").fit()
            prof = (hist[-win:] / hist[-win:].sum(1, keepdims=True))[hwd[-win:] == wd[i]].mean(0)
            fc["Daily total x profile"] = float(hw.forecast(1)[0]) * prof
            mu, alpha, pdisp = F.glm_forecast(hist[-win:], hwd[-win:], wd[i])
            fc["Poisson GLM"] = mu
            disp.append(pdisp)
            alphas.append(alpha)
            yh = y.reshape(-1, 6).sum(1)
            need = [Q.agents_needed(c, 1800, aht, T, tgt) for c in yh]
            for m, f in fc.items():
                fh = f.reshape(-1, 6).sum(1)
                rows.append({"day": days[i], "method": m, "rmse": np.sqrt(np.mean((y - f) ** 2)),
                             "mape_hh": 100 * np.mean(np.abs(yh - fh) / yh), "bias_hh": 100 * np.mean((fh - yh) / yh)})
                qs = [("mean", fh)]
                if m == "Poisson GLM":
                    mu2 = (f ** 2).reshape(-1, 6).sum(1)
                    ahh = alpha * mu2 / fh ** 2
                    for q in a["quantiles"]:
                        qs.append((f"q{int(q * 100)}", F.nb_quantile(fh, ahh, q)))
                    lo, hi = F.nb_quantile(fh, ahh, 0.1), F.nb_quantile(fh, ahh, 0.9)
                    rows[-1]["cover80"] = 100 * np.mean((yh >= lo) & (yh <= hi))
                for lab, vol in qs:
                    for j in range(len(yh)):
                        n = Q.agents_needed(vol[j], 1800, aht, T, tgt)
                        sl = Q.service_level(n, yh[j] * aht / 1800, aht, T)
                        hh_rows.append({"day": days[i], "method": m, "plan": lab, "hh": j, "agents": n, "need": need[j], "sl": sl})
    E = pd.DataFrame(rows)
    H = pd.DataFrame(hh_rows)
    R.scalar("n_test", a["test_days"], "{:d}")
    R.scalar("glm_disp", float(np.mean(disp)), "{:.1f}")
    R.scalar("nb_alpha", float(np.mean(alphas)), "{:.4f}")
    R.scalar("cover_eighty", E[E.method == "Poisson GLM"].cover80.mean(), "{:.0f}")

    # ---- accuracy table
    tab = []
    for m in METHODS:
        s = E[E.method == m]
        hm = H[(H.method == m) & (H.plan == "mean")]
        tab.append({"Method": m, "RMSE (5-min)": s.rmse.mean(), "MAPE half-hour (%)": s.mape_hh.mean(), "Bias half-hour (%)": s.bias_hh.mean(),
                    "Mean service level (%)": 100 * hm.sl.mean(), "Half-hours meeting target (%)": 100 * (hm.sl >= tgt).mean(),
                    "Agent-hours vs required (%)": 100 * (hm.agents.sum() / hm.need.sum() - 1)})
    T_ = pd.DataFrame(tab)
    R.table("accuracy", T_, f"Day-ahead forecast accuracy and staffing outcomes ({a['test_days']} test days, mean-based staffing)",
            {"RMSE (5-min)": "{:.1f}", "MAPE half-hour (%)": "{:.1f}", "Bias half-hour (%)": "{:+.1f}", "Mean service level (%)": "{:.1f}",
             "Half-hours meeting target (%)": "{:.0f}", "Agent-hours vs required (%)": "{:+.1f}"},
            note=f"Staffing by Erlang C for an assumed {aht}-second handling time and a target of {int(tgt*100)}% of calls answered within {T} seconds. Required agent-hours are those an oracle knowing actual volumes would schedule.")
    t = T_.set_index("Method")
    for m, s in SHORT.items():
        R.scalar(f"rmse_{s}", t.loc[m, "RMSE (5-min)"], "{:.1f}")
        R.scalar(f"mape_{s}", t.loc[m, "MAPE half-hour (%)"], "{:.1f}")
        R.scalar(f"sl_{s}", t.loc[m, "Mean service level (%)"], "{:.1f}")
        R.scalar(f"meet_{s}", t.loc[m, "Half-hours meeting target (%)"], "{:.0f}")
        R.scalar(f"ah_{s}", t.loc[m, "Agent-hours vs required (%)"], "{:+.1f}")
    R.scalar("best_rmse", t["RMSE (5-min)"].idxmin(), "{}")

    # paired RMSE difference GLM vs mean of last 4 (bootstrap over days)
    P = E.pivot(index="day", columns="method", values="rmse")
    for nm, m1, m2 in [("d_glm_avgfour", "Poisson GLM", "Mean of last 4 same weekdays"), ("d_glm_profile", "Poisson GLM", "Daily total x profile")]:
        v = (P[m1] - P[m2]).to_numpy()
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(a["n_boot"])]
        R.estimate(nm, {"estimate": v.mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.1f}")

    # ---- quantile staffing table (GLM)
    qt = []
    for lab in ["mean"] + [f"q{int(q * 100)}" for q in a["quantiles"]]:
        hm = H[(H.method == "Poisson GLM") & (H.plan == lab)]
        qt.append({"Staffing plan": "Forecast mean" if lab == "mean" else f"{lab[1:]}th percentile",
                   "Mean service level (%)": 100 * hm.sl.mean(), "Half-hours meeting target (%)": 100 * (hm.sl >= tgt).mean(),
                   "Half-hours below 50% (%)": 100 * (hm.sl < 0.5).mean(),
                   "Agent-hours vs required (%)": 100 * (hm.agents.sum() / hm.need.sum() - 1)})
    QT = pd.DataFrame(qt)
    R.table("quantile", QT, "Staffing from Poisson GLM forecasts: mean versus negative binomial quantiles",
            {c: "{:.1f}" for c in QT.columns if c != "Staffing plan"} | {"Agent-hours vs required (%)": "{:+.1f}"})
    for _, r in QT.iterrows():
        k = "mean" if r["Staffing plan"] == "Forecast mean" else "q" + r["Staffing plan"][:2]
        R.scalar(f"qsl_{k}", r["Mean service level (%)"], "{:.1f}")
        R.scalar(f"qmeet_{k}", r["Half-hours meeting target (%)"], "{:.0f}")
        R.scalar(f"qlow_{k}", r["Half-hours below 50% (%)"], "{:.1f}")
        R.scalar(f"qah_{k}", r["Agent-hours vs required (%)"], "{:+.1f}")
    # sensitivity of SL to one agent short at typical load
    typ = np.median(Y.reshape(n_days, -1, 6).sum(2))
    n0 = Q.agents_needed(typ, 1800, aht, T, tgt)
    R.scalar("typ_calls", typ, "{:,.0f}")
    R.scalar("typ_agents", n0, "{:d}")
    R.scalar("sl_minus_one", 100 * Q.service_level(n0 - 1, typ * aht / 1800, aht, T), "{:.0f}")
    R.scalar("sl_minus_three", 100 * Q.service_level(n0 - 3, typ * aht / 1800, aht, T), "{:.0f}")

    # ---- figures: intraday profile by weekday; SL vs agent-hours trade-off
    fig, axs = plots.figure(6.4, 2.8, ncols=2)
    names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    hrs = 7 + np.arange(n_slots) / 12
    for k in range(5):
        axs[0].plot(hrs, Y[wd == k].mean(0), color=plots.SERIES[k], linewidth=1.2, label=names[k])
    axs[0].set_xlabel("Time of day (hours)")
    axs[0].set_ylabel("Mean calls per 5 minutes")
    axs[0].legend(fontsize=6.5, frameon=False, ncols=1, loc="upper right")
    pts = QT.copy()
    axs[1].plot(pts["Agent-hours vs required (%)"], pts["Half-hours meeting target (%)"], marker="o", color=plots.SERIES[0])
    for _, r in pts.iterrows():
        if r["Staffing plan"].startswith("50"):
            continue
        axs[1].annotate(r["Staffing plan"].replace("th percentile", "th pct").replace("Forecast mean", "mean and 50th pct"),
                        (r["Agent-hours vs required (%)"], r["Half-hours meeting target (%)"]), fontsize=6.5,
                        xytext=(4, -9), textcoords="offset points")
    axs[1].set_xlabel("Agent-hours vs oracle (%)")
    axs[1].set_ylabel("Half-hours meeting target (%)")
    fig.tight_layout()
    R.figure("profile_staffing", plots.save(fig, root / "reports/figures/profile_staffing"))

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
