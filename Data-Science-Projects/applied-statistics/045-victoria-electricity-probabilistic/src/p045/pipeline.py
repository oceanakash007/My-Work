"""Day-ahead probabilistic forecasts of half-hourly Victorian electricity demand.

    python -m p045.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import prob as P

LGB_FEATS = ["period", "dow", "holiday", "doy", "temp", "tmax", "tmin", "lag_day", "lag_week", "temp_lag_day"]


def qr_design(F):
    return patsy.dmatrix("cr(period, df=10) + C(dow) + holiday + cr(temp, df=5) + cr(tmax, df=4) + lag_day + lag_week", F,
                         return_type="dataframe")


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)
    qs = np.array(a["quantiles"])
    i05, i50, i95 = 0, int(np.argmin(np.abs(qs - 0.5))), len(qs) - 1
    i25, i75 = int(np.argmin(np.abs(qs - 0.25))), int(np.argmin(np.abs(qs - 0.75)))

    d = read_rd(cfg["data"]["source"], root / "data")
    # fixed Australian Eastern Standard Time (UTC+10) keeps 48 half-hours per day
    d["local"] = pd.to_datetime(d.Time).dt.tz_convert("Etc/GMT-10").dt.tz_localize(None)
    d = d.sort_values("local").reset_index(drop=True)
    d["Demand"] = d.Demand / 1000.0  # GW
    d["temp_persist"] = d.Temperature.shift(48)  # yesterday's temperature as a naive weather forecast
    R.scalar("n_obs", len(d), "{:,d}")
    R.scalar("first", d.local.iloc[0].strftime("%d %B %Y"), "{}")
    R.scalar("last", d.local.iloc[-1].strftime("%d %B %Y"), "{}")
    R.scalar("mean_demand", d.Demand.mean(), "{:.2f}")
    R.scalar("max_demand", d.Demand.max(), "{:.2f}")

    test = d.local >= pd.Timestamp(a["test_start"])
    F_act = P.features(d, "Temperature")
    F_per = P.features(d, "temp_persist")
    ok = F_act.notna().all(1) & F_per.notna().all(1)
    tr, te = ok & ~test, ok & test
    y_tr, y_te = d.Demand[tr].to_numpy(), d.Demand[te].to_numpy()
    R.scalar("n_train", int(tr.sum()), "{:,d}")
    R.scalar("n_test", int(te.sum()), "{:,d}")
    tmax_te = F_act.tmax[te].to_numpy()
    hot = tmax_te >= a["hot_day_max"]
    R.scalar("train_max_demand", float(d.Demand[~test].max()), "{:.2f}")
    R.scalar("train_max_temp", float(d.Temperature[~test].max()), "{:.1f}")
    R.scalar("test_max_demand", float(d.Demand[test].max()), "{:.2f}")
    R.scalar("n_hot_days", int(hot.sum() / 48), "{:d}")

    preds = {}
    with env.timer(timing, "fit_seconds"):
        # 1) seasonal naive (same half-hour last week) + empirical residual quantiles by period
        res = (d.Demand - F_act.lag_week)[tr]
        per = F_act.period
        qtab = res.groupby(per[tr]).quantile(list(qs)).unstack()
        preds["Seasonal naive + empirical"] = F_act.lag_week[te].to_numpy()[:, None] + qtab.loc[per[te]].to_numpy()
        # 2) linear quantile regression with splines; 3) LightGBM quantile; each with actual and persistence temperature
        for tname, F in [("actual", F_act), ("persistence", F_per)]:
            Xall = qr_design(F[ok])
            Xtr, Xte = Xall[tr[ok].to_numpy()], Xall[te[ok].to_numpy()]
            qf = np.column_stack([sm.QuantReg(y_tr, Xtr).fit(q=q, max_iter=2000).predict(Xte) for q in qs])
            preds[f"Quantile regression ({tname} temp.)"] = P.sort_quantiles(qf)
            qf = np.column_stack([lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=seed, **a["lightgbm"])
                                  .fit(F[tr][LGB_FEATS], y_tr).predict(F[te][LGB_FEATS]) for q in qs])
            preds[f"LightGBM quantile ({tname} temp.)"] = P.sort_quantiles(qf)

    rows, daily = [], {}
    day_te = d.local[te].dt.normalize().to_numpy()
    for m, qf in preds.items():
        pl = P.pinball(y_te, qf, qs)
        daily[m] = pd.Series(pl).groupby(day_te).mean()
        rows.append({"Model": m, "Quantile score": pl.mean(), "Quantile score (hot days)": pl[hot].mean(),
                     "MAE of median": np.mean(np.abs(y_te - qf[:, i50])),
                     "Coverage 50% (%)": 100 * P.coverage(y_te, qf[:, i25], qf[:, i75]),
                     "Coverage 90% (%)": 100 * P.coverage(y_te, qf[:, i05], qf[:, i95]),
                     "Coverage 90% hot (%)": 100 * P.coverage(y_te[hot], qf[hot, i05], qf[hot, i95]),
                     "Width 90% (GW)": np.mean(qf[:, i95] - qf[:, i05])})
    T = pd.DataFrame(rows)
    R.table("accuracy", T, f"Day-ahead probabilistic forecast accuracy for 2014 ({len(y_te):,} half-hours; {int(hot.sum()/48)} hot days)",
            {"Quantile score": "{:.4f}", "Quantile score (hot days)": "{:.4f}", "MAE of median": "{:.3f}",
             "Coverage 50% (%)": "{:.1f}", "Coverage 90% (%)": "{:.1f}", "Coverage 90% hot (%)": "{:.1f}", "Width 90% (GW)": "{:.3f}"},
            note=f"Quantile score: pinball loss in GW averaged over {len(qs)} quantile levels (0.05 to 0.95); lower is better. Hot days: daily maximum temperature at least {a['hot_day_max']} degrees C. 'Actual temp.' uses observed temperature (an oracle weather forecast); 'persistence temp.' uses the previous day's temperature.")
    t = T.set_index("Model")
    short = {"Seasonal naive + empirical": "snaive", "Quantile regression (actual temp.)": "qra", "Quantile regression (persistence temp.)": "qrp",
             "LightGBM quantile (actual temp.)": "gbma", "LightGBM quantile (persistence temp.)": "gbmp"}
    for m, s in short.items():
        R.scalar(f"qs_{s}", t.loc[m, "Quantile score"], "{:.4f}")
        R.scalar(f"qshot_{s}", t.loc[m, "Quantile score (hot days)"], "{:.4f}")
        R.scalar(f"mae_{s}", t.loc[m, "MAE of median"], "{:.3f}")
        R.scalar(f"cov_{s}", t.loc[m, "Coverage 90% (%)"], "{:.1f}")
        R.scalar(f"covhot_{s}", t.loc[m, "Coverage 90% hot (%)"], "{:.1f}")
        R.scalar(f"covfifty_{s}", t.loc[m, "Coverage 50% (%)"], "{:.1f}")
    # skill scores relative to seasonal naive, and paired day-level bootstrap
    for s in ["qra", "qrp", "gbma", "gbmp"]:
        R.scalar(f"skill_{s}", 100 * (1 - t.loc[[k for k, v in short.items() if v == s][0], "Quantile score"] / t.loc["Seasonal naive + empirical", "Quantile score"]), "{:.0f}")
    Dd = pd.DataFrame(daily)
    for nm, m1, m2 in [("d_gbma_qra", "LightGBM quantile (actual temp.)", "Quantile regression (actual temp.)"),
                       ("d_gbmp_qrp", "LightGBM quantile (persistence temp.)", "Quantile regression (persistence temp.)"),
                       ("d_gbmp_gbma", "LightGBM quantile (persistence temp.)", "LightGBM quantile (actual temp.)")]:
        v = (Dd[m1] - Dd[m2]).to_numpy()
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(a["n_boot"])]
        R.estimate(nm, {"estimate": v.mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.4f}")
    R.scalar("pct_weather_cost", 100 * (t.loc["LightGBM quantile (persistence temp.)", "Quantile score"] / t.loc["LightGBM quantile (actual temp.)", "Quantile score"] - 1), "{:.0f}")
    R.scalar("pct_weather_cost_hot", 100 * (t.loc["LightGBM quantile (persistence temp.)", "Quantile score (hot days)"] / t.loc["LightGBM quantile (actual temp.)", "Quantile score (hot days)"] - 1), "{:.0f}")

    # ---- reliability (calibration) table across quantile levels
    cal = pd.DataFrame({"Nominal": qs})
    for m in ["Seasonal naive + empirical", "Quantile regression (persistence temp.)", "LightGBM quantile (actual temp.)", "LightGBM quantile (persistence temp.)"]:
        cal[m] = [(y_te <= preds[m][:, j]).mean() for j in range(len(qs))]

    # ---- figures: (a) reliability diagram; (b) example hot week fan chart
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    for (m, c, mk) in [("Seasonal naive + empirical", plots.NEUTRAL, "s"), ("Quantile regression (persistence temp.)", plots.SERIES[2], "^"),
                       ("LightGBM quantile (actual temp.)", plots.SERIES[0], "o"), ("LightGBM quantile (persistence temp.)", plots.SERIES[1], "D")]:
        axs[0].plot(qs, cal[m], marker=mk, markersize=3, color=c, linewidth=1, label=m.replace(" quantile", "").replace("Quantile regression", "QR").replace("Seasonal naive + empirical", "Seasonal naive"))
    axs[0].plot([0, 1], [0, 1], color=plots.MUTED, linewidth=0.8, linestyle="--")
    axs[0].set_xlabel("Nominal quantile level")
    axs[0].set_ylabel("Observed frequency below quantile")
    axs[0].legend(fontsize=6, frameon=False, loc="upper left")
    lt = d.local[te].reset_index(drop=True)
    hd = pd.Series(tmax_te).groupby(day_te).max()
    peak_day = hd.idxmax()
    w = ((lt >= peak_day - pd.Timedelta(days=3)) & (lt < peak_day + pd.Timedelta(days=2))).to_numpy()
    qf = preds["LightGBM quantile (persistence temp.)"]
    axs[1].fill_between(lt[w], qf[w, i05], qf[w, i95], color=plots.SERIES[1], alpha=0.2, linewidth=0, label="90% interval (persistence temp.)")
    qf2 = preds["LightGBM quantile (actual temp.)"]
    axs[1].plot(lt[w], qf2[w, i50], color=plots.SERIES[0], linewidth=1, label="Median (actual temp.)")
    axs[1].plot(lt[w], y_te[w], color="black", linewidth=1, label="Observed")
    axs[1].set_ylabel("Demand (GW)")
    axs[1].tick_params(axis="x", labelrotation=30, labelsize=6.5)
    axs[1].legend(fontsize=6, frameon=False, loc="upper left")
    axs[1].set_ylim(top=axs[1].get_ylim()[1] * 1.18)
    fig.tight_layout()
    R.figure("calibration_heatwave", plots.save(fig, root / "reports/figures/calibration_heatwave"))
    R.scalar("peak_day", pd.Timestamp(peak_day).strftime("%d %B %Y"), "{}")
    R.scalar("peak_tmax", float(hd.max()), "{:.1f}")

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
