"""One-year-ahead GDP growth forecasts for countries, 1990-2017: country-by-country versus pooled models.

    python -m p032.pipeline --config config.yaml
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
import yaml

from dsr import env, plots, report, stats as S
from dsr.fetch import read_rd
from . import growth as G

MODELS = ["Random walk (last year)", "Country mean (expanding)", "Country AR(1)", "Pooled panel AR", "Pooled LightGBM", "Combination (mean of AR models and LightGBM)"]
KEYS = ["rw", "mean", "ar", "pooled", "gbm", "comb"]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = G.panel(raw, a["winsor"])
    R.scalar("n_entities", raw.Country.nunique(), "{:d}")
    R.scalar("n_countries", d.Country.nunique(), "{:d}")
    R.scalar("n_aggregates", raw.Country.nunique() - d.Country.nunique(), "{:d}")
    R.scalar("pct_winsor", 100 * ((d.g < a["winsor"][0]) | (d.g > a["winsor"][1])).mean() / d.g.notna().mean(), "{:.1f}")

    preds = []
    with env.timer(timing, "rolling_seconds"):
        for o in range(a["first_origin"], a["last_origin"] + 1):
            hist = d[(d.Year <= o) & d.g.notna()]
            test = d[(d.Year == o + 1) & d.g.notna() & d.lag1.notna()].copy()
            n_hist = hist.groupby("Country").size()
            test = test[test.Country.map(n_hist).fillna(0) >= a["min_history"]]
            if test.empty:
                continue
            out = test[["Country", "Year", "g"]].copy()
            out["Random walk (last year)"] = test.lag1.to_numpy()
            out["Country mean (expanding)"] = test.Country.map(hist.groupby("Country").g_w.mean()).to_numpy()
            ar = {}
            for c, h in hist.dropna(subset=["lag1"]).groupby("Country"):
                if len(h) >= 8:
                    X = np.column_stack([np.ones(len(h)), h.lag1])
                    ar[c] = np.linalg.lstsq(X, h.g_w, rcond=None)[0]
            out["Country AR(1)"] = [ar[c][0] + ar[c][1] * l if c in ar else np.nan for c, l in zip(test.Country, test.lag1)]
            tr = hist.dropna(subset=["lag1", "lag2", "world_l1"])
            cm = tr.groupby("Country").g_w.mean()
            Xp = lambda z: np.column_stack([np.ones(len(z)), z.lag1, z.lag2.fillna(z.lag1), z.world_l1, z.Country.map(cm).fillna(cm.mean())])
            bp = np.linalg.lstsq(Xp(tr), tr.g_w, rcond=None)[0]
            out["Pooled panel AR"] = Xp(test) @ bp
            trg = hist.dropna(subset=["lag1"])
            gbm = lgb.LGBMRegressor(random_state=seed, verbose=-1, **a["lightgbm"]).fit(trg[G.FEATS], trg.g_w)
            out["Pooled LightGBM"] = gbm.predict(test[G.FEATS])
            out["origin"] = o
            preds.append(out)
    P = pd.concat(preds, ignore_index=True)
    P["Country AR(1)"] = P["Country AR(1)"].fillna(P["Country mean (expanding)"])
    P[MODELS[-1]] = P[["Country AR(1)", "Pooled panel AR", "Pooled LightGBM"]].mean(axis=1)
    R.scalar("n_forecasts", len(P), "{:,}")
    R.scalar("n_fc_countries", P.Country.nunique(), "{:d}")
    R.scalar("first_target", int(P.Year.min()), "{:d}")
    R.scalar("last_target", int(P.Year.max()), "{:d}")

    years = P.Year.to_numpy()
    rows = []
    for m, k in zip(MODELS, KEYS):
        e = np.abs(P[m] - P.g).to_numpy()
        res = S.bootstrap(np.mean, e, n_boot=500, seed=seed, groups=years)
        rows.append({"Model": m, "MAE (pp)": res["estimate"], "Lower 95%": res["ci_low"], "Upper 95%": res["ci_high"],
                     "Median AE (pp)": float(np.median(e)), "RMSE (pp)": float(np.sqrt(np.mean(e ** 2)))})
        R.estimate(f"mae_{k}", res, "{:.2f}")
        R.scalar(f"mdae_{k}", float(np.median(e)), "{:.2f}")
    T = pd.DataFrame(rows)
    R.table("accuracy", T, f"One-year-ahead GDP growth forecast accuracy ({P.Country.nunique()} countries, {len(P):,} forecasts, {int(P.Year.min())}-{int(P.Year.max())})",
            {"MAE (pp)": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}", "Median AE (pp)": "{:.2f}", "RMSE (pp)": "{:.2f}"},
            note="Errors on actual (not winsorised) growth, in percentage points. Intervals: bootstrap over target years.")
    # DM tests vs country mean on yearly MAE
    yearly = P.assign(**{k: np.abs(P[m] - P.g) for m, k in zip(MODELS, KEYS)}).groupby("Year")[KEYS].mean()
    for k in ["rw", "ar", "pooled", "gbm", "comb"]:
        dm = S.diebold_mariano(yearly[k].to_numpy(), yearly["mean"].to_numpy(), h=1, power=1)
        R.scalar(f"dm_{k}", dm["statistic"], "{:.2f}")
        R.scalar(f"dm_p_{k}", dm["p_value"], "{:.3f}")
        d_ = (np.abs(P[MODELS[KEYS.index(k)]] - P.g) - np.abs(P[MODELS[1]] - P.g)).to_numpy()
        R.estimate(f"diff_{k}", S.bootstrap(np.mean, d_, n_boot=500, seed=seed, groups=years), "{:+.2f}")
    best = T.loc[T["MAE (pp)"].idxmin(), "Model"]
    R.scalar("best", best, "{}")

    # by volatility tercile (based on history before 1990)
    vol = d[d.Year < 1990].groupby("Country").g.std()
    P["vol"] = P.Country.map(vol)
    P["vt"] = pd.qcut(P.vol, 3, labels=["Low volatility", "Medium", "High volatility"])
    vrow = []
    for v in ["Low volatility", "Medium", "High volatility"]:
        s = P[P.vt == v]
        vrow.append({"Group": v, "Countries": s.Country.nunique(), **{m: np.mean(np.abs(s[m] - s.g)) for m in MODELS}})
    V = pd.DataFrame(vrow)
    R.table("by_volatility", V, "MAE (pp) by pre-1990 growth volatility tercile", {"Countries": "{:d}", **{m: "{:.2f}" for m in MODELS}})
    R.scalar("vol_low_comb", V.iloc[0][MODELS[-1]], "{:.2f}")
    R.scalar("vol_high_comb", V.iloc[2][MODELS[-1]], "{:.2f}")
    # crisis year
    cr = P[P.Year == 2009]
    R.scalar("mae_2009_comb", np.mean(np.abs(cr[MODELS[-1]] - cr.g)), "{:.2f}")
    R.scalar("mae_2009_mean", np.mean(np.abs(cr[MODELS[1]] - cr.g)), "{:.2f}")
    R.scalar("bias_2009", np.mean(cr[MODELS[-1]] - cr.g), "{:.2f}")

    # ---- figure
    fig, ax = plots.figure(6.0, 3.0)
    for m, c, mk in [(MODELS[0], plots.SERIES[1], "^"), (MODELS[1], plots.NEUTRAL, "s"), (MODELS[-1], plots.SERIES[0], "o")]:
        ax.plot(yearly.index, yearly[KEYS[MODELS.index(m)]], marker=mk, markersize=3, color=c, label=m)
    ax.set_xlabel("Target year")
    ax.set_ylabel("Mean absolute error (pp)")
    ax.legend(fontsize=7, frameon=False)
    R.figure("yearly", plots.save(fig, root / "reports/figures/yearly"))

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
