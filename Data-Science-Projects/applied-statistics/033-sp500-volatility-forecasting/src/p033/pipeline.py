"""Out-of-sample volatility and 1-day Value-at-Risk for the S&P 500, 1990-2018.

    python -m p033.pipeline --config config.yaml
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
from arch import arch_model
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import var as V

MODELS = ["Historical simulation (500 days)", "EWMA (RiskMetrics, normal)", "GARCH(1,1), Student t", "GJR-GARCH(1,1), Student t", "HAR on range, filtered HS"]
KEYS = ["hs", "ewma", "garch", "gjr", "har"]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["Date"] = pd.to_datetime(d.Date)
    d = d.sort_values("Date").reset_index(drop=True)
    d["r"] = 100 * np.log(d.Close).diff()
    d = d.dropna(subset=["r"]).reset_index(drop=True)
    d["pk"] = np.where(d.High > d.Low, V.parkinson(d.High, d.Low), np.nan)
    r = d.r.to_numpy()
    test_idx = np.flatnonzero(d.Date >= a["test_start"])
    R.scalar("n_days", len(d), "{:,}")
    R.scalar("n_test", len(test_idx), "{:,}")
    R.scalar("first_test", str(d.Date.iloc[test_idx[0]].date()), "{}")
    R.scalar("last_test", str(d.Date.iloc[test_idx[-1]].date()), "{}")
    R.scalar("ann_vol", np.std(r) * np.sqrt(252), "{:.1f}")
    R.scalar("kurt", stats.kurtosis(r), "{:.1f}")
    R.scalar("min_ret", r.min(), "{:.1f}")
    R.scalar("min_ret_date", str(d.Date.iloc[np.argmin(r)].date()), "{}")

    alphas = a["alphas"]
    var = {k: {al: np.full(len(d), np.nan) for al in alphas} for k in KEYS}
    sig2 = {k: np.full(len(d), np.nan) for k in KEYS}

    # historical simulation
    for t in test_idx:
        w = r[t - a["hs_window"]:t]
        for al in alphas:
            var["hs"][al][t] = np.quantile(w, al)
        sig2["hs"][t] = np.var(w)
    # EWMA
    s2 = V.ewma_variance(r, a["ewma_lambda"], np.var(r[:250]))
    sig2["ewma"] = s2
    for al in alphas:
        var["ewma"][al] = np.sqrt(s2) * stats.norm.ppf(al)

    # GARCH / GJR with periodic re-estimation
    blocks = [test_idx[i:i + a["refit_every"]] for i in range(0, len(test_idx), a["refit_every"])]
    params_log = []
    with env.timer(timing, "garch_seconds"):
        for key, o in [("garch", 0), ("gjr", 1)]:
            for b in blocks:
                est = arch_model(r[:b[0]], mean="Constant", vol="GARCH", p=1, o=o, q=1, dist="t").fit(disp="off")
                full = arch_model(r[:b[-1] + 1], mean="Constant", vol="GARCH", p=1, o=o, q=1, dist="t")
                fx = full.fix(est.params)
                cv = fx.conditional_volatility[b]
                nu = est.params["nu"]
                mu = est.params["mu"]
                sig2[key][b] = cv ** 2
                for al in alphas:
                    var[key][al][b] = mu + cv * stats.t.ppf(al, nu) * np.sqrt((nu - 2) / nu)
                params_log.append({"model": key, "start": b[0], **est.params.to_dict()})
    PL = pd.DataFrame(params_log)
    R.scalar("garch_persist", float((PL[PL.model == "garch"]["alpha[1]"] + PL[PL.model == "garch"]["beta[1]"]).median()), "{:.3f}")
    R.scalar("gjr_gamma", float(PL[PL.model == "gjr"]["gamma[1]"].median()), "{:.3f}")
    R.scalar("gjr_alpha", float(PL[PL.model == "gjr"]["alpha[1]"].median()), "{:.3f}")
    R.scalar("nu_median", float(PL[PL.model == "garch"]["nu"].median()), "{:.1f}")

    # HAR on Parkinson range, scaled to return variance, with filtered historical simulation quantiles
    X = V.har_design(d.pk)
    lpk = np.log(d.pk.clip(lower=1e-6))
    for b in blocks:
        tr = np.arange(0, b[0])
        ok = tr[(X.iloc[tr].notna().all(axis=1) & lpk.iloc[tr].notna()).to_numpy()]
        Z = sm.add_constant(X.iloc[ok])
        m = sm.OLS(lpk.iloc[ok], Z).fit()
        resid_var = m.mse_resid
        pred_tr = np.exp(m.predict(Z) + resid_var / 2)
        c = np.mean(r[ok] ** 2) / np.mean(pred_tr)
        zst = r[ok] / np.sqrt(c * pred_tr)
        Xb = sm.add_constant(X.iloc[b].ffill(), has_constant="add")
        s2b = c * np.exp(m.predict(Xb) + resid_var / 2)
        sig2["har"][b] = s2b
        for al in alphas:
            var["har"][al][b] = np.sqrt(s2b) * np.quantile(zst[-2500:], al)

    # ---- evaluation
    rt = r[test_idx]
    rows = []
    for k, name in zip(KEYS, MODELS):
        row = {"Model": name}
        for al in alphas:
            q = var[k][al][test_idx]
            hits = rt < q
            lr_k, p_k = V.kupiec(hits, al)
            lr_c, p_c = V.christoffersen(hits)
            tag = f"{int(100 * (1 - al))}"
            row[f"Violations {tag}% (%)"] = 100 * hits.mean()
            row[f"Kupiec p {tag}%"] = p_k
            row[f"Christoffersen p {tag}%"] = p_c
            row[f"Tick loss {tag}% (x1000)"] = 1000 * V.tick_loss(rt, q, al)
            R.scalar(f"viol_{k}_{tag}", 100 * hits.mean(), "{:.2f}")
            R.scalar(f"pk_{k}_{tag}", p_k, "{:.3f}")
            R.scalar(f"pc_{k}_{tag}", p_c, "{:.3f}")
            R.scalar(f"tick_{k}_{tag}", 1000 * V.tick_loss(rt, q, al), "{:.2f}")
        row["QLIKE"] = V.qlike(rt ** 2, sig2[k][test_idx])
        R.scalar(f"qlike_{k}", row["QLIKE"], "{:.3f}")
        rows.append(row)
    T = pd.DataFrame(rows)
    T99 = T[["Model", "Violations 99% (%)", "Kupiec p 99%", "Christoffersen p 99%", "Tick loss 99% (x1000)", "QLIKE"]]
    T95 = T[["Model", "Violations 95% (%)", "Kupiec p 95%", "Christoffersen p 95%", "Tick loss 95% (x1000)"]]
    R.table("var99", T99, f"Backtest of one-day 99% VaR, {d.Date.iloc[test_idx[0]].year}-{d.Date.iloc[test_idx[-1]].year} ({len(test_idx):,} days; expected violation rate 1%)",
            {"Violations 99% (%)": "{:.2f}", "Kupiec p 99%": "{:.3f}", "Christoffersen p 99%": "{:.3f}", "Tick loss 99% (x1000)": "{:.2f}", "QLIKE": "{:.3f}"},
            note="Kupiec: unconditional coverage; Christoffersen: independence of violations. Tick loss: quantile score (lower is better). QLIKE: variance forecast loss against squared returns.")
    R.table("var95", T95, "Backtest of one-day 95% VaR (expected violation rate 5%)",
            {"Violations 95% (%)": "{:.2f}", "Kupiec p 95%": "{:.3f}", "Christoffersen p 95%": "{:.3f}", "Tick loss 95% (x1000)": "{:.2f}"})
    R.scalar("best_tick99", T.loc[T["Tick loss 99% (x1000)"].idxmin(), "Model"], "{}")
    R.scalar("best_qlike", T.loc[T["QLIKE"].idxmin(), "Model"], "{}")

    # 2008 crisis
    crisis = (d.Date.iloc[test_idx] >= "2008-09-01").to_numpy() & (d.Date.iloc[test_idx] <= "2009-03-31").to_numpy()
    for k in KEYS:
        R.scalar(f"crisis_viol_{k}", 100 * np.mean(rt[crisis] < var[k][0.01][test_idx][crisis]), "{:.1f}")
    R.scalar("n_crisis", int(crisis.sum()), "{:d}")

    # ---- figure
    fig, ax = plots.figure(6.6, 3.0)
    dt = d.Date.iloc[test_idx]
    ax.plot(dt, rt, color=plots.NEUTRAL, linewidth=0.4, alpha=0.7, label="Daily return (%)")
    ax.plot(dt, var["hs"][0.01][test_idx], color=plots.SERIES[1], linewidth=0.9, label=MODELS[0])
    ax.plot(dt, var["gjr"][0.01][test_idx], color=plots.SERIES[0], linewidth=0.9, label=MODELS[3])
    viol = rt < var["gjr"][0.01][test_idx]
    ax.scatter(dt[viol], rt[viol], s=6, color=plots.SERIES[0], zorder=3)
    ax.set_ylabel("Percent")
    ax.set_ylim(-11, 8)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    R.figure("var", plots.save(fig, root / "reports/figures/var"))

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
