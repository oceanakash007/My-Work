"""Hidden Markov regimes in weekly Dow Jones returns, 1885-2023.

    python -m p034.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import hmm


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["date"] = pd.to_datetime(d.date)
    w = d.set_index("date").value.resample("W-FRI").last().dropna()
    r = 100 * np.log(w).diff().dropna()
    x = r.to_numpy()
    R.scalar("n_weeks", len(r), "{:,}")
    R.scalar("first", str(r.index[0].date()), "{}")
    R.scalar("last", str(r.index[-1].date()), "{}")
    R.scalar("mean_w", x.mean(), "{:.3f}")
    R.scalar("sd_w", x.std(), "{:.2f}")
    R.scalar("kurt", stats.kurtosis(x), "{:.1f}")

    tr = r.index <= a["train_end"]
    xtr, xte = x[tr], x[~tr]
    R.scalar("n_train", int(tr.sum()), "{:,}")
    R.scalar("n_test", int((~tr).sum()), "{:,}")

    rows, fits = [], {}
    with env.timer(timing, "em_seconds"):
        for K in a["states"]:
            m_full = hmm.fit(x, K, rng, n_starts=a["n_starts"] if K > 1 else 1, max_iter=a["max_iter"])
            m_tr = hmm.fit(xtr, K, rng, n_starts=a["n_starts"] if K > 1 else 1, max_iter=a["max_iter"])
            pl = hmm.predictive_loglik(xte, m_tr, xtr)
            fits[K] = (m_full, m_tr, pl)
            rows.append({"States": K, "Parameters": m_full["n_params"], "Log-likelihood (full)": m_full["ll"], "BIC (full)": m_full["bic"],
                         "Out-of-sample log score per week": pl.mean()})
            print(K, f"{time.time() - t0:.0f}s", flush=True)
    # i.i.d. Student t benchmark
    nu, loc, sc = stats.t.fit(xtr)
    lt = stats.t.logpdf(xte, nu, loc, sc)
    rows.append({"States": "i.i.d. Student t", "Parameters": 3, "Log-likelihood (full)": stats.t.logpdf(x, *stats.t.fit(x)).sum(),
                 "BIC (full)": -2 * stats.t.logpdf(x, *stats.t.fit(x)).sum() + 3 * np.log(len(x)), "Out-of-sample log score per week": lt.mean()})
    T = pd.DataFrame(rows)
    R.table("selection", T, f"Model comparison: Gaussian HMMs with 1-4 states (full sample) and out-of-sample predictive log score ({r.index[tr][-1].year + 1}-{r.index[-1].year}, trained to {r.index[tr][-1].year})",
            {"States": lambda v: v if isinstance(v, str) else f"{v:d}", "Parameters": "{:d}", "Log-likelihood (full)": "{:,.0f}", "BIC (full)": "{:,.0f}",
             "Out-of-sample log score per week": "{:.4f}"})
    num = T[T.States.apply(lambda v: not isinstance(v, str))]
    kb = int(num.loc[num["BIC (full)"].idxmin(), "States"])
    ko = int(num.loc[num["Out-of-sample log score per week"].idxmax(), "States"])
    R.scalar("k_bic", kb, "{:d}")
    R.scalar("k_oos", ko, "{:d}")
    for K in a["states"]:
        R.scalar(f"oos_{K}", fits[K][2].mean(), "{:.4f}")
    R.scalar("oos_t", lt.mean(), "{:.4f}")
    # paired test: best HMM vs i.i.d. t and vs 1-state
    for K, lab in [(ko, "best")]:
        dlt = fits[K][2] - lt
        R.scalar("gain_vs_t", dlt.mean(), "{:.4f}")
        R.scalar("gain_vs_t_z", dlt.mean() / (dlt.std() / np.sqrt(len(dlt))), "{:.1f}")
        d1 = fits[K][2] - fits[1][2]
        R.scalar("gain_vs_1", d1.mean(), "{:.4f}")

    # ---- describe the 3-state (or BIC-chosen) model on the full sample
    K = 3 if 3 in fits else kb
    m = fits[K][0]
    path = hmm.viterbi(x, m)
    names = ["Calm", "Normal", "Turbulent"] if K == 3 else [f"State {i + 1}" for i in range(K)]
    srow = []
    for k in range(K):
        stay = m["A"][k, k]
        srow.append({"Regime": names[k], "Mean weekly return (%)": m["mu"][k], "SD (%)": m["sd"][k], "Annualised volatility (%)": m["sd"][k] * np.sqrt(52),
                     "P(stay)": stay, "Expected duration (weeks)": 1 / (1 - stay), "Share of weeks (Viterbi)": np.mean(path == k)})
        R.scalar(f"mu_{k}", m["mu"][k], "{:.2f}")
        R.scalar(f"vol_{k}", m["sd"][k] * np.sqrt(52), "{:.0f}")
        R.scalar(f"dur_{k}", 1 / (1 - stay), "{:.0f}")
        R.scalar(f"share_{k}", 100 * np.mean(path == k), "{:.0f}")
    S = pd.DataFrame(srow)
    R.table("regimes", S, f"Parameters of the {K}-state model (full sample)",
            {"Mean weekly return (%)": "{:.3f}", "SD (%)": "{:.2f}", "Annualised volatility (%)": "{:.0f}", "P(stay)": "{:.3f}",
             "Expected duration (weeks)": "{:.0f}", "Share of weeks (Viterbi)": lambda v: f"{100 * v:.0f}%"})
    # share turbulent by decade
    dec = pd.Series(path == K - 1, index=r.index).groupby((r.index.year // 10) * 10).mean()
    R.scalar("turb_1930s", 100 * dec.get(1930, np.nan), "{:.0f}")
    R.scalar("turb_1950s", 100 * dec.get(1950, np.nan), "{:.0f}")
    R.scalar("turb_2000s", 100 * dec.get(2000, np.nan), "{:.0f}")
    R.scalar("turb_peak_decade", f"{int(dec.idxmax())}s", "{}")

    # ---- figure
    fig, axes = plots.figure(6.8, 3.6, nrows=2)
    ax = axes[0]
    ax.plot(w.index, w.values, color=plots.INK, linewidth=0.6)
    ax.set_yscale("log")
    plots.log_axis(ax, "y")
    ax.set_ylabel("DJIA (log scale)")
    cols = [plots.SEQ[0], plots.NEUTRAL, plots.SERIES[1]] if K == 3 else plots.SERIES[:K]
    ax2 = axes[1]
    for k in range(K):
        ax2.fill_between(r.index, 0, (path == k).astype(float), step="mid", color=cols[k], linewidth=0, label=names[k])
    ax2.set_yticks([])
    ax2.set_ylabel("Regime")
    h, l = ax2.get_legend_handles_labels()
    ax.legend(h, l, fontsize=7, frameon=False, ncol=K, loc="upper left", title="Viterbi regime (lower panel)", title_fontsize=7)
    R.figure("regimes", plots.save(fig, root / "reports/figures/regimes"))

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
