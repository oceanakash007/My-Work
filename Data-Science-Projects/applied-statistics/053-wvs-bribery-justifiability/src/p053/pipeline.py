"""Ranking countries on an information-poor 1-10 scale: bribe-taking justifiability in the WVS.

    python -m p053.pipeline --config config.yaml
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
from scipy import stats

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import ordinal as O

K = 10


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
    x = d.dropna(subset=["f117", "country"]).copy()
    x["y"] = x.f117.astype(int)
    R.scalar("n_resp", len(x), "{:,d}")
    R.scalar("n_countries", x.country.nunique(), "{:d}")
    R.scalar("n_waves", x.s002.nunique(), "{:d}")
    R.scalar("n_cw", x.groupby(["country", "s002"]).ngroups, "{:d}")
    R.scalar("year_min", int(x.s020.min()), "{:d}")
    R.scalar("year_max", int(x.s020.max()), "{:d}")
    dist = x.y.value_counts(normalize=True).sort_index()
    R.scalar("pct_one", 100 * dist[1], "{:.0f}")
    R.scalar("pct_five", 100 * dist[5], "{:.1f}")
    R.scalar("pct_four", 100 * dist[4], "{:.1f}")
    R.scalar("pct_six", 100 * dist[6], "{:.1f}")
    R.scalar("pct_ten", 100 * dist[10], "{:.1f}")
    R.scalar("pct_nine", 100 * dist[9], "{:.1f}")

    # ---- country-wave summaries
    S = x.groupby(["country", "s002", "s020"]).y.agg(mean="mean", median="median", any=lambda v: (v > 1).mean(),
                                                  high=lambda v: (v >= 6).mean(), n="size").reset_index()
    R.scalar("pct_cw_median_one", 100 * (S["median"] == 1).mean(), "{:.0f}")
    R.scalar("any_min", 100 * S["any"].min(), "{:.0f}")
    R.scalar("any_max", 100 * S["any"].max(), "{:.0f}")
    R.scalar("rho_mean_any", stats.spearmanr(S["mean"], S["any"])[0], "{:.2f}")
    R.scalar("rho_mean_high", stats.spearmanr(S["mean"], S["high"])[0], "{:.2f}")
    R.scalar("rho_any_high", stats.spearmanr(S["any"], S["high"])[0], "{:.2f}")

    # ---- latest wave per country: stochastic dominance and rescoring reversals
    last = S.sort_values("s020").groupby("country").tail(1)
    xl = x.merge(last[["country", "s002"]], on=["country", "s002"])
    labs, n, F = O.cdf_table(xl.y.to_numpy(), xl.country.to_numpy(), K)
    D = O.dominance(F, n, a["z"])
    G = len(labs)
    iu = np.triu_indices(G, 1)
    n_pairs = len(iu[0])
    ordered = D[iu] != 0
    R.scalar("n_pairs", n_pairs, "{:,d}")
    R.scalar("pct_dom", 100 * ordered.mean(), "{:.0f}")
    m = np.array([xl.y[xl.country == g].mean() for g in labs])
    se = np.array([xl.y[xl.country == g].std() / np.sqrt(k) for g, k in zip(labs, n)])
    zt = (m[iu[0]] - m[iu[1]]) / np.sqrt(se[iu[0]] ** 2 + se[iu[1]] ** 2)
    mean_sig = np.abs(zt) > a["z"]
    R.scalar("pct_mean_sig", 100 * mean_sig.mean(), "{:.0f}")
    R.scalar("pct_meansig_not_dom", 100 * (mean_sig & ~ordered).sum() / mean_sig.sum(), "{:.0f}")
    lo = O.means_under_power(xl.y.to_numpy().astype(float), xl.country.to_numpy(), labs, a["powers"][0], K)
    hi = O.means_under_power(xl.y.to_numpy().astype(float), xl.country.to_numpy(), labs, a["powers"][1], K)
    flip = np.sign(lo[iu[0]] - lo[iu[1]]) != np.sign(hi[iu[0]] - hi[iu[1]])
    R.scalar("pct_flip", 100 * flip.mean(), "{:.0f}")
    R.scalar("pct_flip_dom", 100 * (flip & ordered).sum() / max(ordered.sum(), 1), "{:.1f}")
    Fd = F[iu[0]] - F[iu[1]]
    exact = np.all(Fd <= 0, axis=1) | np.all(Fd >= 0, axis=1)
    R.scalar("pct_exact_dom", 100 * exact.mean(), "{:.0f}")
    R.scalar("n_flip_exact", int((flip & exact).sum()), "{:d}")
    R.scalar("pct_flip_nonexact", 100 * (flip & ~exact).sum() / max((~exact).sum(), 1), "{:.0f}")
    R.scalar("pct_flip_nondom", 100 * (flip & ~ordered).sum() / max((~ordered).sum(), 1), "{:.0f}")
    rk = lambda v: stats.rankdata(-v)
    r_lin, r_lo, r_hi = rk(m), rk(lo), rk(hi)
    R.scalar("rho_lo_hi", stats.spearmanr(lo, hi)[0], "{:.2f}")
    R.scalar("max_rank_shift", int(np.max(np.abs(r_lo - r_hi))), "{:d}")
    shift_country = labs[int(np.argmax(np.abs(r_lo - r_hi)))]
    R.scalar("max_shift_country", shift_country, "{}")
    R.scalar("max_shift_lo", int(r_lo[labs == shift_country][0]), "{:d}")
    R.scalar("max_shift_hi", int(r_hi[labs == shift_country][0]), "{:d}")
    R.scalar("n_latest", G, "{:d}")
    # countries robustly at top/bottom: dominated by none / dominating none
    wins = (D == 1).sum(1)
    losses = (D == -1).sum(1)
    tab = pd.DataFrame({"Country": labs, "Mean (1-10)": m, "Any justification (%)": [100 * (1 - f[0]) for f in F],
                        "Justifiable 6-10 (%)": [100 * (1 - f[4]) for f in F], "Rank by mean": r_lin.astype(int),
                        "Rank, concave rescoring": r_lo.astype(int), "Rank, convex rescoring": r_hi.astype(int),
                        "Robustly above (countries)": wins, "Robustly below (countries)": losses})
    top = tab.sort_values("Rank by mean").head(10)
    R.table("top", top, f"The ten countries with the highest mean justifiability of bribe-taking at their latest survey ({G} countries)",
            {"Mean (1-10)": "{:.2f}", "Any justification (%)": "{:.0f}", "Justifiable 6-10 (%)": "{:.0f}"} | {c: "{:d}" for c in tab.columns if "Rank" in c or "Robustly" in c},
            note=f"Concave and convex rescorings: ((y-1)/9)^p with p = {a['powers'][0]} and {a['powers'][1]}, both monotone in y. 'Robustly above/below': number of countries this country first-order stochastically dominates / is dominated by, allowing for sampling error.")

    # ---- wave-to-wave changes within countries: do mean and share-any agree in sign?
    ch = []
    for c, g in S.sort_values("s020").groupby("country"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            dm = g["mean"][i] - g["mean"][i - 1]
            da = g["any"][i] - g["any"][i - 1]
            dh = g["high"][i] - g["high"][i - 1]
            ch.append({"dm": dm, "da": da, "dh": dh})
    C = pd.DataFrame(ch)
    R.scalar("n_changes", len(C), "{:d}")
    R.scalar("pct_change_disagree", 100 * (np.sign(C.da) != np.sign(C.dh)).mean(), "{:.0f}")
    R.scalar("pct_change_disagree_mean_any", 100 * (np.sign(C.dm) != np.sign(C.da)).mean(), "{:.0f}")

    summ = pd.DataFrame([
        {"Question": "Country-waves whose median answer is 1 (never justifiable)", "Value": f"{100 * (S['median'] == 1).mean():.0f}%"},
        {"Question": "Country pairs (latest wave) ordered by first-order stochastic dominance", "Value": f"{100 * ordered.mean():.0f}%"},
        {"Question": "Pairs with significantly different means but no dominance", "Value": f"{100 * (mean_sig & ~ordered).sum() / mean_sig.sum():.0f}% of significant pairs"},
        {"Question": "Pairs whose mean order flips between concave and convex rescoring", "Value": f"{100 * flip.mean():.0f}%"},
        {"Question": "Wave-to-wave changes where 'any' and '6-10' shares move in opposite directions", "Value": f"{100 * (np.sign(C.da) != np.sign(C.dh)).mean():.0f}%"}])
    R.table("robustness", summ, "How robust are comparisons on the 1-10 justifiability scale?", {})

    # ---- figures
    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].bar(dist.index, 100 * dist.values, color=plots.SERIES[0], width=0.75)
    axs[0].set_yscale("log")
    axs[0].set_xticks(range(1, 11))
    axs[0].set_xlabel("Justifiability of bribe-taking (1 never, 10 always)", fontsize=8)
    axs[0].set_ylabel("Respondents (%, log scale)")
    axs[1].scatter(r_lo, r_hi, s=10, color=np.where(wins + losses > 0.5 * G, plots.SERIES[0], plots.SERIES[1]))
    axs[1].plot([1, G], [1, G], color=plots.MUTED, linewidth=0.8, linestyle="--")
    axs[1].set_xlabel(f"Rank under concave rescoring (p = {a['powers'][0]})", fontsize=8)
    axs[1].set_ylabel(f"Rank under convex rescoring (p = {a['powers'][1]:g})", fontsize=8)
    fig.tight_layout()
    R.figure("dist_ranks", plots.save(fig, root / "reports/figures/dist_ranks"))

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
