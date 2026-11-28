"""Simpson's paradox in Delta-variant case fatality by vaccination status (PHE technical briefing 20).

    python -m p014.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import strat


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = read_rd(cfg["data"]["source"], root / "data")
    d["age"] = d["age_group"].map({"under 50": "Under 50", "50 +": "50 and over"})
    T = strat.table(d, "age", "vaccine_status", "outcome", "vaccinated", "death")
    T = T.set_index("stratum").loc[["Under 50", "50 and over"]].reset_index()
    R.scalar("n_cases", len(d), "{:,}")
    R.scalar("n_deaths", int((d.outcome == "death").sum()), "{:,}")
    R.scalar("n_vax", int((d.vaccine_status == "vaccinated").sum()), "{:,}")
    R.scalar("n_unvax", int((d.vaccine_status == "unvaccinated").sum()), "{:,}")

    # ---- crude and stratified risks
    rows = []
    tot = pd.Series({"stratum": "All ages (crude)", "a": T.a.sum(), "n1": T.n1.sum(), "c": T.c.sum(), "n0": T.n0.sum()})
    for _, r in pd.concat([T, tot.to_frame().T], ignore_index=True).iterrows():
        rr, lo, hi = strat.rr(int(r.a), int(r.n1), int(r.c), int(r.n0))
        rows.append({"Age group": r.stratum, "Vaccinated: deaths / cases": f"{int(r.a):,} / {int(r.n1):,}",
                     "Risk (%)": 100 * r.a / r.n1, "Unvaccinated: deaths / cases": f"{int(r.c):,} / {int(r.n0):,}",
                     "Risk (%) ": 100 * r.c / r.n0, "Risk ratio": rr, "95% CI": f"{lo:.2f} to {hi:.2f}"})
        key = {"Under 50": "young", "50 and over": "old"}.get(r.stratum, "crude")
        R.estimate(f"rr_{key}", {"estimate": rr, "ci_low": lo, "ci_high": hi}, "{:.2f}")
        R.scalar(f"risk_vax_{key}", 100 * r.a / r.n1, "{:.3f}")
        R.scalar(f"risk_unvax_{key}", 100 * r.c / r.n0, "{:.3f}")
    R.table("risks", pd.DataFrame(rows), "Case fatality by age group and vaccination status, Delta variant cases in England",
            {"Risk (%)": "{:.3f}", "Risk (%) ": "{:.3f}", "Risk ratio": "{:.2f}"},
            note="Risk ratio: vaccinated vs unvaccinated; Katz log-scale 95% confidence intervals.")

    # composition
    pct_old_v = 100 * T.n1.iloc[1] / T.n1.sum()
    pct_old_u = 100 * T.n0.iloc[1] / T.n0.sum()
    R.scalar("pct_old_vax", pct_old_v, "{:.1f}")
    R.scalar("pct_old_unvax", pct_old_u, "{:.1f}")
    R.scalar("pct_vax_old", 100 * T.n1.iloc[1] / (T.n1.iloc[1] + T.n0.iloc[1]), "{:.0f}")
    R.scalar("pct_vax_young", 100 * T.n1.iloc[0] / (T.n1.iloc[0] + T.n0.iloc[0]), "{:.0f}")
    R.scalar("old_share_deaths", 100 * (T.a.iloc[1] + T.c.iloc[1]) / (T.a.sum() + T.c.sum()), "{:.0f}")

    # ---- adjusted summaries
    mh = strat.mantel_haenszel_rr(T)
    R.estimate("rr_mh", {"estimate": mh[0], "ci_low": mh[1], "ci_high": mh[2]}, "{:.2f}")
    q, p = strat.homogeneity(T)
    R.scalar("q_homog", q, "{:.1f}")
    R.scalar("p_homog", p, "{:.3f}" if p >= 0.001 else "{:.1e}")
    std_rows = []
    for name, wts in [("All cases", T.n1 + T.n0), ("Unvaccinated cases", T.n0), ("Vaccinated cases", T.n1)]:
        s = strat.standardised(T, wts.to_numpy())
        std_rows.append({"Standard population": name, "Vaccinated risk (%)": 100 * s["risk_exposed"],
                         "Unvaccinated risk (%)": 100 * s["risk_unexposed"], "Risk ratio": s["rr"], "95% CI": f"{s['lo']:.2f} to {s['hi']:.2f}"})
        key = {"All cases": "all", "Unvaccinated cases": "unvax", "Vaccinated cases": "vax"}[name]
        R.estimate(f"rr_std_{key}", {"estimate": s["rr"], "ci_low": s["lo"], "ci_high": s["hi"]}, "{:.2f}")
    R.table("standardised", pd.DataFrame(std_rows), "Age-standardised case fatality and risk ratios under three standard populations",
            {"Vaccinated risk (%)": "{:.3f}", "Unvaccinated risk (%)": "{:.3f}", "Risk ratio": "{:.2f}"},
            note="Direct standardisation over the two age groups; delta-method 95% confidence intervals on the log scale.")

    k = strat.kitagawa(T)
    R.scalar("diff_crude", 100 * k["crude"], "{:+.3f}")
    R.scalar("diff_rate", 100 * k["rate"], "{:+.3f}")
    R.scalar("diff_comp", 100 * k["composition"], "{:+.3f}")

    # logistic model with interaction (binomial GLM on the aggregated table)
    G = pd.DataFrame({"deaths": np.r_[T.a, T.c], "n": np.r_[T.n1, T.n0], "vax": np.r_[1, 1, 0, 0], "old": np.r_[0, 1, 0, 1]})
    X = sm.add_constant(G[["vax", "old"]].assign(vax_old=G.vax * G.old))
    m = sm.GLM(np.c_[G.deaths, G.n - G.deaths], X, family=sm.families.Binomial()).fit()
    R.scalar("or_vax_young", np.exp(m.params["vax"]), "{:.2f}")
    R.scalar("or_vax_old", np.exp(m.params["vax"] + m.params["vax_old"]), "{:.2f}")
    R.scalar("p_interaction", m.pvalues["vax_old"], "{:.3f}" if m.pvalues["vax_old"] >= 0.001 else "{:.1e}")
    m0 = sm.GLM(np.c_[G.deaths, G.n - G.deaths], sm.add_constant(G[["vax"]]), family=sm.families.Binomial()).fit()
    R.scalar("or_crude", np.exp(m0.params["vax"]), "{:.2f}")

    # ---- bias analysis: residual confounding by age inside the 50+ stratum
    slope = a["age_log_slope_per_year"]
    rr_old = strat.rr(*T.iloc[1][["a", "n1", "c", "n0"]].astype(int))
    brow = []
    for s in a["age_shifts"]:
        brow.append({"Vaccinated cases older by (years)": s, "Adjusted risk ratio, 50 and over": strat.age_shift_adjusted(rr_old[0], s, slope),
                     "Lower 95%": strat.age_shift_adjusted(rr_old[1], s, slope), "Upper 95%": strat.age_shift_adjusted(rr_old[2], s, slope)})
    B = pd.DataFrame(brow)
    R.table("bias", B, "Risk ratio in the 50-and-over stratum after correcting for residual confounding by age within the stratum",
            {"Vaccinated cases older by (years)": "{:d}", "Adjusted risk ratio, 50 and over": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"},
            note="Assumes log risk of death rises by 0.121 per year of age (Levin et al. 2020).")
    R.scalar("rr_old_shift_five", strat.age_shift_adjusted(rr_old[0], 5, slope), "{:.2f}")
    R.scalar("doubling_years", np.log(2) / slope, "{:.1f}")
    shift_null = -np.log(rr_old[2]) / slope  # older vaccinated would make the observed RR an overestimate; the reverse shift needed to reach 1
    R.scalar("shift_to_null_years", shift_null, "{:.1f}")
    R.scalar("evalue_old", strat.evalue(rr_old[0]), "{:.1f}")
    R.scalar("evalue_old_ci", strat.evalue(rr_old[2]), "{:.1f}")
    R.scalar("evalue_mh", strat.evalue(mh[0]), "{:.1f}")

    # ---- simulation: paradox with a uniform true protective effect
    with env.timer(timing, "simulation_seconds"):
        sims = np.array([strat.simulate_paradox(rng, n=268_000, p_old=(pct_old_u / 100, pct_old_v / 100),
                                                risk_young=T.c.iloc[0] / T.n0.iloc[0], risk_old=T.c.iloc[1] / T.n0.iloc[1], rr_true=0.5)
                         for _ in range(a["sim_reps"])])
    R.scalar("sim_reps", a["sim_reps"], "{:,}")
    R.scalar("sim_crude_median", np.median(sims[:, 0]), "{:.2f}")
    R.scalar("sim_pct_paradox", 100 * np.mean(sims[:, 0] > 1), "{:.0f}")
    # threshold: share of 50+ among vaccinated cases at which the crude RR crosses 1 (true RR 0.5)
    grid = np.linspace(pct_old_u / 100, 0.4, 200)
    p_y, p_o = T.c.iloc[0] / T.n0.iloc[0], T.c.iloc[1] / T.n0.iloc[1]
    unv = (1 - pct_old_u / 100) * p_y + pct_old_u / 100 * p_o
    crude_grid = ((1 - grid) * p_y * 0.5 + grid * p_o * 0.5) / unv
    R.scalar("threshold_pct_old", 100 * grid[np.argmax(crude_grid > 1)], "{:.1f}")

    # ---- figures
    fig, axes = plots.figure(6.4, 2.8, ncols=2)
    ax = axes[0]
    groups = ["Under 50", "50 and\nover", "All ages\n(crude)"]
    v = [100 * T.a.iloc[0] / T.n1.iloc[0], 100 * T.a.iloc[1] / T.n1.iloc[1], 100 * T.a.sum() / T.n1.sum()]
    u = [100 * T.c.iloc[0] / T.n0.iloc[0], 100 * T.c.iloc[1] / T.n0.iloc[1], 100 * T.c.sum() / T.n0.sum()]
    xs = np.arange(3)
    ax.bar(xs - 0.2, u, 0.38, color=plots.SERIES[1], label="Unvaccinated")
    ax.bar(xs + 0.2, v, 0.38, color=plots.SERIES[0], label="Vaccinated")
    ax.set_yscale("log")
    plots.log_axis(ax, "y")
    ax.set_xticks(xs, groups, fontsize=8)
    ax.set_ylabel("Case fatality (%)")
    ax.set_ylim(top=40)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    ax.set_title("A. Death risk among cases", loc="left", fontsize=9)
    ax = axes[1]
    ax.barh([0, 1], [pct_old_u, pct_old_v], color=[plots.SERIES[1], plots.SERIES[0]], height=0.55)
    for yv, val in enumerate([pct_old_u, pct_old_v]):
        ax.text(val + 0.5, yv, f"{val:.1f}%", va="center", fontsize=8, color=plots.INK)
    ax.set_yticks([0, 1], ["Unvaccinated", "Vaccinated"])
    ax.set_xlabel("Cases aged 50 and over (%)")
    ax.set_xlim(0, max(pct_old_v, pct_old_u) * 1.25)
    ax.set_title("B. Age composition of cases", loc="left", fontsize=9)
    fig.subplots_adjust(wspace=0.55)
    R.figure("paradox", plots.save(fig, root / "reports/figures/paradox"))

    fig, ax = plots.figure(5.0, 2.8)
    ax.fill_between(B.iloc[:, 0], B["Lower 95%"], B["Upper 95%"], color=plots.SEQ[0], linewidth=0)
    ax.plot(B.iloc[:, 0], B.iloc[:, 1], color=plots.SERIES[0], marker="o", markersize=4)
    ax.axhline(1, color=plots.MUTED, linewidth=0.8, linestyle="--")
    ax.set_yscale("log")
    plots.log_axis(ax, "y")
    ax.set_xlabel("Mean age difference, vaccinated minus unvaccinated cases aged 50+ (years)")
    ax.set_ylabel("Corrected risk ratio")
    R.figure("bias", plots.save(fig, root / "reports/figures/bias"))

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
