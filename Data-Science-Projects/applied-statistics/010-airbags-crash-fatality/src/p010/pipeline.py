"""Airbags and crash fatality: revisiting the 'Who wants airbags?' controversy.

    python -m p010.pipeline --config config.yaml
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

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import analysis as A


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    rng = env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = A.prepare(raw)
    R.scalar("n_raw", len(raw), "{:,}")
    R.scalar("n", len(d), "{:,}")
    R.scalar("n_deaths", int(d.dead.sum()), "{:,}")
    R.scalar("n_psu", d.psu.nunique(), "{:d}")
    R.scalar("deff", A.kish_deff(d.weight), "{:.1f}")
    R.scalar("weight_max_share", 100 * d.weight.max() / d.weight.sum(), "{:.2f}")

    # ---- descriptives by airbag, unweighted and weighted
    def summ(s):
        w = s.weight
        return [f"{len(s):,}", f"{s.dead.sum():,}", f"{100 * s.dead.mean():.2f}%", f"{100 * np.average(s.dead, weights=w):.2f}%",
                f"{100 * np.average(s.belted, weights=w):.1f}%", f"{100 * np.average(s.frontal, weights=w):.1f}%",
                f"{100 * np.average(s.speed.isin(['40-54', '55+']), weights=w):.1f}%", f"{np.average(s.vehyear, weights=w):.1f}"]
    R.table("table1", pd.DataFrame({
        "Characteristic": ["Occupants", "Deaths", "Death rate, unweighted", "Death rate, weighted", "Belted (weighted)",
                           "Frontal impact (weighted)", "Impact speed 40+ km/h (weighted)", "Vehicle model year, mean (weighted)"],
        "Airbag": summ(d[d.airbag == 1]), "No airbag": summ(d[d.airbag == 0])}),
        "Front-seat occupants of towed vehicles by airbag availability")
    for lab, msk in [("airbag", d.airbag == 1), ("none", d.airbag == 0)]:
        R.scalar(f"wrate_{lab}", 100 * np.average(d.dead[msk], weights=d.weight[msk]), "{:.2f}")
        R.scalar(f"urate_{lab}", 100 * d.dead[msk].mean(), "{:.2f}")

    # ---- progressive adjustment, weighted and unweighted
    rows = []
    for name, terms in A.ADJUSTMENTS.items():
        X = A.design(d, terms)
        fw = A.weighted_logit(d, X)
        fu = A.weighted_logit(d, X, weights=np.ones(len(d)))
        o, l, h = A.or_ci(fw)
        ou, lu, hu = A.or_ci(fu)
        rows.append({"Adjustment": name, "OR (survey-weighted)": o, "Lower 95%": l, "Upper 95%": h,
                     "OR (unweighted)": ou, "Lower 95% ": lu, "Upper 95% ": hu})
        key = ["crude", "belt", "speed", "frontal", "occ", "full"][list(A.ADJUSTMENTS).index(name)]
        R.estimate(f"or_w_{key}", {"estimate": o, "ci_low": l, "ci_high": h}, "{:.2f}")
        R.estimate(f"or_u_{key}", {"estimate": ou, "ci_low": lu, "ci_high": hu}, "{:.2f}")
    adj = pd.DataFrame(rows)
    R.table("adjustment", adj, "Odds ratio for death, airbag versus no airbag, under progressive adjustment",
            {c: "{:.2f}" for c in adj.columns[1:]},
            note="Logistic regression; survey weights are the NASS national inflation factors; standard errors clustered by primary sampling unit.")

    # ---- weight trimming sensitivity
    cap = d.weight.quantile(a["trim_quantile"])
    ft = A.weighted_logit(d, A.design(d, A.ADJUSTMENTS["+ vehicle model year"]), weights=d.weight.clip(upper=cap))
    R.estimate("or_trim", dict(zip(["estimate", "ci_low", "ci_high"], A.or_ci(ft))), "{:.2f}")

    # ---- effect modification by crash direction
    full_terms = A.ADJUSTMENTS["+ vehicle model year"]
    em = []
    for lab, msk in [("Frontal", d.frontal == 1), ("Non-frontal", d.frontal == 0)]:
        s = d[msk].reset_index(drop=True)
        f = A.weighted_logit(s, A.design(s, [t for t in full_terms if t != "frontal"]))
        o, l, h = A.or_ci(f)
        em.append({"Crash direction": lab, "Occupants": len(s), "Deaths": int(s.dead.sum()), "OR": o, "Lower 95%": l, "Upper 95%": h})
        R.estimate(f"or_{lab.lower().replace('-', '')}", {"estimate": o, "ci_low": l, "ci_high": h}, "{:.2f}")
    R.table("modification", pd.DataFrame(em), "Fully adjusted odds ratio for airbags by crash direction (survey-weighted)",
            {"OR": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"})

    # ---- collider demonstration: conditioning on deployment
    fd = A.weighted_logit(d, A.design(d, full_terms + ["deploy"]))
    R.estimate("or_given_deploy", dict(zip(["estimate", "ci_low", "ci_high"], A.or_ci(fd))), "{:.2f}")
    R.estimate("or_deploy_itself", dict(zip(["estimate", "ci_low", "ci_high"], A.or_ci(fd, "deploy"))), "{:.2f}")

    # ---- doubly robust risk difference with PSU bootstrap
    w = d.weight.to_numpy()
    dr = A.doubly_robust(d, w)
    psus = d.psu.unique()
    idx_by = d.groupby("psu").indices
    boots = []
    with env.timer(timing, "bootstrap_seconds"):
        for _ in range(a["n_boot"]):
            pick = rng.choice(psus, len(psus))
            idx = np.concatenate([idx_by[p] for p in pick])
            db = d.iloc[idx].reset_index(drop=True)
            try:
                r = A.doubly_robust(db, db.weight.to_numpy())
                boots.append((r["rd"], r["rr"]))
            except Exception:
                continue
    B = np.array(boots)
    R.estimate("dr_rd", {"estimate": 1000 * dr["rd"], "ci_low": 1000 * np.percentile(B[:, 0], 2.5),
                         "ci_high": 1000 * np.percentile(B[:, 0], 97.5)}, "{:.1f}")
    R.estimate("dr_rr", {"estimate": dr["rr"], "ci_low": np.percentile(B[:, 1], 2.5), "ci_high": np.percentile(B[:, 1], 97.5)}, "{:.2f}")
    R.scalar("dr_risk_airbag", 100 * dr["risk_airbag"], "{:.2f}")
    R.scalar("dr_risk_none", 100 * dr["risk_none"], "{:.2f}")
    R.scalar("e_value_point", A.e_value(dr["rr"]), "{:.2f}")
    hi_lim = np.percentile(B[:, 1], 97.5)
    R.scalar("e_value_ci", A.e_value(hi_lim) if hi_lim < 1 else 1.0, "{:.2f}")
    R.scalar("n_boot", len(B), "{:d}")
    R.scalar("ps_min", float(dr["ps"].min()), "{:.3f}")
    R.scalar("ps_max", float(dr["ps"].max()), "{:.3f}")

    R.scalar("ps_clipped_pct", 100 * dr["clipped"], "{:.1f}")

    # ---- overlap population: model years in which both airbag and non-airbag vehicles are common
    yrs = A.overlap_years(d)
    ov = d[d.vehyear.isin(yrs)].reset_index(drop=True)
    R.scalar("overlap_first", min(yrs), "{:d}")
    R.scalar("overlap_last", max(yrs), "{:d}")
    R.scalar("n_overlap", len(ov), "{:,}")
    R.scalar("deaths_overlap", int(ov.dead.sum()), "{:,}")
    fo = A.weighted_logit(ov, A.design(ov, full_terms))
    R.estimate("or_overlap", dict(zip(["estimate", "ci_low", "ci_high"], A.or_ci(fo))), "{:.2f}")
    dro = A.doubly_robust(ov, ov.weight.to_numpy())
    psus_o = ov.psu.unique()
    idx_o = ov.groupby("psu").indices
    bo = []
    for _ in range(a["n_boot"]):
        pick = rng.choice(psus_o, len(psus_o))
        db = ov.iloc[np.concatenate([idx_o[p_] for p_ in pick])].reset_index(drop=True)
        try:
            r = A.doubly_robust(db, db.weight.to_numpy())
            bo.append((r["rd"], r["rr"]))
        except Exception:
            continue
    BO = np.array(bo)
    R.estimate("dr_rr_overlap", {"estimate": dro["rr"], "ci_low": np.percentile(BO[:, 1], 2.5), "ci_high": np.percentile(BO[:, 1], 97.5)}, "{:.2f}")
    R.estimate("dr_rd_overlap", {"estimate": 1000 * dro["rd"], "ci_low": 1000 * np.percentile(BO[:, 0], 2.5),
                                 "ci_high": 1000 * np.percentile(BO[:, 0], 97.5)}, "{:.1f}")
    R.scalar("ps_clipped_overlap_pct", 100 * dro["clipped"], "{:.1f}")
    R.scalar("e_value_overlap", A.e_value(dro["rr"]), "{:.2f}")
    R.table("estimators", pd.DataFrame([
        {"Population": "All vehicles", "Estimator": "Logistic regression, full adjustment (OR)", **dict(zip(["Estimate", "Lower 95%", "Upper 95%"], A.or_ci(A.weighted_logit(d, A.design(d, full_terms)))))},
        {"Population": "All vehicles", "Estimator": "Doubly robust (risk ratio)", "Estimate": dr["rr"], "Lower 95%": np.percentile(B[:, 1], 2.5), "Upper 95%": np.percentile(B[:, 1], 97.5)},
        {"Population": f"Model years {min(yrs)}-{max(yrs)}", "Estimator": "Logistic regression, full adjustment (OR)", **dict(zip(["Estimate", "Lower 95%", "Upper 95%"], A.or_ci(fo)))},
        {"Population": f"Model years {min(yrs)}-{max(yrs)}", "Estimator": "Doubly robust (risk ratio)", "Estimate": dro["rr"], "Lower 95%": np.percentile(BO[:, 1], 2.5), "Upper 95%": np.percentile(BO[:, 1], 97.5)},
    ]), "Estimates in all vehicles and in the overlap population of model years where both groups are common",
        {"Estimate": "{:.2f}", "Lower 95%": "{:.2f}", "Upper 95%": "{:.2f}"},
        note=f"Propensity scores outside [0.01, 0.99]: {100 * dr['clipped']:.1f}% of occupants overall, {100 * dro['clipped']:.1f}% in the overlap population. "
             f"Doubly robust intervals from PSU-cluster bootstrap ({len(B)} and {len(BO)} resamples).")

    # ---- figures
    fig, ax = plots.figure(6.4, 3.2)
    labels = list(adj.Adjustment)
    y = np.arange(len(labels))[::-1]
    for off, col, (o, l, h), name in [(0.12, plots.SERIES[0], ("OR (survey-weighted)", "Lower 95%", "Upper 95%"), "Survey-weighted"),
                                      (-0.12, plots.SERIES[1], ("OR (unweighted)", "Lower 95% ", "Upper 95% "), "Unweighted")]:
        ax.errorbar(adj[o], y + off, xerr=[adj[o] - adj[l], adj[h] - adj[o]], fmt="o", color=col, ecolor=col,
                    markersize=4, capsize=2, elinewidth=0.9, label=name)
    ax.axvline(1, color=plots.MUTED, linestyle=":", linewidth=0.9)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", colors=plots.INK)
    plots.log_axis(ax, "x")
    ax.set_xlabel("Odds ratio for death, airbag vs none (95% CI), log scale")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    R.figure("adjustment", plots.save(fig, root / "reports/figures/adjustment"))

    fig, ax = plots.figure(5.8, 3.0)
    ty = d.groupby("vehyear").apply(lambda s: pd.Series({"airbag": np.average(s.airbag, weights=s.weight),
                                                          "n": len(s)}), include_groups=False)
    ty = ty[ty.n >= 50]
    ax.plot(ty.index, 100 * ty.airbag, "o-", color=plots.SERIES[0], markersize=3)
    ax.set_xlabel("Vehicle model year")
    ax.set_ylabel("Occupants with an airbag (%, weighted)")
    R.figure("airbag_by_year", plots.save(fig, root / "reports/figures/airbag_by_year"))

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
