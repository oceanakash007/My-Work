"""Engel curves for food in Spanish households (1980 household budget survey).

    python -m p027.pipeline --config config.yaml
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
from statsmodels.nonparametric.smoothers_lowess import lowess

from dsr import env, plots, report
from dsr.fetch import read_rd
from . import engel as E


def run(config_path="config.yaml", project_dir="."):
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    raw = read_rd(cfg["data"]["source"], root / "data")
    d = E.prepare(raw)
    R.scalar("n_raw", len(raw), "{:,}")
    R.scalar("n", len(d), "{:,}")
    R.scalar("mean_share", 100 * d.wfood.mean(), "{:.1f}")
    q = d.totexp.quantile([0.1, 0.9])
    R.scalar("share_p10", 100 * d.wfood[d.totexp <= q[0.1]].mean(), "{:.0f}")
    R.scalar("share_p90", 100 * d.wfood[d.totexp >= q[0.9]].mean(), "{:.0f}")
    R.scalar("median_size", d["size"].median(), "{:.0f}")

    # ---- parametric models
    wl = E.working_leser(d)
    qd = E.working_leser(d, quadratic=True)
    rows = []
    for name, m in [("Working-Leser (linear in ln x)", wl), ("Quadratic in ln x", qd)]:
        for c in ["lnx", "lnx2", "lnsize", "age_10", "woman"]:
            if c in m.params:
                rows.append({"Model": name, "Term": {"lnx": "ln total expenditure", "lnx2": "(ln total expenditure)^2", "lnsize": "ln household size",
                                                     "age_10": "Age of head (per 10 years)", "woman": "Female head"}[c],
                             "Coefficient": m.params[c], "Lower 95%": m.conf_int().loc[c, 0], "Upper 95%": m.conf_int().loc[c, 1]})
        R.scalar(f"r2_{'wl' if m is wl else 'q'}", m.rsquared, "{:.3f}")
    T = pd.DataFrame(rows)
    R.table("coefficients", T, "Food budget share regressions (share as a proportion)",
            {"Coefficient": "{:.4f}", "Lower 95%": "{:.4f}", "Upper 95%": "{:.4f}"},
            note="ln total expenditure centred at its median. Both models also include town-size indicators. HC1 robust CIs.")
    ci = lambda m, c, s=1: {"estimate": s * m.params[c], "ci_low": s * m.conf_int().loc[c, 0], "ci_high": s * m.conf_int().loc[c, 1]}
    R.estimate("b_lnx", ci(wl, "lnx", 100), "{:.2f}")
    R.estimate("b_size", ci(wl, "lnsize", 100), "{:.2f}")
    R.estimate("b_lnx2", ci(qd, "lnx2", 100), "{:.2f}")
    R.estimate("b_age", ci(wl, "age_10", 100), "{:.2f}")
    R.estimate("b_woman", ci(wl, "woman", 100), "{:.2f}")
    R.scalar("p_quad", qd.pvalues["lnx2"], "{:.3f}" if qd.pvalues["lnx2"] >= 0.001 else "{:.1e}")

    # elasticities at expenditure quantiles (quadratic model)
    erow = []
    for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
        x = np.log(d.totexp.quantile(p)) - d.lnx.median()
        w_hat = qd.predict(pd.DataFrame([{**{c: 0.0 for c in qd.params.index}, "const": 1.0, "lnx": x, "lnx2": x ** 2,
                                          "lnsize": np.log(4), "town4": 1.0}]))[0]
        dw = qd.params["lnx"] + 2 * qd.params["lnx2"] * x
        erow.append({"Expenditure percentile": int(100 * p), "Predicted food share (%)": 100 * w_hat, "Expenditure elasticity of food": E.elasticity(np.array([w_hat]), np.array([dw]))[0]})
    EL = pd.DataFrame(erow)
    R.table("elasticities", EL, "Food share and expenditure elasticity along the expenditure distribution (quadratic model; household of four, age 50, male head, town size 4)",
            {"Predicted food share (%)": "{:.1f}", "Expenditure elasticity of food": "{:.2f}"})
    R.scalar("el_p10", EL.iloc[0, 2], "{:.2f}")
    R.scalar("el_p50", EL.iloc[2, 2], "{:.2f}")
    R.scalar("el_p90", EL.iloc[4, 2], "{:.2f}")
    # elasticity bootstrap at the median
    els = []
    for _ in range(a["n_boot"]):
        s = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
        m = E.working_leser(s)
        w_m = s.wfood.mean()
        els.append(1 + m.params["lnx"] / w_m)
    el_mean = 1 + wl.params["lnx"] / d.wfood.mean()
    R.estimate("el_wl", {"estimate": el_mean, "ci_low": np.percentile(els, 2.5), "ci_high": np.percentile(els, 97.5)}, "{:.2f}")

    # ---- semiparametric
    with env.timer(timing, "robinson_seconds"):
        rb, bpl, g = E.robinson(d, a["lowess_frac"])
    R.estimate("rob_size", {"estimate": 100 * bpl["lnsize"], "ci_low": 100 * (bpl["lnsize"] - 1.96 * rb.bse[0]), "ci_high": 100 * (bpl["lnsize"] + 1.96 * rb.bse[0])}, "{:.2f}")
    # how far is the nonparametric curve from the linear and quadratic fits (in share points) over the central 90%?
    lo, hi = d.lnx_c.quantile([0.05, 0.95])
    gg = g[(g[:, 0] >= lo) & (g[:, 0] <= hi)]
    zbar = (E.demog(d).to_numpy() @ bpl.to_numpy()).mean()
    lin = np.polyval(np.polyfit(gg[:, 0], gg[:, 1], 1), gg[:, 0])
    quad = np.polyval(np.polyfit(gg[:, 0], gg[:, 1], 2), gg[:, 0])
    R.scalar("np_dev_lin", 100 * np.max(np.abs(gg[:, 1] - lin)), "{:.1f}")
    R.scalar("np_dev_quad", 100 * np.max(np.abs(gg[:, 1] - quad)), "{:.1f}")

    # ---- Engel equivalence scales
    srow = []
    for n_ in [1, 2, 3, 4, 5, 6]:
        srow.append({"Household size": n_, "Engel scale (relative to 2 persons)": E.engel_scale(wl.params["lnx"], wl.params["lnsize"], n_, a["ref_size"]),
                     "Per-capita scale": n_ / a["ref_size"], "OECD-modified (all adults)": (1 + 0.5 * (n_ - 1)) / 1.5})
    SC = pd.DataFrame(srow)
    R.table("scales", SC, "Engel equivalence scales implied by the Working-Leser model, compared with per-capita and OECD-modified scales",
            {"Engel scale (relative to 2 persons)": "{:.2f}", "Per-capita scale": "{:.2f}", "OECD-modified (all adults)": "{:.2f}"},
            note="The OECD-modified column treats every additional member as an adult (0.5), an upper bound for that scale.")
    R.scalar("scale_four", SC.iloc[3, 1], "{:.2f}")
    R.scalar("scale_one", SC.iloc[0, 1], "{:.2f}")
    R.scalar("scale_elast", -wl.params["lnsize"] / wl.params["lnx"], "{:.2f}")

    # ---- figure
    fig, ax = plots.figure(5.8, 3.2)
    sub = d.sample(4000, random_state=seed)
    ax.scatter(np.exp(sub.lnx) / 1e3, 100 * sub.wfood, s=2, color=plots.NEUTRAL, alpha=0.3, zorder=1, rasterized=True)
    xs = np.linspace(d.lnx_c.quantile(0.01), d.lnx_c.quantile(0.99), 200)
    raw_np = lowess(d.wfood, d.lnx_c, frac=a["lowess_frac"], it=0)
    sel = (raw_np[:, 0] >= xs[0]) & (raw_np[:, 0] <= xs[-1])
    ax.plot(np.exp(raw_np[sel, 0] + d.lnx.median()) / 1e3, 100 * raw_np[sel, 1], color=plots.SERIES[0], linewidth=2, label="LOWESS (unadjusted)")
    lin_fit = np.polyval(np.polyfit(d.lnx_c, d.wfood, 1), xs)
    ax.plot(np.exp(xs + d.lnx.median()) / 1e3, 100 * lin_fit, color=plots.SERIES[1], linewidth=1.4, linestyle="--", label="Linear in ln x")
    ax.set_xscale("log")
    ticks = [200, 500, 1000, 2000, 5000]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Total household expenditure (thousand pesetas, log scale)")
    ax.set_ylabel("Food share of budget (%)")
    ax.set_xlim(np.exp(xs[0] + d.lnx.median()) / 1e3, np.exp(xs[-1] + d.lnx.median()) / 1e3)
    ax.legend(fontsize=7, frameon=False)
    R.figure("engel", plots.save(fig, root / "reports/figures/engel"))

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
