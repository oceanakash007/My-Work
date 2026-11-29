"""Wildlife strikes on US aircraft (1990-1999): what predicts flight disruption?

    python -m p075.pipeline --config config.yaml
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
import statsmodels.formula.api as smf
import yaml
from sklearn.metrics import brier_score_loss, roc_auc_score

from dsr import env, plots, report
from dsr.fetch import read_rd
from .prep import prepare


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    x = prepare(read_rd(cfg["data"]["source"], root / "data"))
    R.scalar("n", len(x), "{:,d}")
    R.scalar("pct_disrupted", 100 * x.disrupted.mean(), "{:.1f}")
    for k, v in x.effect.value_counts().items():
        R.scalar(f"n_{k.split()[0].lower().replace('-', '')}", int(v), "{:,d}")
    x = x.dropna(subset=["log_height", "speed"]).copy()
    R.scalar("n_model", len(x), "{:,d}")
    f = "disrupted ~ C(phase, Treatment('Approach')) + C(size, Treatment('small/other')) + C(flock, Treatment('1')) + C(mass, Treatment('4')) + C(tod) + log_height + I(speed / 100)"
    fit = smf.logit(f, x).fit(disp=0, maxiter=300)
    ci = fit.conf_int()
    rows = []
    for term in fit.params.index:
        if term == "Intercept":
            continue
        lab = term.replace("C(phase, Treatment('Approach'))[T.", "Phase: ").replace("C(size, Treatment('small/other'))[T.", "Bird size: ") \
            .replace("C(flock, Treatment('1'))[T.", "Birds struck: ").replace("C(mass, Treatment('4'))[T.", "Aircraft mass class: ").replace("C(tod)[T.", "Time: ").rstrip("]")
        lab = lab.replace("log_height", "log(1 + height, ft)").replace("I(speed / 100)", "Speed (per 100 kt)")
        rows.append({"Factor": lab, "Odds ratio": np.exp(fit.params[term]), "95% CI": f"{np.exp(ci.loc[term, 0]):.2f}-{np.exp(ci.loc[term, 1]):.2f}", "p": fit.pvalues[term]})
    O = pd.DataFrame(rows)
    keep = O[O.Factor.str.startswith(("Phase", "Bird size", "Birds struck", "Aircraft", "Speed", "log")) & ~O["95% CI"].str.contains("inf") & ~O.Factor.str.endswith(("Unknown", "-1"))]
    R.table("odds", keep, f"Factors associated with flight disruption after a strike (n = {len(x):,})", {"Odds ratio": "{:.2f}", "p": "{:.3f}"},
            note="Logistic regression with all factors and time of day. References: approach phase, small/other birds, one bird struck, mass class 4 (largest common class).")
    o = O.set_index("Factor")
    for k, lab in [("large", "Bird size: large"), ("medium", "Bird size: medium"), ("takeoff", "Phase: Take-off run"), ("flock", "Birds struck: 11-100"),
                   ("flocktwo", "Birds struck: 2-10"), ("climb", "Phase: Climb"), ("unk", "Bird size: unknown")]:
        if lab in o.index:
            R.scalar(f"or_{k}", o.loc[lab, "Odds ratio"], "{:.2f}")
            R.scalar(f"orci_{k}", o.loc[lab, "95% CI"], "{}")
    # rates by phase
    ph = x.groupby("phase").disrupted.agg(["mean", "size"])
    R.scalar("rate_takeoff", 100 * ph.loc["Take-off run", "mean"], "{:.0f}")
    R.scalar("rate_approach", 100 * ph.loc["Approach", "mean"], "{:.0f}")

    # prediction: temporal split
    feats = ["phase", "size", "flock", "mass", "tod", "log_height", "speed"]
    tr, te = x[x.year < a["test_from"]], x[x.year >= a["test_from"]]
    lfit = smf.logit(f, tr).fit(disp=0, maxiter=300)
    p_lr = lfit.predict(te)
    Xtr, Xte = tr[feats].copy(), te[feats].copy()
    for c in ["phase", "size", "flock", "mass", "tod"]:
        cats = pd.Categorical(x[c]).categories
        Xtr[c] = pd.Categorical(Xtr[c], categories=cats)
        Xte[c] = pd.Categorical(Xte[c], categories=cats)
    g = lgb.LGBMClassifier(random_state=seed, **a["lightgbm"]).fit(Xtr, tr.disrupted)
    p_g = g.predict_proba(Xte)[:, 1]
    R.scalar("n_test", len(te), "{:,d}")
    R.scalar("auc_lr", roc_auc_score(te.disrupted, p_lr), "{:.3f}")
    R.scalar("auc_gbm", roc_auc_score(te.disrupted, p_g), "{:.3f}")
    clim = np.full(len(te), tr.disrupted.mean())
    for k, p in [("lr", p_lr), ("gbm", p_g)]:
        R.scalar(f"bss_{k}", 100 * (1 - brier_score_loss(te.disrupted, p) / brier_score_loss(te.disrupted, clim)), "{:.1f}")
    # top decile capture
    top = p_lr >= np.quantile(p_lr, 0.9)
    R.scalar("capture_top10", 100 * te.disrupted[top].sum() / te.disrupted.sum(), "{:.0f}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    ph2 = ph[ph["size"] >= 50].sort_values("mean")
    axs[0].barh(range(len(ph2)), 100 * ph2["mean"], color=plots.SERIES[0], height=0.6)
    axs[0].set_yticks(range(len(ph2)), ph2.index, fontsize=7)
    axs[0].set_xlabel("Strikes with flight disruption (%)")
    sz = x.groupby("size").disrupted.mean().reindex(["small/other", "medium", "large", "unknown"])
    axs[1].bar(range(len(sz)), 100 * sz.values, color=plots.SERIES[1], width=0.6)
    axs[1].set_xticks(range(len(sz)), sz.index, fontsize=7)
    axs[1].set_ylabel("Strikes with flight disruption (%)")
    fig.tight_layout()
    R.figure("rates", plots.save(fig, root / "reports/figures/rates"))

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
