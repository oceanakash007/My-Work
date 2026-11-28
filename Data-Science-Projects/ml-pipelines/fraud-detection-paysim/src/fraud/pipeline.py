"""End-to-end experiment: load -> features -> chronological split -> models ->
cost-based threshold -> test metrics, figures and a deployable model bundle.

    python -m fraud.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import yaml

from . import __version__, evaluate as ev, models, plots
from .data import load_transactions
from .features import FEATURE_SETS, add_history_features, build_features
from .split import time_split


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    seed = cfg["seed"]
    reports = Path(cfg["output"]["reports_dir"])
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = load_transactions(cfg["data"]["raw_path"], cfg["data"]["cache_parquet"])
    is_synthetic = "sample" in Path(cfg["data"]["raw_path"]).name
    note = " (synthetic sample)" if is_synthetic else ""
    print(f"Loaded {len(df):,} rows, fraud rate {df['isFraud'].mean():.4%}")

    df = add_history_features(df)  # causal: strictly earlier steps only
    masks = time_split(df, cfg["split"]["train_frac"], cfg["split"]["val_frac"])
    y = df["isFraud"].to_numpy().astype(int)
    amount = df["amount"].to_numpy()
    X = {name: build_features(df, name) for name in FEATURE_SETS}
    tr, va, te = masks["train"], masks["val"], masks["test"]

    split_info = {
        k: {"rows": int(m.sum()), "frauds": int(y[m].sum()), "fraud_rate": float(y[m].mean()),
            "first_step": int(df["step"][m].min()), "last_step": int(df["step"][m].max())}
        for k, m in masks.items()
    }
    for k, v in split_info.items():
        print(f"  {k:5s} steps {v['first_step']:>3}-{v['last_step']:<3} "
              f"{v['rows']:>9,} rows  {v['frauds']:>6,} frauds ({v['fraud_rate']:.3%})")

    # ---- fit -------------------------------------------------------------
    scores_val: dict[str, np.ndarray] = {}
    scores_test: dict[str, np.ndarray] = {}

    for name, fn in (("Rule: isFlaggedFraud", models.rule_flag),
                     ("Rule: drains account", models.rule_drain)):
        s = fn(df)
        scores_val[name], scores_test[name] = s[va], s[te]

    logit = models.fit_logistic(X["pre_auth"][tr], y[tr], cfg["model"]["logistic"], seed)
    scores_val["Logistic (pre-auth)"] = logit.predict_proba(X["pre_auth"][va])[:, 1]
    scores_test["Logistic (pre-auth)"] = logit.predict_proba(X["pre_auth"][te])[:, 1]

    gbms = {}
    labels = {"pre_auth": "LightGBM (pre-auth)",
              "pre_auth_no_history": "LightGBM (pre-auth, no history)",
              "post_hoc": "LightGBM (post-hoc, leaky for blocking)"}
    for fs, label in labels.items():
        m = models.fit_lightgbm(X[fs][tr], y[tr], X[fs][va], y[va], cfg["model"]["lightgbm"], seed)
        gbms[fs] = m
        scores_val[label] = m.predict_proba(X[fs][va])[:, 1]
        scores_test[label] = m.predict_proba(X[fs][te])[:, 1]
        print(f"  fitted {label}: {m.best_iteration_} trees")

    # ---- evaluate --------------------------------------------------------
    ecfg, fp_cost = cfg["evaluation"], cfg["cost"]["fp_review_cost"]
    results = {}
    for name in scores_test:
        thr = ev.pick_threshold(y[va], scores_val[name], amount[va], fp_cost)  # validation only
        res = ev.summarize(y[te], scores_test[name], ecfg["n_bootstrap"], seed, ecfg["alert_budget"])
        res["cost"] = ev.cost_at(y[te], scores_test[name], amount[te], fp_cost, thr)
        results[name] = res
    no_model_cost = float((amount[te] * y[te]).sum())

    primary = labels["pre_auth"]
    threshold = results[primary]["cost"]["threshold"]

    # How sensitive is the business result to the assumed false-alert cost?
    sensitivity = []
    for c in cfg["cost"]["fp_cost_sensitivity"]:
        thr_c = ev.pick_threshold(y[va], scores_val[primary], amount[va], c)
        r = ev.cost_at(y[te], scores_test[primary], amount[te], c, thr_c)
        sensitivity.append({"fp_cost": c, **r, "cost_reduction": 1 - r["total_cost"] / no_model_cost})

    # ---- figures ---------------------------------------------------------
    fig_dir = reports / "figures"
    learned = {k: scores_test[k] for k in
               ("LightGBM (pre-auth)", "LightGBM (pre-auth, no history)", "Logistic (pre-auth)")}
    plots.pr_curves(y[te], learned, fig_dir / "pr_curves.png", note)
    thr_grid, costs = ev.cost_curve(y[va], scores_val[primary], amount[va], fp_cost)
    plots.cost_vs_threshold(thr_grid, costs, threshold, float((amount[va] * y[va]).sum()),
                            fig_dir / "cost_vs_threshold.png", note)
    gain = gbms["pre_auth"].booster_.feature_importance(importance_type="gain")
    plots.feature_importance(FEATURE_SETS["pre_auth"], gain, fig_dir / "feature_importance.png",
                             note=note)

    # ---- persist ---------------------------------------------------------
    model_path = Path(cfg["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": gbms["pre_auth"], "feature_set": "pre_auth",
                 "features": FEATURE_SETS["pre_auth"], "threshold": threshold,
                 "version": __version__}, model_path)

    out = {
        "version": __version__, "data_path": cfg["data"]["raw_path"],
        "synthetic_sample": is_synthetic, "rows": int(len(df)),
        "splits": split_info, "fp_review_cost": fp_cost,
        "no_model_cost_test": no_model_cost, "primary_model": primary,
        "results": results, "fp_cost_sensitivity": sensitivity, "alert_budget": ecfg["alert_budget"],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (reports / "metrics.json").write_text(json.dumps(out, indent=2))
    (reports / "results.md").write_text(results_table(out))
    shutil.copy(config_path, reports / "config_used.yaml")
    print(results_table(out))
    print(f"Done in {out['runtime_seconds']}s. Model -> {model_path}, report files -> {reports}/")
    return out


def results_table(out: dict) -> str:
    """Markdown results table generated from metrics.json (never typed by hand)."""
    b = f"top {out['alert_budget']:.1%}"
    head = (f"| Model | PR-AUC (95% CI) | ROC-AUC | Recall @ {b} | Precision @ {b} | "
            "Cost reduction | Alerts |\n|---|---|---|---|---|---|---|\n")
    rows = []
    for name, r in out["results"].items():
        lo, hi = r["pr_auc_ci95"]
        saving = 1 - r["cost"]["total_cost"] / out["no_model_cost_test"]
        rows.append(f"| {name} | {r['pr_auc']:.3f} ({lo:.3f}-{hi:.3f}) | {r['roc_auc']:.3f} | "
                    f"{r['at_alert_budget']['recall']:.1%} | {r['at_alert_budget']['precision']:.1%} | "
                    f"{saving:.1%} | {r['cost']['alerts']:,} |")
    tag = ("**Synthetic sample - these numbers only show the code runs. "
           "They are not findings about fraud.**\n\n" if out["synthetic_sample"] else "")
    t = out["splits"]["test"]
    foot = (f"\nTest period: steps {t['first_step']}-{t['last_step']}, {t['rows']:,} rows, "
            f"{t['frauds']:,} frauds ({t['fraud_rate']:.3%}). "
            f"Cost = missed fraud amount + {out['fp_review_cost']} per false alert, "
            "threshold chosen on validation. Cost reduction is relative to having no "
            "detection at all; Alerts is the number raised at that threshold.\n")
    sens = ("\nSensitivity of the primary model to the assumed false-alert cost:\n\n"
            "| False-alert cost | Threshold | Alerts | Precision | Recall | Cost reduction |\n"
            "|---|---|---|---|---|---|\n" + "\n".join(
                f"| {s['fp_cost']:,.0f} | {s['threshold']:.4f} | {s['alerts']:,} | {s['precision']:.1%} | "
                f"{s['recall']:.1%} | {s['cost_reduction']:.1%} |" for s in out["fp_cost_sensitivity"]) + "\n")
    return tag + head + "\n".join(rows) + "\n" + foot + sens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
