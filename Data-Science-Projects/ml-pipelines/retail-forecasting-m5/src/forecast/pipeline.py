"""End-to-end experiment: load -> rolling-origin backtest of baselines and
LightGBM -> upper-quantile model -> forecast of the next 28 days.

    python -m forecast.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from . import __version__, evaluate as ev, models, plots
from .data import Panel, load_m5
from .features import FEATURES, HORIZON, build_frame, first_sale_day

LGBM = "LightGBM (global, direct)"
REFERENCE = "Seasonal naive (last week)"


def fold_cutoffs(n_days: int, n_folds: int, horizon: int) -> list[int]:
    """Last observed day of each fold, oldest first; test blocks do not overlap."""
    cutoffs = [n_days - 1 - horizon * k for k in range(n_folds, 0, -1)]
    if cutoffs[0] < 2 * horizon + 56:
        raise ValueError("Not enough history for this many folds")
    return cutoffs


def fit_for_cutoff(panel: Panel, cutoff: int, cfg: dict, seed: int, quantile=None,
                   fixed_trees: int | None = None):
    """Fit on the ``train_days`` ending at ``cutoff``.

    Trees are chosen by early stopping on the last 28 training days, then the
    model is refit on the whole window so the most recent month is not wasted.
    With ``fixed_trees`` the search is skipped (no held-out data is available).
    """
    params = dict(cfg["model"]["lightgbm"])
    start = max(cutoff - cfg["backtest"]["train_days"] + 1, 0)
    X, y, _, day = build_frame(panel, cutoff, start, cutoff)
    if fixed_trees is None:
        val = day > cutoff - HORIZON
        probe = models.fit_lgbm(X[~val], y[~val], params, seed, X[val], y[val], quantile)
        fixed_trees = models.n_trees(probe)
    params.pop("early_stopping_rounds", None)
    params["n_estimators"] = fixed_trees
    return models.fit_lgbm(X, y, params, seed, quantile=quantile), fixed_trees, len(X)


def predict_block(panel: Panel, model, cutoff: int) -> np.ndarray:
    X, _, _, _ = build_frame(panel, cutoff, cutoff + 1, cutoff + HORIZON, drop_prelaunch=False)
    pred = np.clip(model.predict(X), 0, None)
    return pred.reshape(panel.n_series, HORIZON)


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    seed, bt = cfg["seed"], cfg["backtest"]
    if bt["horizon"] != HORIZON:
        raise ValueError(f"The feature design fixes the horizon at {HORIZON} days")
    reports = Path(cfg["output"]["reports_dir"])
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    panel = load_m5(cfg["data"]["dir"])
    is_synthetic = "sample" in Path(cfg["data"]["dir"]).name
    note = " (synthetic sample)" if is_synthetic else ""
    S = panel.sales
    dates = panel.calendar["date"].to_numpy()
    print(f"Loaded {panel.n_series:,} series x {panel.n_days:,} days = {S.size:,} observations, "
          f"{(S == 0).mean():.1%} zeros")

    # ---- rolling-origin backtest -----------------------------------------
    cutoffs = fold_cutoffs(panel.n_days, bt["n_folds"], HORIZON)
    folds, trees = [], []
    contrib: dict[str, list[np.ndarray]] = {}
    last = {}
    for k, cutoff in enumerate(cutoffs, 1):
        actual = S[:, cutoff + 1: cutoff + 1 + HORIZON]
        first = first_sale_day(S, cutoff)
        scale = ev.rmsse_scale(S, cutoff, first)
        weight = ev.revenue_weights(S, panel.price, cutoff)
        forecasts = models.baselines(S[:, : cutoff + 1], HORIZON)
        model, n_tree, n_rows = fit_for_cutoff(panel, cutoff, cfg, seed)
        forecasts[LGBM] = predict_block(panel, model, cutoff)
        trees.append(n_tree)

        ok = np.isfinite(scale) & (scale > 0)
        metrics = {name: ev.score(actual, f, scale, weight) for name, f in forecasts.items()}
        for name, f in forecasts.items():
            c = np.full(panel.n_series, np.nan)
            c[ok] = weight[ok] / weight[ok].sum() * ev.per_series_rmsse(actual[ok], f[ok], scale[ok])
            contrib.setdefault(name, []).append(c)
        folds.append({"fold": k, "cutoff_date": str(dates[cutoff])[:10],
                      "test_from": str(dates[cutoff + 1])[:10],
                      "test_to": str(dates[cutoff + HORIZON])[:10],
                      "train_rows": n_rows, "trees": n_tree, "metrics": metrics})
        print(f"  fold {k}: test {folds[-1]['test_from']} to {folds[-1]['test_to']}, "
              f"{n_rows:,} training rows, {n_tree} trees, "
              f"WRMSSE {metrics[LGBM]['wrmsse']:.3f} vs {metrics[REFERENCE]['wrmsse']:.3f} seasonal naive")
        last = {"cutoff": cutoff, "actual": actual, "forecasts": forecasts, "model": model, "ok": ok}

    names = list(folds[0]["metrics"])
    summary = {n: {m: float(np.mean([f["metrics"][n][m] for f in folds]))
                   for m in ("wrmsse", "mean_rmsse", "mae", "bias", "total_daily_wape")} for n in names}
    improvement = {n: ev.improvement_ci(np.column_stack(contrib[n]), np.column_stack(contrib[REFERENCE]),
                                        cfg["evaluation"]["n_bootstrap"], seed)
                   for n in names if n != REFERENCE}
    # The fairest test: LightGBM against whichever baseline did best.
    best_base = min((n for n in names if n != LGBM), key=lambda n: summary[n]["wrmsse"])
    vs_best = {"baseline": best_base,
               **ev.improvement_ci(np.column_stack(contrib[LGBM]), np.column_stack(contrib[best_base]),
                                   cfg["evaluation"]["n_bootstrap"], seed)}

    # ---- upper quantile, evaluated on the last fold ------------------------
    q = cfg["model"]["quantile"]
    cutoff = last["cutoff"]
    q_model, q_trees, _ = fit_for_cutoff(panel, cutoff, cfg, seed, quantile=q)
    q_pred = predict_block(panel, q_model, cutoff)
    q_base = models.quantile_baseline(S[:, : cutoff + 1], HORIZON, q)
    ok, actual = last["ok"], last["actual"]
    quantile_eval = {
        "quantile": q, "fold": len(folds),
        "LightGBM quantile": {"coverage": ev.coverage(actual[ok], q_pred[ok]),
                              "pinball": ev.pinball(actual[ok], q_pred[ok], q)},
        "Empirical quantile (56 days)": {"coverage": ev.coverage(actual[ok], q_base[ok]),
                                         "pinball": ev.pinball(actual[ok], q_base[ok], q)},
    }

    # ---- figures -----------------------------------------------------------
    fig_dir = reports / "figures"
    plots.accuracy_by_model({n: summary[n]["wrmsse"] for n in names}, fig_dir / "accuracy_by_model.png", note)
    shown = {LGBM: last["forecasts"][LGBM], REFERENCE: last["forecasts"][REFERENCE]}
    hist = slice(cutoff - 83, cutoff + 1)
    fc = slice(cutoff + 1, cutoff + 1 + HORIZON)
    plots.total_sales(dates[hist], S[:, hist].sum(axis=0), dates[fc], actual.sum(axis=0),
                      {n: f.sum(axis=0) for n, f in shown.items()}, fig_dir / "total_sales.png", note)
    plots.error_by_horizon({n: np.abs(actual[ok] - f[ok]).mean(axis=0) for n, f in shown.items()},
                           fig_dir / "error_by_horizon.png", note)
    plots.feature_importance(FEATURES, last["model"].booster_.feature_importance(importance_type="gain"),
                             fig_dir / "feature_importance.png", note=note)

    # ---- final model and forecast of the next 28 days ----------------------
    final_cutoff = panel.n_days - 1
    final_trees = int(round(np.mean(trees)))
    final, _, _ = fit_for_cutoff(panel, final_cutoff, cfg, seed, fixed_trees=final_trees)
    final_q, _, _ = fit_for_cutoff(panel, final_cutoff, cfg, seed, quantile=q, fixed_trees=q_trees)
    model_path = Path(cfg["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"point": final, "quantile": final_q, "q": q, "features": FEATURES,
                 "version": __version__}, model_path)

    forecast_file = None
    if panel.n_cal >= panel.n_days + HORIZON:
        point = predict_block(panel, final, final_cutoff)
        upper = np.maximum(predict_block(panel, final_q, final_cutoff), point)
        future = dates[panel.n_days: panel.n_days + HORIZON]
        out_df = pd.DataFrame({
            "id": np.repeat(panel.meta["id"].to_numpy(), HORIZON),
            "date": np.tile(future, panel.n_series),
            "forecast": point.ravel().round(3),
            f"p{int(q * 100)}": upper.ravel().round(3),
        })
        forecast_file = reports / "forecast_next_28d.csv"
        out_df.to_csv(forecast_file, index=False)
    else:
        print("  calendar/prices do not extend 28 days past the sales: no future forecast written")

    out = {
        "version": __version__, "data_dir": cfg["data"]["dir"], "synthetic_sample": is_synthetic,
        "n_series": panel.n_series, "n_days": panel.n_days, "observations": int(S.size),
        "zero_share": float((S == 0).mean()), "horizon": HORIZON, "train_days": bt["train_days"],
        "folds": folds, "summary": summary, "improvement_vs_seasonal_naive": improvement,
        "lightgbm_vs_best_baseline": vs_best,
        "quantile_eval": quantile_eval, "final_model_trees": final_trees,
        "forecast_file": str(forecast_file) if forecast_file else None,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (reports / "metrics.json").write_text(json.dumps(out, indent=2))
    (reports / "results.md").write_text(results_table(out))
    shutil.copy(config_path, reports / "config_used.yaml")
    print(results_table(out))
    print(f"Done in {out['runtime_seconds']}s. Model -> {model_path}, report files -> {reports}/")
    return out


def results_table(out: dict) -> str:
    """Markdown results generated from metrics.json (never typed by hand)."""
    tag = ("**Synthetic sample - these numbers only show the code runs. "
           "They are not findings about retail demand.**\n\n" if out["synthetic_sample"] else "")
    k = len(out["folds"])
    head = ("| Method | WRMSSE (mean) | " + " | ".join(f"Fold {f['fold']}" for f in out["folds"])
            + " | MAE | Bias | Change vs seasonal naive (95% CI) |\n|" + "---|" * (k + 5) + "\n")
    rows = []
    for name, s in sorted(out["summary"].items(), key=lambda kv: kv[1]["wrmsse"]):
        per_fold = " | ".join(f"{f['metrics'][name]['wrmsse']:.3f}" for f in out["folds"])
        imp = out["improvement_vs_seasonal_naive"].get(name)
        change = (f"{-imp['improvement']:+.1%} ({-imp['ci95'][1]:+.1%} to {-imp['ci95'][0]:+.1%})"
                  if imp else "reference")
        rows.append(f"| {name} | {s['wrmsse']:.3f} | {per_fold} | {s['mae']:.3f} | {s['bias']:+.1%} | {change} |")
    f0, f1 = out["folds"][0], out["folds"][-1]
    foot = (f"\n{k} folds of {out['horizon']} days, test periods {f0['test_from']} to {f1['test_to']}. "
            "WRMSSE = revenue-weighted RMSSE at store-item level (lower is better; not the official "
            "12-level M5 score). Bias = total forecast / total actual - 1. Change = relative WRMSSE "
            "difference to seasonal naive (negative is better), interval from resampling series.\n")
    vb = out["lightgbm_vs_best_baseline"]
    foot += (f"\nLightGBM against the best baseline ({vb['baseline']}): WRMSSE change "
             f"{-vb['improvement']:+.1%} (95% CI {-vb['ci95'][1]:+.1%} to {-vb['ci95'][0]:+.1%}).\n")
    qe = out["quantile_eval"]
    qrows = "\n".join(f"| {n} | {v['coverage']:.1%} | {v['pinball']:.4f} |"
                      for n, v in qe.items() if isinstance(v, dict))
    quant = (f"\nUpper quantile (target coverage {qe['quantile']:.0%}), fold {qe['fold']} only:\n\n"
             "| Method | Coverage | Pinball loss |\n|---|---|---|\n" + qrows + "\n")
    return tag + head + "\n".join(rows) + "\n" + foot + quant


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
