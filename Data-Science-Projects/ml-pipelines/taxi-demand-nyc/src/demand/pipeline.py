"""End-to-end experiment: ingest trips -> hourly zone panel -> rolling-origin
backtest of baselines and LightGBM -> prediction interval -> forecast of the
next 24 hours -> figures and an HTML dashboard.

    python -m demand.pipeline --config config.yaml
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
from .dashboard import write_dashboard
from .data import Panel, load_panel
from .features import FEATURES, HORIZON, LOOKBACK, build_frame

LGBM = "LightGBM (global, day-ahead)"
REFERENCE = "Same hour last week"


def fold_starts(n_hours: int, n_folds: int, test_days: int) -> list[int]:
    """First hour of each test block, oldest first; blocks are whole days and do not overlap."""
    n_hours = n_hours // 24 * 24
    starts = [n_hours - test_days * 24 * k for k in range(n_folds, 0, -1)]
    if starts[0] < LOOKBACK + 3 * test_days * 24:
        raise ValueError("Not enough history for this many folds: add months or reduce n_folds / test_days")
    return starts


def fit_before(panel: Panel, t0: int, cfg: dict, seed: int, quantile=None, fixed_trees: int | None = None):
    """Fit on up to ``train_days`` of hours before ``t0``.

    Trees are chosen by early stopping on the last ``test_days`` of that
    window, then the model is refit on the whole window. With ``fixed_trees``
    the search is skipped (used when no held-out data is left).
    """
    bt = cfg["backtest"]
    params = dict(cfg["model"]["lightgbm"])
    first = max(t0 - bt["train_days"] * 24, LOOKBACK)
    X, y, _, hour = build_frame(panel, first, t0 - 1, known_until=t0 - 1)
    if fixed_trees is None:
        val = hour >= t0 - bt["test_days"] * 24
        probe = models.fit_lgbm(X[~val], y[~val], params, seed, X[val], y[val], quantile)
        fixed_trees = models.n_trees(probe)
    params.pop("early_stopping_rounds", None)
    params["n_estimators"] = fixed_trees
    return models.fit_lgbm(X, y, params, seed, quantile=quantile), fixed_trees, len(X)


def predict(panel: Panel, model, first: int, last: int, known_until: int | None = None) -> np.ndarray:
    X, _, _, _ = build_frame(panel, first, last, known_until)
    return np.clip(model.predict(X), 0, None).reshape(panel.n_zones, last - first + 1)


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    seed, bt = cfg["seed"], cfg["backtest"]
    if bt["horizon"] != HORIZON:
        raise ValueError(f"The feature design fixes the horizon at {HORIZON} hours")
    reports = Path(cfg["output"]["reports_dir"])
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    d = cfg["data"]
    panel = load_panel(d["dir"], d["drop_zones"], d["min_trips_per_hour"])
    is_synthetic = "sample" in Path(d["dir"]).name
    note = " (synthetic sample)" if is_synthetic else ""
    C, ing = panel.counts, panel.ingest
    print(f"Read {ing['rows_read']:,} trip rows from {ing['files']} files ({ing['first_month']} to "
          f"{ing['last_month']}), dropped {ing['rows_dropped']:,}; panel {panel.n_zones} zones x "
          f"{panel.n_hours:,} hours, {ing['trips_in_panel']:,} trips")

    # ---- rolling-origin backtest -------------------------------------------
    block = bt["test_days"] * 24
    starts = fold_starts(panel.n_hours, bt["n_folds"], bt["test_days"])
    folds, trees, pooled = [], [], {}
    last = {}
    for k, t0 in enumerate(starts, 1):
        t1 = t0 + block - 1
        actual = C[:, t0: t1 + 1]
        forecasts = models.baselines(C, t0, t1)
        model, n_tree, n_rows = fit_before(panel, t0, cfg, seed)
        forecasts[LGBM] = predict(panel, model, t0, t1)
        trees.append(n_tree)
        metrics = {name: ev.score(actual, f) for name, f in forecasts.items()}
        for name, f in forecasts.items():
            pooled.setdefault(name, {"actual": [], "forecast": []})
            pooled[name]["actual"].append(actual), pooled[name]["forecast"].append(f)
        hrs = panel.hours(t0, t1)
        folds.append({"fold": k, "test_from": str(hrs[0])[:10], "test_to": str(hrs[-1])[:10],
                      "train_rows": n_rows, "trees": n_tree, "metrics": metrics})
        print(f"  fold {k}: test {folds[-1]['test_from']} to {folds[-1]['test_to']}, {n_rows:,} training rows, "
              f"{n_tree} trees, WAPE {metrics[LGBM]['wape']:.1%} vs {metrics[REFERENCE]['wape']:.1%} last week")
        last = {"t0": t0, "t1": t1, "actual": actual, "forecasts": forecasts, "model": model}

    names = list(folds[0]["metrics"])
    summary = {n: {m: float(np.mean([f["metrics"][n][m] for f in folds])) for m in ("wape", "mae", "rmse", "bias")}
               for n in names}
    A = np.concatenate(pooled[LGBM]["actual"], axis=1)
    P = {n: np.concatenate(pooled[n]["forecast"], axis=1) for n in names}
    day_err = {n: ev.daily_blocks(A, P[n])[0] for n in names}
    change = {n: ev.improvement_ci(day_err[n], day_err[REFERENCE], cfg["evaluation"]["n_bootstrap"], seed)
              for n in names if n != REFERENCE}
    best_base = min((n for n in names if n != LGBM), key=lambda n: summary[n]["wape"])
    vs_best = {"baseline": best_base,
               **ev.improvement_ci(day_err[LGBM], day_err[best_base], cfg["evaluation"]["n_bootstrap"], seed)}

    # Accuracy by zone size: thirds of zones by volume before the first test block.
    volume = C[:, : starts[0]].mean(axis=1)
    tier = np.digitize(volume, np.quantile(volume, [1 / 3, 2 / 3]))
    tiers = {}
    for t, label in enumerate(["Quiet third", "Middle third", "Busy third"]):
        m = tier == t
        tiers[label] = {"zones": int(m.sum()), "mean_pickups_per_hour": float(A[m].mean()),
                        LGBM: float(np.abs(P[LGBM][m] - A[m]).sum() / A[m].sum()),
                        best_base: float(np.abs(P[best_base][m] - A[m]).sum() / A[m].sum())}

    # ---- prediction interval, evaluated on the last fold ---------------------
    q_lo, q_hi = cfg["model"]["interval"]
    t0, t1, actual = last["t0"], last["t1"], last["actual"]
    lo_model, lo_trees, _ = fit_before(panel, t0, cfg, seed, quantile=q_lo)
    hi_model, hi_trees, _ = fit_before(panel, t0, cfg, seed, quantile=q_hi)
    lower, upper = predict(panel, lo_model, t0, t1), predict(panel, hi_model, t0, t1)
    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
    interval = {"nominal": q_hi - q_lo, "fold": len(folds), **ev.interval_coverage(actual, lower, upper)}

    # ---- figures -------------------------------------------------------------
    fig_dir = reports / "figures"
    plots.accuracy_by_model({n: summary[n]["wape"] for n in names}, fig_dir / "accuracy_by_model.png", note)
    shown_hours = cfg["dashboard"]["days_shown"] * 24
    hrs = panel.hours(t1 - shown_hours + 1, t1)
    tail = slice(-shown_hours, None)
    plots.total_demand(hrs, actual[:, tail].sum(axis=0),
                       {LGBM: last["forecasts"][LGBM][:, tail].sum(axis=0),
                        best_base: last["forecasts"][best_base][:, tail].sum(axis=0)},
                       fig_dir / "total_demand.png", note)
    hod = np.tile(np.arange(24), A.shape[1] // 24)
    plots.error_by_hour({n: list(ev.wape_by_group(A, P[n], hod, axis=1).values()) for n in (LGBM, best_base)},
                        fig_dir / "error_by_hour.png", note)
    plots.feature_importance(FEATURES, last["model"].booster_.feature_importance(importance_type="gain"),
                             fig_dir / "feature_importance.png", note=note)

    # ---- final models and the next 24 hours ------------------------------------
    end = panel.n_hours // 24 * 24
    final, _, _ = fit_before(panel, end, cfg, seed, fixed_trees=int(round(np.mean(trees))))
    final_lo, _, _ = fit_before(panel, end, cfg, seed, quantile=q_lo, fixed_trees=lo_trees)
    final_hi, _, _ = fit_before(panel, end, cfg, seed, quantile=q_hi, fixed_trees=hi_trees)
    model_path = Path(cfg["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"point": final, "lower": final_lo, "upper": final_hi, "interval": [q_lo, q_hi],
                 "features": FEATURES, "zones": panel.zones, "version": __version__}, model_path)
    nxt = [predict(panel, m, end, end + HORIZON - 1, known_until=end - 1) for m in (final, final_lo, final_hi)]
    lo_name, hi_name = f"p{int(round(q_lo * 100))}", f"p{int(round(q_hi * 100))}"
    forecast_file = reports / "forecast_next_24h.csv"
    pd.DataFrame({
        "zone_id": np.repeat(panel.zones, HORIZON),
        "hour": np.tile(panel.hours(end, end + HORIZON - 1), panel.n_zones),
        "forecast": nxt[0].ravel().round(2),
        lo_name: np.minimum(nxt[1], nxt[0]).ravel().round(2),
        hi_name: np.maximum(nxt[2], nxt[0]).ravel().round(2),
    }).to_csv(forecast_file, index=False)

    # ---- dashboard ---------------------------------------------------------------
    f_l, f_b = last["forecasts"][LGBM], last["forecasts"][best_base]
    zone_wape = np.abs(f_l - actual).sum(axis=1) / np.maximum(actual.sum(axis=1), 1e-9)
    zone_ref = np.abs(f_b - actual).sum(axis=1) / np.maximum(actual.sum(axis=1), 1e-9)
    r1 = lambda a: [round(float(v), 1) for v in a]
    zones_out = [{"name": "All zones (city total)", "mean": float(actual.sum(axis=0).mean()),
                  "wape": float(np.abs(f_l.sum(0) - actual.sum(0)).sum() / actual.sum()),
                  "wape_ref": float(np.abs(f_b.sum(0) - actual.sum(0)).sum() / actual.sum()),
                  "actual": r1(actual[:, tail].sum(0)), "forecast": r1(f_l[:, tail].sum(0)),
                  "lo": r1(lower[:, tail].sum(0)), "hi": r1(upper[:, tail].sum(0))}]
    for i in np.argsort(-actual.mean(axis=1))[: cfg["dashboard"]["top_zones"]]:
        zid = int(panel.zones[i])
        zones_out.append({"name": panel.names.get(zid, f"Zone {zid}"), "mean": float(actual[i].mean()),
                          "wape": float(zone_wape[i]), "wape_ref": float(zone_ref[i]),
                          "actual": r1(actual[i, tail]), "forecast": r1(f_l[i, tail]),
                          "lo": r1(lower[i, tail]), "hi": r1(upper[i, tail])})
    lf = folds[-1]
    write_dashboard({
        "title": "Day-ahead pickup demand by zone",
        "period": (f"Last backtest block, {lf['test_from']} to {lf['test_to']}: forecasts made a day ahead, "
                   f"compared with what happened. Chart shows the final {cfg['dashboard']['days_shown']} days."),
        "warning": ("Synthetic sample data. These numbers show that the code runs; "
                    "they are not findings about New York demand." if is_synthetic else ""),
        "band_label": f"{interval['nominal']:.0%} prediction interval (per zone; for All zones it is the "
                      "sum of zone bounds, which is wider than a true city-wide interval)",
        "ref_name": best_base,
        "kpis": [
            {"label": "Forecast error (WAPE)", "value": f"{lf['metrics'][LGBM]['wape']:.1%}",
             "note": "absolute error as a share of pickups, this block"},
            {"label": f"Best baseline", "value": f"{lf['metrics'][best_base]['wape']:.1%}", "note": best_base.lower()},
            {"label": "Bias", "value": f"{lf['metrics'][LGBM]['bias']:+.1%}", "note": "total forecast vs total actual"},
            {"label": "Interval coverage", "value": f"{interval['inside']:.1%}",
             "note": f"target {interval['nominal']:.0%}, zone-hours inside the interval"},
        ],
        "hours": [str(h)[:16].replace(" ", "T") for h in hrs],
        "zones": zones_out,
    }, reports / "dashboard.html")

    out = {
        "version": __version__, "data_dir": d["dir"], "synthetic_sample": is_synthetic, "ingest": ing,
        "n_zones": panel.n_zones, "n_hours": panel.n_hours, "horizon_hours": HORIZON,
        "test_days": bt["test_days"], "folds": folds, "summary": summary,
        "change_vs_same_hour_last_week": change, "lightgbm_vs_best_baseline": vs_best,
        "by_zone_size": tiers, "interval": interval, "final_model_trees": int(round(np.mean(trees))),
        "forecast_file": str(forecast_file), "runtime_seconds": round(time.time() - t_start, 1),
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
           "They are not findings about New York demand.**\n\n" if out["synthetic_sample"] else "")
    k = len(out["folds"])
    head = ("| Method | WAPE (mean) | " + " | ".join(f"Fold {f['fold']}" for f in out["folds"])
            + " | MAE | Bias | Change vs same hour last week (95% CI) |\n|" + "---|" * (k + 5) + "\n")
    rows = []
    for name, s in sorted(out["summary"].items(), key=lambda kv: kv[1]["wape"]):
        per_fold = " | ".join(f"{f['metrics'][name]['wape']:.1%}" for f in out["folds"])
        c = out["change_vs_same_hour_last_week"].get(name)
        change = f"{c['change']:+.1%} ({c['ci95'][0]:+.1%} to {c['ci95'][1]:+.1%})" if c else "reference"
        rows.append(f"| {name} | {s['wape']:.1%} | {per_fold} | {s['mae']:.2f} | {s['bias']:+.1%} | {change} |")
    f0, f1, vb = out["folds"][0], out["folds"][-1], out["lightgbm_vs_best_baseline"]
    foot = (f"\n{k} folds of {out['test_days']} days, test period {f0['test_from']} to {f1['test_to']}, "
            f"{out['n_zones']} zones. WAPE = sum of absolute errors / sum of pickups (lower is better). "
            "Bias = total forecast / total actual - 1. Change = relative WAPE difference (negative is "
            f"better), interval from resampling the {vb['days']} test days.\n\n"
            f"LightGBM against the best baseline ({vb['baseline']}): WAPE change {vb['change']:+.1%} "
            f"(95% CI {vb['ci95'][0]:+.1%} to {vb['ci95'][1]:+.1%}).\n")
    lg = next(c for c in next(iter(out["by_zone_size"].values())) if c.startswith("LightGBM"))
    tiers = ("\nWAPE by zone size (all folds):\n\n| Zones | Count | Mean pickups / hour | LightGBM | "
             f"{vb['baseline']} |\n|---|---|---|---|---|\n" + "\n".join(
                 f"| {label} | {t['zones']} | {t['mean_pickups_per_hour']:.1f} | {t[lg]:.1%} | {t[vb['baseline']]:.1%} |"
                 for label, t in out["by_zone_size"].items()) + "\n")
    iv = out["interval"]
    inter = (f"\n{iv['nominal']:.0%} prediction interval, fold {iv['fold']}: {iv['inside']:.1%} of zone-hours "
             f"inside ({iv['below']:.1%} below, {iv['above']:.1%} above), mean width {iv['mean_width']:.1f} pickups.\n")
    return tag + head + "\n".join(rows) + "\n" + foot + tiers + inter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
