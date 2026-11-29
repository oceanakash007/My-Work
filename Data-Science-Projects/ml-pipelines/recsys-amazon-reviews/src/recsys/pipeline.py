"""End-to-end experiment: load -> clean -> chronological split -> tune on
validation -> refit -> test metrics, figures and a deployable similar-items table.

    python -m recsys.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from . import __version__, evaluate as ev, plots
from .data import prepare, read_interactions
from .models import EASE, ItemKNN, Popularity, PureSVD
from .split import EvalSet, build_eval, cutoffs

POP, RECENT = "Popularity (all time)", "Popularity (recent)"
FAMILIES = {"Item-kNN": "item_knn", "EASE": "ease", "SVD": "svd"}


def recent_counts(history: pd.DataFrame, es: EvalSet, days: int) -> np.ndarray:
    """Purchases per item in the last ``days`` of the history period."""
    since = history["timestamp"].max() - days * 86_400_000
    recent = history.loc[history["timestamp"] >= since, "item_id"]
    codes = pd.Index(es.item_ids).get_indexer(recent)
    return np.bincount(codes, minlength=len(es.item_ids)).astype("float32")


def grid(cfg: dict, family: str) -> list[dict]:
    spec = dict(cfg["models"][FAMILIES[family]])
    fixed = {k: v for k, v in spec.items() if not isinstance(v, list)}
    lists = {k: v for k, v in spec.items() if isinstance(v, list)}
    return [{**fixed, **dict(zip(lists, combo))} for combo in itertools.product(*lists.values())]


def make(family: str, params: dict, seed: int):
    if family == "Item-kNN":
        return ItemKNN(**params)
    if family == "EASE":
        return EASE(**params)
    return PureSVD(seed=seed, **params)


def baselines(history: pd.DataFrame, es: EvalSet, days: int) -> dict:
    return {POP: Popularity().fit(es.X),
            RECENT: Popularity(recent_counts(history, es, days)).fit(es.X)}


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    seed, ecfg = cfg["seed"], cfg["evaluation"]
    ks = tuple(ecfg["ks"])
    k0 = min(ks)
    primary_metric = f"ndcg@{k0}"
    reports = Path(cfg["output"]["reports_dir"])
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw = read_interactions(cfg["data"]["path"])
    df = prepare(raw, cfg["data"]["min_rating"], cfg["data"]["k_core"])
    is_synthetic = "sample" in Path(cfg["data"]["path"]).name
    note = " (synthetic sample)" if is_synthetic else ""
    n_u, n_i = df["user_id"].nunique(), df["item_id"].nunique()
    print(f"Loaded {len(raw):,} rows -> {len(df):,} interactions after cleaning and "
          f"{cfg['data']['k_core']}-core: {n_u:,} users, {n_i:,} items, "
          f"density {len(df) / (n_u * n_i):.4%}")

    t1, t2 = cutoffs(df, cfg["split"]["train_frac"], cfg["split"]["val_frac"], cfg["split"]["cutoffs"])
    train = df[df["timestamp"] < t1]
    val = df[(df["timestamp"] >= t1) & (df["timestamp"] < t2)]
    test = df[df["timestamp"] >= t2]
    fmt = lambda t: str(pd.Timestamp(t, unit="ms").date())
    print(f"  train before {fmt(t1)}: {len(train):,} | validation to {fmt(t2)}: {len(val):,} | "
          f"test after: {len(test):,}")

    # ---- tune on validation (history = train) ------------------------------
    es_val = build_eval(train, val, ecfg["max_eval_users"], seed)
    val_scores, chosen = {}, {}
    for name, model in baselines(train, es_val, ecfg["recent_days"]).items():
        val_scores[name] = float(ev.evaluate(model, es_val, ks)[primary_metric].mean())
    tuning = []
    for family in FAMILIES:
        best = (-1.0, None)
        for params in grid(cfg, family):
            s = float(ev.evaluate(make(family, params, seed).fit(es_val.X), es_val, ks)[primary_metric].mean())
            tuning.append({"model": family, "params": params, f"val_{primary_metric}": s})
            if s > best[0]:
                best = (s, params)
        val_scores[family], chosen[family] = best
        print(f"  tuned {family}: {best[1]} (validation {primary_metric} {best[0]:.4f})")
    primary = max(FAMILIES, key=val_scores.get)                 # selected on validation only
    best_baseline = max((POP, RECENT), key=val_scores.get)

    # ---- final fit on train + validation, scored on test -------------------
    history = pd.concat([train, val])
    es = build_eval(history, test, ecfg["max_eval_users"], seed)
    fitted = baselines(history, es, ecfg["recent_days"])
    for family in FAMILIES:
        fitted[family] = make(family, chosen[family], seed).fit(es.X)
    per_user = {name: ev.evaluate(m, es, ks) for name, m in fitted.items()}

    results = {}
    for name, r in per_user.items():
        mean, lo, hi = ev.mean_ci(r[primary_metric], ecfg["n_bootstrap"], seed)
        results[name] = {
            primary_metric: mean, f"{primary_metric}_ci95": [lo, hi],
            **{m: float(r[m].mean()) for m in r if "@" in m and m != primary_metric},
            "coverage": r["coverage"], "mean_popularity_percentile": r["mean_popularity_percentile"],
            "params": chosen.get(name), f"val_{primary_metric}": val_scores[name],
        }
    lift = ev.paired_diff_ci(per_user[primary][primary_metric], per_user[best_baseline][primary_metric],
                             ecfg["n_bootstrap"], seed)
    runner_up = max((f for f in FAMILIES if f != primary), key=val_scores.get)
    lift_runner = ev.paired_diff_ci(per_user[primary][primary_metric], per_user[runner_up][primary_metric],
                                    ecfg["n_bootstrap"], seed)
    ceiling = float(np.mean(np.asarray(es.T[es.users].sum(axis=1)).ravel() / es.n_targets[es.users]))

    # ---- figures -----------------------------------------------------------
    fig_dir = reports / "figures"
    plots.ndcg_by_model({n: (r[primary_metric], *r[f"{primary_metric}_ci95"]) for n, r in results.items()},
                        fig_dir / "ndcg_by_model.png", note)
    plots.accuracy_vs_coverage({n: (r["coverage"], r[primary_metric]) for n, r in results.items()},
                               fig_dir / "accuracy_vs_coverage.png", note)
    hist_len = np.asarray(es.X[es.users].sum(axis=1)).ravel()
    edges, labels = [0, 5, 10, 20, np.inf], ["1-5", "6-10", "11-20", "21+"]
    bucket = np.digitize(hist_len, edges[1:-1], right=True)
    by_hist = {n: [float(per_user[n][f"recall@{k0}"][bucket == b].mean()) if (bucket == b).any() else 0.0
                   for b in range(len(labels))] for n in (primary, best_baseline)}
    plots.recall_by_history(labels, by_hist, fig_dir / "recall_by_history.png", note)

    # ---- deployable table: refit the selected model on all data ------------
    es_all = build_eval(df, df.iloc[:0], None, seed)
    final = make(primary, chosen[primary], seed).fit(es_all.X)
    table = final.neighbors(cfg["serving"]["neighbors"]).astype("float32")
    counts = np.asarray(es_all.X.sum(axis=0)).ravel()
    model_path = Path(cfg["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"neighbors": table, "item_ids": es_all.item_ids, "popular": np.argsort(-counts)[:200],
                 "model": primary, "params": chosen[primary], "version": __version__}, model_path)

    out = {
        "version": __version__, "data_path": cfg["data"]["path"], "synthetic_sample": is_synthetic,
        "raw_rows": int(len(raw)), "interactions": int(len(df)), "users": int(n_u), "items": int(n_i),
        "cutoffs_ms": [t1, t2], "cutoff_dates": [fmt(t1), fmt(t2)],
        "split_rows": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
        "validation_set": es_val.stats, "test_set": es.stats, "recall_ceiling": ceiling,
        "primary_metric": primary_metric, "primary_model": primary, "best_baseline": best_baseline,
        "lift_primary_vs_best_baseline": lift,
        "runner_up": runner_up, "lift_primary_vs_runner_up": lift_runner, "results": results, "tuning": tuning,
        "history_buckets": {"labels": labels, "users": [int((bucket == b).sum()) for b in range(len(labels))],
                            f"recall@{k0}": by_hist},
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
    pm = out["primary_metric"]
    k0 = pm.split("@")[1]
    tag = ("**Synthetic sample - these numbers only show the code runs. "
           "They are not findings about real shoppers.**\n\n" if out["synthetic_sample"] else "")
    kmax = max(int(m.split("@")[1]) for m in next(iter(out["results"].values())) if m.startswith("recall@"))
    others = list(dict.fromkeys([f"recall@{k0}", f"hit@{k0}", f"recall@{kmax}"]))
    head = (f"| Model | {pm.upper()} (95% CI) | " + " | ".join(o.capitalize() for o in others)
            + f" | Coverage@{k0} | Chosen settings |\n|" + "---|" * (len(others) + 4) + "\n")
    rows = []
    for name, r in sorted(out["results"].items(), key=lambda kv: -kv[1][pm]):
        lo, hi = r[f"{pm}_ci95"]
        params = ", ".join(f"{k}={v}" for k, v in r["params"].items()) if r["params"] else "none"
        rows.append(f"| {name} | {r[pm]:.4f} ({lo:.4f}-{hi:.4f}) | "
                    + " | ".join(f"{r[o]:.4f}" for o in others)
                    + f" | {r['coverage']:.1%} | {params} |")
    ts, lift, lr = out["test_set"], out["lift_primary_vs_best_baseline"], out["lift_primary_vs_runner_up"]
    foot = (f"\nTest period from {out['cutoff_dates'][1]}: {ts['eval_users']:,} users scored"
            f"{' (sampled)' if ts['eval_users_sampled'] else ''}, catalogue of {ts['items_in_history']:,} items. "
            f"{ts['share_future_from_new_users']:.1%} of test interactions come from users with no history "
            f"(not scored). {ts['share_targets_on_new_items']:.1%} of the scored users' test interactions are on "
            f"items new to the catalogue, which no model here can recommend; the best possible mean recall "
            f"is {out['recall_ceiling']:.3f}.\n\n"
            f"Selected on validation: {out['primary_model']}. Against the best baseline "
            f"({out['best_baseline']}), {pm.upper()} lift on test is {lift['lift']:+.1%} "
            f"(95% CI {lift['ci95'][0]:+.1%} to {lift['ci95'][1]:+.1%}, paired bootstrap over users). "
            f"Against the runner-up model ({out['runner_up']}) the lift is {lr['lift']:+.1%} "
            f"(95% CI {lr['ci95'][0]:+.1%} to {lr['ci95'][1]:+.1%}).\n")
    return tag + head + "\n".join(rows) + "\n" + foot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
