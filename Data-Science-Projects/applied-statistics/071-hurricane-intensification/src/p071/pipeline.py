"""24-hour intensity change of Atlantic tropical cyclones (1975-2024): persistence vs regression vs boosting.

    python -m p071.pipeline --config config.yaml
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
import yaml
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from dsr import env, plots, report
from dsr.fetch import read_rd
from .tracks import build

FEATS = ["wind", "pressure", "lat", "long", "month", "dw6", "dw12", "dw24", "dp12", "dlat6", "dlon6", "age_h"]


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
    f = build(d)
    f = f.dropna(subset=["target", "dw24", "dp12", "dlat6"])
    R.scalar("n_storms", f.sid.nunique(), "{:d}")
    R.scalar("n_cases", len(f), "{:,d}")
    tr, te = f[f.year < a["test_from"]], f[f.year >= a["test_from"]]
    R.scalar("n_test", len(te), "{:,d}")
    R.scalar("n_test_storms", te.sid.nunique(), "{:d}")
    y_tr, y_te = tr.target.to_numpy(), te.target.to_numpy()
    ri_tr, ri_te = (y_tr >= a["ri_threshold"]).astype(int), (y_te >= a["ri_threshold"]).astype(int)
    R.scalar("pct_ri", 100 * ri_te.mean(), "{:.1f}")
    R.scalar("n_ri", int(ri_te.sum()), "{:d}")

    preds = {"Persistence (no change)": np.zeros(len(te)),
             "Trend persistence (last 24 h)": np.clip(te.dw24.to_numpy(), -60, 60) * 0.5}
    lin = LinearRegression().fit(tr[FEATS], y_tr)
    preds["Linear regression"] = lin.predict(te[FEATS])
    gbm = lgb.LGBMRegressor(random_state=seed, **a["lightgbm"]).fit(tr[FEATS], y_tr)
    preds["LightGBM"] = gbm.predict(te[FEATS])
    rows = []
    for m, p in preds.items():
        e = p - y_te
        rows.append({"Model": m, "MAE (kt)": np.mean(np.abs(e)), "RMSE (kt)": np.sqrt(np.mean(e ** 2)), "Bias (kt)": e.mean(),
                     "MAE when RI (kt)": np.mean(np.abs(e[ri_te == 1]))})
    T = pd.DataFrame(rows)
    R.table("intensity", T, f"24-hour intensity-change forecasts for {len(te):,} test cases ({a['test_from']}-2024)",
            {"MAE (kt)": "{:.2f}", "RMSE (kt)": "{:.2f}", "Bias (kt)": "{:+.2f}", "MAE when RI (kt)": "{:.1f}"},
            note="Trend persistence: half of the previous 24-hour change. Models trained on 1975-2012.")
    t = T.set_index("Model")
    for m, k in zip(preds, ["pers", "trend", "lin", "gbm"]):
        R.scalar(f"mae_{k}", t.loc[m, "MAE (kt)"], "{:.2f}")
        R.scalar(f"maeri_{k}", t.loc[m, "MAE when RI (kt)"], "{:.1f}")
    g = te.sid.to_numpy()
    ug = np.unique(g)
    ix = {u: np.flatnonzero(g == u) for u in ug}
    v = np.abs(preds["LightGBM"] - y_te) - np.abs(preds["Linear regression"] - y_te)
    bs = [np.mean(np.concatenate([v[ix[u]] for u in rng.choice(ug, len(ug))])) for _ in range(a["n_boot"])]
    R.estimate("d_gbm_lin", {"estimate": v.mean(), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}, "{:+.2f}")
    R.scalar("skill_gbm", 100 * (1 - t.loc["LightGBM", "MAE (kt)"] / t.loc["Persistence (no change)", "MAE (kt)"]), "{:.0f}")

    # rapid intensification classification
    clim = np.full(len(te), ri_tr.mean())
    lr = LogisticRegression(max_iter=2000).fit((tr[FEATS] - tr[FEATS].mean()) / tr[FEATS].std(), ri_tr)
    p_lr = lr.predict_proba((te[FEATS] - tr[FEATS].mean()) / tr[FEATS].std())[:, 1]
    gc = lgb.LGBMClassifier(random_state=seed, **a["lightgbm"]).fit(tr[FEATS], ri_tr)
    p_gc = gc.predict_proba(te[FEATS])[:, 1]
    rr = []
    for m, p in [("Climatology", clim), ("Logistic regression", p_lr), ("LightGBM", p_gc)]:
        bsc = brier_score_loss(ri_te, p)
        rr.append({"Model": m, "Brier score": bsc, "Brier skill (%)": 100 * (1 - bsc / brier_score_loss(ri_te, clim)),
                   "AUC": roc_auc_score(ri_te, p) if m != "Climatology" else 0.5,
                   "Detected at P>=0.3 (%)": 100 * ((p >= 0.3) & (ri_te == 1)).sum() / ri_te.sum(),
                   "False alarms at P>=0.3 (%)": 100 * ((p >= 0.3) & (ri_te == 0)).sum() / max((p >= 0.3).sum(), 1)})
    RI = pd.DataFrame(rr)
    R.table("ri", RI, f"Rapid intensification (>= {a['ri_threshold']} kt in 24 h) probability forecasts", {"Brier score": "{:.4f}", "Brier skill (%)": "{:.0f}", "AUC": "{:.2f}",
            "Detected at P>=0.3 (%)": "{:.0f}", "False alarms at P>=0.3 (%)": "{:.0f}"})
    ri = RI.set_index("Model")
    for m, k in [("Logistic regression", "lr"), ("LightGBM", "gbm")]:
        R.scalar(f"auc_{k}", ri.loc[m, "AUC"], "{:.2f}")
        R.scalar(f"bss_{k}", ri.loc[m, "Brier skill (%)"], "{:.0f}")
        R.scalar(f"pod_{k}", ri.loc[m, "Detected at P>=0.3 (%)"], "{:.0f}")
        R.scalar(f"far_{k}", ri.loc[m, "False alarms at P>=0.3 (%)"], "{:.0f}")
    imp = pd.Series(gbm.booster_.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
    R.scalar("top_feature", imp.index[0], "{}")
    R.scalar("second_feature", imp.index[1], "{}")

    fig, axs = plots.figure(6.6, 3.0, ncols=2)
    axs[0].scatter(y_te, preds["LightGBM"], s=3, alpha=0.25, color=plots.SERIES[0])
    axs[0].plot([-80, 80], [-80, 80], color=plots.MUTED, linestyle="--", linewidth=0.8)
    axs[0].set_xlim(-80, 80); axs[0].set_ylim(-80, 80)
    axs[0].set_xlabel("Observed 24-h change (kt)")
    axs[0].set_ylabel("LightGBM forecast (kt)")
    imp_n = imp / imp.sum() * 100
    yy = np.arange(len(imp_n))[::-1]
    axs[1].barh(yy, imp_n.values, color=plots.SERIES[1], height=0.6)
    axs[1].set_yticks(yy, imp_n.index, fontsize=7)
    axs[1].set_xlabel("Share of gain importance (%)")
    fig.tight_layout()
    R.figure("intensity", plots.save(fig, root / "reports/figures/intensity"))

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
