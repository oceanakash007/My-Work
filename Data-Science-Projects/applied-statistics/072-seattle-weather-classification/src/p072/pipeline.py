"""Seattle daily weather labels (2012-2015): classification, label drift and achievable accuracy.

    python -m p072.pipeline --config config.yaml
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
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsr import env, plots, report
from dsr.fetch import fetch
from .features import make

CLASSES = ["sun", "rain", "fog", "drizzle", "snow"]


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    d = pd.read_csv(fetch(cfg["data"]["source"], root / "data")).sort_values("date").reset_index(drop=True)
    d["year"] = d.date.str[:4].astype(int)
    X = make(d).fillna(0)
    y = d.weather.to_numpy()
    R.scalar("n_days", len(d), "{:,d}")
    for c in CLASSES:
        R.scalar(f"pct_{c}", 100 * (y == c).mean(), "{:.1f}")
    # label audit
    ct = pd.crosstab(d.year, d.weather)[CLASSES]
    chi = stats.chi2_contingency(ct[["sun", "fog", "drizzle"]])
    R.scalar("chi_labels", chi[0], "{:.0f}")
    R.scalar("p_labels", chi[1], "{:.1e}")
    for yr in [2012, 2015]:
        for c in ["fog", "drizzle"]:
            R.scalar(f"{c}_{yr}", int(ct.loc[yr, c]), "{:d}")
    dry = d.precipitation == 0
    R.scalar("pct_dry_rain", 100 * ((y == "rain") & dry).sum() / (y == "rain").sum(), "{:.0f}")
    aud = ct.reset_index().rename(columns={"year": "Year"})
    R.table("labels", aud, "Weather labels by year", {c: "{:d}" for c in CLASSES} | {"Year": "{:d}"},
            note="Labels are dataset annotations; fog and drizzle frequencies change sharply between years.")

    models = {"Rule (wet -> rain, cold wet -> snow, else sun)": None,
              "Multinomial logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
              "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10, random_state=seed, verbose=-1, class_weight=None)}
    rule = np.where(X.wet == 1, np.where(X.tmax <= 2, "snow", "rain"), "sun")
    tr, te = d.year < a["test_year"], d.year == a["test_year"]
    rows = []
    for nm, m in models.items():
        if m is None:
            p_cv, p_te = rule, rule[te]
        else:
            p_cv = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
            p_te = m.fit(X[tr], y[tr]).predict(X[te])
        rows.append({"Model": nm, "Accuracy, random 5-fold CV (%)": 100 * accuracy_score(y, p_cv),
                     "Accuracy, 2015 hold-out (%)": 100 * accuracy_score(y[te], p_te),
                     "Balanced accuracy, 2015 (%)": 100 * balanced_accuracy_score(y[te], p_te),
                     "Macro F1, 2015": f1_score(y[te], p_te, average="macro")})
        if nm == "LightGBM":
            lab = [c for c in CLASSES if c in set(y[te]) | set(p_te)]
            cm = pd.crosstab(pd.Series(y[te], name="Observed"), pd.Series(p_te, name="Predicted")).reindex(index=lab, columns=lab, fill_value=0)
            R.scalar("fog_recall", 100 * cm.loc["fog", "fog"] / cm.loc["fog"].sum(), "{:.0f}")
            R.scalar("fog_as_sun", 100 * cm.loc["fog", "sun"] / cm.loc["fog"].sum(), "{:.0f}")
    T = pd.DataFrame(rows)
    R.table("models", T, "Classification of daily weather labels", {c: "{:.1f}" for c in T.columns if "%" in c} | {"Macro F1, 2015": "{:.2f}"},
            note="Random cross-validation mixes years; the 2015 hold-out trains on 2012-2014.")
    t = T.set_index("Model")
    for nm, k in zip(models, ["rule", "lr", "gbm"]):
        R.scalar(f"cv_{k}", t.loc[nm, "Accuracy, random 5-fold CV (%)"], "{:.1f}")
        R.scalar(f"ho_{k}", t.loc[nm, "Accuracy, 2015 hold-out (%)"], "{:.1f}")
        R.scalar(f"bal_{k}", t.loc[nm, "Balanced accuracy, 2015 (%)"], "{:.1f}")
    # ceiling: dry-day labels are not separable -> best constant for dry days in 2015
    dte = d[te & dry]
    R.scalar("dry_majority_2015", 100 * dte.weather.value_counts(normalize=True).iloc[0], "{:.0f}")

    fig, ax = plots.figure(5.0, 3.0)
    share = ct.div(ct.sum(1), axis=0) * 100
    for c, col in zip(CLASSES, [plots.SERIES[3], plots.SERIES[0], plots.NEUTRAL, plots.SERIES[2], plots.SERIES[1]]):
        ax.plot(share.index, share[c], marker="o", color=col, label=c)
    ax.set_xticks(share.index)
    ax.set_ylabel("Share of days (%)")
    ax.legend(fontsize=7, frameon=False, ncols=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    R.figure("labels", plots.save(fig, root / "reports/figures/labels"))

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
