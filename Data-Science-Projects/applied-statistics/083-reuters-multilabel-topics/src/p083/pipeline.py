"""Reuters-21578 (ModApte, NLTK): one-vs-rest linear classifiers and the rare-label problem.

    python -m p083.pipeline --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

from dsr import env, plots, report
from dsr.fetch import nltk_corpus
from .thresh import best_threshold


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    nltk.data.path.append(str(nltk_corpus("reuters", root / "data")))
    from nltk.corpus import reuters
    tr_ids = [f for f in reuters.fileids() if f.startswith("training/")]
    te_ids = [f for f in reuters.fileids() if f.startswith("test/")]
    Ytr_l = [reuters.categories(f) for f in tr_ids]
    Yte_l = [reuters.categories(f) for f in te_ids]
    mlb = MultiLabelBinarizer().fit(Ytr_l + Yte_l)
    Ytr, Yte = mlb.transform(Ytr_l), mlb.transform(Yte_l)
    keep = (Ytr.sum(0) >= a["min_train_docs"]) & (Yte.sum(0) >= 1)
    Ytr, Yte = Ytr[:, keep], Yte[:, keep]
    labels = mlb.classes_[keep]
    R.scalar("n_train", len(tr_ids), "{:,d}")
    R.scalar("n_test", len(te_ids), "{:,d}")
    R.scalar("n_labels", len(labels), "{:d}")
    R.scalar("cardinality", float(Ytr.sum(1).mean()), "{:.2f}")
    freq = Ytr.sum(0)
    R.scalar("top10_share", 100 * np.sort(freq)[::-1][:10].sum() / freq.sum(), "{:.0f}")
    R.scalar("n_rare", int((freq < 10).sum()), "{:d}")

    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
    Xtr = vec.fit_transform([reuters.raw(f) for f in tr_ids])
    Xte = vec.transform([reuters.raw(f) for f in te_ids])
    clf = OneVsRestClassifier(LinearSVC(C=a["C"]), n_jobs=2)
    with env.timer(timing, "fit_seconds"):
        clf.fit(Xtr, Ytr)
        S = clf.decision_function(Xte)
        Scv = cross_val_predict(OneVsRestClassifier(LinearSVC(C=a["C"]), n_jobs=2), Xtr, Ytr, cv=KFold(3, shuffle=True, random_state=seed), method="decision_function")
    P0 = (S > 0).astype(int)
    thr = np.array([best_threshold(Ytr[:, j], Scv[:, j]) if Ytr[:, j].sum() >= 2 else 0.0 for j in range(Ytr.shape[1])])
    P1 = (S > thr).astype(int)
    # ensure at least one label per doc (top-scoring) as a third variant
    P2 = P1.copy()
    empty = P2.sum(1) == 0
    P2[np.flatnonzero(empty), S[empty].argmax(1)] = 1
    rows = []
    for nm, P in [("Default threshold (0)", P0), ("Per-label tuned thresholds", P1), ("Tuned + at least one label", P2)]:
        rows.append({"Decision rule": nm, "Micro-F1": f1_score(Yte, P, average="micro"), "Macro-F1": f1_score(Yte, P, average="macro", zero_division=0),
                     "Documents with no label (%)": 100 * (P.sum(1) == 0).mean()})
    T = pd.DataFrame(rows)
    R.table("rules", T, f"One-vs-rest linear SVM on Reuters-21578 ModApte ({len(labels)} categories, {len(te_ids):,} test documents)",
            {"Micro-F1": "{:.3f}", "Macro-F1": "{:.3f}", "Documents with no label (%)": "{:.1f}"},
            note="Per-label thresholds chosen to maximise F1 in 3-fold cross-validation on the training set.")
    for i, k in enumerate(["def", "tuned", "one"]):
        R.scalar(f"micro_{k}", T.iloc[i]["Micro-F1"], "{:.3f}")
        R.scalar(f"macro_{k}", T.iloc[i]["Macro-F1"], "{:.3f}")
        R.scalar(f"empty_{k}", T.iloc[i]["Documents with no label (%)"], "{:.1f}")
    # per-label F1 vs frequency
    f1_def = f1_score(Yte, P0, average=None, zero_division=0)
    f1_tun = f1_score(Yte, P1, average=None, zero_division=0)
    bins = pd.cut(freq, [0, 9, 49, 199, 10000], labels=["1-9", "10-49", "50-199", "200+"])
    B = pd.DataFrame({"bin": bins, "def": f1_def, "tun": f1_tun}).groupby("bin").agg(n=("def", "size"), d=("def", "mean"), t=("tun", "mean")).reset_index()
    B.columns = ["Training documents per label", "Labels", "Mean F1 (default)", "Mean F1 (tuned)"]
    R.table("freq", B, "Per-label F1 by label frequency", {"Labels": "{:d}", "Mean F1 (default)": "{:.3f}", "Mean F1 (tuned)": "{:.3f}"})
    R.scalar("rho_freq_f1", stats.spearmanr(freq, f1_def)[0], "{:.2f}")
    R.scalar("f1_rare_def", float(B.iloc[0, 2]), "{:.2f}")
    R.scalar("f1_rare_tun", float(B.iloc[0, 3]), "{:.2f}")
    R.scalar("f1_common", float(B.iloc[-1, 2]), "{:.2f}")
    R.scalar("n_zero_f1", int((f1_def == 0).sum()), "{:d}")

    fig, ax = plots.figure(5.0, 3.0)
    ax.scatter(freq, f1_def, s=10, color=plots.NEUTRAL, label="Default threshold")
    ax.scatter(freq, f1_tun, s=10, color=plots.SERIES[0], label="Tuned threshold")
    ax.set_xscale("log")
    ax.set_xlabel("Training documents with the label")
    ax.set_ylabel("Test F1")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    R.figure("freq", plots.save(fig, root / "reports/figures/freq"))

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
