"""Movie-review sentiment models applied to product-review sentences: shift, lexicons and target labels.

    python -m p082.pipeline --config config.yaml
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import cross_val_score

from dsr import env, plots, report
from dsr.fetch import nltk_corpus
from .data import lexicon_score, product_sentences


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    rng = np.random.default_rng(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    for spec in [cfg["data"]["source"], cfg["data"]["lexicon"]] + cfg["data"]["target"]:
        nltk.data.path.append(str(nltk_corpus(spec.split(":")[1], root / "data")))
    from nltk.corpus import movie_reviews, opinion_lexicon, product_reviews_1, product_reviews_2
    mdocs = [" ".join(movie_reviews.words(f)).lower() for f in movie_reviews.fileids()]
    my = np.array([int(movie_reviews.categories(f)[0] == "pos") for f in movie_reviews.fileids()])
    pt, py, pp = [], [], []
    for c in [product_reviews_1, product_reviews_2]:
        t, l, p = product_sentences(c)
        pt += t; py += l; pp += p
    py = np.array(py)
    R.scalar("n_movie", len(mdocs), "{:,d}")
    R.scalar("n_sent", len(pt), "{:,d}")
    R.scalar("n_products", len(set(pp)), "{:d}")
    R.scalar("pct_pos_target", 100 * py.mean(), "{:.0f}")
    R.scalar("movie_len", float(np.mean([len(x.split()) for x in mdocs])), "{:.0f}")
    R.scalar("sent_len", float(np.mean([len(x.split()) for x in pt])), "{:.0f}")

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xm = vec.fit_transform(mdocs)
    clf = LogisticRegression(C=10, max_iter=3000)
    R.scalar("acc_movie_cv", 100 * cross_val_score(clf, Xm, my, cv=5).mean(), "{:.1f}")
    clf.fit(Xm, my)
    idx = rng.permutation(len(pt))
    te = idx[: int(a["test_frac"] * len(pt))]
    pool = idx[int(a["test_frac"] * len(pt)):]
    Xt = vec.transform([pt[i] for i in te])
    yt = py[te]
    p_src = clf.predict_proba(Xt)[:, 1]
    # threshold re-centred to target prior (label-shift correction using the unlabeled target prior is unavailable; use 0.5 and prior-matched)
    thr = np.quantile(p_src, 1 - py[pool].mean())
    rows = [{"Model": "Movie-trained logistic (threshold 0.5)", "Target labels": 0, "Accuracy (%)": 100 * accuracy_score(yt, p_src > 0.5),
             "Balanced accuracy (%)": 100 * balanced_accuracy_score(yt, p_src > 0.5), "AUC": roc_auc_score(yt, p_src)},
            {"Model": "Movie-trained logistic (prior-matched threshold)", "Target labels": 0, "Accuracy (%)": 100 * accuracy_score(yt, p_src > thr),
             "Balanced accuracy (%)": 100 * balanced_accuracy_score(yt, p_src > thr), "AUC": roc_auc_score(yt, p_src)}]
    pos, neg = set(opinion_lexicon.positive()), set(opinion_lexicon.negative())
    ls = np.array([lexicon_score(pt[i], pos, neg) for i in te])
    lp = np.where(ls > 0, 1, np.where(ls < 0, 0, int(py[pool].mean() > 0.5)))
    rows.append({"Model": "Opinion lexicon (Hu and Liu)", "Target labels": 0, "Accuracy (%)": 100 * accuracy_score(yt, lp),
                 "Balanced accuracy (%)": 100 * balanced_accuracy_score(yt, lp), "AUC": roc_auc_score(yt, ls + 1e-3 * rng.normal(size=len(ls)))})
    R.scalar("pct_lex_ties", 100 * (ls == 0).mean(), "{:.0f}")
    # learning curves: target-only vs source+target
    curve = []
    with env.timer(timing, "fit_seconds"):
        for n in a["target_budgets"][1:]:
            acc_t, acc_c = [], []
            for r in range(a["n_repeats"]):
                sel = rng.choice(pool, n, replace=False)
                if len(set(py[sel])) < 2:
                    continue
                v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit([pt[i] for i in sel])
                m2 = LogisticRegression(C=10, max_iter=3000).fit(v2.transform([pt[i] for i in sel]), py[sel])
                acc_t.append(balanced_accuracy_score(yt, m2.predict(v2.transform([pt[i] for i in te]))))
                Xc = vec.transform([pt[i] for i in sel])
                from scipy.sparse import vstack
                w = np.r_[np.ones(len(my)), np.full(n, 5.0)]
                m3 = LogisticRegression(C=10, max_iter=3000).fit(vstack([Xm, Xc]), np.r_[my, py[sel]], sample_weight=w)
                acc_c.append(balanced_accuracy_score(yt, m3.predict(Xt)))
            curve.append({"n": n, "target_only": 100 * np.mean(acc_t), "combined": 100 * np.mean(acc_c)})
    C = pd.DataFrame(curve)
    for _, r in C.iterrows():
        R.scalar(f"bal_t_{int(r.n)}", r.target_only, "{:.1f}")
        R.scalar(f"bal_c_{int(r.n)}", r.combined, "{:.1f}")
    # in-domain upper bound with the full pool
    v4 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([pt[i] for i in pool])
    m4 = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(v4.transform([pt[i] for i in pool]), py[pool])
    p4 = m4.predict_proba(v4.transform([pt[i] for i in te]))[:, 1]
    rows.append({"Model": "In-domain logistic (all pool labels)", "Target labels": len(pool), "Accuracy (%)": 100 * accuracy_score(yt, p4 > 0.5),
                 "Balanced accuracy (%)": 100 * balanced_accuracy_score(yt, p4 > 0.5), "AUC": roc_auc_score(yt, p4)})
    T = pd.DataFrame(rows)
    R.table("models", T, f"Sentiment of {len(te):,} held-out product-review sentences", {"Target labels": "{:,d}", "Accuracy (%)": "{:.1f}", "Balanced accuracy (%)": "{:.1f}", "AUC": "{:.3f}"},
            note=f"Positive sentences are {100 * py.mean():.0f}% of the target data; balanced accuracy averages accuracy on positive and negative sentences.")
    t = T.set_index("Model")
    for nm, k in [("Movie-trained logistic (threshold 0.5)", "src"), ("Movie-trained logistic (prior-matched threshold)", "srcpm"), ("Opinion lexicon (Hu and Liu)", "lex"), ("In-domain logistic (all pool labels)", "ind")]:
        R.scalar(f"bal_{k}", t.loc[nm, "Balanced accuracy (%)"], "{:.1f}")
        R.scalar(f"auc_{k}", t.loc[nm, "AUC"], "{:.3f}")
        R.scalar(f"acc_{k}", t.loc[nm, "Accuracy (%)"], "{:.1f}")
    R.scalar("n_pool", len(pool), "{:,d}")

    fig, ax = plots.figure(5.0, 3.0)
    ax.plot(C.n, C.target_only, marker="o", color=plots.SERIES[0], label="Target labels only")
    ax.plot(C.n, C.combined, marker="s", color=plots.SERIES[1], label="Movie + target labels")
    ax.axhline(t.loc["Opinion lexicon (Hu and Liu)", "Balanced accuracy (%)"], color=plots.SERIES[2], linestyle="--", label="Opinion lexicon")
    ax.axhline(t.loc["Movie-trained logistic (threshold 0.5)", "Balanced accuracy (%)"], color=plots.NEUTRAL, linestyle=":", label="Movie only")
    ax.set_xscale("log")
    ax.set_xlabel("Labelled product sentences")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    R.figure("curve", plots.save(fig, root / "reports/figures/curve"))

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
