"""Emoticon leakage in distant-supervision tweet sentiment (NLTK twitter_samples).

    python -m p086.pipeline --config config.yaml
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
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from dsr import env, plots, report
from dsr.fetch import nltk_corpus
from .emo import has_neg, has_pos, normalise, rule, strip, wilson


class Model:
    def __init__(self, C):
        self.C = C

    def fit(self, texts, y):
        self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True, token_pattern=r"\S+")
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        X = hstack([self.w.fit_transform(texts), self.c.fit_transform(texts)]).tocsr()
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit(X, y)
        return self

    def predict(self, texts):
        return self.m.predict(hstack([self.w.transform(texts), self.c.transform(texts)]).tocsr())

    def top(self, n):
        names = np.r_[["w:" + t for t in self.w.get_feature_names_out()], ["c:" + t for t in self.c.get_feature_names_out()]]
        co = self.m.coef_[0]
        o = np.argsort(co)
        return list(names[o[::-1][:n]]), list(names[o[:n]])


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    for c in ["twitter_samples", "sentence_polarity", "opinion_lexicon"]:
        nltk.data.path.append(str(nltk_corpus(c, root / "data")))
    from nltk.corpus import opinion_lexicon, sentence_polarity, twitter_samples
    pos = twitter_samples.strings("positive_tweets.json")
    neg = twitter_samples.strings("negative_tweets.json")
    D = pd.DataFrame({"raw": pos + neg, "y": [1] * len(pos) + [0] * len(neg)})
    D["text"] = D.raw.map(normalise)
    D["stripped"] = D.text.map(strip)
    D["nopunct"] = D.stripped.str.replace(r"[^\w\s#']", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    D["has_p"] = D.raw.map(has_pos)
    D["has_n"] = D.raw.map(has_neg)
    R.scalar("n_tweets", len(D), "{:,d}")

    # label audit
    aud = []
    for lab, g in D.groupby("y", sort=False):
        aud.append({"Label": "Positive" if lab else "Negative", "Tweets": len(g),
                    "Positive emoticon (%)": 100 * g.has_p.mean(), "Negative emoticon (%)": 100 * g.has_n.mean(),
                    "No emoticon detected (%)": 100 * (~g.has_p & ~g.has_n).mean(),
                    "Empty after stripping (%)": 100 * (g.stripped.str.len() == 0).mean()})
    Au = pd.DataFrame(aud)
    R.table("audit", Au, "Emoticons in the two label classes",
            {"Tweets": "{:,d}", "Positive emoticon (%)": "{:.1f}", "Negative emoticon (%)": "{:.1f}",
             "No emoticon detected (%)": "{:.1f}", "Empty after stripping (%)": "{:.1f}"})
    R.scalar("pos_pe", Au.iloc[0, 2], "{:.1f}")
    R.scalar("neg_ne", Au.iloc[1, 3], "{:.1f}")
    R.scalar("pos_none", Au.iloc[0, 4], "{:.1f}")
    R.scalar("neg_none", Au.iloc[1, 4], "{:.1f}")
    r = rule(D.raw)
    cov = r >= 0
    R.scalar("rule_cov", 100 * cov.mean(), "{:.1f}")
    R.scalar("rule_acc", 100 * (r[cov] == D.y[cov]).mean(), "{:.1f}")
    fol = D.stripped.str.contains(r"\bfollow", case=False)
    R.scalar("follow_pos", 100 * fol[D.y == 1].mean(), "{:.1f}")
    R.scalar("follow_neg", 100 * fol[D.y == 0].mean(), "{:.1f}")
    groups = pd.factorize(D.stripped.str.lower())[0]
    R.scalar("n_dup", int(len(D) - len(np.unique(groups))), "{:d}")

    # grouped CV: full vs stripped text
    cv = StratifiedGroupKFold(n_splits=a["folds"], shuffle=True, random_state=seed)
    preds = {k: np.zeros(len(D), int) for k in ["text", "stripped", "nopunct"]}
    with env.timer(timing, "cv_seconds"):
        for tr, te in cv.split(D, D.y, groups):
            for k in preds:
                m = Model(a["C"]).fit(D[k].iloc[tr], D.y.iloc[tr])
                preds[k][te] = m.predict(D[k].iloc[te])
    rows = []

    def add(setting, train, test, k, n):
        w = wilson(k, n)
        rows.append({"Evaluation": setting, "Training text": train, "Test text": test, "n": n,
                     "Accuracy (%)": 100 * w["estimate"], "95% CI": f"{100*w['ci_low']:.1f}--{100*w['ci_high']:.1f}"})
        return w

    w_full = add("Tweets, 5-fold CV", "Full", "Full", int((preds["text"] == D.y).sum()), len(D))
    w_str = add("Tweets, 5-fold CV", "Emoticons removed", "Emoticons removed", int((preds["stripped"] == D.y).sum()), len(D))
    w_np = add("Tweets, 5-fold CV", "Emoticons and punctuation removed", "Emoticons and punctuation removed", int((preds["nopunct"] == D.y).sum()), len(D))
    R.estimate("cv_np", {k: 100 * v for k, v in w_np.items()}, "{:.1f}")
    R.estimate("cv_full", {k: 100 * v for k, v in w_full.items()}, "{:.1f}")
    R.estimate("cv_strip", {k: 100 * v for k, v in w_str.items()}, "{:.1f}")
    # cross-condition: full-text model tested on stripped text
    cross = np.zeros(len(D), int)
    for tr, te in cv.split(D, D.y, groups):
        m = Model(a["C"]).fit(D.text.iloc[tr], D.y.iloc[tr])
        cross[te] = m.predict(D.stripped.iloc[te])
    w_cross = add("Tweets, 5-fold CV", "Full", "Emoticons removed", int((cross == D.y).sum()), len(D))
    R.estimate("cv_cross", {k: 100 * v for k, v in w_cross.items()}, "{:.1f}")

    # lexicon baseline on stripped tweets
    P, N = set(opinion_lexicon.positive()), set(opinion_lexicon.negative())
    def lex(t):
        toks = t.lower().split()
        return sum(w in P for w in toks) - sum(w in N for w in toks)
    s = D.stripped.map(lex).to_numpy()
    lex_cov = s != 0
    R.scalar("lex_cov", 100 * lex_cov.mean(), "{:.1f}")
    R.scalar("lex_acc_cov", 100 * ((s[lex_cov] > 0) == D.y[lex_cov]).mean(), "{:.1f}")

    # transfer to movie-review sentences
    S = pd.DataFrame({"text": [" ".join(x) for x in sentence_polarity.sents(categories="pos")] +
                              [" ".join(x) for x in sentence_polarity.sents(categories="neg")]})
    S["y"] = [1] * len(sentence_polarity.sents(categories="pos")) + [0] * len(sentence_polarity.sents(categories="neg"))
    R.scalar("n_sent", len(S), "{:,d}")
    with env.timer(timing, "transfer_seconds"):
        m_full = Model(a["C"]).fit(D.text, D.y)
        m_str = Model(a["C"]).fit(D.stripped, D.y)
        m_np = Model(a["C"]).fit(D.nopunct, D.y)
        wt_full = add("Movie-review sentences", "Full tweets", "Sentences", int((m_full.predict(S.text) == S.y).sum()), len(S))
        wt_str = add("Movie-review sentences", "Tweets, emoticons removed", "Sentences", int((m_str.predict(S.text) == S.y).sum()), len(S))
        S["np"] = S.text.str.replace(r"[^\w\s#']", " ", regex=True)
        wt_np = add("Movie-review sentences", "Tweets, emoticons and punctuation removed", "Sentences, punctuation removed", int((m_np.predict(S.np) == S.y).sum()), len(S))
        ps = np.zeros(len(S), int)
        from sklearn.model_selection import StratifiedKFold
        for tr, te in StratifiedKFold(a["folds"], shuffle=True, random_state=seed).split(S, S.y):
            ps[te] = Model(a["C"]).fit(S.text.iloc[tr], S.y.iloc[tr]).predict(S.text.iloc[te])
        wt_in = add("Movie-review sentences", "Sentences (5-fold CV)", "Sentences", int((ps == S.y).sum()), len(S))
        sl = np.array([lex(t) for t in S.text])
        lex_pred = np.where(sl != 0, (sl > 0).astype(int), np.random.default_rng(seed).integers(0, 2, len(S)))
        wl = add("Movie-review sentences", "Opinion lexicon (no training)", "Sentences", int((lex_pred == S.y).sum()), len(S))
    for nm, w in [("tr_full", wt_full), ("tr_strip", wt_str), ("tr_np", wt_np), ("tr_in", wt_in), ("tr_lex", wl)]:
        R.estimate(nm, {k: 100 * v for k, v in w.items()}, "{:.1f}")
    T = pd.DataFrame(rows)
    R.table("acc", T, "Accuracy of word and character n-gram logistic regression under different training and test conditions",
            {"n": "{:,d}", "Accuracy (%)": "{:.1f}"},
            note="CV folds group identical emoticon-stripped texts. Lexicon ties on sentences are broken at random.")

    top_pos, top_neg = m_full.top(a["n_top"])
    emo_chars = set(":;=()[]<3")
    is_emo = lambda f: any(ch in f[2:] for ch in ":;=()[]")
    R.scalar("top_emo", sum(map(is_emo, top_pos + top_neg)), "{:d}")
    R.scalar("n_top_all", 2 * a["n_top"], "{:d}")
    sp, sn = m_str.top(a["n_top"])
    R.scalar("top_emo_strip", sum(map(is_emo, sp + sn)), "{:d}")
    sp2, sn2 = m_np.top(8)
    R.meta.update({"top_full_pos": top_pos, "top_full_neg": top_neg, "top_strip_pos": sp, "top_strip_neg": sn, "top_np_pos": sp2, "top_np_neg": sn2})

    fig, ax = plots.figure(6.2, 2.9)
    lab = ["Full", "Emoticons\nremoved", "+ punct.\nremoved", "Full model,\nstripped test",
           "Full", "Emoticons\nremoved", "+ punct.\nremoved", "In-domain\nCV", "Lexicon"]
    vals = T["Accuracy (%)"].to_numpy()
    cols = [plots.SERIES[0]] * 4 + [plots.SERIES[1]] * 5
    ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=7)
    ax.axhline(50, color=plots.NEUTRAL, lw=1, ls=":")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(lab, fontsize=6)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.text(1.5, 103, "Tweets (5-fold CV)", ha="center", fontsize=7, color=plots.SERIES[0])
    ax.text(6, 103, "Movie-review sentences", ha="center", fontsize=7, color=plots.SERIES[1])
    R.figure("acc", plots.save(fig, root / "reports/figures/acc"))

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.meta.update({"config": cfg, "versions": env.versions(), "timing": timing})
    R.write()
    print((root / "reports/results.md").read_text())
    print(json.dumps(R.meta.get("top_full_pos")), json.dumps(R.meta.get("top_full_neg")))
    print(json.dumps(sp), json.dumps(sn))
    print(json.dumps(sp2), json.dumps(sn2))
    print(json.dumps(timing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
