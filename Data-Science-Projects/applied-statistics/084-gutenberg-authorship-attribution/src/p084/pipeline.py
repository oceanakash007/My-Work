"""Authorship attribution on the NLTK Project Gutenberg selection: how short can a passage be?

    python -m p084.pipeline --config config.yaml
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from dsr import env, plots, report
from dsr.fetch import nltk_corpus
from .stylo import Delta, chunks, cluster_boot_mean, mfw, rel_freq, tokens


class SVM:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.m = LinearSVC(C=0.1, random_state=self.seed).fit(self.sc.transform(X), y)
        return self

    def predict(self, X):
        return self.m.predict(self.sc.transform(X))


def make(name, seed):
    return {"Burrows Delta": lambda: Delta("burrows"), "Cosine Delta": lambda: Delta("cosine"), "Linear SVM": lambda: SVM(seed)}[name]()


def run(config_path="config.yaml", project_dir="."):
    warnings.simplefilter("ignore")
    cfg = yaml.safe_load(Path(config_path).read_text())
    a, seed = cfg["analysis"], cfg["seed"]
    env.seed_everything(seed)
    t0, timing = time.time(), {}
    root = Path(project_dir)
    R = report.Results(project_dir)

    nltk.data.path.append(str(nltk_corpus("gutenberg", root / "data")))
    from nltk.corpus import gutenberg
    books = {f[:-4]: tokens(gutenberg.raw(f)) for f in gutenberg.fileids()}
    author = {b: b.split("-")[0] for b in books}
    authors = sorted(set(author.values()))
    test_books = [b for b in books if sum(author[x] == author[b] for x in books) >= 2]
    R.scalar("n_books", len(books), "{:d}")
    R.scalar("n_authors", len(authors), "{:d}")
    R.scalar("n_test_books", len(test_books), "{:d}")
    R.scalar("n_tokens", sum(map(len, books.values())), "{:,d}")
    ts, cap, K = a["train_chunk"], a["train_cap"], a["mfw"]

    def train_set(exclude):
        ch, y = [], []
        for au in authors:
            bs = [b for b in books if author[b] == au and b != exclude]
            per = cap // len(bs)
            for b in bs:
                c = chunks(books[b], ts, max_n=per)
                ch += c
                y += [au] * len(c)
        return ch, np.array(y)

    rows = []
    with env.timer(timing, "lbo_seconds"):
        for b in test_books:
            ch, y = train_set(b)
            vocab = mfw(ch, K)
            Xtr = rel_freq(ch, vocab)
            models = {m: make(m, seed).fit(Xtr, y) for m in a["methods"]}
            for L in a["lengths"]:
                tc = chunks(books[b], L, max_n=a["test_cap"])
                if not tc:
                    continue
                Xte = rel_freq(tc, vocab)
                for m, mod in models.items():
                    p = mod.predict(Xte)
                    for pi in p:
                        rows.append({"book": b, "author": author[b], "L": L, "method": m, "pred": pi, "ok": pi == author[b]})
    D = pd.DataFrame(rows)

    # accuracy by length and method (book-weighted, book-cluster bootstrap)
    acc = []
    for (m, L), g in D.groupby(["method", "L"]):
        e = cluster_boot_mean(g["ok"].to_numpy(float), g["book"].to_numpy(), seed=seed)
        acc.append({"method": m, "L": L, **e, "chunks": len(g)})
    A = pd.DataFrame(acc)
    W = A.pivot(index="L", columns="method", values="estimate").reset_index()
    W.columns.name = None
    W = W.rename(columns={"L": "Passage length (words)"})
    W[a["methods"]] = 100 * W[a["methods"]]
    W.insert(1, "Test chunks", A[A.method == a["methods"][0]].set_index("L")["chunks"].to_numpy())
    R.table("length", W, f"Leave-one-book-out attribution accuracy (percent) among {len(authors)} candidate authors",
            {"Passage length (words)": "{:,d}", "Test chunks": "{:d}", **{m: "{:.1f}" for m in a["methods"]}},
            note=f"Mean over the {len(test_books)} held-out books of the share of chunks attributed to the true author; {K} most frequent words; chance = {100/len(authors):.1f} percent.")
    for m, tag in zip(a["methods"], ["bur", "cos", "svm"]):
        for L in a["lengths"]:
            r = A[(A.method == m) & (A.L == L)]
            if len(r):
                R.estimate(f"{tag}_{L}", r.iloc[0][["estimate", "ci_low", "ci_high"]].mul(100).to_dict(), "{:.0f}")
        ok = A[(A.method == m) & (A.estimate >= a["target"])]
        R.scalar(f"{tag}_minlen", int(ok.L.min()) if len(ok) else -1, "{:,d}")
    R.scalar("chance", 100 / len(authors), "{:.1f}")

    # per-book breakdown at a reference length
    Lr = a["ref_length"]
    best = a["ref_method"]
    g = D[(D.L == Lr) & (D.method == best)]
    pb = []
    for bk, gg in g.groupby("book"):
        wrong = gg.loc[~gg.ok, "pred"]
        pb.append({"Held-out book": bk, "Chunks": len(gg), "Accuracy (%)": 100 * gg.ok.mean(),
                   "Most common wrong attribution": wrong.value_counts().index[0] if len(wrong) else "none"})
    PB = pd.DataFrame(pb)
    R.table("books", PB, f"Per-book accuracy, {best}, {Lr:,d}-word passages",
            {"Chunks": "{:d}", "Accuracy (%)": "{:.0f}"})
    R.scalar("worst_book_acc", PB["Accuracy (%)"].min(), "{:.0f}")
    R.meta["worst_book"] = PB.loc[PB["Accuracy (%)"].idxmin(), "Held-out book"]

    # leakage: within-book split vs leave-book-out at the reference length
    with env.timer(timing, "leak_seconds"):
        okw = []
        for b in test_books:
            ch, y = train_set(b)
            blocks = chunks(books[b], ts)
            extra = blocks[0::2]
            te = sum([chunks(blk, Lr) for blk in blocks[1::2]], [])[: a["test_cap"]]
            ch2 = ch + extra
            y2 = np.r_[y, [author[b]] * len(extra)]
            vocab = mfw(ch2, K)
            mod = make(best, seed).fit(rel_freq(ch2, vocab), y2)
            p = mod.predict(rel_freq(te, vocab))
            okw.append(pd.DataFrame({"book": b, "ok": p == author[b]}))
        Wb = pd.concat(okw)
    e_w = cluster_boot_mean(Wb.ok.to_numpy(float), Wb.book.to_numpy(), seed=seed)
    R.estimate("within", {k: 100 * v for k, v in e_w.items()}, "{:.0f}")
    tag = {"Burrows Delta": "bur", "Cosine Delta": "cos", "Linear SVM": "svm"}[best]

    # MFW sensitivity at the reference length (cosine delta)
    sens = []
    with env.timer(timing, "mfw_seconds"):
        for k in a["mfw_grid"]:
            oks, grp = [], []
            for b in test_books:
                ch, y = train_set(b)
                vocab = mfw(ch, k)
                mod = Delta("cosine").fit(rel_freq(ch, vocab), y)
                tc = chunks(books[b], Lr, max_n=a["test_cap"])
                p = mod.predict(rel_freq(tc, vocab))
                oks += list(p == author[b])
                grp += [b] * len(p)
            e = cluster_boot_mean(np.array(oks, float), np.array(grp), seed=seed)
            sens.append({"MFW": k, "Accuracy (%)": 100 * e["estimate"], "95% CI": f"{100*e['ci_low']:.0f}--{100*e['ci_high']:.0f}"})
    S = pd.DataFrame(sens)
    R.table("mfw", S, f"Sensitivity to the number of most frequent words (cosine Delta, {Lr:,d}-word passages)",
            {"MFW": "{:d}", "Accuracy (%)": "{:.1f}"})
    R.scalar("mfw_min_acc", S["Accuracy (%)"].min(), "{:.0f}")
    R.scalar("mfw_max_acc", S["Accuracy (%)"].max(), "{:.0f}")

    fig, ax = plots.figure(5.0, 3.0)
    for i, m in enumerate(a["methods"]):
        s = A[A.method == m].sort_values("L")
        ax.plot(s.L, 100 * s.estimate, marker="o", ms=4, lw=1.5, color=plots.SERIES[i], label=m)
        ax.fill_between(s.L, 100 * s.ci_low, 100 * s.ci_high, color=plots.SERIES[i], alpha=0.12, lw=0)
    ax.axhline(100 / len(authors), color=plots.NEUTRAL, lw=1, ls=":")
    ax.text(a["lengths"][-2], 100 / len(authors) + 2, "chance", fontsize=7, color=plots.NEUTRAL)
    ax.set_xscale("log")
    ax.set_xlabel("Passage length (words)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.legend(fontsize=7, frameon=False, loc="center right")
    R.figure("length", plots.save(fig, root / "reports/figures/length"))

    timing["total_seconds"] = round(time.time() - t0, 1)
    R.scalar("runtime_min", timing["total_seconds"] / 60, "{:.1f}")
    R.meta.update({"config": cfg, "versions": env.versions(), "timing": timing, "test_books": test_books})
    R.write()
    print((root / "reports/results.md").read_text())
    print(json.dumps(timing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
