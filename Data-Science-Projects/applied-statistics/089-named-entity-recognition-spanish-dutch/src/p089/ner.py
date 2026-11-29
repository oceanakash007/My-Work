"""Feature extraction for CRF NER and entity-level evaluation (conlleval-compatible span extraction)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

GROUPS = ("word", "shape", "context", "pos")


def shape(w: str) -> str:
    s = re.sub(r"[A-ZÀ-ÖØ-Þ]", "X", w)
    s = re.sub(r"[a-zß-öø-ÿ]", "x", s)
    s = re.sub(r"[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1", s)


def _tok(w: str, groups, pre: str) -> dict:
    f = {}
    if "word" in groups or pre == "":
        f[pre + "w"] = w.lower()
    if "shape" in groups:
        f[pre + "title"] = w.istitle()
        f[pre + "upper"] = w.isupper()
        f[pre + "digit"] = w.isdigit()
        f[pre + "shape"] = shape(w)
        if pre == "":
            for k in range(1, 5):
                f[f"suf{k}"] = w[-k:].lower()
                f[f"pre{k}"] = w[:k].lower()
            f["hyphen"] = "-" in w
    return f


def sent2features(sent, groups=GROUPS) -> list[dict]:
    """sent: list of (word, pos, ...) tuples. Returns one feature dict per token."""
    out = []
    n = len(sent)
    for i, tok in enumerate(sent):
        w, pos = tok[0], tok[1]
        f = {"bias": 1.0}
        f.update(_tok(w, groups, ""))
        if "pos" in groups:
            f["pos"] = pos
        if i == 0:
            f["BOS"] = True
        if i == n - 1:
            f["EOS"] = True
        if "context" in groups:
            for d in (-2, -1, 1, 2):
                j = i + d
                if 0 <= j < n:
                    f.update(_tok(sent[j][0], groups, f"{d:+d}:"))
                    if "pos" in groups and abs(d) == 1:
                        f[f"{d:+d}:pos"] = sent[j][1]
                    if abs(d) == 1:
                        f[f"{d:+d}:w"] = sent[j][0].lower()
        out.append(f)
    return out


def spans(tags) -> set:
    """Entity spans (type, start, end_exclusive) from IOB/IOB2 tags (I- after O or another type starts a new span)."""
    res, cur = set(), None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and (cur is None or cur[0] != t[2:])):
            if cur is not None:
                res.add((cur[0], cur[1], i))
                cur = None
            if t != "O":
                cur = (t[2:], i)
    return res


def prf(gold_seqs, pred_seqs, types=None):
    """Micro P/R/F1 over entity spans; also per-type F1. Each sequence's spans are indexed by sentence."""
    tp = fp = fn = 0
    per = defaultdict(lambda: [0, 0, 0])
    for k, (g, p) in enumerate(zip(gold_seqs, pred_seqs)):
        G, P = spans(g), spans(p)
        tp += len(G & P)
        fp += len(P - G)
        fn += len(G - P)
        for e in G & P:
            per[e[0]][0] += 1
        for e in P - G:
            per[e[0]][1] += 1
        for e in G - P:
            per[e[0]][2] += 1
    f = lambda a, b, c: 2 * a / (2 * a + b + c) if a else 0.0
    P = tp / (tp + fp) if tp + fp else 0.0
    Rr = tp / (tp + fn) if tp + fn else 0.0
    return {"p": P, "r": Rr, "f1": f(tp, fp, fn), "per_type": {t: f(*v) for t, v in per.items()}}


def boot_f1(gold_seqs, pred_seqs, B=500, seed=0):
    """Sentence-bootstrap CI for entity F1."""
    rng = np.random.default_rng(seed)
    stats = []
    for g, p in zip(gold_seqs, pred_seqs):
        G, P = spans(g), spans(p)
        stats.append((len(G & P), len(P - G), len(G - P)))
    S = np.array(stats)
    est = 2 * S[:, 0].sum() / (2 * S[:, 0].sum() + S[:, 1].sum() + S[:, 2].sum())
    bs = []
    for _ in range(B):
        s = S[rng.integers(0, len(S), len(S))].sum(0)
        bs.append(2 * s[0] / (2 * s[0] + s[1] + s[2]))
    return {"estimate": float(est), "ci_low": float(np.quantile(bs, .025)), "ci_high": float(np.quantile(bs, .975))}


def most_frequent_tagger(train_sents):
    """Baseline: each word gets its most frequent training tag; unknown words get O."""
    c = defaultdict(Counter)
    for s in train_sents:
        for tok in s:
            c[tok[0]][tok[-1]] += 1
    lut = {w: cc.most_common(1)[0][0] for w, cc in c.items()}
    return lambda sent: [lut.get(tok[0], "O") for tok in sent]
