"""Load movie reviews (documents) and product-review sentences labelled from annotated feature opinions."""
from __future__ import annotations

import re


def product_sentences(corpus):
    texts, labels, product = [], [], []
    for fid in corpus.fileids():
        if fid.startswith("README"):
            continue
        for rev in corpus.reviews(fid):
            for line in rev.review_lines:
                score = 0
                for _, v in line.features:
                    m = re.match(r"\s*([+-]?\d+)", str(v))
                    if m:
                        score += int(m.group(1))
                if score != 0:
                    texts.append(" ".join(line.sent).lower())
                    labels.append(int(score > 0))
                    product.append(fid)
    return texts, labels, product


def lexicon_score(text: str, pos: set, neg: set) -> int:
    toks = text.split()
    return sum(t in pos for t in toks) - sum(t in neg for t in toks)
