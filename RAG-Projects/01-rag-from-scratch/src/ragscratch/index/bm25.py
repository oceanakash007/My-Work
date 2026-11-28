"""BM25 over a hand-rolled inverted index.

No `rank_bm25`. The whole scoring function is twelve lines and hiding it behind
an import is exactly the kind of thing this repo exists to avoid.

Scoring
-------
For query Q = {q1..qm} and document D:

    score(D, Q) = SUM_i  IDF(qi) * ( f(qi,D) * (k1 + 1) )
                           / ( f(qi,D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(qi) = ln( 1 + (N - n(qi) + 0.5) / (n(qi) + 0.5) )

where f(qi,D) is the term frequency in D, |D| the document length in tokens,
avgdl the mean document length, N the corpus size and n(qi) the number of
documents containing qi.

Reading the two parameters:

* k1 (default 1.5) controls term-frequency saturation. As f grows the numerator
  and denominator both grow, so the score asymptotes at IDF*(k1+1): the 20th
  occurrence of a word adds almost nothing over the 5th. Raising k1 delays
  saturation. k1=0 makes the score purely binary presence/absence.
* b (default 0.75) controls length normalisation. b=0 ignores document length
  entirely (long documents win by having more of everything); b=1 fully
  normalises. 0.75 is the empirical compromise from TREC.

The `+0.5` terms in IDF are the smoothing that keeps a term appearing in every
document from producing a negative score, and the outer `1 +` guarantees
IDF > 0 for all terms -- without it, a term in >half the corpus scores
negative under the classic Robertson/Sparck-Jones formula and can *penalise*
a document for containing a query word.

Why lexical retrieval is not optional
-------------------------------------
Dense embeddings are compressions. Rare, high-information strings -- part
numbers ("MX-4471-B"), error codes ("ECONNRESET"), legal citations
("29 U.S.C. section 207(a)"), people's surnames -- occupy almost no variance in the
embedding space and are routinely missed by pure-dense retrieval. BM25 gets
them exactly right because it is matching the literal token. That complementary
failure mode is the entire argument for hybrid search.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

# Kept short on purpose: over-aggressive stopword removal destroys phrase
# queries. These are the terms with near-zero discriminative power in English.
DEFAULT_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    ]
)


def tokenize(text: str, min_len: int = 2, stopwords: frozenset[str] | None = None) -> list[str]:
    """Lowercase word tokens, keeping internal hyphens/underscores/dots.

    Keeping them is deliberate: `mx-4471-b`, `snake_case_name` and `v1.2.3` are
    single high-information tokens, and splitting them is how a lexical
    retriever loses the very queries it is supposed to win.
    """
    stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords
    return [
        token
        for token in _TOKEN.findall(text.lower())
        if len(token) >= min_len and token not in stopwords
    ]


@dataclass
class BM25Index:
    """An inverted index with BM25 scoring.

    Memory layout:
        postings[term] -> {doc_ordinal: term_frequency}
        doc_len[ordinal] -> token count
        doc_ids[ordinal] -> chunk_id
    """

    k1: float = 1.5
    b: float = 0.75
    min_token_len: int = 2
    use_stopwords: bool = True

    postings: dict[str, dict[int, int]] = field(default_factory=lambda: defaultdict(dict))
    doc_len: list[int] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)
    _ordinal_of: dict[str, int] = field(default_factory=dict)
    _total_len: int = 0

    # ------------------------------------------------------------------ #

    @property
    def size(self) -> int:
        """Number of LIVE documents.

        Deliberately not `len(self.doc_ids)`: that list keeps tombstoned slots
        so surviving ordinals stay stable, and counting them would inflate N in
        the IDF formula. After deleting half a corpus every IDF would be
        silently wrong, with nothing failing.
        """
        return len(self._ordinal_of)

    @property
    def avgdl(self) -> float:
        return (self._total_len / self.size) if self.size else 0.0

    @property
    def _stopwords(self) -> frozenset[str] | None:
        return DEFAULT_STOPWORDS if self.use_stopwords else frozenset()

    def _tokenize(self, text: str) -> list[str]:
        return tokenize(text, min_len=self.min_token_len, stopwords=self._stopwords)

    # ------------------------------------------------------------------ #

    def add(self, chunk_id: str, text: str) -> None:
        """Add or replace a document. Replacing is O(unique terms in old doc)."""
        if chunk_id in self._ordinal_of:
            self.remove(chunk_id)

        tokens = self._tokenize(text)
        ordinal = len(self.doc_ids)
        self.doc_ids.append(chunk_id)
        self.doc_len.append(len(tokens))
        self._ordinal_of[chunk_id] = ordinal
        self._total_len += len(tokens)

        for term, tf in Counter(tokens).items():
            self.postings[term][ordinal] = tf

    def add_many(self, items: list[tuple[str, str]]) -> None:
        for chunk_id, text in items:
            self.add(chunk_id, text)

    def remove(self, chunk_id: str) -> bool:
        """Tombstone a document. The ordinal slot is kept so other ordinals stay
        stable; `compact()` reclaims the space."""
        ordinal = self._ordinal_of.pop(chunk_id, None)
        if ordinal is None:
            return False
        self._total_len -= self.doc_len[ordinal]
        self.doc_len[ordinal] = 0
        self.doc_ids[ordinal] = ""
        for term in list(self.postings):
            if self.postings[term].pop(ordinal, None) is not None and not self.postings[term]:
                del self.postings[term]
        return True

    def compact(self) -> None:
        """Rebuild without tombstones. Cheap enough to run after a bulk delete."""
        live = [(cid, ordinal) for cid, ordinal in self._ordinal_of.items()]
        old_postings = self.postings
        remap = {old: new for new, (_cid, old) in enumerate(live)}

        self.doc_ids = [cid for cid, _ in live]
        self.doc_len = [self.doc_len[old] for _cid, old in live]
        self._ordinal_of = {cid: new for new, (cid, _old) in enumerate(live)}
        self._total_len = sum(self.doc_len)
        self.postings = defaultdict(dict)
        for term, plist in old_postings.items():
            remapped = {remap[o]: tf for o, tf in plist.items() if o in remap}
            if remapped:
                self.postings[term] = remapped

    # ------------------------------------------------------------------ #

    def idf(self, term: str) -> float:
        n = len(self.postings.get(term, {}))
        if n == 0:
            return 0.0
        return math.log(1.0 + (self.size - n + 0.5) / (n + 0.5))

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Return [(chunk_id, score)] sorted by descending BM25 score.

        Only documents in the postings lists of query terms are scored --
        that is the whole point of an inverted index. Complexity is
        O(sum over query terms of posting-list length), not O(corpus).
        """
        if self.size == 0:
            return []

        terms = self._tokenize(query)
        if not terms:
            return []

        avgdl = self.avgdl or 1.0
        scores: dict[int, float] = defaultdict(float)

        for term in set(terms):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            if idf <= 0.0:
                continue
            for ordinal, tf in plist.items():
                dl = self.doc_len[ordinal]
                if dl == 0:  # tombstoned
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                scores[ordinal] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [(self.doc_ids[ordinal], float(score)) for ordinal, score in ranked]

    def explain(self, query: str, chunk_id: str) -> dict[str, float]:
        """Per-term contribution for one document. Used by the CLI's
        `explain` command and by OPERATIONS.md's retrieval-debugging recipe."""
        ordinal = self._ordinal_of.get(chunk_id)
        if ordinal is None:
            return {}
        avgdl = self.avgdl or 1.0
        dl = self.doc_len[ordinal] or 1
        out: dict[str, float] = {}
        for term in set(self._tokenize(query)):
            tf = self.postings.get(term, {}).get(ordinal, 0)
            if tf == 0:
                continue
            idf = self.idf(term)
            denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
            out[term] = round(idf * (tf * (self.k1 + 1.0)) / denom, 6)
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    # ------------------------------------------------------------------ #

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "min_token_len": self.min_token_len,
            "use_stopwords": self.use_stopwords,
            "doc_ids": self.doc_ids,
            "doc_len": self.doc_len,
            "postings": {
                term: {str(o): tf for o, tf in pl.items()} for term, pl in self.postings.items()
            },
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)  # atomic: a crash mid-write never leaves a torn index

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        payload = json.loads(path.read_text(encoding="utf-8"))
        index = cls(
            k1=payload["k1"],
            b=payload["b"],
            min_token_len=payload["min_token_len"],
            use_stopwords=payload["use_stopwords"],
        )
        index.doc_ids = payload["doc_ids"]
        index.doc_len = payload["doc_len"]
        index.postings = defaultdict(
            dict,
            {
                term: {int(o): tf for o, tf in pl.items()}
                for term, pl in payload["postings"].items()
            },
        )
        index._ordinal_of = {cid: i for i, cid in enumerate(index.doc_ids) if cid}
        index._total_len = sum(index.doc_len)
        return index
