"""Hybrid retrieval over the internal corpus.

Dense plus lexical, combined by normalised score. The lexical half is not a
fallback: an agent's corrective rewrites frequently add an exact identifier
("section 4.2", "Q3 FY2025", "INV-2043"), and a dense embedding of a rewritten
query is often *less* discriminating than the original because the added token
is rare and contributes little to a 256-dimension vector. BM25 rewards it
exactly as much as it should.

That matters here more than in a single-shot RAG system, because the whole
point of the CRAG rewrite loop is that the second query is better than the
first. If the retriever cannot express the difference, the loop measures
nothing and burns budget.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from agentrag.embeddings import Embedder
from agentrag.models import Chunk, Passage
from agentrag.settings import RetrievalSettings
from agentrag.textutils import content_tokens, light_stem, normalise_numbers


def _terms(text: str) -> list[str]:
    return [light_stem(t) for t in content_tokens(normalise_numbers(text))]


class BM25:
    """Okapi BM25 (Robertson & Walker, 1994), k1=1.5, b=0.75.

    Implemented rather than imported: it is forty lines, and the alternative
    pulls a dependency whose tokenizer then disagrees with the one the rest of
    the system uses, which is a subtle and expensive kind of bug.
    """

    K1 = 1.5
    B = 0.75

    def __init__(self, documents: list[list[str]]) -> None:
        self._docs = documents
        self._len = [len(d) for d in documents]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        self._tf: list[Counter[str]] = [Counter(d) for d in documents]
        df: Counter[str] = Counter()
        for doc in documents:
            df.update(set(doc))
        n = len(documents)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def idf(self, term: str) -> float:
        """The term's inverse document frequency over the indexed corpus.

        Exposed because relevance grading needs the same weighting the
        retriever uses: "revenue" carries information about which passage
        answers, "rate" and "figures" carry almost none, and an unweighted
        overlap treats them alike.

        An unseen term weighs **zero**, matching what `scores` already does:
        a term in no document cannot distinguish one passage from another.

        Weighting it at the maximum instead -- the intuition that a rare term
        is an informative one -- was measured to be wrong: "qoq" and
        "cancelling" appear in no document, and giving them the largest weight
        drove every relevance score toward zero, so ISREL dropped good passages
        and CRAG graded good retrievals INCORRECT. The corpus median is no
        better in a small corpus, where almost every term appears once and the
        median is therefore close to the maximum.

        Zero leaves a different gap -- a query whose discriminating terms are
        all absent would score 1.00 on the one common word it shares -- and
        that is closed in the reflector, by discounting coverage by the
        fraction of the query the corpus can address at all.
        """
        return self._idf.get(term, 0.0)

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self._docs), dtype=np.float32)
        if not self._docs or not query:
            return out
        for i, tf in enumerate(self._tf):
            length = self._len[i] or 1
            total = 0.0
            for term in query:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.K1 * (1 - self.B + self.B * length / (self._avg or 1))
                total += idf * freq * (self.K1 + 1) / denom
            out[i] = total
        return out


def _normalise(scores: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1] so dense and lexical can be mixed.

    Rank fusion (RRF) would avoid the normalisation, but it throws away the
    *margin* between the top hit and the rest — and that margin is exactly what
    the CRAG grader reads to tell a confident retrieval from a weak one.
    """
    if scores.size == 0:
        return scores
    low, high = float(scores.min()), float(scores.max())
    if high - low < 1e-9:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


class HybridIndex:
    def __init__(self, embedder: Embedder, settings: RetrievalSettings) -> None:
        self._embedder = embedder
        self._s = settings
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, embedder.dim), dtype=np.float32)
        self._bm25 = BM25([])

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self._chunks.extend(chunks)
        vectors = self._embedder.encode([f"{c.heading}\n{c.text}" for c in chunks])
        self._vectors = np.vstack([self._vectors, vectors]) if len(self._vectors) else vectors
        self._bm25 = BM25([_terms(f"{c.doc_title} {c.heading} {c.text}") for c in self._chunks])

    def idf(self, term: str) -> float:
        """Corpus IDF for a stemmed term; an unseen term gets the maximum."""
        return self._bm25.idf(term)

    def search(self, query: str, top_k: int | None = None) -> list[Passage]:
        if not self._chunks:
            return []
        k = top_k or self._s.top_k
        dense = _normalise(self._vectors @ self._embedder.encode([query])[0])
        lexical = _normalise(self._bm25.scores(_terms(query)))
        alpha = self._s.hybrid_alpha
        blended = alpha * dense + (1 - alpha) * lexical
        order = np.argsort(-blended)[: max(k, self._s.candidates)]
        passages = [
            Passage(chunk=self._chunks[i], score=round(float(blended[i]), 4))
            for i in order
            if blended[i] >= self._s.min_score
        ]
        return passages[:k]
