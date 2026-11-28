"""Reranking the merged multi-document candidate set.

A bi-encoder scores query and passage independently and compares the two
vectors; it never sees them together. A cross-encoder reads the pair as one
sequence and can notice that the passage answers the question rather than
merely resembling it -- which is exactly the distinction that fails on a
corpus where 500 documents share vocabulary. The cost is that it must run per
(query, passage) pair, so it runs on a short candidate list, after retrieval
and after the diversity constraint has decided which documents are in play.

Two implementations:

* ``CrossEncoderReranker`` -- ``sentence-transformers`` ms-marco MiniLM, the
  production choice. Optional dependency; it downloads a model.
* ``LexicalReranker`` -- offline, deterministic. IDF-weighted term coverage
  with a phrase and a proximity bonus, computed over the candidate set.
  Not a cross-encoder, and the docs do not call it one. It exists so the
  quickstart, the tests and the load test exercise the full pipeline
  including a rerank stage, and so that stage's latency has a floor to
  measure the cross-encoder against.

Both are wrapped with a timeout and a fallback: if the reranker fails or
exceeds its budget, the dense order is served and the response is marked
degraded. A reranker that can take the query path down with it is not a
reranker anyone can deploy.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from itertools import pairwise
from typing import Protocol

from docrag.logging_setup import get_logger
from docrag.models import Hit
from docrag.telemetry import PROVIDER_ERRORS, RERANK_LATENCY
from docrag.textutils import content_tokens, light_stem, normalise_numbers

log = get_logger(__name__)


class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class LexicalReranker:
    name = "lexical"

    def score(self, query: str, passages: list[str]) -> list[float]:
        query_terms = [light_stem(t) for t in content_tokens(normalise_numbers(query))]
        if not query_terms or not passages:
            return [0.0] * len(passages)
        stemmed = [[light_stem(t) for t in content_tokens(normalise_numbers(p))] for p in passages]

        # IDF over the candidate set, not the corpus: the question is which
        # of THESE passages best answers the query, and a term every candidate
        # shares carries no information about that.
        df: Counter[str] = Counter()
        for terms in stemmed:
            df.update(set(terms))
        n = len(passages)
        idf = {t: math.log(1 + n / (1 + df.get(t, 0))) for t in set(query_terms)}
        total_idf = sum(idf.values()) or 1.0

        query_bigrams = set(pairwise(query_terms))
        scores: list[float] = []
        for terms in stemmed:
            present = set(terms)
            coverage = sum(idf[t] for t in set(query_terms) if t in present) / total_idf
            bigrams = set(pairwise(terms))
            phrase = len(query_bigrams & bigrams) / max(len(query_bigrams), 1)
            positions = [i for i, t in enumerate(terms) if t in idf]
            proximity = 0.0
            if len(positions) >= 2:
                span = positions[-1] - positions[0]
                proximity = max(0.0, 1.0 - span / max(len(terms), 1))
            scores.append(round(coverage + 0.3 * phrase + 0.2 * proximity, 5))
        return scores


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size: int = 32) -> None:
        try:
            from sentence_transformers import CrossEncoder  # noqa: PLC0415 - optional extra
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("pip install 'docrag[rerank]'") from exc
        self._model = CrossEncoder(model)
        self._batch = batch_size
        self._name = model

    @property
    def name(self) -> str:
        return self._name

    def score(self, query: str, passages: list[str]) -> list[float]:  # pragma: no cover - model path
        if not passages:
            return []
        raw = self._model.predict([(query, p) for p in passages], batch_size=self._batch)
        return [float(x) for x in raw]


def rerank_hits(
    reranker: Reranker, query: str, hits: list[Hit], timeout_seconds: float
) -> tuple[list[Hit], bool]:
    """Score hits and re-sort. Returns (hits, degraded).

    The passage scored is the document TITLE plus the CHILD text, not the
    parent. The child is what matched and is short enough for a
    cross-encoder's input window; the parent is what the generator reads,
    and scoring it would blur the same way the bi-encoder did.

    The title is prepended because of a measured failure without it. "What
    is the initial term of the Acme Logistics agreement?" ranked Acme's
    *termination* clause above Acme's *term* clause, because the termination
    clause names "Acme Logistics" twice and the term clause -- like every
    contract's term clause -- names nobody. Across a candidate set of
    templated clauses the rare terms are the names, so a reranker that
    only sees the clause text rewards whichever clause repeats the party's
    name. With "Master Services Agreement — Acme Logistics" in front of
    every Acme child, the name is satisfied at the document level and the
    clause text decides.
    """
    if not hits:
        return hits, False
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            reranker.score,
            query,
            [f"{h.doc_title}\n{h.child.text}" if h.doc_title else h.child.text for h in hits],
        )
        try:
            scores = future.result(timeout=timeout_seconds)
        except FutureTimeout:
            PROVIDER_ERRORS.labels(service=f"rerank:{reranker.name}", kind="timeout").inc()
            log.warning("rerank_timeout", reranker=reranker.name, candidates=len(hits))
            return hits, True
        except Exception as exc:
            PROVIDER_ERRORS.labels(service=f"rerank:{reranker.name}", kind=type(exc).__name__).inc()
            log.warning("rerank_failed", reranker=reranker.name, error=str(exc)[:200])
            return hits, True
    RERANK_LATENCY.observe(time.perf_counter() - started)
    for hit, score in zip(hits, scores, strict=True):
        hit.rerank_score = score
    ordered = sorted(hits, key=lambda h: (-h.score, -h.dense_score, h.child.child_id))
    for rank, hit in enumerate(ordered, start=1):
        hit.rank = rank
    return ordered, False
