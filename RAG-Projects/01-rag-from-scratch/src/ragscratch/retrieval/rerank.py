"""Cross-encoder reranking: the final precision pass.

Bi-encoder vs cross-encoder
---------------------------
Everything upstream of this stage is a *bi-encoder*: the query and the document
are embedded independently and compared with a dot product. That independence
is what makes retrieval possible at all -- document vectors are computed once,
offline, and a query touches only an index lookup. The cost is that the model
never sees the query and the document together, so it cannot reason about how
they relate. It scores "is this document about roughly the same thing as this
query", which is recall-shaped.

A *cross-encoder* concatenates them -- `[CLS] query [SEP] document [SEP]` -- and
runs full self-attention over the pair, emitting one relevance logit. Every
query token attends to every document token, so the model can tell that a
passage mentioning "the termination notice period is 30 days" answers "how much
notice must I give?" while a passage listing "termination, notice, days" as
index terms does not.

The price is that it is O(candidates) forward passes at query time and nothing
can be precomputed. That is the whole architecture of this pipeline in one
sentence:

    cheap, high-recall, precomputable retrieval narrows N to ~20;
    expensive, high-precision scoring reorders those 20 into the top 5.

Reranking 20 candidates with a MiniLM cross-encoder costs roughly 15-40 ms on
CPU. Reranking the whole corpus would cost minutes.

Graceful degradation
--------------------
If `sentence-transformers` is not installed, the model cannot be downloaded, or
the forward pass OOMs, this stage logs the degradation and returns the input
order unchanged. A reranker outage must lower answer quality, not take the
service down -- and the `reranker_used` flag in `RetrievalDiagnostics` makes the
degradation visible in traces and in the eval report rather than silent.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence

from ragscratch.logging_setup import get_logger
from ragscratch.telemetry import EXTERNAL_ERRORS

log = get_logger(__name__)


class Reranker(abc.ABC):
    name: str = "abstract"
    available: bool = True

    @abc.abstractmethod
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Relevance score per document. Higher is better. Scale is arbitrary
        and model-specific -- only the ordering is meaningful."""

    def rerank(
        self, query: str, documents: Sequence[str], top_k: int | None = None
    ) -> list[tuple[int, float]]:
        """Return [(original_index, score)] sorted best-first."""
        if not documents:
            return []
        scores = self.score(query, documents)
        order = sorted(range(len(documents)), key=lambda i: (-scores[i], i))
        if top_k:
            order = order[:top_k]
        return [(i, float(scores[i])) for i in order]


class NoOpReranker(Reranker):
    """Identity reranker. Used when reranking is disabled or unavailable."""

    name = "noop"
    available = False

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        # Descending synthetic scores preserve the incoming order.
        return [float(len(documents) - i) for i in range(len(documents))]


class CrossEncoderReranker(Reranker):
    """sentence-transformers CrossEncoder wrapper, loaded lazily."""

    name = "cross-encoder"

    def __init__(
        self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", max_length: int = 512
    ):
        self.model_name = model_name
        self.max_length = max_length
        self._model = None
        self._failed = False

    def _load(self) -> object | None:
        if self._model is not None or self._failed:
            return self._model
        try:
            from sentence_transformers import CrossEncoder  # noqa: PLC0415

            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
            log.info("reranker_loaded", model=self.model_name)
        except Exception as exc:
            self._failed = True
            self.available = False
            log.warning("reranker_unavailable", model=self.model_name, error=str(exc))
        return self._model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        model = self._load()
        if model is None:
            return NoOpReranker().score(query, documents)
        try:
            pairs = [(query, doc) for doc in documents]
            raw = model.predict(pairs, show_progress_bar=False)  # type: ignore[attr-defined]
            return [float(x) for x in raw]
        except Exception as exc:
            # Most commonly CUDA/CPU OOM on a long batch. Degrade, don't crash.
            EXTERNAL_ERRORS.labels(service="reranker", kind="inference").inc()
            log.error("reranker_inference_failed", model=self.model_name, error=str(exc))
            self.available = False
            return NoOpReranker().score(query, documents)


class LexicalOverlapReranker(Reranker):
    """A dependency-free stand-in cross-encoder for offline/CI use.

    This is NOT a cross-encoder and does not pretend to be one. It scores a
    (query, document) pair jointly -- which is the structural property that
    matters for the pipeline -- using IDF-weighted overlap statistics:

        score = weighted_coverage(Q, D)                     # information recall
              + 0.30 * (a contiguous query bigram appears)  # phrase evidence
              + 0.20 * proximity(tightest matching window)  # locality
              + 0.10 * brevity(|D|)                         # tie-break

    The scoring function deliberately does NOT use a symmetric similarity such
    as Dice or Jaccard, which an earlier version did and which was wrong in an
    instructive way. `2|Q∩D| / (|Q|+|D|)` divides by the document's length, so a
    long passage containing *every* query term scores below a short passage
    containing one. On this corpus that ranked a two-line paragraph mentioning
    "error codes" above the actual error-code table, which contained the answer.

    Reranking is a *recall-of-the-query's-information* question, not a
    similarity question: the right measure is "how much of what the user asked
    about does this passage contain", and length normalisation belongs upstream
    in BM25 (where the `b` parameter makes it explicit and tunable), not here.
    Brevity survives only as a small tie-break.

    Set `RAG_RETRIEVAL__RERANK_MODEL` to a real cross-encoder for production.
    """

    name = "lexical-overlap"

    def __init__(self, idf: dict[str, float] | None = None) -> None:
        self.available = True
        #: Corpus IDF, published by RagService. Falls back to unweighted.
        self.idf = idf or {}

    @staticmethod
    def _tokens(text: str) -> list[str]:
        from ragscratch.index.bm25 import tokenize  # noqa: PLC0415

        return tokenize(text)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        from ragscratch.textutils import content_terms, weighted_coverage  # noqa: PLC0415

        q_tokens = self._tokens(query)
        q_terms = content_terms(query, drop_question_words=True)
        q_bigrams = {f"{a} {b}" for a, b in zip(q_tokens, q_tokens[1:], strict=False)}
        out: list[float] = []

        for doc in documents:
            d_tokens = self._tokens(doc)
            d_terms = content_terms(doc)
            if not q_terms or not d_terms:
                out.append(0.0)
                continue

            cover = weighted_coverage(q_terms, d_terms, self.idf)

            d_bigrams = {f"{a} {b}" for a, b in zip(d_tokens, d_tokens[1:], strict=False)}
            phrase_bonus = 0.30 if q_bigrams & d_bigrams else 0.0

            # Proximity: the tightest window containing the matched terms.
            # Query terms scattered across a long chunk are weaker evidence than
            # the same terms inside one sentence.
            proximity = 0.0
            matched_tokens = q_terms & d_terms
            if len(matched_tokens) >= 2:
                positions = [i for i, t in enumerate(d_tokens) if content_terms(t) & matched_tokens]
                need = min(len(matched_tokens), len(positions))
                spans = [
                    positions[j + need - 1] - positions[j] for j in range(len(positions) - need + 1)
                ]
                if spans:
                    proximity = 0.20 * max(0.0, 1.0 - min(spans) / 60.0)

            brevity = 0.10 / (1.0 + len(d_terms) / 150.0)
            out.append(cover + phrase_bonus + proximity + brevity)
        return out


def build_reranker(
    model_name: str, enabled: bool = True, idf: dict[str, float] | None = None
) -> Reranker:
    if not enabled:
        return NoOpReranker()
    if model_name in {"lexical", "lexical-overlap", "offline"}:
        return LexicalOverlapReranker(idf=idf)
    return CrossEncoderReranker(model_name)
