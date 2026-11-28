"""The reranker, as a LangChain `BaseDocumentCompressor`.

`ContextualCompressionRetriever` takes a base retriever and a compressor and
runs the compressor over whatever the base returned. Implementing the reranker
*as* a compressor rather than as a post-processing step in our own code is what
lets the whole hybrid-plus-rerank stack stay a single `BaseRetriever` that
LangGraph, LangServe and anything else in the ecosystem can consume unchanged.

**Why a cross-encoder at all.** The retrieval stage scores query and document
independently — the document's vector was computed before the question existed.
A cross-encoder scores the *pair*, so it can notice that a passage mentioning
"$0.03 per GB per month" is the answer to "what does retention cost" while a
passage mentioning "cost" three times in a different sense is not. It is far
too expensive to run over a corpus and exactly right over twelve candidates.

**Why the offline scorer is not a cross-encoder.** `CrossEncoderReranker` with
a BAAI/bge model is the production path and is one setting away
(`LCA_RETRIEVAL__RERANKER=cross_encoder`, plus the `rerank` extra). The default
is a deterministic pairwise scorer so the suite and the eval gate run with no
model download, no GPU and no spend. It scores the pair — question terms
against document terms, with weight for exact rare-token matches and for the
heading — which is the right *shape*, and it is honest about being a stand-in.

**Why it drops rather than only reorders.** A compressor that reorders still
hands the generator its worst candidate. `rerank_min_score` removes documents
that score below the floor entirely; on an out-of-corpus question that leaves
the graph with nothing, which is precisely the signal the CRAG branch needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor

from lcagent.settings import Settings
from lcagent.telemetry import RERANK_DROPPED, RERANK_MOVES
from lcagent.textutils import overlap_score, question_terms, stem_set


class PairwiseReranker(BaseDocumentCompressor):
    """A deterministic stand-in for a cross-encoder, in the same position."""

    top_n: int = 5
    min_score: float = 0.05
    heading_weight: float = 0.25

    def _score(self, query: str, document: Document) -> float:
        terms = question_terms(query)
        body = stem_set(document.page_content)
        coverage = overlap_score(terms, body)

        heading = stem_set(str(document.metadata.get("heading", "")))
        heading_hit = overlap_score(terms, heading) if heading else 0.0

        # Rare tokens -- numbers, status codes, identifiers -- are worth more
        # than their share of the coverage fraction, because they are what
        # distinguishes the passage that contains the answer from the several
        # that discuss the topic.
        rare = {term for term in terms if any(character.isdigit() for character in term) or len(term) > 11}
        exact = len(rare & body) / len(rare) if rare else 0.0

        return round(
            (1.0 - self.heading_weight) * (0.7 * coverage + 0.3 * exact) + self.heading_weight * heading_hit,
            6,
        )

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        scored = [(self._score(query, document), position, document) for position, document in enumerate(documents)]
        kept = [item for item in scored if item[0] >= self.min_score]
        RERANK_DROPPED.inc(len(scored) - len(kept))
        # Ties broken by the incoming order, so a rerank that cannot separate
        # two documents leaves retrieval's opinion intact instead of shuffling.
        kept.sort(key=lambda item: (-item[0], item[1]))
        out: list[Document] = []
        for new_rank, (score, old_rank, document) in enumerate(kept[: self.top_n]):
            RERANK_MOVES.observe(abs(new_rank - old_rank))
            copy = Document(page_content=document.page_content, metadata={**document.metadata})
            copy.metadata["rerank_score"] = score
            copy.metadata["rank_before_rerank"] = old_rank
            out.append(copy)
        return out


def build_compressor(settings: Settings) -> BaseDocumentCompressor:
    """The one place that knows which reranker is in use."""
    provider = getattr(settings.retrieval, "reranker", "pairwise")
    if provider == "cross_encoder":  # pragma: no cover - optional extra, needs a model download
        from langchain_classic.retrievers.document_compressors import CrossEncoderReranker  # noqa: PLC0415
        from langchain_community.cross_encoders import HuggingFaceCrossEncoder  # noqa: PLC0415

        encoder: Any = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
        return CrossEncoderReranker(model=encoder, top_n=settings.retrieval.rerank_top_n)
    return PairwiseReranker(
        top_n=settings.retrieval.rerank_top_n,
        min_score=settings.retrieval.rerank_min_score,
    )
