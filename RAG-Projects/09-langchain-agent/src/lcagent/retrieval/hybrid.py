"""The retriever: dense + BM25 fused, then reranked, as one `BaseRetriever`.

The stack, outermost first:

    HybridRetriever                 (our class -- metrics, provenance, config)
      ContextualCompressionRetriever
        PairwiseReranker            (a BaseDocumentCompressor)
        EnsembleRetriever
          Chroma(...).as_retriever()   dense
          BM25Retriever                lexical

Three notes on why it is built this way rather than the tutorial way.

**Why hybrid at all.** Dense retrieval matches meaning and misses exact rare
tokens: ask for "413" or "50,000 series" and a vector search returns passages
about the right *topic*. BM25 matches exact terms and misses paraphrase: ask
"what does it cost to keep data longer" and it never finds "retention pricing".
The failures are complementary, which is the only honest reason to run two
retrievers.

**Why `EnsembleRetriever` and not a weighted score sum.** A cosine similarity
and a BM25 score are not the same quantity and have no common scale. Summing
them is a category error that happens to produce a number. `EnsembleRetriever`
fuses by *reciprocal rank*, which only ever compares positions within a single
list, so the weights say "how much is a dense rank worth against a lexical
rank" -- a question that has an answer.

**Why the reranker is a compressor rather than a loop in our code.** Keeping it
inside `ContextualCompressionRetriever` means the whole stack is still one
`BaseRetriever`. It can be handed to LangGraph, to LangServe, to
`create_retrieval_chain`, or to anything else in the ecosystem, and every one
of them gets the hybrid and the rerank. A pipeline that reranks in application
code has a retriever that is a lie to every other consumer.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from lcagent.logging_setup import get_logger
from lcagent.retrieval.rerank import build_compressor
from lcagent.settings import Settings
from lcagent.telemetry import RETRIEVAL_SECONDS, RETRIEVALS
from lcagent.textutils import words

log = get_logger(__name__)


class HybridRetriever(BaseRetriever):
    """A LangChain retriever whose results say where they came from.

    `matched_on` (`dense`, `lexical`, or `both`) is attached to every returned
    document. When a retrieval looks wrong, that field is the difference
    between "the embedding is not doing its job" and "the query has no term in
    common with the corpus", which are different bugs with different fixes and
    are indistinguishable from the ranked list alone.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: BaseRetriever
    dense: BaseRetriever
    lexical: BaseRetriever
    top_k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        started = time.perf_counter()
        RETRIEVALS.labels(branch="hybrid").inc()
        documents = self.inner.invoke(query, config={"callbacks": run_manager.get_child()})
        annotated = self._annotate(query, documents)
        RETRIEVAL_SECONDS.observe(time.perf_counter() - started)
        log.debug(
            "retrieved",
            query=query[:120],
            returned=len(annotated),
            matched_on=[document.metadata.get("matched_on") for document in annotated],
        )
        return annotated[: self.top_k]

    def _annotate(self, query: str, documents: list[Document]) -> list[Document]:
        """Attribute each result to the branch that could have produced it.

        `EnsembleRetriever` does not report which member contributed a
        document, so this asks the two branches directly. It costs a second
        pass over already-cached retrievers and buys the single most useful
        field in a retrieval debug session.
        """
        try:
            dense_ids = {self._identity(document) for document in self.dense.invoke(query)}
            lexical_ids = {self._identity(document) for document in self.lexical.invoke(query)}
        except Exception as exc:  # pragma: no cover - provenance is never worth failing a request for
            log.warning("provenance_unavailable", error=str(exc)[:200])
            dense_ids, lexical_ids = set(), set()

        out: list[Document] = []
        for rank, document in enumerate(documents):
            identity = self._identity(document)
            in_dense, in_lexical = identity in dense_ids, identity in lexical_ids
            matched = (
                "both" if in_dense and in_lexical else ("dense" if in_dense else ("lexical" if in_lexical else "fused"))
            )
            copy = Document(page_content=document.page_content, metadata={**document.metadata})
            copy.metadata["matched_on"] = matched
            copy.metadata["rank"] = rank
            out.append(copy)
        return out

    @staticmethod
    def _identity(document: Document) -> str:
        chunk_id = document.metadata.get("chunk_id")
        return str(chunk_id) if chunk_id else document.page_content[:160]


def build_retriever(vector_store: Any, chunks: list[Document], settings: Settings) -> HybridRetriever:
    """Assemble the stack described at the top of this module."""
    dense = vector_store.as_retriever(search_kwargs={"k": settings.retrieval.fetch_k})

    lexical = BM25Retriever.from_documents(
        chunks,
        # BM25's default tokeniser splits on whitespace, so "0.18" and "$0.18,"
        # are different terms and "per-GB" is one. Sharing the tokeniser with
        # everything else in the package is what makes an exact-match query for
        # a price or a status code actually match.
        preprocess_func=words,
    )
    lexical.k = settings.retrieval.fetch_k

    ensemble = EnsembleRetriever(
        retrievers=[dense, lexical],
        weights=[settings.retrieval.dense_weight, settings.retrieval.bm25_weight],
    )

    inner: BaseRetriever = ensemble
    if settings.retrieval.rerank:
        inner = ContextualCompressionRetriever(
            base_compressor=build_compressor(settings),
            base_retriever=ensemble,
        )

    return HybridRetriever(inner=inner, dense=dense, lexical=lexical, top_k=settings.retrieval.top_k)
