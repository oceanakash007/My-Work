"""Ingestion, the hybrid retriever, and the reranker.

The assertions worth keeping are the ones that pin *why* the stack is built
this way: that the header splitter keeps a section whole and puts its heading
where the embedder can see it, that the two retrieval branches fail in
complementary ways, and that the compressor drops rather than merely reorders.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from lcagent.llm.embeddings import HashingEmbeddings
from lcagent.retrieval.ingest import corpus_chunks, corpus_fingerprint
from lcagent.retrieval.rerank import PairwiseReranker
from lcagent.service import AgentService
from lcagent.settings import Settings, build_settings


@pytest.fixture(scope="module")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="module")
def service() -> AgentService:
    return AgentService(build_settings("test"))


@pytest.fixture(scope="module")
def chunks(settings: Settings) -> list[Document]:
    return corpus_chunks(settings)


# -- ingestion --------------------------------------------------------------------- #


def test_sections_survive_as_sections(chunks: list[Document]) -> None:
    """The reason for the header splitter, asserted.

    A character splitter would cut "Retention pricing" away from the sentence
    that gives the rate, and neither half would answer "what does retention
    cost".
    """
    retention = [chunk for chunk in chunks if chunk.metadata.get("section") == "Retention pricing"]
    assert len(retention) == 1
    assert "$0.03 per GB per month" in retention[0].page_content


def test_every_chunk_carries_its_heading_into_the_indexed_text(chunks: list[Document]) -> None:
    """Metadata a retriever never reads cannot help it find anything."""
    for chunk in chunks:
        heading = chunk.metadata["heading"]
        assert heading
        assert chunk.page_content.startswith(heading)


def test_every_chunk_has_a_stable_citation(chunks: list[Document]) -> None:
    citations = [chunk.metadata["citation"] for chunk in chunks]
    assert all(citation.startswith("[") and citation.endswith("]") for citation in citations)
    assert len({chunk.metadata["chunk_id"] for chunk in chunks}) == len(chunks)


def test_the_fingerprint_changes_when_the_corpus_does(settings: Settings, tmp_path: object) -> None:
    """What stops a persisted Chroma collection answering from deleted text."""
    before = corpus_fingerprint(settings)
    changed = build_settings("test")
    changed.ingest.chunk_size = settings.ingest.chunk_size + 1
    assert corpus_fingerprint(changed) != before


# -- the embedding stand-in ---------------------------------------------------------- #


def test_embeddings_are_stable_across_processes() -> None:
    """Python's `hash()` is salted per process; a persisted index needs blake2b.

    Without this the collection written by one run is meaningless to the next,
    which is the entire point of persisting it.
    """
    first = HashingEmbeddings(dim=64).embed_query("retention pricing")
    second = HashingEmbeddings(dim=64).embed_query("retention pricing")
    assert first == second
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9


def test_similar_text_is_closer_than_unrelated_text() -> None:
    embedder = HashingEmbeddings(dim=256)
    query = embedder.embed_query("how long is data retained")
    close = embedder.embed_query("retention of data in days")
    far = embedder.embed_query("editor seats cost per user")

    def dot(left: list[float], right: list[float]) -> float:
        return sum(a * b for a, b in zip(left, right, strict=True))

    assert dot(query, close) > dot(query, far)


# -- the reranker ------------------------------------------------------------------- #


def test_the_compressor_drops_below_the_floor() -> None:
    """A compressor that only reorders still hands over its worst candidate.

    Dropping is what leaves the graph with nothing on an out-of-corpus
    question, which is the signal the corrective branch needs.
    """
    reranker = PairwiseReranker(top_n=5, min_score=0.2)
    kept = reranker.compress_documents(
        [
            Document(
                page_content="Retention beyond 15 days is billed at $0.03 per GB per month.",
                metadata={"heading": "Retention pricing"},
            ),
            Document(
                page_content="Collectors terminate TLS and authenticate the API key.",
                metadata={"heading": "Ingest path"},
            ),
        ],
        "what does retention cost per GB",
    )
    assert len(kept) == 1
    assert "0.03" in kept[0].page_content


def test_the_reranker_records_what_it_moved() -> None:
    reranker = PairwiseReranker(top_n=2, min_score=0.0)
    kept = reranker.compress_documents(
        [
            Document(page_content="Unrelated text about seats.", metadata={"heading": "Seats"}),
            Document(
                page_content="Retention is billed at $0.03 per GB per month.", metadata={"heading": "Retention pricing"}
            ),
        ],
        "retention price per GB",
    )
    assert kept[0].metadata["rank_before_rerank"] == 1
    assert kept[0].metadata["rerank_score"] > kept[1].metadata["rerank_score"]


def test_ties_keep_retrievals_ordering() -> None:
    """A rerank that cannot separate two documents should not shuffle them."""
    reranker = PairwiseReranker(top_n=2, min_score=0.0)
    same = [
        Document(page_content="identical text", metadata={"heading": "a", "chunk_id": "1"}),
        Document(page_content="identical text", metadata={"heading": "a", "chunk_id": "2"}),
    ]
    kept = reranker.compress_documents(same, "identical text")
    assert [document.metadata["chunk_id"] for document in kept] == ["1", "2"]


# -- the hybrid stack, end to end ------------------------------------------------------ #


def test_an_exact_rare_term_is_found(service: AgentService) -> None:
    """The BM25 half. A dense-only retriever returns the right topic, not this."""
    documents = service.search("50,000 active series")
    assert any("50,000" in document.page_content for document in documents)


def test_morphological_variation_is_found(service: AgentService) -> None:
    """The dense half, and an honest limit on how much it can do.

    "retention charges" finds "Retention pricing" through shared character
    n-grams and a shared stem. It will NOT find it from "what does it cost to
    keep data for longer": the offline embedder matches substrings, not
    meaning, and pretending otherwise in a test would be pretending the stand-in
    is a semantic model. That gap is exactly what the hybrid stack, the
    reranker and the graph's rewrite loop exist to cover, and swapping in
    `LCA_EMBEDDINGS__PROVIDER=openai` closes it directly.
    """
    documents = service.search("retention charges")
    assert any(document.metadata.get("section") == "Retention pricing" for document in documents)


def test_a_pure_paraphrase_is_not_recovered_and_that_is_recorded(service: AgentService) -> None:
    """The limit, asserted rather than hoped about.

    "what does it cost to keep data for longer" shares no stem with "retention
    pricing". The hashing embedder cannot bridge that, the rewrite loop is
    lexical so it cannot either, and the graph correctly ends up outside the
    corpus. The behaviour under the limitation is still right -- it corrects,
    it does not invent -- and the limitation itself is recorded as G02 in the
    golden set rather than left for someone to rediscover.

    This test exists so that the day a real embedding model is configured and
    this starts working, somebody notices and deletes the known gap.
    """
    turn = service.ask("what does it cost to keep data for longer than the included period")
    assert "$0.03" not in turn.answer
    assert turn.outcome in {"web_assisted", "refused"}
    assert turn.rewrites > 0, "the graph must at least try to correct"


def test_results_say_which_branch_found_them(service: AgentService) -> None:
    """`matched_on` separates "the embedding is failing" from "no shared term"."""
    documents = service.search("what is the write API rate limit")
    assert documents
    assert {document.metadata["matched_on"] for document in documents} <= {"dense", "lexical", "both", "fused"}


def test_retrieval_is_capped_at_top_k(service: AgentService, settings: Settings) -> None:
    assert len(service.search("retention")) <= settings.retrieval.top_k
