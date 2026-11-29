"""Retrieval: filters, duplicate collapse, diversity, reranking, decomposition."""

from __future__ import annotations

import pytest

from docrag.models import DocType, SearchFilter
from docrag.retrieval.decompose import COMPARATIVE, Decomposer
from docrag.retrieval.rerank import LexicalReranker
from docrag.retrieval.search import Searcher
from docrag.service import DocRagService
from docrag.settings import DecompositionSettings

# -- filters ---------------------------------------------------------------- #


def test_filters_are_applied_inside_the_search_not_after(service: DocRagService) -> None:
    groups, trace, _ = service.searcher.search(
        "termination notice period", SearchFilter(doc_types=[DocType.POLICY])
    )
    assert groups and all(g.doc_id.startswith("policy-") for g in groups)
    # Every candidate came back matching: a post-filter would have returned
    # fewer than requested, a pre-filter fills the request from matches.
    assert trace.candidates >= len(groups)


def test_the_same_question_answers_differently_under_different_filters(service: DocRagService) -> None:
    granite = service.answer(
        "What is the termination notice period?", SearchFilter(counterparties=["Granite Facilities"])
    )
    iris = service.answer(
        "What is the termination notice period?", SearchFilter(counterparties=["Iris Design"])
    )
    assert granite.cited_documents == ["vendor-granite"]
    assert iris.cited_documents == ["vendor-iris"]
    assert "120 days" in granite.answer and "14 days" in iris.answer


def test_year_range_filter(service: DocRagService) -> None:
    groups, _, _ = service.searcher.search(
        "vendor review", SearchFilter(year_from=2025, doc_types=[DocType.REPORT])
    )
    assert {g.doc_id for g in groups} <= {"report-security-review-2025", "report-vendor-spend-2025"}


def test_document_scoped_search_serves_flagged_duplicates(service: DocRagService) -> None:
    """Cinder's Term clause is a near-duplicate of another contract's and is
    filtered from unscoped search; scoped to Cinder it must be served."""
    groups, _, _ = service.searcher.search("initial term", SearchFilter(doc_ids=["vendor-cinder"]))
    locators = [h.locator for g in groups for h in g.hits]
    assert "vendor-cinder § 2. Term" in locators


# -- dedup collapse ----------------------------------------------------------- #


def test_unscoped_search_collapses_duplicate_families(service: DocRagService) -> None:
    question = "confidential information obligations"
    with_collapse, _, _ = service.searcher.search(question)
    naive = Searcher(
        service.store,
        service.embedder,
        service.settings.retrieval.model_copy(update={"collapse_duplicates": False}),
        service.settings.rerank,
        service.reranker,
    )
    without, _, _ = naive.search(question, SearchFilter(include_duplicates=True))
    families_with = {h.child.duplicate_of or h.child.child_id for g in with_collapse for h in g.hits}
    families_without = [h.child.duplicate_of or h.child.child_id for g in without for h in g.hits]
    assert len(families_with) == sum(len(g.hits) for g in with_collapse), "one member per family"
    assert len(families_without) > len(set(families_without)), "without collapse, the family repeats"


def test_include_duplicates_flag_returns_them(service: DocRagService) -> None:
    groups, _, _ = service.searcher.search("confidential information", SearchFilter(include_duplicates=True))
    assert any(h.child.is_duplicate for g in groups for h in g.hits)


# -- diversity ------------------------------------------------------------------ #


def test_diversity_cap_bounds_hits_per_document(service: DocRagService) -> None:
    groups, trace, _ = service.searcher.search("termination", max_per_document=2)
    assert all(len(g.hits) <= 2 for g in groups)
    assert trace.per_document_cap_hits > 0, "the cap did something, or the test proves nothing"


def test_diversity_cap_is_lifted_for_a_single_document_scope(service: DocRagService) -> None:
    groups, trace, _ = service.searcher.search(
        "services fees term termination", SearchFilter(doc_ids=["vendor-acme"])
    )
    assert len(groups) == 1
    assert len(groups[0].hits) > service.settings.retrieval.max_per_document
    assert trace.per_document_cap_hits == 0


def test_hits_within_a_document_are_in_reading_order(service: DocRagService) -> None:
    groups, _, _ = service.searcher.search("fees term termination", SearchFilter(doc_ids=["vendor-borealis"]))
    ordinals = [h.parent.ordinal for h in groups[0].hits]
    assert ordinals == sorted(ordinals)


# -- reranking ---------------------------------------------------------------- #


def test_lexical_reranker_prefers_the_passage_that_answers() -> None:
    scores = LexicalReranker().score(
        "how many days notice to terminate for convenience",
        [
            "Customer may terminate for convenience on 90 days' written notice.",
            "The parties agree to the governing law of Delaware.",
        ],
    )
    assert scores[0] > scores[1]


def test_reranker_sees_the_document_title(service: DocRagService) -> None:
    """The term clause names no party; the title does. Without the title in the
    reranked text, Acme's term clause did not make the top-k at all for an
    unscoped question about Acme's term: every other contract's clause that
    happened to mention a party name outranked it."""
    groups, _, _ = service.searcher.search("What is the initial term of the Acme Logistics agreement?")
    assert "vendor-acme § 2. Term" in [h.locator for g in groups for h in g.hits]


def test_rerank_failure_degrades_to_dense_order(service: DocRagService) -> None:
    class Broken:
        name = "broken"

        def score(self, query: str, passages: list[str]) -> list[float]:
            raise RuntimeError("boom")

    searcher = Searcher(
        service.store, service.embedder, service.settings.retrieval, service.settings.rerank, Broken()
    )
    groups, _, degraded = searcher.search("termination notice")
    assert degraded and groups


# -- decomposition ------------------------------------------------------------ #


@pytest.mark.parametrize(
    "question",
    [
        "Compare the termination clauses across all vendor contracts",
        "Which contracts renew automatically?",
        "Which vendor provides payment processing services?",
        "How do the fees differ across the contracts?",
        "What is the notice period in each agreement?",
    ],
)
def test_comparative_and_enumeration_questions_are_detected(question: str) -> None:
    assert COMPARATIVE.search(question)


@pytest.mark.parametrize(
    "question", ["What is the notice period for Acme?", "How long is the Borealis term?"]
)
def test_single_document_questions_are_not_decomposed(question: str) -> None:
    assert not COMPARATIVE.search(question)


def test_per_document_fan_out_scopes_each_sub_question(service: DocRagService) -> None:
    d = service.decomposer.decompose("Compare the fees across all vendor contracts", SearchFilter())
    assert d.strategy == "per_document" and d.population == 9
    assert all(len(sq.filter.doc_ids) == 1 for sq in d.sub_questions)
    assert {sq.filter.doc_ids[0] for sq in d.sub_questions} == {
        f"vendor-{v}" for v in "acme borealis cinder dovetail ember fathom granite harbor iris".split()
    }


def test_fan_out_drops_the_population_phrase_without_inserting_the_title() -> None:
    assert Decomposer._rescope("Compare the fees across all vendor contracts", "T") == "What are the fees"
    assert (
        Decomposer._rescope("Which contracts renew automatically?", "T")
        == "Which contracts renew automatically?"
    )


def test_fan_out_is_capped_and_says_so(service: DocRagService) -> None:
    small = Decomposer(DecompositionSettings(max_sub_questions=3, use_llm=False), service.catalogue)
    d = small.decompose("Compare the fees across all vendor contracts", SearchFilter())
    assert d.capped and d.population == 9 and len(d.sub_questions) == 3
    answer_text, _ = service.generator._structured_comparison(d, [])
    assert "capped" in answer_text


def test_no_population_means_no_fan_out(service: DocRagService) -> None:
    d = service.decomposer.decompose("Compare everything", SearchFilter())
    assert d.strategy == "none"


def test_a_question_naming_another_source_type_is_not_fanned_out(service: DocRagService) -> None:
    d = service.decomposer.decompose("Which vendors did Security review in 2025?", SearchFilter())
    assert d.strategy == "none"


def test_caller_filter_defines_the_population(service: DocRagService) -> None:
    d = service.decomposer.decompose(
        "Compare the fees across all contracts", SearchFilter(departments=["finance"])
    )
    assert {sq.filter.doc_ids[0] for sq in d.sub_questions} == {"vendor-ember", "vendor-harbor"}
    assert all(sq.filter.departments == ["finance"] for sq in d.sub_questions)


def test_llm_facets_are_validated() -> None:
    class Model:
        def decompose(self, question: str, max_parts: int) -> list[str]:
            return [
                "What are the financial risks?",
                "What are the financial risks?",  # a repeat
                "Tell me about the weather in Lisbon",  # irrelevant
                "What are the legal risks in the vendor relationship, including everything ever written about it?",  # longer
                "What are the legal risks?",
            ]

    class Empty:
        def documents_matching(self, f: SearchFilter) -> list[tuple[str, str]]:
            return []

    d = Decomposer(DecompositionSettings(use_llm=True), Empty(), Model()).decompose(
        "What are the financial and legal risks in the vendor relationship?", SearchFilter()
    )
    assert d.strategy == "llm"
    assert [s.text for s in d.sub_questions] == ["What are the financial risks?", "What are the legal risks?"]
