"""The CI quality gate, and the experiment that justifies hybrid retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragscratch.eval.harness import evaluate, load_golden_set, write_report
from ragscratch.eval.judges import BuiltinJudge, extract_claims
from ragscratch.models import RetrievalMode
from ragscratch.service import RagService

pytestmark = pytest.mark.eval


@pytest.fixture(scope="module")
def golden(request: pytest.FixtureRequest) -> list:  # type: ignore[type-arg]
    from ragscratch.settings import build_settings

    settings = build_settings("test")
    return load_golden_set(settings.resolved_path(settings.eval.golden_path))


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #


def test_golden_set_is_large_enough_and_well_formed(golden: list) -> None:  # type: ignore[type-arg]
    assert len(golden) >= 30, "a golden set below ~30 examples is noise, not a gate"
    assert len({e.id for e in golden}) == len(golden)
    assert sum(e.must_abstain for e in golden) >= 3, "the set must test refusal, not just recall"
    for example in golden:
        assert example.question.strip()
        assert example.expected_answer.strip()
        if not example.must_abstain:
            assert example.expected_sources, f"{example.id} has no expected source"


def test_quality_gate(ingested_service: RagService, golden: list, tmp_path: Path) -> None:  # type: ignore[type-arg]
    """This is the test a quality-regressing PR fails on.

    It is deliberately the *whole* report rather than a spot check: a change
    that improves faithfulness by wrecking recall should not pass.
    """
    report = evaluate(ingested_service, golden)
    write_report(report, tmp_path / "report.json")

    assert report.n_examples == len(golden)
    assert report.passed, "eval gate failed:\n  - " + "\n  - ".join(report.failures)


def test_every_answerable_question_cites_its_expected_source(
    ingested_service: RagService, golden: list
) -> None:  # type: ignore[type-arg]
    """Retrieval correctness, independent of how well the generator writes."""
    misses: list[str] = []
    for example in golden:
        if example.must_abstain:
            continue
        answer = ingested_service.generator.answer(example.question)
        cited = {Path(c.source_path).name for c in answer.citations}
        for expected in example.expected_sources:
            if not any(expected in name for name in cited):
                misses.append(
                    f"{example.id}: expected {expected}, cited {sorted(cited) or 'nothing'}"
                )
    assert not misses, "source misses:\n  " + "\n  ".join(misses)


def test_out_of_scope_questions_are_refused(ingested_service: RagService, golden: list) -> None:  # type: ignore[type-arg]
    """A RAG system that always answers is worse than one that says it can't."""
    for example in golden:
        if not example.must_abstain:
            continue
        answer = ingested_service.generator.answer(example.question)
        assert answer.abstained, f"{example.id} should have abstained but said: {answer.text[:160]}"
        assert answer.citations == [], "an abstention must not carry citations"


# --------------------------------------------------------------------------- #
# Hybrid vs dense: the experiment behind the architecture
# --------------------------------------------------------------------------- #

EXACT_MATCH_QUERIES = [
    ("What is the accuracy of the MX-4471-B?", "MX-4471-B"),
    ("What does error code E-306 mean?", "E-306"),
    ("Which firmware version fixed defect MER-9917?", "MER-9917"),
    ("What should I do about E-411?", "E-411"),
    ("What is the lead time for the MX-4471-C?", "MX-4471-C"),
]


@pytest.mark.parametrize(("question", "identifier"), EXACT_MATCH_QUERIES)
def test_lexical_retrieval_finds_rare_identifiers(
    ingested_service: RagService, question: str, identifier: str
) -> None:
    """BM25's job: rare literal strings that a compressed embedding loses."""
    result = ingested_service.retriever.retrieve(question, mode=RetrievalMode.LEXICAL, top_k=3)
    assert any(identifier in c.chunk.text for c in result.chunks), (
        f"lexical retrieval missed the literal {identifier}"
    )


def test_hybrid_is_at_least_as_good_as_either_retriever_alone(
    ingested_service: RagService,
) -> None:
    """The claim the whole architecture rests on.

    For each identifier query, measure whether the chunk containing the literal
    string appears in the top-3. Hybrid must not be beaten by either single
    retriever -- that is the *point* of fusing them, and if this test ever
    fails, RRF or the reranker has broken.
    """

    def hit_rate(mode: RetrievalMode) -> float:
        hits = 0
        for question, identifier in EXACT_MATCH_QUERIES:
            result = ingested_service.retriever.retrieve(question, mode=mode, top_k=3)
            hits += any(identifier in c.chunk.text for c in result.chunks)
        return hits / len(EXACT_MATCH_QUERIES)

    dense = hit_rate(RetrievalMode.DENSE)
    lexical = hit_rate(RetrievalMode.LEXICAL)
    hybrid = hit_rate(RetrievalMode.HYBRID)

    assert hybrid >= dense, f"hybrid {hybrid} lost to dense {dense}"
    assert hybrid >= lexical, f"hybrid {hybrid} lost to lexical {lexical}"
    assert hybrid == 1.0, f"hybrid should find every identifier, got {hybrid}"


def test_hybrid_answers_every_exact_match_question(ingested_service: RagService) -> None:
    for question, identifier in EXACT_MATCH_QUERIES:
        answer = ingested_service.generator.answer(question)
        assert not answer.abstained, f"abstained on an answerable query: {question}"
        assert any(
            identifier in (ingested_service.store.get(c.chunk_id) or c).text  # type: ignore[union-attr]
            for c in answer.citations
        ), f"no cited chunk contains {identifier}"


# --------------------------------------------------------------------------- #
# The judge itself
# --------------------------------------------------------------------------- #


def test_judge_catches_an_unsupported_claim() -> None:
    judge = BuiltinJudge()
    contexts = ["Meridian Systems was founded in March 1997 in Portland, Oregon."]
    good, _ = judge.faithfulness("Meridian Systems was founded in 1997 in Portland.", contexts)
    bad, _ = judge.faithfulness("Meridian Systems was acquired by Siemens in 2021.", contexts)
    assert good > bad
    assert bad < 0.5


def test_judge_penalises_a_wrong_number() -> None:
    """The failure mode that matters: every word right except the figure."""
    judge = BuiltinJudge()
    contexts = ["Raw 1-second telemetry is retained for 90 days before downsampling."]
    right, _ = judge.faithfulness("Raw telemetry is retained for 90 days.", contexts)
    wrong, _ = judge.faithfulness("Raw telemetry is retained for 400 days.", contexts)
    assert right > wrong


def test_judge_scores_empty_context_as_unfaithful() -> None:
    score, supports = BuiltinJudge().faithfulness("The answer is forty two, definitely.", [])
    assert score == 0.0
    assert supports and not supports[0].supported


def test_context_precision_is_rank_weighted() -> None:
    """An irrelevant chunk at rank 1 must cost more than one at rank 5, because
    it occupies the highest-attention position in the prompt."""
    judge = BuiltinJudge()
    question = "How long are audit logs retained for compliance?"
    relevant = "Audit logs are retained for 7 years and reviewed manually before deletion."
    noise = "Deploys are frozen from Friday afternoon until Monday morning each week."

    good_first = judge.context_precision(question, [relevant, noise])
    bad_first = judge.context_precision(question, [noise, relevant])
    assert good_first > bad_first


def test_context_recall_detects_a_missing_fact() -> None:
    judge = BuiltinJudge()
    expected = "Audit logs are kept for seven years."
    assert judge.context_recall(expected, ["Audit logs are kept for seven years."]) == 1.0
    assert judge.context_recall(expected, ["Deploys are frozen on Fridays."]) < 1.0


def test_claim_extraction_splits_sentences_and_strips_markers() -> None:
    claims = extract_claims(
        "The fiscal year starts in October [1]. The company employs 418 people [2]."
    )
    assert len(claims) == 2
    assert "[1]" not in claims[0]
