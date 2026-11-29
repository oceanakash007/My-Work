"""Testing the tests.

Two jobs. Every judge is run against an answer broken in the way it exists to
detect — a judge that has never returned zero has never been tested. And the
golden set's central claim is verified by ablation: each `image_only` question
is re-asked with figures removed from retrieval, and its expected answer must
*disappear*. That is what proves the question is genuinely image-only rather
than quietly answerable from prose — and it is the check that stops
`visual_grounding` from reading 1.000 while the system has stopped looking at
images.
"""

from __future__ import annotations

import pytest

from multirag.eval import judges
from multirag.eval.harness import Example, check_structure, load_golden, run_eval
from multirag.models import Answer, Citation, Modality
from multirag.service import MultimodalService
from multirag.settings import Settings, build_settings


@pytest.fixture(scope="module")
def service() -> MultimodalService:
    return MultimodalService.build("test")


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


def answer_with(text: str, markers: list[tuple[str, Modality]]) -> Answer:
    return Answer(
        question="q",
        text=text,
        citations=[Citation(marker=marker, modality=modality, doc_id="d", page=1) for marker, modality in markers],
    )


# -- the judges, against answers broken on purpose ------------------------------- #


def test_the_accuracy_judge_fails_a_wrong_answer() -> None:
    assert judges.judge_accuracy(answer_with("Hydrogen is cheapest", []), ["Pumped"]).score == 0.0
    assert judges.judge_accuracy(answer_with("Pumped is cheapest", []), ["Pumped"]).score == 1.0


def test_the_visual_grounding_judge_fails_a_text_only_answer() -> None:
    """Right answer, wrong evidence: the system found the fact in prose, which
    means the question was never image-only."""
    text_only = answer_with("Pumped is cheapest [Section: Storage]", [("[Section: Storage]", Modality.TEXT)])
    assert judges.judge_visual_grounding(text_only, ["Pumped"], "Figure 2").score == 0.0


def test_the_visual_grounding_judge_fails_a_cited_but_wrong_answer() -> None:
    """Retrieved the right picture and could not read it."""
    wrong = answer_with("[Figure 2] shows Hydrogen with the smallest value.", [("[Figure 2]", Modality.FIGURE)])
    assert judges.judge_visual_grounding(wrong, ["Pumped"], "Figure 2").score == 0.0


def test_the_visual_grounding_judge_fails_the_wrong_figure() -> None:
    other = answer_with("[Figure 5] shows Pumped", [("[Figure 5]", Modality.FIGURE)])
    assert judges.judge_visual_grounding(other, ["Pumped"], "Figure 2").score == 0.0


def test_the_citation_judge_fails_a_fabricated_marker() -> None:
    dangling = answer_with("The answer is X [Figure 9].", [("[Figure 2]", Modality.FIGURE)])
    assert judges.judge_citation_integrity(dangling).score < 1.0


def test_the_modality_judge_fails_evidence_of_the_wrong_kind() -> None:
    """A question whose answer is in a table, answered from prose that
    mentions the table, is wrong in a way that reads as right."""
    prose = answer_with("96% [Section: Regional demand]", [("[Section: Regional demand]", Modality.TEXT)])
    assert judges.judge_modality(prose, "table").score == 0.0


def test_the_abstention_judge_fails_an_answer_that_should_not_exist() -> None:
    assert judges.judge_abstention(answer_with("The tariff is 18p/kWh", []), True).score == 0.0
    assert judges.judge_abstention(answer_with("The documents do not address this", []), True).score == 1.0


# -- the golden set ---------------------------------------------------------------- #


def test_the_golden_set_is_large_enough(settings: Settings) -> None:
    examples = load_golden(settings)
    assert len(examples) >= 30
    assert sum(1 for example in examples if example.kind == "image_only") >= 8


def test_the_golden_set_covers_every_modality(settings: Settings) -> None:
    kinds = {example.kind for example in load_golden(settings)}
    assert {"image_only", "table", "text", "figure", "abstain"} <= kinds


def test_golden_ids_are_unique(settings: Settings) -> None:
    ids = [example.id for example in load_golden(settings)]
    assert len(ids) == len(set(ids))


@pytest.mark.slow
def test_image_only_questions_really_are_image_only(settings: Settings) -> None:
    """The ablation. With figures removed from retrieval, every `image_only`
    question must lose its expected answer. A question that survives is one
    the corpus answers in prose, and scoring it as visual grounding would be
    measuring nothing."""
    ablated = build_settings("test")
    ablated.retrieval.weight_figure = 0.0
    ablated.retrieval.min_figures_when_visual = 0
    ablated.generation.max_images = 0
    service = MultimodalService(ablated)
    service.ingest()
    # Remove the figures from the index entirely: weights alone still leave a
    # figure reachable through its caption, and the claim being tested is
    # about the *content*, not the ranking.
    service.index.chunks = [chunk for chunk in service.index.chunks if chunk.modality is not Modality.FIGURE]
    service.index.build()

    survivors = []
    for example in load_golden(settings):
        if example.kind != "image_only" or not example.expect:
            continue
        answer = service.answer(example.question)
        if all(item.lower() in answer.text.lower() for item in example.expect):
            survivors.append((example.id, example.expect))
    assert not survivors, f"answerable without any figure: {survivors}"


# -- the harness --------------------------------------------------------------------- #


def test_the_harness_reports_a_deliberately_impossible_expectation(service: MultimodalService) -> None:
    impossible = Example(
        id="X00",
        question="Which storage technology has the lowest levelised cost?",
        kind="image_only",
        expect=["Unobtainium"],
        expect_figure="Figure 2",
    )
    result = run_eval(service, [impossible])
    assert not result.passed
    assert any("X00" in failure for failure in result.failures)


def test_a_known_gap_is_reported_but_does_not_fail_the_gate(service: MultimodalService) -> None:
    gap = Example(
        id="X01",
        question="Which storage technology has the lowest levelised cost?",
        expect=["Unobtainium"],
        known_gap="deliberately impossible, to prove known gaps are excluded from the headline",
    )
    result = run_eval(service, [gap])
    assert result.passed
    assert result.known_gaps


def test_structure_checks_report_the_parse_not_the_answers(service: MultimodalService) -> None:
    """When table extraction breaks, every answer that needed a table gets
    worse; reading only the answer metrics sends the investigation to the
    generator."""
    names = {item.name for item in check_structure(service)}
    assert {"table_structure", "caption_association", "figure_description", "layout_fidelity"} <= names
    scores = {item.name: item.score for item in check_structure(service)}
    assert scores["layout_fidelity"] == 1.0
