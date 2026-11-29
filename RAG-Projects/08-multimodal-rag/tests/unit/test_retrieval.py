"""Unified retrieval: fusion across modalities, and what matched what."""

from __future__ import annotations

import pytest

from multirag.models import Modality, Retrieved
from multirag.service import MultimodalService
from multirag.settings import build_settings


@pytest.fixture(scope="module")
def service() -> MultimodalService:
    return MultimodalService.build("test")


def labels(results: list[Retrieved]) -> list[str]:
    return [item.chunk.label or item.chunk.citation for item in results]


def test_a_text_query_returns_a_mix_of_modalities(service: MultimodalService) -> None:
    found = {item.chunk.modality for item in service.search("regional demand and utilisation")}
    assert Modality.TEXT in found or Modality.TABLE in found


def test_a_visual_question_puts_a_figure_in_the_context(service: MultimodalService) -> None:
    results = service.search("which cause produced the most outages in the chart?")
    assert any(item.chunk.modality is Modality.FIGURE for item in results)


def test_a_figure_retrieved_by_its_pixels_is_labelled_as_such(service: MultimodalService) -> None:
    """The field that makes the multimodal path auditable: a figure retrieved
    because its caption shares a word is a different event from one retrieved
    because its pixels match."""
    results = service.search("a chart with a rising trend")
    figures = [item for item in results if item.chunk.modality is Modality.FIGURE]
    assert figures
    assert any(item.matched_on == "image" for item in figures)


def test_the_rising_chart_outranks_the_falling_one_for_a_rising_query(service: MultimodalService) -> None:
    figures = [item for item in service.search("a chart with a rising trend") if item.chunk.modality is Modality.FIGURE]
    order = [item.chunk.label for item in figures]
    assert order.index("Figure 1") < order.index("Figure 5")


def test_a_table_question_retrieves_the_table(service: MultimodalService) -> None:
    results = service.search("round-trip efficiency by storage technology")
    assert any(item.chunk.modality is Modality.TABLE for item in results)


def test_scores_from_two_spaces_are_never_added(service: MultimodalService) -> None:
    """Fusion is by rank. If a result's final score were the sum of its text
    and image cosines it would exceed either, and the weights would silently
    depend on two drifting score distributions."""
    results = service.search("a bar chart of levelised cost")
    for item in results:
        assert item.score <= 1.0
        assert item.score != pytest.approx(item.text_score + item.image_score) or item.image_score == 0.0


def test_reranking_reorders_by_a_single_cross_modal_scale(service: MultimodalService) -> None:
    results = service.search("which storage technology has the lowest levelised cost?")
    assert all(item.rerank_score is not None for item in results[:5])
    scores = [item.rerank_score for item in results[:5] if item.rerank_score is not None]
    assert len(scores) == 5
    assert scores == sorted(scores, reverse=True)


def test_reranking_can_be_switched_off() -> None:
    settings = build_settings("test")
    settings.retrieval.rerank = False
    service = MultimodalService(settings)
    service.ingest()
    assert all(item.rerank_score is None for item in service.search("levelised cost"))


def test_the_figure_floor_only_applies_to_visual_questions(service: MultimodalService) -> None:
    """A floor that always fires would put a chart into the context of every
    question, including ones about settlement methodology."""
    results = service.search("what changed about the settlement interface in 2021")
    promoted = [item for item in results if item.chunk.modality is Modality.FIGURE and item.matched_on == "image"]
    assert not promoted


def test_out_of_corpus_terms_are_reported(service: MultimodalService) -> None:
    assert service.index.unknown_ratio("household electricity tariff") > 0.5
    assert service.index.unknown_ratio("regional peak demand utilisation") == 0.0


def test_chunks_never_span_two_columns(service: MultimodalService) -> None:
    """The whole point of layout-aware parsing is lost if the chunker glues
    the columns back together."""
    for chunk in service.index.chunks:
        assert "single figure around Data quality" not in chunk.text
