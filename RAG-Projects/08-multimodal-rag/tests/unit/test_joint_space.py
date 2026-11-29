"""The joint text-image space: does a text query retrieve an image by its pixels?"""

from __future__ import annotations

import pytest

from multirag.embeddings.joint import (
    DIM,
    HashingJointEmbedder,
    image_descriptor,
    text_descriptor,
)
from multirag.service import MultimodalService


@pytest.fixture(scope="module")
def service() -> MultimodalService:
    return MultimodalService.build("test")


def path_for(service: MultimodalService, label: str) -> str:
    return next(figure.image_path for figure in service.index.figures.values() if figure.label == label)


def test_a_rising_query_prefers_the_rising_chart(service: MultimodalService) -> None:
    """The load report's chart rises and the forecast's falls. Nothing in this
    comparison touches a caption."""
    embedder = HashingJointEmbedder()
    query = embedder.embed_text(["a chart showing a rising trend"])
    rising = embedder.embed_image([path_for(service, "Figure 1")])
    falling = embedder.embed_image([path_for(service, "Figure 5")])
    assert float((query @ rising.T)[0][0]) > float((query @ falling.T)[0][0])


def test_a_falling_query_prefers_the_falling_chart(service: MultimodalService) -> None:
    embedder = HashingJointEmbedder()
    query = embedder.embed_text(["a chart showing a declining series"])
    rising = embedder.embed_image([path_for(service, "Figure 1")])
    falling = embedder.embed_image([path_for(service, "Figure 5")])
    assert float((query @ falling.T)[0][0]) > float((query @ rising.T)[0][0])


def test_a_bar_query_prefers_a_bar_chart_over_a_line_chart(service: MultimodalService) -> None:
    embedder = HashingJointEmbedder()
    query = embedder.embed_text(["a bar chart comparing categories"])
    bars = embedder.embed_image([path_for(service, "Figure 2")])
    line = embedder.embed_image([path_for(service, "Figure 1")])
    assert float((query @ bars.T)[0][0]) > float((query @ line.T)[0][0])


def test_a_photograph_query_prefers_the_photograph(service: MultimodalService) -> None:
    embedder = HashingJointEmbedder()
    query = embedder.embed_text(["a photograph of equipment condition"])
    photo = embedder.embed_image([path_for(service, "Figure 6")])
    chart = embedder.embed_image([path_for(service, "Figure 2")])
    assert float((query @ photo.T)[0][0]) > float((query @ chart.T)[0][0])


def test_a_query_with_no_visual_vocabulary_matches_nothing() -> None:
    """Returning nothing is correct: a zero vector scores zero against
    everything, and inventing a match would put an arbitrary figure into the
    context of every question."""
    assert not text_descriptor("what is the settlement period methodology").any()


def test_the_space_is_the_documented_size() -> None:
    assert HashingJointEmbedder().dim == DIM


def test_image_descriptors_are_normalised(service: MultimodalService) -> None:
    matrix = HashingJointEmbedder().embed_image([path_for(service, "Figure 1")])
    assert abs(float((matrix**2).sum()) - 1.0) < 1e-5


def test_a_match_can_be_explained(service: MultimodalService) -> None:
    """When a retrieval looks wrong, the first question is which dimension put
    it there."""
    contributions = HashingJointEmbedder().explain("a rising chart", path_for(service, "Figure 1"))
    names = [name for name, _ in contributions]
    assert "trend_rising" in names


def test_a_missing_image_yields_a_zero_descriptor() -> None:
    assert not image_descriptor("/nonexistent.png").any()
