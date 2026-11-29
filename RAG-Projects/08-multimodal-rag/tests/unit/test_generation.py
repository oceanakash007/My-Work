"""Generation: citations that resolve, images that travel, failures that show."""

from __future__ import annotations

import base64

import pytest

from multirag.models import Modality, cited_markers
from multirag.service import MultimodalService
from multirag.settings import Settings, build_settings
from multirag.vision.vlm import FallbackVision, OfflineVision, VisionUnavailable


@pytest.fixture(scope="module")
def service() -> MultimodalService:
    return MultimodalService.build("test")


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


class BrokenVision:
    """A vision model that is always down — the VLM outage, as a fixture."""

    name = "broken"

    def describe(self, figure: object) -> tuple[str, None]:
        raise VisionUnavailable("simulated outage")

    def score(self, question: str, text: str, image_path: str = "") -> float:
        raise VisionUnavailable("simulated outage")

    def answer(self, question: str, context: str, image_paths: list[str]) -> str:
        raise VisionUnavailable("simulated outage")


# -- citations ----------------------------------------------------------------- #


def test_every_marker_in_an_answer_resolves(service: MultimodalService) -> None:
    for question in (
        "Which storage technology has the lowest levelised cost?",
        "What is the utilisation of the Eastern region?",
        "Why was a larger transformer rejected at Grangemoor?",
    ):
        answer = service.answer(question)
        known = {citation.marker for citation in answer.citations}
        assert set(cited_markers(answer.text)) <= known, question


def test_a_claim_from_an_image_cites_the_figure_not_a_paragraph(service: MultimodalService) -> None:
    answer = service.answer("What trend does the peak demand chart show?")
    assert any(citation.modality is Modality.FIGURE for citation in answer.citations)
    assert "[Figure 1]" in answer.text


def test_the_modality_of_every_citation_is_recorded(service: MultimodalService) -> None:
    answer = service.answer("What is the utilisation of the Eastern region?")
    assert {citation.modality for citation in answer.citations} <= set(Modality)
    assert answer.modalities


# -- images travel with the answer ------------------------------------------------ #


def test_retrieved_images_come_back_inline(service: MultimodalService) -> None:
    answer = service.answer("Which storage technology has the lowest levelised cost?")
    assert answer.images
    assert answer.images[0].startswith("data:image/png;base64,")
    base64.b64decode(answer.images[0].split(",", 1)[1])


def test_a_text_only_answer_carries_no_images(service: MultimodalService) -> None:
    answer = service.answer("Why was the finer outage cause taxonomy abandoned?")
    assert not answer.images


def test_an_oversized_image_falls_back_to_a_url(settings: Settings, service: MultimodalService) -> None:
    """Silently truncating base64 produces an image that fails to decode in
    the browser with no explanation."""
    from multirag.generate import inline  # noqa: PLC0415

    settings.generation.max_inline_bytes = 10
    path = next(figure.image_path for figure in service.index.figures.values())
    assert inline(path, settings).startswith("/images/")


# -- degradation ------------------------------------------------------------------- #


def test_a_vlm_outage_degrades_to_the_text_path_and_still_answers(settings: Settings) -> None:
    """The Definition of Done: graceful degradation demonstrated with the VLM
    call mocked to fail."""
    service = MultimodalService(settings)
    service.vision = FallbackVision(
        primary=BrokenVision(),
        fallback=OfflineVision(settings),
        record=service._record_degradation,  # noqa: SLF001
    )
    service.ingest()
    answer = service.answer("Which storage technology has the lowest levelised cost?")
    assert answer.text, "the request failed instead of degrading"
    assert "Pumped" in answer.text


def test_a_vlm_outage_is_recorded_never_silent(settings: Settings) -> None:
    """A fallback nobody counts is discovered at the next quarterly review."""
    service = MultimodalService(settings)
    service.vision = FallbackVision(
        primary=BrokenVision(),
        fallback=OfflineVision(settings),
        record=service._record_degradation,  # noqa: SLF001
    )
    service.ingest()
    answer = service.answer("Which storage technology has the lowest levelised cost?")
    assert answer.degradations
    assert {item.stage for item in answer.degradations} <= {"describe", "rerank", "generate"}
    assert all(item.fell_back_to == "offline" for item in answer.degradations)


def test_ingestion_survives_a_vlm_outage(settings: Settings) -> None:
    service = MultimodalService(settings)
    service.vision = FallbackVision(
        primary=BrokenVision(),
        fallback=OfflineVision(settings),
        record=service._record_degradation,  # noqa: SLF001
    )
    report = service.ingest()
    assert report.figures == 6
    assert report.described == 6, "the fallback describer produced nothing"


def test_an_out_of_corpus_question_is_refused_rather_than_answered(service: MultimodalService) -> None:
    answer = service.answer("What is the average household electricity tariff in the northern district?")
    assert answer.abstained
    assert "do not address" in answer.text


def test_an_answer_with_no_evidence_abstains(settings: Settings) -> None:
    from multirag.generate import answer_question  # noqa: PLC0415

    answer = answer_question("anything", [], OfflineVision(settings), settings, lambda _item: None)
    assert answer.abstained
