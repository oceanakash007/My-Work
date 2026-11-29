"""Cross-modal reranking: one relevance ordering across text and images.

Fusion (in `index.py`) combines two rankings that were produced by different
mechanisms. It is deliberately ignorant of *content*: reciprocal rank fusion
knows only positions. That gets the right candidates into the shortlist and is
not enough to order them, because the question "does this actually answer what
was asked?" cannot be answered from a cosine.

So a vision-language model scores each shortlisted candidate against the
question — the text of a text chunk, the pixels of a figure — on one scale. One
model, one scale, one ordering across modalities. Scoring text with a text model
and images with an image model and then trying to reconcile the two numbers is
the thing this stage exists to avoid.

Reranking is the most expensive stage per unit of benefit, so it is bounded
(`retrieval.rerank_candidates`), skippable (`retrieval.rerank`), and degrades to
the fusion ordering when the model is unavailable — with the degradation
recorded, never silently.
"""

from __future__ import annotations

from collections.abc import Callable

from multirag.logging_setup import get_logger
from multirag.models import Modality, Retrieved
from multirag.settings import Settings
from multirag.telemetry import RERANK_MOVES
from multirag.vision.vlm import VisionModel, VisionUnavailable

log = get_logger(__name__)


def rerank(
    question: str,
    candidates: list[Retrieved],
    vision: VisionModel,
    settings: Settings,
    image_path_for: Callable[[Retrieved], str],
) -> list[Retrieved]:
    """Score the shortlist with the vision model and re-order it."""
    if not settings.retrieval.rerank or len(candidates) < 2:
        return candidates
    shortlist = candidates[: settings.retrieval.rerank_candidates]
    tail = candidates[settings.retrieval.rerank_candidates :]

    scored: list[tuple[float, Retrieved]] = []
    for item in shortlist:
        path = image_path_for(item) if item.chunk.modality is Modality.FIGURE else ""
        try:
            score = vision.score(question, item.chunk.text, path)
        except VisionUnavailable:
            # Partway through the shortlist the model went away. Returning the
            # fusion order is right: a list half-reranked by one scale and half
            # by another is ordered by neither.
            log.warning("rerank_unavailable", answered=len(scored), of=len(shortlist))
            raise
        scored.append((score, item))

    scored.sort(key=lambda pair: (-pair[0], pair[1].rank))
    reranked: list[Retrieved] = []
    for new_rank, (score, item) in enumerate(scored):
        RERANK_MOVES.observe(abs(item.rank - new_rank))
        reranked.append(item.with_rerank(round(score, 4), new_rank))
    return [*reranked, *tail]
