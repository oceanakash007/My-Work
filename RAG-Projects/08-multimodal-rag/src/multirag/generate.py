"""Multimodal generation: answering with the images, not with words about them.

The rule this module enforces is simple and easy to lose: **when the context
includes a figure, the figure itself goes to the model.** Not its caption, not
the description generated at ingest — the pixels. A pipeline that retrieves an
image and then sends a text summary of it has done image retrieval and text
generation, and cannot answer "what does the chart show?" any better than a
text-only system.

Two further requirements shape the output.

**Every claim cites its modality.** "[Figure 2]" and "[Section 2.1]" are
different kinds of evidence, and a reader deserves to know which one a sentence
rests on. The markers come from the retrieved chunks, so the model is choosing
between markers that exist rather than writing them.

**The images come back with the answer.** A UI that shows the answer beside the
chart it was read from lets a person check it in a second. `generation.inline_images`
controls the encoding; base64 is the default because it needs no static host.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from pathlib import Path

from multirag.logging_setup import get_logger
from multirag.models import Answer, Citation, Degradation, Figure, Modality, Retrieved, cited_markers
from multirag.settings import Settings
from multirag.telemetry import ANSWER_MODALITIES, ANSWER_SECONDS, ANSWERS
from multirag.vision.vlm import VisionModel, VisionUnavailable

log = get_logger(__name__)


def build_context(
    results: list[Retrieved],
    settings: Settings,
    figure_for: Callable[[Retrieved], Figure | None],
) -> tuple[str, list[str], list[Citation]]:
    """Render the retrieved evidence, with a citation marker on every line.

    One line per piece of evidence, each prefixed with the marker the model is
    expected to cite. Markers are handed to the model rather than invented by
    it — the difference between a citation that resolves and one that looks
    like it should.
    """
    lines: list[str] = []
    images: list[str] = []
    citations: list[Citation] = []
    # A marker names a *place in a document* -- "[Section: Storage Economics
    # Review]", "[Figure 2]" -- not a chunk. Several retrieved chunks routinely
    # come from the same place, and listing that place five times makes a
    # four-source answer look like an eight-source one. The context still gets
    # a line per chunk; only the citation list is deduplicated.
    seen: set[str] = set()
    for item in results[: settings.generation.max_context_chunks]:
        chunk = item.chunk
        marker = chunk.citation
        figure = figure_for(item)
        if chunk.modality is Modality.FIGURE and figure is not None:
            description = figure.description or figure.caption or "(no description available)"
            lines.append(f"{marker} {description}")
            if figure.image_path and len(images) < settings.generation.max_images:
                images.append(figure.image_path)
        else:
            lines.append(f"{marker} {chunk.text}")
        if marker in seen:
            continue
        seen.add(marker)
        citations.append(
            Citation(
                marker=marker,
                modality=chunk.modality,
                doc_id=chunk.doc_id,
                page=chunk.page,
                label=chunk.label,
                image_path=(figure.image_path if figure else ""),
            )
        )
    return "\n".join(lines), images, citations


def inline(path: str, settings: Settings) -> str:
    """Encode an image for the response body."""
    mode = settings.generation.inline_images
    if mode == "none" or not path:
        return ""
    if mode == "url":
        return f"/images/{Path(path).name}"
    data = Path(path).read_bytes()
    if len(data) > settings.generation.max_inline_bytes:
        # Better a URL than a response body nobody can read. Silently
        # truncating base64 produces an image that fails to decode in the
        # browser with no explanation.
        return f"/images/{Path(path).name}"
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def answer_question(
    question: str,
    results: list[Retrieved],
    vision: VisionModel,
    settings: Settings,
    figure_for: Callable[[Retrieved], Figure | None],
    degradations: list[Degradation] | None = None,
) -> Answer:
    """Generate an answer from the retrieved evidence."""
    started = time.monotonic()
    degradations = degradations if degradations is not None else []

    if not results:
        ANSWERS.labels(outcome="no_evidence").inc()
        return Answer(
            question=question,
            text="No evidence in the indexed documents addresses this question.",
            generator=vision.name,
            abstained=True,
            degradations=degradations,
            seconds=round(time.monotonic() - started, 4),
        )

    context, images, citations = build_context(results, settings, figure_for)
    try:
        text = vision.answer(question, context, images)
    except VisionUnavailable as exc:
        # The wrapper in `vision/vlm.py` normally catches this; reaching here
        # means generation was called with an unwrapped model. Degrade rather
        # than fail the request, and record it.
        from multirag.vision.vlm import OfflineVision  # noqa: PLC0415

        degradations.append(Degradation(stage="generate", reason=str(exc)[:200], fell_back_to="offline"))
        text = OfflineVision(settings).answer(question, context, images)

    used = set(cited_markers(text))
    resolved = [citation for citation in citations if citation.marker in used]
    if settings.generation.require_citations and not resolved:
        # An answer citing nothing is an answer nobody can check. The evidence
        # is shown instead of prose that cannot be traced to it.
        ANSWERS.labels(outcome="uncited").inc()
        text = "The evidence retrieved does not support a citable answer. What was found:\n" + "\n".join(
            f"- {line}" for line in context.splitlines()[:4]
        )
        resolved = citations[:1]

    shown = [inline(citation.image_path, settings) for citation in resolved if citation.image_path]
    for citation in resolved:
        ANSWER_MODALITIES.labels(modality=citation.modality.value).inc()
    ANSWERS.labels(outcome="answered").inc()
    ANSWER_SECONDS.observe(time.monotonic() - started)
    return Answer(
        question=question,
        text=text.strip(),
        citations=resolved,
        retrieved=results,
        images=[image for image in shown if image],
        degradations=degradations,
        generator=vision.name,
        seconds=round(time.monotonic() - started, 4),
    )
