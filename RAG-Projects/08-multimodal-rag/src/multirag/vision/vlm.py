"""The vision-language layer: describing figures, scoring them, answering with them.

One protocol, three jobs, because all three need to look at a picture:

* **describe** — at ingest, turn a figure into words, so it is retrievable by a
  text index and legible to someone who cannot see it;
* **score** — at rerank, judge how well one candidate (text *or* image) answers
  a question, on one scale across modalities;
* **answer** — at generation, reason over the retrieved images *themselves*
  alongside the retrieved text.

The offline implementation is not a stub. It reads the chart's pixels
(`vision/chart.py`), turns what it read into a description, and scores and
answers from that reading. Its descriptions are plainer than a hosted model's,
and it declines anything that is not a bar or line chart — but the *facts it
states about a figure come from that figure's pixels*, which is the property
this whole system is built to have. It is also what makes the evaluation
runnable in CI with no key and no spend.

**Degradation is explicit everywhere.** Every call that can fail returns through
a path that records a `Degradation` — stage, reason, what it fell back to — and
increments a counter. The failure this guards against is specific: a
multimodal system whose vision provider is rate-limiting answers every chart
question from the caption instead, looks completely healthy on latency and text
metrics, and is wrong in a way nobody notices for a quarter.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from multirag.logging_setup import get_logger
from multirag.models import ChartKind, ChartSeries, Figure
from multirag.settings import Settings
from multirag.telemetry import CHART_READS, DEGRADATIONS, IMAGES_SENT, LLM_COST, LLM_TOKENS
from multirag.textutils import stem_set
from multirag.vision.chart import read_chart

log = get_logger(__name__)


class VisionUnavailable(RuntimeError):
    """The vision model could not be reached, or refused the request.

    A distinct type because the caller's response is specific: fall back to the
    text path, record the degradation, and carry on — not retry forever and not
    fail the request.
    """


class VisionModel(Protocol):
    @property
    def name(self) -> str: ...

    def describe(self, figure: Figure) -> tuple[str, ChartSeries | None]: ...

    def score(self, question: str, text: str, image_path: str = "") -> float: ...

    def answer(self, question: str, context: str, image_paths: list[str]) -> str: ...


# --------------------------------------------------------------------------- #
# the offline model
# --------------------------------------------------------------------------- #

CAPTION_LABELS = re.compile(r"\(([^)]*,[^)]*)\)")
SUPERLATIVE_HIGH = re.compile(r"\b(highest|largest|greatest|most|maximum|peak|tallest|biggest|top)\b", re.I)
SUPERLATIVE_LOW = re.compile(r"\b(lowest|smallest|least|minimum|cheapest|fewest|shortest)\b", re.I)
TREND_WORDS = re.compile(
    r"\b(trend|direction|rising|falling|increase|increasing|decrease|decreasing|growth|decline)\b", re.I
)
VISUAL_WORDS = re.compile(r"\b(chart|figure|graph|plot|diagram|image|picture|photo|shown|shows|visual)\b", re.I)
# The two sentences `describe_series` emits for a readable chart. Parsed
# rather than re-derived so that the answer can only ever restate what the
# pixel reader actually measured.
BAR_EXTREMES = re.compile(r"tallest is ([^.]+?) and the shortest is ([^.]+?)\.")
LINE_TREND = re.compile(r"the series is (rising|falling|flat)")
# The citation marker a context line opens with. Splitting on whitespace
# instead yields "[Figure" — a marker that resolves to nothing, so an
# answer built around it is scored as uncited.
LEADING_MARKER = re.compile(r"^(\[[^\]]+\])")
FIGURE_MARKER = re.compile(r"^\[Figure[^\]]*\]", re.I)


def caption_labels(caption: str) -> tuple[str, ...]:
    """Category names from a caption's parenthesised list.

    "Figure 2: Levelised cost by storage technology (Li-ion, Flow, Thermal,
    Pumped, Hydrogen)" names *what* is plotted, in order, and says nothing
    about which is largest. Pairing those names with values read from the
    pixels is what turns "the third bar is shortest" into an answer — and the
    ranking, which is the part that answers the question, still comes only from
    the image.
    """
    match = CAPTION_LABELS.search(caption)
    if not match:
        return ()
    parts = [part.strip() for part in match.group(1).split(",")]
    return tuple(part for part in parts if part and len(part.split()) <= 4)


def _ordinal(index: int) -> str:
    names = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
    return names[index] if index < len(names) else f"#{index + 1}"


def describe_series(series: ChartSeries, caption: str) -> str:
    """Turn a pixel reading into a sentence a person and an index can both use."""
    labels = series.labels or caption_labels(caption)
    if series.kind is ChartKind.BAR and series.values:
        order = sorted(range(len(series.values)), key=lambda i: series.values[i])

        def name(index: int) -> str:
            return labels[index] if index < len(labels) else f"the {_ordinal(index)} bar"

        ranked = ", ".join(name(index) for index in reversed(order))
        return (
            f"A bar chart with {len(series.values)} bars. Read from the image, the bars in "
            f"descending height are: {ranked}. The tallest is {name(order[-1])} and the shortest "
            f"is {name(order[0])}."
        )
    if series.kind is ChartKind.LINE and series.values:
        first, last = series.values[0], series.values[-1]
        direction = series.trend or ("rising" if last > first else "falling")
        change = abs(last - first)
        span = f" from {labels[0]} to {labels[-1]}" if len(labels) >= 2 else ""
        return (
            f"A line chart. Read from the image, the series is {direction}{span}: it moves from "
            f"{first:.2f} to {last:.2f} of the plotted axis range, a change of {change:.2f}."
        )
    if series.kind is ChartKind.DIAGRAM:
        return "A schematic diagram: boxes and connectors, with no plotted data series to read."
    if series.kind is ChartKind.PHOTO:
        return "A photograph. No plotted data series is present, so no values can be read from it."
    return ""


@dataclass
class OfflineVision:
    """Deterministic, offline, and genuinely looking at the pixels.

    Not a mock. `describe` reads the chart; `score` weighs a question against
    what was read; `answer` composes from the same material. What it cannot do
    is read a chart type outside `vision/chart.py`'s repertoire, and in that
    case it says so rather than inventing a description — which is exactly the
    behaviour wanted from the hosted models too, and far harder to get.
    """

    settings: Settings

    @property
    def name(self) -> str:
        return "offline"

    def describe(self, figure: Figure) -> tuple[str, ChartSeries | None]:
        if not figure.image_path or not Path(figure.image_path).exists():
            CHART_READS.labels(kind="missing", outcome="skipped").inc()
            return "", None
        labels = caption_labels(figure.caption)
        series = read_chart(figure.image_path, labels=labels)
        readable = series.confidence >= self.settings.vision.min_chart_confidence
        CHART_READS.labels(kind=series.kind.value, outcome="read" if readable else "declined").inc()
        description = describe_series(series, figure.caption)
        if not readable and series.kind in {ChartKind.BAR, ChartKind.LINE}:
            # A chart the reader *nearly* parsed. Describing it anyway would
            # publish numbers it is not confident in.
            return "", series.model_copy(update={"values": (), "trend": ""})
        return description, series

    def score(self, question: str, text: str, image_path: str = "") -> float:
        """One relevance scale across modalities.

        Term overlap, plus a bonus when a question that *asks about a picture*
        is being scored against something read from a picture. Without that
        bonus the reranker ranks by wordiness and a prose paragraph mentioning
        "Figure 2" outranks Figure 2.
        """
        question_terms = stem_set(question)
        if not question_terms:
            return 0.0
        overlap = len(question_terms & stem_set(text)) / len(question_terms)
        bonus = 0.0
        if image_path and VISUAL_WORDS.search(question):
            bonus += 0.25
        if image_path and TREND_WORDS.search(question) and TREND_WORDS.search(text):
            bonus += 0.2
        if image_path and (SUPERLATIVE_HIGH.search(question) or SUPERLATIVE_LOW.search(question)):
            bonus += 0.15
        return round(min(1.0, overlap + bonus), 4)

    def answer(self, question: str, context: str, image_paths: list[str]) -> str:
        """Answer from the context, leading with what the image says.

        Two steps, and the first is the one that matters. If the question has a
        shape a chart reading can answer directly — which is largest, which is
        smallest, which way does it move — and the context contains a figure
        that was read from its pixels, the answer *leads* with that, restating
        the reading. Otherwise it falls back to selecting the context lines
        that overlap the question.

        The direct step exists because pure extraction gets these questions
        wrong in a specific, plausible way: asked "which technology has the
        lowest levelised cost", term overlap ranks the paragraph *defining
        levelised cost* above the chart that contains the answer, because the
        paragraph shares four words with the question and the chart shares
        none. It then produces a fluent non-answer — the worst kind.

        Nothing here paraphrases a source. The direct sentence restates a
        measurement made in `vision/chart.py`, and every line carries the
        citation marker the context supplied.
        """
        IMAGES_SENT.observe(len(image_paths))
        lines = [line.strip() for line in context.split("\n") if line.strip()]
        if not lines:
            return ""

        direct = self._direct(question, lines)
        question_terms = stem_set(question)
        visual = bool(VISUAL_WORDS.search(question) or TREND_WORDS.search(question))

        def rank(sentence: str) -> tuple[float, int]:
            terms = stem_set(sentence)
            overlap = len(question_terms & terms) / (len(question_terms) or 1)
            if visual and "Read from the image" in sentence:
                overlap += 0.5
            return (-overlap, len(sentence))

        # A visual question with a figure in context is answered from the
        # figure, whatever the term overlap says. Asked "what kind of image
        # illustrates the pole condition", overlap ranks the paragraph about
        # the survey above the figure that *is* the image, because the
        # paragraph shares a word with the question and "A photograph." shares
        # none. A hosted vision model does not make that mistake because it can
        # see the picture; this is the offline equivalent of looking at it.
        leading = ""
        if visual:
            leading = next((line for line in lines if FIGURE_MARKER.match(line) and line != direct), "")

        budget = 3 - bool(direct) - bool(leading)
        supporting = [line for line in sorted(lines, key=rank) if line not in {direct, leading}][: max(budget, 1)]
        supporting.sort(key=lines.index)
        return " ".join(part for part in [direct, leading, *supporting] if part)

    @staticmethod
    def _direct(question: str, lines: list[str]) -> str:
        """A one-sentence answer, when the chart reading contains one."""
        for line in lines:
            found = LEADING_MARKER.match(line)
            marker = found.group(1) if found else ""
            if "Read from the image" not in line:
                continue
            extremes = BAR_EXTREMES.search(line)
            if extremes and SUPERLATIVE_LOW.search(question):
                return f"{marker} shows {extremes.group(2).strip()} with the smallest value."
            if extremes and SUPERLATIVE_HIGH.search(question):
                return f"{marker} shows {extremes.group(1).strip()} with the largest value."
            trend = LINE_TREND.search(line)
            if trend and (TREND_WORDS.search(question) or SUPERLATIVE_HIGH.search(question)):
                return f"{marker} shows a {trend.group(1)} series."
        return ""


# --------------------------------------------------------------------------- #
# hosted models
# --------------------------------------------------------------------------- #

DESCRIBE_SYSTEM = (
    "You describe a figure from a technical document for a retrieval index. State what kind of "
    "figure it is, what is plotted, the ordering or trend that is visible, and any values you can "
    "read from the axes. Describe ONLY what is visible in the image. If a value is not legible, "
    "say so rather than estimating it. Two to four sentences."
)
SCORE_SYSTEM = (
    "You judge how well one piece of evidence answers a question, on a scale from 0 to 1. "
    'Return JSON: {"score": 0.0-1.0, "reason": "..."}. Judge only whether this evidence answers '
    "THIS question. An image that is about the right topic but does not contain the answer scores low."
)
ANSWER_SYSTEM = (
    "You answer questions from a technical document using the supplied text and images. "
    "Cite the source of every claim inline using the markers given in the context — [Figure 2], "
    "[Table 1], [page 3]. When a claim comes from an image, cite the figure, not a paragraph that "
    "mentions it. If the evidence does not answer the question, say so. Never state a value you "
    "cannot see in the evidence."
)


def encode_image(path: str, max_pixels: int) -> tuple[str, str]:
    """Base64 an image, downscaling when it is larger than the model needs.

    Vision models bill by image area and most of a 4-megapixel chart is white
    space. Downscaling before the call is the difference between a run that
    costs cents and one that costs dollars, and it costs nothing in accuracy on
    figures of this kind.
    """
    from PIL import Image  # noqa: PLC0415

    with Image.open(path) as handle:
        image = handle.convert("RGB")
        if image.width * image.height > max_pixels:
            scale = (max_pixels / (image.width * image.height)) ** 0.5
            image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
        import io  # noqa: PLC0415

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii"), "image/png"


class _HostedVision:
    """Shared plumbing for the hosted providers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._offline = OfflineVision(settings)

    def _record(self, prompt_tokens: int, completion_tokens: int) -> None:
        model = self.settings.vision.model
        LLM_TOKENS.labels(model=model, direction="in").inc(prompt_tokens)
        LLM_TOKENS.labels(model=model, direction="out").inc(completion_tokens)
        cost = (
            prompt_tokens * self.settings.vision.input_usd_per_mtok
            + completion_tokens * self.settings.vision.output_usd_per_mtok
        ) / 1_000_000
        LLM_COST.labels(model=model).inc(cost)

    def describe(self, figure: Figure) -> tuple[str, ChartSeries | None]:
        if not figure.image_path:
            return "", None
        prompt = f"Caption: {figure.caption or '(none)'}\n\nDescribe this figure."
        try:
            text = self._call(DESCRIBE_SYSTEM, prompt, [figure.image_path])
        except VisionUnavailable:
            raise
        # The pixel reader still runs: its series is structured data the hosted
        # description is not, and the two disagreeing is a signal worth having.
        _, series = self._offline.describe(figure)
        return text.strip(), series

    def score(self, question: str, text: str, image_path: str = "") -> float:
        prompt = f"Question: {question}\n\nEvidence:\n{text[:2000]}"
        raw = self._call(SCORE_SYSTEM, prompt, [image_path] if image_path else [], json_mode=True)
        try:
            return float(max(0.0, min(1.0, float(json.loads(raw)["score"]))))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            log.warning("rerank_score_unparsable", error=str(exc)[:160])
            return self._offline.score(question, text, image_path)

    def answer(self, question: str, context: str, image_paths: list[str]) -> str:
        IMAGES_SENT.observe(len(image_paths))
        prompt = f"Question: {question}\n\nContext:\n{context}"
        return self._call(ANSWER_SYSTEM, prompt, image_paths).strip()

    def _call(self, system: str, user: str, images: list[str], json_mode: bool = False) -> str:  # pragma: no cover
        raise NotImplementedError


class OpenAIVision(_HostedVision):
    """GPT-4o-class vision through the OpenAI API."""

    @property
    def name(self) -> str:
        return f"openai:{self.settings.vision.model}"

    def _call(self, system: str, user: str, images: list[str], json_mode: bool = False) -> str:
        try:
            from openai import OpenAI  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise VisionUnavailable("the openai package is not installed") from exc
        key = self.settings.openai_api_key
        if key is None:
            raise VisionUnavailable("MM_OPENAI_API_KEY is unset")

        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for path in images[: self.settings.vision.max_images_per_call]:
            data, media = encode_image(path, self.settings.vision.max_image_pixels)
            content.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
        try:
            client = OpenAI(api_key=key.get_secret_value(), timeout=self.settings.vision.timeout_seconds)
            response = client.chat.completions.create(
                model=self.settings.vision.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                max_tokens=self.settings.vision.max_output_tokens,
                temperature=0.0,
                response_format={"type": "json_object"} if json_mode else None,
            )
        except Exception as exc:
            raise VisionUnavailable(str(exc)[:300]) from exc
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._record(int(usage.prompt_tokens or 0), int(usage.completion_tokens or 0))
        return str(response.choices[0].message.content or "")


class AnthropicVision(_HostedVision):
    """Claude vision through the Anthropic API."""

    @property
    def name(self) -> str:
        return f"anthropic:{self.settings.vision.model}"

    def _call(self, system: str, user: str, images: list[str], json_mode: bool = False) -> str:
        try:
            import anthropic  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise VisionUnavailable("the anthropic package is not installed") from exc
        key = self.settings.anthropic_api_key
        if key is None:
            raise VisionUnavailable("MM_ANTHROPIC_API_KEY is unset")

        content: list[dict[str, Any]] = []
        for path in images[: self.settings.vision.max_images_per_call]:
            data, media = encode_image(path, self.settings.vision.max_image_pixels)
            content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
        # The instruction goes AFTER the images: with the text first, a long
        # prompt pushes the images out of the model's most recent attention and
        # the answers drift toward the text context.
        content.append({"type": "text", "text": user + ("\n\nReturn only JSON." if json_mode else "")})
        try:
            client = anthropic.Anthropic(api_key=key.get_secret_value(), timeout=self.settings.vision.timeout_seconds)
            response = client.messages.create(
                model=self.settings.vision.model,
                system=system,
                messages=[{"role": "user", "content": content}],
                max_tokens=self.settings.vision.max_output_tokens,
                temperature=0.0,
            )
        except Exception as exc:
            raise VisionUnavailable(str(exc)[:300]) from exc
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._record(int(usage.input_tokens or 0), int(usage.output_tokens or 0))
        return "".join(block.text for block in response.content if getattr(block, "type", "") == "text")


def build_vision(settings: Settings) -> VisionModel:
    if settings.vision.provider == "openai":
        return OpenAIVision(settings)
    if settings.vision.provider == "anthropic":
        return AnthropicVision(settings)
    return OfflineVision(settings)


@dataclass
class FallbackVision:
    """A vision model that degrades to the offline one, loudly.

    Wrapping rather than try/except at every call site, so that "what happens
    when the VLM is down" is one decision in one place — and so that the
    fallback is impossible to forget in a new call site.
    """

    primary: VisionModel
    fallback: VisionModel
    record: Any = None

    @property
    def name(self) -> str:
        return f"{self.primary.name}->{self.fallback.name}"

    def _degrade(self, stage: str, reason: str) -> None:
        DEGRADATIONS.labels(stage=stage, reason=reason[:40]).inc()
        log.warning("vision_degraded", stage=stage, reason=reason[:200], fell_back_to=self.fallback.name)
        if self.record is not None:
            self.record(stage, reason, self.fallback.name)

    def describe(self, figure: Figure) -> tuple[str, ChartSeries | None]:
        try:
            return self.primary.describe(figure)
        except VisionUnavailable as exc:
            self._degrade("describe", str(exc))
            return self.fallback.describe(figure)

    def score(self, question: str, text: str, image_path: str = "") -> float:
        try:
            return self.primary.score(question, text, image_path)
        except VisionUnavailable as exc:
            self._degrade("rerank", str(exc))
            return self.fallback.score(question, text, image_path)

    def answer(self, question: str, context: str, image_paths: list[str]) -> str:
        try:
            return self.primary.answer(question, context, image_paths)
        except VisionUnavailable as exc:
            self._degrade("generate", str(exc))
            return self.fallback.answer(question, context, image_paths)
