"""The joint text-image space.

The requirement is that a **text query retrieves an image directly**, by what
the image looks like, not by what its caption says. That is what CLIP and SigLIP
are for, and `ClipJointEmbedder` below is the real thing.

It is not the default, because the default has to run in CI with no weights, no
GPU and no network. `HashingJointEmbedder` is the offline stand-in, and it is
worth being precise about what it is and is not.

**What it is.** A small, interpretable, genuinely *visual* embedding space. Every
dimension is a measurement taken from the image's pixels — chart type, trend
direction, value spread, ink density, colour distribution, edge orientation —
and a text query is projected into the same space through an explicit lexicon
(`VISUAL_LEXICON`) that maps words like "rising", "bar chart" and "photograph"
onto those same dimensions. A query asking about a rising trend scores highly
against a line chart whose plotted series slopes upward **and nothing in that
match came from the caption**, which is the property the evaluation tests.

**What it is not.** CLIP. It has a few dozen hand-chosen dimensions against
CLIP's hundreds of learned ones, it knows only the visual vocabulary written
down here, and it will not recognise a cat. It is a stand-in that preserves the
interface and the one behaviour the architecture depends on, chosen over a
random projection — which would preserve the interface and nothing else.

**Why the text index is separate.** CLIP's text tower is trained to sit near
images, not to discriminate between paragraphs, and it is measurably worse at
text-text retrieval than a dedicated text embedder. So pure-text matching uses
the text embedder and cross-modal matching uses this space, and the two are
combined by rank rather than by score — `docs/ARCHITECTURE.md` section 3 has
the argument.
"""

from __future__ import annotations

import re
from typing import Protocol

import numpy as np

from multirag.models import ChartKind, ChartSeries
from multirag.settings import Settings
from multirag.vision.chart import find_plot_area, load_pixels, read_chart

# The space. Every slot is a measurement with a name, which is what makes a
# retrieval explainable: "this figure was retrieved because the query asked for
# a falling trend and dimension 9 is 1.0".
SLOTS = (
    "aspect",
    "ink_density",
    "chroma",
    "has_axes",
    "kind_bar",
    "kind_line",
    "kind_diagram",
    "kind_photo",
    "trend_rising",
    "trend_falling",
    "trend_flat",
    "series_count",
    "value_spread",
    "peak_position",
    "trough_position",
    "edge_horizontal",
    "edge_vertical",
)
HUE_BUCKETS = 12
DIM = len(SLOTS) + HUE_BUCKETS
INDEX = {name: position for position, name in enumerate(SLOTS)}

# How words map onto pixels. Explicit, auditable, and the honest statement of
# this stand-in's vocabulary: everything it can match on is written here.
VISUAL_LEXICON: dict[str, tuple[str, float]] = {
    "bar": ("kind_bar", 1.0),
    "bars": ("kind_bar", 1.0),
    "histogram": ("kind_bar", 0.8),
    "column": ("kind_bar", 0.6),
    "line": ("kind_line", 1.0),
    "curve": ("kind_line", 0.9),
    "series": ("kind_line", 0.5),
    "over time": ("kind_line", 0.7),
    "diagram": ("kind_diagram", 1.0),
    "schematic": ("kind_diagram", 1.0),
    "arrangement": ("kind_diagram", 0.7),
    "single-line": ("kind_diagram", 0.8),
    "photo": ("kind_photo", 1.0),
    "photograph": ("kind_photo", 1.0),
    "condition": ("kind_photo", 0.5),
    "picture": ("kind_photo", 0.9),
    "improving": ("trend_rising", 0.9),
    "worsening": ("trend_falling", 0.9),
    "deteriorating": ("trend_falling", 0.9),
    "rising": ("trend_rising", 1.0),
    "increase": ("trend_rising", 0.9),
    "increasing": ("trend_rising", 0.9),
    "growth": ("trend_rising", 0.8),
    "grown": ("trend_rising", 0.8),
    "upward": ("trend_rising", 0.9),
    "up": ("trend_rising", 0.4),
    "falling": ("trend_falling", 1.0),
    "decline": ("trend_falling", 0.9),
    "declining": ("trend_falling", 0.9),
    "decrease": ("trend_falling", 0.9),
    "decreasing": ("trend_falling", 0.9),
    "downward": ("trend_falling", 0.9),
    "shrinking": ("trend_falling", 0.8),
    "flat": ("trend_flat", 1.0),
    "stable": ("trend_flat", 0.8),
    "unchanged": ("trend_flat", 0.8),
    "trend": ("has_axes", 0.6),
    "chart": ("has_axes", 0.9),
    "graph": ("has_axes", 0.9),
    "plot": ("has_axes", 0.8),
    "figure": ("has_axes", 0.4),
    "axis": ("has_axes", 0.7),
    "highest": ("value_spread", 0.8),
    "tallest": ("value_spread", 0.8),
    "largest": ("value_spread", 0.7),
    "lowest": ("value_spread", 0.8),
    "smallest": ("value_spread", 0.7),
    "cheapest": ("value_spread", 0.7),
    "compare": ("value_spread", 0.5),
    "comparison": ("value_spread", 0.5),
    "most": ("value_spread", 0.6),
    "fewest": ("value_spread", 0.6),
    "biggest": ("value_spread", 0.7),
    "ranking": ("value_spread", 0.6),
}
_TOKEN = re.compile(r"[a-z][a-z@\-]*")


class JointEmbedder(Protocol):
    @property
    def dim(self) -> int: ...

    @property
    def name(self) -> str: ...

    def embed_text(self, texts: list[str]) -> np.ndarray: ...

    def embed_image(self, paths: list[str]) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit: np.ndarray = matrix / np.maximum(norms, 1e-9)
    return unit


def image_descriptor(path: str, series: ChartSeries | None = None) -> np.ndarray:
    """Measure an image. Every value comes from its pixels."""
    vector = np.zeros(DIM, dtype=np.float32)
    try:
        pixels = load_pixels(path)
    except Exception:
        return vector

    height, width, _ = pixels.shape
    vector[INDEX["aspect"]] = float(np.clip(width / max(height, 1) / 3.0, 0.0, 1.0))

    flat = pixels.reshape(-1, 3)
    non_white = (flat.max(axis=1) < 236).mean()
    vector[INDEX["ink_density"]] = float(non_white)
    chroma = (flat.max(axis=1) - flat.min(axis=1)).mean() / 255.0
    vector[INDEX["chroma"]] = float(chroma)
    vector[INDEX["has_axes"]] = 1.0 if find_plot_area(pixels) is not None else 0.0

    # Hue histogram over chromatic pixels only: a white page and a grey
    # diagram have no hue, and counting their pixels would put every image in
    # the same bucket.
    coloured = flat[(flat.max(axis=1) - flat.min(axis=1)) > 40]
    if coloured.size:
        maxima = coloured.max(axis=1).astype(np.float32)
        minima = coloured.min(axis=1).astype(np.float32)
        span = np.maximum(maxima - minima, 1e-6)
        red, green, blue = (
            coloured[:, 0].astype(np.float32),
            coloured[:, 1].astype(np.float32),
            coloured[:, 2].astype(np.float32),
        )
        hue = np.where(
            maxima == red,
            ((green - blue) / span) % 6,
            np.where(maxima == green, (blue - red) / span + 2, (red - green) / span + 4),
        )
        buckets = np.clip((hue / 6.0 * HUE_BUCKETS).astype(int), 0, HUE_BUCKETS - 1)
        counts = np.bincount(buckets, minlength=HUE_BUCKETS).astype(np.float32)
        vector[len(SLOTS) :] = counts / max(counts.sum(), 1.0)

    # Edge orientation: a schematic is made of straight horizontal and
    # vertical strokes, a photograph is not.
    grey = pixels.mean(axis=2)
    vertical_edges = np.abs(np.diff(grey, axis=0)) > 40
    horizontal_edges = np.abs(np.diff(grey, axis=1)) > 40
    vector[INDEX["edge_horizontal"]] = float(np.clip(horizontal_edges.mean() * 8.0, 0.0, 1.0))
    vector[INDEX["edge_vertical"]] = float(np.clip(vertical_edges.mean() * 8.0, 0.0, 1.0))

    reading = series if series is not None else read_chart(path)
    kinds = {
        ChartKind.BAR: "kind_bar",
        ChartKind.LINE: "kind_line",
        ChartKind.DIAGRAM: "kind_diagram",
        ChartKind.PHOTO: "kind_photo",
    }
    slot = kinds.get(reading.kind)
    if slot:
        vector[INDEX[slot]] = 1.0
    if reading.trend in {"rising", "falling", "flat"}:
        vector[INDEX[f"trend_{reading.trend}"]] = 1.0
    if reading.values:
        vector[INDEX["series_count"]] = float(np.clip(len(reading.values) / 12.0, 0.0, 1.0))
        values = np.asarray(reading.values, dtype=np.float32)
        vector[INDEX["value_spread"]] = float(np.clip(values.max() - values.min(), 0.0, 1.0))
        vector[INDEX["peak_position"]] = float(values.argmax() / max(len(values) - 1, 1))
        vector[INDEX["trough_position"]] = float(values.argmin() / max(len(values) - 1, 1))
    return vector


def text_descriptor(text: str) -> np.ndarray:
    """Project a query into the visual space through the lexicon."""
    vector = np.zeros(DIM, dtype=np.float32)
    lowered = text.lower()
    for phrase, (slot, weight) in VISUAL_LEXICON.items():
        if " " in phrase:
            if phrase in lowered:
                vector[INDEX[slot]] = max(vector[INDEX[slot]], weight)
            continue
    for token in _TOKEN.findall(lowered):
        entry = VISUAL_LEXICON.get(token)
        if entry:
            slot, weight = entry
            vector[INDEX[slot]] = max(vector[INDEX[slot]], weight)
    # A query that names any visual concept is asking for something with axes
    # more often than not; without this a bare "which bar is tallest" scores
    # zero against every chart's `has_axes` dimension and loses to a paragraph.
    if vector[INDEX["kind_bar"]] or vector[INDEX["kind_line"]]:
        vector[INDEX["has_axes"]] = max(vector[INDEX["has_axes"]], 0.7)
    return vector


class HashingJointEmbedder:
    """The offline joint space. Deterministic, interpretable, no weights."""

    def __init__(self, settings: Settings | None = None) -> None:
        del settings

    @property
    def dim(self) -> int:
        return DIM

    @property
    def name(self) -> str:
        return "hashing-joint"

    def embed_text(self, texts: list[str]) -> np.ndarray:
        return _normalise(
            np.vstack([text_descriptor(text) for text in texts]) if texts else np.zeros((0, DIM), np.float32)
        )

    def embed_image(self, paths: list[str]) -> np.ndarray:
        if not paths:
            return np.zeros((0, DIM), dtype=np.float32)
        return _normalise(np.vstack([image_descriptor(path) for path in paths]))

    def explain(self, text: str, path: str) -> list[tuple[str, float]]:
        """Which dimensions made this match — used by `mr explain` and by
        `docs/OPERATIONS.md` when a retrieval looks wrong."""
        query = text_descriptor(text)
        image = image_descriptor(path)
        names = [*SLOTS, *[f"hue_{index}" for index in range(HUE_BUCKETS)]]
        contributions = [(names[index], float(query[index] * image[index])) for index in range(DIM)]
        return sorted((item for item in contributions if item[1] > 0), key=lambda item: -item[1])


class ClipJointEmbedder:
    """The real joint space: CLIP or SigLIP through `open_clip`.

    Installed with the `clip` extra. Kept behind a flag rather than made the
    default because it pulls in torch, and a repository whose test suite needs
    a two-gigabyte download is a repository whose test suite stops being run.
    """

    def __init__(self, settings: Settings) -> None:
        try:
            import open_clip  # noqa: PLC0415
            import torch  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "embeddings.joint_provider=clip requires the 'clip' extra: pip install 'multirag[clip]'"
            ) from exc
        self._torch = torch
        pretrained = "laion2b_s34b_b79k" if settings.embeddings.joint_provider == "clip" else "webli"
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            settings.embeddings.joint_model, pretrained=pretrained
        )
        self._tokenizer = open_clip.get_tokenizer(settings.embeddings.joint_model)
        self._model.eval()
        self._name = f"{settings.embeddings.joint_provider}:{settings.embeddings.joint_model}"

    @property
    def dim(self) -> int:
        return int(self._model.visual.output_dim)

    @property
    def name(self) -> str:
        return self._name

    def embed_text(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._torch.no_grad():
            features = self._model.encode_text(self._tokenizer(texts))
        return _normalise(features.cpu().numpy().astype(np.float32))

    def embed_image(self, paths: list[str]) -> np.ndarray:
        from PIL import Image  # noqa: PLC0415

        if not paths:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = []
        for path in paths:
            with Image.open(path) as handle:
                batch.append(self._preprocess(handle.convert("RGB")))
        with self._torch.no_grad():
            features = self._model.encode_image(self._torch.stack(batch))
        return _normalise(features.cpu().numpy().astype(np.float32))


def build_joint_embedder(settings: Settings) -> JointEmbedder:
    if settings.embeddings.joint_provider in {"clip", "siglip"}:
        return ClipJointEmbedder(settings)
    return HashingJointEmbedder(settings)
