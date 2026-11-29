"""Reading a chart off its pixels.

This is the module that decides whether "multimodal" means anything here. A
system that OCRs a figure's caption and calls that visual understanding cannot
answer "what trend does the chart show?" — the trend is in the pixels and
nowhere else. So this reads the pixels.

What it does, in order:

1. **Find the plot area.** The axis spines are the longest dark runs on the
   left and bottom; everything outside them is tick labels and axis titles.
2. **Find the series colour.** The most common *chromatic* colour inside the
   plot area — high saturation, so it cannot be the black axes, the grey grid
   or the white background. Charts drawn in one colour are the common case and
   the only case this claims to handle.
3. **Decide what kind of chart it is.** For every x-column touched by the
   series, measure how much of the distance from the topmost series pixel down
   to the baseline is filled. Bars fill nearly all of it; a plotted line fills
   almost none. That single ratio separates the two reliably and needs no
   template matching.
4. **Read the values.** Bars: one value per contiguous run of x-columns, the
   height of its top above the baseline. Lines: the series' vertical position
   sampled across the plot width.

**What it deliberately refuses.** Pie charts, stacked bars, scatter plots,
multi-series charts, diagrams and photographs are not read — `ChartKind` comes
back `DIAGRAM`, `PHOTO` or `UNKNOWN` with a confidence below the threshold, and
the caller falls back to the caption. That refusal is the feature: a reader that
returns a confident answer for a chart type it cannot parse is worse than one
that returns nothing, because the wrong number is indistinguishable from the
right one downstream. `data/corpus/substation-note.pdf` and `field-survey.pdf`
exist to keep that path exercised.

**Units.** Tick labels are pixels, and this module does no OCR, so values come
back in **axis-relative units** (0.0 at the baseline, 1.0 at the top of the plot
area) unless the caller supplies the axis range. That is enough for every
question the system actually needs to answer from a chart — which is tallest,
which is smallest, what is the ordering, which direction does it move — and
claiming absolute units without reading the axis would be inventing them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from multirag.models import ChartKind, ChartSeries

# A pixel counts as background if all three channels are this bright.
WHITE = 236
# Chroma = max(rgb) - min(rgb). Black axes and grey gridlines have chroma near
# zero; a plotted series in any real chart palette does not.
MIN_CHROMA = 40
# A dark pixel that is not chromatic: axis spines, ticks and text.
MAX_DARK = 120


@dataclass(frozen=True)
class PlotArea:
    left: int
    right: int
    top: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


def load_pixels(path: str) -> np.ndarray:
    from PIL import Image  # noqa: PLC0415

    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.int16)


def find_plot_area(pixels: np.ndarray) -> PlotArea | None:
    """Locate the axes by their spines.

    A spine is a run of dark, non-chromatic pixels spanning most of a row or
    column. Looking for "most of" rather than "all of" survives the tick marks
    that interrupt it and the antialiasing that softens its ends.
    """
    height, width, _ = pixels.shape
    dark = (pixels.max(axis=2) < MAX_DARK) & (pixels.max(axis=2) - pixels.min(axis=2) < MIN_CHROMA)

    column_counts = dark.sum(axis=0)
    row_counts = dark.sum(axis=1)
    tall = np.flatnonzero(column_counts > height * 0.35)
    wide = np.flatnonzero(row_counts > width * 0.35)
    if tall.size == 0 or wide.size == 0:
        return None

    left = int(tall.min())
    bottom = int(wide.max())
    # The right and top edges are usually unspined (matplotlib hides them by
    # default and this corpus does too), so they come from the image bounds.
    right = int(tall.max()) if tall.max() > left + width * 0.5 else width - 1
    top = int(wide.min()) if wide.min() < bottom - height * 0.5 else 0
    area = PlotArea(left=left + 1, right=right, top=top, bottom=bottom)
    if area.width < 20 or area.height < 20:
        return None
    return area


def series_mask(pixels: np.ndarray, area: PlotArea) -> tuple[np.ndarray, tuple[int, int, int]] | None:
    """The plotted series: pixels close to the dominant chromatic colour."""
    window = pixels[area.top : area.bottom, area.left : area.right]
    if window.size == 0:
        return None
    chroma = window.max(axis=2) - window.min(axis=2)
    coloured = chroma >= MIN_CHROMA
    if coloured.sum() < 30:
        return None

    # Quantise to a 32-level cube and take the most common bucket: the series
    # colour. Averaging instead would land between two colours and match
    # neither on a chart drawn in more than one.
    values = window[coloured]
    buckets = (values // 32).astype(np.int32)
    keys = buckets[:, 0] * 64 + buckets[:, 1] * 8 + buckets[:, 2]
    dominant = np.bincount(keys).argmax()
    chosen = values[keys == dominant]
    colour = tuple(int(channel) for channel in chosen.mean(axis=0))

    distance = np.abs(window - np.array(colour, dtype=np.int16)).sum(axis=2)
    mask = (distance < 120) & coloured
    return mask, (colour[0], colour[1], colour[2])


def _runs(flags: np.ndarray, min_length: int = 3) -> list[tuple[int, int]]:
    """Contiguous True runs, as (start, end) exclusive."""
    out: list[tuple[int, int]] = []
    index = 0
    while index < flags.size:
        if not flags[index]:
            index += 1
            continue
        start = index
        while index < flags.size and flags[index]:
            index += 1
        if index - start >= min_length:
            out.append((start, index))
    return out


def _trend(values: list[float]) -> str:
    """Which way a series moves, from a least-squares slope.

    Compared against the series' own spread rather than against a fixed
    number, so a chart whose values barely move is reported as flat whatever
    its axis range happens to be.
    """
    if len(values) < 3:
        return ""
    xs = np.arange(len(values), dtype=float)
    ys = np.asarray(values, dtype=float)
    slope = float(np.polyfit(xs, ys, 1)[0])
    spread = float(ys.max() - ys.min())
    if spread < 1e-6 or abs(slope) * len(values) < spread * 0.25:
        return "flat"
    return "rising" if slope > 0 else "falling"


def read_chart(path: str, labels: tuple[str, ...] = (), axis: tuple[float, float] | None = None) -> ChartSeries:
    """Read a chart image. Returns an unreadable series rather than guessing."""
    try:
        pixels = load_pixels(path)
    except Exception:
        return ChartSeries(kind=ChartKind.UNKNOWN, confidence=0.0)

    area = find_plot_area(pixels)
    if area is None:
        # No axes at all: a photograph or a schematic, not a plot.
        return ChartSeries(kind=_non_chart_kind(pixels), confidence=0.0)

    found = series_mask(pixels, area)
    if found is None:
        return ChartSeries(kind=_non_chart_kind(pixels), confidence=0.0)
    mask, _ = found

    columns: np.ndarray = np.asarray(mask.any(axis=0), dtype=bool)
    if columns.sum() < 5:
        return ChartSeries(kind=_non_chart_kind(pixels), confidence=0.0)

    # Fill ratio: of the distance from each column's topmost series pixel down
    # to the baseline, how much is series? Bars ~1.0, plotted lines ~0.05.
    heights = np.zeros(mask.shape[1], dtype=float)
    fills = np.zeros(mask.shape[1], dtype=float)
    for x in np.flatnonzero(columns):
        ys = np.flatnonzero(mask[:, x])
        top = int(ys.min())
        heights[x] = mask.shape[0] - top
        fills[x] = ys.size / max(1.0, float(mask.shape[0] - top))

    fill = float(np.median(fills[columns]))
    if fill > 0.6:
        return _read_bars(mask, columns, heights, labels, axis)
    return _read_line(mask, columns, labels, axis)


def _non_chart_kind(pixels: np.ndarray) -> ChartKind:
    """Distinguish a schematic from a photograph, when it is neither a bar nor
    a line chart.

    A diagram is mostly flat colour with hard edges; a photograph has a wide,
    smooth distribution of values. Counting distinct quantised colours
    separates them well enough for the purpose, which is choosing an honest
    word for the fallback description — not classifying images.
    """
    sample = pixels[::2, ::2].reshape(-1, 3)
    blank = float((sample.min(axis=1) > 230).mean())
    # Blank space is the discriminator. A schematic is a few strokes on a white
    # page — typically 90% blank; a photograph fills its frame. Counting
    # distinct colours was tried first and put the corpus's photograph in the
    # diagram bucket, because a low-contrast photograph has fewer distinct
    # quantised colours than an antialiased line drawing.
    return ChartKind.DIAGRAM if blank > 0.5 else ChartKind.PHOTO


def _scale(fractions: list[float], axis: tuple[float, float] | None) -> tuple[list[float], str]:
    if axis is None:
        return [round(value, 4) for value in fractions], "axis-relative"
    low, high = axis
    return [round(low + value * (high - low), 4) for value in fractions], ""


def _read_bars(
    mask: np.ndarray,
    columns: np.ndarray,
    heights: np.ndarray,
    labels: tuple[str, ...],
    axis: tuple[float, float] | None,
) -> ChartSeries:
    bars = _runs(columns, min_length=4)
    if not bars:
        return ChartSeries(kind=ChartKind.UNKNOWN, confidence=0.0)
    plot_height = float(mask.shape[0])
    values = [float(np.median(heights[start:end])) / plot_height for start, end in bars]

    # Confidence from regularity: real bars in a bar chart have similar widths
    # and are evenly spaced. A mask that fragments into runs of wildly varying
    # width is not a bar chart, it is a filled area or a legend.
    widths = np.array([end - start for start, end in bars], dtype=float)
    regularity = float(widths.min() / widths.max()) if widths.max() else 0.0
    confidence = round(min(0.95, 0.45 + 0.5 * regularity), 3) if len(bars) >= 2 else 0.3

    scaled, units = _scale(values, axis)
    return ChartSeries(
        kind=ChartKind.BAR,
        labels=labels[: len(scaled)],
        values=tuple(scaled),
        units=units,
        axis_min=axis[0] if axis else None,
        axis_max=axis[1] if axis else None,
        trend=_trend(values),
        confidence=confidence,
    )


def _read_line(
    mask: np.ndarray,
    columns: np.ndarray,
    labels: tuple[str, ...],
    axis: tuple[float, float] | None,
    samples: int = 24,
) -> ChartSeries:
    xs = np.flatnonzero(columns)
    if xs.size < 8:
        return ChartSeries(kind=ChartKind.UNKNOWN, confidence=0.0)
    plot_height = float(mask.shape[0])
    positions = np.linspace(xs.min(), xs.max(), samples).astype(int)
    values: list[float] = []
    for x in positions:
        ys = np.flatnonzero(mask[:, x])
        if ys.size == 0:
            continue
        # The centre of the stroke, not its top: a thick line's top edge moves
        # with the stroke width and adds a bias that grows with line weight.
        values.append((plot_height - float(ys.mean())) / plot_height)
    if len(values) < 5:
        return ChartSeries(kind=ChartKind.UNKNOWN, confidence=0.0)

    # A line chart's series is a function of x: one stroke per column. Columns
    # holding two separate strokes mean two series, which this does not read.
    multi = 0
    for x in positions:
        ys = np.flatnonzero(mask[:, x])
        if ys.size and (np.diff(ys) > 3).sum() >= 1:
            multi += 1
    confidence = 0.9 if multi <= len(positions) * 0.15 else 0.3

    if confidence < 0.5:
        # Not a plotted line. Saying "line chart, low confidence" reads as a
        # chart the reader nearly managed; it is a photograph, and the
        # description should say so.
        return ChartSeries(kind=ChartKind.PHOTO, confidence=0.0)

    scaled, units = _scale(values, axis)
    return ChartSeries(
        kind=ChartKind.LINE,
        labels=labels[: len(scaled)],
        values=tuple(scaled),
        units=units,
        axis_min=axis[0] if axis else None,
        axis_max=axis[1] if axis else None,
        trend=_trend(values),
        confidence=round(confidence, 3),
    )
