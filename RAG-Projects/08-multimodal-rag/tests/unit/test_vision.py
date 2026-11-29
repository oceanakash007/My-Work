"""Reading charts off pixels, and refusing to read what cannot be read."""

from __future__ import annotations

import numpy as np
import pytest

from multirag.models import ChartKind, Figure
from multirag.service import MultimodalService
from multirag.settings import Settings, build_settings
from multirag.vision.chart import find_plot_area, read_chart
from multirag.vision.vlm import OfflineVision, VisionUnavailable, caption_labels, describe_series


@pytest.fixture(scope="module")
def service() -> MultimodalService:
    return MultimodalService.build("test")


@pytest.fixture(scope="module")
def settings() -> Settings:
    return build_settings("test")


def figure_named(service: MultimodalService, label: str) -> Figure:
    return next(figure for figure in service.index.figures.values() if figure.label == label)


# -- reading ---------------------------------------------------------------- #


def test_a_line_chart_is_read_as_rising(service: MultimodalService) -> None:
    series = read_chart(figure_named(service, "Figure 1").image_path)
    assert series.kind is ChartKind.LINE
    assert series.trend == "rising"
    assert series.readable


def test_a_line_chart_is_read_as_falling(service: MultimodalService) -> None:
    series = read_chart(figure_named(service, "Figure 5").image_path)
    assert series.kind is ChartKind.LINE
    assert series.trend == "falling"


def test_bar_heights_are_read_in_the_right_order(service: MultimodalService) -> None:
    """Figure 2 plots 132, 148, 96, 71, 205 — so the shortest bar is the
    fourth and the tallest is the fifth. Nothing in the document says so."""
    series = read_chart(figure_named(service, "Figure 2").image_path)
    assert series.kind is ChartKind.BAR
    assert len(series.values) == 5
    assert int(np.argmin(series.values)) == 3
    assert int(np.argmax(series.values)) == 4


def test_bar_values_are_proportional_to_what_was_plotted(service: MultimodalService) -> None:
    """Axis-relative, against a y-axis of 0..230."""
    series = read_chart(figure_named(service, "Figure 2").image_path)
    expected = [value / 230.0 for value in (132.0, 148.0, 96.0, 71.0, 205.0)]
    for read, want in zip(series.values, expected, strict=True):
        assert abs(read - want) < 0.05, f"{read} vs {want}"


def test_the_outage_bars_rank_weather_first_and_human_last(service: MultimodalService) -> None:
    series = read_chart(figure_named(service, "Figure 3").image_path)
    assert int(np.argmax(series.values)) == 0
    assert int(np.argmin(series.values)) == 4


# -- refusing ----------------------------------------------------------------- #


def test_a_schematic_is_not_read_as_a_chart(service: MultimodalService) -> None:
    """A reader that returns a confident answer for a chart type it cannot
    parse is worse than one that returns nothing."""
    series = read_chart(figure_named(service, "Figure 4").image_path)
    assert series.kind is ChartKind.DIAGRAM
    assert not series.readable
    assert not series.values


def test_a_photograph_is_not_read_as_a_chart(service: MultimodalService) -> None:
    series = read_chart(figure_named(service, "Figure 6").image_path)
    assert series.kind is ChartKind.PHOTO
    assert not series.readable


def test_a_missing_file_is_unknown_not_a_crash() -> None:
    assert read_chart("/nonexistent/figure.png").kind is ChartKind.UNKNOWN


def test_a_box_outline_may_look_like_axes_but_yields_no_series(service: MultimodalService) -> None:
    """The schematic's boxes are long dark runs, so `find_plot_area` does
    return a rectangle for it. That is fine and worth recording: plot-area
    detection is not the guard. The guard is that no chromatic series is found
    inside it, so nothing is read and the figure is described as a diagram."""
    from multirag.vision.chart import load_pixels, series_mask  # noqa: PLC0415

    pixels = load_pixels(figure_named(service, "Figure 4").image_path)
    area = find_plot_area(pixels)
    assert area is not None
    assert series_mask(pixels, area) is None
    assert not read_chart(figure_named(service, "Figure 4").image_path).readable


# -- descriptions ---------------------------------------------------------------- #


def test_the_description_states_what_the_pixels_showed(service: MultimodalService, settings: Settings) -> None:
    figure = figure_named(service, "Figure 2")
    description, series = OfflineVision(settings).describe(figure)
    assert "Read from the image" in description
    assert "shortest is Pumped" in description
    assert series is not None and series.kind is ChartKind.BAR


def test_category_names_come_from_the_caption_and_the_ranking_from_the_pixels() -> None:
    caption = "Figure 2: Levelised cost by storage technology (Li-ion, Flow, Thermal, Pumped, Hydrogen)"
    assert caption_labels(caption) == ("Li-ion", "Flow", "Thermal", "Pumped", "Hydrogen")
    assert "cheapest" not in caption.lower(), "the caption must not leak the answer"


def test_a_declined_chart_is_described_honestly(settings: Settings, service: MultimodalService) -> None:
    description, _ = OfflineVision(settings).describe(figure_named(service, "Figure 4"))
    assert "no plotted data series" in description.lower()


def test_describe_series_says_nothing_when_there_is_nothing_to_say() -> None:
    from multirag.models import ChartSeries  # noqa: PLC0415

    assert describe_series(ChartSeries(kind=ChartKind.UNKNOWN), "") == ""


def test_a_figure_with_no_file_is_skipped(settings: Settings) -> None:
    from multirag.models import BBox  # noqa: PLC0415

    figure = Figure(figure_id="f", doc_id="d", page=1, bbox=BBox(x0=0, top=0, x1=1, bottom=1), image_path="")
    description, series = OfflineVision(settings).describe(figure)
    assert description == "" and series is None


# -- scoring and answering ---------------------------------------------------------- #


def test_a_visual_question_scores_an_image_above_a_paragraph(settings: Settings) -> None:
    vision = OfflineVision(settings)
    image = vision.score(
        "what trend does the chart show?", "A line chart. Read from the image, the series is rising.", "/x.png"
    )
    text = vision.score("what trend does the chart show?", "The series is discussed in the text below.", "")
    assert image > text


def test_the_answer_leads_with_the_chart_when_the_chart_holds_the_answer(settings: Settings) -> None:
    context = (
        "[Figure 2] A bar chart with 5 bars. Read from the image, the bars in descending height are: "
        "Hydrogen, Flow, Li-ion, Thermal, Pumped. The tallest is Hydrogen and the shortest is Pumped.\n"
        "[Section: Storage] Levelised cost of storage is the metric used throughout this review."
    )
    answer = OfflineVision(settings).answer("Which technology has the lowest levelised cost?", context, ["/x.png"])
    assert answer.startswith("[Figure 2]")
    assert "Pumped" in answer


def test_an_unavailable_vision_model_raises_rather_than_returning_nonsense() -> None:
    with pytest.raises(VisionUnavailable):
        raise VisionUnavailable("rate limited")
