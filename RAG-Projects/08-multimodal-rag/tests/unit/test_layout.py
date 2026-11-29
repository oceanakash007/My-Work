"""Layout-aware parsing, measured against the failure it exists to prevent.

The central test is the comparison: the same page, parsed both ways, with an
assertion that the naive parser produces the interleaved sentence and the
layout-aware one does not. An argument for layout-aware parsing that cannot be
demonstrated is a claim.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from multirag.ingest.layout import (
    Word,
    assign_columns,
    associate_caption,
    baseline_crosses_gutter,
    caption_label,
    find_columns,
    group_blocks,
    group_lines,
    merge_hyphenation,
)
from multirag.ingest.pipeline import parse_layout, parse_linear
from multirag.models import BBox, BlockKind, Document
from multirag.settings import REPO_ROOT, Settings, build_settings

CORPUS = REPO_ROOT / "data" / "corpus"
# The exact damage naive extraction does to page 1 of the load report: a
# sentence from column 0 running straight into one from column 1.
INTERLEAVED = "single figure around Data quality"


@pytest.fixture(scope="module")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="module")
def two_column(settings: Settings) -> Document:
    return parse_layout(CORPUS / "annual-load-report.pdf", settings)


def word(text: str, x0: float, top: float, size: float = 9.5) -> Word:
    return Word(text=text, x0=x0, x1=x0 + len(text) * 4.5, top=top, bottom=top + 9.0, size=size, font="Helvetica")


# -- the comparison ------------------------------------------------------------ #


def test_naive_extraction_interleaves_the_columns(settings: Settings) -> None:
    """If this ever stops failing, the fixture stopped being two columns and
    every other test in this file is passing vacuously."""
    naive = parse_linear(CORPUS / "annual-load-report.pdf", settings)
    assert INTERLEAVED in naive.reading_order_text(1)


def test_layout_aware_extraction_does_not(two_column: Document) -> None:
    assert INTERLEAVED not in two_column.reading_order_text(1)


def test_both_columns_are_present_and_separate(two_column: Document) -> None:
    columns = {block.column for block in two_column.page_blocks(1) if block.kind is BlockKind.BODY}
    assert columns == {0, 1}
    text = two_column.reading_order_text(1)
    assert "Peak system demand is the single figure around which" in text
    assert "Data quality remains the principal caveat" in text


def test_naive_extraction_finds_no_figures_or_tables(settings: Settings) -> None:
    naive = parse_linear(CORPUS / "annual-load-report.pdf", settings)
    assert not naive.figures and not naive.tables


# -- column detection ------------------------------------------------------------ #


def test_a_gutter_is_found_between_two_blocks_of_words() -> None:
    words = [word("left", 50 + index % 3 * 10, 100 + index * 12) for index in range(20)]
    words += [word("right", 320 + index % 3 * 10, 100 + index * 12) for index in range(20)]
    columns = find_columns(words, 600.0, min_gap=18.0, max_columns=3)
    assert len(columns) == 2


def test_one_wide_line_does_not_close_the_gutter() -> None:
    """A caption, a heading or a full-width table row spans the gutter in one
    band. A one-dimensional coverage histogram treats that as "the gutter is
    covered" and merges the columns — which is exactly how lengthening one
    caption in the corpus silently re-broke this parser."""
    words = [word("left", 50, 100 + index * 12) for index in range(20)]
    words += [word("right", 320, 100 + index * 12) for index in range(20)]
    words += [word("a very long caption spanning the whole page", 50, 90)]
    columns = find_columns(words, 600.0, min_gap=18.0, max_columns=3)
    assert len(columns) == 2, "one wide line collapsed a two-column page"


def test_a_single_column_page_is_not_split() -> None:
    words = [word("body", 50, 100 + index * 12) for index in range(20)]
    assert len(find_columns(words, 600.0, min_gap=18.0, max_columns=3)) == 1


def test_headings_do_not_vote_on_the_gutter() -> None:
    words = [word("left", 50, 100 + index * 12) for index in range(20)]
    words += [word("right", 320, 100 + index * 12) for index in range(20)]
    words += [word("A heading across the page", 50, 80, size=18.0)]
    assert len(find_columns(words, 600.0, min_gap=18.0, max_columns=3)) == 2


def test_words_are_assigned_to_columns_before_lines_are_grouped() -> None:
    """Grouping lines first merges a line in column 0 with the line beside it
    in column 1 — they share a baseline."""
    columns = [(40.0, 200.0), (300.0, 500.0)]
    words = [word("left", 50, 100), word("right", 320, 100)]
    grouped = assign_columns(words, columns)
    assert len(grouped[0]) == 1 and len(grouped[1]) == 1
    assert len(group_lines(grouped[0])) == 1


# -- blocks --------------------------------------------------------------------- #


def test_a_paragraph_gap_starts_a_new_block() -> None:
    lines = group_lines([word("one", 50, 100), word("two", 50, 112), word("far", 50, 160)])
    assert len(group_blocks(lines, paragraph_gap=6.0)) == 2


def test_hyphenation_is_rejoined() -> None:
    assert merge_hyphenation("settle- ment period") == "settlement period"


# -- captions --------------------------------------------------------------------- #


def test_every_figure_in_the_corpus_has_its_own_caption(settings: Settings) -> None:
    for path in sorted(CORPUS.glob("*.pdf")):
        document = parse_layout(path, settings)
        for figure in document.figures:
            assert figure.caption, f"{path.name} {figure.label} lost its caption"
            assert figure.label in figure.caption


def test_a_caption_above_its_figure_is_still_associated(settings: Settings) -> None:
    """`field-survey.pdf` puts its caption above the image on purpose: a
    parser that only looks below gets it wrong and never says so."""
    document = parse_layout(CORPUS / "field-survey.pdf", settings)
    figure = document.figures[0]
    assert figure.bbox.top > 0
    assert "Class 3 pole condition" in figure.caption


def test_a_caption_in_the_other_column_is_not_associated() -> None:
    """Proximity alone is the classic figure-caption misassociation: on a
    two-column page the nearest text to a figure is often the wrong column."""
    figure = BBox(x0=50.0, top=100.0, x1=250.0, bottom=300.0)
    wrong_column = (BBox(x0=320.0, top=305.0, x1=520.0, bottom=315.0), "Figure 9: something else")
    assert associate_caption(figure, [wrong_column], max_gap=36.0, min_overlap=0.45) is None


def test_a_caption_below_is_preferred_over_one_above() -> None:
    figure = BBox(x0=50.0, top=100.0, x1=250.0, bottom=300.0)
    above = (BBox(x0=50.0, top=88.0, x1=250.0, bottom=98.0), "Figure 1: above")
    below = (BBox(x0=50.0, top=304.0, x1=250.0, bottom=314.0), "Figure 2: below")
    found = associate_caption(figure, [above, below], max_gap=36.0, min_overlap=0.45)
    assert found is not None and found[1] == "Figure 2"


def test_caption_labels_are_parsed() -> None:
    assert caption_label("Figure 3: outages by cause") == "Figure 3"
    assert caption_label("Table 2. regional demand") == "Table 2"
    assert caption_label("A paragraph that is not a caption") == ""


# -- reading order ------------------------------------------------------------------ #


def test_the_running_footer_comes_last(two_column: Document) -> None:
    blocks = two_column.page_blocks(1)
    footers = [index for index, block in enumerate(blocks) if block.kind is BlockKind.FOOTER]
    assert footers and footers[0] == len(blocks) - 1


def test_a_caption_is_not_also_emitted_as_a_paragraph(two_column: Document) -> None:
    """Emitted twice, it is chunked, embedded and retrieved as if a second
    source had said the same thing."""
    text = two_column.reading_order_text(1)
    assert text.count("System peak demand by year") == 1


def test_sections_follow_the_headings(two_column: Document) -> None:
    body = [block for block in two_column.page_blocks(2) if block.kind is BlockKind.BODY]
    assert any(block.section == "Regional demand" for block in body)


@pytest.mark.slow
def test_every_corpus_document_parses_with_figures_and_reading_order(settings: Settings) -> None:
    for path in sorted(CORPUS.glob("*.pdf")):
        document = parse_layout(path, settings)
        assert document.blocks, f"{path.name} produced no blocks"
        assert document.figures, f"{path.name} produced no figures"
        assert all(Path(figure.image_path).exists() for figure in document.figures)


# -- full-width lines in a columned page --------------------------------------------- #


def test_a_full_width_caption_is_not_split_across_the_columns(two_column: Document) -> None:
    """The caption of Figure 1 runs the width of the page, over the gutter.

    Bucketing it word by word sent its last word into column 1, where it
    surfaced later in the reading order as a paragraph reading "basis." --- a
    fragment with no meaning, indexed and retrievable as if it were a source.
    The caption must survive whole.
    """
    figure = next(fig for fig in two_column.figures if fig.label == "Figure 1")
    assert figure.caption.endswith("revised basis.")
    text = two_column.reading_order_text(1)
    assert "\nbasis." not in text
    assert text.count("revised basis.") == 1


def test_two_lines_beside_each_other_are_still_never_merged(two_column: Document) -> None:
    """The other half of the same decision, and the more dangerous one.

    A full-width line and two column lines sharing a baseline look identical
    until you measure the gap at the gutter. Keeping full-width lines whole
    must not reopen the interleaving bug: "...the single figure around" (column
    0) and "Data quality remains..." (column 1) share a baseline and must stay
    apart.
    """
    text = two_column.reading_order_text(1)
    assert "single figure around Data quality" not in text
    assert "around which the whole capital plan" in text


def test_the_gutter_gap_is_what_decides() -> None:
    """The rule itself, away from any PDF.

    Same baseline, same two columns; only the distance between the two runs of
    words differs. That distance is the entire signal, and a unit test is the
    only place it can be varied on its own.
    """
    columns = [(50.0, 280.0), (300.0, 540.0)]

    def word(x0: float, x1: float) -> Word:
        return Word(text="w", x0=x0, x1=x1, top=100.0, bottom=110.0, size=9.0, font="Helvetica")

    continuous = [word(50.0, 275.0), word(278.0, 400.0)]
    assert baseline_crosses_gutter(continuous, columns, min_gap=18.0)

    separated = [word(50.0, 275.0), word(300.0, 400.0)]
    assert not baseline_crosses_gutter(separated, columns, min_gap=18.0)

    # A word sitting in the gutter itself can only belong to a crossing line.
    straddling = [word(50.0, 275.0), word(285.0, 400.0)]
    assert baseline_crosses_gutter(straddling, columns, min_gap=18.0)
