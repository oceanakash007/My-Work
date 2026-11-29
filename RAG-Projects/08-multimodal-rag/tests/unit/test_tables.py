"""Tables as data, and the guard that stops prose being mistaken for one."""

from __future__ import annotations

import pytest

from multirag.ingest.pipeline import parse_layout
from multirag.ingest.tables import detect_merged, from_extraction, normalise
from multirag.models import BBox, Document
from multirag.settings import REPO_ROOT, Settings, build_settings

CORPUS = REPO_ROOT / "data" / "corpus"
BOX = BBox(x0=0.0, top=0.0, x1=100.0, bottom=100.0)


@pytest.fixture(scope="module")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="module")
def load_report(settings: Settings) -> Document:
    return parse_layout(CORPUS / "annual-load-report.pdf", settings)


@pytest.fixture(scope="module")
def outages(settings: Settings) -> Document:
    return parse_layout(CORPUS / "outage-review.pdf", settings)


def test_a_ruled_table_is_extracted_as_rows_and_columns(load_report: Document) -> None:
    table = load_report.tables[0]
    assert table.extraction == "ruled"
    assert table.header[0] == "Region"
    assert table.shape == (5, 5)
    assert ("Eastern", "12,880", "13,400", "96%", "metered") in table.rows


def test_an_unruled_table_is_extracted_by_column_alignment(outages: Document) -> None:
    """`outage-review.pdf` lays its table out with whitespace alone."""
    assert outages.tables, "the whitespace-aligned table was not found at all"
    table = outages.tables[0]
    assert table.extraction == "unruled"
    assert table.header[0] == "District"
    assert any(row[0] == "Northern" and row[1] == "142" for row in table.rows)


def test_a_table_is_data_not_flattened_text(load_report: Document) -> None:
    """The Definition of Done: parsed rows and columns, addressable by index."""
    table = load_report.tables[0]
    eastern = next(row for row in table.rows if row[0] == "Eastern")
    utilisation = table.header.index("Utilisation")
    assert eastern[utilisation] == "96%"


def test_the_linearisation_names_the_column_beside_every_value(load_report: Document) -> None:
    """A tab-separated dump puts the header thirty tokens from the number and
    the embedder never connects them."""
    text = load_report.tables[0].linearise()
    assert "For Region Eastern, Peak (MW) is 12,880" in text
    assert "Utilisation is 96%" in text


def test_prose_is_not_mistaken_for_a_table() -> None:
    prose = [
        ["Peak system demand is the single figure around which the whole capital plan is built."],
        ["It is measured at the transmission interface in half-hour settlement periods."],
        ["Reporting it as a single number hides more than it reveals."],
    ]
    assert from_extraction("d", 1, BOX, prose, strategy="unruled") is None


def test_an_unruled_candidate_with_no_numbers_is_rejected() -> None:
    """Ruling lines are the author saying "this is a table"; alignment is a
    guess, and a guess about prose should lose."""
    words = [["alpha", "beta", "gamma"], ["delta", "epsilon", "zeta"], ["eta", "theta", "iota"]]
    assert from_extraction("d", 1, BOX, words, strategy="unruled") is None
    assert from_extraction("d", 1, BOX, words, strategy="ruled") is not None


def test_ragged_rows_are_padded() -> None:
    assert normalise([["a", "b", "c"], ["d"]]) == [["a", "b", "c"], ["d", "", ""]]


def test_merged_cells_are_recorded_not_dropped() -> None:
    """Dropping the blanks shifts every subsequent column left, and the table
    then looks well formed while being wrong in every row."""
    merged = detect_merged([["Demand", "", "", "Capacity"], ["2024", "2025", "2026", "77.1"]])
    assert any(cell.text == "Demand" and cell.column_span == 3 for cell in merged)


def test_a_numeric_first_row_is_not_treated_as_a_header() -> None:
    rows = [["2024", "77.1", "64.5"], ["2026", "76.0", "65.6"], ["2028", "74.2", "66.4"]]
    table = from_extraction("d", 1, BOX, rows, strategy="ruled")
    assert table is not None
    assert table.header == ()
    assert len(table.rows) == 3


def test_every_corpus_table_has_real_structure(settings: Settings) -> None:
    for path in sorted(CORPUS.glob("*.pdf")):
        for table in parse_layout(path, settings).tables:
            assert table.shape[0] >= 2 and table.shape[1] >= 2, f"{path.name}: {table.shape}"
            assert all(any(cell for cell in row) for row in table.rows)
