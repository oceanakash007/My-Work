"""Anchoring: the claim this whole system rests on.

If an anchor is wrong, everything downstream is confidently wrong — the review
UI highlights the wrong paragraph, the citation sends an auditor to the wrong
clause, and the reviewer who checks it approves a value they never actually saw
the source of. So these tests are about the *geometry* and the *round trip*, not
about whether the numbers were read correctly.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from docint.extract.engine import _quote_for
from docint.models import Anchor, BBox, Document
from docint.parsing.clauses import clause_containing, match_clause, normalise_label
from docint.parsing.layout import Word, drop_decorative
from docint.parsing.pipeline import parse_pdf
from docint.parsing.render import render_anchor, verify_anchor
from docint.parsing.spans import SpanIndex
from docint.service import DocumentService, schema_for
from docint.settings import REPO_ROOT, Settings, build_settings

CORPUS = REPO_ROOT / "data" / "corpus"


@pytest.fixture(scope="module")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="module")
def northwind(settings: Settings) -> Document:
    return parse_pdf(CORPUS / "msa-northwind.pdf", settings)


# -- coordinates ------------------------------------------------------------------ #


def test_the_coordinate_flip_happens_once() -> None:
    """`BBox` is top-left throughout; `to_pdf_space` is the only conversion.

    Every misplaced-highlight bug in a system like this comes from doing that
    conversion twice, or in two places with different page heights. Pinning it
    here means a second conversion shows up as a failing test rather than as a
    box one paragraph too low.
    """
    box = BBox(x0=10, top=100, x1=200, bottom=120)
    x0, y0, x1, y1 = box.to_pdf_space(page_height=800)
    assert (x0, x1) == (10, 200)
    assert (y0, y1) == (680, 700)
    assert y1 - y0 == box.height


def test_scaling_preserves_shape() -> None:
    box = BBox(x0=10, top=20, x1=110, bottom=40).scaled(150 / 72)
    assert box.width == pytest.approx(100 * 150 / 72)
    assert box.height == pytest.approx(20 * 150 / 72)


def test_a_fingerprint_is_stable_and_location_sensitive() -> None:
    """Two identical sentences in different places are different anchors.

    A citation that resolved to "one of these two" would be no citation at all.
    """
    one = Anchor(doc_id="d", page=1, bbox=BBox(x0=1, top=2, x1=3, bottom=4), quote="the same words")
    same = Anchor(doc_id="d", page=1, bbox=BBox(x0=1.001, top=2.001, x1=3, bottom=4), quote="the same words")
    elsewhere = Anchor(doc_id="d", page=2, bbox=BBox(x0=1, top=2, x1=3, bottom=4), quote="the same words")
    assert one.fingerprint() == same.fingerprint(), "sub-point noise must not change identity"
    assert one.fingerprint() != elsewhere.fingerprint()


# -- span location -------------------------------------------------------------------- #


def test_a_span_is_located_tightly(settings: Settings) -> None:
    """The box is around the sentence, not around the page."""
    with SpanIndex(CORPUS / "msa-northwind.pdf") as spans:
        box = spans.locate(2, "shall not exceed GBP 1,200,000")
    assert box is not None
    assert box.width < 200, "the span box is as wide as a phrase, not a page"
    assert box.height < 20, "the span box is one line tall"


def test_a_missing_span_returns_nothing_rather_than_a_guess(settings: Settings) -> None:
    """A best-effort rectangle would make every citation unverifiable."""
    with SpanIndex(CORPUS / "msa-northwind.pdf") as spans:
        assert spans.locate(1, "a sentence that is not in this document at all") is None
        assert spans.locate(99, "shall not exceed") is None


def test_a_span_broken_across_lines_is_still_found(settings: Settings) -> None:
    """Quotes are normalised; the page is not. Searching literally finds nothing."""
    with SpanIndex(CORPUS / "msa-northwind.pdf") as spans:
        box = spans.locate(
            1,
            "Either party may terminate this Agreement for convenience by giving the other party not less than",
        )
    assert box is not None


# -- clause addressing ------------------------------------------------------------------ #


@pytest.mark.parametrize(
    ("text", "label", "normalised"),
    [
        ("Section 5. Limitation of Liability", "Section 5", "5"),
        ("5.1 Subject to Section 5.3, the total aggregate liability", "5.1", "5.1"),
        ("ARTICLE IV — ENDING THIS AGREEMENT", "ARTICLE IV", "4"),
        ("Schedule 1", "Schedule 1", "1"),
        ("§ 7.2 Notices", "§ 7.2", "7.2"),
        ("(a) the first of these", "(a)", "a"),
    ],
)
def test_numbering_schemes(text: str, label: str, normalised: str) -> None:
    """Three numbering conventions appear in this corpus alone.

    A parser tuned to one of them silently produces no clause labels for the
    others, and clause-level citation quietly degrades to page-level without
    anything reporting it.
    """
    found = match_clause(text)
    assert found is not None, f"{text!r} was not recognised as a clause"
    assert found[1] == label
    assert found[2] == normalised


def test_roman_and_arabic_normalise_together() -> None:
    """ "ARTICLE IV" and "Section 4" are one address written two ways."""
    assert normalise_label("ARTICLE IV") == normalise_label("Section 4") == "4"


def test_prose_is_not_a_clause() -> None:
    assert match_clause("This Agreement is entered into as of 14 March 2025") is None


def test_the_deepest_clause_wins(northwind: Document) -> None:
    """A block inside 5.1 is inside Section 5 too; the useful citation is 5.1.

    Returning the parent sends a reviewer to the right page and the wrong
    sentence, which is most of the work they were trying to avoid.
    """
    liability = next(block for block in northwind.blocks if "1,200,000" in block.text)
    clause = clause_containing(northwind.clauses, liability.page, liability.bbox)
    assert clause is not None
    assert clause.normalised == "5.1"


def test_defined_terms_are_captured(northwind: Document) -> None:
    terms = {term for clause in northwind.clauses for term in clause.defined_terms}
    assert "Confidential Information" in terms
    assert "Services" in terms


def test_a_term_defined_in_the_recital_belongs_to_no_clause(northwind: Document) -> None:
    """A real limit of clause-scoped defined terms, asserted rather than hidden.

    "Effective Date" is defined in the recital — the paragraph before Section 1
    — which by construction sits inside no numbered clause. So it appears in the
    document's text and in no clause's `defined_terms`.

    That is the correct behaviour for a clause index and the wrong answer to
    "where is Effective Date defined?". The honest fix is a document-level term
    index that also covers recitals and schedules; until then this test exists
    so the gap is a documented fact rather than a surprise, and
    `docs/OPERATIONS.md` lists it.
    """
    terms = {term for clause in northwind.clauses for term in clause.defined_terms}
    assert "Effective Date" not in terms
    assert "Effective Date" in northwind.text()


# -- watermarks ------------------------------------------------------------------------- #


def test_watermark_glyphs_are_dropped() -> None:
    """A rotated overlay is rasterised glyph by glyph, at a huge point size.

    Left in, its letters interleave into the body: "Section 3. Termination L",
    "by giving P the other party". A liability clause reading "giving P the other
    party" is one no reviewer will trust and no pattern will match.
    """
    body = [Word(text="party", x0=0, top=0, x1=20, bottom=10, size=9.5, font="Helvetica")]
    watermark = [Word(text="S", x0=100, top=300, x1=150, bottom=350, size=52.0, font="Helvetica-Bold")]
    kept, dropped = drop_decorative([*body, *watermark], modal=9.5)
    assert dropped == 1
    assert [word.text for word in kept] == ["party"]


def test_a_real_title_is_not_dropped() -> None:
    """Large AND short is decoration; large and wordy is a title."""
    title = [
        Word(text="MASTER", x0=0, top=0, x1=80, bottom=20, size=14.0, font="Helvetica-Bold"),
        Word(text="SERVICES", x0=85, top=0, x1=170, bottom=20, size=14.0, font="Helvetica-Bold"),
    ]
    kept, dropped = drop_decorative(title, modal=9.5)
    assert dropped == 0
    assert len(kept) == 2


def test_the_parsed_text_is_clean(northwind: Document) -> None:
    text = northwind.text()
    assert "SYNTHETIC" not in text.replace("SYNTHETIC SAMPLE", ""), "watermark glyphs leaked into the body"
    assert "Termination" in text
    assert "giving the other party not less than sixty (60) days" in text


# -- the quoted sentence ----------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "needle", "expected"),
    [
        # The match is in the first sentence of the block: there is no preceding
        # ". ", and `rfind` returns -1. Adding 2 to that starts the quote at
        # character 1 and eats the first letter.
        ("This Statement of Work expires on 12 January 2026 unless extended.", "2026", "This Statement"),
        ("4.1 Either party may bring this Agreement to an end on 60 days notice.", "60", "4.1 Either"),
        # A preceding sentence: the quote starts after it, not at the block start.
        ("Section 5. Liability. The cap is GBP 60 for the term.", "60", "The cap"),
    ],
)
def test_a_quote_starts_where_its_sentence_starts(text: str, needle: str, expected: str) -> None:
    """A quote missing its first character is still a substring of the page.

    Which is why verification could not see this: `verify_anchor` searches for
    the quote inside the box, and "his Statement of Work expires on…" is found
    happily inside "This Statement of Work expires on…". Every anchor whose value
    sat in the first sentence of a block silently misquoted the document.
    """
    match = re.search(re.escape(needle), text)
    assert match is not None
    quote = _quote_for(text, match)
    assert quote.startswith(expected), quote


def test_no_quote_in_the_corpus_starts_mid_word(tmp_path: Path) -> None:
    """The same check over every field of every sample document.

    A unit test on `_quote_for` proves the function. This proves the corpus, and
    it is the one that would have failed on the real bug — the quote is compared
    against the page text it was read from, where a truncated quote begins
    immediately after a letter.
    """
    own = build_settings("test")
    own.store.sqlite_path = str(tmp_path / "docint.sqlite")
    own.store.audit_path = str(tmp_path / "audit.jsonl")
    service = DocumentService(own)
    service.ingest()
    checked = 0
    for doc_id, document in service.documents.items():
        page_text = {
            page: " ".join(" ".join(block.text.split()) for block in document.blocks if block.page == page)
            for page in {block.page for block in document.blocks}
        }
        extraction_id = service.store.latest_extraction_id(doc_id, schema_for(doc_id))
        for row in service.store.fields(extraction_id or ""):
            quote = str(row.get("quote") or "")
            if not quote or row.get("page") is None:
                continue
            haystack = page_text.get(int(row["page"]), "")
            at = haystack.find(quote[:60])
            if at <= 0:
                continue  # not found as written (a table cell), or at the very start
            assert not haystack[at - 1].isalnum(), (
                f"{doc_id}.{row['name']} quotes from mid-word: …{haystack[at - 1]}|{quote[:40]}…"
            )
            checked += 1
    assert checked > 30, f"only {checked} quotes were checkable; the assertion is not doing any work"


# -- the round trip ---------------------------------------------------------------------- #


def test_an_anchor_verifies_against_its_document(northwind: Document, settings: Settings) -> None:
    """The stored rectangle still contains the stored quote."""
    liability = next(block for block in northwind.blocks if "1,200,000" in block.text)
    anchor = Anchor(
        doc_id=northwind.doc_id,
        page=liability.page,
        bbox=liability.bbox,
        quote=" ".join(liability.text.split())[:120],
    )
    ok, detail = verify_anchor(anchor, northwind.path)
    assert ok, detail


def test_a_drifted_anchor_is_detected(northwind: Document, settings: Settings) -> None:
    """The check that makes a stored citation trustworthy over time.

    Coordinates are recorded once. If the document is re-rendered by a different
    producer the boxes move, and a citation checkable only by coordinates then
    points silently at the wrong paragraph.
    """
    anchor = Anchor(
        doc_id=northwind.doc_id,
        page=1,
        bbox=BBox(x0=60, top=60, x1=500, bottom=80),
        quote="the total aggregate liability of each party shall not exceed GBP 1,200,000",
    )
    ok, detail = verify_anchor(anchor, northwind.path)
    assert not ok
    assert "no longer contains" in detail


def test_rendering_highlights_the_page(northwind: Document, settings: Settings, tmp_path: Path) -> None:
    liability = next(block for block in northwind.blocks if "1,200,000" in block.text)
    anchor = Anchor(doc_id=northwind.doc_id, page=liability.page, bbox=liability.bbox, quote=liability.text[:100])
    image = render_anchor(anchor, northwind.path, settings)
    assert image.is_file()
    assert image.stat().st_size > 5_000, "the rendered page is suspiciously small"
    # Cached: a reviewer working a queue revisits the same page repeatedly.
    again = render_anchor(anchor, northwind.path, settings)
    assert again == image
