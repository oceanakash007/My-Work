"""Rendering a page with an anchor highlighted, for the review UI.

This is the payoff for keeping coordinates all the way through. A reviewer is
shown the page image with a box drawn around the exact sentence the value came
from, which turns "check this extraction" from a reading task into a glance.

The coordinate flip happens here and nowhere else. `BBox` is documented as
top-left origin throughout (pdfplumber's convention) and PIL's image space is
also top-left, so rendering needs only a scale — while PDF's own space grows
upwards, which is why `BBox.to_pdf_space` exists and why it is used only by code
that draws *into* a PDF. Every misplaced-highlight bug in a system like this
comes from doing that conversion twice, or in two places with different page
heights.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pdfplumber
from PIL import Image, ImageDraw

from docint.logging_setup import get_logger
from docint.models import Anchor, BBox
from docint.parsing.layout import body_size, drop_decorative, read_words
from docint.settings import Settings

log = get_logger(__name__)

HIGHLIGHT = (220, 38, 38)
HIGHLIGHT_FILL = (254, 240, 138, 110)
PADDING = 2.0


def render_anchor(anchor: Anchor, pdf_path: str | Path, settings: Settings) -> Path:
    """Render the anchor's page with its rectangle highlighted. Returns the PNG path.

    Cached by (document, page, box, dpi): a reviewer working through a queue
    revisits the same page repeatedly, and re-rasterising a page per request is
    the slowest thing this service does.
    """
    directory = settings.resolved_path(settings.parsing.render_dir)
    directory.mkdir(parents=True, exist_ok=True)
    dpi = settings.parsing.render_dpi
    key = f"{anchor.doc_id}|{anchor.page}|{anchor.bbox.rounded().model_dump()}|{dpi}"
    name = f"{anchor.doc_id}-p{anchor.page}-{hashlib.blake2b(key.encode('utf-8'), digest_size=6).hexdigest()}.png"
    target = directory / name
    if target.is_file():
        return target

    scale = dpi / 72.0
    with pdfplumber.open(str(pdf_path)) as pdf:
        if anchor.page < 1 or anchor.page > len(pdf.pages):
            raise ValueError(f"page {anchor.page} is outside {Path(pdf_path).name} (1-{len(pdf.pages)})")
        page = pdf.pages[anchor.page - 1]
        image = page.to_image(resolution=dpi).original.convert("RGB")

    box = anchor.bbox.scaled(scale)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(overlay)
    rectangle = (
        max(0.0, box.x0 - PADDING * scale),
        max(0.0, box.top - PADDING * scale),
        min(float(image.width), box.x1 + PADDING * scale),
        min(float(image.height), box.bottom + PADDING * scale),
    )
    pen.rectangle(rectangle, fill=HIGHLIGHT_FILL, outline=HIGHLIGHT, width=max(2, int(scale)))
    composed = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    composed.save(target, format="PNG", optimize=True)
    log.debug("rendered_anchor", doc_id=anchor.doc_id, page=anchor.page, path=str(target))
    return target


def render_page(doc_id: str, page: int, pdf_path: str | Path, settings: Settings) -> Path:
    """A page with no highlight, for context."""
    return render_anchor(
        Anchor(doc_id=doc_id, page=page, bbox=BBox(x0=0, top=0, x1=0, bottom=0), quote=""),
        pdf_path,
        settings,
    )


def verify_anchor(anchor: Anchor, pdf_path: str | Path) -> tuple[bool, str]:
    """Is the anchor's quote still where the anchor says it is?

    The check that makes a stored citation trustworthy over time. Coordinates
    are recorded once; if the document is later re-rendered by a different
    producer the boxes move, and a citation verifiable only by coordinates would
    then point silently at the wrong paragraph. Comparing the text inside the box
    against the recorded quote detects that, and `di verify` reports it.
    """
    if not anchor.quote.strip():
        return True, "no quote recorded to check"
    with pdfplumber.open(str(pdf_path)) as pdf:
        if anchor.page < 1 or anchor.page > len(pdf.pages):
            return False, f"page {anchor.page} no longer exists in the document"
        page = pdf.pages[anchor.page - 1]
        crop = page.crop(
            (
                max(0.0, anchor.bbox.x0 - 2),
                max(0.0, anchor.bbox.top - 2),
                min(float(page.width), anchor.bbox.x1 + 2),
                min(float(page.height), anchor.bbox.bottom + 2),
            )
        )
        # Read the crop the same way the parser read the page: words, with
        # decorative glyphs dropped. `crop.extract_text()` returns the raw
        # character stream, so a watermark letter sitting over the clause comes
        # back inside the sentence -- "the supplier shall provide the services
        # witch reas onsable askill" -- and the verification fails on text the
        # extractor never saw. Verifying against a different reading of the page
        # than the one that produced the anchor is not a verification.
        words = read_words(crop)
        modal = body_size(words)
        kept, _ = drop_decorative(words, modal)
        inside = " ".join(word.text for word in kept).lower()
    needle = " ".join(anchor.quote.split()).lower()
    # A prefix rather than the whole quote: the recorded quote is a sentence and
    # the box may be tight around the clause that matters within it.
    probe = needle[:60]
    if probe and probe in inside:
        return True, "the quoted text is inside the recorded rectangle"
    if needle[:24] and needle[:24] in inside:
        return True, "the start of the quoted text is inside the recorded rectangle"
    return False, (f"the recorded rectangle no longer contains the quoted text. Inside it now: {inside[:120]!r}")
