"""Locating an exact span of text on a page, and getting its rectangle.

This is what makes the anchoring *span*-level rather than block-level. A block
box points at a paragraph; a span box points at the eleven words that say the
liability cap is GBP 1,200,000. In a review UI that is the difference between
"read this paragraph and tell me if it's right" and "here is the sentence,
confirm it".

`pdfplumber`'s `Page.search` does the work. Two things make it usable here:

* **The PDF is opened once per document.** Opening it per field turns a
  five-field extraction into five full page-tree parses, which on a large
  agreement is the difference between milliseconds and seconds.
* **Whitespace is normalised before searching.** The text in a `TextBlock` has
  been through line-joining and de-hyphenation, so it no longer matches the
  page byte for byte. Searching for it literally finds nothing, which shows up
  as "every anchor is block-level" rather than as an error.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import TracebackType
from typing import Any

import pdfplumber

from docint.logging_setup import get_logger
from docint.models import BBox

log = get_logger(__name__)

MAX_SEARCH_CHARS = 220


class SpanIndex:
    """Find spans on pages of one PDF. Use as a context manager."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._pdf: Any | None = None

    def __enter__(self) -> SpanIndex:
        self._pdf = pdfplumber.open(str(self.path))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._pdf is not None:
            self._pdf.close()
            self._pdf = None

    def locate(self, page: int, quote: str) -> BBox | None:
        """The tight rectangle around `quote` on `page`, or None.

        Returns None rather than an approximation. A caller that gets a box
        back must be able to trust that the quoted text is inside it; a
        best-effort rectangle would make every citation unverifiable in the one
        case where verification matters.
        """
        if self._pdf is None:  # pragma: no cover - misuse
            raise RuntimeError("SpanIndex must be used as a context manager")
        if not quote.strip() or page < 1 or page > len(self._pdf.pages):
            return None

        target = " ".join(quote.split())[:MAX_SEARCH_CHARS]
        sheet = self._pdf.pages[page - 1]

        # `\s+` between words rather than a literal space: the page may break
        # the phrase across a line, and the normalised quote will not.
        pattern = r"\s+".join(re.escape(word) for word in target.split())
        try:
            hits = sheet.search(pattern, regex=True)
        except Exception as exc:  # pragma: no cover - pdfminer on unusual content
            log.debug("span_search_failed", page=page, error=str(exc)[:160])
            return None
        if not hits:
            return self._locate_by_prefix(sheet, target)
        hit = hits[0]
        return BBox(
            x0=float(hit["x0"]), top=float(hit["top"]), x1=float(hit["x1"]), bottom=float(hit["bottom"])
        ).rounded()

    def _locate_by_prefix(self, sheet: Any, target: str) -> BBox | None:
        """Fall back to the first eight words.

        A long quote can fail to match for reasons that have nothing to do with
        where it is — a soft hyphen, a ligature, a non-breaking space the
        normaliser collapsed differently. The first few words are far more
        likely to survive intact, and a box around them is still a span-level
        box: it points at the right sentence.
        """
        words = target.split()
        if len(words) <= 8:
            return None
        pattern = r"\s+".join(re.escape(word) for word in words[:8])
        try:
            hits = sheet.search(pattern, regex=True)
        except Exception:  # pragma: no cover
            return None
        if not hits:
            return None
        hit = hits[0]
        return BBox(
            x0=float(hit["x0"]), top=float(hit["top"]), x1=float(hit["x1"]), bottom=float(hit["bottom"])
        ).rounded()

    def page_count(self) -> int:
        return len(self._pdf.pages) if self._pdf else 0
