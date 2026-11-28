"""Parsing one PDF into a `Document`: blocks, clauses, tables, and a hash.

The hash is of the **file bytes**, not of the extracted text. Reproducibility
claims in this domain are claims about a specific artefact — "we extracted these
values from this document" — and two PDFs whose text is identical but whose
layout differs are different documents for citation purposes, because the
coordinates differ.

Scanned documents get an explicit, named failure rather than an empty result.
A PDF of page photographs yields no words, and a pipeline that returns an empty
`Document` for it reports "no clauses found", which reads like a parsing bug
rather than what it is: a document needing OCR. `docs/OPERATIONS.md` has the
procedure.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pdfplumber

from docint.logging_setup import get_logger
from docint.models import BBox, BlockKind, Document, TableBlock
from docint.parsing.clauses import find_clauses
from docint.parsing.layout import PARSER_VERSION, blocks_for_page
from docint.parsing.tables import extract_tables
from docint.settings import Settings
from docint.telemetry import BLOCKS, CLAUSES, PAGES, PARSE_SECONDS, TABLES

log = get_logger(__name__)


class ScannedDocumentError(RuntimeError):
    """The PDF has pages but no extractable text — it needs OCR.

    A distinct exception because the remedy is completely different from any
    other parse failure: this document is not broken, it is an image, and
    someone has to run OCR over it before this system can say anything about it.
    Returning an empty document instead would put a document with zero clauses
    into the store and let a structured query silently exclude it.
    """

    def __init__(self, path: Path, pages: int) -> None:
        super().__init__(
            f"{path.name} has {pages} page(s) and no extractable text: it is almost certainly a scan. "
            "Run OCR first (see docs/OPERATIONS.md, 'a document that fails parsing entirely'), or set "
            "DI_PARSING__ALLOW_EMPTY=true to ingest it as an image-only record."
        )
        self.path = path
        self.pages = pages


def document_hash(path: Path) -> str:
    """blake2b of the file bytes, in 1 MiB chunks."""
    digest = hashlib.blake2b(digest_size=16)
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_pdf(path: Path, settings: Settings) -> Document:
    import time  # noqa: PLC0415

    started = time.perf_counter()
    doc_id = path.stem
    notes: list[str] = []
    blocks = []
    tables: list[TableBlock] = []
    page_sizes: list[tuple[float, float]] = []
    title = ""

    with pdfplumber.open(str(path)) as pdf:
        title = str((pdf.metadata or {}).get("Title", "") or "")
        for number, page in enumerate(pdf.pages, start=1):
            page_sizes.append((float(page.width), float(page.height)))
            page_tables = extract_tables(doc_id, page, number, settings)
            tables.extend(page_tables)
            mask = [table.bbox for table in page_tables]
            page_blocks = blocks_for_page(doc_id, page, number, settings.parsing.paragraph_gap, mask)
            blocks.extend(page_blocks)
            for kind in {block.kind for block in page_blocks}:
                BLOCKS.labels(kind=kind.value).inc(sum(1 for block in page_blocks if block.kind is kind))

    PAGES.inc(len(page_sizes))
    TABLES.inc(len(tables))

    if not blocks and page_sizes and not settings.parsing.allow_empty:
        raise ScannedDocumentError(path, len(page_sizes))
    if not blocks:
        notes.append("no extractable text; ingested as an image-only record")

    clauses = find_clauses(doc_id, blocks)
    CLAUSES.inc(len(clauses))
    if not clauses and blocks:
        notes.append("no clauses detected; clause-level citation is unavailable for this document")

    document = Document(
        doc_id=doc_id,
        path=str(path),
        title=title or doc_id,
        pages=len(page_sizes),
        page_sizes=page_sizes,
        blocks=blocks,
        clauses=clauses,
        tables=tables,
        document_hash=document_hash(path),
        parser_version=PARSER_VERSION,
        notes=notes,
    )
    elapsed = time.perf_counter() - started
    PARSE_SECONDS.observe(elapsed)
    log.info(
        "parsed",
        doc_id=doc_id,
        pages=document.pages,
        blocks=len(blocks),
        clauses=len(clauses),
        tables=len(tables),
        seconds=round(elapsed, 3),
        notes=notes,
    )
    return document


def load_corpus(settings: Settings) -> list[Document]:
    directory = settings.resolved_path(settings.parsing.corpus_dir)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"corpus directory not found at {directory}. Set DI_PARSING__CORPUS_DIR, or DI_REPO_ROOT if you "
            "are running from an installed wheel."
        )
    paths = sorted(directory.glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"no PDFs found in {directory}")
    documents: list[Document] = []
    for path in paths:
        try:
            documents.append(parse_pdf(path, settings))
        except ScannedDocumentError as exc:
            # One unparseable document must not stop a batch. It is recorded and
            # skipped, and `di status` reports it -- silently dropping it is how
            # a compliance query comes to be missing a contract nobody noticed.
            log.warning("skipped_document", doc_id=path.stem, reason="needs OCR", error=str(exc)[:200])
    return documents


def page_text(document: Document, page: int) -> str:
    return "\n".join(block.text for block in document.page_blocks(page))


def reading_order(document: Document, page: int) -> list[str]:
    return [
        f"[{block.kind.value}] {block.text[:100]}"
        for block in document.page_blocks(page)
        if block.kind is not BlockKind.FOOTER
    ]


def find_quote(document: Document, quote: str) -> tuple[int, BBox] | None:
    """Locate a quoted span again, by text, and return where it is now.

    This is what makes an anchor survive a re-render. Coordinates are recorded
    at extraction time; if the document is later regenerated by a different
    producer the boxes move, and a citation that could only be checked by
    coordinates would silently point at the wrong paragraph. Re-finding by text
    detects and repairs that (`di verify`).
    """
    needle = " ".join(quote.split()).lower()
    if not needle:
        return None
    for block in document.blocks:
        haystack = " ".join(block.text.split()).lower()
        if needle in haystack:
            return block.page, block.bbox
    return None


def any_page(document: Document) -> Any:  # pragma: no cover - convenience for scripts
    with pdfplumber.open(document.path) as pdf:
        return pdf.pages[0]
