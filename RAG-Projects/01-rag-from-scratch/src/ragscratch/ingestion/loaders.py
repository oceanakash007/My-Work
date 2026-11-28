"""Document loaders for .txt, .md and .pdf.

Each loader returns a `SourceDocument` whose `page_offsets` let downstream
chunking map any character offset back to a page number. For text and markdown
there is one "page"; for PDFs there is one entry per extracted page.

PDF text extraction is the single most common source of silent quality loss in
a RAG system (see OPERATIONS.md, failure mode "PDF parsing garbles text"), so
this loader normalises the two failure modes that bite most often:

1. Hyphenated line breaks ("infor-\\nmation") are rejoined.
2. Single newlines inside a paragraph are converted to spaces while blank-line
   paragraph breaks are preserved, so sentence splitting downstream is not
   fooled by the PDF's hard-wrapped lines.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from ragscratch.logging_setup import get_logger
from ragscratch.models import SourceDocument, SourceKind

log = get_logger(__name__)

SUPPORTED_SUFFIXES: dict[str, SourceKind] = {
    ".txt": SourceKind.TXT,
    ".md": SourceKind.MARKDOWN,
    ".markdown": SourceKind.MARKDOWN,
    ".pdf": SourceKind.PDF,
}

_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SINGLE_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")
_MANY_BLANKS = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")


class UnsupportedFormatError(ValueError):
    pass


def normalise_pdf_text(raw: str) -> str:
    """Undo hard line wrapping without destroying paragraph structure."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SINGLE_NEWLINE.sub(" ", text)
    text = _MANY_BLANKS.sub("\n\n", text)
    text = _TRAILING_WS.sub("\n", text)
    return text.strip()


def normalise_plain_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _MANY_BLANKS.sub("\n\n", text)
    text = _TRAILING_WS.sub("\n", text)
    return text.strip()


def _load_text(path: Path, kind: SourceKind, root: Path) -> SourceDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return SourceDocument(
        doc_id=_doc_id(path, root),
        path=str(path),
        kind=kind,
        text=normalise_plain_text(raw),
        page_offsets=[0],
        metadata={"bytes": path.stat().st_size},
    )


def _load_pdf(path: Path, root: Path) -> SourceDocument:
    try:
        from pypdf import PdfReader  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise UnsupportedFormatError("pypdf is required to read PDF files") from exc

    reader = PdfReader(str(path))
    parts: list[str] = []
    offsets: list[int] = []
    cursor = 0
    empty_pages = 0

    for page in reader.pages:
        offsets.append(cursor)
        extracted = normalise_pdf_text(page.extract_text() or "")
        if not extracted.strip():
            empty_pages += 1
        block = extracted + "\n\n"
        parts.append(block)
        cursor += len(block)

    if empty_pages and empty_pages == len(reader.pages):
        # Every page came back empty: almost certainly a scanned/image-only PDF.
        log.warning("pdf_no_extractable_text", path=str(path), pages=len(reader.pages))

    return SourceDocument(
        doc_id=_doc_id(path, root),
        path=str(path),
        kind=SourceKind.PDF,
        text="".join(parts).strip(),
        page_offsets=offsets or [0],
        metadata={
            "pages": len(reader.pages),
            "empty_pages": empty_pages,
            "bytes": path.stat().st_size,
        },
    )


def _doc_id(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def load_document(path: Path, root: Path | None = None) -> SourceDocument:
    root = root or path.parent
    kind = SUPPORTED_SUFFIXES.get(path.suffix.lower())
    if kind is None:
        raise UnsupportedFormatError(
            f"{path.suffix!r} is not supported; expected one of {sorted(SUPPORTED_SUFFIXES)}"
        )
    if kind is SourceKind.PDF:
        return _load_pdf(path, root)
    return _load_text(path, kind, root)


def iter_source_paths(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def load_directory(root: Path, skip_errors: bool = True) -> Iterable[SourceDocument]:
    for path in iter_source_paths(root):
        try:
            doc = load_document(path, root=root)
        except Exception as exc:
            log.error("document_load_failed", path=str(path), error=str(exc))
            if not skip_errors:
                raise
            continue
        if not doc.text.strip():
            log.warning("document_empty_after_extraction", path=str(path))
            continue
        yield doc
