"""Document loading for .txt, .md and .pdf."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ragplatform.logging_setup import get_logger

log = get_logger(__name__)

SUPPORTED = {".txt", ".md", ".markdown", ".pdf"}

_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SINGLE_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")
_MANY_BLANKS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class RawDocument:
    doc_id: str
    path: Path
    title: str
    text: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def _normalise_pdf(raw: str) -> str:
    """Undo hard line wrapping without destroying paragraph structure.

    PDF extraction is the most common silent quality loss in an enterprise
    corpus: contracts and policies are the documents most likely to be PDFs and
    the ones where a garbled clause matters most.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SINGLE_NEWLINE.sub(" ", text)
    return _MANY_BLANKS.sub("\n\n", text).strip()


def _title_of(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped[:200]
    return fallback


def load_file(path: Path, root: Path | None = None) -> RawDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type {suffix!r}; expected one of {sorted(SUPPORTED)}")

    if suffix == ".pdf":
        from pypdf import PdfReader  # noqa: PLC0415

        reader = PdfReader(str(path))
        pages = [_normalise_pdf(page.extract_text() or "") for page in reader.pages]
        if not any(p.strip() for p in pages):
            log.warning("pdf_no_extractable_text", path=str(path), pages=len(pages))
        text = "\n\n".join(pages).strip()
    else:
        text = _MANY_BLANKS.sub("\n\n", path.read_text(encoding="utf-8", errors="replace")).strip()

    root = root or path.parent
    try:
        doc_id = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        doc_id = path.name

    return RawDocument(doc_id=doc_id, path=path, title=_title_of(text, path.stem), text=text)


def load_directory(root: Path, skip_errors: bool = True) -> Iterator[RawDocument]:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        try:
            doc = load_file(path, root=root)
        except Exception as exc:
            log.error("document_load_failed", path=str(path), error=str(exc))
            if not skip_errors:
                raise
            continue
        if doc.text.strip():
            yield doc
