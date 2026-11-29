"""Reading documents off disk, with front-matter metadata."""

from __future__ import annotations

from pathlib import Path

from docrag.models import DocType, Document, DocumentMeta
from docrag.textutils import strip_frontmatter

SUFFIXES = {".md", ".markdown", ".txt"}


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    meta, body = strip_frontmatter(raw)
    tags = [t.strip() for t in meta.get("tags", "").strip("[]").split(",") if t.strip()]
    year = meta.get("year") or (meta.get("effective_date", "")[:4] if meta.get("effective_date") else "")
    try:
        doc_type = DocType(meta.get("doc_type", "other").lower())
    except ValueError:
        doc_type = DocType.OTHER
    return Document(
        doc_id=meta.get("doc_id") or path.stem,
        title=meta.get("title", path.stem),
        path=str(path),
        text=body.strip(),
        meta=DocumentMeta(
            doc_type=doc_type,
            department=meta.get("department", ""),
            author=meta.get("author", ""),
            counterparty=meta.get("counterparty", ""),
            effective_date=meta.get("effective_date", ""),
            year=int(year) if str(year).isdigit() else 0,
            tags=tags,
        ),
    )


def load_corpus(directory: Path) -> list[Document]:
    if not directory.exists():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())
    return [load_document(p) for p in paths]
