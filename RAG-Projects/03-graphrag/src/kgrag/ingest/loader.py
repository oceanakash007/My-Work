"""Reading the corpus off disk."""

from __future__ import annotations

from pathlib import Path

from kgrag.models import Document
from kgrag.textutils import strip_frontmatter

SUFFIXES = {".md", ".markdown", ".txt"}


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    meta, body = strip_frontmatter(raw)
    return Document(
        doc_id=meta.get("doc_id") or path.stem,
        title=meta.get("title", ""),
        source=meta.get("source", ""),
        published=meta.get("published", ""),
        path=str(path),
        text=body.strip(),
    )


def load_corpus(directory: Path) -> list[Document]:
    """Load every supported file under ``directory``.

    Sorted by path so a build is reproducible: chunk ordinals, and therefore
    chunk ids, depend on document order, and an unsorted ``glob`` makes two
    builds of the same corpus produce different ids on different filesystems.
    """
    if not directory.exists():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())
    return [load_document(p) for p in paths]
