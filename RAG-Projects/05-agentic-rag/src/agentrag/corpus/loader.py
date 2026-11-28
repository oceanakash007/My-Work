"""Loading the internal corpus into chunks.

Sections are the chunk unit. A section of a policy or a contract is the unit a
person cites and the unit whose heading says what it is about, and both matter
here more than usual: the heading is what ISREL grades against when the body is
generic, and the locator is what every claim carries.
"""

from __future__ import annotations

import re
from pathlib import Path

from agentrag.models import Chunk
from agentrag.textutils import strip_frontmatter

SUFFIXES = {".md", ".markdown", ".txt"}
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
MAX_CHUNK_CHARS = 2400


def chunk_document(doc_id: str, title: str, body: str) -> list[Chunk]:
    matches = list(_HEADING.finditer(body))
    sections: list[tuple[str, str]] = []
    if not matches:
        sections = [("", body.strip())]
    else:
        if matches[0].start() > 0:
            preamble = body[: matches[0].start()].strip()
            if preamble:
                sections.append(("", preamble))
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            heading = match.group(2).strip()
            text = body[match.end() : end].strip()
            if text:
                sections.append((heading, text))

    chunks: list[Chunk] = []
    for heading, text in sections:
        # A section longer than the cap is split at paragraph boundaries. Legal
        # and policy prose occasionally runs long, and a 6,000-character chunk
        # embeds as a blur and fills the context on its own.
        parts = [text] if len(text) <= MAX_CHUNK_CHARS else _split(text, MAX_CHUNK_CHARS)
        for i, part in enumerate(parts):
            label = heading if len(parts) == 1 else f"{heading} (part {i + 1})"
            chunks.append(Chunk.make(doc_id, title, label, part, len(chunks)))
    return chunks


def _split(text: str, limit: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        if current and size + len(paragraph) > limit:
            out.append("\n\n".join(current))
            current, size = [], 0
        current.append(paragraph)
        size += len(paragraph)
    if current:
        out.append("\n\n".join(current))
    return out


def load_corpus(directory: Path) -> list[Chunk]:
    if not directory.exists():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    chunks: list[Chunk] = []
    for path in sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file()):
        meta, body = strip_frontmatter(path.read_text(encoding="utf-8"))
        doc_id = meta.get("doc_id") or path.stem
        title = meta.get("title", path.stem)
        chunks.extend(chunk_document(doc_id, title, body))
    return chunks
