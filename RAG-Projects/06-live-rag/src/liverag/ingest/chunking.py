"""Chunking, with one constraint a static pipeline does not have.

**Chunk ids must be stable across re-ingestion of an unchanged prefix.** A wiki
page that gains a paragraph at the end should upsert one new chunk, not replace
all nine — otherwise every minor edit re-embeds the whole document, the
ingestion lag for a one-word change is the same as for a new document, and
every chunk's `ingested_at` resets so the freshness dashboard shows a document
that is constantly "new".

That is why ids are `(doc_id, ordinal)` and why splitting is deterministic on
the text: an unchanged prefix produces identical chunks at identical ordinals,
and the upsert is a no-op the caller can detect and skip.
"""

from __future__ import annotations

import re

from liverag.models import Chunk, Document, content_hash

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
_PARAGRAPH = re.compile(r"\n\s*\n")


def split(text: str, max_chars: int, overlap: int) -> list[str]:
    """Paragraph-aware split with a character overlap.

    The overlap exists because a fact frequently straddles a boundary ("The
    rollout was paused.\\n\\nIt resumed at 14:00.") and a query about the
    resumption retrieves a chunk that does not say what resumed.
    """
    paragraphs = [p.strip() for p in _PARAGRAPH.split(text) if p.strip()]
    if not paragraphs:
        return []
    out: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        # A single paragraph over the limit is split on sentences rather than
        # emitted oversized: an oversized chunk embeds as a blur and fills the
        # context on its own.
        pieces = [paragraph] if len(paragraph) <= max_chars else _split_sentences(paragraph, max_chars)
        for piece in pieces:
            if current and size + len(piece) > max_chars:
                out.append("\n\n".join(current))
                tail = out[-1][-overlap:] if overlap else ""
                current = [tail] if tail else []
                size = len(tail)
            current.append(piece)
            size += len(piece)
    if current:
        out.append("\n\n".join(current))
    return [c.strip() for c in out if c.strip()]


def _split_sentences(text: str, max_chars: int) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    current = ""
    for part in parts:
        if current and len(current) + len(part) + 1 > max_chars:
            out.append(current)
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        out.append(current)
    # A single sentence longer than the limit still has to go somewhere; hard
    # slicing is ugly and is better than dropping the content silently.
    final: list[str] = []
    for piece in out:
        remainder = piece
        while len(remainder) > max_chars:
            final.append(remainder[:max_chars])
            remainder = remainder[max_chars:]
        if remainder:
            final.append(remainder)
    return final


def chunk_document(document: Document, max_chars: int = 1200, overlap: int = 120) -> list[Chunk]:
    """Split into section-aware chunks with stable ids."""
    body = document.text
    matches = list(_HEADING.finditer(body))
    sections: list[tuple[str, str]] = []
    if not matches:
        sections = [("", body.strip())]
    else:
        if matches[0].start() > 0 and body[: matches[0].start()].strip():
            sections.append(("", body[: matches[0].start()].strip()))
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            text = body[match.end() : end].strip()
            if text:
                sections.append((match.group(2).strip(), text))

    chunks: list[Chunk] = []
    for heading, text in sections:
        parts = split(text, max_chars, overlap)
        for i, part in enumerate(parts):
            label = heading if len(parts) == 1 else f"{heading} (part {i + 1})"
            chunks.append(Chunk.make(document, label, part, len(chunks), document.observed_at))
    return chunks


def changed_chunks(old: list[Chunk], new: list[Chunk]) -> tuple[list[Chunk], list[str]]:
    """(chunks to upsert, chunk ids to delete).

    The comparison is on content hash at the same ordinal. An edit near the end
    of a long document therefore costs one embedding, not twenty — which is the
    difference between a live pipeline and a batch one wearing a queue.

    The deletions are the half that is easy to forget and expensive to miss: a
    document that shrinks from ten chunks to six leaves four orphans that still
    answer queries with text the source no longer contains.
    """
    old_by_id = {c.chunk_id: c for c in old}
    upserts = [c for c in new if content_hash(c.text) != _hash_of(old_by_id.get(c.chunk_id))]
    new_ids = {c.chunk_id for c in new}
    deletes = [cid for cid in old_by_id if cid not in new_ids]
    return upserts, deletes


def _hash_of(chunk: Chunk | None) -> str | None:
    return content_hash(chunk.text) if chunk is not None else None
