"""Structure-aware chunking.

Simpler than a full strategy suite on purpose: this repo's subject is
governance, not retrieval mechanics, and one well-behaved splitter keeps the
governance code paths in focus. It splits on the most meaningful separator that
divides the text, recursing into pieces that are still too large, and snaps
overlap to a word boundary so a chunk never starts mid-word.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

SEPARATORS: tuple[str, ...] = ("\n# ", "\n## ", "\n### ", "\n\n", "\n", ". ", ", ", " ", "")


def _split(text: str, size: int, separators: Sequence[str]) -> list[str]:
    if len(text) <= size or not separators:
        return [text]

    sep, rest = separators[0], separators[1:]
    if sep == "":
        return [text[i : i + size] for i in range(0, len(text), size)]

    parts: list[str] = []
    cursor = 0
    for match in re.finditer(re.escape(sep), text):
        cut = match.start() if sep.startswith("\n") else match.end()
        if cut > cursor:
            parts.append(text[cursor:cut])
            cursor = cut
    parts.append(text[cursor:])
    parts = [p for p in parts if p]

    if len(parts) <= 1:
        return _split(text, size, rest)

    merged: list[str] = []
    buffer = parts[0]
    for part in parts[1:]:
        if len(buffer) + len(part) <= size:
            buffer += part
        else:
            merged.append(buffer)
            buffer = part
    merged.append(buffer)

    out: list[str] = []
    for piece in merged:
        out.extend(_split(piece, size, rest) if len(piece) > size else [piece])
    return out


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    pieces = [p.strip() for p in _split(text, chunk_size, SEPARATORS) if p.strip()]
    if overlap <= 0 or len(pieces) < 2:
        return pieces

    out = [pieces[0]]
    # Intentionally ragged: one pair per boundary, so pieces[1:] is shorter.
    for previous, current in zip(pieces, pieces[1:], strict=False):
        tail = previous[-overlap:]
        # Snap to a word boundary: starting a chunk mid-word corrupts the
        # lexical terms at its head and any sentence it is later asked to yield.
        space = tail.find(" ")
        if space != -1:
            tail = tail[space + 1 :]
        # Joined with a NEWLINE, not a space. Joining with a space flattens the
        # seam onto one line, which silently destroys markdown structure for
        # every chunk after the first: a heading that was at the start of a line
        # ends up mid-line, and every downstream consumer that strips headings
        # by line (the extractive provider, the attribution checker) then emits
        # "## Governing law" as if it were prose.
        out.append(f"{tail}\n{current}".strip() if tail else current)
    return out
