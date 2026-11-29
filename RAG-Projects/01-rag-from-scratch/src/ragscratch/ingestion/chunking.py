"""Three chunking strategies, all implemented from first principles.

No library does the splitting here. The point of this module is that a reader
can see exactly what "recursive character splitting" and "semantic chunking"
actually are, because in a production RAG system chunking is the single
highest-leverage knob and the one most often left at a framework default.

    fixed      -- sliding character window with overlap. Fast, dumb, and the
                  correct choice when documents have no usable structure (logs,
                  OCR dumps, transcripts).

    recursive  -- try to split on the most semantically meaningful separator
                  available, and only fall back to a coarser one when a piece is
                  still too big. Markdown-aware: headings are the first
                  separator tried, so a section usually stays whole.

    semantic   -- embed a sliding window of sentences, measure the distance
                  between consecutive windows, and cut where that distance
                  spikes past a percentile threshold. Cuts land at topic shifts
                  rather than at arbitrary character counts.

Every strategy produces `Chunk` objects carrying an exact `ChunkSpan`
(character offsets, page range, line range), so a citation can always be traced
back to a location in the original file.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

from ragscratch.models import Chunk, ChunkSpan, ChunkStrategy, SourceDocument
from ragscratch.settings import ChunkingSettings

# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

# Separators tried in order by the recursive splitter, coarsest first.
RECURSIVE_SEPARATORS: tuple[str, ...] = (
    "\n# ",  # markdown h1
    "\n## ",  # markdown h2
    "\n### ",  # markdown h3
    "\n#### ",
    "\n\n",  # paragraph
    "\n",  # line
    ". ",  # sentence
    ", ",  # clause
    " ",  # word
    "",  # character (last resort)
)

_SENTENCE_END = re.compile(
    r"""
    (?<![A-Z][a-z]\.)          # not an abbreviation like "Dr."
    (?<=[.!?])                 # sentence-ending punctuation
    ["')\]]*                   # optional closing quote/bracket
    \s+                        # followed by whitespace
    """,
    re.VERBOSE,
)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of sentences. Regex-based on purpose:
    an NLP dependency here would hide the mechanism, and for the semantic
    splitter we only need approximately-right boundaries."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.start()
        if end > cursor:
            spans.append((cursor, end))
        cursor = match.end()
    if cursor < len(text):
        spans.append((cursor, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _line_range(text: str, start: int, end: int) -> tuple[int, int]:
    line_start = text.count("\n", 0, start) + 1
    line_end = line_start + text.count("\n", start, end)
    return line_start, line_end


def _make_chunk(
    doc: SourceDocument,
    piece: str,
    char_start: int,
    char_end: int,
    index: int,
    strategy: ChunkStrategy,
) -> Chunk:
    line_start, line_end = _line_range(doc.text, char_start, char_end)
    span = ChunkSpan(
        char_start=char_start,
        char_end=char_end,
        page_start=doc.page_for_offset(char_start),
        page_end=doc.page_for_offset(max(char_start, char_end - 1)),
        line_start=line_start,
        line_end=line_end,
    )
    content_hash = Chunk.make_hash(piece)
    return Chunk(
        chunk_id=Chunk.make_id(doc.doc_id, index, content_hash),
        doc_id=doc.doc_id,
        source_path=doc.path,
        chunk_index=index,
        text=piece,
        span=span,
        strategy=strategy,
        content_hash=content_hash,
        metadata={"source_kind": doc.kind.value, **doc.metadata},
    )


def _emit(
    doc: SourceDocument,
    pieces: Sequence[tuple[int, int]],
    strategy: ChunkStrategy,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for start, end in pieces:
        text = doc.text[start:end].strip()
        if not text:
            continue
        # Re-anchor after stripping so the span points at real content.
        lead = len(doc.text[start:end]) - len(doc.text[start:end].lstrip())
        real_start = start + lead
        real_end = real_start + len(text)
        chunks.append(_make_chunk(doc, text, real_start, real_end, len(chunks), strategy))
    return chunks


# --------------------------------------------------------------------------- #
# 1. Fixed-size sliding window
# --------------------------------------------------------------------------- #


def chunk_fixed(doc: SourceDocument, cfg: ChunkingSettings) -> list[Chunk]:
    """Sliding window of `chunk_size` chars stepping by `chunk_size - overlap`.

    The window is nudged forward to the next whitespace so we do not cut a word
    in half -- the cheapest possible concession to readability.
    """
    text = doc.text
    size, overlap = cfg.chunk_size, cfg.chunk_overlap
    step = max(1, size - overlap)
    spans: list[tuple[int, int]] = []
    start = 0

    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            # Extend to the next whitespace within a 15% grace window.
            grace = int(size * 0.15)
            nudge = text.find(" ", end, min(len(text), end + grace))
            if nudge != -1:
                end = nudge
        spans.append((start, end))
        if end >= len(text):
            break
        start += step
    return _emit(doc, spans, ChunkStrategy.FIXED)


# --------------------------------------------------------------------------- #
# 2. Recursive, structure-aware
# --------------------------------------------------------------------------- #


def _recursive_split(
    text: str, offset: int, size: int, separators: Sequence[str]
) -> list[tuple[int, int]]:
    if len(text) <= size or not separators:
        return [(offset, offset + len(text))]

    sep, rest = separators[0], separators[1:]
    if sep == "":
        # Character-level last resort.
        return [(offset + i, offset + min(len(text), i + size)) for i in range(0, len(text), size)]

    parts: list[tuple[int, int]] = []
    cursor = 0
    for match in re.finditer(re.escape(sep), text):
        cut = match.start() if sep.startswith("\n") else match.end()
        if cut <= cursor:
            continue
        parts.append((cursor, cut))
        cursor = cut
    parts.append((cursor, len(text)))
    parts = [(s, e) for s, e in parts if e > s]

    if len(parts) <= 1:
        # This separator did not actually divide the text; go finer.
        return _recursive_split(text, offset, size, rest)

    # Greedily merge adjacent parts up to `size`, then recurse into anything
    # still too large.
    out: list[tuple[int, int]] = []
    buf_start, buf_end = parts[0]
    for start, end in parts[1:]:
        if end - buf_start <= size:
            buf_end = end
        else:
            out.append((buf_start, buf_end))
            buf_start, buf_end = start, end
    out.append((buf_start, buf_end))

    final: list[tuple[int, int]] = []
    for start, end in out:
        if end - start > size:
            final.extend(_recursive_split(text[start:end], offset + start, size, rest))
        else:
            final.append((offset + start, offset + end))
    return final


def chunk_recursive(doc: SourceDocument, cfg: ChunkingSettings) -> list[Chunk]:
    spans = _recursive_split(doc.text, 0, cfg.chunk_size, RECURSIVE_SEPARATORS)

    if cfg.chunk_overlap > 0:
        # Prepend a tail of the previous span so a fact that straddles a
        # boundary is retrievable from either side. The backfill is snapped
        # forward to a word boundary: starting a chunk mid-word ("...eport,
        # Meridian employs 418 people") corrupts both the lexical tokens and
        # any sentence the chunk is later asked to yield.
        overlapped: list[tuple[int, int]] = []
        for i, (start, end) in enumerate(spans):
            if i == 0:
                overlapped.append((start, end))
                continue
            back = max(spans[i - 1][0], start - cfg.chunk_overlap)
            if back > spans[i - 1][0] and not doc.text[back - 1 : back].isspace():
                boundary = doc.text.find(" ", back, start)
                back = boundary + 1 if boundary != -1 else start
            overlapped.append((back, end))
        spans = overlapped

    return _emit(doc, spans, ChunkStrategy.RECURSIVE)


# --------------------------------------------------------------------------- #
# 3. Semantic
# --------------------------------------------------------------------------- #

EmbedFn = Callable[[list[str]], np.ndarray]


def _cosine_distances(vectors: np.ndarray) -> np.ndarray:
    """Distance between each consecutive pair of row vectors."""
    if len(vectors) < 2:
        return np.zeros(0, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    unit = vectors / norms
    sims = np.sum(unit[:-1] * unit[1:], axis=1)
    return np.asarray(1.0 - sims, dtype=np.float32)


def chunk_semantic(doc: SourceDocument, cfg: ChunkingSettings, embed: EmbedFn) -> list[Chunk]:
    """Cut where consecutive sentence-windows diverge the most.

    Algorithm
    ---------
    1. Split into sentences.
    2. Build a sliding window of `semantic_window` sentences centred on each
       sentence, and embed the windows. Windowing (rather than embedding each
       sentence alone) is what makes this stable: a single short sentence
       ("However.") has a noisy embedding, a 3-sentence window does not.
    3. Compute the cosine distance between window i and window i+1.
    4. Cut at every position whose distance exceeds the `semantic_percentile`
       percentile of all distances -- a *relative* threshold, so the same config
       works on a dense legal text and a chatty blog post.
    5. Enforce min/max chunk size so one runaway section cannot produce a
       20k-character chunk that blows the context budget.

    Complexity: O(S) embeddings for S sentences, one batched call.
    """
    sentences = split_sentences(doc.text)
    if len(sentences) <= 1:
        return _emit(doc, [(0, len(doc.text))], ChunkStrategy.SEMANTIC)

    window = cfg.semantic_window
    windows: list[str] = []
    for i in range(len(sentences)):
        lo = max(0, i - window // 2)
        hi = min(len(sentences), lo + window)
        windows.append(doc.text[sentences[lo][0] : sentences[hi - 1][1]])

    vectors = np.asarray(embed(windows), dtype=np.float32)
    distances = _cosine_distances(vectors)

    if distances.size == 0:
        breakpoints: set[int] = set()
    else:
        threshold = float(np.percentile(distances, cfg.semantic_percentile))
        breakpoints = {i + 1 for i, d in enumerate(distances) if d >= threshold}

    spans: list[tuple[int, int]] = []
    start_sentence = 0
    for i in range(1, len(sentences) + 1):
        at_end = i == len(sentences)
        char_start = sentences[start_sentence][0]
        char_end = sentences[i - 1][1]
        length = char_end - char_start

        force_cut = length >= cfg.semantic_max_chars
        wants_cut = i in breakpoints and length >= cfg.semantic_min_chars

        if at_end or force_cut or wants_cut:
            spans.append((char_start, char_end))
            start_sentence = i

    return _emit(doc, spans, ChunkStrategy.SEMANTIC)


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #


def chunk_document(
    doc: SourceDocument,
    cfg: ChunkingSettings,
    embed: EmbedFn | None = None,
) -> list[Chunk]:
    if cfg.strategy is ChunkStrategy.FIXED:
        return chunk_fixed(doc, cfg)
    if cfg.strategy is ChunkStrategy.RECURSIVE:
        return chunk_recursive(doc, cfg)
    if cfg.strategy is ChunkStrategy.SEMANTIC:
        if embed is None:
            raise ValueError("semantic chunking requires an embedding function")
        return chunk_semantic(doc, cfg, embed)
    raise ValueError(f"unknown chunking strategy: {cfg.strategy}")
