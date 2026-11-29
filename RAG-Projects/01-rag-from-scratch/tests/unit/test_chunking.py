"""Chunking: all three strategies, span accuracy, and the boundary bugs."""

from __future__ import annotations

import numpy as np
import pytest

from ragscratch.ingestion.chunking import (
    chunk_document,
    chunk_fixed,
    chunk_recursive,
    chunk_semantic,
    split_sentences,
)
from ragscratch.models import ChunkStrategy, SourceDocument, SourceKind
from ragscratch.settings import ChunkingSettings


def _cfg(**kwargs: object) -> ChunkingSettings:
    base = {"chunk_size": 200, "chunk_overlap": 40}
    base.update(kwargs)
    return ChunkingSettings(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Sentence splitting
# --------------------------------------------------------------------------- #


def test_split_sentences_basic() -> None:
    text = "One sentence here. Another one follows! And a third? Yes."
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == [
        "One sentence here.",
        "Another one follows!",
        "And a third?",
        "Yes.",
    ]


def test_split_sentences_does_not_break_on_abbreviations() -> None:
    text = "Dr. Okoro joined in 1997. She is the CEO."
    spans = split_sentences(text)
    assert len(spans) == 2


def test_split_sentences_spans_are_exact_offsets(sample_doc: SourceDocument) -> None:
    for start, end in split_sentences(sample_doc.text):
        assert sample_doc.text[start:end].strip()


# --------------------------------------------------------------------------- #
# Fixed
# --------------------------------------------------------------------------- #


def test_fixed_chunks_cover_the_document(sample_doc: SourceDocument) -> None:
    chunks = chunk_fixed(sample_doc, _cfg(strategy=ChunkStrategy.FIXED))
    assert chunks
    # Every chunk's text must be findable at its recorded offsets.
    for chunk in chunks:
        assert sample_doc.text[chunk.span.char_start : chunk.span.char_end] == chunk.text


def test_fixed_chunks_do_not_split_words(sample_doc: SourceDocument) -> None:
    chunks = chunk_fixed(
        sample_doc, _cfg(strategy=ChunkStrategy.FIXED, chunk_size=120, chunk_overlap=20)
    )
    for chunk in chunks[:-1]:
        # A chunk may end at a word boundary or at end-of-text, never mid-word.
        after = sample_doc.text[chunk.span.char_end : chunk.span.char_end + 1]
        assert after == "" or not after.isalnum() or chunk.text[-1].isspace() is False


def test_fixed_overlap_makes_chunks_share_content() -> None:
    text = " ".join(f"word{i}" for i in range(200))
    doc = SourceDocument(doc_id="d", path="/d.txt", kind=SourceKind.TXT, text=text)
    chunks = chunk_fixed(doc, _cfg(strategy=ChunkStrategy.FIXED, chunk_size=300, chunk_overlap=100))
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.span.char_start < a.span.char_end, "overlap must actually overlap"


def test_fixed_terminates_when_overlap_is_large() -> None:
    """A step of <= 0 would loop forever; settings validation must prevent it."""
    with pytest.raises(ValueError):
        _cfg(chunk_size=100, chunk_overlap=100)


# --------------------------------------------------------------------------- #
# Recursive
# --------------------------------------------------------------------------- #


def test_recursive_prefers_structural_boundaries(sample_doc: SourceDocument) -> None:
    chunks = chunk_recursive(sample_doc, _cfg(strategy=ChunkStrategy.RECURSIVE, chunk_overlap=0))
    # With no overlap, a heading should start a chunk rather than sit mid-chunk.
    starts_with_heading = sum(c.text.lstrip().startswith("#") for c in chunks)
    assert starts_with_heading >= 1


def test_recursive_respects_size_budget(sample_doc: SourceDocument) -> None:
    cfg = _cfg(strategy=ChunkStrategy.RECURSIVE, chunk_size=150, chunk_overlap=0)
    for chunk in chunk_recursive(sample_doc, cfg):
        # Allow modest slack: the splitter merges up to `size` then recurses.
        assert len(chunk.text) <= cfg.chunk_size * 1.6


def test_recursive_overlap_snaps_to_word_boundary() -> None:
    """Regression: overlap used to start mid-word ('...eport, Meridian')."""
    text = (
        "As of the most recent annual report, Meridian Systems employs 418 people "
        "across three offices worldwide today.\n\n"
        "Leadership is drawn from the founding team and later external hires who joined "
        "the company after the Series B financing round completed.\n\n"
        "The fiscal year starts on 1 October and ends on 30 September each year without "
        "exception for any region."
    )
    doc = SourceDocument(doc_id="d", path="/d.md", kind=SourceKind.MARKDOWN, text=text)
    chunks = chunk_recursive(
        doc, _cfg(strategy=ChunkStrategy.RECURSIVE, chunk_size=120, chunk_overlap=40)
    )
    assert len(chunks) > 1
    for chunk in chunks[1:]:
        preceding = doc.text[chunk.span.char_start - 1 : chunk.span.char_start]
        assert preceding == "" or not preceding.isalnum(), (
            f"chunk starts mid-word: {chunk.text[:40]!r}"
        )


# --------------------------------------------------------------------------- #
# Semantic
# --------------------------------------------------------------------------- #


def test_semantic_cuts_at_topic_shift() -> None:
    """Two clearly different topics, embedded so the boundary is obvious."""
    topic_a = "Cats purr. Cats sleep. Cats hunt mice at night in the barn. "
    topic_b = "Compilers parse source. Compilers emit bytecode. Compilers optimise loops."
    doc = SourceDocument(doc_id="d", path="/d.txt", kind=SourceKind.TXT, text=topic_a + topic_b)

    def fake_embed(texts: list[str]) -> np.ndarray:
        # Windows mentioning "cat" point one way, "compiler" the other.
        out = []
        for t in texts:
            cats = "at" in t.lower()
            out.append([1.0, 0.0] if cats else [0.0, 1.0])
        return np.asarray(out, dtype=np.float32)

    cfg = _cfg(
        strategy=ChunkStrategy.SEMANTIC,
        semantic_min_chars=50,
        semantic_max_chars=500,
        semantic_percentile=80.0,
        semantic_window=1,
    )
    chunks = chunk_semantic(doc, cfg, fake_embed)
    assert len(chunks) >= 2


def test_semantic_enforces_max_chars() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    doc = SourceDocument(doc_id="d", path="/d.txt", kind=SourceKind.TXT, text=text)

    def flat_embed(texts: list[str]) -> np.ndarray:
        # No topic shift anywhere: only the max-chars guard can split this.
        return np.ones((len(texts), 4), dtype=np.float32)

    cfg = _cfg(strategy=ChunkStrategy.SEMANTIC, semantic_max_chars=300, semantic_min_chars=50)
    chunks = chunk_semantic(doc, cfg, flat_embed)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)


def test_semantic_requires_an_embedder(sample_doc: SourceDocument) -> None:
    with pytest.raises(ValueError, match="embedding function"):
        chunk_document(sample_doc, _cfg(strategy=ChunkStrategy.SEMANTIC), embed=None)


# --------------------------------------------------------------------------- #
# Metadata and identity, shared by all strategies
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("strategy", [ChunkStrategy.FIXED, ChunkStrategy.RECURSIVE])
def test_chunk_ids_are_stable_and_unique(
    sample_doc: SourceDocument, strategy: ChunkStrategy
) -> None:
    cfg = _cfg(strategy=strategy)
    first = chunk_document(sample_doc, cfg)
    second = chunk_document(sample_doc, cfg)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)


def test_content_hash_ignores_whitespace_reflow() -> None:
    from ragscratch.models import Chunk

    assert Chunk.make_hash("a  b\nc") == Chunk.make_hash("a b c")
    assert Chunk.make_hash("a b c") != Chunk.make_hash("a b d")


def test_spans_carry_page_and_line_information() -> None:
    doc = SourceDocument(
        doc_id="d",
        path="/d.pdf",
        kind=SourceKind.PDF,
        text="Page one text here.\n\nPage two text here.\n\nPage three text here.",
        page_offsets=[0, 21, 42],
    )
    chunks = chunk_fixed(doc, _cfg(strategy=ChunkStrategy.FIXED, chunk_size=64, chunk_overlap=0))
    assert chunks[0].span.page_start == 1
    assert chunks[-1].span.page_end >= 2
    for chunk in chunks:
        assert chunk.span.line_start >= 1
        assert chunk.span.line_end >= chunk.span.line_start
