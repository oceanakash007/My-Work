"""Vector index, chunk store, manifest, prompt assembly, settings, text utils."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragscratch.embeddings.base import normalise
from ragscratch.embeddings.hashing import HashingEmbeddingProvider
from ragscratch.generation.prompt import build_prompt, order_for_attention
from ragscratch.index.store import ChunkStore, IndexFingerprintMismatch, Manifest
from ragscratch.index.vector import VectorIndex
from ragscratch.models import (
    Chunk,
    ChunkSpan,
    ChunkStrategy,
    ScoredChunk,
)
from ragscratch.settings import build_settings
from ragscratch.textutils import (
    content_terms,
    light_stem,
    linearise_table_row,
    prose_lines,
    weighted_coverage,
)


def _chunk(i: int, text: str) -> Chunk:
    h = Chunk.make_hash(text)
    return Chunk(
        chunk_id=Chunk.make_id("doc.md", i, h),
        doc_id="doc.md",
        source_path="/corpus/doc.md",
        chunk_index=i,
        text=text,
        span=ChunkSpan(
            char_start=0, char_end=len(text), page_start=1, page_end=1, line_start=1, line_end=1
        ),
        strategy=ChunkStrategy.RECURSIVE,
        content_hash=h,
    )


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #


def test_hashing_embeddings_are_deterministic_and_normalised() -> None:
    provider = HashingEmbeddingProvider(dimensions=128)
    a = provider.embed(["the quick brown fox", "compilers emit bytecode"])
    b = provider.embed(["the quick brown fox", "compilers emit bytecode"])
    assert np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)


def test_hashing_embeddings_place_related_text_closer() -> None:
    provider = HashingEmbeddingProvider(dimensions=512)
    vectors = provider.embed(
        [
            "the flow sensor measures volumetric flow rate",
            "the flow sensor measures flow rate volumetrically",
            "board directors meet quarterly to approve budgets",
        ]
    )
    assert float(vectors[0] @ vectors[1]) > float(vectors[0] @ vectors[2])


def test_embed_empty_list_returns_empty_matrix() -> None:
    provider = HashingEmbeddingProvider(dimensions=64)
    assert provider.embed([]).shape == (0, 64)


def test_normalise_leaves_zero_rows_as_zeros_not_nan() -> None:
    out = normalise(np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32))
    assert not np.isnan(out).any()
    assert np.allclose(out[1], [0.6, 0.8])


# --------------------------------------------------------------------------- #
# Vector index
# --------------------------------------------------------------------------- #


@pytest.fixture
def vectors() -> tuple[list[str], np.ndarray]:
    ids = [f"c{i}" for i in range(6)]
    raw = np.eye(6, 8, dtype=np.float32)
    return ids, normalise(raw)


def test_vector_search_returns_nearest_first(vectors: tuple[list[str], np.ndarray]) -> None:
    ids, vecs = vectors
    index = VectorIndex(dimensions=8)
    index.add(ids, vecs)
    results = index.search(vecs[2], top_k=3)
    assert results[0].chunk_id == "c2"
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


def test_vector_upsert_overwrites_in_place(vectors: tuple[list[str], np.ndarray]) -> None:
    ids, vecs = vectors
    index = VectorIndex(dimensions=8)
    index.add(ids, vecs)
    before = index.size
    replacement = normalise(np.ones((1, 8), dtype=np.float32))
    index.add(["c0"], replacement)
    assert index.size == before
    assert np.allclose(index.vectors_for(["c0"])[0], replacement[0], atol=1e-6)


def test_vector_delete_removes_from_results(vectors: tuple[list[str], np.ndarray]) -> None:
    ids, vecs = vectors
    index = VectorIndex(dimensions=8)
    index.add(ids, vecs)
    assert index.delete(["c2"]) == 1
    assert index.delete(["c2"]) == 0
    assert all(r.chunk_id != "c2" for r in index.search(vecs[2], top_k=6))
    assert index.size == 5


def test_vector_index_rejects_wrong_dimensions() -> None:
    index = VectorIndex(dimensions=8)
    with pytest.raises(ValueError, match="embedding-model/index mismatch"):
        index.add(["a"], np.zeros((1, 4), dtype=np.float32))


def test_vector_query_dimension_is_validated(vectors: tuple[list[str], np.ndarray]) -> None:
    ids, vecs = vectors
    index = VectorIndex(dimensions=8)
    index.add(ids, vecs)
    with pytest.raises(ValueError, match="dimensions"):
        index.search(np.zeros(4, dtype=np.float32))


def test_vector_index_uses_exact_search_on_a_small_corpus(
    vectors: tuple[list[str], np.ndarray],
) -> None:
    """Below hnsw_min_vectors an ANN index is slower AND lossy, so we must not
    build one."""
    ids, vecs = vectors
    index = VectorIndex(dimensions=8, hnsw_min_vectors=1000)
    index.add(ids, vecs)
    index.search(vecs[0], top_k=1)
    assert index.backend == "flat-exact"


def test_vector_index_builds_hnsw_above_the_threshold() -> None:
    rng = np.random.default_rng(0)
    n = 300
    vecs = normalise(rng.normal(size=(n, 16)).astype(np.float32))
    index = VectorIndex(dimensions=16, hnsw_min_vectors=100, hnsw_m=16, ef_search=64)
    index.add([f"c{i}" for i in range(n)], vecs)
    results = index.search(vecs[7], top_k=5)
    assert index.backend == "faiss-hnsw"
    assert results[0].chunk_id == "c7"


def test_vector_index_round_trips(tmp_path: Path, vectors: tuple[list[str], np.ndarray]) -> None:
    ids, vecs = vectors
    index = VectorIndex(dimensions=8)
    index.add(ids, vecs)
    index.delete(["c3"])
    index.save(tmp_path)

    reloaded = VectorIndex.load(tmp_path)
    assert reloaded.size == 5
    assert [r.chunk_id for r in reloaded.search(vecs[0], top_k=2)] == [
        r.chunk_id for r in index.search(vecs[0], top_k=2)
    ]


# --------------------------------------------------------------------------- #
# Chunk store and manifest
# --------------------------------------------------------------------------- #


def test_store_round_trips_chunks(tmp_path: Path) -> None:
    store = ChunkStore(tmp_path / "c.sqlite3")
    chunks = [_chunk(i, f"chunk number {i} content") for i in range(3)]
    assert store.upsert_chunks(chunks) == 3
    assert store.count() == 3

    fetched = store.get(chunks[1].chunk_id)
    assert fetched is not None
    assert fetched.text == chunks[1].text
    assert fetched.span.page_start == 1

    many = store.get_many([c.chunk_id for c in chunks])
    assert len(many) == 3
    store.close()


def test_store_delete_document_returns_removed_ids(tmp_path: Path) -> None:
    store = ChunkStore(tmp_path / "c.sqlite3")
    chunks = [_chunk(i, f"text {i}") for i in range(3)]
    store.upsert_chunks(chunks)
    store.record_document("doc.md", "/corpus/doc.md", "hash", 3)

    removed = store.delete_document("doc.md")
    assert len(removed) == 3
    assert store.count() == 0
    assert store.document_hash("doc.md") is None
    store.close()


def test_store_detects_unchanged_documents(tmp_path: Path) -> None:
    store = ChunkStore(tmp_path / "c.sqlite3")
    store.record_document("doc.md", "/corpus/doc.md", "abc123", 2)
    assert store.document_hash("doc.md") == "abc123"
    store.close()


def test_manifest_rejects_an_embedding_model_change(tmp_path: Path) -> None:
    manifest = Manifest(
        manifest_id="m1",
        embedding_fingerprint="hashing:v1:512",
        index_fingerprint="abc",
        chunking={},
        dimensions=512,
    )
    manifest.save(tmp_path)
    loaded = Manifest.load(tmp_path)
    assert loaded is not None

    loaded.assert_compatible("hashing:v1:512", "abc")  # unchanged: fine
    with pytest.raises(IndexFingerprintMismatch, match="embedding"):
        loaded.assert_compatible("openai:text-embedding-3-large:1024", "abc")
    with pytest.raises(IndexFingerprintMismatch, match="chunking"):
        loaded.assert_compatible("hashing:v1:512", "different")


def test_manifest_load_returns_none_when_absent(tmp_path: Path) -> None:
    assert Manifest.load(tmp_path) is None


# --------------------------------------------------------------------------- #
# Prompt assembly
# --------------------------------------------------------------------------- #


def _scored(n: int, size: int = 40) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=_chunk(i, f"passage {i} " + "word " * size), score=1.0 - i * 0.1)
        for i in range(n)
    ]


def test_prompt_numbers_citations_by_relevance() -> None:
    built = build_prompt("q", _scored(3))
    assert [c.marker for c in built.citations] == [1, 2, 3]
    assert built.citations[0].chunk_id == _scored(3)[0].chunk.chunk_id


def test_prompt_context_contains_every_marker() -> None:
    built = build_prompt("q", _scored(4))
    user = built.messages[1].content
    for citation in built.citations:
        assert f"[{citation.marker}]" in user


def test_prompt_respects_the_token_budget() -> None:
    built = build_prompt("q", _scored(20, size=200), max_context_tokens=600)
    assert built.dropped_chunks > 0
    assert built.included_chunks + built.dropped_chunks == 20
    assert built.context_tokens <= 600 + 300


def test_prompt_always_keeps_at_least_one_chunk() -> None:
    """A single chunk larger than the whole budget must still be sent, or the
    system abstains on every long-chunk query for no reason."""
    built = build_prompt("q", _scored(1, size=5000), max_context_tokens=10)
    assert built.included_chunks == 1


def test_edge_ordering_puts_the_best_chunks_at_both_ends() -> None:
    """'Lost in the middle': attention to long context is U-shaped, so rank 1
    and rank 2 should occupy the first and last positions."""
    chunks = _scored(5)
    ordered = order_for_attention(chunks, "edges")
    assert ordered[0] is chunks[0]
    assert ordered[-1] is chunks[1]


def test_relevance_ordering_is_the_identity() -> None:
    chunks = _scored(5)
    assert order_for_attention(chunks, "relevance") == chunks


def test_low_confidence_adds_a_warning_to_the_system_prompt() -> None:
    normal = build_prompt("q", _scored(2), low_confidence=False)
    warned = build_prompt("q", _scored(2), low_confidence=True)
    assert "RETRIEVAL CONFIDENCE IS LOW" in warned.messages[0].content
    assert "RETRIEVAL CONFIDENCE IS LOW" not in normal.messages[0].content


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def test_env_overlay_beats_base() -> None:
    dev = build_settings("dev")
    assert dev.observability.log_json is False  # dev.yaml overrides base.yaml


def test_explicit_kwargs_beat_yaml() -> None:
    s = build_settings("test", retrieval={"top_k": 11})
    assert s.retrieval.top_k == 11


def test_index_fingerprint_tracks_index_affecting_settings_only() -> None:
    base = build_settings("test")
    same = build_settings("test", observability={"log_level": "ERROR"})
    assert base.index_fingerprint == same.index_fingerprint, "log level must not force a re-index"

    chunked = build_settings("test", chunking={"chunk_size": 999})
    assert base.index_fingerprint != chunked.index_fingerprint

    embedded = build_settings("test", embedding={"dimensions": 256})
    assert base.index_fingerprint != embedded.index_fingerprint


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError):
        build_settings("test", chunking={"chunk_size": 100, "chunk_overlap": 150})


# --------------------------------------------------------------------------- #
# Text utils
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("office", "offices"),
        ("employ", "employs"),
        ("gate", "gated"),
        ("declare", "declaring"),
        ("system", "systems"),
        ("retention", "retention"),
    ],
)
def test_stemmer_collapses_inflections(a: str, b: str) -> None:
    assert light_stem(a) == light_stem(b)


def test_stemmer_keeps_distinct_words_distinct() -> None:
    assert light_stem("retrieval") != light_stem("generation")
    assert light_stem("portland") != light_stem("halifax")


def test_content_terms_keep_identifiers_verbatim() -> None:
    terms = content_terms("The MX-4471-B reports E-306")
    assert "mx-4471-b" in terms
    assert "e-306" in terms


def test_decimal_and_integer_forms_match_but_versions_do_not() -> None:
    assert "95" in content_terms("uptime of 95.0%")
    # 4.2.0 and 4.2 are different releases and must not be conflated.
    assert "4.2" not in content_terms("firmware 4.2.0")


def test_question_words_are_droppable() -> None:
    assert "mani" not in content_terms("how many people", drop_question_words=True)
    assert "peopl" in content_terms("how many people", drop_question_words=True)


def test_weighted_coverage_favours_rare_terms() -> None:
    idf = {"error": 1.0, "code": 1.0, "e-306": 10.0}
    q = {"error", "code", "e-306"}
    rare_only = weighted_coverage(q, {"e-306"}, idf)
    common_only = weighted_coverage(q, {"error", "code"}, idf)
    assert rare_only > common_only


def test_weighted_coverage_falls_back_to_unweighted() -> None:
    assert weighted_coverage({"a", "b"}, {"a"}, None) == pytest.approx(0.5)
    assert weighted_coverage(set(), {"a"}, None) == 0.0


def test_table_rows_carry_headers_and_caption() -> None:
    text = (
        "## Error codes\n\n"
        "| Code | Meaning | Operator action |\n"
        "| --- | --- | --- |\n"
        "| `E-306` | Buffer full | Restore connectivity |\n"
    )
    out = prose_lines(text)
    assert "Error codes" in out
    assert "Operator action: Restore connectivity" in out
    # One sentence, so a lookup never gets the key without its value.
    assert out.count(".") == 1


def test_headings_and_blockquotes_are_dropped() -> None:
    out = prose_lines("# Title\n\n> A disclaimer line.\n\nReal prose here.")
    assert "Title" not in out
    assert "disclaimer" not in out
    assert "Real prose here." in out


def test_table_separator_rows_are_never_emitted() -> None:
    assert linearise_table_row("| --- | --- |") is None
    assert linearise_table_row("| single |") is None


def test_prose_lines_unwraps_hard_line_breaks() -> None:
    out = prose_lines("This sentence is\nwrapped across lines.\n\nNext paragraph.")
    assert "is wrapped across" in out
    assert "\n\n" in out
