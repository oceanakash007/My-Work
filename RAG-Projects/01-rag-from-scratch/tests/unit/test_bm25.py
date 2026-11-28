"""BM25: the scoring maths, not just that it returns something."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ragscratch.index.bm25 import BM25Index, tokenize


@pytest.fixture
def index() -> BM25Index:
    idx = BM25Index()
    idx.add_many(
        [
            ("a", "the quick brown fox jumps over the lazy dog"),
            ("b", "a quick brown dog outpaces a quick fox"),
            ("c", "error code E-306 means the gateway buffer is full"),
            ("d", "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod"),
        ]
    )
    return idx


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #


def test_tokenizer_keeps_identifiers_whole() -> None:
    assert "mx-4471-b" in tokenize("The MX-4471-B sensor")
    assert "snake_case_name" in tokenize("A snake_case_name here")
    assert "v1.2.3" in tokenize("Release v1.2.3 shipped")


def test_tokenizer_drops_stopwords_and_short_tokens() -> None:
    tokens = tokenize("the a of an it is x")
    assert tokens == []


def test_tokenizer_can_keep_stopwords() -> None:
    assert "the" in tokenize("the fox", stopwords=frozenset())


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def test_idf_is_always_positive(index: BM25Index) -> None:
    """The `1 +` in the IDF formula guarantees this; without it, a term in more
    than half the corpus scores negative and *penalises* a matching document."""
    for term in index.postings:
        assert index.idf(term) > 0


def test_idf_rewards_rarity(index: BM25Index) -> None:
    assert index.idf("e-306") > index.idf("quick")


def test_idf_of_unknown_term_is_zero(index: BM25Index) -> None:
    assert index.idf("nonexistent") == 0.0


def test_search_finds_the_exact_identifier(index: BM25Index) -> None:
    results = index.search("E-306")
    assert results[0][0] == "c"


def test_search_returns_nothing_for_unknown_terms(index: BM25Index) -> None:
    assert index.search("zebra unicorn") == []


def test_search_returns_nothing_on_empty_index() -> None:
    assert BM25Index().search("anything") == []


def test_term_frequency_saturates() -> None:
    """The k1 term caps the reward for repetition: 50 occurrences must not be
    50x one occurrence, or keyword stuffing wins every query."""
    idx = BM25Index(k1=1.5)
    idx.add("once", "alpha beta gamma delta")
    idx.add("many", "alpha " * 50 + "beta gamma delta")
    scores = dict(idx.search("alpha"))
    ratio = scores["many"] / scores["once"]
    assert 1.0 < ratio < (1.5 + 1.0), "score must saturate below IDF*(k1+1)/IDF"


def test_k1_zero_makes_scoring_binary() -> None:
    idx = BM25Index(k1=0.0)
    idx.add("once", "alpha beta gamma")
    idx.add("many", "alpha alpha alpha alpha beta gamma")
    scores = dict(idx.search("alpha"))
    assert scores["once"] == pytest.approx(scores["many"])


def test_b_controls_length_normalisation() -> None:
    short_doc = "alpha beta"
    long_doc = "alpha " + " ".join(f"filler{i}" for i in range(200))

    no_norm = BM25Index(b=0.0)
    no_norm.add_many([("short", short_doc), ("long", long_doc)])
    full_norm = BM25Index(b=1.0)
    full_norm.add_many([("short", short_doc), ("long", long_doc)])

    gap_none = dict(no_norm.search("alpha"))
    gap_full = dict(full_norm.search("alpha"))

    # With b=1 the long document is penalised much harder for its length.
    assert (gap_full["short"] / gap_full["long"]) > (gap_none["short"] / gap_none["long"])


def test_scoring_matches_the_formula_by_hand() -> None:
    """One document, one term: compute BM25 longhand and compare."""
    idx = BM25Index(k1=1.5, b=0.75)
    idx.add("x", "alpha beta gamma alpha")  # 4 tokens, alpha appears twice
    idx.add("y", "delta epsilon")

    (doc_id, score) = idx.search("alpha")[0]
    assert doc_id == "x"

    n, total_docs, tf, dl = 1, 2, 2, 4
    avgdl = (4 + 2) / 2
    idf = math.log(1.0 + (total_docs - n + 0.5) / (n + 0.5))
    expected = idf * (tf * 2.5) / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert score == pytest.approx(expected, rel=1e-9)


def test_explain_attributes_score_to_terms(index: BM25Index) -> None:
    detail = index.explain("quick brown fox", "a")
    assert set(detail) == {"quick", "brown", "fox"}
    assert all(v > 0 for v in detail.values())
    assert index.explain("quick", "missing-id") == {}


# --------------------------------------------------------------------------- #
# Mutation
# --------------------------------------------------------------------------- #


def test_add_replaces_an_existing_document(index: BM25Index) -> None:
    before = index.size
    index.add("a", "completely different content about turbines")
    assert index.size == before  # replaced in place, not appended twice
    assert index.search("turbines")[0][0] == "a"
    assert not any(doc == "a" for doc, _ in index.search("jumps"))


def test_remove_tombstones_the_document(index: BM25Index) -> None:
    assert index.remove("c") is True
    assert index.remove("c") is False
    assert index.search("E-306") == []


def test_compact_reclaims_tombstones(index: BM25Index) -> None:
    index.remove("d")
    index.compact()
    assert index.size == 3
    assert "" not in index.doc_ids
    assert index.search("quick brown")  # still works after remap


def test_avgdl_tracks_removals(index: BM25Index) -> None:
    before = index.avgdl
    index.remove("d")  # the longest document
    assert index.avgdl < before


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def test_round_trip_preserves_scores(index: BM25Index, tmp_path: Path) -> None:
    path = tmp_path / "bm25.json"
    index.save(path)
    reloaded = BM25Index.load(path)

    assert reloaded.size == index.size
    assert reloaded.avgdl == pytest.approx(index.avgdl)
    assert reloaded.search("quick brown fox") == index.search("quick brown fox")


def test_save_is_atomic(index: BM25Index, tmp_path: Path) -> None:
    path = tmp_path / "bm25.json"
    index.save(path)
    index.save(path)  # overwrite must not leave a .tmp behind
    assert not list(tmp_path.glob("*.tmp"))
