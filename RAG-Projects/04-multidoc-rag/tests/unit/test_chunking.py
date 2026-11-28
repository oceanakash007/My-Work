"""Parent-child chunking."""

from __future__ import annotations

from docrag.ingest.chunker import approx_tokens, chunk_document
from docrag.models import Document
from docrag.settings import ChunkSettings

CONTRACT = (
    """# Master Services Agreement

This Agreement is entered into between Customer and Vendor.

## 1. Services

Vendor shall provide services. """
    + ("Each statement of work is incorporated by reference. " * 40)
    + """

## 2. Term

The initial term is 36 months. """
    + ("The term renews automatically. " * 30)
    + """

## 3. Fees

Customer shall pay 84,000 dollars per year.
"""
)


def test_every_child_belongs_to_exactly_one_parent() -> None:
    parents, children = chunk_document("d", CONTRACT, ChunkSettings())
    parent_ids = {p.parent_id for p in parents}
    assert parent_ids and all(c.parent_id in parent_ids for c in children)
    assert len({c.child_id for c in children}) == len(children), "child ids are unique"


def test_parents_are_sections_and_carry_their_heading() -> None:
    parents, _ = chunk_document("d", CONTRACT, ChunkSettings())
    headings = [p.heading for p in parents]
    assert "1. Services" in headings
    assert "2. Term" in headings
    assert "3. Fees" in headings


def test_children_are_small_and_parents_are_large() -> None:
    settings = ChunkSettings()
    parents, children = chunk_document("d", CONTRACT, settings)
    assert all(c.token_count <= settings.child_target_tokens * 1.6 for c in children)
    big = [p for p in parents if p.token_count > settings.child_target_tokens]
    assert big, "at least one parent is bigger than a child, or the split is pointless"


def test_children_carry_the_heading_prefix_for_embedding() -> None:
    _, children = chunk_document("d", CONTRACT, ChunkSettings())
    term_children = [c for c in children if c.text.startswith("2. Term")]
    assert term_children, "a child of the Term section is prefixed with its heading"


def test_oversized_sections_are_split_into_several_parents() -> None:
    settings = ChunkSettings(parent_target_tokens=200, parent_max_tokens=300)
    parents, _ = chunk_document("d", CONTRACT, settings)
    services = [p for p in parents if p.heading.startswith("1. Services")]
    assert len(services) >= 2
    assert all(p.token_count <= settings.parent_max_tokens for p in parents)


def test_chunking_is_deterministic() -> None:
    a = chunk_document("d", CONTRACT, ChunkSettings())
    b = chunk_document("d", CONTRACT, ChunkSettings())
    assert [c.child_id for c in a[1]] == [c.child_id for c in b[1]]
    assert [p.parent_id for p in a[0]] == [p.parent_id for p in b[0]]


def test_ids_depend_on_the_document_id() -> None:
    _, a = chunk_document("doc-a", CONTRACT, ChunkSettings())
    _, b = chunk_document("doc-b", CONTRACT, ChunkSettings())
    assert {c.child_id for c in a}.isdisjoint({c.child_id for c in b})


def test_approx_tokens_scales_with_words() -> None:
    assert approx_tokens("one two three four") > approx_tokens("one")


def test_document_content_hash_changes_with_text() -> None:
    a = Document(doc_id="x", text="hello")
    b = Document(doc_id="x", text="hello!")
    assert a.content_hash != b.content_hash
