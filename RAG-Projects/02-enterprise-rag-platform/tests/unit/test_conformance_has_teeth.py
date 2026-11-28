"""Testing the test: the conformance suite must FAIL on broken backends.

A conformance suite that cannot fail is a false assurance, which is worse than
no suite at all — it converts "we have not checked" into "we have checked and
it is fine". The first version of `conformance.py` passed all three broken
backends below, because the embedded store applied a post-filter at the end of
`_search_filtered` that silently rescued a broken shard selection. This file is
what catches that class of regression.

Each broken backend models a real mistake:

* `NoFilterStore` — someone adds a "search across everything" fast path.
* `TenantOnlyStore` — tenant isolation implemented, document ACLs forgotten.
  The most common real-world version, because tenant isolation is obvious and
  per-document permissions are the part that gets deferred.
* `PostFilterStore` — the textbook implementation: retrieve top-k, then drop
  what the caller may not see. It leaks nothing, so no security assertion
  catches it; only the recall-parity check does.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from ragplatform.models import ScoredChunk
from ragplatform.store.base import SearchFilter
from ragplatform.store.conformance import assert_conformant, run_conformance
from ragplatform.store.embedded import EmbeddedVectorStore, ShardKey

pytestmark = pytest.mark.conformance


class NoFilterStore(EmbeddedVectorStore):
    """Ignores tenant and ACL entirely."""

    def _visible_shards(self, flt: SearchFilter) -> list[ShardKey]:
        return list(self._shards)


class TenantOnlyStore(EmbeddedVectorStore):
    """Isolates tenants but ignores per-document ACLs."""

    def _visible_shards(self, flt: SearchFilter) -> list[ShardKey]:
        return [key for key in self._shards if key[0] == flt.tenant_id]


class PostFilterStore(EmbeddedVectorStore):
    """Retrieve globally within the tenant, then drop unauthorised results.

    Leaks nothing. Silently destroys recall for restricted users: unauthorised
    chunks consume top-k slots and the authorised chunks beneath them are never
    returned, so a narrow-permission user gets *worse answers*, not just fewer.
    """

    def _search_filtered(
        self, query_vector: Sequence[float], flt: SearchFilter, top_k: int
    ) -> list[ScoredChunk]:
        wide = SearchFilter(
            tenant_id=flt.tenant_id,
            roles=flt.roles,
            tenant_wide=True,
            doc_ids=flt.doc_ids,
            classifications=flt.classifications,
        )
        return [
            r
            for r in super()._search_filtered(query_vector, wide, top_k)
            if flt.authorises(r.chunk)
        ]


def _factory(cls: type[EmbeddedVectorStore], tmp_path: Path):  # type: ignore[no-untyped-def]
    counter = {"n": 0}

    def make(dimensions: int) -> EmbeddedVectorStore:
        counter["n"] += 1
        return cls(tmp_path / f"{cls.__name__}-{counter['n']}.sqlite3", dimensions)

    return make


# --------------------------------------------------------------------------- #


def test_the_correct_store_is_conformant(tmp_path: Path) -> None:
    assert_conformant(_factory(EmbeddedVectorStore, tmp_path))


def test_no_filter_store_is_caught(tmp_path: Path) -> None:
    failures = run_conformance(_factory(NoFilterStore, tmp_path))
    assert failures, "a store with NO access filtering passed the conformance suite"
    assert any("LEAK" in f or "VIOLATION" in f for f in failures)


def test_tenant_only_store_is_caught(tmp_path: Path) -> None:
    """Tenant isolation without ACLs is the most common half-built version."""
    failures = run_conformance(_factory(TenantOnlyStore, tmp_path))
    assert failures, "a store ignoring document ACLs passed the conformance suite"
    assert any("ROLE LEAK" in f or "VIOLATION" in f or "MISMATCH" in f for f in failures)


def test_post_filter_store_is_caught(tmp_path: Path) -> None:
    """The important one: a post-filter leaks nothing, so only the recall-parity
    check can detect it."""
    failures = run_conformance(_factory(PostFilterStore, tmp_path))
    assert failures, "a post-filtering store passed the conformance suite"
    assert any("RECALL MISMATCH" in f for f in failures), (
        "the post-filter was caught, but not by the recall check that is supposed "
        f"to catch it. Failures were: {failures[:3]}"
    )


def test_conformance_reports_every_failure_not_just_the_first(tmp_path: Path) -> None:
    """A backend with several isolation bugs should report several, rather than
    sending the implementer round the fix-and-rerun loop once per bug."""
    failures = run_conformance(_factory(NoFilterStore, tmp_path))
    assert len(failures) > 1
