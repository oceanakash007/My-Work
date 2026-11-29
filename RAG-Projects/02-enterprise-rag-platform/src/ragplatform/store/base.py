"""The vector store contract, and why ACL enforcement belongs in it.

The central claim of this platform
----------------------------------
**A user must never receive a chunk their role does not authorise — not in the
context, not indirectly through a synthesised answer, not in a debug field.**

There are two places to enforce that, and only one of them is a control:

*Post-filter* — retrieve top-k, then drop unauthorised results in the
application. This is the common implementation and it is wrong in three
independent ways. It leaks through any code path that forgets the filter
(and there is always a new code path). It silently degrades recall, because
unauthorised documents consume slots in the top-k and the authorised ones
below them are never returned — a user with narrow permissions gets *worse
answers*, not just fewer. And it is a timing oracle: response latency and
result counts vary with the existence of documents the caller cannot see.

*Pre-filter* — push `tenant_id` and `acl` into the store's own filter
expression so the ANN search only ever traverses authorised vectors. Recall is
correct for that user's visible corpus, there is no application code path to
forget, and nothing about invisible documents is observable.

This module makes the pre-filter part of the **interface**, not a convention.
`VectorStore.search()` requires an `AccessScope`; there is no overload without
one. Every backend implements the filter in its own query language, and every
backend is verified by the same conformance suite in `conformance.py`, including
the adversarial cross-tenant tests.

Defence in depth
----------------
`_assert_authorised` re-checks every returned chunk in the application anyway.
That is deliberate redundancy: the pre-filter is the control, and the assertion
is the tripwire that turns a backend bug from a data breach into a loud,
logged, testable failure. It must never fire. `store_acl_violation_total` is a
page-immediately metric for exactly that reason.
"""

from __future__ import annotations

import abc
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ragplatform.logging_setup import get_logger
from ragplatform.models import AccessScope, Chunk, Role, ScoredChunk

log = get_logger(__name__)


class AclViolationError(RuntimeError):
    """A backend returned a chunk the scope does not authorise.

    This is never an expected condition. Reaching it means the pre-filter in
    some backend is broken, and the platform fails the request loudly rather
    than quietly dropping the offending row.
    """


@dataclass(frozen=True)
class SearchFilter:
    """The filter every backend must apply *inside* its own query.

    Kept as a small dataclass rather than a backend-specific string so that each
    adapter translates it once, in one place, and the translation is what the
    conformance suite exercises.
    """

    tenant_id: str
    roles: frozenset[Role]
    #: True when the caller may read every document in their tenant, so the
    #: role clause can be dropped (but NOT the tenant clause -- see AccessScope).
    tenant_wide: bool = False
    doc_ids: frozenset[str] | None = None
    classifications: frozenset[str] | None = None

    @classmethod
    def from_scope(cls, scope: AccessScope, **extra: object) -> SearchFilter:
        return cls(
            tenant_id=scope.tenant_id,
            roles=frozenset(scope.roles),
            tenant_wide=scope.is_tenant_superreader,
            **extra,  # type: ignore[arg-type]
        )

    def authorises(self, chunk: Chunk) -> bool:
        """The SECURITY predicate: tenant and ACL only.

        Deliberately separate from `narrows`. A backend must enforce this one
        structurally -- by choosing which vectors are eligible to be scored at
        all -- and must never satisfy it by discarding rows after scoring. If
        this predicate is ever applied as a post-filter, recall silently
        degrades for restricted users and the conformance suite's recall test
        is the thing that catches it.
        """
        if chunk.tenant_id != self.tenant_id:
            return False
        if self.tenant_wide:
            return True
        return bool(self.roles & chunk.acl)

    def narrows(self, chunk: Chunk) -> bool:
        """The QUERY-REFINEMENT predicate: doc_ids and classification.

        Not a security boundary. A caller asking only for `doc_ids={"x"}` is
        expressing a preference about their own authorised corpus, so applying
        it after scoring is merely suboptimal, not unsafe.
        """
        if self.doc_ids is not None and chunk.doc_id not in self.doc_ids:
            return False
        return not (
            self.classifications is not None and chunk.classification not in self.classifications
        )

    def matches(self, chunk: Chunk) -> bool:
        """Full reference semantics: authorised AND narrowed."""
        return self.authorises(chunk) and self.narrows(chunk)


class VectorStore(abc.ABC):
    """Backend interface. All implementations are ACL-enforcing by contract."""

    name: str = "abstract"

    # -- write path ---------------------------------------------------- #

    @abc.abstractmethod
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        """Insert or replace chunks. `vectors[i]` belongs to `chunks[i]`."""

    @abc.abstractmethod
    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        """Remove every chunk of a document. Returns the count removed."""

    @abc.abstractmethod
    def delete_tenant(self, tenant_id: str) -> int:
        """Remove every chunk belonging to a tenant. Used by offboarding."""

    # -- read path ----------------------------------------------------- #

    @abc.abstractmethod
    def _search_filtered(
        self, query_vector: Sequence[float], flt: SearchFilter, top_k: int
    ) -> list[ScoredChunk]:
        """Backend-native ANN search WITH the filter applied inside the query.

        Implementations must not retrieve-then-drop. If the backend cannot
        express the filter natively, it must not be used for multi-tenant data.
        """

    @abc.abstractmethod
    def count(self, tenant_id: str | None = None) -> int: ...

    @abc.abstractmethod
    def iter_chunks(self, tenant_id: str) -> Iterable[Chunk]: ...

    # -- the only public read entry point ------------------------------ #

    def search(
        self,
        query_vector: Sequence[float],
        scope: AccessScope,
        top_k: int = 5,
        doc_ids: frozenset[str] | None = None,
        classifications: frozenset[str] | None = None,
    ) -> list[ScoredChunk]:
        """Search within `scope`. There is deliberately no unscoped variant."""
        flt = SearchFilter.from_scope(scope, doc_ids=doc_ids, classifications=classifications)
        results = self._search_filtered(query_vector, flt, top_k)
        self._assert_authorised(results, scope)
        return results

    @staticmethod
    def _assert_authorised(results: Sequence[ScoredChunk], scope: AccessScope) -> None:
        """Tripwire. Must never fire; see the module docstring."""
        from ragplatform.telemetry import ACL_VIOLATIONS  # noqa: PLC0415

        for scored in results:
            chunk = scored.chunk
            if not scope.may_read(chunk.tenant_id, chunk.acl):
                ACL_VIOLATIONS.labels(tenant=scope.tenant_id).inc()
                log.error(
                    "acl_violation_backend_returned_unauthorised_chunk",
                    chunk_id=chunk.chunk_id,
                    chunk_tenant=chunk.tenant_id,
                    **scope.redacted(),
                )
                raise AclViolationError(
                    f"backend returned chunk {chunk.chunk_id!r} (tenant "
                    f"{chunk.tenant_id!r}) to a caller in tenant {scope.tenant_id!r}. "
                    "The backend's pre-filter is broken; this is a data-isolation "
                    "defect, not a retrieval bug."
                )

    # -- lifecycle ----------------------------------------------------- #

    def close(self) -> None:  # pragma: no cover - most backends need nothing
        return None

    def health(self) -> tuple[bool, str]:
        return True, f"{self.name}: ok"
