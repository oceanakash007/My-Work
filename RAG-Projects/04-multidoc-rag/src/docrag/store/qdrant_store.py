"""The Qdrant vector store, and the alias indirection that makes migration safe.

### Why every query goes through an alias

Queries never name a collection. They name an **alias** -- ``docrag`` -- and
Qdrant resolves it. That one level of indirection is the entire zero-downtime
migration story:

1. Build ``docrag_v2`` with the new embedder while ``docrag`` still points at
   ``docrag_v1``. Queries are unaffected; they do not know v2 exists.
2. Dual-write: any document ingested during the backfill goes to both, so v2
   does not fall behind v1 while it is being filled.
3. Verify v2 -- point count, a sample of queries, the eval gate.
4. Swap the alias. Qdrant's ``update_collection_aliases`` is one request that
   deletes the old binding and creates the new one atomically; there is no
   instant at which the alias points nowhere.
5. Retire v1 once the swap has been observed healthy.

The alternative -- re-embedding in place -- means a window during which the
collection holds vectors from two models. Those vectors still return results
and still look healthy; they just rank by noise. There is no alert for that,
so it has to be structurally impossible, and the alias is how.

### Collection layout

One collection, one named vector, payload-filtered. The ARCHITECTURE.md
section on sharding explains why this beats collection-per-tenant below a few
tens of millions of points, and where it stops.

Payload indexes are created on every filterable field at collection creation.
A filter on an unindexed field still works and does a full scan; at 50k points
that is invisible and at 5M it is a second per query, which is the kind of
cliff that only shows up in production.

### Local mode

``qdrant-client`` can run the engine in-process (``path=`` on disk, or
``":memory:"``), with the same API as the server. That is what the quickstart,
the tests and the load test use. It is not a server benchmark -- the numbers
in OPERATIONS.md say so -- but every call made here is the call a server
deployment makes.
"""

from __future__ import annotations

import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from docrag.embeddings.base import Embedder
from docrag.logging_setup import get_logger
from docrag.models import ChildChunk, CollectionStats, DocumentMeta, ParentChunk, SearchFilter
from docrag.resilience import CircuitBreaker, RetryPolicy, call_with_resilience
from docrag.settings import REPO_ROOT, StoreSettings

log = get_logger(__name__)

VECTOR_NAME = "text"

INDEXED_KEYWORD_FIELDS = (
    "doc_id",
    "parent_id",
    "doc_type",
    "department",
    "author",
    "counterparty",
    "duplicate_of",
    "tags",
)
INDEXED_INTEGER_FIELDS = ("year",)
INDEXED_BOOL_FIELDS = ("is_duplicate",)


def _point_id(child_id: str) -> int:
    """Stable 63-bit integer id from the content-addressed child id.

    Qdrant accepts UUIDs or unsigned integers. Deriving the integer from the
    child id (itself a hash of parent id and ordinal) keeps the point id
    stable across re-ingests, so an update overwrites rather than duplicates.
    """
    return int(child_id.split("_", 1)[1], 16) & 0x7FFF_FFFF_FFFF_FFFF


class QdrantStore:
    def __init__(self, settings: StoreSettings, client: QdrantClient | None = None) -> None:
        self._s = settings
        if client is not None:
            self._client = client
        elif settings.backend == "server":
            self._client = QdrantClient(url=settings.url, timeout=30)
        elif settings.path == ":memory:":
            self._client = QdrantClient(":memory:")
        else:
            # Resolved against the repository root, like every other
            # configured path, NOT against the current working directory.
            # Left relative, `dr` run from any other directory opened a
            # different (empty) store while still reading the repository's
            # manifest: 13 documents, 0 points, no error, and every query
            # returning nothing. Found by running the CLI from outside the
            # repository after a non-editable install.
            path = Path(settings.path)
            self._client = QdrantClient(path=str(path if path.is_absolute() else REPO_ROOT / path))
        if settings.backend == "local":
            # Local mode is exact search and ignores HNSW params and payload
            # indexes, and says so on every call. The same calls are what
            # the server needs, so they stay; the warnings do not.
            warnings.filterwarnings("ignore", message="Local mode performs exact", category=UserWarning)
            warnings.filterwarnings("ignore", message="Payload indexes have no effect", category=UserWarning)
        self._parents: dict[str, ParentChunk] = {}
        self._inflight = threading.BoundedSemaphore(settings.max_inflight_searches)
        # Search is retried under a short policy and a breaker. The REST
        # client's connection pool occasionally fails a request outright
        # under concurrency ("[Errno 9] Bad file descriptor", 2 in 1,000 at
        # 16 threads on a 52k-point server) and the next attempt succeeds;
        # that is the definition of a transient error. The breaker is for
        # the other case -- the server is gone -- where retrying every
        # query three times only makes the outage slower.
        self._policy = RetryPolicy(max_attempts=3, base_delay=0.05, max_delay=0.5)
        self._breaker = CircuitBreaker(name="qdrant", failure_threshold=10, reset_seconds=15.0)

    @property
    def client(self) -> QdrantClient:
        return self._client

    @property
    def alias(self) -> str:
        return self._s.collection_alias

    # -- collections and aliases ---------------------------------------------- #

    def create_collection(self, name: str, dim: int, embedder_fingerprint: str) -> None:
        if self._client.collection_exists(name):
            return
        self._client.create_collection(
            collection_name=name,
            vectors_config={VECTOR_NAME: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            hnsw_config=models.HnswConfigDiff(m=self._s.hnsw_m, ef_construct=self._s.hnsw_ef_construct),
            on_disk_payload=self._s.on_disk_payload,
        )
        for field_name in INDEXED_KEYWORD_FIELDS:
            self._client.create_payload_index(name, field_name, field_schema=models.PayloadSchemaType.KEYWORD)
        for field_name in INDEXED_INTEGER_FIELDS:
            self._client.create_payload_index(name, field_name, field_schema=models.PayloadSchemaType.INTEGER)
        for field_name in INDEXED_BOOL_FIELDS:
            self._client.create_payload_index(name, field_name, field_schema=models.PayloadSchemaType.BOOL)
        # The embedder fingerprint is stored ON the collection, as a sentinel
        # point's payload, so a collection can refuse vectors from a different
        # model even when the manifest is lost.
        self._client.upsert(
            name,
            points=[
                models.PointStruct(
                    id=0,
                    vector={VECTOR_NAME: [0.0] * dim},
                    payload={"_sentinel": True, "embedder": embedder_fingerprint, "dim": dim},
                )
            ],
        )
        log.info("collection_created", name=name, dim=dim, embedder=embedder_fingerprint)

    def collection_embedder(self, name: str) -> str | None:
        found = self._client.retrieve(name, ids=[0], with_payload=True, with_vectors=False)
        if not found or not found[0].payload:
            return None
        value = found[0].payload.get("embedder")
        return str(value) if value else None

    def live_collection(self) -> str | None:
        """The collection the alias currently resolves to, or None."""
        for alias in self._client.get_aliases().aliases:
            if alias.alias_name == self._s.collection_alias:
                return alias.collection_name
        return None

    def point_alias(self, collection: str) -> None:
        """Atomically re-point the alias.

        One request carrying both the delete of the old binding and the
        creation of the new one. Qdrant applies alias operations as a batch,
        so a query arriving mid-swap sees either the old collection or the new
        one, never a missing alias.
        """
        current = self.live_collection()
        operations: list[Any] = []
        if current is not None:
            operations.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=self._s.collection_alias)
                )
            )
        operations.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=collection, alias_name=self._s.collection_alias
                )
            )
        )
        self._client.update_collection_aliases(change_aliases_operations=operations)
        log.info("alias_swapped", alias=self._s.collection_alias, from_=current, to=collection)

    def delete_collection(self, name: str) -> None:
        if self._client.collection_exists(name):
            self._client.delete_collection(name)

    def collections(self) -> list[str]:
        return sorted(c.name for c in self._client.get_collections().collections)

    def _target(self, collection: str | None) -> str:
        target = collection or self.live_collection()
        if target is None:
            raise RuntimeError(f"alias {self._s.collection_alias!r} points at no collection; run `dr ingest`")
        return target

    # -- writes ---------------------------------------------------------------- #

    def upsert_children(
        self,
        children: list[ChildChunk],
        vectors: np.ndarray,
        meta_by_doc: dict[str, DocumentMeta],
        titles_by_doc: dict[str, str],
        collection: str | None = None,
    ) -> int:
        target = self._target(collection)
        if len(children) != vectors.shape[0]:
            raise ValueError("children and vectors are misaligned")
        points = [
            models.PointStruct(
                id=_point_id(child.child_id),
                vector={VECTOR_NAME: vectors[i].tolist()},
                payload=self._payload(
                    child, meta_by_doc.get(child.doc_id), titles_by_doc.get(child.doc_id, "")
                ),
            )
            for i, child in enumerate(children)
        ]
        for start in range(0, len(points), self._s.upload_batch):
            self._client.upsert(target, points=points[start : start + self._s.upload_batch])
        return len(points)

    @staticmethod
    def _payload(child: ChildChunk, meta: DocumentMeta | None, title: str) -> dict[str, Any]:
        meta = meta or DocumentMeta()
        return {
            "child_id": child.child_id,
            "parent_id": child.parent_id,
            "doc_id": child.doc_id,
            "doc_title": title,
            "ordinal": child.ordinal,
            "text": child.text,
            "token_count": child.token_count,
            "duplicate_of": child.duplicate_of or "",
            "is_duplicate": child.duplicate_of is not None,
            "duplicate_similarity": child.duplicate_similarity,
            "doc_type": meta.doc_type.value,
            "department": meta.department,
            "author": meta.author,
            "counterparty": meta.counterparty,
            "effective_date": meta.effective_date,
            "year": meta.year,
            "tags": list(meta.tags),
        }

    def register_parents(self, parents: list[ParentChunk]) -> None:
        for parent in parents:
            self._parents[parent.parent_id] = parent

    def parent(self, parent_id: str) -> ParentChunk | None:
        return self._parents.get(parent_id)

    def parents_snapshot(self) -> dict[str, ParentChunk]:
        return dict(self._parents)

    def load_parents(self, parents: dict[str, ParentChunk]) -> None:
        self._parents = dict(parents)

    def delete_document(self, doc_id: str, collection: str | None = None) -> int:
        """Delete every point for a document and return how many there were.

        Counted BEFORE deletion by a filtered count, then deleted by the same
        filter, then counted again -- the second count is the confirmation
        OPERATIONS.md asks operators to check, and returning the before-count
        lets the caller assert the after-count is zero.
        """
        target = self._target(collection)
        flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
        before = self._client.count(target, count_filter=flt, exact=True).count
        if before:
            self._client.delete(target, points_selector=models.FilterSelector(filter=flt))
        remaining = [pid for pid, p in self._parents.items() if p.doc_id == doc_id]
        for pid in remaining:
            del self._parents[pid]
        return before

    def count_document(self, doc_id: str, collection: str | None = None) -> int:
        target = self._target(collection)
        flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
        return self._client.count(target, count_filter=flt, exact=True).count

    # -- reads ----------------------------------------------------------------- #

    @staticmethod
    def build_filter(search: SearchFilter) -> models.Filter | None:
        must: list[Any] = []
        if search.doc_types:
            must.append(
                models.FieldCondition(
                    key="doc_type", match=models.MatchAny(any=[t.value for t in search.doc_types])
                )
            )
        if search.doc_ids:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=search.doc_ids)))
        if search.departments:
            must.append(
                models.FieldCondition(key="department", match=models.MatchAny(any=search.departments))
            )
        if search.counterparties:
            must.append(
                models.FieldCondition(key="counterparty", match=models.MatchAny(any=search.counterparties))
            )
        if search.authors:
            must.append(models.FieldCondition(key="author", match=models.MatchAny(any=search.authors)))
        if search.tags:
            must.append(models.FieldCondition(key="tags", match=models.MatchAny(any=search.tags)))
        if search.year_from is not None or search.year_to is not None:
            must.append(
                models.FieldCondition(
                    key="year", range=models.Range(gte=search.year_from, lte=search.year_to)
                )
            )
        if not search.include_duplicates and not search.doc_ids:
            # An unscoped search collapses duplicate families to their canonical
            # member. A search scoped to specific documents must NOT: the user
            # asked about *this* contract and its own copy of the boilerplate
            # is the right answer, canonical or not.
            must.append(models.FieldCondition(key="is_duplicate", match=models.MatchValue(value=False)))
        # The sentinel point (id 0) carries no doc_id and must never be returned.
        must_not: list[models.Condition] = [
            models.FieldCondition(key="_sentinel", match=models.MatchValue(value=True))
        ]
        return models.Filter(must=must or None, must_not=must_not)

    def search(
        self,
        vector: np.ndarray,
        limit: int,
        search: SearchFilter | None = None,
        collection: str | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        target = self._target(collection)
        # Bounded in-flight searches. Sixteen concurrent requests, each a
        # twelve-way fan-out, is 192 simultaneous searches through one HTTP
        # client -- measured: one in two hundred failed with "Bad file
        # descriptor" at that load. The semaphore queues the excess instead
        # of letting the connection pool fall over, and it is what keeps a
        # burst of comparative questions from flooding the server.
        query_filter = self.build_filter(search or SearchFilter())

        def once() -> list[tuple[dict[str, Any], float]]:
            with self._inflight:
                response = self._client.query_points(
                    target,
                    query=vector.tolist(),
                    using=VECTOR_NAME,
                    limit=limit,
                    query_filter=query_filter,
                    search_params=models.SearchParams(hnsw_ef=self._s.search_ef),
                    with_payload=True,
                )
            return [(point.payload or {}, float(point.score)) for point in response.points]

        return call_with_resilience(once, service="qdrant.search", policy=self._policy, breaker=self._breaker)

    def scroll(self, collection: str | None = None, batch: int = 1000) -> Iterator[dict[str, Any]]:
        """Every payload in the collection, for migration and verification."""
        target = self._target(collection)
        offset: Any = None
        while True:
            points, offset = self._client.scroll(
                target,
                limit=batch,
                offset=offset,
                with_payload=True,
                with_vectors=False,
                scroll_filter=models.Filter(
                    must_not=[models.FieldCondition(key="_sentinel", match=models.MatchValue(value=True))]
                ),
            )
            for point in points:
                if point.payload:
                    yield point.payload
            if offset is None:
                break

    def stats(self, collection: str | None = None) -> CollectionStats:
        target = self._target(collection)
        points = self._client.count(target, exact=True).count - 1  # minus the sentinel
        duplicates = self._client.count(
            target,
            count_filter=models.Filter(
                must=[models.FieldCondition(key="is_duplicate", match=models.MatchValue(value=True))]
            ),
            exact=True,
        ).count
        documents = len({p.doc_id for p in self._parents.values()})
        info = self._client.get_collection(target)
        params = info.config.params.vectors
        dim = params[VECTOR_NAME].size if isinstance(params, dict) else 0
        return CollectionStats(
            name=target,
            points=max(points, 0),
            documents=documents,
            duplicates=duplicates,
            embedder=self.collection_embedder(target) or "",
            dim=int(dim),
            is_live=(self.live_collection() == target),
        )

    def embed_and_check(self, embedder: Embedder, collection: str | None = None) -> None:
        """Refuse to serve a collection built with a different embedder."""
        target = self._target(collection)
        stored = self.collection_embedder(target)
        if stored and stored != embedder.fingerprint:
            raise ValueError(
                f"collection {target!r} was built with embedder {stored!r} but the configured "
                f"embedder is {embedder.fingerprint!r}. Serving one against the other returns "
                "results ranked by noise with no error. Run `dr migrate` to re-embed."
            )

    def wait(self) -> None:
        """Local mode is synchronous; the server backend may index asynchronously."""
        if self._s.backend == "server":
            time.sleep(0.05)
