"""Milvus adapter.

The only interesting part of this file is `_expr`, which translates a
`SearchFilter` into a Milvus boolean expression passed as the `expr` argument to
`search()`. Milvus applies that expression **during** the ANN traversal, so
unauthorised vectors are never visited — that is the property the whole design
depends on, and it is why `expr` must never be reimplemented as a post-filter
over the results.

Collection layout
-----------------
One collection, partitioned by tenant. The alternative — a collection per
tenant — is discussed in ARCHITECTURE.md; briefly, per-tenant collections give
stronger physical isolation and a trivial "delete the tenant" operation, at the
cost of a hard ceiling on tenant count (Milvus collection limits) and much worse
memory behaviour with many small tenants. Partitions give most of the isolation
benefit with none of the ceiling, and `partition_name` is itself a hard filter.

ACL encoding
------------
Milvus has no set type. The ACL is stored as a `VARCHAR` in the delimited form
`|analyst|legal|` and matched with `like` predicates, which is why the delimiter
wrapping matters: without it, `like "%legal%"` would also match a hypothetical
role `paralegal`. The same encoding is used by the embedded backend so the two
are directly comparable.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ragplatform.logging_setup import get_logger
from ragplatform.models import Chunk, ScoredChunk
from ragplatform.store.base import SearchFilter, VectorStore

log = get_logger(__name__)

COLLECTION_FIELDS_DOC = """
chunk_id        VARCHAR(256)  primary key
tenant_id       VARCHAR(64)   partition key
doc_id          VARCHAR(256)
acl             VARCHAR(512)  delimited, e.g. "|analyst|legal|"
classification  VARCHAR(32)
page            INT64
chunk_index     INT64
text            VARCHAR(65535)
content_hash    VARCHAR(64)
embedding       FLOAT_VECTOR(dim)
"""


def _quote(value: str) -> str:
    """Milvus string literal. Rejects rather than escapes: every value reaching
    this function is an internal identifier constrained by a pydantic pattern,
    so a quote character means something upstream is wrong and silently
    escaping it would hide that."""
    if '"' in value or "\\" in value or "\n" in value:
        raise ValueError(f"unsafe value for a Milvus expression: {value!r}")
    return f'"{value}"'


def build_expr(flt: SearchFilter) -> str:
    """Translate a SearchFilter into a Milvus boolean expression.

    The tenant clause is always emitted, even though the partition key already
    restricts the search. Belt and braces: a future change that widens or drops
    the partition selection must not silently widen the access boundary too.
    """
    clauses = [f"tenant_id == {_quote(flt.tenant_id)}"]

    if not flt.tenant_wide:
        if not flt.roles:
            # No roles and not tenant-wide: authorised for nothing. Emit an
            # expression that cannot match rather than skipping the clause,
            # because "no filter" would mean "everything".
            return 'tenant_id == "\0none\0"'
        role_clauses = " or ".join(
            f'acl like "%|{role.value}|%"' for role in sorted(flt.roles, key=lambda r: r.value)
        )
        clauses.append(f"({role_clauses})")

    if flt.doc_ids is not None:
        if not flt.doc_ids:
            return 'tenant_id == "\0none\0"'
        ids = ", ".join(_quote(d) for d in sorted(flt.doc_ids))
        clauses.append(f"doc_id in [{ids}]")

    if flt.classifications is not None:
        if not flt.classifications:
            return 'tenant_id == "\0none\0"'
        values = ", ".join(_quote(c) for c in sorted(flt.classifications))
        clauses.append(f"classification in [{values}]")

    return " and ".join(clauses)


class MilvusVectorStore(VectorStore):
    name = "milvus"

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        collection: str = "rag_chunks",
        dimensions: int = 512,
        token: str = "",
        consistency_level: str = "Bounded",
        metric_type: str = "IP",
        index_type: str = "HNSW",
        index_params: dict[str, Any] | None = None,
        search_params: dict[str, Any] | None = None,
    ) -> None:
        try:
            from pymilvus import MilvusClient  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("pip install '.[milvus]' to use the Milvus backend") from exc

        self.collection = collection
        self.dimensions = dimensions
        # "Bounded" rather than "Strong": strong consistency serialises reads
        # behind the latest write and roughly doubles p99 on a write-heavy
        # cluster. A newly ingested document becoming searchable a second late
        # is acceptable; a query timing out is not. Tenants needing
        # read-your-writes should set Strong explicitly in their config.
        self.consistency_level = consistency_level
        self.metric_type = metric_type
        self.index_type = index_type
        self.index_params = index_params or {"M": 32, "efConstruction": 200}
        self.search_params = search_params or {"ef": 128}

        self._client = MilvusClient(uri=uri, token=token or None)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from pymilvus import DataType  # noqa: PLC0415

        if self._client.has_collection(self.collection):
            return

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=256)
        # The partition key: Milvus routes and prunes by it, so a search scoped
        # to one tenant never touches another tenant's segments.
        schema.add_field("tenant_id", DataType.VARCHAR, max_length=64, is_partition_key=True)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=256)
        schema.add_field("acl", DataType.VARCHAR, max_length=512)
        schema.add_field("classification", DataType.VARCHAR, max_length=32)
        schema.add_field("content_hash", DataType.VARCHAR, max_length=64)
        schema.add_field("page", DataType.INT64)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dimensions)

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type=self.index_type,
            metric_type=self.metric_type,
            params=self.index_params,
        )
        # Scalar indexes on the filter fields. Without these the boolean
        # expression is evaluated by brute force over the segment and the
        # "pre-filter" becomes a full scan with extra steps.
        for field in ("tenant_id", "doc_id", "acl", "classification"):
            index_params.add_index(field_name=field, index_type="INVERTED")

        self._client.create_collection(
            collection_name=self.collection, schema=schema, index_params=index_params
        )
        log.info("milvus_collection_created", collection=self.collection, dim=self.dimensions)

    # ------------------------------------------------------------------ #

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        from ragplatform.store.embedded import _encode_acl  # noqa: PLC0415

        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")
        if not chunks:
            return 0

        rows = [
            {
                "chunk_id": c.chunk_id,
                "tenant_id": c.tenant_id,
                "doc_id": c.doc_id,
                "acl": _encode_acl(c.acl),
                "classification": c.classification,
                "content_hash": c.content_hash,
                "page": c.page,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "embedding": list(v),
            }
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(collection_name=self.collection, data=rows)
        return len(rows)

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        expr = f"tenant_id == {_quote(tenant_id)} and doc_id == {_quote(doc_id)}"
        result = self._client.delete(collection_name=self.collection, filter=expr)
        return int(len(result) if isinstance(result, list) else result.get("delete_count", 0))

    def delete_tenant(self, tenant_id: str) -> int:
        expr = f"tenant_id == {_quote(tenant_id)}"
        result = self._client.delete(collection_name=self.collection, filter=expr)
        return int(len(result) if isinstance(result, list) else result.get("delete_count", 0))

    def _search_filtered(
        self, query_vector: Sequence[float], flt: SearchFilter, top_k: int
    ) -> list[ScoredChunk]:
        from ragplatform.store.embedded import _decode_acl  # noqa: PLC0415

        hits = self._client.search(
            collection_name=self.collection,
            data=[list(query_vector)],
            # THE access control boundary. Applied during traversal by Milvus.
            filter=build_expr(flt),
            limit=top_k,
            output_fields=[
                "chunk_id",
                "tenant_id",
                "doc_id",
                "acl",
                "classification",
                "content_hash",
                "page",
                "chunk_index",
                "text",
            ],
            search_params={"metric_type": self.metric_type, "params": self.search_params},
            consistency_level=self.consistency_level,
        )

        out: list[ScoredChunk] = []
        for hit in hits[0] if hits else []:
            entity = hit.get("entity", hit)
            chunk = Chunk(
                chunk_id=entity["chunk_id"],
                doc_id=entity["doc_id"],
                tenant_id=entity["tenant_id"],
                acl=_decode_acl(entity["acl"]),
                text=entity["text"],
                chunk_index=int(entity.get("chunk_index", 0)),
                page=int(entity.get("page", 1)),
                content_hash=entity.get("content_hash", ""),
                classification=entity.get("classification", "internal"),
            )
            score = float(hit.get("distance", hit.get("score", 0.0)))
            out.append(ScoredChunk(chunk=chunk, score=score, stage_scores={"cosine": score}))
        return out

    def count(self, tenant_id: str | None = None) -> int:
        expr = f"tenant_id == {_quote(tenant_id)}" if tenant_id else ""
        stats = self._client.query(
            collection_name=self.collection,
            filter=expr or "chunk_id != ''",
            output_fields=["count(*)"],
        )
        return int(stats[0]["count(*)"]) if stats else 0

    def iter_chunks(self, tenant_id: str) -> Iterable[Chunk]:
        from ragplatform.store.embedded import _decode_acl  # noqa: PLC0415

        rows = self._client.query(
            collection_name=self.collection,
            filter=f"tenant_id == {_quote(tenant_id)}",
            output_fields=[
                "chunk_id",
                "tenant_id",
                "doc_id",
                "acl",
                "classification",
                "content_hash",
                "page",
                "chunk_index",
                "text",
            ],
        )
        for row in rows:
            yield Chunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                tenant_id=row["tenant_id"],
                acl=_decode_acl(row["acl"]),
                text=row["text"],
                chunk_index=int(row.get("chunk_index", 0)),
                page=int(row.get("page", 1)),
                content_hash=row.get("content_hash", ""),
                classification=row.get("classification", "internal"),
            )

    def close(self) -> None:
        self._client.close()
