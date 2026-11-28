"""Elasticsearch adapter.

Chosen for deployments that already run Elasticsearch for logs or search — the
operational cost of a second data system is usually the real reason a platform
team picks this over Milvus, and that is a legitimate reason.

The ACL pre-filter here is a `filter` clause inside the kNN query, not a
post-processing step on the hits. Elasticsearch applies `knn.filter` *during*
the approximate search (pre-filtering), so unauthorised vectors are never
traversed. That distinction matters: putting the same terms in a surrounding
`bool.filter` around the kNN clause would post-filter instead, silently reducing
recall for restricted users — exactly the failure the conformance suite's
recall-parity check exists to detect.

Mapping notes
-------------
`acl` is a `keyword` array rather than the delimited VARCHAR the Milvus adapter
uses, because Elasticsearch has a real terms query. `terms` on a keyword array
is an exact set-intersection test, so there is no prefix-collision hazard and no
need for delimiter wrapping.

`dense_vector` uses `similarity: dot_product`, matching the normalised vectors
every provider in this platform emits.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ragplatform.logging_setup import get_logger
from ragplatform.models import Chunk, Role, ScoredChunk
from ragplatform.store.base import SearchFilter, VectorStore

log = get_logger(__name__)


def build_filter(flt: SearchFilter) -> list[dict[str, Any]]:
    """Translate a SearchFilter into Elasticsearch filter clauses.

    Returned as a list to be placed inside `knn.filter`, where Elasticsearch
    applies it during graph traversal.
    """
    clauses: list[dict[str, Any]] = [{"term": {"tenant_id": flt.tenant_id}}]

    if not flt.tenant_wide:
        if not flt.roles:
            # Authorised for nothing. Emit a clause that cannot match rather
            # than omitting it, because "no filter" means "everything".
            return [{"term": {"tenant_id": "\0none\0"}}]
        clauses.append({"terms": {"acl": sorted(r.value for r in flt.roles)}})

    if flt.doc_ids is not None:
        if not flt.doc_ids:
            return [{"term": {"tenant_id": "\0none\0"}}]
        clauses.append({"terms": {"doc_id": sorted(flt.doc_ids)}})

    if flt.classifications is not None:
        if not flt.classifications:
            return [{"term": {"tenant_id": "\0none\0"}}]
        clauses.append({"terms": {"classification": sorted(flt.classifications)}})

    return clauses


class ElasticVectorStore(VectorStore):
    name = "elasticsearch"

    def __init__(
        self,
        uri: str = "http://localhost:9200",
        index: str = "rag-chunks",
        dimensions: int = 512,
        api_key: str | None = None,
        num_candidates_multiplier: int = 10,
    ) -> None:
        try:
            from elasticsearch import Elasticsearch  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("pip install '.[elastic]' to use the Elasticsearch backend") from exc

        self.index = index
        self.dimensions = dimensions
        # `num_candidates` controls the HNSW recall/latency trade-off. 10x k is
        # the Elastic guidance; too low and the pre-filter plus a small
        # candidate pool can return fewer results than exist.
        self.num_candidates_multiplier = num_candidates_multiplier
        self._client = Elasticsearch(uri, api_key=api_key) if api_key else Elasticsearch(uri)
        self._ensure_index()

    def _ensure_index(self) -> None:
        if self._client.indices.exists(index=self.index):
            return
        self._client.indices.create(
            index=self.index,
            mappings={
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "tenant_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "acl": {"type": "keyword"},
                    "classification": {"type": "keyword"},
                    "content_hash": {"type": "keyword"},
                    "page": {"type": "integer"},
                    "chunk_index": {"type": "integer"},
                    "text": {"type": "text"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": self.dimensions,
                        "index": True,
                        "similarity": "dot_product",
                    },
                }
            },
        )
        log.info("elastic_index_created", index=self.index, dims=self.dimensions)

    # ------------------------------------------------------------------ #

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        from elasticsearch.helpers import bulk  # noqa: PLC0415

        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")
        if not chunks:
            return 0

        actions = [
            {
                "_op_type": "index",
                "_index": self.index,
                "_id": chunk.chunk_id,
                "_source": {
                    "chunk_id": chunk.chunk_id,
                    "tenant_id": chunk.tenant_id,
                    "doc_id": chunk.doc_id,
                    "acl": sorted(r.value for r in chunk.acl),
                    "classification": chunk.classification,
                    "content_hash": chunk.content_hash,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "embedding": list(vector),
                },
            }
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        bulk(self._client, actions, refresh=True)
        return len(actions)

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        result = self._client.delete_by_query(
            index=self.index,
            query={
                "bool": {
                    "filter": [
                        {"term": {"tenant_id": tenant_id}},
                        {"term": {"doc_id": doc_id}},
                    ]
                }
            },
            refresh=True,
        )
        return int(result.get("deleted", 0))

    def delete_tenant(self, tenant_id: str) -> int:
        result = self._client.delete_by_query(
            index=self.index,
            query={"bool": {"filter": [{"term": {"tenant_id": tenant_id}}]}},
            refresh=True,
        )
        return int(result.get("deleted", 0))

    # ------------------------------------------------------------------ #

    def _search_filtered(
        self, query_vector: Sequence[float], flt: SearchFilter, top_k: int
    ) -> list[ScoredChunk]:
        response = self._client.search(
            index=self.index,
            knn={
                "field": "embedding",
                "query_vector": list(query_vector),
                "k": top_k,
                "num_candidates": max(top_k * self.num_candidates_multiplier, 50),
                # THE access boundary. Inside `knn`, so Elasticsearch applies it
                # during traversal rather than to the hits afterwards.
                "filter": {"bool": {"filter": build_filter(flt)}},
            },
            size=top_k,
            _source=[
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

        out: list[ScoredChunk] = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            chunk = Chunk(
                chunk_id=source["chunk_id"],
                doc_id=source["doc_id"],
                tenant_id=source["tenant_id"],
                acl=frozenset(Role(r) for r in source["acl"]),
                text=source["text"],
                chunk_index=int(source.get("chunk_index", 0)),
                page=int(source.get("page", 1)),
                content_hash=source.get("content_hash", ""),
                classification=source.get("classification", "internal"),
            )
            # Elasticsearch returns dot_product scores shifted into a positive
            # range; undo the shift so scores are comparable with other backends.
            score = float(hit["_score"]) * 2.0 - 1.0
            out.append(ScoredChunk(chunk=chunk, score=score, stage_scores={"cosine": score}))
        return out

    def count(self, tenant_id: str | None = None) -> int:
        query = (
            {"bool": {"filter": [{"term": {"tenant_id": tenant_id}}]}}
            if tenant_id
            else {"match_all": {}}
        )
        return int(self._client.count(index=self.index, query=query)["count"])

    def iter_chunks(self, tenant_id: str) -> Iterable[Chunk]:
        from elasticsearch.helpers import scan  # noqa: PLC0415

        for hit in scan(
            self._client,
            index=self.index,
            query={"query": {"bool": {"filter": [{"term": {"tenant_id": tenant_id}}]}}},
        ):
            source = hit["_source"]
            yield Chunk(
                chunk_id=source["chunk_id"],
                doc_id=source["doc_id"],
                tenant_id=source["tenant_id"],
                acl=frozenset(Role(r) for r in source["acl"]),
                text=source["text"],
                chunk_index=int(source.get("chunk_index", 0)),
                page=int(source.get("page", 1)),
                content_hash=source.get("content_hash", ""),
                classification=source.get("classification", "internal"),
            )

    def close(self) -> None:
        self._client.close()
