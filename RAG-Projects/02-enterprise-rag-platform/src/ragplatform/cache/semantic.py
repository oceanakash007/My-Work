"""Semantic response cache.

The cache key is the interesting design decision
------------------------------------------------
A naive key is `hash(query_text)`. It misses "what is the notice period?" vs
"what's the notice period" and produces hit rates in the low single digits on
real traffic. A purely semantic key — nearest cached query above a similarity
threshold — catches paraphrases but is unsafe on its own for two reasons.

**Tenancy.** Two tenants asking the same question must never share an entry.
The tenant is therefore part of the key *namespace*, not a field to check after
lookup: entries live in per-tenant buckets and a lookup cannot see another
tenant's bucket at all.

**Authorisation.** Two users in the *same* tenant asking the same question may
be authorised for different documents, and must get different answers. So the
key includes a **role-set fingerprint**. Without it the cache becomes a
privilege-escalation channel: an HR user's answer served to a reader is an ACL
bypass that no amount of pre-filtering in the vector store prevents, because
retrieval never ran.

So the key is:

    (tenant_id, role_fingerprint) -> bucket
    within a bucket: nearest cached query embedding above `similarity_threshold`

and each entry additionally records the `chunk_set_hash` of the evidence that
produced it, which drives invalidation.

Invalidation
------------
TTL alone is wrong for a corpus that changes: a policy document is updated and
the cache keeps answering from the old one until the TTL expires. Each entry
stores the sorted hash of its citing chunk ids, and `invalidate_document`
(called by ingest and delete) drops every entry whose evidence included a chunk
from that document. TTL remains as the backstop for everything that changes for
reasons the platform cannot observe.

Entries are also invalidated when a tenant's policy changes, because the policy
affects PII handling and context budget, which affect the answer.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ragplatform.logging_setup import get_logger
from ragplatform.models import AccessScope, Answer, Role
from ragplatform.telemetry import CACHE_EVENTS, CACHE_SIZE

log = get_logger(__name__)


def role_fingerprint(roles: frozenset[Role] | set[Role]) -> str:
    """A stable id for an exact role set.

    Exact, not subset-based. A reader's cached answer is *not* reusable for a
    reader+legal user even though their permissions are a superset, because the
    legal user should have received more evidence. Reusing it would silently
    under-answer the more privileged user -- a quieter bug than a leak, and
    harder to notice.
    """
    joined = "|".join(sorted(r.value for r in roles))
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def chunk_set_hash(chunk_ids: Sequence[str]) -> str:
    return hashlib.sha256("|".join(sorted(chunk_ids)).encode()).hexdigest()[:16]


def normalise_query(query: str) -> str:
    return " ".join(query.lower().split())


@dataclass
class CacheEntry:
    query: str
    normalised: str
    vector: np.ndarray
    answer: Answer
    chunk_ids: tuple[str, ...]
    chunk_set_hash: str
    doc_ids: frozenset[str]
    created_at: float
    ttl: float
    hits: int = 0

    @property
    def expired(self) -> bool:
        return self.ttl > 0 and (time.monotonic() - self.created_at) > self.ttl

    @property
    def age_seconds(self) -> float:
        return time.monotonic() - self.created_at


@dataclass
class BucketStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    invalidations: int = 0


class SemanticCache:
    """In-process semantic cache, partitioned by (tenant, role fingerprint).

    In-process means per-replica: three replicas have three caches and a lower
    aggregate hit rate. The interface is deliberately narrow (`get`, `put`,
    `invalidate_*`) so a Redis-backed implementation can replace it without
    touching callers; OPERATIONS.md covers when that becomes necessary.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.94,
        max_entries_per_bucket: int = 256,
        default_ttl: float = 900.0,
    ) -> None:
        # 0.94 is high on purpose. Cache poisoning here is not an attack, it is
        # a paraphrase that is close in embedding space but different in intent
        # -- "can I terminate early?" vs "can they terminate early?" sit around
        # 0.90 in most embedding spaces and have opposite answers. Below ~0.92
        # you start serving confidently wrong cached answers, which is far worse
        # than a cache miss.
        self.similarity_threshold = similarity_threshold
        self.max_entries_per_bucket = max_entries_per_bucket
        self.default_ttl = default_ttl

        self._buckets: dict[tuple[str, str], list[CacheEntry]] = {}
        self._stats: dict[str, BucketStats] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #

    def _bucket_key(self, scope: AccessScope) -> tuple[str, str]:
        return (scope.tenant_id, role_fingerprint(scope.roles))

    def _stats_for(self, tenant_id: str) -> BucketStats:
        return self._stats.setdefault(tenant_id, BucketStats())

    def _total_entries(self) -> int:
        return sum(len(entries) for entries in self._buckets.values())

    # ------------------------------------------------------------------ #

    def get(self, scope: AccessScope, query: str, query_vector: Sequence[float]) -> Answer | None:
        key = self._bucket_key(scope)
        stats = self._stats_for(scope.tenant_id)

        with self._lock:
            entries = self._buckets.get(key)
            if not entries:
                stats.misses += 1
                CACHE_EVENTS.labels(tenant=scope.tenant_id, event="miss").inc()
                return None

            live = [e for e in entries if not e.expired]
            if len(live) != len(entries):
                stats.evictions += len(entries) - len(live)
                self._buckets[key] = live
            if not live:
                stats.misses += 1
                CACHE_EVENTS.labels(tenant=scope.tenant_id, event="miss").inc()
                return None

            normalised = normalise_query(query)
            # Exact normalised match short-circuits the vector comparison.
            for entry in live:
                if entry.normalised == normalised:
                    entry.hits += 1
                    stats.hits += 1
                    CACHE_EVENTS.labels(tenant=scope.tenant_id, event="hit_exact").inc()
                    return self._served(entry, scope, "exact")

            query_array = np.asarray(query_vector, dtype=np.float32)
            matrix = np.vstack([e.vector for e in live])
            sims = matrix @ query_array
            best = int(np.argmax(sims))
            if float(sims[best]) >= self.similarity_threshold:
                entry = live[best]
                entry.hits += 1
                stats.hits += 1
                CACHE_EVENTS.labels(tenant=scope.tenant_id, event="hit_semantic").inc()
                log.info(
                    "cache_hit_semantic",
                    tenant_id=scope.tenant_id,
                    similarity=round(float(sims[best]), 4),
                    cached_query=entry.query[:80],
                    age_s=round(entry.age_seconds, 1),
                )
                return self._served(entry, scope, "semantic")

            stats.misses += 1
            CACHE_EVENTS.labels(tenant=scope.tenant_id, event="miss").inc()
            return None

    @staticmethod
    def _served(entry: CacheEntry, scope: AccessScope, kind: str) -> Answer:
        """Return a copy stamped with THIS request's identity.

        Never hand back the stored object: the caller's request_id and the
        cache-hit marker must reflect this request, and a mutable shared answer
        would let one request's post-processing corrupt a later one's.
        """
        answer = entry.answer.model_copy(deep=True)
        answer.request_id = scope.request_id
        answer.diagnostics.cache = "hit"
        answer.diagnostics.latency_ms = {"cache_ms": 0.0}
        answer.diagnostics.degraded = [d for d in answer.diagnostics.degraded if d != "cache"]
        answer.diagnostics.llm_provider = f"cache:{kind}"
        return answer

    # ------------------------------------------------------------------ #

    def put(
        self,
        scope: AccessScope,
        query: str,
        query_vector: Sequence[float],
        answer: Answer,
        chunk_ids: Sequence[str],
        ttl: float | None = None,
    ) -> None:
        """Store an answer. Abstentions and degraded answers are NOT cached.

        Caching an abstention freezes a temporary gap in the corpus into a
        15-minute wrong answer: the document is ingested a minute later and the
        system keeps saying it does not know. Caching a degraded answer (served
        while a provider was down) is worse -- it outlives the outage.
        """
        if answer.abstained:
            CACHE_EVENTS.labels(tenant=scope.tenant_id, event="skip_abstained").inc()
            return
        if answer.diagnostics.degraded:
            CACHE_EVENTS.labels(tenant=scope.tenant_id, event="skip_degraded").inc()
            return

        key = self._bucket_key(scope)
        entry = CacheEntry(
            query=query,
            normalised=normalise_query(query),
            vector=np.asarray(query_vector, dtype=np.float32),
            answer=answer.model_copy(deep=True),
            chunk_ids=tuple(chunk_ids),
            chunk_set_hash=chunk_set_hash(chunk_ids),
            doc_ids=frozenset(c.doc_id for c in answer.citations),
            created_at=time.monotonic(),
            ttl=self.default_ttl if ttl is None else ttl,
        )

        with self._lock:
            bucket = self._buckets.setdefault(key, [])
            bucket[:] = [e for e in bucket if e.normalised != entry.normalised]
            bucket.append(entry)
            if len(bucket) > self.max_entries_per_bucket:
                # Evict least-recently-created-and-least-used first.
                bucket.sort(key=lambda e: (e.hits, -e.created_at))
                dropped = len(bucket) - self.max_entries_per_bucket
                del bucket[:dropped]
                self._stats_for(scope.tenant_id).evictions += dropped
            CACHE_SIZE.set(self._total_entries())

    # ------------------------------------------------------------------ #
    # Invalidation
    # ------------------------------------------------------------------ #

    def invalidate_document(self, tenant_id: str, doc_id: str) -> int:
        """Drop every entry whose evidence included this document."""
        dropped = 0
        with self._lock:
            for (bucket_tenant, _fingerprint), entries in list(self._buckets.items()):
                if bucket_tenant != tenant_id:
                    continue
                keep = [e for e in entries if doc_id not in e.doc_ids]
                dropped += len(entries) - len(keep)
                self._buckets[(bucket_tenant, _fingerprint)] = keep
            if dropped:
                self._stats_for(tenant_id).invalidations += dropped
                CACHE_EVENTS.labels(tenant=tenant_id, event="invalidated").inc(dropped)
                CACHE_SIZE.set(self._total_entries())
        log.info("cache_invalidated_document", tenant_id=tenant_id, doc_id=doc_id, entries=dropped)
        return dropped

    def invalidate_chunks(self, tenant_id: str, chunk_ids: Sequence[str]) -> int:
        """Finer-grained variant, for a partial document update."""
        targets = set(chunk_ids)
        dropped = 0
        with self._lock:
            for key, entries in list(self._buckets.items()):
                if key[0] != tenant_id:
                    continue
                keep = [e for e in entries if not targets & set(e.chunk_ids)]
                dropped += len(entries) - len(keep)
                self._buckets[key] = keep
            if dropped:
                self._stats_for(tenant_id).invalidations += dropped
                CACHE_SIZE.set(self._total_entries())
        return dropped

    def invalidate_tenant(self, tenant_id: str) -> int:
        """Used on policy change and on offboarding."""
        dropped = 0
        with self._lock:
            for key in [k for k in self._buckets if k[0] == tenant_id]:
                dropped += len(self._buckets.pop(key, []))
            if dropped:
                self._stats_for(tenant_id).invalidations += dropped
                CACHE_SIZE.set(self._total_entries())
        log.info("cache_invalidated_tenant", tenant_id=tenant_id, entries=dropped)
        return dropped

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._stats.clear()
            CACHE_SIZE.set(0)

    # ------------------------------------------------------------------ #

    def stats(self, tenant_id: str | None = None) -> dict[str, float | int]:
        with self._lock:
            if tenant_id is not None:
                stats = self._stats_for(tenant_id)
                total = stats.hits + stats.misses
                return {
                    "hits": stats.hits,
                    "misses": stats.misses,
                    "hit_rate": round(stats.hits / total, 4) if total else 0.0,
                    "evictions": stats.evictions,
                    "invalidations": stats.invalidations,
                    "entries": sum(len(v) for k, v in self._buckets.items() if k[0] == tenant_id),
                }
            hits = sum(s.hits for s in self._stats.values())
            misses = sum(s.misses for s in self._stats.values())
            total = hits + misses
            return {
                "hits": hits,
                "misses": misses,
                "hit_rate": round(hits / total, 4) if total else 0.0,
                "buckets": len(self._buckets),
                "entries": self._total_entries(),
            }
