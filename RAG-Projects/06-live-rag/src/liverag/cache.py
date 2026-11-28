"""The staleness-aware answer cache.

An answer cache in a live system is a contradiction waiting to happen: the
whole point of the system is that the data changes, and the whole point of a
cache is to not look again. This one resolves it by making the cache entry
*carry the evidence it was built on*, so "is this still true?" is answerable
without regenerating.

The key is `(normalised question, sorted chunk ids)`. Including the chunk ids
is what makes two different questions that happened to retrieve the same
evidence cache separately, and — more importantly — it makes the entry
self-describing: the key names exactly what it depends on.

The **validity check** is where the design lives. On a lookup, the entry's
stored revisions are compared against the store's *current* revisions for the
same chunks. An entry is discarded when:

* a cited chunk's revision changed — the source text was edited;
* a cited chunk no longer exists — the document shrank or was deleted;
* the TTL expired — the backstop, not the mechanism.

Keying on chunk ids alone (a tempting simplification) caches an answer that
survives its underlying text changing, because the ids do not change when a
document is edited in place. That is the exact bug this cache exists to avoid,
and it is why `revisions` is stored.

What this cache deliberately does **not** do: serve a stale entry while
revalidating in the background. Stale-while-revalidate is the right pattern for
a CDN and the wrong one here — the value of this system is that its answers are
current, and "current, except for the first request after a change" gives that
away for a few milliseconds of latency.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict

from liverag.logging_setup import get_logger
from liverag.models import Answer, CachedAnswer, CacheOutcome, Passage
from liverag.settings import CacheSettings
from liverag.store.base import VectorStore
from liverag.telemetry import CACHE_EVENTS

log = get_logger(__name__)

_WHITESPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def normalise_question(question: str) -> str:
    """Case, punctuation and whitespace folded.

    Deliberately not stemmed or stopword-stripped: "is the rollout paused" and
    "is the rollout not paused" must not collide, and aggressive normalisation
    is how a cache starts answering a question nobody asked.
    """
    return _WHITESPACE.sub(" ", _PUNCT.sub(" ", question.lower())).strip()


def cache_key(question: str, chunk_ids: list[str]) -> str:
    material = normalise_question(question) + "\x1f" + "\x1f".join(sorted(chunk_ids))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


class AnswerCache:
    """LRU with revision-based invalidation."""

    def __init__(self, settings: CacheSettings, store: VectorStore, clock: object = None) -> None:
        self._s = settings
        self._store = store
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, CachedAnswer] = OrderedDict()
        # Insertion times live beside the entries rather than on them: the
        # model's `created_at` is a wall-clock datetime for display, and expiry
        # must use a monotonic clock so a system-clock adjustment cannot make
        # every entry immortal or instantly stale.
        self._inserted: dict[str, float] = {}
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    def _now(self) -> float:
        clock = self._clock
        return clock() if callable(clock) else time.monotonic()

    # -- lookup ---------------------------------------------------------------- #

    def get(self, question: str, passages: list[Passage]) -> tuple[Answer | None, CacheOutcome]:
        """Look up an answer for this question *and this evidence*.

        Retrieval runs before the cache is consulted, which looks backwards and
        is not. The chunk ids are part of the key, and they are also what makes
        the entry checkable — an answer cached against evidence that no longer
        exists is not a cache hit, it is a wrong answer. Retrieval is also the
        cheap half: it is one vector search, against a generation call.
        """
        if not self._s.enabled:
            return None, "miss"
        key = cache_key(question, [p.chunk.chunk_id for p in passages])
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                CACHE_EVENTS.labels(outcome="miss").inc()
                return None, "miss"

            if self._now() - self._inserted.get(key, 0.0) > self._s.ttl_seconds:
                del self._entries[key]
                self.misses += 1
                CACHE_EVENTS.labels(outcome="expired").inc()
                return None, "expired"

            current = self._store.revisions(list(entry.chunk_ids))
            if not self._still_valid(entry, current):
                del self._entries[key]
                self.invalidations += 1
                CACHE_EVENTS.labels(outcome="invalidated").inc()
                log.info("cache_invalidated", key=key, reason="underlying chunk changed or was removed")
                return None, "invalidated"

            entry.hits += 1
            self._entries.move_to_end(key)
            self.hits += 1
            CACHE_EVENTS.labels(outcome="hit").inc()
            answer = entry.answer.model_copy(update={"from_cache": True})
            return answer, "hit"

    @staticmethod
    def _still_valid(entry: CachedAnswer, current: dict[str, str]) -> bool:
        for chunk_id, revision in entry.revisions.items():
            if chunk_id not in current:
                return False  # the chunk was deleted: the document shrank or went away
            if current[chunk_id] != revision:
                return False  # edited in place — the case chunk ids alone cannot see
        return True

    # -- storing ----------------------------------------------------------------- #

    def put(self, question: str, passages: list[Passage], answer: Answer) -> str | None:
        if not self._s.enabled or not passages or answer.abstained:
            # An abstention is not cached: it usually means the data was not
            # there *yet*, and that is exactly the thing about to change.
            return None
        chunk_ids = tuple(p.chunk.chunk_id for p in passages)
        key = cache_key(question, list(chunk_ids))
        entry = CachedAnswer(
            key=key,
            answer=answer.model_copy(update={"from_cache": False}),
            chunk_ids=chunk_ids,
            doc_ids=tuple(sorted({p.chunk.doc_id for p in passages})),
            revisions={p.chunk.chunk_id: p.chunk.revision for p in passages},
        )
        with self._lock:
            self._entries[key] = entry
            self._inserted[key] = self._now()
            self._entries.move_to_end(key)
            while len(self._entries) > self._s.max_entries:
                evicted, _ = self._entries.popitem(last=False)
                self._inserted.pop(evicted, None)
        return key

    # -- invalidation ------------------------------------------------------------- #

    def invalidate_document(self, doc_id: str) -> int:
        """Drop every entry citing a document, on ingestion of a new revision.

        This is the *push* half. The revision check on lookup already catches
        everything, so this is an optimisation — but a meaningful one: it means
        the invalidation happens at write time, when nobody is waiting, rather
        than on the unlucky reader who arrives first after the change.
        """
        with self._lock:
            victims = [key for key, entry in self._entries.items() if doc_id in entry.doc_ids]
            for key in victims:
                del self._entries[key]
                self._inserted.pop(key, None)
        if victims:
            self.invalidations += len(victims)
            CACHE_EVENTS.labels(outcome="invalidated").inc(len(victims))
        return len(victims)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._inserted.clear()

    # -- stats --------------------------------------------------------------------- #

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def stats(self) -> dict[str, float | int]:
        return {
            "entries": self.size,
            "hits": self.hits,
            "misses": self.misses,
            "invalidations": self.invalidations,
            "hit_rate": round(self.hit_rate, 4),
        }
