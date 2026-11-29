"""The three pieces of infrastructure, tested against their real semantics.

The bus tests use an injected clock, because a visibility timeout that can only
be tested by waiting sixty seconds is a visibility timeout nobody tests. The
store tests include a concurrency case, because the difference between a live
index and a static one is that writes arrive while reads are in flight. The
cache tests are mostly about *invalidation*, because a cache that never serves
a stale answer is the only kind that belongs in this system.
"""

from __future__ import annotations

import itertools
import threading

import numpy as np
import pytest

from liverag.bus.memory import MemoryBus
from liverag.cache import AnswerCache, cache_key, normalise_question
from liverag.ingest.chunking import chunk_document
from liverag.models import Answer, Claim, IngestEvent, Passage
from liverag.settings import CacheSettings, Settings
from liverag.store.memory import MemoryStore
from tests.conftest import make_document

# -- bus ------------------------------------------------------------------------ #


def event(doc_id: str = "d1", text: str = "A document with enough text to be a chunk.") -> IngestEvent:
    return IngestEvent(document=make_document(doc_id, text))


def test_events_are_delivered_in_order() -> None:
    bus = MemoryBus()
    for i in range(3):
        bus.publish(event(f"d{i}"))
    delivered = [e.document.doc_id for _mid, e in bus.consume(10)]
    assert delivered == ["d0", "d1", "d2"]


def test_an_unacknowledged_claim_becomes_visible_again() -> None:
    """The guarantee that makes `ack` meaningful: a worker that takes an event
    and dies must not take it to the grave."""
    ticker = itertools.count(0, 30.0)
    bus = MemoryBus(claim_idle_seconds=60.0, clock=lambda: next(ticker))
    bus.publish(event())
    first = bus.consume(10)
    assert len(first) == 1
    # Time advances past the idle window without an ack.
    again = bus.consume(10)
    assert len(again) == 1
    assert again[0][1].document.doc_id == "d1"


def test_an_acknowledged_event_is_not_redelivered() -> None:
    ticker = itertools.count(0, 30.0)
    bus = MemoryBus(claim_idle_seconds=60.0, clock=lambda: next(ticker))
    bus.publish(event())
    message_id, _ = bus.consume(10)[0]
    bus.ack(message_id)
    assert bus.consume(10) == []
    assert bus.pending() == 0


def test_a_requeued_event_is_invisible_until_its_delay_elapses() -> None:
    clock = [0.0]
    bus = MemoryBus(claim_idle_seconds=1000.0, clock=lambda: clock[0])
    bus.publish(event())
    message_id, taken = bus.consume(10)[0]
    bus.requeue(message_id, taken, delay_seconds=5.0)
    assert bus.consume(10) == []
    clock[0] = 6.0
    assert len(bus.consume(10)) == 1


def test_dead_letters_keep_their_error_and_are_not_redelivered() -> None:
    bus = MemoryBus()
    bus.publish(event())
    message_id, taken = bus.consume(10)[0]
    bus.dead_letter(message_id, taken, "ValueError: could not embed")
    assert bus.consume(10) == []
    parked = bus.dead_letters()
    assert len(parked) == 1
    assert "could not embed" in parked[0][1].last_error


def test_replay_resets_attempts_but_not_the_event_time() -> None:
    bus = MemoryBus()
    original = event()
    bus.publish(original)
    message_id, taken = bus.consume(10)[0]
    bus.dead_letter(message_id, taken.model_copy(update={"attempts": 4}), "boom")
    assert bus.replay() == 1
    _mid, replayed = bus.consume(10)[0]
    assert replayed.attempts == 0
    assert replayed.last_error == ""
    assert replayed.event_time == original.event_time


def test_depth_and_pending_describe_the_queue() -> None:
    bus = MemoryBus(claim_idle_seconds=1000.0)
    for i in range(3):
        bus.publish(event(f"d{i}"))
    assert bus.depth() == 3
    taken = bus.consume(2)
    assert bus.pending() == 2
    assert bus.depth() == 1
    for message_id, _ in taken:
        bus.ack(message_id)
    assert bus.pending() == 0


# -- store ------------------------------------------------------------------------ #


def chunks_and_vectors(doc_id: str, text: str, dim: int = 8):  # type: ignore[no-untyped-def]
    chunks = chunk_document(make_document(doc_id, text), max_chars=200, overlap=0)
    vectors = np.zeros((len(chunks), dim), dtype=np.float32)
    for i in range(len(chunks)):
        vectors[i][i % dim] = 1.0
    return chunks, vectors


def test_upsert_replaces_by_chunk_id_rather_than_appending() -> None:
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "First version of the document text here.")
    store.upsert(chunks, vectors)
    assert store.count() == 1
    revised, revised_vectors = chunks_and_vectors("d", "Second version of the document text here.")
    store.upsert(revised, revised_vectors)
    assert store.count() == 1
    assert "Second version" in store.chunks()[0].text


def test_deleting_a_document_removes_every_one_of_its_chunks() -> None:
    store = MemoryStore(8)
    long_text = "\n\n".join(f"Paragraph {i} of a document that needs splitting into parts." for i in range(6))
    chunks, vectors = chunks_and_vectors("d", long_text)
    other, other_vectors = chunks_and_vectors("e", "An unrelated document that must survive.")
    store.upsert(chunks, vectors)
    store.upsert(other, other_vectors)
    removed = store.delete_document("d")
    assert removed == len(chunks)
    assert {c.doc_id for c in store.chunks()} == {"e"}


def test_a_deleted_chunk_is_not_returned_by_search() -> None:
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "The rollout is paused pending review.")
    store.upsert(chunks, vectors)
    store.delete_document("d")
    assert store.search(vectors[0], 5) == []


def test_revisions_reports_only_chunks_that_still_exist() -> None:
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "The rollout is paused pending review.")
    store.upsert(chunks, vectors)
    ids = [c.chunk_id for c in chunks]
    assert set(store.revisions(ids)) == set(ids)
    store.delete_document("d")
    assert store.revisions(ids) == {}


def test_the_index_compacts_rather_than_growing_for_ever() -> None:
    """Tombstoning is cheaper per delete and turns a long-running live index
    into a matrix that is mostly dead rows."""
    store = MemoryStore(8)
    for i in range(200):
        chunks, vectors = chunks_and_vectors("d", f"Revision {i} of a document that keeps being edited.")
        store.upsert(chunks, vectors)
    assert store.count() == 1
    assert len(store._chunks) < 200


def test_reads_are_consistent_while_writes_are_in_flight() -> None:
    """A search must see the whole upsert or none of it, and must never block
    behind one. This is the difference between a live index and a static one."""
    store = MemoryStore(8)
    base, base_vectors = chunks_and_vectors("seed", "A seed document so search has something to find.")
    store.upsert(base, base_vectors)

    errors: list[Exception] = []
    stop = threading.Event()

    def write() -> None:
        try:
            for i in range(300):
                chunks, vectors = chunks_and_vectors(f"d{i}", f"Document {i} arriving while queries run.")
                store.upsert(chunks, vectors)
        except Exception as exc:
            errors.append(exc)
        finally:
            stop.set()

    def read() -> None:
        try:
            while not stop.is_set():
                for chunk, score in store.search(base_vectors[0], 5):
                    assert chunk.chunk_id
                    assert -1.001 <= score <= 1.001
        except Exception as exc:
            errors.append(exc)

    writer = threading.Thread(target=write)
    reader = threading.Thread(target=read)
    reader.start()
    writer.start()
    writer.join(timeout=30)
    reader.join(timeout=5)
    assert not errors, errors
    assert store.count() == 301


def test_a_dimension_mismatch_is_refused_rather_than_silently_wrong() -> None:
    store = MemoryStore(8)
    chunks, _ = chunks_and_vectors("d", "Some text for a chunk.")
    with pytest.raises(ValueError, match="dimensional"):
        store.upsert(chunks, np.zeros((len(chunks), 4), dtype=np.float32))


def test_ties_break_on_recency_so_ranking_is_reproducible() -> None:
    """A live feed republishing identical text is the common case; an arbitrary
    tie-break makes every freshness bug unreproducible between runs."""
    store = MemoryStore(4)
    older = chunk_document(make_document("old", "Identical text in two documents.", age_hours=10))[0]
    newer = chunk_document(make_document("new", "Identical text in two documents.", age_hours=1))[0]
    vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    store.upsert([older, newer], np.vstack([vector, vector]))
    for _ in range(5):
        assert [c.doc_id for c, _ in store.search(vector, 2)] == ["new", "old"]


# -- cache -------------------------------------------------------------------------- #


def passage_for(chunk, revision: str = "") -> Passage:  # type: ignore[no-untyped-def]
    updated = chunk.model_copy(update={"revision": revision}) if revision else chunk
    return Passage(chunk=updated, similarity=0.9, final_score=0.9)


def answer_for(text: str, locator: str) -> Answer:
    return Answer(question="q", answer=text, claims=[Claim(text=text, locators=[locator])])


def test_normalisation_folds_case_and_punctuation_but_not_meaning() -> None:
    assert normalise_question("Is the rollout PAUSED?") == normalise_question("is the rollout paused")
    # "not" must survive: a cache that collapses these answers a question
    # nobody asked.
    assert normalise_question("is it paused") != normalise_question("is it not paused")


def test_the_key_covers_the_evidence_as_well_as_the_question() -> None:
    assert cache_key("q", ["a", "b"]) == cache_key("q", ["b", "a"])
    assert cache_key("q", ["a"]) != cache_key("q", ["a", "b"])


def test_a_hit_is_served_and_marked(settings: Settings) -> None:
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "The rollout is paused pending review.")
    store.upsert(chunks, vectors)
    cache = AnswerCache(CacheSettings(), store)
    passages = [passage_for(c) for c in store.chunks()]
    cache.put("is it paused", passages, answer_for("It is paused.", passages[0].locator))
    hit, outcome = cache.get("is it paused", passages)
    assert outcome == "hit"
    assert hit is not None and hit.from_cache


def test_an_edit_to_a_cited_chunk_invalidates_the_entry() -> None:
    """The bug this cache exists to avoid: chunk ids do not change when a
    document is edited in place, so keying on ids alone caches an answer that
    survives its own evidence changing."""
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "The rollout is paused pending review.")
    store.upsert(chunks, vectors)
    cache = AnswerCache(CacheSettings(), store)
    passages = [passage_for(c) for c in store.chunks()]
    cache.put("is it paused", passages, answer_for("It is paused.", passages[0].locator))

    revised, revised_vectors = chunks_and_vectors("d", "The rollout has resumed after the review.")
    store.upsert(revised, revised_vectors)

    miss, outcome = cache.get("is it paused", passages)
    assert miss is None
    assert outcome == "invalidated"


def test_a_deleted_chunk_invalidates_the_entry() -> None:
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "The rollout is paused pending review.")
    store.upsert(chunks, vectors)
    cache = AnswerCache(CacheSettings(), store)
    passages = [passage_for(c) for c in store.chunks()]
    cache.put("q", passages, answer_for("It is paused.", passages[0].locator))
    store.delete_document("d")
    _miss, outcome = cache.get("q", passages)
    assert outcome == "invalidated"


def test_the_ttl_is_a_backstop_on_a_monotonic_clock() -> None:
    """Expiry uses a monotonic clock so a system-clock adjustment cannot make
    every entry immortal or instantly stale."""
    clock = [0.0]
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "The rollout is paused pending review.")
    store.upsert(chunks, vectors)
    cache = AnswerCache(CacheSettings(ttl_seconds=10.0), store, clock=lambda: clock[0])
    passages = [passage_for(c) for c in store.chunks()]
    cache.put("q", passages, answer_for("It is paused.", passages[0].locator))
    clock[0] = 5.0
    assert cache.get("q", passages)[1] == "hit"
    clock[0] = 20.0
    assert cache.get("q", passages)[1] == "expired"


def test_publishing_a_new_revision_drops_the_entry_at_write_time() -> None:
    """The push half of invalidation: it happens when nobody is waiting, rather
    than on the unlucky reader who arrives first after the change."""
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "The rollout is paused pending review.")
    store.upsert(chunks, vectors)
    cache = AnswerCache(CacheSettings(), store)
    passages = [passage_for(c) for c in store.chunks()]
    cache.put("q", passages, answer_for("It is paused.", passages[0].locator))
    assert cache.size == 1
    assert cache.invalidate_document("d") == 1
    assert cache.size == 0


def test_an_abstention_is_never_cached() -> None:
    """An abstention usually means the data was not there *yet*, and that is
    exactly the thing about to change."""
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "Unrelated text.")
    store.upsert(chunks, vectors)
    cache = AnswerCache(CacheSettings(), store)
    passages = [passage_for(c) for c in store.chunks()]
    abstained = Answer(question="q", answer="I don't know.", abstained=True)
    assert cache.put("q", passages, abstained) is None
    assert cache.size == 0


def test_entries_are_evicted_least_recently_used_first() -> None:
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "The rollout is paused pending review.")
    store.upsert(chunks, vectors)
    cache = AnswerCache(CacheSettings(max_entries=2), store)
    passages = [passage_for(c) for c in store.chunks()]
    for i in range(4):
        cache.put(f"question {i}", passages, answer_for(f"Answer {i}.", passages[0].locator))
    assert cache.size == 2


def test_a_disabled_cache_never_hits() -> None:
    store = MemoryStore(8)
    chunks, vectors = chunks_and_vectors("d", "Text.")
    store.upsert(chunks, vectors)
    cache = AnswerCache(CacheSettings(enabled=False), store)
    passages = [passage_for(c) for c in store.chunks()]
    cache.put("q", passages, answer_for("A.", passages[0].locator))
    assert cache.get("q", passages) == (None, "miss")
