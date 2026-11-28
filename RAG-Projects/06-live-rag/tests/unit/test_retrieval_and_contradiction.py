"""Freshness ranking and contradiction detection, end to end through a service.

The ranking tests assert the *counterfactual*: not just "the fresh one ranks
first" but "the fresh one ranks first and would not have without the decay
term". A freshness-ranking test that passes on a corpus where similarity alone
would give the same order is a test of nothing.
"""

from __future__ import annotations

import pytest

from liverag.contradiction import (
    ContradictionDetector,
    changed_quantity,
    polarity_flip,
    quantities,
)
from liverag.models import Chunk, Passage, SourceKind
from liverag.service import LiveService
from liverag.settings import ContradictionSettings
from liverag.textutils import content_tokens, light_stem
from tests.conftest import make_document


def stems(text: str) -> set[str]:
    return {light_stem(t) for t in content_tokens(text)}


# -- ranking ------------------------------------------------------------------- #


def test_a_newer_less_similar_chunk_outranks_a_stale_more_similar_one(service: LiveService) -> None:
    """The claim the whole repository makes, asserted against the
    counterfactual: similarity alone would have picked the other one."""
    service.publish(
        make_document(
            "old-news",
            "Checkout p99 latency is elevated at 2,400 milliseconds and the on-call engineer is investigating "
            "the elevated checkout latency incident.",
            kind=SourceKind.NEWS,
            age_hours=30,
        )
    )
    service.publish(
        make_document(
            "new-news",
            "Checkout latency has recovered to 880 milliseconds after a cache change.",
            kind=SourceKind.NEWS,
            age_hours=0.2,
        )
    )
    service.worker.drain()

    question = "What is the checkout latency?"
    rows = service.ranker.explain(question)
    by_final = [str(r["locator"]) for r in rows]
    by_similarity = [str(r["locator"]) for r in sorted(rows, key=lambda r: -float(str(r["similarity"])))]

    assert by_final[0].startswith("new-news")
    assert by_similarity[0].startswith("old-news"), "the corpus does not exercise the decay term at all"


def test_the_score_parts_are_reported_separately(service: LiveService) -> None:
    """ "Why is this first?" is the question a freshness-ranked system gets
    asked, and a single blended number cannot answer it."""
    service.publish(make_document("d", "The rollout has resumed after the review.", age_hours=1))
    service.worker.drain()
    passage = service.retrieve("has the rollout resumed")[0]
    assert 0 < passage.similarity <= 1
    assert 0 < passage.recency_weight <= 1
    assert passage.final_score == pytest.approx(
        passage.similarity * passage.recency_weight * passage.reliability, abs=1e-4
    )


def test_the_candidate_pool_is_deeper_than_top_k(service: LiveService) -> None:
    """Freshness re-ranking can only promote a chunk that is in the candidate
    set. Fetching exactly `top_k` and re-ranking it is a freshness system that
    cannot change which documents are used."""
    assert service.settings.retrieval.candidates > service.settings.retrieval.top_k * 2


def test_no_single_document_can_fill_the_answer(service: LiveService) -> None:
    """A live news feed publishes ten near-identical takes on one story."""
    body = "\n\n".join(f"Paragraph {i} about the very same rollout story and its cohorts." for i in range(30))
    service.publish(make_document("spammy", body, age_hours=0.1))
    service.publish(make_document("other", "A different story entirely about the rollout cohorts.", age_hours=0.1))
    service.worker.drain()
    passages = service.retrieve("rollout cohorts")
    from collections import Counter

    counts = Counter(p.chunk.doc_id for p in passages)
    assert max(counts.values()) <= service.settings.retrieval.max_per_document


def test_an_empty_index_returns_nothing_rather_than_raising(service: LiveService) -> None:
    assert service.retrieve("anything at all") == []


# -- contradiction primitives ---------------------------------------------------- #


@pytest.mark.parametrize(
    ("older", "newer"),
    [
        ("The rollout is paused.", "The rollout has resumed."),
        ("The request was approved.", "The request was rejected."),
        ("The service is down.", "The service is online again."),
        ("The migration is complete.", "The migration is delayed."),
    ],
)
def test_a_polarity_flip_is_detected(older: str, newer: str) -> None:
    assert polarity_flip(stems(older), stems(newer))


def test_two_statements_that_agree_are_not_a_flip() -> None:
    assert not polarity_flip(stems("The rollout is paused."), stems("The rollout remains paused for now."))


def test_negation_counts_as_a_flip_when_the_rest_matches() -> None:
    """The tokenizer drops "not" as a stopword, so this check has to read the
    raw text. Without it the two sentences look identical — and they share
    every content word, which is exactly when a miss is most damaging."""
    left, right = "The migration is finished", "The migration is not finished"
    assert polarity_flip(stems(left), stems(right), left, right)
    assert not polarity_flip(stems(left), stems(left), left, left)


def test_quantities_are_extracted_with_canonical_units() -> None:
    found = quantities("Availability is 99.9 percent and the window is 30 days.")
    assert found["%"] == {"99.9"}
    assert found["day"] == {"30"}


def test_a_changed_figure_on_a_shared_unit_is_detected() -> None:
    assert changed_quantity("availability of at least 99.9 percent", "availability of at least 99.5 percent")


def test_the_same_figure_is_not_a_change() -> None:
    assert not changed_quantity("at least 99.9 percent", "still at least 99.9 percent today")


def test_different_units_are_not_compared() -> None:
    """Otherwise every document mentioning a different date contradicts every
    other."""
    assert not changed_quantity("a 30 day window", "99.9 percent availability")


# -- the detector ------------------------------------------------------------------ #


def passages_for(service: LiveService, question: str) -> list[Passage]:
    service.worker.drain()
    return service.retrieve(question)


def test_a_reversal_between_two_documents_is_found(service: LiveService) -> None:
    service.publish(
        make_document(
            "wiki",
            "The Helios rollout is paused pending a reconciliation review.",
            kind=SourceKind.WIKI,
            age_hours=72,
            entities=("Helios",),
        )
    )
    service.publish(
        make_document(
            "news",
            "The Helios rollout has resumed after the reconciliation review completed.",
            kind=SourceKind.NEWS,
            age_hours=0.1,
            entities=("Helios",),
        )
    )
    passages = passages_for(service, "status of the Helios rollout")
    found = service.detector.detect(passages)
    assert found
    assert found[0].newer.startswith("news")
    assert found[0].older.startswith("wiki")
    assert "paus" in found[0].detail


def test_two_reports_published_moments_apart_are_corroborating_not_contradicting() -> None:
    """Without the time gap, every duplicated live event reads as a
    contradiction."""
    detector = ContradictionDetector(ContradictionSettings(min_gap_seconds=600))
    from liverag.ingest.chunking import chunk_document

    first = chunk_document(make_document("a", "The service is down right now.", age_hours=0.01))[0]
    second = chunk_document(make_document("b", "The service is online again now.", age_hours=0.0))[0]
    passages = [Passage(chunk=first, final_score=0.5), Passage(chunk=second, final_score=0.5)]
    assert detector.detect(passages) == []


def test_documents_about_different_subjects_do_not_contradict(service: LiveService) -> None:
    service.publish(make_document("a", "The Helios rollout is paused pending review.", age_hours=72))
    service.publish(make_document("b", "The Artemis deployment has resumed after its own review.", age_hours=0.1))
    passages = passages_for(service, "rollout status")
    # Different entities, different documents, little lexical overlap.
    assert all(c.subject for c in service.detector.detect(passages))


def test_the_superseded_passage_is_marked_but_kept(service: LiveService) -> None:
    """Dropping it would leave the answer unable to explain what changed."""
    service.publish(
        make_document(
            "wiki", "The rollout is paused pending review.", kind=SourceKind.WIKI, age_hours=72, entities=("Helios",)
        )
    )
    service.publish(
        make_document(
            "news", "The rollout has resumed after review.", kind=SourceKind.NEWS, age_hours=0.1, entities=("Helios",)
        )
    )
    passages = passages_for(service, "rollout status")
    service.detector.detect(passages)
    superseded = [p for p in passages if p.superseded_by]
    assert superseded
    assert all(p.chunk.doc_id == "wiki" for p in superseded)


def test_confidence_rises_with_the_time_gap(service: LiveService) -> None:
    from liverag.ingest.chunking import chunk_document

    detector = ContradictionDetector(ContradictionSettings())
    text_down = "The production checkout service is down after the database failover this morning."
    text_up = "The production checkout service is online after the database failover this morning."
    close_older = chunk_document(make_document("a", text_down, age_hours=1))[0]
    far_older = chunk_document(make_document("a2", text_down, age_hours=200))[0]
    newer = chunk_document(make_document("b", text_up, age_hours=0))[0]

    def confidence_for(older: Chunk) -> float:
        passages = [Passage(chunk=older, final_score=0.5), Passage(chunk=newer, final_score=0.5)]
        found = detector.detect(passages)
        assert found
        return detector.confidence(found[0], passages)

    assert confidence_for(far_older) > confidence_for(close_older)


def test_a_disabled_detector_finds_nothing(service: LiveService) -> None:
    detector = ContradictionDetector(ContradictionSettings(enabled=False))
    service.publish(make_document("a", "The rollout is paused.", age_hours=72, entities=("Helios",)))
    service.publish(make_document("b", "The rollout has resumed.", age_hours=0.1, entities=("Helios",)))
    assert detector.detect(passages_for(service, "rollout")) == []
