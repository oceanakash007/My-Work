"""Grouping, stance and conflict detection.

Two failure modes are being guarded against, and they pull in opposite
directions: a detector that finds no conflicts is useless, and a detector that
finds conflicts everywhere gets switched off. Both directions are tested.
"""

from __future__ import annotations

import pytest

from researchagent.consensus import ConsensusBuilder
from researchagent.models import Claim, Stance
from researchagent.settings import build_settings


def claim(source: str, text: str, confidence: float = 0.6) -> Claim:
    return Claim.make(sub_question_id="SQ1", source_id=source, text=text, quote=text, confidence=confidence)


@pytest.fixture
def builder() -> ConsensusBuilder:
    return ConsensusBuilder(build_settings("test"))


VENDOR = "We recommend a production retrieval target of 0.90 recall at k equals 10"
PRACTITIONER = (
    "We set our production retrieval target at 0.70 chain completion rather than at 0.90 recall, "
    "because a single recall number across a mixed workload hides the slice that is actually failing."
)
ARES = (
    "We find that as few as 150 human annotations are sufficient to calibrate a judge for a given domain, "
    "and that the marginal value of additional annotations falls sharply after roughly 300."
)
HUMAN = "We budget about 200 human annotations per quarter per domain to calibrate our judge."


def test_the_seeded_conflict_is_found_and_attributed(builder: ConsensusBuilder) -> None:
    groups = builder.group([claim("S1", VENDOR), claim("S2", PRACTITIONER)], "SQ1")
    disagreements = [g for g in groups if g.stance is Stance.DISAGREEMENT]
    assert disagreements, [g.topic for g in groups]
    assert {"S1", "S2"} == set(disagreements[0].source_ids)
    assert "0.90" in disagreements[0].conflict and "0.70" in disagreements[0].conflict


def test_the_seeded_corroboration_is_reported_as_consensus(builder: ConsensusBuilder) -> None:
    groups = builder.group([claim("S1", ARES), claim("S2", HUMAN)], "SQ1")
    consensus = [g for g in groups if g.stance is Stance.CONSENSUS]
    assert consensus, [(g.topic, g.stance.value, g.source_ids) for g in groups]
    assert {"S1", "S2"} == set(consensus[0].source_ids)


def test_two_annotation_budgets_are_not_a_disagreement(builder: ConsensusBuilder) -> None:
    """150 annotations and 200 per quarter are different measurements. A
    detector that calls this a conflict is a detector nobody trusts."""
    groups = builder.group([claim("S1", ARES), claim("S2", HUMAN)], "SQ1")
    assert not any(g.stance is Stance.DISAGREEMENT for g in groups)


def test_one_source_repeating_itself_is_not_corroboration(builder: ConsensusBuilder) -> None:
    groups = builder.group(
        [
            claim("S1", "Judge scores drift with model version."),
            claim("S1", "Judge scores drift with the model version."),
        ],
        "SQ1",
    )
    assert all(g.stance is not Stance.CONSENSUS for g in groups)
    assert all(g.support == 1 for g in groups)


def test_a_single_source_is_marked_uncorroborated(builder: ConsensusBuilder) -> None:
    groups = builder.group([claim("S1", VENDOR)], "SQ1")
    assert groups[0].stance is Stance.UNCORROBORATED


def test_a_qualification_is_not_a_rebuttal(builder: ConsensusBuilder) -> None:
    """An early version matched "not" and reported a disagreement whenever one
    source stated plainly what another qualified."""
    groups = builder.group(
        [
            claim("S1", "Running the full evaluation on every request is not affordable at production volume."),
            claim("S2", "Running the full evaluation on every request costs more than the requests themselves."),
        ],
        "SQ1",
    )
    assert not any(g.stance is Stance.DISAGREEMENT for g in groups)


def test_a_rebuttal_marker_makes_a_disagreement(builder: ConsensusBuilder) -> None:
    groups = builder.group(
        [
            claim("S1", "Retrieval recall is the metric most worth optimising first."),
            claim(
                "S2",
                "Recall@k is the default retrieval metric in RAG evaluation and is a poor fit for multi-hop "
                "questions, where the relevant set is not independent.",
            ),
        ],
        "SQ1",
    )
    assert any(g.stance is Stance.DISAGREEMENT for g in groups)


def test_grouping_does_not_chain_across_unrelated_propositions(builder: ConsensusBuilder) -> None:
    """Single linkage let a group about recall targets absorb an RFC about
    which metrics are mandatory. Seed linkage is what stops it."""
    groups = builder.group(
        [
            claim("S1", VENDOR, confidence=0.9),
            claim("S2", PRACTITIONER, confidence=0.8),
            claim("S3", "Inter-annotator agreement on usefulness is around 0.55.", confidence=0.7),
        ],
        "SQ1",
    )
    for group in groups:
        assert not ({"S1", "S3"} <= set(group.source_ids))


def test_grouping_is_deterministic(builder: ConsensusBuilder) -> None:
    claims = [claim("S1", VENDOR), claim("S2", PRACTITIONER), claim("S3", ARES), claim("S4", HUMAN)]
    first = [(g.topic, g.stance, tuple(g.source_ids)) for g in builder.group(claims, "SQ1")]
    second = [(g.topic, g.stance, tuple(g.source_ids)) for g in builder.group(list(reversed(claims)), "SQ1")]
    assert first == second


def test_the_topic_label_is_readable(builder: ConsensusBuilder) -> None:
    groups = builder.group([claim("S1", VENDOR), claim("S2", PRACTITIONER)], "SQ1")
    topic = groups[0].topic
    assert topic == topic.lower() or " " in topic
    assert "retriev " not in topic, "stemmed tokens must not leak into a heading"
