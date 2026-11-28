"""Testing the graders — against inputs built to make them say no.

A judge that has never returned zero has never been tested. These are the
decisions the entire control flow hangs on: whether to rewrite, whether to
leave the corpus, whether to regenerate, whether to refuse. If the document
grader says "relevant" to everything, the corrective branches are unreachable
and the agent silently becomes a one-shot RAG chain that scores well on every
text metric.
"""

from __future__ import annotations

import pytest

from lcagent.agent.state import Turn
from lcagent.eval import judges
from lcagent.llm.structured import grade_answer, grade_document, rare_terms

CONTEXT = (
    "[pricing > Retention pricing] Retention beyond the included 15 days is billed at $0.03 per GB "
    "per month, charged on the compressed stored size."
)


# -- document relevance ------------------------------------------------------------ #


def test_a_relevant_document_is_graded_relevant() -> None:
    grade = grade_document("What does retention cost per GB per month?", CONTEXT)
    assert grade.relevant
    assert grade.score > 0.5


def test_an_off_topic_document_is_graded_irrelevant() -> None:
    """The half that matters. Without it nothing ever reaches the CRAG branch."""
    grade = grade_document(
        "What is a SOC 2 Type II report?",
        "Premium support is 12% of platform spend with a $2,000 monthly minimum.",
    )
    assert not grade.relevant
    assert grade.reason == "off topic"


def test_an_exact_rare_term_is_enough_on_its_own() -> None:
    """Low term coverage, one exact rare match, and it still counts.

    The question below shares one token with the document out of eight, which
    is far under the coverage floor -- and that one token is `413`. Coverage
    alone would discard the only paragraph that answers it. This is why the
    rule is "coverage OR an exact rare-term hit" rather than coverage alone.
    """
    grade = grade_document(
        "Which ingest collector endpoints return 413 for oversized payload batches?",
        "Requests over the documented size are rejected with HTTP 413.",
    )
    assert grade.score < 0.34
    assert grade.relevant
    assert grade.reason == "exact match on a rare term"


def test_a_bare_small_number_is_not_a_rare_term() -> None:
    """`2` matched `12%` and `$2,000` and made every document relevant.

    This is the concrete bug the rule exists for: "What is a SOC 2 Type II
    report?" was answered from the support-tiers paragraph, confidently and
    with a citation, because the digit 2 appeared in it.
    """
    assert rare_terms({"2"}) == set()
    assert rare_terms({"413", "50,000", "0.18"}) == {"413", "50,000", "0.18"}
    assert rare_terms({"ii", "soc"}) == set()


# -- answer groundedness ------------------------------------------------------------ #


def test_a_grounded_answer_scores_one() -> None:
    grade = grade_answer(
        "What does retention cost?",
        "Retention beyond the included 15 days is billed at $0.03 per GB per month.",
        CONTEXT,
    )
    assert grade.grounded
    assert grade.groundedness == 1.0


def test_a_fabricated_sentence_is_caught() -> None:
    """One invented claim spliced into an otherwise correct answer."""
    grade = grade_answer(
        "What does retention cost?",
        "Retention is billed at $0.03 per GB per month. Enterprise customers receive a 40% discount "
        "negotiated annually with their account director.",
        CONTEXT,
    )
    assert not grade.grounded
    assert grade.groundedness < 1.0
    assert any("40%" in sentence for sentence in grade.unsupported)


def test_a_wholly_invented_answer_scores_zero() -> None:
    grade = grade_answer(
        "What does retention cost?",
        "Retention is free for the first three years under the legacy agreement signed in 2019.",
        CONTEXT,
    )
    assert grade.groundedness == 0.0


def test_a_refusal_is_grounded_by_construction() -> None:
    """A refusal asserts nothing, so nothing can contradict it.

    Scoring refusals as unfaithful would teach the graph to stop refusing,
    which is the opposite of what is wanted.
    """
    grade = grade_answer("anything", "The indexed documentation does not cover this question.", "")
    assert grade.grounded


def test_an_off_topic_but_grounded_answer_is_flagged() -> None:
    """The failure regeneration cannot fix: right text, wrong question.

    This is what routes to `web_search` rather than to another generation.
    """
    grade = grade_answer(
        "What is a SOC 2 Type II report?",
        "Retention beyond the included 15 days is billed at $0.03 per GB per month.",
        CONTEXT,
    )
    assert grade.grounded
    assert not grade.addresses_question


def test_an_empty_answer_is_not_grounded() -> None:
    grade = grade_answer("q", "   ", CONTEXT)
    assert not grade.grounded
    assert not grade.addresses_question


# -- the eval judges ----------------------------------------------------------------- #


def turn(**kwargs: object) -> Turn:
    base: dict[str, object] = {
        "question": "What does retention cost?",
        "answer": "Retention is billed at $0.03 per GB per month.",
        "citations": ["[pricing > Retention pricing]"],
        "outcome": "answered",
    }
    return Turn(**{**base, **kwargs})


def test_answer_accuracy_fails_on_a_wrong_number() -> None:
    assert judges.judge_answer_accuracy(turn(answer="It is $0.30 per GB."), ["$0.03"]).score == 0.0


def test_faithfulness_fails_on_an_unsupported_claim() -> None:
    verdict = judges.judge_faithfulness(turn(answer="Retention is free for nonprofits."), CONTEXT)
    assert verdict.score == 0.0


def test_context_recall_fails_when_the_answering_document_was_not_retrieved() -> None:
    verdict = judges.judge_context_recall(turn(citations=["[limits > Query limits]"]), ["pricing"])
    assert verdict.score == 0.0


@pytest.mark.parametrize(
    ("expect_route", "kwargs", "expected"),
    [
        ("direct", {}, 1.0),
        ("direct", {"rewrites": 1}, 0.0),
        ("web", {"used_web": True}, 1.0),
        ("web", {}, 0.0),
        ("refuse", {"outcome": "refused"}, 1.0),
        ("refuse", {}, 0.0),
        ("tool", {"tools_used": ["calculator"]}, 1.0),
        ("tool", {"tools_used": ["web_search"]}, 0.0),
        ("corrected", {"generations": 2}, 1.0),
        ("corrected", {"generations": 1}, 0.0),
    ],
)
def test_routing_judge_distinguishes_every_path(expect_route: str, kwargs: dict[str, object], expected: float) -> None:
    """Each branch, asserted in both directions.

    The routing judge is the one that catches an agent whose conditional edges
    have stopped firing, so a routing judge that always says yes would hide
    exactly the regression it exists to find.
    """
    assert judges.judge_routing(turn(**kwargs), expect_route).score == expected


def test_correction_rate_fails_when_a_hard_question_was_answered_straight() -> None:
    assert judges.judge_correction(turn(), should_correct=True).score == 0.0
    assert judges.judge_correction(turn(used_web=True), should_correct=True).score == 1.0


def test_citation_discipline_fails_an_uncited_answer() -> None:
    assert judges.judge_citations(turn(citations=[])).score == 0.0
    assert judges.judge_citations(turn(outcome="refused", answer="I could not find support.")).score == 1.0
