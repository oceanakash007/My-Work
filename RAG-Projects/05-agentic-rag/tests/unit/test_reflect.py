"""Reflection: ISRET, ISREL, CRAG, ISSUP, ISUSE.

These are the judgements the graph branches on, so a reflector that is quietly
wrong produces a system that is quietly wrong. Each test here pins a decision
that was actually got wrong at some point during development; the comments say
which, because "why is this threshold 0.5" is the question a maintainer will
ask and the commit message is not where they will look.
"""

from __future__ import annotations

import pytest

from agentrag.embeddings import build_embedder
from agentrag.models import Chunk, Passage, RetrievalNeed, RetrievalQuality, SupportLevel, Usefulness
from agentrag.reflect.reflectors import HeuristicReflector, build_reflector, strip_citations
from agentrag.retrieval.index import HybridIndex
from agentrag.settings import Settings


@pytest.fixture(scope="module")
def corpus_index(settings: Settings) -> HybridIndex:
    index = HybridIndex(build_embedder(settings), settings.retrieval)
    index.add(
        [
            Chunk.make(
                "policy-security",
                "Information Security Policy",
                "Incident response",
                "A suspected security incident must be reported to the security team within one hour of discovery.",
                0,
            ),
            Chunk.make(
                "policy-security",
                "Information Security Policy",
                "Retention",
                "Security logs are retained for one year. Access review records are retained for three years.",
                1,
            ),
            Chunk.make(
                "runbook-oncall",
                "On-call Runbook",
                "Rotation",
                "The primary on-call rotation is weekly, handing over on Wednesdays at 10:00 UTC.",
                2,
            ),
        ]
    )
    return index


@pytest.fixture(scope="module")
def reflector(settings: Settings, corpus_index: HybridIndex) -> HeuristicReflector:
    def probe(query: str) -> float:
        found = corpus_index.search(query, top_k=1)
        return found[0].score if found else 0.0

    built = build_reflector(settings.reflection, None, probe, corpus_index.idf)
    assert isinstance(built, HeuristicReflector)
    return built


def passage_for(index: HybridIndex, heading: str) -> Passage:
    chunk = next(c for c in index.chunks if c.heading == heading)
    return Passage(chunk=chunk, score=1.0)


# -- ISRET -------------------------------------------------------------------- #


@pytest.mark.parametrize("query", ["What is 17 * 23?", "What is 144 / 12?", "Calculate 15 percent of 240000"])
def test_arithmetic_does_not_need_the_corpus(reflector: HeuristicReflector, query: str) -> None:
    assert reflector.needs_retrieval(query).verdict == RetrievalNeed.NOT_NEEDED.value


@pytest.mark.parametrize(
    "query",
    [
        "How long are security logs retained?",
        "What arrangements exist for handing over between shifts?",
        "Tell me about the incident response process",
    ],
)
def test_anything_that_might_be_in_the_corpus_retrieves(reflector: HeuristicReflector, query: str) -> None:
    """The asymmetry, asserted rather than asserted-in-a-docstring.

    An earlier version started the score at 0.0 and required a keyword to reach
    NEEDED, so a question whose answer is a section heading in the corpus was
    answered "I don't know". A keyword list cannot enumerate what a corpus is
    about; the default has to be to look.
    """
    assert reflector.needs_retrieval(query).verdict in {
        RetrievalNeed.NEEDED.value,
        RetrievalNeed.UNCERTAIN.value,
    }


# -- ISREL -------------------------------------------------------------------- #


def test_the_right_passage_is_relevant_and_the_wrong_one_is_not(
    reflector: HeuristicReflector, corpus_index: HybridIndex
) -> None:
    query = "How long are security logs retained?"
    good = reflector.grade_passage(query, passage_for(corpus_index, "Retention"))
    bad = reflector.grade_passage(query, passage_for(corpus_index, "Rotation"))
    assert good.verdict == "relevant"
    assert bad.verdict == "irrelevant"
    assert good.confidence > bad.confidence


def test_terms_the_corpus_does_not_contain_do_not_drag_every_score_to_zero(
    reflector: HeuristicReflector, corpus_index: HybridIndex
) -> None:
    """The IDF-for-unseen-terms decision, pinned.

    Weighting an unseen term at the *maximum* -- the intuition that a rare term
    is informative -- made "retrieve last quarter's revenue figures and
    calculate the QoQ growth rate" score every passage near zero, because
    "qoq", "retrieve" and "figures" appear in no document and dominated the
    denominator. Unseen terms weigh nothing, as they do in BM25 itself.
    """
    query = "Please retrieve and summarise the incident reporting deadline, urgently"
    judged = reflector.grade_passage(query, passage_for(corpus_index, "Incident response"))
    assert judged.verdict == "relevant", judged.reason


def test_a_passage_sharing_one_incidental_word_is_not_relevant(
    reflector: HeuristicReflector, corpus_index: HybridIndex
) -> None:
    """Coverage is discounted by how much of the query the corpus can address,
    so matching a single word cannot produce a confident judgement."""
    judged = reflector.grade_passage("what is the current price of bitcoin", passage_for(corpus_index, "Rotation"))
    assert judged.confidence < 0.5


# -- CRAG --------------------------------------------------------------------- #


def test_a_clearly_good_retrieval_is_correct(reflector: HeuristicReflector, corpus_index: HybridIndex) -> None:
    query = "How long are security logs retained?"
    passages = [passage_for(corpus_index, h) for h in ("Retention", "Incident response", "Rotation")]
    for passage in passages:
        judged = reflector.grade_passage(query, passage)
        passage.relevant = judged.verdict == "relevant"
        passage.relevance_score = judged.confidence
    assert reflector.grade_set(query, passages).verdict == RetrievalQuality.CORRECT.value


def test_a_retrieval_with_nothing_in_it_is_incorrect(reflector: HeuristicReflector) -> None:
    assert reflector.grade_set("anything", []).verdict == RetrievalQuality.INCORRECT.value


def test_a_query_the_corpus_cannot_address_is_incorrect(
    reflector: HeuristicReflector, corpus_index: HybridIndex
) -> None:
    query = "Who won the 2019 Nobel Prize in Literature?"
    passages = [passage_for(corpus_index, h) for h in ("Retention", "Rotation")]
    for passage in passages:
        judged = reflector.grade_passage(query, passage)
        passage.relevant = judged.verdict == "relevant"
        passage.relevance_score = judged.confidence
    assert reflector.grade_set(query, passages).verdict == RetrievalQuality.INCORRECT.value


# -- ISSUP -------------------------------------------------------------------- #


def test_a_quoted_sentence_is_fully_supported(reflector: HeuristicReflector, corpus_index: HybridIndex) -> None:
    passage = passage_for(corpus_index, "Retention")
    passage.relevant = True
    assert reflector.supported("Security logs are retained for one year.", [passage]).verdict == (
        SupportLevel.FULLY.value
    )


def test_a_figure_that_is_not_in_the_context_is_not_supported(
    reflector: HeuristicReflector, corpus_index: HybridIndex
) -> None:
    passage = passage_for(corpus_index, "Retention")
    passage.relevant = True
    for wrong in ("Security logs are retained for seven years.", "Security logs are retained for 7 years."):
        verdict = reflector.supported(wrong, [passage]).verdict
        assert verdict != SupportLevel.FULLY.value, wrong


def test_a_sentence_ending_in_a_figure_is_still_matched(
    reflector: HeuristicReflector, corpus_index: HybridIndex
) -> None:
    """The full stop bug, pinned.

    The number regex was `\\d[\\d,.]*`, which swallowed the sentence-final full
    stop, so "391." never equalled "391" and every answer ending in a figure
    failed its own support check -- then spent both refinements failing it
    again.
    """
    passage = Passage(chunk=Chunk.make("tool:1", "tool output", "", "calculator: 17 * 23 = 391", 0), relevant=True)
    answer = "calculator: 17 * 23 = 391. [tool:1]"
    assert reflector.supported(answer, [passage]).verdict == SupportLevel.FULLY.value


def test_an_answer_with_no_context_at_all_is_not_supported(reflector: HeuristicReflector) -> None:
    assert reflector.supported("The capital is Ulaanbaatar.", []).verdict == SupportLevel.NOT.value


# -- ISUSE -------------------------------------------------------------------- #


def test_an_answer_that_addresses_the_question_is_useful(reflector: HeuristicReflector) -> None:
    verdict = reflector.useful(
        "How long are security logs retained?", "Security logs are retained for one year."
    ).verdict
    assert verdict == Usefulness.USEFUL.value


def test_an_answer_about_something_else_is_not_useful(reflector: HeuristicReflector) -> None:
    verdict = reflector.useful(
        "How long are security logs retained?", "The on-call rotation hands over on Wednesdays."
    ).verdict
    assert verdict != Usefulness.USEFUL.value


def test_spelled_out_quantities_count_as_figures(reflector: HeuristicReflector) -> None:
    """ "one year" is an answer to "how long". Requiring a digit made the agent
    spend both refinements improving an answer that was already right."""
    assert reflector.useful("How long are logs kept?", "Logs are kept for one year.").verdict == (
        Usefulness.USEFUL.value
    )


# -- citation markup ---------------------------------------------------------- #


def test_citations_are_stripped_before_lexical_judgement() -> None:
    """A locator is markup, not content. Leaving "[tool:1]" in the text made
    its "1" count as a figure the context did not support."""
    assert strip_citations("The answer is 391. [tool:1]").strip() == "The answer is 391."
    assert "policy" not in strip_citations("Logs are kept a year. [policy-security § Retention]")
