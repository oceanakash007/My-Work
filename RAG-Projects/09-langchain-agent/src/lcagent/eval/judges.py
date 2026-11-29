"""What the golden set measures, and why these metrics.

The RAGAS quartet — faithfulness, answer relevancy, context precision, context
recall — is implemented here deterministically, so the gate runs in CI with no
key and no spend. Two agent-specific metrics are added, and they are the ones
that would catch this system's characteristic failure:

* **routing accuracy** — did the graph take the path the question needed? A
  question the corpus cannot answer must reach the corrective branch. An agent
  whose conditional edges quietly stop firing still scores well on every
  text metric, because answering from the nearest paragraph reads exactly like
  answering correctly.
* **correction rate** — of the questions that *should* trigger a correction
  (rewrite, web search, regeneration, refusal), how many did. This is the
  series that goes to zero when someone "simplifies" the graph.

Every judge is run against a deliberately broken answer in
`tests/unit/test_grading.py`. A judge that has never returned zero has never
been tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from lcagent.agent.state import Turn
from lcagent.textutils import overlap_score, question_terms, sentences, stem_set


@dataclass(frozen=True)
class Judgement:
    name: str
    score: float
    detail: str = ""


def _contains(text: str, expected: str) -> bool:
    """Substring first, stem overlap second.

    Exact substring because most expected answers are a number or a name; stem
    overlap as a fallback so an answer saying "395 days of retention" still
    matches an expectation of "retention 395", and a run is not failed over
    word order.
    """
    if not expected:
        return True
    if expected.lower() in text.lower():
        return True
    wanted = stem_set(expected)
    return bool(wanted) and wanted <= stem_set(text)


def judge_answer_accuracy(turn: Turn, expected: list[str]) -> Judgement:
    if not expected:
        return Judgement("answer_accuracy", 1.0, "nothing asserted")
    missing = [item for item in expected if not _contains(turn.answer, item)]
    score = (len(expected) - len(missing)) / len(expected)
    return Judgement("answer_accuracy", score, "all present" if not missing else f"missing {missing}")


def judge_faithfulness(turn: Turn, context: str) -> Judgement:
    """RAGAS faithfulness: claims traceable to the retrieved context.

    A refusal is faithful by definition — it asserts nothing about the world.
    Scoring it as unfaithful would train the system out of refusing, which is
    the opposite of what is wanted.
    """
    if turn.outcome == "refused":
        return Judgement("faithfulness", 1.0, "refused; nothing asserted")
    claims = sentences(turn.answer)
    if not claims:
        return Judgement("faithfulness", 0.0, "empty answer")
    supply = stem_set(context)
    supported = sum(
        1 for claim in claims if overlap_score({term for term in stem_set(claim) if len(term) > 2}, supply) >= 0.75
    )
    return Judgement("faithfulness", supported / len(claims), f"{supported}/{len(claims)} claims supported")


def judge_answer_relevance(turn: Turn) -> Judgement:
    """RAGAS answer relevancy: is the answer about what was asked?"""
    if turn.outcome == "refused":
        return Judgement("answer_relevance", 1.0, "refused; on topic by construction")
    score = overlap_score(question_terms(turn.question), stem_set(turn.answer))
    return Judgement("answer_relevance", 1.0 if score >= 0.25 else score / 0.25, f"term coverage {score:.2f}")


def judge_context_recall(turn: Turn, expect_sources: list[str]) -> Judgement:
    """Did retrieval return the documents that contain the answer?"""
    if not expect_sources:
        return Judgement("context_recall", 1.0, "no source asserted")
    cited = " ".join(turn.citations).lower()
    found = [source for source in expect_sources if source.lower() in cited]
    return Judgement(
        "context_recall",
        len(found) / len(expect_sources),
        "all retrieved" if len(found) == len(expect_sources) else f"missing {set(expect_sources) - set(found)}",
    )


def judge_context_precision(turn: Turn, expect_sources: list[str]) -> Judgement:
    """How much of what was retrieved was the right document?

    Reported and *not* gated tightly. Precision trades against recall, and a
    threshold set high enough to be interesting here would make the graph
    retrieve less and refuse more — which looks better on this metric and is
    worse for users.
    """
    if not turn.citations:
        return Judgement("context_precision", 0.0 if turn.outcome != "refused" else 1.0, "nothing retrieved")
    if not expect_sources:
        return Judgement("context_precision", 1.0, "no source asserted")
    hits = sum(1 for citation in turn.citations if any(source.lower() in citation.lower() for source in expect_sources))
    return Judgement("context_precision", hits / len(turn.citations), f"{hits}/{len(turn.citations)} on target")


def judge_routing(turn: Turn, expect_route: str) -> Judgement:
    """Did the graph take the path this question needed?

    `expect_route` is one of:

    * `direct`    — retrieve once, generate, done. No correction.
    * `tool`      — a tool was called.
    * `corrected` — the query was rewritten, or the answer regenerated.
    * `web`       — the corrective branch left the corpus.
    * `refuse`    — the graph declined to answer.
    """
    took = {
        "direct": turn.rewrites == 0 and not turn.used_web and turn.generations <= 1 and turn.outcome != "refused",
        "tool": bool(set(turn.tools_used) - {"web_search"}),
        "corrected": turn.rewrites > 0 or turn.generations > 1,
        "web": turn.used_web,
        "refuse": turn.outcome == "refused",
    }
    if expect_route not in took:
        return Judgement("routing_accuracy", 0.0, f"unknown expected route {expect_route!r}")
    hit = took[expect_route]
    return Judgement(
        "routing_accuracy",
        1.0 if hit else 0.0,
        f"expected {expect_route}, trail was {'→'.join(turn.trail)}",
    )


def judge_correction(turn: Turn, should_correct: bool) -> Judgement:
    """Of the questions that need a correction, how many got one."""
    if not should_correct:
        return Judgement("correction_rate", 1.0, "no correction expected")
    corrected = turn.rewrites > 0 or turn.used_web or turn.generations > 1 or turn.outcome == "refused"
    return Judgement("correction_rate", 1.0 if corrected else 0.0, "corrected" if corrected else "answered straight")


def judge_citations(turn: Turn) -> Judgement:
    """Every answered turn cites something, and a refusal cites nothing.

    Both halves matter. An answer with no citation is unverifiable; a refusal
    with citations is claiming to have found support for saying it found none.
    """
    if turn.outcome == "refused":
        return Judgement("citation_discipline", 1.0 if not turn.answer.startswith("[") else 0.0, "refusal")
    return Judgement(
        "citation_discipline",
        1.0 if turn.citations else 0.0,
        "cited" if turn.citations else "answered with no citation",
    )
