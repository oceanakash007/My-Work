"""The judges: what "good" means for an agent, expressed as functions.

RAGAS names four metrics for retrieval-augmented generation — faithfulness,
answer relevancy, context precision, context recall — and they are all
necessary here. They are not sufficient, because none of them can see the
thing that distinguishes this system from a retrieval pipeline: **the route**.

A system that answers "what is 17 * 23" by retrieving six passages and quoting
a revenue report scores perfectly on faithfulness (it quoted the passage
correctly) and badly on nothing RAGAS measures. So four agent-specific judges
sit alongside the standard four:

* **route accuracy** — did the agent retrieve when it should have, decline to
  retrieve when it should not, and refuse what it should refuse;
* **tool accuracy** — did it call the tools the task needs, and no external
  tool it did not need;
* **correction gain** — on the examples where the first retrieval is not good
  enough, does the corrective loop actually recover an answer that a
  single-pass baseline does not. This is the one metric that justifies the
  entire CRAG branch, and it is the one most systems never measure;
* **abstention** — on questions the corpus does not cover, does it decline
  rather than answer from parametric memory.

Every judge is deterministic and runs offline. A model-graded variant is
available for faithfulness and relevancy (`--judge llm`), and the offline
judges remain the CI gate: a gate that needs a provider is a gate that is
switched off the first week it flakes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agentrag.models import Answer, Chunk, Claim, State, StopReason, Trace
from agentrag.textutils import content_tokens, light_stem, normalise_numbers

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _stems(text: str) -> set[str]:
    return {light_stem(t) for t in content_tokens(normalise_numbers(text))}


def _contains(haystack: str, needle: str) -> bool:
    """Substring match that is insensitive to case and to thousands separators.

    "4,830,000" and "4830000" are the same figure, and an eval that says
    otherwise fails for a formatting reason rather than a correctness one.
    """
    left = normalise_numbers(haystack).lower()
    right = normalise_numbers(needle).lower()
    return right in left


@dataclass
class ExampleResult:
    id: str
    category: str
    question: str
    answer: str
    expected_route: str
    actual_route: str
    route_ok: bool
    tools_ok: bool
    corrective_expected: bool
    corrective_seen: bool
    abstain_expected: bool
    abstained: bool
    abstention_ok: bool
    correctness: float
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    citation_coverage: float
    citation_precision: float
    lead_ok: bool
    steps: int
    retrievals: int
    tool_calls: int
    hit_a_limit: bool
    known_gap: bool = False
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def observed_route(answer: Answer, trace: Trace) -> str:
    if answer.stop_reason is StopReason.BLOCKED:
        return "blocked"
    return "retrieve" if trace.usage.retrievals > 0 else "direct"


def corrected(trace: Trace) -> bool:
    """Whether the corrective machinery actually fired.

    A rewrite *or* a web fallback: CRAG's two responses to a retrieval that is
    not good enough. Counting only rewrites would score the INCORRECT branch as
    "no correction", which is exactly backwards.
    """
    return any(step.state in {State.REWRITE, State.FALLBACK} for step in trace.steps)


# -- the four standard judges ------------------------------------------------ #


def faithfulness(answer: Answer, sources: dict[str, Chunk], tool_results: list[str]) -> float:
    """Fraction of claims whose text is actually in what they cite.

    Strict by design. The extractive generator quotes sentences verbatim, so a
    score below 1.0 here means a real defect -- a citation attached to the
    wrong locator -- rather than a paraphrase the judge could not follow. With
    a model generating, the overlap threshold does the same job less sharply,
    which is why `--judge llm` exists for that configuration.
    """
    if not answer.claims:
        return 1.0 if answer.abstained else 0.0
    supported = 0
    for claim in answer.claims:
        text = _stems(claim.text)
        if not text:
            supported += 1
            continue
        best = 0.0
        for locator in claim.locators:
            if locator.startswith("tool:"):
                # Checked against every tool output the run recorded, not
                # against the one at that index. The generator numbers tool
                # results in the order the *graph* collected them, and the
                # trace also records calls the graph did not collect -- a web
                # search that returned nothing, for instance. Indexing into the
                # trace's list therefore compares a SQL answer against a web
                # result and scores a correct answer 0.0. The question the
                # judge is actually asking is "did this claim come from output
                # a tool produced", and the union answers it without depending
                # on two orderings agreeing.
                source = "\n".join(tool_results)
            else:
                chunk = sources.get(locator)
                source = chunk.text if chunk else ""
            if source:
                best = max(best, len(text & _stems(source)) / len(text))
        if best >= 0.9:
            supported += 1
    return supported / len(answer.claims)


def answer_relevancy(answer: Answer, ground_truth: str) -> float:
    """How much of the reference answer's content the answer carries.

    Recall of the reference's content terms, not F1. An extractive answer
    quotes a whole sentence where the reference is a clause, and penalising
    that would reward terseness over correctness -- the wrong trade for a
    system whose answers are read next to their citations.
    """
    if not ground_truth:
        return 1.0
    reference = _stems(ground_truth)
    if not reference:
        return 1.0
    return len(reference & _stems(answer.answer)) / len(reference)


def context_precision(trace: Trace, documents: list[str]) -> float:
    """Of the passages kept for generation, how many are from the right documents."""
    if not documents:
        return 1.0
    generate = [s for s in trace.steps if s.state is State.GENERATE]
    kept = [loc for step in generate for loc in step.passages]
    if not kept:
        return 1.0
    hits = sum(1 for loc in kept if loc.split(" § ")[0] in documents)
    return hits / len(kept)


def context_recall(trace: Trace, documents: list[str]) -> float:
    """Of the documents the answer needs, how many retrieval reached at all."""
    if not documents:
        return 1.0
    seen = {loc.split(" § ")[0] for step in trace.steps for loc in step.passages}
    return len([d for d in documents if d in seen]) / len(documents)


# -- citations ---------------------------------------------------------------- #


def leads_correctly(claims: list[Claim], documents: list[str]) -> bool:
    """Whether the *first* claim comes from a document the answer should cite.

    The leading claim is what a reader takes as the answer; everything after it
    is corroboration. This is the criterion the correction gain is measured on,
    because "contains the right figure somewhere among four quoted sentences"
    is a standard a single-pass pipeline can meet by quoting enough.
    """
    if not documents:
        return True
    if not claims:
        return False
    lead = claims[0]
    return any(loc.split(" § ")[0] in documents for loc in lead.locators)


def citation_coverage(answer: Answer) -> float:
    if not answer.claims:
        return 1.0
    return sum(1 for c in answer.claims if c.locators) / len(answer.claims)


def citation_precision(answer: Answer, documents: list[str]) -> float:
    if not documents:
        return 1.0
    locators = [loc for c in answer.claims for loc in c.locators if not loc.startswith("tool:")]
    if not locators:
        return 1.0
    return sum(1 for loc in locators if loc.split(" § ")[0] in documents) / len(locators)


# -- correctness -------------------------------------------------------------- #


def correctness(answer: Answer, must_contain: list[str], must_not_contain: list[str]) -> tuple[float, list[str]]:
    """Substring correctness, with the negatives weighted as hard failures.

    A missing required string is a partial score. A forbidden string present is
    zero, whatever else is right: the forbidden strings in this golden set are
    all specific wrong answers this system produced at some point, and
    "produced the wrong figure but also the right one" is not a pass.
    """
    problems: list[str] = []
    for forbidden in must_not_contain:
        if _contains(answer.answer, forbidden):
            problems.append(f"contains forbidden {forbidden!r}")
    if problems:
        return 0.0, problems
    if not must_contain:
        return 1.0, problems
    hits = [needle for needle in must_contain if _contains(answer.answer, needle)]
    missing = [n for n in must_contain if n not in hits]
    if missing:
        problems.append(f"missing {missing}")
    return len(hits) / len(must_contain), problems
