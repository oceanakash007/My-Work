"""What "good" means for a live RAG system.

The four RAGAS-style metrics — faithfulness, answer relevancy, context
precision, context recall — are necessary and they are all *time-blind*. An
answer that quotes a superseded wiki page perfectly scores 1.0 on faithfulness,
because it did quote it perfectly. Every one of them would be satisfied by a
system that indexed the corpus once and never looked again, which is the exact
system this repository exists not to be.

So four time-aware judges sit alongside them:

* **freshness accuracy** — when the corpus contains an old and a new statement
  about the same thing, does the answer lead with the new one? Measured on the
  *leading claim*, not on "mentions it somewhere": a four-sentence answer that
  gets to the current position third is not a current answer.
* **freshness gain** — the headline claim, measured rather than asserted. On
  the examples where similarity ranking and freshness ranking disagree, how
  often does freshness produce the right answer *and* similarity-only not? If
  this is zero, the decay function is decoration.
* **contradiction recall** — of the labelled reversals, how many are detected
  and surfaced.
* **staleness flagging** — when the freshest available evidence is old for its
  kind, does the answer say so? Both directions count: flagging a current
  answer as stale is also a failure, because a warning that fires on good
  answers is a warning users learn to skip.

Ingestion lag is measured too, on the eval's own ingestion, because a system
that is accurate and ten minutes behind is not a live system.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from liverag.models import Answer, Chunk, Passage
from liverag.textutils import content_tokens, light_stem, normalise_numbers


def _stems(text: str) -> set[str]:
    return {light_stem(t) for t in content_tokens(normalise_numbers(text))}


def _contains(haystack: str, needle: str) -> bool:
    """Substring match insensitive to case and thousands separators."""
    return normalise_numbers(needle).lower() in normalise_numbers(haystack).lower()


def document_of(locator: str) -> str:
    return locator.split(" § ", maxsplit=1)[0].split("#", maxsplit=1)[0]


@dataclass
class ExampleResult:
    id: str
    category: str
    question: str
    answer: str
    leads_with: str
    expected_lead: str
    freshness_ok: bool
    freshness_sensitive: bool
    similarity_only_lead: str
    freshness_gained: bool
    contradiction_expected: bool
    contradiction_found: bool
    stale_expected: bool
    stale_flagged: bool
    staleness_ok: bool
    correctness: float
    faithfulness: float
    answer_relevancy: float
    citation_coverage: float
    citation_precision: float
    evidence_age_seconds: float | None
    known_gap: bool = False
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


# -- time-aware judges --------------------------------------------------------- #


def leading_document(answer: Answer) -> str:
    """The document the *first* claim rests on.

    The leading claim is what a reader takes as the answer; everything after it
    is corroboration. Every freshness judgement here is made on it, because
    "contains the current fact somewhere among four quoted sentences" is a
    standard a stale system can meet by quoting enough.
    """
    for claim in answer.claims:
        for locator in claim.locators:
            return document_of(locator)
    return ""


def similarity_only_leader(passages: list[Passage]) -> str:
    """Which document would have led with no freshness term at all.

    This is the counterfactual the freshness-gain metric needs, and it is
    computed from the same retrieved set rather than from a second search: the
    `Passage` already carries `similarity` separately from `final_score`
    precisely so this comparison costs nothing.
    """
    if not passages:
        return ""
    best = max(passages, key=lambda p: (p.similarity, p.chunk.published_at.timestamp()))
    return best.chunk.doc_id


def faithfulness(answer: Answer, sources: dict[str, Chunk]) -> float:
    """Fraction of claims whose text is actually in what they cite."""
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
            chunk = sources.get(locator)
            if chunk:
                best = max(best, len(text & _stems(chunk.text)) / len(text))
        if best >= 0.9:
            supported += 1
    return supported / len(answer.claims)


def answer_relevancy(answer: Answer, ground_truth: str) -> float:
    if not ground_truth:
        return 1.0
    reference = _stems(ground_truth)
    if not reference:
        return 1.0
    return len(reference & _stems(answer.answer)) / len(reference)


def citation_coverage(answer: Answer) -> float:
    if not answer.claims:
        return 1.0
    return sum(1 for c in answer.claims if c.locators) / len(answer.claims)


def citation_precision(answer: Answer, documents: list[str]) -> float:
    if not documents:
        return 1.0
    locators = [loc for c in answer.claims for loc in c.locators]
    if not locators:
        return 1.0
    return sum(1 for loc in locators if document_of(loc) in documents) / len(locators)


def correctness(answer: Answer, must_contain: list[str], must_not_contain: list[str]) -> tuple[float, list[str]]:
    """Substring correctness, with the negatives as hard failures.

    In this system the forbidden strings are usually the *superseded* fact —
    "paused" after it resumed. An answer containing both the old and the new
    position is not partially right; on a live system it is the specific wrong
    answer freshness ranking exists to prevent.
    """
    problems: list[str] = []
    for forbidden in must_not_contain:
        if _contains(answer.answer, forbidden):
            problems.append(f"contains superseded/forbidden {forbidden!r}")
    if problems:
        return 0.0, problems
    if not must_contain:
        return 1.0, problems
    hits = [n for n in must_contain if _contains(answer.answer, n)]
    if len(hits) != len(must_contain):
        problems.append(f"missing {[n for n in must_contain if n not in hits]}")
    return len(hits) / len(must_contain), problems


def evidence_age(answer: Answer, at: datetime | None = None) -> float | None:
    if answer.newest_evidence_at is None:
        return None
    moment = at or answer.answered_at
    return max(0.0, (moment - answer.newest_evidence_at).total_seconds())


_PERCENTILE = re.compile(r"^p(\d{1,2})$")


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile.

    Nearest-rank rather than linear interpolation, and rounding up rather than
    to-nearest: p95 of twenty samples must be the second-worst sample, not a
    number between two samples that nothing actually took. An interpolated p95
    understates tail lag, which is the number this metric exists to police.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    import math

    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]
