"""Generating an answer from retrieved clauses, with a checkable citation.

Extractive, not generative, on the default path — and that is a domain decision
rather than a limitation of the fixture. In a legal or compliance answer, the
sentence from the document *is* the best answer: a paraphrase of a liability
clause is a new text that nobody agreed to, and a reader who needs to rely on it
has to go and read the original anyway. So the default answers by quoting the
clause and naming it.

A model-generated summary is available (`extraction.provider=openai`) and is the
right choice for "explain this in plain English". It runs through the same
citation machinery: markers are handed to it and every marker in the output must
resolve to a retrieved clause, or the answer is rejected.

Abstention is decided **before** generating. A generator handed irrelevant
clauses writes a fluent answer from them, which in this domain is the most
expensive kind of wrong: it reads exactly like the right answer and carries a
citation to prove it.
"""

from __future__ import annotations

import re
import time

from docint.logging_setup import get_logger
from docint.models import Answer, Citation, Retrieved
from docint.qa.retrieval import content_terms
from docint.settings import Settings
from docint.telemetry import ANSWER_SECONDS, ANSWERS

log = get_logger(__name__)

CITATION_MARKER = re.compile(r"\[[^\]]+?,\s*(?:[^\]]*?,\s*)?p\d+\]")


def cited_markers(text: str) -> list[str]:
    return CITATION_MARKER.findall(text)


def answer_from_clauses(
    question: str,
    results: list[Retrieved],
    settings: Settings,
) -> Answer:
    started = time.perf_counter()

    if not results:
        ANSWERS.labels(source="retrieval", outcome="abstained").inc()
        return Answer(
            question=question,
            text=(
                "No clause in the indexed documents addresses this question. Rather than answer from a passage "
                "I cannot cite, I would rather say so."
            ),
            source="retrieval",
            abstained=True,
            seconds=round(time.perf_counter() - started, 4),
        )

    terms = set(content_terms(question))
    sentences: list[tuple[float, Retrieved, str]] = []
    for item in results:
        for sentence in re.split(r"(?<=[.;])\s+", item.chunk.text):
            cleaned = " ".join(sentence.split())
            if len(cleaned) < 25:
                continue
            overlap = len(terms & set(content_terms(cleaned))) / max(1, len(terms))
            if overlap > 0:
                sentences.append((overlap, item, cleaned))
    sentences.sort(key=lambda entry: (-entry[0], entry[1].rank))

    if not sentences:
        ANSWERS.labels(source="retrieval", outcome="abstained").inc()
        return Answer(
            question=question,
            text=(
                "Clauses were retrieved but none of them states anything responsive to this question. "
                f"The closest was {results[0].chunk.citation}."
            ),
            source="retrieval",
            retrieved=results,
            abstained=True,
            seconds=round(time.perf_counter() - started, 4),
        )

    # Deduplicate by sentence, keeping the most specific citation for each.
    # A clause and its parent both contain the same sentence -- "Section 5" holds
    # 5.1 -- so an undeduplicated answer quotes the liability clause twice and
    # cites it once as "5.1" and once as "Section 5", which reads like two
    # sources agreeing.
    deduplicated: list[tuple[float, Retrieved, str]] = []
    claimed: set[str] = set()
    for overlap, item, sentence in sentences:
        key = " ".join(sentence.split()).lower()
        if key in claimed:
            continue
        claimed.add(key)
        deduplicated.append((overlap, item, sentence))

    chosen = deduplicated[: settings.retrieval.top_k]
    lines = []
    citations: list[Citation] = []
    seen: set[str] = set()
    for _, item, sentence in chosen:
        marker = item.chunk.citation
        lines.append(f"{marker} {sentence}")
        if marker not in seen:
            seen.add(marker)
            citations.append(Citation.from_anchor(item.chunk.anchor))

    text = " ".join(lines)
    redacted = False
    if settings.redaction.redact_answers:
        from docint.redact import redact_text  # noqa: PLC0415

        text, applied = redact_text(text, settings)
        redacted = bool(applied)

    answer = Answer(
        question=question,
        text=text,
        source="retrieval",
        citations=citations,
        retrieved=results,
        redacted=redacted,
        seconds=round(time.perf_counter() - started, 4),
    )
    ANSWER_SECONDS.observe(answer.seconds)
    ANSWERS.labels(source="retrieval", outcome="answered").inc()
    log.info("answered", question=question[:120], citations=len(citations), source="retrieval")
    return answer


def citations_resolve(answer: Answer) -> list[str]:
    """Markers in the text that do not resolve to a citation on the answer.

    A dangling marker is worse than no citation: it is a claim wearing a
    receipt, and in a compliance context somebody will rely on it. This is
    checked in the eval and asserted in the tests.
    """
    known = {citation.marker for citation in answer.citations}
    return sorted({marker for marker in cited_markers(answer.text) if marker not in known})
