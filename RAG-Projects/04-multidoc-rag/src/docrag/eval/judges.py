"""Reference-free metrics, in the RAGAS tradition, computed without a model.

These are the same four quantities RAGAS defines -- faithfulness, answer
relevancy, context precision, context recall -- computed lexically rather than
with an LLM judge. The trade is explicit: a model judge is better at semantic
equivalence, and this is deterministic, free, and runs in CI on every pull
request without a key. A quality gate that only runs when someone remembers to
run it is not a gate.

One rule in ``faithfulness`` is worth singling out, because it is the
difference between a metric that catches fabrication and one that does not.

**A claim containing a figure the context does not contain scores zero.**
Not "scores lower" -- zero. Lexical overlap is otherwise easily fooled: an
answer asserting "the notice period is 90 days" against a context saying
"the notice period is 30 days" shares "notice", "period", "days" and
scores around 0.8, which passes any sensible threshold. The single token that
matters is the one that differs, and it is exactly the token a reader would
act on. So digit-bearing tokens are mandatory: every one in the claim must
appear in the context, or the claim is unsupported regardless of how well the
rest of it matches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from docrag.textutils import content_tokens, light_stem, normalise_numbers, split_sentences

_CITATION = re.compile(r"\[[^\[\]]*?\s§\s[^\[\]]*?\]|\[\d+\]")
_HAS_DIGIT = re.compile(r"\d")

# Phrases that mark a refusal. A correct refusal must not be scored as an
# unfaithful answer -- that would make abstention the worst possible strategy
# and train the system toward confident guessing.
REFUSALS = (
    "i don't know",
    "i do not know",
    "cannot be determined",
    "not answer",
    "does not answer",
    "no relevant",
    "never mentions",
    "not configured",
    "no relevant content",
    "none of them mentions",
    "none of their sections",
    "was refused",
)

# Words a question frames itself with. They appear in no answer and their
# absence must not count against relevancy.
QUESTION_WORDS = frozenset(
    """
    what which who whom whose when where why how many much does did do is are
    was were will would can could should tell describe explain list name give
    """.split()
)


def is_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in REFUSALS)


def extract_claims(answer: str, min_chars: int = 15) -> list[str]:
    """Split an answer into checkable claims.

    ``min_chars`` is 15, not the more natural 20 or 25, and the reason is a
    real miss: "Notice is 90 days." is 19 characters, is a complete factual
    claim, and is exactly the kind of short quantified statement that most
    needs checking. Citation markers are stripped first so a claim is not
    lengthened past the threshold by them.
    """
    cleaned = _CITATION.sub("", answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)  # never across newlines: lines are entries
    claims: list[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # A structured-comparison entry is "- **Title** — claim": the label
        # is not a claim, the text after the dash is.
        stripped = re.sub(r"^[-*• ]*\*\*[^*]+\*\*(?: \(weak match\))?\s+—\s+", "", stripped)
        stripped = stripped.lstrip("-*• ").strip()
        if stripped.startswith("**"):
            continue
        if re.match(r"^\d+ of (?:the )?\d+ documents", stripped):
            continue  # the comparison header, a statement about the answer, not a claim
        claims.extend(s.strip() for s in split_sentences(stripped) if len(s.strip()) >= min_chars)
    return [c for c in claims if not is_refusal(c)]


def _stems(text: str) -> set[str]:
    return {light_stem(t) for t in content_tokens(normalise_numbers(text))}


def _hard_terms(terms: set[str]) -> set[str]:
    """Terms that must match exactly: anything containing a digit."""
    return {t for t in terms if _HAS_DIGIT.search(t)}


@dataclass
class Scores:
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    # None when the example carries no relevance labels: precision is
    # undefined there, and averaging a fabricated 0.0 into the headline is
    # worse than reporting a smaller, honest denominator.
    context_precision: float | None = None
    context_recall: float = 0.0
    claims: int = 0
    unsupported: int = 0


def claim_support(claim: str, contexts: list[str]) -> float:
    """How well one claim is supported by the best single context unit.

    Checked against each unit SEPARATELY, never against the concatenation.
    Against the concatenation, a claim assembled from fragments of two
    unrelated units scores perfectly -- and a claim assembled from fragments of
    two unrelated units is precisely what synthesis-that-is-invention looks
    like.
    """
    claim_terms = _stems(claim)
    if not claim_terms:
        return 1.0

    best = 0.0
    for context in contexts:
        context_terms = _stems(context)
        missing_hard = _hard_terms(claim_terms) - context_terms
        if missing_hard:
            # A figure not present in this unit. No partial credit.
            continue
        overlap = len(claim_terms & context_terms) / len(claim_terms)
        best = max(best, overlap)
    return best


def faithfulness(answer: str, contexts: list[str], threshold: float = 0.62) -> tuple[float, int, int]:
    """Fraction of the answer's claims traceable to a single context unit."""
    if is_refusal(answer):
        # A refusal makes no claims, so it cannot be unfaithful. Scoring it 1.0
        # rather than 0.0 is what keeps "I don't know" a safe answer.
        return 1.0, 0, 0
    claims = extract_claims(answer)
    if not claims:
        return 1.0, 0, 0
    supported = sum(1 for claim in claims if claim_support(claim, contexts) >= threshold)
    return supported / len(claims), len(claims), len(claims) - supported


def answer_relevancy(question: str, answer: str) -> float:
    """How much of the question's substance the answer addresses.

    Question-framing words are removed first. Without that, "How many
    days' notice does Acme require?" contains "how" and "many", which
    appear in no answer, and every answer is penalised by a fixed amount that
    depends only on the question's phrasing.
    """
    question_terms = _stems(question) - QUESTION_WORDS
    if not question_terms:
        return 1.0
    if is_refusal(answer):
        return 0.0
    answer_terms = _stems(answer)
    return len(question_terms & answer_terms) / len(question_terms)


def context_precision(
    contexts: list[str],
    expected: list[str],
    doc_ids: list[list[str]] | None = None,
    expected_docs: list[str] | None = None,
) -> float | None:
    """Rank-weighted precision of the retrieved context, or None if unlabelled.

    Average precision rather than a flat ratio: retrieval returns a ranked
    list, the generator attends most to the top of it, and a metric that
    scores "relevant unit at position 1" the same as "relevant unit at
    position 20" is not measuring the thing that affects the answer.

    Returns ``None`` -- not 0.0 -- when the example carries no relevance
    labels. Precision is undefined without them, and the tempting fallback
    (count a unit relevant if it shares a content word with the question)
    measures something else entirely: every contract section shares "vendor"
    and "agreement" with every question, so the fallback scores all of them
    relevant and precision becomes a constant. The harness averages
    over the labelled examples only, and reports how many those were.
    """
    if not contexts:
        return 0.0
    if expected_docs:
        wanted_docs = {d.lower() for d in expected_docs}
        hits = [
            bool({d.lower() for d in (doc_ids[i] if doc_ids else [])} & wanted_docs)
            for i in range(len(contexts))
        ]
    elif expected:
        wanted = {e.lower() for e in expected}
        hits = [any(w in c.lower() for w in wanted) for c in contexts]
    else:
        return None

    relevant = 0
    total = 0.0
    for index, hit in enumerate(hits, start=1):
        if hit:
            relevant += 1
            total += relevant / index
    return total / relevant if relevant else 0.0


def context_recall(expected: list[str], contexts: list[str]) -> float:
    """Fraction of the expected evidence that retrieval actually surfaced."""
    if not expected:
        return 1.0
    blob = " ".join(contexts).lower()
    return sum(1 for item in expected if item.lower() in blob) / len(expected)


def score_all(
    question: str,
    answer: str,
    contexts: list[str],
    expected_terms: list[str] | None = None,
    expected_docs: list[str] | None = None,
    doc_ids: list[str] | None = None,
    per_unit_docs: list[list[str]] | None = None,
) -> Scores:
    expected_terms = expected_terms or []
    faith, claims, unsupported = faithfulness(answer, contexts)

    # Context recall is measured against the labelled DOCUMENTS when they are
    # given, and against expected terms otherwise. Documents are the better
    # signal: a term can appear coincidentally in an irrelevant chunk, while a
    # document id in the retrieved set means retrieval genuinely reached the
    # source the label points at.
    if expected_docs:
        found = set(doc_ids or [])
        recall = sum(1 for d in expected_docs if d in found) / len(expected_docs)
    else:
        recall = context_recall(expected_terms, contexts)

    precision = context_precision(contexts, expected_terms, per_unit_docs, expected_docs)
    return Scores(
        faithfulness=round(faith, 4),
        answer_relevancy=round(answer_relevancy(question, answer), 4),
        context_precision=round(precision, 4) if precision is not None else None,
        context_recall=round(recall, 4),
        claims=claims,
        unsupported=unsupported,
    )
