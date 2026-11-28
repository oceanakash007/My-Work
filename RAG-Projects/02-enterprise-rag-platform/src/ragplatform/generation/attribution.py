"""Post-generation attribution: the second half of the access control.

Why a pre-filter is not sufficient on its own
---------------------------------------------
The ACL pre-filter guarantees the model never *saw* an unauthorised chunk. It
cannot guarantee the model did not *assert* something it was not given. Two real
mechanisms produce that:

1. **Pretraining leakage.** Asked "what is Acme's standard liability cap?" with
   only an unrelated chunk retrieved, a model may answer from general knowledge
   of commercial contracts. The statement is not from an unauthorised document —
   it is from no document at all — and to the reader it is indistinguishable
   from a grounded answer.

2. **Over-synthesis.** Given chunks stating A and B, a model may confidently
   assert C, which follows from neither. In a compliance setting an invented
   obligation is a worse failure than a missing one.

So the platform measures, for every answer, what fraction of its claims is
traceable to the authorised context, and records the result in the audit trail.
That number is what a reviewer asks for when they ask "how do you know the
system only told them what they were allowed to know".

How claims are checked
----------------------
The answer is split into sentence-level claims and each is scored against the
chunks that were actually supplied. Two rules, mirroring the same logic used by
the offline judge:

* **Digit-bearing terms are mandatory.** A figure, date, version or reference
  number in a claim must appear in the context, or the claim is unattributed
  outright. Proportional credit is exactly wrong here: "the cap is £4,000,000"
  against a context saying £400,000 shares most of its terms and would otherwise
  score as supported, while being the most consequential kind of error a
  contract-reading system can make.
* **Everything else is proportional**, so a faithful paraphrase passes.

Honest limits
-------------
This is lexical. It will mark a heavily reworded but perfectly faithful claim as
unattributed (a false alarm), and it will pass a claim that reuses the context's
vocabulary while inverting its meaning — "the clause does not apply" against a
context saying it does. It is a *detector with known error modes*, not a proof.
Set `attribution_threshold` by measuring both error rates on your own corpus;
OPERATIONS.md explains how. An LLM-based checker is available for tenants that
need the higher agreement and can absorb the cost.
"""

from __future__ import annotations

import re

from ragplatform.logging_setup import get_logger
from ragplatform.models import AttributionReport, ScoredChunk
from ragplatform.telemetry import ATTRIBUTION_FLAGS
from ragplatform.textutils import content_terms, split_sentences

log = get_logger(__name__)

_CITATION = re.compile(r"\[\d{1,2}\]")

#: Phrases that introduce a hedge or a refusal rather than a factual assertion.
#: Excluded from the claim set: "I don't know based on the provided documents"
#: is not an unattributed claim, and counting it as one makes every correct
#: refusal look like a governance failure.
_NON_CLAIM = re.compile(
    r"^\s*(i (don'?t|do not) know|i cannot|i can'?t|the (provided |supplied )?documents?"
    r" (do not|don'?t)|there is no|no information|based on the provided|"
    r"unfortunately|in summary|to summarise|to summarize|here (is|are))",
    re.IGNORECASE,
)


def extract_claims(text: str, min_chars: int = 15) -> list[str]:
    """Split an answer into sentence-level claims.

    `min_chars` is 15, not 20: "Notice is 90 days." is a complete, checkable
    factual claim at 18 characters, and a higher floor silently exempts exactly
    the short numeric assertions that most need checking.
    """
    cleaned = _CITATION.sub("", text)
    # Tidy the space left where a citation marker was, so "months [1]." does
    # not become "months ." and inflate the length of every claim by two.
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    claims: list[str] = []
    for start, end in split_sentences(cleaned):
        sentence = cleaned[start:end].strip()
        if len(sentence) < min_chars or _NON_CLAIM.match(sentence):
            continue
        claims.append(sentence)
    return claims


def _hard_terms(terms: set[str]) -> set[str]:
    return {t for t in terms if any(ch.isdigit() for ch in t)}


def claim_support(claim: str, context: str) -> float:
    claim_terms = content_terms(claim)
    if not claim_terms:
        return 1.0
    context_terms = content_terms(context)
    if _hard_terms(claim_terms) - context_terms:
        return 0.0
    return len(claim_terms & context_terms) / len(claim_terms)


def check_attribution(
    answer_text: str,
    chunks: list[ScoredChunk],
    *,
    tenant_id: str = "",
    threshold: float = 0.70,
    support_threshold: float = 0.60,
) -> AttributionReport:
    """Measure how much of `answer_text` is traceable to `chunks`.

    Claims are scored against the best *single* chunk, not the concatenation. A
    claim assembled from fragments scattered across five unrelated chunks is
    precisely the synthesis-that-is-actually-invention this check exists to
    catch, and concatenating the context would hide it.
    """
    claims = extract_claims(answer_text)
    if not claims:
        return AttributionReport(total_claims=0, attributed_claims=0, flagged=False)

    if not chunks:
        report = AttributionReport(
            total_claims=len(claims), attributed_claims=0, unattributed=claims[:10], flagged=True
        )
        if tenant_id:
            ATTRIBUTION_FLAGS.labels(tenant=tenant_id).inc()
        return report

    contexts = [c.chunk.text for c in chunks]
    attributed = 0
    unattributed: list[str] = []

    for claim in claims:
        best = max(claim_support(claim, context) for context in contexts)
        if best >= support_threshold:
            attributed += 1
        else:
            unattributed.append(claim)

    report = AttributionReport(
        total_claims=len(claims),
        attributed_claims=attributed,
        unattributed=unattributed[:10],
        flagged=(attributed / len(claims)) < threshold,
    )

    if report.flagged:
        if tenant_id:
            ATTRIBUTION_FLAGS.labels(tenant=tenant_id).inc()
        log.warning(
            "attribution_below_threshold",
            tenant_id=tenant_id,
            rate=round(report.attribution_rate, 3),
            threshold=threshold,
            total_claims=report.total_claims,
            sample=unattributed[:2],
        )
    return report


# --------------------------------------------------------------------------- #
# Entity-scope verification
# --------------------------------------------------------------------------- #

_PROPER_NOUN = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z]{2,})\b")

#: Capitalised words that are not entity references. Without this list, "How"
#: at the start of a clause and "USD" in a currency question would both look
#: like unknown entities.
_NOT_ENTITIES = frozenset(
    [
        "The",
        "A",
        "An",
        "And",
        "Or",
        "But",
        "If",
        "When",
        "What",
        "Which",
        "Who",
        "Whose",
        "How",
        "Why",
        "Where",
        "Is",
        "Are",
        "Was",
        "Were",
        "Do",
        "Does",
        "Did",
        "Can",
        "Could",
        "Should",
        "Would",
        "Will",
        "May",
        "Might",
        "Must",
        "For",
        "From",
        "With",
        "USD",
        "EUR",
        "GBP",
        "VAT",
        "PDF",
        "API",
        "URL",
        "SSN",
        "IBAN",
        "MRN",
    ]
)


def unknown_entities(question: str, chunks: list[ScoredChunk]) -> list[str]:
    """Proper nouns in the question that appear nowhere in the authorised context.

    The control this implements
    ---------------------------
    An ACL pre-filter stops a caller receiving another tenant's *text*. It does
    not stop them receiving a confident answer to a question *about* another
    tenant, drawn from their own documents. Asked "how many days of leave do
    Globex employees get?", an Acme user's retrieval returns the Acme handbook
    and the model answers "25 days" -- Acme's figure, presented as the answer to
    a question about Globex. Nothing leaked, and the user has been misinformed
    about another company. In a governed platform that is a failure, not a
    near-miss: it is a wrong answer with the appearance of a sourced one.

    So the question's entity references are checked against the retrieved
    context, and a question naming something the caller's documents have never
    heard of is refused rather than answered from the nearest available text.

    Why the CONTEXT and not the corpus
    ----------------------------------
    Checking against the tenant's whole corpus would tell the caller that a term
    exists somewhere they cannot read -- a small but real side channel through
    abstention behaviour. The retrieved context is exactly the text the caller is
    entitled to, so deriving the check from it cannot reveal anything new.

    Why proper nouns only
    ---------------------
    Every question contains common words absent from any given passage; flagging
    those would refuse everything. Mid-sentence capitalisation is a cheap, high-
    precision signal for "the asker named a specific thing" -- company names,
    place names, product and contract references -- which is exactly the class
    of term where answering from the wrong source is harmful. It is a heuristic,
    and `docs/OPERATIONS.md` covers measuring its false-positive rate on your own
    traffic.
    """
    candidates = {
        match.group(1)
        for match in _PROPER_NOUN.finditer(question)
        if match.group(1) not in _NOT_ENTITIES
    }
    if not candidates:
        return []

    context_terms: set[str] = set()
    for scored in chunks:
        context_terms |= content_terms(scored.chunk.text)

    missing = [
        entity for entity in sorted(candidates) if not (content_terms(entity) & context_terms)
    ]
    return missing
