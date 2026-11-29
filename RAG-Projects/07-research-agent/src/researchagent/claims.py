"""Turning a document into claims.

A claim is one checkable statement plus the source it came from. Everything
downstream — grouping, agreement, the report, the citation gate — operates on
claims, so this is the stage that decides whether the system is auditable.

Three rules shape the implementation.

**The quote is kept verbatim.** `text` may be lightly rewritten for comparison;
`quote` is exactly what the document says. An extractor that keeps only its own
paraphrase produces claims whose faithfulness cannot be checked by anyone,
including its own evaluation harness — which is how a research agent gets
caught citing a sentence that does not exist.

**Sentences are decontextualised, conservatively.** "This reduced cost by 40%"
is useless on its own and actively misleading once it sits under a different
heading in a report. The leading demonstrative is resolved against the previous
sentence's subject or the section heading, once, and only when there is
something concrete to resolve it to. Anything cleverer starts inventing
subjects, and an invented subject is a fabricated claim.

**Relevance is measured against the sub-question, not the document.** A paper
on evaluation contains many true statements that have nothing to do with the
question being researched, and pulling them in is how a report acquires six
pages of correct irrelevance.

The heuristic extractor is the default because it needs no key and is
deterministic, so the whole pipeline is runnable and gradeable offline. The LLM
extractor is better at the hard cases (multi-clause sentences, claims split
across a sentence boundary) and is selected with one config key.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from researchagent.logging_setup import get_logger
from researchagent.models import Claim, Document, SubQuestion
from researchagent.settings import Settings
from researchagent.telemetry import CLAIMS
from researchagent.textutils import content_tokens, jaccard, split_sentences, stem_set, stems

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# what counts as a claim
# --------------------------------------------------------------------------- #

# A claim asserts something. A heading, a fragment and a question do not, and
# each of them survives sentence splitting looking like prose.
_VERB = re.compile(
    r"\b(is|are|was|were|be|been|has|have|had|does|do|did|can|could|should|would|will|may|might|must|"
    r"show|shows|showed|report|reports|reported|find|finds|found|suggest|suggests|recommend|recommends|"
    r"require|requires|measure|measures|improve|improves|improved|reduce|reduces|reduced|increase|"
    r"increases|increased|cost|costs|fail|fails|failed|use|uses|used|treat|treats|set|sets|remain|"
    r"remains|move|moved|rank|ranks|ranked|correlate|correlates|prefer|prefers|need|needs|spend|spent|"
    r"run|runs|ran|score|scores|scored|produce|produces|produced|make|makes|made|give|gives|say|says|"
    r"budget|budgets|spend|spends|target|targets|estimate|estimates|observe|observes|note|notes|"
    r"review|reviews|sample|samples|calibrate|calibrates|annotate|annotates|vary|varies|apply|applies|"
    r"depend|depends|capture|captures|decay|decays|hold|holds|drift|drifts|propose|proposes|present|presents)\b",
    re.I,
)
_HEDGE = re.compile(r"\b(may|might|could|appears?|seems?|suggests?|likely|possibly|we believe|in principle)\b", re.I)
_FIRST_PERSON = re.compile(r"\b(we|our|us)\b", re.I)
_DEMONSTRATIVE = re.compile(r"^(This|That|These|Those|It|They|Such)\b\s*", re.I)
_PRONOUNS = frozenset({"we", "it", "they", "this", "that", "these", "those", "he", "she", "one", "our", "their"})
_LIST_MARKER = re.compile(r"^\s*[-*•]\s+")

# The lookbehind is load-bearing: without it "recall@10" yields the quantity
# `10`, which then "disagrees" with a recall value of 0.90 in another source.
# A metric's name is not a measurement.
_NUMBER = re.compile(
    r"(?<![\w@.])(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%|percent|percentage points?|points?|x\b|days?|weeks?|months?|"
    r"hours?|minutes?|seconds?|usd|dollars?)?",
    re.I,
)
_UNIT_ALIASES = {
    "percent": "%",
    "percentage point": "pp",
    "percentage points": "pp",
    "point": "pp",
    "points": "pp",
    "dollar": "usd",
    "dollars": "usd",
}
# Words that sit next to every number and identify none of them. Left in, they
# make "faithfulness above 0.90" and "answer relevance above 0.70" look like
# two measurements of the same thing, which is a fabricated disagreement inside
# a single sentence.
_COMPARATORS = frozenset(
    {
        "abov",
        "below",
        "at",
        "of",
        "to",
        "from",
        "than",
        "least",
        "most",
        "over",
        "under",
        "around",
        "about",
        "roughli",
        "approximatel",
        "nearli",
        "between",
        "up",
        "and",
        "or",
        "reach",
        "move",
        "rais",
        "spans",
        "span",
    }
)


@dataclass(frozen=True)
class Quantity:
    """A number with whatever the text said it measured.

    `context` is the stemmed words around the number, and it is the part that
    matters: 0.90 and 0.70 are only in conflict if they are quantifying the
    same thing, and "0.90 recall" against "0.70 chain completion" is two
    measurements, not a disagreement.
    """

    value: float
    unit: str
    raw: str
    context: frozenset[str]

    def comparable_to(self, other: Quantity, min_shared: int = 2) -> bool:
        """Same unit, and enough shared context to name the same measure.

        One shared word is not enough — "target", "production" and "score" each
        appear beside most numbers in this domain. Requiring two was the
        difference between a conflict detector that found the seeded
        disagreement and one that also reported four conflicts between metrics
        that were never in competition.
        """
        if self.unit != other.unit:
            return False
        return len(self.context & other.context) >= min_shared

    def differs_from(self, other: Quantity, tolerance: float) -> bool:
        scale = max(abs(self.value), abs(other.value)) or 1.0
        return abs(self.value - other.value) / scale > tolerance


# A number's context ends at the clause boundary, not at a fixed word count.
# "…a target at 0.70 chain completion rather than at 0.90 recall…" otherwise
# gives 0.90 the context words belonging to 0.70, and the two values then look
# like two measurements of chain completion — a disagreement between a sentence
# and itself.
_BOUNDARY_WORD = frozenset(
    {"rather", "instead", "while", "whereas", "but", "although", "because", "versus", "vs", "against", "than"}
)
_BOUNDARY_CHAR = frozenset({",", ";", ":", "(", ")", "—", "–", "|"})


def _clause_words(fragment: str, limit: int, *, from_end: bool) -> list[str]:
    """Words up to the nearest clause boundary, on one side of a number."""
    words = fragment.split()
    ordered = list(reversed(words)) if from_end else words
    taken: list[str] = []
    for word in ordered[:limit]:
        bare = word.strip("".join(_BOUNDARY_CHAR) + ".!?")
        if bare.lower() in _BOUNDARY_WORD or any(char in _BOUNDARY_CHAR for char in word) or _NUMBER.fullmatch(bare):
            break
        taken.append(bare)
    return taken


_RATE = re.compile(
    r"^\s*(?:\w+\s+){0,2}?per\s+(?P<over>week|month|quarter|year|day|hour|request|query|question|domain|team|system)",
    re.I,
)


def _rate_qualifier(after: str) -> str:
    """ "per quarter", "per request" — the denominator that changes the unit."""
    match = _RATE.match(after)
    return match.group("over").lower() if match else ""


def quantities(text: str, before_window: int = 6, after_window: int = 4) -> list[Quantity]:
    """Every number in `text`, with the words that say what it measures.

    Asymmetric windows because English is asymmetric here: the measure usually
    precedes the value ("faithfulness above 0.90") and the unit usually follows
    it ("0.70 chain completion"), so both sides are needed and the left side
    needs to be longer.
    """
    out: list[Quantity] = []
    for match in _NUMBER.finditer(text):
        raw_unit = (match.group("unit") or "").lower().strip()
        unit = _UNIT_ALIASES.get(raw_unit, raw_unit)
        rate = _rate_qualifier(text[match.end() :])
        if rate:
            # "200 annotations per quarter" and "150 annotations" are not two
            # measurements of the same thing, and reporting them as a
            # disagreement is how a conflict detector loses its credibility.
            # A rate is a different unit from a count.
            unit = f"{unit}/{rate}" if unit else f"per {rate}"
        before = _clause_words(text[: match.start()], before_window, from_end=True)
        after = _clause_words(text[match.end() :], after_window, from_end=False)
        context = frozenset(
            term for term in stem_set(" ".join(before + after)) if term not in _COMPARATORS and not term.isdigit()
        )
        try:
            value = float(match.group("value"))
        except ValueError:  # pragma: no cover - the regex guarantees a float
            continue
        out.append(Quantity(value=value, unit=unit, raw=match.group(0).strip(), context=context))
    return out


def is_claimlike(sentence: str, settings: Settings) -> bool:
    """Assertions only: no headings, questions, fragments or instructions.

    The verb list is an allowlist and allowlists are always incomplete, so a
    measured sentence counts as a claim whether or not its verb is recognised.
    That second rule is not a nicety: "We budget about 200 human judgements per
    quarter per domain" was silently dropped by the allowlist alone, and it is
    one half of the corroborated pair the whole corpus was built around.
    """
    stripped = sentence.strip()
    if stripped.startswith("#") or stripped.endswith("?"):
        return False
    body = _LIST_MARKER.sub("", stripped)
    if not (settings.claims.min_claim_chars <= len(body) <= settings.claims.max_claim_chars):
        return False
    if _VERB.search(body):
        return True
    return bool(quantities(body)) and len(body.split()) >= 6


def question_terms(sub_question: SubQuestion) -> frozenset[str]:
    """What a sentence is scored against — the seed queries, not the template.

    A sub-question's text is a template sentence: "What does {topic} cost to
    run, in money, compute or human time?" Scoring against all of it makes the
    denominator large and generic, and a relevant sentence then has to match two
    of a dozen mostly-scaffolding terms to clear the threshold.

    Measured, on the cost sub-question: the source titled "What RAG evaluation
    actually costs" was fetched, read, and produced **zero** claims, because
    sentences like "Judge inference is the dominant cost" matched exactly one
    of the template's ten stems. The seed queries — "cost budget spend" plus
    the topic — are the operational statement of what this sub-question is
    looking for, and scoring against them fixed that source and three others
    without loosening the threshold.
    """
    seeds = " ".join(sub_question.seed_queries).strip()
    return stem_set(seeds) if seeds else stem_set(sub_question.question)


def relevance(sentence: str, question_stems: frozenset[str]) -> float:
    """How much of the sub-question this sentence is actually about.

    Coverage of the *question's* terms rather than Jaccard: a sentence is
    naturally much longer than a question, so Jaccard punishes every long
    sentence for being long and the threshold ends up tuned to sentence length
    instead of to topicality.
    """
    if not question_stems:
        return 0.0
    sentence_stems = stem_set(sentence)
    return len(question_stems & sentence_stems) / len(question_stems)


_ADVERB = re.compile(r"\w+ly$", re.I)


def _subject_of(sentence: str) -> str:
    """The noun phrase before the sentence's first finite verb.

    A parser would do this properly. This is the 90% version: everything up to
    the first verb-like token, with a trailing adverb dropped, capped at six
    words. Beyond that cap it stops being a subject and starts being half a
    sentence, and substituting half a sentence into another one produces a
    claim that no source made.
    """
    words = sentence.split()
    for index, word in enumerate(words[:8]):
        if index and _VERB.fullmatch(word.strip(",.;:")):
            head = words[:index]
            while head and _ADVERB.match(head[-1]):
                head.pop()
            candidate = " ".join(head).strip(",.;:")
            if not (0 < len(head) <= 6) or not content_tokens(candidate):
                # "For each failed question we ask…" matches the verb list on
                # "failed" and yields the subject "For each" — function words
                # with no referent. A subject with no content word is not a
                # subject.
                return ""
            return candidate
    return ""


def _decontextualise(sentence: str, previous: str, section: str) -> str:
    """Substitute a leading demonstrative for its antecedent, once.

    "That is reasonable for single-hop workloads" is unusable as a standalone
    claim and becomes actively misleading once it is rendered under a heading
    it did not come from. Replacing the pronoun with the previous sentence's
    subject gives a grammatical, checkable statement — and when no subject can
    be identified, the sentence is left exactly as it was rather than being
    given one. An invented subject is a fabricated claim, which is worse than
    an unresolved pronoun.
    """
    match = _DEMONSTRATIVE.match(sentence)
    if not match:
        return sentence
    rest = sentence[match.end() :]
    if not rest:
        return sentence
    subject = _subject_of(previous)
    if not subject or subject.lower() in _PRONOUNS:
        # "We find that…" has "We" for a subject, and substituting it gives
        # "We contradicts the common assumption" — ungrammatical and, worse,
        # attributed to the wrong thing. A pronoun is not an antecedent.
        subject = section if 1 < len(section.split()) <= 6 else ""
    if not subject:
        return sentence
    return f"{subject} {rest}"


_CLAUSE_SPLIT = re.compile(r";\s+")
_DEICTIC = frozenset(
    {
        "below",
        "above",
        "otherwise",
        "however",
        "therefore",
        "then",
        "so",
        "thus",
        "hence",
        "instead",
        "conversely",
        "likewise",
        "meanwhile",
        "besides",
        "moreover",
    }
)


def independent_clauses(sentence: str, min_words: int = 5) -> list[str]:
    """Split a sentence at semicolons joining two independent clauses.

    A semicolon in prose almost always separates two complete statements, and
    keeping them as one claim dilutes both. Measured: the corpus's clearest
    recommendation — "We recommend a production retrieval target of 0.90 recall
    at k equals 10; below that, generation quality is bounded by what the
    retriever failed to find" — scored just under the grouping threshold
    against the source that disagrees with it, purely because of the trailing
    clause, and the seeded conflict went unreported.

    Each clause is returned **exactly as it appears in the source**, with no
    punctuation added back. The quote has to survive `report/checks.py`'s
    verbatim-substring test, and an appended full stop is enough to fail it —
    which it did, silently, until the gate caught it.
    """
    parts = [part.strip() for part in _CLAUSE_SPLIT.split(sentence) if part.strip()]
    if len(parts) < 2 or any(len(part.split()) < min_words for part in parts):
        return [sentence]
    head, *rest = parts
    # A clause opening with a deictic adverb points back at the clause before
    # it and means nothing alone: "below that, generation quality is bounded by
    # what the retriever failed to find" reads in a report as a claim about
    # nothing in particular. Those stay attached to nothing and are dropped
    # rather than published as standalone findings.
    return [head, *(part for part in rest if part.split()[0].strip(",").lower() not in _DEICTIC)]


def paragraphs(text: str) -> list[tuple[str, str]]:
    """`(section, paragraph)` pairs, with hard-wrapped lines rejoined.

    Sentence splitting has to happen over a paragraph, never over a line. Every
    source in the corpus — and every readability extraction and PDF page — is
    wrapped somewhere, and splitting per line silently truncates most claims
    mid-clause. The resulting "claims" are grammatical-looking fragments that
    score well on relevance and mean nothing.
    """
    out: list[tuple[str, str]] = []
    section = ""
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            out.append((section, " ".join(buffer)))
            buffer.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped.startswith("#"):
            flush()
            section = stripped.lstrip("# ").strip()
            continue
        if _LIST_MARKER.match(stripped):
            # A list item is its own unit: joining it to the previous line
            # would glue two unrelated statements into one sentence.
            flush()
            buffer.append(_LIST_MARKER.sub("", stripped))
            flush()
            continue
        buffer.append(stripped)
    flush()
    return out


def _confidence(sentence: str, score: float, has_numbers: bool) -> float:
    """How much weight this claim carries, before any corroboration.

    Hedged language lowers it, quantities raise it, and a first-person report
    ("we measured") raises it slightly — an experience report is weaker than a
    controlled result and stronger than an unsourced assertion.
    """
    confidence = 0.35 + 0.4 * min(score, 1.0)
    if has_numbers:
        confidence += 0.15
    if _FIRST_PERSON.search(sentence):
        confidence += 0.05
    if _HEDGE.search(sentence):
        confidence -= 0.15
    return round(max(0.05, min(0.99, confidence)), 3)


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #


def extract_claims(document: Document, sub_question: SubQuestion, settings: Settings) -> list[Claim]:
    """The heuristic extractor: relevant, assertive, deduplicated sentences."""
    question_stems = question_terms(sub_question)
    section = ""
    previous = ""
    scored: list[tuple[float, Claim]] = []

    for block_section, paragraph in paragraphs(document.text):
        if block_section != section:
            section = block_section
            previous = ""
        for whole in split_sentences(paragraph):
            for sentence in independent_clauses(whole):
                if not is_claimlike(sentence, settings):
                    previous = sentence
                    continue
                score = relevance(sentence, question_stems)
                if score < settings.claims.min_relevance:
                    previous = sentence
                    continue
                text = _decontextualise(sentence, previous, section)
                found = quantities(sentence)
                scored.append(
                    (
                        score,
                        Claim.make(
                            sub_question_id=sub_question.id,
                            source_id=document.source.source_id,
                            text=text,
                            quote=sentence,
                            section=section,
                            confidence=_confidence(sentence, score, bool(found)),
                            quantities=tuple(q.raw for q in found),
                        ),
                    )
                )
                previous = sentence

    claims = _dedupe(scored, settings.claims.max_claims_per_document)
    CLAIMS.labels(kind=document.source.kind.value).inc(len(claims))
    return claims


def _dedupe(scored: list[tuple[float, Claim]], limit: int) -> list[Claim]:
    """Best first, near-duplicates dropped.

    A document routinely states its headline finding twice — once in the
    summary, once in the discussion — and two copies of one claim from one
    source looks exactly like corroboration to the grouping stage.
    """
    scored.sort(key=lambda item: (-item[0], -item[1].confidence, item[1].claim_id))
    kept: list[Claim] = []
    seen: list[frozenset[str]] = []
    for _, claim in scored:
        signature = stem_set(claim.quote)
        if any(jaccard(signature, other) > 0.8 for other in seen):
            continue
        kept.append(claim)
        seen.append(signature)
        if len(kept) >= limit:
            break
    return kept


# --------------------------------------------------------------------------- #
# the LLM extractor
# --------------------------------------------------------------------------- #

_SYSTEM = (
    "You extract factual claims from a source document. Return JSON of the form "
    '{"claims": [{"text": "...", "quote": "...", "section": "..."}]}. '
    "Every `quote` MUST be a verbatim substring of the document. `text` is the same "
    "claim written to stand alone, with pronouns resolved. Extract only claims that "
    "bear on the question. Never add information the document does not contain."
)


def extract_claims_llm(
    document: Document,
    sub_question: SubQuestion,
    settings: Settings,
    chat: object,
) -> list[Claim]:
    """LLM extraction with a verbatim-quote check on every claim.

    The check is the whole design. An LLM asked for quotes will occasionally
    produce a *plausible* quote — correct in substance, absent from the text —
    and that is precisely the failure that makes a cited report worthless. Any
    claim whose quote is not a substring of the document is dropped, counted,
    and logged; if that leaves nothing, the heuristic extractor runs instead,
    so a degraded model produces fewer claims rather than fabricated ones.
    """
    complete_json = getattr(chat, "complete_json", None)
    if complete_json is None:  # pragma: no cover - guarded by the caller
        return extract_claims(document, sub_question, settings)

    prompt = (
        f"Question: {sub_question.question}\n\n"
        f"Source: {document.source.title}\n\n"
        f"Document:\n{document.text[:12000]}\n\n"
        f"Extract at most {settings.claims.max_claims_per_document} claims."
    )
    try:
        raw = complete_json(_SYSTEM, prompt, settings.llm.max_output_tokens)
        payload = json.loads(raw)
        items = payload.get("claims", []) if isinstance(payload, dict) else []
    except Exception as exc:
        log.warning("claim_extraction_failed", source=document.source.source_id, error=str(exc)[:200])
        return extract_claims(document, sub_question, settings)

    haystack = " ".join(document.text.split())
    claims: list[Claim] = []
    fabricated = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        quote = " ".join(str(item.get("quote", "")).split())
        text = str(item.get("text", "")).strip() or quote
        if not quote or quote not in haystack:
            fabricated += 1
            continue
        found = quantities(quote)
        claims.append(
            Claim.make(
                sub_question_id=sub_question.id,
                source_id=document.source.source_id,
                text=text,
                quote=quote,
                section=str(item.get("section", "")),
                confidence=_confidence(quote, relevance(quote, question_terms(sub_question)), bool(found)),
                quantities=tuple(q.raw for q in found),
            )
        )
    if fabricated:
        log.warning("quote_not_in_source", source=document.source.source_id, dropped=fabricated)
    if not claims:
        return extract_claims(document, sub_question, settings)
    CLAIMS.labels(kind=document.source.kind.value).inc(len(claims))
    return claims[: settings.claims.max_claims_per_document]


def claim_terms(claim: Claim) -> list[str]:
    """The stemmed content of a claim — used by grouping and by the eval."""
    return stems(claim.text)
