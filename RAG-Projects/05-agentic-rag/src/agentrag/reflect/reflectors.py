"""Self-RAG-style reflection, as structured judgements rather than tokens.

The original Self-RAG (Asai et al., 2023) fine-tunes a model to emit special
reflection tokens — `[Retrieval]`, `[IsREL]`, `[IsSUP]`, `[IsUSE]` — inline
with generation, so reflection costs nothing extra and the decoder can branch
on it directly. This implementation does the same four judgements as separate
structured calls against an off-the-shelf model, or deterministically offline.
`docs/ARCHITECTURE.md` argues the trade-off honestly; the short version is that
you cannot fine-tune reflection tokens into a model you call over an API, and
the separated version buys auditability that inline tokens do not have.

Two implementations of each judgement, behind one protocol:

* **Heuristic** — deterministic, free, no key. Lexical overlap, numeric
  agreement and query-shape analysis. It is not as good as a model at
  semantics and the docs never claim it is. It exists so the graph's control
  flow — which is what this system is actually about — can be tested,
  demonstrated and CI-gated without a network.
* **LLM** — a structured call per judgement, parsed into the same typed value.
  A parse failure degrades to the heuristic rather than to an exception,
  because a reflection step that can take the request down is worse than one
  that is occasionally coarse.

Every judgement returns a `Reflection` carrying its verdict, a confidence, a
reason and which judge produced it. The reason is what an operator reads in
the trace when the routing looks wrong.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Protocol

from agentrag.chat import ChatModel
from agentrag.logging_setup import get_logger
from agentrag.models import (
    Passage,
    Reflection,
    RetrievalNeed,
    RetrievalQuality,
    SupportLevel,
    Usefulness,
)
from agentrag.settings import ReflectionSettings
from agentrag.textutils import content_tokens, light_stem, normalise_numbers, split_sentences

log = get_logger(__name__)

# A quantity, in digits OR in words. Requiring a digit made ISUSE call "Security
# logs are retained for one year." -- a complete, correct, fully-supported
# answer -- only "partial", and the agent then spent both its refinements
# regenerating the same sentence. Fifteen steps for a single-pass question.
_QUANTITY = re.compile(
    r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|"
    r"forty|fifty|sixty|ninety|hundred|thousand|million|billion|half|quarter)\b",
    re.I,
)

# How many of the query's highest-weight terms decide relevance. Three, because
# a topic is usually pinned by two or three nouns and a fourth starts adding
# the request's framing back in.
SALIENT_TERMS = 3

# Query shapes that do not need a corpus. Arithmetic, definitions of general
# terms, greetings, and anything the user has already supplied in full.
_SELF_CONTAINED = (
    re.compile(r"^\s*(?:what\s+is\s+)?[-+\d\s().*/^%]+\??\s*$", re.I),  # 2+2, what is 17*3
    re.compile(r"\b(?:hello|hi|thanks|thank you|good (?:morning|afternoon))\b", re.I),
    re.compile(r"\bwhat\s+(?:is|are)\s+(?:the\s+)?(?:square root|percentage|sum|product)\b", re.I),
    # Arithmetic written in words. "What is 4830000 minus 4410000?" and
    # "Calculate 15 percent of 240000" are as self-contained as "17 * 23", and
    # without these the agent retrieved first -- which, on a corpus whose
    # reports contain both figures, returned a passage quoting them and made a
    # calculation look like a citation.
    re.compile(
        r"^\s*(?:calculate|compute|what\s+is)\s+[\d,.]+\s+"
        r"(?:plus|minus|times|divided\s+by|multiplied\s+by)\s+[\d,.]+\s*\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:calculate|compute|what\s+is)\s+[\d,.]+\s*(?:%|percent|per\s+cent)\s+of\s+[\d,.]+\s*\??\s*$",
        re.I,
    ),
)

# Words that point at a *private* corpus: possessives, internal nouns, and
# references to document structure. These are what make a query need retrieval.
_INTERNAL_MARKERS = frozenset(
    """
    our we us company internal policy policies contract contracts agreement agreements
    report reports section clause appendix exhibit schedule invoice quarter quarterly
    revenue headcount vendor vendors supplier customer sla uptime retention onboarding
    handbook runbook postmortem incident roadmap okr budget spend
    """.split()
)

# Verbs that instruct the AGENT rather than describe the subject. "Retrieve
# last quarter's revenue and calculate the growth rate" is about revenue and
# growth; "retrieve" and "calculate" are addressed to the system and appear in
# no document. Counting them as content terms made every passage look like it
# covered a third of the question at best, so ISREL dropped all of them and
# CRAG graded a perfectly good retrieval INCORRECT.
_INSTRUCTION_VERBS = frozenset(
    """
    retrieve fetch find get look search show tell give list calculate compute work out
    figure determine check confirm summarise summarize compare explain describe provide
    """.split()
)

_PRONOUNS = frozenset({"it", "its", "they", "them", "their", "this", "that", "these", "those", "he", "she"})


# Citation markup is not answer content. Leaving it in made "[tool:1]"
# contribute the figure 1 to the answer's numbers, which then appeared in no
# passage, which made every cited answer "not_supported" -- the numeric check
# working exactly as designed on text it should never have seen.
_CITATION = re.compile(r"\[[^\[\]]{1,200}?\]")


def strip_citations(text: str) -> str:
    return _CITATION.sub(" ", text)


def _stems(text: str) -> set[str]:
    return {light_stem(t) for t in content_tokens(normalise_numbers(text))}


# A number, without the punctuation that follows it. `\d[\d,.]*` captures the
# sentence-final full stop too, so "391." never equalled "391" and every answer
# ending in a figure -- which in this domain is most of them -- failed its
# support check. Thousands separators are stripped so 1,234 == 1234.
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


# Spelled-out quantities are figures too, and this corpus is full of them:
# "within one hour", "fifteen percent", "90 days". Without this, an answer
# saying "retained for seven years" against context saying "retained for one
# year" contains no digits at all, shares every other token, and passes the
# support check -- a wrong figure with a citation attached, which is precisely
# the failure this check exists to catch.
_WORD_NUMBERS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    "million": "1000000",
}
_WORD_NUMBER = re.compile(r"\b(" + "|".join(_WORD_NUMBERS) + r")\b", re.I)


def _numbers(text: str) -> set[str]:
    digits = {m.replace(",", "").rstrip(".") for m in _NUMBER.findall(text)}
    return digits | {_WORD_NUMBERS[m.lower()] for m in _WORD_NUMBER.findall(text)}


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(len(a), 1)


class Reflector(Protocol):
    """The four Self-RAG judgements plus the CRAG set-level grade."""

    @property
    def name(self) -> str: ...

    def needs_retrieval(self, query: str) -> Reflection: ...

    def grade_passage(self, query: str, passage: Passage) -> Reflection: ...

    def grade_set(self, query: str, passages: list[Passage]) -> Reflection: ...

    def supported(self, answer: str, passages: list[Passage]) -> Reflection: ...

    def useful(self, query: str, answer: str) -> Reflection: ...


class HeuristicReflector:
    """Deterministic reflection. Offline, free, and honest about being lexical."""

    name = "heuristic"

    def __init__(
        self,
        settings: ReflectionSettings,
        probe: Callable[[str], float] | None = None,
        idf: Callable[[str], float] | None = None,
    ) -> None:
        self._s = settings
        # Both injected rather than imported, so the reflector stays
        # independent of the index: `probe` answers "does the corpus look like
        # it has this?", `idf` weights terms by how much they discriminate.
        self._probe = probe
        self._idf = idf

    def _subject_terms(self, query: str) -> set[str]:
        """The query's content terms: instructions to the agent removed."""
        return {t for t in _stems(query) if t not in _INSTRUCTION_VERBS}

    def _weighted_overlap(self, wanted: set[str], have: set[str]) -> float:
        if not wanted:
            return 1.0
        if self._idf is None:
            return _overlap(wanted, have)
        weights = {t: self._idf(t) for t in wanted}
        matchable = [t for t, w in weights.items() if w > 0.0]
        total = sum(weights[t] for t in matchable)
        if total <= 0.0:
            # No query term appears anywhere in the corpus. Nothing in it can
            # be relevant, and saying so is the honest answer -- CRAG turns
            # this into INCORRECT and the agent looks outside.
            return 0.0
        # Judged against the query's most discriminating terms, not all of
        # them. A compound request -- "retrieve last quarter's revenue figures
        # and calculate the QoQ growth rate" -- has seven content terms and no
        # single passage covers more than two, so whole-query coverage marked
        # every passage irrelevant and CRAG then graded a perfectly good
        # retrieval INCORRECT. Self-RAG's ISREL asks whether a passage provides
        # useful information for the question, and a partial contribution is
        # useful; the top terms are what decide the topic.
        salient = sorted(matchable, key=lambda t: -weights[t])[:SALIENT_TERMS]
        salient_total = sum(weights[t] for t in salient) or 1.0
        covered = sum(weights[t] for t in set(salient) & have) / salient_total
        # Scaled by how many salient terms the corpus can match at all, not by
        # what fraction of the whole query it can match. The difference matters:
        # "retrieve last quarter's revenue figures and calculate the QoQ growth
        # rate" has six words that appear in no document -- "retrieve",
        # "calculate", "figures", "last", "qoq", "growth" -- but they are the
        # *task*, not the subject, and discounting by them marked the revenue
        # sections irrelevant. "What is our policy on cancelling it early?" has
        # one matchable term in total, and one term is not enough to call a
        # passage relevant on.
        confidence = min(1.0, len(matchable) / SALIENT_TERMS)
        return covered * confidence

    # -- ISRET --------------------------------------------------------------- #

    def needs_retrieval(self, query: str) -> Reflection:
        """Does this query need the corpus?

        Scored, not classified, with an UNCERTAIN band in the middle that
        routes to retrieval. Retrieving unnecessarily costs a little latency;
        not retrieving when needed produces a confident answer from parametric
        memory about a private corpus, which is the worse error by a wide
        margin. The asymmetry is deliberate and is why the band exists.
        """
        stripped = query.strip()
        for pattern in _SELF_CONTAINED:
            if pattern.search(stripped):
                return Reflection(
                    kind="isret",
                    verdict=RetrievalNeed.NOT_NEEDED.value,
                    confidence=0.9,
                    reason="self-contained query (arithmetic or general knowledge); no corpus needed",
                    judge=self.name,
                )
        terms = _stems(query)
        markers = terms & _INTERNAL_MARKERS
        # The baseline is 0.5 -- UNCERTAIN, which retrieves. Signals raise it;
        # only the self-contained patterns above lower it to NOT_NEEDED.
        #
        # An earlier version started at 0.0 and required a keyword to reach
        # NEEDED, and it therefore skipped retrieval for "what is the expense
        # approval threshold above which the Finance Director must approve?"
        # -- a question whose answer is a section heading in the corpus -- and
        # answered "I don't know". That is the "agent always says retrieval
        # unnecessary" failure mode, produced by an implementation that
        # contradicted its own stated asymmetry. A keyword list cannot enumerate
        # what a corpus is about; the default has to be to look.
        score = 0.5
        reasons: list[str] = []
        if markers:
            score += min(0.3, 0.15 * len(markers))
            reasons.append(f"internal markers {sorted(markers)}")
        if re.search(r"\bsection\s+[\dA-Z.]+|\bclause\s+[\dA-Z.]+", query, re.I):
            score += 0.2
            reasons.append("names a document location")
        if re.search(r"\b(?:20\d{2}|Q[1-4]|fy\d{2,4})\b", query, re.I):
            score += 0.1
            reasons.append("names a period")
        if any(p in query.lower().split() for p in _PRONOUNS):
            score += 0.05
            reasons.append("contains an unresolved reference")
        if self._probe is not None:
            # A cheap lexical probe against the corpus: does anything in it
            # look like a match? This is the signal a keyword list is a poor
            # proxy for, and it costs one BM25 pass -- no embedding call, no
            # context tokens, no grading.
            best = self._probe(query)
            if best >= 0.35:
                score += 0.25
                reasons.append(f"corpus has a candidate match ({best:.2f})")
            elif best <= 0.05:
                score -= 0.15
                reasons.append(f"corpus has no lexical match ({best:.2f})")
        score = min(max(score, 0.0), 1.0)

        if score >= self._s.retrieval_needed_at:
            verdict = RetrievalNeed.NEEDED
        elif score < self._s.retrieval_not_needed_below:
            verdict = RetrievalNeed.NOT_NEEDED
        else:
            verdict = RetrievalNeed.UNCERTAIN
        return Reflection(
            kind="isret",
            verdict=verdict.value,
            confidence=round(score, 3),
            reason="; ".join(reasons) or "no specific signal; defaulting to retrieval",
            judge=self.name,
        )

    # -- ISREL --------------------------------------------------------------- #

    def grade_passage(self, query: str, passage: Passage) -> Reflection:
        """Is this passage relevant to the query?

        Content-term coverage, with a bonus when a number in the query appears
        in the passage. The numeric check matters because a query naming a
        figure is usually asking to confirm or use that exact figure, and a
        passage carrying a different one is actively misleading rather than
        merely unhelpful.
        """
        q = self._subject_terms(query)
        # The document's title is part of what a section is about: "Revenue"
        # inside "Quarterly Business Review — Q3 FY2025" is a quarterly revenue
        # section, and the body never says so.
        p = _stems(f"{passage.chunk.doc_title} {passage.chunk.heading} {passage.chunk.text}")
        if passage.external:
            # Corpus IDF cannot grade a web result. The terms that sent the
            # agent to the web are, by construction, the ones the corpus does
            # not contain -- they weigh zero, so every external passage scored
            # 0.00 and was dropped, leaving the entire CRAG fallback branch
            # implemented but unable to contribute a single citation. Plain
            # overlap is the honest measure when no term statistics apply.
            coverage = _overlap(q, p)
        else:
            coverage = self._weighted_overlap(q, p)
        q_numbers = _numbers(query)
        numeric = ""
        if q_numbers:
            shared = q_numbers & _numbers(passage.chunk.text)
            if shared:
                coverage = min(1.0, coverage + 0.25)
                numeric = f"; shares {sorted(shared)}"
        relevant = coverage >= self._s.relevance_threshold
        return Reflection(
            kind="isrel",
            verdict="relevant" if relevant else "irrelevant",
            confidence=round(coverage, 3),
            reason=f"covers {coverage:.0%} of the query's content terms{numeric}",
            judge=self.name,
            target=passage.locator,
        )

    # -- CRAG ---------------------------------------------------------------- #

    def grade_set(self, query: str, passages: list[Passage]) -> Reflection:
        """CORRECT / AMBIGUOUS / INCORRECT over the retrieved set.

        Two signals, not one: the *fraction* of passages judged relevant, and
        the *best* passage's score. A set where one passage is clearly on
        target is CORRECT even if the other five are noise — that is a normal,
        good retrieval — whereas a set where everything is middling is
        AMBIGUOUS, which is precisely the case a rewrite can fix.
        """
        if not passages:
            return Reflection(
                kind="crag",
                verdict=RetrievalQuality.INCORRECT.value,
                confidence=1.0,
                reason="nothing retrieved",
                judge=self.name,
            )
        relevant = [p for p in passages if p.relevant]
        fraction = len(relevant) / len(passages)
        best = max((p.relevance_score for p in passages), default=0.0)
        if relevant and (fraction >= self._s.crag_correct_at or best >= 0.6):
            verdict, reason = RetrievalQuality.CORRECT, f"{len(relevant)}/{len(passages)} relevant, best {best:.2f}"
        elif fraction < self._s.crag_incorrect_below and best < 0.35:
            verdict, reason = (
                RetrievalQuality.INCORRECT,
                f"only {len(relevant)}/{len(passages)} relevant and best {best:.2f} — the corpus looks like it does not cover this",
            )
        else:
            verdict, reason = (
                RetrievalQuality.AMBIGUOUS,
                f"{len(relevant)}/{len(passages)} relevant, best {best:.2f} — partial match, worth a rewrite",
            )
        return Reflection(
            kind="crag", verdict=verdict.value, confidence=round(max(fraction, best), 3), reason=reason, judge=self.name
        )

    # -- ISSUP --------------------------------------------------------------- #

    def supported(self, answer: str, passages: list[Passage]) -> Reflection:
        """Is the answer supported by the retrieved context?

        Each sentence is checked against each passage SEPARATELY, never against
        the concatenation: a sentence assembled from fragments of two unrelated
        passages scores perfectly against the concatenation, and a sentence
        assembled from fragments of two unrelated passages is exactly what
        invention looks like.

        A sentence containing a figure absent from every passage scores zero,
        not "lower". An answer saying "90 days" against context saying "30
        days" shares every other token and would otherwise pass.
        """
        answer = strip_citations(answer)
        sentences = [s for s in split_sentences(answer) if len(s.strip()) >= 15]
        if not sentences:
            return Reflection(
                kind="issup",
                verdict=SupportLevel.NOT.value,
                confidence=0.0,
                reason="no checkable claims",
                judge=self.name,
            )
        if not passages:
            return Reflection(
                kind="issup",
                verdict=SupportLevel.NOT.value,
                confidence=0.0,
                reason="no context to support it",
                judge=self.name,
            )
        contexts = [(_stems(p.chunk.text), _numbers(p.chunk.text)) for p in passages]
        scores: list[float] = []
        for sentence in sentences:
            terms, nums = _stems(sentence), _numbers(sentence)
            best = 0.0
            for ctx_terms, ctx_nums in contexts:
                if nums - ctx_nums:
                    continue  # a figure this passage does not contain
                best = max(best, _overlap(terms, ctx_terms))
            scores.append(best)
        mean = sum(scores) / len(scores)
        supported = sum(1 for s in scores if s >= self._s.support_threshold)
        if supported == len(scores):
            verdict = SupportLevel.FULLY
        elif supported:
            verdict = SupportLevel.PARTIALLY
        else:
            verdict = SupportLevel.NOT
        return Reflection(
            kind="issup",
            verdict=verdict.value,
            confidence=round(mean, 3),
            reason=f"{supported}/{len(scores)} sentences traceable to a single passage",
            judge=self.name,
        )

    # -- ISUSE --------------------------------------------------------------- #

    def useful(self, query: str, answer: str) -> Reflection:
        """Does the answer address the question?

        Question-framing words are removed first: "how many days' notice does
        Acme require?" contains "how" and "many", which appear in no answer,
        and without removing them every answer is penalised by an amount that
        depends only on the question's phrasing.
        """
        framing = {
            "what",
            "which",
            "who",
            "whom",
            "whose",
            "when",
            "where",
            "why",
            "how",
            "many",
            "much",
            "does",
            "did",
            "do",
            "is",
            "are",
            "was",
            "were",
            "will",
            "would",
            "can",
            "could",
            "should",
            "tell",
            "describe",
            "explain",
            "list",
            "name",
            "give",
            "show",
        }
        wanted = _stems(query) - framing
        if not wanted:
            return Reflection(
                kind="isuse",
                verdict=Usefulness.USEFUL.value,
                confidence=1.0,
                reason="nothing to cover",
                judge=self.name,
            )
        answer = strip_citations(answer)
        if not answer.strip():
            return Reflection(
                kind="isuse",
                verdict=Usefulness.NOT_USEFUL.value,
                confidence=0.0,
                reason="empty answer",
                judge=self.name,
            )
        coverage = _overlap(wanted, _stems(answer))
        wants_number = bool(re.search(r"\bhow (?:much|many|long)\b|\bwhat is the (?:total|rate|growth)\b", query, re.I))
        if wants_number and not _QUANTITY.search(answer):
            return Reflection(
                kind="isuse",
                verdict=Usefulness.PARTIAL.value,
                confidence=round(coverage, 3),
                reason="the question asks for a quantity and the answer contains no figure",
                judge=self.name,
            )
        verdict = (
            Usefulness.USEFUL
            if coverage >= 0.5
            else (Usefulness.PARTIAL if coverage >= 0.25 else Usefulness.NOT_USEFUL)
        )
        return Reflection(
            kind="isuse",
            verdict=verdict.value,
            confidence=round(coverage, 3),
            reason=f"covers {coverage:.0%} of the question's content terms",
            judge=self.name,
        )


# --------------------------------------------------------------------------- #
# the model-backed reflector
# --------------------------------------------------------------------------- #

_ISRET = """You decide whether a question requires searching a private document corpus.

The corpus contains one organisation's internal documents: contracts, policies, reports.

Answer with JSON only: {"verdict": "needed"|"not_needed"|"uncertain", "confidence": 0.0-1.0, "reason": "<one clause>"}

"needed" — the answer depends on this organisation's own documents.
"not_needed" — general knowledge or arithmetic; no private document could change the answer.
"uncertain" — you cannot tell. Prefer this over guessing: retrieving needlessly is cheap,
answering a corpus question from memory is not."""

_ISREL = """You judge whether a passage is relevant to a question.

Answer with JSON only: {"verdict": "relevant"|"irrelevant", "confidence": 0.0-1.0, "reason": "<one clause>"}

A passage is relevant only if it contains information that helps answer THIS question.
Sharing a topic is not enough."""

_CRAG = """You grade a whole set of retrieved passages against a question.

Answer with JSON only: {"verdict": "correct"|"ambiguous"|"incorrect", "confidence": 0.0-1.0, "reason": "<one clause>"}

"correct" — at least one passage clearly answers the question.
"ambiguous" — the passages are on topic but do not settle it; a better query might.
"incorrect" — the corpus does not appear to cover this at all."""

_ISSUP = """You judge whether an answer is supported by the given context.

Answer with JSON only: {"verdict": "fully_supported"|"partially_supported"|"not_supported", "confidence": 0.0-1.0, "reason": "<one clause>"}

Every figure, date and name in the answer must appear in the context. A single figure that
does not appear makes the answer not_supported, however well the rest matches."""

_ISUSE = """You judge whether an answer actually answers the question.

Answer with JSON only: {"verdict": "useful"|"partial"|"not_useful", "confidence": 0.0-1.0, "reason": "<one clause>"}

A refusal that correctly states the corpus does not cover the question is "useful"."""


class LLMReflector:
    """Structured reflection calls, degrading to the heuristic on any failure."""

    def __init__(
        self, model: ChatModel, settings: ReflectionSettings, fallback: HeuristicReflector | None = None
    ) -> None:
        self._model = model
        self._s = settings
        self._fallback = fallback or HeuristicReflector(settings)

    @property
    def name(self) -> str:
        return f"llm:{self._model.name}"

    def _judge(self, kind: str, system: str, user: str, allowed: set[str], target: str = "") -> Reflection | None:
        try:
            raw = self._model.complete(system, user, 200)
        except Exception as exc:
            log.warning("reflection_call_failed", kind=kind, error=str(exc)[:200])
            return None
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            log.warning("reflection_unparseable", kind=kind, raw=raw[:200])
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            log.warning("reflection_unparseable", kind=kind, raw=raw[:200])
            return None
        verdict = str(data.get("verdict", "")).strip().lower()
        if verdict not in allowed:
            # A verdict outside the closed set is a parse failure, not a new
            # category. Accepting it would put an unhandled value into a branch
            # condition, which is how an agent silently stops reflecting.
            log.warning("reflection_out_of_domain", kind=kind, verdict=verdict[:40])
            return None
        try:
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        return Reflection(
            kind=kind,  # type: ignore[arg-type]
            verdict=verdict,
            confidence=min(max(confidence, 0.0), 1.0),
            reason=str(data.get("reason", ""))[:300],
            judge=self.name,
            target=target,
        )

    def needs_retrieval(self, query: str) -> Reflection:
        allowed = {v.value for v in RetrievalNeed}
        return self._judge("isret", _ISRET, f"QUESTION: {query}", allowed) or self._fallback.needs_retrieval(query)

    def grade_passage(self, query: str, passage: Passage) -> Reflection:
        user = f"QUESTION: {query}\n\nPASSAGE [{passage.locator}]:\n{passage.chunk.text[:1500]}"
        return self._judge(
            "isrel", _ISREL, user, {"relevant", "irrelevant"}, passage.locator
        ) or self._fallback.grade_passage(query, passage)

    def grade_set(self, query: str, passages: list[Passage]) -> Reflection:
        if not passages:
            return self._fallback.grade_set(query, passages)
        rendered = "\n\n".join(f"[{p.locator}] {p.chunk.text[:600]}" for p in passages[:8])
        allowed = {v.value for v in RetrievalQuality}
        return self._judge(
            "crag", _CRAG, f"QUESTION: {query}\n\nPASSAGES:\n{rendered}", allowed
        ) or self._fallback.grade_set(query, passages)

    def supported(self, answer: str, passages: list[Passage]) -> Reflection:
        rendered = "\n\n".join(f"[{p.locator}] {p.chunk.text[:800]}" for p in passages[:8])
        allowed = {v.value for v in SupportLevel}
        return self._judge(
            "issup", _ISSUP, f"CONTEXT:\n{rendered}\n\nANSWER:\n{answer}", allowed
        ) or self._fallback.supported(answer, passages)

    def useful(self, query: str, answer: str) -> Reflection:
        allowed = {v.value for v in Usefulness}
        return self._judge(
            "isuse", _ISUSE, f"QUESTION: {query}\n\nANSWER:\n{answer}", allowed
        ) or self._fallback.useful(query, answer)


def build_reflector(
    settings: ReflectionSettings,
    model: ChatModel | None,
    probe: Callable[[str], float] | None = None,
    idf: Callable[[str], float] | None = None,
) -> Reflector:
    heuristic = HeuristicReflector(settings, probe, idf)
    if settings.provider == "llm" and model is not None:
        return LLMReflector(model, settings, heuristic)
    return heuristic
