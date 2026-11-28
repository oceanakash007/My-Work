"""Answer generation with per-claim citations.

The contract with the generator, whichever one runs: **every sentence of the
answer carries the locators it rests on**, in the form ``[doc_id § heading]``.
A claim that rests on two documents carries two. A claim that cannot be traced
to any retrieved section does not go in the answer.

Two generators.

**Model-backed.** The prompt presents the context grouped by document, each
section labelled with its locator, and demands the citation form after every
sentence. The output is parsed; a sentence with no citation is kept but
flagged, and the citation-coverage metric counts it against the answer. A
citation naming a locator that was not in the context is dropped -- a model
will occasionally cite ``[contract-99 § Termination]`` for a document it
never saw, and that is a fabricated citation, which is worse than none.

**Extractive.** Selects sentences from the retrieved parents by overlap with
the question and attaches the locator of the parent each came from. Faithful
by construction; every claim's citation is exact because the sentence was
lifted from the cited section. It cannot synthesise, so for a decomposed
question it produces a *structured comparison* -- one entry per document, each
cited -- rather than prose, and says so.

The synthesis step for decomposed questions is where the cross-document
attribution actually lives. Each sub-answer already carries per-document
citations; synthesis keeps them, so a final claim like "seven of the nine
contracts allow termination for convenience" is cited to all seven.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple

from docrag.generation.chat import ChatModel
from docrag.logging_setup import get_logger
from docrag.models import Answer, Claim, Decomposition, RetrievalTrace, SourceGroup, SubAnswer
from docrag.retrieval.search import parents_text
from docrag.settings import Settings
from docrag.telemetry import ABSTENTIONS, DOCUMENTS_CITED
from docrag.textutils import proper_noun_spans, split_sentences, stem_set, stems

log = get_logger(__name__)

_CITE = re.compile(r"\[([^\[\]]+?\s§\s[^\[\]]+?)\]")
_QUANTITY = re.compile(
    r"(?:\$\s?\d|\d[\d,.]*\s*(?:%|percent|days?|months?|years?|weeks?|hours?|dollars?|million|thousand)\b|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|sixty|ninety)"
    r"(?:-\w+)?\s+(?:percent|days?|months?|years?|weeks?))",
    re.I,
)
WEAK_RATIO = 0.6
PHRASE_BONUS = 0.5
QUANTITY_BONUS = 0.10
QUANTITY_TIEBREAK = 0.03
PER_DOCUMENT_BAND = 0.75
PHRASE_WINDOW = 3  # content tokens; "terminate this agreement for convenience" is a gap of 2


class _Candidate(NamedTuple):
    """One scored sentence.

    ``overlap`` counts every question term, names included, and is what the
    relevance floor and the tie-break use. ``rank`` is what the ordering
    uses: content terms only, plus the phrase and quantity bonuses.
    ``content`` alone is the sub-answer's confidence, because "how much of
    the question's substance does this document actually address" is the
    quantity that is comparable across documents.
    """

    overlap: float
    rank: float
    content: float
    sentence: str
    locator: str
    doc_id: str


SYSTEM = """You answer questions from retrieved document sections.

The context is grouped BY DOCUMENT. Every section is labelled with a locator
of the form [doc_id § heading].

Rules:
- Answer ONLY from the context. Never use outside knowledge.
- End EVERY sentence with the locator(s) it rests on, exactly as given, e.g.
  "The notice period is 30 days [vendor-acme § Termination]." A sentence
  supported by two documents carries both locators.
- Quote figures, durations and dates exactly.
- If the context does not answer the question, say so plainly and cite nothing.
- Never cite a locator that is not in the context."""

SYNTHESIS = """You are given several sub-answers, each about ONE document and each already
carrying locators of the form [doc_id § heading].

Synthesise ONE answer to the original question. Where documents agree, say so
once and cite every document that agrees. Where they differ, name the
difference and cite each side. Keep every locator exactly as given; never
invent one. If a sub-answer says its document has no relevant content, say
which document that was."""


@dataclass
class Generator:
    settings: Settings
    model: ChatModel | None = None

    @property
    def name(self) -> str:
        return self.model.name if self.model else "extractive"

    # -- single retrieval --------------------------------------------------- #

    def answer_groups(self, question: str, groups: list[SourceGroup]) -> SubAnswer:
        if not groups:
            ABSTENTIONS.inc()
            return SubAnswer(question=question, answer=self._nothing(), abstained=True)
        if self.model is None:
            return self._extractive(question, groups)
        return self._with_model(question, groups)

    def _with_model(self, question: str, groups: list[SourceGroup]) -> SubAnswer:
        context = self._render(groups)
        valid = {
            f"{doc} § {parent.heading or f'section {parent.ordinal + 1}'}"
            for doc, parent in parents_text(groups, self.settings.retrieval.parent_context_max_tokens)
        }
        try:
            text = self.model.complete(  # type: ignore[union-attr]
                SYSTEM, f"CONTEXT:\n{context}\n\nQUESTION: {question}", self.settings.llm.max_output_tokens
            ).strip()
        except Exception as exc:
            log.warning("generation_failed", error=str(exc)[:200])
            sub = self._extractive(question, groups)
            sub.answer += f"\n\n(Generated without the language model: {type(exc).__name__}.)"
            return sub
        claims = self._parse_claims(text, valid)
        abstained = not claims and self._looks_like_refusal(text)
        return SubAnswer(
            question=question,
            answer=text,
            claims=claims,
            groups=groups,
            abstained=abstained,
            confidence=1.0 if claims else 0.0,
        )

    def _extractive(self, question: str, groups: list[SourceGroup]) -> SubAnswer:
        question_terms = stem_set(question)
        names = proper_noun_spans(question)
        name_terms = frozenset().union(*(stem_set(span) for span, _ in names)) if names else frozenset()
        # The question's substance, with the names taken out. "What insurance
        # must Acme maintain?" overlaps the Acme termination clause on "Acme"
        # alone and nothing else -- a name is not evidence that the *topic*
        # is covered. Content terms are what must match.
        content_terms = question_terms - name_terms
        wants_number = bool(
            re.search(r"\bhow (?:much|many|long)\b|\bperiod\b|\bfee\b|\bdays?\b|\bmonths?\b", question, re.I)
        )
        titles = {g.doc_id: g.doc_title for g in groups}

        # Every candidate sentence, with its terms and its ordered token
        # stream, before scoring: the term weights below are computed over
        # this set and the phrase check needs the order.
        candidates: list[tuple[str, frozenset[str], list[str], str, str]] = []
        for doc_id, parent in parents_text(groups, self.settings.retrieval.parent_context_max_tokens):
            locator = f"{doc_id} § {parent.heading or f'section {parent.ordinal + 1}'}"
            for sentence in split_sentences(parent.text.replace("\n", " ")):
                stream = stems(sentence)
                terms = frozenset(stream)
                if terms and len(sentence) >= 20:
                    candidates.append((sentence.strip(), terms, stream, locator, doc_id))

        # Question terms are weighted by how rare they are among the
        # candidate sentences. "Agreement" is in every sentence of every
        # contract and says nothing about which one answers; "cure" is in
        # one. Measured without this: the liability boilerplate (matching
        # "breach" and "agreement") tied with "No cure period applies."
        # (matching "cure" and "period") for the cure-period question, and a
        # stray digit in "Section 9" broke the tie the wrong way.
        n = max(len(candidates), 1)
        df: dict[str, int] = {
            t: sum(1 for _, terms, _, _, _ in candidates if t in terms) for t in question_terms
        }
        weight = {t: math.log(1 + n / (1 + df[t])) for t in question_terms}

        def weighted(
            matched: frozenset[str], universe: frozenset[str], half: frozenset[str] = frozenset()
        ) -> float:
            total = sum(weight[t] for t in universe) or 1.0
            return (sum(weight[t] for t in matched) + 0.5 * sum(weight[t] for t in half)) / total

        # The question's adjacent content-term pairs, each weighted by how
        # rare its terms are. A sentence that keeps a pair close together is
        # about that pair; one that merely contains both words somewhere is
        # not. Measured: "compare the termination-for-convenience notice
        # periods" scored "renews ... notice of non-renewal at least 15 days"
        # (notice+periods, far apart, and carrying a number) at 0.506 against
        # "Neither party may terminate for convenience" (terminate+
        # convenience, adjacent) at 0.494 -- so the three contracts with NO
        # convenience right were answered with their renewal notice, which
        # reads as if they had a 15-day convenience period. Proximity is what
        # separates them.
        question_stream = [t for t in stems(question) if t in content_terms]
        pairs = [(a, b) for a, b in pairwise(question_stream) if a != b]
        pair_total = sum(weight[a] + weight[b] for a, b in pairs) or 1.0

        def phrase_coverage(stream: list[str]) -> float:
            if not pairs:
                return 0.0
            positions: dict[str, list[int]] = {}
            for i, token in enumerate(stream):
                positions.setdefault(token, []).append(i)
            matched = 0.0
            for a, b in pairs:
                # Ordered: b must follow a, within the window. "notice period"
                # and "periods ... notice" are different constructions, and
                # treating them alike gave the renewal clause ("successive
                # twelve-month periods unless either party gives notice of
                # non-renewal") a phrase match for "termination notice
                # period", which it then won on.
                if any(
                    1 <= j - i <= PHRASE_WINDOW for i in positions.get(a, ()) for j in positions.get(b, ())
                ):
                    matched += weight[a] + weight[b]
            return matched / pair_total

        scored: list[_Candidate] = []
        for sentence, terms, stream, locator, doc_id in candidates:
            # A sentence is read in the context of its document's title: the
            # line "Ember Analytics carries the longest notice period" in the
            # *Vendor Spend Review* is about spend, though it never says so.
            # Title terms count at half weight, so they break ties between
            # documents without letting "Agreement" in every contract's title
            # flatten the ranking of sentences within one.
            via_title = (question_terms & stem_set(titles.get(doc_id, ""))) - terms
            overlap = weighted(question_terms & terms, question_terms, via_title)
            content = weighted(content_terms & terms, content_terms, content_terms & via_title)
            # A quantity is a number WITH a unit; "Section 9" is not one.
            # Two bonuses, both additive rather than multiplicative -- a
            # multiplier let a sentence with fewer of the question's terms
            # win on the strength of carrying any number at all.
            #
            # The larger one applies when the question asks for a quantity.
            # The smaller one always applies, and it is not decoration: "what
            # are the initial terms" scores "The initial term of this
            # Agreement is 36 months" and "Acme may not terminate for
            # convenience during the Initial Term" identically on content and
            # phrase, and without a tie-break the winner is decided
            # alphabetically. A sentence carrying a concrete value is the
            # better answer to a question about a value.
            has_quantity = bool(_QUANTITY.search(sentence))
            rank = (
                content
                + PHRASE_BONUS * phrase_coverage(stream)
                + (QUANTITY_BONUS if wants_number and has_quantity else 0.0)
                + (QUANTITY_TIEBREAK if has_quantity else 0.0)
            )
            scored.append(_Candidate(overlap, rank, content, sentence, locator, doc_id))

        doc_blobs = {
            g.doc_id: (g.doc_title + " " + " ".join(h.parent.text for h in g.hits)).lower() for g in groups
        }

        # Gate 1: a name in the question that no retrieved section mentions.
        def mentions(doc_id: str, span: str) -> bool:
            text = doc_blobs[doc_id]
            return span.lower() in text or bool(stem_set(span) & stem_set(text))

        for span, _ in names:
            if not any(mentions(d, span) for d in doc_blobs):
                ABSTENTIONS.inc()
                return SubAnswer(
                    question=question,
                    answer=f"I don't know based on the retrieved documents; none of them mentions {span}.",
                    groups=groups,
                    abstained=True,
                )

        # A question that names a document answers from that document. "What
        # is the cure period in the Fathom Legal agreement?" retrieves every
        # contract's cure clause -- they all embed alike -- and the best
        # sentence overall was, measured, Cinder's "10 days", presented as
        # Fathom's. Claims are restricted to the documents that mention every
        # named entity (or, if none mentions all of them, any of them).
        if names:
            all_named = {d for d in doc_blobs if all(mentions(d, span) for span, _ in names)}
            any_named = {d for d in doc_blobs if any(mentions(d, span) for span, _ in names)}
            allowed = all_named or any_named
            scored = [c for c in scored if c.doc_id in allowed]

        # Ranked by CONTENT (plus phrase and quantity), not by total overlap.
        # Ranking on total overlap let "Customer may terminate ... to Fathom
        # Legal" (three name words, one number, no content) beat "No cure
        # period applies." (two content words) for the cure-period question.
        scored.sort(key=lambda c: (-c.rank, -c.overlap, c.sentence))
        if not scored or scored[0].overlap < 0.15:
            ABSTENTIONS.inc()
            return SubAnswer(question=question, answer=self._nothing(groups), groups=groups, abstained=True)

        # Gate 2: the top sentence must match the question's CONTENT, not
        # only its names. "What insurance must Acme maintain?" ranks the Acme
        # termination clause first on the strength of "Acme Logistics" and
        # nothing else; the topic is absent and the answer would be a
        # confident sentence about the wrong subject. At least two content
        # terms (or all of them, for a one-term question) must be present.
        # For a short question (three content terms or fewer) that is half of
        # them: "How are Harbor's fees calculated?" is answered by a sentence
        # containing "fees" and a percentage but never the word "calculated".
        top_content_matched = len(content_terms & stem_set(scored[0].sentence))
        needed = 2 if len(content_terms) > 3 else max(1, -(-len(content_terms) // 2))
        if content_terms and top_content_matched < needed:
            ABSTENTIONS.inc()
            return SubAnswer(
                question=question,
                answer="I don't know based on the retrieved documents; none of their sections covers "
                + ", ".join(sorted(content_terms)[:4])
                + ".",
                groups=groups,
                abstained=True,
            )

        # Gate 3: a year in the question must appear in the evidence the top
        # claim rests on -- its sentence, its section, or its document's
        # title. Years are scope, not quantities: "spend in fiscal 2023"
        # answered with the 2025 figure is the wrong year presented as the
        # right one, and the whole retrieved set is the wrong place to look
        # because some other contract's effective date will contain 2023.
        # Other numbers are left alone: "longer than 30 days" is a comparison
        # operand that need not appear anywhere.
        top_locator = scored[0].locator
        top_parent = next(
            (
                p
                for d, p in parents_text(groups, 10**9)
                if f"{d} § {p.heading or f'section {p.ordinal + 1}'}" == top_locator
            ),
            None,
        )
        evidence = (
            scored[0].sentence
            + " "
            + (top_parent.text if top_parent else "")
            + " "
            + titles.get(scored[0].doc_id, "")
        ).lower()
        for year in re.findall(r"\b(?:19|20)\d{2}\b", question):
            if year not in evidence:
                ABSTENTIONS.inc()
                return SubAnswer(
                    question=question,
                    answer=f"I don't know based on the retrieved documents; the best-matching section does not mention {year}.",
                    groups=groups,
                    abstained=True,
                )

        best = scored[0].rank
        claims: list[Claim] = []
        seen: set[frozenset[str]] = set()

        def take(candidate: _Candidate) -> None:
            key = stem_set(candidate.sentence)
            if any(len(key & p) / max(len(key | p), 1) > 0.7 for p in seen):
                return
            seen.add(key)
            claims.append(
                Claim(
                    text=candidate.sentence.rstrip(".") + ".",
                    locators=[candidate.locator],
                    doc_ids=[candidate.doc_id],
                )
            )

        # Pass 1: the best sentence from EACH document that has a strong one.
        # A question that two documents answer gets both documents, not two
        # sentences from the first. This pass bands on OVERLAP rather than
        # rank, because a document that names the question's subject is
        # addressing it even when its sentence shares fewer content words:
        # "what do the security review and the spend review say about Ember
        # Analytics?" ranks the spend review's sentence low on {security,
        # review, spend} -- it says "Ember Analytics carries the longest
        # notice" and takes its topic from its title -- and banding on rank
        # dropped it, answering a two-document question from one document.
        # Misattribution is not a risk here: the named-document restriction
        # above has already fixed which documents are allowed, and each claim
        # carries its own locator.
        eligible = [c for c in scored if c.rank >= best * 0.7 and (not content_terms or c.content > 0)]
        best_overlap = max((c.overlap for c in scored), default=0.0)
        first_by_doc: dict[str, _Candidate] = {scored[0].doc_id: scored[0]}  # the headline claim leads
        for candidate in sorted(scored, key=lambda c: (-c.overlap, -c.rank, c.sentence)):
            if candidate.overlap >= best_overlap * PER_DOCUMENT_BAND and (
                not content_terms or candidate.content > 0
            ):
                first_by_doc.setdefault(candidate.doc_id, candidate)
        for candidate in first_by_doc.values():
            if len(claims) >= 4:
                break
            take(candidate)
        for candidate in eligible:
            if len(claims) >= 4:
                break
            take(candidate)
        text = " ".join(f"{c.text} [{c.locators[0]}]" for c in claims)
        return SubAnswer(
            question=question,
            answer=text,
            claims=claims,
            groups=groups,
            confidence=min(1.0, scored[0].content),
        )

    # -- decomposed ---------------------------------------------------------- #

    def synthesise(
        self, question: str, decomposition: Decomposition, subs: list[SubAnswer]
    ) -> tuple[str, list[Claim]]:
        answered = [s for s in subs if not s.abstained and s.claims]
        if not answered:
            return self._nothing(), []
        if self.model is None:
            return self._structured_comparison(decomposition, subs)
        material = "\n\n".join(f"SUB-QUESTION: {s.question}\nANSWER: {s.answer}" for s in subs)
        if decomposition.capped:
            material = (
                f"NOTE: {decomposition.population} documents matched but only {len(subs)} were searched "
                "(fan-out cap). Say so in the answer.\n\n" + material
            )
        valid = {loc for s in answered for c in s.claims for loc in c.locators}
        try:
            text = self.model.complete(
                SYNTHESIS, f"ORIGINAL QUESTION: {question}\n\n{material}", self.settings.llm.max_output_tokens
            ).strip()
        except Exception as exc:
            log.warning("synthesis_failed", error=str(exc)[:200])
            return self._structured_comparison(decomposition, subs)
        return text, self._parse_claims(text, valid)

    @staticmethod
    def _structured_comparison(
        decomposition: Decomposition, subs: list[SubAnswer]
    ) -> tuple[str, list[Claim]]:
        """One cited entry per document, strongest match first. Honest about what it is.

        Entries are ordered by confidence -- the top sentence's coverage of
        the question's content terms -- and a document whose best sentence
        falls under ``WEAK_RATIO`` of the strongest is labelled a weak match.
        Measured on the bundled enumeration questions: "which vendor provides
        payment processing?" puts Harbor at 1.00 and the other eight at
        0.41–0.48; "which agreements are governed by Delaware law?" puts the
        three at 1.00 and the rest at 0.00. Hence 0.6, with margin on both
        sides.

        What the label cannot do is separate a document that discusses the
        topic and says *no* from one that says *yes*. "Which contracts allow
        termination for convenience?" scores all nine at 0.91–1.00, because
        "Neither party may terminate this Agreement for convenience" covers
        the question's terms exactly as well as "Customer may terminate for
        convenience on 45 days' notice"; polarity is not lexical overlap. The
        entries quote the actual clause, so a reader sees the difference --
        but the ordering does not, and a model-backed synthesis is what
        resolves it.
        """
        ranked = sorted(subs, key=lambda s: -s.confidence)
        top = ranked[0].confidence if ranked else 0.0
        strong = [s for s in ranked if not s.abstained and s.claims and s.confidence >= top * WEAK_RATIO]
        scope = (
            f"{len(strong)} of the {len(subs)} documents searched (of {decomposition.population} matching; "
            f"fan-out capped at {len(subs)}, raise decomposition.max_sub_questions to cover all)"
            if decomposition.capped
            else f"{len(strong)} of {len(subs)} documents"
        )
        lines = [
            f"{scope} address this question. Per-document findings follow, strongest match first; "
            "cross-document synthesis needs a language model (none configured)."
        ]
        claims: list[Claim] = []
        for sub in ranked:
            label = (
                sub.groups[0].doc_title
                if sub.groups and sub.groups[0].doc_title
                else (sub.groups[0].doc_id if sub.groups else sub.question)
            )
            if sub.abstained or not sub.claims:
                lines.append(f"- **{label}** — no relevant content retrieved.")
                continue
            first = sub.claims[0]
            weak = "" if sub in strong else " (weak match)"
            lines.append(f"- **{label}**{weak} — {first.text} [{first.locators[0]}]")
            if not weak:
                claims.append(first)
        return "\n".join(lines), claims

    # -- helpers -------------------------------------------------------------- #

    @staticmethod
    def _render(groups: list[SourceGroup]) -> str:
        blocks: list[str] = []
        for group in groups:
            blocks.append(f"=== DOCUMENT {group.doc_id}: {group.doc_title or ''} ===")
            for hit in group.hits:
                blocks.append(f"[{hit.locator}]\n{hit.parent.text}\n")
        return "\n".join(blocks)

    @staticmethod
    def _parse_claims(text: str, valid: set[str]) -> list[Claim]:
        # Locators are lifted out before sentence splitting: a heading such
        # as "3. Fees and Payment" inside the brackets contains a full stop
        # that the splitter took for a sentence end, cutting every citation
        # in half so that none matched and all were dropped. Found by the
        # test that feeds a numbered heading through.
        held: list[str] = []

        def hold(match: re.Match[str]) -> str:
            held.append(match.group(0))
            return f" \x00{len(held) - 1}\x00 "

        protected = _CITE.sub(hold, text.replace("\n", " "))
        claims: list[Claim] = []
        for raw in split_sentences(protected):
            sentence = re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], raw)
            locators = [m.strip() for m in _CITE.findall(sentence)]
            kept = [loc for loc in locators if loc in valid]
            if len(kept) < len(locators):
                log.warning(
                    "fabricated_citation_dropped", dropped=[loc for loc in locators if loc not in valid]
                )
            body = _CITE.sub("", sentence).strip()
            if len(body) < 15:
                continue
            claims.append(
                Claim(text=body, locators=kept, doc_ids=sorted({loc.split(" § ")[0] for loc in kept}))
            )
        return claims

    @staticmethod
    def _looks_like_refusal(text: str) -> bool:
        lowered = text.lower()
        return any(
            p in lowered
            for p in ("does not answer", "don't know", "do not know", "no relevant", "not contain")
        )

    @staticmethod
    def _nothing(groups: list[SourceGroup] | None = None) -> str:
        if groups:
            names = ", ".join(g.doc_title or g.doc_id for g in groups[:4])
            return f"I don't know based on the retrieved documents ({names}); none of their sections answers this."
        return "I don't know based on the documents available; nothing relevant was retrieved."


def assemble(
    question: str,
    decomposition: Decomposition,
    subs: list[SubAnswer],
    text: str,
    claims: list[Claim],
    trace: RetrievalTrace,
    generator_name: str,
    degraded: bool,
    degraded_reason: str,
) -> Answer:
    groups: list[SourceGroup] = []
    seen: set[str] = set()
    for sub in subs:
        for group in sub.groups:
            if group.doc_id not in seen:
                seen.add(group.doc_id)
                groups.append(group)
    answer = Answer(
        question=question,
        answer=text,
        claims=claims,
        decomposition=decomposition,
        sub_answers=subs,
        groups=groups,
        trace=trace,
        abstained=not claims,
        degraded=degraded,
        degraded_reason=degraded_reason,
        model=generator_name,
    )
    DOCUMENTS_CITED.observe(len(answer.cited_documents))
    return answer
