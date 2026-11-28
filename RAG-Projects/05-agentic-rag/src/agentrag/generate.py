"""Answer generation, with per-claim citations and no-context handling.

Two generators behind one interface, as elsewhere in this playbook: a
model-backed one that writes prose and cites, and a deterministic extractive
one that selects and cites sentences. The extractive generator is what the
tests, the CI gate and the offline quickstart use, so the *agent graph* —
which is the subject of this repository — is exercised end to end without a
key.

The contract both obey:

* every sentence carries the ``[locator]`` it rests on;
* a citation naming something not in the context is dropped and logged;
* external (web) passages are cited by URL and flagged, never merged into the
  internal-corpus citations;
* with no usable context the generator says so rather than answering from
  parametric memory — for a system whose whole premise is grading its own
  retrieval, answering anyway would make every reflection downstream a lie.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from agentrag.chat import ChatModel
from agentrag.logging_setup import get_logger
from agentrag.models import Claim, Passage
from agentrag.settings import Settings
from agentrag.textutils import content_tokens, light_stem, normalise_numbers, split_sentences

log = get_logger(__name__)

_CITE = re.compile(r"\[([^\[\]]{1,200}?)\]")
_QUANTITY = re.compile(
    r"(?:\$\s?\d|\d[\d,.]*\s*(?:%|percent|days?|months?|years?|hours?|dollars?|million|billion|k\b)|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|thirty|sixty|ninety)\s+(?:percent|days?|months?|years?))",
    re.I,
)

SYSTEM = """You answer questions using ONLY the provided context.

Every section of context is labelled with a locator in square brackets.

Rules:
- End EVERY sentence with the locator(s) it rests on, exactly as given,
  e.g. "The notice period is 30 days [contract-acme § 4. Termination]."
- Quote figures, dates and names exactly as they appear.
- Sections labelled EXTERNAL come from a web search, not from the internal
  corpus. You may use them, but say plainly that the information is external.
- If the context does not answer the question, say so and cite nothing.
- Never cite a locator that is not in the context."""


def _stems(text: str) -> set[str]:
    return {light_stem(t) for t in content_tokens(normalise_numbers(text))}


@dataclass
class Generator:
    settings: Settings
    model: ChatModel | None = None

    @property
    def name(self) -> str:
        return self.model.name if self.model else "extractive"

    def generate(
        self, question: str, passages: list[Passage], tool_results: list[str] | None = None
    ) -> tuple[str, list[Claim]]:
        usable = [p for p in passages if p.relevant is not False]
        if not usable and not tool_results:
            return (
                "I don't know based on the available sources; nothing relevant was retrieved.",
                [],
            )
        if self.model is not None:
            return self._with_model(question, usable, tool_results or [])
        return self._extractive(question, usable, tool_results or [])

    # -- model ---------------------------------------------------------------- #

    def _render(self, passages: list[Passage], tool_results: list[str]) -> str:
        blocks = []
        for passage in passages:
            tag = "EXTERNAL " if passage.external else ""
            blocks.append(f"{tag}[{passage.locator}]\n{passage.chunk.text}")
        for i, result in enumerate(tool_results):
            blocks.append(f"[tool:{i + 1}]\n{result}")
        return "\n\n".join(blocks)

    def _with_model(self, question: str, passages: list[Passage], tool_results: list[str]) -> tuple[str, list[Claim]]:
        context = self._render(passages, tool_results)
        valid = {p.locator for p in passages} | {f"tool:{i + 1}" for i in range(len(tool_results))}
        external = {p.locator for p in passages if p.external}
        try:
            text = self.model.complete(  # type: ignore[union-attr]
                SYSTEM, f"CONTEXT:\n{context}\n\nQUESTION: {question}", self.settings.llm.max_output_tokens
            ).strip()
        except Exception as exc:
            log.warning("generation_failed", error=str(exc)[:200])
            answer, claims = self._extractive(question, passages, tool_results)
            return answer + f"\n\n(Generated without the language model: {type(exc).__name__}.)", claims
        return text, self._parse_claims(text, valid, external)

    @staticmethod
    def _parse_claims(text: str, valid: set[str], external: set[str]) -> list[Claim]:
        # Locators are lifted out before sentence splitting: a heading like
        # "4.2 Termination" inside the brackets contains a full stop that the
        # splitter would otherwise take for a sentence end, cutting every
        # citation in half so that none of them matched.
        held: list[str] = []

        def hold(match: re.Match[str]) -> str:
            held.append(match.group(0))
            return f" \x00{len(held) - 1}\x00 "

        protected = _CITE.sub(hold, text.replace("\n", " "))
        claims: list[Claim] = []
        for raw in split_sentences(protected):
            sentence = re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], raw)
            found = [m.strip() for m in _CITE.findall(sentence)]
            kept = [loc for loc in found if loc in valid]
            dropped = [loc for loc in found if loc not in valid]
            if dropped:
                log.warning("fabricated_citation_dropped", dropped=dropped[:5])
            body = _CITE.sub("", sentence).strip()
            if len(body) < 15:
                continue
            claims.append(Claim(text=body, locators=kept, external=bool(set(kept) & external)))
        return claims

    # -- extractive ------------------------------------------------------------ #

    def _extractive(self, question: str, passages: list[Passage], tool_results: list[str]) -> tuple[str, list[Claim]]:
        question_terms = _stems(question)
        wants_number = bool(
            re.search(r"\bhow (?:much|many|long)\b|\brate\b|\bgrowth\b|\btotal\b|\bfee\b", question, re.I)
        )

        candidates: list[tuple[str, frozenset[str], str, bool, float]] = []
        for passage in passages:
            # The agent has already judged how relevant this passage is. Using
            # that here is the difference between an answer led by the best
            # evidence and one led by whichever sentence happened to share a
            # common word: without it, "retrieve last quarter's revenue and
            # calculate the QoQ growth rate" opened with an on-call runbook's
            # paging thresholds, because "error rate" matched "rate".
            weight = 0.5 + 0.5 * (passage.relevance_score if passage.relevant else 0.0)
            for sentence in split_sentences(passage.chunk.text.replace("\n", " ")):
                terms = frozenset(_stems(sentence))
                if terms and len(sentence) >= 20:
                    candidates.append((sentence.strip(), terms, passage.locator, passage.external, weight))
        for i, result in enumerate(tool_results):
            # A tool result is a single unit: splitting a SQL table or a
            # calculator result into sentences produces fragments that mean
            # nothing on their own.
            text = result.strip()
            if text:
                candidates.append((text, frozenset(_stems(text)), f"tool:{i + 1}", False, 1.0))

        if not candidates:
            return "I don't know based on the available sources; nothing relevant was retrieved.", []

        # Question terms weighted by rarity across the candidate set: a term in
        # every sentence says nothing about which sentence answers.
        n = len(candidates)
        df = {t: sum(1 for _, terms, _, _, _ in candidates if t in terms) for t in question_terms}
        term_weight = {t: math.log(1 + n / (1 + df[t])) for t in question_terms}
        total = sum(term_weight.values()) or 1.0

        scored = []
        for sentence, terms, locator, is_external, passage_weight in candidates:
            coverage = sum(term_weight[t] for t in question_terms & terms) / total
            bonus = 0.10 if wants_number and _QUANTITY.search(sentence) else 0.0
            # A tool result leads the answer. When the question says "…and
            # calculate the QoQ growth rate", the computed value is what was
            # asked for and the retrieved figures are its support; a retrieval
            # sentence that merely shares a word ("error rate" against "growth
            # rate") must not displace it. The bonus is large enough to be
            # decisive rather than to compete, because the ordering here is not
            # a similarity question.
            tool_bonus = 1.0 if locator.startswith("tool:") else 0.0
            scored.append(((coverage + bonus + tool_bonus) * passage_weight, coverage, sentence, locator, is_external))
        scored.sort(key=lambda t: (-t[0], t[2]))

        # Abstain when NOTHING available addresses the question -- not when the
        # top-ranked item happens to. A tool result leads by construction and
        # shares little vocabulary with the question ("calculator: (4830000.0 -
        # 4410000.0) / …" against "what was the growth rate"), so checking only
        # the leader made every computed answer an abstention.
        if not any(coverage > 0.0 for _, coverage, *_ in scored):
            return "I don't know based on the available sources; none of it addresses the question.", []

        best = scored[0][0]
        claims: list[Claim] = []
        seen: set[frozenset[str]] = set()
        for score, _coverage, sentence, locator, is_external in scored:
            if score < best * 0.6 or len(claims) >= 4:
                break
            key = frozenset(_stems(sentence))
            if any(len(key & prior) / max(len(key | prior), 1) > 0.7 for prior in seen):
                continue
            seen.add(key)
            claims.append(Claim(text=sentence.rstrip(".") + ".", locators=[locator], external=is_external))

        text = " ".join(f"{c.text} [{c.locators[0]}]" for c in claims)
        if any(c.external for c in claims):
            text += "\n\nNote: this answer draws on external web sources, not the internal corpus."
        return text, claims
