"""Answer generation for a corpus that changes underneath it.

Two things this generator does that a static-corpus one does not.

**It prefers the newer statement, and says so.** When the retrieved set
contains a chunk the contradiction detector marked superseded, the answer leads
with the newer one and states that the position changed. Silently picking the
newer one is right and indistinguishable from a bug; saying "as of 14:20 the
rollout has resumed, reversing the earlier pause" is right and auditable.

**It timestamps its evidence.** Every claim carries the publication time of the
passage it rests on, and the answer reports its newest and oldest evidence. "Is
this current?" is then a question the response body answers rather than one the
user has to ask.

Both generators — model-backed and deterministic-extractive — obey the same
contract, and both stream. The extractive one is what the tests, the offline
demo and CI use, so the SSE path, the cache path and the freshness path are all
exercised end to end without a provider.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass

from liverag.chat import ChatModel
from liverag.logging_setup import get_logger
from liverag.models import Claim, Contradiction, Passage
from liverag.settings import Settings
from liverag.textutils import content_tokens, light_stem, normalise_numbers, split_sentences

log = get_logger(__name__)

_CITE = re.compile(r"\[([^\[\]]{1,200}?)\]")

SYSTEM = """You answer questions from live, continuously updating sources.

Each section of context is labelled with a locator and a publication time.

Rules:
- End EVERY sentence with the locator(s) it rests on, exactly as given.
- Prefer the MOST RECENT information. When two sections disagree, state the
  newer position and say plainly that it changed — never merge them.
- Quote figures, dates and names exactly as they appear.
- Say when the information is from, e.g. "as of 14:20 today".
- If the context does not answer the question, say so and cite nothing."""


def _stems(text: str) -> set[str]:
    return {light_stem(t) for t in content_tokens(normalise_numbers(text))}


@dataclass
class Generator:
    settings: Settings
    model: ChatModel | None = None

    @property
    def name(self) -> str:
        return self.model.name if self.model else "extractive"

    # -- the whole answer ------------------------------------------------------- #

    def generate(
        self, question: str, passages: list[Passage], contradictions: list[Contradiction] | None = None
    ) -> tuple[str, list[Claim]]:
        if not passages:
            return "I don't know based on the available sources; nothing relevant was retrieved.", []
        if self.model is not None:
            return self._with_model(question, passages, contradictions or [])
        return self._extractive(question, passages, contradictions or [])

    def stream(
        self, question: str, passages: list[Passage], contradictions: list[Contradiction] | None = None
    ) -> Iterator[str]:
        """Token-ish chunks, so the SSE path is real even without a provider.

        The extractive generator has the whole answer immediately, so it could
        emit it in one frame — and then the streaming endpoint would be
        untested on the path CI actually runs. It paces instead, at the
        configured chunk size.
        """
        text, _ = self.generate(question, passages, contradictions)
        size = max(1, self.settings.llm.stream_chunk_chars)
        for start in range(0, len(text), size):
            yield text[start : start + size]

    # -- model-backed ------------------------------------------------------------ #

    def _render(self, passages: list[Passage], contradictions: list[Contradiction]) -> str:
        blocks = []
        for passage in passages:
            when = passage.chunk.published_at.isoformat(timespec="minutes")
            flag = " (SUPERSEDED by a newer source)" if passage.superseded_by else ""
            blocks.append(f"[{passage.locator}] published {when}{flag}\n{passage.chunk.text}")
        if contradictions:
            notes = "\n".join(f"- {c.newer} supersedes {c.older}: {c.detail}" for c in contradictions)
            blocks.append(f"KNOWN CHANGES:\n{notes}")
        return "\n\n".join(blocks)

    def _with_model(
        self, question: str, passages: list[Passage], contradictions: list[Contradiction]
    ) -> tuple[str, list[Claim]]:
        context = self._render(passages, contradictions)
        valid = {p.locator: p for p in passages}
        try:
            text = self.model.complete(  # type: ignore[union-attr]
                SYSTEM, f"CONTEXT:\n{context}\n\nQUESTION: {question}", self.settings.llm.max_output_tokens
            ).strip()
        except Exception as exc:
            log.warning("generation_failed", error=str(exc)[:200])
            answer, claims = self._extractive(question, passages, contradictions)
            return answer + f"\n\n(Generated without the language model: {type(exc).__name__}.)", claims
        return text, self._parse_claims(text, valid)

    @staticmethod
    def _parse_claims(text: str, valid: dict[str, Passage]) -> list[Claim]:
        # Locators are lifted out before sentence splitting: a heading like
        # "4.2 Rollout" contains a full stop the splitter would take for a
        # sentence end, cutting every citation in half.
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
            published = valid[kept[0]].chunk.published_at if kept else None
            claims.append(Claim(text=body, locators=kept, published_at=published))
        return claims

    # -- extractive --------------------------------------------------------------- #

    def _extractive(
        self, question: str, passages: list[Passage], contradictions: list[Contradiction]
    ) -> tuple[str, list[Claim]]:
        question_terms = _stems(question)
        superseded = {c.older for c in contradictions}

        candidates: list[tuple[str, frozenset[str], Passage]] = []
        for passage in passages:
            for sentence in split_sentences(passage.chunk.text.replace("\n", " ")):
                terms = frozenset(_stems(sentence))
                if terms and len(sentence) >= 20:
                    candidates.append((sentence.strip(), terms, passage))
        if not candidates:
            return "I don't know based on the available sources; nothing relevant was retrieved.", []

        n = len(candidates)
        df = {t: sum(1 for _, terms, _ in candidates if t in terms) for t in question_terms}
        term_weight = {t: math.log(1 + n / (1 + df[t])) for t in question_terms}
        total = sum(term_weight.values()) or 1.0

        scored = []
        for sentence, terms, passage in candidates:
            coverage = sum(term_weight[t] for t in question_terms & terms) / total
            # The passage's *final* score already contains the recency weight,
            # so a sentence from a fresher passage wins a near-tie without the
            # generator re-deriving freshness.
            weight = passage.final_score
            is_superseded = passage.locator in superseded
            scored.append((is_superseded, coverage * (0.4 + 0.6 * min(1.0, weight * 4)), coverage, sentence, passage))
        # A superseded sentence can NEVER lead, whatever it scores. This is a
        # hard partition rather than a penalty multiplier, and the difference
        # is the whole point: the question is usually phrased in the *old*
        # vocabulary ("is the Helios rollout still paused?"), so the superseded
        # sentence out-scores its own replacement on term overlap and a
        # multiplier large enough to beat that is large enough to suppress
        # legitimate corroborating detail everywhere else. Measured: with a
        # 0.25 penalty the answer still opened "The Helios rollout is paused",
        # three days after it resumed, with a contradiction note underneath
        # that nobody reads before the first sentence.
        scored.sort(key=lambda t: (t[0], -t[1], -t[4].chunk.published_at.timestamp(), t[3]))

        if not any(coverage > 0.0 for _, _, coverage, *_ in scored):
            return "I don't know based on the available sources; none of it addresses the question.", []

        best = scored[0][1]
        claims: list[Claim] = []
        seen: set[frozenset[str]] = set()
        for is_superseded, score, _coverage, sentence, passage in scored:
            # The relative cut-off is applied among current statements only; a
            # superseded one is included solely as the "what it used to say"
            # half of the change, and only once the current position is stated.
            if len(claims) >= 4 or (not is_superseded and score < best * 0.6):
                break
            if is_superseded and (not claims or len(claims) >= 3):
                continue
            key = frozenset(_stems(sentence))
            if any(len(key & prior) / max(len(key | prior), 1) > 0.7 for prior in seen):
                continue
            seen.add(key)
            claims.append(
                Claim(
                    text=sentence.rstrip(".") + ".",
                    locators=[passage.locator],
                    published_at=passage.chunk.published_at,
                )
            )

        text = " ".join(f"{c.text} [{c.locators[0]}]" for c in claims)
        if contradictions:
            newest = max(contradictions, key=lambda c: c.newer_published_at)
            text += (
                f"\n\nThis changed recently: {newest.newer} (published "
                f"{newest.newer_published_at.isoformat(timespec='minutes')}) supersedes {newest.older} "
                f"(published {newest.older_published_at.isoformat(timespec='minutes')}) — {newest.detail}."
            )
        return text, claims
