"""The coverage critic: the only thing standing between the loop and forever.

The research loop is *search → read → reconcile → ask whether that was enough*,
and this module is the last step. It decides whether a sub-question has been
answered well enough to stop, and — when it has not — says specifically what is
missing and what to search for next.

That second half is what makes the loop autonomous rather than merely
repetitive. A critic that returns "needs more research" causes the agent to run
the same query again and reach the same verdict until a budget stops it, which
is the most expensive way a system like this can fail. Every non-adequate
verdict here carries `follow_up_queries` derived from the actual gap: the terms
of an uncorroborated claim when corroboration is what is missing, the terms of a
conflict when a tie-breaker is what is missing, kind-specific phrasing when the
source mix is what is missing.

Four verdicts, and the distinctions between them are operational:

* **adequate** — stop. The evidence meets the configured bar.
* **thin** — search again, with the specific gap as the query.
* **conflicted** — sources disagree and one side rests on a single source.
  Worth one more search for a tie-breaker, then reported *as a disagreement*.
  This verdict exists because "sources disagree" is a finding, not a failure,
  and a critic that treats it as failure will burn the whole budget trying to
  make a real controversy go away.
* **unaddressed** — nothing usable was found at all. Distinguished from thin
  because the remedy is different: broaden the query rather than deepen it.

The strictness dial lives in `critic.*` settings, and `docs/OPERATIONS.md`
section 3 is the tuning procedure. Too strict burns the budget on every
sub-question; too lenient produces a report that is a list of first-page search
results with citations attached.
"""

from __future__ import annotations

import json

from researchagent.logging_setup import get_logger
from researchagent.models import (
    Claim,
    ClaimGroup,
    Coverage,
    CoverageVerdict,
    Stance,
    SubQuestion,
)
from researchagent.settings import Settings
from researchagent.telemetry import COVERAGE_VERDICTS
from researchagent.textutils import stem_set

log = get_logger(__name__)

# What to append to a query to bias it toward a source kind. Crude, and it
# works: search engines and preprint APIs both respond strongly to these words.
_KIND_HINTS = {
    "academic": "study evaluation paper",
    "web": "in practice production report",
    "internal": "internal policy postmortem",
    "docs": "documentation guide",
}


class HeuristicCritic:
    """Rule-based coverage judgement. Deterministic, and therefore gradeable."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def name(self) -> str:
        return "heuristic"

    def judge(
        self,
        sub_question: SubQuestion,
        claims: list[Claim],
        groups: list[ClaimGroup],
        source_mix: dict[str, int],
        tried: set[str] | None = None,
    ) -> Coverage:
        settings = self._settings.critic
        tried = tried or set()
        sources = {claim.source_id for claim in claims}
        corroborated = [g for g in groups if g.stance is Stance.CONSENSUS]
        multi_source = [g for g in groups if g.support >= self._settings.consensus.min_sources_for_consensus]
        disagreements = [g for g in groups if g.stance is Stance.DISAGREEMENT]

        if not claims:
            return self._verdict(
                sub_question,
                CoverageVerdict.UNADDRESSED,
                confidence=0.9,
                reason="no claims were extracted from any source that was read",
                gaps=("the sub-question may be unanswerable from the available sources, or too narrowly worded",),
                queries=self._broaden(sub_question, tried),
            )

        gaps: list[str] = []
        queries: list[str] = []

        shortfall = sub_question.mix_shortfall(source_mix)
        if settings.require_source_mix and shortfall:
            for kind, missing in sorted(shortfall.items()):
                gaps.append(f"{missing} more {kind} source(s) needed to meet the requested mix")
                queries.extend(self._for_kind(sub_question, kind, tried))

        if len(sources) < settings.min_sources:
            gaps.append(f"{len(sources)} source(s) read, {settings.min_sources} required")
            queries.extend(self._broaden(sub_question, tried))
        if len(claims) < settings.min_claims:
            gaps.append(f"{len(claims)} claim(s) extracted, {settings.min_claims} required")
        if len(multi_source) < settings.min_multi_source_groups:
            gaps.append(
                f"{len(multi_source)} claim group(s) with more than one source, "
                f"{settings.min_multi_source_groups} required — every statement found so far stands alone"
            )
            queries.extend(self._corroborate(groups, tried))

        unresolved = [g for g in disagreements if self._one_sided(g)] if settings.escalate_unresolved_conflicts else []
        if not gaps and unresolved:
            return self._verdict(
                sub_question,
                CoverageVerdict.CONFLICTED,
                confidence=0.7,
                reason=(
                    f"{len(unresolved)} disagreement(s) rest on a single source on one side; "
                    "one more search may find a tie-breaker"
                ),
                gaps=tuple(f"unresolved: {g.topic} ({g.conflict})" for g in unresolved[:3]),
                queries=self._tie_break(unresolved, tried),
            )

        if gaps:
            return self._verdict(
                sub_question,
                CoverageVerdict.THIN,
                confidence=0.75,
                reason="; ".join(gaps[:3]),
                gaps=tuple(gaps),
                queries=queries,
            )

        return self._verdict(
            sub_question,
            CoverageVerdict.ADEQUATE,
            confidence=0.8,
            reason=(
                f"{len(sources)} sources, {len(claims)} claims, {len(corroborated)} corroborated group(s), "
                f"{len(multi_source)} multi-source group(s)"
                + (f", {len(disagreements)} disagreement(s) reported" if disagreements else "")
            ),
            gaps=(),
            queries=[],
        )

    # -- verdict plumbing ---------------------------------------------------- #

    def _verdict(
        self,
        sub_question: SubQuestion,
        verdict: CoverageVerdict,
        *,
        confidence: float,
        reason: str,
        gaps: tuple[str, ...],
        queries: list[str],
    ) -> Coverage:
        COVERAGE_VERDICTS.labels(verdict=verdict.value).inc()
        # Deduplicated, order preserved: the loop takes them in order and two
        # identical follow-ups would spend an iteration for nothing.
        unique: list[str] = []
        for query in queries:
            if query and query not in unique:
                unique.append(query)
        return Coverage(
            sub_question_id=sub_question.id,
            verdict=verdict,
            confidence=confidence,
            reason=reason,
            gaps=gaps,
            follow_up_queries=tuple(unique[:4]),
            judge=self.name,
        )

    # -- query generation ---------------------------------------------------- #

    @staticmethod
    def _fresh(candidates: list[str], tried: set[str]) -> list[str]:
        return [q for q in candidates if q.lower().strip() not in tried]

    def _broaden(self, sub_question: SubQuestion, tried: set[str]) -> list[str]:
        from researchagent.planner import topic_of  # noqa: PLC0415 - avoids a planner/critic import cycle

        topic = topic_of(sub_question.question)
        words = topic.split()
        candidates = [topic, " ".join(words[:4]), " ".join(words[:2])]
        return self._fresh(candidates, tried)

    def _for_kind(self, sub_question: SubQuestion, kind: str, tried: set[str]) -> list[str]:
        from researchagent.planner import topic_of  # noqa: PLC0415

        hint = _KIND_HINTS.get(kind, kind)
        return self._fresh([f"{topic_of(sub_question.question)} {hint}"], tried)

    def _corroborate(self, groups: list[ClaimGroup], tried: set[str]) -> list[str]:
        """Search for the *content of what is uncorroborated*, not for the
        sub-question again. The second source, if it exists, talks about the
        claim — not about the framing."""
        singles = [g for g in groups if g.stance is Stance.UNCORROBORATED]
        singles.sort(key=lambda g: (-g.representative().confidence, g.group_id))
        return self._fresh([g.topic for g in singles[:3] if g.topic], tried)

    def _tie_break(self, unresolved: list[ClaimGroup], tried: set[str]) -> list[str]:
        candidates: list[str] = []
        for group in unresolved[:2]:
            terms = sorted(stem_set(group.representative().text))[:5]
            candidates.append(f"{group.topic} evidence")
            if terms:
                candidates.append(" ".join(terms))
        return self._fresh(candidates, tried)

    @staticmethod
    def _one_sided(group: ClaimGroup) -> bool:
        """A disagreement where at least one position has a single source.

        Two sources against two is a real controversy and more searching will
        not settle it. One against three usually means the one is an outlier —
        or the three are one press release quoted three times — and a further
        source is genuinely informative.
        """
        by_source: dict[str, int] = {}
        for claim in group.claims:
            by_source[claim.source_id] = by_source.get(claim.source_id, 0) + 1
        return len(by_source) < 4 and min(by_source.values(), default=0) >= 1 and len(by_source) <= 2


_SYSTEM = (
    "You judge whether a research sub-question has been adequately covered by the evidence "
    'gathered so far. Return JSON: {"verdict": "adequate|thin|conflicted|unaddressed", '
    '"confidence": 0.0-1.0, "reason": "...", "gaps": ["..."], "follow_up_queries": ["..."]}. '
    "Judge coverage only. Do not answer the sub-question, and do not reward volume: ten claims "
    "from one source is worse coverage than three claims from three."
)


class LLMCritic:
    """A model as the judge, with the heuristic critic as the floor.

    Better than the rules at noticing that six sources are all restating one
    press release. Worse at being consistent, which is why its verdict is
    schema-validated and why an unparsable answer falls back rather than
    defaulting to "adequate" — a critic that says "fine" when it breaks turns
    every failure into a published report.
    """

    def __init__(self, settings: Settings, chat: object) -> None:
        self._settings = settings
        self._chat = chat
        self._fallback = HeuristicCritic(settings)

    @property
    def name(self) -> str:
        return "llm"

    def judge(
        self,
        sub_question: SubQuestion,
        claims: list[Claim],
        groups: list[ClaimGroup],
        source_mix: dict[str, int],
        tried: set[str] | None = None,
    ) -> Coverage:
        complete_json = getattr(self._chat, "complete_json", None)
        if complete_json is None:
            return self._fallback.judge(sub_question, claims, groups, source_mix, tried)
        evidence = "\n".join(
            f"- [{claim.source_id}] {claim.text}" for claim in sorted(claims, key=lambda c: c.claim_id)[:40]
        )
        prompt = (
            f"Sub-question: {sub_question.question}\n"
            f"Requested source mix (minimums): {sub_question.target_mix}\n"
            f"Sources read, by kind: {source_mix}\n"
            f"Claim groups: {[(g.topic, g.stance.value, g.support) for g in groups]}\n\n"
            f"Evidence:\n{evidence}"
        )
        try:
            payload = json.loads(complete_json(_SYSTEM, prompt, self._settings.llm.max_output_tokens))
            verdict = CoverageVerdict(str(payload["verdict"]).lower())
        except Exception as exc:
            log.warning("critic_failed", sub_question=sub_question.id, error=str(exc)[:200])
            return self._fallback.judge(sub_question, claims, groups, source_mix, tried)

        tried = tried or set()
        queries = [str(q) for q in (payload.get("follow_up_queries") or []) if str(q).lower().strip() not in tried]
        if verdict is not CoverageVerdict.ADEQUATE and not queries:
            # A verdict of "not enough" with nothing to search for would spend
            # the next iteration repeating the last one.
            queries = list(self._fallback.judge(sub_question, claims, groups, source_mix, tried).follow_up_queries)
        COVERAGE_VERDICTS.labels(verdict=verdict.value).inc()
        return Coverage(
            sub_question_id=sub_question.id,
            verdict=verdict,
            confidence=float(payload.get("confidence", 0.6)),
            reason=str(payload.get("reason", ""))[:400],
            gaps=tuple(str(g) for g in (payload.get("gaps") or [])[:5]),
            follow_up_queries=tuple(queries[:4]),
            judge=self.name,
        )


def build_critic(settings: Settings, chat: object | None = None) -> HeuristicCritic | LLMCritic:
    if chat is not None and settings.critic.provider == "llm":
        return LLMCritic(settings, chat)
    return HeuristicCritic(settings)
