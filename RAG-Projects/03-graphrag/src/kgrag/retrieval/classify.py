"""Query classification: local, global, or neither.

Mode selection is the highest-leverage decision in a dual-mode system, and it
fails in two asymmetric ways.

A **global question answered locally** is the dangerous one. "What risks run
through this whole corpus?" entity-links to whichever company the query
happens to name, traverses its neighbourhood, and returns a confident,
well-cited, narrow answer about that one company. Nothing looks wrong. The
user has no way to tell that the answer describes 5% of the corpus.

A **local question answered globally** is merely poor. "Who runs Calder
Minerals?" retrieves three community summaries, none of which names the chief
executive, and the system says it does not know. That is visible, and the user
re-asks.

So the classifier is deliberately biased toward LOCAL when the query names a
specific entity, and the heuristic signals are weighted accordingly. It is also
built so the LLM path is an *upgrade* rather than a dependency: the heuristic
runs first, always, and the model is consulted only when the heuristic is not
confident. That keeps the system working with no API key, keeps the cost off
the hot path for the easy majority, and means a model outage degrades routing
quality rather than breaking routing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from kgrag.models import ModeDecision, RetrievalMode
from kgrag.telemetry import ROUTED

# Words and constructions that ask ABOUT THE WHOLE CORPUS. These are the
# strongest single signal available without a model: a question containing
# "across all" is global essentially regardless of what else it contains.
GLOBAL_MARKERS: tuple[tuple[str, float], ...] = (
    (r"\b(?:across|throughout|spanning)\s+(?:all|the\s+(?:whole|entire|full)|every)\b", 3.0),
    (r"\b(?:overall|corpus[- ]wide|in general|broadly|as a whole)\b", 2.5),
    (r"\bwhat\s+(?:are\s+the\s+)?(?:main|major|key|common|recurring|overarching)\b", 2.2),
    (r"\b(?:themes?|patterns?|trends?|takeaways?|landscape|overview|big picture)\b", 2.0),
    (r"\bsummari[sz]e\b", 2.0),
    (r"\b(?:all|every)\s+(?:the\s+)?(?:companies|documents|articles|organisations|sectors)\b", 2.0),
    (r"\bhow\s+(?:do|does|are)\s+.{0,40}\b(?:relate|compare|differ)\b", 1.5),
    (r"\bwhat\s+(?:kinds?|types?|sorts?)\s+of\b", 1.2),
)

# Constructions that ask about a SPECIFIC THING.
LOCAL_MARKERS: tuple[tuple[str, float], ...] = (
    (r"\bwho\s+(?:is|runs|leads|founded|owns|reports)\b", 2.5),
    (r"\bwhen\s+did\b", 2.0),
    (r"\bwhere\s+(?:is|are|does)\b", 2.0),
    (r"\bhow\s+(?:much|many)\b", 1.8),
    (r"\bwhat\s+(?:is|are|does|did)\s+(?:the\s+)?\w+(?:\s+\w+){0,3}\?*$", 1.2),
    (r"\b(?:chief executive|ceo|commissioner|headquarter|supplier|customer|subsidiary)\b", 1.5),
)

_QUESTION_HEAD = re.compile(
    r"^\s*(who|what|when|where|which|how|why|list|name|tell|describe)\b", re.I
)


class QueryClassifierModel(Protocol):
    def classify(self, question: str) -> tuple[str, float, str]: ...


@dataclass
class HeuristicClassifier:
    """Signal-weighted heuristic classification.

    ``entity_hits`` -- how many of the query's capitalised spans linked to
    actual graph entities -- is passed in rather than computed here, because
    it is the single most informative signal and it can only be known after
    entity linking. A query naming two entities that both exist in the graph
    is local almost regardless of its phrasing.
    """

    local_bias: float = 0.4

    def classify(
        self, question: str, entity_hits: int = 0, entity_coverage: float = 0.0
    ) -> ModeDecision:
        signals: dict[str, float] = {}
        global_score = 0.0
        local_score = self.local_bias

        for pattern, weight in GLOBAL_MARKERS:
            if re.search(pattern, question, re.IGNORECASE):
                global_score += weight
                signals[f"global:{pattern[:24]}"] = weight
        for pattern, weight in LOCAL_MARKERS:
            if re.search(pattern, question, re.IGNORECASE):
                local_score += weight
                signals[f"local:{pattern[:24]}"] = weight

        if entity_hits:
            # Diminishing returns: one named entity that exists in the graph is
            # strong evidence of a local question; five named entities is a
            # comparison, which is often better served globally, so the third
            # and later hits add very little.
            bonus = min(2.4, 1.6 + 0.3 * (entity_hits - 1))
            local_score += bonus
            signals["entity_hits"] = float(entity_hits)
            signals["entity_link_bonus"] = round(bonus, 3)
        if entity_coverage:
            local_score += entity_coverage
            signals["entity_coverage"] = round(entity_coverage, 3)

        # A long question with no linked entity and no local marker is almost
        # always thematic, even when it contains none of the global markers.
        if not entity_hits and len(question.split()) >= 8 and local_score <= self.local_bias:
            global_score += 1.2
            signals["long_unanchored"] = 1.2

        signals["global_score"] = round(global_score, 3)
        signals["local_score"] = round(local_score, 3)

        total = global_score + local_score
        if total <= 0:  # pragma: no cover - local_bias makes this unreachable
            return ModeDecision(
                mode=RetrievalMode.LOCAL, confidence=0.0, reason="no signal", classifier="heuristic"
            )

        if global_score > local_score:
            mode = RetrievalMode.GLOBAL
            confidence = global_score / total
            reason = "thematic phrasing and no specific entity anchor"
        else:
            mode = RetrievalMode.LOCAL
            confidence = local_score / total
            reason = (
                f"names {entity_hits} entity(ies) present in the graph"
                if entity_hits
                else "specific-question phrasing"
            )
        return ModeDecision(
            mode=mode,
            confidence=round(confidence, 4),
            reason=reason,
            classifier="heuristic",
            signals=signals,
        )


class QueryRouter:
    """Heuristic first, model only when the heuristic is unsure."""

    def __init__(
        self,
        model: QueryClassifierModel | None = None,
        heuristic: HeuristicClassifier | None = None,
        escalate_below: float = 0.62,
    ) -> None:
        self._model = model
        self._heuristic = heuristic or HeuristicClassifier()
        self._escalate_below = escalate_below

    def classify(
        self, question: str, entity_hits: int = 0, entity_coverage: float = 0.0
    ) -> ModeDecision:
        decision = self._heuristic.classify(question, entity_hits, entity_coverage)
        if self._model is None or decision.confidence >= self._escalate_below:
            ROUTED.labels(mode=decision.mode.value, classifier=decision.classifier).inc()
            return decision

        try:
            mode_name, confidence, reason = self._model.classify(question)
        except Exception:
            # A classifier outage must not become a query outage. The heuristic
            # answer is already in hand and is good enough; falling back to it
            # silently is correct, and the metric label records that it
            # happened.
            ROUTED.labels(mode=decision.mode.value, classifier="heuristic_fallback").inc()
            return decision

        mode = (
            RetrievalMode.GLOBAL
            if mode_name.strip().lower().startswith("g")
            else RetrievalMode.LOCAL
        )
        merged = dict(decision.signals)
        merged["heuristic_mode_was_local"] = float(decision.mode is RetrievalMode.LOCAL)
        merged["llm_confidence"] = round(confidence, 4)
        ROUTED.labels(mode=mode.value, classifier="llm").inc()
        return ModeDecision(
            mode=mode,
            confidence=round(confidence, 4),
            reason=reason or "model classification",
            classifier="llm",
            signals=merged,
        )


def looks_like_a_question(text: str) -> bool:
    return bool(text.strip().endswith("?") or _QUESTION_HEAD.match(text))
