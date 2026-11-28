"""Cost/latency router: pick the cheapest model that can answer this query.

The economics
-------------
In a typical enterprise deployment the query mix is heavily skewed: most traffic
is single-fact lookup ("what's the notice period on the Acme contract?") and a
minority is genuine synthesis ("compare the termination provisions across our
vendor agreements and flag the outliers"). Sending everything to the capable
model overpays by roughly an order of magnitude on the majority; sending
everything to the cheap model produces visibly worse answers on the minority
that people notice and remember.

The scoring function, written out
---------------------------------
Complexity is a weighted sum of six signals, each normalised to [0, 1]:

    score = 0.22·length        query length vs a 40-token reference
          + 0.26·multi_hop     comparison/aggregation/causal/relational markers
          + 0.16·context       how many chunks retrieval actually returned
          + 0.14·spread        how many distinct DOCUMENTS those chunks span
          + 0.12·enumeration   requests for lists, "all", "every"
          + 0.10·ambiguity     pronouns and underspecified references

    score < 0.30            -> SIMPLE    -> cheap model
    0.30 <= score < 0.58    -> MODERATE  -> cheap model, capable on retry
    score >= 0.58           -> COMPLEX   -> capable model

Two of these deserve comment because they are the ones tutorials omit.

**`spread` is the strongest single predictor** and it is only available
*after* retrieval. A question whose evidence sits in one document is almost
always extractive no matter how it is phrased; a question whose evidence is
scattered across five documents requires synthesis even if it is six words
long. Routing before retrieval throws this signal away, so this router runs
after it — which also means routing costs nothing extra, since retrieval had to
happen anyway.

**`multi_hop` uses markers, not an LLM classifier.** An LLM call to decide which
LLM to call is defensible only when the saving exceeds the classifier's own cost,
which at these price ratios it usually does not. Markers are free, deterministic,
auditable, and wrong in predictable ways — and when they are wrong, the
MODERATE band's retry path catches it.

Escape hatches, because every threshold is wrong sometimes
----------------------------------------------------------
* `force_tier` on the request, recorded as `overridden` in the decision.
* Per-tenant `allow_model_routing: false` pins everything to the capable model —
  the setting a regulated tenant asks for.
* The MODERATE band retries on the capable model when the cheap model abstains
  or produces an unattributed answer. That converts the router's failure mode
  from "a bad answer" into "a slower answer", which is the right trade.

Every decision is logged with its signals and its estimated saving, so the
thresholds can be re-tuned against real traffic rather than intuition.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ragplatform.logging_setup import get_logger
from ragplatform.models import QueryComplexity, RoutingDecision, ScoredChunk
from ragplatform.telemetry import ROUTING, ROUTING_SAVINGS

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Signals
# --------------------------------------------------------------------------- #

COMPARISON_MARKERS = re.compile(
    r"\b(compare|compared|comparison|versus|vs\.?|differ|difference|differences|"
    r"contrast|between|relative to|better|worse|cheaper|faster|rather than)\b",
    re.IGNORECASE,
)
AGGREGATION_MARKERS = re.compile(
    r"\b(total|sum|average|mean|median|count|how many|across all|overall|"
    r"aggregate|combined|altogether|in total|breakdown)\b",
    re.IGNORECASE,
)
CAUSAL_MARKERS = re.compile(
    r"\b(why|because|cause|caused|reason|implication|implications|consequence|"
    r"impact|affect|affects|lead to|result in|explain why)\b",
    re.IGNORECASE,
)
# Relational markers: two things that must be reasoned about TOGETHER. These
# are multi-hop without being comparative -- "how does the notice period
# interact with the payment schedule" needs both clauses held at once, and
# without this pattern it scores as a simple lookup.
RELATIONAL_MARKERS = re.compile(
    r"\b(interact|interacts|relate|relates|relationship|depend|depends|"
    r"together with|alongside|in conjunction|interplay|combined with|"
    r"as well as|in addition to|along with)\b",
    re.IGNORECASE,
)
ENUMERATION_MARKERS = re.compile(
    r"\b(list|enumerate|all of|every|each of|which ones|what are the|"
    r"identify all|find all|summar(?:y|ise|ize))\b",
    re.IGNORECASE,
)
AMBIGUITY_MARKERS = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|the above|the former|the latter)\b",
    re.IGNORECASE,
)
CONDITIONAL_MARKERS = re.compile(
    r"\b(if|unless|provided that|in case|assuming|would|should we|what if)\b", re.IGNORECASE
)

REFERENCE_TOKENS = 40.0


@dataclass(frozen=True)
class ModelTier:
    name: str
    model: str
    prompt_usd_per_1k: float
    completion_usd_per_1k: float

    def estimate(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens / 1000.0) * self.prompt_usd_per_1k + (
            completion_tokens / 1000.0
        ) * self.completion_usd_per_1k


@dataclass
class RouterConfig:
    cheap: ModelTier = ModelTier("cheap", "gpt-4o-mini", 0.00015, 0.0006)
    capable: ModelTier = ModelTier("capable", "gpt-4o", 0.0025, 0.01)
    simple_below: float = 0.30
    complex_at: float = 0.58
    weights: dict[str, float] | None = None

    def weight_map(self) -> dict[str, float]:
        return self.weights or {
            "length": 0.22,
            "multi_hop": 0.26,
            "context": 0.16,
            "spread": 0.14,
            "enumeration": 0.12,
            "ambiguity": 0.10,
        }


class ModelRouter:
    def __init__(self, config: RouterConfig | None = None) -> None:
        self.config = config or RouterConfig()

    # ------------------------------------------------------------------ #

    def signals(self, query: str, chunks: list[ScoredChunk] | None = None) -> dict[str, float]:
        chunks = chunks or []
        tokens = query.split()

        length = min(1.0, len(tokens) / REFERENCE_TOKENS)

        hop_hits = sum(
            bool(pattern.search(query))
            for pattern in (
                COMPARISON_MARKERS,
                AGGREGATION_MARKERS,
                CAUSAL_MARKERS,
                CONDITIONAL_MARKERS,
                RELATIONAL_MARKERS,
            )
        )
        multi_hop = min(1.0, hop_hits / 2.0)

        context = min(1.0, len(chunks) / 8.0)

        # The strongest signal: evidence scattered across documents means the
        # answer has to be assembled, not quoted.
        distinct_docs = len({c.chunk.doc_id for c in chunks})
        spread = min(1.0, max(0, distinct_docs - 1) / 3.0)

        enumeration = 1.0 if ENUMERATION_MARKERS.search(query) else 0.0

        pronouns = len(AMBIGUITY_MARKERS.findall(query))
        ambiguity = min(1.0, pronouns / 3.0)

        return {
            "length": round(length, 4),
            "multi_hop": round(multi_hop, 4),
            "context": round(context, 4),
            "spread": round(spread, 4),
            "enumeration": round(enumeration, 4),
            "ambiguity": round(ambiguity, 4),
        }

    def score(
        self, query: str, chunks: list[ScoredChunk] | None = None
    ) -> tuple[float, dict[str, float]]:
        signals = self.signals(query, chunks)
        weights = self.config.weight_map()
        total = sum(signals[key] * weights[key] for key in weights)
        return round(total, 4), signals

    def classify(self, score: float) -> QueryComplexity:
        if score < self.config.simple_below:
            return QueryComplexity.SIMPLE
        if score < self.config.complex_at:
            return QueryComplexity.MODERATE
        return QueryComplexity.COMPLEX

    # ------------------------------------------------------------------ #

    def route(
        self,
        query: str,
        chunks: list[ScoredChunk] | None = None,
        *,
        tenant_id: str = "",
        force_tier: str | None = None,
        routing_allowed: bool = True,
        expected_completion_tokens: int = 220,
    ) -> RoutingDecision:
        score, signals = self.score(query, chunks)
        complexity = self.classify(score)

        if force_tier:
            tier_name, reason, overridden = force_tier, f"caller forced tier={force_tier}", True
        elif not routing_allowed:
            tier_name, reason, overridden = (
                "capable",
                "tenant policy disables routing; pinned to the capable model",
                True,
            )
        else:
            tier_name = "capable" if complexity is QueryComplexity.COMPLEX else "cheap"
            top = max(signals, key=lambda k: signals[k] * self.config.weight_map()[k])
            reason = f"score={score:.3f} ({complexity.value}); dominant signal: {top}"
            overridden = False

        tier = self.config.capable if tier_name == "capable" else self.config.cheap

        prompt_tokens = sum(c.chunk.token_estimate for c in (chunks or [])) + len(query) // 4 + 250
        cost = tier.estimate(prompt_tokens, expected_completion_tokens)
        capable_cost = self.config.capable.estimate(prompt_tokens, expected_completion_tokens)
        savings = max(0.0, capable_cost - cost)

        decision = RoutingDecision(
            complexity=complexity,
            score=score,
            tier=tier_name,
            model=tier.model,
            signals=signals,
            reason=reason,
            overridden=overridden,
            estimated_cost_usd=round(cost, 6),
            estimated_savings_usd=round(savings, 6),
        )

        if tenant_id:
            ROUTING.labels(tenant=tenant_id, tier=tier_name, complexity=complexity.value).inc()
            if savings > 0:
                ROUTING_SAVINGS.labels(tenant=tenant_id).inc(savings)

        log.info(
            "routing_decision",
            tenant_id=tenant_id,
            tier=tier_name,
            model=tier.model,
            complexity=complexity.value,
            score=score,
            overridden=overridden,
            estimated_cost_usd=decision.estimated_cost_usd,
            estimated_savings_usd=decision.estimated_savings_usd,
            **{f"signal_{k}": v for k, v in signals.items()},
        )
        return decision

    def should_retry_capable(
        self, decision: RoutingDecision, abstained: bool, attributed: bool
    ) -> bool:
        """The MODERATE-band safety net.

        Escalate only when the cheap model was used on a query that was not
        clearly simple AND the result looks unsatisfactory. Retrying a genuinely
        SIMPLE query that legitimately had no answer would double the cost of
        every out-of-scope question, which is the common way this pattern goes
        wrong in production.
        """
        if decision.tier != "cheap" or decision.overridden:
            return False
        if decision.complexity is QueryComplexity.SIMPLE:
            return False
        return abstained or not attributed
