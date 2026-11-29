"""Turning a question into a plan someone can argue with before it costs money.

A research agent that "decides what to look into" inside a prompt has no plan —
it has a trajectory, visible only afterwards in the trace. Making the plan an
object bought three things that matter more than elegance:

* **A human can approve it.** In `prod` the plan carries a signature before any
  budget is spent (`plan.require_approval`), because the moment to catch "you
  are researching the wrong question" is before forty fetches, not after.
* **It can be revised in place.** A sub-question that turns out to be
  unanswerable is replaced without discarding the four that worked.
* **Coverage is measurable.** "Did the report answer the question?" is
  unanswerable in general and perfectly answerable against a list of
  sub-questions, which is what the eval's `plan_coverage` metric does.

The heuristic planner is the default: no key, deterministic, and good enough
that the failure modes it has are *visible* ones — a facet that does not apply
produces an obviously irrelevant sub-question, rather than a subtly narrow
investigation nobody notices. The LLM planner is better at genuinely novel
questions and is one config key away.

Each sub-question carries a **source mix floor**, and that is the part worth
lifting from the design. A sub-question about production practice answered
entirely from papers is badly covered even with ten citations, and no amount of
counting sources detects it. Expressing the requirement per sub-question, as a
minimum per kind, makes monoculture a coverage failure the critic can see.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from researchagent.logging_setup import get_logger
from researchagent.models import ResearchPlan, SubQuestion
from researchagent.settings import Settings
from researchagent.telemetry import PLAN_SIZE
from researchagent.textutils import content_tokens

log = get_logger(__name__)

_FRAMING = re.compile(
    r"^\s*(what|which|how|why|when|who|where|do|does|did|is|are|should|could|can|tell me about|"
    r"give me|i want to know|research|investigate|summari[sz]e|explain)\b[\s,:]*",
    re.I,
)
_TRAILING = re.compile(r"[?.!\s]+$")
_SECOND_CLAUSE = re.compile(r",\s+(?:and|or|but)\s+|;\s+|\s+—\s+")
_WORD_TOKEN = re.compile(r"[A-Za-z0-9][\w@.\-]*")
# Long enough to carry a topic, short enough to stay a query rather than a
# restatement of the question.
_MAX_TOPIC_TERMS = 8


@dataclass(frozen=True)
class Facet:
    """One angle a serious literature review covers.

    `triggers` decide whether the angle is *demanded* by the question; `rank`
    decides the order angles are added in when the question does not demand
    enough of them to reach the minimum plan size.
    """

    id: str
    template: str
    rank: int
    mix: dict[str, int] = field(default_factory=dict)
    query_terms: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()


# Ordered by how much a reader would miss them. "Evidence" is first because a
# review without findings is not a review; "open problems" is last because it
# is the one a short report can survive without.
FACETS: tuple[Facet, ...] = (
    Facet(
        id="evidence",
        template="What do studies and reports find about {topic}?",
        rank=1,
        mix={"academic": 2, "web": 1},
        query_terms=("evidence", "results", "study"),
    ),
    Facet(
        id="thresholds",
        template="What targets, thresholds or quantitative recommendations are given for {topic}?",
        rank=2,
        mix={"academic": 1, "web": 1},
        query_terms=("target", "threshold", "benchmark"),
        triggers=("target", "threshold", "how much", "how many", "metric", "score", "rate", "recall", "accuracy"),
    ),
    Facet(
        id="practice",
        template="How do teams apply {topic} in production, and what have they learned?",
        rank=3,
        mix={"web": 2},
        query_terms=("in production", "practice", "lessons"),
        triggers=("production", "practice", "team", "deploy", "operational", "real world", "how do"),
    ),
    Facet(
        id="limitations",
        template="What limitations, failure modes or criticisms are reported for {topic}?",
        rank=4,
        mix={"academic": 1, "web": 1},
        query_terms=("limitations", "failure", "criticism", "bias"),
        triggers=("risk", "limitation", "problem", "failure", "criticism", "bias", "weakness", "drawback"),
    ),
    Facet(
        id="internal",
        template="What does internal guidance or prior internal experience say about {topic}?",
        rank=5,
        mix={"internal": 1},
        query_terms=("internal", "policy", "postmortem"),
        triggers=("our", "internal", "we ", "company", "estate", "policy"),
    ),
    Facet(
        id="cost",
        template="What does {topic} cost to run, in money, compute or human time?",
        rank=6,
        mix={"web": 1},
        query_terms=("cost", "budget", "spend"),
        triggers=("cost", "budget", "price", "spend", "afford", "cheap", "expensive"),
    ),
    Facet(
        id="alternatives",
        template="What alternatives to {topic} are proposed, and how do they compare?",
        rank=7,
        mix={"academic": 1, "web": 1},
        query_terms=("alternative", "versus", "compared"),
        triggers=(" vs ", "versus", "compare", "alternative", "instead of", "better than", "or "),
    ),
    Facet(
        id="open",
        template="Which questions about {topic} remain unresolved in the sources?",
        rank=8,
        mix={"academic": 1},
        query_terms=("open problems", "unresolved", "future work"),
        triggers=("open", "unresolved", "future", "unknown", "gap"),
    ),
)


def topic_of(question: str) -> str:
    """The subject of the question, with the interrogative framing removed.

    "What retrieval recall should a production system target?" becomes
    "retrieval recall production system target" — not grammatical, and not
    meant to be: it is the phrase that gets substituted into a sub-question
    template and pushed into a search box.
    """
    stripped = _TRAILING.sub("", _FRAMING.sub("", question.strip()))
    # Only the first clause. A two-part question — "what targets should we use,
    # and how should teams evaluate them?" — otherwise yields a topic that
    # concatenates both halves into an unsearchable phrase, and every
    # sub-question then inherits the same word salad.
    head = _SECOND_CLAUSE.split(stripped, maxsplit=1)[0]
    source = head if content_tokens(head) else (stripped if content_tokens(stripped) else question)
    # Surface forms, not stems: the topic is substituted into a sub-question a
    # person reads, and "rag system" in a heading looks like a typo where "RAG
    # system" does not. Stemming happens later, where matching needs it.
    seen: list[str] = []
    for word in _WORD_TOKEN.findall(source):
        if not content_tokens(word):
            continue
        if word.lower() not in {existing.lower() for existing in seen}:
            seen.append(word)
    if len(seen) > _MAX_TOPIC_TERMS:
        # English puts the head noun last: "…when adopting automated RAG
        # evaluation" is *about* RAG evaluation, and truncating from the front
        # threw that away and left "open problems risks expect adopting
        # automated", which retrieved fifteen documents and matched nothing in
        # any of them. Keep the opening terms and the final two.
        seen = seen[: _MAX_TOPIC_TERMS - 2] + seen[-2:]
    return " ".join(seen) or question.strip()


class HeuristicPlanner:
    """Facet-based decomposition. Deterministic, keyless, inspectable."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def name(self) -> str:
        return "heuristic"

    def plan(self, question: str) -> ResearchPlan:
        settings = self._settings.plan
        topic = topic_of(question)
        lowered = f" {question.lower()} "

        demanded = [facet for facet in FACETS if any(trigger in lowered for trigger in facet.triggers)]
        chosen = [FACETS[0], *[f for f in demanded if f.id != FACETS[0].id]]
        for facet in sorted(FACETS, key=lambda f: f.rank):
            if len(chosen) >= settings.min_sub_questions:
                break
            if facet not in chosen:
                chosen.append(facet)
        chosen = sorted(chosen, key=lambda f: f.rank)[: settings.max_sub_questions]

        sub_questions = [
            SubQuestion(
                id=f"SQ{index}",
                question=facet.template.format(topic=topic),
                rationale=f"facet: {facet.id}",
                target_mix=dict(facet.mix or settings.default_mix),
                min_sources=settings.default_min_sources,
                seed_queries=self._seeds(topic, facet),
            )
            for index, facet in enumerate(chosen, start=1)
        ]
        plan = ResearchPlan(question=question.strip(), sub_questions=sub_questions, notes=f"planner={self.name}")
        PLAN_SIZE.observe(plan.size)
        return plan

    @staticmethod
    def _seeds(topic: str, facet: Facet) -> list[str]:
        """Two queries per sub-question: the plain one and the angled one.

        More than two is waste — the loop generates further queries from the
        critic's gaps, which are informed by what the first two actually
        returned, and are therefore better than anything guessable up front.
        """
        if not facet.query_terms:
            return [topic]
        # The facet's own words go FIRST. Four sub-questions that all begin
        # with the same topic phrase retrieve the same eight documents and the
        # plan stops being a decomposition; leading with "in production" or
        # "limitations" is what makes each facet pull a different shelf.
        return [f"{' '.join(facet.query_terms)} {topic}", topic]


_SYSTEM = (
    "You decompose a research question into independent sub-questions. Return JSON: "
    '{"sub_questions": [{"question": "...", "rationale": "...", '
    '"target_mix": {"academic": 1, "web": 1, "internal": 0}, "seed_queries": ["..."]}]}. '
    "Each sub-question must be answerable from sources on its own, must not restate the "
    "others, and must name the kinds of source it needs. Do not answer the question."
)


class LLMPlanner:
    """Model-written plans, schema-validated, with the heuristic as the floor.

    The fallback is not defensive padding. A malformed plan is the single
    cheapest failure in this system to recover from and the most expensive to
    ignore: a run started from a plan with one vague sub-question spends the
    whole budget before anyone sees that the decomposition was wrong.
    """

    def __init__(self, settings: Settings, chat: object) -> None:
        self._settings = settings
        self._chat = chat
        self._fallback = HeuristicPlanner(settings)

    @property
    def name(self) -> str:
        return "llm"

    def plan(self, question: str) -> ResearchPlan:
        complete_json = getattr(self._chat, "complete_json", None)
        if complete_json is None:
            return self._fallback.plan(question)
        settings = self._settings.plan
        prompt = (
            f"Research question: {question}\n\n"
            f"Produce between {settings.min_sub_questions} and {settings.max_sub_questions} sub-questions."
        )
        try:
            payload = json.loads(complete_json(_SYSTEM, prompt, self._settings.llm.max_output_tokens))
            items = payload["sub_questions"] if isinstance(payload, dict) else []
        except Exception as exc:
            log.warning("plan_generation_failed", error=str(exc)[:200])
            return self._fallback.plan(question)

        sub_questions: list[SubQuestion] = []
        for index, item in enumerate(items[: settings.max_sub_questions], start=1):
            if not isinstance(item, dict) or not str(item.get("question", "")).strip():
                continue
            mix = {
                str(kind): int(count)
                for kind, count in dict(item.get("target_mix") or {}).items()
                if isinstance(count, int | float) and int(count) > 0
            }
            sub_questions.append(
                SubQuestion(
                    id=f"SQ{index}",
                    question=str(item["question"]).strip(),
                    rationale=str(item.get("rationale", "")),
                    target_mix=mix or dict(settings.default_mix),
                    min_sources=settings.default_min_sources,
                    seed_queries=[str(q) for q in (item.get("seed_queries") or [])][:3]
                    or [topic_of(str(item["question"]))],
                )
            )
        if len(sub_questions) < settings.min_sub_questions:
            log.warning("plan_too_small", produced=len(sub_questions))
            return self._fallback.plan(question)
        plan = ResearchPlan(question=question.strip(), sub_questions=sub_questions, notes=f"planner={self.name}")
        PLAN_SIZE.observe(plan.size)
        return plan


def build_planner(settings: Settings, chat: object | None = None) -> HeuristicPlanner | LLMPlanner:
    if chat is not None and settings.llm.provider != "extractive":
        return LLMPlanner(settings, chat)
    return HeuristicPlanner(settings)


def approve(plan: ResearchPlan, approver: str) -> ResearchPlan:
    """Record a human decision on the plan. Named, because an approval with no
    name is an audit trail with a hole in it."""
    plan.approved = True
    plan.approved_by = approver
    return plan


def revise(plan: ResearchPlan, sub_id: str, question: str, *, seed_queries: list[str] | None = None) -> ResearchPlan:
    """Replace one sub-question, bumping the revision and clearing approval.

    Clearing the approval is the point: a plan edited after it was signed off
    is a different plan, and silently carrying the signature forward would make
    the approval meaningless.
    """
    target = plan.find(sub_id)
    if target is None:
        raise KeyError(f"no sub-question {sub_id!r} in plan {plan.plan_id}")
    target.question = question.strip()
    target.rationale = "revised by operator"
    target.status = "pending"
    target.iterations = 0
    if seed_queries is not None:
        target.seed_queries = seed_queries
    plan.revision += 1
    plan.approved = False
    plan.approved_by = ""
    return plan
