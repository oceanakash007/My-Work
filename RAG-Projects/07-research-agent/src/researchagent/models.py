"""Data contracts for the research agent.

The organising idea: **the unit of knowledge is a claim, not a document.**

A research agent that tracks documents can tell you which sources it read. A
research agent that tracks claims can tell you that three sources say the
retrieval recall target is 0.9 and one says 0.7, that the outlier is the only
one reporting on a multi-hop benchmark, and that no source addresses cost at
all. Those are the statements a literature review is actually made of, and they
are the reason every type below is shaped around `Claim`.

Three consequences run through the whole file:

* a claim carries **its own source**, so a citation cannot be lost in a later
  aggregation step and cannot be invented in a later generation step;
* claims about the same thing are grouped into a `ClaimGroup` with an explicit
  **stance** — agree, disagree, uncorroborated — rather than averaged;
* the report is a **schema**, not prose. Filling a structure and rendering it
  is what makes "every sentence has a citation" a checkable property instead of
  an instruction in a prompt.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


def now() -> datetime:
    return datetime.now(UTC)


def stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


class RoundTrips(BaseModel):
    """Serialises to JSON that can be read back, at any nesting depth."""

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        computed = cls.model_computed_fields
        if computed and isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in computed}
        return data

    def dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Frozen(RoundTrips):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Mutable(RoundTrips):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# sources
# --------------------------------------------------------------------------- #


class SourceKind(StrEnum):
    """Where a source came from, which decides how much it is worth.

    Not a taxonomy for its own sake: the research plan specifies a *source mix*
    per sub-question ("this one needs papers, that one needs practitioner
    reports"), and coverage is judged against that mix. A sub-question answered
    entirely by vendor blog posts is not adequately covered even if it has ten
    citations.
    """

    ACADEMIC = "academic"
    WEB = "web"
    INTERNAL = "internal"
    DOCS = "docs"


class SourceRef(Frozen):
    """A citable source. The bibliography is built from these."""

    source_id: str = Field(min_length=1)
    kind: SourceKind
    title: str = Field(min_length=1)
    # The provider's own identifier — a library filename, an arXiv id, a
    # canonical URL. `source_id` is a *display* label (S1, S2) assigned in
    # discovery order so citations read like citations; `key` is what survives
    # across runs, and is therefore what the golden set and the deduplicator
    # match on. Conflating the two makes every eval example break the moment a
    # search returns its results in a different order.
    key: str = ""
    url: str = ""
    authors: tuple[str, ...] = ()
    venue: str = ""
    published: str = ""
    doi: str = ""
    arxiv_id: str = ""
    retrieved_at: datetime = Field(default_factory=now)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def locator(self) -> str:
        """What appears inline in the report, e.g. ``[S3]``."""
        return self.source_id

    def citation(self) -> str:
        """One bibliography line.

        Deliberately not a formal style (APA, IEEE). A style adds rules about
        punctuation that add no information, and the thing a reader needs from
        a research agent's bibliography is a resolvable identifier — a URL, a
        DOI, an arXiv id — which is what this puts first among the optionals.
        """
        parts: list[str] = []
        if self.authors:
            names = ", ".join(self.authors[:3]) + (" et al." if len(self.authors) > 3 else "")
            parts.append(names)
        if self.published:
            parts.append(f"({self.published})")
        parts.append(f"*{self.title}*")
        if self.venue:
            parts.append(self.venue)
        identifier = self.doi and f"doi:{self.doi}" or (self.arxiv_id and f"arXiv:{self.arxiv_id}") or self.url
        if identifier:
            parts.append(identifier)
        return ". ".join(p for p in parts if p)


class Document(Frozen):
    """A source that has actually been **read**, not just found.

    The distinction is the point of the fetch stage. A search result's snippet
    is written to make you click, is chosen by the search engine rather than by
    relevance to your sub-question, and is routinely a sentence from the
    introduction. Reasoning over snippets produces a report that reads like a
    search-results page, which is what the toy version of this system is.
    """

    source: SourceRef
    text: str = Field(min_length=1)
    sections: tuple[str, ...] = ()
    fetched_at: datetime = Field(default_factory=now)
    truncated: bool = False
    fetch_note: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def words(self) -> int:
        return len(self.text.split())


class SearchHit(Frozen):
    """A candidate before it has been read."""

    source: SourceRef
    snippet: str = ""
    score: float = 0.0
    query: str = ""


# --------------------------------------------------------------------------- #
# the plan
# --------------------------------------------------------------------------- #


class SubQuestion(Mutable):
    """One investigable question, with the source mix it needs.

    `target_mix` is a floor, not a quota: "at least two academic sources and at
    least one practitioner source". Expressed as minimums because the failure
    it guards against is *monoculture* — a sub-question about production
    practice answered entirely from papers, or one about theory answered
    entirely from blog posts.
    """

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    rationale: str = ""
    target_mix: dict[str, int] = Field(default_factory=dict)
    min_sources: int = Field(default=3, ge=1)
    seed_queries: list[str] = Field(default_factory=list)
    status: str = "pending"
    iterations: int = Field(default=0, ge=0)

    def mix_shortfall(self, have: dict[str, int]) -> dict[str, int]:
        """How far the evidence falls short of the requested mix, per kind."""
        return {kind: need - have.get(kind, 0) for kind, need in self.target_mix.items() if have.get(kind, 0) < need}


class ResearchPlan(Mutable):
    """The typed plan. Trackable, and re-plannable mid-run.

    A plan held as prose in a prompt cannot be inspected, cannot be approved by
    a human before the expensive part starts, and cannot be partially revised
    when one sub-question turns out to be unanswerable. All three of those are
    requirements here, so the plan is an object.
    """

    plan_id: str = Field(default_factory=lambda: stable_id("plan", now().isoformat()))
    question: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=now)
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    notes: str = ""
    approved: bool = False
    approved_by: str = ""
    revision: int = Field(default=1, ge=1)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def size(self) -> int:
        return len(self.sub_questions)

    def find(self, sub_id: str) -> SubQuestion | None:
        return next((s for s in self.sub_questions if s.id == sub_id), None)


# --------------------------------------------------------------------------- #
# claims and consensus
# --------------------------------------------------------------------------- #


class Claim(Frozen):
    """One atomic statement, with the source it came from.

    `quote` is kept alongside `text` on purpose. The claim is a normalised
    statement suitable for comparison; the quote is the sentence it was taken
    from, which is what an auditor checks. A claim-extraction step that keeps
    only its own paraphrase is a claim-extraction step whose hallucinations are
    undetectable.
    """

    claim_id: str = Field(min_length=1)
    sub_question_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    section: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    quantities: tuple[str, ...] = ()

    @staticmethod
    def make(sub_question_id: str, source_id: str, text: str, quote: str, **kwargs: Any) -> Claim:
        return Claim(
            claim_id=stable_id("c", source_id, text[:120]),
            sub_question_id=sub_question_id,
            source_id=source_id,
            text=text,
            quote=quote,
            **kwargs,
        )


class Stance(StrEnum):
    """What a set of claims about the same thing amounts to.

    `UNCORROBORATED` is the one that earns its place. A single source saying
    something is not the same as several sources agreeing, and a report that
    presents both identically is a report that launders one blog post into a
    finding.
    """

    CONSENSUS = "consensus"
    DISAGREEMENT = "disagreement"
    UNCORROBORATED = "uncorroborated"


class ClaimGroup(Mutable):
    """Claims about the same proposition, with the stance across them."""

    group_id: str = Field(min_length=1)
    sub_question_id: str = Field(min_length=1)
    topic: str = ""
    stance: Stance = Stance.UNCORROBORATED
    claims: list[Claim] = Field(default_factory=list)
    conflict: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def source_ids(self) -> list[str]:
        return sorted({c.source_id for c in self.claims})

    @computed_field  # type: ignore[prop-decorator]
    @property
    def support(self) -> int:
        return len(self.source_ids)

    def representative(self) -> Claim:
        """The claim that speaks for the group.

        The most confident one, and on a tie the longest — a longer statement
        carries more of the qualifiers that make a finding usable ("on
        single-hop questions", "with a reranker"). Ties broken deterministically
        so two runs over the same evidence render the same report.
        """
        return max(self.claims, key=lambda c: (c.confidence, len(c.text), c.claim_id))


# --------------------------------------------------------------------------- #
# the coverage critic
# --------------------------------------------------------------------------- #


class CoverageVerdict(StrEnum):
    ADEQUATE = "adequate"
    THIN = "thin"
    CONFLICTED = "conflicted"
    UNADDRESSED = "unaddressed"


class Coverage(Frozen):
    """The critic's structured judgement about one sub-question.

    A verdict plus the *reason* plus the *gaps as searchable queries*. The last
    part is what makes the loop autonomous rather than merely repetitive: a
    critic that says "needs more research" without saying what to look for
    produces a second identical search.
    """

    sub_question_id: str
    verdict: CoverageVerdict
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = ""
    gaps: tuple[str, ...] = ()
    follow_up_queries: tuple[str, ...] = ()
    judge: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def satisfied(self) -> bool:
        return self.verdict is CoverageVerdict.ADEQUATE


class StopReason(StrEnum):
    COMPLETE = "complete"
    MAX_ITERATIONS = "max_iterations"
    MAX_SOURCES = "max_sources"
    MAX_FETCHES = "max_fetches"
    TIME_BUDGET = "time_budget"
    TOKEN_BUDGET = "token_budget"
    COST_BUDGET = "cost_budget"
    NO_NEW_QUERIES = "no_new_queries"
    BLOCKED = "blocked"

    @property
    def is_limit(self) -> bool:
        return self in {
            StopReason.MAX_ITERATIONS,
            StopReason.MAX_SOURCES,
            StopReason.MAX_FETCHES,
            StopReason.TIME_BUDGET,
            StopReason.TOKEN_BUDGET,
            StopReason.COST_BUDGET,
        }


class Usage(Mutable):
    searches: int = 0
    fetches: int = 0
    fetch_failures: int = 0
    documents: int = 0
    claims: int = 0
    critic_calls: int = 0
    iterations: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0


class ResearchStep(Mutable):
    """One recorded action, so a run can be replayed and audited."""

    index: int
    stage: str
    sub_question_id: str = ""
    detail: str = ""
    queries: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    verdict: str = ""
    seconds: float = 0.0


# --------------------------------------------------------------------------- #
# the report
# --------------------------------------------------------------------------- #


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Finding(Mutable):
    """One sub-question's answer, assembled from claim groups."""

    sub_question_id: str
    question: str
    summary: str = ""
    groups: list[ClaimGroup] = Field(default_factory=list)
    confidence: Confidence = Confidence.LOW
    coverage: Coverage | None = None
    source_mix: dict[str, int] = Field(default_factory=dict)
    open_points: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def source_ids(self) -> list[str]:
        return sorted({s for g in self.groups for s in g.source_ids})

    @computed_field  # type: ignore[prop-decorator]
    @property
    def disagreements(self) -> int:
        return sum(1 for g in self.groups if g.stance is Stance.DISAGREEMENT)


class Report(Mutable):
    """The schema the generator fills. Rendering is a separate, dumb step.

    Structured generation rather than freeform prose is the central choice of
    the whole system, and `docs/ARCHITECTURE.md` argues it at length. The short
    version: a prompt asking for a cited report produces a document whose
    citations can only be checked by reading it, while a *filled schema*
    produces a document where "every sentence resolves to a source" is an
    assertion a function makes.
    """

    report_id: str = Field(default_factory=lambda: stable_id("rep", now().isoformat()))
    question: str = Field(min_length=1)
    generated_at: datetime = Field(default_factory=now)
    executive_summary: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    bibliography: list[SourceRef] = Field(default_factory=list)
    usage: Usage = Usage()
    stop_reason: StopReason = StopReason.COMPLETE
    plan: ResearchPlan | None = None
    limitations: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def claim_count(self) -> int:
        return sum(len(g.claims) for f in self.findings for g in f.groups)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def disagreement_count(self) -> int:
        return sum(f.disagreements for f in self.findings)

    def source(self, source_id: str) -> SourceRef | None:
        return next((s for s in self.bibliography if s.source_id == source_id), None)


CITATION = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def cited_ids(text: str) -> list[str]:
    """Every source id referenced inline, e.g. ``[S1, S4]`` → ``["S1", "S4"]``.

    One regex used by the renderer, the quality gate and the tests, so that
    "what counts as a citation" has exactly one definition. Three definitions
    of a citation format is how a citation checker comes to pass a report the
    renderer never cited properly.
    """
    out: list[str] = []
    for match in CITATION.findall(text):
        out.extend(part.strip() for part in match.split(","))
    return out
