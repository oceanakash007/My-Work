"""Data contracts for the whole pipeline.

Everything that crosses a module boundary is a pydantic model, for three
reasons that matter more in a graph system than in a plain vector RAG:

1. *Extraction output is untrusted.* An LLM asked for triples will
   occasionally return a relation whose subject is an empty string, or an
   entity type it invented. Validating at the boundary means the graph
   builder never has to defend against malformed input, and the failure is
   attributed to the extractor rather than surfacing 200 lines later as a
   ``KeyError`` in community detection.

2. *Provenance is a first-class field, not a debugging afterthought.* Every
   canonical entity carries the mentions merged into it and every relation
   carries the chunks that support it. Without this you cannot answer the
   question an operator actually asks -- "why does the graph think these two
   companies are related?" -- and you cannot undo a bad merge.

3. *Identity is derived, never generated.* Entity and relation ids are
   deterministic functions of their content, so rebuilding the graph from the
   same corpus produces the same ids. Random UUIDs would make every rebuild a
   full diff and would make incremental ingestion untestable.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

# --------------------------------------------------------------------------- #
# identity
# --------------------------------------------------------------------------- #

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")
_COMBINING = re.compile(r"[̀-ͯ]")


def normalise_name(name: str) -> str:
    """Canonical form used for ids and for exact-match blocking.

    Lowercase, diacritics folded, punctuation stripped, whitespace collapsed.

    Folding diacritics is not cosmetic. One source writes "Nyström" and
    another writes "Nystrom", and they are the same commissioner; without
    folding they share no exact key, score only in the ambiguous band, and
    typically end up as two nodes each holding half the regulator's edges.
    Decomposing to NFKD and dropping the combining marks handles the whole
    family of these -- accents, cedillas, umlauts -- with one rule.

    Deliberately NOT stemmed and NOT stop-worded: "The Global Grid Council"
    and "Global Grid Council" must collide, but "Helion Dynamics" and "Helion
    Therapeutics" must not, and stemming brings those two closer together for
    no benefit at all.
    """
    decomposed = unicodedata.normalize("NFKD", name.lower())
    folded = _COMBINING.sub("", decomposed)
    return _WS.sub(" ", _PUNCT.sub(" ", folded)).strip()


# Titles and honorifics that stand in for a forename in news prose:
# "Commissioner Nystrom", "Dr Tanaka". They carry no identity and must not
# count as a distinguishing token.
PERSON_TITLES = frozenset(
    """
    mr mrs ms miss dr prof professor sir dame lord lady rev president chair
    chairman chairwoman commissioner chancellor secretary minister senator
    governor judge justice captain colonel general admiral
    """.split()
)


def strip_person_title(name: str) -> str:
    parts = name.split()
    while parts and normalise_name(parts[0]).rstrip(".") in PERSON_TITLES:
        parts = parts[1:]
    return " ".join(parts) if parts else name


_DIGIT_RUN = re.compile(r"\d+")


def digit_signature(name: str) -> tuple[str, ...]:
    """The sorted digit runs in a name.

    Numbers inside an entity name are almost always identifiers -- a model
    generation, a standard number, a compound code -- and two identifiers that
    differ identify two different things. "Aurora-7" and "Aurora-6" are one
    character apart and score 93 on any string metric; "Kestrel" and
    "Kestrel-2" score 100 because one token set contains the other. Comparing
    digit signatures separates all of these in one rule, while leaving
    "Aurora-7" and "Aurora 7" (same signature, punctuation only) together.
    """
    return tuple(sorted(_DIGIT_RUN.findall(name)))


def stable_id(prefix: str, *parts: str) -> str:
    """Content-addressed id.

    Truncated to 16 hex characters (64 bits). At the corpus sizes this system
    targets -- up to a few million entities -- the birthday bound puts the
    collision probability around 1e-7, which is well below the rate at which
    entity resolution itself makes mistakes. Using the full digest would just
    make every log line and Cypher query harder to read.
    """
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


NonEmptyStr = Annotated[str, Field(min_length=1)]


class RoundTrips(BaseModel):
    """A model that can be written to disk and read back.

    ``model_dump`` includes computed fields, and ``extra="forbid"`` then
    rejects them on the way back in, so a model carrying a ``@computed_field``
    serialises perfectly and cannot be loaded. The failure surfaces only on a
    save-then-load cycle, which is exactly the path an in-memory test never
    exercises -- and then it is not a subtle degradation, it is the service
    failing to start.

    ``dump`` derives the exclusion set from ``model_computed_fields`` rather
    than naming fields, so adding a computed property later cannot silently
    reintroduce the bug.
    """

    def dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude=set(type(self).model_computed_fields))


class Frozen(RoundTrips):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Mutable(RoundTrips):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# source documents
# --------------------------------------------------------------------------- #


class EntityType(StrEnum):
    """A deliberately small, closed type set.

    An open vocabulary is tempting -- the LLM will happily emit
    ``BATTERY_CHEMISTRY`` -- but types are used for blocking during entity
    resolution and for filtering during traversal, and both degrade badly when
    the vocabulary drifts. ``OTHER`` is the escape hatch, and a rising
    ``OTHER`` share is a monitored signal that the type set needs revisiting
    (see OPERATIONS.md).
    """

    ORGANISATION = "ORGANISATION"
    PERSON = "PERSON"
    PRODUCT = "PRODUCT"
    FACILITY = "FACILITY"
    LOCATION = "LOCATION"
    REGULATION = "REGULATION"
    EVENT = "EVENT"
    OTHER = "OTHER"


class Document(Frozen):
    doc_id: NonEmptyStr
    title: str = ""
    source: str = ""
    published: str = ""
    path: str = ""
    text: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def content_hash(self) -> str:
        """Used by incremental ingestion to skip unchanged documents."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


class Chunk(Frozen):
    chunk_id: NonEmptyStr
    doc_id: NonEmptyStr
    ordinal: int = Field(ge=0)
    text: NonEmptyStr
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    title: str = ""

    @staticmethod
    def make(doc_id: str, ordinal: int, text: str, start: int, end: int, title: str = "") -> Chunk:
        return Chunk(
            chunk_id=stable_id("c", doc_id, str(ordinal)),
            doc_id=doc_id,
            ordinal=ordinal,
            text=text,
            start=start,
            end=end,
            title=title,
        )


# --------------------------------------------------------------------------- #
# extraction output
# --------------------------------------------------------------------------- #


class Mention(Frozen):
    """One surface form of one entity, in one chunk.

    The unit that extraction produces and that entity resolution consumes.
    Keeping mentions separate from canonical entities is what makes a bad
    merge reversible: unmerging is re-running resolution over the mention set
    with one pair pinned apart, not re-extracting the corpus.
    """

    mention_id: NonEmptyStr
    surface: NonEmptyStr
    type: EntityType
    description: str = ""
    chunk_id: NonEmptyStr
    doc_id: NonEmptyStr
    start: int = Field(default=0, ge=0)

    @staticmethod
    def make(
        surface: str,
        type: EntityType,
        chunk_id: str,
        doc_id: str,
        description: str = "",
        start: int = 0,
    ) -> Mention:
        return Mention(
            mention_id=stable_id("m", chunk_id, surface, str(start)),
            surface=surface.strip(),
            type=type,
            description=description.strip(),
            chunk_id=chunk_id,
            doc_id=doc_id,
            start=start,
        )


class RawTriple(Frozen):
    """An (entity, relation, entity) statement as extracted, before resolution.

    Subject and object are *surface forms*, not entity ids: at extraction time
    the canonical entities do not exist yet. Binding these to ids is entity
    resolution's job, and keeping the two stages separate is what allows the
    graph to be rebuilt with different resolution settings without re-reading
    the corpus.
    """

    subject: NonEmptyStr
    predicate: NonEmptyStr
    object: NonEmptyStr
    description: str = ""
    chunk_id: NonEmptyStr
    doc_id: NonEmptyStr
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("predicate")
    @classmethod
    def _normalise_predicate(cls, value: str) -> str:
        # Predicates are compared for equality when relations are deduplicated,
        # so casing and spacing differences would silently create parallel
        # edges: SUPPLIES and supplies must be one relation, not two.
        return _WS.sub("_", value.strip().lower()).upper()


class ExtractionResult(Frozen):
    """What an extractor returns for one chunk."""

    chunk_id: NonEmptyStr
    mentions: tuple[Mention, ...] = ()
    triples: tuple[RawTriple, ...] = ()
    extractor: str = ""


# --------------------------------------------------------------------------- #
# resolved graph
# --------------------------------------------------------------------------- #


class Entity(Mutable):
    """A canonical entity: the merge of one or more mentions."""

    entity_id: NonEmptyStr
    name: NonEmptyStr
    type: EntityType
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    mention_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def support(self) -> int:
        """How many mentions were merged into this entity.

        Exposed rather than left internal because it is the first number an
        operator looks at when a merge is suspect: an entity with support 40
        that should have been two entities is a much worse problem than one
        with support 2.
        """
        return len(self.mention_ids)

    @staticmethod
    def make(name: str, type: EntityType, description: str = "") -> Entity:
        return Entity(
            entity_id=stable_id("e", type.value, normalise_name(name)),
            name=name.strip(),
            type=type,
            description=description.strip(),
        )


class Relation(Mutable):
    """A typed, weighted, provenance-carrying edge between canonical entities."""

    relation_id: NonEmptyStr
    subject_id: NonEmptyStr
    object_id: NonEmptyStr
    predicate: NonEmptyStr
    description: str = ""
    chunk_ids: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def support(self) -> int:
        """Distinct chunks asserting this relation.

        This is the edge weight used by community detection, and the choice is
        load-bearing. Weighting by *mention* count would let one verbose
        document dominate the partition; weighting by *distinct chunk* count
        means a relation repeated three times in one article counts once per
        chunk it actually appears in, and a relation corroborated by three
        separate articles outweighs it. Community structure should follow the
        corpus, not the prose style of one writer.
        """
        return len(self.chunk_ids)

    @staticmethod
    def make(subject_id: str, predicate: str, object_id: str, description: str = "") -> Relation:
        return Relation(
            relation_id=stable_id("r", subject_id, predicate, object_id),
            subject_id=subject_id,
            object_id=object_id,
            predicate=predicate,
            description=description,
        )


class Community(Mutable):
    """A Leiden community at one level of the hierarchy."""

    community_id: NonEmptyStr
    level: int = Field(ge=0)
    entity_ids: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    child_ids: list[str] = Field(default_factory=list)
    title: str = ""
    summary: str = ""
    summary_model: str = ""
    # Rank is used to choose which communities to consider for a global query
    # before any embedding is computed, so an unsummarised or trivial community
    # never costs an LLM call.
    rank: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def size(self) -> int:
        return len(self.entity_ids)


class GraphStats(Frozen):
    entities: int = 0
    relations: int = 0
    communities: int = 0
    levels: int = 0
    isolated_entities: int = 0
    mean_degree: float = 0.0
    density: float = 0.0
    largest_component: int = 0
    built_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


# --------------------------------------------------------------------------- #
# retrieval
# --------------------------------------------------------------------------- #


class RetrievalMode(StrEnum):
    LOCAL = "local"
    GLOBAL = "global"
    VECTOR = "vector"
    AUTO = "auto"


class ModeDecision(Frozen):
    """Why the router chose the mode it chose.

    Returned to the caller and logged. A router whose decisions cannot be
    explained cannot be tuned, and mode selection is the single highest-impact
    knob in a dual-mode system: a global question answered locally returns a
    confident, narrow, wrong-shaped answer.
    """

    mode: RetrievalMode
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    classifier: str = ""
    signals: dict[str, float] = Field(default_factory=dict)
    linked_entities: list[str] = Field(default_factory=list)


class ContextUnit(Frozen):
    """One piece of evidence placed in the prompt.

    ``kind`` distinguishes graph-derived context from raw text so the answer
    can cite them differently and so the eval harness can measure how much of
    the answer rests on the graph versus on the underlying chunks.
    """

    kind: str  # "entity" | "relation" | "community" | "chunk"
    ref_id: str
    text: str
    score: float = 0.0
    doc_ids: list[str] = Field(default_factory=list)


class RetrievalResult(Mutable):
    mode: RetrievalMode
    decision: ModeDecision
    units: list[ContextUnit] = Field(default_factory=list)
    seed_entity_ids: list[str] = Field(default_factory=list)
    community_ids: list[str] = Field(default_factory=list)
    hops: int = 0
    fell_back: bool = False
    fallback_reason: str = ""


class Citation(Frozen):
    ref_id: str
    kind: str
    doc_ids: list[str] = Field(default_factory=list)


class Answer(Mutable):
    question: str
    answer: str
    mode: RetrievalMode
    decision: ModeDecision
    citations: list[Citation] = Field(default_factory=list)
    context_units: list[ContextUnit] = Field(default_factory=list)
    abstained: bool = False
    degraded: bool = False
    degraded_reason: str = ""
    model: str = ""
    latency_ms: float = 0.0
    usage: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# entity resolution evaluation
# --------------------------------------------------------------------------- #


class MergeDecision(Frozen):
    """One labelled pair from the entity-resolution test set.

    ``should_merge`` is the human label. ``difficulty`` is annotation, not
    input: it lets the harness report precision and recall separately on the
    hard pairs, which is where the useful signal is. A resolver that scores
    0.99 overall while failing every hard pair is a resolver that will merge
    Helion Dynamics into Helion Therapeutics the first time both appear.
    """

    left: NonEmptyStr
    right: NonEmptyStr
    should_merge: bool
    difficulty: str = "easy"
    note: str = ""


class ResolutionScore(Frozen):
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 1.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 1.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0
