"""Structured-output schemas for the LLM extractor.

These are the contract handed to the model *and* the validator applied to what
comes back. Keeping them the same object is the point: a schema that is
described in a prompt and validated by hand-written ``if`` statements drifts,
and the drift shows up as a graph that is subtly wrong rather than as an error.

Three details that matter more than they look:

* ``type`` is a closed enum. An open string field invites the model to invent
  ``BATTERY_CHEMISTRY``, and types are used for blocking in entity resolution,
  so a drifting vocabulary silently destroys merge recall.

* ``description`` is capped. Without a cap the model writes a paragraph per
  entity, and since descriptions are embedded for entity linking, a paragraph
  of generic prose makes every entity look similar to every query.

* ``confidence`` is requested per triple. Models are poorly calibrated in the
  absolute, but the *ordering* is informative enough to use as a filter, and
  having the field makes the extractor's uncertainty visible in the graph
  rather than flattened into a boolean.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from kgrag.models import EntityType


class ExtractedEntity(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=120, description="Exact surface form from the text.")
    type: EntityType = Field(description="One of the allowed entity types.")
    description: str = Field(
        default="",
        max_length=280,
        description="One sentence describing this entity, using only the given text.",
    )


class ExtractedRelation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    subject: str = Field(min_length=1, max_length=120)
    predicate: str = Field(
        min_length=2,
        max_length=48,
        description="UPPER_SNAKE_CASE verb phrase, e.g. SUPPLIES, OPERATES, CHIEF_EXECUTIVE_OF.",
    )
    object: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=280)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class ChunkExtraction(BaseModel):
    """The complete response object for one chunk."""

    model_config = ConfigDict(extra="ignore")

    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)


class MergeJudgement(BaseModel):
    """The LLM judge's answer for one ambiguous entity pair.

    ``same`` is the decision; ``reason`` is retained and written into the merge
    provenance, because "why did these two merge?" is the first question asked
    when a merge turns out to be wrong, and reconstructing it after the fact is
    impossible.
    """

    model_config = ConfigDict(extra="ignore")

    same: bool
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=280)


class QueryClass(BaseModel):
    """The LLM query classifier's answer."""

    model_config = ConfigDict(extra="ignore")

    mode: str = Field(description="local or global")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=240)
