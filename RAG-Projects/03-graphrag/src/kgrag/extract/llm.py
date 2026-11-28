"""LLM-based extraction with pydantic-validated structured output.

The production path. Everything the pattern extractor cannot do -- nested
clauses, real coreference, domains whose relation vocabulary was not
anticipated -- this does, at the cost of a model call per chunk and of
non-determinism.

Three things here that separate a working extractor from a demo:

**Validation is not optional and not fatal.** A model asked for twenty triples
will occasionally return one whose subject is empty or whose type is invented.
Dropping the bad item and keeping the other nineteen is right; raising and
losing the chunk is wrong, and so is passing the bad item through. Every drop
is counted, and a rising drop rate is a monitored signal that the prompt and
the model have drifted apart.

**Entities are constrained to the text.** The prompt demands exact surface
forms, and any entity whose name does not appear in the chunk is discarded.
Without this check models routinely "helpfully" normalise "Helion" to "Helion
Dynamics Inc." -- inventing a name that exists nowhere in the corpus, which
then fails to match anything at query time.

**Gleaning is a separate call, not a longer prompt.** Asking for "all"
relations in one pass reliably under-returns on dense text. A second pass that
shows what was already found and asks only for what was missed recovers a
useful fraction. It costs a second call per chunk, which is why it is
configurable and defaults to one round.
"""

from __future__ import annotations

import json
from typing import Protocol

from pydantic import ValidationError

from kgrag.extract.schemas import ChunkExtraction, ExtractedEntity, ExtractedRelation
from kgrag.logging_setup import get_logger
from kgrag.models import Chunk, EntityType, ExtractionResult, Mention, RawTriple
from kgrag.telemetry import EXTRACTION_EMPTY, TRIPLES

log = get_logger(__name__)

SYSTEM_PROMPT = """You extract a knowledge graph from text.

Return ONLY JSON matching this schema:
{"entities": [{"name": str, "type": str, "description": str}],
 "relations": [{"subject": str, "predicate": str, "object": str,
                "description": str, "confidence": float}]}

Rules:
- `type` MUST be one of: ORGANISATION, PERSON, PRODUCT, FACILITY, LOCATION,
  REGULATION, EVENT, OTHER. Never invent a type.
- `name` MUST be an exact substring of the text. Do not expand abbreviations,
  do not add legal suffixes, do not correct spelling.
- `predicate` is UPPER_SNAKE_CASE and reads subject->object: SUPPLIES,
  OPERATES, CHIEF_EXECUTIVE_OF, HEADQUARTERED_IN, ACQUIRED, LICENSES_FROM.
- Only assert what the text states. Do not use outside knowledge. Do not
  assert a relation the text denies or merely raises as a possibility.
- `description` is one sentence drawn from the text.
- `confidence` is your own calibration, 0 to 1.
"""

GLEAN_PROMPT = """Some entities and relations in the text above were missed.

Already found:
{found}

Return ONLY the entities and relations that are in the text but NOT in the
list above, in the same JSON format. If nothing was missed, return
{{"entities": [], "relations": []}}.
"""


class ChatModel(Protocol):
    """The narrow slice of a chat API this module needs."""

    def complete_json(self, system: str, user: str, max_tokens: int) -> str: ...

    @property
    def name(self) -> str: ...


class LLMExtractor:
    def __init__(
        self,
        model: ChatModel,
        max_triples_per_chunk: int = 40,
        min_confidence: float = 0.3,
        gleaning_rounds: int = 1,
    ) -> None:
        self._model = model
        self._max_triples = max_triples_per_chunk
        self._min_confidence = min_confidence
        self._rounds = max(1, gleaning_rounds)

    @property
    def name(self) -> str:
        return f"llm:{self._model.name}"

    def extract_corpus(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        return [self.extract_chunk(chunk) for chunk in chunks]

    def extract_chunk(self, chunk: Chunk) -> ExtractionResult:
        entities: dict[str, ExtractedEntity] = {}
        relations: dict[tuple[str, str, str], ExtractedRelation] = {}

        for round_index in range(self._rounds):
            user = chunk.text
            if round_index:
                found = json.dumps(
                    {
                        "entities": sorted(entities),
                        "relations": [f"{s} {p} {o}" for s, p, o in relations],
                    },
                    ensure_ascii=False,
                )
                user = f"{chunk.text}\n\n{GLEAN_PROMPT.format(found=found)}"

            parsed = self._call(SYSTEM_PROMPT, user)
            if parsed is None:
                break

            for entity in parsed.entities:
                if not self._name_in_text(entity.name, chunk.text):
                    TRIPLES.labels(outcome="entity_not_in_text").inc()
                    continue
                entities.setdefault(entity.name, entity)
            for relation in parsed.relations:
                if relation.confidence < self._min_confidence:
                    TRIPLES.labels(outcome="low_confidence").inc()
                    continue
                if not (
                    self._name_in_text(relation.subject, chunk.text)
                    and self._name_in_text(relation.object, chunk.text)
                ):
                    TRIPLES.labels(outcome="endpoint_not_in_text").inc()
                    continue
                if relation.subject == relation.object:
                    # A self-loop is never informative here and breaks the
                    # degree statistics that operators read for graph health.
                    TRIPLES.labels(outcome="self_loop").inc()
                    continue
                relations.setdefault(
                    (relation.subject, relation.predicate, relation.object), relation
                )
                if len(relations) >= self._max_triples:
                    break

        if not relations:
            EXTRACTION_EMPTY.labels(extractor=self.name).inc()

        mentions = tuple(
            Mention.make(
                surface=entity.name,
                type=entity.type,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                description=entity.description,
                start=max(chunk.text.find(entity.name), 0),
            )
            for entity in entities.values()
        )
        triples = tuple(
            RawTriple(
                subject=relation.subject,
                predicate=relation.predicate,
                object=relation.object,
                description=relation.description,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                confidence=relation.confidence,
            )
            for relation in relations.values()
        )
        TRIPLES.labels(outcome="accepted").inc(len(triples))
        return ExtractionResult(
            chunk_id=chunk.chunk_id, mentions=mentions, triples=triples, extractor=self.name
        )

    @staticmethod
    def _name_in_text(name: str, text: str) -> bool:
        """Case-insensitive containment.

        Case-insensitive rather than exact because models reliably title-case
        a shouted dateline, and rejecting that would discard a correct entity
        for a cosmetic difference. Anything beyond a case change is rejected:
        that is the model editing the corpus.
        """
        return name.lower() in text.lower()

    def _call(self, system: str, user: str) -> ChunkExtraction | None:
        try:
            raw = self._model.complete_json(system, user, max_tokens=2000)
        except Exception as exc:
            log.warning("extraction_call_failed", error=str(exc)[:300])
            return None
        try:
            return ChunkExtraction.model_validate_json(self._strip_fence(raw))
        except ValidationError as exc:
            # Second chance: salvage the well-formed items from a response with
            # one bad item. Losing an entire chunk to a single malformed
            # relation is how a graph acquires holes that nobody can explain.
            log.info("extraction_schema_violation", errors=len(exc.errors()))
            return self._salvage(raw)

    @staticmethod
    def _strip_fence(raw: str) -> str:
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
            text = text.rsplit("```", 1)[0]
        return text.strip()

    def _salvage(self, raw: str) -> ChunkExtraction | None:
        try:
            data = json.loads(self._strip_fence(raw))
        except json.JSONDecodeError:
            TRIPLES.labels(outcome="unparseable").inc()
            return None
        if not isinstance(data, dict):
            return None

        entities: list[ExtractedEntity] = []
        for item in data.get("entities", []) or []:
            try:
                entities.append(ExtractedEntity.model_validate(item))
            except ValidationError:
                # A bad type is the overwhelmingly common cause. Keep the
                # entity with type OTHER rather than losing it: an untyped node
                # still carries its relations, and OTHER is monitored.
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    entities.append(
                        ExtractedEntity(
                            name=item["name"][:120],
                            type=EntityType.OTHER,
                            description=str(item.get("description", ""))[:280],
                        )
                    )
                    TRIPLES.labels(outcome="entity_retyped_other").inc()
                else:
                    TRIPLES.labels(outcome="entity_dropped").inc()

        relations: list[ExtractedRelation] = []
        for item in data.get("relations", []) or []:
            try:
                relations.append(ExtractedRelation.model_validate(item))
            except ValidationError:
                TRIPLES.labels(outcome="relation_dropped").inc()

        return ChunkExtraction(entities=entities, relations=relations)
