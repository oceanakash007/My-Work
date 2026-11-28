"""Community summarisation: turning a subgraph into a retrievable unit of text.

This is what makes global search possible. A corpus-wide question -- "what
risks run through all of this?" -- has no answer in any single chunk, so no
amount of chunk retrieval finds it. The answer only exists as a property of the
whole corpus, and a community summary is a materialised, retrievable piece of
exactly that.

The summary is built from the graph, not from the source text. That is the
point: the input is the community's entities, their descriptions, and the
relations between them, which is a compressed, deduplicated, corpus-wide view.
Summarising the underlying chunks instead would just be a longer document, and
would reintroduce the context-length problem the whole design exists to avoid.

**Ordering inside the prompt is load-bearing.** Entities and relations are
sorted by support before truncation, so when a large community exceeds the
budget, what survives is the best-corroborated material rather than whatever
the iterator happened to yield first. A summary built from an arbitrary slice
of a community is worse than no summary, because it is confidently
unrepresentative.

**The offline summariser is extractive and says so.** With no model configured,
summaries are assembled deterministically from entity descriptions and relation
statements. They read as structured notes rather than prose, and they are
faithful by construction -- every clause is a graph fact. That is a real,
useful mode and it is what the quickstart and CI use; it is not a stand-in for
an LLM summary and ARCHITECTURE.md does not pretend otherwise.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from kgrag.graph.base import GraphStore
from kgrag.logging_setup import get_logger
from kgrag.models import Chunk, Community, Entity, Relation
from kgrag.settings import CommunitySettings
from kgrag.telemetry import SUMMARY_CALLS
from kgrag.textutils import split_sentences, stem_set

log = get_logger(__name__)

SYSTEM_PROMPT = """You write a factual summary of one community in a knowledge graph.

You are given the community's entities (with descriptions) and the relations
between them. Write:

TITLE: a short noun phrase naming what this community is about (max 10 words)

Then 3-6 sentences covering: what kinds of entity this community contains, the
relationships that hold it together, and any theme that spans several of its
members.

Use ONLY the given facts. Do not speculate, do not add outside knowledge, and
do not describe what is absent. Name the specific entities -- a summary that
says "several companies" is useless for retrieval."""


class ChatModel(Protocol):
    def complete(self, system: str, user: str, max_tokens: int) -> str: ...

    @property
    def name(self) -> str: ...


class CommunitySummariser:
    def __init__(
        self,
        settings: CommunitySettings,
        store: GraphStore,
        chunks: dict[str, Chunk] | None = None,
        model: object | None = None,
    ) -> None:
        self._s = settings
        self._store = store
        self._chunks = chunks or {}
        self._model = model

    @property
    def generator(self) -> str:
        return getattr(self._model, "name", "extractive") if self._model else "extractive"

    def summarise_all(self, communities: list[Community]) -> int:
        """Summarise every eligible community. Returns how many were written."""
        written = 0
        for community in communities:
            if community.level not in self._s.summarise_levels:
                continue
            if community.size < self._s.min_community_size:
                # Kept in the graph, deliberately not summarised: a two-entity
                # community's summary restates its entity descriptions, and
                # offering it to global search wastes a retrieval slot on
                # something the local path already covers better.
                continue
            self.summarise(community)
            written += 1
            SUMMARY_CALLS.labels(level=str(community.level), generator=self.generator).inc()
        return written

    def summarise(self, community: Community) -> Community:
        entities, relations = self._material(community)
        if self._model is not None:
            title, summary = self._summarise_with_model(entities, relations)
        else:
            title, summary = self._summarise_extractive(entities, relations)
        community.title = title or community.title
        community.summary = summary
        community.summary_model = self.generator
        return community

    def _material(self, community: Community) -> tuple[list[Entity], list[Relation]]:
        """The community's entities and internal relations, ranked and truncated."""
        entities = [
            e
            for e in (self._store.get_entity(eid) for eid in community.entity_ids)
            if e is not None
        ]
        entities.sort(key=lambda e: (-e.support, e.name))

        inside = set(community.entity_ids)
        seen: dict[str, Relation] = {}
        for entity_id in community.entity_ids:
            for relation, other in self._store.neighbours(entity_id):
                if other in inside:
                    seen[relation.relation_id] = relation
        relations = sorted(seen.values(), key=lambda r: (-r.support, r.relation_id))

        return (
            entities[: self._s.summary_max_entities],
            relations[: self._s.summary_max_relations],
        )

    def _render(self, entities: list[Entity], relations: list[Relation]) -> str:
        names = {e.entity_id: e.name for e in entities}
        lines = ["ENTITIES:"]
        lines.extend(
            f"- {e.name} ({e.type.value}, mentioned {e.support}x)"
            + (f": {e.description}" if e.description and e.description != e.name else "")
            for e in entities
        )
        lines.append("")
        lines.append("RELATIONS:")
        lines.extend(
            f"- {names.get(r.subject_id, r.subject_id)} {r.predicate.replace('_', ' ').lower()} "
            f"{names.get(r.object_id, r.object_id)} (supported by {r.support} passage"
            f"{'s' if r.support != 1 else ''})"
            for r in relations
        )
        return "\n".join(lines)

    def _summarise_with_model(
        self, entities: list[Entity], relations: list[Relation]
    ) -> tuple[str, str]:
        model: ChatModel = self._model  # type: ignore[assignment]
        try:
            raw = model.complete(SYSTEM_PROMPT, self._render(entities, relations), max_tokens=500)
        except Exception as exc:
            log.warning("community_summary_failed", error=str(exc)[:300])
            # Degrade to the extractive summary rather than leaving the
            # community unsummarised. An unsummarised community is invisible to
            # global search, so a transient model failure during a build would
            # silently remove part of the corpus from one whole retrieval mode.
            return self._summarise_extractive(entities, relations)

        title = ""
        body = raw.strip()
        for line in body.splitlines():
            if line.upper().startswith("TITLE:"):
                title = line.split(":", 1)[1].strip()
                body = body.replace(line, "", 1).strip()
                break
        return title, body

    def _summarise_extractive(
        self, entities: list[Entity], relations: list[Relation]
    ) -> tuple[str, str]:
        """Deterministic, faithful-by-construction summary.

        Every sentence is a restatement of a graph fact, so there is nothing to
        hallucinate. What it gives up is synthesis -- it cannot notice that
        four separate supply relations amount to a concentration risk -- and
        that is exactly the gap the LLM summariser fills.
        """
        if not entities:
            return "(empty community)", ""

        names = {e.entity_id: e.name for e in entities}
        by_type: dict[str, list[str]] = defaultdict(list)
        for entity in entities:
            by_type[entity.type.value].append(entity.name)

        lead = [e.name for e in entities[:3]]
        title = ", ".join(lead)

        parts: list[str] = []
        # "facilitys" is the giveaway that a summary was assembled by a
        # program rather than written, and these summaries are read by people.
        plural = {
            "FACILITY": "facilities",
            "ORGANISATION": "organisations",
            "PERSON": "people",
            "PRODUCT": "products",
            "LOCATION": "locations",
            "REGULATION": "regulations",
            "EVENT": "events",
            "OTHER": "other entities",
        }
        composition = "; ".join(
            f"{len(members)} "
            f"{plural.get(kind, kind.lower() + 's') if len(members) != 1 else kind.lower()} "
            f"({', '.join(sorted(members)[:4])}"
            f"{', ...' if len(members) > 4 else ''})"
            for kind, members in sorted(by_type.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        )
        parts.append(f"This community contains {composition}.")

        described = [e for e in entities if e.description and e.description != e.name][:4]
        parts.extend(
            f"{e.name}: {e.description.split(':', 1)[-1].strip().rstrip('.')}." for e in described
        )

        if relations:
            statements = [
                f"{names.get(r.subject_id, r.subject_id)} "
                f"{r.predicate.replace('_', ' ').lower()} "
                f"{names.get(r.object_id, r.object_id)}"
                for r in relations[:10]
            ]
            parts.append("Relationships in this community: " + "; ".join(statements) + ".")

        parts.extend(self._salient_sentences(entities))

        documents = sorted({d for e in entities for d in e.doc_ids})
        parts.append(
            f"Drawn from {len(documents)} source document{'s' if len(documents) != 1 else ''}."
        )
        return title, " ".join(parts)

    def _salient_sentences(self, entities: list[Entity], limit: int = 6) -> list[str]:
        """Representative sentences from the community's own source text.

        Without this the extractive summary is a structural inventory: entity
        names, type counts and predicate names. That is faithful and it is
        almost useless for global search, because global search finds
        communities by matching a *thematic* question against the summary.
        "What risks recur across the corpus?" shares no vocabulary at all with
        "3 organisations; 2 facilities; Calder Minerals supplies Helion
        Dynamics" -- the words that carry the theme (risk, concentration,
        review, financing) live in the prose and nowhere else. Measured on
        this corpus, adding them is the difference between global search
        returning one community and returning the five that matter.

        Selection is by how many of the community's OWN entities a sentence
        mentions, which keeps sentences that do the work of tying the
        community together and drops asides. Sentences are copied verbatim, so
        the summary stays faithful by construction.
        """
        if not self._chunks:
            return []

        wanted = {cid for e in entities for cid in e.chunk_ids}
        names = [e.name for e in entities]
        lowered_names = [n.lower() for n in names]

        scored: list[tuple[float, str]] = []
        seen: set[frozenset[str]] = set()
        for chunk_id in sorted(wanted):
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue
            body = chunk.text.split("\n\n", 1)[-1] if "\n\n" in chunk.text else chunk.text
            for sentence in split_sentences(body):
                lowered = sentence.lower()
                hits = sum(1 for n in lowered_names if n in lowered)
                if hits == 0 or len(sentence) < 40:
                    continue
                # Slight preference for sentences carrying a figure: in this
                # corpus the quantified sentences are the ones that make a
                # theme concrete rather than merely asserting it.
                digits = 0.3 if any(ch.isdigit() for ch in sentence) else 0.0
                scored.append((hits + digits - len(sentence) / 4000, sentence.strip()))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        out: list[str] = []
        for _, sentence in scored:
            key = stem_set(sentence)
            if any(len(key & prior) / max(len(key | prior), 1) > 0.6 for prior in seen):
                continue
            seen.add(key)
            out.append(sentence)
            if len(out) >= limit:
                break
        return out
