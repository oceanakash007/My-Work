"""Entity linking: from a question's words to graph nodes.

Everything the local path does depends on getting this right, and it fails
quietly. If "Calder" links to nothing, local search has no seed, falls back to
vector retrieval, and the user gets a reasonable answer with no indication
that the graph was never consulted. If "Calder" links to the *wrong* node, the
traversal returns a coherent, well-formed neighbourhood of something else, and
the answer is confidently about the wrong company.

So linking uses three channels and combines them, rather than picking one:

1. **Exact and alias match** on normalised names. Free, and correct whenever
   the user types the name as the corpus writes it. This carries most of the
   traffic.

2. **Character-n-gram overlap.** Catches "Calder" against "Calder Minerals",
   misspellings, and inflections, at the cost of ranking "Calder Minerals" and
   "Tarn Valley Mine" uncomfortably close on short queries.

3. **Embedding similarity against the entity's name-and-description.** The
   only channel that can use context: "the battery maker" links to Helion
   Dynamics through the description, not through the name.

The combination is a max, not a sum. A sum rewards an entity that is mediocre
on all three channels over one that is perfect on a single channel, and
"perfect on one channel" -- an exact name match -- is exactly the case that
must always win.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kgrag.embeddings.base import Embedder
from kgrag.graph.base import GraphStore
from kgrag.models import Entity, normalise_name
from kgrag.textutils import char_ngrams, jaccard, proper_noun_spans, split_sentences

EXACT_SCORE = 1.0
ALIAS_SCORE = 0.97


@dataclass
class LinkedEntity:
    entity: Entity
    score: float
    channel: str
    matched: str


class EntityLinker:
    def __init__(self, store: GraphStore, embedder: Embedder | None = None) -> None:
        self._store = store
        self._embedder = embedder
        self._entities = store.all_entities()
        self._by_name: dict[str, Entity] = {}
        self._by_alias: dict[str, Entity] = {}
        self._grams: dict[str, frozenset[str]] = {}
        for entity in self._entities:
            self._by_name.setdefault(normalise_name(entity.name), entity)
            for alias in entity.aliases:
                self._by_alias.setdefault(normalise_name(alias), entity)
            self._grams[entity.entity_id] = char_ngrams(normalise_name(entity.name), 3)

        self._matrix: np.ndarray | None = None
        if embedder is not None and self._entities:
            self._matrix = embedder.encode(
                [f"{e.name}. {e.description}".strip() for e in self._entities]
            )

    @staticmethod
    def candidate_spans(question: str) -> list[str]:
        """Capitalised spans, plus the whole question as a fallback probe.

        The whole question is included because a user may name no entity at
        all -- "who runs the battery company?" -- and the embedding channel
        can still link that through the description. Without it, the local
        path would refuse any query written in lowercase.
        """
        spans: list[str] = []
        for sentence in split_sentences(question) or [question]:
            spans.extend(surface for surface, _ in proper_noun_spans(sentence))
        # Lowercase questions produce no capitalised span at all; fall back to
        # the raw text so the embedding channel still has something to work on.
        return list(dict.fromkeys(spans)) or [question.strip()]

    def link(self, question: str, top_k: int = 6, min_score: float = 0.4) -> list[LinkedEntity]:
        spans = self.candidate_spans(question)
        best: dict[str, LinkedEntity] = {}

        def offer(entity: Entity, score: float, channel: str, matched: str) -> None:
            current = best.get(entity.entity_id)
            if current is None or score > current.score:
                best[entity.entity_id] = LinkedEntity(entity, score, channel, matched)

        for span in spans:
            key = normalise_name(span)
            if not key:
                continue
            exact = self._by_name.get(key)
            if exact is not None:
                offer(exact, EXACT_SCORE, "exact", span)
                continue
            alias = self._by_alias.get(key)
            if alias is not None:
                offer(alias, ALIAS_SCORE, "alias", span)
                continue

            span_grams = char_ngrams(key, 3)
            for entity in self._entities:
                overlap = jaccard(span_grams, self._grams[entity.entity_id])
                if overlap >= 0.34:
                    # Scaled below the alias score so a real alias always
                    # outranks a fuzzy string hit, however good the overlap.
                    offer(entity, 0.5 + 0.45 * overlap, "ngram", span)

        if self._matrix is not None and self._embedder is not None:
            query_vector = self._embedder.encode([question])[0]
            similarities = self._matrix @ query_vector
            for index in np.argsort(-similarities)[: max(top_k * 3, 12)]:
                score = float(similarities[index])
                if score <= 0:
                    continue
                # Capped below the alias score for the same reason: the
                # embedding channel is the most permissive and must never
                # outrank an exact name match.
                offer(self._entities[index], min(0.94, score), "embedding", question)

        ranked = sorted(
            (link for link in best.values() if link.score >= min_score),
            key=lambda link: (
                -link.score,
                -self._store.degree(link.entity.entity_id),
                link.entity.name,
            ),
        )
        return ranked[:top_k]

    def coverage(self, question: str, links: list[LinkedEntity]) -> float:
        """Fraction of the question's capitalised spans that linked exactly.

        Used by the router. It distinguishes "the user named Calder Minerals
        and we found it" from "we found something vaguely similar to a word in
        the question" -- and those two cases should route differently, because
        only the first is reliable evidence of a local question.
        """
        spans = [s for s in self.candidate_spans(question) if s != question.strip()]
        if not spans:
            return 0.0
        strong = {link.matched for link in links if link.channel in {"exact", "alias"}}
        return len(strong & set(spans)) / len(spans)
