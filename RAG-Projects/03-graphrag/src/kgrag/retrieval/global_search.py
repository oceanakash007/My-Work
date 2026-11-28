"""GLOBAL search: map-reduce over community summaries.

The mode that justifies building a graph at all.

Consider "what risks recur across this corpus?". The answer exists in no
chunk. It exists in the *relationship between* eleven passages in seven
documents -- a single-supplier contract here, an allocation notice there, a
sole manufacturing site in a third. Chunk retrieval cannot find it: every
individual chunk is only weakly related to the query, so the top-k is
arbitrary, and stuffing all 86 chunks into the context is both expensive and,
past a point, actively worse (the middle of a long context is where
instructions go to die -- Liu et al., "Lost in the Middle", 2023).

Community summaries are the answer because the expensive synthesis was done
once, at build time, over material chosen by graph structure rather than by
query similarity. At query time the work is: pick the relevant summaries, get a
partial answer from each, and reduce.

**Why map-reduce and not one big prompt.** Concatenating eight community
summaries is back to a long context with the same middle-of-the-context
problem. Mapping gives each community the model's full attention on its own,
and -- the part that matters more -- makes each partial answer *individually
attributable*: a claim in the final answer traces to a community, which traces
to entities, which trace to documents. A single concatenated prompt loses that
chain entirely.

**Why partial answers carry a self-assessed score.** Most communities are
irrelevant to any given query. Without a relevance score from the map step,
the reduce step gets eight partial answers of which six say nothing, and it
dutifully synthesises all eight. Scoring lets the reduce step drop them --
this is the mechanism from the GraphRAG paper, and it is what stops global
answers being vague.

**Level selection.** Coarse levels give fewer, broader summaries (cheaper,
more synthetic, less specific); fine levels give more, narrower ones. The
default is one level above the finest, and ``global_level`` is clamped to what
the hierarchy actually has rather than silently returning nothing when a
configured level does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from kgrag.embeddings.base import Embedder
from kgrag.graph.base import GraphStore
from kgrag.logging_setup import get_logger
from kgrag.models import Community, ContextUnit
from kgrag.settings import RetrievalSettings

log = get_logger(__name__)

MAP_PROMPT = """You are given ONE community summary from a knowledge graph built over a
document corpus, and a question.

Answer ONLY from this summary. Then rate, 0-100, how much this community
actually contributes to answering the question. A community that is merely
topically adjacent scores low.

Reply exactly:
SCORE: <0-100>
ANSWER: <one or two sentences, or "nothing relevant">"""

REDUCE_PROMPT = """You are given several partial answers, each derived from one community of a
knowledge graph, each with a relevance score.

Synthesise ONE answer to the question. Draw on the higher-scoring partials.
Where partials agree, say so once. Where they describe different instances of
the same pattern, name the pattern and cite the instances. Do not introduce
anything not present in the partials. If the partials do not answer the
question, say so plainly."""


class ChatModel(Protocol):
    def complete(self, system: str, user: str, max_tokens: int) -> str: ...

    @property
    def name(self) -> str: ...


@dataclass
class PartialAnswer:
    community_id: str
    title: str
    score: float
    text: str
    doc_ids: list[str] = field(default_factory=list)


@dataclass
class GlobalResult:
    units: list[ContextUnit]
    community_ids: list[str]
    partials: list[PartialAnswer]
    level: int
    confidence: float
    reason: str


class GlobalSearcher:
    def __init__(
        self,
        store: GraphStore,
        settings: RetrievalSettings,
        embedder: Embedder | None = None,
        model: ChatModel | None = None,
    ) -> None:
        self._store = store
        self._s = settings
        self._embedder = embedder
        self._model = model
        self._cache: dict[int, tuple[list[Community], np.ndarray | None]] = {}

    def _level(self) -> int:
        levels = sorted({c.level for c in self._store.communities()})
        if not levels:
            return 0
        # Clamp rather than fail. A hierarchy's depth depends on the corpus --
        # a small graph converges in two levels -- so a configured level of 2
        # against a two-level hierarchy must mean "the coarsest available",
        # not "no results".
        return min(self._s.global_level, levels[-1])

    def _summarised(self, level: int) -> tuple[list[Community], np.ndarray | None]:
        if level in self._cache:
            return self._cache[level]
        communities = [c for c in self._store.communities(level) if c.summary.strip()]
        matrix: np.ndarray | None = None
        if communities and self._embedder is not None:
            matrix = self._embedder.encode([f"{c.title}. {c.summary}" for c in communities])
        self._cache[level] = (communities, matrix)
        return communities, matrix

    def select(self, question: str) -> tuple[list[Community], list[float], int]:
        level = self._level()
        communities, matrix = self._summarised(level)
        if not communities:
            return [], [], level

        if matrix is None:  # pragma: no cover - embedder is always configured
            ranked = sorted(communities, key=lambda c: -c.rank)[: self._s.global_top_communities]
            return ranked, [1.0] * len(ranked), level

        similarities = matrix @ self._embedder.encode([question])[0]  # type: ignore[union-attr]
        # Structural rank is a tie-breaker, not a term with real weight. It is
        # a query-independent prior, so giving it real weight would return the
        # same communities for every question -- which is exactly the failure
        # that makes global search feel useless.
        peak_rank = max(c.rank for c in communities) or 1.0
        combined = [
            float(similarities[i]) + 0.05 * (c.rank / peak_rank) for i, c in enumerate(communities)
        ]
        order = sorted(range(len(communities)), key=lambda i: -combined[i])
        best = max(float(s) for s in similarities)
        cutoff = max(best * self._s.global_relative_cutoff, self._s.global_absolute_floor)
        chosen = [
            i for i in order[: self._s.global_top_communities] if float(similarities[i]) >= cutoff
        ]
        return (
            [communities[i] for i in chosen],
            [round(float(similarities[i]), 4) for i in chosen],
            level,
        )

    def search(self, question: str) -> GlobalResult:
        communities, scores, level = self.select(question)
        if not communities:
            return GlobalResult(
                [], [], [], level, 0.0, "no summarised community matched the question"
            )

        partials = self._map(question, communities, scores)
        kept = [p for p in partials if p.score > 0 and p.text.strip()]
        units = [
            ContextUnit(
                kind="community",
                ref_id=p.community_id,
                text=f"[{p.title}] {p.text}",
                score=p.score,
                doc_ids=p.doc_ids,
            )
            for p in sorted(kept, key=lambda p: -p.score)
        ][: self._s.max_context_units]

        confidence = round(min(1.0, sum(p.score for p in kept) / (100.0 * 2)), 4) if kept else 0.0
        reason = (
            f"{len(kept)} of {len(communities)} communities at level {level} contributed"
            if kept
            else "no community produced a relevant partial answer"
        )
        return GlobalResult(
            units, [c.community_id for c in communities], kept, level, confidence, reason
        )

    def _map(
        self, question: str, communities: list[Community], scores: list[float]
    ) -> list[PartialAnswer]:
        out: list[PartialAnswer] = []
        for community, similarity in zip(communities, scores, strict=True):
            doc_ids = sorted(
                {
                    doc
                    for eid in community.entity_ids
                    for doc in (getattr(self._store.get_entity(eid), "doc_ids", []) or [])
                }
            )
            if self._model is None:
                # Extractive map step: the summary IS the partial answer, and
                # the retrieval similarity stands in for the model's
                # self-assessed relevance. Honest and deterministic; what it
                # cannot do is notice that a community is topically close but
                # actually answers nothing, which is precisely the judgement
                # the model contributes.
                out.append(
                    PartialAnswer(
                        community_id=community.community_id,
                        title=community.title,
                        score=round(max(similarity, 0.0) * 100, 2),
                        text=community.summary,
                        doc_ids=doc_ids,
                    )
                )
                continue

            user = f"QUESTION: {question}\n\nCOMMUNITY SUMMARY [{community.title}]:\n{community.summary}"
            try:
                raw = self._model.complete(MAP_PROMPT, user, max_tokens=280)
            except Exception as exc:
                log.warning(
                    "global_map_failed", community=community.community_id, error=str(exc)[:200]
                )
                continue
            score, text = _parse_map(raw)
            out.append(
                PartialAnswer(
                    community_id=community.community_id,
                    title=community.title,
                    score=score,
                    text=text,
                    doc_ids=doc_ids,
                )
            )
        return out


def _parse_map(raw: str) -> tuple[float, str]:
    score = 0.0
    lines = raw.strip().splitlines()
    text_parts: list[str] = []
    for line in lines:
        upper = line.upper()
        if upper.startswith("SCORE:"):
            try:
                score = max(0.0, min(100.0, float(line.split(":", 1)[1].strip().rstrip("%"))))
            except ValueError:
                score = 0.0
        elif upper.startswith("ANSWER:"):
            text_parts.append(line.split(":", 1)[1].strip())
        elif text_parts:
            text_parts.append(line.strip())
    text = " ".join(p for p in text_parts if p).strip()
    if text.lower().startswith("nothing relevant"):
        return 0.0, ""
    # A malformed response with usable prose is worth keeping at a low score:
    # dropping it loses a whole community, and the reduce step already weights
    # by score.
    return (score, text) if text else (0.0, "")
