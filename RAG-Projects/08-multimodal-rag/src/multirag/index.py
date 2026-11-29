"""The unified multimodal index.

A text query goes in; a ranked mix of text chunks, tables and figures comes out.

**Two embedding spaces, fused by rank.** Text and tables are matched with a
dedicated text embedder. Figures are matched two ways: by their words (caption
and description) through that same text embedder, and by their *pixels* through
the joint space. Those scores are not comparable — a text-text cosine and an
image-text cosine have different distributions, different ceilings and different
meanings — so they are never added. They are fused with reciprocal rank fusion,
which uses only each list's ordering, and weighted per modality.

That choice is the one most worth arguing about, and `docs/ARCHITECTURE.md`
section 3 does: the naive alternative, normalising both to 0–1 and taking a
weighted sum, silently makes the weights depend on the score distributions,
which drift with the corpus. Two years later someone tunes a weight to fix one
query and breaks fifty.

**`matched_on` is recorded for every hit.** "This figure came back because its
caption mentions storage" and "this figure came back because its pixels are a
bar chart with a short fourth bar" are different events, and a system that
cannot distinguish them cannot tell whether its multimodal path works at all.
The evaluation's visual-grounding metric is built on it and
`multirag_matched_on` exports it.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from multirag.embeddings.base import cosine
from multirag.embeddings.hashing import HashingEmbedder
from multirag.embeddings.joint import JointEmbedder, build_joint_embedder
from multirag.logging_setup import get_logger
from multirag.models import BlockKind, Chunk, Document, Figure, Modality, Retrieved, Table, stable_id
from multirag.settings import Settings
from multirag.telemetry import MATCHED_ON, RETRIEVAL_SECONDS, RETRIEVED
from multirag.textutils import stems

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #


def chunk_blocks(document: Document, settings: Settings) -> list[Chunk]:
    """Prose into chunks that never cross a block — or a column.

    The whole point of layout-aware parsing is lost if the chunker glues the
    columns back together. A chunk that spans two blocks spans two paragraphs
    the author never put next to each other, and on a two-column page it spans
    two different subjects.
    """
    chunks: list[Chunk] = []
    target, overlap = settings.chunk.target_words, settings.chunk.overlap_words
    for block in sorted(document.blocks, key=lambda b: (b.page, b.order)):
        if block.kind in {BlockKind.FIGURE, BlockKind.TABLE, BlockKind.FOOTER} or not block.text.strip():
            continue
        words = block.text.split()
        if not words:
            continue
        step = max(1, target - overlap)
        for start in range(0, len(words), step):
            window = words[start : start + target]
            if len(window) < 12 and chunks and start:
                break
            text = " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=stable_id("c", document.doc_id, str(block.page), str(block.order), str(start)),
                    doc_id=document.doc_id,
                    modality=Modality.TEXT,
                    page=block.page,
                    text=text,
                    section=block.section or (block.text[:60] if block.kind is BlockKind.HEADING else ""),
                    source_ref=block.block_id,
                )
            )
            if start + target >= len(words):
                break
    return chunks


def _with_context(text: str, document: Document, section: str) -> str:
    """Prefix a chunk with the document and section it came from.

    A table's linearisation names its own columns and nothing else, so a
    question about "outages in 2024" misses the outage table entirely — the
    word "outage" is in the document's title and its section heading, not in
    any cell. Carrying that context into the indexed text is the cheapest fix
    for the commonest retrieval miss in document RAG, and it is indexed-only:
    the displayed text is unchanged.
    """
    prefix = " — ".join(part for part in (document.title, section) if part)
    return f"{prefix}. {text}" if prefix else text


def chunk_table(table: Table, document: Document, number: int) -> Chunk:
    return Chunk(
        chunk_id=stable_id("c", table.table_id),
        doc_id=document.doc_id,
        modality=Modality.TABLE,
        page=table.page,
        text=_with_context(table.linearise(), document, table.section),
        section=table.section,
        # "Table 2" reads as a citation; "Table 2.ef1d" reads as a bug. The
        # caption's own label wins when the document provides one.
        label=_label_of(table.caption, "") or f"Table {number}",
        source_ref=table.table_id,
        table_id=table.table_id,
    )


def chunk_figure(figure: Figure, document: Document) -> Chunk:
    return Chunk(
        chunk_id=stable_id("c", figure.figure_id),
        doc_id=document.doc_id,
        modality=Modality.FIGURE,
        page=figure.page,
        text=_with_context(figure.searchable_text(), document, figure.section),
        section=figure.section,
        label=figure.label,
        source_ref=figure.figure_id,
        figure_id=figure.figure_id,
    )


def _label_of(caption: str, fallback: str) -> str:
    from multirag.ingest.layout import caption_label  # noqa: PLC0415

    return caption_label(caption) or fallback


# --------------------------------------------------------------------------- #
# the index
# --------------------------------------------------------------------------- #


@dataclass
class MultimodalIndex:
    """Chunks, their embeddings, and the retrieval that combines them."""

    settings: Settings
    chunks: list[Chunk] = field(default_factory=list)
    figures: dict[str, Figure] = field(default_factory=dict)
    tables: dict[str, Table] = field(default_factory=dict)
    documents: dict[str, Document] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._text_embedder = HashingEmbedder(dim=self.settings.embeddings.dim)
        self._joint: JointEmbedder = build_joint_embedder(self.settings)
        self._text_matrix = np.zeros((0, self._text_embedder.dim), dtype=np.float32)
        self._image_matrix = np.zeros((0, self._joint.dim), dtype=np.float32)
        self._image_rows: list[int] = []
        self._df: dict[str, int] = {}

    # -- building ---------------------------------------------------------- #

    def add(self, document: Document) -> None:
        self.documents[document.doc_id] = document
        self.chunks.extend(chunk_blocks(document, self.settings))
        for number, table in enumerate(document.tables, start=1):
            self.tables[table.table_id] = table
            self.chunks.append(chunk_table(table, document, number))
        for figure in document.figures:
            self.figures[figure.figure_id] = figure
            self.chunks.append(chunk_figure(figure, document))

    def build(self) -> None:
        """Embed everything. Called once, after every document is added."""
        texts = [chunk.text or chunk.label for chunk in self.chunks]
        self._text_matrix = self._text_embedder.encode(texts)

        self._image_rows = [
            position
            for position, chunk in enumerate(self.chunks)
            if chunk.modality is Modality.FIGURE and self.figures.get(chunk.figure_id, None) is not None
        ]
        paths = [self.figures[self.chunks[position].figure_id].image_path for position in self._image_rows]
        keep = [index for index, path in enumerate(paths) if path]
        self._image_rows = [self._image_rows[index] for index in keep]
        self._image_matrix = self._joint.embed_image([paths[index] for index in keep])

        # Document frequencies for the lexical half of the text score. A
        # figure whose caption is "Figure 3" shares "figure" with every other
        # caption in the corpus, and without IDF that word decides rankings.
        self._df = defaultdict(int)
        for chunk in self.chunks:
            for term in set(stems(chunk.text)):
                self._df[term] += 1

    @property
    def joint_name(self) -> str:
        return self._joint.name

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for chunk in self.chunks:
            out[chunk.modality.value] += 1
        out["documents"] = len(self.documents)
        out["embedded_images"] = len(self._image_rows)
        return dict(out)

    # -- scoring ------------------------------------------------------------ #

    def _lexical(self, query: str, position: int) -> float:
        """IDF-weighted term overlap — the half of text matching that a hashing
        embedder is worst at, which is exact rare terms like "Grangemoor"."""
        query_terms = set(stems(query))
        if not query_terms:
            return 0.0
        chunk_terms = set(stems(self.chunks[position].text))
        total = len(self.chunks) or 1
        score = sum(math.log(1.0 + total / max(1, self._df.get(term, 0))) for term in query_terms & chunk_terms)
        ceiling = sum(math.log(1.0 + total / max(1, self._df.get(term, 0))) for term in query_terms) or 1.0
        return score / ceiling

    def _text_candidates(self, query: str, limit: int) -> dict[Modality, list[tuple[int, float]]]:
        if not self.chunks:
            return {}
        query_vector = self._text_embedder.encode([query])
        dense = cosine(query_vector, self._text_matrix)[0]
        by_modality: dict[Modality, list[tuple[int, float]]] = defaultdict(list)
        for position, chunk in enumerate(self.chunks):
            # Dense and lexical, averaged. Dense alone misses exact rare terms;
            # lexical alone misses paraphrase. This is the cheapest hybrid that
            # fixes both, and it operates *within* a modality, where the two
            # scores really are comparable.
            score = 0.6 * float(dense[position]) + 0.4 * self._lexical(query, position)
            by_modality[chunk.modality].append((position, score))
        for modality, scored in by_modality.items():
            # Ties broken by chunk id, not by insertion order. Two chunks with
            # the same score must come back in the same order on every run, or
            # the eval's numbers move when nothing about the system has.
            scored.sort(key=lambda item: (-item[1], self.chunks[item[0]].chunk_id))
            by_modality[modality] = scored[:limit]
        return by_modality

    def _image_candidates(self, query: str, limit: int) -> list[tuple[int, float]]:
        """Figures retrieved by their pixels. No caption is consulted."""
        if not self._image_rows:
            return []
        query_vector = self._joint.embed_text([query])
        if not query_vector.any():
            # The query names no visual concept this space knows. Returning
            # nothing is correct: a zero vector scores zero against everything,
            # and pretending otherwise would put an arbitrary figure in the
            # context of every question.
            return []
        scores = cosine(query_vector, self._image_matrix)[0]
        ranked = sorted(
            ((self._image_rows[index], float(score)) for index, score in enumerate(scores) if score > 0.0),
            key=lambda item: (-item[1], self.chunks[item[0]].chunk_id),
        )
        return ranked[:limit]

    # -- retrieval ----------------------------------------------------------- #

    def search(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        """Retrieve across modalities and fuse by rank."""
        started = time.monotonic()
        limits = self.settings.retrieval
        top_k = top_k or limits.top_k

        text_lists = self._text_candidates(query, limits.candidates_per_modality)
        image_list = self._image_candidates(query, limits.candidates_per_modality)

        weights = {
            Modality.TEXT: limits.weight_text,
            Modality.TABLE: limits.weight_table,
            Modality.FIGURE: limits.weight_figure,
        }
        fused: dict[int, float] = defaultdict(float)
        text_scores: dict[int, float] = {}
        image_scores: dict[int, float] = {}
        matched: dict[int, str] = {}

        for modality, candidates in text_lists.items():
            weight = weights.get(modality, 1.0)
            for rank, (position, score) in enumerate(candidates):
                if score <= 0.0:
                    continue
                fused[position] += weight / (limits.rrf_k + rank + 1)
                text_scores[position] = score
                matched.setdefault(position, "caption" if modality is Modality.FIGURE else "text")

        for rank, (position, score) in enumerate(image_list):
            fused[position] += weights[Modality.FIGURE] / (limits.rrf_k + rank + 1)
            image_scores[position] = score
            # An image hit overrides a caption hit in the label: the pixels are
            # the stronger claim, and this is the field the eval reads.
            matched[position] = "image"

        ordered = sorted(fused.items(), key=lambda item: (-item[1], self.chunks[item[0]].chunk_id))
        results = [
            Retrieved(
                chunk=self.chunks[position],
                score=round(score, 6),
                text_score=round(text_scores.get(position, 0.0), 4),
                image_score=round(image_scores.get(position, 0.0), 4),
                matched_on=matched.get(position, "text"),
                rank=rank,
            )
            for rank, (position, score) in enumerate(ordered[:top_k])
        ]
        results = self._ensure_figure(query, results, ordered, text_scores, image_scores, matched, top_k)

        for item in results:
            RETRIEVED.labels(modality=item.chunk.modality.value).inc()
            MATCHED_ON.labels(modality=item.chunk.modality.value, signal=item.matched_on).inc()
        RETRIEVAL_SECONDS.observe(time.monotonic() - started)
        return results

    def _ensure_figure(
        self,
        query: str,
        results: list[Retrieved],
        ordered: list[tuple[int, float]],
        text_scores: dict[int, float],
        image_scores: dict[int, float],
        matched: dict[int, str],
        top_k: int,
    ) -> list[Retrieved]:
        """Guarantee a figure in the context when the question is a visual one.

        Not a thumb on the scale for its own sake. A corpus is mostly prose, so
        prose wins the fusion on volume, and a question that can only be
        answered from a chart arrives with no chart in its context — the exact
        silent text-only fallback this system exists to prevent. The floor
        applies only when the query names something visual, and the promoted
        figure must have been retrieved *by its pixels*.
        """
        floor = self.settings.retrieval.min_figures_when_visual
        if floor <= 0 or not image_scores:
            return results
        from multirag.vision.vlm import TREND_WORDS, VISUAL_WORDS  # noqa: PLC0415

        if not (VISUAL_WORDS.search(query) or TREND_WORDS.search(query)):
            return results
        present = sum(1 for item in results if item.chunk.modality is Modality.FIGURE)
        if present >= floor:
            return results

        promoted = list(results)
        for position, score in ordered:
            if present >= floor:
                break
            chunk = self.chunks[position]
            if chunk.modality is not Modality.FIGURE or matched.get(position) != "image":
                continue
            if any(item.chunk.chunk_id == chunk.chunk_id for item in promoted):
                continue
            promoted.append(
                Retrieved(
                    chunk=chunk,
                    score=round(score, 6),
                    text_score=round(text_scores.get(position, 0.0), 4),
                    image_score=round(image_scores.get(position, 0.0), 4),
                    matched_on="image",
                    rank=len(promoted),
                )
            )
            present += 1
        if len(promoted) > top_k:
            promoted = promoted[: top_k - 1] + promoted[-1:]
        return promoted

    def unknown_ratio(self, query: str) -> float:
        """What fraction of the question's content words the corpus has never seen.

        The cheapest honest signal that a question is out of scope. A question
        about household tariffs, asked of a corpus about network planning,
        contains words that appear in no document at all — and a retriever will
        still return its top eight chunks, because a ranking always has a top.
        Scores cannot distinguish that case: the best of several irrelevant
        chunks scores exactly like the best of several relevant ones.
        """
        terms = set(stems(query))
        if not terms:
            return 0.0
        unknown = sum(1 for term in terms if self._df.get(term, 0) == 0)
        return unknown / len(terms)

    def figure_for(self, chunk: Chunk) -> Figure | None:
        return self.figures.get(chunk.figure_id) if chunk.figure_id else None

    def table_for(self, chunk: Chunk) -> Table | None:
        return self.tables.get(chunk.table_id) if chunk.table_id else None
