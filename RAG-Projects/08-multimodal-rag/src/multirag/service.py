"""The service: ingest once, then question in, cited answer out.

The only place that knows the order the stages go in, which is what lets the
CLI, the HTTP API and the eval harness run *the same pipeline* rather than three
similar ones that drift.

Two decisions live here rather than in a component.

**Figures are described at ingest, not at query time.** Describing on demand
would put a vision call on the critical path of every question that retrieves a
figure, and would re-describe the same chart for every question that touched it.
Describing once at ingest makes the figure text-retrievable, makes the
description reviewable, and turns a per-query cost into a per-document one.

**Degradation is collected per request and returned with the answer.** Not only
logged. A caller that got a text-only answer because the vision model was
rate-limited needs to know that from the response, not from a dashboard they
are not looking at.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from multirag.generate import answer_question
from multirag.index import MultimodalIndex
from multirag.ingest.pipeline import load_corpus, parse_pdf
from multirag.logging_setup import configure_logging, get_logger
from multirag.models import Answer, Degradation, Document, Figure, Modality, Retrieved
from multirag.rerank import rerank
from multirag.settings import REPO_ROOT, Settings, build_settings
from multirag.telemetry import ANSWERS, CAPTIONS_MISSING, DEGRADATIONS, configure_tracing
from multirag.vision.vlm import FallbackVision, OfflineVision, VisionModel, VisionUnavailable, build_vision

log = get_logger(__name__)


@dataclass
class IngestReport:
    """What ingestion produced, in the terms an operator checks it in."""

    documents: int = 0
    pages: int = 0
    blocks: int = 0
    tables: int = 0
    figures: int = 0
    described: int = 0
    charts_read: int = 0
    captions_missing: int = 0
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    def dump(self) -> dict[str, object]:
        return {
            "documents": self.documents,
            "pages": self.pages,
            "blocks": self.blocks,
            "tables": self.tables,
            "figures": self.figures,
            "described": self.described,
            "charts_read": self.charts_read,
            "captions_missing": self.captions_missing,
            "seconds": round(self.seconds, 3),
            "notes": self.notes,
        }


class MultimodalService:
    """One pipeline, used by the CLI, the API and the eval."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._degradations: list[Degradation] = []
        primary = build_vision(settings)
        # Wrapped once, here: "what happens when the vision model is down" is
        # one decision in one place, and a new call site cannot forget it.
        self.vision: VisionModel = FallbackVision(
            primary=primary,
            fallback=OfflineVision(settings),
            record=self._record_degradation,
        )
        self.index = MultimodalIndex(settings)
        self.report = IngestReport()
        self._built = False

    @classmethod
    def build(cls, env: str | None = None, ingest: bool = True) -> MultimodalService:
        settings = build_settings(env)
        configure_logging(settings.observability.log_level, settings.observability.log_json)
        configure_tracing(
            settings.observability.service_name,
            settings.observability.trace_exporter,
            settings.observability.otlp_endpoint,
        )
        service = cls(settings)
        if ingest:
            service.ingest()
        return service

    def _record_degradation(self, stage: str, reason: str, fell_back_to: str) -> None:
        """Record a fallback once per request, not once per call.

        Reranking asks the vision model about every candidate, so one outage
        produces one record per candidate. Eight identical lines in a response
        body say nothing the first one did not, and they push the rest of the
        payload off an operator's screen at the moment they most need to read
        it.
        """
        record = Degradation(stage=stage, reason=reason[:200], fell_back_to=fell_back_to)
        if any(
            existing.stage == record.stage
            and existing.reason == record.reason
            and existing.fell_back_to == record.fell_back_to
            for existing in self._degradations
        ):
            return
        self._degradations.append(record)

    # -- ingestion ---------------------------------------------------------- #

    def ingest(self, paths: list[Path] | None = None) -> IngestReport:
        started = time.monotonic()
        try:
            documents = [parse_pdf(path, self.settings) for path in paths] if paths else load_corpus(self.settings)
        except FileNotFoundError as exc:
            # The container-built-from-a-wheel case. Without this the service
            # starts with an empty index and answers every question "no
            # evidence found", which looks like a corpus problem rather than a
            # deployment one.
            raise RuntimeError(
                f"{exc}\n\nMM_REPO_ROOT is currently {REPO_ROOT}. Set it to the repository checkout, "
                "or mount the data directory into the image."
            ) from exc

        report = IngestReport(documents=len(documents))
        for document in documents:
            described = self._describe_figures(document)
            report.pages += document.pages
            report.blocks += len(document.blocks)
            report.tables += len(document.tables)
            report.figures += len(described.figures)
            report.described += sum(1 for figure in described.figures if figure.description)
            report.charts_read += sum(
                1 for figure in described.figures if figure.series is not None and figure.series.readable
            )
            missing = sum(1 for figure in described.figures if not figure.caption)
            report.captions_missing += missing
            CAPTIONS_MISSING.inc(missing)
            report.notes.extend(described.notes)
            self.index.add(described)

        self.index.build()
        self._built = True
        report.seconds = time.monotonic() - started
        self.report = report
        log.info("ingested", **{key: value for key, value in report.dump().items() if key != "notes"})
        return report

    def _describe_figures(self, document: Document) -> Document:
        """Ask the vision model about every figure, once."""
        if not self.settings.vision.describe_on_ingest:
            return document
        described: list[Figure] = []
        for figure in document.figures:
            try:
                description, series = self.vision.describe(figure)
            except VisionUnavailable as exc:  # pragma: no cover - FallbackVision handles this
                DEGRADATIONS.labels(stage="describe", reason="unavailable").inc()
                log.warning("describe_failed", figure=figure.figure_id, error=str(exc)[:200])
                description, series = "", None
            described.append(
                figure.model_copy(
                    update={
                        "description": description,
                        "description_source": self.vision.name if description else "none",
                        "series": series,
                    }
                )
            )
        return document.model_copy(update={"figures": tuple(described)})

    # -- answering ----------------------------------------------------------- #

    def search(self, question: str, top_k: int | None = None) -> list[Retrieved]:
        self._require_index()
        results = self.index.search(question, top_k)
        if not self.settings.retrieval.rerank:
            return results
        try:
            return rerank(question, results, self.vision, self.settings, self._image_path)
        except VisionUnavailable as exc:
            self._record_degradation("rerank", str(exc)[:200], "fusion ordering")
            return results

    def answer(self, question: str) -> Answer:
        self._require_index()
        self._degradations = []
        results = self.search(question)

        # Out of scope, checked before generating rather than after. A
        # generator handed irrelevant context writes a fluent answer from it —
        # the most expensive kind of wrong, because it reads exactly like the
        # right one and carries citations to prove it.
        unknown = self.index.unknown_ratio(question)
        best = max(
            (item.rerank_score if item.rerank_score is not None else item.score for item in results), default=0.0
        )
        if results and unknown >= 0.4 and best <= self.settings.generation.abstain_below + 0.35:
            log.info("abstained", question=question[:120], unknown_ratio=round(unknown, 3), best=round(best, 3))
            ANSWERS.labels(outcome="abstained").inc()
            return Answer(
                question=question,
                text=(
                    "The indexed documents do not address this question: "
                    f"{round(unknown * 100)}% of its terms appear in no document in the corpus."
                ),
                generator=self.vision.name,
                abstained=True,
                retrieved=results,
                degradations=list(self._degradations),
            )

        answer = answer_question(
            question,
            results,
            self.vision,
            self.settings,
            self._figure_for,
            degradations=list(self._degradations),
        )
        log.info(
            "answered",
            question=question[:120],
            modalities=answer.modalities,
            visual=answer.visual,
            degradations=len(answer.degradations),
        )
        return answer

    def _figure_for(self, item: Retrieved) -> Figure | None:
        return self.index.figure_for(item.chunk)

    def _image_path(self, item: Retrieved) -> str:
        figure = self._figure_for(item)
        return figure.image_path if figure else ""

    def _require_index(self) -> None:
        if not self._built:
            raise RuntimeError("the index has not been built; call ingest() first")

    # -- operations ----------------------------------------------------------- #

    def explain(self, question: str, figure_id: str = "") -> dict[str, object]:
        """Why a figure matched — the dimensions that contributed.

        The first thing to reach for when a retrieval looks wrong: it
        distinguishes "the caption happened to share a word" from "the pixels
        matched", which are different bugs with different fixes.
        """
        from multirag.embeddings.joint import HashingJointEmbedder  # noqa: PLC0415

        results = self.search(question)
        figures = [item for item in results if item.chunk.modality is Modality.FIGURE]
        target = next((item for item in figures if item.chunk.figure_id == figure_id), figures[0] if figures else None)
        payload: dict[str, object] = {
            "question": question,
            "results": [
                {
                    "rank": item.rank,
                    "modality": item.chunk.modality.value,
                    "label": item.chunk.label or item.chunk.citation,
                    "matched_on": item.matched_on,
                    "text_score": item.text_score,
                    "image_score": item.image_score,
                    "rerank_score": item.rerank_score,
                }
                for item in results
            ],
        }
        joint = HashingJointEmbedder()
        if target is not None:
            figure = self._figure_for(target)
            if figure and figure.image_path and self.index.joint_name == joint.name:
                payload["joint_dimensions"] = joint.explain(question, figure.image_path)[:8]
        return payload

    def status(self) -> dict[str, object]:
        corpus = self.settings.resolved_path(self.settings.ingest.corpus_dir)
        return {
            "env": self.settings.env,
            "parser": self.settings.ingest.parser,
            "vision": self.vision.name,
            "joint_space": self.index.joint_name,
            "corpus": str(corpus),
            "corpus_pdfs": len(list(corpus.glob("*.pdf"))) if corpus.is_dir() else 0,
            "index": self.index.counts(),
            "ingest": self.report.dump(),
        }

    def health(self) -> list[str]:
        problems = list(self.settings.insecure_defaults())
        corpus = self.settings.resolved_path(self.settings.ingest.corpus_dir)
        if not corpus.is_dir():
            problems.append(f"corpus directory missing at {corpus}")
        golden = self.settings.resolved_path(self.settings.eval.golden_path)
        if not golden.is_file():
            problems.append(f"eval golden set missing at {golden}")
        if self._built and self.index.counts().get("figure", 0) == 0:
            problems.append("the index contains no figures; layout parsing or figure extraction is broken")
        if self._built and self.report.described == 0 and self.report.figures:
            problems.append("no figure has a description; the vision model produced nothing at ingest")
        return problems
