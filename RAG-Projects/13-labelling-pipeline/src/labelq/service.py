"""One object that wires the parts together, so nothing else has to.

Every entry point — the CLI, the HTTP API, the eval harness, the tests — builds this and
nothing else. That is not tidiness: it is what makes the eval harness measure the pipeline
rather than a reassembled approximation of it. A harness that constructs its own aggregation
and its own scoring is a harness that can pass while the served path is broken, and the failure
is invisible because both halves were written by the same person on the same afternoon.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from labelq.adjudicate import disagreement_queue
from labelq.logging_setup import configure_logging, get_logger
from labelq.models import Annotation, BatchReport, GoldLabel, Item
from labelq.pipeline import Pipeline
from labelq.quality import honeypot_report, score_annotators
from labelq.settings import Settings, build_settings
from labelq.store import AnnotationLog, Corpus, StoreError, write_gold
from labelq.telemetry import ANNOTATIONS, ANNOTATIONS_REJECTED, ITEMS_SERVED, configure_tracing

log = get_logger(__name__)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?<!\d)(?:\+\d{1,3}[ -]?)?(?:\(?\d{3}\)?[ -]?)\d{3}[ -]?\d{4}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)")


def redact(text: str) -> str:
    """Remove the obvious identifiers from text before an annotator sees it.

    Not a claim to catch everything — a regex never will, and a repository that claimed
    otherwise would be selling a false assurance. It catches the three that appear in
    support-ticket text constantly, and the point is the *ordering*: redaction happens on the
    way out of the store, so a new consumer of the API cannot forget to call it.

    Card numbers are matched before phone numbers, because a sixteen-digit string contains
    substrings that look like a phone number and the wrong order leaves half a card in the text.
    """
    text = _CARD.sub("[card]", text)
    text = _EMAIL.sub("[email]", text)
    return _PHONE.sub("[phone]", text)


class LabelService:
    """The whole system, assembled."""

    def __init__(self, settings: Settings | None = None, corpus: Corpus | None = None) -> None:
        self.settings = settings or build_settings()
        configure_logging(self.settings.observability.log_level, self.settings.observability.log_json)
        configure_tracing(self.settings)
        self.corpus = corpus or Corpus.load(self.settings.resolved_path(self.settings.store.corpus_path))
        self.log = AnnotationLog(
            self.settings.resolved_path(self.settings.store.annotations_path), self.corpus
        )
        self.pipeline = Pipeline(self.settings)

    # -- serving items ------------------------------------------------------------------ #

    def next_items(self, task: str, annotator: str, count: int = 10) -> list[dict[str, Any]]:
        """Items for an annotator to label, honeypots mixed in and indistinguishable.

        Two properties, both easy to lose:

        * the honeypot's answer is never in the payload, and neither is the fact that it *is* a
          honeypot. A honeypot an annotator can recognise measures how carefully they check for
          honeypots;
        * an annotator is never handed an item they have already labelled, because two labels
          from one person are not two observations and the aggregation refuses them anyway —
          better to not create the situation than to reject it later.
        """
        schema = self.corpus.schema_for(task)
        already = {annotation.item_id for annotation in self.log.all() if annotation.annotator == annotator}
        pool = [item for item in self.corpus.items_for(task) if item.item_id not in already]
        out: list[dict[str, Any]] = []
        for item in pool[:count]:
            text = redact(item.text) if self.settings.redaction.redact_pii else item.text
            payload: dict[str, Any] = {"item_id": item.item_id, "text": text, "labels": list(schema.labels)}
            if not self.settings.redaction.hide_honeypot_answers:
                # Only reachable when the setting is off, which `prod` refuses and the ablation
                # suite switches on to prove the gate notices.
                payload["honeypot"] = item.honeypot
            out.append(payload)
            ITEMS_SERVED.labels(task=task, honeypot=str(item.is_honeypot).lower()).inc()
        return out

    # -- accepting annotations ---------------------------------------------------------- #

    def submit(self, annotation: Annotation) -> Annotation:
        try:
            stored = self.log.append(annotation)
        except (StoreError, ValueError) as exc:
            ANNOTATIONS_REJECTED.labels(reason=type(exc).__name__).inc()
            raise
        item = self.corpus.items[stored.item_id]
        ANNOTATIONS.labels(task=item.task, guideline=stored.guideline).inc()
        return stored

    # -- batches ------------------------------------------------------------------------ #

    def batch(
        self, task: str, guideline: str | None = None, exclude: Sequence[str] = ()
    ) -> tuple[BatchReport, dict[str, GoldLabel]]:
        annotations = self.log.for_task(task, self.corpus)
        if guideline is not None:
            annotations = [a for a in annotations if a.guideline == guideline]
        return self.pipeline.run(
            annotations, self.corpus.items, self.corpus.schema_for(task), guideline, exclude
        )

    def write_gold(self, gold: dict[str, GoldLabel], path: Path | None = None) -> tuple[Path, int]:
        target = path or self.settings.resolved_path(self.settings.store.gold_path)
        written = write_gold(target, gold.values())
        return target, written

    def queue(self, task: str, guideline: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        _, gold = self.batch(task, guideline)
        # The review queue shows item text, so it goes through the same redaction as the
        # annotation queue. A reviewer is a smaller audience than an annotator pool and still
        # not a reason to hand out card numbers.
        items: dict[str, Item] = {
            item_id: (
                item.model_copy(update={"text": redact(item.text)})
                if self.settings.redaction.redact_pii
                else item
            )
            for item_id, item in self.corpus.items.items()
        }
        return [dict(row) for row in disagreement_queue(gold, items, limit)]

    def annotators(self, task: str, guideline: str | None = None) -> list[dict[str, Any]]:
        annotations = self.log.for_task(task, self.corpus)
        if guideline is not None:
            annotations = [a for a in annotations if a.guideline == guideline]
        scores = score_annotators(annotations, self.corpus.items, self.settings.quality, self.settings.spam)
        return [score.model_dump() for score in scores]

    def honeypots(self, task: str) -> dict[str, Any]:
        return honeypot_report(self.log.for_task(task, self.corpus), self.corpus.items)

    # -- operations --------------------------------------------------------------------- #

    def status(self) -> dict[str, Any]:
        quality = self.settings.quality
        return {
            "env": self.settings.env,
            "tasks": list(self.corpus.tasks),
            "items": len(self.corpus.items),
            "honeypot_items": len(self.corpus.honeypots()),
            "annotations": len(self.log),
            "guidelines_in_use": self.log.guidelines(),
            "guidelines_known": {task: self.corpus.guideline_versions(task) for task in self.corpus.tasks},
            "quality": {
                "min_alpha": quality.min_alpha,
                "require_interval": quality.require_interval,
                "interval_confidence": quality.interval_confidence,
                "bootstrap_resamples": quality.bootstrap_resamples,
                "min_annotations_per_item": quality.min_annotations_per_item,
                "min_coverage": quality.min_coverage,
                "min_majority_support": quality.min_majority_support,
                "max_unresolved_share": quality.max_unresolved_share,
                "weighted_vote": quality.weighted_vote,
                "allow_single_annotation_gold": quality.allow_single_annotation_gold,
            },
            "spam": self.settings.spam.model_dump(),
            "redaction": self.settings.redaction.model_dump(),
            "schemas": {
                name: {"labels": list(schema.labels), "ordinal": schema.ordinal}
                for name, schema in self.corpus.schemas.items()
            },
        }

    def health(self) -> dict[str, Any]:
        return {
            "env": self.settings.env,
            "tasks": list(self.corpus.tasks),
            "items": len(self.corpus.items),
            "annotations": len(self.log),
            "guidelines_in_use": self.log.guidelines(),
        }
