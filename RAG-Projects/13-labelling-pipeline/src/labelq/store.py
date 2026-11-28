"""Reading and writing the corpus, the annotations and the gold labels.

JSONL, deliberately. An annotation store has one hot path — append one row — and one cold
path — read everything for a batch. A database would be the right answer at a scale this
repository is not about, and choosing one here would put a schema migration between the reader
and the argument the repository is making.

Two properties are enforced at the boundary rather than trusted:

* **Labels are validated against the schema.** An out-of-schema label is a bug in the
  annotation tool or a stale guideline, and accepted silently it puts a class in the dataset
  that no model consumer knows about.
* **Duplicate items are detected by content, not by id.** The same text arriving twice under
  two ids means one annotator labels it twice, the pair reads as independent agreement, and
  every coefficient over the corpus is inflated by an unmeasured amount.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from labelq.logging_setup import get_logger
from labelq.models import Annotation, GoldLabel, Guideline, Item, LabelSchema

log = get_logger(__name__)


class StoreError(RuntimeError):
    """The corpus or the annotation log is not usable as it stands."""


class Corpus:
    """Items, the label schema and the guideline history, loaded together.

    Together because they are only meaningful together: an item without its schema cannot be
    validated, and an annotation without its guideline version cannot be pooled.
    """

    def __init__(
        self,
        items: Sequence[Item],
        schemas: Sequence[LabelSchema],
        guidelines: Sequence[Guideline],
    ) -> None:
        self.items: dict[str, Item] = {}
        digests: dict[str, str] = {}
        for item in items:
            if item.item_id in self.items:
                raise StoreError(f"item id {item.item_id!r} appears twice in the corpus")
            digest = item.digest()
            if digest in digests:
                raise StoreError(
                    f"{item.item_id!r} and {digests[digest]!r} have identical text. The same item "
                    "under two ids gets labelled twice by the same person, and that pair reads as "
                    "independent agreement -- inflating every coefficient over this corpus."
                )
            digests[digest] = item.item_id
            self.items[item.item_id] = item
        self.schemas = {schema.name: schema for schema in schemas}
        # Keyed by (task, version), not by version alone. Two tasks both calling their first
        # guideline "v1" is normal, and a single-key dict silently kept whichever loaded last -- so
        # `lq guidelines` showed the severity guideline's summary against the triage annotations,
        # which is the kind of wrong that gets read and believed.
        self.guidelines: dict[tuple[str, str], Guideline] = {
            (guideline.schema_name, guideline.version): guideline for guideline in guidelines
        }
        if not self.schemas:
            raise StoreError("a corpus needs at least one label schema")
        for item in self.items.values():
            schema = self.schemas.get(item.task)
            if schema is None:
                raise StoreError(f"item {item.item_id!r} has task {item.task!r} with no schema")
            if item.is_honeypot:
                schema.validate_label(item.honeypot)

    @property
    def tasks(self) -> tuple[str, ...]:
        return tuple(sorted(self.schemas))

    def guideline_versions(self, task: str) -> list[str]:
        """The guideline versions declared for one task, in order."""
        return sorted(version for (schema, version) in self.guidelines if schema == task)

    def guideline(self, task: str, version: str) -> Guideline | None:
        return self.guidelines.get((task, version))

    def schema_for(self, task: str) -> LabelSchema:
        schema = self.schemas.get(task)
        if schema is None:
            raise StoreError(f"no schema for task {task!r}; known tasks: {self.tasks}")
        return schema

    def items_for(self, task: str) -> list[Item]:
        return [item for item in self.items.values() if item.task == task]

    def honeypots(self, task: str | None = None) -> list[Item]:
        return [
            item for item in self.items.values() if item.is_honeypot and (task is None or item.task == task)
        ]

    def validate(self, annotation: Annotation) -> Annotation:
        """Check an annotation against the corpus before it is stored."""
        item = self.items.get(annotation.item_id)
        if item is None:
            raise StoreError(f"annotation references unknown item {annotation.item_id!r}")
        if (item.task, annotation.guideline) not in self.guidelines:
            raise StoreError(
                f"annotation cites guideline {annotation.guideline!r} for task {item.task!r}, which "
                f"the corpus does not know about. Known: {self.guideline_versions(item.task)}. An "
                "annotation whose guideline cannot be identified cannot be pooled with anything."
            )
        try:
            self.schema_for(item.task).validate_label(annotation.label)
        except ValueError as exc:
            # Re-raised as a `StoreError` rather than passed through. Everything that rejects an
            # incoming annotation has to surface as one type, or the HTTP layer answers 500 for a
            # caller's out-of-schema label and sends the wrong team to investigate.
            raise StoreError(str(exc)) from None
        return annotation

    @classmethod
    def load(cls, path: Path) -> Corpus:
        """Load a corpus file: one JSON object per line, tagged by `kind`.

        A single file rather than three, because the three parts have to agree with each other
        and a corpus split across files gets half-updated.
        """
        if not path.exists():
            raise StoreError(
                f"no corpus at {path}. Generate one with `python scripts/make_corpus.py`, which "
                "is committed so the golden set has something fixed to be right about."
            )
        items: list[Item] = []
        schemas: list[LabelSchema] = []
        guidelines: list[Guideline] = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise StoreError(f"{path}:{number} is not JSON: {exc}") from None
            kind = row.pop("kind", None)
            if kind == "schema":
                schemas.append(LabelSchema(**row))
            elif kind == "guideline":
                guidelines.append(Guideline(**row))
            elif kind == "item":
                items.append(Item(**row))
            else:
                raise StoreError(f"{path}:{number} has unknown kind {kind!r}")
        log.info("corpus_loaded", items=len(items), schemas=len(schemas), guidelines=len(guidelines))
        return cls(items, schemas, guidelines)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps({"kind": "schema", **schema.model_dump()}, sort_keys=True)
            for schema in self.schemas.values()
        ]
        lines += [
            json.dumps({"kind": "guideline", **guideline.model_dump()}, sort_keys=True)
            for guideline in self.guidelines.values()
        ]
        lines += [
            json.dumps({"kind": "item", **item.model_dump()}, sort_keys=True) for item in self.items.values()
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class AnnotationLog:
    """An append-only log of annotations.

    Append-only because an annotation is a record of what somebody said at a time, and editing
    one destroys the only evidence about how a gold label came to be. A corrected annotation is
    a *new* annotation; the aggregation refuses a duplicate annotator on an item, which forces
    the correction to be explicit rather than silent.
    """

    def __init__(self, path: Path, corpus: Corpus | None = None) -> None:
        self.path = path
        self.corpus = corpus
        self._rows: list[Annotation] = []
        if path.exists():
            self._rows = list(self._read(path))
            log.info("annotations_loaded", count=len(self._rows), path=str(path))

    def _read(self, path: Path) -> Iterator[Annotation]:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                annotation = Annotation(**json.loads(line))
            except ValueError as exc:
                raise StoreError(f"{path}:{number} is not a valid annotation: {exc}") from None
            yield annotation if self.corpus is None else self.corpus.validate(annotation)

    def __len__(self) -> int:
        return len(self._rows)

    def all(self) -> list[Annotation]:
        return list(self._rows)

    def for_task(self, task: str, corpus: Corpus) -> list[Annotation]:
        wanted = {item.item_id for item in corpus.items_for(task)}
        return [row for row in self._rows if row.item_id in wanted]

    def for_guideline(self, guideline: str) -> list[Annotation]:
        return [row for row in self._rows if row.guideline == guideline]

    def guidelines(self) -> list[str]:
        return sorted({row.guideline for row in self._rows})

    def append(self, annotation: Annotation, flush: bool = True) -> Annotation:
        if self.corpus is not None:
            self.corpus.validate(annotation)
        self._rows.append(annotation)
        if flush:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(annotation.model_dump_json() + "\n")
        return annotation

    def extend(self, annotations: Iterable[Annotation]) -> int:
        count = 0
        for annotation in annotations:
            self.append(annotation, flush=False)
            count += 1
        self.flush()
        return count

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(row.model_dump_json() + "\n" for row in self._rows), encoding="utf-8")


def write_gold(path: Path, gold: Iterable[GoldLabel]) -> int:
    """Write the gold labels, **including** the unresolved ones.

    Including, because a consumer needs to know that an item was seen and could not be decided.
    Dropping the unresolved rows produces a dataset that looks complete and is quietly missing
    exactly its hardest examples — which is how a model ships with a blind spot shaped like the
    guideline's ambiguity.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(gold)
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
    return len(rows)
