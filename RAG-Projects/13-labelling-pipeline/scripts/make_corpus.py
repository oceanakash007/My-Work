#!/usr/bin/env python3
"""Generate the committed corpus and annotation log. Deterministic, offline, no API keys.

    python scripts/make_corpus.py            # write data/
    python scripts/make_corpus.py --check    # fail if what is committed differs

`--check` runs in CI and in a pre-commit hook. The generated files are committed *and*
regenerable, which is the only arrangement that works: the golden set asserts numbers read out
of this data, so a hand-edited row would make every expected value quietly wrong, and a corpus
that is generated at test time instead cannot be asserted against at all.

## What is in here, and why each part exists

The corpus is a support-ticket triage task -- `spam`, `question`, `complaint`, `praise` -- plus
a severity task that is *ordinal*, because nominal agreement on an ordered scale is a mistake
this repository has an opinion about.

The annotators are constructed with **known** properties, which is what lets the golden set
state expectations that follow from definitions rather than from a recorded run:

| annotator | construction |
|---|---|
| `ana`, `ben`, `cara` | careful: agree with the true label ~92% of the time |
| `dev` | careful but *biased*: applies the complaint/question boundary differently |
| `eli` | a straight-liner: `question` for almost everything, two seconds per item |
| `fay`, `gus` | a colluding pair: they agree with each other and with nothing else |
| `hal` | fast and accurate -- the annotator a single-signal spam check suspends |

`hal` matters as much as `eli`. A spam check that catches the straight-liner and also suspends
the best annotator on the team is a check that gets switched off in week two, which is worse
than not having one, because then nobody is looking.
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from labelq.models import Annotation, Guideline, Item, LabelSchema
from labelq.store import AnnotationLog, Corpus

# A fixed epoch, because `Annotation.at` defaults to the wall clock and a generated fixture
# with wall-clock timestamps is different on every run -- so `--check` fails, the hook gets
# marked flaky, and the guarantee it provides is switched off. The times still advance in
# submission order, which is what any consumer of the log actually needs.
EPOCH = datetime(2026, 8, 3, 9, 0, tzinfo=UTC)

CORPUS_PATH = REPO / "data" / "corpus.jsonl"
ANNOTATIONS_PATH = REPO / "data" / "annotations.jsonl"

TRIAGE = ("spam", "question", "complaint", "praise")
SEVERITY = ("none", "mild", "severe")

# The class balance is the point of the demonstration: 78% of tickets are questions. Real
# labelling tasks are lopsided, and a lopsided task is where raw percent agreement stops
# measuring anything. See `scripts/prevalence_demo.py` for the extreme version.
TRIAGE_MIX = {"question": 0.78, "complaint": 0.12, "spam": 0.07, "praise": 0.03}

TEMPLATES = {
    "question": [
        "How do I change the billing address on invoice {n}?",
        "Where can I find the export button for report {n}?",
        "Does plan {n} include the audit log?",
        "Is there a way to rename workspace {n} without losing history?",
    ],
    "complaint": [
        "Invoice {n} charged me twice and nobody has replied in four days.",
        "The export has failed {n} times this week and support closed my ticket.",
        "Your outage on the {n}th cost us a working day and the status page said nothing.",
    ],
    "spam": [
        "CHEAP FOLLOWERS {n}% OFF visit our site now",
        "Congratulations you have won prize {n}, claim within 24 hours",
    ],
    "praise": [
        "The new dashboard is excellent, saved us hours on report {n}.",
        "Support solved ticket {n} in ten minutes. Thank you.",
    ],
}

# Items whose true label is deliberately arguable: a complaint phrased as a question. They
# exist so that a share of the corpus is *genuinely* unresolved, and a pipeline that resolves
# 100% of items is visibly doing something wrong.
AMBIGUOUS = [
    "Why is invoice {n} wrong again? This is the third time and I want it fixed.",
    "Can someone explain why the export broke on the {n}th? We lost a day.",
    "Is it normal for support to take {n} days? I am getting nowhere.",
]


def build_items() -> tuple[list[Item], list[LabelSchema], list[Guideline]]:
    generator = random.Random(13_0927)
    schemas = [
        LabelSchema(
            name="triage",
            labels=TRIAGE,
            ordinal=False,
            description="What kind of ticket this is. Unordered: spam is not 'more' than praise.",
        ),
        LabelSchema(
            name="severity",
            labels=SEVERITY,
            ordinal=True,
            description=(
                "How badly the customer is affected. Ordered, and declared as such: nominal "
                "agreement charges none-vs-severe and mild-vs-severe identically, which "
                "understates agreement on a scale and starts retraining cycles nobody needs."
            ),
        ),
    ]
    guidelines = [
        Guideline(
            version="v1",
            schema_name="triage",
            summary="First pass. A ticket asking a question about a problem counts as a question.",
        ),
        Guideline(
            version="v2",
            schema_name="triage",
            summary=(
                "A ticket that asks a question *and* reports harm counts as a complaint. This is "
                "the edit that makes agreement across versions meaningless: the same item has a "
                "different correct label under v1 and v2."
            ),
            changed="question-with-harm moves from question to complaint",
        ),
        Guideline(version="v1", schema_name="severity", summary="Severity of the customer impact."),
    ]

    items: list[Item] = []
    labels = list(TRIAGE_MIX)
    weights = [TRIAGE_MIX[label] for label in labels]
    for index in range(1, 241):
        true_label = generator.choices(labels, weights=weights, k=1)[0]
        template = generator.choice(TEMPLATES[true_label])
        items.append(
            Item(
                item_id=f"t{index:04d}",
                text=template.format(n=index),
                task="triage",
                meta={"true_label": true_label, "ambiguous": False},
            )
        )
    for offset, template in enumerate(AMBIGUOUS * 8, start=1):
        items.append(
            Item(
                item_id=f"t9{offset:03d}",
                text=template.format(n=offset + 100),
                task="triage",
                # No `true_label`: that is the point. The guideline does not determine these,
                # which is why they are the items the reviewer queue should surface.
                meta={"ambiguous": True},
            )
        )

    # Honeypots: unmistakable under any reading of the guideline. A honeypot that is arguable
    # measures the guideline rather than the annotator, and suspends people for being careful.
    honeypots = [
        ("h0001", "BUY CHEAP FOLLOWERS NOW 90% OFF LIMITED TIME", "spam"),
        ("h0002", "Congratulations! You have been selected for a $1000 gift card.", "spam"),
        ("h0003", "Thank you, the migration went perfectly and the team was superb.", "praise"),
        ("h0004", "How do I reset my password?", "question"),
        ("h0005", "You charged me three times and closed my ticket without replying.", "complaint"),
        ("h0006", "FREE CRYPTO AIRDROP CLICK HERE", "spam"),
        ("h0007", "What is the maximum file size for uploads?", "question"),
        ("h0008", "The new export format is exactly what we needed. Excellent work.", "praise"),
    ]
    for item_id, text, answer in honeypots:
        items.append(Item(item_id=item_id, text=text, task="triage", honeypot=answer, meta={"seeded": True}))

    for index in range(1, 61):
        impact = generator.choices(SEVERITY, weights=[0.55, 0.3, 0.15], k=1)[0]
        items.append(
            Item(
                item_id=f"s{index:04d}",
                text=f"Ticket {index}: customer reports impact level {impact} on their workflow.",
                task="severity",
                meta={"true_label": impact},
            )
        )
    return items, schemas, guidelines


def _true_triage(item: Item) -> str | None:
    value = item.meta.get("true_label")
    return None if value is None else str(value)


def _vote(generator: random.Random, item: Item, accuracy: float) -> str:
    """One careful annotator's label for one triage item.

    Ambiguous items get a genuinely split vote rather than a confusion around a true label,
    because they *have* no true label: the guideline does not determine them. That is what makes
    a share of this corpus honestly unresolved, and a pipeline that resolves 100% of it visibly
    wrong."""
    if item.meta.get("ambiguous"):
        # An even split, because that is what an ambiguous rule produces: two careful people
        # reading the same angry question and landing on different sides of it.
        return generator.choice(["complaint", "question"])
    truth = _true_triage(item) or item.honeypot
    return _confuse(generator, truth, accuracy, TRIAGE)


def _confuse(generator: random.Random, true_label: str, accuracy: float, labels: tuple[str, ...]) -> str:
    """A careful annotator: right with probability `accuracy`, otherwise a near-miss.

    The errors are not uniform over the label set. A careful annotator who gets a ticket wrong
    confuses `complaint` with `question`, not `praise` with `spam` -- and an agreement
    coefficient computed on uniformly random errors is measuring a task nobody has."""
    if generator.random() < accuracy:
        return true_label
    neighbours = {
        "question": ["complaint", "question"],
        "complaint": ["question", "complaint"],
        "spam": ["question", "spam"],
        "praise": ["question", "praise"],
        "none": ["mild"],
        "mild": ["none", "severe"],
        "severe": ["mild"],
    }
    options = [label for label in neighbours.get(true_label, list(labels)) if label in labels]
    return generator.choice(options or list(labels))


def build_annotations(items: list[Item]) -> list[Annotation]:
    generator = random.Random(4_0927)
    triage = [item for item in items if item.task == "triage"]
    severity = [item for item in items if item.task == "severity"]
    out: list[Annotation] = []

    def add(item: Item, annotator: str, label: str, seconds: float, guideline: str = "v1") -> None:
        out.append(
            Annotation(
                item_id=item.item_id,
                annotator=annotator,
                label=label,
                guideline=guideline,
                seconds=round(seconds, 2),
                at=EPOCH + timedelta(seconds=37 * len(out)),
            )
        )

    for item in triage:
        for annotator, accuracy in (("ana", 0.96), ("ben", 0.95), ("cara", 0.96)):
            add(item, annotator, _vote(generator, item, accuracy), generator.uniform(9.0, 26.0))

        # `hal` sees a quarter of the items: fast and accurate. The annotator a single-signal
        # speed check suspends, and the reason the gate measures false suspensions.
        if generator.random() < 0.25:
            add(item, "hal", _vote(generator, item, 0.95), generator.uniform(3.0, 6.0))

    # `dev` is careful and *biased*: reads "question about a problem" as a complaint, which is
    # exactly what guideline v2 later rules. Their disagreement is a guideline problem, and the
    # bias index is what distinguishes it from carelessness.
    # dev also sees every ambiguous item -- realistic, because the boundary cases are exactly
    # what gets routed to a second pass, and it is what makes those items resolve to a *tie*
    # rather than to a bare majority. A four-way 2-2 split is the case a pipeline has to be able
    # to call unresolved.
    for item in triage[:120] + [item for item in triage if item.meta.get("ambiguous")]:
        if item.meta.get("ambiguous"):
            # Deterministic here: dev's reading of an angry question is "complaint", every time.
            # That is what makes these items resolve to a 2-2 tie rather than to a bare
            # majority, and a 2-2 tie is the case a pipeline has to be able to call unresolved.
            add(item, "dev", "complaint", generator.uniform(11.0, 24.0))
            continue
        base = _vote(generator, item, 0.95)
        label = "complaint" if base == "question" and generator.random() < 0.35 else base
        add(item, "dev", label, generator.uniform(11.0, 24.0))

    # `eli` straight-lines: `question` for 96% of items, two seconds each.
    for item in triage[:150]:
        label = "question" if generator.random() < 0.96 else generator.choice(TRIAGE)
        add(item, "eli", label, generator.uniform(1.2, 2.4))

    # `fay` and `gus` collude: the same wrong answer as each other, independent of the item.
    # They agree with each other 97% of the time, which is what makes them look like ground
    # truth to any scoring rule that is not leave-one-out.
    for item in triage[:90]:
        shared = generator.choice(["complaint", "spam"])
        for annotator in ("fay", "gus"):
            label = shared if generator.random() < 0.97 else generator.choice(TRIAGE)
            add(item, annotator, label, generator.uniform(6.0, 12.0))

    for item in severity:
        truth = _true_triage(item) or "none"
        for annotator, accuracy in (("ana", 0.9), ("ben", 0.86), ("cara", 0.88)):
            add(item, annotator, _confuse(generator, truth, accuracy, SEVERITY), generator.uniform(8.0, 20.0))

    # A handful of v2 annotations, so the mixed-guideline refusal has something real to refuse.
    for item in triage[:12]:
        base = _vote(generator, item, 1.0)
        label = "complaint" if base == "question" else base
        add(item, "ana", label, generator.uniform(10.0, 22.0), guideline="v2")

    return out


def write() -> tuple[Path, Path]:
    items, schemas, guidelines = build_items()
    corpus = Corpus(items, schemas, guidelines)
    corpus.write(CORPUS_PATH)
    annotations = build_annotations(items)
    ANNOTATIONS_PATH.unlink(missing_ok=True)
    log = AnnotationLog(ANNOTATIONS_PATH, corpus)
    log.extend(annotations)
    return CORPUS_PATH, ANNOTATIONS_PATH


def check() -> int:
    """Regenerate into memory and compare, byte for byte, with what is committed."""
    from tempfile import TemporaryDirectory

    items, schemas, guidelines = build_items()
    with TemporaryDirectory() as directory:
        corpus_path = Path(directory) / "corpus.jsonl"
        annotations_path = Path(directory) / "annotations.jsonl"
        corpus = Corpus(items, schemas, guidelines)
        corpus.write(corpus_path)
        AnnotationLog(annotations_path, corpus).extend(build_annotations(items))
        problems = []
        for generated, committed in ((corpus_path, CORPUS_PATH), (annotations_path, ANNOTATIONS_PATH)):
            if not committed.exists():
                problems.append(f"{committed.name} is missing")
            elif generated.read_text() != committed.read_text():
                problems.append(f"{committed.name} differs from what the generator produces")
    if problems:
        print(
            "the committed data is not what this script produces: "
            + "; ".join(problems)
            + "\nRun `python scripts/make_corpus.py` and commit the result. Every expected value "
            "in the golden set is a number read out of these files, so a hand-edited row makes "
            "the whole gate quietly wrong.",
            file=sys.stderr,
        )
        return 1
    print(f"data/ matches its generator: {len(items)} items, {len(build_annotations(items))} annotations")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify rather than write")
    args = parser.parse_args()
    if args.check:
        return check()
    corpus_path, annotations_path = write()
    items, _, _ = build_items()
    print(f"wrote {corpus_path.relative_to(REPO)} ({len(items)} items)")
    print(f"wrote {annotations_path.relative_to(REPO)} ({len(build_annotations(items))} annotations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
