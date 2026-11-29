"""RAGAS cross-check.

Why both: the builtin judge is the CI gate because it is deterministic, free
and offline. RAGAS is the periodic sanity check that the builtin judge has not
drifted away from a widely-used reference implementation -- if the two rank the
same set of changes differently, one of them is wrong and it is worth knowing
which before trusting a release decision to it.

RAGAS requires an LLM and an embedding model and is therefore optional. This
module returns `None` rather than raising when it is unavailable, so a missing
optional dependency never fails a build.
"""

from __future__ import annotations

from typing import Any

from ragscratch.logging_setup import get_logger
from ragscratch.models import GoldenExample
from ragscratch.service import RagService

log = get_logger(__name__)


def ragas_available() -> bool:
    try:
        import ragas  # noqa: F401,PLC0415

        return True
    except Exception:
        return False


def run_ragas(
    service: RagService, examples: list[GoldenExample], top_k: int | None = None
) -> dict[str, float] | None:
    """Score the golden set with RAGAS. Returns None when unavailable."""
    if not ragas_available():
        log.info("ragas_unavailable", hint="pip install '.[eval]' and set an LLM API key")
        return None

    try:
        from datasets import Dataset  # noqa: PLC0415
        from ragas import evaluate as ragas_evaluate  # noqa: PLC0415
        from ragas.metrics import (  # noqa: PLC0415
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except Exception as exc:
        log.warning("ragas_import_failed", error=str(exc))
        return None

    rows: dict[str, list[Any]] = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    for example in examples:
        if example.must_abstain:
            continue  # RAGAS has no notion of a correct abstention.
        result = service.generator.answer(example.question, top_k=top_k)
        contexts = []
        for citation in result.citations:
            chunk = service.store.get(citation.chunk_id)
            contexts.append(chunk.text if chunk else citation.preview)
        rows["question"].append(example.question)
        rows["answer"].append(result.text)
        rows["contexts"].append(contexts or [""])
        rows["ground_truth"].append(example.expected_answer)

    if not rows["question"]:
        return None

    try:
        scores = ragas_evaluate(
            Dataset.from_dict(rows),
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        out = {k: float(v) for k, v in dict(scores).items() if isinstance(v, (int, float))}
        log.info("ragas_complete", **{k: round(v, 4) for k, v in out.items()})
        return out
    except Exception as exc:
        log.warning("ragas_run_failed", error=str(exc))
        return None


def compare(
    builtin: dict[str, float], ragas: dict[str, float], tolerance: float = 0.25
) -> list[str]:
    """Flag metrics where the two judges materially disagree."""
    alias = {
        "faithfulness": "faithfulness",
        "answer_relevancy": "answer_relevancy",
        "context_precision": "context_precision",
        "context_recall": "context_recall",
    }
    warnings: list[str] = []
    for our_key, their_key in alias.items():
        if our_key not in builtin or their_key not in ragas:
            continue
        delta = abs(builtin[our_key] - ragas[their_key])
        if delta > tolerance:
            warnings.append(
                f"{our_key}: builtin={builtin[our_key]:.3f} ragas={ragas[their_key]:.3f} "
                f"(delta {delta:.3f} > {tolerance})"
            )
    return warnings
