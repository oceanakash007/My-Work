"""Entity resolution."""

from kgrag.resolve.evaluate import (
    LabelledPair,
    ResolutionEvaluation,
    evaluate_resolver,
    load_labels,
)
from kgrag.resolve.resolver import EntityResolver, MergeRecord, ResolutionReport

__all__ = [
    "EntityResolver",
    "LabelledPair",
    "MergeRecord",
    "ResolutionEvaluation",
    "ResolutionReport",
    "evaluate_resolver",
    "load_labels",
]
