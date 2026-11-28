"""LLM provider interface.

Providers stream. The non-streaming `complete()` is derived from the stream, not
the other way round, because a RAG service that cannot stream has a terrible
perceived latency: retrieval + a 900-token answer is 6-10 seconds of blank
screen, and the same request feels instant when the first token lands in 400 ms.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator
from dataclasses import dataclass, field


@dataclass
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMStream:
    """A stream of text deltas plus usage, populated as the stream is consumed."""

    chunks: Iterator[str]
    usage: LLMUsage = field(default_factory=LLMUsage)


class LLMProvider(abc.ABC):
    name: str = "abstract"

    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 800) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abc.abstractmethod
    def stream(self, messages: list[LLMMessage]) -> LLMStream:
        """Yield text deltas."""

    def complete(self, messages: list[LLMMessage]) -> tuple[str, LLMUsage]:
        stream = self.stream(messages)
        text = "".join(stream.chunks)
        return text, stream.usage

    def health(self) -> tuple[bool, str]:
        return True, f"{self.name}: assumed ok"


# Approximate USD per 1k tokens. Deliberately kept in code rather than config:
# these are facts about vendors, not deployment knobs, and a stale number here
# is visible in code review. Update them when vendors change pricing.
COST_PER_1K_TOKENS: dict[str, tuple[float, float]] = {
    # model: (prompt, completion)
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    "claude-3-5-haiku-latest": (0.0008, 0.004),
    "claude-sonnet-4-5": (0.003, 0.015),
}


def estimate_cost(model: str, usage: LLMUsage) -> float:
    prompt_rate, completion_rate = COST_PER_1K_TOKENS.get(model, (0.0, 0.0))
    return (usage.prompt_tokens / 1000.0) * prompt_rate + (
        usage.completion_tokens / 1000.0
    ) * completion_rate


def estimate_tokens(text: str) -> int:
    """~4 characters per token. Wrong by 10-20% for English, much worse for
    code and CJK -- which is fine, because every use of it here is a *budget
    guard*, and a guard that errs toward truncating early is the safe direction.
    Swap in tiktoken if you need accuracy."""
    return max(1, len(text) // 4)
