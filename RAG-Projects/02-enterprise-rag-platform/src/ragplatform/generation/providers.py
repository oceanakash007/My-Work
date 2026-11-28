"""LLM providers for the platform: OpenAI, Anthropic, Ollama, and an offline
extractive fallback.

Every provider implements the same tiny interface so the failover chain in
`chain.py` can treat them interchangeably. The extractive provider is not a
mock: it is the last link of the production chain, and it is what the platform
serves when every model vendor is unreachable.
"""

from __future__ import annotations

import abc
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from ragplatform.logging_setup import get_logger
from ragplatform.resilience import (
    PermanentError,
    RetryPolicy,
    TransientError,
    call_with_resilience,
    get_breaker,
)

log = get_logger(__name__)

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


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


# --------------------------------------------------------------------------- #
# Offline extractive provider
# --------------------------------------------------------------------------- #


class ExtractiveProvider(LLMProvider):
    """A deterministic, zero-dependency "generator" for the offline demo and CI.

    It does not generate. It *extracts*: it scores each sentence of the supplied
    context against the question by term overlap and emits the best few
    sentences, verbatim, with their citation markers preserved.

    This is an honest design choice, not a fake LLM:

    * It makes the demo and the whole test suite fully deterministic and free.
    * Because it only ever emits spans that exist verbatim in the context, it is
      *perfectly faithful by construction* -- which makes it a useful control
      when reading the eval report. If faithfulness is low with this provider,
      the bug is in retrieval or in the judge, never in generation.
    * It cannot synthesise across chunks or paraphrase, so answer_relevancy will
      be visibly mediocre. That gap between faithfulness and relevancy is
      exactly what a real LLM provider is buying you.

    In this platform it is the LAST link of the failover chain, not a test double:
    it is what callers get when every model vendor is unreachable.
    """

    name = "extractive"

    def __init__(
        self,
        model: str = "extractive-v1",
        max_sentences: int = 3,
        min_coverage: float = 0.35,
        **_: Any,
    ) -> None:
        super().__init__(model=model, temperature=0.0, max_tokens=4096)
        self.max_sentences = max_sentences
        # Abstention gate 2: the best candidate sentence must cover at least
        # this fraction of the question's IDF-weighted content terms.
        #
        # Deliberately low (0.35), because gate 1 -- the unknown-vocabulary
        # check in `_extract` -- does the heavy lifting for genuinely
        # unanswerable questions. An answer sentence rarely contains most of a
        # question's terms ("the fiscal year starts on 1 October" answers
        # "when does Meridian's fiscal year start and end?" while matching two
        # of four), so a high sentence-level threshold here produces mass false
        # abstention rather than caution. Measured on the golden set: at 0.55
        # this provider abstained on 14 of 44 answerable questions.
        self.min_coverage = min_coverage

    def stream(self, messages: list[LLMMessage]) -> LLMStream:
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        question, context = _split_question_and_context(user)
        answer = self._extract(question, context)
        prompt_tokens = sum(estimate_tokens(m.content) for m in messages)
        usage = LLMUsage(prompt_tokens=prompt_tokens, completion_tokens=estimate_tokens(answer))

        def _gen() -> Iterator[str]:
            # Stream in word groups so the SSE path is exercised for real.
            words = answer.split(" ")
            for i in range(0, len(words), 6):
                yield " ".join(words[i : i + 6]) + (" " if i + 6 < len(words) else "")

        return LLMStream(chunks=_gen(), usage=usage)

    def _extract(self, question: str, context: str) -> str:
        from ragplatform.textutils import (  # noqa: PLC0415
            content_terms,
            jaccard,
            prose_lines,
            split_sentences,
            weighted_coverage,
        )

        abstain = "I don't know based on the documents available to you."
        if not context.strip():
            return abstain

        q_terms = content_terms(question, drop_question_words=True)
        if not q_terms:
            return abstain

        # Context arrives as "[1] (document: ...)\ntext...\n\n[2] ...".
        blocks = re.split(r"\n(?=\[\d+\])", context)

        # IDF derived from the retrieved context ITSELF, not from the corpus.
        #
        # This is a governance decision, not a convenience. A tenant-wide term
        # table would tell this provider that a term exists somewhere in the
        # tenant even when the caller is not authorised to read the document it
        # appears in -- a small but real information leak through answer
        # phrasing and abstention behaviour. The retrieved context is exactly
        # the set of text the caller is entitled to, so deriving weights from it
        # cannot leak anything they do not already have.
        #
        # Over ~5 blocks the estimate is coarse, but the distinction that
        # matters survives: a term in one block ("Northwind", "L4") outweighs a
        # term in every block ("agreement", "employee").
        block_terms = [content_terms(prose_lines(b)) for b in blocks]
        n_blocks = max(1, len(block_terms))
        idf: dict[str, float] = {}
        for terms in block_terms:
            for term in terms:
                idf[term] = idf.get(term, 0.0) + 1.0
        idf = {t: math.log(1.0 + n_blocks / df) for t, df in idf.items()}

        scored: list[tuple[float, float, str, int, set[str]]] = []

        for block in blocks:
            marker_match = re.match(r"\[(\d+)\]\s*", block)
            marker = int(marker_match.group(1)) if marker_match else 0
            body = prose_lines(block[marker_match.end() :] if marker_match else block)

            for start, end in split_sentences(body):
                sentence = body[start:end].strip()
                # 12, not 25: "Lead time is 14 weeks." is 22 characters and is
                # the complete answer to "what is the lead time". The filter is
                # only here to drop stray fragments -- headings and blockquotes
                # are already removed by prose_lines.
                if len(sentence) < 12:
                    continue
                terms = content_terms(sentence)
                if not terms:
                    continue
                cover = weighted_coverage(q_terms, terms, idf)
                if cover == 0.0:
                    continue
                # Damp by length so a long paragraph does not win merely by
                # containing everything.
                score = cover * (1.0 / (1.0 + len(terms) / 60.0))
                scored.append((score, cover, sentence, marker, terms))

        if not scored:
            return abstain

        scored.sort(key=lambda x: -x[0])

        # Abstain rather than offer the least-bad adjacent sentence. This is the
        # single most important behaviour in this provider: a RAG system that
        # always answers is worse than one that says it doesn't know.
        if scored[0][1] < self.min_coverage:
            return abstain

        # Keep only sentences close to the best one. Without this the answer
        # accumulates progressively weaker sentences until it hits the count.
        floor = max(self.min_coverage * 0.75, scored[0][1] * 0.6)

        picked: list[str] = []
        picked_terms: list[set[str]] = []
        for _score, cover, sentence, marker, terms in scored:
            if cover < floor:
                break
            # Overlapping chunks produce near-identical sentences; a set-equality
            # check misses them because one copy is a few words longer.
            if any(jaccard(terms, seen) > 0.75 for seen in picked_terms):
                continue
            picked.append(f"{sentence} [{marker}]" if marker else sentence)
            picked_terms.append(terms)
            if len(picked) >= self.max_sentences:
                break

        return " ".join(picked) if picked else abstain


def _split_question_and_context(user_message: str) -> tuple[str, str]:
    """The prompt builder emits a stable, machine-parseable layout; honour it."""
    q_match = re.search(r"<question>\s*(.*?)\s*</question>", user_message, re.DOTALL)
    c_match = re.search(r"<context>\s*(.*?)\s*</context>", user_message, re.DOTALL)
    return (
        q_match.group(1) if q_match else user_message,
        c_match.group(1) if c_match else "",
    )


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        api_base: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float = 60.0,
        policy: RetryPolicy | None = None,
    ) -> None:
        super().__init__(model=model, temperature=temperature, max_tokens=max_tokens)
        if not api_key:
            raise PermanentError("RAG_OPENAI_API_KEY is required for the openai LLM provider")
        self.api_key = api_key
        self.api_base = (api_base or "https://api.openai.com/v1").rstrip("/")
        self.timeout_s = timeout_s
        self.policy = policy or RetryPolicy()
        self._breaker = get_breaker("openai-llm")

    def stream(self, messages: list[LLMMessage]) -> LLMStream:
        import httpx  # noqa: PLC0415

        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        usage = LLMUsage(prompt_tokens=sum(estimate_tokens(m.content) for m in messages))

        def _open() -> Any:
            client = httpx.Client(base_url=self.api_base, timeout=self.timeout_s)
            try:
                ctx = client.stream(
                    "POST",
                    "/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                response = ctx.__enter__()
            except httpx.TimeoutException as exc:
                client.close()
                raise TransientError(f"openai chat timed out: {exc}") from exc
            except httpx.TransportError as exc:
                client.close()
                raise TransientError(f"openai chat transport error: {exc}") from exc

            if response.status_code in _RETRYABLE_STATUS:
                ctx.__exit__(None, None, None)
                client.close()
                raise TransientError(f"openai chat HTTP {response.status_code}")
            if response.status_code >= 400:
                body = response.read().decode("utf-8", "replace")[:300]
                ctx.__exit__(None, None, None)
                client.close()
                raise PermanentError(f"openai chat HTTP {response.status_code}: {body}")
            return client, ctx, response

        # The retry wraps only connection + status, not mid-stream failures:
        # retrying after tokens have been emitted would duplicate output.
        client, ctx, response = call_with_resilience(
            _open, service="openai-llm", policy=self.policy, breaker=self._breaker
        )

        def _gen() -> Iterator[str]:
            try:
                for line in response.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if event.get("usage"):
                        usage.prompt_tokens = event["usage"].get(
                            "prompt_tokens", usage.prompt_tokens
                        )
                        usage.completion_tokens = event["usage"].get("completion_tokens", 0)
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {}).get("content")
                        if delta:
                            yield delta
            finally:
                ctx.__exit__(None, None, None)
                client.close()

        return LLMStream(chunks=_gen(), usage=usage)


# --------------------------------------------------------------------------- #
# Anthropic
# --------------------------------------------------------------------------- #


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        api_key: str | None = None,
        api_base: str = "https://api.anthropic.com/v1",
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float = 60.0,
        policy: RetryPolicy | None = None,
    ) -> None:
        super().__init__(model=model, temperature=temperature, max_tokens=max_tokens)
        if not api_key:
            raise PermanentError("RAG_ANTHROPIC_API_KEY is required for the anthropic provider")
        self.api_key = api_key
        self.api_base = (api_base or "https://api.anthropic.com/v1").rstrip("/")
        self.timeout_s = timeout_s
        self.policy = policy or RetryPolicy()
        self._breaker = get_breaker("anthropic-llm")

    def stream(self, messages: list[LLMMessage]) -> LLMStream:
        import httpx  # noqa: PLC0415

        # Anthropic takes the system prompt as a top-level field, not a message.
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": turns,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
        }
        if system:
            payload["system"] = system

        usage = LLMUsage(prompt_tokens=sum(estimate_tokens(m.content) for m in messages))

        def _open() -> Any:
            client = httpx.Client(base_url=self.api_base, timeout=self.timeout_s)
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            try:
                ctx = client.stream("POST", "/messages", json=payload, headers=headers)
                response = ctx.__enter__()
            except httpx.TimeoutException as exc:
                client.close()
                raise TransientError(f"anthropic timed out: {exc}") from exc
            except httpx.TransportError as exc:
                client.close()
                raise TransientError(f"anthropic transport error: {exc}") from exc

            if response.status_code in _RETRYABLE_STATUS:
                ctx.__exit__(None, None, None)
                client.close()
                raise TransientError(f"anthropic HTTP {response.status_code}")
            if response.status_code >= 400:
                body = response.read().decode("utf-8", "replace")[:300]
                ctx.__exit__(None, None, None)
                client.close()
                raise PermanentError(f"anthropic HTTP {response.status_code}: {body}")
            return client, ctx, response

        client, ctx, response = call_with_resilience(
            _open, service="anthropic-llm", policy=self.policy, breaker=self._breaker
        )

        def _gen() -> Iterator[str]:
            try:
                for line in response.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    try:
                        event = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    etype = event.get("type")
                    if etype == "content_block_delta":
                        delta = event.get("delta", {})
                        if delta.get("type") == "text_delta":
                            yield delta.get("text", "")
                    elif etype == "message_start":
                        u = event.get("message", {}).get("usage", {})
                        usage.prompt_tokens = u.get("input_tokens", usage.prompt_tokens)
                    elif etype == "message_delta":
                        usage.completion_tokens = event.get("usage", {}).get(
                            "output_tokens", usage.completion_tokens
                        )
            finally:
                ctx.__exit__(None, None, None)
                client.close()

        return LLMStream(chunks=_gen(), usage=usage)


# --------------------------------------------------------------------------- #
# Ollama (local)
# --------------------------------------------------------------------------- #


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        model: str = "llama3.1:8b",
        api_base: str = "http://localhost:11434",
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float = 120.0,
        policy: RetryPolicy | None = None,
    ) -> None:
        super().__init__(model=model, temperature=temperature, max_tokens=max_tokens)
        self.api_base = (api_base or "http://localhost:11434").rstrip("/")
        self.timeout_s = timeout_s
        self.policy = policy or RetryPolicy()
        self._breaker = get_breaker("ollama-llm")

    def stream(self, messages: list[LLMMessage]) -> LLMStream:
        import httpx  # noqa: PLC0415

        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        usage = LLMUsage(prompt_tokens=sum(estimate_tokens(m.content) for m in messages))

        def _open() -> Any:
            client = httpx.Client(base_url=self.api_base, timeout=self.timeout_s)
            try:
                ctx = client.stream("POST", "/api/chat", json=payload)
                response = ctx.__enter__()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                client.close()
                raise TransientError(f"ollama unreachable at {self.api_base}: {exc}") from exc
            if response.status_code >= 400:
                ctx.__exit__(None, None, None)
                client.close()
                raise TransientError(f"ollama HTTP {response.status_code}")
            return client, ctx, response

        client, ctx, response = call_with_resilience(
            _open, service="ollama-llm", policy=self.policy, breaker=self._breaker
        )

        def _gen() -> Iterator[str]:
            try:
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    delta = event.get("message", {}).get("content", "")
                    if delta:
                        yield delta
                    if event.get("done"):
                        usage.prompt_tokens = event.get("prompt_eval_count", usage.prompt_tokens)
                        usage.completion_tokens = event.get("eval_count", usage.completion_tokens)
                        break
            finally:
                ctx.__exit__(None, None, None)
                client.close()

        return LLMStream(chunks=_gen(), usage=usage)


# --------------------------------------------------------------------------- #


def build_llm_provider(settings: Any) -> LLMProvider:
    cfg = settings.llm
    if cfg.provider == "extractive":
        return ExtractiveProvider(model=cfg.model)
    if cfg.provider == "openai":
        return OpenAIProvider(
            model=cfg.model,
            api_key=settings.openai_api_key.get_secret_value() if settings.openai_api_key else None,
            api_base=cfg.api_base or "https://api.openai.com/v1",
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.timeout_s,
        )
    if cfg.provider == "anthropic":
        return AnthropicProvider(
            model=cfg.model,
            api_key=(
                settings.anthropic_api_key.get_secret_value()
                if settings.anthropic_api_key
                else None
            ),
            api_base=cfg.api_base or "https://api.anthropic.com/v1",
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.timeout_s,
        )
    if cfg.provider == "ollama":
        return OllamaProvider(
            model=cfg.model,
            api_base=cfg.api_base or "http://localhost:11434",
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.timeout_s,
        )
    raise ValueError(f"unknown LLM provider: {cfg.provider}")
