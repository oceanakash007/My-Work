"""Answer generation, and the chat-model adapters every other stage shares.

One ``ChatModel`` abstraction serves extraction, community summarisation,
query classification, the merge judge, the global map/reduce, and final answer
generation. That is deliberate: each of those is "send a system prompt and a
user prompt, get text back", and giving each its own client would mean six
places to configure retries, six places to count tokens, and six places for a
timeout to be set wrong.

The extractive generator is the default and the offline path. It composes an
answer from the retrieved units without a model, and it is **faithful by
construction** -- every sentence it emits is a sentence that was in the
context. What it cannot do is synthesise, infer, or phrase things well, and
the eval harness reports its scores as what they are: a floor showing what
retrieval alone achieves, not a claim about answer quality.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from kgrag.generation.prompts import render_context, system_prompt, user_prompt
from kgrag.logging_setup import get_logger
from kgrag.models import Answer, Citation, RetrievalMode, RetrievalResult
from kgrag.resilience import (
    CircuitBreaker,
    PermanentError,
    RetryPolicy,
    TransientError,
    call_with_resilience,
)
from kgrag.settings import Settings
from kgrag.telemetry import ABSTENTIONS, LLM_COST, LLM_TOKENS
from kgrag.textutils import content_tokens, proper_noun_spans, split_sentences, stem_set

log = get_logger(__name__)

# Published list prices per million tokens, used only for the cost metric.
# Deliberately a plain table rather than a live lookup: a metric that depends
# on a network call is a metric that disappears when the network does.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-5": (3.00, 15.00),
}


class ChatModel(Protocol):
    def complete(self, system: str, user: str, max_tokens: int) -> str: ...

    def complete_json(self, system: str, user: str, max_tokens: int) -> str: ...

    @property
    def name(self) -> str: ...


# --------------------------------------------------------------------------- #
# API-backed models
# --------------------------------------------------------------------------- #


@dataclass
class _Usage:
    prompt: int = 0
    completion: int = 0


class OpenAIChat:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        timeout: float = 45.0,
        policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        try:
            from openai import OpenAI  # noqa: PLC0415 - optional extra
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("pip install 'kgrag[openai]'") from exc
        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._model = model
        self._temperature = temperature
        self._policy = policy or RetryPolicy()
        self._breaker = breaker or CircuitBreaker(f"openai:{model}")

    @property
    def name(self) -> str:
        return self._model

    def _call(self, system: str, user: str, max_tokens: int, json_mode: bool) -> str:
        def run() -> str:
            kwargs: dict[str, Any] = {
                "model": self._model,
                "temperature": self._temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                response = self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # pragma: no cover - network path
                status = getattr(exc, "status_code", None)
                if isinstance(status, int) and 400 <= status < 500 and status != 429:
                    raise PermanentError(str(exc)) from exc
                raise TransientError(str(exc)) from exc
            usage = getattr(response, "usage", None)
            if usage is not None:
                _record_usage(self._model, usage.prompt_tokens, usage.completion_tokens)
            return response.choices[0].message.content or ""

        return call_with_resilience(
            run, service=f"openai:{self._model}", policy=self._policy, breaker=self._breaker
        )

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        return self._call(system, user, max_tokens, json_mode=False)

    def complete_json(self, system: str, user: str, max_tokens: int) -> str:
        return self._call(system, user, max_tokens, json_mode=True)


class AnthropicChat:
    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        temperature: float = 0.0,
        timeout: float = 45.0,
        policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        try:
            import anthropic  # noqa: PLC0415 - optional extra
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("pip install 'kgrag[anthropic]'") from exc
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        self._model = model
        self._temperature = temperature
        self._policy = policy or RetryPolicy()
        self._breaker = breaker or CircuitBreaker(f"anthropic:{model}")

    @property
    def name(self) -> str:
        return self._model

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        def run() -> str:
            try:
                message = self._client.messages.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    temperature=self._temperature,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
            except Exception as exc:  # pragma: no cover - network path
                status = getattr(exc, "status_code", None)
                if isinstance(status, int) and 400 <= status < 500 and status != 429:
                    raise PermanentError(str(exc)) from exc
                raise TransientError(str(exc)) from exc
            usage = getattr(message, "usage", None)
            if usage is not None:
                _record_usage(self._model, usage.input_tokens, usage.output_tokens)
            return "".join(
                block.text for block in message.content if getattr(block, "type", "") == "text"
            )

        return call_with_resilience(
            run, service=f"anthropic:{self._model}", policy=self._policy, breaker=self._breaker
        )

    def complete_json(self, system: str, user: str, max_tokens: int) -> str:
        # No native JSON mode; the prompt already demands JSON and the caller
        # strips code fences. Prefilling the assistant turn with "{" is the
        # usual trick and is deliberately NOT used here: it makes the response
        # un-parseable by the same code path that handles OpenAI, for a
        # marginal gain in compliance.
        return self.complete(system, user, max_tokens)


def _record_usage(model: str, prompt_tokens: int, completion_tokens: int) -> None:
    LLM_TOKENS.labels(model=model, direction="in").inc(prompt_tokens)
    LLM_TOKENS.labels(model=model, direction="out").inc(completion_tokens)
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    LLM_COST.labels(model=model).inc(
        prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out
    )


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Generator:
    """Produces an ``Answer`` from a ``RetrievalResult``."""

    settings: Settings
    model: ChatModel | None = None
    # Stems of every content word in the corpus. Used only by the extractive
    # path, to tell "the corpus does not answer this" from "the corpus is not
    # about this at all". Empty means the check is skipped, which is the right
    # default for a Generator constructed without a corpus.
    corpus_vocabulary: frozenset[str] = frozenset()
    abstain_phrases: tuple[str, ...] = field(
        default=(
            "the context does not",
            "not answer the question",
            "no relevant",
            "i don't know",
            "i do not know",
            "cannot be determined",
        )
    )

    @property
    def model_name(self) -> str:
        return self.model.name if self.model else "extractive"

    def _unseen_names(self, question: str) -> list[str]:
        """Capitalised spans in the question whose words the corpus never uses.

        A span counts as seen if ANY of its stemmed words appears in the
        corpus: "Calder plc" should not be refused because of "plc", and a
        partially-remembered name should degrade to a poor answer rather than
        a refusal. Only a span with no purchase at all is grounds to stop.
        """
        if not self.corpus_vocabulary:
            return []
        unseen: list[str] = []
        for sentence in split_sentences(question) or [question]:
            for surface, _ in proper_noun_spans(sentence):
                terms = stem_set(surface)
                if terms and not (terms & self.corpus_vocabulary):
                    unseen.append(surface)
        return sorted(dict.fromkeys(unseen))

    def generate(self, question: str, retrieval: RetrievalResult) -> Answer:
        if not retrieval.units:
            ABSTENTIONS.labels(mode=retrieval.mode.value).inc()
            return Answer(
                question=question,
                answer=(
                    "I don't know based on the documents available. Nothing in the "
                    "knowledge graph or the source text matched this question."
                ),
                mode=retrieval.mode,
                decision=retrieval.decision,
                abstained=True,
                model=self.model_name,
            )

        if self.model is None:
            text, abstained = self._extractive(question, retrieval)
        else:
            text, abstained = self._with_model(question, retrieval)

        if abstained:
            ABSTENTIONS.labels(mode=retrieval.mode.value).inc()

        return Answer(
            question=question,
            answer=text,
            mode=retrieval.mode,
            decision=retrieval.decision,
            citations=[
                Citation(ref_id=u.ref_id, kind=u.kind, doc_ids=u.doc_ids) for u in retrieval.units
            ],
            context_units=retrieval.units,
            abstained=abstained,
            degraded=retrieval.fell_back,
            degraded_reason=retrieval.fallback_reason,
            model=self.model_name,
        )

    def _with_model(self, question: str, retrieval: RetrievalResult) -> tuple[str, bool]:
        prompt = user_prompt(question, retrieval.units, self.settings.llm.max_context_chars)
        try:
            text = self.model.complete(  # type: ignore[union-attr]
                system_prompt(retrieval.mode), prompt, self.settings.llm.max_output_tokens
            ).strip()
        except Exception as exc:
            log.warning("generation_failed", error=str(exc)[:300])
            # Degrade to the extractive answer rather than returning an error.
            # The retrieval work is already done and paid for, and an
            # extractive answer over correct context is far more useful than a
            # 500.
            text, abstained = self._extractive(question, retrieval)
            return (
                f"{text}\n\n(Generated without the language model: {type(exc).__name__}.)",
                abstained,
            )
        lowered = text.lower()
        return text, any(phrase in lowered for phrase in self.abstain_phrases)

    # -- the offline generator --------------------------------------------- #

    def _extractive(self, question: str, retrieval: RetrievalResult) -> tuple[str, bool]:
        """Compose an answer from the retrieved units without a model.

        Selection is by lexical overlap with the question, weighted toward
        relations in local mode (the graph's contribution) and toward
        higher-scoring partials in global mode. Sentences are emitted verbatim,
        so the result cannot contain a claim the context does not.
        """
        question_terms = stem_set(question)
        if not question_terms:
            return self._fallback_text(retrieval), True

        # Gate 0: the question NAMES something the corpus has never seen.
        #
        # "What is the capital of France?" shares the common word "capital"
        # with a sentence about a plant's capital constraints, which is enough
        # overlap to clear every threshold below -- and the system then answers
        # a question about France with a quote about battery cells. The signal
        # that catches it is not similarity: "France" appears nowhere in the
        # corpus, so the question is about something the corpus does not
        # discuss, and no amount of retrieval will change that.
        #
        # The gate is restricted to CAPITALISED spans, and that restriction is
        # the whole difference between a useful check and a broken one. Applied
        # to every content word it fires on ordinary question framing --
        # "themes", "articles", "corpus", "recur", "much" are all absent from a
        # corpus of news prose -- and the system refuses nearly every question
        # anyone would actually ask. Proper nouns are where "not in the corpus"
        # genuinely means "not in the corpus".
        unseen = self._unseen_names(question)
        if unseen:
            return (
                "I don't know based on the documents available. The question names "
                f"something the corpus never mentions: {', '.join(unseen[:3])}.",
                True,
            )

        if retrieval.mode is RetrievalMode.GLOBAL:
            return self._extractive_global(question, retrieval)

        wants_number = bool(
            re.search(r"\bhow (?:much|many)\b|\bprice\b|\bcost\b|\bfigure\b", question, re.I)
        )

        scored: list[tuple[float, str]] = []
        for unit in retrieval.units:
            weight = {"relation": 1.35, "community": 1.2, "entity": 1.0, "chunk": 1.0}.get(
                unit.kind, 1.0
            )
            for sentence in split_sentences(unit.text) or [unit.text]:
                terms = stem_set(sentence)
                if not terms:
                    continue
                overlap = len(question_terms & terms) / len(question_terms)
                length_penalty = min(1.0, 220 / max(len(sentence), 1))
                # A "how much" question is asking for a figure, and relations
                # never carry figures -- the graph drops them. Without this
                # boost the answer is a list of true, useless statements about
                # the right entity while the sentence containing the number
                # sits three places down.
                numeric = 1.6 if wants_number and any(c.isdigit() for c in sentence) else 1.0
                scored.append(
                    (overlap * weight * numeric * (0.7 + 0.3 * length_penalty), sentence.strip())
                )

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        best = scored[0][0] if scored else 0.0

        # Gate 1: nothing in the context is about this question at all.
        # Gate 2: one sentence happens to share a couple of common words, which
        # produces a confident-looking non-answer -- the worst output available.
        if best < 0.18:
            return self._fallback_text(retrieval), True
        if len(question_terms & stem_set(scored[0][1])) < 2 and len(question_terms) > 2:
            return self._fallback_text(retrieval), True

        # Gate 3: a figure named in the QUESTION must appear in the evidence.
        #
        # "What did Helion Dynamics report as revenue in 2031?" is about a year
        # the corpus never reports revenue for. Every word of it except "2031"
        # matches the Helion neighbourhood beautifully, so the overlap gates
        # pass and the system answers with 2025's revenue attached to a
        # question about 2031 -- a fabrication assembled entirely from true
        # sentences, which is the hardest kind to notice.
        #
        # The rule is the generation-time twin of the mandatory hard-term match
        # in the faithfulness judge: a digit-bearing term is an identifier, and
        # an answer that does not contain the identifier the question asked
        # about is not an answer to that question.
        question_digits = {t for t in question_terms if any(c.isdigit() for c in t)}
        if question_digits:
            evidence = stem_set(" ".join(sentence for _, sentence in scored[:8]))
            if not question_digits <= evidence:
                missing = ", ".join(sorted(question_digits - evidence))
                return (
                    "I don't know based on the documents available. The retrieved "
                    f"evidence does not mention {missing}, which the question asks about.",
                    True,
                )

        chosen: list[str] = []
        seen: set[frozenset[str]] = set()
        for score, sentence in scored:
            if score < best * 0.45 or len(chosen) >= 5:
                break
            key = stem_set(sentence)
            # Skip near-duplicates: the same fact often appears as a relation,
            # as an entity description and inside a passage.
            if any(len(key & prior) / max(len(key | prior), 1) > 0.7 for prior in seen):
                continue
            seen.add(key)
            chosen.append(sentence.rstrip(".") + ".")

        return " ".join(chosen), False

    def _extractive_global(self, question: str, retrieval: RetrievalResult) -> tuple[str, bool]:
        """The offline answer for a global question: a per-community digest.

        Global search is a map-reduce, and without a model the *reduce* step is
        the one thing that cannot be faked. Sentence-selection -- which is what
        the local extractive path does -- is the wrong instrument here and
        fails in a specific way: a thematic question ("what risks recur?")
        overlaps any individual sentence by one or two words, so every gate
        rejects it and the system abstains despite having selected exactly the
        right communities.

        So the offline global answer is the map step, presented honestly: each
        contributing community, named, with the sentences from its summary
        that bear on the question. That is a real and useful answer -- it tells
        the reader which parts of the corpus address their question and what
        each says -- and it does not pretend to a synthesis that no model
        performed. ARCHITECTURE.md states plainly that cross-community
        synthesis is the part a language model is required for.
        """
        question_terms = stem_set(question)
        blocks: list[str] = []
        for unit in retrieval.units:
            title, _, body = unit.text.partition("] ")
            title = title.lstrip("[").strip() or "community"
            ranked: list[tuple[float, str]] = []
            for sentence in split_sentences(body):
                terms = stem_set(sentence)
                if not terms:
                    continue
                overlap = len(question_terms & terms) / max(len(question_terms), 1)
                ranked.append((overlap + 0.0005 * len(sentence), sentence.strip()))
            ranked.sort(key=lambda pair: (-pair[0], pair[1]))
            chosen = [sentence for _, sentence in ranked[:2]]
            if chosen:
                blocks.append(f"**{title}** — " + " ".join(chosen))

        if not blocks:
            return self._fallback_text(retrieval), True
        header = (
            f"{len(blocks)} {'community' if len(blocks) == 1 else 'communities'} in the "
            "corpus bear"
            f"{'s' if len(blocks) == 1 else ''} on this question. "
            "Each is summarised below; cross-community synthesis requires the "
            "language model, which is not configured."
        )
        return header + "\n\n" + "\n\n".join(blocks), False

    @staticmethod
    def _fallback_text(retrieval: RetrievalResult) -> str:
        names = [u.text.split(" (")[0] for u in retrieval.units if u.kind == "entity"][:4]
        known = f" The graph does hold information about: {', '.join(names)}." if names else ""
        return (
            "I don't know based on the documents available. Nothing retrieved answers "
            f"this question directly.{known}"
        )


def build_chat_model(settings: Settings) -> ChatModel | None:
    """Construct the shared chat model, or None for the offline path."""
    provider = settings.llm.provider
    if provider == "openai":
        if settings.openai_api_key is None:
            raise RuntimeError("llm.provider=openai but RAG_OPENAI_API_KEY is unset")
        return OpenAIChat(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.llm.model,
            temperature=settings.llm.temperature,
            timeout=settings.llm.timeout_seconds,
            policy=RetryPolicy(
                max_attempts=settings.resilience.max_attempts,
                base_delay=settings.resilience.base_delay_seconds,
                max_delay=settings.resilience.max_delay_seconds,
            ),
        )
    if provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise RuntimeError("llm.provider=anthropic but RAG_ANTHROPIC_API_KEY is unset")
        return AnthropicChat(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=settings.llm.model,
            temperature=settings.llm.temperature,
            timeout=settings.llm.timeout_seconds,
            policy=RetryPolicy(
                max_attempts=settings.resilience.max_attempts,
                base_delay=settings.resilience.base_delay_seconds,
                max_delay=settings.resilience.max_delay_seconds,
            ),
        )
    return None


__all__ = [
    "AnthropicChat",
    "ChatModel",
    "Generator",
    "OpenAIChat",
    "RetrievalMode",
    "build_chat_model",
    "content_tokens",
    "render_context",
]
