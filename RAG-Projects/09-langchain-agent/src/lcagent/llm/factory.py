"""The single seam where the chat model is chosen.

One function, called from one place. The graph, the nodes, the API and the eval
all receive a `BaseChatModel` and none of them knows which one — which is what
makes "run the whole suite offline, run production against OpenAI" a
configuration change rather than a branch in every node.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from lcagent.llm.deterministic import DeterministicChatModel
from lcagent.settings import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.llm.provider
    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("llm.provider=openai requires: pip install 'lcagent[openai]'") from exc
        openai_model: BaseChatModel = ChatOpenAI(
            model=settings.llm.model,
            temperature=settings.llm.temperature,
            max_tokens=settings.llm.max_tokens,
            timeout=settings.llm.timeout_seconds,
            api_key=settings.openai_api_key.get_secret_value() if settings.openai_api_key else None,
        )
        return openai_model
    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("llm.provider=anthropic requires: pip install 'lcagent[anthropic]'") from exc
        anthropic_model: BaseChatModel = ChatAnthropic(
            model_name=settings.llm.model,
            temperature=settings.llm.temperature,
            max_tokens_to_sample=settings.llm.max_tokens,
            timeout=settings.llm.timeout_seconds,
            api_key=settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None,
            stop=None,
        )
        return anthropic_model
    return DeterministicChatModel(
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
        tokens_per_second=settings.llm.stream_tokens_per_second,
    )
