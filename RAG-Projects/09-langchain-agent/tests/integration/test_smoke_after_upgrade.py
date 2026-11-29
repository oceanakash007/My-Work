"""The smoke suite to run after bumping any LangChain or LangGraph version.

These packages release often and move public API between them. The current
pins are exact for that reason, and this file is what makes an upgrade a
half-hour task instead of an afternoon: it asserts, one by one, every API this
codebase depends on, so a breaking change is reported as "EnsembleRetriever
moved" rather than as an unrelated test failing three layers up.

The procedure is in `docs/OPERATIONS.md`. The short version:

    pip install 'langgraph==<new>' && pytest tests/integration/test_smoke_after_upgrade.py -q

Read it as a list of load-bearing assumptions, not as a test of LangChain.
Every assertion here corresponds to a line of our code that would break.

One of these already earned its place before it was written: in the 1.x line
`EnsembleRetriever` and `ContextualCompressionRetriever` are in
`langchain-classic`, not `langchain`. The import that every tutorial gives
(`from langchain.retrievers import EnsembleRetriever`) raises `ModuleNotFoundError`
against the versions pinned here.
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

pytestmark = pytest.mark.slow


# -- the imports we depend on ---------------------------------------------------- #


@pytest.mark.parametrize(
    ("module", "attribute"),
    [
        ("langchain_core.retrievers", "BaseRetriever"),
        ("langchain_core.documents", "Document"),
        ("langchain_core.documents.compressor", "BaseDocumentCompressor"),
        ("langchain_core.language_models", "BaseChatModel"),
        ("langchain_core.embeddings", "Embeddings"),
        ("langchain_core.tools", "tool"),
        ("langchain_core.messages", "AIMessage"),
        ("langchain_core.messages", "ToolMessage"),
        ("langchain_text_splitters", "MarkdownHeaderTextSplitter"),
        ("langchain_text_splitters", "RecursiveCharacterTextSplitter"),
        ("langchain_community.document_loaders", "TextLoader"),
        ("langchain_community.retrievers", "BM25Retriever"),
        # Not `langchain.retrievers`. See the module docstring.
        ("langchain_classic.retrievers", "EnsembleRetriever"),
        ("langchain_classic.retrievers", "ContextualCompressionRetriever"),
        ("langchain_chroma", "Chroma"),
        ("langgraph.graph", "StateGraph"),
        ("langgraph.graph", "START"),
        ("langgraph.graph", "END"),
        ("langgraph.graph.message", "add_messages"),
        ("langgraph.checkpoint.memory", "InMemorySaver"),
        ("langgraph.checkpoint.sqlite", "SqliteSaver"),
        ("langgraph.checkpoint.base", "BaseCheckpointSaver"),
    ],
)
def test_import_still_resolves(module: str, attribute: str) -> None:
    imported = importlib.import_module(module)
    assert hasattr(imported, attribute), f"{module}.{attribute} has moved or been removed"


# -- the behaviours we depend on --------------------------------------------------- #


def test_a_custom_chat_model_can_still_bind_tools_and_return_tool_calls() -> None:
    """Tool calling through `AIMessage.tool_calls`, not through parsed text.

    If this breaks, every tool the agent has stops being callable, and the
    failure surfaces as "the agent never uses its tools" rather than as an
    exception.
    """
    from lcagent.llm.deterministic import DeterministicChatModel
    from lcagent.tools import calculator, web_search

    model = DeterministicChatModel().bind_tools([calculator, web_search])
    response = model.invoke("What is 4500 * 0.18?\n[[task:tool_decision]]")
    calls = getattr(response, "tool_calls", [])
    assert calls and calls[0]["name"] == "calculator"
    assert set(calls[0]) >= {"name", "args", "id"}


def test_structured_output_still_returns_a_parsed_model() -> None:
    from lcagent.llm.deterministic import DeterministicChatModel
    from lcagent.llm.structured import DocumentGrade

    grader = DeterministicChatModel().with_structured_output(DocumentGrade)
    grade = grader.invoke("<question>what does retention cost</question><document>retention is $0.03 per GB</document>")
    assert isinstance(grade, DocumentGrade)
    assert grade.relevant


def test_the_message_reducer_still_appends() -> None:
    """`add_messages` appending rather than replacing is what makes memory work.

    Get this wrong and a conversation remembers only the previous turn, which
    looks like working memory until the third one.
    """
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph.message import add_messages

    # `list` is invariant, and `add_messages` is annotated against a very wide
    # union, so a `list[BaseMessage]` is not accepted where that union is
    # expected. The runtime accepts it happily; this is the one place where
    # spelling the type out is noise, so the list is built as the union.
    left: list[Any] = [HumanMessage(content="one")]
    right: list[Any] = [AIMessage(content="two")]
    merged = add_messages(left, right)
    assert [str(getattr(message, "content", message)) for message in merged] == ["one", "two"]


class _Fixed(BaseRetriever):
    """A retriever that returns a fixed list. Used to test the fusion itself."""

    documents: list[Document] = []

    def _get_relevant_documents(self, query: str, *, run_manager: object = None) -> list[Document]:  # noqa: ARG002
        return list(self.documents)


def test_ensemble_retriever_still_fuses_by_rank_not_by_score() -> None:
    """The property our weights assume, tested on fixed inputs.

    Deliberately NOT tested through BM25. On a two-document corpus BM25's IDF
    term goes negative for anything appearing in one of them, so the "obviously
    relevant" document ranks last -- a property of the formula on tiny inputs,
    not of the fusion. Testing fusion through a retriever that misbehaves at
    this scale would make this smoke test fail for a reason that has nothing to
    do with an upgrade.

    With fixed inputs the property is exact. RRF scores a document as
    `sum(weight / (k + rank))` with k = 60, so a document returned by BOTH
    members at rank 2 and rank 1 scores 0.5/62 + 0.5/61 = 0.0163, while a
    document returned by one member alone at rank 1 scores 0.5/61 = 0.0082.
    Agreement between the two retrievers beats a better position in one of
    them, which is the entire reason to fuse rather than trust either.

    A word of warning if this test ever needs adjusting: with k = 60 the curve
    is almost flat across the first few ranks. An earlier version compared a
    document ranked second by both against one ranked first by one and last by
    the other, and the two scores differed in the fifth decimal place. Check
    the arithmetic before changing the expectation.
    """
    from langchain_classic.retrievers import EnsembleRetriever

    agreed = Document(page_content="found by both retrievers")
    alone = Document(page_content="found by one retriever only")

    one = _Fixed(documents=[alone, agreed])
    two = _Fixed(documents=[agreed])

    ensemble = EnsembleRetriever(retrievers=[one, two], weights=[0.5, 0.5])
    results = ensemble.invoke("anything")
    assert results[0].page_content == "found by both retrievers", (
        "EnsembleRetriever is no longer fusing by reciprocal rank; the weights in "
        "configs/base.yaml mean something different now"
    )


def test_contextual_compression_still_calls_the_compressor() -> None:
    from langchain_classic.retrievers import ContextualCompressionRetriever
    from langchain_community.retrievers import BM25Retriever

    from lcagent.retrieval.rerank import PairwiseReranker

    documents = [
        Document(page_content="retention pricing is $0.03 per GB per month", metadata={"heading": "Retention"}),
        Document(page_content="collectors terminate TLS", metadata={"heading": "Ingest"}),
    ]
    base = BM25Retriever.from_documents(documents)
    compressed = ContextualCompressionRetriever(
        base_compressor=PairwiseReranker(top_n=1, min_score=0.0),
        base_retriever=base,
    )
    results = compressed.invoke("retention pricing per GB")
    assert len(results) == 1
    assert "rerank_score" in results[0].metadata


def test_the_graph_still_compiles_and_draws() -> None:
    from lcagent.service import AgentService
    from lcagent.settings import build_settings

    service = AgentService(build_settings("test"))
    drawn = service.mermaid()
    assert "grade_documents" in drawn
    assert service.ask("What is the Standard tier ingest rate per GB?").answer


def test_the_sqlite_checkpointer_still_round_trips(tmp_path: object) -> None:
    """Checkpoint storage, read back through a NEW saver instance.

    The thing that must hold across a version bump: state written by one
    process is readable by another. A saver that only works within one object's
    lifetime is memory, not persistence.
    """
    from pathlib import Path

    from lcagent.service import AgentService
    from lcagent.settings import build_settings

    path = Path(str(tmp_path)) / "checkpoints.sqlite"
    settings = build_settings("test")
    settings.memory.checkpointer = "sqlite"
    settings.memory.sqlite_path = str(path)

    first = AgentService(settings)
    first.ask("What is the Standard tier ingest rate per GB?", thread_id="smoke")
    assert path.is_file()

    second = AgentService(settings)
    history = second.history("smoke")
    assert len(history) >= 2
    assert history[0]["content"] == "What is the Standard tier ingest rate per GB?"


def test_the_pinned_versions_are_the_ones_installed() -> None:
    """The pins in pyproject.toml and the environment must agree.

    A mismatch means the suite validated something other than what will be
    installed, which is the scenario exact pins exist to prevent.
    """
    import tomllib
    from pathlib import Path

    from lcagent.service import versions
    from lcagent.settings import REPO_ROOT

    pyproject = tomllib.loads((Path(REPO_ROOT) / "pyproject.toml").read_text(encoding="utf-8"))
    pinned = {item.split("==")[0]: item.split("==")[1] for item in pyproject["project"]["dependencies"] if "==" in item}
    installed = versions()
    for package, expected in pinned.items():
        if package in installed and installed[package] != "not installed":
            assert installed[package] == expected, (
                f"{package} is pinned to {expected} but {installed[package]} is installed"
            )
