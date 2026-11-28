"""The control flow, tested as control flow.

The conditional edges are the product. They are pure functions of state, which
is the whole reason for putting them in `nodes.py` as free functions rather
than burying them in lambdas inside `graph.py`: each routing decision can be
driven directly, with a hand-built state, and asserted — including the
decisions that only happen after two failures and a web search, which would
take a contrived corpus to provoke end to end.

There is also a test that the diagram in `docs/ARCHITECTURE.md` still matches
the compiled graph. Documentation drift, made into a build failure.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from lcagent.agent.nodes import (
    contextualise,
    render_context,
    route_after_answer_grading,
    route_after_grading,
    route_after_tools,
)
from lcagent.agent.state import AgentState, new_state
from lcagent.llm.deterministic import is_pure_arithmetic
from lcagent.settings import REPO_ROOT, Settings, build_settings


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


def state(**kwargs: object) -> AgentState:
    base = new_state("What does retention cost?")
    base.update(kwargs)  # type: ignore[typeddict-item]
    return base


DOC = Document(page_content="Retention is billed at $0.03 per GB per month.", metadata={"citation": "[pricing]"})


# -- after grading the documents (CRAG) ------------------------------------------- #


def test_relevant_documents_go_straight_to_generation(settings: Settings) -> None:
    assert route_after_grading(state(documents=[DOC]), settings) == "generate"


def test_one_good_document_is_enough(settings: Settings) -> None:
    """The fraction rule punished precise retrieval, so the rule is a count.

    With `top_k=5` and one perfect document the relevant *fraction* is 0.2,
    below any sensible floor — so the graph used to rewrite a query that had
    just worked, twice, and then leave the corpus.
    """
    precise = state(documents=[DOC], relevant_fraction=0.2)
    assert route_after_grading(precise, settings) == "generate"


def test_no_relevant_documents_rewrites_the_query(settings: Settings) -> None:
    assert route_after_grading(state(documents=[], rewrites=0), settings) == "rewrite_query"


def test_rewriting_is_bounded(settings: Settings) -> None:
    """The loop must end without the model's cooperation."""
    exhausted = state(documents=[], rewrites=settings.agent.max_rewrites)
    assert route_after_grading(exhausted, settings) == "web_search"


def test_after_the_web_has_been_tried_it_generates_anyway(settings: Settings) -> None:
    """Which produces a refusal, rather than looping."""
    spent = state(documents=[], rewrites=settings.agent.max_rewrites, used_web=True)
    assert route_after_grading(spent, settings) == "generate"


def test_the_web_fallback_can_be_turned_off(settings: Settings) -> None:
    settings.agent.web_search_fallback = False
    spent = state(documents=[], rewrites=settings.agent.max_rewrites)
    assert route_after_grading(spent, settings) == "generate"


# -- after grading the answer (Self-RAG) ------------------------------------------- #


def test_a_grounded_on_topic_answer_finishes(settings: Settings) -> None:
    good = state(groundedness=1.0, addresses_question=True, generations=1)
    assert route_after_answer_grading(good, settings) == "finish"


def test_an_ungrounded_answer_is_regenerated_once(settings: Settings) -> None:
    weak = state(groundedness=0.2, addresses_question=True, generations=1)
    assert route_after_answer_grading(weak, settings) == "generate"


def test_regeneration_is_bounded(settings: Settings) -> None:
    spent = state(groundedness=0.2, addresses_question=True, generations=settings.agent.max_generations)
    assert route_after_answer_grading(spent, settings) == "finish"


def test_a_grounded_but_off_topic_answer_leaves_the_corpus(settings: Settings) -> None:
    """The distinction that makes this two edges instead of one.

    An answer that is perfectly grounded in the wrong documents cannot be
    fixed by generating again from those same documents. The context is the
    problem, so the correction has to change the context.
    """
    off_topic = state(groundedness=1.0, addresses_question=False, generations=1)
    assert route_after_answer_grading(off_topic, settings) == "web_search"


def test_off_topic_after_the_web_just_finishes(settings: Settings) -> None:
    off_topic = state(groundedness=1.0, addresses_question=False, generations=1, used_web=True)
    assert route_after_answer_grading(off_topic, settings) == "finish"


# -- after the tools ---------------------------------------------------------------- #


def test_a_pure_sum_skips_retrieval() -> None:
    assert route_after_tools(state(arithmetic_only=True)) == "generate"


def test_everything_else_retrieves() -> None:
    assert route_after_tools(state(arithmetic_only=False)) == "retrieve"


def test_a_premature_web_call_does_not_skip_the_corpus() -> None:
    """A model may call the web tool early. It must not bypass retrieval.

    The corpus is authoritative and free; the web is neither. Leaving the
    corpus is the graph's decision, taken on an edge after grading, not a
    consequence of which tool the model happened to reach for first.
    """
    assert route_after_tools(state(used_web=True, documents=[])) == "retrieve"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is 4500 * 0.18?", True),
        ("4500*0.18", True),
        ("how much is 22000 * 0.11", True),
        ("What is the ingest rate per GB?", False),
        ("If we ingest 4500 GB what is the bill?", False),
        ("", False),
    ],
)
def test_pure_arithmetic_detection(question: str, expected: bool) -> None:
    assert is_pure_arithmetic(question) is expected


# -- context rendering and follow-ups ------------------------------------------------ #


def test_the_heading_prefix_is_not_repeated_in_the_context() -> None:
    """It is there for the embedder, not for the generator."""
    document = Document(
        page_content="Meridian Platform Pricing > Retention pricing\n\nRetention is billed at $0.03.",
        metadata={
            "citation": "[pricing > Retention pricing]",
            "heading": "Meridian Platform Pricing > Retention pricing",
        },
    )
    rendered = render_context([document])
    assert rendered == "[pricing > Retention pricing] Retention is billed at $0.03."


def test_a_follow_up_carries_the_previous_subject() -> None:
    messages = [
        HumanMessage(content="How long is the audit index retained?"),
        AIMessage(content="395 days."),
        HumanMessage(content="Can an account administrator delete it?"),
    ]
    resolved = contextualise("Can an account administrator delete it?", messages, is_first_attempt=True)
    assert "audit" in resolved and "index" in resolved
    assert resolved.startswith("Can an account administrator delete it?")


def test_a_self_contained_question_is_left_alone() -> None:
    messages = [HumanMessage(content="How long is the audit index retained?"), AIMessage(content="395 days.")]
    question = "What is the Standard tier ingest rate per GB?"
    assert contextualise(question, messages, is_first_attempt=True) == question


def test_a_rewritten_query_is_not_also_contextualised() -> None:
    """Two query transformations stacking would drift away from both."""
    messages = [HumanMessage(content="How long is the audit index retained?"), AIMessage(content="395 days.")]
    query = "delete it retention policy"
    assert contextualise(query, messages, is_first_attempt=False) == query


# -- the compiled graph ---------------------------------------------------------------- #


def test_the_graph_has_the_edges_the_architecture_doc_draws() -> None:
    """The diagram in the docs is generated from this. Drift fails the build."""
    from lcagent.service import AgentService  # noqa: PLC0415

    service = AgentService(build_settings("test"))
    drawn = service.mermaid()

    for edge in (
        "__start__ --> call_tools",
        "retrieve --> grade_documents",
        "rewrite_query --> retrieve",
        "web_search --> generate",
        "generate --> grade_answer",
        "finish --> __end__",
    ):
        assert edge in drawn, f"the compiled graph no longer has: {edge}"

    architecture = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    if "```mermaid" in architecture:
        for node in ("call_tools", "grade_documents", "rewrite_query", "web_search", "grade_answer"):
            assert node in architecture, f"docs/ARCHITECTURE.md no longer mentions the node {node}"


def test_every_loop_in_the_graph_is_bounded(settings: Settings) -> None:
    """Belt and braces: the counters, and LangGraph's own recursion limit.

    An agent whose termination depends on a model choosing to stop will not
    stop on the one question a week that nothing answers.
    """
    assert settings.agent.max_rewrites >= 0
    assert settings.agent.max_generations >= 1
    assert settings.agent.recursion_limit >= 5
    # The worst path: rewrite the maximum number of times, search the web,
    # regenerate the maximum number of times. Each is one node visit plus its
    # grading, and the total must fit inside the recursion limit with room to
    # spare -- if it does not, the limit fires first and the user gets an
    # exception instead of a refusal.
    worst = 1 + (settings.agent.max_rewrites + 1) * 2 + 1 + settings.agent.max_generations * 2 + 1
    assert worst < settings.agent.recursion_limit


def test_the_graph_file_lists_the_nodes_it_compiles() -> None:
    """A cheap guard against a node added to the file and never wired in."""
    source = Path(REPO_ROOT / "src" / "lcagent" / "agent" / "graph.py").read_text(encoding="utf-8")
    for node in (
        "call_tools",
        "retrieve",
        "grade_documents",
        "rewrite_query",
        "web_search",
        "generate",
        "grade_answer",
        "finish",
    ):
        assert f'add_node("{node}"' in source
