"""The graph's state, typed.

LangGraph's `StateGraph` is parameterised by a state type and every node
returns a partial update of it. Typing that state is not a formality: it is the
difference between a graph whose nodes agree on what exists and one where a
typo in a returned key silently does nothing, which is the single most common
LangGraph bug and produces no error at all.

`messages` uses `add_messages` so that returning a message *appends* rather
than replaces — the reducer is part of the contract, not an implementation
detail, and getting it wrong is how conversation history vanishes on the second
turn.

Everything else replaces, which is what you want for a working set: `documents`
is "the documents this attempt is working from", not a growing pile across
attempts.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Route = Literal[
    "answer_directly",
    "retrieve",
    "generate",
    "rewrite",
    "web_search",
    "tools",
    "regenerate",
    "give_up",
    "end",
]


class AgentState(TypedDict, total=False):
    """What flows between nodes.

    `total=False` because every node returns a *partial* update. A TypedDict
    that required every key would force each node to restate the whole state,
    which is how one node quietly reverts another's work.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    search_query: str
    documents: list[Document]
    graded: list[dict[str, object]]
    relevant_fraction: float
    answer: str
    groundedness: float
    addresses_question: bool
    unsupported: list[str]
    rewrites: int
    generations: int
    tool_calls: int
    used_web: bool
    arithmetic_only: bool
    route: str
    trail: list[str]
    citations: list[str]
    outcome: str


class Turn(BaseModel):
    """One completed turn, as the API and the eval both consume it."""

    question: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    groundedness: float = 0.0
    relevant_fraction: float = 0.0
    rewrites: int = 0
    generations: int = 1
    used_web: bool = False
    tools_used: list[str] = Field(default_factory=list)
    trail: list[str] = Field(default_factory=list)
    outcome: Literal["answered", "corrected", "refused", "web_assisted"] = "answered"
    thread_id: str = ""
    seconds: float = 0.0


def new_state(question: str) -> AgentState:
    return AgentState(
        question=question,
        search_query=question,
        documents=[],
        graded=[],
        relevant_fraction=0.0,
        answer="",
        groundedness=0.0,
        unsupported=[],
        rewrites=0,
        generations=0,
        tool_calls=0,
        used_web=False,
        trail=[],
        citations=[],
        outcome="answered",
    )
