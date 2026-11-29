"""The tool protocol, the registry, and the invariants every tool obeys.

Four rules, each of which exists because breaking it is a way an agent
silently goes wrong:

1. **A tool never raises into the graph.** Every failure becomes a `ToolCall`
   with `ok=False` and an error string. An exception escaping a tool takes
   down a request that the agent could have finished by other means, and it
   erases the trace of everything that came before it.
2. **A tool is bounded in time.** Every call runs under the configured
   timeout. A tool without one hands the wall-clock budget to whatever is on
   the other end of the socket.
3. **Every call is recorded with its arguments and its result**, in the
   trace, before the graph acts on it. "Why did the agent think revenue was
   4.2M?" is answerable only if the tool's exact output was kept.
4. **A tool declares its schema.** The agent chooses tools from the registry
   by name and argument shape; a tool whose arguments are implied by prose is
   a tool the agent will eventually call wrongly.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from agentrag.logging_setup import get_logger
from agentrag.models import ToolCall
from agentrag.telemetry import TOOL_CALLS, TOOL_LATENCY

log = get_logger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arguments: dict[str, str]  # name -> description
    required: tuple[str, ...] = ()
    # Whether results are attributable to the internal corpus. Web results are
    # not, and the answer must say so.
    external: bool = False


@runtime_checkable
class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    def run(self, **kwargs: Any) -> str:
        """Return a human-readable result, or raise. The registry catches."""
        ...


@dataclass
class ToolRegistry:
    """The tools the agent may call, with timeout and recording applied once.

    Adding a tool is adding an entry here; nothing in the graph changes. That
    is the point of the registry, and `docs/OPERATIONS.md` documents the
    procedure and what to check afterwards.
    """

    timeout_seconds: float = 5.0
    _tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        name = tool.spec.name
        if name in self._tools:
            raise ValueError(f"tool {name!r} is already registered")
        self._tools[name] = tool

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def describe(self) -> str:
        lines = []
        for spec in self.specs():
            args = ", ".join(f"{k}: {v}" for k, v in spec.arguments.items())
            lines.append(f"- {spec.name}({args}) — {spec.description}")
        return "\n".join(lines)

    def call(self, name: str, **kwargs: Any) -> ToolCall:
        """Run a tool. Always returns a ToolCall; never raises."""
        started = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return ToolCall(tool=name, arguments=kwargs, ok=False, error=f"no such tool: {name!r}")

        missing = [a for a in tool.spec.required if a not in kwargs]
        if missing:
            return ToolCall(tool=name, arguments=kwargs, ok=False, error=f"missing required argument(s): {missing}")

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(lambda: tool.run(**kwargs))
                try:
                    result = future.result(timeout=self.timeout_seconds)
                except FutureTimeout:
                    # The worker thread may still be running; the call is
                    # abandoned, not cancelled. That is why tools must not
                    # mutate shared state -- OPERATIONS.md says so explicitly.
                    seconds = time.perf_counter() - started
                    TOOL_CALLS.labels(tool=name, outcome="timeout").inc()
                    log.warning("tool_timeout", tool=name, seconds=round(seconds, 3))
                    return ToolCall(
                        tool=name,
                        arguments=kwargs,
                        ok=False,
                        error=f"timed out after {self.timeout_seconds}s",
                        seconds=round(seconds, 4),
                    )
        except Exception as exc:
            seconds = time.perf_counter() - started
            TOOL_CALLS.labels(tool=name, outcome="error").inc()
            log.warning("tool_failed", tool=name, error=str(exc)[:200])
            return ToolCall(
                tool=name,
                arguments=kwargs,
                ok=False,
                error=f"{type(exc).__name__}: {exc}"[:400],
                seconds=round(seconds, 4),
            )

        seconds = time.perf_counter() - started
        TOOL_CALLS.labels(tool=name, outcome="ok").inc()
        TOOL_LATENCY.labels(tool=name).observe(seconds)
        return ToolCall(tool=name, arguments=kwargs, ok=True, result=str(result), seconds=round(seconds, 4))
