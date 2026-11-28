#!/usr/bin/env python3
"""Regenerate the committed example traces in `examples/traces/`.

The traces are committed because a reasoning trace is the artefact this
repository is really about, and a README that *describes* one is not the same
as a file a reader can open. They are regenerated rather than hand-edited, so
they cannot drift away from what the system actually does; CI re-runs this and
fails if the committed copies are stale.

Run: python scripts/record_examples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentrag.service import AgentService  # noqa: E402
from agentrag.settings import build_settings  # noqa: E402

CASES: list[tuple[str, str, str]] = [
    (
        "clean",
        "How long are security logs retained?",
        "The single-pass path: ISRET says retrieve, CRAG says CORRECT, one\n"
        "generation, ISSUP and ISUSE both accept. Five steps, no correction.",
    ),
    (
        "corrective",
        "how quickly must a breach be reported?",
        "The corrective path: the first retrieval finds the contract's breach\n"
        "clause rather than the security policy's incident-response section,\n"
        "CRAG grades it AMBIGUOUS, and two rewrites later the right section is\n"
        "in hand. Eleven steps, three retrievals, two rewrites.",
    ),
    (
        "multi-step",
        "Retrieve last quarter's revenue figures and calculate the QoQ growth rate",
        "Retrieval feeding a tool: the figures come from the retrieved reports\n"
        "and the arithmetic from the calculator, so the number in the answer is\n"
        "computed rather than recalled.",
    ),
    (
        "abstain",
        "What is the capital of Mongolia?",
        "Failing closed: CRAG grades the retrieval INCORRECT, the web fallback\n"
        "returns nothing because no provider is configured, and the agent says\n"
        "it does not know instead of answering from parametric memory.",
    ),
]


def main() -> int:
    settings = build_settings("test")
    service = AgentService.build(settings)
    out = REPO / "examples" / "traces"
    out.mkdir(parents=True, exist_ok=True)

    for name, question, description in CASES:
        answer, trace = service.ask(question)
        header = [
            f"# {name}",
            "",
            description,
            "",
            f"question: {question}",
            f"answer:   {answer.answer}",
            f"stop:     {answer.stop_reason.value}"
            + (f" (degraded: {answer.degraded_reason})" if answer.degraded else ""),
            "",
            "-" * 78,
            "",
        ]
        (out / f"{name}.txt").write_text("\n".join(header) + trace.render() + "\n", encoding="utf-8")
        # The JSON is what `ar trace` and GET /trace/{id} return; committing it
        # next to the rendering means the documented shape is the real shape.
        (out / f"{name}.json").write_text(json.dumps(trace.dump(), indent=2, default=str) + "\n", encoding="utf-8")
        print(f"wrote examples/traces/{name}.txt and .json ({trace.usage.steps} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
