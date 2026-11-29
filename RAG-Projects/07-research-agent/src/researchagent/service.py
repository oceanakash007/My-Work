"""The service: plan, optionally get it approved, research, report, gate.

Everything above this line is a component with one job. This is the only place
that knows the order they go in, which is what lets the CLI, the HTTP API and
the eval harness run *the same pipeline* instead of three similar ones that
drift apart.

Two decisions are made here rather than in a component.

**The human checkpoint.** When `plan.require_approval` is on — it is, in `prod`
— research refuses to start on an unapproved plan and raises
`ApprovalRequired`. The plan is cheap and the research is not, so this is the
one place where stopping to ask a person is worth the latency. The approval
records *who*, and any later edit to the plan clears it (`planner.revise`),
because a signature that survives an edit is not a signature.

**The gate is not advisory.** A report that fails `report/checks.py` is
returned with its failure attached and is reported as failed by every caller.
Publishing a report whose citations do not resolve, with a warning in the logs,
is how a system ends up trusted for exactly as long as it takes someone to
check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from researchagent.chat import build_chat_model
from researchagent.consensus import ConsensusBuilder
from researchagent.critic import build_critic
from researchagent.library.loader import LibraryError
from researchagent.logging_setup import configure_logging, get_logger
from researchagent.loop import Budget, ResearchLoop, RunResult
from researchagent.models import Report, ResearchPlan
from researchagent.planner import approve, build_planner
from researchagent.report.checks import ReportCheck, check
from researchagent.report.render import render_markdown
from researchagent.report.schema import build_report
from researchagent.settings import REPO_ROOT, Settings, build_settings
from researchagent.sources import Fetcher, build_connectors
from researchagent.sources.base import SourceRegistry
from researchagent.telemetry import RUN_SECONDS, RUNS, configure_tracing

log = get_logger(__name__)


class ApprovalRequired(RuntimeError):
    """The plan needs a human signature before the budget is spent."""

    def __init__(self, plan: ResearchPlan) -> None:
        super().__init__(
            f"plan {plan.plan_id} needs approval before research can start "
            f"({plan.size} sub-questions). Approve it with `ra approve`, or set plan.require_approval=false."
        )
        self.plan = plan


@dataclass
class Outcome:
    """A finished run: the report, its rendering, and whether it passed."""

    report: Report
    markdown: str
    verdict: ReportCheck
    run: RunResult

    def ok(self, settings: Settings) -> bool:
        return self.verdict.ok(settings)


class ResearchService:
    """One pipeline, used by the CLI, the API and the eval."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chat = build_chat_model(settings)
        self._fetcher = Fetcher(settings)
        try:
            self.connectors = build_connectors(settings, self._fetcher)
        except LibraryError as exc:
            # The container-built-from-a-wheel case. Without this the run
            # reports zero sources and exits successfully, which looks like
            # "the question has no answer" rather than "the data is missing".
            raise RuntimeError(
                f"{exc}\n\nRA_REPO_ROOT is currently {REPO_ROOT}. Set it to the repository checkout, "
                "or mount the data directory into the image."
            ) from exc
        self.planner = build_planner(settings, self._chat)
        self.critic = build_critic(settings, self._chat)
        self.consensus = ConsensusBuilder(settings)

    @classmethod
    def build(cls, env: str | None = None, **overrides: object) -> ResearchService:
        settings = build_settings(env, **overrides)
        configure_logging(settings.observability.log_level, settings.observability.log_json)
        configure_tracing(
            settings.observability.service_name,
            settings.observability.trace_exporter,
            settings.observability.otlp_endpoint,
        )
        return cls(settings)

    def close(self) -> None:
        self._fetcher.close()

    # -- the pipeline ------------------------------------------------------- #

    def plan(self, question: str) -> ResearchPlan:
        if not question.strip():
            raise ValueError("a research question is required")
        plan = self.planner.plan(question)
        log.info("planned", plan=plan.plan_id, sub_questions=plan.size, planner=self.planner.name)
        return plan

    def research(self, question: str | ResearchPlan, *, approver: str = "") -> Outcome:
        plan = question if isinstance(question, ResearchPlan) else self.plan(question)
        if approver:
            approve(plan, approver)
        if self.settings.plan.require_approval and not plan.approved:
            raise ApprovalRequired(plan)

        budget = Budget(self.settings)
        loop = ResearchLoop(
            self.settings,
            self.connectors,
            self.critic,
            registry=SourceRegistry(),
            consensus=self.consensus,
            chat=self._chat,
        )
        result = loop.run(plan, budget)
        report = build_report(result, self.settings)
        markdown = render_markdown(report, self.settings)
        verdict = check(report, markdown, result.documents, self.settings)

        RUN_SECONDS.observe(result.usage.seconds)
        RUNS.labels(
            outcome="passed" if verdict.ok(self.settings) else "failed", stop_reason=result.stop_reason.value
        ).inc()
        if not verdict.ok(self.settings):
            log.error("report_failed_gate", report=report.report_id, problems=verdict.problems)

        outcome = Outcome(report=report, markdown=markdown, verdict=verdict, run=result)
        self._persist(outcome)
        return outcome

    # -- operations --------------------------------------------------------- #

    def _persist(self, outcome: Outcome) -> None:
        if not self.settings.observability.persist_runs:
            return
        directory = self.settings.resolved_path(self.settings.observability.run_dir)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            payload = {
                "report": outcome.report.dump(),
                "markdown": outcome.markdown,
                "check": {
                    "citation_integrity": outcome.verdict.citation_integrity,
                    "claim_grounding": outcome.verdict.claim_grounding,
                    "problems": outcome.verdict.problems,
                },
                "steps": [step.dump() for step in outcome.run.steps],
            }
            (directory / f"{outcome.report.report_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            # Losing the audit copy must not lose the report.
            log.warning("run_not_persisted", error=str(exc)[:200])

    def status(self) -> dict[str, object]:
        library = self.settings.resolved_path(self.settings.search.library_dir)
        runs = self.settings.resolved_path(self.settings.observability.run_dir)
        return {
            "env": self.settings.env,
            "planner": self.planner.name,
            "critic": self.critic.name,
            "claims": self.settings.claims.provider,
            "llm": self.settings.llm.provider,
            "connectors": {kind.value: connector.name for kind, connector in self.connectors.items()},
            "library": str(library),
            "library_sources": len(list(library.glob("*.md"))) if library.is_dir() else 0,
            "runs_stored": len(list(runs.glob("*.json"))) if runs.is_dir() else 0,
            "fetcher_degraded": self._fetcher.degraded,
            "budget": self.settings.budget.model_dump(),
        }

    def health(self) -> list[str]:
        """Everything that would make this deployment unsafe or broken."""
        problems = list(self.settings.insecure_defaults())
        library = self.settings.resolved_path(self.settings.search.library_dir)
        if self.settings.search.web_provider == "library" and not library.is_dir():
            problems.append(f"search.web_provider=library but {library} does not exist")
        golden = self.settings.resolved_path(self.settings.eval.golden_path)
        if not golden.is_file():
            problems.append(f"eval golden set missing at {golden}")
        return problems

    def stored_runs(self) -> list[Path]:
        directory = self.settings.resolved_path(self.settings.observability.run_dir)
        return sorted(directory.glob("*.json")) if directory.is_dir() else []
