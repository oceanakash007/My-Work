"""Shared fixtures.

The built agent is session-scoped: building the index costs a few hundred
milliseconds and most tests only read from it. Tests that need different
components construct their own graph and say so.
"""

from __future__ import annotations

import pytest

from agentrag.service import AgentService
from agentrag.settings import Settings, build_settings


@pytest.fixture(scope="session")
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture(scope="session")
def agent(settings: Settings) -> AgentService:
    return AgentService.build(settings)
