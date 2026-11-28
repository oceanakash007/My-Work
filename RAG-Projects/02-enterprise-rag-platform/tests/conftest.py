"""Shared fixtures. Everything offline, deterministic, and per-test isolated."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

os.environ.setdefault("RAG_ENV", "test")

from ragplatform.models import AccessScope, Role
from ragplatform.resilience import reset_all_breakers
from ragplatform.service import PlatformService
from ragplatform.settings import REPO_ROOT, Settings, build_settings

DATA_DIR = REPO_ROOT / "data"


@pytest.fixture(autouse=True)
def _clean_breakers() -> Iterator[None]:
    reset_all_breakers()
    yield
    reset_all_breakers()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return build_settings(
        "test",
        store={"path": str(tmp_path / "store" / "chunks.sqlite3")},
        tenants_path=str(tmp_path / "tenants.json"),
        governance={"audit_path": str(tmp_path / "audit" / "audit.jsonl"), "audit_fsync": False},
    )


@pytest.fixture
def service(settings: Settings) -> Iterator[PlatformService]:
    svc = PlatformService(settings)
    try:
        yield svc
    finally:
        svc.close()


def scope(tenant: str, *roles: Role, principal: str | None = None) -> AccessScope:
    return AccessScope(
        tenant_id=tenant,
        principal=principal or f"user@{tenant}.example",
        roles=frozenset(roles),
        request_id="test-request",
    )


@pytest.fixture
def acme_admin() -> AccessScope:
    return scope("acme", Role.TENANT_ADMIN, principal="admin@acme.example")


@pytest.fixture
def globex_admin() -> AccessScope:
    return scope("globex", Role.TENANT_ADMIN, principal="admin@globex.example")


@pytest.fixture
def loaded(
    service: PlatformService, acme_admin: AccessScope, globex_admin: AccessScope
) -> PlatformService:
    """Two tenants with deliberately parallel corpora and per-document ACLs.

    Both tenants have a `hr-handbook.md` and a `compensation.md` answering the
    same questions with different numbers, so any cross-tenant leak shows up as
    the wrong number rather than as a subtle ranking change.
    """
    service.tenants.create("acme", "Acme Robotics", scope=acme_admin)
    service.tenants.create("globex", "Globex Industrial", scope=globex_admin)

    service.ingest(acme_admin, "acme/hr-handbook.md", acl={Role.READER})
    service.ingest(acme_admin, "acme/security-standard.md", acl={Role.READER})
    service.ingest(acme_admin, "acme/compensation.md", acl={Role.HR}, classification="restricted")
    service.ingest(
        acme_admin, "acme/vendor-msa.md", acl={Role.LEGAL}, classification="confidential"
    )
    service.ingest(globex_admin, "globex/hr-handbook.md", acl={Role.READER})
    service.ingest(
        globex_admin, "globex/compensation.md", acl={Role.HR}, classification="restricted"
    )
    return service
