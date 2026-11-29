"""The tenant registry: who exists, what their policy is, and how that changes.

Design decision worth stating: **every policy change is audited, and changing a
policy invalidates that tenant's cache.** Both follow from the same observation
— policy affects the answer. A tenant that switches `ssn` from `redact` to
`tokenize` gets different indexed text and different answers, and a cached
answer produced under the old policy is now wrong. A reviewer asking "when did
this tenant start allowing X" needs a record, not a file mtime.

Storage is a single JSON file. That is deliberate for a reference
implementation: tenant records are small, few, and read on every request, so the
whole registry lives in memory with a file as the durable copy. A deployment
with thousands of tenants moves this behind a database; the interface —
`get`, `create`, `update_policy`, `offboard` — is the seam.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragplatform.logging_setup import get_logger
from ragplatform.models import AccessScope, AuditAction, PiiAction, Tenant, TenantPolicy

log = get_logger(__name__)


class UnknownTenantError(KeyError):
    """The tenant does not exist, or has been offboarded.

    Raised rather than returning None so that no code path can accidentally
    continue with a null tenant and fall back to a default policy -- which would
    silently apply the platform's permissive defaults to a tenant that had
    stricter ones.
    """


class TenantRegistry:
    def __init__(self, path: Path, audit: Any | None = None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._audit = audit
        self._lock = threading.RLock()
        self._tenants: dict[str, Tenant] = {}
        self._load()

    # ------------------------------------------------------------------ #

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"tenant registry at {self.path} is corrupt: {exc}. "
                "Restore from backup rather than starting with an empty registry — "
                "an empty registry means every request is rejected, which is the "
                "correct failure but needs a human decision."
            ) from exc
        self._tenants = {
            tid: Tenant.model_validate(record) for tid, record in payload.get("tenants", {}).items()
        }
        log.info("tenant_registry_loaded", tenants=len(self._tenants))

    def _persist(self) -> None:
        payload = {
            "updated_at": datetime.now(UTC).isoformat(),
            "tenants": {tid: json.loads(t.model_dump_json()) for tid, t in self._tenants.items()},
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)  # atomic; a crash mid-write never truncates the registry

    # ------------------------------------------------------------------ #

    def get(self, tenant_id: str) -> Tenant:
        with self._lock:
            tenant = self._tenants.get(tenant_id)
        if tenant is None or not tenant.active:
            raise UnknownTenantError(tenant_id)
        return tenant

    def policy(self, tenant_id: str) -> TenantPolicy:
        return self.get(tenant_id).policy

    def exists(self, tenant_id: str) -> bool:
        with self._lock:
            tenant = self._tenants.get(tenant_id)
        return tenant is not None and tenant.active

    def list(self, include_inactive: bool = False) -> list[Tenant]:
        with self._lock:
            return [t for t in self._tenants.values() if include_inactive or t.active]

    # ------------------------------------------------------------------ #

    def create(
        self,
        tenant_id: str,
        name: str,
        policy: TenantPolicy | None = None,
        scope: AccessScope | None = None,
    ) -> Tenant:
        with self._lock:
            if tenant_id in self._tenants and self._tenants[tenant_id].active:
                raise ValueError(f"tenant {tenant_id!r} already exists")
            tenant = Tenant(tenant_id=tenant_id, name=name, policy=policy or TenantPolicy())
            self._tenants[tenant_id] = tenant
            self._persist()

        self._record(
            AuditAction.TENANT_CREATED,
            tenant_id,
            scope,
            {"name": name, "policy": json.loads(tenant.policy.model_dump_json())},
        )
        log.info("tenant_created", tenant_id=tenant_id, name=name)
        return tenant

    def update_policy(
        self, tenant_id: str, changes: dict[str, Any], scope: AccessScope | None = None
    ) -> Tenant:
        """Apply a partial policy update, auditing the before/after.

        The audit detail carries both states. "The policy was changed on the
        14th" is not an answer to a compliance question; "it changed from redact
        to tokenize for SSNs on the 14th, by this principal" is.
        """
        with self._lock:
            tenant = self.get(tenant_id)
            before = json.loads(tenant.policy.model_dump_json())

            merged = {**before}
            for key, value in changes.items():
                if key == "pii_actions" and isinstance(value, dict):
                    actions = {**merged.get("pii_actions", {})}
                    actions.update(
                        {k: (v.value if isinstance(v, PiiAction) else v) for k, v in value.items()}
                    )
                    merged["pii_actions"] = actions
                else:
                    merged[key] = value

            updated = Tenant(
                tenant_id=tenant.tenant_id,
                name=tenant.name,
                policy=TenantPolicy.model_validate(merged),
                created_at=tenant.created_at,
                active=tenant.active,
            )
            self._tenants[tenant_id] = updated
            self._persist()

        after = json.loads(updated.policy.model_dump_json())
        diff = {
            k: {"from": before.get(k), "to": after[k]} for k in after if before.get(k) != after[k]
        }
        self._record(AuditAction.POLICY_CHANGED, tenant_id, scope, {"changes": diff})
        log.info("tenant_policy_changed", tenant_id=tenant_id, changed=sorted(diff))
        return updated

    def offboard(self, tenant_id: str, scope: AccessScope | None = None) -> Tenant:
        """Mark a tenant inactive.

        Deliberately does not delete the record. Offboarding a customer does not
        end the retention obligation on their audit trail, and an audit record
        referencing a tenant_id that no longer exists anywhere is unreviewable.
        Data deletion is a separate, explicit operation (`PlatformService.
        offboard_tenant`) that removes chunks while keeping the tenant row.
        """
        with self._lock:
            tenant = self.get(tenant_id)
            updated = tenant.model_copy(update={"active": False})
            self._tenants[tenant_id] = updated
            self._persist()

        self._record(AuditAction.TENANT_OFFBOARDED, tenant_id, scope, {})
        log.info("tenant_offboarded", tenant_id=tenant_id)
        return updated

    # ------------------------------------------------------------------ #

    def _record(
        self,
        action: AuditAction,
        tenant_id: str,
        scope: AccessScope | None,
        detail: dict[str, Any],
    ) -> None:
        if self._audit is None:
            return
        self._audit.record(action, tenant_id, scope=scope, detail=detail)
