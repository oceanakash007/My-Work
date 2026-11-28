"""Data contracts for the platform.

Two things in here are load-bearing for the whole design and worth reading
carefully before anything else:

`AccessScope` is the *only* representation of "who is asking". Every retrieval
path takes one, and there is no code path that retrieves without one. That is
deliberate: an optional tenant filter is a tenant filter that will eventually be
omitted.

`Chunk.acl` travels with the chunk into the vector store as indexed metadata,
not as an application-side afterthought. Filtering after retrieval is not access
control — it is a race between your filter and every future code path that
forgets to apply it.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- #
# Identity and access
# --------------------------------------------------------------------------- #


class Role(str, Enum):
    """Platform roles. Document ACLs reference these by value."""

    READER = "reader"
    ANALYST = "analyst"
    LEGAL = "legal"
    FINANCE = "finance"
    HR = "hr"
    TENANT_ADMIN = "tenant_admin"
    PLATFORM_ADMIN = "platform_admin"


#: Roles that may read any document *within their own tenant*. Note that
#: PLATFORM_ADMIN is NOT here: platform administration is an operational role,
#: not a data-access role, and a support engineer being able to read every
#: customer's documents is exactly the property regulators ask about.
TENANT_SUPERREADERS: frozenset[Role] = frozenset({Role.TENANT_ADMIN})


class AccessScope(BaseModel):
    """Who is asking, and what they may see. Required by every retrieval call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    principal: Annotated[str, Field(min_length=1, max_length=256)]
    roles: frozenset[Role] = frozenset()
    request_id: str = ""

    @field_validator("roles", mode="before")
    @classmethod
    def _coerce_roles(cls, v: Any) -> Any:
        if isinstance(v, (list, set, tuple, frozenset)):
            return frozenset(Role(r) if not isinstance(r, Role) else r for r in v)
        return v

    @property
    def is_tenant_superreader(self) -> bool:
        return bool(self.roles & TENANT_SUPERREADERS)

    def may_read(self, doc_tenant_id: str, doc_acl: frozenset[Role] | set[Role]) -> bool:
        """The single authoritative access decision in the platform.

        Tenant isolation is checked FIRST and is absolute: no role, including
        platform admin, crosses a tenant boundary through this method. A
        cross-tenant read is a different operation with a different audit trail,
        not a permission flag on a normal read.
        """
        if doc_tenant_id != self.tenant_id:
            return False
        if self.is_tenant_superreader:
            return True
        return bool(self.roles & frozenset(doc_acl))

    def redacted(self) -> dict[str, Any]:
        """Log-safe representation. The principal is hashed: audit records need
        to correlate a principal across requests without storing the identifier
        itself in every log line."""
        return {
            "tenant_id": self.tenant_id,
            "principal_hash": hashlib.sha256(self.principal.encode()).hexdigest()[:16],
            "roles": sorted(r.value for r in self.roles),
        }


# --------------------------------------------------------------------------- #
# Tenants
# --------------------------------------------------------------------------- #


class PiiAction(str, Enum):
    REDACT = "redact"  # replace with a type marker; irreversible
    TOKENIZE = "tokenize"  # replace with a stable surrogate; reversible by holder of the map
    ALLOW = "allow"  # leave in place


class TenantPolicy(BaseModel):
    """Per-tenant governance policy.

    Defaults are the strict ones. A tenant that needs SSNs in retrievable text
    has to say so explicitly in their policy, and that statement is the artefact
    a compliance reviewer asks to see.
    """

    model_config = ConfigDict(extra="forbid")

    pii_actions: dict[str, PiiAction] = Field(
        default_factory=lambda: {
            "email": PiiAction.TOKENIZE,
            "phone": PiiAction.REDACT,
            "ssn": PiiAction.REDACT,
            "credit_card": PiiAction.REDACT,
            "iban": PiiAction.REDACT,
            "mrn": PiiAction.REDACT,
            "person": PiiAction.ALLOW,
            "ip": PiiAction.REDACT,
            "api_key": PiiAction.REDACT,
        }
    )
    block_on_injection: bool = True
    #: Max tokens of context a single query may assemble. A cost guard, per tenant.
    max_context_tokens: int = Field(6000, ge=256, le=200_000)
    #: Hard monthly spend cap in USD. 0 disables the cap.
    monthly_budget_usd: float = Field(0.0, ge=0.0)
    allow_model_routing: bool = True
    cache_ttl_seconds: int = Field(900, ge=0)
    #: Retention for the tenant's audit records, in days. Regulated tenants
    #: typically need 7 years (2555).
    audit_retention_days: int = Field(2555, ge=1)

    def action_for(self, kind: str) -> PiiAction:
        return self.pii_actions.get(kind, PiiAction.REDACT)


class Tenant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=64)]
    name: str
    policy: TenantPolicy = Field(default_factory=TenantPolicy)
    created_at: datetime = Field(default_factory=_utcnow)
    active: bool = True


# --------------------------------------------------------------------------- #
# Documents and chunks
# --------------------------------------------------------------------------- #


class DocumentMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    tenant_id: str
    title: str = ""
    source_path: str = ""
    acl: frozenset[Role] = Field(default_factory=lambda: frozenset({Role.READER}))
    content_hash: str = ""
    n_chunks: int = 0
    classification: Literal["public", "internal", "confidential", "restricted"] = "internal"
    pii_found: dict[str, int] = Field(default_factory=dict)
    ingested_at: datetime = Field(default_factory=_utcnow)

    @field_validator("acl", mode="before")
    @classmethod
    def _coerce_acl(cls, v: Any) -> Any:
        if isinstance(v, (list, set, tuple, frozenset)):
            return frozenset(Role(r) if not isinstance(r, Role) else r for r in v)
        return v

    @model_validator(mode="after")
    def _acl_not_empty(self) -> DocumentMeta:
        if not self.acl:
            raise ValueError(
                "a document with an empty ACL is unreadable by everyone, which is "
                "almost always an ingestion bug rather than an intention"
            )
        return self


class Chunk(BaseModel):
    """A retrievable unit. Carries its own tenant and ACL so the store can
    filter on them without consulting the application."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    tenant_id: str
    acl: frozenset[Role]
    text: str
    chunk_index: int = Field(0, ge=0)
    page: int = Field(1, ge=1)
    content_hash: str = ""
    classification: str = "internal"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("acl", mode="before")
    @classmethod
    def _coerce_acl(cls, v: Any) -> Any:
        if isinstance(v, (list, set, tuple, frozenset)):
            return frozenset(Role(r) if not isinstance(r, Role) else r for r in v)
        return v

    @staticmethod
    def make_id(tenant_id: str, doc_id: str, index: int, content_hash: str) -> str:
        return f"{tenant_id}:{doc_id}:{index:05d}:{content_hash[:12]}"

    @property
    def token_estimate(self) -> int:
        return max(1, len(self.text) // 4)


class ScoredChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    score: float
    stage_scores: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Routing and cost
# --------------------------------------------------------------------------- #


class QueryComplexity(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class RoutingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complexity: QueryComplexity
    score: float
    tier: Literal["cheap", "capable"]
    model: str
    signals: dict[str, float] = Field(default_factory=dict)
    reason: str = ""
    overridden: bool = False
    estimated_cost_usd: float = 0.0
    #: What the capable model would have cost. `estimated_savings_usd` is the
    #: number the router exists to produce, so it is reported, not inferred.
    estimated_savings_usd: float = 0.0


# --------------------------------------------------------------------------- #
# Query and answer
# --------------------------------------------------------------------------- #


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    marker: int = Field(..., ge=1)
    chunk_id: str
    doc_id: str
    title: str = ""
    page: int = 1
    score: float = 0.0
    preview: str = ""


class AttributionReport(BaseModel):
    """Result of the post-generation check.

    An ACL pre-filter guarantees the model never *saw* an unauthorised chunk.
    It cannot guarantee the model did not assert something it was not given --
    from its pretraining, or by over-confident synthesis. This report is the
    second half of the control: it measures how much of the answer is traceable
    to authorised context, and flags what is not.
    """

    model_config = ConfigDict(extra="forbid")

    total_claims: int = 0
    attributed_claims: int = 0
    unattributed: list[str] = Field(default_factory=list)
    flagged: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def attribution_rate(self) -> float:
        """Serialised, not just computed.

        A plain `@property` is invisible to `model_dump_json`, so the number the
        whole governance story rests on would be absent from every API response
        and every audit export while still being available in Python. Anything a
        compliance reviewer needs must cross the wire.
        """
        return self.attributed_claims / self.total_claims if self.total_claims else 1.0


class QueryDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates_scanned: int = 0
    acl_filtered_out: int = 0
    returned: int = 0
    cache: Literal["miss", "hit", "stale", "disabled"] = "miss"
    routing: RoutingDecision | None = None
    llm_provider: str = ""
    degraded: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    text: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    tenant_id: str = ""
    request_id: str = ""
    diagnostics: QueryDiagnostics = Field(default_factory=QueryDiagnostics)
    attribution: AttributionReport = Field(default_factory=AttributionReport)
    usage: dict[str, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #


class AuditAction(str, Enum):
    DOCUMENT_INGESTED = "document.ingested"
    DOCUMENT_DELETED = "document.deleted"
    QUERY_RECEIVED = "query.received"
    QUERY_ANSWERED = "query.answered"
    QUERY_BLOCKED = "query.blocked"
    ACCESS_DENIED = "access.denied"
    TENANT_CREATED = "tenant.created"
    TENANT_OFFBOARDED = "tenant.offboarded"
    POLICY_CHANGED = "policy.changed"
    PII_DETECTED = "pii.detected"
    BUDGET_EXCEEDED = "budget.exceeded"
    CACHE_SERVED = "cache.served"


class AuditRecord(BaseModel):
    """One immutable entry in the hash-chained audit log.

    `prev_hash` + `entry_hash` form a chain: altering or removing any historical
    record breaks every hash after it. This is not a substitute for WORM storage
    -- someone with write access can still rewrite the whole file -- but it makes
    *selective* tampering detectable, which is the realistic threat and the one a
    compliance review actually probes.
    """

    model_config = ConfigDict(extra="forbid")

    seq: int = Field(..., ge=0)
    timestamp: datetime = Field(default_factory=_utcnow)
    action: AuditAction
    tenant_id: str
    principal_hash: str = ""
    request_id: str = ""
    #: Chunk ids that were retrieved, for "what did this user see" reviews.
    chunk_ids: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str = ""
    entry_hash: str = ""

    def compute_hash(self) -> str:
        payload = "|".join(
            [
                str(self.seq),
                self.timestamp.isoformat(),
                self.action.value,
                self.tenant_id,
                self.principal_hash,
                self.request_id,
                ",".join(sorted(self.chunk_ids)),
                ",".join(sorted(self.doc_ids)),
                repr(sorted(self.detail.items())),
                self.prev_hash,
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# API payloads
# --------------------------------------------------------------------------- #


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    acl: list[Role] = Field(default_factory=lambda: [Role.READER])
    classification: Literal["public", "internal", "confidential", "restricted"] = "internal"
    force: bool = False


class IngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    documents_indexed: int
    documents_skipped: int
    chunks_added: int
    pii_found: dict[str, int] = Field(default_factory=dict)
    duration_ms: float = 0.0


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, Field(min_length=1, max_length=4000)]
    top_k: int = Field(5, ge=1, le=25)
    force_tier: Literal["cheap", "capable"] | None = None
    bypass_cache: bool = False


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    version: str
    store_backend: str
    tenants: int
    chunks: int
    llm_chain: list[str]
    audit_chain_valid: bool
    detail: list[str] = Field(default_factory=list)
