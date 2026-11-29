"""JWT authentication: turning a bearer token into an AccessScope.

This is the platform's trust boundary. Everything downstream — the vector
store's pre-filter, the cache's bucket key, the audit record's tenant — reads
`tenant_id` and `roles` from the scope produced here. If this function is wrong,
every control below it is wrong, so it is deliberately strict and deliberately
boring.

What is validated, and why each one matters
-------------------------------------------
* **Algorithm allow-list.** `algorithms=[configured]` is passed explicitly. The
  classic JWT vulnerability is accepting the algorithm named *in the token*,
  which lets an attacker present `alg: none` or re-sign an RS256 token as HS256
  using the public key as the HMAC secret. PyJWT requires the list, and this
  code never derives it from the token.
* **Issuer and audience.** Without them, a token minted by a different service
  that happens to share the signing key is accepted here. In an enterprise with
  one identity provider issuing tokens for a dozen services, that is the normal
  case, not an exotic one.
* **Expiry, with bounded leeway.** 30 seconds of clock skew, not unlimited.
* **`tenant_id` must be present and well-formed.** A token without one is
  rejected rather than defaulting: a default tenant is a cross-tenant read
  waiting to happen.
* **Unknown roles are dropped, not rejected.** An identity provider adding a
  role this platform has never heard of should degrade to fewer permissions, not
  fail the request. Dropping is logged so the mismatch is visible.

What is deliberately NOT done here
----------------------------------
No role elevation, no "if the user is an admin, also grant X". The scope is a
faithful translation of the token. Every widening rule lives in `AccessScope.
may_read`, in one place, where it can be read and tested as a unit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import jwt

from ragplatform.logging_setup import get_logger
from ragplatform.models import AccessScope, Role
from ragplatform.settings import Settings
from ragplatform.telemetry import ACCESS_DENIED

log = get_logger(__name__)


class AuthError(Exception):
    """Authentication or authorisation failure. Carries a safe public reason.

    The public reason is deliberately coarse ("invalid token") while the log
    line carries the specific cause. Telling a caller *why* their token failed
    is an oracle for forging a better one.
    """

    def __init__(self, public_reason: str, detail: str = "") -> None:
        super().__init__(detail or public_reason)
        self.public_reason = public_reason
        self.detail = detail or public_reason


@dataclass
class TokenClaims:
    subject: str
    tenant_id: str
    roles: frozenset[Role]
    issued_at: int
    expires_at: int
    raw: dict[str, Any]


def _signing_material(settings: Settings) -> str:
    if settings.auth.jwt_algorithm == "RS256":
        if settings.jwt_public_key is None:
            raise AuthError(
                "server misconfigured",
                "RS256 configured but RAG_JWT_PUBLIC_KEY is unset",
            )
        return settings.jwt_public_key.get_secret_value()
    return settings.jwt_secret.get_secret_value()


def decode_token(token: str, settings: Settings) -> TokenClaims:
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            _signing_material(settings),
            # Explicit allow-list. Never read the algorithm from the token.
            algorithms=[settings.auth.jwt_algorithm],
            issuer=settings.auth.jwt_issuer,
            audience=settings.auth.jwt_audience,
            leeway=settings.auth.jwt_leeway_seconds,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("token expired", str(exc)) from exc
    except jwt.InvalidIssuerError as exc:
        raise AuthError("invalid token", f"issuer mismatch: {exc}") from exc
    except jwt.InvalidAudienceError as exc:
        raise AuthError("invalid token", f"audience mismatch: {exc}") from exc
    except jwt.MissingRequiredClaimError as exc:
        raise AuthError("invalid token", f"missing claim: {exc}") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthError("invalid token", str(exc)) from exc

    tenant_id = str(payload.get("tenant_id", "")).strip()
    if not tenant_id:
        raise AuthError("invalid token", "token carries no tenant_id claim")

    raw_roles = payload.get("roles", [])
    if isinstance(raw_roles, str):
        raw_roles = [r.strip() for r in raw_roles.split(",") if r.strip()]

    roles: set[Role] = set()
    unknown: list[str] = []
    for name in raw_roles:
        try:
            roles.add(Role(str(name)))
        except ValueError:
            unknown.append(str(name))
    if unknown:
        # Degrade to fewer permissions rather than failing: an IdP that adds a
        # role we do not model must not break every request for that user.
        log.warning("unknown_roles_dropped", roles=unknown, tenant_id=tenant_id)

    return TokenClaims(
        subject=str(payload["sub"]),
        tenant_id=tenant_id,
        roles=frozenset(roles),
        issued_at=int(payload["iat"]),
        expires_at=int(payload["exp"]),
        raw=payload,
    )


def scope_from_token(token: str, settings: Settings, request_id: str = "") -> AccessScope:
    claims = decode_token(token, settings)
    try:
        return AccessScope(
            tenant_id=claims.tenant_id,
            principal=claims.subject,
            roles=claims.roles,
            request_id=request_id,
        )
    except ValueError as exc:
        # A malformed tenant_id (wrong charset, too long) fails the model's own
        # validation. Treat it as an auth failure, not a 500.
        ACCESS_DENIED.labels(tenant=claims.tenant_id[:32], reason="malformed_tenant").inc()
        raise AuthError("invalid token", f"malformed tenant_id: {exc}") from exc


def mint_token(
    settings: Settings,
    subject: str,
    tenant_id: str,
    roles: list[Role] | set[Role] | frozenset[Role],
    ttl_seconds: int = 3600,
) -> str:
    """Mint a token. For local development, tests and the CLI only.

    A production platform does not issue its own access tokens — the identity
    provider does, and this service only verifies them. This helper exists so
    the quickstart and the test suite can run without standing up an IdP, and it
    refuses to run with the development signing key outside dev/test so it
    cannot quietly become the production path.
    """
    if settings.env in {"prod", "staging"} and settings.insecure_defaults():
        raise RuntimeError(
            "refusing to mint tokens in a non-development environment with the "
            "default signing key; tokens must come from your identity provider"
        )
    now = int(time.time())
    return jwt.encode(
        {
            "sub": subject,
            "tenant_id": tenant_id,
            "roles": sorted(r.value for r in roles),
            "iat": now,
            "exp": now + ttl_seconds,
            "iss": settings.auth.jwt_issuer,
            "aud": settings.auth.jwt_audience,
        },
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
