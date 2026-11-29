"""JWT bearer authentication and per-principal rate limiting.

Verification is strict on purpose:

* the algorithm comes from configuration, never from the token's own header —
  accepting the header's `alg` is how `alg: none` and the HMAC/RSA confusion
  attack work;
* `aud` and (when configured) `iss` are verified, so a token minted for a
  different service in the same estate is not accepted here;
* expiry is required. A token without `exp` is rejected rather than treated as
  eternal.

Rate limiting is keyed on the authenticated subject when there is one and on
the client address otherwise. The limiter is in-process; `docs/OPERATIONS.md`
covers what that means behind more than one replica.

The webhook is deliberately **not** authenticated by this module. It is a
different trust boundary: the caller is a third-party system holding a shared
secret, not a user holding a token, and it is verified by an HMAC over the
request body (see `researchagent/ingest/sources/webhook.py`). Using a bearer token
there would mean a leaked token grants write access to the search index with no
integrity check on what was written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from researchagent.logging_setup import get_logger
from researchagent.rate_limit import SlidingWindowRateLimiter
from researchagent.settings import Settings

log = get_logger(__name__)

bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Principal:
    subject: str
    scopes: frozenset[str]
    authenticated: bool

    def require(self, scope: str) -> None:
        if self.authenticated and scope not in self.scopes:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail=f"missing scope: {scope}")


def _decode(token: str, settings: Settings) -> dict[str, Any]:
    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=settings.auth.jwt_algorithms,
            audience=settings.auth.jwt_audience,
            issuer=settings.auth.jwt_issuer or None,
            # `exp` is required rather than merely verified: a token without one
            # is rejected instead of being treated as eternal.
            options={"require": ["exp", "sub"], "verify_aud": True},
        )
        return claims
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="token expired") from exc
    except jwt.InvalidTokenError as exc:
        # The reason is logged, not returned: "wrong audience" tells an
        # attacker what to fix.
        log.warning("jwt_rejected", error=str(exc)[:200])
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid token") from exc


def principal_from(request: Request, credentials: HTTPAuthorizationCredentials | None, settings: Settings) -> Principal:
    if credentials is None or not credentials.credentials:
        if settings.auth.require_auth:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail="authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        client = request.client.host if request.client else "anonymous"
        return Principal(subject=f"anon:{client}", scopes=frozenset(), authenticated=False)

    claims = _decode(credentials.credentials, settings)
    raw = claims.get("scope") or claims.get("scopes") or ""
    scopes = frozenset(raw.split() if isinstance(raw, str) else raw)
    return Principal(subject=str(claims["sub"]), scopes=scopes, authenticated=True)


class Guard:
    """Auth plus rate limit as one dependency, constructed per application."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.limiter = SlidingWindowRateLimiter(settings.auth.rate_limit_per_minute)

    async def __call__(
        self,
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    ) -> Principal:
        principal = principal_from(request, credentials, self._settings)
        allowed, remaining, retry_after = self.limiter.check(principal.subject)
        if not allowed:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                detail="rate limit exceeded",
                headers={"Retry-After": str(int(retry_after) + 1)},
            )
        request.state.rate_remaining = remaining
        return principal
