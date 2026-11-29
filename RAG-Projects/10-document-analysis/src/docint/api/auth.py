"""JWT bearer authentication and per-principal rate limiting.

Verification is strict on purpose:

* the algorithm comes from configuration, never from the token's own header —
  accepting the header's `alg` is how `alg: none` and the HMAC/RSA confusion
  attack work;
* `aud` and (when configured) `iss` are verified, so a token minted for a
  different service in the same estate is not accepted here;
* `exp` is *required*. A token without one is rejected rather than treated as
  eternal.

`/health` is deliberately unguarded: a liveness probe that needs a token is a
probe that reports the service down when the token expires.

One addition specific to this domain: the authenticated subject is carried into
the service so that every read of document content is written to the audit trail
with an identity. "Who looked at this contract" is itself an auditable fact here,
and it cannot be reconstructed later if it was not recorded at the time.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from docint.logging_setup import get_logger
from docint.settings import Settings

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


class SlidingWindowRateLimiter:
    """Per-subject sliding window, in process.

    In process, and therefore N times the configured limit behind N replicas.
    That is a documented limitation rather than a hidden one — `docs/
    OPERATIONS.md` says to move it to the gateway or to Redis when it matters.
    A fixed-window counter would be simpler and would let a caller send twice
    the limit across a window boundary, which is the thing a rate limit exists
    to prevent.
    """

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = {}

    def check(self, subject: str) -> tuple[bool, int, float]:
        now = time.monotonic()
        window = self._hits.setdefault(subject, deque())
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= self.per_minute:
            return False, 0, 60.0 - (now - window[0])
        window.append(now)
        return True, self.per_minute - len(window), 0.0


def _decode(token: str, settings: Settings) -> dict[str, Any]:
    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=settings.auth.jwt_algorithms,
            audience=settings.auth.jwt_audience,
            issuer=settings.auth.jwt_issuer or None,
            options={"require": ["exp", "sub"], "verify_aud": True},
        )
        return claims
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="token expired") from exc
    except jwt.InvalidTokenError as exc:
        # The reason is logged, not returned: "wrong audience" tells an
        # attacker exactly what to fix.
        log.warning("jwt_rejected", error=str(exc)[:200])
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid token") from exc


def principal_from(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None,
    settings: Settings,
) -> Principal:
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
    """Auth plus rate limiting as one dependency, constructed per application."""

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
