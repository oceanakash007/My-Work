"""JWT bearer auth and per-principal rate limiting.

Three details that are easy to get wrong and expensive to get wrong:

* **The algorithm comes from configuration, and the token's own header is never
  trusted.** A verifier that reads `alg` from the token accepts `none`, and
  accepts HS256 signed with the public key of an RS256 pair. Both are complete
  bypasses and both look like working code.
* **`exp` is required**, not merely verified if present. A token with no expiry
  verifies happily forever.
* **Audience and issuer are checked.** Otherwise a token minted by another service
  sharing the signing key is accepted here.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from mgate.logging_setup import get_logger
from mgate.settings import Settings

log = get_logger(__name__)
bearer = HTTPBearer(auto_error=False)

WINDOW_SECONDS = 60.0
"""The rate-limit window. One minute, because that is the unit the limit is
expressed in and two different numbers for one window is a bug waiting."""


@dataclass(frozen=True)
class Principal:
    subject: str
    scopes: frozenset[str]

    def require(self, scope: str) -> None:
        if scope not in self.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"this endpoint needs the {scope!r} scope",
            )


@dataclass
class RateLimiter:
    """A sliding window per principal, in memory.

    In-memory and therefore per-process, which is stated rather than hidden: behind
    four replicas the effective limit is four times the number configured. That is
    fine for protecting a process from one runaway caller and useless as a billing
    control, and conflating the two is how a "rate limit" ends up trusted for
    something it cannot do.
    """

    per_minute: int
    seen: dict[str, deque[float]] = field(default_factory=lambda: defaultdict(deque))

    def check(self, subject: str) -> None:
        now = time.monotonic()
        window = self.seen[subject]
        while window and now - window[0] > WINDOW_SECONDS:
            window.popleft()
        if len(window) >= self.per_minute:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"rate limit of {self.per_minute}/min exceeded for {subject}",
            )
        window.append(now)


def build_guard(settings: Settings, limiter: RateLimiter) -> Callable[..., Principal]:
    """The auth dependency, closed over the settings and the limiter.

    A factory rather than a module-level function because both of those are
    per-application, and a global would make two apps in one process share a rate
    limiter — which is exactly the sort of thing a test discovers for you at the
    worst moment.
    """

    def guard(
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    ) -> Principal:
        if not settings.auth.require_auth:
            # Development only, and it is announced on every request rather than once
            # at start-up: an unauthenticated endpoint that can *change what production
            # serves* is the kind of thing that reaches staging because nobody saw a
            # reminder.
            log.warning("auth_disabled", path=request.url.path)
            return Principal(subject="anonymous", scopes=frozenset({"predict", "deploy", "admin"}))
        if credentials is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="a bearer token is required")
        try:
            claims = jwt.decode(
                credentials.credentials,
                settings.auth.jwt_secret,
                # From configuration, never from the token's header.
                algorithms=[settings.auth.jwt_algorithm],
                audience=settings.auth.jwt_audience,
                issuer=settings.auth.jwt_issuer,
                options={"require": ["exp", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail=f"invalid token: {exc}"
            ) from None
        subject = str(claims.get("sub", ""))
        scopes = frozenset(str(claims.get("scope", "")).split())
        limiter.check(subject)
        return Principal(subject=subject, scopes=scopes)

    return guard
