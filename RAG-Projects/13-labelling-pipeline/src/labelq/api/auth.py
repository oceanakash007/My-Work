"""JWT verification, scopes and a rate limit.

The scopes matter more here than in most services. `annotate` is held by every annotator, many
of them contractors on a crowd platform; `review` and `admin` are held by a handful of people.
One scope for everything means any annotator can read the gold labels -- which are the answers
to the honeypots they are about to be given.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

import jwt
from fastapi import Header, HTTPException, status

from labelq.logging_setup import get_logger
from labelq.settings import Settings

log = get_logger(__name__)

SCOPES = ("annotate", "annotate:onbehalf", "review", "admin", "items:raw")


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

    def has(self, scope: str) -> bool:
        return scope in self.scopes


class RateLimiter:
    """A fixed-window limiter, per subject.

    Per subject rather than per IP: a crowd platform's annotators arrive through one NAT, and an
    IP limit either throttles the whole workforce or nobody.
    """

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, subject: str) -> None:
        now = time.monotonic()
        window = self._hits[subject]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= self.per_minute:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"more than {self.per_minute} requests in a minute",
            )
        window.append(now)


def build_guard(settings: Settings, limiter: RateLimiter) -> Callable[..., Principal]:
    """A dependency that verifies the token and returns the caller."""

    def guard(authorization: str = Header(default="")) -> Principal:
        if not settings.auth.require_auth:
            # Only reachable when auth is switched off, which `prod` refuses. The subject is
            # named so that an annotation submitted in that mode is not attributed to somebody.
            return Principal(subject="anonymous", scopes=frozenset(SCOPES))
        if not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="a bearer token is required")
        token = authorization.split(" ", 1)[1].strip()
        try:
            claims = jwt.decode(
                token,
                settings.auth.jwt_secret,
                algorithms=[settings.auth.jwt_algorithm],
                audience=settings.auth.jwt_audience,
                issuer=settings.auth.jwt_issuer,
                # `exp` required, and the algorithm pinned to the configured one. Accepting the
                # token's own `alg` is how an unsigned `alg: none` token gets decoded as valid.
                options={"require": ["exp", "sub"], "verify_aud": True, "verify_iss": True},
            )
        except jwt.PyJWTError as exc:
            log.info("token_rejected", error=type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail=f"token rejected: {type(exc).__name__}"
            ) from None
        subject = str(claims.get("sub", ""))
        limiter.check(subject)
        return Principal(subject=subject, scopes=frozenset(str(claims.get("scope", "")).split()))

    return guard
