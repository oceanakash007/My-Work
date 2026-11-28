"""JWT bearer authentication.

The one detail that matters more than the rest: the decode call passes an
explicit algorithm ALLOW-LIST. Without it, PyJWT will honour whatever the
token's own header claims, which is the classic algorithm-confusion family --
`alg: none` accepts an unsigned token outright, and `alg: HS256` against an
RS256 deployment lets an attacker sign a token with the PUBLIC key, which is
published. Both turn "requires authentication" into "requires knowing the
public key".
"""

from __future__ import annotations

from typing import Annotated, Any, cast

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from docrag.logging_setup import get_logger
from docrag.rate_limit import SlidingWindowRateLimiter
from docrag.settings import Settings, get_settings

log = get_logger(__name__)

bearer = HTTPBearer(auto_error=False)


class AuthError(Exception):
    pass


def decode_token(token: str, settings: Settings) -> dict[str, Any]:
    options = cast(
        "Any",
        {
            "require": ["exp"],
            "verify_aud": bool(settings.auth.jwt_audience),
            "verify_iss": bool(settings.auth.jwt_issuer),
        },
    )
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            # Explicit allow-list from configuration. Never `jwt.get_unverified_header`.
            algorithms=settings.auth.jwt_algorithms,
            audience=settings.auth.jwt_audience or None,
            issuer=settings.auth.jwt_issuer or None,
            options=options,
        )
    except jwt.PyJWTError as exc:
        raise AuthError(str(exc)) from exc
    return payload


def require_auth(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)] = None,
) -> str:
    """Authenticate, then rate-limit per principal. Returns the principal.

    With ``require_auth`` off (development), the principal is the client
    address, so the rate limit still applies -- an unauthenticated dev
    server with no limit is how a load test from a colleague's laptop takes
    the shared staging box down.
    """
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    principal = request.client.host if request.client else "anonymous"
    if settings.auth.require_auth:
        if credentials is None:
            raise HTTPException(status_code=401, detail="missing bearer token")
        try:
            claims = decode_token(credentials.credentials, settings)
        except AuthError as exc:
            # The reason is logged, not returned: "signature verification
            # failed" versus "token expired" is a useful oracle for an
            # attacker and of no use to a legitimate client, which can only
            # fix one of them anyway.
            log.warning("auth_rejected", reason=str(exc)[:120])
            raise HTTPException(status_code=401, detail="invalid token") from exc
        principal = str(claims.get("sub") or principal)

    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "limiter", None)
    if limiter is not None:
        allowed, _remaining, retry_after = limiter.check(principal)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(int(retry_after) + 1)},
            )
    return principal
