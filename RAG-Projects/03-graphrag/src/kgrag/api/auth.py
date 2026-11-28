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

from kgrag.settings import Settings, get_settings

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
) -> None:
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    if not settings.auth.require_auth:
        return
    if credentials is None:
        raise HTTPException(status_code=401, detail="missing bearer token")
    try:
        decode_token(credentials.credentials, settings)
    except AuthError as exc:
        # The reason is logged, not returned: "signature verification failed"
        # versus "token expired" is a useful oracle for an attacker and of no
        # use to a legitimate client, which can only fix one of them anyway.
        raise HTTPException(status_code=401, detail="invalid token") from exc
