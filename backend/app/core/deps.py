from __future__ import annotations

import hashlib
import hmac

from fastapi import Header, HTTPException, Path

from app.core.config import settings


def expected_game_secret(slug: str) -> str:
    return hashlib.sha256(f"{slug}:{settings.GATEWAY_GAME_SECRET}".encode()).hexdigest()


async def verify_game_secret(
    slug: str = Path(...),
    x_game_secret: str | None = Header(None, alias="X-Game-Secret"),
) -> str:
    """Authenticate a game calling the gateway.

    Games send X-Game-Secret = sha256(f"{slug}:{GATEWAY_GAME_SECRET}"), matching
    the per-game secret scheme used elsewhere on the platform (Track-B).
    """
    if not x_game_secret or not hmac.compare_digest(x_game_secret, expected_game_secret(slug)):
        raise HTTPException(status_code=401, detail={"code": "INVALID_GAME_SECRET"})
    return slug


async def verify_admin(
    x_admin_secret: str | None = Header(None, alias="X-Admin-Secret"),
) -> None:
    if not x_admin_secret or not hmac.compare_digest(x_admin_secret, settings.GATEWAY_ADMIN_SECRET):
        raise HTTPException(status_code=401, detail={"code": "INVALID_ADMIN_SECRET"})
