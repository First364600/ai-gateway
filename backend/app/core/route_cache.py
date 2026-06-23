from __future__ import annotations

import time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.base import ProviderCfg, ResolvedRoute
from app.core.config import settings
from app.models import Provider, Route

# (slug, interaction, level) -> (expires_at, ResolvedRoute | None)
_cache: dict[tuple[str, str, int], tuple[float, ResolvedRoute | None]] = {}


def invalidate() -> None:
    """Drop all cached routes — call after any admin config change."""
    _cache.clear()


async def _load_provider(db: AsyncSession, name: str | None) -> ProviderCfg | None:
    if not name:
        return None
    row = await db.get(Provider, name)
    if row is None:
        return None
    return ProviderCfg(
        name=row.name,
        kind=row.kind,
        base_url=row.base_url,
        api_key=row.api_key,
        extra_headers=row.extra_headers or {},
    )


async def _resolve(
    db: AsyncSession, slug: str, interaction: str, level: int
) -> ResolvedRoute | None:
    row = await db.get(Route, (slug, interaction, level))
    if row is None and level != 0:
        # Fall back to the slug-wide default row (level=0).
        row = await db.get(Route, (slug, interaction, 0))
    if row is None:
        return None

    primary = await _load_provider(db, row.primary_provider)
    if primary is None:
        return None
    fallback = await _load_provider(db, row.fallback_provider)

    return ResolvedRoute(
        slug=row.slug,
        interaction=row.interaction,
        level=row.level,
        model=row.model,
        ocr_model=row.ocr_model,
        system_prompt=row.system_prompt,
        params=row.params or {},
        enabled=row.enabled,
        primary=primary,
        fallback=fallback,
    )


async def get_route(
    db: AsyncSession, slug: str, interaction: str, level: int | None
) -> ResolvedRoute | None:
    lvl = int(level or 0)
    key = (slug, interaction, lvl)
    now = time.monotonic()

    cached = _cache.get(key)
    if cached and cached[0] > now:
        return cached[1]

    resolved = await _resolve(db, slug, interaction, lvl)
    _cache[key] = (now + settings.ROUTE_CACHE_TTL, resolved)
    return resolved
