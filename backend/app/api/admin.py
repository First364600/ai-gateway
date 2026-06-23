from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.deps import verify_admin
from app.core.route_cache import invalidate
from app.models import CallLog, ChatTurn, Provider, Route
from app.schemas.admin import (
    CallLogOut,
    ChatTurnOut,
    ProviderIn,
    ProviderOut,
    RouteOut,
    RouteUpsert,
)

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(verify_admin)])


def _route_out(r: Route) -> RouteOut:
    return RouteOut(
        slug=r.slug,
        interaction=r.interaction,
        level=r.level,
        primary_provider=r.primary_provider,
        fallback_provider=r.fallback_provider,
        model=r.model,
        ocr_model=r.ocr_model,
        enabled=r.enabled,
        updated_at=r.updated_at,
        updated_by=r.updated_by,
    )


@router.get("/routes", response_model=list[RouteOut])
async def list_routes(db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(select(Route).order_by(Route.slug, Route.interaction, Route.level))).scalars().all()
    return [_route_out(r) for r in rows]


@router.put("/routes/{slug}", response_model=RouteOut)
async def upsert_route(
    payload: RouteUpsert,
    slug: str = Path(...),
    db: AsyncSession = Depends(get_db),
):
    row = await db.get(Route, (slug, payload.interaction, payload.level))
    if row is None:
        if not payload.primary_provider or not payload.model:
            raise HTTPException(
                status_code=400,
                detail={"code": "MISSING_FIELDS", "need": ["primary_provider", "model"]},
            )
        row = Route(slug=slug, interaction=payload.interaction, level=payload.level,
                    primary_provider=payload.primary_provider, model=payload.model)
        db.add(row)

    for field in ("primary_provider", "fallback_provider", "model", "ocr_model",
                  "system_prompt", "params", "enabled", "updated_by"):
        value = getattr(payload, field)
        if value is not None:
            setattr(row, field, value)

    await db.commit()
    await db.refresh(row)
    invalidate()
    return _route_out(row)


@router.get("/providers", response_model=list[ProviderOut])
async def list_providers(db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(select(Provider).order_by(Provider.name))).scalars().all()
    return [
        ProviderOut(name=p.name, kind=p.kind, base_url=p.base_url,
                    has_key=bool(p.api_key), extra_headers=p.extra_headers or {})
        for p in rows
    ]


@router.put("/providers/{name}", response_model=ProviderOut)
async def upsert_provider(
    payload: ProviderIn,
    name: str = Path(...),
    db: AsyncSession = Depends(get_db),
):
    row = await db.get(Provider, name)
    if row is None:
        row = Provider(name=name)
        db.add(row)
    row.kind = payload.kind
    row.base_url = payload.base_url
    if payload.api_key:
        row.api_key = payload.api_key
    row.extra_headers = payload.extra_headers or {}
    await db.commit()
    await db.refresh(row)
    invalidate()
    return ProviderOut(name=row.name, kind=row.kind, base_url=row.base_url,
                       has_key=bool(row.api_key), extra_headers=row.extra_headers or {})


@router.get("/logs", response_model=list[CallLogOut])
async def list_logs(
    db: AsyncSession = Depends(get_db),
    slug: str | None = Query(None),
    limit: int = Query(50, le=500),
):
    stmt = select(CallLog).order_by(desc(CallLog.id)).limit(limit)
    if slug:
        stmt = select(CallLog).where(CallLog.slug == slug).order_by(desc(CallLog.id)).limit(limit)
    rows = (await db.execute(stmt)).scalars().all()
    return [
        CallLogOut(id=r.id, ts=r.ts, slug=r.slug, interaction=r.interaction, level=r.level,
                   provider=r.provider, model=r.model, latency_ms=r.latency_ms,
                   status=r.status, error=r.error)
        for r in rows
    ]


@router.get("/chat-history", response_model=list[ChatTurnOut])
async def list_chat_history(
    db: AsyncSession = Depends(get_db),
    slug: str | None = Query(None),
    user_id: str | None = Query(None),
    limit: int = Query(50, le=500),
):
    stmt = select(ChatTurn).order_by(desc(ChatTurn.id)).limit(limit)
    if slug:
        stmt = stmt.where(ChatTurn.slug == slug)
    if user_id:
        stmt = stmt.where(ChatTurn.user_id == user_id)
    rows = (await db.execute(stmt)).scalars().all()
    return [
        ChatTurnOut(
            id=r.id, ts=r.ts, slug=r.slug, interaction=r.interaction, level=r.level,
            user_id=r.user_id, conversation_id=r.conversation_id,
            user_content=r.user_content, assistant_content=r.assistant_content,
            provider=r.provider, model=r.model,
        )
        for r in rows
    ]
