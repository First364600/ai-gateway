from __future__ import annotations

import asyncio
import json as _json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace

from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.base import (
    AdapterError,
    ChatResult,
    NormalizedAudioRequest,
    NormalizedChatRequest,
    NormalizedWorkflowRequest,
    ProviderCfg,
    ResolvedRoute,
    get_adapter,
)
from app.core.config import settings
from app.core.database import SessionLocal
from app.core.route_cache import get_route
from app.metrics import ai_calls_total, ai_fallbacks_total, ai_latency_seconds
from app.models import CallLog, ChatTurn

_CHAT_OCR_PROMPT = (
    "Extract all readable text from this document exactly as it appears, "
    "including all amounts, dates, items, and reference numbers."
)

logger = logging.getLogger("ai_gateway.dispatch")

# Keeps strong references to fire-and-forget tasks so the GC cannot collect them
# before they finish.  Tasks remove themselves on completion via done_callback.
_background_tasks: set[asyncio.Task] = set()


def _fire(coro) -> None:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _adapter_for(provider: ProviderCfg):
    """In MOCK_MODE every call is served by the mock adapter regardless of the
    route's real provider — used for load-testing the gateway in isolation."""
    return get_adapter("mock" if settings.MOCK_MODE else provider.kind)


# ---------------------------------------------------------------------------
# Call-log persistence (existing)
# ---------------------------------------------------------------------------

async def _persist_log(
    slug: str,
    interaction: str,
    level: str | None,
    provider_name: str,
    model: str,
    latency_ms: int | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    status: str,
    error: str | None,
    user_id: str | None,
) -> None:
    """Write CallLog to DB in a fire-and-forget background task (own session)."""
    try:
        async with SessionLocal() as db:
            db.add(CallLog(
                slug=slug, interaction=interaction, level=level,
                provider=provider_name, model=model, latency_ms=latency_ms,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                status=status, error=error, user_id=user_id,
            ))
            await db.commit()
    except Exception:
        logger.warning("CallLog write failed", exc_info=True)


def _log(
    route: ResolvedRoute,
    provider: ProviderCfg,
    *,
    status: str,
    latency_ms: int | None,
    usage: dict | None,
    error: str | None,
    user_id: str | None,
) -> None:
    """Schedule DB write as background task — response returns immediately."""
    _fire(_persist_log(
        slug=route.slug,
        interaction=route.interaction,
        level=route.level or None,
        provider_name=provider.name,
        model=route.model,
        latency_ms=latency_ms,
        prompt_tokens=(usage or {}).get("prompt_tokens"),
        completion_tokens=(usage or {}).get("completion_tokens"),
        status=status,
        error=error,
        user_id=user_id,
    ))
    ai_calls_total.labels(route.slug, provider.name, route.model, status).inc()


# ---------------------------------------------------------------------------
# Chat-turn persistence (new)
# ---------------------------------------------------------------------------

async def _persist_turn(
    slug: str,
    interaction: str,
    level: int | None,
    user_id: str | None,
    conversation_id: str | None,
    user_content: str | None,
    assistant_content: str | None,
    provider: str,
    model: str,
) -> None:
    """Write ChatTurn to DB as a fire-and-forget background task."""
    print(f"[_persist_turn] called slug={slug} interaction={interaction}", flush=True)
    try:
        async with SessionLocal() as db:
            db.add(ChatTurn(
                slug=slug, interaction=interaction, level=level,
                user_id=user_id, conversation_id=conversation_id,
                user_content=user_content, assistant_content=assistant_content,
                provider=provider, model=model,
            ))
            await db.commit()
        print(f"[_persist_turn] saved slug={slug} interaction={interaction}", flush=True)
    except Exception:
        import traceback; traceback.print_exc()
        logger.warning("ChatTurn write failed", exc_info=True)


def _save_turn(
    route: ResolvedRoute,
    provider: ProviderCfg,
    *,
    user_id: str | None,
    conversation_id: str | None,
    user_content: str | None,
    assistant_content: str | None,
) -> None:
    _fire(_persist_turn(
        slug=route.slug,
        interaction=route.interaction,
        level=route.level,
        user_id=user_id,
        conversation_id=conversation_id,
        user_content=user_content,
        assistant_content=assistant_content,
        provider=provider.name,
        model=route.model,
    ))


def _last_user_message(messages: list[dict]) -> str | None:
    """Return the text content of the last user-role message."""
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                # vision content blocks — join text parts
                parts = [b.get("text", "") for b in content if b.get("type") == "text"]
                return " ".join(parts) or None
    return None


def _parse_sse_text(raw: bytes) -> str | None:
    """Extract concatenated assistant text from SSE bytes.

    Handles openai-compat delta format and Dify chat/workflow events.
    Returns None if nothing could be extracted.
    """
    text = ""
    for line in raw.decode(errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        try:
            data = _json.loads(line[6:])
        except Exception:
            continue
        # openai-compat streaming delta
        delta = (data.get("choices") or [{}])[0].get("delta", {})
        if delta.get("content"):
            text += delta["content"]
            continue
        # Dify chat answer event
        if data.get("answer"):
            text += data["answer"]
            continue
        # Dify workflow text_chunk event
        if data.get("event") == "text_chunk":
            chunk_text = data.get("data", {}).get("text", "")
            if chunk_text:
                text += chunk_text
    return text or None


def _extract_workflow_text(json_body: dict | None) -> str | None:
    """Pull first string output value from a Dify blocking workflow response."""
    if not json_body:
        return None
    outputs = json_body.get("data", {}).get("outputs") or json_body.get("outputs") or {}
    if isinstance(outputs, dict):
        for v in outputs.values():
            if isinstance(v, str) and v:
                return v
    return None


async def _stream_and_capture(
    stream: AsyncIterator[bytes],
    *,
    route: ResolvedRoute,
    provider: ProviderCfg,
    user_id: str | None,
    conversation_id: str | None,
    user_content: str | None,
) -> AsyncIterator[bytes]:
    """Yield every SSE chunk to the caller while accumulating for turn logging.
    Saves the turn even if the stream is interrupted mid-way."""
    acc = bytearray()
    try:
        async for chunk in stream:
            acc.extend(chunk)
            yield chunk
    finally:
        assistant_content = _parse_sse_text(bytes(acc)) if acc else None
        _save_turn(
            route, provider,
            user_id=user_id,
            conversation_id=conversation_id,
            user_content=user_content,
            assistant_content=assistant_content,
        )


# ---------------------------------------------------------------------------
# Fallback runner (existing)
# ---------------------------------------------------------------------------

def _providers(route: ResolvedRoute) -> list[ProviderCfg]:
    chain = [route.primary]
    if route.fallback is not None:
        chain.append(route.fallback)
    return chain


async def _run_with_fallback(
    route: ResolvedRoute,
    user_id: str | None,
    attempt: Callable[[ProviderCfg], Awaitable[ChatResult]],
) -> ChatResult:
    """Try primary then fallback, logging every attempt. Shared by chat /
    workflow / audio — anything that resolves to a ChatResult."""
    if not route.enabled:
        raise HTTPException(status_code=503, detail={"code": "AI_DISABLED", "slug": route.slug})

    last_error: str | None = None
    for idx, provider in enumerate(_providers(route)):
        started = time.monotonic()
        try:
            result = await attempt(provider)
        except AdapterError as exc:
            last_error = exc.message
            latency = int((time.monotonic() - started) * 1000)
            logger.warning(
                "%s attempt failed slug=%s provider=%s: %s",
                route.interaction, route.slug, provider.name, exc.message,
            )
            _log(route, provider, status="error", latency_ms=latency, usage=None, error=exc.message, user_id=user_id)
            continue

        latency = int((time.monotonic() - started) * 1000)
        ai_latency_seconds.labels(route.slug, provider.name).observe(latency / 1000)
        if idx > 0:
            ai_fallbacks_total.labels(route.slug).inc()
        status = "stream_ok" if result.stream is not None else "ok"
        _log(route, provider, status=status, latency_ms=latency, usage=result.usage, error=None, user_id=user_id)
        return result

    raise HTTPException(
        status_code=502,
        detail={"code": "ALL_PROVIDERS_FAILED", "slug": route.slug, "error": last_error},
    )


# ---------------------------------------------------------------------------
# Public dispatch functions
# ---------------------------------------------------------------------------

async def dispatch_chat(
    db: AsyncSession, route: ResolvedRoute, req: NormalizedChatRequest
) -> ChatResult:
    print(f"[dispatch_chat] slug={route.slug} has_image={bool(req.image)} image_len={len(req.image) if req.image else 0}", flush=True)
    if req.image and route.slug == "invoice":
        ocr_route = await get_route(db, route.slug, "ocr", req.level)
        if ocr_route is not None:
            print(f"[invoice-ocr] starting OCR pre-step user={req.user_id} image_len={len(req.image)}", flush=True)
            try:
                ocr_text = await dispatch_ocr(
                    db, ocr_route, req.image, _CHAT_OCR_PROMPT, req.user_id
                )
                print(f"[invoice-ocr] OCR done text_len={len(ocr_text)} preview={ocr_text[:120]!r}", flush=True)
                req = replace(req, params={**req.params, "ocr_content": ocr_text})
            except Exception:
                print(f"[invoice-ocr] OCR failed, continuing without ocr_content", flush=True)
                logger.warning("[invoice-ocr] OCR failed", exc_info=True)
        else:
            print(f"[invoice-ocr] no OCR route for slug={route.slug}, skipping", flush=True)

    result = await _run_with_fallback(
        route, req.user_id,
        lambda provider: _adapter_for(provider).chat(req, route, provider),
    )
    user_content = _last_user_message(req.messages)
    provider = result.provider_name  # name of provider that succeeded

    # Resolve ProviderCfg to pass into _save_turn — use primary (already in route)
    # The actual serving provider is embedded in result; reconstruct a minimal cfg.
    serving_provider = next(
        (p for p in _providers(route) if p.name == provider),
        route.primary,
    )

    if result.stream is not None:
        result = ChatResult(
            provider_name=result.provider_name,
            model=result.model,
            stream=_stream_and_capture(
                result.stream,
                route=route,
                provider=serving_provider,
                user_id=req.user_id,
                conversation_id=req.conversation_id,
                user_content=user_content,
            ),
            usage=result.usage,
            conversation_id=result.conversation_id,
        )
    else:
        assistant_content = (
            ((result.json or {}).get("choices") or [{}])[0]
            .get("message", {})
            .get("content")
        )
        _save_turn(
            route, serving_provider,
            user_id=req.user_id,
            conversation_id=req.conversation_id,
            user_content=user_content,
            assistant_content=assistant_content,
        )
    return result


async def dispatch_workflow(
    db: AsyncSession, route: ResolvedRoute, req: NormalizedWorkflowRequest
) -> ChatResult:
    result = await _run_with_fallback(
        route, req.user_id,
        lambda provider: _adapter_for(provider).workflow(req, route, provider),
    )
    user_content = _json.dumps(req.inputs, ensure_ascii=False) if req.inputs else None
    serving_provider = next(
        (p for p in _providers(route) if p.name == result.provider_name),
        route.primary,
    )

    if result.stream is not None:
        result = ChatResult(
            provider_name=result.provider_name,
            model=result.model,
            stream=_stream_and_capture(
                result.stream,
                route=route,
                provider=serving_provider,
                user_id=req.user_id,
                conversation_id=None,
                user_content=user_content,
            ),
            usage=result.usage,
        )
    else:
        assistant_content = _extract_workflow_text(result.json)
        _save_turn(
            route, serving_provider,
            user_id=req.user_id,
            conversation_id=None,
            user_content=user_content,
            assistant_content=assistant_content,
        )
    return result


async def dispatch_audio(
    db: AsyncSession, route: ResolvedRoute, req: NormalizedAudioRequest
) -> ChatResult:
    result = await _run_with_fallback(
        route, req.user_id,
        lambda provider: _adapter_for(provider).transcribe(req, route, provider),
    )
    serving_provider = next(
        (p for p in _providers(route) if p.name == result.provider_name),
        route.primary,
    )
    assistant_content = (result.json or {}).get("text")
    _save_turn(
        route, serving_provider,
        user_id=req.user_id,
        conversation_id=None,
        user_content=None,
        assistant_content=assistant_content,
    )
    return result


async def dispatch_ocr(
    db: AsyncSession, route: ResolvedRoute, image: str, prompt: str, user_id: str | None
) -> str:
    if not route.enabled:
        raise HTTPException(status_code=503, detail={"code": "AI_DISABLED", "slug": route.slug})

    last_error: str | None = None
    for idx, provider in enumerate(_providers(route)):
        adapter = _adapter_for(provider)
        started = time.monotonic()
        try:
            text = await adapter.ocr(image, route, provider, prompt)
        except AdapterError as exc:
            last_error = exc.message
            latency = int((time.monotonic() - started) * 1000)
            _log(route, provider, status="error", latency_ms=latency, usage=None, error=exc.message, user_id=user_id)
            continue
        latency = int((time.monotonic() - started) * 1000)
        ai_latency_seconds.labels(route.slug, provider.name).observe(latency / 1000)
        if idx > 0:
            ai_fallbacks_total.labels(route.slug).inc()
        _log(route, provider, status="ok", latency_ms=latency, usage=None, error=None, user_id=user_id)
        _save_turn(
            route, provider,
            user_id=user_id,
            conversation_id=None,
            user_content=prompt,
            assistant_content=text,
        )
        return text

    raise HTTPException(
        status_code=502,
        detail={"code": "ALL_PROVIDERS_FAILED", "slug": route.slug, "error": last_error},
    )
