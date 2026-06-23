from fastapi import APIRouter, Depends, HTTPException, Path, Request
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.base import (
    NormalizedAudioRequest,
    NormalizedChatRequest,
    NormalizedWorkflowRequest,
)
from app.core.database import get_db
from app.core.deps import verify_game_secret
from app.core.limiter import limiter
from app.core.route_cache import get_route
from app.schemas.chat import (
    AudioRequest,
    ChatRequest,
    OcrRequest,
    OcrResponse,
    WorkflowRequest,
)
from app.services.dispatch import (
    dispatch_audio,
    dispatch_chat,
    dispatch_ocr,
    dispatch_workflow,
)

router = APIRouter(prefix="/v1/games", tags=["games"])

_DEFAULT_OCR_PROMPT = (
    "Extract all readable text from this image exactly as it appears. "
    "If the image contains no readable text, respond with NOT_SLIP."
)


@router.post("/{slug}/chat")
@limiter.limit("30/minute")
async def chat(
    request: Request,
    payload: ChatRequest,
    slug: str = Path(...),
    _: str = Depends(verify_game_secret),
    db: AsyncSession = Depends(get_db),
):
    route = await get_route(db, slug, "chat", payload.level)
    if route is None:
        raise HTTPException(status_code=404, detail={"code": "NO_ROUTE", "slug": slug, "interaction": "chat"})

    req = NormalizedChatRequest(
        messages=[m.model_dump() for m in payload.messages],
        image=payload.image,
        level=payload.level,
        conversation_id=payload.conversation_id,
        stream=payload.stream,
        user_id=payload.user_id,
        params=payload.params or {},
    )
    result = await dispatch_chat(db, route, req)

    if result.stream is not None:
        return StreamingResponse(result.stream, media_type="text/event-stream")
    return JSONResponse(content=result.json)


@router.post("/{slug}/ocr", response_model=OcrResponse)
@limiter.limit("20/minute")
async def ocr(
    request: Request,
    payload: OcrRequest,
    slug: str = Path(...),
    _: str = Depends(verify_game_secret),
    db: AsyncSession = Depends(get_db),
):
    route = await get_route(db, slug, "ocr", payload.level)
    if route is None:
        raise HTTPException(status_code=404, detail={"code": "NO_ROUTE", "slug": slug, "interaction": "ocr"})

    text = await dispatch_ocr(
        db, route, payload.image, payload.prompt or _DEFAULT_OCR_PROMPT, payload.user_id
    )
    return OcrResponse(ok=True, ocrText=text)


@router.post("/{slug}/workflow")
@limiter.limit("30/minute")
async def workflow(
    request: Request,
    payload: WorkflowRequest,
    slug: str = Path(...),
    _: str = Depends(verify_game_secret),
    db: AsyncSession = Depends(get_db),
):
    route = await get_route(db, slug, "workflow", payload.level)
    if route is None:
        raise HTTPException(status_code=404, detail={"code": "NO_ROUTE", "slug": slug, "interaction": "workflow"})

    req = NormalizedWorkflowRequest(
        inputs=payload.inputs or {}, level=payload.level,
        stream=payload.stream, user_id=payload.user_id,
    )
    result = await dispatch_workflow(db, route, req)
    if result.stream is not None:
        return StreamingResponse(result.stream, media_type="text/event-stream")
    return JSONResponse(content=result.json)


@router.post("/{slug}/audio")
@limiter.limit("20/minute")
async def audio(
    request: Request,
    payload: AudioRequest,
    slug: str = Path(...),
    _: str = Depends(verify_game_secret),
    db: AsyncSession = Depends(get_db),
):
    route = await get_route(db, slug, "audio", payload.level)
    if route is None:
        raise HTTPException(status_code=404, detail={"code": "NO_ROUTE", "slug": slug, "interaction": "audio"})

    req = NormalizedAudioRequest(
        audio=payload.audio, format=payload.format, options=payload.options or {},
        level=payload.level, user_id=payload.user_id,
    )
    result = await dispatch_audio(db, route, req)
    return JSONResponse(content=result.json)
