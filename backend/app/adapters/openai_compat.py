from __future__ import annotations

import json as _json
from collections.abc import AsyncIterator

import httpx

from app.adapters.base import (
    AdapterError,
    ChatResult,
    NormalizedAudioRequest,
    NormalizedChatRequest,
    ProviderAdapter,
    ProviderCfg,
    ResolvedRoute,
    register,
)
from app.core.config import settings


def _audio_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/audio/transcriptions"):
        return url
    return f"{url}/audio/transcriptions"


def _completions_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return f"{url}/chat/completions"


def _headers(provider: ProviderCfg) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if provider.api_key:
        h["Authorization"] = f"Bearer {provider.api_key}"
    h.update(provider.extra_headers or {})
    return h


def _attach_image(messages: list[dict], image: str) -> list[dict]:
    """Convert the last user message into OpenAI vision content blocks."""
    out = [dict(m) for m in messages]
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "user":
            text = out[i].get("content") or ""
            out[i]["content"] = [
                {"type": "text", "text": text if isinstance(text, str) else ""},
                {"type": "image_url", "image_url": {"url": image}},
            ]
            return out
    out.append(
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": image}}],
        }
    )
    return out


def _build_messages(req: NormalizedChatRequest, route: ResolvedRoute) -> list[dict]:
    messages = [dict(m) for m in req.messages]
    has_system = any(m.get("role") == "system" for m in messages)
    if route.system_prompt and not has_system:
        messages.insert(0, {"role": "system", "content": route.system_prompt})
    if req.image:
        messages = _attach_image(messages, req.image)
    return messages


def _payload(req: NormalizedChatRequest, route: ResolvedRoute, stream: bool) -> dict:
    payload: dict = {
        "model": route.model,
        "messages": _build_messages(req, route),
        "stream": stream,
    }
    merged = {**(route.params or {}), **(req.params or {})}
    payload.update(merged)
    return payload


def _extract_text(data: dict) -> str:
    try:
        return (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
    except Exception:
        return ""


class OpenAICompatAdapter(ProviderAdapter):
    """Adapter for OpenAI-compatible providers (TokenMind, OpenRouter, LiteLLM).

    The gateway's wire format already matches these providers, so non-stream
    responses and SSE chunks are passed through unchanged.
    """

    kind = "openai_compat"

    async def chat(
        self,
        req: NormalizedChatRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        url = _completions_url(provider.base_url)
        headers = _headers(provider)

        if not req.stream:
            payload = _payload(req, route, stream=False)
            try:
                async with httpx.AsyncClient(timeout=settings.UPSTREAM_TIMEOUT) as client:
                    resp = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                raise AdapterError(f"connection error: {exc}") from exc
            if resp.status_code != 200:
                raise AdapterError(
                    f"upstream {resp.status_code}: {resp.text[:300]}",
                    status_code=resp.status_code,
                )
            data = resp.json()
            return ChatResult(
                provider_name=provider.name,
                model=route.model,
                json=data,
                usage=data.get("usage"),
            )

        # Streaming: open the connection here so a bad status raises AdapterError
        # BEFORE any bytes are yielded — letting the dispatcher fall back.
        payload = _payload(req, route, stream=True)
        client = httpx.AsyncClient(timeout=settings.UPSTREAM_STREAM_TIMEOUT)
        try:
            request = client.build_request("POST", url, json=payload, headers=headers)
            resp = await client.send(request, stream=True)
        except httpx.HTTPError as exc:
            await client.aclose()
            raise AdapterError(f"connection error: {exc}") from exc
        if resp.status_code != 200:
            body = await resp.aread()
            await resp.aclose()
            await client.aclose()
            raise AdapterError(
                f"upstream {resp.status_code}: {body[:300]!r}",
                status_code=resp.status_code,
            )

        async def event_stream() -> AsyncIterator[bytes]:
            try:
                async for chunk in resp.aiter_raw():
                    yield chunk
            finally:
                await resp.aclose()
                await client.aclose()

        return ChatResult(
            provider_name=provider.name,
            model=route.model,
            stream=event_stream(),
        )

    async def ocr(
        self,
        image: str,
        route: ResolvedRoute,
        provider: ProviderCfg,
        prompt: str,
    ) -> str:
        url = _completions_url(provider.base_url)
        model = route.ocr_model or route.model
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                }
            ],
            "max_tokens": 500,
            "stream": False,
            "temperature": 0.0,
        }
        try:
            async with httpx.AsyncClient(timeout=settings.UPSTREAM_TIMEOUT) as client:
                resp = await client.post(url, json=payload, headers=_headers(provider))
        except httpx.HTTPError as exc:
            raise AdapterError(f"connection error: {exc}") from exc
        if resp.status_code != 200:
            raise AdapterError(
                f"upstream {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
            )
        try:
            return _extract_text(resp.json()).strip()
        except Exception:
            # Tolerate SSE-style bodies even when stream=False was requested.
            text = ""
            for line in resp.text.split("\n"):
                line = line.strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    try:
                        delta = _json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                        text += delta or ""
                    except Exception:
                        pass
            return text.strip()

    async def transcribe(
        self,
        req: NormalizedAudioRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        url = _audio_url(provider.base_url)
        payload = {
            "model": route.model,
            "input_audio": {"data": req.audio, "format": req.format},
        }
        # Game-supplied extras (response_format, chunking_strategy, known_speaker_*).
        payload.update(req.options or {})
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0)) as client:
                resp = await client.post(url, json=payload, headers=_headers(provider))
        except httpx.HTTPError as exc:
            raise AdapterError(f"connection error: {exc}") from exc
        if resp.status_code != 200:
            raise AdapterError(
                f"upstream {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
            )
        return ChatResult(provider_name=provider.name, model=route.model, json=resp.json())


register(OpenAICompatAdapter())
