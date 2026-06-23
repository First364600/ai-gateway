from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from app.adapters.base import (
    AdapterError,
    ChatResult,
    NormalizedChatRequest,
    NormalizedWorkflowRequest,
    ProviderAdapter,
    ProviderCfg,
    ResolvedRoute,
    register,
)
from app.core.config import settings

# Dify workflow apps (e.g. web-summarizer) use /workflows/run, which has no
# OpenAI equivalent. The gateway injects credentials + response_mode and passes
# the body through in Dify's native shape (the game already parses it). The game
# keeps its own win-condition logic (e.g. detecting the secret string in output).


def _workflow_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/workflows/run"):
        return url
    return f"{url}/workflows/run"


def _headers(provider: ProviderCfg) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if provider.api_key:
        h["Authorization"] = f"Bearer {provider.api_key}"
    h.update(provider.extra_headers or {})
    return h


class DifyWorkflowAdapter(ProviderAdapter):
    kind = "dify_workflow"

    async def workflow(
        self,
        req: NormalizedWorkflowRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        url = _workflow_url(provider.base_url)
        headers = _headers(provider)
        payload = {
            "inputs": req.inputs or {},
            "response_mode": "streaming" if req.stream else "blocking",
            "user": req.user_id or "ctf-player",
        }

        if not req.stream:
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
            return ChatResult(provider_name=provider.name, model=route.model, json=resp.json())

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

        return ChatResult(provider_name=provider.name, model=route.model, stream=event_stream())

    async def chat(
        self,
        req: NormalizedChatRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        raise AdapterError("dify_workflow adapter only supports the workflow interaction")

    async def ocr(
        self,
        image: str,
        route: ResolvedRoute,
        provider: ProviderCfg,
        prompt: str,
    ) -> str:
        raise AdapterError("dify_workflow adapter does not support ocr")


register(DifyWorkflowAdapter())
