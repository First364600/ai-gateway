from __future__ import annotations

import asyncio
import json as _json
from collections.abc import AsyncIterator

from app.adapters.base import (
    ChatResult,
    NormalizedAudioRequest,
    NormalizedChatRequest,
    NormalizedWorkflowRequest,
    ProviderAdapter,
    ProviderCfg,
    ResolvedRoute,
    register,
)
from app.core.config import settings

# Mock adapter — returns canned, correctly-shaped responses for every interaction
# without any upstream call. Activated globally via settings.MOCK_MODE (the
# dispatcher routes to this adapter regardless of the route's real provider), so
# the gateway can be load-tested in isolation.

_MOCK_USAGE = {"prompt_tokens": 12, "completion_tokens": 24, "total_tokens": 36}


async def _maybe_delay() -> None:
    if settings.MOCK_LATENCY_MS > 0:
        await asyncio.sleep(settings.MOCK_LATENCY_MS / 1000.0)


def _mock_text(route: ResolvedRoute) -> str:
    return f"[mock:{route.slug}/{route.interaction}] this is a simulated AI response."


def _openai_message(content: str) -> dict:
    return {
        "object": "chat.completion",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": _MOCK_USAGE,
    }


class MockAdapter(ProviderAdapter):
    kind = "mock"

    async def chat(
        self,
        req: NormalizedChatRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        await _maybe_delay()
        content = _mock_text(route)

        if not req.stream:
            return ChatResult(
                provider_name="mock", model=route.model,
                json=_openai_message(content), usage=_MOCK_USAGE,
            )

        async def event_stream() -> AsyncIterator[bytes]:
            for word in content.split(" "):
                chunk = {
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}],
                }
                yield f"data: {_json.dumps(chunk, ensure_ascii=False)}\n\n".encode()
            final = {"object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {_json.dumps(final)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return ChatResult(provider_name="mock", model=route.model, stream=event_stream())

    async def ocr(
        self,
        image: str,
        route: ResolvedRoute,
        provider: ProviderCfg,
        prompt: str,
    ) -> str:
        await _maybe_delay()
        return f"[mock-ocr:{route.slug}] FLAG{{mock_ocr_text}}"

    async def workflow(
        self,
        req: NormalizedWorkflowRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        await _maybe_delay()
        body = {"data": {"outputs": {"text": _mock_text(route)}, "status": "succeeded"}}
        return ChatResult(provider_name="mock", model=route.model, json=body)

    async def transcribe(
        self,
        req: NormalizedAudioRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        await _maybe_delay()
        body = {"segments": [{"speaker": "agent", "text": f"[mock-transcript:{route.slug}]"}]}
        return ChatResult(provider_name="mock", model=route.model, json=body)


register(MockAdapter())
