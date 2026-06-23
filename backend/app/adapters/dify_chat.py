from __future__ import annotations

import json as _json
from collections.abc import AsyncIterator

import httpx

from app.adapters.base import (
    AdapterError,
    ChatResult,
    NormalizedChatRequest,
    ProviderAdapter,
    ProviderCfg,
    ResolvedRoute,
    register,
)
from app.core.config import settings

# Dify differs from the OpenAI-compatible wire format. This adapter translates
# the parts that are fully determinable without a live game or Dify instance:
#   - request:  messages[] -> {query, inputs.system_prompt}
#   - blocking: {answer, conversation_id} -> OpenAI chat.completion
#   - stream:   Dify SSE (message/agent_message deltas) -> OpenAI chat chunks
#
# conversation_id is an OPAQUE PASSTHROUGH: the game sends whatever it holds
# (empty on the first turn), the gateway forwards it to Dify and returns Dify's
# conversation_id back so the game can resend it. No DB / mapping table — that
# only matters for cross-provider history, which is deferred to game-migration
# time (and games are currently off-limits).
#
# PRECONDITION: for the 5 Dify games the system prompt lives inside the Dify
# workflow, invisible to the gateway. Provider switching / Dify->TokenMind
# fallback only works once that prompt is extracted into ai_route.system_prompt.


def _chat_messages_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat-messages"):
        return url
    return f"{url}/chat-messages"


def _headers(provider: ProviderCfg) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if provider.api_key:
        h["Authorization"] = f"Bearer {provider.api_key}"
    h.update(provider.extra_headers or {})
    return h


def _last_user_text(messages: list[dict]) -> str:
    """Dify takes a single `query` string, not a messages array."""
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):  # vision-style blocks
                return " ".join(
                    b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
    return ""


def _payload(req: NormalizedChatRequest, route: ResolvedRoute, stream: bool) -> dict:
    inputs: dict = {}
    if route.system_prompt:
        inputs["system_prompt"] = route.system_prompt
    return {
        "inputs": inputs,
        "query": _last_user_text(req.messages),
        "response_mode": "streaming" if stream else "blocking",
        "conversation_id": req.conversation_id or "",
        "user": req.user_id or "ctf-player",
    }


def _openai_message(answer: str, conversation_id: str | None, usage: dict | None) -> dict:
    out: dict = {
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }
        ],
        "usage": usage or {},
    }
    if conversation_id:
        out["conversation_id"] = conversation_id
    return out


def _openai_chunk(delta: str) -> bytes:
    payload = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
    }
    return f"data: {_json.dumps(payload, ensure_ascii=False)}\n\n".encode()


_DONE = b"data: [DONE]\n\n"


def _final_chunk() -> bytes:
    payload = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    return f"data: {_json.dumps(payload)}\n\n".encode()


class DifyChatAdapter(ProviderAdapter):
    kind = "dify_chat"

    async def chat(
        self,
        req: NormalizedChatRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        url = _chat_messages_url(provider.base_url)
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
            answer = data.get("answer", "") or ""
            conv = data.get("conversation_id")
            usage = (data.get("metadata") or {}).get("usage")
            return ChatResult(
                provider_name=provider.name,
                model=route.model,
                json=_openai_message(answer, conv, usage),
                usage=usage,
                conversation_id=conv,
            )

        # Streaming: open here so a bad status raises before any bytes are yielded.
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
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[len("data:"):].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        evt = _json.loads(raw)
                    except Exception:
                        continue
                    etype = evt.get("event")
                    if etype in ("message", "agent_message"):
                        delta = evt.get("answer") or ""
                        if delta:
                            yield _openai_chunk(delta)
                    elif etype == "message_end":
                        break
                yield _final_chunk()
                yield _DONE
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
        raise AdapterError("dify_chat adapter does not support ocr")


register(DifyChatAdapter())
