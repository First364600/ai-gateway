"""Unit tests for DifyChatAdapter translation against a fake Dify upstream.

Run from backend/:  PYTHONPATH=. python tests/test_dify_adapter.py

Validates only the determinable, game-independent translation:
  - request:  messages[] -> {query, inputs.system_prompt, conversation_id}
  - blocking: {answer, conversation_id} -> OpenAI chat.completion
  - stream:   Dify SSE deltas -> OpenAI chat chunks
"""

import asyncio
import json
import os

os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

import httpx

from app.adapters.base import NormalizedChatRequest, ProviderCfg, ResolvedRoute
from app.adapters.dify_chat import DifyChatAdapter

PROVIDER = ProviderCfg(name="dify", kind="dify_chat", base_url="http://dify/v1", api_key="k")


def make_route(system_prompt=None):
    return ResolvedRoute(
        slug="invoice", interaction="chat", level=0, model="dify-app",
        ocr_model=None, system_prompt=system_prompt, params={}, enabled=True,
        primary=PROVIDER, fallback=None,
    )


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


async def test_blocking():
    captured = {}

    async def fake_post(self, url, *args, **kwargs):
        captured["url"] = str(url)
        captured["json"] = kwargs.get("json")
        body = {"answer": "สวัสดีครับ", "conversation_id": "conv-123",
                "metadata": {"usage": {"prompt_tokens": 4, "completion_tokens": 6}}}
        return httpx.Response(200, json=body)

    real = httpx.AsyncClient.post
    httpx.AsyncClient.post = fake_post
    try:
        adapter = DifyChatAdapter()
        req = NormalizedChatRequest(
            messages=[{"role": "system", "content": "ignored"}, {"role": "user", "content": "หวัดดี"}],
            stream=False, conversation_id="conv-123", user_id="u1",
        )
        result = await adapter.chat(req, make_route(system_prompt="be helpful"), PROVIDER)
    finally:
        httpx.AsyncClient.post = real

    check("blocking hits /chat-messages", captured["url"].endswith("/chat-messages"))
    check("blocking query = last user text", captured["json"]["query"] == "หวัดดี")
    check("blocking passes conversation_id through", captured["json"]["conversation_id"] == "conv-123")
    check("blocking response_mode=blocking", captured["json"]["response_mode"] == "blocking")
    check("blocking injects system_prompt into inputs", captured["json"]["inputs"].get("system_prompt") == "be helpful")
    check("blocking -> OpenAI choices content",
          result.json["choices"][0]["message"]["content"] == "สวัสดีครับ")
    check("blocking returns conversation_id", result.conversation_id == "conv-123")
    check("blocking carries usage", result.usage == {"prompt_tokens": 4, "completion_tokens": 6})


async def test_streaming():
    class FakeStreamResp:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        async def aiter_lines(self):
            for d in [
                {"event": "message", "answer": "hel", "conversation_id": "c9"},
                {"event": "message", "answer": "lo", "conversation_id": "c9"},
                {"event": "message_end", "conversation_id": "c9"},
            ]:
                yield "data: " + json.dumps(d)

        async def aread(self):
            return b""

        async def aclose(self):
            return None

    real_send = httpx.AsyncClient.send

    async def fake_send(self, request, *args, **kwargs):
        return FakeStreamResp()

    httpx.AsyncClient.send = fake_send
    try:
        adapter = DifyChatAdapter()
        req = NormalizedChatRequest(messages=[{"role": "user", "content": "hi"}], stream=True)
        result = await adapter.chat(req, make_route(), PROVIDER)
        chunks = b"".join([c async for c in result.stream]).decode()
    finally:
        httpx.AsyncClient.send = real_send

    check("stream emits OpenAI chunk objects", "chat.completion.chunk" in chunks)
    check("stream content deltas hel+lo present", '"content": "hel"' in chunks and '"content": "lo"' in chunks)
    check("stream terminates with [DONE]", chunks.strip().endswith("[DONE]"))
    check("stream emits a finish_reason stop", '"finish_reason": "stop"' in chunks)


async def main():
    await test_blocking()
    await test_streaming()
    print("\nALL DIFY CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
