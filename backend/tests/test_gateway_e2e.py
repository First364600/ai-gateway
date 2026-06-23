"""End-to-end test of the gateway against the ASGI app.

Uses an in-memory SQLite DB and a fake upstream (monkeypatched httpx) so it
needs neither Postgres nor live providers. Proves the headline features:
routing, realtime provider switch, fallback, kill-switch, logging.

Run from backend/:  PYTHONPATH=. python tests/test_gateway_e2e.py
"""

import asyncio
import hashlib
import json
import os

os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("GATEWAY_GAME_SECRET", "test_game_secret")
os.environ.setdefault("GATEWAY_ADMIN_SECRET", "test_admin_secret")
os.environ.setdefault("ROUTE_CACHE_TTL", "0")  # never cache, so switches are instant in test

import httpx

from app.core.database import SessionLocal, init_models
from app.models import Provider, Route

ADMIN = {"X-Admin-Secret": "test_admin_secret"}


def game_headers(slug: str) -> dict:
    secret = hashlib.sha256(f"{slug}:test_game_secret".encode()).hexdigest()
    return {"X-Game-Secret": secret}


# ---- Fake upstream: route by which provider base_url is called ----
class FakeUpstream:
    """Replaces httpx.AsyncClient.post for upstream provider calls."""

    def __init__(self):
        self.calls = []  # list of (url, model)

    def make_response(self, url, payload):
        self.calls.append((url, payload.get("model")))
        if "broken" in url:
            return httpx.Response(500, text="upstream down")
        content = f"reply from {url} as {payload.get('model')}"
        body = {"choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5}}
        return httpx.Response(200, json=body)


async def seed(db):
    db.add(Provider(name="prov_a", kind="openai_compat", base_url="http://prov-a/v1", api_key="k", extra_headers={}))
    db.add(Provider(name="prov_b", kind="openai_compat", base_url="http://prov-b/v1", api_key="k", extra_headers={}))
    db.add(Provider(name="prov_broken", kind="openai_compat", base_url="http://broken/v1", api_key="k", extra_headers={}))
    db.add(Route(slug="scam", interaction="chat", level=0, primary_provider="prov_a",
                 model="model-a", params={}, enabled=True))
    await db.commit()


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


async def main():
    await init_models()
    async with SessionLocal() as db:
        await seed(db)

    from app.main import app

    fake = FakeUpstream()

    real_post = httpx.AsyncClient.post

    async def fake_post(self, url, *args, **kwargs):
        # Only intercept real upstream provider calls (chat/completions endpoints),
        # not the test client's own ASGI POSTs to the gateway.
        if "/chat/completions" in str(url):
            return fake.make_response(str(url), kwargs.get("json") or {})
        return await real_post(self, url, *args, **kwargs)

    httpx.AsyncClient.post = fake_post
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            body = {"messages": [{"role": "user", "content": "hi"}], "stream": False, "level": 1}

            # 1. Basic routing -> prov_a / model-a
            r = await c.post("/v1/games/scam/chat", json=body, headers=game_headers("scam"))
            check("1 chat routes to primary (prov_a)", r.status_code == 200)
            check("1 reply mentions prov-a model-a", "prov-a" in r.json()["choices"][0]["message"]["content"]
                  and "model-a" in r.json()["choices"][0]["message"]["content"])

            # 2. Auth rejected with bad secret
            r = await c.post("/v1/games/scam/chat", json=body, headers={"X-Game-Secret": "wrong"})
            check("2 bad game secret -> 401", r.status_code == 401)

            # 3. Realtime provider switch via admin (no rebuild) -> prov_b / model-b
            r = await c.put("/admin/routes/scam", headers=ADMIN, json={
                "interaction": "chat", "level": 0,
                "primary_provider": "prov_b", "model": "model-b", "updated_by": "test"})
            check("3 admin switch returns 200", r.status_code == 200)
            r = await c.post("/v1/games/scam/chat", json=body, headers=game_headers("scam"))
            check("3 chat now routes to prov_b/model-b",
                  "prov-b" in r.json()["choices"][0]["message"]["content"]
                  and "model-b" in r.json()["choices"][0]["message"]["content"])

            # 4. Fallback: primary broken, fallback prov_a
            await c.put("/admin/routes/scam", headers=ADMIN, json={
                "interaction": "chat", "level": 0,
                "primary_provider": "prov_broken", "fallback_provider": "prov_a", "model": "model-a"})
            r = await c.post("/v1/games/scam/chat", json=body, headers=game_headers("scam"))
            check("4 fallback serves from prov_a after broken primary",
                  r.status_code == 200 and "prov-a" in r.json()["choices"][0]["message"]["content"])

            # 5. Kill-switch
            await c.put("/admin/routes/scam", headers=ADMIN, json={
                "interaction": "chat", "level": 0, "enabled": False})
            r = await c.post("/v1/games/scam/chat", json=body, headers=game_headers("scam"))
            check("5 kill-switch -> 503 AI_DISABLED",
                  r.status_code == 503 and r.json()["detail"]["code"] == "AI_DISABLED")

            # 6. Logs recorded (incl. the broken attempt + fallback)
            r = await c.get("/admin/logs", headers=ADMIN, params={"slug": "scam"})
            statuses = [row["status"] for row in r.json()]
            providers = [row["provider"] for row in r.json()]
            check("6 logs contain an error attempt (broken primary)", "error" in statuses)
            check("6 logs contain prov_broken and prov_a", "prov_broken" in providers and "prov_a" in providers)

            # 7. Metrics exposed
            r = await c.get("/metrics")
            check("7 /metrics exposes counters", r.status_code == 200 and "gateway_ai_calls_total" in r.text)

            # 8. Streaming passthrough (scam default stream=True)
            await c.put("/admin/routes/scam", headers=ADMIN, json={
                "interaction": "chat", "level": 0,
                "primary_provider": "prov_a", "fallback_provider": None,
                "model": "model-a", "enabled": True})

            class FakeStreamResp:
                status_code = 200
                headers = {"content-type": "text/event-stream"}

                async def aiter_raw(self):
                    yield b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
                    yield b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
                    yield b"data: [DONE]\n\n"

                async def aread(self):
                    return b""

                async def aclose(self):
                    return None

            real_send = httpx.AsyncClient.send

            async def fake_send(self, request, *args, **kwargs):
                if "/chat/completions" in str(request.url):
                    return FakeStreamResp()
                return await real_send(self, request, *args, **kwargs)

            httpx.AsyncClient.send = fake_send
            try:
                r = await c.post("/v1/games/scam/chat", json={
                    "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    headers=game_headers("scam"))
                check("8 stream returns SSE content-type",
                      r.headers.get("content-type", "").startswith("text/event-stream"))
                check("8 stream body passes through OpenAI SSE chunks",
                      "delta" in r.text and "[DONE]" in r.text)
            finally:
                httpx.AsyncClient.send = real_send

    finally:
        httpx.AsyncClient.post = real_post

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
