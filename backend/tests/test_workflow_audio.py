"""E2E test for the workflow (Dify) and audio (OpenRouter) endpoints.

Run from backend/:  PYTHONPATH=. python tests/test_workflow_audio.py

In-memory SQLite + fake upstreams. Proves the gateway covers the last two call
shapes (web-summarizer = Dify workflow, speakerjack = audio transcription).
"""

import asyncio
import hashlib
import os

os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("GATEWAY_GAME_SECRET", "test_game_secret")
os.environ.setdefault("GATEWAY_ADMIN_SECRET", "test_admin_secret")
os.environ.setdefault("ROUTE_CACHE_TTL", "0")

import httpx

from app.core.database import SessionLocal, init_models
from app.models import Provider, Route

ADMIN = {"X-Admin-Secret": "test_admin_secret"}


def game_headers(slug: str) -> dict:
    return {"X-Game-Secret": hashlib.sha256(f"{slug}:test_game_secret".encode()).hexdigest()}


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


async def seed(db):
    db.add(Provider(name="dify_summarize", kind="dify_workflow", base_url="http://dify/v1", api_key="k", extra_headers={}))
    db.add(Provider(name="openrouter", kind="openai_compat", base_url="http://openrouter/api/v1", api_key="k", extra_headers={}))
    db.add(Route(slug="summarize", interaction="workflow", level=0, primary_provider="dify_summarize", model="wf-app", params={}, enabled=True))
    db.add(Route(slug="speaker", interaction="audio", level=0, primary_provider="openrouter", model="openai/gpt-4o-transcribe", params={}, enabled=True))
    await db.commit()


async def main():
    await init_models()
    async with SessionLocal() as db:
        await seed(db)

    from app.main import app

    captured = {}
    real_post = httpx.AsyncClient.post

    async def fake_post(self, url, *args, **kwargs):
        s = str(url)
        if "/workflows/run" in s:
            captured["wf"] = kwargs.get("json")
            return httpx.Response(200, json={"data": {"outputs": {"text": "summary out"}, "status": "succeeded"}})
        if "/audio/transcriptions" in s:
            captured["audio"] = kwargs.get("json")
            return httpx.Response(200, json={"segments": [{"speaker": "agent", "text": "hello"}]})
        return await real_post(self, url, *args, **kwargs)

    httpx.AsyncClient.post = fake_post
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            # --- workflow (blocking) ---
            r = await c.post("/v1/games/summarize/workflow",
                             json={"inputs": {"url": "http://x"}, "stream": False, "user_id": "u1"},
                             headers=game_headers("summarize"))
            check("workflow 200", r.status_code == 200)
            check("workflow forwards inputs", captured["wf"]["inputs"] == {"url": "http://x"})
            check("workflow sets response_mode=blocking", captured["wf"]["response_mode"] == "blocking")
            check("workflow returns Dify body passthrough", r.json()["data"]["outputs"]["text"] == "summary out")

            # --- audio transcription ---
            r = await c.post("/v1/games/speaker/audio",
                             json={"audio": "BASE64", "format": "wav",
                                   "options": {"response_format": "diarized_json"}, "user_id": "u2"},
                             headers=game_headers("speaker"))
            check("audio 200", r.status_code == 200)
            check("audio injects route model", captured["audio"]["model"] == "openai/gpt-4o-transcribe")
            check("audio sends input_audio", captured["audio"]["input_audio"] == {"data": "BASE64", "format": "wav"})
            check("audio merges options", captured["audio"]["response_format"] == "diarized_json")
            check("audio returns provider segments", r.json()["segments"][0]["text"] == "hello")

            # --- kill-switch still applies to these interactions ---
            await c.put("/admin/routes/summarize", headers=ADMIN, json={"interaction": "workflow", "level": 0, "enabled": False})
            r = await c.post("/v1/games/summarize/workflow", json={"inputs": {}, "stream": False}, headers=game_headers("summarize"))
            check("workflow kill-switch -> 503", r.status_code == 503 and r.json()["detail"]["code"] == "AI_DISABLED")

            # --- auth enforced ---
            r = await c.post("/v1/games/speaker/audio", json={"audio": "x"}, headers={"X-Game-Secret": "bad"})
            check("audio bad secret -> 401", r.status_code == 401)
    finally:
        httpx.AsyncClient.post = real_post

    print("\nALL WORKFLOW/AUDIO CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
