"""MOCK_MODE: every interaction returns a canned response with NO upstream call.

Run from backend/:  PYTHONPATH=. python tests/test_mock_mode.py
"""

import asyncio
import hashlib
import os

os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("GATEWAY_GAME_SECRET", "test_game_secret")
os.environ["MOCK_MODE"] = "1"

import httpx

from app.core.database import SessionLocal, init_models
from app.models import Provider, Route


def gh(slug):
    return {"X-Game-Secret": hashlib.sha256(f"{slug}:test_game_secret".encode()).hexdigest()}


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


async def seed(db):
    # Provider creds are irrelevant in MOCK_MODE, but routes must exist.
    db.add(Provider(name="x", kind="openai_compat", base_url="http://unused", api_key="", extra_headers={}))
    db.add(Provider(name="xw", kind="dify_workflow", base_url="http://unused", api_key="", extra_headers={}))
    for slug, interaction, prov, model in [
        ("scam", "chat", "x", "m"), ("scam", "ocr", "x", "m"),
        ("summarize", "workflow", "xw", "m"), ("speaker", "audio", "x", "m"),
    ]:
        db.add(Route(slug=slug, interaction=interaction, level=0, primary_provider=prov, model=model, params={}, enabled=True))
    await db.commit()


async def main():
    await init_models()
    async with SessionLocal() as db:
        await seed(db)
    from app.main import app

    # Guard: ensure NO real network call happens in mock mode.
    real_post = httpx.AsyncClient.post

    async def guard(self, url, *a, **k):
        if any(p in str(url) for p in ("chat/completions", "chat-messages", "workflows/run", "audio/transcriptions")):
            raise AssertionError(f"MOCK_MODE made a real upstream call: {url}")
        return await real_post(self, url, *a, **k)

    httpx.AsyncClient.post = guard
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            r = await c.post("/v1/games/scam/chat", json={"messages": [{"role": "user", "content": "hi"}], "stream": False}, headers=gh("scam"))
            check("chat 200 + mock content", r.status_code == 200 and "[mock:scam/chat]" in r.json()["choices"][0]["message"]["content"])

            r = await c.post("/v1/games/scam/chat", json={"messages": [{"role": "user", "content": "hi"}], "stream": True}, headers=gh("scam"))
            check("chat stream mock + [DONE]", "[mock:scam/chat]" in r.text and "[DONE]" in r.text)

            r = await c.post("/v1/games/scam/ocr", json={"image": "data:x", "prompt": "p"}, headers=gh("scam"))
            check("ocr 200 + mock text", r.status_code == 200 and "mock-ocr" in r.json()["ocrText"])

            r = await c.post("/v1/games/summarize/workflow", json={"inputs": {}, "stream": False}, headers=gh("summarize"))
            check("workflow 200 + mock output", r.status_code == 200 and "mock" in r.json()["data"]["outputs"]["text"])

            r = await c.post("/v1/games/speaker/audio", json={"audio": "x"}, headers=gh("speaker"))
            check("audio 200 + mock segment", r.status_code == 200 and "mock-transcript" in r.json()["segments"][0]["text"])
    finally:
        httpx.AsyncClient.post = real_post

    print("\nALL MOCK-MODE CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
