"""Test ai_chat_turn logging for all interactions.

Run from backend/:  PYTHONPATH=. python tests/test_chat_turn.py
Uses in-memory SQLite + MOCK_MODE — no real provider needed.
"""

import asyncio
import hashlib
import os

DB_FILE = "test_chat_history.db"
if os.path.exists(DB_FILE):
    try:
        os.remove(DB_FILE)
    except Exception:
        pass

os.environ.setdefault("DATABASE_URL", f"sqlite+aiosqlite:///{DB_FILE}")
os.environ.setdefault("GATEWAY_GAME_SECRET", "test_secret")
os.environ.setdefault("GATEWAY_ADMIN_SECRET", "test_admin")
os.environ["MOCK_MODE"] = "1"

import httpx

from app.core.database import SessionLocal, init_models
from app.models import Provider, Route


def gh(slug: str) -> dict:
    return {"X-Game-Secret": hashlib.sha256(f"{slug}:test_secret".encode()).hexdigest()}


AH = {"X-Admin-Secret": "test_admin"}

_passed = _failed = 0


def check(name: str, cond: bool) -> None:
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"PASS  {name}")
    else:
        _failed += 1
        print(f"FAIL  {name}")


async def seed() -> None:
    async with SessionLocal() as db:
        db.add(Provider(name="p", kind="openai_compat", base_url="http://x", api_key="", extra_headers={}))
        db.add(Provider(name="pw", kind="dify_workflow", base_url="http://x", api_key="", extra_headers={}))
        for slug, interaction, prov in [
            ("scam", "chat", "p"),
            ("scam", "ocr", "p"),
            ("summarize", "workflow", "pw"),
            ("speaker", "audio", "p"),
        ]:
            db.add(Route(slug=slug, interaction=interaction, level=0,
                         primary_provider=prov, model="m", params={}, enabled=True))
        await db.commit()


async def main() -> None:
    await init_models()
    await seed()

    from app.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:

        # ------------------------------------------------------------------
        # 1. chat non-stream
        # ------------------------------------------------------------------
        await c.post(
            "/v1/games/scam/chat",
            json={"messages": [{"role": "user", "content": "hello world"}], "stream": False, "user_id": "u1"},
            headers=gh("scam"),
        )
        await asyncio.sleep(0.2)

        r = await c.get("/admin/chat-history?slug=scam&limit=10", headers=AH)
        print(f"\n[DEBUG] admin/chat-history?slug=scam: {r.json()}")
        turns = r.json()
        chat_turns = [t for t in turns if t["interaction"] == "chat"]
        check("admin/chat-history returns 200", r.status_code == 200)
        check("chat non-stream: turn saved", len(chat_turns) >= 1)
        if chat_turns:
            t = chat_turns[-1]
            check("chat non-stream: user_content", t["user_content"] == "hello world")
            check("chat non-stream: assistant_content has mock text",
                  t["assistant_content"] and "[mock:scam/chat]" in t["assistant_content"])
            check("chat non-stream: user_id saved", t["user_id"] == "u1")
            check("chat non-stream: slug saved", t["slug"] == "scam")

        # ------------------------------------------------------------------
        # 2. chat streaming
        # ------------------------------------------------------------------
        r = await c.post(
            "/v1/games/scam/chat",
            json={"messages": [{"role": "user", "content": "stream test"}], "stream": True, "user_id": "u2"},
            headers=gh("scam"),
        )
        check("chat stream: 200", r.status_code == 200)
        await asyncio.sleep(0.1)

        r = await c.get("/admin/chat-history?slug=scam&limit=20", headers=AH)
        turns = r.json()
        print(f"\n[DEBUG] admin/chat-history?slug=scam&limit=20: {turns}")
        stream_turns = [t for t in turns if t["interaction"] == "chat" and t.get("user_id") == "u2"]
        check("chat stream: turn saved", len(stream_turns) >= 1)
        if stream_turns:
            t = stream_turns[0]
            check("chat stream: user_content", t["user_content"] == "stream test")
            check("chat stream: assistant_content assembled from SSE",
                  t["assistant_content"] and "[mock:scam/chat]" in t["assistant_content"])

        # ------------------------------------------------------------------
        # 3. ocr
        # ------------------------------------------------------------------
        await c.post(
            "/v1/games/scam/ocr",
            json={"image": "data:image/png;base64,x", "prompt": "extract text please", "user_id": "u3"},
            headers=gh("scam"),
        )
        await asyncio.sleep(0.1)

        r = await c.get("/admin/chat-history?slug=scam&limit=50", headers=AH)
        turns = r.json()
        ocr_turns = [t for t in turns if t["interaction"] == "ocr"]
        check("ocr: turn saved", len(ocr_turns) >= 1)
        if ocr_turns:
            t = ocr_turns[-1]
            check("ocr: user_content is prompt", t["user_content"] == "extract text please")
            check("ocr: assistant_content is extracted text",
                  t["assistant_content"] and "mock-ocr" in t["assistant_content"])

        # ------------------------------------------------------------------
        # 4. workflow (blocking)
        # ------------------------------------------------------------------
        await c.post(
            "/v1/games/summarize/workflow",
            json={"inputs": {"url": "https://example.com"}, "stream": False, "user_id": "u4"},
            headers=gh("summarize"),
        )
        await asyncio.sleep(0.1)

        r = await c.get("/admin/chat-history?slug=summarize&limit=10", headers=AH)
        turns = r.json()
        wf_turns = [t for t in turns if t["interaction"] == "workflow"]
        check("workflow: turn saved", len(wf_turns) >= 1)
        if wf_turns:
            t = wf_turns[-1]
            check("workflow: user_content is JSON inputs",
                  t["user_content"] and "example.com" in t["user_content"])
            check("workflow: assistant_content is output text",
                  t["assistant_content"] and "[mock:summarize/workflow]" in t["assistant_content"])

        # ------------------------------------------------------------------
        # 5. audio
        # ------------------------------------------------------------------
        await c.post(
            "/v1/games/speaker/audio",
            json={"audio": "base64audiodata", "user_id": "u5"},
            headers=gh("speaker"),
        )
        await asyncio.sleep(0.1)

        r = await c.get("/admin/chat-history?slug=speaker&limit=10", headers=AH)
        turns = r.json()
        audio_turns = [t for t in turns if t["interaction"] == "audio"]
        check("audio: turn saved", len(audio_turns) >= 1)
        if audio_turns:
            t = audio_turns[-1]
            check("audio: user_content is null", t["user_content"] is None)
            # mock audio response has no top-level "text" key — assistant_content is None
            check("audio: slug and provider saved", t["slug"] == "speaker" and t["provider"])

        # ------------------------------------------------------------------
        # 6. filter by user_id
        # ------------------------------------------------------------------
        r = await c.get("/admin/chat-history?user_id=u1&limit=10", headers=AH)
        turns = r.json()
        check("filter by user_id=u1: only u1 turns returned",
              all(t["user_id"] == "u1" for t in turns) and len(turns) >= 1)

        # ------------------------------------------------------------------
        # 7. admin auth check
        # ------------------------------------------------------------------
        r = await c.get("/admin/chat-history", headers={"X-Admin-Secret": "wrong"})
        check("admin/chat-history: 401 on bad secret", r.status_code == 401)

    print(f"\n{'='*50}")
    print(f"PASSED {_passed}  FAILED {_failed}")
    if _failed:
        raise SystemExit(1)
    print("ALL CHAT-TURN CHECKS PASSED")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        for suffix in ("", "-shm", "-wal"):
            path = DB_FILE + suffix
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
