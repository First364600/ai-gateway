# AI Gateway

ตัวกลาง (router) สำหรับการเรียกใช้ AI/LLM ของทุกเกมในแพลตฟอร์ม AI Trustworthy CHA CTF
ทุกเกมยิงผ่าน gateway แทนการยิงตรงไป provider เอง — gateway ถือ key ทุก provider และ
เลือก provider จาก **routing config ใน DB** เปลี่ยน/สลับ/ปิดได้แบบ realtime โดยเกมไม่ต้อง build ใหม่

## ความสามารถ
- **Routing** ต่อ (game slug, interaction, level) → provider + model
- **Realtime switch**: แก้ config ผ่าน admin endpoint แล้วมีผลภายในไม่กี่วินาที (cache TTL)
- **Fallback**: primary ล่ม → ลอง fallback provider อัตโนมัติ
- **Kill-switch**: ปิด AI ต่อเกมได้ (503 `AI_DISABLED`)
- **Logging/metrics**: ทุก call ลง `ai_call_log` + Prometheus ที่ `/metrics`

## Providers/interactions ที่รองรับ (ครบทุกรูปแบบของ 10 เกม)
- `openai_compat` — TokenMind, OpenRouter, LiteLLM: **chat** (`/chat/completions`), **ocr** (vision), **audio** (`/audio/transcriptions`)
- `dify_chat` — Dify **chat** (`/chat-messages`): แปลง request/response/SSE ↔ OpenAI;
  `conversation_id` เป็น opaque passthrough (ยังไม่มี db/mapping); ยังไม่รองรับ image + คงประวัติข้าม provider
- `dify_workflow` — Dify **workflow** (`/workflows/run`): inject key + response_mode แล้ว passthrough Dify-shape (blocking + SSE)

แมป interaction: chat (dangerous_cv, homy, scam, skillsneak, invoice, nmail, red_bank, witch),
ocr (dangerous_cv, scam), workflow (web-summarizer), audio (speakerjack)

Rate limiting: slowapi (in-memory) — chat/workflow 30/นาที, ocr/audio 20/นาที ต่อ IP

## Mock mode (สำหรับ load test / เดโม)
ตั้ง `MOCK_MODE=1` (+ `MOCK_LATENCY_MS` จำลอง latency) → ทุก interaction คืน canned
response โดยไม่เรียก provider จริง (ไม่ต้องมี key) — ใช้วัด capacity ของ gateway เอง
(routing, auth, DB logging, concurrency). adapter `mock` ทับ provider จริงทุกตัวตอน MOCK_MODE
```bash
MOCK_MODE=1 docker compose up -d --build
```
Load test อยู่ที่ repo `ctf-loadtest/llm_gateway/` (Locust)

## Endpoints
| Method | Path | ใช้ทำอะไร |
|---|---|---|
| POST | `/v1/games/{slug}/chat` | chat (OpenAI-compatible req/resp, +stream, +image) |
| POST | `/v1/games/{slug}/ocr` | vision/OCR primitive (เกมส่ง prompt เอง) |
| POST | `/v1/games/{slug}/workflow` | Dify workflow (web-summarizer) — blocking + SSE |
| POST | `/v1/games/{slug}/audio` | audio transcription (speakerjack) |
| GET | `/admin/routes` · PUT `/admin/routes/{slug}` | จัดการ routing config |
| GET | `/admin/providers` · PUT `/admin/providers/{name}` | จัดการ provider + creds |
| GET | `/admin/logs` | ดู call log |
| GET | `/health` · `/metrics` | health + Prometheus |

Auth: เกมส่ง `X-Game-Secret: sha256(f"{slug}:{GATEWAY_GAME_SECRET}")`; admin ส่ง `X-Admin-Secret`.

## รัน (product-ready — คำสั่งเดียว)
```bash
docker compose up -d --build
```
แค่นี้พอ — DB ขึ้น, สร้างตารางเอง, seed providers + routes ครบ 10 เกมอัตโนมัติ (idempotent,
รอ DB พร้อมเอง), แล้วเปิด API ที่ `http://localhost:8010` (เปลี่ยนด้วย `GATEWAY_PORT`).
สแตก **boot ได้แม้ยังไม่มี .env** (AI calls จะ error จนกว่าจะใส่ provider keys).

สำหรับ deploy จริง: `cp .env.example .env` แล้วใส่ provider keys + ตั้ง secret/password
ให้แข็งแรง แล้ว `docker compose up -d --build` ใหม่ (seed จะอัปเดต key ให้เอง).

Local (นอก Docker):
```bash
cd backend && pip install -r requirements.txt
PYTHONPATH=. python seed.py
PYTHONPATH=. uvicorn app.main:app --reload --port 8000
```

Container: รันแบบ non-root, มี healthcheck + `restart: always`, seed มี retry รอ DB.

## ทดสอบ
```bash
cd backend
PYTHONPATH=. python tests/test_gateway_e2e.py     # routing, สลับ provider, fallback, kill-switch, logging, stream
PYTHONPATH=. python tests/test_dify_adapter.py    # Dify chat <-> OpenAI translation (blocking + SSE)
PYTHONPATH=. python tests/test_workflow_audio.py  # workflow (Dify) + audio (OpenRouter) endpoints
PYTHONPATH=. python tests/test_mock_mode.py       # MOCK_MODE canned responses, no upstream calls
```
(ใช้ in-memory SQLite + fake upstream — ไม่ต้องมี Postgres/ provider จริง)

## เพิ่มเกมใหม่ (migration recipe — จากต้นแบบ scam)
1. ในเกม: เปลี่ยน upstream AI call → `POST {GATEWAY_URL}/v1/games/{slug}/chat` (+`/ocr`) แนบ `X-Game-Secret`
2. ลบ provider key/url ออกจาก config ของเกม เหลือ `GATEWAY_URL` + `GATEWAY_GAME_SECRET`
3. seed `ai_provider` (ถ้ายังไม่มี) + `ai_route` ของ slug นั้น
4. เกม Dify ต้องสกัด system prompt ออกจาก workflow มาใส่ `ai_route.system_prompt` ก่อน fallback/สลับจะใช้ได้
