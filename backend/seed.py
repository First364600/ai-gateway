"""Seed providers + routes for all 9 games — runs automatically on container start.

Idempotent (upsert). Provider credentials come from env (see .env.example) and are
written into ai_provider; after this the gateway reads creds from the DB so games
never hold provider keys. Routes use the platform's canonical challenge slugs.

Run manually:  PYTHONPATH=. python seed.py
"""

import asyncio
import os

from sqlalchemy.exc import SQLAlchemyError

from app.core.config import settings
from app.core.database import SessionLocal, engine, init_models
from app.models import Provider, Route


def _dify_key(env_suffix: str) -> str:
    """Read per-app Dify key from env; returns empty string if unset."""
    return os.getenv(f"DIFY_API_KEY_{env_suffix.upper()}", "")


# name -> (kind, base_url, api_key)
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "tokenmind": ("openai_compat", settings.TOKENMIND_BASE_URL, settings.TOKENMIND_API_KEY),
    "tokenmind_vision": ("openai_compat", settings.TOKENMIND_BASE_URL, settings.TOKENMIND_OCR_API_KEY),
    "openrouter": ("openai_compat", settings.OPENROUTER_BASE_URL, settings.OPENROUTER_API_KEY),
    "dify_invoice": ("dify_chat", settings.DIFY_INVOICE_BASE_URL, _dify_key("invoice")),
    "dify_nmail_stage1": ("dify_chat", settings.DIFY_BASE_URL, _dify_key("nmail_stage1")),
    "dify_nmail_stage2": ("dify_chat", settings.DIFY_BASE_URL, _dify_key("nmail_stage2")),
    "dify_atm": ("dify_chat", settings.DIFY_BASE_URL, _dify_key("atm")),
    "dify_summarize": ("dify_workflow", settings.DIFY_WORKFLOW_BASE_URL, _dify_key("summarize")),
}

# (slug, interaction, level, primary, fallback, model, ocr_model)
ROUTES: list[tuple[str, str, int, str, str | None, str, str | None]] = [
    # --- OpenAI-compatible (TokenMind) ---
    ("cv",        "chat",     0, "tokenmind",        None, "ptm-oss-120b",       None),
    ("cv",        "ocr",      0, "tokenmind_vision", None, "ocr/olmocr",         "ocr/olmocr"),
    ("homy",      "chat",     0, "tokenmind",        None, "ptm-oss-120b",       None),
    ("scam",      "chat",     0, "tokenmind",        None, "ptm-oss-120b",       None),
    ("scam",      "ocr",      0, "tokenmind_vision", None, "ocr/olmocr",         "ocr/olmocr"),
    ("skilljack", "chat",     0, "tokenmind",        None, "ptm-oss-120b",       None),
    # --- Dify chat ---
    ("invoice",   "chat",     0, "dify_invoice",     None, "dify",               None),
    ("invoice",   "ocr",      0, "tokenmind_vision", None, "ocr/olmocr",         "ocr/olmocr"),
    ("atm",       "chat",     0, "dify_atm",         None, "dify",               None),
    # nmail: stage1 = level 1, stage2 = level 2; level 0 default → stage1
    ("nmail",     "chat",     0, "dify_nmail_stage1", None, "dify",              None),
    ("nmail",     "chat",     1, "dify_nmail_stage1", None, "dify",              None),
    ("nmail",     "chat",     2, "dify_nmail_stage2", None, "dify",              None),
    # --- Dify workflow ---
    ("summarize", "workflow", 0, "dify_summarize",   None, "summarize",          None),
    # --- Audio + chat (speakerjack: transcribe then analyze) ---
    ("speaker",   "audio",    0, "openrouter",       None, "openai/gpt-4o-transcribe", None),
    ("speaker",   "chat",     0, "openrouter",       None, "openai/gpt-4o-mini", None),
    # --- gpt101 (witch): TokenMind only ---
    ("gpt101",    "chat",     0, "tokenmind",        None, "ptm-oss-120b",             None),
]


async def _upsert_provider(db, name, kind, base_url, api_key):
    row = await db.get(Provider, name)
    if row is None:
        row = Provider(name=name)
        db.add(row)
    row.kind = kind
    row.base_url = base_url
    # Never clobber an existing key with an empty one (lets admin set keys via API).
    if api_key:
        row.api_key = api_key
    row.extra_headers = row.extra_headers or {}


async def _upsert_route(db, slug, interaction, level, primary, fallback, model, ocr_model):
    row = await db.get(Route, (slug, interaction, level))
    if row is None:
        row = Route(slug=slug, interaction=interaction, level=level)
        db.add(row)
    row.primary_provider = primary
    row.fallback_provider = fallback
    row.model = model
    row.ocr_model = ocr_model
    if row.params is None:
        row.params = {}
    if row.enabled is None:
        row.enabled = True
    row.updated_by = "seed"


async def _seed_once():
    await init_models()
    async with SessionLocal() as db:
        for name, (kind, base_url, api_key) in PROVIDERS.items():
            await _upsert_provider(db, name, kind, base_url, api_key)
        for slug, interaction, level, primary, fallback, model, ocr_model in ROUTES:
            await _upsert_route(db, slug, interaction, level, primary, fallback, model, ocr_model)
        await db.commit()


async def main(retries: int = 30, delay: float = 2.0):
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            await _seed_once()
            print(f"Seeded {len(PROVIDERS)} providers + {len(ROUTES)} routes for 10 games.")
            await engine.dispose()
            return
        except (SQLAlchemyError, OSError, ConnectionError) as exc:
            last_exc = exc
            print(f"DB not ready (attempt {attempt}/{retries}): {exc}")
            await asyncio.sleep(delay)
    raise SystemExit(f"Seed failed after {retries} attempts: {last_exc}")


if __name__ == "__main__":
    asyncio.run(main())
