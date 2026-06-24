from typing import List

from dotenv import find_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "AI Trustworthy CHA — AI Gateway"
    APP_ENV: str = "development"

    # Async SQLAlchemy DSN (asyncpg)
    DATABASE_URL: str = "postgresql+asyncpg://gateway_user:password@db:5432/ai_gateway"

    CORS_ORIGINS: List[str] = ["*"]

    # Shared secret used by games to authenticate to the gateway.
    # Games send X-Game-Secret = sha256(f"{slug}:{GATEWAY_GAME_SECRET}").
    GATEWAY_GAME_SECRET: str = "default_gateway_game_secret"

    # Secret for the admin routing-config endpoints (X-Admin-Secret header).
    GATEWAY_ADMIN_SECRET: str = "default_gateway_admin_secret"

    # How long (seconds) a resolved route is cached in-process before re-reading
    # from the DB. Low value => "realtime" provider switching without a rebuild.
    ROUTE_CACHE_TTL: float = 5.0

    # Default outbound timeout for upstream provider calls (seconds).
    UPSTREAM_TIMEOUT: float = 60.0
    UPSTREAM_STREAM_TIMEOUT: float = 300.0

    # Mock mode — every interaction returns a canned response instead of calling
    # a real provider. Lets you load-test the gateway's own capacity (routing,
    # auth, DB logging, concurrency) without keys or hammering real LLMs.
    MOCK_MODE: bool = False
    # Optional simulated upstream latency in mock mode (ms) for realistic load.
    MOCK_LATENCY_MS: int = 0

    # --- Provider credentials, used ONLY by seed.py to populate ai_provider ---
    # After seeding, the gateway reads creds from the DB (ai_provider table).
    TOKENMIND_BASE_URL: str = "https://tokenmind.9meo.uk/v1"
    TOKENMIND_API_KEY: str = ""
    TOKENMIND_OCR_API_KEY: str = ""

    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY: str = ""

    DIFY_BASE_URL: str = "https://dify.aiforthai.in.th/v1"
    # invoice uses a separate Dify instance
    DIFY_INVOICE_BASE_URL: str = "https://agent.abdul.in.th/v1"
    # Dify workflow apps (web-summarizer) — base may differ from the chat base.
    DIFY_WORKFLOW_BASE_URL: str = "https://dify.aiforthai.in.th/v1"

    model_config = SettingsConfigDict(
        env_file=find_dotenv(),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
