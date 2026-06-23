from datetime import datetime

from pydantic import BaseModel


class ProviderIn(BaseModel):
    kind: str
    base_url: str
    api_key: str = ""
    extra_headers: dict = {}


class ProviderOut(BaseModel):
    name: str
    kind: str
    base_url: str
    has_key: bool
    extra_headers: dict


class RouteUpsert(BaseModel):
    interaction: str = "chat"
    level: int = 0
    primary_provider: str | None = None
    fallback_provider: str | None = None
    model: str | None = None
    ocr_model: str | None = None
    system_prompt: str | None = None
    params: dict | None = None
    enabled: bool | None = None
    updated_by: str | None = None


class RouteOut(BaseModel):
    slug: str
    interaction: str
    level: int
    primary_provider: str
    fallback_provider: str | None
    model: str
    ocr_model: str | None
    enabled: bool
    updated_at: datetime | None
    updated_by: str | None


class CallLogOut(BaseModel):
    id: int
    ts: datetime
    slug: str
    interaction: str
    level: int | None
    provider: str
    model: str | None
    latency_ms: int | None
    status: str
    error: str | None


class ChatTurnOut(BaseModel):
    id: int
    ts: datetime
    slug: str
    interaction: str
    level: int | None
    user_id: str | None
    conversation_id: str | None
    user_content: str | None
    assistant_content: str | None
    provider: str
    model: str
