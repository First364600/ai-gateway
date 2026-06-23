from datetime import datetime, timezone

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ConversationMap(Base):
    """Maps a gateway-issued conversation id to an upstream (Dify) conversation id.

    OpenAI-compatible providers are stateless (the full messages[] is resent each
    turn) so they do not need this. Dify is stateful and keys history by its own
    conversation_id; the gateway translates between the two here.
    """

    __tablename__ = "ai_conversation_map"

    gateway_conv_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    slug: Mapped[str] = mapped_column(String(50), nullable=False)
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    upstream_conv_id: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
