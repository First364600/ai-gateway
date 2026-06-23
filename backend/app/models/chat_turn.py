from datetime import datetime, timezone

from sqlalchemy import BigInteger, DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ChatTurn(Base):
    """One row per successful AI call — stores what the user sent and what the
    LLM replied, as plain text.  Used as a data source for future guardrails."""

    __tablename__ = "ai_chat_turn"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    slug: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    interaction: Mapped[str] = mapped_column(String(20), nullable=False)  # chat|ocr|workflow|audio
    level: Mapped[int | None] = mapped_column(Integer, nullable=True)
    user_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    conversation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)

    # chat   → last user message from messages[]
    # ocr    → prompt string
    # workflow → json.dumps(inputs)
    # audio  → null
    user_content: Mapped[str | None] = mapped_column(Text, nullable=True)

    # chat non-stream  → choices[0].message.content
    # chat stream      → accumulated SSE delta text
    # ocr              → extracted text string
    # workflow         → first string output value (blocking) or SSE text_chunk
    # audio            → transcription text
    assistant_content: Mapped[str | None] = mapped_column(Text, nullable=True)

    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    model: Mapped[str] = mapped_column(String(100), nullable=False)
