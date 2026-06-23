from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Route(Base):
    """Routing config: (game slug, interaction, level) -> provider + model.

    `level` is nullable; a row with level=NULL is the default for the slug when
    no exact-level row matches. Changing a row switches the provider for the
    next request (subject to the in-process cache TTL) with no game rebuild.
    """

    __tablename__ = "ai_route"

    slug: Mapped[str] = mapped_column(String(50), primary_key=True)
    interaction: Mapped[str] = mapped_column(String(20), primary_key=True, default="chat")
    # Use 0 as the "default / any level" sentinel so it can sit in the PK.
    level: Mapped[int] = mapped_column(Integer, primary_key=True, default=0)

    primary_provider: Mapped[str] = mapped_column(String(50), nullable=False)
    fallback_provider: Mapped[str | None] = mapped_column(String(50), nullable=True)

    model: Mapped[str] = mapped_column(String(100), nullable=False)
    ocr_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    system_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    params: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )
    updated_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
