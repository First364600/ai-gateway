from sqlalchemy import JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class Provider(Base):
    """An upstream AI provider the gateway can route to.

    `kind` selects the adapter: "openai_compat" (TokenMind, OpenRouter) or
    "dify_chat" (Dify). Credentials live here so games never hold provider keys.
    """

    __tablename__ = "ai_provider"

    name: Mapped[str] = mapped_column(String(50), primary_key=True)
    kind: Mapped[str] = mapped_column(String(30), nullable=False)
    base_url: Mapped[str] = mapped_column(String(255), nullable=False)
    api_key: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    extra_headers: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
