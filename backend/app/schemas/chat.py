from pydantic import BaseModel, model_validator


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    """OpenAI-compatible request the games send to the gateway."""

    messages: list[ChatMessage]
    image: str | None = None  # data-url or base64; gateway attaches as vision block
    fileUrl: str | None = None  # alias used by invoice game client
    level: int | None = None
    conversation_id: str | None = None
    conversationId: str | None = None  # camelCase alias from invoice game client
    stream: bool = True
    user_id: str | None = None
    params: dict = {}

    @model_validator(mode="after")
    def _normalise_aliases(self) -> "ChatRequest":
        if self.fileUrl and not self.image:
            self.image = self.fileUrl
        if self.conversationId and not self.conversation_id:
            self.conversation_id = self.conversationId
        return self


class OcrRequest(BaseModel):
    image: str
    level: int | None = None
    prompt: str | None = None  # game supplies its own classifier prompt
    user_id: str | None = None


class OcrResponse(BaseModel):
    ok: bool
    ocrText: str


class WorkflowRequest(BaseModel):
    """Dify-workflow run (e.g. web-summarizer)."""

    inputs: dict = {}
    level: int | None = None
    stream: bool = True
    user_id: str | None = None


class AudioRequest(BaseModel):
    """Audio transcription (e.g. speakerjack)."""

    audio: str  # base64
    format: str = "wav"
    options: dict = {}  # response_format, chunking_strategy, known_speaker_*, ...
    level: int | None = None
    user_id: str | None = None
