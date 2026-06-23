from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    """OpenAI-compatible request the games send to the gateway."""

    messages: list[ChatMessage]
    image: str | None = None  # data-url or base64; gateway attaches as vision block
    level: int | None = None
    conversation_id: str | None = None
    stream: bool = True
    user_id: str | None = None
    params: dict = {}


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
