from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field


class AdapterError(Exception):
    """Raised when an upstream provider call fails before producing output.

    The dispatcher catches this to try the fallback provider. Once a stream has
    started yielding bytes, errors are NOT recoverable via fallback.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class ProviderCfg:
    name: str
    kind: str
    base_url: str
    api_key: str
    extra_headers: dict = field(default_factory=dict)


@dataclass
class ResolvedRoute:
    """A route row resolved against the DB plus its provider credentials."""

    slug: str
    interaction: str
    level: int | None
    model: str
    ocr_model: str | None
    system_prompt: str | None
    params: dict
    enabled: bool
    primary: ProviderCfg
    fallback: ProviderCfg | None


@dataclass
class NormalizedChatRequest:
    messages: list[dict]  # OpenAI shape: [{"role","content"}, ...]
    image: str | None = None  # data-url or base64
    level: int | None = None
    conversation_id: str | None = None
    stream: bool = True
    user_id: str | None = None
    params: dict = field(default_factory=dict)


@dataclass
class NormalizedWorkflowRequest:
    """Dify-workflow run (e.g. web-summarizer). `inputs` is the workflow's input
    map; the gateway only injects the model/credentials/response_mode."""

    inputs: dict = field(default_factory=dict)
    level: int | None = None
    stream: bool = True
    user_id: str | None = None


@dataclass
class NormalizedAudioRequest:
    """Audio transcription (e.g. speakerjack). `options` carries provider-shaped
    extras (response_format, chunking_strategy, known_speaker_*) so the game
    keeps its diarization semantics; the gateway injects model + credentials."""

    audio: str  # base64
    format: str = "wav"
    options: dict = field(default_factory=dict)
    level: int | None = None
    user_id: str | None = None


@dataclass
class ChatResult:
    """Outcome of one successful adapter call.

    Exactly one of `stream` / `json` is set. For chat, `stream` yields raw SSE
    bytes in OpenAI chat-completions chunk format. For workflow/audio the body is
    passed through in the provider's native shape (no OpenAI equivalent exists).
    """

    provider_name: str
    model: str
    stream: AsyncIterator[bytes] | None = None
    json: dict | None = None
    usage: dict | None = None
    conversation_id: str | None = None


class ProviderAdapter(ABC):
    kind: str

    @abstractmethod
    async def chat(
        self,
        req: NormalizedChatRequest,
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult: ...

    @abstractmethod
    async def ocr(
        self,
        image: str,
        route: ResolvedRoute,
        provider: ProviderCfg,
        prompt: str,
    ) -> str:
        """Run a single vision pass. `prompt` is supplied by the game so its
        own classification semantics (e.g. NOT_SLIP) stay game-side; the gateway
        only owns the provider/model/credentials."""
        ...

    # Optional capabilities — adapters that don't support them inherit a raise.
    async def workflow(
        self,
        req: "NormalizedWorkflowRequest",
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        raise AdapterError(f"provider kind '{self.kind}' does not support workflow")

    async def transcribe(
        self,
        req: "NormalizedAudioRequest",
        route: ResolvedRoute,
        provider: ProviderCfg,
    ) -> ChatResult:
        raise AdapterError(f"provider kind '{self.kind}' does not support transcribe")


_REGISTRY: dict[str, ProviderAdapter] = {}


def register(adapter: ProviderAdapter) -> None:
    _REGISTRY[adapter.kind] = adapter


def get_adapter(kind: str) -> ProviderAdapter:
    try:
        return _REGISTRY[kind]
    except KeyError:
        raise AdapterError(f"No adapter registered for provider kind '{kind}'")
