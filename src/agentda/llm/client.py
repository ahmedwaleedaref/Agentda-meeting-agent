"""OpenAI-compatible chat client with an on-disk response cache.

Works with a local vLLM server (``http://localhost:8000/v1``) or any OpenAI-compatible provider;
only the config changes. API keys are read from an environment variable, never from files.

Cache: one JSON file per request in ``.cache/llm/``. The key is a hash of
(base_url, model, messages, temperature, max_tokens, extra_body). A hit returns the stored
response without calling the API, so reruns are free and identical and interrupted runs resume.
"""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

CACHE_DIR = Path(".cache/llm")

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLMConfig(BaseModel):
    """Connection and sampling settings for one model."""

    base_url: str
    api_key_env: str  # name of the environment variable holding the API key
    model: str
    temperature: float = 0.0
    max_tokens: int = 4096
    extra_body: dict[str, Any] = Field(default_factory=dict)  # extra sampling params, e.g. {"top_p": 0.9}
    hardware: str | None = None  # free text, e.g. "1x A100 80GB"; only recorded, never sent to the API

    @property
    def api_key(self) -> str:
        """The API key, read from the environment variable ``api_key_env``."""
        raise NotImplementedError


def cache_key(messages: list[Message], cfg: LLMConfig) -> str:
    """Hash of (base_url, model, messages, temperature, max_tokens, extra_body)."""
    raise NotImplementedError


def chat(messages: list[Message], cfg: LLMConfig) -> tuple[str, dict[str, Any]]:
    """Send one chat completion request, or return the cached response.

    Returns ``(text, usage)``; ``usage`` has ``prompt_tokens``, ``completion_tokens``,
    ``latency_s`` and ``cache_hit``.
    """
    raise NotImplementedError
