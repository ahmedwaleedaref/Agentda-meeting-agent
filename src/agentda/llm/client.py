"""OpenAI-compatible chat client with an on-disk response cache.

Works with a local vLLM server (``http://localhost:8000/v1``) or any OpenAI-compatible provider;
only the config changes. API keys are read from an environment variable, never from files.

Cache: one JSON file per request in ``.cache/llm/``. The key is a hash of
(base_url, model, messages, temperature, max_tokens, extra_body). A hit returns the stored
response without calling the API, so reruns are free and identical and interrupted runs resume.
Only successful responses are cached; errors are raised and never stored.

Retries: the ``openai`` SDK retries the same endpoint on connection errors, timeouts, 408, 409,
429 and 5xx with exponential backoff. There is no fallback to another provider: one run = one model.
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

CACHE_DIR = Path(".cache/llm")
TIMEOUT_S = 600.0  # one request; a long meeting with 4096 output tokens can take a few minutes
MAX_RETRIES = 3

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLMConfig(BaseModel):
    """Connection and sampling settings for one model."""

    base_url: str
    api_key_env: str  # name of the environment variable holding the API key
    model: str
    temperature: float = 0.0
    max_tokens: int = 4096
    extra_body: dict[str, Any] = Field(default_factory=dict)  # extra request params, e.g. {"top_p": 0.9}
    hardware: str | None = None  # free text, e.g. "1x A100 80GB"; only recorded, never sent to the API

    @property
    def api_key(self) -> str:
        """The API key, read from the environment variable ``api_key_env``."""
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"environment variable {self.api_key_env} is not set "
                f"(for a local vLLM server without --api-key any value works, e.g. {self.api_key_env}=none)"
            )
        return key


def cache_key(messages: list[Message], cfg: LLMConfig) -> str:
    """Hash of (base_url, model, messages, temperature, max_tokens, extra_body)."""
    request = {
        "base_url": cfg.base_url,
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "extra_body": cfg.extra_body,
    }
    #ensure_ascii=false that non-asci characters will not be converted good for performence .
    text = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _write_cache(path: Path, entry: dict[str, Any]) -> None:
    """Write via a temp file + rename, so an interrupted write never leaves a broken cache file."""
    #read about atomic write if you want to understand this code 
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def chat(messages: list[Message], cfg: LLMConfig) -> tuple[str, dict[str, Any]]:
    """Send one chat completion request, or return the cached response.

    Returns ``(text, usage)``; ``usage`` has ``prompt_tokens``, ``completion_tokens``,
    ``latency_s``, ``cache_hit``, ``finish_reason`` (``"length"`` = cut off by ``max_tokens``) and
    ``cache_key`` (the full prompt and answer are in ``.cache/llm/<cache_key>.json``).
    On a cache hit the token counts are those of the original call and ``latency_s`` is 0.
    Only ``message.content`` is returned; separate reasoning output (thinking models) is ignored.
    """
    key = cache_key(messages, cfg)
    path = _cache_path(key)

    if path.exists():
        entry = json.loads(path.read_text(encoding="utf-8"))
        usage = {
            "prompt_tokens": entry["prompt_tokens"],
            "completion_tokens": entry["completion_tokens"],
            "latency_s": 0.0,
            "cache_hit": True,
            "finish_reason": entry["finish_reason"],
            "cache_key": key,
        }
        return entry["text"], usage

    client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=TIMEOUT_S, max_retries=MAX_RETRIES)
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=cfg.model,
        messages=messages,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        extra_body=cfg.extra_body,
    )
    latency_s = time.perf_counter() - start

    choice = response.choices[0]
    text = choice.message.content
    if text is None:  # e.g. a thinking model that spent all max_tokens on reasoning
        text = ""

    prompt_tokens = 0
    completion_tokens = 0
    if response.usage is not None:
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens

    entry = {
        "request": {
            "base_url": cfg.base_url,
            "model": cfg.model,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "extra_body": cfg.extra_body,
            "messages": messages,
        },
        "text": text,
        "finish_reason": choice.finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_s": round(latency_s, 3),
        "served_model": response.model,
    }
    _write_cache(path, entry)

    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_s": round(latency_s, 3),
        "cache_hit": False,
        "finish_reason": choice.finish_reason,
        "cache_key": key,
    }
    return text, usage
