"""OpenAI-compatible client factories and helpers for LM Studio and OpenRouter."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from openai.types.chat import ChatCompletion

# LM Studio defaults
LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
LM_STUDIO_API_KEY = "lm-studio"
LM_STUDIO_CHAT_MODEL = "qwen_qwen3-4b-instruct-2507"
LM_STUDIO_EMBEDDING_MODEL = "text-embedding-all-minilm-l6-v2@f16"

# OpenRouter defaults
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214"
# DeepInfra FP8 endpoint: supports toggling/disabling reasoning, FP8 weights, 100% uptime.
OPENROUTER_PROVIDER = "deepinfra/fp8"
OPENROUTER_TEMPERATURE = 0.7
OPENROUTER_TOP_P = 0.95
OPENROUTER_MAX_TOKENS = 512
OPENROUTER_REASONING: dict[str, Any] = {"enabled": False}


def _read_dotenv_var(name: str, dotenv_path: Path | None = None) -> str | None:
    """Read a single key from a local .env file if present."""
    path = dotenv_path or (Path.cwd() / ".env")
    if not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            cleaned = value.strip().strip("'\"")
            return cleaned or None
    return None


def make_lm_studio_client(
    *,
    base_url: str | None = None,
    api_key: str = LM_STUDIO_API_KEY,
    **kwargs: Any,
) -> OpenAI:
    """Create an OpenAI client pointed at the local LM Studio server."""
    resolved_url = base_url or os.environ.get("LM_STUDIO_BASE_URL") or LM_STUDIO_BASE_URL
    return OpenAI(base_url=resolved_url, api_key=api_key, **kwargs)


def make_openrouter_client(
    *,
    api_key: str | None = None,
    base_url: str = OPENROUTER_BASE_URL,
    **kwargs: Any,
) -> OpenAI:
    """Create an OpenAI client pointed at OpenRouter."""
    resolved_key = (
        api_key
        or os.environ.get("OPENROUTER_API_KEY")
        or _read_dotenv_var("OPENROUTER_API_KEY")
    )
    if not resolved_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Export it in your environment or add it to .env."
        )
    return OpenAI(base_url=base_url, api_key=resolved_key, **kwargs)


def build_openrouter_request(
    messages: Sequence[dict[str, Any]],
    *,
    model: str = OPENROUTER_MODEL,
    temperature: float = OPENROUTER_TEMPERATURE,
    top_p: float = OPENROUTER_TOP_P,
    max_tokens: int = OPENROUTER_MAX_TOKENS,
    extra_body: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build chat.completions.create kwargs for OpenRouter with reasoning disabled and provider pinned."""
    merged_extra_body: dict[str, Any] = {
        "reasoning": dict(OPENROUTER_REASONING),
        "provider": {
            "only": [OPENROUTER_PROVIDER],
            "allow_fallbacks": False,
        },
    }
    if extra_body:
        merged_extra_body.update(extra_body)

    return {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "extra_body": merged_extra_body,
        **kwargs,
    }


def chat_lm_studio(
    messages: Sequence[dict[str, Any]],
    *,
    model: str = LM_STUDIO_CHAT_MODEL,
    client: OpenAI | None = None,
    **kwargs: Any,
) -> ChatCompletion:
    """Run a chat completion against LM Studio."""
    active_client = client or make_lm_studio_client()
    return active_client.chat.completions.create(
        model=model,
        messages=list(messages),
        **kwargs,
    )


def embed_texts(
    texts: Sequence[str],
    *,
    model: str = LM_STUDIO_EMBEDDING_MODEL,
    client: OpenAI | None = None,
) -> np.ndarray:
    """Embed one or more strings with LM Studio and return a float32 array of shape (n, dim)."""
    active_client = client or make_lm_studio_client()
    response = active_client.embeddings.create(model=model, input=list(texts))
    vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
    return np.asarray(vectors, dtype=np.float32)


def embed_text(
    text: str,
    *,
    model: str = LM_STUDIO_EMBEDDING_MODEL,
    client: OpenAI | None = None,
) -> np.ndarray:
    """Embed a single string with LM Studio and return a 1-D float32 vector."""
    return embed_texts([text], model=model, client=client)[0]


def chat_openrouter(
    messages: Sequence[dict[str, Any]],
    *,
    client: OpenAI | None = None,
    **kwargs: Any,
) -> ChatCompletion:
    """Run a chat completion against OpenRouter with DeepSeek V4.1 Flash and reasoning disabled."""
    active_client = client or make_openrouter_client()
    request = build_openrouter_request(messages, **kwargs)
    return active_client.chat.completions.create(**request)
