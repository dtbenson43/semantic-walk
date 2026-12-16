"""QA and connectivity tests for dependencies, dataset, LM Studio, and OpenRouter."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from semantic_walk import (
    LM_STUDIO_CHAT_MODEL,
    LM_STUDIO_EMBEDDING_MODEL,
    OPENROUTER_BASE_URL,
    OPENROUTER_MODEL,
    OPENROUTER_PROVIDER,
    build_openrouter_request,
    chat_lm_studio,
    chat_openrouter,
    embed_text,
    embed_texts,
    make_lm_studio_client,
    make_openrouter_client,
)

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "wiki_minilm.ndjson.gz"


def test_required_libraries_importable() -> None:
    import matplotlib
    import openai
    import pandas
    import scipy

    assert all(mod is not None for mod in (np, scipy, pandas, openai, matplotlib, pytest))


def test_wiki_minilm_dataset_readable() -> None:
    assert DATASET_PATH.is_file(), f"Missing dataset at {DATASET_PATH}"
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as fh:
        row = json.loads(fh.readline())

    assert "id" in row
    assert "body" in row
    assert "all-MiniLM-L6-v2" in row
    assert len(row["all-MiniLM-L6-v2"]) == 384


def test_openrouter_request_configuration() -> None:
    messages = [{"role": "user", "content": "Hello"}]
    req = build_openrouter_request(messages)

    assert req["model"] == OPENROUTER_MODEL == "deepseek/deepseek-v4.1-flash-1214"
    assert req["temperature"] == 0.7
    assert req["top_p"] == 0.95
    assert req["max_tokens"] == 512
    assert req["extra_body"]["reasoning"] == {"enabled": False}
    assert req["extra_body"]["provider"] == {
        "only": [OPENROUTER_PROVIDER],
        "allow_fallbacks": False,
    }


def test_openrouter_client_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        make_openrouter_client()

    client = make_openrouter_client(api_key="test-key")
    assert str(client.base_url).rstrip("/") == OPENROUTER_BASE_URL


def test_lm_studio_embedding_live() -> None:
    client = make_lm_studio_client()
    vec = embed_text("semantic walk on wikipedia", client=client)
    assert isinstance(vec, np.ndarray)
    assert vec.dtype == np.float32
    assert vec.shape == (384,)
    assert np.isfinite(vec).all()

    batch = embed_texts(["alpha", "beta"], client=client)
    assert batch.shape == (2, 384)
    assert LM_STUDIO_EMBEDDING_MODEL == "text-embedding-all-minilm-l6-v2@f16"


def test_lm_studio_chat_live() -> None:
    client = make_lm_studio_client()
    response = chat_lm_studio(
        [{"role": "user", "content": "Reply with a single word: pong"}],
        client=client,
        max_tokens=16,
        temperature=0.0,
    )
    content = response.choices[0].message.content
    assert content and content.strip()
    assert LM_STUDIO_CHAT_MODEL == "qwen_qwen3-4b-instruct-2507"


@pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not set in environment",
)
def test_openrouter_chat_live() -> None:
    response = chat_openrouter(
        [{"role": "user", "content": "Reply with a single word: pong"}],
        max_tokens=16,
    )
    message = response.choices[0].message
    assert message.content and message.content.strip()
    assert getattr(message, "reasoning", None) in (None, "")
