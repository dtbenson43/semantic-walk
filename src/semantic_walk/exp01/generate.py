"""Resumable inference runner for Experiment 01 (Qwen pilot and locked DeepSeek replication)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from openai import APIError, APITimeoutError, APIConnectionError, BadRequestError, OpenAI

from semantic_walk.clients import (
    LM_STUDIO_CHAT_MODEL,
    OPENROUTER_MODEL,
    build_openrouter_request,
    make_lm_studio_client,
    make_openrouter_client,
)
from semantic_walk.exp01.manifest import EXECUTION_ORDER_SEED

DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 512
DEFAULT_MAX_RETRIES = 2


def build_execution_order(
    stimuli: Sequence[dict[str, Any]],
    *,
    seed: int = EXECUTION_ORDER_SEED,
) -> list[dict[str, Any]]:
    """Return a deterministic randomized execution order over all stimuli."""
    rng = np.random.default_rng(np.random.SeedSequence([seed]))
    indices = rng.permutation(len(stimuli))
    return [stimuli[int(i)] for i in indices]


def response_key(block_id: str, condition: str, model_id: str) -> tuple[str, str, str]:
    return (block_id, condition, model_id)


def load_completed_keys(responses_path: Path) -> set[tuple[str, str, str]]:
    """Return (block_id, condition, model_id) keys that already succeeded in responses.jsonl."""
    if not responses_path.is_file():
        return set()
    completed: set[tuple[str, str, str]] = set()
    with responses_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "ok":
                completed.add(response_key(row["block_id"], row["condition"], row["model_id"]))
    return completed


def _word_count(text: str | None) -> int:
    return len(text.split()) if text else 0


def run_generation(
    stimuli: Sequence[dict[str, Any]],
    *,
    backend: str = "lm_studio",
    model_id: str | None = None,
    responses_path: Path = Path("experiments/01/responses.jsonl"),
    execution_seed: int = EXECUTION_ORDER_SEED,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_workers: int = 1,
    client: OpenAI | None = None,
) -> dict[str, int]:
    """Execute resumable single-turn completions for all stimuli without overwriting completed runs."""
    if backend not in ("lm_studio", "openrouter"):
        raise ValueError(f"Unsupported backend: {backend!r}")

    resolved_model = model_id or (
        LM_STUDIO_CHAT_MODEL if backend == "lm_studio" else OPENROUTER_MODEL
    )
    active_client = client or (
        make_lm_studio_client() if backend == "lm_studio" else make_openrouter_client()
    )

    ordered = build_execution_order(stimuli, seed=execution_seed)
    completed = load_completed_keys(responses_path)
    responses_path.parent.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[int, dict[str, Any]]] = []
    counts = {"skipped": 0, "ok": 0, "error": 0}
    for exec_pos, stim in enumerate(ordered):
        key = response_key(stim["block_id"], stim["condition"], resolved_model)
        if key in completed:
            counts["skipped"] += 1
        else:
            pending.append((exec_pos, stim))

    if not pending:
        return counts

    def _run_one(exec_pos: int, stim: dict[str, Any]) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": stim["system_message"]},
            {"role": "user", "content": stim["user_message"]},
        ]
        walk_seed = int(stim["walk_seed"])
        seed_accepted = True
        attempts: list[dict[str, Any]] = []
        response_obj = None
        final_error: str | None = None

        for attempt_num in range(1, max_retries + 2):
            t0 = time.perf_counter()
            try:
                if backend == "lm_studio":
                    req_kwargs: dict[str, Any] = {
                        "model": resolved_model,
                        "messages": messages,
                        "temperature": temperature,
                        "top_p": top_p,
                        "max_tokens": max_tokens,
                    }
                    if seed_accepted:
                        req_kwargs["seed"] = walk_seed
                    response_obj = active_client.chat.completions.create(**req_kwargs)
                else:
                    req_kwargs = build_openrouter_request(
                        messages,
                        model=resolved_model,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                    )
                    if seed_accepted:
                        req_kwargs["seed"] = walk_seed
                    response_obj = active_client.chat.completions.create(**req_kwargs)

                attempts.append(
                    {
                        "attempt": attempt_num,
                        "status": "ok",
                        "latency_s": round(time.perf_counter() - t0, 4),
                        "seed_passed": seed_accepted,
                    }
                )
                final_error = None
                break
            except BadRequestError as exc:
                msg = str(exc)
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "status": "bad_request",
                        "error": msg,
                        "latency_s": round(time.perf_counter() - t0, 4),
                        "seed_passed": seed_accepted,
                    }
                )
                if seed_accepted and "seed" in msg.lower():
                    seed_accepted = False
                    continue
                final_error = msg
                break
            except (APIConnectionError, APITimeoutError, APIError, OSError) as exc:
                final_error = f"{type(exc).__name__}: {exc}"
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "status": "error",
                        "error": final_error,
                        "latency_s": round(time.perf_counter() - t0, 4),
                        "seed_passed": seed_accepted,
                    }
                )
                if attempt_num <= max_retries:
                    time.sleep(min(2.0 * attempt_num, 5.0))

        if response_obj is not None:
            choice = response_obj.choices[0]
            content = choice.message.content or ""
            reasoning_text = getattr(choice.message, "reasoning", None)
            usage = response_obj.usage
            return {
                "stimulus_id": stim["stimulus_id"],
                "block_id": stim["block_id"],
                "prompt_id": stim["prompt_id"],
                "anchor": stim["anchor"],
                "walk_seed": walk_seed,
                "condition": stim["condition"],
                "backend": backend,
                "model_id": resolved_model,
                "resolved_model": getattr(response_obj, "model", resolved_model),
                "response_id": getattr(response_obj, "id", None),
                "execution_position": exec_pos,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "status": "ok",
                "finish_reason": choice.finish_reason,
                "truncated": choice.finish_reason == "length",
                "response_text": content,
                "response_chars": len(content),
                "response_words": _word_count(content),
                "reasoning_returned": bool(reasoning_text),
                "usage": {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                    "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                    "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
                },
                "generation_params": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                    "seed": walk_seed if seed_accepted else None,
                    "seed_accepted": seed_accepted,
                },
                "attempts": attempts,
                "system_message": stim["system_message"],
                "user_message": stim["user_message"],
            }
        return {
            "stimulus_id": stim["stimulus_id"],
            "block_id": stim["block_id"],
            "prompt_id": stim["prompt_id"],
            "anchor": stim["anchor"],
            "walk_seed": walk_seed,
            "condition": stim["condition"],
            "backend": backend,
            "model_id": resolved_model,
            "execution_position": exec_pos,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "status": "error",
            "error": final_error,
            "attempts": attempts,
        }

    write_lock = threading.Lock()
    with responses_path.open("a", encoding="utf-8") as out_fh:
        if max_workers <= 1:
            for exec_pos, stim in pending:
                record = _run_one(exec_pos, stim)
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()
                counts["ok" if record["status"] == "ok" else "error"] += 1
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_run_one, exec_pos, stim) for exec_pos, stim in pending]
                for fut in as_completed(futures):
                    record = fut.result()
                    with write_lock:
                        out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        counts["ok" if record["status"] == "ok" else "error"] += 1

    return counts
