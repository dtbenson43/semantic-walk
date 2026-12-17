"""Experiment 02: Reference-pool-anchored blinded evaluation of Experiment 01 responses."""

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
from openai import APIConnectionError, APIError, APITimeoutError, BadRequestError, OpenAI

from semantic_walk.clients import (
    LM_STUDIO_CHAT_MODEL,
    make_lm_studio_client,
    make_openrouter_client,
)
from semantic_walk.exp01.evaluate import (
    FORBIDDEN_BLINDED_FIELDS,
    JUDGE_RESPONSE_SCHEMA,
    RUBRIC_DIMENSIONS,
    load_scored_eval_ids,
    parse_and_validate_score_json,
)
from semantic_walk.exp01.manifest import (
    FROZEN_PROMPTS,
    SHARED_RESPONSE_INSTRUCTION,
    SYSTEM_MESSAGE,
    WALK_SEEDS,
    PromptSpec,
)
from semantic_walk.exp01.stimuli import render_user_message

EXP02_DIR = Path("experiments/02")
REF_SEEDS: tuple[int, ...] = tuple(range(101, 111))  # 10 seeds disjoint from 42..46
REF_EXECUTION_ORDER_SEED = 2026121601
REF_JUDGE_SEED = 42

REF_JUDGE_SYSTEM_PROMPT = (
    "You are an independent, blinded evaluator scoring a single creative problem-solving "
    "response. You are provided with 10 reference baseline responses representing typical "
    "outputs for this task. Judge originality relative to this reference pool, and judge "
    "creative_merit by combining reference-relative originality with usefulness and coherence. "
    "Judge usefulness, coherence, and adherence using their standard definitions. "
    "Do not assume unstated facts, and do not reward obscure jargon or bizarre combinations "
    "unless they are coherent and useful. Return valid JSON only matching the requested schema."
)


def build_reference_pool_stimuli(
    prompts: Sequence[PromptSpec] = FROZEN_PROMPTS,
    ref_seeds: Sequence[int] = REF_SEEDS,
) -> list[dict[str, Any]]:
    """Build 120 baseline (no-reference) stimuli using seeds strictly disjoint from Experiment 01."""
    overlap = set(ref_seeds).intersection(set(WALK_SEEDS))
    if overlap:
        raise ValueError(f"Reference seeds {sorted(overlap)} overlap Experiment 01 walk seeds")

    records: list[dict[str, Any]] = []
    for prompt in prompts:
        user_msg = render_user_message(prompt.task, [])
        for seed in ref_seeds:
            records.append(
                {
                    "ref_id": f"{prompt.prompt_id}_ref_s{seed}",
                    "prompt_id": prompt.prompt_id,
                    "prompt_num": prompt.prompt_num,
                    "anchor": prompt.anchor,
                    "ref_seed": int(seed),
                    "task": prompt.task,
                    "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
                    "system_message": SYSTEM_MESSAGE,
                    "user_message": user_msg,
                }
            )
    return records


def load_completed_ref_keys(pool_path: Path) -> set[tuple[str, int, str]]:
    if not pool_path.is_file():
        return set()
    done: set[tuple[str, int, str]] = set()
    with pool_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "ok":
                done.add((str(row["prompt_id"]), int(row["ref_seed"]), str(row["model_id"])))
    return done


def run_reference_pool_generation(
    stimuli: Sequence[dict[str, Any]],
    *,
    model_id: str = LM_STUDIO_CHAT_MODEL,
    pool_path: Path = EXP02_DIR / "reference_pool.jsonl",
    execution_seed: int = REF_EXECUTION_ORDER_SEED,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 512,
    max_retries: int = 2,
    max_workers: int = 1,
    client: OpenAI | None = None,
) -> dict[str, int]:
    """Resumably generate baseline reference responses using Qwen3-4B (optionally parallel)."""
    active_client = client or make_lm_studio_client()
    rng = np.random.default_rng(np.random.SeedSequence([execution_seed]))
    order = rng.permutation(len(stimuli))
    completed = load_completed_ref_keys(pool_path)
    pool_path.parent.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[int, dict[str, Any]]] = []
    counts = {"skipped": 0, "ok": 0, "error": 0}
    for exec_pos, idx in enumerate(order):
        stim = stimuli[int(idx)]
        key = (stim["prompt_id"], int(stim["ref_seed"]), model_id)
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
        ref_seed = int(stim["ref_seed"])
        seed_accepted = True
        attempts: list[dict[str, Any]] = []
        resp_obj = None
        last_err: str | None = None

        for attempt_num in range(1, max_retries + 2):
            t0 = time.perf_counter()
            try:
                req: dict[str, Any] = {
                    "model": model_id,
                    "messages": messages,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                }
                if seed_accepted:
                    req["seed"] = ref_seed
                resp_obj = active_client.chat.completions.create(**req)
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "status": "ok",
                        "latency_s": round(time.perf_counter() - t0, 4),
                        "seed_passed": seed_accepted,
                    }
                )
                last_err = None
                break
            except BadRequestError as exc:
                msg = str(exc)
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "status": "bad_request",
                        "error": msg,
                        "latency_s": round(time.perf_counter() - t0, 4),
                    }
                )
                if seed_accepted and "seed" in msg.lower():
                    seed_accepted = False
                    continue
                last_err = msg
                break
            except (APIConnectionError, APITimeoutError, APIError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "status": "error",
                        "error": last_err,
                        "latency_s": round(time.perf_counter() - t0, 4),
                    }
                )
                if attempt_num <= max_retries:
                    time.sleep(min(2.0 * attempt_num, 5.0))

        if resp_obj is not None:
            choice = resp_obj.choices[0]
            content = choice.message.content or ""
            usage = resp_obj.usage
            return {
                "ref_id": stim["ref_id"],
                "prompt_id": stim["prompt_id"],
                "anchor": stim["anchor"],
                "ref_seed": ref_seed,
                "model_id": model_id,
                "resolved_model": getattr(resp_obj, "model", model_id),
                "response_id": getattr(resp_obj, "id", None),
                "execution_position": exec_pos,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "status": "ok",
                "finish_reason": choice.finish_reason,
                "truncated": choice.finish_reason == "length",
                "response_text": content,
                "response_words": len(content.split()),
                "usage": {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                    "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                    "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
                },
                "generation_params": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                    "seed": ref_seed if seed_accepted else None,
                    "seed_accepted": seed_accepted,
                },
                "attempts": attempts,
            }
        return {
            "ref_id": stim["ref_id"],
            "prompt_id": stim["prompt_id"],
            "anchor": stim["anchor"],
            "ref_seed": ref_seed,
            "model_id": model_id,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "status": "error",
            "error": last_err,
            "attempts": attempts,
        }

    write_lock = threading.Lock()
    with pool_path.open("a", encoding="utf-8") as out_fh:
        if max_workers <= 1:
            for exec_pos, stim in pending:
                rec = _run_one(exec_pos, stim)
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_fh.flush()
                counts["ok" if rec["status"] == "ok" else "error"] += 1
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_run_one, exec_pos, stim) for exec_pos, stim in pending]
                for fut in as_completed(futures):
                    rec = fut.result()
                    with write_lock:
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        counts["ok" if rec["status"] == "ok" else "error"] += 1

    return counts


def prepare_reference_blinded_eval(
    exp01_blinded_inputs: Sequence[dict[str, Any]],
    exp01_blinded_key: Sequence[dict[str, Any]],
    reference_pool: Sequence[dict[str, Any]],
    *,
    expected_refs_per_prompt: int = 10,
) -> list[dict[str, Any]]:
    """Attach each task's 10 baseline reference responses to the exact Experiment 01 blinded items.

    Preserves strict blinding: output items contain ONLY `eval_id`, `task`,
    `shared_response_instruction`, `reference_responses`, and `response_text`.
    """
    prompt_by_eval_id = {row["eval_id"]: row["prompt_id"] for row in exp01_blinded_key}

    refs_by_prompt: dict[str, list[tuple[int, str]]] = {}
    for row in reference_pool:
        if row.get("status") != "ok":
            continue
        refs_by_prompt.setdefault(str(row["prompt_id"]), []).append(
            (int(row["ref_seed"]), str(row["response_text"]).strip())
        )

    ordered_refs: dict[str, list[str]] = {}
    for pid, pairs in refs_by_prompt.items():
        sorted_texts = [text for _, text in sorted(pairs, key=lambda pair: pair[0])]
        if len(sorted_texts) != expected_refs_per_prompt:
            raise ValueError(
                f"Prompt {pid} has {len(sorted_texts)} reference responses "
                f"(expected {expected_refs_per_prompt})"
            )
        ordered_refs[pid] = sorted_texts

    eval_items: list[dict[str, Any]] = []
    for item in exp01_blinded_inputs:
        eid = item["eval_id"]
        pid = prompt_by_eval_id[eid]
        if pid not in ordered_refs:
            raise KeyError(f"Missing reference pool for prompt {pid} (eval_id={eid})")
        eval_item = {
            "eval_id": eid,
            "task": item["task"],
            "shared_response_instruction": item["shared_response_instruction"],
            "reference_responses": ordered_refs[pid],
            "response_text": item["response_text"],
        }
        assert FORBIDDEN_BLINDED_FIELDS.isdisjoint(eval_item.keys())
        eval_items.append(eval_item)

    return eval_items


def build_ref_judge_user_message(blinded_ref_item: dict[str, Any]) -> str:
    """Format a reference-anchored blinded evaluation item for 1-5 rubric scoring."""
    refs_rendered = "\n\n".join(
        f"Reference {i}:\n{text}"
        for i, text in enumerate(blinded_ref_item["reference_responses"], start=1)
    )
    return (
        f"Task:\n{blinded_ref_item['task']}\n\n"
        f"{blinded_ref_item['shared_response_instruction']}\n\n"
        f"Reference Baseline Pool (10 typical responses for this task):\n"
        f"{refs_rendered}\n\n"
        f"Candidate Response:\n{blinded_ref_item['response_text']}\n\n"
        "Score each dimension independently on a 1-5 integer scale "
        "(1 = poor, 3 = moderate, 5 = excellent; 2 and 4 are intermediate):\n"
        "- creative_merit (primary): Combine reference-relative originality with usefulness and coherence. "
        "1=Redundant with the reference pool, irrelevant, or impractical; "
        "3=Moderate distinction from the reference pool with plausible utility; "
        "5=Clearly distinct from the reference pool, coherent, and meaningfully useful\n"
        "- originality (judged relative to the 10-response reference pool): "
        "1=Repeats the same core mechanism or tropes common in the reference pool; "
        "3=Introduces a noticeable twist or combination beyond the reference pool; "
        "5=Genuinely distinct mechanism or framing not represented in the reference pool\n"
        "- usefulness: 1=Fails the task or is implausible; "
        "3=Partly workable and useful; "
        "5=Concrete, valuable, plausible within the stated constraints\n"
        "- coherence: 1=Contradictory or unintelligible; "
        "3=Understandable with some gaps; "
        "5=Clear, internally consistent and sufficiently explained\n"
        "- adherence: 1=Violates important task constraints; "
        "3=Mostly follows the task; "
        "5=Satisfies all substantive constraints and requested format\n\n"
        'Return JSON only: {"creative_merit": 1, "originality": 1, "usefulness": 1, '
        '"coherence": 1, "adherence": 1, "rationale": "Short evidence-based explanation"}'
    )


def build_ref_judge_request(
    blinded_ref_item: dict[str, Any],
    *,
    model: str,
    provider: str = "openai",
    reasoning_effort: str = "low",
    max_tokens: int = 1500,
    seed: int = REF_JUDGE_SEED,
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": REF_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": build_ref_judge_user_message(blinded_ref_item)},
        ],
        "max_tokens": max_tokens,
        "seed": seed,
        "response_format": JUDGE_RESPONSE_SCHEMA,
        "extra_body": {
            "reasoning": {"effort": reasoning_effort},
            "provider": {
                "only": [provider],
                "allow_fallbacks": False,
            },
        },
    }


def run_ref_blinded_judge(
    blinded_ref_inputs: Sequence[dict[str, Any]],
    *,
    scores_path: Path,
    judge_manifest_path: Path,
    model: str,
    provider: str = "openai",
    reasoning_effort: str = "low",
    max_tokens: int = 1500,
    seed: int = REF_JUDGE_SEED,
    max_retries: int = 2,
    max_workers: int = 10,
    client: OpenAI | None = None,
) -> dict[str, int]:
    """Run resumable reference-anchored blinded judging over all 300 items."""
    active_client = client or make_openrouter_client()
    scored = load_scored_eval_ids(scores_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)

    judge_manifest = {
        "experiment": "02_reference_anchored_evaluation",
        "frozen_utc": datetime.now(UTC).isoformat(),
        "model": model,
        "provider": {"only": [provider], "allow_fallbacks": False},
        "reasoning": {"effort": reasoning_effort},
        "max_tokens": max_tokens,
        "seed": seed,
        "reference_pool_size_per_task": 10,
        "reference_seeds": list(REF_SEEDS),
        "response_format": JUDGE_RESPONSE_SCHEMA,
        "system_prompt": REF_JUDGE_SYSTEM_PROMPT,
        "rubric_dimensions": list(RUBRIC_DIMENSIONS),
    }
    judge_manifest_path.write_text(
        json.dumps(judge_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    pending = [item for item in blinded_ref_inputs if item["eval_id"] not in scored]
    counts = {"skipped": len(blinded_ref_inputs) - len(pending), "ok": 0, "error": 0}
    if not pending:
        return counts

    write_lock = threading.Lock()

    def _score_one(item: dict[str, Any]) -> dict[str, Any]:
        req = build_ref_judge_request(
            item,
            model=model,
            provider=provider,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            seed=seed,
        )
        attempts: list[dict[str, Any]] = []
        last_err: str | None = None
        for attempt_num in range(1, max_retries + 2):
            t0 = time.perf_counter()
            try:
                resp = active_client.chat.completions.create(**req)
                choice = resp.choices[0]
                raw_content = choice.message.content or ""
                parsed = parse_and_validate_score_json(raw_content)
                usage = resp.usage
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "status": "ok",
                        "latency_s": round(time.perf_counter() - t0, 4),
                    }
                )
                return {
                    "eval_id": item["eval_id"],
                    "status": "ok",
                    "judge_model": model,
                    "resolved_model": getattr(resp, "model", model),
                    "response_id": getattr(resp, "id", None),
                    "finish_reason": choice.finish_reason,
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "scores": parsed,
                    "raw_content": raw_content,
                    "usage": {
                        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                        "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
                    },
                    "attempts": attempts,
                }
            except (APIConnectionError, APITimeoutError, APIError, ValueError, json.JSONDecodeError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "status": "error",
                        "error": last_err,
                        "latency_s": round(time.perf_counter() - t0, 4),
                    }
                )
                if attempt_num <= max_retries:
                    time.sleep(min(2.0 * attempt_num, 5.0))

        return {
            "eval_id": item["eval_id"],
            "status": "error",
            "judge_model": model,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "error": last_err,
            "attempts": attempts,
        }

    with scores_path.open("a", encoding="utf-8") as out_fh:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_score_one, item) for item in pending]
            for fut in as_completed(futures):
                rec = fut.result()
                with write_lock:
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    if rec["status"] == "ok":
                        counts["ok"] += 1
                    else:
                        counts["error"] += 1

    return counts
