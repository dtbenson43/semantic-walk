"""Blinded evaluation packaging, human eval sheet export, and GPT-6.2 Sol judge runner."""

from __future__ import annotations

import csv
import json
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from openai import APIConnectionError, APIError, APITimeoutError, OpenAI

from semantic_walk.clients import make_openrouter_client
from semantic_walk.exp01.manifest import (
    BLINDED_EVAL_SEED,
    SHARED_RESPONSE_INSTRUCTION,
)

JUDGE_MODEL = "openai/gpt-6.2-sol"
JUDGE_PROVIDER = "openai"
JUDGE_REASONING_EFFORT = "low"
JUDGE_MAX_TOKENS = 1500
JUDGE_SEED = 42

RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "creative_merit",
    "originality",
    "usefulness",
    "coherence",
    "adherence",
)

FORBIDDEN_BLINDED_FIELDS: frozenset[str] = frozenset(
    {
        "condition",
        "model_id",
        "resolved_model",
        "backend",
        "walk_seed",
        "seed",
        "anchor",
        "anchor_corpus_id",
        "anchor_title",
        "block_id",
        "prompt_id",
        "stimulus_id",
        "references",
        "provenance",
        "user_message",
        "system_message",
        "usage",
        "response_id",
    }
)

JUDGE_SYSTEM_PROMPT = (
    "You are an independent, blinded evaluator scoring a single creative problem-solving "
    "response. Judge strictly on the provided task and response. Do not assume unstated facts, "
    "and do not reward obscure jargon or bizarre combinations unless they are coherent and useful. "
    "Return valid JSON only matching the requested schema."
)

JUDGE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "exp01_rubric_score",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "creative_merit": {"type": "integer", "minimum": 1, "maximum": 5},
                "originality": {"type": "integer", "minimum": 1, "maximum": 5},
                "usefulness": {"type": "integer", "minimum": 1, "maximum": 5},
                "coherence": {"type": "integer", "minimum": 1, "maximum": 5},
                "adherence": {"type": "integer", "minimum": 1, "maximum": 5},
                "rationale": {"type": "string"},
            },
            "required": [
                "creative_merit",
                "originality",
                "usefulness",
                "coherence",
                "adherence",
                "rationale",
            ],
            "additionalProperties": False,
        },
    },
}


def build_judge_user_message(blinded_item: dict[str, Any]) -> str:
    """Format a blinded evaluation item for absolute 1-5 ordinal rubric scoring."""
    return (
        f"Task:\n{blinded_item['task']}\n\n"
        f"{blinded_item['shared_response_instruction']}\n\n"
        f"Candidate Response:\n{blinded_item['response_text']}\n\n"
        "Score each dimension independently on a 1-5 integer scale "
        "(1 = poor, 3 = moderate, 5 = excellent; 2 and 4 are intermediate):\n"
        "- creative_merit (primary): 1=Generic, irrelevant, or impractical; "
        "3=Some originality with plausible utility; "
        "5=Highly original relative to the task, coherent and meaningfully useful\n"
        "- originality: 1=Obvious, conventional idea; "
        "3=Some unusual combination or mechanism; "
        "5=Surprising and distinctive, with a clear new-to-the-task mechanism\n"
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


def prepare_blinded_eval(
    responses: Sequence[dict[str, Any]],
    stimuli_by_id: dict[str, dict[str, Any]],
    *,
    seed: int = BLINDED_EVAL_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create randomized, strictly blinded evaluator inputs and a separate key mapping.

    Evaluator inputs contain ONLY opaque `eval_id`, `task`, `shared_response_instruction`,
    and `response_text`—no condition, model, seed, anchor, block, or context metadata.
    """
    ok_responses = [r for r in responses if r.get("status") == "ok"]
    rng = np.random.default_rng(np.random.SeedSequence([seed]))
    perm = rng.permutation(len(ok_responses))

    blinded_inputs: list[dict[str, Any]] = []
    blinded_key: list[dict[str, Any]] = []

    for order_idx, resp_idx in enumerate(perm):
        resp = ok_responses[int(resp_idx)]
        stim = stimuli_by_id[resp["stimulus_id"]]
        opaque_hex = f"{int(rng.integers(0, 1 << 48)):012x}"
        eval_id = f"eval_{opaque_hex}"

        blinded_inputs.append(
            {
                "eval_id": eval_id,
                "task": stim["task"],
                "shared_response_instruction": stim.get(
                    "shared_response_instruction", SHARED_RESPONSE_INSTRUCTION
                ),
                "response_text": resp["response_text"],
            }
        )
        blinded_key.append(
            {
                "eval_id": eval_id,
                "eval_order": order_idx,
                "stimulus_id": resp["stimulus_id"],
                "block_id": resp["block_id"],
                "prompt_id": resp["prompt_id"],
                "anchor": resp["anchor"],
                "walk_seed": resp["walk_seed"],
                "condition": resp["condition"],
                "model_id": resp["model_id"],
            }
        )

    return blinded_inputs, blinded_key


def export_blinded_eval(
    blinded_inputs: Sequence[dict[str, Any]],
    blinded_key: Sequence[dict[str, Any]],
    *,
    eval_path: Path = Path("experiments/01/blinded_eval.jsonl"),
    key_path: Path = Path("experiments/01/blinded_key.jsonl"),
) -> tuple[Path, Path]:
    """Write blinded evaluator inputs and separate unblinding key to JSONL files."""
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with eval_path.open("w", encoding="utf-8") as fh:
        for item in blinded_inputs:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    with key_path.open("w", encoding="utf-8") as fh:
        for item in blinded_key:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return eval_path, key_path


def export_human_eval_sheet(
    blinded_inputs: Sequence[dict[str, Any]],
    blinded_key: Sequence[dict[str, Any]],
    human_eval_blocks: Sequence[dict[str, Any]],
    *,
    sheet_path: Path = Path("experiments/01/human_eval_sheet.md"),
    template_csv_path: Path = Path("experiments/01/human_eval_scores_template.csv"),
) -> tuple[Path, Path, int]:
    """Export an anonymized Markdown packet and blank CSV scoring sheet for the 12 pre-selected blocks."""
    selected_block_ids = {b["block_id"] for b in human_eval_blocks}
    prompt_order = [b["prompt_id"] for b in human_eval_blocks]
    blinded_by_id = {item["eval_id"]: item for item in blinded_inputs}

    # Group selected items by prompt_id, preserving blinded randomized eval_order (no condition info!)
    by_prompt: dict[str, list[tuple[int, dict[str, Any]]]] = {pid: [] for pid in prompt_order}
    for key_row in blinded_key:
        if key_row["block_id"] in selected_block_ids:
            pid = key_row["prompt_id"]
            by_prompt[pid].append((int(key_row["eval_order"]), blinded_by_id[key_row["eval_id"]]))

    lines: list[str] = [
        "# Experiment 01 — Blinded Human Evaluation Packet (60 Responses)",
        "",
        "Score each candidate response independently on a **1–5 integer scale** (2 and 4 are intermediate).",
        "Enter your scores in `human_eval_scores_template.csv` matched by `eval_id`.",
        "",
        "## Rubric",
        "",
        "| Dimension | 1 | 3 | 5 |",
        "|---|---|---|---|",
        "| **creative_merit** (primary) | Generic, irrelevant, or impractical | Some originality with plausible utility | Highly original relative to the task, coherent and meaningfully useful |",
        "| **originality** | Obvious, conventional idea | Some unusual combination or mechanism | Surprising and distinctive, with a clear new-to-the-task mechanism |",
        "| **usefulness** | Fails the task or is implausible | Partly workable and useful | Concrete, valuable, plausible within the stated constraints |",
        "| **coherence** | Contradictory or unintelligible | Understandable with some gaps | Clear, internally consistent and sufficiently explained |",
        "| **adherence** | Violates important task constraints | Mostly follows the task | Satisfies all substantive constraints and requested format |",
        "",
        "---",
        "",
    ]

    csv_rows: list[dict[str, str]] = []
    for task_num, pid in enumerate(prompt_order, start=1):
        items = [item for _, item in sorted(by_prompt[pid], key=lambda pair: pair[0])]
        if not items:
            continue
        task_text = items[0]["task"]
        instruction = items[0]["shared_response_instruction"]
        lines.extend(
            [
                f"## Task {task_num:02d} ({pid})",
                "",
                f"> {task_text}",
                ">",
                f"> *{instruction}*",
                "",
            ]
        )
        for cand_idx, item in enumerate(items, start=1):
            eid = item["eval_id"]
            lines.extend(
                [
                    f"### Candidate {cand_idx} — `{eid}`",
                    "",
                    item["response_text"].strip(),
                    "",
                ]
            )
            csv_rows.append(
                {
                    "eval_id": eid,
                    "prompt_id": pid,
                    "creative_merit": "",
                    "originality": "",
                    "usefulness": "",
                    "coherence": "",
                    "adherence": "",
                    "rationale": "",
                }
            )
        lines.extend(["---", ""])

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    with template_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "eval_id",
                "prompt_id",
                "creative_merit",
                "originality",
                "usefulness",
                "coherence",
                "adherence",
                "rationale",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    return sheet_path, template_csv_path, len(csv_rows)


def parse_and_validate_score_json(raw_text: str) -> dict[str, Any]:
    """Parse and strictly validate a 1-5 integer rubric JSON response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Judge output is not a JSON object")

    validated: dict[str, Any] = {}
    for dim in RUBRIC_DIMENSIONS:
        val = parsed.get(dim)
        if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 5):
            raise ValueError(f"Invalid score for {dim}: {val!r} (expected integer 1..5)")
        validated[dim] = val

    rationale = parsed.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Missing or empty rationale")
    validated["rationale"] = rationale.strip()
    return validated


def build_judge_request(
    blinded_item: dict[str, Any],
    *,
    model: str = JUDGE_MODEL,
    provider: str = JUDGE_PROVIDER,
    reasoning_effort: str = JUDGE_REASONING_EFFORT,
    max_tokens: int = JUDGE_MAX_TOKENS,
    seed: int = JUDGE_SEED,
) -> dict[str, Any]:
    """Build OpenRouter chat.completions.create kwargs for the blinded judge."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": build_judge_user_message(blinded_item)},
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


def load_scored_eval_ids(scores_path: Path) -> set[str]:
    """Return eval_ids already successfully scored in scores.jsonl."""
    if not scores_path.is_file():
        return set()
    scored: set[str] = set()
    with scores_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "ok":
                scored.add(str(row["eval_id"]))
    return scored


def run_blinded_judge(
    blinded_inputs: Sequence[dict[str, Any]],
    *,
    scores_path: Path = Path("experiments/01/scores.jsonl"),
    judge_manifest_path: Path = Path("experiments/01/judge_manifest.json"),
    model: str = JUDGE_MODEL,
    provider: str = JUDGE_PROVIDER,
    reasoning_effort: str = JUDGE_REASONING_EFFORT,
    max_tokens: int = JUDGE_MAX_TOKENS,
    seed: int = JUDGE_SEED,
    max_retries: int = 2,
    max_workers: int = 8,
    client: OpenAI | None = None,
) -> dict[str, int]:
    """Run resumable blinded evaluation over all items in blinded_eval.jsonl."""
    active_client = client or make_openrouter_client()
    scored = load_scored_eval_ids(scores_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)

    judge_manifest = {
        "frozen_utc": datetime.now(UTC).isoformat(),
        "model": model,
        "provider": {"only": [provider], "allow_fallbacks": False},
        "reasoning": {"effort": reasoning_effort},
        "max_tokens": max_tokens,
        "seed": seed,
        "response_format": JUDGE_RESPONSE_SCHEMA,
        "system_prompt": JUDGE_SYSTEM_PROMPT,
        "rubric_dimensions": list(RUBRIC_DIMENSIONS),
    }
    judge_manifest_path.write_text(
        json.dumps(judge_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    pending = [item for item in blinded_inputs if item["eval_id"] not in scored]
    counts = {"skipped": len(blinded_inputs) - len(pending), "ok": 0, "error": 0}
    if not pending:
        return counts

    write_lock = threading.Lock()

    def _score_one(item: dict[str, Any]) -> dict[str, Any]:
        req = build_judge_request(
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
