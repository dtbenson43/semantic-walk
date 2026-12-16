"""Blinded evaluation packaging and scoring rubric for Experiment 01."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from semantic_walk.exp01.manifest import (
    BLINDED_EVAL_SEED,
    SHARED_RESPONSE_INSTRUCTION,
)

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
