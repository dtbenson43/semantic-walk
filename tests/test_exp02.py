"""Unit tests for Experiment 02 reference-pool generation and reference-anchored judging."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from semantic_walk.exp01 import (
    BASELINE_REFERENCE_TEXT,
    FORBIDDEN_BLINDED_FIELDS,
    SHARED_RESPONSE_INSTRUCTION,
    SYSTEM_MESSAGE,
    WALK_SEEDS,
)
from semantic_walk.exp02 import (
    REF_SEEDS,
    build_ref_judge_request,
    build_ref_judge_user_message,
    build_reference_pool_stimuli,
    prepare_reference_blinded_eval,
    run_ref_blinded_judge,
    run_reference_pool_generation,
)


def test_reference_pool_stimuli_disjoint_seeds_and_baseline_wrapper() -> None:
    assert len(REF_SEEDS) == 10
    assert set(REF_SEEDS).isdisjoint(set(WALK_SEEDS))

    stimuli = build_reference_pool_stimuli()
    assert len(stimuli) == 120
    assert len({s["ref_id"] for s in stimuli}) == 120
    for s in stimuli:
        assert s["system_message"] == SYSTEM_MESSAGE
        assert f"Background references:\n{BASELINE_REFERENCE_TEXT}\n\nTask:\n" in s["user_message"]
        assert s["user_message"].endswith(SHARED_RESPONSE_INSTRUCTION)

    with pytest.raises(ValueError, match="overlap"):
        build_reference_pool_stimuli(ref_seeds=(42, 101))


def test_reference_pool_generation_resumable(tmp_path: Path) -> None:
    calls = 0

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return SimpleNamespace(
                id=f"ref_{calls}",
                model=kwargs["model"],
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=f"Baseline idea {calls}."),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=60, total_tokens=180),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    stimuli = build_reference_pool_stimuli()[:3]
    pool_path = tmp_path / "reference_pool.jsonl"

    c1 = run_reference_pool_generation(stimuli, pool_path=pool_path, client=fake_client)
    assert c1 == {"skipped": 0, "ok": 3, "error": 0}
    assert calls == 3

    c2 = run_reference_pool_generation(stimuli, pool_path=pool_path, client=fake_client)
    assert c2 == {"skipped": 3, "ok": 0, "error": 0}
    assert calls == 3


def test_prepare_reference_blinded_eval_and_judge_resumability(tmp_path: Path) -> None:
    exp01_blinded = [
        {
            "eval_id": "eval_aaa",
            "task": "Invent a gravity puzzle.",
            "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
            "response_text": "Candidate idea.",
        }
    ]
    exp01_key = [
        {"eval_id": "eval_aaa", "prompt_id": "P01", "condition": "W", "walk_seed": 42}
    ]
    ref_pool = [
        {"prompt_id": "P01", "ref_seed": s, "status": "ok", "response_text": f"Ref text {s}"}
        for s in REF_SEEDS
    ]

    items = prepare_reference_blinded_eval(exp01_blinded, exp01_key, ref_pool)
    assert len(items) == 1
    item = items[0]
    assert set(item.keys()) == {
        "eval_id",
        "task",
        "shared_response_instruction",
        "reference_responses",
        "response_text",
    }
    assert FORBIDDEN_BLINDED_FIELDS.isdisjoint(item.keys())
    assert len(item["reference_responses"]) == 10
    assert item["reference_responses"][0] == "Ref text 101"
    assert item["reference_responses"][-1] == "Ref text 110"

    msg = build_ref_judge_user_message(item)
    assert "Reference 1:\nRef text 101" in msg
    assert "Reference 10:\nRef text 110" in msg
    assert "P01" not in msg

    req = build_ref_judge_request(item, model="openai/gpt-6.3-astra", reasoning_effort="high", max_tokens=8192)
    assert req["model"] == "openai/gpt-6.3-astra"
    assert req["extra_body"]["reasoning"] == {"effort": "high"}
    assert req["extra_body"]["provider"] == {"only": ["openai"], "allow_fallbacks": False}

    calls = 0

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return SimpleNamespace(
                id=f"j_{calls}",
                model=kwargs["model"],
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content='{"creative_merit": 4, "originality": 4, "usefulness": 4, "coherence": 5, "adherence": 5, "rationale": "Distinct from pool."}'
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1600, completion_tokens=100, total_tokens=1700),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    scores_path = tmp_path / "scores.jsonl"
    manifest_path = tmp_path / "manifest.json"

    r1 = run_ref_blinded_judge(
        items,
        scores_path=scores_path,
        judge_manifest_path=manifest_path,
        model="openai/gpt-6.2-sol",
        reasoning_effort="low",
        max_tokens=1500,
        max_workers=1,
        client=fake_client,
    )
    assert r1 == {"skipped": 0, "ok": 1, "error": 0}
    assert calls == 1

    r2 = run_ref_blinded_judge(
        items,
        scores_path=scores_path,
        judge_manifest_path=manifest_path,
        model="openai/gpt-6.2-sol",
        reasoning_effort="low",
        max_tokens=1500,
        max_workers=1,
        client=fake_client,
    )
    assert r2 == {"skipped": 1, "ok": 0, "error": 0}
    assert calls == 1
