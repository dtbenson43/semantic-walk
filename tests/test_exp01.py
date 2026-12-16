"""Pre-inference QA test suite for Experiment 01 (Section 9 checklist)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from semantic_walk.corpus import load_normalized_corpus
from semantic_walk.exp01 import (
    BASELINE_REFERENCE_TEXT,
    CONDITIONS,
    FORBIDDEN_BLINDED_FIELDS,
    FROZEN_PROMPTS,
    JUDGE_MODEL,
    JUDGE_PROVIDER,
    SHARED_RESPONSE_INSTRUCTION,
    SYSTEM_MESSAGE,
    WALK_SEEDS,
    build_judge_request,
    build_judge_user_message,
    build_stimuli,
    export_human_eval_sheet,
    load_moderate_walks,
    paired_contrast_analysis,
    parse_and_validate_score_json,
    prepare_blinded_eval,
    render_reference_block,
    render_user_message,
    run_blinded_judge,
    run_generation,
    select_distance_matched_candidate,
    select_human_eval_blocks,
)

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
WALKS_PATH = Path(__file__).resolve().parents[1] / "results" / "walks" / "walks.jsonl"


@pytest.fixture(scope="module")
def real_stimuli_and_corpus():
    if not (PROCESSED_DIR / "embeddings.npy").is_file() or not WALKS_PATH.is_file():
        pytest.skip("Processed corpus or walks.jsonl not available")
    corpus = load_normalized_corpus(PROCESSED_DIR)
    walks = load_moderate_walks(WALKS_PATH)
    stimuli = build_stimuli(corpus, walks)
    return stimuli, corpus, walks


def test_distance_matching_fallback_ladder_and_tie_break() -> None:
    # Distances from anchor (index 0 = anchor at 0.0)
    dists = np.array([0.0, 0.503, 0.509, 0.518, 0.545, 0.620, 0.620], dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([12345]))

    # 1. Exact primary tolerance <= 0.005 hits index 1 (err = 0.003)
    idx, info = select_distance_matched_candidate(dists, 0.500, {0}, rng)
    assert idx == 1
    assert info["tolerance_used"] == 0.005
    assert info["fallback_used"] is False

    # 2. Exclude index 1 -> falls back to <= 0.01 (hits index 2, err = 0.009)
    idx, info = select_distance_matched_candidate(dists, 0.500, {0, 1}, rng)
    assert idx == 2
    assert info["tolerance_used"] == 0.01
    assert info["fallback_used"] is True

    # 3. Exclude 1,2 -> falls back to <= 0.02 (hits index 3, err = 0.018)
    idx, info = select_distance_matched_candidate(dists, 0.500, {0, 1, 2}, rng)
    assert idx == 3
    assert info["tolerance_used"] == 0.02
    assert info["fallback_used"] is True

    # 4. Exclude 1,2,3 -> falls back to <= 0.05 (hits index 4, err = 0.045)
    idx, info = select_distance_matched_candidate(dists, 0.500, {0, 1, 2, 3}, rng)
    assert idx == 4
    assert info["tolerance_used"] == 0.05
    assert info["fallback_used"] is True

    # 5. Exclude 1,2,3,4 -> all tolerances empty -> closest eligible with tie-break by smallest corpus index (5 over 6)
    idx, info = select_distance_matched_candidate(dists, 0.500, {0, 1, 2, 3, 4}, rng)
    assert idx == 5
    assert info["tolerance_used"] is None
    assert info["fallback_mode"] == "closest_eligible"
    assert info["fallback_used"] is True
    assert info["abs_error"] == pytest.approx(0.120)


def test_stimuli_counts_exclusions_order_and_wrapper_invariants(real_stimuli_and_corpus) -> None:
    stimuli, corpus, walks = real_stimuli_and_corpus
    valid_ids = set(corpus.ids)

    # 12 prompts × 5 seeds × 5 conditions = 300 unique requests
    assert len(FROZEN_PROMPTS) == 12
    assert len(WALK_SEEDS) == 5
    assert len(CONDITIONS) == 5
    assert len(stimuli) == 300
    assert len({s["stimulus_id"] for s in stimuli}) == 300

    by_block: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in stimuli:
        by_block.setdefault(rec["block_id"], {})[rec["condition"]] = rec

    assert len(by_block) == 60  # 12 prompts × 5 seeds

    for block_id, conds in by_block.items():
        assert set(conds.keys()) == set(CONDITIONS)
        w = conds["W"]
        s = conds["S"]
        r = conds["R"]
        d = conds["D"]
        b = conds["B"]

        anchor_id = w["anchor_corpus_id"]
        walk_record = walks[(w["anchor"], w["walk_seed"])]
        expected_w_ids = [step["corpus_id"] for step in walk_record["steps"][1:]]

        # W uses existing Moderate walk records unchanged
        w_ids = [ref["corpus_id"] for ref in w["references"]]
        assert w_ids == expected_w_ids
        assert len(set(w_ids)) == 3
        assert anchor_id not in w_ids
        for ref, step in zip(w["references"], walk_record["steps"][1:], strict=True):
            assert ref["title"] == step["title"]
            assert ref["excerpt"] == step["excerpt"]
            assert ref["corpus_id"] in valid_ids

        # S is a nonidentity permutation of EXACTLY W's rendered references
        w_rendered = [(ref["title"], ref["excerpt"]) for ref in w["references"]]
        s_rendered = [(ref["title"], ref["excerpt"]) for ref in s["references"]]
        assert s_rendered != w_rendered
        assert sorted(s_rendered) == sorted(w_rendered)
        assert s["provenance"]["permutation"] != [0, 1, 2]

        # R obeys exclusions (no anchor, no W articles, 3 distinct valid IDs)
        r_ids = [ref["corpus_id"] for ref in r["references"]]
        assert len(r_ids) == 3
        assert len(set(r_ids)) == 3
        assert anchor_id not in r_ids
        assert set(r_ids).isdisjoint(set(w_ids))
        assert all(cid in valid_ids for cid in r_ids)

        # D obeys exclusions (no anchor, no W articles, 3 distinct valid IDs, hop-slot matching logged)
        d_ids = [ref["corpus_id"] for ref in d["references"]]
        assert len(d_ids) == 3
        assert len(set(d_ids)) == 3
        assert anchor_id not in d_ids
        assert set(d_ids).isdisjoint(set(w_ids))
        assert all(cid in valid_ids for cid in d_ids)
        assert len(d["provenance"]["hop_matches"]) == 3
        for slot_i, (hm, w_ref, d_ref) in enumerate(
            zip(d["provenance"]["hop_matches"], w["references"], d["references"], strict=True),
            start=1,
        ):
            assert hm["slot"] == slot_i
            assert hm["target_distance"] == pytest.approx(w_ref["distance_from_anchor"], abs=1e-9)
            assert hm["realized_distance"] == pytest.approx(d_ref["distance_from_anchor"], abs=1e-9)
            assert hm["abs_error"] == pytest.approx(
                abs(hm["realized_distance"] - hm["target_distance"]), abs=1e-9
            )

        # B has no article references
        assert b["references"] == []
        assert render_reference_block(b["references"]) == BASELINE_REFERENCE_TEXT

        # System and prompt wrapper match identically across all 5 conditions apart from reference block
        expected_tail = f"\n\nTask:\n{w['task']}\n\n{SHARED_RESPONSE_INSTRUCTION}"
        for cond_name, rec in conds.items():
            assert rec["system_message"] == SYSTEM_MESSAGE
            assert rec["user_message"] == render_user_message(rec["task"], rec["references"])
            assert rec["user_message"].startswith("Background references:\n")
            assert rec["user_message"].endswith(expected_tail)


def test_stimuli_deterministic_under_rerun(real_stimuli_and_corpus) -> None:
    stimuli1, corpus, walks = real_stimuli_and_corpus
    stimuli2 = build_stimuli(corpus, walks)
    assert stimuli1 == stimuli2


def test_human_eval_blocks_deterministic_and_one_per_prompt() -> None:
    b1 = select_human_eval_blocks()
    b2 = select_human_eval_blocks()
    assert b1 == b2
    assert len(b1) == 12
    assert [b["prompt_id"] for b in b1] == [p.prompt_id for p in FROZEN_PROMPTS]
    assert all(b["walk_seed"] in WALK_SEEDS for b in b1)


def test_blinded_eval_contains_no_condition_identifying_metadata() -> None:
    fake_stimuli = {
        "P01_s42_W": {
            "stimulus_id": "P01_s42_W",
            "task": "Invent a gravity puzzle.",
            "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
        },
        "P01_s42_D": {
            "stimulus_id": "P01_s42_D",
            "task": "Invent a gravity puzzle.",
            "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
        },
    }
    fake_responses = [
        {
            "stimulus_id": "P01_s42_W",
            "block_id": "P01_s42",
            "prompt_id": "P01",
            "anchor": "gravity",
            "walk_seed": 42,
            "condition": "W",
            "model_id": "qwen_qwen3-4b-instruct-2507",
            "status": "ok",
            "response_text": "Idea A with orbital switches.",
        },
        {
            "stimulus_id": "P01_s42_D",
            "block_id": "P01_s42",
            "prompt_id": "P01",
            "anchor": "gravity",
            "walk_seed": 42,
            "condition": "D",
            "model_id": "qwen_qwen3-4b-instruct-2507",
            "status": "ok",
            "response_text": "Idea B with gravity tiles.",
        },
    ]

    blinded, key = prepare_blinded_eval(fake_responses, fake_stimuli)
    assert len(blinded) == 2
    assert len(key) == 2
    assert {b["eval_id"] for b in blinded} == {k["eval_id"] for k in key}

    for item in blinded:
        assert set(item.keys()) == {"eval_id", "task", "shared_response_instruction", "response_text"}
        assert FORBIDDEN_BLINDED_FIELDS.isdisjoint(item.keys())
        judge_msg = build_judge_user_message(item)
        assert "P01_s42" not in judge_msg
        assert "qwen" not in judge_msg.lower()
        assert "Background references:" not in judge_msg


def test_resumable_generation_skips_completed_outputs(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(
                id=f"resp_{len(calls)}",
                model=kwargs["model"],
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="A concrete 120-word idea.", reasoning=None),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    stimuli = [
        {
            "stimulus_id": f"P01_s42_{c}",
            "block_id": "P01_s42",
            "prompt_id": "P01",
            "anchor": "gravity",
            "walk_seed": 42,
            "condition": c,
            "system_message": SYSTEM_MESSAGE,
            "user_message": f"Task prompt for {c}",
        }
        for c in ("B", "W", "D")
    ]
    out_path = tmp_path / "responses.jsonl"

    # First run: generates all 3
    res1 = run_generation(stimuli, backend="lm_studio", responses_path=out_path, client=fake_client)
    assert res1 == {"skipped": 0, "ok": 3, "error": 0}
    assert len(calls) == 3

    # Second run on same file: skips all 3, zero new API calls
    res2 = run_generation(stimuli, backend="lm_studio", responses_path=out_path, client=fake_client)
    assert res2 == {"skipped": 3, "ok": 0, "error": 0}
    assert len(calls) == 3

    # Add 1 new stimulus -> generates only the 1 missing item
    stimuli.append(
        {
            "stimulus_id": "P01_s42_R",
            "block_id": "P01_s42",
            "prompt_id": "P01",
            "anchor": "gravity",
            "walk_seed": 42,
            "condition": "R",
            "system_message": SYSTEM_MESSAGE,
            "user_message": "Task prompt for R",
        }
    )
    res3 = run_generation(stimuli, backend="lm_studio", responses_path=out_path, client=fake_client)
    assert res3 == {"skipped": 3, "ok": 1, "error": 0}
    assert len(calls) == 4
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert all(json.loads(line)["status"] == "ok" for line in lines)


def test_paired_prompt_level_bootstrap_analysis() -> None:
    rows = []
    # 12 prompts × 5 seeds; W scores 4.0, D scores 3.0 except missing 1 D pair on P12_s46
    for p in FROZEN_PROMPTS:
        for seed in WALK_SEEDS:
            rows.append({"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "W", "creative_merit": 4.0})
            if not (p.prompt_id == "P12" and seed == 46):
                rows.append({"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "D", "creative_merit": 3.0})

    df = pd.DataFrame(rows)
    res1 = paired_contrast_analysis(df, treatment="W", control="D", metric="creative_merit")
    res2 = paired_contrast_analysis(df, treatment="W", control="D", metric="creative_merit")

    assert res1 == res2
    assert res1["n_prompts_with_pairs"] == 12
    assert res1["n_complete_pairs"] == 59
    assert res1["n_incomplete_pairs"] == 1
    assert res1["mean_diff"] == pytest.approx(1.0)
    assert res1["median_diff"] == pytest.approx(1.0)
    assert res1["proportion_positive_prompts"] == pytest.approx(1.0)
    assert res1["bootstrap_ci_95"] == [pytest.approx(1.0), pytest.approx(1.0)]


def test_judge_request_validation_and_resumability(tmp_path: Path) -> None:
    item = {
        "eval_id": "eval_abc123",
        "task": "Invent a gravity puzzle.",
        "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
        "response_text": "A compact gravity puzzle.",
    }
    req = build_judge_request(item)
    assert req["model"] == JUDGE_MODEL == "openai/gpt-6.2-sol"
    assert "temperature" not in req
    assert req["extra_body"]["reasoning"] == {"effort": "low"}
    assert req["extra_body"]["provider"] == {"only": [JUDGE_PROVIDER], "allow_fallbacks": False}
    assert req["response_format"]["type"] == "json_schema"

    good = parse_and_validate_score_json(
        '{"creative_merit": 4, "originality": 4, "usefulness": 3, "coherence": 5, "adherence": 5, "rationale": "Clear."}'
    )
    assert good["creative_merit"] == 4
    with pytest.raises(ValueError):
        parse_and_validate_score_json(
            '{"creative_merit": 6, "originality": 4, "usefulness": 3, "coherence": 5, "adherence": 5, "rationale": "Bad."}'
        )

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
                            content='{"creative_merit": 4, "originality": 4, "usefulness": 4, "coherence": 5, "adherence": 5, "rationale": "Solid."}'
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=200, completion_tokens=80, total_tokens=280),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    scores_path = tmp_path / "scores.jsonl"
    jmanifest = tmp_path / "judge_manifest.json"

    c1 = run_blinded_judge([item], scores_path=scores_path, judge_manifest_path=jmanifest, max_workers=1, client=fake_client)
    assert c1 == {"skipped": 0, "ok": 1, "error": 0}
    assert calls == 1

    c2 = run_blinded_judge([item], scores_path=scores_path, judge_manifest_path=jmanifest, max_workers=1, client=fake_client)
    assert c2 == {"skipped": 1, "ok": 0, "error": 0}
    assert calls == 1


def test_export_human_eval_sheet_is_anonymized(tmp_path: Path) -> None:
    blinded = [
        {
            "eval_id": "eval_111",
            "task": "Task one.",
            "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
            "response_text": "Response one.",
        },
        {
            "eval_id": "eval_222",
            "task": "Task one.",
            "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
            "response_text": "Response two.",
        },
    ]
    key = [
        {"eval_id": "eval_111", "eval_order": 5, "block_id": "P01_s42", "prompt_id": "P01", "condition": "W"},
        {"eval_id": "eval_222", "eval_order": 1, "block_id": "P01_s42", "prompt_id": "P01", "condition": "B"},
    ]
    blocks = [{"prompt_id": "P01", "block_id": "P01_s42", "walk_seed": 42, "anchor": "gravity"}]

    sheet, csv_path, n = export_human_eval_sheet(
        blinded, key, blocks, sheet_path=tmp_path / "sheet.md", template_csv_path=tmp_path / "scores.csv"
    )
    assert n == 2
    sheet_text = sheet.read_text(encoding="utf-8")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "eval_222" in sheet_text and "eval_111" in sheet_text
    assert "P01_s42" not in sheet_text
    assert "condition" not in csv_text.lower()

