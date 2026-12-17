"""Unit tests for Experiment 03: position-bias averaging, blinding, LOTO-CV, and task bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from semantic_walk.exp01 import FORBIDDEN_BLINDED_FIELDS, SHARED_RESPONSE_INSTRUCTION
from semantic_walk.exp03 import (
    aggregate_pairwise_results,
    evaluate_score_vector_against_human,
    prepare_stage3a_pairs,
    run_loto_calibration,
    score_debiased_pair,
)


def test_position_bias_six_case_averaging_table() -> None:
    assert score_debiased_pair("A", "A") == (1.00, "consistent_A")
    assert score_debiased_pair("A", "tie") == (0.75, "partial_A")
    assert score_debiased_pair("tie", "A") == (0.75, "partial_A")
    assert score_debiased_pair("A", "B") == (0.50, "order_reversal")
    assert score_debiased_pair("B", "A") == (0.50, "order_reversal")
    assert score_debiased_pair("tie", "tie") == (0.50, "genuine_tie")
    assert score_debiased_pair("B", "tie") == (0.25, "partial_B")
    assert score_debiased_pair("tie", "B") == (0.25, "partial_B")
    assert score_debiased_pair("B", "B") == (0.00, "consistent_B")


def test_prepare_stage3a_pairs_blinding_and_aggregation() -> None:
    conds = ("B", "R", "D", "W", "S")
    blinded = [
        {
            "eval_id": f"eval_{i}",
            "task": "Task text.",
            "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
            "response_text": f"Response {i}",
        }
        for i in range(5)
    ]
    key = [
        {"eval_id": f"eval_{i}", "block_id": "P01_s42", "prompt_id": "P01", "condition": conds[i]}
        for i in range(5)
    ]
    blocks = [{"block_id": "P01_s42", "prompt_id": "P01"}]
    refs = [{"prompt_id": "P01", "ref_seed": 101 + j, "status": "ok", "response_text": f"Ref {j}"} for j in range(10)]

    calls, call_keys = prepare_stage3a_pairs(blinded, key, blocks, refs)
    assert len(calls) == 20  # C(5, 2) * 2 orders
    assert len(call_keys) == 20
    for c in calls:
        assert FORBIDDEN_BLINDED_FIELDS.isdisjoint(c.keys())
        assert len(c["reference_responses"]) == 10

    # Simulate a judge that ALWAYS picks Response A (100% position bias!)
    fake_scores = [
        {
            "call_id": c["call_id"],
            "status": "ok",
            "judgment": {
                "creative_merit_winner": "A",
                "originality_winner": "tie",
                "usefulness_winner": "A",
                "rationale": "x",
            },
        }
        for c in calls
    ]
    pair_df, win_df, diags = aggregate_pairwise_results(fake_scores, call_keys)
    assert len(pair_df) == 10
    assert len(win_df) == 5
    # 100% position bias must be detected as 10 order_reversals and 0.50 winrate for every response
    assert diags["creative_merit"] == {"order_reversal": 10}
    assert diags["originality"] == {"genuine_tie": 10}
    np.testing.assert_allclose(win_df["creative_merit_winrate"].to_numpy(), 0.5)


def test_loto_calibration_and_task_bootstrap() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for t in range(1, 13):
        for c in range(5):
            true_y = float((c % 4) + 1)
            rows.append(
                {
                    "prompt_id": f"P{t:02d}",
                    "human_creative_merit": true_y,
                    "j1": true_y - 0.5 + float(rng.normal(0, 0.1)),
                    "j2": true_y + 0.8 + float(rng.normal(0, 0.1)),
                }
            )
    df = pd.DataFrame(rows)

    oof_unw, _ = run_loto_calibration(df, ["j1", "j2"], mode="unweighted_avg")
    oof_bc, _ = run_loto_calibration(df, ["j1", "j2"], mode="bias_corrected_avg")
    oof_ridge, alphas = run_loto_calibration(df, ["j1", "j2"], mode="ridge")

    assert len(alphas) == 12
    assert float(np.mean(np.abs(oof_bc - df["human_creative_merit"]))) < float(
        np.mean(np.abs(oof_unw - df["human_creative_merit"]))
    )

    df["pred_ridge"] = oof_ridge
    res = evaluate_score_vector_against_human(df, "pred_ridge", n_resamples=500)
    assert res["pairwise_acc_strict"] > 0.95
    assert res["pooled_spearman_rho"] > 0.90
    assert res["pairwise_acc_ci95"][0] <= res["pairwise_acc_strict"] <= res["pairwise_acc_ci95"][1]
