"""Pre-generation QA tests for Experiment 05: balance, distance fallbacks, blinding, and interaction math."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from semantic_walk.exp01 import FROZEN_PROMPTS
from semantic_walk.exp05 import (
    EXP05_CONDITIONS,
    EXP05_PROMPTS,
    EXP05_REF_SEEDS,
    EXP05_WALK_SEEDS,
    TASK_TYPES,
    analyze_distance_vs_rank_interaction,
    analyze_exp05_human_eval,
    quadratic_weighted_kappa,
    select_distance_band_hop,
    select_exp05_human_eval_blocks,
)


def test_exp05_prompts_unseen_and_balanced_across_density_quartiles() -> None:
    assert len(EXP05_PROMPTS) == 24
    exp01_anchors = {p.anchor.lower() for p in FROZEN_PROMPTS}
    exp05_anchors = {p.anchor.lower() for p in EXP05_PROMPTS}
    assert len(exp05_anchors) == 24
    assert exp05_anchors.isdisjoint(exp01_anchors)
    assert set(EXP05_REF_SEEDS).isdisjoint(set(EXP05_WALK_SEEDS))

    # Every quartile has exactly 2 of each of the 3 task archetypes
    for q in ("Q1", "Q2", "Q3", "Q4"):
        counts = Counter(p.task_type for p in EXP05_PROMPTS if p.density_quartile == q)
        assert counts == {t: 2 for t in TASK_TYPES}

    # Pre-selected human eval blocks: 12 blocks (3 per quartile, 1 per task type per quartile = 60 responses)
    hblocks = select_exp05_human_eval_blocks()
    assert len(hblocks) == 12
    assert select_exp05_human_eval_blocks() == hblocks
    for q in ("Q1", "Q2", "Q3", "Q4"):
        assert Counter(b["task_type"] for b in hblocks if b["density_quartile"] == q) == {t: 1 for t in TASK_TYPES}


def test_distance_band_selection_and_fallback_ladder() -> None:
    dists = np.array([0.0, 0.50, 0.575, 0.595, 0.635, 0.80, 0.80], dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([999]))

    # Primary band [0.48, 0.56] -> index 1
    idx, info = select_distance_band_hop(dists, {0}, 0.48, 0.56, rng)
    assert idx == 1 and info["fallback_used"] is False and info["widen_delta"] == 0.0

    # Exclude 1 -> widens +0.02 to [0.46, 0.58] -> hits index 2 (0.575)
    idx, info = select_distance_band_hop(dists, {0, 1}, 0.48, 0.56, rng)
    assert idx == 2 and info["fallback_used"] is True and info["widen_delta"] == 0.02

    # Exclude 1,2 -> widens +0.04 to [0.44, 0.60] -> hits index 3 (0.595)
    idx, info = select_distance_band_hop(dists, {0, 1, 2}, 0.48, 0.56, rng)
    assert idx == 3 and info["widen_delta"] == 0.04

    # Exclude 1,2,3 -> widens +0.08 to [0.40, 0.64] -> hits index 4 (0.635)
    idx, info = select_distance_band_hop(dists, {0, 1, 2, 3}, 0.48, 0.56, rng)
    assert idx == 4 and info["widen_delta"] == 0.08

    # Exclude 1,2,3,4 -> closest to midpoint 0.52 with tie-break by smallest index (5 over 6)
    idx, info = select_distance_band_hop(dists, {0, 1, 2, 3, 4}, 0.48, 0.56, rng)
    assert idx == 5 and info["fallback_mode"] == "closest_to_midpoint"


def test_paired_interaction_attenuation_math() -> None:
    rows = []
    for i, p in enumerate(EXP05_PROMPTS):
        d50 = 0.45 + 0.01 * i
        for seed in EXP05_WALK_SEEDS:
            # Rank: RR - RC has slope -1.0 per +0.10 d50; Distance: DR - DC has slope 0.0 (100% attenuation)
            rows.extend(
                [
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "B", "anchor_d50": d50, "creative_merit": 2.0},
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "RC", "anchor_d50": d50, "creative_merit": 2.5},
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "RR", "anchor_d50": d50, "creative_merit": 2.5 - 10.0 * (d50 - 0.55)},
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "DC", "anchor_d50": d50, "creative_merit": 2.5},
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "DR", "anchor_d50": d50, "creative_merit": 2.5},
                ]
            )
    df = pd.DataFrame(rows)
    res = analyze_distance_vs_rank_interaction(df, metric="creative_merit", n_resamples=500)
    assert res["rank_interaction"]["beta_per_0.1_d50"] == pytest.approx(-1.0)
    assert res["distance_interaction"]["beta_per_0.1_d50"] == pytest.approx(0.0, abs=1e-9)
    assert res["paired_attenuation"]["delta_beta_dist_minus_rank"] == pytest.approx(+1.0)
    assert res["paired_attenuation"]["relative_attenuation_ratio"] == pytest.approx(1.0)
    assert res["paired_attenuation"]["meets_50pct_reduction_point"] is True


def test_exp05_human_eval_analysis_and_qwk() -> None:
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) < 0.0

    hblocks = select_exp05_human_eval_blocks()
    rows = []
    cond_score = {"B": 2, "RC": 3, "RR": 2, "DC": 3, "DR": 1}
    for i, blk in enumerate(hblocks):
        d50 = 0.46 + 0.02 * i
        for cond in EXP05_CONDITIONS:
            sc = cond_score[cond]
            rows.append(
                {
                    "eval_id": f"e_{blk['block_id']}_{cond}",
                    "prompt_id": blk["prompt_id"],
                    "walk_seed": blk["walk_seed"],
                    "condition": cond,
                    "density_quartile": blk["density_quartile"],
                    "task_type": blk["task_type"],
                    "anchor": blk["anchor"],
                    "anchor_d50": d50,
                    "human_creative_merit": sc,
                    "human_originality": sc,
                    "human_usefulness": sc,
                    "human_coherence": 5,
                    "human_adherence": 5,
                    "sol_creative_merit": sc,
                    "sol_originality": sc,
                    "sol_usefulness": sc,
                    "sol_coherence": 4,
                    "sol_adherence": 5,
                }
            )
    summary = analyze_exp05_human_eval(pd.DataFrame(rows), n_resamples=200)
    assert summary["n_responses"] == 60
    assert summary["n_tasks"] == 12
    assert summary["human_vs_sol_agreement"]["creative_merit"]["pairwise_acc_strict"] == pytest.approx(1.0)
    assert summary["human_vs_sol_agreement"]["creative_merit"]["qwk"] == pytest.approx(1.0)
    assert summary["pooled_close_vs_remote"]["human"]["creative_merit"]["close_minus_remote"]["mean_diff"] == pytest.approx(+1.5)
