"""Unit tests for Experiment 04: 240 stimuli, blinding, Delta_mid contrast, and density interaction."""

from __future__ import annotations

import pandas as pd
import pytest

from semantic_walk.exp01 import FROZEN_PROMPTS, WALK_SEEDS
from semantic_walk.exp04 import (
    HOP_CONFIGS,
    compute_density_interaction,
    compute_intermediate_contrast,
)


def test_intermediate_contrast_and_density_interaction() -> None:
    rows = []
    for i, p in enumerate(FROZEN_PROMPTS):
        d50 = 0.50 + 0.01 * i  # increasing sparsity
        for seed in WALK_SEEDS:
            # Construct exact inverted-U: M=3.5, E=3.5, C=2.0, R=2.0 -> Delta_mid = +1.5
            # Plus positive density interaction on R - C: add +0.5 * i to Remote
            rows.extend(
                [
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "Close", "anchor_d50": d50, "creative_merit": 2.0},
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "Moderate", "anchor_d50": d50, "creative_merit": 3.5},
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "Exploratory", "anchor_d50": d50, "creative_merit": 3.5},
                    {"prompt_id": p.prompt_id, "walk_seed": seed, "condition": "Remote", "anchor_d50": d50, "creative_merit": 2.0 + 0.1 * i},
                ]
            )
    df = pd.DataFrame(rows)

    res_mid = compute_intermediate_contrast(df, metric="creative_merit", n_resamples=500)
    assert res_mid["n_prompts"] == 12
    assert res_mid["n_complete_blocks"] == 60
    # Average Remote is 2.0 + 0.55 = 2.55, so (3.5+3.5)/2 - (2.0+2.55)/2 = 3.5 - 2.275 = +1.225
    assert res_mid["mean_diff"] == pytest.approx(1.225)
    assert res_mid["n_positive_prompts"] == 12

    dens = compute_density_interaction(df, metric="creative_merit", n_resamples=500)
    inter = dens["interactions"]["R_minus_C"]
    assert inter["spearman_rho"] == pytest.approx(1.0)
    assert inter["ols_slope_per_0.1_d50"] == pytest.approx(1.0)
    assert len(HOP_CONFIGS) == 4
