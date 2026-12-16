"""Paired prompt-level bootstrap analysis and reporting for Experiment 01."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from semantic_walk.exp01.evaluate import RUBRIC_DIMENSIONS
from semantic_walk.exp01.manifest import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONDITIONS,
    FROZEN_PROMPTS,
)

PLANNED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("W", "D"),  # Primary
    ("W", "B"),  # Secondary
    ("W", "R"),  # Secondary
    ("W", "S"),  # Secondary
)


def paired_contrast_analysis(
    scores_df: pd.DataFrame,
    *,
    treatment: str = "W",
    control: str = "D",
    metric: str = "creative_merit",
    prompt_ids: Sequence[str] | None = None,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Compute within-block paired differences aggregated to prompt level with prompt-level bootstrap CI."""
    all_prompts = (
        list(prompt_ids)
        if prompt_ids is not None
        else [p.prompt_id for p in FROZEN_PROMPTS]
    )

    t_df = scores_df[scores_df["condition"] == treatment][["prompt_id", "walk_seed", metric]].rename(
        columns={metric: "t_val"}
    )
    c_df = scores_df[scores_df["condition"] == control][["prompt_id", "walk_seed", metric]].rename(
        columns={metric: "c_val"}
    )
    merged = pd.merge(t_df, c_df, on=["prompt_id", "walk_seed"], how="outer")
    merged["diff"] = merged["t_val"] - merged["c_val"]

    complete = merged.dropna(subset=["t_val", "c_val"])
    incomplete_count = int(len(merged) - len(complete))

    per_prompt: dict[str, dict[str, Any]] = {}
    prompt_means: list[float] = []
    for pid in all_prompts:
        sub = complete[complete["prompt_id"] == pid]
        if len(sub) == 0:
            per_prompt[pid] = {"n_pairs": 0, "mean_diff": None}
        else:
            m = float(sub["diff"].mean())
            per_prompt[pid] = {
                "n_pairs": int(len(sub)),
                "mean_diff": m,
                "seed_diffs": {
                    int(r.walk_seed): float(r.diff) for r in sub.itertuples()
                },
            }
            prompt_means.append(m)

    arr = np.asarray(prompt_means, dtype=np.float64)
    if len(arr) > 0:
        rng = np.random.default_rng(np.random.SeedSequence([bootstrap_seed]))
        boot_idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
        boot_means = arr[boot_idx].mean(axis=1)
        ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
        summary_stats = {
            "n_prompts_with_pairs": int(len(arr)),
            "n_complete_pairs": int(len(complete)),
            "n_incomplete_pairs": incomplete_count,
            "mean_diff": float(arr.mean()),
            "median_diff": float(np.median(arr)),
            "proportion_positive_prompts": float(np.mean(arr > 0.0)),
            "n_positive_prompts": int(np.sum(arr > 0.0)),
            "bootstrap_ci_95": [float(ci_low), float(ci_high)],
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_resamples": n_resamples,
        }
    else:
        summary_stats = {
            "n_prompts_with_pairs": 0,
            "n_complete_pairs": 0,
            "n_incomplete_pairs": incomplete_count,
            "mean_diff": None,
            "median_diff": None,
            "proportion_positive_prompts": None,
            "n_positive_prompts": 0,
            "bootstrap_ci_95": [None, None],
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_resamples": n_resamples,
        }

    return {
        "contrast": f"{treatment} - {control}",
        "metric": metric,
        **summary_stats,
        "per_prompt": per_prompt,
    }


def summarize_scores(
    scores_df: pd.DataFrame,
    *,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Compute condition means and all planned paired contrasts across all rubric dimensions."""
    by_condition: dict[str, dict[str, Any]] = {}
    for cond in CONDITIONS:
        sub = scores_df[scores_df["condition"] == cond]
        by_condition[cond] = {
            "n": int(len(sub)),
            "metrics": {
                dim: {
                    "mean": float(sub[dim].mean()) if len(sub) else None,
                    "std": float(sub[dim].std(ddof=1)) if len(sub) > 1 else None,
                    "median": float(sub[dim].median()) if len(sub) else None,
                }
                for dim in RUBRIC_DIMENSIONS
                if dim in sub.columns
            },
        }

    contrasts: dict[str, dict[str, Any]] = {}
    for treatment, control in PLANNED_CONTRASTS:
        key = f"{treatment}_minus_{control}"
        contrasts[key] = {
            dim: paired_contrast_analysis(
                scores_df,
                treatment=treatment,
                control=control,
                metric=dim,
                bootstrap_seed=bootstrap_seed,
                n_resamples=n_resamples,
            )
            for dim in RUBRIC_DIMENSIONS
            if dim in scores_df.columns
        }

    return {
        "by_condition": by_condition,
        "contrasts": contrasts,
    }


def write_summary_json(summary: dict[str, Any], output_path: Path = Path("experiments/01/summary.json")) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output_path
