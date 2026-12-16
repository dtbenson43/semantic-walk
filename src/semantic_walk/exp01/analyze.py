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


def format_experiment_report(
    summary: dict[str, Any],
    scores_df: pd.DataFrame,
    *,
    responses_df: pd.DataFrame | None = None,
    stimuli_diagnostics: dict[str, Any] | None = None,
    judge_manifest: dict[str, Any] | None = None,
    model_label: str = "qwen_qwen3-4b-instruct-2507",
) -> str:
    """Format a complete Markdown report for Experiment 01 (Section 8 & 9)."""
    lines: list[str] = [
        "# Experiment 01 — Qwen Pilot Analysis Report",
        "",
        f"- **Generation model:** `{model_label}`",
        f"- **Blinded judge:** `{judge_manifest['model'] if judge_manifest else 'unknown'}` "
        f"(provider: `{judge_manifest['provider']['only'][0] if judge_manifest else 'unknown'}`, "
        f"reasoning effort: `{judge_manifest['reasoning']['effort'] if judge_manifest else 'unknown'}`)",
        f"- **Scored responses:** {summary.get('n_scored', len(scores_df))} / 300",
        f"- **Bootstrap:** 10,000 prompt-level resamples (seed `{BOOTSTRAP_SEED}`)",
        "",
        "## 1. Condition Summary (All 5 Rubric Dimensions)",
        "",
        "| Condition | n | Creative Merit | Originality | Usefulness | Coherence | Adherence |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cond in CONDITIONS:
        info = summary["by_condition"][cond]
        m = info["metrics"]
        cells = [
            f"{m[d]['mean']:.3f} ± {m[d]['std']:.2f}" if m[d]["mean"] is not None else "n/a"
            for d in RUBRIC_DIMENSIONS
        ]
        lines.append(f"| `{cond}` | {info['n']} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 2. Planned Paired Contrasts (`creative_merit`, Primary Endpoint)",
            "",
            "| Contrast | Role | Prompt-Level Mean Δ | Median Δ | Positive Prompts | 95% Bootstrap CI | Incomplete Pairs |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
    )
    for key, role in (
        ("W_minus_D", "Primary"),
        ("W_minus_B", "Secondary"),
        ("W_minus_R", "Secondary"),
        ("W_minus_S", "Secondary"),
    ):
        r = summary["contrasts"][key]["creative_merit"]
        ci = r["bootstrap_ci_95"]
        lines.append(
            f"| `{r['contrast']}` | {role} | `{r['mean_diff']:+.4f}` | `{r['median_diff']:+.4f}` "
            f"| {r['n_positive_prompts']}/{r['n_prompts_with_pairs']} ({r['proportion_positive_prompts']*100:.0f}%) "
            f"| `[{ci[0]:+.4f}, {ci[1]:+.4f}]` | {r['n_incomplete_pairs']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Primary Contrast (`W - D`) Across All Five Dimensions",
            "",
            "| Dimension | Prompt-Level Mean Δ | Median Δ | Positive Prompts | 95% Bootstrap CI |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for dim in RUBRIC_DIMENSIONS:
        r = summary["contrasts"]["W_minus_D"][dim]
        ci = r["bootstrap_ci_95"]
        lines.append(
            f"| `{dim}` | `{r['mean_diff']:+.4f}` | `{r['median_diff']:+.4f}` "
            f"| {r['n_positive_prompts']}/{r['n_prompts_with_pairs']} | `[{ci[0]:+.4f}, {ci[1]:+.4f}]` |"
        )

    lines.extend(
        [
            "",
            "## 4. Prompt-Level `W - D` Differences (`creative_merit`)",
            "",
            "| Prompt | Anchor | Paired Seeds | Mean `W - D` | Seed-Level `W - D` (42–46) |",
            "|---|---|---:|---:|---|",
        ]
    )
    anchor_by_pid = {p.prompt_id: p.anchor for p in FROZEN_PROMPTS}
    for pid, info in summary["contrasts"]["W_minus_D"]["creative_merit"]["per_prompt"].items():
        sd = info.get("seed_diffs", {})
        seed_str = ", ".join(f"{int(s)}:{v:+.0f}" for s, v in sorted(sd.items()))
        lines.append(
            f"| `{pid}` | `{anchor_by_pid.get(pid, '')}` | {info['n_pairs']} "
            f"| `{info['mean_diff']:+.3f}` | {seed_str} |"
        )

    lines.extend(["", "## 5. Diagnostics", ""])
    lines.append("### Score Distributions (All 300 Scored Responses)")
    lines.append("")
    for dim in RUBRIC_DIMENSIONS:
        counts = scores_df[dim].value_counts().sort_index().to_dict()
        lines.append(f"- `{dim}`: `{counts}`")

    if responses_df is not None and len(responses_df) > 0:
        lines.extend(
            [
                "",
                "### Token & Word Length Diagnostics by Condition",
                "",
                "| Condition | Prompt Tokens (mean ± std) | Completion Tokens (mean) | Words (mean, min–max) | In 100–150 Words | Truncated |",
                "|---|---:|---:|---|---:|---:|",
            ]
        )
        for cond in CONDITIONS:
            sub = responses_df[responses_df["condition"] == cond]
            in_range = float(((sub["response_words"] >= 100) & (sub["response_words"] <= 150)).mean() * 100)
            lines.append(
                f"| `{cond}` | {sub['prompt_tokens'].mean():.1f} ± {sub['prompt_tokens'].std():.1f} "
                f"| {sub['completion_tokens'].mean():.1f} "
                f"| {sub['response_words'].mean():.1f} ({int(sub['response_words'].min())}–{int(sub['response_words'].max())}) "
                f"| {in_range:.1f}% | {int(sub['truncated'].sum())} |"
            )

    if stimuli_diagnostics is not None and "d_distance_matching" in stimuli_diagnostics:
        dm = stimuli_diagnostics["d_distance_matching"]
        lines.extend(
            [
                "",
                "### Condition `D` Distance-Matching Error",
                "",
                f"- Matched within `<= 0.005`: `{dm['tolerance_counts'].get('<=0.005', 0)} / {dm['total_slots']}` "
                f"(fallbacks: `{dm['fallback_slots']}`)",
                f"- `|d - t_j|`: median `{dm['abs_error_median']:.5f}`, mean `{dm['abs_error_mean']:.5f}`, "
                f"p95 `{dm['abs_error_p95']:.5f}`, max `{dm['abs_error_max']:.5f}`",
            ]
        )

    low_scores = scores_df[scores_df["creative_merit"] <= 2]
    lines.extend(
        [
            "",
            f"### Low-Scoring Responses (`creative_merit <= 2`: {len(low_scores)} total)",
            "",
        ]
    )
    for row in low_scores.sort_values(["creative_merit", "prompt_id", "condition"]).head(10).itertuples():
        lines.append(
            f"- `{row.stimulus_id}` (`{row.condition}`, `creative_merit={row.creative_merit}`, "
            f"`adherence={row.adherence}`): {row.rationale}"
        )

    primary = summary["contrasts"]["W_minus_D"]["creative_merit"]
    lines.extend(
        [
            "",
            "## 6. Interpretation (Exploratory Pilot)",
            "",
            f"- **Primary contrast (`W - D` on `creative_merit`):** `{primary['mean_diff']:+.4f}` "
            f"(95% bootstrap CI `[{primary['bootstrap_ci_95'][0]:+.4f}, {primary['bootstrap_ci_95'][1]:+.4f}]`, "
            f"positive in `{primary['n_positive_prompts']}/12` prompts). This does **not** meet the "
            f"`+0.25` exploratory signal threshold; results on Qwen3-4B are inconclusive / null with "
            f"heavy score compression at `3` (`235/300` responses).",
            "- **Baseline comparison (`W - B`):** Baseline (`B`, `3.183`) slightly outperformed all four "
            "reference-injected arms (`3.017–3.117`) on `creative_merit` and had the most `4`-rated responses (`15` vs. `7–9`).",
            "- **Next step:** Complete the blinded 60-answer human evaluation (`human_eval_sheet.md`) "
            "to check human-vs-judge agreement before making a separate decision on DeepSeek replication.",
            "",
        ]
    )
    return "\n".join(lines)


def write_experiment_report(
    report_text: str,
    output_path: Path = Path("experiments/01/report.md"),
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    return output_path
