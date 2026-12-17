"""CLI entry point for Experiment 04 (hop distance & density interaction)."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from calibrate import load_corpus_for_calibration
from semantic_walk.exp01 import (
    RUBRIC_DIMENSIONS,
    paired_contrast_analysis,
    run_generation,
    sha256_file,
)
from semantic_walk.exp02 import run_ref_blinded_judge
from semantic_walk.exp04 import (
    EXP04_BOOTSTRAP_SEED,
    EXP04_DIR,
    EXP04_EXECUTION_ORDER_SEED,
    HOP_CONFIGS,
    build_exp04_stimuli,
    compute_density_interaction,
    compute_exp04_semantic_metrics,
    compute_intermediate_contrast,
    load_all_walks,
    plot_exp04_results,
    prepare_exp04_blinded_eval,
)


def cmd_prepare(args: argparse.Namespace) -> None:
    corpus = load_corpus_for_calibration(processed_dir=args.processed_dir)
    walks = load_all_walks(args.walks_path)
    stimuli, anchor_density = build_exp04_stimuli(corpus, walks)
    args.exp04_dir.mkdir(parents=True, exist_ok=True)
    stim_path = args.exp04_dir / "stimuli.jsonl"
    with stim_path.open("w", encoding="utf-8") as fh:
        for rec in stimuli:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = {
        "experiment": "04_hop_distance_density",
        "protocol_version": "1.0",
        "num_stimuli": len(stimuli),
        "configs": list(HOP_CONFIGS),
        "execution_order_seed": EXP04_EXECUTION_ORDER_SEED,
        "stimuli_sha256": sha256_file(stim_path),
        "walks_sha256": sha256_file(args.walks_path),
        "anchor_density": anchor_density,
    }
    (args.exp04_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(stimuli)} stimuli -> {stim_path}")


def cmd_generate(args: argparse.Namespace) -> None:
    stimuli = [
        json.loads(l) for l in (args.exp04_dir / "stimuli.jsonl").open(encoding="utf-8") if l.strip()
    ]
    counts = run_generation(
        stimuli,
        backend="lm_studio",
        responses_path=args.exp04_dir / "responses.jsonl",
        execution_seed=EXP04_EXECUTION_ORDER_SEED,
    )
    print(f"Experiment 04 Qwen generation complete: {counts}")


def cmd_judge(args: argparse.Namespace) -> None:
    stimuli_by_id = {
        r["stimulus_id"]: r
        for r in (json.loads(l) for l in (args.exp04_dir / "stimuli.jsonl").open(encoding="utf-8") if l.strip())
    }
    responses = [
        json.loads(l) for l in (args.exp04_dir / "responses.jsonl").open(encoding="utf-8") if l.strip()
    ]
    ref_pool = [
        json.loads(l) for l in (args.exp02_dir / "reference_pool.jsonl").open(encoding="utf-8") if l.strip()
    ]
    eval_path = args.exp04_dir / "blinded_eval_ref.jsonl"
    key_path = args.exp04_dir / "blinded_key.jsonl"
    if not eval_path.is_file():
        blinded, key = prepare_exp04_blinded_eval(responses, stimuli_by_id, ref_pool)
        with eval_path.open("w", encoding="utf-8") as fh:
            for item in blinded:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        with key_path.open("w", encoding="utf-8") as fh:
            for item in key:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Prepared {len(blinded)} blinded eval items -> {eval_path}")
    else:
        blinded = [json.loads(l) for l in eval_path.open(encoding="utf-8") if l.strip()]

    counts = run_ref_blinded_judge(
        blinded,
        scores_path=args.exp04_dir / "scores_sol.jsonl",
        judge_manifest_path=args.exp04_dir / "judge_manifest_sol.json",
        model="openai/gpt-6.2-sol",
        provider="openai",
        reasoning_effort="low",
        max_tokens=1500,
        max_workers=args.workers,
    )
    print(f"Experiment 04 Sol Ref judging complete: {counts}")


def cmd_analyze(args: argparse.Namespace) -> None:
    sem_df = compute_exp04_semantic_metrics(exp04_dir=args.exp04_dir, exp02_dir=args.exp02_dir)
    sem_df.to_csv(args.exp04_dir / "semantic_metrics.csv", index=False)

    key_by_id = {
        r["eval_id"]: r
        for r in (json.loads(l) for l in (args.exp04_dir / "blinded_key.jsonl").open(encoding="utf-8") if l.strip())
    }
    score_rows = {}
    for l in (args.exp04_dir / "scores_sol.jsonl").open(encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("status") == "ok":
            score_rows[r["eval_id"]] = {**key_by_id[r["eval_id"]], **r["scores"]}
    df = pd.DataFrame(list(score_rows.values())).merge(
        sem_df.drop(columns=["stimulus_id", "block_id", "prompt_id", "walk_seed", "condition", "anchor_d50"]),
        on="eval_id",
        how="inner",
    )

    by_cond = {}
    for cfg in HOP_CONFIGS:
        sub = df[df["condition"] == cfg]
        by_cond[cfg] = {
            "n": int(len(sub)),
            "metrics": {
                d: {"mean": float(sub[d].mean()), "std": float(sub[d].std(ddof=1))}
                for d in (*RUBRIC_DIMENSIONS, "min_dist_to_ref_pool", "diagnostic_ref_uptake_mean", "diagnostic_path_mean_d50")
            },
        }

    delta_mid = {
        d: compute_intermediate_contrast(df, metric=d, bootstrap_seed=EXP04_BOOTSTRAP_SEED)
        for d in RUBRIC_DIMENSIONS
    }
    pairwise = {}
    for c1, c2 in itertools.combinations(HOP_CONFIGS, 2):
        # Report higher-distance minus lower-distance (e.g. Moderate - Close)
        key = f"{c2}_minus_{c1}"
        pairwise[key] = {
            d: paired_contrast_analysis(
                df, treatment=c2, control=c1, metric=d, bootstrap_seed=EXP04_BOOTSTRAP_SEED
            )
            for d in RUBRIC_DIMENSIONS
        }

    density = compute_density_interaction(df, metric="creative_merit", bootstrap_seed=EXP04_BOOTSTRAP_SEED)
    plot_path = plot_exp04_results(df, density, args.exp04_dir / "hop_distance_density.png")

    summary = {
        "n_scored": len(df),
        "by_condition": by_cond,
        "delta_mid": delta_mid,
        "pairwise_contrasts": pairwise,
        "density_interaction": density,
    }
    (args.exp04_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Summary -> {args.exp04_dir / 'summary.json'} | Plot -> {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 04 runner")
    parser.add_argument("--exp02-dir", type=Path, default=Path("experiments/02"))
    parser.add_argument("--exp04-dir", type=Path, default=EXP04_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p_prep.add_argument("--walks-path", type=Path, default=Path("results/walks/walks.jsonl"))
    p_prep.set_defaults(func=cmd_prepare)

    p_gen = sub.add_parser("generate")
    p_gen.set_defaults(func=cmd_generate)

    p_j = sub.add_parser("judge")
    p_j.add_argument("--workers", type=int, default=8)
    p_j.set_defaults(func=cmd_judge)

    p_an = sub.add_parser("analyze")
    p_an.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
