"""CLI entry point for Experiment 02 (baseline reference pool + reference-anchored judging)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semantic_walk.exp02 import (
    EXP02_DIR,
    build_reference_pool_stimuli,
    prepare_reference_blinded_eval,
    run_ref_blinded_judge,
    run_reference_pool_generation,
)


def cmd_generate_pool(args: argparse.Namespace) -> None:
    exp02_dir: Path = args.exp02_dir
    stimuli = build_reference_pool_stimuli()
    counts = run_reference_pool_generation(
        stimuli,
        pool_path=exp02_dir / "reference_pool.jsonl",
    )
    print(f"Reference baseline pool generation complete: {counts}")


def cmd_prepare_eval(args: argparse.Namespace) -> None:
    exp01_dir: Path = args.exp01_dir
    exp02_dir: Path = args.exp02_dir
    exp01_blinded = [
        json.loads(line)
        for line in (exp01_dir / "blinded_eval.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    exp01_key = [
        json.loads(line)
        for line in (exp01_dir / "blinded_key.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    ref_pool = [
        json.loads(line)
        for line in (exp02_dir / "reference_pool.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    eval_items = prepare_reference_blinded_eval(exp01_blinded, exp01_key, ref_pool)
    out_path = exp02_dir / "blinded_eval_ref.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in eval_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Prepared {len(eval_items)} reference-anchored blinded items -> {out_path}")


def cmd_judge(args: argparse.Namespace) -> None:
    exp02_dir: Path = args.exp02_dir
    items = [
        json.loads(line)
        for line in (exp02_dir / "blinded_eval_ref.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    counts = run_ref_blinded_judge(
        items,
        scores_path=exp02_dir / args.scores_file,
        judge_manifest_path=exp02_dir / args.manifest_file,
        model=args.model,
        provider=args.provider,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        max_workers=args.workers,
    )
    print(f"Reference-anchored judge complete ({args.model}, effort={args.reasoning_effort}): {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 02 runner")
    parser.add_argument("--exp01-dir", type=Path, default=Path("experiments/01"))
    parser.add_argument("--exp02-dir", type=Path, default=EXP02_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pool = sub.add_parser("generate-pool", help="Generate 120 baseline reference responses with Qwen")
    p_pool.set_defaults(func=cmd_generate_pool)

    p_prep = sub.add_parser("prepare-eval", help="Build 300 reference-anchored blinded eval items")
    p_prep.set_defaults(func=cmd_prepare_eval)

    p_judge = sub.add_parser("judge", help="Run resumable reference-anchored blinded judge")
    p_judge.add_argument("--model", type=str, required=True)
    p_judge.add_argument("--provider", type=str, default="openai")
    p_judge.add_argument("--reasoning-effort", type=str, default="low")
    p_judge.add_argument("--max-tokens", type=int, default=1500)
    p_judge.add_argument("--scores-file", type=str, required=True)
    p_judge.add_argument("--manifest-file", type=str, required=True)
    p_judge.add_argument("--workers", type=int, default=10)
    p_judge.set_defaults(func=cmd_judge)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
