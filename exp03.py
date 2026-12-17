"""CLI entry point for Experiment 03 (semantic metrics, Stage 3A pairwise, GLM absolute, LOTO-CV)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semantic_walk.exp02 import run_ref_blinded_judge
from semantic_walk.exp03 import (
    EXP03_DIR,
    GLM_MODEL,
    GLM_PROVIDER,
    SOL_MODEL,
    SOL_PROVIDER,
    compute_semantic_metrics,
    prepare_stage3a_pairs,
    run_pairwise_judge,
)


def cmd_semantic_metrics(args: argparse.Namespace) -> None:
    df = compute_semantic_metrics(exp01_dir=args.exp01_dir, exp02_dir=args.exp02_dir)
    out = args.exp03_dir / "semantic_metrics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} semantic metric rows -> {out}")


def cmd_prepare_pairs(args: argparse.Namespace) -> None:
    exp01_blinded = [
        json.loads(l) for l in (args.exp01_dir / "blinded_eval.jsonl").open(encoding="utf-8") if l.strip()
    ]
    exp01_key = [
        json.loads(l) for l in (args.exp01_dir / "blinded_key.jsonl").open(encoding="utf-8") if l.strip()
    ]
    manifest = json.loads((args.exp01_dir / "run_manifest.json").read_text(encoding="utf-8"))
    ref_pool = [
        json.loads(l) for l in (args.exp02_dir / "reference_pool.jsonl").open(encoding="utf-8") if l.strip()
    ]
    calls, key_rows = prepare_stage3a_pairs(
        exp01_blinded, exp01_key, manifest["human_eval_blocks"], ref_pool
    )
    args.exp03_dir.mkdir(parents=True, exist_ok=True)
    eval_path = args.exp03_dir / "pairwise_eval_stage3a.jsonl"
    key_path = args.exp03_dir / "pairwise_key_stage3a.jsonl"
    with eval_path.open("w", encoding="utf-8") as fh:
        for c in calls:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    with key_path.open("w", encoding="utf-8") as fh:
        for k in key_rows:
            fh.write(json.dumps(k, ensure_ascii=False) + "\n")
    print(f"Prepared {len(calls)} Stage 3A pairwise calls -> {eval_path}")
    print(f"Key written to {key_path}")


def cmd_judge_pairs(args: argparse.Namespace) -> None:
    calls = [
        json.loads(l)
        for l in (args.exp03_dir / "pairwise_eval_stage3a.jsonl").open(encoding="utf-8")
        if l.strip()
    ]
    counts = run_pairwise_judge(
        calls,
        scores_path=args.exp03_dir / args.scores_file,
        manifest_path=args.exp03_dir / args.manifest_file,
        model=args.model,
        provider=args.provider,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        max_workers=args.workers,
    )
    print(f"Pairwise judging complete ({args.model}): {counts}")


def cmd_judge_glm_abs(args: argparse.Namespace) -> None:
    items = [
        json.loads(l)
        for l in (args.exp02_dir / "blinded_eval_ref.jsonl").open(encoding="utf-8")
        if l.strip()
    ]
    counts = run_ref_blinded_judge(
        items,
        scores_path=args.exp03_dir / "scores_abs_glm.jsonl",
        judge_manifest_path=args.exp03_dir / "judge_manifest_abs_glm.json",
        model=GLM_MODEL,
        provider=GLM_PROVIDER,
        reasoning_effort="low",
        max_tokens=2048,
        max_workers=args.workers,
    )
    print(f"GLM 5.3 Flash ref-anchored absolute judging complete: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 03 evaluation-method comparison runner")
    parser.add_argument("--exp01-dir", type=Path, default=Path("experiments/01"))
    parser.add_argument("--exp02-dir", type=Path, default=Path("experiments/02"))
    parser.add_argument("--exp03-dir", type=Path, default=EXP03_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_sem = sub.add_parser("semantic-metrics", help="Compute local MiniLM semantic & lexical metrics")
    p_sem.set_defaults(func=cmd_semantic_metrics)

    p_prep = sub.add_parser("prepare-pairs", help="Build 240 blinded Stage 3A pairwise calls")
    p_prep.set_defaults(func=cmd_prepare_pairs)

    p_jp = sub.add_parser("judge-pairs", help="Run resumable Stage 3A pairwise judging")
    p_jp.add_argument("--model", type=str, required=True)
    p_jp.add_argument("--provider", type=str, required=True)
    p_jp.add_argument("--reasoning-effort", type=str, default="low")
    p_jp.add_argument("--max-tokens", type=int, default=2048)
    p_jp.add_argument("--scores-file", type=str, required=True)
    p_jp.add_argument("--manifest-file", type=str, required=True)
    p_jp.add_argument("--workers", type=int, default=6)
    p_jp.set_defaults(func=cmd_judge_pairs)

    p_ga = sub.add_parser("judge-glm-abs", help="Run GLM 5.3 Flash ref-anchored absolute scoring on all 300")
    p_ga.add_argument("--workers", type=int, default=8)
    p_ga.set_defaults(func=cmd_judge_glm_abs)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
