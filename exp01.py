"""CLI entry point for Experiment 01 (offline preparation, gated inference, blinding)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calibrate import load_corpus_for_calibration
from semantic_walk.exp01 import (
    EXPERIMENT_DIR,
    build_stimuli,
    export_blinded_eval,
    export_stimuli_jsonl,
    load_moderate_walks,
    load_stimuli_jsonl,
    prepare_blinded_eval,
    run_generation,
    select_human_eval_blocks,
    summarize_stimuli_diagnostics,
    write_prompts_manifest,
    write_run_manifest,
)


def cmd_prepare(args: argparse.Namespace) -> None:
    exp_dir: Path = args.exp_dir
    prompts_path = write_prompts_manifest(exp_dir / "prompts.json")
    corpus = load_corpus_for_calibration(processed_dir=args.processed_dir)
    walks = load_moderate_walks(args.walks_path)
    stimuli = build_stimuli(corpus, walks)
    stimuli_path = export_stimuli_jsonl(stimuli, exp_dir / "stimuli.jsonl")
    diagnostics = summarize_stimuli_diagnostics(stimuli)
    human_blocks = select_human_eval_blocks()
    manifest_path = write_run_manifest(
        output_path=exp_dir / "run_manifest.json",
        prompts_path=prompts_path,
        stimuli_path=stimuli_path,
        walks_path=args.walks_path,
        human_eval_blocks=human_blocks,
        extra_diagnostics=diagnostics,
    )
    print(f"Prompts manifest: {prompts_path}")
    print(f"Stimuli JSONL:    {stimuli_path} ({len(stimuli)} records)")
    print(f"Run manifest:     {manifest_path}")
    print("\nStimuli QA Diagnostics:")
    print(json.dumps(diagnostics, indent=2))


def cmd_generate_qwen(args: argparse.Namespace) -> None:
    exp_dir: Path = args.exp_dir
    stimuli = load_stimuli_jsonl(exp_dir / "stimuli.jsonl")
    counts = run_generation(
        stimuli,
        backend="lm_studio",
        responses_path=exp_dir / "responses.jsonl",
    )
    print(f"Qwen pilot generation complete: {counts}")


def cmd_prepare_eval(args: argparse.Namespace) -> None:
    exp_dir: Path = args.exp_dir
    stimuli = load_stimuli_jsonl(exp_dir / "stimuli.jsonl")
    stimuli_by_id = {s["stimulus_id"]: s for s in stimuli}
    with (exp_dir / "responses.jsonl").open("r", encoding="utf-8") as fh:
        responses = [json.loads(line) for line in fh if line.strip()]
    blinded_inputs, blinded_key = prepare_blinded_eval(responses, stimuli_by_id)
    eval_path, key_path = export_blinded_eval(
        blinded_inputs,
        blinded_key,
        eval_path=exp_dir / "blinded_eval.jsonl",
        key_path=exp_dir / "blinded_key.jsonl",
    )
    print(f"Blinded eval inputs: {eval_path} ({len(blinded_inputs)} items)")
    print(f"Blinded key:         {key_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 01 runner")
    parser.add_argument("--exp-dir", type=Path, default=EXPERIMENT_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Offline stimuli generation, manifests, and QA diagnostics")
    p_prep.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p_prep.add_argument("--walks-path", type=Path, default=Path("results/walks/walks.jsonl"))
    p_prep.set_defaults(func=cmd_prepare)

    p_qwen = sub.add_parser("generate-qwen", help="Run resumable Qwen pilot inference (after approval)")
    p_qwen.set_defaults(func=cmd_generate_qwen)

    p_eval = sub.add_parser("prepare-eval", help="Create blinded evaluation inputs and key")
    p_eval.set_defaults(func=cmd_prepare_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
