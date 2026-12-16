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
    export_human_eval_sheet,
    export_stimuli_jsonl,
    format_experiment_report,
    load_moderate_walks,
    load_stimuli_jsonl,
    prepare_blinded_eval,
    run_blinded_judge,
    run_generation,
    select_human_eval_blocks,
    summarize_scores,
    summarize_stimuli_diagnostics,
    write_experiment_report,
    write_prompts_manifest,
    write_run_manifest,
    write_summary_json,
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


def cmd_export_human_sheet(args: argparse.Namespace) -> None:
    exp_dir: Path = args.exp_dir
    with (exp_dir / "blinded_eval.jsonl").open("r", encoding="utf-8") as fh:
        blinded_inputs = [json.loads(line) for line in fh if line.strip()]
    with (exp_dir / "blinded_key.jsonl").open("r", encoding="utf-8") as fh:
        blinded_key = [json.loads(line) for line in fh if line.strip()]
    manifest = json.loads((exp_dir / "run_manifest.json").read_text(encoding="utf-8"))
    sheet_path, csv_path, n_rows = export_human_eval_sheet(
        blinded_inputs,
        blinded_key,
        manifest["human_eval_blocks"],
        sheet_path=exp_dir / "human_eval_sheet.md",
        template_csv_path=exp_dir / "human_eval_scores_template.csv",
    )
    print(f"Human eval sheet:    {sheet_path} ({n_rows} anonymized answers)")
    print(f"Scoring CSV template:{csv_path}")


def cmd_judge(args: argparse.Namespace) -> None:
    exp_dir: Path = args.exp_dir
    with (exp_dir / "blinded_eval.jsonl").open("r", encoding="utf-8") as fh:
        blinded_inputs = [json.loads(line) for line in fh if line.strip()]
    counts = run_blinded_judge(
        blinded_inputs,
        scores_path=exp_dir / args.scores_file,
        judge_manifest_path=exp_dir / args.manifest_file,
        model=args.model,
        provider=args.provider,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        max_workers=args.workers,
    )
    print(f"Blinded judge scoring complete ({args.model}, effort={args.reasoning_effort}): {counts}")


def cmd_analyze(args: argparse.Namespace) -> None:
    import pandas as pd

    exp_dir: Path = args.exp_dir
    with (exp_dir / "blinded_key.jsonl").open("r", encoding="utf-8") as fh:
        key_by_id = {r["eval_id"]: r for r in (json.loads(l) for l in fh if l.strip())}
    with (exp_dir / "scores.jsonl").open("r", encoding="utf-8") as fh:
        score_rows = [json.loads(l) for l in fh if l.strip()]

    merged = []
    for row in score_rows:
        if row.get("status") != "ok":
            continue
        k = key_by_id[row["eval_id"]]
        merged.append({**k, **row["scores"]})

    df = pd.DataFrame(merged)
    summary = summarize_scores(df)
    summary["n_scored"] = len(merged)
    out = write_summary_json(summary, exp_dir / "summary.json")

    responses_df = None
    if (exp_dir / "responses.jsonl").is_file():
        resp_rows = [json.loads(l) for l in (exp_dir / "responses.jsonl").open(encoding="utf-8") if l.strip()]
        responses_df = pd.DataFrame(
            [
                {
                    "condition": r["condition"],
                    "prompt_tokens": r["usage"]["prompt_tokens"],
                    "completion_tokens": r["usage"]["completion_tokens"],
                    "response_words": r["response_words"],
                    "truncated": r["truncated"],
                }
                for r in resp_rows
                if r.get("status") == "ok"
            ]
        )

    stimuli_diag = None
    if (exp_dir / "run_manifest.json").is_file():
        stimuli_diag = json.loads((exp_dir / "run_manifest.json").read_text(encoding="utf-8")).get(
            "stimuli_diagnostics"
        )
    judge_manifest = (
        json.loads((exp_dir / "judge_manifest.json").read_text(encoding="utf-8"))
        if (exp_dir / "judge_manifest.json").is_file()
        else None
    )

    report_text = format_experiment_report(
        summary,
        df,
        responses_df=responses_df,
        stimuli_diagnostics=stimuli_diag,
        judge_manifest=judge_manifest,
    )
    report_path = write_experiment_report(report_text, exp_dir / "report.md")
    print(f"Summary written to {out} ({len(merged)} scored items)")
    print(f"Report written to  {report_path}")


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

    p_human = sub.add_parser("export-human-sheet", help="Export 60-answer anonymized human eval sheet")
    p_human.set_defaults(func=cmd_export_human_sheet)

    p_judge = sub.add_parser("judge", help="Run resumable blinded judge scoring")
    p_judge.add_argument("--model", type=str, default="openai/gpt-6.2-sol")
    p_judge.add_argument("--provider", type=str, default="openai")
    p_judge.add_argument("--reasoning-effort", type=str, default="low")
    p_judge.add_argument("--max-tokens", type=int, default=1500)
    p_judge.add_argument("--scores-file", type=str, default="scores.jsonl")
    p_judge.add_argument("--manifest-file", type=str, default="judge_manifest.json")
    p_judge.add_argument("--workers", type=int, default=8)
    p_judge.set_defaults(func=cmd_judge)

    p_analyze = sub.add_parser("analyze", help="Run paired prompt-level bootstrap analysis")
    p_analyze.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
