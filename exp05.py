"""CLI entry point for Experiment 05 (Distance vs. Rank across 24 unseen density-stratified tasks)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate import load_corpus_for_calibration
from semantic_walk.clients import LM_STUDIO_EMBEDDING_MODEL, embed_texts, make_lm_studio_client
from semantic_walk.corpus import load_normalized_corpus
from semantic_walk.exp01 import (
    RUBRIC_DIMENSIONS,
    paired_contrast_analysis,
    run_generation,
    sha256_file,
)
from semantic_walk.exp02 import build_reference_pool_stimuli, run_ref_blinded_judge, run_reference_pool_generation
from semantic_walk.exp03 import evaluate_score_vector_against_human
from semantic_walk.exp04 import prepare_exp04_blinded_eval
from semantic_walk.exp05 import (
    DISTANCE_BANDS,
    EXP05_BLINDED_SEED,
    EXP05_BOOTSTRAP_SEED,
    EXP05_CONDITIONS,
    EXP05_DIR,
    EXP05_GEN_EXEC_SEED,
    EXP05_PROMPTS,
    EXP05_REF_EXEC_SEED,
    EXP05_REF_SEEDS,
    EXP05_WALK_CONDITIONS,
    EXP05_WALK_SEEDS,
    RANK_BANDS,
    analyze_distance_vs_rank_interaction,
    analyze_exp05_human_eval,
    build_exp05_walks_and_stimuli,
    plot_exp05_results,
    select_exp05_human_eval_blocks,
)


def cmd_prepare(args: argparse.Namespace) -> None:
    exp05_dir: Path = args.exp05_dir
    exp05_dir.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus_for_calibration(processed_dir=args.processed_dir)

    prompts_path = exp05_dir / "prompts.json"
    prompts_payload = {
        "protocol_version": "1.0",
        "conditions": list(EXP05_CONDITIONS),
        "rank_bands": {k: list(v) for k, v in RANK_BANDS.items()},
        "distance_bands": {k: list(v) for k, v in DISTANCE_BANDS.items()},
        "walk_seeds": list(EXP05_WALK_SEEDS),
        "reference_seeds": list(EXP05_REF_SEEDS),
        "prompts": [p.to_dict() for p in EXP05_PROMPTS],
    }
    prompts_path.write_text(json.dumps(prompts_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    walks, stimuli, audit = build_exp05_walks_and_stimuli(corpus)
    walks_path = exp05_dir / "walks.jsonl"
    stimuli_path = exp05_dir / "stimuli.jsonl"
    with walks_path.open("w", encoding="utf-8") as fh:
        for w in walks:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")
    with stimuli_path.open("w", encoding="utf-8") as fh:
        for s in stimuli:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    human_blocks = select_exp05_human_eval_blocks()
    manifest = {
        "experiment": "05_distance_vs_rank",
        "protocol_version": "1.0",
        "seeds": {
            "walk_seeds": list(EXP05_WALK_SEEDS),
            "ref_seeds": list(EXP05_REF_SEEDS),
            "ref_exec_seed": EXP05_REF_EXEC_SEED,
            "gen_exec_seed": EXP05_GEN_EXEC_SEED,
            "blinded_seed": EXP05_BLINDED_SEED,
            "bootstrap_seed": EXP05_BOOTSTRAP_SEED,
        },
        "human_eval_blocks": human_blocks,
        "hashes": {
            "prompts_json": sha256_file(prompts_path),
            "walks_jsonl": sha256_file(walks_path),
            "stimuli_jsonl": sha256_file(stimuli_path),
        },
        "walk_audit": audit,
    }
    manifest_path = exp05_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Prompts:  {prompts_path} ({len(EXP05_PROMPTS)} unseen tasks)")
    print(f"Walks:    {walks_path} ({len(walks)} walks, {audit['total_fallback_hops']} fallback hops)")
    print(f"Stimuli:  {stimuli_path} ({len(stimuli)} stimuli)")
    print(f"Manifest: {manifest_path} ({len(human_blocks)} pre-selected human-eval blocks = 60 responses)")
    print("\n=== Pre-Generation Walk Audit by Condition ===")
    for cond, st in audit["by_condition"].items():
        print(
            f"  {cond}: mean_hop={st['hop_distance_mean']:.3f} (sd={st['hop_distance_std']:.3f}) | "
            f"final_anchor={st['final_anchor_distance_mean']:.3f} | rank_med={st['realized_rank_median']:.1f} | "
            f"pool_min/med/max={st['pool_size_min']}/{st['pool_size_median']:.0f}/{st['pool_size_max']} | "
            f"fallbacks={st['n_fallback_hops']} | rho(d50, hop_d)={st['spearman_anchor_d50_vs_hop_dist']:+.3f}"
        )
    if audit["fallbacks"]:
        print("\nFallbacks logged:")
        for fb in audit["fallbacks"]:
            print(" ", fb)


def cmd_generate_pool(args: argparse.Namespace) -> None:
    stimuli = build_reference_pool_stimuli(prompts=EXP05_PROMPTS, ref_seeds=EXP05_REF_SEEDS)
    counts = run_reference_pool_generation(
        stimuli,
        pool_path=args.exp05_dir / "reference_pool.jsonl",
        execution_seed=EXP05_REF_EXEC_SEED,
        max_workers=args.workers,
    )
    print(f"Experiment 05 reference pool complete: {counts}")


def cmd_generate(args: argparse.Namespace) -> None:
    stimuli = [
        json.loads(l) for l in (args.exp05_dir / "stimuli.jsonl").open(encoding="utf-8") if l.strip()
    ]
    counts = run_generation(
        stimuli,
        backend="lm_studio",
        responses_path=args.exp05_dir / "responses.jsonl",
        execution_seed=EXP05_GEN_EXEC_SEED,
        max_workers=args.workers,
    )
    print(f"Experiment 05 experimental generation complete: {counts}")


def cmd_judge(args: argparse.Namespace) -> None:
    stimuli_by_id = {
        r["stimulus_id"]: r
        for r in (json.loads(l) for l in (args.exp05_dir / "stimuli.jsonl").open(encoding="utf-8") if l.strip())
    }
    responses = [
        json.loads(l) for l in (args.exp05_dir / "responses.jsonl").open(encoding="utf-8") if l.strip()
    ]
    ref_pool = [
        json.loads(l) for l in (args.exp05_dir / "reference_pool.jsonl").open(encoding="utf-8") if l.strip()
    ]
    eval_path = args.exp05_dir / "blinded_eval_ref.jsonl"
    key_path = args.exp05_dir / "blinded_key.jsonl"
    if not eval_path.is_file():
        blinded, key = prepare_exp04_blinded_eval(
            responses, stimuli_by_id, ref_pool, seed=EXP05_BLINDED_SEED
        )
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
        scores_path=args.exp05_dir / "scores_sol.jsonl",
        judge_manifest_path=args.exp05_dir / "judge_manifest_sol.json",
        model="openai/gpt-6.2-sol",
        provider="openai",
        reasoning_effort="low",
        max_tokens=1500,
        max_workers=args.workers,
    )
    print(f"Experiment 05 Sol Ref judging complete: {counts}")


def cmd_analyze(args: argparse.Namespace) -> None:
    exp05_dir: Path = args.exp05_dir
    # 1. Local MiniLM semantic metrics
    responses = [
        json.loads(l) for l in (exp05_dir / "responses.jsonl").open(encoding="utf-8") if l.strip()
    ]
    responses = [r for r in responses if r.get("status") == "ok"]
    stimuli_by_id = {
        r["stimulus_id"]: r
        for r in (json.loads(l) for l in (exp05_dir / "stimuli.jsonl").open(encoding="utf-8") if l.strip())
    }
    key_rows = [json.loads(l) for l in (exp05_dir / "blinded_key.jsonl").open(encoding="utf-8") if l.strip()]
    key_by_stim = {r["stimulus_id"]: r["eval_id"] for r in key_rows}
    key_by_id = {r["eval_id"]: r for r in key_rows}
    ref_pool = [
        r for r in (json.loads(l) for l in (exp05_dir / "reference_pool.jsonl").open(encoding="utf-8") if l.strip())
        if r.get("status") == "ok"
    ]
    corpus = load_normalized_corpus(Path("data/processed"))
    id_to_cidx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    client = make_lm_studio_client()

    def _embed(texts: list[str]) -> np.ndarray:
        batches = [embed_texts(texts[i : i + 32], model=LM_STUDIO_EMBEDDING_MODEL, client=client) for i in range(0, len(texts), 32)]
        mat = np.vstack(batches).astype(np.float64)
        return (mat / np.linalg.norm(mat, axis=1, keepdims=True)).astype(np.float32)

    cand_embs = _embed([r["response_text"] for r in responses])
    ref_embs = _embed([r["response_text"] for r in ref_pool])
    ref_by_pid = {
        p.prompt_id: ref_embs[[i for i, r in enumerate(ref_pool) if r["prompt_id"] == p.prompt_id]]
        for p in EXP05_PROMPTS
    }

    sem_rows = []
    for i, r in enumerate(responses):
        sid = r["stimulus_id"]
        stim = stimuli_by_id[sid]
        vec = cand_embs[i]
        ref_dists = 1.0 - np.clip(ref_by_pid[stim["prompt_id"]] @ vec, -1.0, 1.0)
        if stim["references"]:
            inj = np.vstack([corpus.embeddings[id_to_cidx[h["corpus_id"]]] for h in stim["references"]])
            uptake = float(np.clip(inj @ vec, -1.0, 1.0).mean())
        else:
            uptake = float("nan")
        wd = stim["walk_diagnostics"] or {}
        sem_rows.append(
            {
                "eval_id": key_by_stim[sid],
                "stimulus_id": sid,
                "prompt_id": stim["prompt_id"],
                "walk_seed": int(r["walk_seed"]),
                "condition": r["condition"],
                "anchor_d50": float(stim["anchor_d50"]),
                "min_dist_to_ref_pool": float(ref_dists.min()),
                "mean_dist_to_ref_pool": float(ref_dists.mean()),
                "diagnostic_ref_uptake_mean": uptake,
                "mean_hop_distance": wd.get("mean_hop_distance", float("nan")),
                "mean_neighbor_rank": wd.get("mean_neighbor_rank", float("nan")),
                "mean_pool_size": wd.get("mean_pool_size", float("nan")),
            }
        )
    sem_df = pd.DataFrame(sem_rows)
    sem_df.to_csv(exp05_dir / "semantic_metrics.csv", index=False)

    # 2. Merge Sol Ref scores + run primary interaction & secondary contrasts
    score_rows = {}
    for l in (exp05_dir / "scores_sol.jsonl").open(encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("status") == "ok":
            score_rows[r["eval_id"]] = {**key_by_id[r["eval_id"]], **r["scores"]}
    df = pd.DataFrame(list(score_rows.values())).merge(
        sem_df.drop(columns=["stimulus_id", "prompt_id", "walk_seed", "condition", "anchor_d50"]),
        on="eval_id",
        how="inner",
    )

    by_cond = {}
    for cond in EXP05_CONDITIONS:
        sub = df[df["condition"] == cond]
        by_cond[cond] = {
            "n": int(len(sub)),
            "metrics": {
                d: {"mean": float(sub[d].mean()), "std": float(sub[d].std(ddof=1))}
                for d in (*RUBRIC_DIMENSIONS, "min_dist_to_ref_pool", "diagnostic_ref_uptake_mean")
            },
        }

    pids = [p.prompt_id for p in EXP05_PROMPTS]
    vs_baseline = {
        f"{c}_minus_B": {
            d: paired_contrast_analysis(
                df, treatment=c, control="B", metric=d, prompt_ids=pids, bootstrap_seed=EXP05_BOOTSTRAP_SEED
            )
            for d in RUBRIC_DIMENSIONS
        }
        for c in EXP05_WALK_CONDITIONS
    }

    interaction = {
        d: analyze_distance_vs_rank_interaction(df, metric=d, bootstrap_seed=EXP05_BOOTSTRAP_SEED)
        for d in ("creative_merit", "originality", "usefulness")
    }
    plot_path = plot_exp05_results(interaction["creative_merit"], exp05_dir / "distance_vs_rank_density.png")

    summary = {
        "n_scored": len(df),
        "by_condition": by_cond,
        "vs_baseline": vs_baseline,
        "interaction": interaction,
    }
    (exp05_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Summary -> {exp05_dir / 'summary.json'} | Plot -> {plot_path}")


def cmd_analyze_human(args: argparse.Namespace) -> None:
    exp05_dir: Path = args.exp05_dir
    human_csv = exp05_dir / "human_eval_scores.csv"
    if not human_csv.is_file():
        raise FileNotFoundError(f"Missing human evaluation CSV: {human_csv}")

    h_df = pd.read_csv(human_csv)
    missing = {d: int(h_df[d].isna().sum()) for d in RUBRIC_DIMENSIONS if h_df[d].isna().any()}
    if missing:
        raise ValueError(f"Incomplete human ratings in {human_csv}: {missing}")

    key_df = pd.DataFrame(
        [json.loads(l) for l in (exp05_dir / "blinded_key.jsonl").open(encoding="utf-8") if l.strip()]
    )
    sol_rows = [
        {"eval_id": r["eval_id"], **{f"sol_{d}": int(r["scores"][d]) for d in RUBRIC_DIMENSIONS}}
        for r in (json.loads(l) for l in (exp05_dir / "scores_sol.jsonl").open(encoding="utf-8") if l.strip())
        if r.get("status") == "ok"
    ]
    sol_df = pd.DataFrame(sol_rows)
    sem_df = pd.read_csv(exp05_dir / "semantic_metrics.csv")
    meta_df = pd.DataFrame([p.to_dict() for p in EXP05_PROMPTS])[["prompt_id", "density_quartile", "task_type"]]

    merged = (
        h_df.rename(columns={d: f"human_{d}" for d in RUBRIC_DIMENSIONS})
        .merge(key_df, on=["eval_id", "prompt_id"], how="inner")
        .merge(sol_df, on="eval_id", how="inner")
        .merge(
            sem_df[["eval_id", "min_dist_to_ref_pool", "mean_dist_to_ref_pool", "diagnostic_ref_uptake_mean"]],
            on="eval_id",
            how="inner",
        )
        .merge(meta_df, on="prompt_id", how="inner")
    )
    if len(merged) != 60:
        raise ValueError(f"Expected 60 merged human+Sol rows, got {len(merged)}")

    summary = analyze_exp05_human_eval(merged, bootstrap_seed=EXP05_BOOTSTRAP_SEED)

    # Optional pooled Exp 01 + Exp 05 human-vs-Sol Ref agreement (120 items, 24 unique tasks)
    exp01_csv = Path("experiments/01/human_eval_scores.csv")
    exp01_key = Path("experiments/01/blinded_key.jsonl")
    exp02_sol = Path("experiments/02/scores_sol.jsonl")
    if exp01_csv.is_file() and exp01_key.is_file() and exp02_sol.is_file():
        h1 = pd.read_csv(exp01_csv)
        k1 = pd.DataFrame([json.loads(l) for l in exp01_key.open(encoding="utf-8") if l.strip()])
        s1 = pd.DataFrame(
            [
                {"eval_id": r["eval_id"], **{f"sol_{d}": int(r["scores"][d]) for d in RUBRIC_DIMENSIONS}}
                for r in (json.loads(l) for l in exp02_sol.open(encoding="utf-8") if l.strip())
                if r.get("status") == "ok"
            ]
        )
        d1 = (
            h1.rename(columns={d: f"human_{d}" for d in RUBRIC_DIMENSIONS})
            .merge(k1[["eval_id", "prompt_id"]], on=["eval_id", "prompt_id"], how="inner")
            .merge(s1, on="eval_id", how="inner")
        )
        cols = ["eval_id", "prompt_id", *[f"human_{d}" for d in RUBRIC_DIMENSIONS], *[f"sol_{d}" for d in RUBRIC_DIMENSIONS]]
        pooled = pd.concat([d1[cols], merged[cols]], ignore_index=True)
        summary["pooled_exp01_exp05_agreement"] = {
            "n_responses": int(len(pooled)),
            "n_tasks": int(pooled["prompt_id"].nunique()),
            "by_dimension": {
                d: evaluate_score_vector_against_human(
                    pooled, f"sol_{d}", f"human_{d}", bootstrap_seed=EXP05_BOOTSTRAP_SEED
                )
                for d in RUBRIC_DIMENSIONS
            },
        }

    out_path = exp05_dir / "human_eval_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Human eval summary -> {out_path} (n={summary['n_responses']}, {summary['n_tasks']} tasks)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 05 runner")
    parser.add_argument("--exp05-dir", type=Path, default=EXP05_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p_prep.set_defaults(func=cmd_prepare)

    p_pool = sub.add_parser("generate-pool")
    p_pool.add_argument("--workers", type=int, default=4)
    p_pool.set_defaults(func=cmd_generate_pool)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--workers", type=int, default=4)
    p_gen.set_defaults(func=cmd_generate)

    p_j = sub.add_parser("judge")
    p_j.add_argument("--workers", type=int, default=8)
    p_j.set_defaults(func=cmd_judge)

    p_an = sub.add_parser("analyze")
    p_an.set_defaults(func=cmd_analyze)

    p_hu = sub.add_parser("analyze-human")
    p_hu.set_defaults(func=cmd_analyze_human)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
