"""Run deterministic three-hop semantic walks across 12 anchor articles and 4 rank configurations."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from calibrate import ANCHORS, load_corpus_for_calibration, resolve_stored_anchor_vectors
from semantic_walk.walk import (
    DEFAULT_NUM_HOPS,
    DEFAULT_SEEDS,
    WALK_CONFIGS,
    WalkConfig,
    WalkResult,
    compute_cosine_distances_from_index,
    export_walks_jsonl,
    run_walk,
    write_walks_report,
)

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_OUTPUT_DIR = Path("results/walks")


def run_walk_experiment(
    *,
    anchors: Sequence[str] = ANCHORS,
    configs: Sequence[WalkConfig] | None = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    num_hops: int = DEFAULT_NUM_HOPS,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[WalkResult], Path, Path]:
    """Run all anchor × configuration × seed walks and export JSONL + Markdown report."""
    corpus = load_corpus_for_calibration(processed_dir=processed_dir)
    _, matched_anchors = resolve_stored_anchor_vectors(anchors, corpus)
    active_configs = list(configs) if configs is not None else list(WALK_CONFIGS.values())

    walks: list[WalkResult] = []
    for anchor in anchors:
        anchor_idx = matched_anchors[anchor]["corpus_index"]
        anchor_distances = compute_cosine_distances_from_index(corpus.embeddings, anchor_idx)
        for cfg in active_configs:
            for seed in seeds:
                walks.append(
                    run_walk(
                        corpus,
                        anchor_idx,
                        cfg,
                        seed=seed,
                        num_hops=num_hops,
                        anchor_label=anchor,
                        anchor_distances=anchor_distances,
                    )
                )

    jsonl_path = export_walks_jsonl(walks, output_dir / "walks.jsonl")
    report_path = write_walks_report(walks, output_dir / "walks_report.md")
    return walks, jsonl_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic three-hop semantic walks from 12 Wikipedia anchor articles."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory containing normalized corpus artifacts",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for walks.jsonl and walks_report.md",
    )
    parser.add_argument(
        "--hops",
        type=int,
        default=DEFAULT_NUM_HOPS,
        help="Number of hops per walk (default: 3)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    walks, jsonl_path, report_path = run_walk_experiment(
        num_hops=args.hops,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
    )
    elapsed = time.perf_counter() - t0
    print(f"Completed {len(walks)} walks ({args.hops} hops each) in {elapsed:.2f}s")
    print(f"JSONL export: {jsonl_path}")
    print(f"Report:       {report_path}")


if __name__ == "__main__":
    main()
