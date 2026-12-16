"""Unit tests for deterministic semantic walks, revisit exclusion, and non-shifting rank boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from calibrate import normalize_matrix
from semantic_walk.corpus import Corpus, CorpusAudit
from semantic_walk.walk import (
    DEFAULT_SEEDS,
    WALK_CONFIGS,
    WalkConfig,
    compute_cosine_distances_from_index,
    export_walks_jsonl,
    format_walks_report,
    run_walk,
    write_walks_report,
)


def _make_synthetic_corpus(embeddings: np.ndarray) -> Corpus:
    n, dim = embeddings.shape
    normed = normalize_matrix(embeddings)
    ids = [f"id-{i}" for i in range(n)]
    bodies = [f"Title: Node {i} Content: Synthetic article number {i} for walk testing." for i in range(n)]
    audit = CorpusAudit(
        total_rows=n,
        valid_rows=n,
        kept_rows=n,
        expected_dim=dim,
        dimension_counts={dim: n},
        malformed_rows=0,
        wrong_dim_rows=0,
        nan_rows=0,
        inf_rows=0,
        zero_norm_rows=0,
        empty_body_rows=0,
        duplicate_id_count=0,
        duplicate_body_count=0,
        duplicate_vector_count=0,
        pre_norm_min=1.0,
        pre_norm_max=1.0,
        pre_norm_mean=1.0,
        pre_norm_std=0.0,
        post_norm_min=1.0,
        post_norm_max=1.0,
        post_norm_max_abs_err=0.0,
    )
    return Corpus(ids=ids, bodies=bodies, embeddings=normed, audit=audit)


def _make_circle_corpus(n: int) -> Corpus:
    """Place n vectors on the unit circle at strictly increasing angles [0, pi/2]."""
    angles = np.linspace(0.0, np.pi / 2.0, n, dtype=np.float64)
    vecs = np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32)
    return _make_synthetic_corpus(vecs)


def test_default_walk_configurations() -> None:
    assert set(WALK_CONFIGS.keys()) == {"Close", "Moderate", "Exploratory", "Remote"}
    assert (WALK_CONFIGS["Close"].start_rank, WALK_CONFIGS["Close"].end_rank) == (11, 25)
    assert (WALK_CONFIGS["Moderate"].start_rank, WALK_CONFIGS["Moderate"].end_rank) == (26, 75)
    assert (WALK_CONFIGS["Exploratory"].start_rank, WALK_CONFIGS["Exploratory"].end_rank) == (76, 225)
    assert (WALK_CONFIGS["Remote"].start_rank, WALK_CONFIGS["Remote"].end_rank) == (226, 1125)
    assert DEFAULT_SEEDS == (42, 43, 44, 45, 46)


def test_walk_determinism_and_no_revisits() -> None:
    rng = np.random.default_rng(123)
    corpus = _make_synthetic_corpus(rng.normal(size=(1_500, 16)).astype(np.float32))

    for cfg_name, cfg in WALK_CONFIGS.items():
        w1 = run_walk(corpus, anchor_idx=0, config=cfg_name, seed=42, num_hops=3)
        w2 = run_walk(corpus, anchor_idx=0, config=cfg_name, seed=42, num_hops=3)
        w_other = run_walk(corpus, anchor_idx=0, config=cfg_name, seed=43, num_hops=3)

        assert w1 == w2
        assert [s.corpus_id for s in w1.steps] != [s.corpus_id for s in w_other.steps]
        assert len(w1.steps) == 4  # hop 0 + 3 hops

        # No revisits
        visited_ids = [s.corpus_id for s in w1.steps]
        assert len(visited_ids) == len(set(visited_ids))

        # Hop 0 checks
        assert w1.steps[0].hop == 0
        assert w1.steps[0].neighbor_rank is None
        assert w1.steps[0].distance_from_prev is None
        assert w1.steps[0].distance_from_anchor == 0.0

        # Hop 1..3 rank bounds and exact distances
        anchor_dists = compute_cosine_distances_from_index(corpus.embeddings, 0)
        for hop_i in range(1, 4):
            step = w1.steps[hop_i]
            prev_idx = int(w1.steps[hop_i - 1].corpus_id.split("-")[1])
            curr_idx = int(step.corpus_id.split("-")[1])
            prev_dists = compute_cosine_distances_from_index(corpus.embeddings, prev_idx)

            assert step.hop == hop_i
            assert step.seed == 42
            assert step.neighbor_rank is not None
            assert cfg.start_rank <= step.neighbor_rank <= cfg.end_rank
            assert step.distance_from_prev == pytest.approx(prev_dists[curr_idx], abs=1e-7)
            assert step.distance_from_anchor == pytest.approx(anchor_dists[curr_idx], abs=1e-7)


def test_visited_exclusion_does_not_shift_neighborhood_boundaries() -> None:
    """Verify visited nodes inside [1, end_rank] are excluded without pulling in rank end_rank + 1."""
    # Construct 10 points along the unit circle: 0, 1, 2, ..., 9.
    # Start at index 0 with band [2, 3]:
    # - From 0: neighbors in order are 1 (rank 1), 2 (rank 2), 3 (rank 3), 4 (rank 4), ...
    #   Hop 1 picks either 2 or 3. Suppose we use band [2, 2] for hop 1? Even cleaner:
    #   Use a 2-hop walk with band [1, 2] starting at index 0!
    #   - Hop 1 from 0: rank 1 = node 1, rank 2 = node 2.
    #     Whichever is picked, say node 1:
    #     From node 1: its rank-1 and rank-2 neighbors are {0, 2} (symmetric on uniform grid!).
    #     Because node 0 is ALREADY visited, excluding node 0 WITHOUT shifting boundaries leaves ONLY
    #     node 2 (never node 3, which is rank 3 from node 1!).
    #   And if hop 1 picks node 2:
    #     From node 2: its rank-1 and rank-2 neighbors are {1, 3} (neither visited).
    # Now engineer a case where ALL nodes in [start_rank, end_rank] are visited -> MUST raise RuntimeError
    # rather than shifting the boundary to pull in rank end_rank + 1!
    corpus = _make_circle_corpus(10)
    # Single-slot band [1, 1]:
    # Hop 1 from node 0 -> MUST pick node 1 (rank 1).
    # Hop 2 from node 1 -> rank 1 neighbor of node 1 is node 0 (tie with node 2 broken by smaller index 0!).
    # Because node 0 is visited and boundaries MUST NOT shift to rank 2 (node 2), hop 2 MUST fail!
    cfg_single = WalkConfig(name="Single", start_rank=1, end_rank=1)
    with pytest.raises(RuntimeError, match="No unvisited candidates remain"):
        run_walk(corpus, anchor_idx=0, config=cfg_single, seed=42, num_hops=2)

    # Now test band [1, 2] starting at node 0 with a seed that picks node 1 on hop 1:
    # At hop 2 from node 1, ranks 1..2 are {node 0 (visited), node 2 (unvisited)}; rank 3 is node 3.
    # Across 20 different seeds where hop 1 lands on node 1, hop 2 MUST ALWAYS pick node 2 (rank 2)
    # and NEVER node 3 (rank 3).
    cfg_two = WalkConfig(name="Two", start_rank=1, end_rank=2)
    checked_node1_branch = 0
    for seed in range(50):
        w = run_walk(corpus, anchor_idx=0, config=cfg_two, seed=seed, num_hops=2)
        if w.steps[1].corpus_id == "id-1":
            checked_node1_branch += 1
            assert w.steps[2].corpus_id == "id-2"
            assert w.steps[2].neighbor_rank == 2
    assert checked_node1_branch > 0


def test_jsonl_export_and_report_generation(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    corpus = _make_synthetic_corpus(rng.normal(size=(200, 8)).astype(np.float32))
    cfg = WalkConfig(name="Close", start_rank=11, end_rank=25)

    walks = [
        run_walk(corpus, anchor_idx=0, config=cfg, seed=s, num_hops=3, anchor_label="gravity")
        for s in (42, 43)
    ]

    jsonl_path = export_walks_jsonl(walks, tmp_path / "walks.jsonl")
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    loaded = [json.loads(line) for line in lines]
    assert loaded[0]["anchor"] == "gravity"
    assert loaded[0]["config"] == "Close"
    assert loaded[0]["seed"] == 42
    assert len(loaded[0]["steps"]) == 4

    report_path = write_walks_report(walks, tmp_path / "walks_report.md")
    report = report_path.read_text(encoding="utf-8")
    assert report == format_walks_report(walks)
    assert "Semantic Walk Trajectories Report" in report
    assert "Seed 42" in report
    assert "Seed 43" in report
    assert "Close" in report
