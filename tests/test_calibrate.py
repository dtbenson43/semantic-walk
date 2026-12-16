"""Unit tests for calibrate.py: normalization, cosine distance, percentile bands, and determinism."""

from __future__ import annotations

import numpy as np
import pytest

from calibrate import (
    ANCHORS,
    CLOSE_RANK_BANDS,
    DEFAULT_SEED,
    EXCERPT_LENGTH,
    PERCENTILE_BANDS,
    SAMPLES_PER_BAND,
    TOP_K_NEAREST,
    band_rank_positions,
    compute_cosine_distances,
    compute_distance_stats,
    normalize_matrix,
    normalize_vector,
    parse_title_and_excerpt,
    rank_band_positions,
    resolve_stored_anchor_vectors,
    sample_anchor_entries,
    sample_anchor_rank_bands,
)
from semantic_walk.corpus import Corpus, CorpusAudit


def _make_synthetic_corpus(n: int = 120_000, dim: int = 8, seed: int = 7) -> Corpus:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, dim)).astype(np.float32)
    embeddings = normalize_matrix(raw)
    ids = [str(i) for i in range(n)]
    bodies = [
        f"Title: Article {i} Content: " + ("word " * 60) + f"end-{i}"
        for i in range(n)
    ]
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
    return Corpus(ids=ids, bodies=bodies, embeddings=embeddings, audit=audit)


def test_vector_and_matrix_normalization() -> None:
    vec = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    unit = normalize_vector(vec)
    assert unit.dtype == np.float32
    np.testing.assert_allclose(unit, np.array([0.6, 0.8, 0.0], dtype=np.float32), atol=1e-6)
    assert abs(float(np.linalg.norm(unit)) - 1.0) < 1e-6

    mat = np.array([[3.0, 4.0], [0.0, -5.0], [1.0, 1.0]], dtype=np.float32)
    mat_unit = normalize_matrix(mat)
    assert mat_unit.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(mat_unit, axis=1), np.ones(3), atol=1e-6)

    with pytest.raises(ValueError, match="zero-norm"):
        normalize_vector(np.zeros(4))
    with pytest.raises(ValueError, match="NaN or Inf"):
        normalize_vector(np.array([1.0, np.nan, 0.0]))
    with pytest.raises(ValueError, match="NaN or Inf"):
        normalize_vector(np.array([1.0, np.inf, 0.0]))
    with pytest.raises(ValueError, match="zero-norm"):
        normalize_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))


def test_cosine_distance_calculation() -> None:
    corpus_vecs = normalize_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0],  # identical -> dist 0.0
                [0.0, 1.0, 0.0],  # orthogonal -> dist 1.0
                [-1.0, 0.0, 0.0],  # opposite -> dist 2.0
                [1.0, 1.0, 0.0],  # 45 deg -> dist 1 - sqrt(2)/2
            ],
            dtype=np.float32,
        )
    )
    # Unnormalized anchor should still produce exact cosine distances
    anchor = np.array([5.0, 0.0, 0.0], dtype=np.float32)
    dists = compute_cosine_distances(corpus_vecs, anchor)

    expected = np.array([0.0, 1.0, 2.0, 1.0 - np.sqrt(0.5)], dtype=np.float64)
    np.testing.assert_allclose(dists, expected, atol=1e-6)
    assert float(dists.min()) >= 0.0
    assert float(dists.max()) <= 2.0

    # Overshoot clipping: slightly >1 norm should not produce negative distance
    slightly_over = np.array([[1.000001, 0.0, 0.0]], dtype=np.float32)
    clipped = compute_cosine_distances(slightly_over, np.array([1.0, 0.0, 0.0]))
    assert clipped[0] == 0.0

    with pytest.raises(ValueError, match="Dimension mismatch"):
        compute_cosine_distances(corpus_vecs, np.array([1.0, 0.0]))


def test_percentile_band_boundaries_disjoint_and_exact() -> None:
    n = 224_482
    all_positions: list[int] = []
    prev_max_rank = None

    for label, low_pct, high_pct in PERCENTILE_BANDS:
        positions = band_rank_positions(n, low_pct, high_pct)
        assert len(positions) >= SAMPLES_PER_BAND, f"Band {label} too small"
        ranks = positions + 1
        pcts = (ranks / n) * 100.0

        assert float(pcts.min()) > low_pct
        assert float(pcts.max()) <= high_pct
        if prev_max_rank is not None:
            # Strictly contiguous and disjoint across adjacent bands
            assert int(ranks[0]) == prev_max_rank + 1
        prev_max_rank = int(ranks[-1])
        all_positions.extend(positions.tolist())

    # Final band (50-100%) must include the farthest entry (rank == n, percentile == 100.0)
    assert prev_max_rank == n
    # No overlaps across any bands
    assert len(all_positions) == len(set(all_positions))
    # Top-10 nearest (ranks 1..10) must be strictly below 0.01% for N=224,482
    first_band_min_rank = int(band_rank_positions(n, 0.01, 0.1)[0]) + 1
    assert first_band_min_rank > TOP_K_NEAREST


def test_deterministic_sampling_and_band_membership() -> None:
    corpus = _make_synthetic_corpus(n=120_000, dim=8)
    anchor_vec = normalize_vector(np.array([1.0, 0.5, -0.25, 0.1, 0.0, 0.2, -0.3, 0.4]))
    distances = compute_cosine_distances(corpus.embeddings, anchor_vec)

    run1 = sample_anchor_entries("gravity", corpus, distances, rng=np.random.default_rng(DEFAULT_SEED))
    run2 = sample_anchor_entries("gravity", corpus, distances, rng=np.random.default_rng(DEFAULT_SEED))
    run_diff = sample_anchor_entries("gravity", corpus, distances, rng=np.random.default_rng(DEFAULT_SEED + 1))

    assert run1 == run2
    assert len(run1) == TOP_K_NEAREST + len(PERCENTILE_BANDS) * SAMPLES_PER_BAND == 90

    # Top-10 nearest are identical regardless of seed and strictly ranks 1..10
    top10_1 = [r for r in run1 if r["band"] == "top_10"]
    top10_diff = [r for r in run_diff if r["band"] == "top_10"]
    assert top10_1 == top10_diff
    assert [r["rank"] for r in top10_1] == list(range(1, TOP_K_NEAREST + 1))
    assert all(
        top10_1[i]["cosine_distance"] <= top10_1[i + 1]["cosine_distance"]
        for i in range(len(top10_1) - 1)
    )

    # Band samples differ under a different seed
    band_ids_1 = [r["corpus_id"] for r in run1 if r["band"] != "top_10"]
    band_ids_diff = [r["corpus_id"] for r in run_diff if r["band"] != "top_10"]
    assert band_ids_1 != band_ids_diff

    # Every band has exactly 10 unique entries within its exact percentile boundaries
    band_bounds = {label: (low, high) for label, low, high in PERCENTILE_BANDS}
    for label, (low, high) in band_bounds.items():
        rows = [r for r in run1 if r["band"] == label]
        assert len(rows) == SAMPLES_PER_BAND
        assert len({r["corpus_id"] for r in rows}) == SAMPLES_PER_BAND
        for row in rows:
            assert low < row["percentile"] <= high
            assert len(row["excerpt"]) <= EXCERPT_LENGTH
            assert row["title"].startswith("Article ")


def test_parse_title_and_excerpt_and_stats() -> None:
    body = "Title: Gravity Content: Gravity is a   fundamental\ninteraction. " + ("x" * 300)
    title, excerpt = parse_title_and_excerpt(body, max_chars=200)
    assert title == "Gravity"
    assert len(excerpt) == 200
    assert "\n" not in excerpt
    assert "   " not in excerpt

    dists = np.linspace(0.0, 1.0, 1001)
    stats = compute_distance_stats(dists)
    assert stats["min"] == pytest.approx(0.0)
    assert stats["max"] == pytest.approx(1.0)
    assert stats["mean"] == pytest.approx(0.5)
    assert stats["quantiles"]["p50"] == pytest.approx(0.5)
    assert stats["quantiles"]["p10"] == pytest.approx(0.1)
    assert stats["quantiles"]["p90"] == pytest.approx(0.9)
    assert len(ANCHORS) == 12


def test_resolve_stored_anchor_vectors() -> None:
    corpus = _make_synthetic_corpus(n=10, dim=4)
    corpus.bodies[3] = "Title: Gravity Content: Gravity is a fundamental force."
    corpus.bodies[7] = "Title: Coral reef Content: A coral reef is an underwater ecosystem."

    vecs, meta = resolve_stored_anchor_vectors(["gravity", "coral reef"], corpus)
    assert vecs.shape == (2, 4)
    assert meta["gravity"] == {"corpus_index": 3, "corpus_id": "3", "title": "Gravity"}
    assert meta["coral reef"] == {"corpus_index": 7, "corpus_id": "7", "title": "Coral reef"}

    dists = compute_cosine_distances(corpus.embeddings, vecs[0])
    assert dists[3] == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(KeyError, match="missing"):
        resolve_stored_anchor_vectors(["missing"], corpus)


def test_close_rank_bands_exclude_self_and_deterministic() -> None:
    corpus = _make_synthetic_corpus(n=2_000, dim=8)
    self_idx = 42
    distances = compute_cosine_distances(corpus.embeddings, corpus.embeddings[self_idx])
    assert distances[self_idx] == pytest.approx(0.0, abs=1e-6)

    rec1, stats1, ndists1 = sample_anchor_rank_bands(
        "gravity",
        corpus,
        distances,
        rng=np.random.default_rng(DEFAULT_SEED),
        exclude_index=self_idx,
    )
    rec2, stats2, _ = sample_anchor_rank_bands(
        "gravity",
        corpus,
        distances,
        rng=np.random.default_rng(DEFAULT_SEED),
        exclude_index=self_idx,
    )
    rec_diff, _, _ = sample_anchor_rank_bands(
        "gravity",
        corpus,
        distances,
        rng=np.random.default_rng(DEFAULT_SEED + 1),
        exclude_index=self_idx,
    )

    assert rec1 == rec2
    assert stats1 == stats2
    assert len(ndists1) == len(corpus.ids) - 1
    assert len(rec1) == len(CLOSE_RANK_BANDS) * SAMPLES_PER_BAND == 50

    # Anchor article itself must never appear in sampled rows
    assert all(r["corpus_id"] != corpus.ids[self_idx] for r in rec1)

    # Very close (1-10) is exact regardless of seed; wider bands vary with seed
    vc1 = [r for r in rec1 if r["band"] == "Very close"]
    vc_diff = [r for r in rec_diff if r["band"] == "Very close"]
    assert vc1 == vc_diff
    assert [r["rank"] for r in vc1] == list(range(1, 11))

    wider1 = [r["corpus_id"] for r in rec1 if r["band"] != "Very close"]
    wider_diff = [r["corpus_id"] for r in rec_diff if r["band"] != "Very close"]
    assert wider1 != wider_diff

    # Every band strictly respects its inclusive rank boundaries and is disjoint
    seen_ids: set[str] = set()
    for label, start_r, end_r in CLOSE_RANK_BANDS:
        rows = [r for r in rec1 if r["band"] == label]
        assert len(rows) == SAMPLES_PER_BAND
        for row in rows:
            assert start_r <= row["rank"] <= end_r
            assert row["corpus_id"] not in seen_ids
            seen_ids.add(row["corpus_id"])
        assert stats1[label]["count"] == end_r - start_r + 1

    # Contiguous disjoint check across rank_band_positions
    all_pos = np.concatenate([rank_band_positions(1999, s, e) for _, s, e in CLOSE_RANK_BANDS])
    assert np.array_equal(all_pos, np.arange(0, 1125))


