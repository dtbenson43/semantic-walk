"""Reproducible corpus distance calibration across 12 anchor concepts.

Uses the precomputed normalized Wikipedia MiniLM corpus and the local LM Studio
MiniLM embedding endpoint. Does not perform semantic walks or call any LLM.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openai import OpenAI

from semantic_walk.clients import (
    LM_STUDIO_EMBEDDING_MODEL,
    embed_texts,
    make_lm_studio_client,
)
from semantic_walk.corpus import (
    DEFAULT_CORPUS_PATH,
    Corpus,
    load_corpus,
    load_normalized_corpus,
)

ANCHORS: tuple[str, ...] = (
    "gravity",
    "democracy",
    "fermentation",
    "loneliness",
    "recursion",
    "symbiosis",
    "currency",
    "camouflage",
    "entropy",
    "memory",
    "coral reef",
    "clockwork",
)

PERCENTILE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0.01-0.1%", 0.01, 0.1),
    ("0.1-0.5%", 0.1, 0.5),
    ("0.5-1%", 0.5, 1.0),
    ("1-5%", 1.0, 5.0),
    ("5-10%", 5.0, 10.0),
    ("10-25%", 10.0, 25.0),
    ("25-50%", 25.0, 50.0),
    ("50-100%", 50.0, 100.0),
)

CLOSE_RANK_BANDS: tuple[tuple[str, int, int], ...] = (
    ("Very close", 1, 10),
    ("Close", 11, 25),
    ("Moderate", 26, 75),
    ("Exploratory", 76, 225),
    ("Remote", 226, 1125),
)

STAT_QUANTILES: tuple[tuple[str, float], ...] = (
    ("p0.01", 0.0001),
    ("p0.1", 0.001),
    ("p0.5", 0.005),
    ("p1", 0.01),
    ("p5", 0.05),
    ("p10", 0.10),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
    ("p95", 0.95),
    ("p99", 0.99),
    ("p99.9", 0.999),
)

DEFAULT_SEED = 42
TOP_K_NEAREST = 10
SAMPLES_PER_BAND = 10
EXCERPT_LENGTH = 200
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_OUTPUT_DIR = Path("results/calibration")

_BODY_PATTERN = re.compile(r"^Title:\s*(.*?)\s*Content:\s*(.*)$", re.DOTALL)
_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a 1-D embedding vector to unit length (float32)."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Vector contains NaN or Inf values")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("Cannot normalize zero-norm vector")
    return (arr / norm).astype(np.float32)


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize every row of a 2-D embedding matrix to unit length (float32)."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D matrix, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Matrix contains NaN or Inf values")
    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms == 0.0):
        raise ValueError("Matrix contains one or more zero-norm rows")
    return (arr / norms[:, np.newaxis]).astype(np.float32)


def compute_cosine_distances(
    corpus_embeddings: np.ndarray,
    anchor_embedding: np.ndarray,
) -> np.ndarray:
    """Compute cosine distances (1 - cosine_similarity) in [0, 2] as float64.

    Assumes corpus_embeddings rows are unit L2-normalized; normalizes anchor_embedding.
    """
    if corpus_embeddings.ndim != 2:
        raise ValueError(f"Expected 2-D corpus matrix, got shape {corpus_embeddings.shape}")
    anchor_unit = normalize_vector(anchor_embedding)
    if corpus_embeddings.shape[1] != anchor_unit.shape[0]:
        raise ValueError(
            f"Dimension mismatch: corpus has {corpus_embeddings.shape[1]}, "
            f"anchor has {anchor_unit.shape[0]}"
        )
    similarities = np.asarray(corpus_embeddings @ anchor_unit, dtype=np.float64)
    np.clip(similarities, -1.0, 1.0, out=similarities)
    return 1.0 - similarities


def parse_title_and_excerpt(body: str, max_chars: int = EXCERPT_LENGTH) -> tuple[str, str]:
    """Extract article title and a whitespace-normalized excerpt of up to max_chars."""
    match = _BODY_PATTERN.match(body)
    if match:
        title = match.group(1).strip()
        content = match.group(2).strip()
    else:
        title = ""
        content = body.strip()

    source = content if content else body.strip()
    cleaned = _WHITESPACE_PATTERN.sub(" ", source).strip()
    return title, cleaned[:max_chars]


def band_rank_positions(n: int, low_pct: float, high_pct: float) -> np.ndarray:
    """Return 0-based sorted-order positions whose 1-based rank percentile falls in (low_pct, high_pct].

    When low_pct == 0.0, uses [0.0, high_pct]. Adjacent bands are strictly disjoint.
    """
    if n <= 0:
        raise ValueError(f"Corpus size n must be positive, got {n}")
    if not (0.0 <= low_pct < high_pct <= 100.0):
        raise ValueError(f"Invalid percentile band: ({low_pct}, {high_pct})")

    ranks = np.arange(1, n + 1, dtype=np.int64)
    percentiles = (ranks / n) * 100.0
    if low_pct == 0.0:
        mask = (percentiles >= low_pct) & (percentiles <= high_pct)
    else:
        mask = (percentiles > low_pct) & (percentiles <= high_pct)
    return np.nonzero(mask)[0]


def sample_anchor_entries(
    anchor: str,
    corpus: Corpus,
    distances: np.ndarray,
    *,
    rng: np.random.Generator,
    top_k: int = TOP_K_NEAREST,
    samples_per_band: int = SAMPLES_PER_BAND,
    bands: Sequence[tuple[str, float, float]] = PERCENTILE_BANDS,
    excerpt_length: int = EXCERPT_LENGTH,
) -> list[dict[str, Any]]:
    """Rank corpus entries by cosine distance and select top-k plus uniform band samples."""
    n = len(corpus.ids)
    if distances.shape != (n,):
        raise ValueError(f"Expected distances of shape ({n},), got {distances.shape}")

    order = np.argsort(distances, kind="stable")
    records: list[dict[str, Any]] = []

    def _make_record(band_label: str, sorted_pos: int) -> dict[str, Any]:
        corpus_idx = int(order[sorted_pos])
        rank = sorted_pos + 1
        percentile = (rank / n) * 100.0
        title, excerpt = parse_title_and_excerpt(corpus.bodies[corpus_idx], max_chars=excerpt_length)
        return {
            "anchor": anchor,
            "band": band_label,
            "corpus_id": corpus.ids[corpus_idx],
            "title": title,
            "rank": rank,
            "percentile": percentile,
            "cosine_distance": float(distances[corpus_idx]),
            "excerpt": excerpt,
        }

    for pos in range(min(top_k, n)):
        records.append(_make_record("top_10", pos))

    for band_label, low_pct, high_pct in bands:
        positions = band_rank_positions(n, low_pct, high_pct)
        if len(positions) < samples_per_band:
            raise ValueError(
                f"Band {band_label} has only {len(positions)} entries (< {samples_per_band}) "
                f"for corpus size {n}"
            )
        chosen = np.sort(rng.choice(positions, size=samples_per_band, replace=False))
        for pos in chosen:
            records.append(_make_record(band_label, int(pos)))

    return records


def rank_band_positions(n: int, start_rank: int, end_rank: int) -> np.ndarray:
    """Return 0-based sorted-order positions for inclusive 1-based neighbor ranks [start_rank, end_rank]."""
    if n <= 0:
        raise ValueError(f"Corpus size n must be positive, got {n}")
    if not (1 <= start_rank <= end_rank <= n):
        raise ValueError(f"Invalid rank band [{start_rank}, {end_rank}] for n={n}")
    return np.arange(start_rank - 1, end_rank, dtype=np.int64)


def sample_anchor_rank_bands(
    anchor: str,
    corpus: Corpus,
    distances: np.ndarray,
    *,
    rng: np.random.Generator,
    exclude_index: int | None = None,
    samples_per_band: int = SAMPLES_PER_BAND,
    rank_bands: Sequence[tuple[str, int, int]] = CLOSE_RANK_BANDS,
    excerpt_length: int = EXCERPT_LENGTH,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]], np.ndarray]:
    """Rank corpus entries (optionally excluding self) and uniformly sample from inclusive rank bands.

    Returns (sampled_records, per_band_distance_stats, sorted_neighbor_distances).
    """
    n_total = len(corpus.ids)
    if distances.shape != (n_total,):
        raise ValueError(f"Expected distances of shape ({n_total},), got {distances.shape}")

    order = np.argsort(distances, kind="stable")
    if exclude_index is not None:
        if not (0 <= exclude_index < n_total):
            raise ValueError(f"exclude_index {exclude_index} out of bounds for n={n_total}")
        order = order[order != exclude_index]

    n_neighbors = len(order)
    sorted_distances = distances[order]
    records: list[dict[str, Any]] = []
    band_stats: dict[str, dict[str, float]] = {}

    for band_label, start_rank, end_rank in rank_bands:
        positions = rank_band_positions(n_neighbors, start_rank, end_rank)
        band_dists = sorted_distances[positions]
        band_stats[band_label] = {
            "start_rank": start_rank,
            "end_rank": end_rank,
            "count": int(len(positions)),
            "min": float(band_dists.min()),
            "max": float(band_dists.max()),
            "mean": float(band_dists.mean()),
            "median": float(np.median(band_dists)),
        }

        if len(positions) < samples_per_band:
            raise ValueError(
                f"Rank band {band_label} [{start_rank}-{end_rank}] has only {len(positions)} entries "
                f"(< {samples_per_band})"
            )
        if len(positions) == samples_per_band:
            chosen = positions
        else:
            chosen = np.sort(rng.choice(positions, size=samples_per_band, replace=False))

        for pos in chosen:
            corpus_idx = int(order[int(pos)])
            rank = int(pos) + 1
            percentile = (rank / n_neighbors) * 100.0
            title, excerpt = parse_title_and_excerpt(
                corpus.bodies[corpus_idx], max_chars=excerpt_length
            )
            records.append(
                {
                    "anchor": anchor,
                    "band": band_label,
                    "corpus_id": corpus.ids[corpus_idx],
                    "title": title,
                    "rank": rank,
                    "percentile": percentile,
                    "cosine_distance": float(distances[corpus_idx]),
                    "excerpt": excerpt,
                }
            )

    return records, band_stats, sorted_distances


def compute_distance_stats(
    distances: np.ndarray,
    quantiles: Sequence[tuple[str, float]] = STAT_QUANTILES,
) -> dict[str, Any]:
    """Compute summary statistics and quantiles for an anchor's complete distance distribution."""
    arr = np.asarray(distances, dtype=np.float64)
    q_values = np.quantile(arr, [q for _, q in quantiles])
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "quantiles": {label: float(val) for (label, _), val in zip(quantiles, q_values, strict=True)},
    }


def resolve_stored_anchor_vectors(
    anchors: Sequence[str],
    corpus: Corpus,
) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    """Look up each anchor's unique case-insensitive title match and return its stored vector."""
    title_to_indices: dict[str, list[tuple[int, str, str]]] = {}
    for idx, body in enumerate(corpus.bodies):
        title, _ = parse_title_and_excerpt(body, max_chars=0)
        title_to_indices.setdefault(title.lower(), []).append((idx, corpus.ids[idx], title))

    vectors: list[np.ndarray] = []
    matched_meta: dict[str, dict[str, Any]] = {}
    for anchor in anchors:
        matches = title_to_indices.get(anchor.lower(), [])
        if not matches:
            raise KeyError(f"No corpus article found with title matching anchor {anchor!r}")
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous title match for anchor {anchor!r}: {[m[1] for m in matches]}"
            )
        corpus_idx, corpus_id, matched_title = matches[0]
        vectors.append(normalize_vector(corpus.embeddings[corpus_idx]))
        matched_meta[anchor] = {
            "corpus_index": corpus_idx,
            "corpus_id": corpus_id,
            "title": matched_title,
        }

    return np.vstack(vectors).astype(np.float32, copy=False), matched_meta


def plot_distance_distributions(
    anchors: Sequence[str],
    all_distances: dict[str, np.ndarray],
    output_path: Path,
    *,
    subtitle: str = "Anchor Cosine Distance Profiles (N = 224,482)",
) -> Path:
    """Create a 2-panel figure comparing cosine distance distributions across all anchors."""
    fig, (ax_violin, ax_curve) = plt.subplots(
        1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    ordered_anchors = list(anchors)
    n_anchors = len(ordered_anchors)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(n_anchors)]

    # Panel A: Violin plot + median/IQR/min markers across anchors
    # Subsample deterministically to 25k sorted quantile points per violin for fast rendering
    violin_data = []
    for anchor in ordered_anchors:
        d = all_distances[anchor]
        if len(d) > 25_000:
            grid = np.linspace(0.0, 1.0, 25_000)
            violin_data.append(np.quantile(d, grid))
        else:
            violin_data.append(d)

    positions = np.arange(n_anchors)
    parts = ax_violin.violinplot(
        violin_data,
        positions=positions,
        orientation="horizontal",
        widths=0.78,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, color in zip(parts["bodies"], colors, strict=True):
        body.set_facecolor(color)
        body.set_edgecolor("#333333")
        body.set_alpha(0.65)
        body.set_linewidth(0.7)

    for idx, anchor in enumerate(ordered_anchors):
        d = all_distances[anchor]
        q25, q50, q75 = np.quantile(d, [0.25, 0.50, 0.75])
        d_min = float(d.min())
        ax_violin.plot([q25, q75], [idx, idx], color="#111111", linewidth=2.2, zorder=3)
        ax_violin.scatter([q50], [idx], color="white", edgecolor="#111111", s=26, zorder=4)
        ax_violin.scatter([d_min], [idx], color=colors[idx], edgecolor="#111111", marker="D", s=22, zorder=4)

    ax_violin.set_yticks(positions)
    ax_violin.set_yticklabels(ordered_anchors, fontsize=10)
    ax_violin.invert_yaxis()
    ax_violin.set_xlabel("Cosine Distance (1 - cosine similarity)", fontsize=10)
    ax_violin.set_title("Full Corpus Cosine Distance Distributions by Anchor", fontsize=11, fontweight="bold")
    ax_violin.grid(axis="x", linestyle="--", alpha=0.35)
    ax_violin.set_xlim(left=0.0)

    # Panel B: Rank-percentile vs cosine distance (log percentile axis) with band boundaries
    pct_grid = np.geomspace(0.01, 100.0, 300)
    q_grid = pct_grid / 100.0
    for idx, anchor in enumerate(ordered_anchors):
        curve = np.quantile(all_distances[anchor], q_grid)
        ax_curve.plot(pct_grid, curve, label=anchor, color=colors[idx], linewidth=1.6, alpha=0.9)

    band_edges = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    for edge in band_edges:
        ax_curve.axvline(edge, color="#666666", linestyle=":", linewidth=0.8, alpha=0.55)

    ax_curve.set_xscale("log")
    ax_curve.set_xlim(0.01, 100.0)
    ax_curve.set_xticks(band_edges)
    ax_curve.set_xticklabels(["0.01%", "0.1%", "0.5%", "1%", "5%", "10%", "25%", "50%", "100%"], fontsize=8.5)
    ax_curve.set_xlabel("Rank Percentile (log scale; dotted lines = sampling bands)", fontsize=10)
    ax_curve.set_ylabel("Cosine Distance", fontsize=10)
    ax_curve.set_title("Cosine Distance vs. Rank Percentile", fontsize=11, fontweight="bold")
    ax_curve.grid(axis="y", linestyle="--", alpha=0.35)
    ax_curve.legend(loc="lower right", fontsize=8, ncol=2, frameon=True, framealpha=0.9)

    fig.suptitle(
        f"Wikipedia MiniLM Corpus Calibration: {subtitle}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_close_rank_distributions(
    anchors: Sequence[str],
    sorted_neighbor_distances: dict[str, np.ndarray],
    band_stats_by_anchor: dict[str, dict[str, dict[str, float]]],
    output_path: Path,
    *,
    rank_bands: Sequence[tuple[str, int, int]] = CLOSE_RANK_BANDS,
) -> Path:
    """Create a 2-panel plot focused on close neighbor-rank bands (1..1,125, self excluded)."""
    fig, (ax_bands, ax_curve) = plt.subplots(
        1, 2, figsize=(15.5, 6.5), gridspec_kw={"width_ratios": [1.1, 1.1]}
    )

    ordered_anchors = list(anchors)
    n_anchors = len(ordered_anchors)
    band_colors = ["#1b9e77", "#66a61e", "#e6ab02", "#d95f02", "#7570b3"]

    # Panel A: Horizontal band-span bars per anchor showing [min, max] and median for each rank band
    y_positions = np.arange(n_anchors)
    for b_idx, (band_label, start_r, end_r) in enumerate(rank_bands):
        color = band_colors[b_idx % len(band_colors)]
        for a_idx, anchor in enumerate(ordered_anchors):
            st = band_stats_by_anchor[anchor][band_label]
            ax_bands.barh(
                a_idx,
                st["max"] - st["min"],
                left=st["min"],
                height=0.58,
                color=color,
                alpha=0.82,
                edgecolor="#222222",
                linewidth=0.4,
                label=f"{band_label} ({start_r}–{end_r:,})" if a_idx == 0 else None,
            )
            ax_bands.plot(
                [st["median"], st["median"]],
                [a_idx - 0.29, a_idx + 0.29],
                color="#111111",
                linewidth=1.1,
            )

    ax_bands.set_yticks(y_positions)
    ax_bands.set_yticklabels(ordered_anchors, fontsize=10)
    ax_bands.invert_yaxis()
    ax_bands.set_xlabel("Cosine Distance (band span with median tick)", fontsize=10)
    ax_bands.set_title("Cosine Distance Spans Across Close Neighbor Bands", fontsize=11, fontweight="bold", pad=44)
    ax_bands.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bands.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8,
        frameon=True,
        framealpha=0.95,
    )

    # Panel B: Neighbor rank (log scale 1..1,125) vs cosine distance for all 12 anchors
    max_rank = rank_bands[-1][2]
    ranks_x = np.arange(1, max_rank + 1)
    cmap = plt.get_cmap("tab20")
    anchor_colors = [cmap(i % 20) for i in range(n_anchors)]

    for b_idx, (band_label, start_r, end_r) in enumerate(rank_bands):
        ax_curve.axvspan(
            start_r,
            end_r,
            color=band_colors[b_idx % len(band_colors)],
            alpha=0.08,
        )
        ax_curve.axvline(end_r, color="#555555", linestyle=":", linewidth=0.8, alpha=0.6)

    for a_idx, anchor in enumerate(ordered_anchors):
        ax_curve.plot(
            ranks_x,
            sorted_neighbor_distances[anchor][:max_rank],
            label=anchor,
            color=anchor_colors[a_idx],
            linewidth=1.55,
            alpha=0.92,
        )

    ax_curve.set_xscale("log")
    ax_curve.set_xlim(1, max_rank)
    tick_ranks = [1, 10, 25, 75, 225, 1125]
    ax_curve.set_xticks(tick_ranks)
    ax_curve.set_xticklabels([f"{r:,}" for r in tick_ranks], fontsize=9)
    ax_curve.set_xlabel("Neighbor Rank (log scale, self excluded; shaded = bands)", fontsize=10)
    ax_curve.set_ylabel("Cosine Distance", fontsize=10)
    ax_curve.set_title("Cosine Distance vs. Neighbor Rank (Ranks 1–1,125)", fontsize=11, fontweight="bold")
    ax_curve.grid(axis="y", linestyle="--", alpha=0.35)
    ax_curve.legend(loc="lower right", fontsize=8, ncol=2, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Close-Neighborhood Calibration: Stored Article Anchors (Self Excluded, N_neighbors = 224,481)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def load_corpus_for_calibration(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    raw_corpus_path: Path = DEFAULT_CORPUS_PATH,
) -> Corpus:
    """Load the normalized processed corpus if present, otherwise load and normalize raw corpus."""
    if (processed_dir / "embeddings.npy").is_file():
        return load_normalized_corpus(processed_dir)
    return load_corpus(raw_corpus_path)


def run_calibration(
    *,
    anchors: Sequence[str] = ANCHORS,
    anchor_source: str = "embed",
    seed: int = DEFAULT_SEED,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model: str = LM_STUDIO_EMBEDDING_MODEL,
    client: OpenAI | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Run the full anchor calibration analysis and write CSV, JSON, and plot outputs."""
    if anchor_source not in ("embed", "stored"):
        raise ValueError(f"anchor_source must be 'embed' or 'stored', got {anchor_source!r}")

    corpus = load_corpus_for_calibration(processed_dir=processed_dir)
    matched_anchors: dict[str, dict[str, Any]] | None = None

    if anchor_source == "embed":
        active_client = client or make_lm_studio_client()
        raw_anchor_embeddings = embed_texts(list(anchors), model=model, client=active_client)
        anchor_embeddings = normalize_matrix(raw_anchor_embeddings)
        plot_subtitle = f"Embedded Anchor Concepts (N = {len(corpus.ids):,})"
    else:
        anchor_embeddings, matched_anchors = resolve_stored_anchor_vectors(anchors, corpus)
        plot_subtitle = f"Stored Matching Article Vectors (N = {len(corpus.ids):,})"

    rng = np.random.default_rng(seed)
    all_records: list[dict[str, Any]] = []
    all_distances: dict[str, np.ndarray] = {}
    anchor_stats: dict[str, Any] = {}

    for idx, anchor in enumerate(anchors):
        distances = compute_cosine_distances(corpus.embeddings, anchor_embeddings[idx])
        all_distances[anchor] = distances
        stats_entry = compute_distance_stats(distances)
        if matched_anchors is not None:
            stats_entry["matched_article"] = matched_anchors[anchor]
        anchor_stats[anchor] = stats_entry
        records = sample_anchor_entries(anchor, corpus, distances, rng=rng)
        all_records.extend(records)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "calibration_samples.csv"
    json_path = output_dir / "calibration_stats.json"
    plot_path = output_dir / "distance_distributions.png"

    df = pd.DataFrame(all_records)
    df.to_csv(csv_path, index=False)

    stats_payload: dict[str, Any] = {
        "anchor_source": anchor_source,
        "seed": seed,
        "corpus_size": len(corpus.ids),
        "embedding_dim": int(corpus.embeddings.shape[1]),
        "embedding_model": model if anchor_source == "embed" else "stored:all-MiniLM-L6-v2",
        "top_k_nearest": TOP_K_NEAREST,
        "samples_per_band": SAMPLES_PER_BAND,
        "percentile_bands": [
            {"label": label, "low_pct": low, "high_pct": high}
            for label, low, high in PERCENTILE_BANDS
        ],
        "anchors": anchor_stats,
    }
    json_path.write_text(json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8")

    plot_distance_distributions(anchors, all_distances, plot_path, subtitle=plot_subtitle)
    return df, stats_payload, plot_path


def run_close_rank_calibration(
    *,
    anchors: Sequence[str] = ANCHORS,
    seed: int = DEFAULT_SEED,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    output_dir: Path = Path("results/calibration_close"),
    samples_per_band: int = SAMPLES_PER_BAND,
    rank_bands: Sequence[tuple[str, int, int]] = CLOSE_RANK_BANDS,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Run close-neighborhood calibration using stored article vectors with self excluded."""
    corpus = load_corpus_for_calibration(processed_dir=processed_dir)
    anchor_embeddings, matched_anchors = resolve_stored_anchor_vectors(anchors, corpus)

    rng = np.random.default_rng(seed)
    all_records: list[dict[str, Any]] = []
    sorted_neighbor_distances: dict[str, np.ndarray] = {}
    band_stats_by_anchor: dict[str, dict[str, dict[str, float]]] = {}
    anchor_stats: dict[str, Any] = {}

    for idx, anchor in enumerate(anchors):
        matched = matched_anchors[anchor]
        distances = compute_cosine_distances(corpus.embeddings, anchor_embeddings[idx])
        records, band_stats, neighbor_dists = sample_anchor_rank_bands(
            anchor,
            corpus,
            distances,
            rng=rng,
            exclude_index=matched["corpus_index"],
            samples_per_band=samples_per_band,
            rank_bands=rank_bands,
        )
        all_records.extend(records)
        sorted_neighbor_distances[anchor] = neighbor_dists
        band_stats_by_anchor[anchor] = band_stats

        stats_entry = compute_distance_stats(neighbor_dists)
        stats_entry["matched_article"] = matched
        stats_entry["rank_bands"] = band_stats
        anchor_stats[anchor] = stats_entry

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "calibration_samples.csv"
    json_path = output_dir / "calibration_stats.json"
    plot_path = output_dir / "distance_distributions.png"

    df = pd.DataFrame(all_records)
    df.to_csv(csv_path, index=False)

    stats_payload: dict[str, Any] = {
        "anchor_source": "stored",
        "sampling_mode": "rank_bands",
        "exclude_self": True,
        "seed": seed,
        "corpus_size": len(corpus.ids),
        "neighbor_pool_size": len(corpus.ids) - 1,
        "embedding_dim": int(corpus.embeddings.shape[1]),
        "embedding_model": "stored:all-MiniLM-L6-v2",
        "samples_per_band": samples_per_band,
        "rank_bands": [
            {"label": label, "start_rank": start_r, "end_rank": end_r}
            for label, start_r, end_r in rank_bands
        ],
        "anchors": anchor_stats,
    }
    json_path.write_text(json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8")

    plot_close_rank_distributions(
        anchors,
        sorted_neighbor_distances,
        band_stats_by_anchor,
        plot_path,
        rank_bands=rank_bands,
    )
    return df, stats_payload, plot_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate cosine distance distributions across 12 anchor concepts."
    )
    parser.add_argument(
        "--anchor-source",
        choices=("embed", "stored"),
        default="embed",
        help="Use newly embedded anchor titles ('embed') or stored matching article vectors ('stored')",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("percentile", "close-ranks"),
        default="percentile",
        help="Sample across full-corpus percentile bands ('percentile') or close neighbor ranks 1-1125 ('close-ranks')",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixed random seed (default: 42)")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory containing normalized corpus artifacts",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for CSV, JSON, and plot outputs",
    )
    args = parser.parse_args()

    if args.sampling_mode == "close-ranks":
        output_dir = args.output_dir or Path("results/calibration_close")
        df, stats, plot_path = run_close_rank_calibration(
            seed=args.seed,
            processed_dir=args.processed_dir,
            output_dir=output_dir,
        )
        print(
            f"Calibrated {len(ANCHORS)} stored-article anchors (close-ranks, self excluded) "
            f"across {stats['neighbor_pool_size']:,} neighbors (seed={args.seed})"
        )
        print(f"Sampled rows: {len(df):,} -> {output_dir / 'calibration_samples.csv'}")
        print(f"Stats JSON:   {output_dir / 'calibration_stats.json'}")
        print(f"Plot figure:  {plot_path}")
        return

    output_dir = args.output_dir or (
        DEFAULT_OUTPUT_DIR if args.anchor_source == "embed" else Path("results/calibration_stored")
    )

    df, stats, plot_path = run_calibration(
        anchor_source=args.anchor_source,
        seed=args.seed,
        processed_dir=args.processed_dir,
        output_dir=output_dir,
    )
    print(
        f"Calibrated {len(ANCHORS)} anchors ({args.anchor_source}) across "
        f"{stats['corpus_size']:,} corpus entries (seed={args.seed})"
    )
    print(f"Sampled rows: {len(df):,} -> {output_dir / 'calibration_samples.csv'}")
    print(f"Stats JSON:   {output_dir / 'calibration_stats.json'}")
    print(f"Plot figure:  {plot_path}")


if __name__ == "__main__":
    main()
