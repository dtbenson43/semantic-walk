"""Deterministic semantic walk algorithm over normalized corpus embeddings."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from semantic_walk.corpus import Corpus

EXCERPT_LENGTH = 200
DEFAULT_NUM_HOPS = 3
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

_BODY_PATTERN = re.compile(r"^Title:\s*(.*?)\s*Content:\s*(.*)$", re.DOTALL)
_WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class WalkConfig:
    """Named rank-interval configuration for semantic walk hops."""

    name: str
    start_rank: int
    end_rank: int

    def __post_init__(self) -> None:
        if self.start_rank < 1 or self.end_rank < self.start_rank:
            raise ValueError(
                f"Invalid rank interval [{self.start_rank}, {self.end_rank}] for {self.name!r}"
            )


WALK_CONFIGS: dict[str, WalkConfig] = {
    "Close": WalkConfig(name="Close", start_rank=11, end_rank=25),
    "Moderate": WalkConfig(name="Moderate", start_rank=26, end_rank=75),
    "Exploratory": WalkConfig(name="Exploratory", start_rank=76, end_rank=225),
    "Remote": WalkConfig(name="Remote", start_rank=226, end_rank=1125),
}


@dataclass(frozen=True, slots=True)
class WalkStep:
    """Single node along a semantic walk trajectory (hop 0 = anchor)."""

    hop: int
    corpus_id: str
    title: str
    excerpt: str
    seed: int
    neighbor_rank: int | None
    distance_from_prev: float | None
    distance_from_anchor: float


@dataclass(frozen=True, slots=True)
class WalkResult:
    """Complete semantic walk trajectory from an anchor article."""

    anchor: str
    anchor_corpus_id: str
    anchor_title: str
    config: str
    start_rank: int
    end_rank: int
    seed: int
    num_hops: int
    steps: list[WalkStep]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_title_and_excerpt(body: str, max_chars: int = EXCERPT_LENGTH) -> tuple[str, str]:
    """Extract article title and whitespace-normalized excerpt of up to max_chars."""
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


def compute_cosine_distances_from_index(
    embeddings: np.ndarray,
    source_idx: int,
) -> np.ndarray:
    """Compute float64 cosine distances in [0, 2] from embeddings[source_idx] to all rows."""
    sims = np.asarray(embeddings @ embeddings[source_idx], dtype=np.float64)
    np.clip(sims, -1.0, 1.0, out=sims)
    return 1.0 - sims


def rank_neighbors_excluding_self(distances: np.ndarray, self_idx: int) -> np.ndarray:
    """Return corpus indices sorted nearest-to-farthest with self_idx excluded.

    Position `p` in the returned array corresponds to 1-based neighbor rank `p + 1`.
    Uses stable sorting so equal-distance ties break deterministically by corpus index.
    """
    order = np.argsort(distances, kind="stable")
    return order[order != self_idx]


def run_walk(
    corpus: Corpus,
    anchor_idx: int,
    config: WalkConfig | str,
    *,
    seed: int,
    num_hops: int = DEFAULT_NUM_HOPS,
    anchor_label: str | None = None,
    excerpt_length: int = EXCERPT_LENGTH,
    anchor_distances: np.ndarray | None = None,
) -> WalkResult:
    """Execute a single deterministic semantic walk starting from corpus[anchor_idx].

    At each hop, all other corpus articles are ranked by cosine distance from the current
    article. Candidates are taken from the fixed inclusive rank interval
    `[config.start_rank, config.end_rank]`, and previously visited articles are filtered
    out *without* shifting the original neighborhood boundaries.
    """
    resolved_config = WALK_CONFIGS[config] if isinstance(config, str) else config
    n = len(corpus.ids)
    if not (0 <= anchor_idx < n):
        raise IndexError(f"anchor_idx {anchor_idx} out of bounds for corpus size {n}")
    if num_hops < 1:
        raise ValueError(f"num_hops must be >= 1, got {num_hops}")
    if resolved_config.end_rank > n - 1:
        raise ValueError(
            f"Config {resolved_config.name!r} end_rank={resolved_config.end_rank} "
            f"exceeds available neighbors ({n - 1})"
        )

    rng = np.random.default_rng(seed)
    dists_from_anchor = (
        anchor_distances
        if anchor_distances is not None
        else compute_cosine_distances_from_index(corpus.embeddings, anchor_idx)
    )

    anchor_title, anchor_excerpt = parse_title_and_excerpt(
        corpus.bodies[anchor_idx], max_chars=excerpt_length
    )
    label = anchor_label if anchor_label is not None else anchor_title

    visited: set[int] = {anchor_idx}
    steps: list[WalkStep] = [
        WalkStep(
            hop=0,
            corpus_id=corpus.ids[anchor_idx],
            title=anchor_title,
            excerpt=anchor_excerpt,
            seed=seed,
            neighbor_rank=None,
            distance_from_prev=None,
            distance_from_anchor=0.0,
        )
    ]

    current_idx = anchor_idx
    start_pos = resolved_config.start_rank - 1
    end_pos = resolved_config.end_rank  # exclusive slice end for inclusive 1-based end_rank

    for hop in range(1, num_hops + 1):
        dists_from_current = (
            dists_from_anchor
            if current_idx == anchor_idx
            else compute_cosine_distances_from_index(corpus.embeddings, current_idx)
        )
        ranked_neighbors = rank_neighbors_excluding_self(dists_from_current, current_idx)

        # Fixed rank-interval slice BEFORE excluding visited nodes (preserves original boundaries)
        band_indices = ranked_neighbors[start_pos:end_pos]
        eligible: list[tuple[int, int]] = [
            (int(corpus_idx), resolved_config.start_rank + offset)
            for offset, corpus_idx in enumerate(band_indices)
            if int(corpus_idx) not in visited
        ]
        if not eligible:
            raise RuntimeError(
                f"No unvisited candidates remain in {resolved_config.name!r} "
                f"[{resolved_config.start_rank}-{resolved_config.end_rank}] "
                f"at hop {hop} (anchor={label!r}, seed={seed})"
            )

        pick_idx = int(rng.integers(0, len(eligible)))
        next_idx, neighbor_rank = eligible[pick_idx]
        visited.add(next_idx)

        next_title, next_excerpt = parse_title_and_excerpt(
            corpus.bodies[next_idx], max_chars=excerpt_length
        )
        steps.append(
            WalkStep(
                hop=hop,
                corpus_id=corpus.ids[next_idx],
                title=next_title,
                excerpt=next_excerpt,
                seed=seed,
                neighbor_rank=neighbor_rank,
                distance_from_prev=float(dists_from_current[next_idx]),
                distance_from_anchor=float(dists_from_anchor[next_idx]),
            )
        )
        current_idx = next_idx

    return WalkResult(
        anchor=label,
        anchor_corpus_id=corpus.ids[anchor_idx],
        anchor_title=anchor_title,
        config=resolved_config.name,
        start_rank=resolved_config.start_rank,
        end_rank=resolved_config.end_rank,
        seed=seed,
        num_hops=num_hops,
        steps=steps,
    )


def export_walks_jsonl(walks: Sequence[WalkResult], output_path: Path | str) -> Path:
    """Write all walk results to a JSONL file (one walk per line)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for walk in walks:
            fh.write(json.dumps(walk.to_dict(), ensure_ascii=False) + "\n")
    return out


def format_walks_report(walks: Sequence[WalkResult]) -> str:
    """Build a human-readable Markdown report summarizing and listing all trajectories."""
    lines: list[str] = [
        "# Semantic Walk Trajectories Report",
        "",
        f"- **Total walks:** {len(walks)}",
    ]
    if walks:
        anchors = list(dict.fromkeys(w.anchor for w in walks))
        configs = list(dict.fromkeys(w.config for w in walks))
        seeds = sorted({w.seed for w in walks})
        hops = sorted({w.num_hops for w in walks})
        lines.extend(
            [
                f"- **Anchors ({len(anchors)}):** {', '.join(anchors)}",
                f"- **Configurations ({len(configs)}):** {', '.join(configs)}",
                f"- **Seeds ({len(seeds)}):** {', '.join(str(s) for s in seeds)}",
                f"- **Hops per walk:** {', '.join(str(h) for h in hops)}",
                "",
                "## Summary by Configuration",
                "",
                "| Configuration | Rank Band | Walks | Mean Hop Dist | Mean Anchor Dist (Hop 1 / 2 / 3) | Monotonic Outward |",
                "|---|---|---:|---:|---|---:|",
            ]
        )

        for cfg_name in configs:
            cfg_walks = [w for w in walks if w.config == cfg_name]
            first = cfg_walks[0]
            hop_dists = [
                step.distance_from_prev
                for w in cfg_walks
                for step in w.steps[1:]
                if step.distance_from_prev is not None
            ]
            mean_hop = float(np.mean(hop_dists)) if hop_dists else 0.0
            hop_anchor_means = []
            for h in range(1, first.num_hops + 1):
                vals = [w.steps[h].distance_from_anchor for w in cfg_walks if len(w.steps) > h]
                hop_anchor_means.append(f"{float(np.mean(vals)):.3f}" if vals else "n/a")
            monotonic = sum(
                1
                for w in cfg_walks
                if all(
                    w.steps[i].distance_from_anchor < w.steps[i + 1].distance_from_anchor
                    for i in range(1, len(w.steps) - 1)
                )
            )
            lines.append(
                f"| {cfg_name} | {first.start_rank}–{first.end_rank:,} | {len(cfg_walks)} "
                f"| {mean_hop:.3f} | {' / '.join(hop_anchor_means)} "
                f"| {monotonic}/{len(cfg_walks)} ({100.0 * monotonic / len(cfg_walks):.0f}%) |"
            )

        lines.extend(["", "## Complete Trajectories", ""])
        for anchor in anchors:
            anchor_walks = [w for w in walks if w.anchor == anchor]
            anchor_id = anchor_walks[0].anchor_corpus_id
            anchor_title = anchor_walks[0].anchor_title
            lines.extend([f"### {anchor_title} (`{anchor}`, id `{anchor_id}`)", ""])
            for cfg_name in configs:
                cfg_walks = [w for w in anchor_walks if w.config == cfg_name]
                if not cfg_walks:
                    continue
                first = cfg_walks[0]
                lines.append(f"#### {cfg_name} (ranks {first.start_rank}–{first.end_rank:,})")
                lines.append("")
                for w in cfg_walks:
                    chain = " -> ".join(f"**{s.title}**" for s in w.steps)
                    lines.append(f"- **Seed {w.seed}:** {chain}")
                    for s in w.steps[1:]:
                        lines.append(
                            f"  - Hop {s.hop}: `{s.corpus_id}` **{s.title}** "
                            f"(rank `{s.neighbor_rank}`, d_prev=`{s.distance_from_prev:.4f}`, "
                            f"d_anchor=`{s.distance_from_anchor:.4f}`) — {s.excerpt}"
                        )
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_walks_report(walks: Sequence[WalkResult], output_path: Path | str) -> Path:
    """Write the human-readable Markdown trajectory report to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_walks_report(walks), encoding="utf-8")
    return out
