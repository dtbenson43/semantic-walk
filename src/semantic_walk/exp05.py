"""Experiment 05: Distance vs. Rank neighbor selection across 24 density-stratified unseen tasks."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openai import OpenAI
from scipy import stats

from semantic_walk.clients import (
    LM_STUDIO_EMBEDDING_MODEL,
    embed_texts,
    make_lm_studio_client,
)
from semantic_walk.corpus import Corpus, load_normalized_corpus
from semantic_walk.exp01.analyze import paired_contrast_analysis
from semantic_walk.exp01.evaluate import FORBIDDEN_BLINDED_FIELDS, RUBRIC_DIMENSIONS
from semantic_walk.exp03 import evaluate_score_vector_against_human
from semantic_walk.exp01.manifest import (
    BASELINE_REFERENCE_TEXT,
    BOOTSTRAP_RESAMPLES,
    SHARED_RESPONSE_INSTRUCTION,
    SYSTEM_MESSAGE,
)
from semantic_walk.exp01.stimuli import render_reference_block, render_user_message
from semantic_walk.exp04 import compute_node_d50
from semantic_walk.walk import (
    EXCERPT_LENGTH,
    compute_cosine_distances_from_index,
    parse_title_and_excerpt,
    rank_neighbors_excluding_self,
)

EXP05_DIR = Path("experiments/05")
EXP05_WALK_ENTROPY = 2026121605
EXP05_REF_EXEC_SEED = 2026121610
EXP05_GEN_EXEC_SEED = 2026121611
EXP05_BLINDED_SEED = 2026121612
EXP05_HUMAN_SEED = 2026121613
EXP05_BOOTSTRAP_SEED = 2026121614

EXP05_WALK_SEEDS: tuple[int, ...] = (42, 43)
EXP05_REF_SEEDS: tuple[int, ...] = tuple(range(101, 111))  # 10 disjoint baseline seeds
EXP05_CONDITIONS: tuple[str, ...] = ("B", "RC", "RR", "DC", "DR")
EXP05_CONDITION_CODES: dict[str, int] = {"B": 1, "RC": 2, "RR": 3, "DC": 4, "DR": 5}
EXP05_WALK_CONDITIONS: tuple[str, ...] = ("RC", "RR", "DC", "DR")

RANK_BANDS: dict[str, tuple[int, int]] = {
    "RC": (11, 25),
    "RR": (226, 1125),
}
DISTANCE_BANDS: dict[str, tuple[float, float]] = {
    "DC": (0.48, 0.56),
    "DR": (0.66, 0.74),
}
DISTANCE_WIDEN_STEPS: tuple[float, ...] = (0.0, 0.02, 0.04, 0.08)
TASK_TYPES: tuple[str, ...] = ("game_mechanic", "learning_activity", "civic_physical_system")


@dataclass(frozen=True, slots=True)
class Exp05PromptSpec:
    prompt_id: str
    prompt_num: int
    density_quartile: str
    task_type: str
    anchor: str
    anchor_corpus_id: str
    anchor_title: str
    task: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXP05_PROMPTS: tuple[Exp05PromptSpec, ...] = (
    # Q1: Densest (d50 ~ 0.450 - 0.505) — 2 game_mechanic, 2 learning_activity, 2 civic_physical_system
    Exp05PromptSpec(
        prompt_id="P13",
        prompt_num=13,
        density_quartile="Q1",
        task_type="game_mechanic",
        anchor="calendar",
        anchor_corpus_id="202435",
        anchor_title="Calendar",
        task=(
            "Invent a compact turn-based strategy game mechanic built around manipulating a "
            "shared calendar of seasons and deadlines. It must create strategic tension without "
            "requiring complex bookkeeping."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P14",
        prompt_num=14,
        density_quartile="Q1",
        task_type="learning_activity",
        anchor="volcano",
        anchor_corpus_id="32146",
        anchor_title="Volcano",
        task=(
            "Design a hands-on tabletop classroom activity that helps middle-schoolers understand "
            "pressure buildup and volcanic eruptions without using chemical baking-soda models "
            "or digital screens."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P15",
        prompt_num=15,
        density_quartile="Q1",
        task_type="civic_physical_system",
        anchor="constellation",
        anchor_corpus_id="35490",
        anchor_title="Constellation",
        task=(
            "Design a low-cost nighttime neighborhood wayfinding installation inspired by "
            "constellations that helps pedestrians navigate a dark park without relying on "
            "smartphone maps or bright floodlights."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P16",
        prompt_num=16,
        density_quartile="Q1",
        task_type="learning_activity",
        anchor="fossil",
        anchor_corpus_id="210406",
        anchor_title="Fossil",
        task=(
            "Invent an interactive workshop activity that helps adults intuitively grasp deep "
            "geological time and fossilization rarity without relying on a traditional wall "
            "timeline lecture."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P17",
        prompt_num=17,
        density_quartile="Q1",
        task_type="game_mechanic",
        anchor="bridge",
        anchor_corpus_id="22903",
        anchor_title="Bridge",
        task=(
            "Invent a two-player cooperative puzzle-game mechanic centered on building and "
            "crossing temporary bridges where both players' movements affect structural stability. "
            "Avoid realistic physics simulation."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P18",
        prompt_num=18,
        density_quartile="Q1",
        task_type="civic_physical_system",
        anchor="museum",
        anchor_corpus_id="38436",
        anchor_title="Museum",
        task=(
            "Design a voluntary micro-museum system for a small town where residents curate "
            "rotating everyday objects in public spaces without needing dedicated staff or "
            "expensive security."
        ),
    ),
    # Q2: Dense-Mid (d50 ~ 0.529 - 0.562) — 2 game_mechanic, 2 learning_activity, 2 civic_physical_system
    Exp05PromptSpec(
        prompt_id="P19",
        prompt_num=19,
        density_quartile="Q2",
        task_type="game_mechanic",
        anchor="lichen",
        anchor_corpus_id="129623",
        anchor_title="Lichen",
        task=(
            "Invent a territory-control board game mechanic inspired by slow-growing lichens "
            "where players expand by colonizing harsh environments rather than through direct "
            "combat."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P20",
        prompt_num=20,
        density_quartile="Q2",
        task_type="civic_physical_system",
        anchor="printing press",
        anchor_corpus_id="160947",
        anchor_title="Printing press",
        task=(
            "Design an offline neighborhood bulletin and skill-sharing print system inspired by "
            "movable type that helps local residents coordinate mutual aid without social media "
            "apps."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P21",
        prompt_num=21,
        density_quartile="Q2",
        task_type="learning_activity",
        anchor="photosynthesis",
        anchor_corpus_id="180025",
        anchor_title="Photosynthesis",
        task=(
            "Invent a short group tabletop game that helps high-school students understand how "
            "sunlight, water, and carbon flow through photosynthesis without memorizing chemical "
            "formulas."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P22",
        prompt_num=22,
        density_quartile="Q2",
        task_type="civic_physical_system",
        anchor="orchestra",
        anchor_corpus_id="199816",
        anchor_title="Orchestra",
        task=(
            "Design a non-verbal coordination system inspired by an orchestra that helps a "
            "30-person volunteer kitchen or workshop stay synchronized during rush periods "
            "without a shouting manager."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P23",
        prompt_num=23,
        density_quartile="Q2",
        task_type="game_mechanic",
        anchor="magnet",
        anchor_corpus_id="134863",
        anchor_title="Magnet",
        task=(
            "Invent an accessible action-puzzle game mechanic built around switching magnetic "
            "attraction and repulsion on a simple grid. It must be learnable in one minute yet "
            "offer deep spatial tactics."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P24",
        prompt_num=24,
        density_quartile="Q2",
        task_type="learning_activity",
        anchor="pollination",
        anchor_corpus_id="43344",
        anchor_title="Pollination",
        task=(
            "Design a classroom movement or card activity that teaches elementary students how "
            "plant-pollinator networks respond to disruption, without requiring live insects or "
            "digital devices."
        ),
    ),
    # Q3: Sparse-Mid (d50 ~ 0.577 - 0.612) — 2 game_mechanic, 2 learning_activity, 2 civic_physical_system
    Exp05PromptSpec(
        prompt_id="P25",
        prompt_num=25,
        density_quartile="Q3",
        task_type="learning_activity",
        anchor="origami",
        anchor_corpus_id="93409",
        anchor_title="Origami",
        task=(
            "Invent a hands-on paper-folding learning activity that helps beginners grasp "
            "geometric symmetry and spatial transformations without relying on equations or "
            "coordinate graphs."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P26",
        prompt_num=26,
        density_quartile="Q3",
        task_type="game_mechanic",
        anchor="morse code",
        anchor_corpus_id="94337",
        anchor_title="Morse code",
        task=(
            "Invent a cooperative stealth-communication game mechanic where teammates send "
            "constrained rhythmic signals to coordinate actions without voice chat or full text "
            "messages."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P27",
        prompt_num=27,
        density_quartile="Q3",
        task_type="civic_physical_system",
        anchor="labyrinth",
        anchor_corpus_id="195048",
        anchor_title="Labyrinth",
        task=(
            "Design a compact physical public-plaza walking labyrinth that encourages unhurried "
            "reflection and gentle social encounters in a busy downtown area without requiring "
            "signage explanations."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P28",
        prompt_num=28,
        density_quartile="Q3",
        task_type="game_mechanic",
        anchor="migration",
        anchor_corpus_id="127926",
        anchor_title="Migration",
        task=(
            "Invent a resource-management strategy game mechanic built around seasonal migration "
            "where players must abandon built settlements rather than accumulate permanent "
            "territory."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P29",
        prompt_num=29,
        density_quartile="Q3",
        task_type="civic_physical_system",
        anchor="cooperative",
        anchor_corpus_id="64599",
        anchor_title="Cooperative",
        task=(
            "Design a simple neighborhood tool-and-equipment cooperative for 80 households that "
            "keeps maintenance fair and prevents hoarding without complex accounting software."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P30",
        prompt_num=30,
        density_quartile="Q3",
        task_type="learning_activity",
        anchor="tide",
        anchor_corpus_id="222526",
        anchor_title="Tide",
        task=(
            "Invent a tabletop sand-or-token classroom activity that makes tidal cycles and "
            "coastal timing intuitive to teenagers without using orbital equations or computer "
            "simulations."
        ),
    ),
    # Q4: Sparsest (d50 ~ 0.621 - 0.676) — 2 game_mechanic, 2 learning_activity, 2 civic_physical_system
    Exp05PromptSpec(
        prompt_id="P31",
        prompt_num=31,
        density_quartile="Q4",
        task_type="learning_activity",
        anchor="osmosis",
        anchor_corpus_id="192404",
        anchor_title="Osmosis",
        task=(
            "Invent a quick tactile classroom game that helps teenagers intuitively understand "
            "osmosis and concentration gradients across membranes without requiring lab "
            "equipment or liquids."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P32",
        prompt_num=32,
        density_quartile="Q4",
        task_type="game_mechanic",
        anchor="echolocation",
        anchor_corpus_id="29742",
        anchor_title="Echolocation",
        task=(
            "Invent an exploration puzzle-game mechanic built around sending out limited pulses "
            "that briefly reveal surroundings while also triggering environmental reactions. "
            "Avoid relying solely on audio hardware."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P33",
        prompt_num=33,
        density_quartile="Q4",
        task_type="civic_physical_system",
        anchor="refraction",
        anchor_corpus_id="118294",
        anchor_title="Refraction",
        task=(
            "Design a passive daylighting or visual-art toy prototype using simple optical "
            "refraction that makes shifting sun angles playfully legible indoors without "
            "electricity."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P34",
        prompt_num=34,
        density_quartile="Q4",
        task_type="civic_physical_system",
        anchor="arbitration",
        anchor_corpus_id="180826",
        anchor_title="Arbitration",
        task=(
            "Design a fair, low-conflict dispute-resolution procedure for shared residential "
            "buildings that settles everyday noise or space disagreements without lawyers or a "
            "permanent building boss."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P35",
        prompt_num=35,
        density_quartile="Q4",
        task_type="game_mechanic",
        anchor="pendulum",
        anchor_corpus_id="4486",
        anchor_title="Pendulum",
        task=(
            "Invent a timing-and-rhythm puzzle game mechanic built around coupled swinging "
            "pendulums with simple one-button controls and meaningful strategic risk-reward "
            "choices."
        ),
    ),
    Exp05PromptSpec(
        prompt_id="P36",
        prompt_num=36,
        density_quartile="Q4",
        task_type="learning_activity",
        anchor="trust",
        anchor_corpus_id="197456",
        anchor_title="Trust",
        task=(
            "Design a 20-minute interactive group workshop activity that helps adults experience "
            "how institutional trust is slowly built and rapidly lost, without relying on a "
            "slide lecture or the standard prisoner's dilemma matrix."
        ),
    ),
)


def make_walk_rng(prompt_num: int, walk_seed: int, condition: str) -> np.random.Generator:
    seq = np.random.SeedSequence(
        [EXP05_WALK_ENTROPY, int(prompt_num), int(walk_seed), EXP05_CONDITION_CODES[condition]]
    )
    return np.random.default_rng(seq)


def select_distance_band_hop(
    distances: np.ndarray,
    visited: set[int],
    lo: float,
    hi: float,
    rng: np.random.Generator,
    *,
    widen_steps: Sequence[float] = DISTANCE_WIDEN_STEPS,
) -> tuple[int, dict[str, Any]]:
    """Select one unvisited corpus index inside [lo, hi] with deterministic widening fallback."""
    n = len(distances)
    eligible = np.ones(n, dtype=bool)
    for idx in visited:
        if 0 <= idx < n:
            eligible[idx] = False
    if not np.any(eligible):
        raise RuntimeError("No unvisited candidates remain in corpus")

    for delta in widen_steps:
        eff_lo = max(0.0, lo - delta)
        eff_hi = min(2.0, hi + delta)
        pool = np.nonzero(eligible & (distances >= eff_lo) & (distances <= eff_hi))[0]
        if len(pool) > 0:
            chosen = int(pool[int(rng.integers(0, len(pool)))])
            return chosen, {
                "target_band": [float(lo), float(hi)],
                "effective_band": [float(eff_lo), float(eff_hi)],
                "widen_delta": float(delta),
                "fallback_used": bool(delta > 0.0),
                "fallback_mode": "primary_band" if delta == 0.0 else "widened_band",
                "candidate_pool_size": int(len(pool)),
            }

    # Final fallback: closest unvisited to band midpoint, breaking ties by smallest corpus index
    mid = 0.5 * (lo + hi)
    eligible_indices = np.nonzero(eligible)[0]
    errs = np.abs(distances[eligible_indices] - mid)
    chosen = int(eligible_indices[int(np.argmin(errs))])
    return chosen, {
        "target_band": [float(lo), float(hi)],
        "effective_band": None,
        "widen_delta": None,
        "fallback_used": True,
        "fallback_mode": "closest_to_midpoint",
        "candidate_pool_size": 1,
    }


def run_exp05_walk(
    corpus: Corpus,
    prompt: Exp05PromptSpec,
    anchor_idx: int,
    condition: str,
    walk_seed: int,
    *,
    anchor_distances: np.ndarray,
    num_hops: int = 3,
    excerpt_length: int = EXCERPT_LENGTH,
) -> dict[str, Any]:
    """Generate a single deterministic 3-hop rank-based (RC/RR) or distance-based (DC/DR) walk."""
    if condition not in EXP05_WALK_CONDITIONS:
        raise ValueError(f"Expected walk condition in {EXP05_WALK_CONDITIONS}, got {condition!r}")

    rng = make_walk_rng(prompt.prompt_num, walk_seed, condition)
    visited: set[int] = {anchor_idx}
    current_idx = anchor_idx
    hop_records: list[dict[str, Any]] = []

    for hop in range(1, num_hops + 1):
        dists_cur = (
            anchor_distances
            if current_idx == anchor_idx
            else compute_cosine_distances_from_index(corpus.embeddings, current_idx)
        )
        ranked = rank_neighbors_excluding_self(dists_cur, current_idx)

        if condition in RANK_BANDS:
            start_r, end_r = RANK_BANDS[condition]
            band_slice = ranked[start_r - 1 : end_r]
            eligible = [
                (int(c_idx), start_r + offset)
                for offset, c_idx in enumerate(band_slice)
                if int(c_idx) not in visited
            ]
            if not eligible:
                raise RuntimeError(f"Empty rank band {condition} at hop {hop} for {prompt.prompt_id}_s{walk_seed}")
            pick_i = int(rng.integers(0, len(eligible)))
            next_idx, realized_rank = eligible[pick_i]
            sel_meta: dict[str, Any] = {
                "selection_type": "rank",
                "target_rank_band": [start_r, end_r],
                "candidate_pool_size": int(len(eligible)),
                "fallback_used": False,
                "fallback_mode": "rank_band",
            }
        else:
            lo, hi = DISTANCE_BANDS[condition]
            next_idx, dist_meta = select_distance_band_hop(dists_cur, visited, lo, hi, rng)
            # Compute realized 1-based neighbor rank of next_idx among all N-1 neighbors of current_idx
            rank_pos = int(np.nonzero(ranked == next_idx)[0][0])
            realized_rank = rank_pos + 1
            sel_meta = {"selection_type": "distance", **dist_meta}

        visited.add(next_idx)
        title, excerpt = parse_title_and_excerpt(corpus.bodies[next_idx], max_chars=excerpt_length)
        hop_records.append(
            {
                "slot": hop,
                "corpus_index": int(next_idx),
                "corpus_id": corpus.ids[next_idx],
                "title": title,
                "excerpt": excerpt,
                "neighbor_rank": int(realized_rank),
                "distance_from_prev": float(dists_cur[next_idx]),
                "distance_from_anchor": float(anchor_distances[next_idx]),
                "selection": sel_meta,
            }
        )
        current_idx = next_idx

    return {
        "walk_id": f"{prompt.prompt_id}_s{walk_seed}_{condition}",
        "prompt_id": prompt.prompt_id,
        "anchor": prompt.anchor,
        "anchor_corpus_id": prompt.anchor_corpus_id,
        "condition": condition,
        "walk_seed": int(walk_seed),
        "hops": hop_records,
    }


def select_exp05_human_eval_blocks(
    prompts: Sequence[Exp05PromptSpec] = EXP05_PROMPTS,
    seeds: Sequence[int] = EXP05_WALK_SEEDS,
    *,
    rng_seed: int = EXP05_HUMAN_SEED,
) -> list[dict[str, Any]]:
    """Pre-select 12 blocks (3 per density quartile, 1 per task type per quartile) × 1 seed = 60 responses."""
    rng = np.random.default_rng(np.random.SeedSequence([rng_seed]))
    selected: list[dict[str, Any]] = []
    for q in ("Q1", "Q2", "Q3", "Q4"):
        for ttype in TASK_TYPES:
            cands = [p for p in prompts if p.density_quartile == q and p.task_type == ttype]
            chosen_p = cands[int(rng.integers(0, len(cands)))]
            chosen_seed = int(seeds[int(rng.integers(0, len(seeds)))])
            selected.append(
                {
                    "prompt_id": chosen_p.prompt_id,
                    "density_quartile": q,
                    "task_type": ttype,
                    "anchor": chosen_p.anchor,
                    "walk_seed": chosen_seed,
                    "block_id": f"{chosen_p.prompt_id}_s{chosen_seed}",
                }
            )
    return selected


def build_exp05_walks_and_stimuli(
    corpus: Corpus,
    *,
    prompts: Sequence[Exp05PromptSpec] = EXP05_PROMPTS,
    seeds: Sequence[int] = EXP05_WALK_SEEDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Generate all 192 walks, 240 stimuli, and comprehensive pre-generation walk/fallback audit."""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    d50_cache: dict[int, float] = {}

    def _d50(idx: int) -> float:
        if idx not in d50_cache:
            d50_cache[idx] = compute_node_d50(corpus.embeddings, idx, k=50)
        return d50_cache[idx]

    walks: list[dict[str, Any]] = []
    stimuli: list[dict[str, Any]] = []
    anchor_density: dict[str, dict[str, Any]] = {}
    fallbacks: list[dict[str, Any]] = []

    for p in prompts:
        a_idx = id_to_idx[p.anchor_corpus_id]
        a_title, _ = parse_title_and_excerpt(corpus.bodies[a_idx], max_chars=0)
        if a_title.lower() != p.anchor_title.lower():
            raise ValueError(f"Anchor mismatch for {p.prompt_id}: corpus={a_title!r} vs spec={p.anchor_title!r}")
        a_dists = compute_cosine_distances_from_index(corpus.embeddings, a_idx)
        a_d50 = _d50(a_idx)
        anchor_density[p.prompt_id] = {
            "anchor": p.anchor,
            "anchor_corpus_id": p.anchor_corpus_id,
            "density_quartile": p.density_quartile,
            "task_type": p.task_type,
            "anchor_d50": a_d50,
        }

        for seed in seeds:
            block_id = f"{p.prompt_id}_s{seed}"
            # Condition B: Baseline
            b_user = render_user_message(p.task, [])
            stimuli.append(
                {
                    "stimulus_id": f"{block_id}_B",
                    "block_id": block_id,
                    "prompt_id": p.prompt_id,
                    "prompt_num": p.prompt_num,
                    "density_quartile": p.density_quartile,
                    "task_type": p.task_type,
                    "anchor": p.anchor,
                    "anchor_corpus_id": p.anchor_corpus_id,
                    "anchor_d50": a_d50,
                    "walk_seed": int(seed),
                    "condition": "B",
                    "task": p.task,
                    "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
                    "system_message": SYSTEM_MESSAGE,
                    "user_message": b_user,
                    "reference_block_chars": len(BASELINE_REFERENCE_TEXT),
                    "references": [],
                    "walk_diagnostics": None,
                }
            )

            for cond in EXP05_WALK_CONDITIONS:
                w = run_exp05_walk(corpus, p, a_idx, cond, seed, anchor_distances=a_dists)
                walks.append(w)
                hops = w["hops"]
                for h in hops:
                    if h["selection"]["fallback_used"]:
                        fallbacks.append(
                            {
                                "walk_id": w["walk_id"],
                                "prompt_id": p.prompt_id,
                                "anchor": p.anchor,
                                "anchor_d50": a_d50,
                                "condition": cond,
                                "hop": h["slot"],
                                **h["selection"],
                                "realized_distance": h["distance_from_prev"],
                                "realized_rank": h["neighbor_rank"],
                            }
                        )
                path_d50s = [a_d50, _d50(hops[0]["corpus_index"]), _d50(hops[1]["corpus_index"])]
                user_msg = render_user_message(p.task, hops)
                ref_block = render_reference_block(hops)
                stimuli.append(
                    {
                        "stimulus_id": f"{block_id}_{cond}",
                        "block_id": block_id,
                        "prompt_id": p.prompt_id,
                        "prompt_num": p.prompt_num,
                        "density_quartile": p.density_quartile,
                        "task_type": p.task_type,
                        "anchor": p.anchor,
                        "anchor_corpus_id": p.anchor_corpus_id,
                        "anchor_d50": a_d50,
                        "walk_seed": int(seed),
                        "condition": cond,
                        "task": p.task,
                        "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
                        "system_message": SYSTEM_MESSAGE,
                        "user_message": user_msg,
                        "reference_block_chars": len(ref_block),
                        "references": hops,
                        "walk_diagnostics": {
                            "mean_hop_distance": float(np.mean([h["distance_from_prev"] for h in hops])),
                            "final_distance_from_anchor": float(hops[-1]["distance_from_anchor"]),
                            "mean_neighbor_rank": float(np.mean([h["neighbor_rank"] for h in hops])),
                            "min_pool_size": int(min(h["selection"]["candidate_pool_size"] for h in hops)),
                            "mean_pool_size": float(np.mean([h["selection"]["candidate_pool_size"] for h in hops])),
                            "n_fallbacks": int(sum(1 for h in hops if h["selection"]["fallback_used"])),
                            "diagnostic_path_mean_d50": float(np.mean(path_d50s)),
                        },
                    }
                )

    # Audit summary across all 192 walks (576 hops)
    by_cond_audit: dict[str, Any] = {}
    for cond in EXP05_WALK_CONDITIONS:
        cw = [w for w in walks if w["condition"] == cond]
        hop_dists = [h["distance_from_prev"] for w in cw for h in w["hops"]]
        final_dists = [w["hops"][-1]["distance_from_anchor"] for w in cw]
        ranks = [h["neighbor_rank"] for w in cw for h in w["hops"]]
        pools = [h["selection"]["candidate_pool_size"] for w in cw for h in w["hops"]]
        fb_hops = [h for w in cw for h in w["hops"] if h["selection"]["fallback_used"]]
        # Correlation of per-walk mean_hop_distance with anchor_d50 (manipulation check!)
        walk_d50s = [anchor_density[w["prompt_id"]]["anchor_d50"] for w in cw]
        walk_hop_means = [float(np.mean([h["distance_from_prev"] for h in w["hops"]])) for w in cw]
        rho_d50_hop, _ = stats.spearmanr(walk_d50s, walk_hop_means)
        by_cond_audit[cond] = {
            "n_walks": len(cw),
            "n_hops": len(hop_dists),
            "n_fallback_hops": len(fb_hops),
            "hop_distance_mean": float(np.mean(hop_dists)),
            "hop_distance_std": float(np.std(hop_dists)),
            "hop_distance_min": float(np.min(hop_dists)),
            "hop_distance_max": float(np.max(hop_dists)),
            "final_anchor_distance_mean": float(np.mean(final_dists)),
            "realized_rank_median": float(np.median(ranks)),
            "realized_rank_p10": float(np.quantile(ranks, 0.10)),
            "realized_rank_p90": float(np.quantile(ranks, 0.90)),
            "pool_size_min": int(np.min(pools)),
            "pool_size_median": float(np.median(pools)),
            "pool_size_max": int(np.max(pools)),
            "spearman_anchor_d50_vs_hop_dist": float(rho_d50_hop),
        }

    audit = {
        "n_tasks": len(prompts),
        "n_walks": len(walks),
        "n_total_hops": len(walks) * 3,
        "n_total_stimuli": len(stimuli),
        "total_fallback_hops": len(fallbacks),
        "fallbacks": fallbacks,
        "task_type_by_quartile": {
            q: dict(Counter(p.task_type for p in prompts if p.density_quartile == q))
            for q in ("Q1", "Q2", "Q3", "Q4")
        },
        "by_condition": by_cond_audit,
        "anchor_density": anchor_density,
    }
    return walks, stimuli, audit


def analyze_distance_vs_rank_interaction(
    df: pd.DataFrame,
    metric: str = "creative_merit",
    *,
    prompts: Sequence[Exp05PromptSpec] = EXP05_PROMPTS,
    bootstrap_seed: int = EXP05_BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Primary Exp 05 analysis: compare density slope under Rank (RR-RC) vs Distance (DR-DC) across 24 tasks."""
    piv = df.pivot_table(index=["prompt_id", "walk_seed"], columns="condition", values=metric, aggfunc="first").reset_index()
    d50_by_pid = df.groupby("prompt_id")["anchor_d50"].first().to_dict()

    task_rows = []
    for p in prompts:
        sub = piv[piv["prompt_id"] == p.prompt_id].dropna(subset=["RC", "RR", "DC", "DR"])
        if len(sub) == 0:
            continue
        rc = float(sub["RC"].mean())
        rr = float(sub["RR"].mean())
        dc = float(sub["DC"].mean())
        dr = float(sub["DR"].mean())
        b_val = float(sub["B"].mean()) if "B" in sub.columns and sub["B"].notna().any() else float("nan")
        y_rank = rr - rc
        y_dist = dr - dc
        task_rows.append(
            {
                "prompt_id": p.prompt_id,
                "density_quartile": p.density_quartile,
                "task_type": p.task_type,
                "anchor": p.anchor,
                "anchor_d50": float(d50_by_pid[p.prompt_id]),
                "B": b_val,
                "RC": rc,
                "RR": rr,
                "DC": dc,
                "DR": dr,
                "y_rank": y_rank,
                "y_dist": y_dist,
                "delta_int": y_dist - y_rank,
            }
        )

    pdf = pd.DataFrame(task_rows)
    x = pdf["anchor_d50"].to_numpy(dtype=np.float64)
    yr = pdf["y_rank"].to_numpy(dtype=np.float64)
    yd = pdf["y_dist"].to_numpy(dtype=np.float64)
    ydiff = yd - yr

    lin_r = stats.linregress(x, yr)
    lin_d = stats.linregress(x, yd)
    lin_diff = stats.linregress(x, ydiff)
    rho_r, p_rho_r = stats.spearmanr(x, yr)
    rho_d, p_rho_d = stats.spearmanr(x, yd)

    beta_rank = float(lin_r.slope * 0.1)
    beta_dist = float(lin_d.slope * 0.1)
    delta_beta = float(lin_diff.slope * 0.1)  # == beta_dist - beta_rank
    abs_attenuation = float(abs(beta_rank) - abs(beta_dist))
    rel_attenuation = float(1.0 - (beta_dist / beta_rank)) if beta_rank != 0.0 else float("nan")

    rng = np.random.default_rng(np.random.SeedSequence([bootstrap_seed]))
    boot_idx = rng.integers(0, len(pdf), size=(n_resamples, len(pdf)))
    b_br = np.empty(n_resamples, dtype=np.float64)
    b_bd = np.empty(n_resamples, dtype=np.float64)
    b_db = np.empty(n_resamples, dtype=np.float64)
    b_abs_att = np.empty(n_resamples, dtype=np.float64)
    b_rrho = np.empty(n_resamples, dtype=np.float64)
    b_drho = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        idx = boot_idx[b]
        xb, yrb, ydb = x[idx], yr[idx], yd[idx]
        vx = float(np.var(xb))
        if vx == 0.0:
            b_br[b] = b_bd[b] = b_db[b] = b_abs_att[b] = b_rrho[b] = b_drho[b] = 0.0
            continue
        sr = float(np.cov(xb, yrb, ddof=0)[0, 1] / vx) * 0.1
        sd = float(np.cov(xb, ydb, ddof=0)[0, 1] / vx) * 0.1
        b_br[b] = sr
        b_bd[b] = sd
        b_db[b] = sd - sr
        b_abs_att[b] = abs(sr) - abs(sd)
        rr_b = stats.spearmanr(xb, yrb)[0] if np.std(yrb) > 0 else 0.0
        rd_b = stats.spearmanr(xb, ydb)[0] if np.std(ydb) > 0 else 0.0
        b_rrho[b] = 0.0 if np.isnan(rr_b) else float(rr_b)
        b_drho[b] = 0.0 if np.isnan(rd_b) else float(rd_b)

    return {
        "metric": metric,
        "n_tasks": len(pdf),
        "rank_interaction": {
            "spearman_rho": float(rho_r),
            "spearman_p_two_sided": float(p_rho_r),
            "spearman_ci95": [float(np.quantile(b_rrho, 0.025)), float(np.quantile(b_rrho, 0.975))],
            "beta_per_0.1_d50": beta_rank,
            "ols_p_two_sided": float(lin_r.pvalue),
            "beta_ci95": [float(np.quantile(b_br, 0.025)), float(np.quantile(b_br, 0.975))],
        },
        "distance_interaction": {
            "spearman_rho": float(rho_d),
            "spearman_p_two_sided": float(p_rho_d),
            "spearman_ci95": [float(np.quantile(b_drho, 0.025)), float(np.quantile(b_drho, 0.975))],
            "beta_per_0.1_d50": beta_dist,
            "ols_p_two_sided": float(lin_d.pvalue),
            "beta_ci95": [float(np.quantile(b_bd, 0.025)), float(np.quantile(b_bd, 0.975))],
        },
        "paired_attenuation": {
            "delta_beta_dist_minus_rank": delta_beta,
            "delta_beta_ols_p_two_sided": float(lin_diff.pvalue),
            "delta_beta_ci95": [float(np.quantile(b_db, 0.025)), float(np.quantile(b_db, 0.975))],
            "abs_slope_reduction": abs_attenuation,
            "abs_slope_reduction_ci95": [float(np.quantile(b_abs_att, 0.025)), float(np.quantile(b_abs_att, 0.975))],
            "relative_attenuation_ratio": rel_attenuation,
            "meets_50pct_reduction_point": bool(beta_rank < 0.0 and abs(beta_dist) <= 0.5 * abs(beta_rank)),
        },
        "per_task": task_rows,
    }


def plot_exp05_results(
    interaction_res: dict[str, Any],
    output_path: Path,
) -> Path:
    """Create a 2-panel comparison plot: Rank interaction (RR - RC) vs Distance interaction (DR - DC)."""
    pdf = pd.DataFrame(interaction_res["per_task"])
    x = pdf["anchor_d50"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)

    type_colors = {
        "game_mechanic": "#1f77b4",
        "learning_activity": "#2ca02c",
        "civic_physical_system": "#d62728",
    }
    type_labels = {
        "game_mechanic": "Game mechanic",
        "learning_activity": "Learning activity",
        "civic_physical_system": "Civic / physical system",
    }

    for ax, col, title, stats_dict in (
        (ax1, "y_rank", "Rank-Based Walks (RR − RC)", interaction_res["rank_interaction"]),
        (ax2, "y_dist", "Distance-Based Walks (DR − DC)", interaction_res["distance_interaction"]),
    ):
        y = pdf[col].to_numpy()
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
        for ttype in TASK_TYPES:
            sub = pdf[pdf["task_type"] == ttype]
            ax.scatter(
                sub["anchor_d50"],
                sub[col],
                s=52,
                color=type_colors[ttype],
                edgecolor="#111111",
                label=type_labels[ttype],
                zorder=3,
            )
        for row in pdf.itertuples():
            ax.annotate(row.anchor, (row.anchor_d50, getattr(row, col)), textcoords="offset points", xytext=(4, 3), fontsize=7.5)
        lin = stats.linregress(x, y)
        xl = np.linspace(x.min() - 0.01, x.max() + 0.01, 100)
        ax.plot(xl, lin.intercept + lin.slope * xl, color="#222222", linewidth=1.6)
        ax.set_xlabel("Exogenous Anchor Density d_50 (smaller = denser)")
        ax.set_title(
            f"{title}\nβ/0.1={stats_dict['beta_per_0.1_d50']:+.2f}, ρ={stats_dict['spearman_rho']:+.2f} (p={stats_dict['spearman_p_two_sided']:.3f})",
            fontweight="bold",
            fontsize=10.5,
        )
        ax.grid(linestyle="--", alpha=0.35)

    ax1.set_ylabel("Remote − Close (Sol Ref Creative Merit)")
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    att = interaction_res["paired_attenuation"]
    fig.suptitle(
        f"Experiment 05: Distance vs. Rank Density Interaction (N = 24 Unseen Tasks; Δβ = {att['delta_beta_dist_minus_rank']:+.2f})",
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def quadratic_weighted_kappa(y1: Sequence[int] | np.ndarray, y2: Sequence[int] | np.ndarray, *, min_rating: int = 1, max_rating: int = 5) -> float:
    """Compute Cohen's quadratic-weighted kappa for integer ordinal ratings in [min_rating, max_rating]."""
    a = np.asarray(y1, dtype=int)
    b = np.asarray(y2, dtype=int)
    k = max_rating - min_rating + 1
    O = np.zeros((k, k), dtype=np.float64)
    for ai, bi in zip(a, b, strict=True):
        O[ai - min_rating, bi - min_rating] += 1.0
    total = O.sum()
    if total == 0:
        return float("nan")
    O /= total
    E = np.outer(O.sum(axis=1), O.sum(axis=0))
    levels = np.arange(k, dtype=np.float64)
    W = ((levels[:, None] - levels[None, :]) ** 2) / float((k - 1) ** 2)
    denom = float((W * E).sum())
    return float(1.0 - float((W * O).sum()) / denom) if denom > 0.0 else float("nan")


def analyze_exp05_human_eval(
    merged_df: pd.DataFrame,
    *,
    prompts: Sequence[Exp05PromptSpec] = EXP05_PROMPTS,
    bootstrap_seed: int = EXP05_BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Analyze blinded Exp 05 human scores separately alongside matched Sol Ref ratings (n=60, 12 tasks)."""
    pids = sorted(merged_df["prompt_id"].unique())
    sel_prompts = [p for p in prompts if p.prompt_id in set(pids)]
    h_plain = merged_df.rename(columns={f"human_{d}": d for d in RUBRIC_DIMENSIONS})
    s_plain = merged_df.rename(columns={f"sol_{d}": d for d in RUBRIC_DIMENSIONS})

    def _score_dist(prefix: str) -> dict[str, Any]:
        out = {}
        for d in RUBRIC_DIMENSIONS:
            col = merged_df[f"{prefix}_{d}"]
            vc = col.value_counts().sort_index()
            out[d] = {
                "mean": float(col.mean()),
                "std": float(col.std(ddof=1)),
                "counts": {str(int(k)): int(v) for k, v in vc.items()},
            }
        return out

    def _cond_summary(prefix: str) -> dict[str, Any]:
        out = {}
        for c in EXP05_CONDITIONS:
            sub = merged_df[merged_df["condition"] == c]
            out[c] = {
                "n": int(len(sub)),
                "metrics": {
                    d: {"mean": float(sub[f"{prefix}_{d}"].mean()), "std": float(sub[f"{prefix}_{d}"].std(ddof=1))}
                    for d in RUBRIC_DIMENSIONS
                },
            }
        return out

    contrast_pairs = (
        ("RC", "B"),
        ("DC", "B"),
        ("RR", "B"),
        ("DR", "B"),
        ("RC", "RR"),
        ("DC", "DR"),
        ("RC", "DC"),
    )
    human_contrasts: dict[str, Any] = {}
    sol_contrasts: dict[str, Any] = {}
    for t, ctrl in contrast_pairs:
        key = f"{t}_minus_{ctrl}"
        human_contrasts[key] = {
            d: paired_contrast_analysis(
                h_plain, treatment=t, control=ctrl, metric=d, prompt_ids=pids, bootstrap_seed=bootstrap_seed, n_resamples=n_resamples
            )
            for d in RUBRIC_DIMENSIONS
        }
        sol_contrasts[key] = {
            d: paired_contrast_analysis(
                s_plain, treatment=t, control=ctrl, metric=d, prompt_ids=pids, bootstrap_seed=bootstrap_seed, n_resamples=n_resamples
            )
            for d in RUBRIC_DIMENSIONS
        }

    # Pooled Close = (RC+DC)/2 vs Remote = (RR+DR)/2 and vs Baseline B
    def _pooled_group_contrasts(plain_df: pd.DataFrame) -> dict[str, Any]:
        rng = np.random.default_rng(np.random.SeedSequence([bootstrap_seed]))
        out: dict[str, Any] = {}
        for d in ("creative_merit", "originality", "usefulness"):
            piv = plain_df.pivot_table(index="prompt_id", columns="condition", values=d, aggfunc="first").reindex(pids)
            groups = {
                "close_minus_remote": (0.5 * (piv["RC"] + piv["DC"]) - 0.5 * (piv["RR"] + piv["DR"])).to_numpy(dtype=np.float64),
                "close_minus_B": (0.5 * (piv["RC"] + piv["DC"]) - piv["B"]).to_numpy(dtype=np.float64),
                "remote_minus_B": (0.5 * (piv["RR"] + piv["DR"]) - piv["B"]).to_numpy(dtype=np.float64),
            }
            out[d] = {}
            for gname, arr in groups.items():
                bidx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
                bmeans = arr[bidx].mean(axis=1)
                ci_lo, ci_hi = np.quantile(bmeans, [0.025, 0.975])
                out[d][gname] = {
                    "mean_diff": float(arr.mean()),
                    "median_diff": float(np.median(arr)),
                    "n_positive": int(np.sum(arr > 0.0)),
                    "n_negative": int(np.sum(arr < 0.0)),
                    "n_tasks": int(len(arr)),
                    "bootstrap_ci_95": [float(ci_lo), float(ci_hi)],
                }
        return out

    agreement: dict[str, Any] = {}
    for d in RUBRIC_DIMENSIONS:
        base = evaluate_score_vector_against_human(
            merged_df, f"sol_{d}", f"human_{d}", bootstrap_seed=bootstrap_seed, n_resamples=n_resamples
        )
        h_arr = merged_df[f"human_{d}"].to_numpy(dtype=int)
        s_arr = merged_df[f"sol_{d}"].to_numpy(dtype=int)
        if np.std(h_arr) == 0.0 or np.std(s_arr) == 0.0:
            r_p, p_p = 0.0, 1.0
        else:
            r_p, p_p = stats.pearsonr(h_arr, s_arr)
        agreement[d] = {
            **base,
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
            "qwk": quadratic_weighted_kappa(h_arr, s_arr),
            "exact_match_rate": float(np.mean(h_arr == s_arr)),
            "within_1_rate": float(np.mean(np.abs(h_arr - s_arr) <= 1)),
        }

    within_rater: dict[str, dict[str, dict[str, float]]] = {}
    for prefix in ("human", "sol"):
        within_rater[prefix] = {}
        cm = merged_df[f"{prefix}_creative_merit"].to_numpy(dtype=np.float64)
        for d in ("originality", "usefulness", "coherence", "adherence"):
            other = merged_df[f"{prefix}_{d}"].to_numpy(dtype=np.float64)
            rho = float(stats.spearmanr(cm, other)[0]) if np.std(cm) > 0 and np.std(other) > 0 else 0.0
            rp = float(stats.pearsonr(cm, other)[0]) if np.std(cm) > 0 and np.std(other) > 0 else 0.0
            within_rater[prefix][d] = {"spearman_rho": rho, "pearson_r": rp}

    semantic_agreement: dict[str, Any] = {}
    for scol in ("min_dist_to_ref_pool", "mean_dist_to_ref_pool"):
        if scol in merged_df.columns:
            semantic_agreement[scol] = {
                d: evaluate_score_vector_against_human(
                    merged_df, scol, f"human_{d}", bootstrap_seed=bootstrap_seed, n_resamples=n_resamples
                )
                for d in ("creative_merit", "originality")
            }

    human_interaction = analyze_distance_vs_rank_interaction(
        h_plain, metric="creative_merit", prompts=sel_prompts, bootstrap_seed=bootstrap_seed, n_resamples=n_resamples
    )
    sol_interaction_subset = analyze_distance_vs_rank_interaction(
        s_plain, metric="creative_merit", prompts=sel_prompts, bootstrap_seed=bootstrap_seed, n_resamples=n_resamples
    )

    quartile_means: dict[str, dict[str, float]] = {}
    if "density_quartile" in merged_df.columns:
        piv_q = merged_df.pivot_table(
            index="density_quartile", columns="condition", values="human_creative_merit", aggfunc="mean"
        )
        for q in ("Q1", "Q2", "Q3", "Q4"):
            if q in piv_q.index:
                row = {c: float(piv_q.loc[q, c]) for c in EXP05_CONDITIONS if c in piv_q.columns}
                row["RR_minus_RC"] = row["RR"] - row["RC"]
                row["DR_minus_DC"] = row["DR"] - row["DC"]
                quartile_means[q] = row

    return {
        "n_responses": int(len(merged_df)),
        "n_tasks": int(len(pids)),
        "task_ids": pids,
        "distributions": {"human": _score_dist("human"), "sol_ref": _score_dist("sol")},
        "by_condition": {"human": _cond_summary("human"), "sol_ref": _cond_summary("sol")},
        "paired_contrasts": {"human": human_contrasts, "sol_ref": sol_contrasts},
        "pooled_close_vs_remote": {
            "human": _pooled_group_contrasts(h_plain),
            "sol_ref": _pooled_group_contrasts(s_plain),
        },
        "human_vs_sol_agreement": agreement,
        "within_rater_creative_merit_correlations": within_rater,
        "semantic_metrics_vs_human": semantic_agreement,
        "density_interaction_12_tasks": {"human": human_interaction, "sol_ref": sol_interaction_subset},
        "human_quartile_means_creative_merit": quartile_means,
    }
