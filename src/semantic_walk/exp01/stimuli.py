"""Deterministic stimuli construction, rendering, and diagnostics for Experiment 01."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from semantic_walk.corpus import Corpus
from semantic_walk.exp01.manifest import (
    BASELINE_REFERENCE_TEXT,
    CONDITIONS,
    D_TOLERANCES,
    FROZEN_PROMPTS,
    NONIDENTITY_PERMUTATIONS,
    SHARED_RESPONSE_INSTRUCTION,
    SYSTEM_MESSAGE,
    WALK_CONFIG_NAME,
    WALK_SEEDS,
    PromptSpec,
    make_condition_rng,
)
from semantic_walk.walk import (
    EXCERPT_LENGTH,
    compute_cosine_distances_from_index,
    parse_title_and_excerpt,
)


def render_reference_block(references: Sequence[dict[str, Any]]) -> str:
    """Render 0 references (Baseline) or 3 references (R/D/W/S) into the exact protocol block."""
    if not references:
        return BASELINE_REFERENCE_TEXT
    return "\n\n".join(f"{ref['title']}\n{ref['excerpt']}" for ref in references)


def render_user_message(task: str, references: Sequence[dict[str, Any]]) -> str:
    """Render the exact user prompt wrapper shared across all 5 conditions."""
    ref_block = render_reference_block(references)
    return (
        f"Background references:\n"
        f"{ref_block}\n\n"
        f"Task:\n"
        f"{task}\n\n"
        f"{SHARED_RESPONSE_INSTRUCTION}"
    )


def load_moderate_walks(
    walks_path: Path | str = Path("results/walks/walks.jsonl"),
    *,
    config_name: str = WALK_CONFIG_NAME,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Load precomputed Moderate walks keyed by (anchor, walk_seed)."""
    path = Path(walks_path)
    if not path.is_file():
        raise FileNotFoundError(f"Walks JSONL not found: {path}")

    walks: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("config") != config_name:
                continue
            key = (str(row["anchor"]), int(row["seed"]))
            if key in walks:
                raise ValueError(f"Duplicate {config_name} walk for {key}")
            walks[key] = row
    return walks


def _make_reference_entry(
    corpus: Corpus,
    corpus_idx: int,
    anchor_distances: np.ndarray,
    *,
    slot: int,
    excerpt_length: int = EXCERPT_LENGTH,
) -> dict[str, Any]:
    title, excerpt = parse_title_and_excerpt(corpus.bodies[corpus_idx], max_chars=excerpt_length)
    return {
        "slot": slot,
        "corpus_index": int(corpus_idx),
        "corpus_id": corpus.ids[corpus_idx],
        "title": title,
        "excerpt": excerpt,
        "distance_from_anchor": float(anchor_distances[corpus_idx]),
    }


def select_distance_matched_candidate(
    anchor_distances: np.ndarray,
    target_distance: float,
    excluded_indices: set[int],
    rng: np.random.Generator,
    *,
    tolerances: Sequence[float] = D_TOLERANCES,
) -> tuple[int, dict[str, Any]]:
    """Select one eligible corpus index matching target_distance with documented fallback ladder."""
    n = len(anchor_distances)
    abs_errors = np.abs(anchor_distances - target_distance)

    eligible_mask = np.ones(n, dtype=bool)
    for idx in excluded_indices:
        if 0 <= idx < n:
            eligible_mask[idx] = False

    if not np.any(eligible_mask):
        raise RuntimeError("No eligible corpus indices remain for condition D selection")

    for tol in tolerances:
        pool = np.nonzero(eligible_mask & (abs_errors <= tol))[0]
        if len(pool) > 0:
            chosen = int(pool[int(rng.integers(0, len(pool)))])
            return chosen, {
                "target_distance": float(target_distance),
                "realized_distance": float(anchor_distances[chosen]),
                "abs_error": float(abs_errors[chosen]),
                "tolerance_used": float(tol),
                "fallback_used": bool(tol > tolerances[0]),
                "fallback_mode": "tolerance_band",
                "candidate_pool_size": int(len(pool)),
            }

    # Final fallback: closest eligible distance, breaking ties by smallest corpus index
    eligible_indices = np.nonzero(eligible_mask)[0]
    best_pos = int(np.argmin(abs_errors[eligible_indices]))
    chosen = int(eligible_indices[best_pos])
    return chosen, {
        "target_distance": float(target_distance),
        "realized_distance": float(anchor_distances[chosen]),
        "abs_error": float(abs_errors[chosen]),
        "tolerance_used": None,
        "fallback_used": True,
        "fallback_mode": "closest_eligible",
        "candidate_pool_size": 1,
    }


def build_stimuli(
    corpus: Corpus,
    walks_by_key: dict[tuple[str, int], dict[str, Any]],
    *,
    prompts: Sequence[PromptSpec] = FROZEN_PROMPTS,
    seeds: Sequence[int] = WALK_SEEDS,
    excerpt_length: int = EXCERPT_LENGTH,
) -> list[dict[str, Any]]:
    """Construct all 300 deterministic stimuli records (12 prompts × 5 seeds × 5 conditions)."""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    n_corpus = len(corpus.ids)

    records: list[dict[str, Any]] = []

    for prompt in prompts:
        if prompt.anchor_corpus_id not in id_to_idx:
            raise KeyError(
                f"Anchor corpus ID {prompt.anchor_corpus_id!r} for {prompt.prompt_id} not in corpus"
            )
        anchor_idx = id_to_idx[prompt.anchor_corpus_id]
        anchor_distances = compute_cosine_distances_from_index(corpus.embeddings, anchor_idx)

        for walk_seed in seeds:
            walk_key = (prompt.anchor, int(walk_seed))
            if walk_key not in walks_by_key:
                raise KeyError(f"Missing {WALK_CONFIG_NAME} walk for {walk_key}")
            walk = walks_by_key[walk_key]

            if str(walk["anchor_corpus_id"]) != prompt.anchor_corpus_id:
                raise ValueError(
                    f"Walk anchor_corpus_id {walk['anchor_corpus_id']!r} != manifest "
                    f"{prompt.anchor_corpus_id!r} for {walk_key}"
                )
            walk_steps = walk["steps"]
            if len(walk_steps) != 4:
                raise ValueError(f"Expected 4 steps (hop 0..3) in walk {walk_key}, got {len(walk_steps)}")

            w_hop_steps = walk_steps[1:]
            w_indices = [id_to_idx[str(s["corpus_id"])] for s in w_hop_steps]
            if len(set(w_indices)) != 3 or anchor_idx in w_indices:
                raise ValueError(f"Invalid walk indices {w_indices} for {walk_key}")

            # Build W references using the exact existing walk steps and verify corpus rendering match
            w_refs: list[dict[str, Any]] = []
            for slot_idx, (step, c_idx) in enumerate(zip(w_hop_steps, w_indices, strict=True), start=1):
                ref = _make_reference_entry(
                    corpus, c_idx, anchor_distances, slot=slot_idx, excerpt_length=excerpt_length
                )
                if ref["title"] != step["title"] or ref["excerpt"] != step["excerpt"]:
                    raise ValueError(
                        f"Rendered reference mismatch vs walks.jsonl for {walk_key} hop {slot_idx}"
                    )
                ref["neighbor_rank"] = int(step["neighbor_rank"])
                ref["distance_from_prev"] = float(step["distance_from_prev"])
                w_refs.append(ref)

            block_id = f"{prompt.prompt_id}_s{walk_seed}"
            base_excluded = {anchor_idx, *w_indices}

            # Condition B: Baseline
            b_refs: list[dict[str, Any]] = []
            b_prov: dict[str, Any] = {"type": "baseline_no_references"}

            # Condition R: Random (3 distinct corpus articles excluding anchor and W)
            rng_r = make_condition_rng(prompt.prompt_num, walk_seed, "R")
            r_indices: list[int] = []
            r_excluded = set(base_excluded)
            while len(r_indices) < 3:
                cand = int(rng_r.integers(0, n_corpus))
                if cand not in r_excluded:
                    r_indices.append(cand)
                    r_excluded.add(cand)
            r_refs = [
                _make_reference_entry(
                    corpus, c_idx, anchor_distances, slot=slot_idx, excerpt_length=excerpt_length
                )
                for slot_idx, c_idx in enumerate(r_indices, start=1)
            ]
            r_prov = {
                "type": "uniform_random",
                "excluded_anchor_id": prompt.anchor_corpus_id,
                "excluded_walk_ids": [r["corpus_id"] for r in w_refs],
            }

            # Condition D: Direct, distance-matched per hop slot
            rng_d = make_condition_rng(prompt.prompt_num, walk_seed, "D")
            d_excluded = set(base_excluded)
            d_refs: list[dict[str, Any]] = []
            d_match_logs: list[dict[str, Any]] = []
            for slot_idx, w_ref in enumerate(w_refs, start=1):
                target_d = float(w_ref["distance_from_anchor"])
                chosen_idx, match_info = select_distance_matched_candidate(
                    anchor_distances, target_d, d_excluded, rng_d
                )
                d_excluded.add(chosen_idx)
                d_ref = _make_reference_entry(
                    corpus, chosen_idx, anchor_distances, slot=slot_idx, excerpt_length=excerpt_length
                )
                d_ref["distance_match"] = match_info
                d_refs.append(d_ref)
                d_match_logs.append({"slot": slot_idx, **match_info})
            d_prov = {
                "type": "distance_matched_independent",
                "excluded_anchor_id": prompt.anchor_corpus_id,
                "excluded_walk_ids": [r["corpus_id"] for r in w_refs],
                "hop_matches": d_match_logs,
            }

            # Condition W: Ordered walk
            w_prov = {
                "type": "ordered_moderate_walk",
                "walk_config": WALK_CONFIG_NAME,
                "walk_seed": int(walk_seed),
            }

            # Condition S: Shuffled walk (uniform among 5 non-identity permutations)
            rng_s = make_condition_rng(prompt.prompt_num, walk_seed, "S")
            perm_idx = int(rng_s.integers(0, len(NONIDENTITY_PERMUTATIONS)))
            perm = NONIDENTITY_PERMUTATIONS[perm_idx]
            s_refs = [
                {**w_refs[orig_pos], "slot": new_slot, "original_hop_slot": orig_pos + 1}
                for new_slot, orig_pos in enumerate(perm, start=1)
            ]
            s_prov = {
                "type": "shuffled_moderate_walk",
                "permutation": list(perm),
                "permutation_index": perm_idx,
            }

            cond_map = {
                "B": (b_refs, b_prov),
                "R": (r_refs, r_prov),
                "D": (d_refs, d_prov),
                "W": (w_refs, w_prov),
                "S": (s_refs, s_prov),
            }

            for cond in CONDITIONS:
                refs, prov = cond_map[cond]
                user_msg = render_user_message(prompt.task, refs)
                ref_block = render_reference_block(refs)
                records.append(
                    {
                        "stimulus_id": f"{block_id}_{cond}",
                        "block_id": block_id,
                        "prompt_id": prompt.prompt_id,
                        "prompt_num": prompt.prompt_num,
                        "anchor": prompt.anchor,
                        "anchor_corpus_id": prompt.anchor_corpus_id,
                        "anchor_title": prompt.anchor_title,
                        "walk_seed": int(walk_seed),
                        "condition": cond,
                        "task": prompt.task,
                        "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
                        "system_message": SYSTEM_MESSAGE,
                        "user_message": user_msg,
                        "reference_block_chars": len(ref_block),
                        "user_message_chars": len(user_msg),
                        "references": refs,
                        "provenance": prov,
                    }
                )

    return records


def export_stimuli_jsonl(
    records: Sequence[dict[str, Any]],
    output_path: Path | str = Path("experiments/01/stimuli.jsonl"),
) -> Path:
    """Write all stimuli records to JSONL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def load_stimuli_jsonl(path: Path | str = Path("experiments/01/stimuli.jsonl")) -> list[dict[str, Any]]:
    """Load stimuli records from JSONL."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def summarize_stimuli_diagnostics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute offline QA diagnostics for D distance matching, context lengths, and S permutations."""
    d_errors: list[float] = []
    d_pools: list[int] = []
    d_tol_counts: Counter[str] = Counter()
    d_fallback_count = 0

    s_perm_counts: Counter[str] = Counter()
    ref_chars_by_cond: dict[str, list[int]] = {c: [] for c in CONDITIONS}

    for rec in records:
        cond = rec["condition"]
        ref_chars_by_cond[cond].append(int(rec["reference_block_chars"]))
        if cond == "D":
            for hm in rec["provenance"]["hop_matches"]:
                d_errors.append(float(hm["abs_error"]))
                d_pools.append(int(hm["candidate_pool_size"]))
                tol_label = (
                    f"<={hm['tolerance_used']}"
                    if hm["tolerance_used"] is not None
                    else "closest_eligible"
                )
                d_tol_counts[tol_label] += 1
                if hm["fallback_used"]:
                    d_fallback_count += 1
        elif cond == "S":
            s_perm_counts[str(tuple(rec["provenance"]["permutation"]))] += 1

    err_arr = np.asarray(d_errors, dtype=np.float64)
    pool_arr = np.asarray(d_pools, dtype=np.int64)

    return {
        "total_stimuli": len(records),
        "counts_by_condition": dict(Counter(r["condition"] for r in records)),
        "d_distance_matching": {
            "total_slots": len(d_errors),
            "fallback_slots": d_fallback_count,
            "tolerance_counts": dict(d_tol_counts),
            "abs_error_min": float(err_arr.min()) if len(err_arr) else 0.0,
            "abs_error_median": float(np.median(err_arr)) if len(err_arr) else 0.0,
            "abs_error_mean": float(err_arr.mean()) if len(err_arr) else 0.0,
            "abs_error_p95": float(np.quantile(err_arr, 0.95)) if len(err_arr) else 0.0,
            "abs_error_max": float(err_arr.max()) if len(err_arr) else 0.0,
            "pool_size_min": int(pool_arr.min()) if len(pool_arr) else 0,
            "pool_size_median": float(np.median(pool_arr)) if len(pool_arr) else 0.0,
            "pool_size_max": int(pool_arr.max()) if len(pool_arr) else 0,
        },
        "s_permutation_counts": dict(sorted(s_perm_counts.items())),
        "reference_chars_by_condition": {
            cond: {
                "mean": float(np.mean(vals)) if vals else 0.0,
                "std": float(np.std(vals)) if vals else 0.0,
                "min": int(min(vals)) if vals else 0,
                "max": int(max(vals)) if vals else 0,
            }
            for cond, vals in ref_chars_by_cond.items()
        },
    }
