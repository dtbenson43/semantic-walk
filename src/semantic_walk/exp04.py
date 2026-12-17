"""Experiment 04: Hop distance (Close/Moderate/Exploratory/Remote) and local density interaction."""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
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
from semantic_walk.exp01.evaluate import FORBIDDEN_BLINDED_FIELDS, RUBRIC_DIMENSIONS
from semantic_walk.exp01.manifest import (
    BOOTSTRAP_RESAMPLES,
    FROZEN_PROMPTS,
    SHARED_RESPONSE_INSTRUCTION,
    SYSTEM_MESSAGE,
    WALK_SEEDS,
    PromptSpec,
)
from semantic_walk.exp01.stimuli import render_reference_block, render_user_message
from semantic_walk.walk import (
    EXCERPT_LENGTH,
    compute_cosine_distances_from_index,
    parse_title_and_excerpt,
    rank_neighbors_excluding_self,
)

EXP04_DIR = Path("experiments/04")
EXP04_EXECUTION_ORDER_SEED = 2026121604
EXP04_BLINDED_EVAL_SEED = 2026121605
EXP04_BOOTSTRAP_SEED = 2026121606

HOP_CONFIGS: tuple[str, ...] = ("Close", "Moderate", "Exploratory", "Remote")
HOP_CODES: dict[str, str] = {"Close": "C", "Moderate": "M", "Exploratory": "E", "Remote": "R"}


def compute_node_d50(embeddings: np.ndarray, node_idx: int, k: int = 50) -> float:
    """Return cosine distance from node_idx to its k-th nearest non-self neighbor (1-based k=50)."""
    dists = compute_cosine_distances_from_index(embeddings, node_idx)
    order = rank_neighbors_excluding_self(dists, node_idx)
    return float(dists[order[k - 1]])


def load_all_walks(
    walks_path: Path | str = Path("results/walks/walks.jsonl"),
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Load all walks keyed by (anchor, config_name, walk_seed)."""
    walks: dict[tuple[str, str, int], dict[str, Any]] = {}
    with Path(walks_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["anchor"]), str(row["config"]), int(row["seed"]))
            if key in walks:
                raise ValueError(f"Duplicate walk for {key}")
            walks[key] = row
    return walks


def build_exp04_stimuli(
    corpus: Corpus,
    walks_by_key: dict[tuple[str, str, int], dict[str, Any]],
    *,
    prompts: Sequence[PromptSpec] = FROZEN_PROMPTS,
    configs: Sequence[str] = HOP_CONFIGS,
    seeds: Sequence[int] = WALK_SEEDS,
    excerpt_length: int = EXCERPT_LENGTH,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Build all 240 Experiment 04 stimuli and compute exogenous anchor d50 + diagnostic path d50."""
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}
    d50_cache: dict[int, float] = {}

    def _d50(idx: int) -> float:
        if idx not in d50_cache:
            d50_cache[idx] = compute_node_d50(corpus.embeddings, idx, k=50)
        return d50_cache[idx]

    anchor_density: dict[str, dict[str, float]] = {}
    records: list[dict[str, Any]] = []

    for prompt in prompts:
        anchor_idx = id_to_idx[prompt.anchor_corpus_id]
        anchor_d50 = _d50(anchor_idx)
        anchor_density[prompt.prompt_id] = {
            "anchor": prompt.anchor,
            "anchor_corpus_id": prompt.anchor_corpus_id,
            "anchor_d50": anchor_d50,
        }

        for walk_seed in seeds:
            block_id = f"{prompt.prompt_id}_s{walk_seed}"
            for cfg in configs:
                walk = walks_by_key[(prompt.anchor, cfg, int(walk_seed))]
                steps = walk["steps"]
                if len(steps) != 4:
                    raise ValueError(f"Expected 4 steps in walk {(prompt.anchor, cfg, walk_seed)}")

                hop_steps = steps[1:]
                refs: list[dict[str, Any]] = []
                hop_indices: list[int] = []
                for slot_idx, st in enumerate(hop_steps, start=1):
                    c_idx = id_to_idx[str(st["corpus_id"])]
                    hop_indices.append(c_idx)
                    title, excerpt = parse_title_and_excerpt(
                        corpus.bodies[c_idx], max_chars=excerpt_length
                    )
                    if title != st["title"] or excerpt != st["excerpt"]:
                        raise ValueError(f"Excerpt mismatch for {(prompt.anchor, cfg, walk_seed)} hop {slot_idx}")
                    refs.append(
                        {
                            "slot": slot_idx,
                            "corpus_index": int(c_idx),
                            "corpus_id": str(st["corpus_id"]),
                            "title": title,
                            "excerpt": excerpt,
                            "neighbor_rank": int(st["neighbor_rank"]),
                            "distance_from_prev": float(st["distance_from_prev"]),
                            "distance_from_anchor": float(st["distance_from_anchor"]),
                        }
                    )

                # Diagnostic path-averaged d50 across source nodes of the 3 hops (anchor, hop 1, hop 2)
                path_source_d50s = [anchor_d50, _d50(hop_indices[0]), _d50(hop_indices[1])]
                user_msg = render_user_message(prompt.task, refs)
                ref_block = render_reference_block(refs)

                records.append(
                    {
                        "stimulus_id": f"{block_id}_{cfg}",
                        "block_id": block_id,
                        "prompt_id": prompt.prompt_id,
                        "prompt_num": prompt.prompt_num,
                        "anchor": prompt.anchor,
                        "anchor_corpus_id": prompt.anchor_corpus_id,
                        "anchor_title": prompt.anchor_title,
                        "anchor_d50": anchor_d50,
                        "walk_seed": int(walk_seed),
                        "condition": cfg,
                        "condition_code": HOP_CODES[cfg],
                        "task": prompt.task,
                        "shared_response_instruction": SHARED_RESPONSE_INSTRUCTION,
                        "system_message": SYSTEM_MESSAGE,
                        "user_message": user_msg,
                        "reference_block_chars": len(ref_block),
                        "user_message_chars": len(user_msg),
                        "references": refs,
                        "walk_diagnostics": {
                            "mean_hop_distance": float(np.mean([r["distance_from_prev"] for r in refs])),
                            "final_distance_from_anchor": float(refs[-1]["distance_from_anchor"]),
                            "diagnostic_path_mean_d50": float(np.mean(path_source_d50s)),
                            "diagnostic_path_d50s": path_source_d50s,
                        },
                    }
                )

    return records, anchor_density


def prepare_exp04_blinded_eval(
    responses: Sequence[dict[str, Any]],
    stimuli_by_id: dict[str, dict[str, Any]],
    reference_pool: Sequence[dict[str, Any]],
    *,
    seed: int = EXP04_BLINDED_EVAL_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create randomized, strictly blinded reference-anchored judge inputs and separate key."""
    ok_resps = [r for r in responses if r.get("status") == "ok"]

    grouped_refs: dict[str, list[tuple[int, str]]] = {}
    for row in reference_pool:
        if row.get("status") == "ok":
            grouped_refs.setdefault(str(row["prompt_id"]), []).append(
                (int(row["ref_seed"]), str(row["response_text"]).strip())
            )
    refs_by_pid = {
        pid: [t for _, t in sorted(pairs, key=lambda x: x[0])]
        for pid, pairs in grouped_refs.items()
    }

    rng = np.random.default_rng(np.random.SeedSequence([seed]))
    perm = rng.permutation(len(ok_resps))

    blinded_inputs: list[dict[str, Any]] = []
    blinded_key: list[dict[str, Any]] = []
    for order_idx, ridx in enumerate(perm):
        resp = ok_resps[int(ridx)]
        stim = stimuli_by_id[resp["stimulus_id"]]
        pid = stim["prompt_id"]
        eval_id = f"e04_{int(rng.integers(0, 1 << 48)):012x}"

        item = {
            "eval_id": eval_id,
            "task": stim["task"],
            "shared_response_instruction": stim["shared_response_instruction"],
            "reference_responses": refs_by_pid[pid],
            "response_text": resp["response_text"],
        }
        assert FORBIDDEN_BLINDED_FIELDS.isdisjoint(item.keys())
        blinded_inputs.append(item)
        blinded_key.append(
            {
                "eval_id": eval_id,
                "eval_order": order_idx,
                "stimulus_id": resp["stimulus_id"],
                "block_id": resp["block_id"],
                "prompt_id": pid,
                "anchor": stim["anchor"],
                "anchor_d50": stim["anchor_d50"],
                "walk_seed": int(resp["walk_seed"]),
                "condition": resp["condition"],
                "model_id": resp["model_id"],
            }
        )

    return blinded_inputs, blinded_key


def compute_exp04_semantic_metrics(
    *,
    exp04_dir: Path = EXP04_DIR,
    exp02_dir: Path = Path("experiments/02"),
    processed_dir: Path = Path("data/processed"),
    client: OpenAI | None = None,
) -> pd.DataFrame:
    """Compute local MiniLM novelty, grounding, and reference uptake for all 240 Exp 04 responses."""
    active_client = client or make_lm_studio_client()
    responses = [
        json.loads(l)
        for l in (exp04_dir / "responses.jsonl").open(encoding="utf-8")
        if l.strip()
    ]
    responses = [r for r in responses if r.get("status") == "ok"]
    stimuli_by_id = {
        r["stimulus_id"]: r
        for r in (json.loads(l) for l in (exp04_dir / "stimuli.jsonl").open(encoding="utf-8") if l.strip())
    }
    key_by_stim = {
        r["stimulus_id"]: r["eval_id"]
        for r in (json.loads(l) for l in (exp04_dir / "blinded_key.jsonl").open(encoding="utf-8") if l.strip())
    }
    ref_pool = [
        json.loads(l)
        for l in (exp02_dir / "reference_pool.jsonl").open(encoding="utf-8")
        if l.strip()
    ]
    ref_pool = [r for r in ref_pool if r.get("status") == "ok"]

    corpus = load_normalized_corpus(processed_dir)
    id_to_corpus_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}

    def _embed(texts: Sequence[str]) -> np.ndarray:
        batches = [
            embed_texts(texts[i : i + 32], model=LM_STUDIO_EMBEDDING_MODEL, client=active_client)
            for i in range(0, len(texts), 32)
        ]
        mat = np.vstack(batches).astype(np.float64)
        return (mat / np.linalg.norm(mat, axis=1, keepdims=True)).astype(np.float32)

    cand_embs = _embed([r["response_text"] for r in responses])
    ref_embs = _embed([r["response_text"] for r in ref_pool])
    task_embs = _embed([p.task for p in FROZEN_PROMPTS])

    task_emb_by_pid = {p.prompt_id: task_embs[i] for i, p in enumerate(FROZEN_PROMPTS)}
    anchor_emb_by_pid = {
        p.prompt_id: corpus.embeddings[id_to_corpus_idx[p.anchor_corpus_id]]
        for p in FROZEN_PROMPTS
    }
    ref_embs_by_pid = {
        p.prompt_id: ref_embs[[i for i, r in enumerate(ref_pool) if r["prompt_id"] == p.prompt_id]]
        for p in FROZEN_PROMPTS
    }

    rows: list[dict[str, Any]] = []
    for i, r in enumerate(responses):
        sid = r["stimulus_id"]
        stim = stimuli_by_id[sid]
        pid = stim["prompt_id"]
        vec = cand_embs[i]

        ref_dists = 1.0 - np.clip(ref_embs_by_pid[pid] @ vec, -1.0, 1.0)
        inj_vecs = np.vstack([corpus.embeddings[id_to_corpus_idx[ref["corpus_id"]]] for ref in stim["references"]])
        inj_sims = np.clip(inj_vecs @ vec, -1.0, 1.0)

        rows.append(
            {
                "eval_id": key_by_stim[sid],
                "stimulus_id": sid,
                "block_id": r["block_id"],
                "prompt_id": pid,
                "walk_seed": int(r["walk_seed"]),
                "condition": r["condition"],
                "anchor_d50": float(stim["anchor_d50"]),
                "diagnostic_path_mean_d50": float(stim["walk_diagnostics"]["diagnostic_path_mean_d50"]),
                "mean_hop_distance": float(stim["walk_diagnostics"]["mean_hop_distance"]),
                "final_distance_from_anchor": float(stim["walk_diagnostics"]["final_distance_from_anchor"]),
                "min_dist_to_ref_pool": float(ref_dists.min()),
                "mean_dist_to_ref_pool": float(ref_dists.mean()),
                "task_cosine_sim": float(np.clip(np.dot(vec, task_emb_by_pid[pid]), -1.0, 1.0)),
                "anchor_cosine_sim": float(np.clip(np.dot(vec, anchor_emb_by_pid[pid]), -1.0, 1.0)),
                "diagnostic_ref_uptake_mean": float(inj_sims.mean()),
                "diagnostic_ref_uptake_max": float(inj_sims.max()),
                "word_count": int(r["response_words"]),
            }
        )
    return pd.DataFrame(rows)


def compute_intermediate_contrast(
    df: pd.DataFrame,
    metric: str = "creative_merit",
    *,
    bootstrap_seed: int = EXP04_BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Compute pre-specified Delta_mid = (M + E)/2 - (C + R)/2 at prompt level with prompt bootstrap CI."""
    piv = df.pivot_table(index=["prompt_id", "walk_seed"], columns="condition", values=metric, aggfunc="first")
    complete = piv.dropna(subset=["Close", "Moderate", "Exploratory", "Remote"]).copy()
    complete["delta_mid"] = 0.5 * (complete["Moderate"] + complete["Exploratory"]) - 0.5 * (
        complete["Close"] + complete["Remote"]
    )
    complete = complete.reset_index()

    per_prompt: dict[str, dict[str, Any]] = {}
    prompt_means: list[float] = []
    for p in FROZEN_PROMPTS:
        sub = complete[complete["prompt_id"] == p.prompt_id]
        if len(sub) > 0:
            m = float(sub["delta_mid"].mean())
            per_prompt[p.prompt_id] = {"n_blocks": int(len(sub)), "mean_delta_mid": m}
            prompt_means.append(m)

    arr = np.asarray(prompt_means, dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([bootstrap_seed]))
    boot_idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = arr[boot_idx].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])

    return {
        "formula": "(Moderate + Exploratory)/2 - (Close + Remote)/2",
        "metric": metric,
        "n_prompts": int(len(arr)),
        "n_complete_blocks": int(len(complete)),
        "mean_diff": float(arr.mean()),
        "median_diff": float(np.median(arr)),
        "n_positive_prompts": int(np.sum(arr > 0.0)),
        "proportion_positive_prompts": float(np.mean(arr > 0.0)),
        "bootstrap_ci_95": [float(ci_low), float(ci_high)],
        "per_prompt": per_prompt,
    }


def compute_density_interaction(
    df: pd.DataFrame,
    metric: str = "creative_merit",
    *,
    bootstrap_seed: int = EXP04_BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Continuous exogenous anchor d50 interaction with hop-distance contrasts (two-sided)."""
    piv = df.pivot_table(index=["prompt_id", "walk_seed"], columns="condition", values=metric, aggfunc="first").reset_index()
    d50_by_pid = df.groupby("prompt_id")["anchor_d50"].first().to_dict()

    prompt_rows = []
    for p in FROZEN_PROMPTS:
        sub = piv[piv["prompt_id"] == p.prompt_id].dropna(subset=list(HOP_CONFIGS))
        if len(sub) == 0:
            continue
        c_m = float(sub["Close"].mean())
        m_m = float(sub["Moderate"].mean())
        e_m = float(sub["Exploratory"].mean())
        r_m = float(sub["Remote"].mean())
        # Orthogonal linear trend across ordered bands C(-1.5), M(-0.5), E(+0.5), R(+1.5)
        linear_trend = (-1.5 * c_m - 0.5 * m_m + 0.5 * e_m + 1.5 * r_m) / 5.0
        delta_mid = 0.5 * (m_m + e_m) - 0.5 * (c_m + r_m)
        prompt_rows.append(
            {
                "prompt_id": p.prompt_id,
                "anchor": p.anchor,
                "anchor_d50": float(d50_by_pid[p.prompt_id]),
                "Close": c_m,
                "Moderate": m_m,
                "Exploratory": e_m,
                "Remote": r_m,
                "R_minus_C": r_m - c_m,
                "E_minus_C": e_m - c_m,
                "M_minus_C": m_m - c_m,
                "linear_band_slope": linear_trend,
                "delta_mid": delta_mid,
            }
        )

    pdf = pd.DataFrame(prompt_rows)
    x = pdf["anchor_d50"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([bootstrap_seed]))
    boot_idx = rng.integers(0, len(pdf), size=(n_resamples, len(pdf)))

    interactions: dict[str, Any] = {}
    for target in ("R_minus_C", "E_minus_C", "M_minus_C", "linear_band_slope", "delta_mid"):
        y = pdf[target].to_numpy(dtype=np.float64)
        rho, p_rho = stats.spearmanr(x, y)
        lin = stats.linregress(x, y)

        boot_rhos = np.empty(n_resamples, dtype=np.float64)
        boot_slopes = np.empty(n_resamples, dtype=np.float64)
        for b in range(n_resamples):
            xb, yb = x[boot_idx[b]], y[boot_idx[b]]
            if np.std(xb) == 0.0 or np.std(yb) == 0.0:
                boot_rhos[b] = 0.0
                boot_slopes[b] = 0.0
            else:
                rb, _ = stats.spearmanr(xb, yb)
                boot_rhos[b] = 0.0 if np.isnan(rb) else float(rb)
                boot_slopes[b] = float(np.cov(xb, yb, ddof=0)[0, 1] / np.var(xb))

        interactions[target] = {
            "spearman_rho": float(rho),
            "spearman_p_two_sided": float(p_rho),
            "spearman_ci95": [float(np.quantile(boot_rhos, 0.025)), float(np.quantile(boot_rhos, 0.975))],
            "ols_slope_per_0.1_d50": float(lin.slope * 0.1),
            "ols_p_two_sided": float(lin.pvalue),
            "slope_per_0.1_ci95": [float(np.quantile(boot_slopes, 0.025) * 0.1), float(np.quantile(boot_slopes, 0.975) * 0.1)],
        }

    return {"per_prompt": prompt_rows, "interactions": interactions}


def plot_exp04_results(
    df: pd.DataFrame,
    density_res: dict[str, Any],
    output_path: Path,
) -> Path:
    """Create a 2-panel summary figure: (A) hop-band profiles, (B) continuous anchor d50 interaction."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # Panel A: Condition means +/- SE (prompt-level) for creative_merit, originality, usefulness
    x_pos = np.arange(len(HOP_CONFIGS))
    for metric, label, color, marker in (
        ("creative_merit", "Creative merit (primary)", "#1f77b4", "o"),
        ("originality", "Originality", "#ff7f0e", "s"),
        ("usefulness", "Usefulness", "#2ca02c", "^"),
    ):
        p_means = df.groupby(["prompt_id", "condition"])[metric].mean().unstack()[list(HOP_CONFIGS)]
        means = p_means.mean(axis=0).to_numpy()
        ses = p_means.std(axis=0, ddof=1).to_numpy() / np.sqrt(len(p_means))
        ax1.errorbar(x_pos, means, yerr=ses, label=label, color=color, marker=marker, linewidth=2.0, capsize=4)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Close\n(11–25)", "Moderate\n(26–75)", "Exploratory\n(76–225)", "Remote\n(226–1,125)"])
    ax1.set_ylabel("Reference-Anchored Sol Score (1–5)")
    ax1.set_title("Scores Across Hop Rank Bands (Prompt Mean ± SE)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True)

    # Panel B: Continuous anchor d50 vs Remote - Close (creative_merit)
    pdf = pd.DataFrame(density_res["per_prompt"])
    x = pdf["anchor_d50"].to_numpy()
    y = pdf["R_minus_C"].to_numpy()
    ax2.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax2.scatter(x, y, s=55, color="#d62728", edgecolor="#111111", zorder=3)
    for row in pdf.itertuples():
        ax2.annotate(row.anchor, (row.anchor_d50, row.R_minus_C), textcoords="offset points", xytext=(5, 4), fontsize=8.5)
    lin = stats.linregress(x, y)
    x_line = np.linspace(x.min() - 0.01, x.max() + 0.01, 100)
    ax2.plot(x_line, lin.intercept + lin.slope * x_line, color="#333333", linestyle="-", linewidth=1.5)
    inter = density_res["interactions"]["R_minus_C"]
    ax2.set_xlabel("Exogenous Anchor Local Density d_50 (smaller = denser)")
    ax2.set_ylabel("Remote − Close (Creative Merit)")
    ax2.set_title(f"Density × Hop-Distance Interaction (ρ = {inter['spearman_rho']:+.2f}, p = {inter['spearman_p_two_sided']:.2f})", fontweight="bold")
    ax2.grid(linestyle="--", alpha=0.35)

    fig.suptitle("Experiment 04: Hop Distance & Local Neighborhood Density (Qwen3-4B, Sol Ref)", fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
