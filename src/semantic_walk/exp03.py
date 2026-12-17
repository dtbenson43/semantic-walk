"""Experiment 03: Evaluation method comparison (pairwise, multi-model, LOTO-CV, semantic metrics)."""

from __future__ import annotations

import itertools
import json
import re
import threading
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import APIConnectionError, APIError, APITimeoutError, OpenAI
from scipy import stats

from semantic_walk.clients import (
    LM_STUDIO_EMBEDDING_MODEL,
    embed_texts,
    make_lm_studio_client,
    make_openrouter_client,
)
from semantic_walk.corpus import load_normalized_corpus
from semantic_walk.exp01.evaluate import FORBIDDEN_BLINDED_FIELDS
from semantic_walk.exp01.manifest import BOOTSTRAP_RESAMPLES, FROZEN_PROMPTS

EXP03_DIR = Path("experiments/03")
PAIRWISE_ORDER_SEED = 2026121602
PAIRWISE_JUDGE_SEED = 42
TASK_BOOTSTRAP_SEED = 2026121603

PAIRWISE_DIMENSIONS: tuple[str, ...] = ("creative_merit", "originality", "usefulness")
RIDGE_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)

GLM_MODEL = "z-ai/glm-5.3-flash"
GLM_PROVIDER = "parasail/fp8"
SOL_MODEL = "openai/gpt-6.2-sol"
SOL_PROVIDER = "openai"

PAIRWISE_SYSTEM_PROMPT = (
    "You are an independent, blinded evaluator comparing two candidate responses (Response A and "
    "Response B) to a creative problem-solving task. You are also given 10 reference baseline "
    "responses representing typical outputs for this task. Compare originality relative to the "
    "reference pool, compare usefulness on plausibility and value within task constraints, and "
    "compare creative_merit by combining reference-relative originality with usefulness and "
    "coherence. Ignore presentation order and surface length alone. Return valid JSON only."
)

PAIRWISE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "exp03_pairwise_judgment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "creative_merit_winner": {"type": "string", "enum": ["A", "B", "tie"]},
                "originality_winner": {"type": "string", "enum": ["A", "B", "tie"]},
                "usefulness_winner": {"type": "string", "enum": ["A", "B", "tie"]},
                "rationale": {"type": "string"},
            },
            "required": [
                "creative_merit_winner",
                "originality_winner",
                "usefulness_winner",
                "rationale",
            ],
            "additionalProperties": False,
        },
    },
}

_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / norms).astype(np.float32)


def _embed_batched(texts: Sequence[str], *, batch_size: int = 32, client: OpenAI | None = None) -> np.ndarray:
    active_client = client or make_lm_studio_client()
    batches: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batches.append(
            embed_texts(
                texts[start : start + batch_size],
                model=LM_STUDIO_EMBEDDING_MODEL,
                client=active_client,
            )
        )
    return _normalize_rows(np.vstack(batches))


def _bigrams(text: str) -> set[tuple[str, str]]:
    toks = _WORD_RE.findall(text.lower())
    return set(zip(toks, toks[1:])) if len(toks) >= 2 else set()


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def compute_semantic_metrics(
    *,
    exp01_dir: Path = Path("experiments/01"),
    exp02_dir: Path = Path("experiments/02"),
    processed_dir: Path = Path("data/processed"),
    client: OpenAI | None = None,
) -> pd.DataFrame:
    """Compute local MiniLM semantic novelty, distinctiveness, grounding, and lexical metrics for all 300 responses."""
    active_client = client or make_lm_studio_client()

    responses = [
        json.loads(l)
        for l in (exp01_dir / "responses.jsonl").open(encoding="utf-8")
        if l.strip()
    ]
    responses = [r for r in responses if r.get("status") == "ok"]
    stimuli_by_id = {
        r["stimulus_id"]: r
        for r in (json.loads(l) for l in (exp01_dir / "stimuli.jsonl").open(encoding="utf-8") if l.strip())
    }
    key_by_stim = {
        r["stimulus_id"]: r["eval_id"]
        for r in (json.loads(l) for l in (exp01_dir / "blinded_key.jsonl").open(encoding="utf-8") if l.strip())
    }
    ref_pool = [
        json.loads(l)
        for l in (exp02_dir / "reference_pool.jsonl").open(encoding="utf-8")
        if l.strip()
    ]
    ref_pool = [r for r in ref_pool if r.get("status") == "ok"]

    corpus = load_normalized_corpus(processed_dir)
    id_to_corpus_idx = {cid: idx for idx, cid in enumerate(corpus.ids)}

    # Embed all 300 candidate responses, 120 reference responses, and 12 task prompts
    cand_texts = [r["response_text"] for r in responses]
    ref_texts = [r["response_text"] for r in ref_pool]
    task_prompts = [p.task for p in FROZEN_PROMPTS]

    cand_embs = _embed_batched(cand_texts, client=active_client)
    ref_embs = _embed_batched(ref_texts, client=active_client)
    task_embs = _embed_batched(task_prompts, client=active_client)

    task_emb_by_pid = {p.prompt_id: task_embs[i] for i, p in enumerate(FROZEN_PROMPTS)}
    anchor_emb_by_pid = {
        p.prompt_id: corpus.embeddings[id_to_corpus_idx[p.anchor_corpus_id]]
        for p in FROZEN_PROMPTS
    }

    # Group reference embeddings and bigrams by prompt_id
    ref_embs_by_pid: dict[str, np.ndarray] = {}
    ref_bigrams_by_pid: dict[str, list[set[tuple[str, str]]]] = {}
    for p in FROZEN_PROMPTS:
        idxs = [i for i, r in enumerate(ref_pool) if r["prompt_id"] == p.prompt_id]
        ref_embs_by_pid[p.prompt_id] = ref_embs[idxs]
        ref_bigrams_by_pid[p.prompt_id] = [_bigrams(ref_pool[i]["response_text"]) for i in idxs]

    # Group candidate indices by block_id for within-block distinctiveness
    block_to_rows: dict[str, list[int]] = {}
    for i, r in enumerate(responses):
        block_to_rows.setdefault(r["block_id"], []).append(i)

    records: list[dict[str, Any]] = []
    for i, r in enumerate(responses):
        sid = r["stimulus_id"]
        pid = r["prompt_id"]
        bid = r["block_id"]
        vec = cand_embs[i]

        # Cosine distances to the 10 baseline reference responses
        ref_sims = np.clip(ref_embs_by_pid[pid] @ vec, -1.0, 1.0)
        ref_dists = 1.0 - ref_sims

        # Within-block distinctiveness (distance to the other 4 responses in same block)
        peers = [j for j in block_to_rows[bid] if j != i]
        peer_dists = 1.0 - np.clip(cand_embs[peers] @ vec, -1.0, 1.0)

        # Grounding to task prompt and anchor article
        task_sim = float(np.clip(np.dot(vec, task_emb_by_pid[pid]), -1.0, 1.0))
        anchor_sim = float(np.clip(np.dot(vec, anchor_emb_by_pid[pid]), -1.0, 1.0))

        # Lexical novelty vs 10 baseline references
        toks = _WORD_RE.findall(r["response_text"].lower())
        ttr = len(set(toks)) / len(toks) if toks else 0.0
        cand_bg = _bigrams(r["response_text"])
        bg_jaccards = [_jaccard(cand_bg, rbg) for rbg in ref_bigrams_by_pid[pid]]

        # Diagnostic-only reference uptake (similarity to injected articles for R/D/W/S)
        stim_refs = stimuli_by_id[sid]["references"]
        if stim_refs:
            inj_vecs = np.vstack(
                [corpus.embeddings[id_to_corpus_idx[ref["corpus_id"]]] for ref in stim_refs]
            )
            inj_sims = np.clip(inj_vecs @ vec, -1.0, 1.0)
            uptake_mean = float(inj_sims.mean())
            uptake_max = float(inj_sims.max())
        else:
            uptake_mean = float("nan")
            uptake_max = float("nan")

        records.append(
            {
                "eval_id": key_by_stim[sid],
                "stimulus_id": sid,
                "block_id": bid,
                "prompt_id": pid,
                "walk_seed": int(r["walk_seed"]),
                "condition": r["condition"],
                "min_dist_to_ref_pool": float(ref_dists.min()),
                "mean_dist_to_ref_pool": float(ref_dists.mean()),
                "max_dist_to_ref_pool": float(ref_dists.max()),
                "within_block_mean_dist": float(peer_dists.mean()),
                "task_cosine_sim": task_sim,
                "anchor_cosine_sim": anchor_sim,
                "lexical_min_dist_bigram": float(1.0 - max(bg_jaccards)),
                "lexical_mean_dist_bigram": float(1.0 - float(np.mean(bg_jaccards))),
                "word_count": int(r["response_words"]),
                "type_token_ratio": float(ttr),
                "diagnostic_ref_uptake_mean": uptake_mean,
                "diagnostic_ref_uptake_max": uptake_max,
            }
        )

    return pd.DataFrame(records)


def score_debiased_pair(first_judgment_for_a: str, second_judgment_for_a: str) -> tuple[float, str]:
    """Map two order-aligned judgments ('A', 'B', or 'tie') to A's averaged score and diagnostic label.

    Exact 6-case table:
      A/A -> 1.00 (consistent_A)
      A/tie or tie/A -> 0.75 (partial_A)
      A/B or B/A -> 0.50 (order_reversal)
      tie/tie -> 0.50 (genuine_tie)
      B/tie or tie/B -> 0.25 (partial_B)
      B/B -> 0.00 (consistent_B)
    """
    val_map = {"A": 1.0, "tie": 0.5, "B": 0.0}
    if first_judgment_for_a not in val_map or second_judgment_for_a not in val_map:
        raise ValueError(f"Invalid judgments: {first_judgment_for_a!r}, {second_judgment_for_a!r}")

    score = 0.5 * (val_map[first_judgment_for_a] + val_map[second_judgment_for_a])
    pair = (first_judgment_for_a, second_judgment_for_a)
    if pair == ("A", "A"):
        cat = "consistent_A"
    elif pair == ("B", "B"):
        cat = "consistent_B"
    elif pair == ("tie", "tie"):
        cat = "genuine_tie"
    elif set(pair) == {"A", "B"}:
        cat = "order_reversal"
    elif "A" in pair:
        cat = "partial_A"
    else:
        cat = "partial_B"
    return score, cat


def _flip_winner(winner: str) -> str:
    if winner == "A":
        return "B"
    if winner == "B":
        return "A"
    return "tie"


def prepare_stage3a_pairs(
    exp01_blinded: Sequence[dict[str, Any]],
    exp01_key: Sequence[dict[str, Any]],
    human_eval_blocks: Sequence[dict[str, Any]],
    reference_pool: Sequence[dict[str, Any]],
    *,
    seed: int = PAIRWISE_ORDER_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 240 blinded, position-swapped reference-anchored pairwise calls for the 12 human blocks."""
    selected_blocks = {b["block_id"] for b in human_eval_blocks}
    blinded_by_id = {item["eval_id"]: item for item in exp01_blinded}

    refs_by_pid: dict[str, list[str]] = {}
    grouped_refs: dict[str, list[tuple[int, str]]] = {}
    for row in reference_pool:
        if row.get("status") == "ok":
            grouped_refs.setdefault(str(row["prompt_id"]), []).append(
                (int(row["ref_seed"]), str(row["response_text"]).strip())
            )
    for pid, pairs in grouped_refs.items():
        refs_by_pid[pid] = [t for _, t in sorted(pairs, key=lambda x: x[0])]

    by_block: dict[str, list[dict[str, Any]]] = {}
    for k in exp01_key:
        if k["block_id"] in selected_blocks:
            by_block.setdefault(k["block_id"], []).append(k)

    raw_calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for block_id in sorted(by_block.keys()):
        items = sorted(by_block[block_id], key=lambda x: x["eval_id"])
        assert len(items) == 5
        pid = items[0]["prompt_id"]
        task_text = blinded_by_id[items[0]["eval_id"]]["task"]
        instruction = blinded_by_id[items[0]["eval_id"]]["shared_response_instruction"]
        refs = refs_by_pid[pid]
        assert len(refs) == 10

        for pair_idx, (ka, kb) in enumerate(itertools.combinations(items, 2)):
            ea, eb = ka["eval_id"], kb["eval_id"]
            pair_id = f"{block_id}_p{pair_idx:02d}"
            for order_label, first_id, second_id in (("AB", ea, eb), ("BA", eb, ea)):
                call_input = {
                    "call_id": "",  # populated with opaque hex below
                    "task": task_text,
                    "shared_response_instruction": instruction,
                    "reference_responses": refs,
                    "response_a": blinded_by_id[first_id]["response_text"],
                    "response_b": blinded_by_id[second_id]["response_text"],
                }
                call_key = {
                    "call_id": "",
                    "pair_id": pair_id,
                    "order": order_label,
                    "block_id": block_id,
                    "prompt_id": pid,
                    "canonical_a_eval_id": ea,
                    "canonical_b_eval_id": eb,
                    "canonical_a_condition": ka["condition"],
                    "canonical_b_condition": kb["condition"],
                    "presented_a_eval_id": first_id,
                    "presented_b_eval_id": second_id,
                }
                raw_calls.append((call_input, call_key))

    rng = np.random.default_rng(np.random.SeedSequence([seed]))
    perm = rng.permutation(len(raw_calls))
    blinded_calls: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for exec_idx, ridx in enumerate(perm):
        ci, ck = raw_calls[int(ridx)]
        opaque_id = f"pair_{int(rng.integers(0, 1 << 48)):012x}"
        ci["call_id"] = opaque_id
        ck["call_id"] = opaque_id
        ck["exec_order"] = exec_idx
        assert FORBIDDEN_BLINDED_FIELDS.isdisjoint(ci.keys())
        blinded_calls.append(ci)
        key_rows.append(ck)

    return blinded_calls, key_rows


def build_pairwise_user_message(call_item: dict[str, Any]) -> str:
    refs_rendered = "\n\n".join(
        f"Reference {i}:\n{text}"
        for i, text in enumerate(call_item["reference_responses"], start=1)
    )
    return (
        f"Task:\n{call_item['task']}\n\n"
        f"{call_item['shared_response_instruction']}\n\n"
        f"Reference Baseline Pool (10 typical responses for this task):\n"
        f"{refs_rendered}\n\n"
        f"Response A:\n{call_item['response_a']}\n\n"
        f"Response B:\n{call_item['response_b']}\n\n"
        "Compare Response A and Response B independently on each dimension. "
        "Choose \"A\", \"B\", or \"tie\" (use \"tie\" only when genuinely indistinguishable):\n"
        "- creative_merit_winner (primary): Which response better combines originality relative "
        "to the reference pool with practical usefulness and coherence?\n"
        "- originality_winner: Which response introduces a more distinct mechanism or framing "
        "relative to the 10 reference baseline responses?\n"
        "- usefulness_winner: Which response is more concrete, plausible, and valuable within "
        "the task constraints?\n\n"
        'Return JSON only: {"creative_merit_winner": "A", "originality_winner": "A", '
        '"usefulness_winner": "A", "rationale": "Short evidence-based comparison"}'
    )


def parse_and_validate_pairwise_json(raw_text: str) -> dict[str, str]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Pairwise judge output is not a JSON object")

    out: dict[str, str] = {}
    for dim in PAIRWISE_DIMENSIONS:
        k = f"{dim}_winner"
        val = parsed.get(k)
        if val not in ("A", "B", "tie"):
            raise ValueError(f"Invalid winner for {k}: {val!r}")
        out[k] = val
    rat = parsed.get("rationale")
    if not isinstance(rat, str) or not rat.strip():
        raise ValueError("Missing rationale")
    out["rationale"] = rat.strip()
    return out


def run_pairwise_judge(
    blinded_calls: Sequence[dict[str, Any]],
    *,
    scores_path: Path,
    manifest_path: Path,
    model: str,
    provider: str,
    reasoning_effort: str = "low",
    max_tokens: int = 2048,
    seed: int = PAIRWISE_JUDGE_SEED,
    max_retries: int = 2,
    max_workers: int = 6,
    client: OpenAI | None = None,
) -> dict[str, int]:
    """Run resumable blinded reference-anchored pairwise judging."""
    active_client = client or make_openrouter_client()
    scored_ids: set[str] = set()
    if scores_path.is_file():
        for line in scores_path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    scored_ids.add(str(r["call_id"]))

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "03_pairwise_stage3a",
        "frozen_utc": datetime.now(UTC).isoformat(),
        "model": model,
        "provider": {"only": [provider], "allow_fallbacks": False},
        "reasoning": {"effort": reasoning_effort},
        "max_tokens": max_tokens,
        "seed": seed,
        "reference_pool_included": True,
        "response_format": PAIRWISE_RESPONSE_SCHEMA,
        "system_prompt": PAIRWISE_SYSTEM_PROMPT,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pending = [c for c in blinded_calls if c["call_id"] not in scored_ids]
    counts = {"skipped": len(blinded_calls) - len(pending), "ok": 0, "error": 0}
    if not pending:
        return counts

    lock = threading.Lock()

    def _one(item: dict[str, Any]) -> dict[str, Any]:
        req = {
            "model": model,
            "messages": [
                {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
                {"role": "user", "content": build_pairwise_user_message(item)},
            ],
            "max_tokens": max_tokens,
            "seed": seed,
            "response_format": PAIRWISE_RESPONSE_SCHEMA,
            "extra_body": {
                "reasoning": {"effort": reasoning_effort},
                "provider": {"only": [provider], "allow_fallbacks": False},
            },
        }
        attempts: list[dict[str, Any]] = []
        last_err: str | None = None
        for attempt_num in range(1, max_retries + 2):
            t0 = time.perf_counter()
            try:
                resp = active_client.chat.completions.create(**req)
                choice = resp.choices[0]
                raw = choice.message.content or ""
                parsed = parse_and_validate_pairwise_json(raw)
                usage = resp.usage
                attempts.append({"attempt": attempt_num, "status": "ok", "latency_s": round(time.perf_counter() - t0, 4)})
                return {
                    "call_id": item["call_id"],
                    "status": "ok",
                    "judge_model": model,
                    "resolved_model": getattr(resp, "model", model),
                    "response_id": getattr(resp, "id", None),
                    "finish_reason": choice.finish_reason,
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "judgment": parsed,
                    "usage": {
                        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                    },
                    "attempts": attempts,
                }
            except (APIConnectionError, APITimeoutError, APIError, ValueError, json.JSONDecodeError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                attempts.append({"attempt": attempt_num, "status": "error", "error": last_err, "latency_s": round(time.perf_counter() - t0, 4)})
                if attempt_num <= max_retries:
                    time.sleep(min(2.0 * attempt_num, 5.0))

        return {
            "call_id": item["call_id"],
            "status": "error",
            "judge_model": model,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "error": last_err,
            "attempts": attempts,
        }

    with scores_path.open("a", encoding="utf-8") as out_fh:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for fut in as_completed([pool.submit(_one, c) for c in pending]):
                rec = fut.result()
                with lock:
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    counts["ok" if rec["status"] == "ok" else "error"] += 1

    return counts


def aggregate_pairwise_results(
    pairwise_scores: Sequence[dict[str, Any]],
    pairwise_key: Sequence[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, int]]]:
    """Combine (AB, BA) orders into debiased pair scores, per-response win rates, and diagnostics."""
    score_by_call = {r["call_id"]: r["judgment"] for r in pairwise_scores if r.get("status") == "ok"}
    by_pair: dict[str, dict[str, tuple[dict[str, Any], dict[str, str]]]] = {}
    for k in pairwise_key:
        cid = k["call_id"]
        if cid in score_by_call:
            by_pair.setdefault(k["pair_id"], {})[k["order"]] = (k, score_by_call[cid])

    pair_rows: list[dict[str, Any]] = []
    diag_counts: dict[str, Counter[str]] = {d: Counter() for d in PAIRWISE_DIMENSIONS}
    win_accum: dict[str, dict[str, list[float]]] = {}
    meta_by_eval: dict[str, dict[str, str]] = {}

    for pair_id, orders in sorted(by_pair.items()):
        if "AB" not in orders or "BA" not in orders:
            continue
        k_ab, j_ab = orders["AB"]
        _, j_ba = orders["BA"]
        ea, eb = k_ab["canonical_a_eval_id"], k_ab["canonical_b_eval_id"]
        meta_by_eval[ea] = {"block_id": k_ab["block_id"], "prompt_id": k_ab["prompt_id"], "condition": k_ab["canonical_a_condition"]}
        meta_by_eval[eb] = {"block_id": k_ab["block_id"], "prompt_id": k_ab["prompt_id"], "condition": k_ab["canonical_b_condition"]}

        row: dict[str, Any] = {
            "pair_id": pair_id,
            "block_id": k_ab["block_id"],
            "prompt_id": k_ab["prompt_id"],
            "eval_id_a": ea,
            "eval_id_b": eb,
            "cond_a": k_ab["canonical_a_condition"],
            "cond_b": k_ab["canonical_b_condition"],
        }
        for dim in PAIRWISE_DIMENSIONS:
            w_ab = j_ab[f"{dim}_winner"]
            w_ba_mapped = _flip_winner(j_ba[f"{dim}_winner"])
            a_score, cat = score_debiased_pair(w_ab, w_ba_mapped)
            row[f"{dim}_a_score"] = a_score
            row[f"{dim}_category"] = cat
            diag_counts[dim][cat] += 1
            win_accum.setdefault(ea, {}).setdefault(dim, []).append(a_score)
            win_accum.setdefault(eb, {}).setdefault(dim, []).append(1.0 - a_score)
        pair_rows.append(row)

    winrate_rows: list[dict[str, Any]] = []
    for eid, dim_scores in sorted(win_accum.items()):
        rec: dict[str, Any] = {"eval_id": eid, **meta_by_eval[eid]}
        for dim in PAIRWISE_DIMENSIONS:
            rec[f"{dim}_winrate"] = float(np.mean(dim_scores[dim]))
        winrate_rows.append(rec)

    return (
        pd.DataFrame(pair_rows),
        pd.DataFrame(winrate_rows),
        {d: dict(c) for d, c in diag_counts.items()},
    )


def evaluate_score_vector_against_human(
    df: pd.DataFrame,
    pred_col: str,
    human_col: str = "human_creative_merit",
    *,
    bootstrap_seed: int = TASK_BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Evaluate a per-response predictor against human ratings with task-level bootstrap CIs."""
    tasks = sorted(df["prompt_id"].unique())
    per_task_acc: list[float] = []
    per_task_tau: list[float] = []
    per_task_strict_n: list[int] = []

    for pid in tasks:
        sub = df[df["prompt_id"] == pid]
        h = sub[human_col].to_numpy(dtype=float)
        p = sub[pred_col].to_numpy(dtype=float)

        # Pairwise accuracy on strict human pairs (method ties count as 0.5)
        hits = []
        for i, j in itertools.combinations(range(len(h)), 2):
            if h[i] == h[j]:
                continue
            h_sign = 1 if h[i] > h[j] else -1
            if np.isclose(p[i], p[j], atol=1e-12):
                hits.append(0.5)
            else:
                p_sign = 1 if p[i] > p[j] else -1
                hits.append(1.0 if p_sign == h_sign else 0.0)
        per_task_strict_n.append(len(hits))
        per_task_acc.append(float(np.mean(hits)) if hits else float("nan"))

        tau, _ = stats.kendalltau(h, p)
        per_task_tau.append(0.0 if np.isnan(tau) else float(tau))

    h_all = df[human_col].to_numpy(dtype=float)
    p_all = df[pred_col].to_numpy(dtype=float)
    rho, p_rho = stats.spearmanr(h_all, p_all)
    if np.isnan(rho):
        rho, p_rho = 0.0, 1.0

    # Task-level bootstrap (resample the 12 tasks!)
    rng = np.random.default_rng(np.random.SeedSequence([bootstrap_seed]))
    n_tasks = len(tasks)
    task_idx_map = {pid: df.index[df["prompt_id"] == pid].to_numpy() for pid in tasks}
    acc_arr = np.nan_to_num(np.asarray(per_task_acc, dtype=float), nan=0.0)
    tau_arr = np.asarray(per_task_tau, dtype=float)
    weights = np.asarray(per_task_strict_n, dtype=float)

    boot_idx = rng.integers(0, n_tasks, size=(n_resamples, n_tasks))
    denom = np.sum(weights[boot_idx], axis=1)
    boot_acc = np.where(denom > 0, np.sum(acc_arr[boot_idx] * weights[boot_idx], axis=1) / np.maximum(denom, 1.0), np.nan)
    boot_tau = tau_arr[boot_idx].mean(axis=1)

    boot_rhos = np.empty(n_resamples, dtype=float)
    h_by_task = [df.loc[task_idx_map[t], human_col].to_numpy(dtype=float) for t in tasks]
    p_by_task = [df.loc[task_idx_map[t], pred_col].to_numpy(dtype=float) for t in tasks]
    for b in range(n_resamples):
        hb = np.concatenate([h_by_task[t] for t in boot_idx[b]])
        pb = np.concatenate([p_by_task[t] for t in boot_idx[b]])
        if np.std(hb) == 0.0 or np.std(pb) == 0.0:
            boot_rhos[b] = 0.0
        else:
            r_b, _ = stats.spearmanr(hb, pb)
            boot_rhos[b] = 0.0 if np.isnan(r_b) else float(r_b)

    weighted_acc = float(np.sum(acc_arr * weights) / np.sum(weights)) if np.sum(weights) > 0 else float("nan")
    return {
        "pairwise_acc_strict": weighted_acc,
        "pairwise_acc_ci95": [float(np.nanquantile(boot_acc, 0.025)), float(np.nanquantile(boot_acc, 0.975))],
        "mean_task_kendall_tau": float(tau_arr.mean()),
        "kendall_tau_ci95": [float(np.quantile(boot_tau, 0.025)), float(np.quantile(boot_tau, 0.975))],
        "pooled_spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "spearman_ci95": [float(np.quantile(boot_rhos, 0.025)), float(np.quantile(boot_rhos, 0.975))],
        "mae": float(np.mean(np.abs(h_all - p_all))),
    }


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Standardized closed-form Ridge regression (penalizes slopes only, not intercept)."""
    mean_x = X.mean(axis=0)
    std_x = X.std(axis=0)
    std_x[std_x == 0.0] = 1.0
    Xs = (X - mean_x) / std_x
    mean_y = float(y.mean())
    yc = y - mean_y
    d = Xs.shape[1]
    coef = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(d), Xs.T @ yc)
    return mean_x, std_x, coef, mean_y


def _predict_ridge(X: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    mean_x, std_x, coef, mean_y = params
    return ((X - mean_x) / std_x) @ coef + mean_y


def run_loto_calibration(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    human_col: str = "human_creative_merit",
    *,
    mode: str = "ridge",
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> tuple[np.ndarray, list[float]]:
    """Run 12-fold Leave-One-Task-Out CV for unweighted, bias-corrected, or nested-LOTO Ridge.

    Returns (out_of_fold_predictions, chosen_alphas_per_fold).
    """
    tasks = sorted(df["prompt_id"].unique())
    oof = np.zeros(len(df), dtype=float)
    chosen_alphas: list[float] = []

    X_all = df[list(feature_cols)].to_numpy(dtype=float)
    y_all = df[human_col].to_numpy(dtype=float)
    pids = df["prompt_id"].to_numpy()

    for held_pid in tasks:
        test_mask = pids == held_pid
        train_mask = ~test_mask
        X_tr, y_tr = X_all[train_mask], y_all[train_mask]
        X_te = X_all[test_mask]
        tr_pids = pids[train_mask]

        if mode == "unweighted_avg":
            oof[test_mask] = X_te.mean(axis=1)
        elif mode == "bias_corrected_avg":
            biases = X_tr.mean(axis=0) - y_tr.mean()
            oof[test_mask] = (X_te - biases).mean(axis=1)
        elif mode == "ridge":
            # Inner Leave-One-Task-Out CV strictly grouped by task
            inner_tasks = sorted(set(tr_pids))
            best_alpha = alphas[0]
            best_mse = float("inf")
            for alpha in alphas:
                inner_sq_errs: list[float] = []
                for in_pid in inner_tasks:
                    in_te = tr_pids == in_pid
                    in_tr = ~in_te
                    params = _fit_ridge(X_tr[in_tr], y_tr[in_tr], alpha)
                    preds = _predict_ridge(X_tr[in_te], params)
                    inner_sq_errs.extend(((preds - y_tr[in_te]) ** 2).tolist())
                mse = float(np.mean(inner_sq_errs))
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = float(alpha)
            chosen_alphas.append(best_alpha)
            params = _fit_ridge(X_tr, y_tr, best_alpha)
            oof[test_mask] = _predict_ridge(X_te, params)
        else:
            raise ValueError(f"Unknown calibration mode: {mode!r}")

    return oof, chosen_alphas
