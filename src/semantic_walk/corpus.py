"""Corpus loading, integrity validation, L2 normalization, and local MiniLM verification."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import OpenAI

from semantic_walk.clients import (
    LM_STUDIO_EMBEDDING_MODEL,
    embed_texts,
    make_lm_studio_client,
)

DEFAULT_CORPUS_PATH = Path("data/wiki_minilm.ndjson.gz")
DEFAULT_EMBEDDING_KEY = "all-MiniLM-L6-v2"
EXPECTED_EMBEDDING_DIM = 384


@dataclass(slots=True)
class CorpusAudit:
    """Summary of corpus integrity checks and normalization statistics."""

    total_rows: int
    valid_rows: int
    kept_rows: int
    expected_dim: int
    dimension_counts: dict[int, int]
    malformed_rows: int
    wrong_dim_rows: int
    nan_rows: int
    inf_rows: int
    zero_norm_rows: int
    empty_body_rows: int
    duplicate_id_count: int
    duplicate_body_count: int
    duplicate_vector_count: int
    pre_norm_min: float
    pre_norm_max: float
    pre_norm_mean: float
    pre_norm_std: float
    post_norm_min: float
    post_norm_max: float
    post_norm_max_abs_err: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Corpus:
    """Validated, L2-normalized embedding corpus."""

    ids: list[str]
    bodies: list[str]
    embeddings: np.ndarray  # float32, shape (N, dim), unit L2-normalized rows
    audit: CorpusAudit


def _hash_text(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _hash_vector(vec: np.ndarray) -> bytes:
    return hashlib.blake2b(vec.tobytes(), digest_size=16).digest()


def load_corpus(
    path: Path | str = DEFAULT_CORPUS_PATH,
    *,
    embedding_key: str = DEFAULT_EMBEDDING_KEY,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
    deduplicate_ids: bool = True,
    deduplicate_bodies: bool = True,
    max_rows: int | None = None,
) -> Corpus:
    """Load, audit, deduplicate, and L2-normalize the Wikipedia MiniLM corpus."""
    corpus_path = Path(path)
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    ids: list[str] = []
    bodies: list[str] = []
    vectors: list[np.ndarray] = []

    seen_ids: set[str] = set()
    seen_body_hashes: set[bytes] = set()
    seen_vec_hashes: set[bytes] = set()

    total_rows = 0
    valid_rows = 0
    malformed_rows = 0
    wrong_dim_rows = 0
    nan_rows = 0
    inf_rows = 0
    zero_norm_rows = 0
    empty_body_rows = 0
    duplicate_id_count = 0
    duplicate_body_count = 0
    duplicate_vector_count = 0
    dimension_counts: dict[int, int] = {}

    open_fn = gzip.open if corpus_path.suffix == ".gz" else open
    with open_fn(corpus_path, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            if max_rows is not None and total_rows >= max_rows:
                break
            total_rows += 1
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError:
                malformed_rows += 1
                continue

            if not isinstance(row, dict):
                malformed_rows += 1
                continue

            row_id = row.get("id")
            body = row.get("body")
            raw_vec = row.get(embedding_key)

            if row_id is None or not isinstance(body, str) or not isinstance(raw_vec, list):
                malformed_rows += 1
                continue

            row_id_str = str(row_id)
            if not body.strip():
                empty_body_rows += 1

            dim = len(raw_vec)
            dimension_counts[dim] = dimension_counts.get(dim, 0) + 1
            if dim != expected_dim:
                wrong_dim_rows += 1
                continue

            try:
                vec = np.asarray(raw_vec, dtype=np.float32)
            except (TypeError, ValueError):
                malformed_rows += 1
                continue

            if vec.ndim != 1 or vec.shape[0] != expected_dim:
                wrong_dim_rows += 1
                continue

            has_nan = bool(np.isnan(vec).any())
            has_inf = bool(np.isinf(vec).any())
            if has_nan:
                nan_rows += 1
            if has_inf:
                inf_rows += 1
            if has_nan or has_inf:
                continue

            norm = float(np.linalg.norm(vec.astype(np.float64)))
            if norm == 0.0:
                zero_norm_rows += 1
                continue

            valid_rows += 1

            is_dup_id = row_id_str in seen_ids
            if is_dup_id:
                duplicate_id_count += 1
            else:
                seen_ids.add(row_id_str)

            body_hash = _hash_text(body)
            is_dup_body = body_hash in seen_body_hashes
            if is_dup_body:
                duplicate_body_count += 1
            else:
                seen_body_hashes.add(body_hash)

            vec_hash = _hash_vector(vec)
            if vec_hash in seen_vec_hashes:
                duplicate_vector_count += 1
            else:
                seen_vec_hashes.add(vec_hash)

            if (deduplicate_ids and is_dup_id) or (deduplicate_bodies and is_dup_body):
                continue

            ids.append(row_id_str)
            bodies.append(body)
            vectors.append(vec)

    if not vectors:
        matrix = np.empty((0, expected_dim), dtype=np.float32)
        audit = CorpusAudit(
            total_rows=total_rows,
            valid_rows=valid_rows,
            kept_rows=0,
            expected_dim=expected_dim,
            dimension_counts=dimension_counts,
            malformed_rows=malformed_rows,
            wrong_dim_rows=wrong_dim_rows,
            nan_rows=nan_rows,
            inf_rows=inf_rows,
            zero_norm_rows=zero_norm_rows,
            empty_body_rows=empty_body_rows,
            duplicate_id_count=duplicate_id_count,
            duplicate_body_count=duplicate_body_count,
            duplicate_vector_count=duplicate_vector_count,
            pre_norm_min=0.0,
            pre_norm_max=0.0,
            pre_norm_mean=0.0,
            pre_norm_std=0.0,
            post_norm_min=0.0,
            post_norm_max=0.0,
            post_norm_max_abs_err=0.0,
        )
        return Corpus(ids=ids, bodies=bodies, embeddings=matrix, audit=audit)

    matrix = np.vstack(vectors).astype(np.float32, copy=False)
    pre_norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    normalized = (matrix.astype(np.float64) / pre_norms[:, np.newaxis]).astype(np.float32)
    post_norms = np.linalg.norm(normalized.astype(np.float64), axis=1)

    audit = CorpusAudit(
        total_rows=total_rows,
        valid_rows=valid_rows,
        kept_rows=len(ids),
        expected_dim=expected_dim,
        dimension_counts=dimension_counts,
        malformed_rows=malformed_rows,
        wrong_dim_rows=wrong_dim_rows,
        nan_rows=nan_rows,
        inf_rows=inf_rows,
        zero_norm_rows=zero_norm_rows,
        empty_body_rows=empty_body_rows,
        duplicate_id_count=duplicate_id_count,
        duplicate_body_count=duplicate_body_count,
        duplicate_vector_count=duplicate_vector_count,
        pre_norm_min=float(pre_norms.min()),
        pre_norm_max=float(pre_norms.max()),
        pre_norm_mean=float(pre_norms.mean()),
        pre_norm_std=float(pre_norms.std()),
        post_norm_min=float(post_norms.min()),
        post_norm_max=float(post_norms.max()),
        post_norm_max_abs_err=float(np.abs(post_norms - 1.0).max()),
    )
    return Corpus(ids=ids, bodies=bodies, embeddings=normalized, audit=audit)


def save_normalized_corpus(corpus: Corpus, output_dir: Path | str = "data/processed") -> Path:
    """Persist the normalized float32 embedding matrix, metadata, and audit report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "embeddings.npy", corpus.embeddings)
    with gzip.open(out / "metadata.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row_id, body in zip(corpus.ids, corpus.bodies, strict=True):
            fh.write(json.dumps({"id": row_id, "body": body}, ensure_ascii=False) + "\n")
    (out / "audit.json").write_text(
        json.dumps(corpus.audit.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return out


def load_normalized_corpus(input_dir: Path | str = "data/processed") -> Corpus:
    """Reload a previously saved normalized corpus from disk."""
    inp = Path(input_dir)
    embeddings = np.load(inp / "embeddings.npy")
    ids: list[str] = []
    bodies: list[str] = []
    with gzip.open(inp / "metadata.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            ids.append(row["id"])
            bodies.append(row["body"])
    audit_dict = json.loads((inp / "audit.json").read_text(encoding="utf-8"))
    audit_dict["dimension_counts"] = {
        int(k): v for k, v in audit_dict["dimension_counts"].items()
    }
    audit = CorpusAudit(**audit_dict)
    return Corpus(ids=ids, bodies=bodies, embeddings=embeddings, audit=audit)


def compare_local_embeddings(
    corpus: Corpus,
    *,
    sample_size: int = 100,
    seed: int = 42,
    batch_size: int = 16,
    model: str = LM_STUDIO_EMBEDDING_MODEL,
    client: OpenAI | None = None,
    compute_retrieval_rank: bool = True,
) -> pd.DataFrame:
    """Sample entries, regenerate embeddings locally with MiniLM, and compare to stored vectors."""
    n = len(corpus.ids)
    if sample_size > n:
        raise ValueError(f"sample_size ({sample_size}) exceeds corpus size ({n})")

    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(n, size=sample_size, replace=False))
    sampled_texts = [corpus.bodies[i] for i in indices]

    active_client = client or make_lm_studio_client()
    local_batches: list[np.ndarray] = []
    for start in range(0, sample_size, batch_size):
        batch = sampled_texts[start : start + batch_size]
        local_batches.append(embed_texts(batch, model=model, client=active_client))

    local_raw = np.vstack(local_batches).astype(np.float32, copy=False)
    local_raw_norms = np.linalg.norm(local_raw.astype(np.float64), axis=1)
    local_norm = (local_raw.astype(np.float64) / local_raw_norms[:, np.newaxis]).astype(
        np.float32
    )
    stored_norm = corpus.embeddings[indices]

    cosine_sim = np.sum(local_norm * stored_norm, axis=1)
    l2_dist = np.linalg.norm(local_norm - stored_norm, axis=1)
    max_abs_diff = np.max(np.abs(local_norm - stored_norm), axis=1)

    ranks: list[int | None] = [None] * sample_size
    top1_sim: list[float | None] = [None] * sample_size
    if compute_retrieval_rank:
        # Matrix multiply (sample_size, 384) @ (384, N) -> exact cosine similarities over full corpus
        sims_all = local_norm @ corpus.embeddings.T
        for pos, corpus_idx in enumerate(indices):
            row_sims = sims_all[pos]
            self_sim = float(row_sims[corpus_idx])
            # 1-based rank: count how many entries strictly beat self_sim
            ranks[pos] = int(np.sum(row_sims > self_sim)) + 1
            top1_sim[pos] = float(np.max(row_sims))

    records = []
    for pos, idx in enumerate(indices):
        text = corpus.bodies[idx]
        records.append(
            {
                "corpus_index": int(idx),
                "id": corpus.ids[idx],
                "char_len": len(text),
                "word_count": len(text.split()),
                "local_raw_norm": float(local_raw_norms[pos]),
                "cosine_sim": float(cosine_sim[pos]),
                "l2_dist": float(l2_dist[pos]),
                "max_abs_diff": float(max_abs_diff[pos]),
                "self_rank": ranks[pos],
                "top1_sim": top1_sim[pos],
                "title_preview": text[:80],
            }
        )

    return pd.DataFrame(records)
