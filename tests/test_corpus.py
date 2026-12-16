"""Tests for corpus validation, normalization, persistence, and local MiniLM compatibility."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from semantic_walk.corpus import (
    EXPECTED_EMBEDDING_DIM,
    compare_local_embeddings,
    load_corpus,
    load_normalized_corpus,
    save_normalized_corpus,
)

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def _write_ndjson_gz(path: Path, rows: list[dict | str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            if isinstance(row, str):
                fh.write(row + "\n")
            else:
                fh.write(json.dumps(row) + "\n")


def test_load_corpus_filters_invalid_and_duplicates_and_normalizes(tmp_path: Path) -> None:
    dim = 4
    v1 = [3.0, 4.0, 0.0, 0.0]  # norm 5 -> [0.6, 0.8, 0, 0]
    v2 = [0.0, 0.0, 2.0, 0.0]  # norm 2 -> [0, 0, 1, 0]
    rows: list[dict | str] = [
        {"id": "1", "body": "Title: A Content: hello", "all-MiniLM-L6-v2": v1},
        {"id": "1", "body": "Title: A dup id", "all-MiniLM-L6-v2": v2},  # dup id
        {"id": "2", "body": "Title: A Content: hello", "all-MiniLM-L6-v2": v2},  # dup body
        {"id": "3", "body": "Title: B Content: world", "all-MiniLM-L6-v2": v2},
        {"id": "4", "body": "bad dim", "all-MiniLM-L6-v2": [1.0, 2.0]},
        {"id": "5", "body": "has nan", "all-MiniLM-L6-v2": [float("nan"), 1.0, 0.0, 0.0]},
        {"id": "6", "body": "has inf", "all-MiniLM-L6-v2": [float("inf"), 1.0, 0.0, 0.0]},
        {"id": "7", "body": "zero norm", "all-MiniLM-L6-v2": [0.0, 0.0, 0.0, 0.0]},
        "not valid json",
    ]
    sample_path = tmp_path / "sample.ndjson.gz"
    _write_ndjson_gz(sample_path, rows)

    corpus = load_corpus(sample_path, expected_dim=dim)
    audit = corpus.audit

    assert audit.total_rows == 9
    assert audit.malformed_rows == 1
    assert audit.wrong_dim_rows == 1
    assert audit.nan_rows == 1
    assert audit.inf_rows == 1
    assert audit.zero_norm_rows == 1
    assert audit.valid_rows == 4
    assert audit.duplicate_id_count == 1
    assert audit.duplicate_body_count == 1
    assert audit.kept_rows == 2

    assert corpus.ids == ["1", "3"]
    assert corpus.embeddings.shape == (2, dim)
    assert corpus.embeddings.dtype == np.float32
    np.testing.assert_allclose(
        corpus.embeddings[0], np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32), atol=1e-6
    )
    np.testing.assert_allclose(
        np.linalg.norm(corpus.embeddings, axis=1), np.ones(2), atol=1e-6
    )


def test_save_and_reload_normalized_corpus(tmp_path: Path) -> None:
    dim = 4
    sample_path = tmp_path / "mini.ndjson.gz"
    _write_ndjson_gz(
        sample_path,
        [
            {"id": "10", "body": "Alpha", "all-MiniLM-L6-v2": [1.0, 1.0, 1.0, 1.0]},
            {"id": "20", "body": "Beta", "all-MiniLM-L6-v2": [0.0, 3.0, 4.0, 0.0]},
        ],
    )
    original = load_corpus(sample_path, expected_dim=dim)
    out = save_normalized_corpus(original, tmp_path / "out")
    reloaded = load_normalized_corpus(out)

    assert reloaded.ids == original.ids
    assert reloaded.bodies == original.bodies
    assert reloaded.audit == original.audit
    np.testing.assert_array_equal(reloaded.embeddings, original.embeddings)


@pytest.mark.skipif(
    not (PROCESSED_DIR / "embeddings.npy").is_file(),
    reason="Processed corpus not generated yet",
)
def test_processed_corpus_integrity() -> None:
    corpus = load_normalized_corpus(PROCESSED_DIR)
    assert corpus.embeddings.shape == (224_482, EXPECTED_EMBEDDING_DIM)
    assert corpus.embeddings.dtype == np.float32
    assert np.isfinite(corpus.embeddings).all()
    assert corpus.audit.malformed_rows == 0
    assert corpus.audit.wrong_dim_rows == 0
    assert corpus.audit.nan_rows == 0
    assert corpus.audit.inf_rows == 0
    assert corpus.audit.zero_norm_rows == 0
    assert corpus.audit.duplicate_id_count == 0
    assert corpus.audit.duplicate_body_count == 0
    assert corpus.audit.duplicate_vector_count == 0

    norms = np.linalg.norm(corpus.embeddings.astype(np.float64), axis=1)
    assert float(np.abs(norms - 1.0).max()) < 1e-6


@pytest.mark.skipif(
    not (PROCESSED_DIR / "embeddings.npy").is_file(),
    reason="Processed corpus not generated yet",
)
def test_local_minilm_pooling_and_norm_compatibility_on_short_entries() -> None:
    corpus = load_normalized_corpus(PROCESSED_DIR)
    df = compare_local_embeddings(
        corpus,
        sample_size=25,
        seed=42,
        batch_size=16,
        compute_retrieval_rank=False,
    )
    # Entries well under the 256-token MiniLM limit should match to fp16 precision (~0.999999)
    short = df[df["char_len"] < 500]
    assert len(short) >= 10
    assert float(short["cosine_sim"].min()) > 0.9999
    assert float(np.abs(df["local_raw_norm"] - 1.0).max()) < 1e-5
