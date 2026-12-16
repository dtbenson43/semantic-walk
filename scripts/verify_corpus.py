"""Audit, normalize, and verify local MiniLM embedding compatibility on the Wikipedia corpus."""

from __future__ import annotations

import json
import time
from pathlib import Path

from semantic_walk.corpus import (
    DEFAULT_CORPUS_PATH,
    compare_local_embeddings,
    load_corpus,
    save_normalized_corpus,
)


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading and auditing {DEFAULT_CORPUS_PATH} ...")
    corpus = load_corpus(DEFAULT_CORPUS_PATH)
    t_load = time.perf_counter() - t0

    print(f"\n=== Corpus Audit ({t_load:.2f}s) ===")
    print(json.dumps(corpus.audit.to_dict(), indent=2))
    print(
        f"Matrix shape: {corpus.embeddings.shape}, dtype: {corpus.embeddings.dtype}, "
        f"size: {corpus.embeddings.nbytes / (1024**2):.1f} MiB"
    )

    out_dir = save_normalized_corpus(corpus, Path("data/processed"))
    print(f"Saved normalized corpus to {out_dir}")

    print("\n=== Comparing 100 Sampled Entries Against Local LM Studio MiniLM ===")
    t1 = time.perf_counter()
    df = compare_local_embeddings(corpus, sample_size=100, seed=42, batch_size=16)
    t_cmp = time.perf_counter() - t1

    df.to_csv(out_dir / "minilm_compatibility_sample100.csv", index=False)

    print(f"Completed 100 comparisons in {t_cmp:.2f}s")
    print("\nSummary statistics:")
    summary_cols = ["char_len", "word_count", "local_raw_norm", "cosine_sim", "l2_dist", "max_abs_diff"]
    print(df[summary_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_string())

    print("\nSelf-retrieval rank counts (out of 100 against full corpus):")
    print(df["self_rank"].value_counts().sort_index().to_string())

    print("\nCosine similarity by word-count bucket (detecting truncation differences):")
    bins = [0, 50, 100, 150, 200, 300, 500, 10_000]
    df["word_bucket"] = df["word_count"].apply(
        lambda w: next(
            f"{bins[i]}-{bins[i+1]}" for i in range(len(bins) - 1) if bins[i] <= w < bins[i + 1]
        )
    )
    bucket_order = [f"{bins[i]}-{bins[i+1]}" for i in range(len(bins) - 1)]
    grouped = (
        df.groupby("word_bucket")["cosine_sim"]
        .agg(["count", "mean", "median", "min", "max"])
        .reindex([b for b in bucket_order if b in df["word_bucket"].values])
    )
    print(grouped.to_string())

    print("\n10 lowest cosine-similarity samples:")
    cols = ["corpus_index", "id", "word_count", "char_len", "cosine_sim", "self_rank", "title_preview"]
    print(df.nsmallest(10, "cosine_sim")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
