# Corpus Audit & Embedding Compatibility

## Corpus Summary (`data/wiki_minilm.ndjson.gz`)

Source: `jwswj/wikipedia-en-embeddings` (`wiki_minilm.ndjson.gz`, Simple English Wikipedia articles embedded with `all-MiniLM-L6-v2`, formatted as `"Title: <title> Content: <content>"`).

Audited via `scripts/verify_corpus.py` (`src/semantic_walk/corpus.py`):

- **Rows:** 224,482 total / 224,482 valid / 224,482 kept
- **Vector dimension:** 384 for all 224,482 entries (0 malformed, 0 wrong-dim)
- **Invalid values:** 0 `NaN`, 0 `Inf`, 0 zero-norm, 0 empty bodies
- **Duplicates:** 0 duplicate IDs, 0 duplicate bodies, 0 exact duplicate vectors
- **Normalization:** Precomputed vectors are already unit L2-normalized (`norm = 1.00000000 ± 3.98e-8`); re-normalized in `float64` and stored as a contiguous `(224482, 384)` `float32` matrix (`data/processed/embeddings.npy`, 328.8 MiB, max `|norm - 1| = 3.17e-8`).

## Local MiniLM Compatibility (`text-embedding-all-minilm-l6-v2@f16`)

Compared 100 randomly sampled entries (`seed=42`, full table in `data/processed/minilm_compatibility_sample100.csv`) regenerated locally via LM Studio (`text-embedding-all-minilm-l6-v2@f16`) against their stored corpus embeddings.

### Verified Configuration Matches
- **Pooling & normalization:** Both the corpus and LM Studio use **mean pooling + L2 unit normalization** (`local_raw_norm = 1.00000000 ± 2.45e-8`).
- **Input text formatting:** Stored embeddings were computed directly on the `body` field (`"Title: ... Content: ..."`).
- **Truncation length:** Both truncate at **256 tokens** once LM Studio is configured to a 256-token context length (initially LM Studio defaulted to 512 tokens, which dropped cosine similarity to `0.88–0.98` on the ~20% of articles exceeding 256 WordPiece tokens).

### Post-Alignment Results (100-Entry Sample, 256-Token Context)

| Metric | Value |
|---|---|
| Mean cosine similarity | `0.999809` |
| Median cosine similarity | `0.999999` |
| 5th percentile cosine similarity | `0.999104` |
| Minimum cosine similarity | `0.996426` |
| Mean L2 distance | `0.009458` |
| Rank-1 self-retrieval (out of 224,482) | `100 / 100` |

### Documented Residual Differences

1. **Floating-point precision (`f16` vs. `f32`) on untruncated entries (~80% of corpus, ≤ 256 tokens):**
   - Cosine similarity: `0.999998–0.999999` (`l2_dist ≈ 0.0015`, `max_abs_diff ≈ 0.00025`).
2. **1-token truncation boundary difference on long entries (~20% of corpus, > 256 tokens):**
   - Probe tests (`"cat " * n` vs. `"cat " * n + "dog " * 10`) show LM Studio (`llama.cpp`) plateaus to `cos = 1.000000` at `n = 255`, meaning it keeps `[CLS] + 255 content tokens` (omitting the trailing `[SEP]` upon truncation), whereas `sentence-transformers` keeps `[CLS] + 254 content tokens + [SEP]`.
   - On the 20/100 sampled articles that hit the 256-token limit, this causes a small residual divergence (`cosine_sim = 0.9964–0.9998`, `max_abs_diff <= 0.0154`), with zero impact on rank-1 self-retrieval (`100 / 100`).
   - Note: LM Studio's `/api/v0/models` metadata may still report `max_context_length: 512, loaded_context_length: 2048` even when 256-token truncation is active; verify empirically via the token-boundary probe if the model is reloaded.

## Decision & Planned Follow-Up

- **Decision:** Keep the precomputed corpus embeddings without regenerating the 224,482-article corpus.
- **Follow-up QA check:** Measure top-$k$ nearest-neighbor ranking agreement (e.g., Jaccard overlap, Recall@$k$, and rank correlation over top-$k$ neighbors for $k \in \{5, 10, 50\}$) between stored and locally regenerated embeddings—stratified by untruncated (≤ 256 tokens) vs. truncated (> 256 tokens) entries—to verify whether the residual affects semantic walk transitions.
