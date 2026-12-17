# Semantic Walks (Dreaming)

## Experiment 03 — Comparing Evaluation Methods for Creative Problem-Solving

**Status:** Frozen protocol, version 1.0 (2026-12-16).

### 1. Objective & Scope

Compare five evaluation methods on the **exact existing 300 Qwen3-4B responses** (`experiments/01/responses.jsonl`), the **120 baseline reference responses** (`experiments/02/reference_pool.jsonl`), and the **60 blinded human ratings** (`experiments/01/human_eval_scores.csv`), without generating new responses, changing the walk algorithm, or requiring additional human grading.

### 2. Evaluation Methods

| Method | Operational Definition |
|---|---|
| **1. Reference-anchored absolute scoring** | Benchmark from Experiment 02 (`GPT-6.2 Sol` low, `GPT-6.3 Astra` high) + isolated Exp 01 baselines, plus `GLM 5.3 Flash` (ref-anchored absolute on all 300 responses). |
| **2. Blinded reference-anchored pairwise judging** | Stage 3A: all $\binom{5}{2} = 10$ within-block pairs across the 12 human-eval blocks (`120` pairs × `2` orders = `240` calls per judge) with the 10-response baseline reference pool included. Run with **GPT-6.2 Sol** (`openai/gpt-6.2-sol`, `openai`, `effort=low`) and **GLM 5.3 Flash** (`z-ai/glm-5.3-flash`, `parasail/fp8`, `effort=low`). Stage 3B (full 60 blocks) gated on Stage 3A. |
| **3. Multi-model judging** | Cross-family comparison & ensembling of **OpenAI (`GPT-6.2 Sol`)** + **Z.ai (`GLM 5.3 Flash`)** on both reference-anchored absolute scoring and Stage 3A pairwise judging. |
| **4. Statistical calibration (12-fold LOTO-CV)** | Strict leave-one-task-out CV (11 tasks = 55 train, 1 task = 5 test): compare (a) unweighted judge average, (b) bias-corrected average (training-fold mean bias subtracted), and (c) small L2-regularized Ridge regression with **inner leave-one-task-out CV** for regularization strength. |
| **5. Semantic & lexical metrics (local MiniLM)** | Zero-cost embeddings of all 300 responses + 120 baseline references using `text-embedding-all-minilm-l6-v2@f16`. Key predictor: **`min_dist_to_ref_pool`** (minimum cosine distance to the 10 baseline references), plus `mean_dist_to_ref_pool`, within-block distinctiveness, task/anchor similarity, lexical novelty, and diagnostic-only reference uptake. Treated strictly as a **predictor** of creativity, not as creativity itself. |

### 3. Position-Bias Averaging & Pairwise Scoring

Every pair `(A, B)` is evaluated in both presentation orders (`(A, B)` and `(B, A)`). After mapping both judgments back to original response identities `A` and `B`, assign `1.0` for `A`, `0.5` for `Tie`, `0.0` for `B`, and average the two orders:

| First judgment | Second judgment | A's score | Diagnostic category |
|---|---|---:|---|
| `A` | `A` | `1.00` | Consistent win (`A`) |
| `A` | `Tie` | `0.75` | Partial win (`A`) |
| `A` | `B` | `0.50` | **Order-dependent reversal** |
| `Tie` | `Tie` | `0.50` | **Genuine tie** |
| `B` | `Tie` | `0.25` | Partial win (`B`) |
| `B` | `B` | `0.00` | Consistent win (`B`) |

Genuine ties (`Tie`/`Tie`) and order-dependent reversals (`A`/`B` or `B`/`A`) are tracked separately in diagnostics. Primary per-response score is **average pairwise win rate** across its 4 within-block opponents (simple, globally bounded in `[0, 1]`).

### 4. Uncertainty & Benchmark Caveats

- All agreement metrics (pairwise accuracy on strict human pairs, within-task Kendall's $\tau_b$, Spearman $\rho$) report **95% task-level bootstrap CIs** (`10,000` resamples over the **12 tasks**, not 60 responses or 120 pairs).
- Human pairwise preferences (120 within-block pairs: `71` strict / `49` ties on `creative_merit`) are **inferred from absolute human ratings**, not elicited through direct pairwise human comparisons.
- All findings are exploratory; confirmation requires independent human raters and unseen prompts.
