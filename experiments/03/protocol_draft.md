# Semantic Walks (Dreaming)

## Experiment 03 — Comparing Evaluation Methods for Creative Problem-Solving (Draft Proposal)

**Status:** Draft proposal (2026-12-16). Review and freeze before running any new judge calls.

---

### 1. Objective & Scope

Experiment 01 and Experiment 02 revealed a core measurement bottleneck:
- Isolated LLM scoring (Exp 01) compressed `creative_merit` into `3` (`78%` for Sol, `62%` for Astra) and showed weak correlation with blinded human ratings ($\rho = 0.125\text{–}0.152$).
- Adding a 10-response baseline reference pool (Exp 02) doubled human–LLM correlation on `creative_merit` ($\rho = 0.313$ for Sol, $0.294$ for Astra) and reversed the Baseline `B` artifact (`W - B = +0.200`), but Astra floor-compressed (`225/300` originality = `1`) and human–LLM correlation on `usefulness` remained near zero ($\rho \approx -0.05$ to $-0.12$).

**Goal of Experiment 03:** Systematically benchmark five evaluation methods on the **exact existing 300 Qwen3-4B responses** (`experiments/01/responses.jsonl`), the **120 baseline reference responses** (`experiments/02/reference_pool.jsonl`), and the **60 blinded human ratings** (`experiments/01/human_eval_scores.csv`), without generating new responses, changing the walk algorithm, or requiring additional human grading.

---

### 2. Fixed Shared Assets (No New Generation or Human Grading)

- **300 candidate responses:** `experiments/01/responses.jsonl` (60 blocks = 12 tasks × 5 seeds × 5 conditions `B, R, D, W, S`)
- **120 baseline reference responses:** `experiments/02/reference_pool.jsonl` (12 tasks × seeds `101–110`)
- **Human benchmark (60 responses / 120 within-block pairs):** `experiments/01/human_eval_scores.csv`
  - Derived within-block pairwise outcomes (`12 blocks × C(5, 2) = 120 pairs`), retaining exact ties:
    - `creative_merit`: **71 strict preferences (59.2%)**, **49 ties (40.8%)**
    - `originality`: **76 strict preferences (63.3%)**, **44 ties (36.7%)**
    - `usefulness`: **76 strict preferences (63.3%)**, **44 ties (36.7%)**
- **Existing LLM benchmarks (retained unchanged):**
  - `Sol Exp 01` (isolated), `Astra Exp 01` (isolated), `Sol Exp 02` (ref-anchored), `Astra Exp 02` (ref-anchored).

---

### 3. Five Evaluation Methods to Compare

#### Method 1 — Reference-Anchored Absolute Scoring (Current Benchmark)
- Already completed in Experiment 02 (`Sol Ref`, `Astra Ref`), compared against isolated Experiment 01 baselines (`Sol`, `Astra`).
- Serves as the baseline benchmark against which Methods 2–5 are evaluated.

#### Method 2 — Blinded Pairwise Judging (Primary Focus)
- **Design:** Within each block `(prompt_id, walk_seed)`, compare all $\binom{5}{2} = 10$ pairs of candidate responses side by side.
- **Strict blinding:** Opaque `pair_id`s, randomized execution order; judge sees only the task (+ shared instruction), Response A, and Response B (optionally also with or without a compact summary/pool — see Open Question #2). No condition, seed, anchor, or reference-context metadata.
- **Position-bias debiasing:** Every pair is judged in **both orders** (`(A, B)` and `(B, A)`).
  - Both orders prefer A → `A > B` (`1.0` for A)
  - Both orders prefer B → `B > A` (`1.0` for B)
  - Orders disagree or both tie → `tie` (`0.5` each), and order flips are logged as an explicit **order-consistency diagnostic**.
- **Output schema per pair-order call:**
  ```json
  {
    "creative_merit_winner": "A | B | tie",
    "originality_winner": "A | B | tie",
    "usefulness_winner": "A | B | tie",
    "rationale": "Short evidence-based comparison"
  }
  ```
- **Two-stage execution (cost control):**
  - **Stage 3A (Human-benchmark validation, 12 blocks):** `12 blocks × 10 pairs × 2 orders = 240` calls per judge. Directly evaluates agreement against all 120 human-derived pairs and measures order-flip rate.
  - **Stage 3B (Full 60-block Bradley–Terry / win-rate scoring, gated on Stage 3A):** `60 blocks × 10 pairs × 2 orders = 1,200` calls for the winning pairwise judge(s), yielding per-response Bradley–Terry strength scores and full-dataset `W - D`, `W - B`, `W - R`, `W - S` contrasts.

#### Method 3 — Multi-Model Judging (Cross-Family)
- Add 1–2 non-OpenAI, non-Qwen, non-DeepSeek model families via OpenRouter (e.g., **Anthropic `claude-sonnet-5.5`** or **`claude-opus-5.5`**, and/or **Google `gemini-3.8-flash`**) on:
  - Stage 3A blinded pairwise judging (`240` calls per judge)
  - Reference-anchored absolute scoring on the 60 human-benchmark items (or all 300 items, depending on budget).
- Test whether cross-family ensembles (rank-average / majority vote / Bradley–Terry pooling) outperform any single model family.

#### Method 4 — Statistical Calibration (Leave-One-Task-Out Cross-Validation)
- Evaluate on the 60 human-rated responses using **12-fold Leave-One-Task-Out CV (LOTO-CV)** (hold out 1 task = 5 responses, train on the remaining 11 tasks = 55 responses):
  1. **Within-task normalization (unsupervised, zero fit):** z-score / percentile-rank each judge's scores within each task to remove task-level and judge-level shift/scale bias.
  2. **Linear / Ridge calibration:** predict human `creative_merit` (and `usefulness`, `originality`) from multi-judge sub-scores using strong L2 regularization (`RidgeCV`) to prevent overfitting on 55 training points.
  3. **Combined feature model:** add pairwise win-rates (Method 2) + semantic metrics (Method 5) as predictors in LOTO-CV, comparing strictly out-of-fold performance against uncalibrated single judges.
- **Guardrail:** LOTO-CV is exploratory only; any calibrated composite must be validated on an independent human rater and unseen prompts before confirmatory use.

#### Method 5 — Zero-Cost Semantic & Lexical Metrics (Local MiniLM)
- Embed all 300 candidate responses + 120 baseline reference responses locally with `text-embedding-all-minilm-l6-v2@f16` (already validated at 256-token truncation) and compute purely objective, deterministic features:
  - **Baseline novelty:** `mean_dist_to_ref_pool` and `min_dist_to_ref_pool` (cosine distance to the task's 10 baseline reference responses).
  - **Within-block distinctiveness:** mean cosine distance to the other 4 candidates in the same block.
  - **Task/anchor grounding:** cosine similarity to the task prompt embedding and to the stored anchor article embedding.
  - **Lexical novelty:** 1 − max/mean n-gram Jaccard overlap with the 10 baseline references, response word count, type-token ratio.
  - **Reference uptake (diagnostic only — excluded from blinded scoring models):** cosine similarity between each response and its 3 injected background references (for `R, D, W, S`) to quantify how strongly Qwen3-4B actually absorbed the context.

---

### 4. Evaluation Criteria & Primary Metrics

Every method (absolute, pairwise, multi-model, calibrated, semantic) is benchmarked on the same 60 human-rated responses / 120 human-derived pairs using:

1. **Within-task pairwise accuracy (strict pairs):** fraction of the 71 non-tied human `creative_merit` pairs (and 76 `originality` / 76 `usefulness` pairs) where the method agrees with the human direction (counting method ties as `0.5`, plus reporting strict-only accuracy excluding method ties).
2. **Tie-aware rank concordance (all 120 pairs):** within-task Kendall's $\tau_b$ averaged across the 12 tasks.
3. **Pooled Spearman $\rho$** (for continuous/absolute/Bradley–Terry/LOTO-CV scores against human ratings).
4. **Reliability & calibration diagnostics:**
   - Pairwise order-flip rate (`(A, B)` vs. `(B, A)` disagreement)
   - Score entropy / floor-ceiling concentration
   - Cross-family inter-judge agreement
   - Effect on Experiment 01 contrasts (`W - D`, `W - B`, `W - R`, `W - S`) on the 12 blocks (and full 60 blocks if Stage 3B is run).

---

### 5. Planned Artifacts (`experiments/03/`)

- `experiments/03/protocol.md` — frozen protocol after your review
- `experiments/03/semantic_metrics.csv` — zero-cost MiniLM & lexical metrics for all 300 responses
- `experiments/03/pairwise_eval_stage3a.jsonl` & `pairwise_key_stage3a.jsonl` — 240 blinded ordered pairs for the 12 human-eval blocks
- `experiments/03/pairwise_scores_<model>.jsonl` — raw resumable pairwise judge outputs
- `experiments/03/loto_cv_results.json` — out-of-fold calibration results
- `experiments/03/report.md` — unified comparison table across all 5 methods + recommendation for the trustworthy evaluation pipeline
