# Semantic Walks (Dreaming)

## Experiment 04 — Exploring Hop Distance & Local Neighborhood Density

**Status:** Frozen protocol, version 1.0 (2026-12-16).

---

### 1. Research Questions & Hypotheses

We evaluate all four existing 3-hop rank-band walk configurations from `results/walks/walks.jsonl` across the 12 frozen tasks (`P01–P12`) and seeds `42–46` (`240` walks total):

| Walk Configuration | Code | Neighbor Ranks | Mean Hop Distance | Mean Final Distance from Anchor |
|---|---|---|---:|---:|
| `Close` | `C` | `11–25` | `0.521` | `0.724` |
| `Moderate` | `M` | `26–75` | `0.568` | `0.782` |
| `Exploratory` | `E` | `76–225` | `0.627` | `0.827` |
| `Remote` | `R` | `226–1,125` | `0.702` | `0.908` |

1. **Pre-specified Intermediate-Exploration Contrast (Primary):**
   $$\Delta_{\text{mid}} = \frac{M + E}{2} - \frac{C + R}{2}$$
   Computed within each `(prompt_id, walk_seed)` block on reference-anchored `creative_merit`, averaged across seeds per prompt, then averaged equally across the 12 prompts with a 10,000-resample prompt-level bootstrap 95% CI.
   - A positive $\Delta_{\text{mid}}$ supports the hypothesis that creativity benefits from balancing contextual relevance and semantic novelty; it does **not** by itself establish a true inverted-U relationship (evaluated alongside all 6 pairwise contrasts).
2. **All Six Pairwise Contrasts:** `M - C`, `E - C`, `R - C`, `E - M`, `R - M`, `R - E` (same prompt-level aggregation and 10,000-resample bootstrap 95% CIs across all 5 rubric dimensions).
3. **Density × Hop-Distance Interaction (Two-Sided, Exploratory):**
   Because hops are selected by neighbor rank rather than fixed cosine distance, the walk is already implicitly density-adaptive. Both directions of residual density interaction are plausible and documented without assuming direction:

   | Neighborhood | Island Hypothesis | Alternative (Crowding/Escape) Hypothesis |
   |---|---|---|
   | **Dense** (small $d_{50}$) | Shorter hops (`C`/`M`) | Larger hops (`E`/`R`) to escape crowded clusters |
   | **Sparse** (large $d_{50}$) | Larger hops (`E`/`R`) to discover new territory | Shorter hops (`C`/`M`) because neighbors are already distant |

   - **Primary density variable:** Anchor $d_{50}$ (cosine distance from the anchor article to its 50th nearest non-self neighbor — strictly exogenous to the walk configuration).
   - **Path-averaged $d_{50}$** (mean $d_{50}$ over hops 0, 1, 2) is affected by the walk configuration itself and is logged strictly as a **descriptive mechanistic diagnostic**, never as an independent predictor.
   - **Continuous analysis prioritized:** Test Spearman $\rho$ and linear slope of per-prompt hop contrasts (`R - C`, `E - C`, linear trend across `C < M < E < R`, and $\Delta_{\text{mid}}$) against continuous anchor $d_{50}$ (12-prompt bootstrap 95% CIs).

---

### 2. Anchor Local Density ($d_{50}$, Exogenous)

| Prompt | Anchor | $d_{10}$ | **$d_{50}$** | $d_{225}$ |
|---|---|---:|---:|---:|
| `P07` | `currency` | `0.3904` | **`0.4937`** | `0.6352` |
| `P06` | `symbiosis` | `0.4811` | **`0.5371`** | `0.6041` |
| `P02` | `democracy` | `0.4300` | **`0.5462`** | `0.6372` |
| `P11` | `coral reef` | `0.4266` | **`0.5532`** | `0.6382` |
| `P12` | `clockwork` | `0.4997` | **`0.5771`** | `0.6643` |
| `P08` | `camouflage` | `0.5020` | **`0.5798`** | `0.6300` |
| `P03` | `fermentation` | `0.4523` | **`0.5814`** | `0.6766` |
| `P05` | `recursion` | `0.5163` | **`0.5957`** | `0.6750` |
| `P10` | `memory` | `0.4820` | **`0.5958`** | `0.6945` |
| `P01` | `gravity` | `0.4278` | **`0.6119`** | `0.7120` |
| `P04` | `loneliness` | `0.5507` | **`0.6239`** | `0.6887` |
| `P09` | `entropy` | `0.5320` | **`0.6378`** | `0.7063` |

---

### 3. Generation & Evaluation

- **Stimuli & Generation:** All `240` walks (`12 tasks × 4 configs × 5 seeds 42–46`) rendered with the exact Experiment 01 system message, user wrapper, and 200-char title+excerpt format. All 240 responses (including `Moderate`) are generated fresh in one deterministically randomized session (`seed = 2026121604`) on local `qwen_qwen3-4b-instruct-2507` (`temperature = 0.7`, `top_p = 0.95`, `max_tokens = 512`, `seed = walk_seed`, resumable in `experiments/04/responses.jsonl`).
- **Primary Automated Evaluation:** Blinded **reference-anchored `GPT-6.2 Sol`** (`openai/gpt-6.2-sol`, provider `openai`, `reasoning.effort = "low"`, `max_tokens = 1500`, `seed = 42`, strict JSON schema) using the existing 120-response baseline reference pool (`experiments/02/reference_pool.jsonl`).
- **Zero-Cost Mechanistic Diagnostics (local MiniLM):** `min_dist_to_ref_pool`, `mean_dist_to_ref_pool`, `task_cosine_sim`, `anchor_cosine_sim`, `diagnostic_ref_uptake_mean`, and path-averaged $d_{50}$ for all 240 responses.
- **Session Reproducibility Check:** Compare Exp 04 `Moderate` against Exp 01 `Moderate` (under the same `Sol Ref` judge).
- **No modifications** to walk algorithms or Experiments 01–03 artifacts.
