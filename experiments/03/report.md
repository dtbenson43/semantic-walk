# Experiment 03 — Evaluation Method Comparison Report

**Protocol:** [protocol.md](protocol.md) (frozen v1.0, 2026-12-16).
**Assets:** Existing 300 Qwen3-4B responses (`experiments/01/responses.jsonl`), 120 baseline reference responses (`experiments/02/reference_pool.jsonl`), and 60 blinded human ratings (`experiments/01/human_eval_scores.csv` → 120 inferred within-block pairs: `71` strict / `49` ties on `creative_merit`; `76` strict / `44` ties on `originality` and `usefulness`). All uncertainty intervals use **10,000-resample task-level bootstrapping over the 12 tasks**.

---

## 1. Unified Benchmark vs. 60 Human `creative_merit` Ratings

| Method | Category | PairAcc (Strict, 95% Task CI) | Mean Task Kendall $\tau_b$ (95% CI) | Pooled Spearman $\rho$ ($p$, 95% CI) |
|---|---|---:|---:|---:|
| Sol Exp 01 (isolated) | Absolute (baseline) | `0.549` `[0.466, 0.649]` | `+0.080` `[-0.073, +0.258]` | `+0.125` (`0.340`, `[-0.221, +0.432]`) |
| Astra Exp 01 (isolated) | Absolute (baseline) | `0.620` `[0.532, 0.703]` | `+0.245` `[+0.066, +0.420]` | `+0.152` (`0.246`, `[-0.167, +0.423]`) |
| **Sol Exp 02 (Ref abs)** | **Method 1 (Ref abs)** | **`0.627`** `[0.574, 0.678]` | **`+0.261`** `[+0.142, +0.380]` | **`+0.313`** (`0.015`, `[+0.151, +0.442]`) |
| **Astra Exp 02 (Ref abs)** | **Method 1 (Ref abs)** | **`0.634`** `[0.533, 0.750]` | **`+0.290`** `[+0.079, +0.521]` | **`+0.294`** (`0.022`, `[+0.096, +0.490]`) |
| GLM 5.3 Flash (Ref abs) | Method 1 + 3 | `0.458` `[0.349, 0.570]` | `-0.080` `[-0.296, +0.115]` | `+0.058` (`0.657`, `[-0.220, +0.268]`) |
| Sol Pairwise win-rate | Method 2 (Pairwise) | `0.613` `[0.480, 0.746]` | `+0.184` `[-0.019, +0.385]` | `+0.133` (`0.312`, `[-0.092, +0.359]`) |
| GLM Pairwise win-rate | Method 2 + 3 | `0.437` `[0.317, 0.559]` | `-0.090` `[-0.277, +0.096]` | `-0.132` (`0.316`, `[-0.334, +0.090]`) |
| Unweighted avg (Sol+GLM abs) | Method 3 + 4 | `0.542` `[0.431, 0.644]` | `+0.086` `[-0.107, +0.251]` | `+0.184` (`0.159`, `[-0.058, +0.356]`) |
| Bias-corrected avg (Sol+GLM) | Method 4 (LOTO-CV) | `0.542` `[0.431, 0.644]` | `+0.086` `[-0.107, +0.251]` | `+0.121` (`0.358`, `[-0.117, +0.289]`) |
| **LOTO Ridge (Sol+GLM abs)** | **Method 4 (Nested LOTO)** | **`0.690`** `[0.609, 0.771]` | **`+0.328`** `[+0.176, +0.488]` | `+0.234` (`0.072`, `[+0.041, +0.427]`) |
| **LOTO Ridge (sub-scores)** | **Method 4 (Nested LOTO)** | **`0.683`** `[0.598, 0.776]` | `+0.263` `[+0.099, +0.417]` | **`+0.305`** (`0.018`, `[+0.187, +0.404]`) |
| LOTO Ridge (abs+pw+sem) | Method 4 (Nested LOTO) | `0.662` `[0.569, 0.757]` | `+0.237` `[+0.083, +0.388]` | `+0.211` (`0.106`, `[+0.054, +0.397]`) |
| `min_dist_to_ref_pool` | Method 5 (Semantic) | `0.549` `[0.397, 0.727]` | `+0.100` `[-0.138, +0.346]` | `+0.160` (`0.221`, `[-0.140, +0.460]`) |
| `lexical_min_dist_bigram` | Method 5 (Lexical) | `0.549` `[0.411, 0.714]` | `+0.101` `[-0.117, +0.330]` | `+0.217` (`0.097`, `[-0.141, +0.527]`) |

---

## 2. Pairwise Judging Diagnostics & Dimension Breakdown (Method 2)

### Position-Bias Diagnostics (`120` pairs = `240` calls per judge, reference pool included)

| Judge | Dimension | Consistent (`1.00 / 0.00`) | Partial (`0.75 / 0.25`) | Genuine Tie (`0.50`) | Order Reversal (`0.50`) |
|---|---|---:|---:|---:|---:|
| **GPT-6.2 Sol** | `creative_merit` | `95` (`79.2%`) | `0` (`0.0%`) | `0` (`0.0%`) | **`25` (`20.8%`)** |
| **GPT-6.2 Sol** | `originality` | `101` (`84.2%`) | `3` (`2.5%`) | `4` (`3.3%`) | `12` (`10.0%`) |
| **GPT-6.2 Sol** | `usefulness` | `104` (`86.7%`) | `0` (`0.0%`) | `0` (`0.0%`) | `16` (`13.3%`) |
| **GLM 5.3 Flash** | `creative_merit` | `75` (`62.5%`) | `15` (`12.5%`) | `4` (`3.3%`) | **`26` (`21.7%`)** |
| **GLM 5.3 Flash** | `originality` | `80` (`66.7%`) | `17` (`14.2%`) | `10` (`8.3%`) | `13` (`10.8%`) |
| **GLM 5.3 Flash** | `usefulness` | `68` (`56.7%`) | `27` (`22.5%`) | `2` (`1.7%`) | `23` (`19.2%`) |

### Agreement on `originality` and `usefulness` (60 Human Ratings)

| Method | `originality` PairAcc / $\tau_b$ / $\rho$ ($p$) | `usefulness` PairAcc / $\tau_b$ / $\rho$ ($p$) |
|---|---|---|
| Sol Ref abs | `0.664` / `+0.334` / `+0.277` (`0.032`) | `0.507` / `+0.032` / `-0.046` (`0.728`) |
| GLM Ref abs | `0.618` / `+0.232` / `+0.213` (`0.103`) | `0.493` / `-0.031` / `-0.076` (`0.564`) |
| **Sol Pairwise** | **`0.704`** / `+0.333` / **`+0.317` (`0.014`)** | **`0.579`** / **`+0.121`** / `+0.073` (`0.579`) |
| GLM Pairwise | `0.638` / `+0.244` / `+0.257` (`0.047`) | `0.447` / `-0.081` / `-0.013` (`0.922`) |
| `min_dist_to_ref_pool` | `0.553` / `+0.085` / `+0.139` (`0.290`) | `0.539` / `+0.061` / `+0.036` (`0.788`) |

- **Pairwise shone on `originality` and `usefulness` for Sol:** `Sol Pairwise` reached `70.4%` strict pairwise accuracy on `originality` ($\rho = +0.317, p = 0.014$) and was the only LLM setup to meaningfully break above `0.50` on `usefulness` (`0.579`, $\tau_b = +0.121$).
- **On `creative_merit`, `Sol Ref abs` (`0.627`, $\rho = +0.313$) still matched or beat `Sol Pairwise` (`0.613`, $\rho = +0.133$)** at 1/4 the API calls, because `20.8%` order reversals diluted Sol's pairwise signal.

---

## 3. Semantic Metrics & Mechanistic Diagnostics (Method 5, All 300 Responses)

| Condition | `min_dist_to_ref_pool` | `mean_dist_to_ref_pool` | `within_block_mean_dist` | `task_cosine_sim` | `diagnostic_ref_uptake_mean` |
|---|---:|---:|---:|---:|---:|
| `B` (Baseline) | `0.1807` | `0.2810` | `0.3061` | `0.5580` | `—` |
| `R` (Random) | `0.1916` | `0.2864` | `0.2914` | `0.5919` | **`0.0026`** |
| `D` (Distance-matched) | **`0.2223`** | `0.3197` | `0.3113` | `0.5865` | `0.1933` |
| `W` (Ordered walk) | **`0.2142`** | `0.3183` | `0.2932` | `0.5768` | **`0.2082`** |
| `S` (Shuffled walk) | **`0.2257`** | `0.3177` | `0.2875` | `0.5867` | `0.2014` |

**Mechanistic insight:**
- **`diagnostic_ref_uptake_mean` explains why `R` collapsed toward `B`:** Qwen3-4B essentially ignored random unrelated Wikipedia snippets (`0.0026` cosine similarity), keeping `R`'s `min_dist_to_ref_pool` (`0.1916`) close to Baseline `B` (`0.1807`).
- All three anchor-related arms (`D`, `W`, `S`) showed ~80× higher reference uptake (`0.193–0.208`) and shifted responses farther from the nearest baseline trope (`min_dist_to_ref_pool = 0.214–0.226`), matching the `+0.20` `creative_merit` jump over `B` seen across all three reference-anchored judges (`Sol Ref`, `Astra Ref`, and `GLM Ref`).
- As a standalone predictor of human `creative_merit`, `min_dist_to_ref_pool` (`PairAcc = 0.549`, $\rho = +0.160$) and `lexical_min_dist_bigram` ($\rho = +0.217$) are modest positive signals—useful as objective novelty diagnostics, not standalone creativity substitutes.

---

## 4. GLM 5.3 Flash Ref-Anchored Absolute Results (All 300 Responses)

Across all 300 responses, `GLM 5.3 Flash` reproduced the same condition pattern as `Sol Ref` and `Astra Ref` (`W > B`, `W > R`, `W ≈ D`), despite its weak correlation with human `creative_merit` on the 60-item subset:
- Means (`creative_merit`): `B = 2.000`, `R = 1.983`, `D = 2.250`, `W = 2.217`, `S = 2.100`
- Contrasts: `W - D = -0.033` (`[-0.250, +0.200]`), `W - B = +0.217` (`[-0.100, +0.533]`), `W - R = +0.233` (`[+0.017, +0.433]`), `W - S = +0.117` (`[-0.150, +0.350]`).

---

## 5. Recommendations for the Next Walk Experiments

1. **Primary automated evaluator:** Use **reference-anchored absolute scoring with `GPT-6.2 Sol` (`low`)** as the fast, cost-effective primary automated judge (`PairAcc = 0.627`, $\tau_b = +0.261$, $\rho = +0.313, p = 0.015$, healthy score spread, 1/4 the calls of full pairwise).
2. **Do not expand `GLM 5.3 Flash` or Stage 3B full pairwise:** GLM 5.3 Flash showed weak human alignment (`PairAcc = 0.458` abs, `0.437` pw) and high order reversals (`21.7%`); for `Sol`, Stage 3A pairwise excelled specifically on `originality` (`PairAcc = 0.704`) and improved `usefulness` (`0.579`), making it a targeted secondary tool rather than a required full-matrix replacement.
3. **Keep `min_dist_to_ref_pool` and `diagnostic_ref_uptake_mean`** in every future semantic-walk run as zero-cost mechanistic diagnostics alongside human spot-checks (and consider adding a stronger second model family such as Claude Sonnet/Opus if multi-model ensembling is revisited).
4. **Caveats:** Human pairwise preferences were inferred from a single rater's 60 absolute ratings across 12 tasks; LOTO-CV gains (`PairAcc = 0.690` for nested Ridge) are exploratory and require confirmation on an independent human rater and unseen prompts.
