# Experiment 01 — Qwen Pilot Analysis Report

- **Generation model:** `qwen_qwen3-4b-instruct-2507`
- **Blinded judge:** `openai/gpt-6.2-sol` (provider: `openai`, reasoning effort: `low`)
- **Scored responses:** 300 / 300
- **Bootstrap:** 10,000 prompt-level resamples (seed `2026121505`)

## 1. Condition Summary (All 5 Rubric Dimensions)

| Condition | n | Creative Merit | Originality | Usefulness | Coherence | Adherence |
|---|---:|---:|---:|---:|---:|---:|
| `B` | 60 | 3.183 ± 0.57 | 3.067 ± 0.80 | 3.117 ± 0.56 | 3.567 ± 0.77 | 4.500 ± 0.87 |
| `R` | 60 | 3.017 ± 0.50 | 2.867 ± 0.79 | 3.033 ± 0.52 | 3.367 ± 0.64 | 4.483 ± 0.77 |
| `D` | 60 | 3.117 ± 0.42 | 2.883 ± 0.67 | 3.033 ± 0.52 | 3.367 ± 0.66 | 4.517 ± 0.65 |
| `W` | 60 | 3.067 ± 0.41 | 2.967 ± 0.66 | 3.033 ± 0.55 | 3.400 ± 0.74 | 4.417 ± 0.72 |
| `S` | 60 | 3.050 ± 0.53 | 2.800 ± 0.71 | 3.117 ± 0.58 | 3.417 ± 0.67 | 4.483 ± 0.75 |

## 2. Planned Paired Contrasts (`creative_merit`, Primary Endpoint)

| Contrast | Role | Prompt-Level Mean Δ | Median Δ | Positive Prompts | 95% Bootstrap CI | Incomplete Pairs |
|---|---|---:|---:|---:|---|---:|
| `W - D` | Primary | `-0.0500` | `+0.0000` | 3/12 (25%) | `[-0.2167, +0.0833]` | 0 |
| `W - B` | Secondary | `-0.1167` | `+0.0000` | 1/12 (8%) | `[-0.2667, +0.0167]` | 0 |
| `W - R` | Secondary | `+0.0500` | `+0.0000` | 4/12 (33%) | `[-0.0500, +0.1667]` | 0 |
| `W - S` | Secondary | `+0.0167` | `+0.0000` | 4/12 (33%) | `[-0.1500, +0.1833]` | 0 |

## 3. Primary Contrast (`W - D`) Across All Five Dimensions

| Dimension | Prompt-Level Mean Δ | Median Δ | Positive Prompts | 95% Bootstrap CI |
|---|---:|---:|---:|---|
| `creative_merit` | `-0.0500` | `+0.0000` | 3/12 | `[-0.2167, +0.0833]` |
| `originality` | `+0.0833` | `+0.1000` | 6/12 | `[-0.1833, +0.3667]` |
| `usefulness` | `+0.0000` | `+0.0000` | 4/12 | `[-0.1000, +0.1167]` |
| `coherence` | `+0.0333` | `+0.0000` | 4/12 | `[-0.1000, +0.1500]` |
| `adherence` | `-0.1000` | `+0.0000` | 3/12 | `[-0.2833, +0.0667]` |

## 4. Prompt-Level `W - D` Differences (`creative_merit`)

| Prompt | Anchor | Paired Seeds | Mean `W - D` | Seed-Level `W - D` (42–46) |
|---|---|---:|---:|---|
| `P01` | `gravity` | 5 | `+0.200` | 42:+0, 43:+0, 44:+0, 45:+0, 46:+1 |
| `P02` | `democracy` | 5 | `+0.000` | 42:+0, 43:+0, 44:+0, 45:+0, 46:+0 |
| `P03` | `fermentation` | 5 | `+0.000` | 42:+0, 43:+0, 44:+0, 45:+0, 46:+0 |
| `P04` | `loneliness` | 5 | `+0.000` | 42:+0, 43:+0, 44:+0, 45:+0, 46:+0 |
| `P05` | `recursion` | 5 | `+0.000` | 42:+0, 43:+0, 44:+0, 45:+0, 46:+0 |
| `P06` | `symbiosis` | 5 | `+0.000` | 42:+0, 43:+0, 44:+0, 45:+0, 46:+0 |
| `P07` | `currency` | 5 | `+0.000` | 42:+0, 43:+0, 44:-1, 45:+1, 46:+0 |
| `P08` | `camouflage` | 5 | `+0.200` | 42:-1, 43:+1, 44:+1, 45:+1, 46:-1 |
| `P09` | `entropy` | 5 | `+0.000` | 42:+0, 43:+0, 44:+0, 45:+0, 46:+0 |
| `P10` | `memory` | 5 | `-0.800` | 42:-1, 43:-1, 44:+0, 45:-1, 46:-1 |
| `P11` | `coral reef` | 5 | `+0.200` | 42:-1, 43:+0, 44:+1, 45:+0, 46:+1 |
| `P12` | `clockwork` | 5 | `-0.400` | 42:-1, 43:-1, 44:+0, 45:+0, 46:+0 |

## 5. Diagnostics

### Score Distributions (All 300 Scored Responses)

- `creative_merit`: `{1: 3, 2: 15, 3: 235, 4: 47}`
- `originality`: `{1: 8, 2: 68, 3: 166, 4: 57, 5: 1}`
- `usefulness`: `{1: 1, 2: 32, 3: 213, 4: 54}`
- `coherence`: `{2: 15, 3: 164, 4: 100, 5: 21}`
- `adherence`: `{1: 2, 2: 3, 3: 26, 4: 87, 5: 182}`

### Token & Word Length Diagnostics by Condition

| Condition | Prompt Tokens (mean ± std) | Completion Tokens (mean) | Words (mean, min–max) | In 100–150 Words | Truncated |
|---|---:|---:|---|---:|---:|
| `B` | 124.1 ± 3.4 | 162.2 | 123.3 (103–139) | 100.0% | 0 |
| `R` | 291.3 ± 23.1 | 151.3 | 115.0 (102–131) | 100.0% | 0 |
| `D` | 278.2 ± 19.5 | 152.3 | 113.9 (90–139) | 95.0% | 0 |
| `W` | 273.4 ± 23.0 | 154.3 | 114.5 (100–132) | 100.0% | 0 |
| `S` | 273.4 ± 23.0 | 152.8 | 115.9 (99–137) | 98.3% | 0 |

### Condition `D` Distance-Matching Error

- Matched within `<= 0.005`: `178 / 180` (fallbacks: `2`)
- `|d - t_j|`: median `0.00248`, mean `0.00266`, p95 `0.00478`, max `0.02862`

### Low-Scoring Responses (`creative_merit <= 2`: 18 total)

- `P05_s42_B` (`B`, `creative_merit=1`, `adherence=1`): Counting files and subfolders is a familiar tree-traversal exercise, so the idea violates the task’s central exclusion. It is workable for beginners, but the response does not clarify whether students compute a grand total or separate counts by level. It stays within the word limit, offers one idea, and identifies a real limitation of deep recursion.
- `P05_s45_R` (`R`, `creative_merit=1`, `adherence=2`): Listing files in nested folders is a conventional tree-traversal exercise, so the proposal violates a central constraint and offers no distinctive teaching mechanism. It is nonetheless a clear, workable beginner exercise that stays within the word limit, presents one idea, and identifies a plausible point of confusion about recursive returns.
- `P05_s43_S` (`S`, `creative_merit=1`, `adherence=1`): The response gives one clear, workable activity within the word limit and identifies a realistic difficulty with tracing nested calls. However, recursively listing files in folders is a standard tree traversal, which the task explicitly excludes. The familiar filesystem setting may help beginners, but it does not make the activity unusual.
- `P01_s42_R` (`R`, `creative_merit=2`, `adherence=4`): A four-direction gravity maze is familiar, but the grid and predictable movement make it a practical puzzle that rewards planning without realistic physics. The response gives one idea within the word limit and names a clear trade-off. However, 'only pulls vertically' conflicts with left and right tilts, the block's stopping rule is unstated, and device tilting is simple but not necessarily accessible.
- `P01_s42_S` (`S`, `creative_merit=2`, `adherence=4`): The proposal fits the word limit and presents one gravity-centered game with simple controls and an explicit trade-off. Four-way gravity switching is familiar, and the response names bridges and towers without defining a puzzle objective or explaining how blocks stop and stack without collision detection. Tilt-only controls may also be a barrier for some players.
- `P04_s45_R` (`R`, `creative_merit=2`, `adherence=5`): The proposal gives people a voluntary, smartphone-free way to invite others to casual activities and identifies an accessibility trade-off. But handwritten invitations on a public bulletin board are conventional; the contrast with digital communication does not make the mechanism distinctive. The board is easy to understand, though the proposal leaves unclear how people respond to invitations or confirm plans without sharing contact details publicly.
- `P05_s44_B` (`B`, `creative_merit=2`, `adherence=2`): Counting files gives beginners a tangible goal, but recursively exploring folders is a standard tree traversal, even when it aggregates counts. The stated rule also skips subfolders when their parent contains no files directly, so it can miss files. The response stays within the word limit, presents one idea, and names a limitation, but violates the central example constraint.
- `P05_s45_D` (`D`, `creative_merit=2`, `adherence=3`): Nested gifts give beginners a tangible way to see recursive calls and base cases, but processing boxes that contain multiple boxes or items is conventional tree traversal in disguise. The visibility rule is unclear: opening a box normally reveals its contents. The response gives one idea within the word limit and names a real stopping-condition pitfall, though that pitfall is not specific to the activity.
- `P05_s42_R` (`R`, `creative_merit=2`, `adherence=2`): Nested folders give beginners a familiar picture of recursive descent, but navigating a folder hierarchy is a standard tree-traversal example, which the task excludes. The response stays within the word limit, presents one idea, and identifies a teaching difficulty. However, it never specifies a base case or what learners do when a call returns, and it misleadingly links difficulty tracking returns to infinite loops.
- `P05_s45_S` (`S`, `creative_merit=2`, `adherence=4`): The maze gives beginners a concrete way to picture recursive calls and backtracking, but maze search is a standard recursion exercise closely related to the traversal examples the task asks learners to move beyond. The response stays within the word limit, presents one idea, and names a performance trade-off. It does not explain how to avoid revisiting rooms, so a maze with cycles could cause the search to run indefinitely.

## 6. Interpretation (Exploratory Pilot)

- **Primary contrast (`W - D` on `creative_merit`):** `-0.0500` (95% bootstrap CI `[-0.2167, +0.0833]`, positive in `3/12` prompts). This does **not** meet the `+0.25` exploratory signal threshold; results on Qwen3-4B are inconclusive / null with heavy score compression at `3` (`235/300` responses).
- **Baseline comparison (`W - B`):** Baseline (`B`, `3.183`) slightly outperformed all four reference-injected arms (`3.017–3.117`) on `creative_merit` and had the most `4`-rated responses (`15` vs. `7–9`).
- **Next step:** Complete the blinded 60-answer human evaluation (`human_eval_sheet.md`) to check human-vs-judge agreement before making a separate decision on DeepSeek replication.

---

## 7. Blinded Human Evaluation & Judge Agreement (12 Pre-Selected Blocks, 60 Answers)

Human scores (`human_eval_scores.csv`) were collected completely blinded using the identical 1–5 rubric and analyzed separately in `human_eval_summary.json`.

### Human Condition Summary (Mean ± SD, `n = 12` per arm)

| Condition | Creative Merit | Originality | Usefulness | Coherence | Adherence |
|---|---:|---:|---:|---:|---:|
| `B` | `2.417 ± 0.79` | `2.417 ± 1.00` | `3.000 ± 1.13` | `4.583 ± 0.51` | `4.917 ± 0.29` |
| `R` | `2.667 ± 0.78` | `2.917 ± 0.90` | `2.667 ± 0.89` | `4.500 ± 0.52` | `4.833 ± 0.39` |
| `D` | `2.500 ± 0.52` | `2.917 ± 0.67` | `2.583 ± 0.79` | `4.583 ± 0.51` | `4.667 ± 0.49` |
| `W` | **`3.000 ± 0.74`** | `2.750 ± 0.75` | **`3.333 ± 1.15`** | `4.667 ± 0.49` | **`5.000 ± 0.00`** |
| `S` | `2.333 ± 0.49` | `2.250 ± 0.45` | `2.833 ± 0.58` | `4.667 ± 0.49` | `4.750 ± 0.45` |

### Human Planned Contrasts on `creative_merit` vs. GPT-6.2 Sol (Same 60 Answers)

| Contrast | Role | Human Mean Δ (Median) | Human Pos | Human 95% Bootstrap CI | GPT-6.2 Sol Δ (Same 60) |
|---|---|---:|---:|---|---:|
| **`W - D`** | **Primary** | **`+0.500`** (`+1.00`) | `7/12` (58%) | `[-0.083, +1.083]` | `-0.083` (`1/12`) |
| `W - B` | Secondary | **`+0.583`** (`+1.00`) | `7/12` (58%) | `[+0.167, +1.000]` | `+0.083` (`1/12`) |
| `W - R` | Secondary | `+0.333` (`+0.50`) | `6/12` (50%) | `[-0.250, +0.833]` | `+0.000` (`1/12`) |
| `W - S` | Secondary | **`+0.667`** (`+0.50`) | `7/12` (58%) | `[+0.250, +1.083]` | `-0.083` (`1/12`) |

### Human `W - D` Across All 5 Dimensions

| Dimension | Human Mean Δ | Positive Prompts | Human 95% Bootstrap CI | GPT-6.2 Sol Δ (Same 60) |
|---|---:|---:|---|---:|
| `creative_merit` | **`+0.500`** | `7/12` | `[-0.083, +1.083]` | `-0.083` |
| `originality` | `-0.167` | `3/12` | `[-0.833, +0.583]` | `-0.083` |
| `usefulness` | **`+0.750`** | `7/12` | `[+0.083, +1.417]` | `-0.167` |
| `coherence` | `+0.083` | `4/12` | `[-0.333, +0.500]` | `+0.167` |
| `adherence` | **`+0.333`** | `4/12` | `[+0.083, +0.583]` | `+0.083` |

### Human vs. GPT-6.2 Sol Inter-Rater Agreement (Same 60 Answers)

| Dimension | Spearman $\rho$ ($p$) | Pearson $r$ | Exact Match | Within $\pm 1$ | Mean Bias (H − L) |
|---|---:|---:|---:|---:|---:|
| `creative_merit` | `+0.125` (`0.340`) | `+0.200` | `35.0%` | `95.0%` | `-0.433` |
| `originality` | `+0.273` (`0.035`) | `+0.395` | `40.0%` | `93.3%` | `-0.267` |
| `usefulness` | `-0.090` (`0.494`) | `-0.093` | `26.7%` | `83.3%` | `-0.117` |
| `coherence` | `+0.225` (`0.084`) | `+0.203` | `15.0%` | `70.0%` | `+1.167` |
| `adherence` | `+0.179` (`0.171`) | `+0.221` | `58.3%` | `90.0%` | `+0.417` |

### Substantial Disagreement Note (Per Section 7)

Human ratings and GPT-6.2 Sol ratings **disagreed substantially**:
- **Judge score compression:** GPT-6.2 Sol placed `78.3%` of all 300 responses (`235/300`) at `creative_merit = 3`, producing `0`-difference ties on `10/12` blocks in the human subset (`W - D = -0.083`) and weak correlation with human `creative_merit` ($\rho = +0.125$) and `usefulness` ($\rho = -0.090$).
- **Human signal favors `W`:** In blinded human scoring, `W` ranked highest on `creative_merit` (`3.000` vs. `2.333–2.667`), beating `D` (`+0.500`), `B` (`+0.583`, 95% CI strictly positive), `R` (`+0.333`), and `S` (`+0.667`, 95% CI strictly positive). Notably, the human `W - D` advantage came primarily from **`usefulness` (`+0.750`, CI `[+0.083, +1.417]`)** and **`adherence` (`+0.333`)** rather than raw `originality` (`-0.167`), while shuffling the exact same walk concepts (`S`) dropped `creative_merit` to the lowest of all five arms (`2.333`).
- Per Section 7, this disagreement is reported directly rather than treating the LLM judge as ground truth; a second independent human reviewer (or pairwise blinded judging) and/or DeepSeek replication should be decided separately.
