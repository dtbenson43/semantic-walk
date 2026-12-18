# Experiment 05 — Distance vs. Rank Selection Across Local Density Report

**Protocol:** [protocol.md](protocol.md) (frozen v1.0, 2026-12-16).
**Scale:** 24 completely unseen tasks (`P13–P36`) stratified across 4 exogenous $d_{50}$ density quartiles (`0.450–0.676`) and perfectly balanced across 3 task archetypes (`8` game mechanics, `8` learning activities, `8` civic/physical systems; 2 of each per quartile).
**Execution (`×4` parallel local Qwen3-4B):** `240/240` baseline reference responses (`seeds 101–110`), `240/240` experimental responses (`seeds 42–43`, single randomized session), and `240/240` blinded reference-anchored `GPT-6.2 Sol` (`low`) scores — **zero errors**, **zero walk fallbacks (`0/576` hops)**.

---

## 1. Walk-Geometry Manipulation Check (192 Walks, 576 Hops)

| Condition | Selection | Fallbacks | Mean Hop Dist (± SD) | Final Anchor Dist | Median Rank | Pool Size (min/med/max) | $\rho(d_{50}, \text{hop dist})$ |
|---|---|---:|---:|---:|---:|---|---:|
| `RC` | Ranks `11–25` | `0` | `0.494 ± 0.059` | `0.710` | `18.0` | `14 / 15 / 15` | **`+0.874`** (`p < 1e-7`) |
| `RR` | Ranks `226–1,125` | `0` | `0.686 ± 0.071` | `0.909` | `719.5` | `898 / 900 / 900` | **`+0.438`** (`p = 0.032`) |
| `DC` | Cosine `[0.48, 0.56]` | `0` | `0.527 ± 0.025` | `0.741` | `26.0` | `2 / 28 / 521` | **`+0.066`** (`p = 0.759`) |
| `DR` | Cosine `[0.66, 0.74]` | `0` | `0.710 ± 0.022` | `0.907` | `696.0` | `110 / 893 / 7,565` | **`+0.204`** (`p = 0.338`) |

The geometric manipulation worked cleanly: rank selection strongly coupled hop cosine distance to anchor density $d_{50}$, while distance selection flattened it and cut hop-distance SD by 2.4–3.2×.

---

## 2. Primary Analysis: Density Interaction Under Rank vs. Distance (`creative_merit`, 24 Unseen Tasks)

| Estimate | Slope per `+0.10` $d_{50}$ ($p$, 95% Task Bootstrap CI) | Spearman $\rho$ ($p$, 95% CI) |
|---|---|---|
| **Rank interaction (`RR − RC`)** | **`+0.019`** (`p = 0.880`, `[-0.243, +0.263]`) | **`+0.042`** (`p = 0.844`, `[-0.395, +0.463]`) |
| **Distance interaction (`DR − DC`)** | **`+0.074`** (`p = 0.738`, `[-0.383, +0.599]`) | **`+0.071`** (`p = 0.741`, `[-0.399, +0.524]`) |
| **Paired slope diff $\Delta\beta = \beta_{\text{dist}} - \beta_{\text{rank}}$** | **`+0.055`** (`p = 0.841`, `[-0.464, +0.696]`) | — |
| **Magnitude reduction $|\beta_{\text{rank}}| - |\beta_{\text{dist}}|$** | `-0.055` (`[-0.520, +0.193]`) | Meets ≥50% criterion: **No** |

### By Density Quartile (Mean `creative_merit`)

| Quartile (Mean $d_{50}$) | `B` | `RC` | `RR` | `DC` | `DR` | `RR − RC` | `DR − DC` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q1` (`0.478`, densest) | `1.333` | `1.667` | `1.333` | `1.917` | `1.500` | `-0.333` | `-0.417` |
| `Q2` (`0.544`) | `1.250` | `1.667` | `1.417` | `1.500` | `1.250` | `-0.250` | `-0.250` |
| `Q3` (`0.594`) | `1.333` | `1.917` | `1.417` | `1.500` | `1.750` | `-0.500` | `+0.250` |
| `Q4` (`0.642`, sparsest) | `1.500` | `1.833` | `1.583` | `1.583` | `1.167` | `-0.250` | `-0.417` |

**Result on primary hypothesis (Outcome Pattern #3):** Experiment 04's negative density interaction ($\rho = -0.710$ on 12 pilot anchors) **did not replicate** on 24 unseen, task-type-balanced tasks ($\beta_{\text{rank}} = +0.019$, $\rho = +0.042, p = 0.844$). Across every density quartile from `Q1` to `Q4`, `Rank Close (RC)` outperformed `Rank Remote (RR)` uniformly (`-0.250` to `-0.500`), leaving no negative rank slope to attenuate.

![Experiment 05 Results](distance_vs_rank_density.png)

---

## 3. Secondary Findings: Condition Means, Contrasts & Mechanistic Diagnostics (`n = 48` per arm)

| Condition | Creative Merit | Originality | Usefulness | Coherence | Adherence | `min_dist_to_ref` | `ref_uptake` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B` (Baseline) | `1.354 ± 0.53` | `1.250 ± 0.48` | `2.667 ± 0.66` | `3.229 ± 0.63` | `4.229 ± 0.88` | `0.1134` | `—` |
| **`RC` (Ranks 11–25)** | **`1.771 ± 0.59`** | **`1.625 ± 0.91`** | `2.438 ± 0.65` | `3.021 ± 0.67` | `4.146 ± 0.85` | **`0.1531`** | **`0.2304`** |
| `RR` (Ranks 226–1,125) | `1.438 ± 0.58` | `1.292 ± 0.54` | `2.542 ± 0.65` | `3.042 ± 0.71` | `4.188 ± 0.98` | `0.1345` | `0.0879` |
| **`DC` (Dist 0.48–0.56)** | **`1.625 ± 0.61`** | **`1.542 ± 0.74`** | `2.542 ± 0.54` | `3.104 ± 0.63` | `4.146 ± 0.80` | `0.1395` | `0.1782` |
| `DR` (Dist 0.66–0.74) | `1.417 ± 0.58` | `1.396 ± 0.71` | `2.625 ± 0.61` | `3.188 ± 0.70` | `4.271 ± 0.79` | `0.1369` | `0.1046` |

### Key Paired Contrasts (`creative_merit`, 24-Task Bootstrap 95% CIs)

| Contrast | Mean Δ | Median Δ | Positive Tasks | 95% Bootstrap CI |
|---|---:|---:|---:|---|
| **`RC − B`** | **`+0.4167`** | `+0.500` | **`18/24`** (75%) | **`[+0.2500, +0.5625]`** |
| **`RC − RR`** | **`+0.3333`** | `+0.500` | **`14/24`** (58%) | **`[+0.1875, +0.4792]`** |
| **`DC − B`** | **`+0.2708`** | `+0.250` | `12/24` (50%) | **`[+0.0625, +0.4792]`** |
| `DC − DR` | `+0.2083` | `+0.250` | `12/24` (50%) | `[-0.0417, +0.4583]` |
| `RC − DC` | `+0.1458` | `+0.000` | `11/24` (46%) | `[-0.0625, +0.3750]` |
| `RR − B` | `+0.0833` | `+0.000` | `8/24` (33%) | `[-0.0833, +0.2500]` |
| `DR − B` | `+0.0625` | `+0.000` | `7/24` (29%) | `[-0.1458, +0.2917]` |

### Trade-Offs & Mechanistic Summary
- **Close walks generalize strongly to 24 unseen tasks:** `Rank Close (11–25)` beat in-session Baseline `B` by **`+0.417`** (`18/24` tasks, CI strictly > `+0.25`) and beat `Rank Remote` by **`+0.333`** (`14/24` tasks, CI strictly > `0`), consistently across all 3 task archetypes (`civic_physical_system`: `RC = 1.875`, `learning_activity`: `1.750`, `game_mechanic`: `1.688`).
- **Transparent usefulness/coherence trade-off (Sol Ref):** `RC`'s `creative_merit` gain (`+0.417`) and `originality` gain (`+0.375`, CI `[+0.167, +0.604]`) came with lower Sol-rated `usefulness` (`-0.229`, CI `[-0.417, -0.042]`) and `coherence` (`-0.208`, CI `[-0.417, +0.000]`). `DC` showed a milder trade-off (`usefulness -0.125`, `coherence -0.125`, both CIs straddling 0).
- **Why Close beat Remote:** `RC` achieved both the highest reference uptake (`0.2304`, vs. `0.0879` for `RR`) and the highest baseline novelty (`min_dist_to_ref = 0.1531` vs. `0.1134` for `B`). Distant hops (`RR`, `DR`) were largely ignored by Qwen3-4B.
- **Blinded human evaluation completed:** Pre-selected 12 stratified tasks × 5 conditions = `60` anonymized responses scored in [human_eval_scores.csv](human_eval_scores.csv) and analyzed separately in [human_eval_summary.json](human_eval_summary.json) (Section 4 below).

---

## 4. Blinded Human Evaluation (`n = 60`, 12 Stratified Tasks — Kept Separate from Automated Scores)

All 60 pre-selected blinded responses (3 tasks per density quartile × 1 per task archetype per quartile × 5 randomized conditions) were scored without access to conditions, anchors, Sol scores, or the 10-response baseline reference pool.

### 4.1 Condition Means (Human vs. Matched Sol Ref on Identical 60 Items, `n = 12` per arm)

| Condition | Human `creative_merit` | Human `originality` | Human `usefulness` | Human `coherence` | Human `adherence` | Sol Ref `creative_merit` | Sol Ref `originality` | Sol Ref `usefulness` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DC` (Dist 0.48–0.56)** | **`2.417`** | **`2.417`** | **`2.833`** | **`4.917`** | **`5.000`** | `1.417` | `1.417` | `2.583` |
| **`RC` (Ranks 11–25)** | **`2.333`** | `2.167` | `2.583` | `4.750` | **`5.000`** | **`1.833`** | **`2.000`** | `2.250` |
| `B` (Baseline) | `2.250` | `2.083` | `2.417` | `4.833` | **`5.000`** | `1.250` | `1.083` | `2.667` |
| `RR` (Ranks 226–1,125) | `2.250` | `2.083` | `2.583` | `4.833` | `4.667` | `1.250` | `1.250` | `2.250` |
| `DR` (Dist 0.66–0.74) | `2.000` | `1.750` | `2.333` | `4.667` | `4.750` | `1.333` | `1.250` | **`2.750`** |

- **Human score distributions (`n = 60`):** `creative_merit` `{1: 1, 2: 43, 3: 16}` (`mean = 2.250`), `originality` `{1: 6, 2: 42, 3: 12}` (`2.100`), `usefulness` `{1: 2, 2: 24, 3: 33, 4: 1}` (`2.550`), `coherence` `{4: 12, 5: 48}` (`4.800`), `adherence` `{3: 3, 4: 1, 5: 56}` (`4.883`).

### 4.2 Human vs. Sol Ref Paired Contrasts (12-Task Bootstrap 95% CIs)

| Contrast | Dimension | Human Mean Δ (Pos/12, 95% CI) | Sol Ref Same-60 Δ (Pos/12, 95% CI) |
|---|---|---|---|
| **`Close − Remote`** (`(RC+DC)/2 − (RR+DR)/2`) | `creative_merit` | **`+0.250`** (`5/12`, `[+0.000, +0.500]`) | **`+0.333`** (`8/12`, `[+0.042, +0.583]`) |
| **`Close − Remote`** | `originality` | **`+0.375`** (`7/12`, **`[+0.083, +0.667]`**) | **`+0.458`** (`9/12`, **`[+0.250, +0.708]`**) |
| **`Close − Remote`** | `usefulness` | `+0.250` (`7/12`, `[-0.125, +0.583]`) | `-0.083` (`2/12`, `[-0.250, +0.125]`) |
| **`DC − DR`** | `creative_merit` | **`+0.417`** (`5/12`, **`[+0.167, +0.667]`**) | `+0.083` (`4/12`, `[-0.333, +0.500]`) |
| `DC − B` | `creative_merit` | `+0.167` (`5/12`, `[-0.333, +0.583]`) | `+0.167` (`3/12`, `[-0.167, +0.500]`) |
| `DC − B` | `originality` | `+0.333` (`5/12`, `[-0.167, +0.833]`) | `+0.333` (`4/12`, `[-0.083, +0.750]`) |
| `DC − B` | `usefulness` | **`+0.417`** (`5/12`, `[+0.000, +0.833]`) | `-0.083` (`1/12`, `[-0.333, +0.167]`) |
| `RC − B` | `creative_merit` | `+0.083` (`4/12`, `[-0.333, +0.500]`) | **`+0.583`** (`7/12`, **`[+0.167, +1.000]`**) |
| `RC − B` | `usefulness` | `+0.167` (`6/12`, `[-0.333, +0.667]`) | **`-0.417`** (`0/12`, **`[-0.667, -0.167]`**) |
| `RC − RR` | `creative_merit` | `+0.083` (`4/12`, `[-0.333, +0.500]`) | **`+0.583`** (`7/12`, **`[+0.167, +1.000]`**) |
| `DR − B` | `creative_merit` | `-0.250` (`0/12`, `[-0.500, +0.000]`) | `+0.083` (`3/12`, `[-0.250, +0.417]`) |

### 4.3 Density Interaction Check on the 12 Human Tasks

- **Human `RR − RC` vs. $d_{50}$:** $\beta = +0.107$ per `+0.10` $d_{50}$, $\rho = +0.115$ (`p = 0.721`). **Confirms that Experiment 04's negative density interaction did not replicate.**
- **Human `DR − DC` vs. $d_{50}$:** $\beta = -0.143$, $\rho = -0.269$ (`p = 0.397`), paired $\Delta\beta = -0.250$ (`95% CI [-1.826, +0.821]`). Notice that in the sparsest quartile (`Q4`), `DC` scored `3.000` (`3/3` rated `3`), vs. `DR = 2.000` (`0/3`).

### 4.4 Human vs. Sol Ref Agreement & Construct Divergence (Exp 05 & Pooled Exp 01 + 05)

| Dimension | Exp 05 PairAcc (95% CI) | Exp 05 $\rho$ ($p$) | Exp 05 QWK | **Pooled Exp 01+05 (`n=120`, 24 tasks) PairAcc (95% CI)** | **Pooled $\rho$ ($p$)** |
|---|---|---|---:|---|---|
| **`originality`** | **`0.684`** `[0.523, 0.836]` | **`+0.372`** (`0.0034`) | `+0.208` | **`0.673`** `[0.589, 0.759]` | **`+0.391`** (`< 0.0001`) |
| **`coherence`** | **`0.696`** `[0.550, 0.857]` | **`+0.381`** (`0.0026`) | `+0.071` | **`0.628`** `[0.536, 0.717]` | **`+0.299`** (`0.0009`) |
| **`adherence`** | **`0.893`** `[0.750, 1.000]` | **`+0.359`** (`0.0048`) | `+0.335` | **`0.660`** `[0.537, 0.787]` | **`+0.211`** (`0.0207`) |
| `creative_merit` | `0.585` `[0.445, 0.717]` | `+0.043` (`0.7444`) | `+0.020` | **`0.609`** `[0.539, 0.673]` | **`+0.267`** (`0.0032`) |
| **`usefulness`** | `0.507` `[0.391, 0.615]` | `-0.015` (`0.9099`) | `-0.022` | **`0.507`** `[0.433, 0.574]` | **`+0.006`** (`0.9504`) |

**Key diagnostic findings from human evaluation:**
1. **Substantive agreement on both main conclusions:** Blinded human scores independently confirm that (a) **Experiment 04's negative density interaction did not replicate** (`RR − RC` slope `+0.107`, $\rho = +0.115$), and (b) **Close walks beat Remote walks** (`Close − Remote` = `+0.250` on `creative_merit`, `+0.375` CI `[+0.083, +0.667]` on `originality`, `+0.250` on `usefulness`). Notably, the human preferred **`DC` (Distance Close `[0.48, 0.56]`)** across all five dimensions (`creative_merit 2.417`, `originality 2.417`, `usefulness 2.833`) with **no usefulness penalty** (`DC − B = +0.417`, `RC − B = +0.167`), whereas `DR` was dead last (`2.000`, `0/12` positive vs. `B`).
2. **Critical judge construct divergence on `usefulness` and `creative_merit`:** Across **120 responses and 24 tasks (Exp 01 + Exp 05 pooled)**, `Sol Ref` tracks human **`originality`** (`PairAcc = 0.673`, $\rho = +0.391, p < 10^{-4}$), **`coherence`** (`0.628`, $\rho = +0.299$), and **`adherence`** (`0.660`, $\rho = +0.211$) reliably, yet has **zero agreement with human `usefulness`** (`PairAcc = 0.507` in both Exp 01 and Exp 05; pooled $\rho = +0.006, p = 0.950$). Moreover, within-rater correlations reveal why `creative_merit` diverged in Exp 05 (`ρ = +0.043`):
   - **Human `creative_merit`** balanced **`originality`** ($\rho = +0.583$) and **`usefulness`** ($\rho = +0.501$) almost equally.
   - **Sol Ref `creative_merit`** tracked **`originality`** ($\rho = +0.674, r = +0.722$) with **virtually zero weight on `usefulness`** ($\rho = +0.050$).
   - Consequently, Sol Ref's reported usefulness penalty for `RC` (`-0.417` on the 60-item subset) was **not confirmed by the human** (`+0.167` for `RC − B`, `+0.417` for `DC − B`), and Sol's much larger `RC − B` `creative_merit` boost (`+0.583` vs. Human `+0.083`) partly reflects Sol penalizing baseline repetition against the 10-response pool (`B = 1.250`) that the human did not see.
3. **Model ceiling note:** Across 60 human ratings on these 12 unseen tasks, Qwen3-4B received **zero `4`s or `5`s** on `creative_merit` or `originality` (`43/60` scored `2`, `16/60` scored `3`), indicating strong fluency/adherence (`4.80` / `4.88`) but a relatively narrow originality ceiling at the 4B scale.
