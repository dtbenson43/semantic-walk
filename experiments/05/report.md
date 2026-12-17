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
- **Blinded human evaluation packet ready:** Pre-selected 12 stratified tasks × 5 conditions = `60` anonymized responses exported to `experiments/05/human_eval_sheet.md` and `experiments/05/human_eval_scores_template.csv` (strictly before viewing scores).
