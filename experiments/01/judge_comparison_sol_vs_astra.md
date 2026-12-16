# Experiment 01 — Judge Comparison: GPT-6.2 Sol vs. GPT-6.3 Astra vs. Human

Both LLM judges evaluated the **exact same 300 blinded responses** (`experiments/01/blinded_eval.jsonl`) using the **unchanged rubric and JSON schema** (`seed = 42`, provider pinned to `openai`, `allow_fallbacks = false`). GPT-6.2 Sol's original results (`scores.jsonl`, `summary.json`, `human_eval_summary.json`) are retained unchanged.

| Judge | Model ID | Reasoning Effort | Max Tokens | Scored | Prompt / Comp Tokens | Artifacts |
|---|---|---|---:|---:|---|---|
| **Sol (original)** | `openai/gpt-6.2-sol` | `low` | `1500` | `300 / 300` | `207,002 / 40,221` | `scores.jsonl`, `summary.json` |
| **Astra (follow-up)** | `openai/gpt-6.3-astra` | `high` | `8192` | `300 / 300` | `188,402 / 54,405` | `scores_astra.jsonl`, `summary_astra.json` |

---

## 1. Score Distributions (All 300 Responses)

Astra 6.3 (`high` effort) was stricter by `-0.32` points on `creative_merit` and reduced Sol's heavy compression at `3` (`62.0%` at `3` vs. Sol's `78.3%`), spreading more ratings into `2` (`82` vs. `15`).

| Dimension | GPT-6.2 Sol (`1 / 2 / 3 / 4 / 5`) | GPT-6.3 Astra (`1 / 2 / 3 / 4 / 5`) | Astra − Sol Mean |
|---|---|---|---:|
| `creative_merit` | `3 / 15 / 235 / 47 / 0` | `7 / 82 / 186 / 25 / 0` | `-0.323` |
| `originality` | `8 / 68 / 166 / 57 / 1` | `29 / 113 / 118 / 38 / 2` | `-0.347` |
| `usefulness` | `1 / 32 / 213 / 54 / 0` | `2 / 59 / 203 / 36 / 0` | `-0.157` |
| `coherence` | `0 / 15 / 164 / 100 / 21` | `0 / 31 / 180 / 68 / 21` | `-0.160` |
| `adherence` | `2 / 3 / 26 / 87 / 182` | `5 / 2 / 42 / 95 / 156` | `-0.163` |

---

## 2. Condition Means ± SD (`n = 60` per arm, All 300)

### GPT-6.3 Astra (`high` reasoning)

| Condition | Creative Merit | Originality | Usefulness | Coherence | Adherence |
|---|---:|---:|---:|---:|---:|
| `B` (Baseline) | **`2.917 ± 0.62`** | **`2.783 ± 0.96`** | **`2.967 ± 0.64`** | **`3.383 ± 0.80`** | **`4.383 ± 0.96`** |
| `R` (Random) | `2.650 ± 0.66` | `2.583 ± 0.89` | `2.833 ± 0.56` | `3.217 ± 0.64` | `4.233 ± 0.89` |
| `D` (Distance-matched) | `2.733 ± 0.55` | `2.433 ± 0.85` | `2.933 ± 0.55` | `3.267 ± 0.71` | `4.333 ± 0.80` |
| `W` (Ordered walk) | `2.783 ± 0.64` | `2.600 ± 0.76` | `2.933 ± 0.61` | `3.200 ± 0.75` | `4.333 ± 0.80` |
| `S` (Shuffled walk) | `2.733 ± 0.66` | `2.450 ± 0.79` | `2.883 ± 0.56` | `3.250 ± 0.77` | `4.300 ± 0.87` |

### Planned Contrasts on `creative_merit` (All 300, Prompt-Level Bootstrap)

| Contrast | Role | Astra Mean Δ (Pos, 95% CI) | Sol Mean Δ (Pos, 95% CI) |
|---|---|---|---|
| **`W - D`** | **Primary** | **`+0.0500`** (`4/12`, `[-0.1167, +0.2333]`) | `-0.0500` (`3/12`, `[-0.2167, +0.0833]`) |
| `W - B` | Secondary | `-0.1333` (`1/12`, `[-0.2667, +0.0333]`) | `-0.1167` (`1/12`, `[-0.2667, +0.0167]`) |
| `W - R` | Secondary | `+0.1333` (`6/12`, `[-0.0167, +0.3167]`) | `+0.0500` (`4/12`, `[-0.0500, +0.1667]`) |
| `W - S` | Secondary | `+0.0500` (`5/12`, `[-0.1667, +0.2667]`) | `+0.0167` (`4/12`, `[-0.1500, +0.1833]`) |

### Astra `W - D` Across All 5 Dimensions (All 300)

| Dimension | Mean Δ | Median Δ | Positive Prompts | 95% Bootstrap CI |
|---|---:|---:|---:|---|
| `creative_merit` | `+0.0500` | `+0.000` | `4/12` | `[-0.1167, +0.2333]` |
| `originality` | `+0.1667` | `+0.200` | `7/12` | `[-0.1000, +0.4833]` |
| `usefulness` | `+0.0000` | `+0.000` | `5/12` | `[-0.1500, +0.1333]` |
| `coherence` | `-0.0667` | `-0.100` | `3/12` | `[-0.2167, +0.1000]` |
| `adherence` | `+0.0000` | `+0.100` | `6/12` | `[-0.2000, +0.2000]` |

---

## 3. Inter-Rater Agreement: Human (60) vs. Astra vs. Sol

### Agreement with Human Ratings (Same 60 Responses)

| Dimension | Human vs. Astra ($\rho$, $p$, exact, $\pm 1$, H−A) | Human vs. Sol ($\rho$, $p$, exact, $\pm 1$, H−S) | Astra vs. Sol (all 300, $\rho$) |
|---|---|---|---|
| `creative_merit` | $\rho = +0.152$ (`p=0.246`), `36.7%`, `93.3%`, `-0.100` | $\rho = +0.125$ (`p=0.340`), `35.0%`, `95.0%`, `-0.433` | $\rho = +0.595$ (`p=4.5e-30`) |
| `originality` | $\rho = +0.108$ (`p=0.410`), `33.3%`, `88.3%`, `+0.017` | $\rho = +0.273$ (`p=0.035`), `40.0%`, `93.3%`, `-0.267` | $\rho = +0.805$ (`p=1.6e-69`) |
| `usefulness` | $\rho = -0.075$ (`p=0.569`), `23.3%`, `78.3%`, `+0.017` | $\rho = -0.090$ (`p=0.494`), `26.7%`, `83.3%`, `-0.117` | $\rho = +0.693$ (`p=2.8e-44`) |
| `coherence` | $\rho = +0.336$ (`p=0.009`), `11.7%`, `63.3%`, `+1.300` | $\rho = +0.225$ (`p=0.084`), `15.0%`, `70.0%`, `+1.167` | $\rho = +0.790$ (`p=3.7e-65`) |
| `adherence` | $\rho = +0.062$ (`p=0.637`), `45.0%`, `86.7%`, `+0.567` | $\rho = +0.179$ (`p=0.171`), `58.3%`, `90.0%`, `+0.417` | $\rho = +0.765$ (`p=5.9e-59`) |

### Same-60 Contrasts on `creative_merit`

| Contrast | Human (60) | Astra (same 60) | Sol (same 60) |
|---|---:|---:|---:|
| `W - D` | **`+0.500`** (`7/12`) | `+0.000` (`2/12`) | `-0.083` (`1/12`) |
| `W - B` | **`+0.583`** (`7/12`) | `-0.167` (`1/12`) | `+0.083` (`1/12`) |
| `W - R` | **`+0.333`** (`6/12`) | `-0.083` (`1/12`) | `+0.000` (`1/12`) |
| `W - S` | **`+0.667`** (`6/12`) | `-0.250` (`1/12`) | `-0.083` (`1/12`) |

---

## 4. Synthesis

1. **Astra and Sol agree strongly with each other** ($\rho = 0.60\text{–}0.81$ across all 300 responses), and both rank **Baseline `B` highest** on `creative_merit` (`W - B ≈ -0.12` to `-0.13`, positive in only `1/12` prompts).
2. **Within reference-injected arms, Astra nudges `W` slightly above `D`, `S`, and `R`** (`W - D = +0.050`, `W - R = +0.133`, `W - S = +0.050`; `originality W - D = +0.167`), but every 95% bootstrap CI still straddles zero and stays well below the `+0.25` pilot threshold.
3. **Human vs. LLM disagreement is NOT just Sol's score compression:** Even with Astra 6.3 at `high` reasoning effort and a well-calibrated mean (`H - A = -0.100`), human–Astra correlation remains weak on `creative_merit` ($\rho = +0.152$) and near zero on `usefulness` ($\rho = -0.075$), and Astra does not reproduce the human `W` advantage on the same 60 answers (`W - D = 0.000` vs. human `+0.500`).
