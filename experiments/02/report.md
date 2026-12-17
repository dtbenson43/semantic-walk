# Experiment 02 — Reference-Anchored Evaluation Report

**Purpose:** Exploratory test of our measurement method. We generated 10 independent baseline responses per task (`120` total, seeds `101–110`, identical Qwen3-4B model and sampler settings) and re-evaluated the **exact same 300 blinded Experiment 01 responses** with both **GPT-6.2 Sol (`low`)** and **GPT-6.3 Astra (`high`)**, judging `originality` relative to the 10-response baseline pool and `creative_merit` as reference-relative originality combined with usefulness and coherence (`usefulness`, `coherence`, `adherence` definitions unchanged). All Experiment 01 artifacts were retained untouched.

## Artifacts
- Reference baseline pool (`120/120 ok`, 0 errors): `experiments/02/reference_pool.jsonl`
- Reference-anchored blinded inputs (`300` items): `experiments/02/blinded_eval_ref.jsonl`
- GPT-6.2 Sol (`low`): `experiments/02/scores_sol.jsonl`, `experiments/02/judge_manifest_sol.json`, `experiments/02/summary_sol.json`
- GPT-6.3 Astra (`high`): `experiments/02/scores_astra.jsonl`, `experiments/02/judge_manifest_astra.json`, `experiments/02/summary_astra.json`

---

## 1. Score Distributions (All 300 Responses)

Providing the 10-response baseline pool eliminated Exp 01's ceiling/mid-point clustering at `3` and shifted both judges sharply downward—revealing how often Qwen3-4B repeats its own default tropes—though Astra (`high`) compressed heavily toward the floor (`1`):

| Judge | `creative_merit` (`1 / 2 / 3 / 4 / 5`) | `originality` (`1 / 2 / 3 / 4 / 5`) |
|---|---|---|
| Sol (Exp 01, isolated) | `3 / 15 / 235 / 47 / 0` | `8 / 68 / 166 / 57 / 1` |
| **Sol (Exp 02, ref-anchored)** | `77 / 162 / 53 / 8 / 0` | `141 / 91 / 54 / 8 / 6` |
| Astra (Exp 01, isolated) | `7 / 82 / 186 / 25 / 0` | `29 / 113 / 118 / 38 / 2` |
| **Astra (Exp 02, ref-anchored)** | `155 / 111 / 27 / 6 / 1` | `225 / 44 / 19 / 7 / 5` |

---

## 2. Agreement with Your 60 Blinded Human Ratings

Reference-anchored judging **roughly doubled human–LLM correlation on `creative_merit` for both models**, moving both from non-significant noise to statistically significant positive agreement:

| Dimension | Sol Exp 01 ($\rho$, $p$) | **Sol Exp 02 Ref ($\rho$, $p$)** | Astra Exp 01 ($\rho$, $p$) | **Astra Exp 02 Ref ($\rho$, $p$)** |
|---|---|---|---|---|
| **`creative_merit`** | `+0.125` (`0.340`) | **`+0.313` (`0.015`)** | `+0.152` (`0.246`) | **`+0.294` (`0.022`)** |
| `originality` | `+0.273` (`0.035`) | `+0.277` (`0.032`) | `+0.108` (`0.410`) | `+0.078` (`0.555`) |
| `usefulness` | `-0.090` (`0.494`) | `-0.046` (`0.728`) | `-0.075` (`0.569`) | `-0.118` (`0.370`) |
| `coherence` | `+0.225` (`0.084`) | **`+0.316` (`0.014`)** | `+0.336` (`0.009`) | `+0.275` (`0.034`) |
| `adherence` | `+0.179` (`0.171`) | `+0.126` (`0.338`) | `+0.062` (`0.637`) | `+0.115` (`0.381`) |

*Note on `usefulness`:* Human–LLM correlation on `usefulness` remained near zero (`-0.05` to `-0.12`) across all four judge configurations, indicating that the remaining disagreement between human and LLM scores is driven primarily by how usefulness/playability is judged rather than by baseline-novelty calibration.

---

## 3. Condition Means (`creative_merit` and `originality`, All 300)

| Judge | Metric | `B` | `R` | `D` | `W` | `S` |
|---|---|---:|---:|---:|---:|---:|
| Sol Exp 01 (isolated) | `creative_merit` | **3.183** | 3.017 | 3.117 | 3.067 | 3.050 |
| **Sol Exp 02 (Ref)** | `creative_merit` | 1.833 | 1.900 | **2.050** | 2.033 | **2.050** |
| Astra Exp 01 (isolated) | `creative_merit` | **2.917** | 2.650 | 2.733 | 2.783 | 2.733 |
| **Astra Exp 02 (Ref)** | `creative_merit` | 1.517 | 1.500 | 1.683 | **1.717** | 1.700 |
| Sol Exp 02 (Ref) | `originality` | 1.733 | 1.683 | **1.917** | **1.917** | 1.867 |
| Astra Exp 02 (Ref) | `originality` | 1.283 | 1.333 | 1.450 | 1.483 | **1.500** |

---

## 4. Planned Paired Contrasts on `creative_merit` (All 300, Prompt-Level Bootstrap)

| Contrast | Sol Exp 01 | **Sol Exp 02 (Ref)** | Astra Exp 01 | **Astra Exp 02 (Ref)** |
|---|---|---|---|---|
| **`W - D` (Primary)** | `-0.050` (`[-0.217, +0.083]`) | `-0.017` (`[-0.217, +0.167]`) | `+0.050` (`[-0.117, +0.233]`) | `+0.033` (`[-0.183, +0.217]`) |
| **`W - B`** | `-0.117` (`[-0.267, +0.017]`) | **`+0.200` (`[+0.017, +0.400]`)** | `-0.133` (`[-0.267, +0.033]`) | **`+0.200` (`[+0.017, +0.400]`)** |
| **`W - R`** | `+0.050` (`[-0.050, +0.167]`) | `+0.133` (`[-0.050, +0.333]`) | `+0.133` (`[-0.017, +0.317]`) | **`+0.217` (`[+0.033, +0.417]`)** |
| **`W - S`** | `+0.017` (`[-0.150, +0.183]`) | `-0.017` (`[-0.300, +0.233]`) | `+0.050` (`[-0.167, +0.267]`) | `+0.017` (`[-0.267, +0.267]`) |

### Same-60 Subset Contrasts (`creative_merit`)

| Contrast | Human (60) | Sol Exp 01 | Sol Exp 02 (Ref) | Astra Exp 01 | Astra Exp 02 (Ref) |
|---|---:|---:|---:|---:|---:|
| `W - D` | **`+0.500`** | `-0.083` | `-0.083` | `+0.000` | `-0.083` |
| `W - B` | **`+0.583`** | `+0.083` | `+0.083` | `-0.167` | `+0.083` |
| `W - R` | **`+0.333`** | `+0.000` | `+0.250` | `-0.083` | `+0.083` |
| `W - S` | **`+0.667`** | `-0.083` | `-0.167` | `-0.250` | `-0.333` |

---

## 5. Key Takeaways

1. **Measurement improvement confirmed:** Giving the judge a 10-response baseline reference pool **doubled human–LLM rank correlation on `creative_merit`** for both Sol (`+0.125 → +0.313, p = 0.015`) and Astra (`+0.152 → +0.294, p = 0.022`). Sol (Ref) had a noticeably healthier score spread than Astra (Ref), which floor-compressed (`225/300` originality scores = `1`).
2. **Baseline (`B`) reversal:** In isolated judging (Exp 01), `B` falsely led every arm (`W - B ≈ -0.12`). Once calibrated against 10 baseline samples (Exp 02), `B` dropped to the bottom alongside `R`, and **`W` beat `B` by `+0.200` on both judges (both 95% CIs `[+0.017, +0.400]`, strictly > 0)** and beat `R` by `+0.133` (Sol) / `+0.217` (Astra, 95% CI strictly > 0).
3. **Structured walk (`W`) vs. distant controls (`D`, `S`):** Under both reference-anchored LLM judges, **`W ≈ D ≈ S`** (`W - D = -0.017` Sol / `+0.033` Astra; `W - S = -0.017` Sol / `+0.017` Astra). Per Section 8 of the protocol, this pattern (`W > B, R` and `W ≈ D, S`) suggests that **anchor-related distant references help Qwen3-4B escape its default baseline tropes**, while automated judges still detect no added benefit from the walk path or ordering (in contrast to your 60 human ratings, where `W` beat `D` and `S` primarily on `usefulness`).
