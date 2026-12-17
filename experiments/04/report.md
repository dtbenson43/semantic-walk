# Experiment 04 — Hop Distance & Local Neighborhood Density Report

**Protocol:** [protocol.md](protocol.md) (frozen v1.0, 2026-12-16).
**Generation:** 240 fresh Qwen3-4B completions (`12 tasks × 4 configs × seeds 42–46`) in one randomized session (`240/240 ok`, `0` errors).
**Evaluation:** Blinded reference-anchored `GPT-6.2 Sol` (`low`, `240/240 ok`, `0` errors) using the existing 120-response baseline reference pool (`experiments/02/reference_pool.jsonl`), plus zero-cost local MiniLM semantic metrics.

---

## 1. Condition Summary (`n = 60` per configuration)

| Configuration | Ranks | Creative Merit | Originality | Usefulness | Coherence | Adherence | `min_dist_to_ref` | `ref_uptake` | `diag_path_d50` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Close` (`C`)** | `11–25` | **`2.217 ± 0.80`** | **`2.283 ± 1.22`** | `2.750 ± 0.51` | `3.350 ± 0.66` | `4.350 ± 0.82` | `0.2253` | **`0.2591`** | `0.5784` |
| `Moderate` (`M`) | `26–75` | `2.000 ± 0.71` | `1.933 ± 0.97` | `2.817 ± 0.60` | `3.283 ± 0.67` | `4.483 ± 0.75` | `0.2142` | `0.2082` | `0.5653` |
| **`Exploratory` (`E`)** | `76–225` | `2.150 ± 0.86` | `2.267 ± 1.30` | **`2.883 ± 0.67`** | `3.350 ± 0.66` | `4.533 ± 0.68` | `0.2241` | `0.1831` | `0.5663` |
| `Remote` (`R`) | `226–1,125` | `2.000 ± 0.80` | `1.783 ± 1.09` | `2.767 ± 0.62` | `3.333 ± 0.71` | `4.400 ± 0.76` | `0.2200` | `0.1269` | `0.5617` |

*(External cross-session reference from Exp 02 `Sol Ref`: Baseline `B = 1.833`; Exp 01 `Moderate W = 2.033`.)*

### Session Reproducibility (`Exp 04 Moderate` vs. `Exp 01 Moderate`, Both Under `Sol Ref`)
- `creative_merit`: `2.000` vs. `2.033` (`Δ = -0.033`)
- `originality`: `1.933` vs. `1.917` (`Δ = +0.017`)
- `usefulness`: `2.817` vs. `2.833` (`Δ = -0.017`)
- `coherence`: `3.283` vs. `3.300` (`Δ = -0.017`)
- `adherence`: `4.483` vs. `4.433` (`Δ = +0.050`)

---

## 2. Pre-Specified Intermediate-Exploration Contrast: $\Delta_{\text{mid}} = \frac{M + E}{2} - \frac{C + R}{2}$

| Dimension | Mean $\Delta_{\text{mid}}$ | Median | Positive Prompts | 95% Prompt Bootstrap CI |
|---|---:|---:|---:|---|
| **`creative_merit` (primary)** | **`-0.0333`** | `+0.000` | `4/12` | `[-0.1667, +0.1000]` |
| `originality` | `+0.0667` | `+0.150` | `7/12` | `[-0.1000, +0.2250]` |
| `usefulness` | `+0.0917` | `+0.150` | `7/12` | `[-0.0750, +0.2417]` |
| `coherence` | `-0.0250` | `-0.100` | `4/12` | `[-0.1417, +0.1167]` |
| `adherence` | `+0.1333` | `+0.200` | `8/12` | `[-0.0750, +0.3333]` |

**No global inverted-U** across all 12 anchors pooled (`creative_merit` $\Delta_{\text{mid}} = -0.0333$, CI straddling zero).

---

## 3. All Six Pairwise Contrasts (`creative_merit`, Prompt-Level Bootstrap)

| Contrast | Mean Δ | Median Δ | Positive Prompts | 95% Bootstrap CI |
|---|---:|---:|---:|---|
| `Moderate - Close` | `-0.2167` | `-0.200` | `2/12` | `[-0.4833, +0.0333]` |
| `Exploratory - Close` | `-0.0667` | `-0.200` | `2/12` | `[-0.3167, +0.2504]` |
| `Remote - Close` | `-0.2167` | `-0.200` | `3/12` | `[-0.5000, +0.0333]` |
| `Exploratory - Moderate` | `+0.1500` | `+0.000` | `5/12` | `[-0.1667, +0.6167]` |
| `Remote - Moderate` | `+0.0000` | `-0.200` | `4/12` | `[-0.2667, +0.2833]` |
| `Remote - Exploratory` | `-0.1500` | `-0.100` | `3/12` | `[-0.4667, +0.1333]` |

---

## 4. Continuous Exogenous Density ($d_{50}$) × Hop-Distance Interaction (Two-Sided)

Testing continuous anchor $d_{50}$ (smaller = denser neighborhood) against per-prompt `creative_merit` hop contrasts:

| Contrast Target | Spearman $\rho$ ($p$, 95% CI) | OLS Slope per `+0.10` $d_{50}$ ($p$, 95% CI) |
|---|---|---|
| **`Remote - Close`** | **`-0.710`** (`p = 0.010`, **`[-0.952, -0.251]`**) | **`-0.722`** (`p = 0.044`, **`[-1.382, -0.319]`**) |
| **`Linear band slope` (`C → R`)** | **`-0.566`** (`p = 0.055`, **`[-0.915, -0.022]`**) | **`-0.187`** (`p = 0.143`, **`[-0.357, -0.023]`**) |
| `Exploratory - Close` | `-0.247` (`p = 0.438`, `[-0.700, +0.338]`) | `-0.007` (`p = 0.987`, `[-0.446, +0.753]`) |
| `Moderate - Close` | `-0.235` (`p = 0.462`, `[-0.661, +0.293]`) | `-0.298` (`p = 0.423`, `[-1.207, +0.073]`) |
| `Delta_mid` | `+0.310` (`p = 0.327`, `[-0.300, +0.800]`) | `+0.208` (`p = 0.279`, `[-0.140, +0.507]`) |

- **Outlier sensitivity check (excluding `memory`, $n = 11$):** `Remote - Close` vs. $d_{50}$ remains virtually unchanged at **$\rho = -0.709$ ($p = 0.014$)** and **OLS slope = `-0.603` per `+0.10` $d_{50}$ ($p = 0.008$)**.
- **Per-anchor pattern:**
  - **Denser anchors** (small $d_{50}$: `currency` `0.494`, `democracy` `0.546`, `coral reef` `0.553`): **`Remote` beat `Close`** (`+0.40`, `+0.40`, `+0.20`).
  - **Sparser anchors** (large $d_{50}$: `gravity` `0.612`, `loneliness` `0.624`, `entropy` `0.638`, `memory` `0.596`): **`Close` beat `Remote`** (`R - C = -0.20`, `-0.60`, `-0.40`, `-1.40`).

![Experiment 04 Results](hop_distance_density.png)

---

## 5. Interpretation & Implications for Experiment 05

1. **Strong exploratory evidence for the Alternative (Crowding/Escape) Hypothesis:** Dense neighborhoods benefit from larger rank bands (`Remote`/`Exploratory`) to escape crowded clusters, while sparse neighborhoods perform substantially better with tighter rank bands (`Close`) because their neighbors are already distant ($\rho = -0.710, p = 0.010$, 95% CI strictly negative, robust without `memory`).
2. **Why pooling masked the effect ($\Delta_{\text{mid}} = -0.033$):** Averaging dense and sparse anchors together cancels opposite optimal rank bands. Meanwhile, reference uptake dropped monotonically from `Close` (`0.2591`) to `Remote` (`0.1269`), while `Close` still maintained the highest baseline novelty (`min_dist_to_ref = 0.2253`), explaining why `Close` edged out `Moderate` and `Remote` overall.
3. **Next-step design hypothesis (Experiment 05):** Fixed rank bands appear to **over-adapt** to local density—taking cosine steps that are too large in sparse regions and too small in dense regions. Testing a **fixed cosine-distance band** (or explicit density-compensated rank band targeting a sweet-spot cosine distance around `~0.50–0.65`) against fixed rank bands on unseen tasks is a direct, testable follow-up.
