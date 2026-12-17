# Semantic Walks (Dreaming)

## Experiment 05 — Distance vs. Rank Selection Across Local Density

**Status:** Frozen protocol, version 1.0 (2026-12-16). Pre-generation audit required before running any LLM calls.

---

### 1. Research Question & Hypotheses

Experiment 04 found a strong negative interaction between exogenous anchor density $d_{50}$ and hop rank band on reference-anchored `creative_merit`: `Remote - Close` correlated with $d_{50}$ at $\rho = -0.710$ ($p = 0.010$, 95% CI `[-0.952, -0.251]`). Dense anchors benefited from `Remote` (`226–1,125`), while sparse anchors benefited from `Close` (`11–25`).

**Mechanistic test:** Rank-based selection may over-adapt to local density—taking short cosine hops in dense clusters and long cosine hops in sparse neighborhoods. Keeping the 3-hop walk length, generator, prompt wrapper, reference formatting, and evaluation method identical, we change **only** how neighbors are selected (fixed rank vs. fixed cosine distance):

| Code | Condition | Neighbor Selection (3 hops, no revisits) |
|---|---|---|
| `B` | Baseline | No dreaming (`None provided.`) |
| `RC` | Rank close | Ranks `11–25` (fixed rank boundaries before excluding visited) |
| `RR` | Rank remote | Ranks `226–1,125` (fixed rank boundaries before excluding visited) |
| `DC` | Distance close | Cosine distance `[0.48, 0.56]` |
| `DR` | Distance remote | Cosine distance `[0.66, 0.74]` |

**Deterministic fallback rule for distance-based hops (`DC`, `DR`):**
Exclude previously visited articles (including anchor and current article) without shifting band edges. If `[lo, hi]` contains zero eligible unvisited candidates, symmetrically widen half-width by `+0.02`, then `+0.04`, then `+0.08`; if still empty, select the unvisited article closest to the band midpoint `(lo + hi) / 2` (ties broken by smallest corpus index). Audit all 192 planned walks before generation and log every fallback and candidate pool size.

**Methodological qualification (candidate pool size):** Fixed-distance selection changes the size of the eligible candidate pool across density—sometimes dramatically (e.g., `~100+` candidates in dense clusters vs. `~7–15` in sparse regions for `[0.48, 0.56]`). Consequently, an attenuation of the density interaction under distance-based selection supports the cosine-distance explanation, but does not by itself isolate cosine distance from candidate-pool-size / sampling-entropy effects. Candidate pool sizes are logged on every hop as an explicit diagnostic.

---

### 2. Unseen Tasks Balanced Across Density Quartiles & Task Types

We introduce **24 unseen conceptual Wikipedia anchors (`P13–P36`)** spanning $d_{50} \in [0.4496, 0.6757]$ in four quartiles (6 anchors per quartile, zero overlap with Experiments 01–04). To prevent task-type confounding across density, **every density quartile contains exactly 2 `game_mechanic`, 2 `learning_activity`, and 2 `civic_physical_system` tasks** (8 of each archetype overall).

- **Experimental workload:** `24 tasks × 5 conditions × 2 seeds (42, 43) = 240` Qwen3-4B completions in one deterministically randomized session.
- **Independent baseline reference pools:** `24 tasks × 10 seeds (101–110) = 240` Qwen3-4B baseline completions, preserving exact evaluation parity with Experiments 02–04.
- **Automated evaluation:** Blinded reference-anchored **`GPT-6.2 Sol` (`low`)** over all `240` experimental responses (`openai`, `max_tokens=1500`, `seed=42`, strict JSON schema), plus zero-cost local MiniLM diagnostics (`min_dist_to_ref_pool`, `diagnostic_ref_uptake_mean`, realized hop distances, realized ranks, and pool sizes).
- **Pre-selected human evaluation packet:** Before viewing any model responses or Sol scores, deterministically pre-select 12 tasks (3 per density quartile, 1 of each task archetype per quartile) × 1 pre-selected seed (`42` or `43`) × 5 conditions = **60 anonymized responses** for future blinded human evaluation.

---

### 3. Primary Statistical Analysis & Prespecified Meaningful Attenuation

All primary analyses aggregate first to the **24 independent task means** (averaging the 2 seeds per task) with **10,000-resample 24-task bootstrap 95% CIs**.

For each task $i \in \{1, \dots, 24\}$ on reference-anchored `creative_merit`:
- $y^{\text{rank}}_i = \overline{\text{RR}}_i - \overline{\text{RC}}_i$
- $y^{\text{dist}}_i = \overline{\text{DR}}_i - \overline{\text{DC}}_i$
- $\Delta_{\text{int}, i} = y^{\text{dist}}_i - y^{\text{rank}}_i$

1. **Replication of Experiment 04:** Estimate $\beta_{\text{rank}}$ (OLS slope of $y^{\text{rank}}_i$ per `+0.10` anchor $d_{50}$) and Spearman $\rho_{\text{rank}}$ with 95% bootstrap CIs.
2. **Primary Test (Paired Slope Difference):** Estimate $\Delta\beta = \beta_{\text{dist}} - \beta_{\text{rank}}$ (equivalently the OLS slope of $\Delta_{\text{int}, i}$ per `+0.10` $d_{50}$) with its 95% bootstrap CI, alongside absolute magnitude attenuation $|\beta_{\text{rank}}| - |\beta_{\text{dist}}|$ and relative attenuation $1 - \beta_{\text{dist}} / \beta_{\text{rank}}$.
3. **Prespecified criteria for meaningful attenuation (exploratory benchmark, not binary pass/fail):**
   - Experiment 04's negative rank interaction replicates on the 24 unseen tasks ($\beta_{\text{rank}} < 0$), **and**
   - The paired slope difference $\Delta\beta = \beta_{\text{dist}} - \beta_{\text{rank}} > 0$ with its 95% bootstrap CI excluding (or predominantly above) zero, **and**
   - Distance-based selection reduces the interaction slope magnitude by at least **50%** ($|\beta_{\text{dist}}| \le 0.5\,|\beta_{\text{rank}}|$).
4. **Secondary analyses:** All 4 walk arms vs. in-session Baseline `B` (`RC - B`, `RR - B`, `DC - B`, `DR - B`), overall Distance vs. Rank (`(DC + DR)/2 - (RC + RR)/2`), walk-geometry manipulation check (realized hop distance, realized rank, and candidate pool size vs. $d_{50}$), and MiniLM novelty/uptake diagnostics.
