# Semantic Walks (Dreaming)

## Experiment 06 — Semantic Arithmetic in MiniLM Embedding Space

**Status:** Frozen protocol, version 1.1 (2026-12-17). Zero vector/retrieval peeking prior to freeze.

---

### 1. Research Question & Scope

Does the 384-dimensional `all-MiniLM-L6-v2` Simple English Wikipedia embedding space encode abstract conceptual relationships as transferable linear directions—and can combining multiple directions synthesize novel, coherent "dream" coordinates that retrieve concepts none of the constituent concepts alone would surface?

**Strict zero-LLM boundary:** Experiment 06 is **100% local and geometric**, using only the normalized corpus matrix (`data/processed/embeddings.npy`, 224,482 articles, 384-dim `float32`), NumPy/SciPy, and our validated local MiniLM endpoint (`text-embedding-all-minilm-l6-v2@f16`, 256-token truncation). No generative LLM calls, no API credits, and no human grading are used in Experiment 06.

---

### 2. Three Embedding Representations Compared

Because 256-token Wikipedia article openings may contain incidental encyclopedic context that obscures linear arithmetic, we compute every direction vector and evaluate all retrieval stages across **three representations** (always querying from stored corpus article anchors against the 224,482 stored corpus article vectors):

| Code | Representation | Source | Purpose |
|---|---|---|---|
| `article` *(primary)* | Stored Simple Wikipedia article vector | `data/processed/embeddings.npy` | Rich contextual relationships, natively on the corpus manifold |
| `title` *(ablation 1)* | Locally embedded article title | Local MiniLM (`title`) | Minimal lexical/conceptual representation |
| `phrase` *(ablation 2)* | Locally embedded short descriptive phrase | Local MiniLM (`phrase`) | Explicit, disambiguated conceptual representation |

---

### 3. Conceptual Axes, Positive Controls & Cross-Domain Pairs (8 Axes × 12 Pairs = 96 Pairs)

Every axis contains **12 verified non-disambiguation Simple English Wikipedia article pairs** stratified into **4 distinct domains × 3 pairs per domain**, enabling both **Leave-One-Pair-Out (LOPO)** and **Leave-One-Domain-Out (LODO)** cross-validation:

| Axis | Direction | Role | Domains (3 pairs each) |
|---|---|---|---|
| `D1` | Individual → Collective | Conceptual | `nature_cosmos`, `biology`, `music_arts`, `objects_built` |
| `D2` | Static → Dynamic | Conceptual | `visual_arts`, `earth_physics`, `human_life`, `plans_execution` |
| `D3` | Centralized → Distributed | Conceptual | `computing_info`, `media_knowledge`, `governance_structure`, `economy_infrastructure` |
| `D4` | Natural → Artificial | Conceptual | `locomotion_machines`, `materials`, `landscape_environment`, `anatomy_sensing` |
| `D5` | Concrete → Abstract | Conceptual | `economics_finance`, `science_measurement`, `knowledge_language`, `society_institutions` |
| `D6` | Competition → Cooperation | Conceptual | `interpersonal_social`, `geopolitics_diplomacy`, `economy_law`, `biology_games` |
| `D7` | Country → Capital | Positive Control 1 | `europe`, `asia`, `americas`, `africa_oceania` |
| `D8` | Field → Practitioner | Positive Control 2 | `natural_science`, `formal_social`, `applied_profession`, `arts_media` |

*Corpus audit notes (documented pre-freeze):*
- `D3` omits `Monarchy → Democracy` and uses pairs isolating structural centralization vs. distribution (`Mainframe computer → Distributed computing`, `Unitary state → Federation`, `Command economy → Market economy`, `Central bank → Cryptocurrency`, etc.).
- `D8` uses `Field → Practitioner` (mixing regular and suppletive pairs such as `Medicine → Doctor`, `Cooking → Chef`, `Law → Lawyer`) instead of `Animal → Offspring`, because Simple English Wikipedia lacks standalone non-disambiguation articles for `Foal`, `Puppy`, `Kitten`, `Lamb`, `Piglet`, `Chick`, `Duckling`, `Gosling`, `Fawn`, `Calf`, `Colt`, and `Joey`.
- All 96 pairs, exact corpus IDs, domain tags, and short phrases are frozen in `experiments/06/pairs.json`.

**Direction estimators (with frozen sign resolution):**
- **Primary (`mean_unit_diff`):** $\mathbf{v}_d = \operatorname{normalize}\!\left(\frac{1}{K}\sum_{i=1}^K \operatorname{normalize}(\mathbf{b}_i - \mathbf{a}_i)\right)$
- **Raw centroid ablation (`raw_centroid`):** $\operatorname{normalize}\!\left(\frac{1}{K}\sum_{i=1}^K (\mathbf{b}_i - \mathbf{a}_i)\right)$
- **PCA-1 ablation (`pca1`):** Top right singular vector $\mathbf{v}_{\text{pca1}}$ of the uncentered difference matrix $D \in \mathbb{R}^{K \times 384}$ (rows $\mathbf{b}_i - \mathbf{a}_i$). **Arbitrary sign resolution:** orient $\mathbf{v}_{\text{pca1}}$ so that $\mathbf{v}_{\text{pca1}}^\top \bar{\mathbf{d}} \ge 0$ where $\bar{\mathbf{d}} = \frac{1}{K}\sum_{i=1}^K (\mathbf{b}_i - \mathbf{a}_i)$ (if exact zero, orient so the first nonzero coordinate is positive).
- **Target-pole-only ablation (`target_pole_only`):** $\mathbf{v}_d^{+} = \operatorname{normalize}\!\left(\frac{1}{K}\sum_{i=1}^K \mathbf{b}_i\right)$ (and $\mathbf{v}_d^{-}$ in reverse), testing whether subtracting $\mathbf{a}_i$ outperforms simple topic blending toward the target pole.

---

### 4. Four Local Validation Stages

#### Stage 6A — Geometry, Consistency & Exact Sign-Flip Null
1. **Within-axis directional consistency:** For each axis $d$, compute LOPO alignment $\bar{c}_d = \frac{1}{K}\sum_{i=1}^K \cos(\mathbf{u}_i, \mathbf{v}_d^{(-i)})$ where $\mathbf{u}_i = \operatorname{normalize}(\mathbf{b}_i - \mathbf{a}_i)$, plus LODO alignment $\bar{c}_d^{\text{LODO}}$ (each pair against the direction trained on the other 3 domains).
2. **Exact sign-flip null (correcting the raw-centroid permutation trap):** Because $\sum_i (\mathbf{b}_{\pi(i)} - \mathbf{a}_i) \equiv \sum_i (\mathbf{b}_i - \mathbf{a}_i)$ identically for raw centroids, we test directional consistency against the **exact enumeration of all $2^{12} = 4,096$ random sign flips** $s_i \in \{-1, +1\}$ applied to each pair difference $s_i \mathbf{u}_i$, alongside a corpus-matched random-pair-difference baseline (`500` sets of 12 random pairs).
3. **Between-axis geometry:** Compute the $8 \times 8$ cosine similarity matrix across $\mathbf{v}_1 \dots \mathbf{v}_8$, cross-representation alignment (`article` vs. `title` vs. `phrase`), and effective rank of `D1–D6`.

#### Stage 6B — Held-Out Relational Retrieval (Leak-Free Nested LOPO & LODO, Forward & Reverse)
For each outer held-out pair $i$ (in **LOPO**: outer training set $\mathcal{T}_i$ = remaining 11 pairs of axis $d$) or outer held-out domain $M$ (in **LODO**: outer training set $\mathcal{T}_M$ = remaining 9 pairs from the other 3 domains of axis $d$):
- **Leak-free nested $\alpha$ selection:** Using **only** the outer training set $\mathcal{T}$, compute inner leave-one-pair-out direction vectors $\mathbf{v}_{d,\text{inner}}^{(-j)}$ for every $j \in \mathcal{T}$ (never using any outer held-out pair!). Evaluate every $\alpha \in \{0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0\}$ on forward + reverse retrieval over $j \in \mathcal{T}$ and choose $\alpha^*$ maximizing training-fold mean $\Delta \log_2(\text{rank})$ vs. $\alpha = 0$ (breaking exact ties in favor of the smaller $\alpha$).
- **Outer evaluation:** Train $\mathbf{v}_d^{(\mathcal{T})}$ on all pairs in $\mathcal{T}$ and evaluate on the held-out pair(s) at $\alpha^*$:
  - **Forward:** $\mathbf{q}_+ = \operatorname{normalize}(\mathbf{a}_i + \alpha^*\,\mathbf{v}_d^{(\mathcal{T})}) \to \operatorname{rank}(b_i)$
  - **Reverse:** $\mathbf{q}_- = \operatorname{normalize}(\mathbf{b}_i - \alpha^*\,\mathbf{v}_d^{(\mathcal{T})}) \to \operatorname{rank}(a_i)$

Exclude only the query article itself (and report training-excluded sensitivity). Compare **$\Delta \log_2(\text{rank})$ vs. $\alpha = 0$** (positive = closer rank), **MRR**, **Median Rank**, and **Hits@1/5/10/50** against **5 baselines** evaluated at each fold's matched $\alpha^*$:
1. **Base similarity ($\alpha = 0$):** query article alone.
2. **Target-pole-only:** $\operatorname{normalize}(\mathbf{a}_i + \alpha_{\text{pole}}^*\,\mathbf{v}_d^{+(\mathcal{T})})$ (with its own leak-free nested $\alpha_{\text{pole}}^*$).
3. **Wrong-axis (cross-direction):** average over the other 5 conceptual axes $d' \neq d$.
4. **Mismatched corpus differences:** differences of random corpus article pairs (10 seeded draws per pair), matching MiniLM's anisotropic manifold geometry.
5. **Isotropic random:** uniform random unit vectors on $\mathbb{S}^{383}$ (10 seeded draws per pair).

#### Stage 6C — Signed Coefficient Sweep & Hub-Collapse Check (Anchor-Leakage-Free)
On a fixed panel of **13 steering anchors** (the 12 Experiment 01 anchors + `Game`), sweep $\alpha \in \{-1.0, -0.75, -0.5, -0.25, 0.0, +0.25, +0.5, +0.75, +1.0\}$ along each axis:
- **Zero anchor leakage:** Before constructing the steering half, probe half, or full direction for anchor $a$, **exclude every training pair $(a_i, b_i)$ where $a_i = a$ or $b_i = a$** (removing `Symbiosis` from `D6` and `Currency` from `D5` when steering those anchors).
- **Non-circular held-out probe monotonicity:** Partition each axis's 4 domains into two disjoint 2-domain halves (`Half A` and `Half B`, with any anchor-containing pair excluded from its half). Shift anchors using `Half A` and measure Spearman $\rho(\alpha,\; \overline{\text{proj}}_{\mathbf{v}_d^{(B)}}(\text{top-10}))$ onto the independent held-out probe $\mathbf{v}_d^{(B)}$ (averaged over both `A→B` and `B→A` across all 13 anchors).
- **Anchor retention & hub collapse:** Track mean cosine distance from retrieved top-10 articles back to anchor $a$, **unique-article fraction** (distinct articles / `130` slots), and mean pairwise **cross-anchor Jaccard overlap** at every $\alpha$.

#### Stage 6D — Multi-Axis Composition, Novelty ($N_{10}$) & Dream Retrieval (Anchor-Leakage-Free & Sign-Adjusted)
Evaluate **16 pre-registered blind compositional recipes** (spanning 2-axis and 3-axis combinations, including `C01`: `Game + 0.7·collective + 0.4·distributed + 0.3·dynamic` and `C15`: `Airplane + 0.6·collective − 0.5·distributed + 0.4·dynamic`), with all 16 targets strictly disjoint from all 96 training $A$- and $B$-poles:
- **Zero anchor leakage:** For every recipe with anchor $a$, **exclude every training pair containing $a$ (as either source or target)** before constructing that recipe's full and split-half steering/probe directions (removing `Book` from `D1/D5`, `Currency` from `D5`, `Science` from `D5`, `Dance` from `D2`, `Airplane` from `D4`, and `Computer` from `D4`).
- **Composition modes compared:**
  1. **Normalized composition (primary):**
     $$\mathbf{s} = \sum_j w_j \mathbf{v}_{d_j}, \qquad \mathbf{q}(\beta) = \operatorname{normalize}\!\left(\mathbf{a} + \beta\,\frac{\mathbf{s}}{\|\mathbf{s}\|}\right), \quad \beta \in \{0.3, 0.5, 0.7, 1.0\}$$
  2. **Raw additive recipe:** $\mathbf{q}_{\text{raw}} = \operatorname{normalize}(\mathbf{a} + \sum_j w_j \mathbf{v}_{d_j})$.
  3. **Gram-Schmidt orthogonalized ablation (secondary):** orthogonalize active unit directions $\mathbf{v}_{d_j}$ before signed weighted summation and normalization at $\beta \in \{0.5, 0.7\}$.

Metrics (each compared against **20 matched random corpus-difference compositions** per recipe with identical signed weights $w_j$ and $\beta$):
- **Sign-adjusted held-out probe alignment:** Using anchor-excluded split-half steering (`Half A`) and held-out probes (`Half B`, averaged over `A→B` and `B→A`), define the sign-adjusted shift for each active axis $d_j$ as:
  $$\Delta_{\text{align}}(d_j) = \operatorname{sign}(w_j) \cdot \left(\overline{\operatorname{proj}}_{\mathbf{v}_{d_j}^{\text{probe}}}(R_{10}(\mathbf{q})) - \overline{\operatorname{proj}}_{\mathbf{v}_{d_j}^{\text{probe}}}(R_{10}(\mathbf{a}))\right)$$
  so negative coefficients (e.g., `−0.5·distributed` in `C15`) require negative displacement along `distributed` ($\Delta_{\text{align}} > 0$). Compare mean active sign-adjusted shift against mean absolute shift on inactive conceptual axes ($\Delta_{\text{active}} - \Delta_{\text{inactive}}$), and record the fraction of recipes achieving $\Delta_{\text{align}}(d_j) > 0$ simultaneously on *every* active axis.
- **Compositional novelty ($N_{10}$):**
  $$N_{10} = \frac{\left|R_{10}(\mathbf{q}) \setminus \left(R_{50}(\mathbf{a}) \cup \bigcup_j R_{50}(\mathbf{q}_j)\right)\right|}{10}$$
  using signed component single-axis queries $\mathbf{q}_j = \operatorname{normalize}(\mathbf{a} + \beta \frac{w_j}{\|\mathbf{s}\|} \mathbf{v}_{d_j})$ (and also reporting the stricter signed full-step union $\mathbf{q}_j^{\text{full}} = \operatorname{normalize}(\mathbf{a} + \operatorname{sign}(w_j)\beta \mathbf{v}_{d_j})$). Interpreted jointly with sign-adjusted probe alignment and target retrieval.
- **Blind compositional target retrieval:** Paired $\Delta \log_2(\text{rank})$ of the pre-registered target article under composite $\mathbf{q}$ vs. anchor alone ($\mathbf{a}$), mean signed single-axis shift, best signed single-axis shift, and matched random composition.
- **Unfiltered qualitative dream showcase:** Export top-5 retrieved articles for all 16 recipes verbatim (`qualitative_dreams.md`).

---

### 5. Independently Evaluated Hypotheses & Frozen Decision Criteria

All uncertainty intervals use **10,000-resample paired bootstrapping** (domain-clustered for H1, 13-anchor bootstrap for H2, 16-recipe bootstrap for H3). Individual-axis results (`n = 12` pairs) are exploratory; primary verdicts use pooled conceptual axes (`D1–D6`).

| Hypothesis | Question | Primary Metric | Frozen Decision Threshold |
|---|---|---|---|
| **Positive Controls (`D7–D8`)** | Does MiniLM support basic relational arithmetic? | LOPO `Hits@10` & LODO $\Delta \log_2(\text{rank})$ | `Hits@10 ≥ 0.30` and LODO $\Delta \log_2(\text{rank}) \ge +1.0$ vs. $\alpha=0$, wrong-axis, and corpus-diff (95% CI `> 0`) |
| **H1 — Transfer** | Do abstract relationships transfer across unseen domains? | Pooled `D1–D6` **LODO** $\Delta \log_2(\text{rank})$ (leak-free nested $\alpha$, forward+reverse) & exact sign-flip consistency | LODO $\Delta \log_2(\text{rank}) \ge +0.50$ over $\alpha=0$, wrong-axis, and corpus-diff (domain-clustered 95% CI `> 0`), AND exact sign-flip $p < 0.05$ on $\ge 4/6$ axes. *(Diagnostic: beats target-pole-only by $\ge +0.25$, CI `> 0`, to distinguish relational arithmetic from topic blending.)* |
| **H2 — Steering** | Can we controllably steer retrieval along conceptual directions? | Pooled `D1–D6` anchor-excluded split-half $\bar{\rho}_{\text{probe}}$ & anti-collapse at $|\alpha|=0.50$ | $\bar{\rho}_{\text{probe}} \ge +0.60$ (13-anchor 95% CI `> +0.30`), $\ge 4/6$ individual axes $\ge +0.50$, AND `unique_article_fraction ≥ 0.70` at $|\alpha|=0.50$. |
| **H3a — Successful Composition** | Do combined directions surface meaningful, previously unretrieved concepts? | **Per-recipe average across preregistered $\beta \in \{0.5, 0.7\}$** (no `OR` multiplicity): (1) sign-adjusted active−inactive probe gap, (2) $N_{10}$, (3) blind target $\Delta \log_2(\text{rank})$ | Averaged across $\beta \in \{0.5, 0.7\}$: active−inactive probe gap `> 0` (16-recipe 95% CI `> 0`) with $\ge 60\%$ all-active sign-aligned, **AND** mean $N_{10} \ge 0.20$, **AND** blind target beats anchor-only and matched random compositions (both 95% CIs `> 0`). |
| **H3b — Compositional Synergy** | Does multi-axis composition beat the single best constituent axis? | **Per-recipe average across $\beta \in \{0.5, 0.7\}$** of $\log_2(\text{rank}_{\text{best single}}) - \log_2(\text{rank}_{\text{composite}})$ | Satisfies **H3a**, **AND** composite target rank strictly beats the best signed single-axis shift (16-recipe paired 95% CI `> 0`; $\ge +0.50$ flagged as strong synergy). |
