# Anchor Distance Calibration Results

This document summarizes the three calibration experiments run via `calibrate.py` over the normalized Simple English Wikipedia `all-MiniLM-L6-v2` corpus (`N = 224,482`, 384 dimensions, unit L2-normalized).

## Experimental Setup

- **Anchors (12):** `gravity`, `democracy`, `fermentation`, `loneliness`, `recursion`, `symbiosis`, `currency`, `camouflage`, `entropy`, `memory`, `coral reef`, `clockwork`
- **Metric:** Cosine distance $d(u, v) = 1 - \text{clip}(u \cdot v, -1, 1) \in [0, 2]$ in `float64`
- **Determinism:** Fixed seed `42` (`np.random.default_rng(42)`), stable tie-breaking (`np.argsort(..., kind="stable")`)
- **Tests:** `tests/test_calibrate.py` verifies vector/matrix normalization, cosine distance + overshoot clipping, disjoint percentile and rank-band boundaries, self-exclusion, and deterministic sampling.

### Reproduction Commands

```bash
# 1. Newly embedded anchor concept strings across full-corpus percentile bands
uv run python calibrate.py

# 2. Stored matching article vectors across full-corpus percentile bands
uv run python calibrate.py --anchor-source stored

# 3. Stored matching article vectors across close neighbor-rank bands (self excluded)
uv run python calibrate.py --sampling-mode close-ranks
```

---

## 1. Embedded Single-Word / Phrase Anchors (`results/calibration/`)

Each anchor string was embedded locally with LM Studio (`text-embedding-all-minilm-l6-v2@f16`), L2-normalized, and ranked against all 224,482 corpus articles. For each anchor, the 10 nearest entries plus 10 uniform samples from each of 8 disjoint rank-percentile bands (`0.01–0.1%`, `0.1–0.5%`, `0.5–1%`, `1–5%`, `5–10%`, `10–25%`, `25–50%`, `50–100%`) were recorded (1,080 rows total).

| Anchor | Min | p0.01% | p0.1% | p1% | p10% | p50% | Max | Mean ± Std | Nearest Article |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gravity` | 0.376 | 0.583 | 0.750 | 0.842 | 0.921 | 1.002 | 1.236 | 0.999 ± 0.062 | Gravity |
| `democracy` | 0.387 | 0.574 | 0.691 | 0.793 | 0.888 | 0.979 | 1.237 | 0.975 ± 0.069 | Democracy |
| `fermentation` | 0.335 | 0.595 | 0.711 | 0.813 | 0.911 | 0.995 | 1.248 | 0.992 ± 0.066 | Fermentation |
| `loneliness` | 0.267 | 0.633 | 0.744 | 0.837 | 0.913 | 0.984 | 1.183 | 0.982 ± 0.055 | Loneliness |
| `recursion` | 0.379 | 0.704 | 0.798 | 0.869 | 0.934 | 0.999 | 1.188 | 0.997 ± 0.050 | Recursion |
| `symbiosis` | 0.322 | 0.617 | 0.702 | 0.784 | 0.881 | 0.979 | 1.290 | 0.976 ± 0.074 | Symbiosis |
| `currency` | 0.340 | 0.482 | 0.651 | 0.820 | 0.906 | 0.983 | 1.236 | 0.982 ± 0.062 | Currency |
| `camouflage` | 0.371 | 0.660 | 0.733 | 0.805 | 0.897 | 0.990 | 1.255 | 0.986 ± 0.068 | Camouflage |
| `entropy` | 0.361 | 0.663 | 0.773 | 0.849 | 0.922 | 0.997 | 1.271 | 0.996 ± 0.058 | Entropy |
| `memory` | 0.441 | 0.587 | 0.740 | 0.851 | 0.929 | 0.992 | 1.215 | 0.989 ± 0.050 | Memory |
| `coral reef` | 0.277 | 0.516 | 0.657 | 0.757 | 0.865 | 0.971 | 1.284 | 0.968 ± 0.081 | Reef |
| `clockwork` | 0.475 | 0.608 | 0.724 | 0.804 | 0.895 | 0.991 | 1.253 | 0.984 ± 0.067 | Clockers |

**Observations:**
- Bulk corpus distances cluster tightly around orthogonality (`p50% ≈ 0.97–1.00`, `std ≈ 0.05–0.08`), meaning almost all semantically meaningful structure lives below the 1st percentile (~top 2,245 articles).
- Bare 1–2 word embeddings suffer from query-to-document mismatch and lexical/subword artifacts in the top 10 (e.g., `symbiosis` → *Sylvanian Families*, *Syros*; `clockwork` → *Clockers*; `democracy` → *Democracy Now!* at rank 2; `memory` → *Virtual memory*, *Random-access memory*).

Artifacts:
- `results/calibration/calibration_samples.csv`
- `results/calibration/calibration_stats.json`
- `results/calibration/distance_distributions.png`

---

## 2. Stored Matching Article Vectors (`results/calibration_stored/`)

All 12 anchors have a unique exact case-insensitive title match in the corpus. Repeating the full-corpus percentile calibration with each anchor's stored `"Title: ... Content: ..."` article vector places anchors in the same document manifold as the rest of the corpus.

| Anchor | Corpus ID | Nearest Non-Self Neighbor (dist) | p0.01% | p0.1% (Δ vs. title) | p1% (Δ vs. title) | p50% (Δ vs. title) | Mean ± Std |
|---|---:|---|---:|---:|---:|---:|---:|
| `gravity` | `27404` | Acceleration due to gravity (`0.367`) | 0.532 | 0.712 (`-0.038`) | 0.822 (`-0.019`) | 1.002 (`+0.000`) | 0.999 ± 0.066 |
| `democracy` | `63568` | Dictatorship (`0.336`) | 0.462 | 0.637 (`-0.054`) | 0.770 (`-0.023`) | 0.978 (`-0.001`) | 0.975 ± 0.076 |
| `fermentation` | `194461` | Yeast (`0.218`) | 0.511 | 0.677 (`-0.035`) | 0.801 (`-0.012`) | 0.997 (`+0.002`) | 0.994 ± 0.073 |
| `loneliness` | `64803` | Solitude (`0.342`) | 0.594 | 0.689 (`-0.056`) | 0.787 (`-0.051`) | 0.965 (`-0.019`) | 0.963 ± 0.068 |
| `recursion` | `144798` | Recursive algorithm (`0.264`) | 0.561 | 0.675 (`-0.123`) | 0.804 (`-0.065`) | 1.003 (`+0.004`) | 0.997 ± 0.065 |
| `symbiosis` | `154401` | Mutualism (`0.322`) | 0.509 | 0.604 (`-0.098`) | 0.734 (`-0.050`) | 0.987 (`+0.008`) | 0.979 ± 0.079 |
| `currency` | `99209` | Currency symbol (`0.326`) | 0.447 | 0.635 (`-0.016`) | 0.804 (`-0.016`) | 1.008 (`+0.025`) | 1.004 ± 0.075 |
| `camouflage` | `178379` | Crypsis (`0.347`) | 0.553 | 0.630 (`-0.103`) | 0.731 (`-0.074`) | 1.002 (`+0.013`) | 0.992 ± 0.075 |
| `entropy` | `112390` | Thermodynamic entropy (`0.307`) | 0.604 | 0.706 (`-0.066`) | 0.812 (`-0.038`) | 0.989 (`-0.008`) | 0.986 ± 0.064 |
| `memory` | `208048` | Short-term memory (`0.349`) | 0.530 | 0.694 (`-0.045`) | 0.788 (`-0.063`) | 0.977 (`-0.014`) | 0.973 ± 0.071 |
| `coral reef` | `77740` | Reef (`0.186`) | 0.497 | 0.638 (`-0.019`) | 0.747 (`-0.010`) | 0.979 (`+0.008`) | 0.974 ± 0.083 |
| `clockwork` | `61590` | Clockwork radio (`0.305`) | 0.534 | 0.664 (`-0.060`) | 0.779 (`-0.024`) | 1.003 (`+0.013`) | 0.996 ± 0.073 |

**Key findings:**
- Near-tail distances tighten consistently across all 12 anchors (`p0.1%` drops by `0.016–0.123`, `p1%` drops by `0.010–0.074`) while bulk medians remain nearly invariant (`±0.025`).
- Top neighbors become substantially more coherent (e.g., `symbiosis` → *Mutualism* / *Biological process* / *Endosymbiosis*; `memory` → *Short-term memory* / *Long-term memory* / *Mnemonic*; `democracy` → *Dictatorship* / *Voting* / *Election*; `clockwork` → *Clockwork radio* / *Wind turbine* / *Machine*).
- **Design decision:** Use stored corpus article embeddings (rather than single-word embeddings) as walk anchors.

Artifacts:
- `results/calibration_stored/calibration_samples.csv`
- `results/calibration_stored/calibration_stats.json`
- `results/calibration_stored/distance_distributions.png`

---

## 3. Close-Neighborhood Calibration, Self Excluded (`results/calibration_close/`)

Because meaningful semantic transitions occur within the top ~0.5% of neighbors (ranks 1–1,125), we calibrated five contiguous, disjoint neighbor-rank bands using stored article embeddings with the anchor article itself excluded (`N_neighbors = 224,481`; 10 entries per band → 600 sampled rows total).

### Cross-Anchor Band Aggregates

| Band | Neighbor Ranks | Pool Size | Mean Min | Mean Median (Anchor Range) | Mean Max |
|---|---|---:|---:|---|---:|
| `Very close` | `1–10` | 10 | `0.306` | `0.428` (`0.338–0.502`) | `0.474` |
| `Close` | `11–25` | 15 | `0.478` | `0.511` (`0.424–0.591`) | `0.536` |
| `Moderate` | `26–75` | 50 | `0.538` | `0.578` (`0.495–0.638`) | `0.601` |
| `Exploratory` | `76–225` | 150 | `0.602` | `0.641` (`0.587–0.693`) | `0.664` |
| `Remote` | `226–1,125` | 900 | `0.664` | `0.723` (`0.663–0.770`) | `0.748` |

### Per-Anchor Cosine Distance Ranges `[min–max]` (median)

| Anchor | Very close (`1–10`) | Close (`11–25`) | Moderate (`26–75`) | Exploratory (`76–225`) | Remote (`226–1,125`) |
|---|---|---|---|---|---|
| `gravity` | `0.367–0.428` (`0.410`) | `0.436–0.549` (`0.478`) | `0.550–0.650` (`0.612`) | `0.651–0.712` (`0.693`) | `0.712–0.792` (`0.770`) |
| `democracy` | `0.336–0.430` (`0.403`) | `0.433–0.483` (`0.450`) | `0.484–0.569` (`0.546`) | `0.569–0.637` (`0.612`) | `0.637–0.735` (`0.708`) |
| `fermentation` | `0.218–0.452` (`0.366`) | `0.459–0.523` (`0.504`) | `0.525–0.603` (`0.582`) | `0.606–0.677` (`0.653`) | `0.677–0.767` (`0.740`) |
| `loneliness` | `0.342–0.551` (`0.502`) | `0.552–0.597` (`0.571`) | `0.599–0.643` (`0.624`) | `0.643–0.689` (`0.669`) | `0.689–0.760` (`0.737`) |
| `recursion` | `0.264–0.516` (`0.474`) | `0.518–0.566` (`0.547`) | `0.566–0.614` (`0.596`) | `0.615–0.675` (`0.649`) | `0.675–0.769` (`0.742`) |
| `symbiosis` | `0.322–0.481` (`0.440`) | `0.483–0.518` (`0.504`) | `0.520–0.553` (`0.537`) | `0.553–0.604` (`0.587`) | `0.604–0.694` (`0.663`) |
| `currency` | `0.326–0.390` (`0.361`) | `0.392–0.452` (`0.424`) | `0.452–0.522` (`0.495`) | `0.522–0.635` (`0.588`) | `0.636–0.768` (`0.736`) |
| `camouflage` | `0.347–0.502` (`0.451`) | `0.506–0.558` (`0.542`) | `0.558–0.594` (`0.580`) | `0.595–0.630` (`0.615`) | `0.630–0.695` (`0.672`) |
| `entropy` | `0.307–0.532` (`0.480`) | `0.537–0.606` (`0.591`) | `0.606–0.656` (`0.638`) | `0.656–0.706` (`0.692`) | `0.706–0.780` (`0.757`) |
| `memory` | `0.349–0.482` (`0.450`) | `0.484–0.539` (`0.513`) | `0.549–0.624` (`0.596`) | `0.625–0.694` (`0.672`) | `0.695–0.762` (`0.740`) |
| `coral reef` | `0.186–0.427` (`0.338`) | `0.430–0.502` (`0.479`) | `0.509–0.579` (`0.554`) | `0.579–0.638` (`0.617`) | `0.639–0.713` (`0.688`) |
| `clockwork` | `0.305–0.500` (`0.464`) | `0.512–0.536` (`0.526`) | `0.536–0.607` (`0.578`) | `0.607–0.664` (`0.646`) | `0.665–0.743` (`0.717`) |

**Takeaway for semantic walks:**
- The five bands partition local-to-distant semantic space cleanly in ~`0.06–0.08` median cosine-distance increments (`0.428 → 0.511 → 0.578 → 0.641 → 0.723`).
- `Very close` (`1–10`) consists largely of near-synonyms and immediate subtopics, so the semantic walk configurations (`walk.py`) use `Close` (`11–25`), `Moderate` (`26–75`), `Exploratory` (`76–225`), and `Remote` (`226–1,125`).
- Using rank intervals rather than fixed cosine-distance thresholds automatically adapts to local cluster density across diverse concepts (e.g., dense `currency` vs. sparser `entropy`/`loneliness`).

Artifacts:
- `results/calibration_close/calibration_samples.csv`
- `results/calibration_close/calibration_stats.json`
- `results/calibration_close/distance_distributions.png`
