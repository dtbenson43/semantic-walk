"""Pre-execution QA tests for Experiment 06 (Semantic Arithmetic)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from semantic_walk.corpus import load_normalized_corpus
from semantic_walk.exp06 import (
    ALL_AXES,
    CONCEPTUAL_AXES,
    EXP06_COMPOSITIONS,
    EXP06_PAIRS,
    EXP06_STEERING_ANCHORS,
    compose_query,
    compute_compositional_novelty_n10,
    estimate_direction,
    exact_sign_flip_consistency,
    filter_pair_indices_excluding_anchor,
    l2_normalize,
    rank_target_for_queries,
    rank_targets_across_alphas,
    verify_exp06_specs_against_corpus,
)


def test_exp06_pair_structure_and_disjoint_compositional_targets() -> None:
    assert len(EXP06_PAIRS) == 96
    assert len(EXP06_STEERING_ANCHORS) == 13
    assert len(EXP06_COMPOSITIONS) == 16

    for ax in ALL_AXES:
        ax_pairs = [p for p in EXP06_PAIRS if p.axis == ax]
        assert len(ax_pairs) == 12
        dom_counts = Counter(p.domain for p in ax_pairs)
        assert len(dom_counts) == 4
        assert all(c == 3 for c in dom_counts.values())
        ids = [p.a_corpus_id for p in ax_pairs] + [p.b_corpus_id for p in ax_pairs]
        assert len(set(ids)) == 24, f"Duplicate corpus ID inside {ax}"

    # Zero leakage of training B-poles into blind compositional targets
    b_poles = {p.b_corpus_id for p in EXP06_PAIRS}
    for comp in EXP06_COMPOSITIONS:
        assert comp.target_corpus_id not in b_poles
        assert comp.anchor_corpus_id != comp.target_corpus_id
        assert set(comp.weights.keys()).issubset(set(CONCEPTUAL_AXES))
        assert len(comp.weights) >= 2


def test_exp06_metadata_only_corpus_verification() -> None:
    processed = Path("data/processed")
    if not (processed / "embeddings.npy").is_file():
        pytest.skip("Processed corpus not available")
    corpus = load_normalized_corpus(processed)
    audit = verify_exp06_specs_against_corpus(corpus)
    assert audit["n_pairs"] == 96
    assert audit["n_compositions"] == 16
    assert audit["zero_target_training_overlap"] is True
    # Confirm known anchor overlaps are explicitly tracked for dynamic exclusion in 6C/6D
    assert "D6_11" in audit["stage_6c_anchor_pair_exclusions"]["A06:Symbiosis"]
    assert "D5_01" in audit["stage_6c_anchor_pair_exclusions"]["A07:Currency"]
    assert set(audit["stage_6d_anchor_pair_exclusions"]["C02:Book"]) == {"D1_10", "D5_07"}
    assert "D4_01" in audit["stage_6d_anchor_pair_exclusions"]["C15:Airplane"]


def test_anchor_exclusion_and_negative_weight_and_linear_rank_equivalence() -> None:
    # 1. Anchor exclusion removes all pairs containing Book (40413) from D1 and D5
    d1_idx = [i for i, p in enumerate(EXP06_PAIRS) if p.axis == "D1"]
    filt = filter_pair_indices_excluding_anchor(d1_idx, EXP06_PAIRS, "40413")
    assert len(filt) == 11
    assert all(EXP06_PAIRS[i].a_corpus_id != "40413" and EXP06_PAIRS[i].b_corpus_id != "40413" for i in filt)

    # 2. Negative weight in compose_query moves in opposite direction along that axis
    a = np.array([1.0, 0.0, 0.0, 0.0])
    v1 = np.array([0.0, 1.0, 0.0, 0.0])
    v2 = np.array([0.0, 0.0, 1.0, 0.0])
    q_neg = compose_query(a, [v1, v2], [0.6, -0.5], mode="normalized", beta=0.5)
    assert float(np.dot(q_neg, v1)) > 0.0
    assert float(np.dot(q_neg, v2)) < 0.0  # negative displacement along v2

    # 3. PCA-1 arbitrary sign tie-break is deterministic when mean diff is exact zero
    a_sym = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    b_sym = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])  # mean diff == [0, 0, 0]
    v_pca = estimate_direction(a_sym, b_sym, method="pca1")
    assert v_pca[1] == pytest.approx(1.0)

    # 4. Exact equivalence between rank_targets_across_alphas and rank_target_for_queries
    rng = np.random.default_rng(77)
    corp = l2_normalize(rng.standard_normal((200, 16))).astype(np.float32)
    anc_i = [3, 17, 42]
    tgt_i = [19, 88, 120]
    dirs = l2_normalize(rng.standard_normal((3, 16))).astype(np.float32)
    alphas = (0.1, 0.5, 1.0)
    fast = rank_targets_across_alphas(
        corp @ corp[anc_i].T,
        corp @ dirs.T,
        alphas,
        tgt_i,
        [[x] for x in anc_i],
    )
    for a_pos, alpha in enumerate(alphas):
        qs = l2_normalize(corp[anc_i].astype(np.float64) + alpha * dirs.astype(np.float64))
        ref = rank_target_for_queries(corp, qs, tgt_i, [[x] for x in anc_i])
        assert np.array_equal(fast[a_pos], ref)


def test_raw_centroid_permutation_invariance_and_exact_sign_flip_null() -> None:
    rng = np.random.default_rng(12345)
    a = l2_normalize(rng.standard_normal((12, 32)))
    # Construct 12 pairs sharing a strong common shift direction e_0
    true_dir = np.zeros(32)
    true_dir[0] = 1.0
    b = l2_normalize(a + 0.8 * true_dir[None, :] + 0.05 * rng.standard_normal((12, 32)))

    # Algebraic identity check: raw centroid is invariant to any permutation of B
    perm = rng.permutation(12)
    raw_orig = estimate_direction(a, b, method="raw_centroid")
    raw_perm = estimate_direction(a, b[perm], method="raw_centroid")
    assert np.allclose(raw_orig, raw_perm, atol=1e-12)

    # Exact 2^12 sign-flip test detects strong alignment (p = 2 / 4096 = 1 / 2048)
    sf_strong = exact_sign_flip_consistency(a, b)
    assert sf_strong["n_exact_flips"] == 4096
    assert sf_strong["lopo_mean_cos"] > 0.90
    assert sf_strong["exact_sign_flip_p"] == pytest.approx(2.0 / 4096.0)

    # Purely orthogonal pair differences produce near-zero consistency and p ~ 1.0
    a_orth = np.zeros((12, 32))
    b_orth = np.eye(12, 32)
    sf_orth = exact_sign_flip_consistency(a_orth, b_orth)
    assert sf_orth["lopo_mean_cos"] == pytest.approx(0.0, abs=1e-12)
    assert sf_orth["exact_sign_flip_p"] == pytest.approx(1.0)


def test_compose_query_modes_and_novelty_n10() -> None:
    a = np.array([1.0, 0.0, 0.0, 0.0])
    v1 = np.array([0.0, 1.0, 0.0, 0.0])
    # v2 partially correlated with v1
    v2 = l2_normalize(np.array([0.0, 0.6, 0.8, 0.0]))

    q_raw = compose_query(a, [v1, v2], [0.7, 0.4], mode="raw")
    assert np.linalg.norm(q_raw) == pytest.approx(1.0)
    expected_raw = l2_normalize(a + 0.7 * v1 + 0.4 * v2)
    assert np.allclose(q_raw, expected_raw)

    q_norm = compose_query(a, [v1, v2], [0.7, 0.4], mode="normalized", beta=0.5)
    s = 0.7 * v1 + 0.4 * v2
    expected_norm = l2_normalize(a + 0.5 * l2_normalize(s))
    assert np.allclose(q_norm, expected_norm)

    # Orthogonalized mode removes v1 component from v2 -> v2_orth = [0, 0, 1, 0]
    q_orth = compose_query(a, [v1, v2], [0.7, 0.4], mode="orthogonalized", beta=0.5)
    s_orth = 0.7 * v1 + 0.4 * np.array([0.0, 0.0, 1.0, 0.0])
    assert np.allclose(q_orth, l2_normalize(a + 0.5 * l2_normalize(s_orth)))

    # Compositional novelty N_10 edge cases
    assert compute_compositional_novelty_n10(list(range(10)), list(range(50)), [list(range(50))]) == pytest.approx(0.0)
    assert compute_compositional_novelty_n10(list(range(100, 110)), list(range(50)), [list(range(50, 100))]) == pytest.approx(1.0)
    assert compute_compositional_novelty_n10(
        [0, 1, 2, 50, 51, 200, 201, 202, 203, 204],
        list(range(50)),
        [list(range(50, 100))],
    ) == pytest.approx(0.5)
