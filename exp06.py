"""CLI entry point for Experiment 06 (Semantic Arithmetic in MiniLM Space — 100% local, zero LLM)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from semantic_walk.corpus import load_normalized_corpus
from semantic_walk.exp01 import sha256_file
from semantic_walk.exp06 import (
    ALL_AXES,
    ALPHA_GRID,
    AXIS_METADATA,
    BETA_GRID,
    CONCEPTUAL_AXES,
    CONTROL_AXES,
    EXP06_BOOTSTRAP_RESAMPLES,
    EXP06_COMPOSITIONS,
    EXP06_DIR,
    EXP06_PAIRS,
    EXP06_SEED,
    EXP06_STEERING_ANCHORS,
    REPRESENTATIONS,
    SWEEP_ALPHAS,
    build_representation_pair_vectors,
    evaluate_exp06_hypotheses,
    plot_exp06_figures,
    run_stage_6a,
    run_stage_6b,
    run_stage_6c,
    run_stage_6d,
    verify_exp06_specs_against_corpus,
)


def cmd_prepare(args: argparse.Namespace) -> None:
    """Strictly metadata-only verification & manifest freeze (zero embedding / cosine computation)."""
    exp06_dir: Path = args.exp06_dir
    exp06_dir.mkdir(parents=True, exist_ok=True)
    corpus = load_normalized_corpus(args.processed_dir)
    audit = verify_exp06_specs_against_corpus(corpus)

    pairs_path = exp06_dir / "pairs.json"
    pairs_payload = {
        "protocol_version": "1.1",
        "axes": AXIS_METADATA,
        "pairs": [p.to_dict() for p in EXP06_PAIRS],
    }
    pairs_path.write_text(json.dumps(pairs_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    comp_path = exp06_dir / "compositions.json"
    comp_payload = {
        "protocol_version": "1.1",
        "steering_anchors": [a.to_dict() for a in EXP06_STEERING_ANCHORS],
        "compositions": [c.to_dict() for c in EXP06_COMPOSITIONS],
    }
    comp_path.write_text(json.dumps(comp_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest_path = exp06_dir / "run_manifest.json"
    manifest = {
        "experiment": "06_semantic_arithmetic",
        "protocol_version": "1.1",
        "seed": EXP06_SEED,
        "bootstrap_resamples": EXP06_BOOTSTRAP_RESAMPLES,
        "representations": list(REPRESENTATIONS),
        "alpha_grid": list(ALPHA_GRID),
        "sweep_alphas": list(SWEEP_ALPHAS),
        "beta_grid": list(BETA_GRID),
        "metadata_audit": audit,
        "hashes": {
            "pairs_json": sha256_file(pairs_path),
            "compositions_json": sha256_file(comp_path),
            "protocol_md": sha256_file(exp06_dir / "protocol.md") if (exp06_dir / "protocol.md").is_file() else None,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Verified metadata (ZERO vector math): {audit['n_axes']} axes, {audit['n_pairs']} pairs, "
          f"{audit['n_steering_anchors']} steering anchors, {audit['n_compositions']} blind compositions")
    print(f"Pairs -> {pairs_path}")
    print(f"Compositions -> {comp_path}")
    print(f"Manifest -> {manifest_path}")


def _write_qualitative_dreams(qualitative: list[dict[str, Any]], out_path: Path) -> Path:
    lines = [
        "# Experiment 06 — Unfiltered Qualitative Multi-Axis Dream Retrievals (Article Representation)",
        "",
        "All 16 pre-registered compositional recipes exported verbatim without cherry-picking.",
        "",
    ]
    for block in qualitative:
        lines.append(f"## Configuration: `{block['config']}`")
        lines.append("")
        for rec in block["recipes"]:
            lines.append(
                f"### {rec['recipe_id']}: `{rec['label']}` "
                f"(Target: **{rec['target_title']}** — rank `{rec['base_target_rank']}` → `{rec['composite_target_rank']}`, "
                f"best single: `{rec['best_single_target_rank']}`, "
                f"$N_{{10}}$ = `{rec['n10_component_union']:.2f}` / full-step `{rec['n10_fullstep_union']:.2f}`)"
            )
            lines.append("")
            for rank_i, art in enumerate(rec["top5_articles"], start=1):
                novel_tag = " **[NOVEL]**" if art["is_novel_vs_union50"] else ""
                lines.append(
                    f"{rank_i}. **{art['title']}** (`id={art['corpus_id']}`, "
                    f"query_sim=`{art['query_cosine_sim']:.3f}`, anchor_dist=`{art['anchor_cosine_dist']:.3f}`){novel_tag} — "
                    f"{art['excerpt']}"
                )
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _format_ci(d: dict[str, Any]) -> str:
    return f"`{d['mean']:+.3f}` (`[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]`)"


def _write_report(results: dict[str, Any], out_path: Path) -> Path:
    s6a = results["stage_6a"]
    s6b = results["stage_6b"]
    s6c = results["stage_6c"]
    s6d = results["stage_6d"]
    verdicts = results["verdicts"]

    lines = [
        "# Experiment 06 — Semantic Arithmetic in MiniLM Space Report",
        "",
        "**Protocol:** [protocol.md](protocol.md) (frozen v1.1, 2026-12-17). **100% local, zero LLM calls.**",
        "**Dataset:** 8 axes × 4 domains × 3 pairs = `96` verified Simple English Wikipedia pairs (`D1–D6` conceptual + `D7 Country→Capital` and `D8 Field→Practitioner` positive controls), `13` steering anchors, and `16` pre-registered blind compositional recipes (zero target overlap with training pairs; anchor-containing training pairs excluded dynamically in 6C and 6D).",
        "",
        "---",
        "",
        "## 1. Executive Summary: H1 / H2 / H3a / H3b Verdicts Across 3 Representations",
        "",
        "| Representation | Positive Controls (`D7–D8`) | **H1 — Transfer (LODO)** | Exceeds Target-Pole? | **H2 — Steering** | **H3a — Composition** (`β∈{0.5,0.7}` avg) | **H3b — Synergy** (vs Best Single) |",
        "|---|---|---|---|---|---|---|",
    ]
    for rep in REPRESENTATIONS:
        v = verdicts[rep]
        pc = "PASS" if v["positive_controls_D7_D8"]["passed"] else "FAIL"
        h1 = "PASS" if v["H1_transfer"]["passed"] else "FAIL"
        pole = "Yes" if v["H1_transfer"]["exceeds_target_pole_blending"] else "No"
        h2 = "PASS" if v["H2_steering"]["passed"] else "FAIL"
        h3a = "PASS" if v["H3a_composition"]["passed"] else "FAIL"
        h3b = "PASS" if v["H3b_synergy"]["passed"] else "FAIL"
        h3p = v["H3a_composition"]["primary_beta_05_07_avg"]
        lines.append(
            f"| `{rep}` | **{pc}** (`Hits@10={v['positive_controls_D7_D8']['lopo_hits_at_10']:.2f}`, "
            f"LODO $\\Delta\\log_2$ `{v['positive_controls_D7_D8']['lodo_gain_vs_base']['mean']:+.2f}`) "
            f"| **{h1}** (LODO $\\Delta\\log_2$ `{v['H1_transfer']['lodo_gain_vs_base']['mean']:+.2f}`, "
            f"sign-flip `{v['H1_transfer']['n_axes_signflip_p_lt_005']}/6`) "
            f"| {pole} (`{v['H1_transfer']['lodo_gain_vs_target_pole']['mean']:+.2f}`) "
            f"| **{h2}** ($\\bar{{\\rho}}={v['H2_steering']['pooled_probe_rho']['mean']:+.2f}$, "
            f"uniq `{v['H2_steering']['unique_frac_at_pm05']:.2f}`) "
            f"| **{h3a}** ($N_{{10}}={h3p['n10_component']:.2f}$, $\\Delta\\log_2={h3p['target_gain_vs_anchor']['mean']:+.2f}$) "
            f"| **{h3b}** (`{h3p['target_gain_vs_best_single']['mean']:+.2f}`) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Stage 6A — Directional Consistency (Exact $2^{12}=4{,}096$ Sign-Flip Null) & Geometry",
        "",
        f"*Corpus random-pair LOPO baseline:* mean `{s6a['corpus_random_pair_baseline']['mean']:+.3f}`, 95th percentile `{s6a['corpus_random_pair_baseline']['p95']:+.3f}`.",
        "",
        "| Axis | Direction | Article LOPO / LODO cos (Exact $p$) | Title LOPO / LODO cos ($p$) | Phrase LOPO / LODO cos ($p$) | Art↔Title | Art↔Phrase |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for ax in ALL_AXES:
        a = s6a["by_representation"]["article"]["per_axis"][ax]
        t = s6a["by_representation"]["title"]["per_axis"][ax]
        p = s6a["by_representation"]["phrase"]["per_axis"][ax]
        cr = s6a["cross_representation_direction_cosines"][ax]
        lines.append(
            f"| `{ax}` | {AXIS_METADATA[ax]['name']} "
            f"| `{a['lopo_mean_cos']:+.3f}` / `{a['lodo_mean_cos']:+.3f}` (`{a['exact_sign_flip_p']:.4f}`) "
            f"| `{t['lopo_mean_cos']:+.3f}` / `{t['lodo_mean_cos']:+.3f}` (`{t['exact_sign_flip_p']:.4f}`) "
            f"| `{p['lopo_mean_cos']:+.3f}` / `{p['lodo_mean_cos']:+.3f}` (`{p['exact_sign_flip_p']:.4f}`) "
            f"| `{cr['article_vs_title']:+.2f}` | `{cr['article_vs_phrase']:+.2f}` |"
        )
    lines.append("")
    for rep in REPRESENTATIONS:
        er = s6a["by_representation"][rep]["conceptual_effective_rank"]
        lines.append(f"- Effective rank of `D1–D6` (`{rep}`): **`{er:.2f}` / 6.00**.")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Stage 6B — Held-Out Relational Retrieval (H1: Transfer, Nested $\\alpha$)",
        "",
        "### Pooled Conceptual (`D1–D6`, 72 pairs × 2 directions = 144 evals) & Positive Controls (`D7–D8`, 48 evals)",
        "",
        "| Rep & CV | Group | Base Med Rank (H@10) | Unit-Diff Med Rank (H@10) | Δlog2 vs Base (95% Domain CI) | vs Target-Pole | vs Wrong-Axis | vs Corpus-Diff |",
        "|---|---|---:|---:|---|---|---|---|",
    ])
    for rep in REPRESENTATIONS:
        for cv in ("lopo", "lodo"):
            for grp_key, grp_lbl in (("conceptual_D1_D6", "D1–D6"), ("positive_controls_D7_D8", "D7–D8")):
                g = s6b[rep][cv][grp_key]
                lines.append(
                    f"| `{rep}` {cv.upper()} | {grp_lbl} "
                    f"| `{g['base_alpha0']['median_rank']:.1f}` (`{g['base_alpha0']['hits_at_10']:.2f}`) "
                    f"| **`{g['mean_unit_diff']['median_rank']:.1f}`** (`{g['mean_unit_diff']['hits_at_10']:.2f}`) "
                    f"| {_format_ci(g['paired_log2_gain_vs_base'])} "
                    f"| {_format_ci(g['paired_log2_gain_vs_target_pole'])} "
                    f"| {_format_ci(g['paired_log2_gain_vs_wrong_axis'])} "
                    f"| {_format_ci(g['paired_log2_gain_vs_corpus_diff'])} |"
                )

    lines.extend([
        "",
        "### Per-Axis LODO Breakdown (`article` Primary Representation — Exploratory, $n = 12$ pairs each)",
        "",
        "| Axis | Direction | Base Med Rank | LODO Med Rank | H@10 | Δlog2 vs Base (95% CI) | vs Target-Pole | vs Wrong-Axis |",
        "|---|---|---:|---:|---:|---|---|---|",
    ])
    for ax in ALL_AXES:
        d = s6b["article"]["lodo"]["per_axis"][ax]
        lines.append(
            f"| `{ax}` | {AXIS_METADATA[ax]['name']} | `{d['base']['median_rank']:.1f}` "
            f"| `{d['mean_unit_diff']['median_rank']:.1f}` | `{d['mean_unit_diff']['hits_at_10']:.2f}` "
            f"| {_format_ci(d['vs_base_pair_boot'])} | {_format_ci(d['vs_target_pole_pair_boot'])} "
            f"| {_format_ci(d['vs_wrong_axis_pair_boot'])} |"
        )

    lines.extend([
        "",
        "![Geometry and Transfer](exp06_geometry_and_transfer.png)",
        "",
        "---",
        "",
        "## 4. Stage 6C — Signed Steering Sweep & Hub Collapse (H2: 13 Neutral Anchors)",
        "",
        "| Axis | Split-Half Cos | Article Non-Circular $\\rho_{\\text{probe}}$ (95% CI) | Title $\\rho_{\\text{probe}}$ | Phrase $\\rho_{\\text{probe}}$ | Uniq@±0.5 | Uniq@±1.0 | Jaccard@±0.5 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for ax in ALL_AXES:
        a = s6c["article"]["per_axis"][ax]
        t = s6c["title"]["per_axis"][ax]
        p = s6c["phrase"]["per_axis"][ax]
        u05 = 0.5 * (a["collapse_by_alpha"]["-0.5"]["unique_article_fraction"] + a["collapse_by_alpha"]["0.5"]["unique_article_fraction"])
        u10 = 0.5 * (a["collapse_by_alpha"]["-1.0"]["unique_article_fraction"] + a["collapse_by_alpha"]["1.0"]["unique_article_fraction"])
        j05 = 0.5 * (a["collapse_by_alpha"]["-0.5"]["mean_cross_anchor_jaccard"] + a["collapse_by_alpha"]["0.5"]["mean_cross_anchor_jaccard"])
        lines.append(
            f"| `{ax}` ({AXIS_METADATA[ax]['short']}) | `{a['split_half_direction_cos']:+.2f}` "
            f"| {_format_ci(a['probe_monotonicity_rho'])} "
            f"| `{t['probe_monotonicity_rho']['mean']:+.3f}` | `{p['probe_monotonicity_rho']['mean']:+.3f}` "
            f"| `{u05:.2f}` | `{u10:.2f}` | `{j05:.3f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Stage 6D — Multi-Axis Composition, Novelty ($N_{10}$) & Dream Retrieval (H3a / H3b: 16 Blind Recipes)",
        "",
        "### Configuration Comparison (`article` Primary Representation — Sign-Adjusted, Anchor-Excluded)",
        "",
        "| Config | Active − Inactive Probe Gap (95% CI) | All-Active Aligned | $N_{10}$ (Comp / Full / Rand) | Target Δlog2 vs Anchor | vs Best Single (Synergy) | vs Random Comp |",
        "|---|---|---:|---|---|---|---|",
    ])
    for cname in ("prereg_beta_05_07_avg", "raw", "norm_beta_0.3", "norm_beta_0.5", "norm_beta_0.7", "norm_beta_1.0", "orth_beta_0.5", "orth_beta_0.7"):
        d = s6d["by_representation"]["article"][cname]
        aligned_str = (
            f"`{d['frac_all_active_sign_aligned']*100:.0f}%`"
            if "n_all_active_sign_aligned" not in d
            else f"`{d['n_all_active_sign_aligned']}/16` (`{d['frac_all_active_sign_aligned']*100:.0f}%`)"
        )
        lines.append(
            f"| `{cname}` | {_format_ci(d['active_minus_inactive_gap'])} "
            f"| {aligned_str} "
            f"| `{d['novelty_n10_component_union']['mean']:.2f}` / `{d['novelty_n10_fullstep_union']['mean']:.2f}` / `{d['novelty_n10_matched_random']['mean']:.2f}` "
            f"| {_format_ci(d['target_log2_gain_vs_anchor'])} "
            f"| {_format_ci(d['target_log2_gain_vs_best_single'])} "
            f"| {_format_ci(d['target_log2_gain_vs_random_comp'])} |"
        )

    lines.extend([
        "",
        "### Representation Comparison on Primary Preregistered Average ($\\beta \\in \\{0.5, 0.7\\}$)",
        "",
        "| Rep | Active − Inactive Gap | All-Active Aligned | $N_{10}$ (Comp / Full / Rand) | Target Δlog2 vs Anchor | vs Best Single (Synergy) | vs Random Comp |",
        "|---|---|---:|---|---|---|---|",
    ])
    for rep in REPRESENTATIONS:
        d = s6d["by_representation"][rep]["prereg_beta_05_07_avg"]
        lines.append(
            f"| `{rep}` | {_format_ci(d['active_minus_inactive_gap'])} "
            f"| `{d['frac_all_active_sign_aligned']*100:.0f}%` "
            f"| `{d['novelty_n10_component_union']['mean']:.2f}` / `{d['novelty_n10_fullstep_union']['mean']:.2f}` / `{d['novelty_n10_matched_random']['mean']:.2f}` "
            f"| {_format_ci(d['target_log2_gain_vs_anchor'])} "
            f"| {_format_ci(d['target_log2_gain_vs_best_single'])} "
            f"| {_format_ci(d['target_log2_gain_vs_random_comp'])} |"
        )

    lines.extend([
        "",
        "![Steering and Composition](exp06_steering_and_composition.png)",
        "",
        "Full unfiltered top-5 retrieved dream articles for all 16 recipes are exported in [qualitative_dreams.md](qualitative_dreams.md).",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def cmd_run(args: argparse.Namespace) -> None:
    """Execute all 4 local stages (6A, 6B, 6C, 6D) across all 3 representations."""
    exp06_dir: Path = args.exp06_dir
    exp06_dir.mkdir(parents=True, exist_ok=True)
    corpus = load_normalized_corpus(args.processed_dir)
    verify_exp06_specs_against_corpus(corpus)

    print("Building 3-representation pair vectors (article / title / phrase)...")
    rep_vecs = build_representation_pair_vectors(
        corpus, cache_path=exp06_dir / "representation_vectors.npz"
    )

    print("Running Stage 6A (Geometry, LOPO/LODO consistency & exact 2^12 sign-flip null)...")
    s6a = run_stage_6a(corpus, rep_vecs)

    print("Running Stage 6B (Held-out LOPO & LODO relational retrieval across 5 baselines)...")
    s6b = run_stage_6b(corpus, rep_vecs)

    print("Running Stage 6C (Signed coefficient sweep & non-circular split-half monotonicity)...")
    s6c = run_stage_6c(corpus, rep_vecs)

    print("Running Stage 6D (Multi-axis composition, novelty N_10 & blind dream retrieval)...")
    s6d = run_stage_6d(corpus, rep_vecs)

    verdicts = {
        rep: evaluate_exp06_hypotheses(s6a, s6b, s6c, s6d, representation=rep)
        for rep in REPRESENTATIONS
    }

    results = {
        "experiment": "06_semantic_arithmetic",
        "protocol_version": "1.1",
        "verdicts": verdicts,
        "stage_6a": s6a,
        "stage_6b": s6b,
        "stage_6c": s6c,
        "stage_6d": s6d,
    }
    res_path = exp06_dir / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    qual_path = _write_qualitative_dreams(s6d["qualitative_article"], exp06_dir / "qualitative_dreams.md")
    p1, p2 = plot_exp06_figures(s6a, s6b, s6c, s6d, exp06_dir)
    rep_path = _write_report(results, exp06_dir / "report.md")

    print(f"Results -> {res_path}")
    print(f"Qualitative -> {qual_path}")
    print(f"Figures -> {p1}, {p2}")
    print(f"Report -> {rep_path}")
    for rep in REPRESENTATIONS:
        v = verdicts[rep]
        print(
            f"  [{rep:7s}] PC={v['positive_controls_D7_D8']['passed']} | "
            f"H1={v['H1_transfer']['passed']} (pole+={v['H1_transfer']['exceeds_target_pole_blending']}) | "
            f"H2={v['H2_steering']['passed']} | H3a={v['H3a_composition']['passed']} | H3b={v['H3b_synergy']['passed']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 06: Semantic Arithmetic runner")
    parser.add_argument("--exp06-dir", type=Path, default=EXP06_DIR)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Metadata-only verification & manifest freeze")
    p_prep.set_defaults(func=cmd_prepare)

    p_run = sub.add_parser("run", help="Run all 4 local geometric stages")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
