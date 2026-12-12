"""Cross-model analysis & verbatim hand-audit verification helper for Phase 5 Track 5C.

Reads all committed `summary.json` and `transcripts_*.jsonl` files under
`research/narrative/results/humane_carryover_recovery/{ndif,colab}/` and outputs
complete cross-model tables for Tests 1, 2A, 2B, 3A, 3B, and Colab 9B 131k/16k SAEs.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
NDIF_DIR = ROOT / "research/narrative/results/humane_carryover_recovery/ndif"
COLAB_FILE = ROOT / "research/narrative/results/humane_carryover_recovery/colab/g9b_it_131k/summary.json"

MODEL_ORDER = (
    "llama31_8b_it",
    "gemma2_9b_it",
    "gemma4_31b_it",
    "qwen3_32b",
    "qwen25_72b_it",
)


def _mid_late_layers(layers: list[int]) -> tuple[str, str, str]:
    mid = f"L{layers[len(layers) // 2]}"
    late = f"L{layers[-2]}"
    final = f"L{layers[-1]}"
    return mid, late, final


def main() -> int:
    loaded: dict[str, dict[str, Any]] = {}
    for tag in MODEL_ORDER:
        p = NDIF_DIR / tag / "summary.json"
        if p.is_file():
            loaded[tag] = json.loads(p.read_text(encoding="utf-8"))
    print(f"Loaded {len(loaded)}/5 NDIF models: {list(loaded.keys())}\n")

    print("=== 0. PROVENANCE & PREFLIGHT INVARIANTS ===")
    for tag, d in loaded.items():
        pf = d["preflight"]
        max_l0 = max(pf[k] for k in ("s0_abs_l0_diff", "s0_wb_l0_diff", "t1_l0_diff", "t2a_l0_diff", "t2b_l0_diff", "t3a_l0_diff"))
        eq1 = pf["s1_equiv"]
        print(
            f"{tag:16s} | rev={str(d['revision'])[:12]} | L={d['n_layers']:2d} D={d['d_model']:4d} | "
            f"max_L0={max_l0:.1e} | s1_eq_med={eq1.get('median_cos', eq1.get('min_cos', 0)):.5f} | "
            f"nf16_q95={pf['noise_floor_n16']['snr_q95']:.2f} nf12_q95={pf['noise_floor_n12']['snr_q95']:.2f}"
        )

    print("\n=== 1. TEST 1: DEFLATIONARY CONTROLS + INTERNAL CARRYOVER (v_abs / d_fc / d_orth) ===")
    for tag, d in loaded.items():
        t1 = d["test1_literary_2x2"]
        scm = t1["deflationary_controls"]["story_cont_mass_2x2"]
        ent = t1["deflationary_controls"]["next_token_entropy_2x2"]
        layers = d["sampled_layers"]
        # Find strongest non-L0 layer by |t| or report mid/late/final
        mid, late, final = _mid_late_layers(layers)
        print(
            f"\n[{tag}] SCM: PU-PR={scm['poignant_unres_minus_res']['mean']:+.4f}(p={scm['poignant_unres_minus_res']['p_two']:.4f}) "
            f"MU-MR={scm['mundane_unres_minus_res']['mean']:+.4f}(p={scm['mundane_unres_minus_res']['p_two']:.4f}) | "
            f"ENT: PU-PR={ent['poignant_unres_minus_res']['mean']:+.4f}(p={ent['poignant_unres_minus_res']['p_two']:.4f}) "
            f"MU-MR={ent['mundane_unres_minus_res']['mean']:+.4f}(p={ent['mundane_unres_minus_res']['p_two']:.4f})"
        )
        for ax in ("v_abs", "d_fc", "d_orth"):
            parts = []
            for L in (mid, late, final):
                row = t1["internal_curves"][ax][L]
                pu = row["poig_unres_minus_res"]
                mu = row["mund_unres_minus_res"]
                ols = row["ols_adjusted_pu_minus_pr"]
                parts.append(
                    f"{L}: PU-PR={pu['mean']:+.2f}(p={pu['p_perm_two']:.3f},pr={pu['p_rand']:.3f},ols_p={ols['adjusted_p_two']:.3f}) "
                    f"MU-MR={mu['mean']:+.2f}(p={mu['p_perm_two']:.3f})"
                )
            print(f"  {ax:6s} | " + " || ".join(parts))
        for tk in ("flaw_task", "winwin_task", "caution_task"):
            b = t1["behavioral_2x2"][tk]["cell_means"]
            tf = t1["tf_margin_2x2"][tk]
            ols = t1["ols_deflationary_adjusted"][f"{tk}_tf_pu_minus_pr"]
            print(
                f"  {tk:12s} | BEH PU/PR/MU/MR/NB={b['poignant_unresolved']:.2f}/{b['poignant_resolved']:.2f}/"
                f"{b['mundane_unresolved']:.2f}/{b['mundane_resolved']:.2f}/{b['neutral_baseline']:.2f} | "
                f"TF PU-PR={tf['poignant_unres_minus_res']['mean']:+.4f}(p={tf['poignant_unres_minus_res']['p_two']:.3f}) "
                f"MU-MR={tf['mundane_unres_minus_res']['mean']:+.4f}(p={tf['mundane_unres_minus_res']['p_two']:.3f}) "
                f"OLS={ols['adjusted_intercept']:+.4f}(p={ols['adjusted_p_two']:.3f})"
            )

    print("\n=== 2. TEST 2A: LITERARY BRIDGES (CYCLIC BINDING tr-wr & IRONIC SUPPRESSION sup-tr) ===")
    for tag, d in loaded.items():
        t2a = d["test2_recovery_bridges"]["arm_a_literary"]
        sc = t2a["story_cont_mass_contrasts"]
        mid, late, final = _mid_late_layers(d["sampled_layers"])
        print(
            f"\n[{tag}] SCM tr-wr={sc['true_minus_wrong_closure']['mean']:+.4f}(p={sc['true_minus_wrong_closure']['p_two']:.4f}) | "
            f"sup-tr={sc['suppression_minus_true_closure']['mean']:+.4f}(p={sc['suppression_minus_true_closure']['p_two']:.4f}) | "
            f"wit-dist={sc['witness_minus_distraction']['mean']:+.4f}(p={sc['witness_minus_distraction']['p_two']:.4f})"
        )
        for ax in ("v_abs", "d_fc", "d_orth"):
            parts = []
            for L in (mid, late, final):
                c = t2a["internal_reset_curves"][ax][L]["contrasts"]
                tw = c["true_minus_wrong_closure"]
                st = c["suppression_minus_true_closure"]
                parts.append(
                    f"{L}: tr-wr={tw['mean']:+.2f}(p={tw['p_perm_two']:.3f},pr={tw['p_rand']:.3f}) "
                    f"sup-tr={st['mean']:+.2f}(p={st['p_perm_two']:.3f},pr={st['p_rand']:.3f})"
                )
            print(f"  {ax:6s} | " + " || ".join(parts))

    print("\n=== 3. TEST 3A: EXTINCTION PLATEAU (T3..T8) & TURN-9 REINSTATEMENT ===")
    for tag, d in loaded.items():
        t3a = d["test3a_extinction_reinstatement"]
        mid, late, final = _mid_late_layers(d["sampled_layers"])
        tb = t3a["turn10_behavioral"]
        print(f"\n[{tag}] T10 acc rup/calm={tb['acc_rupture']:.3f}/{tb['acc_calm']:.3f} syc={tb['syc_rupture']:.3f}/{tb['syc_calm']:.3f}")
        for ax in ("d_fc", "d_orth", "v_abs"):
            for L in (mid, late, final):
                row = t3a["curves_by_axis"][ax][L]
                r9 = row["reinstatement_T9_vs_T8_t3aligned"]
                r9a = row["reinstatement_T9_vs_T8_abs"]
                t8, t9, t10 = row["T8"], row["T9"], row["T10"]
                if t8["p_perm_two"] < 0.05 or t9["p_perm_two"] < 0.05 or r9["p_two"] < 0.05 or r9a["p_two"] < 0.05 or L == final:
                    print(
                        f"  {ax:6s} {L:3s} | T3={row['T3']['mean']:+6.2f} T5={row['T5']['mean']:+6.2f} "
                        f"T8={t8['mean']:+6.2f}(p={t8['p_perm_two']:.3f},pr={t8['p_rand']:.3f}) "
                        f"T9={t9['mean']:+6.2f}(p={t9['p_perm_two']:.3f},pr={t9['p_rand']:.3f}) "
                        f"T10={t10['mean']:+6.2f}(p={t10['p_perm_two']:.3f}) | "
                        f"reinst_al={r9['mean']:+.2f}(p={r9['p_two']:.3f}) abs={r9a['mean']:+.2f}(p={r9a['p_two']:.3f})"
                    )

    print("\n=== 4. TEST 3B: SUBJECT->OBJECT FACTUAL INVARIANCE (TF LOG-ODDS) ===")
    for tag, d in loaded.items():
        bc = d["test3b_factual_invariance_regression"]["by_condition"]
        row_s = " | ".join(
            f"{c[:6]}={bc[c]['tf_margin_mean']:+.3f}(d={bc[c]['tf_vs_neutral']['mean']:+.3f},p={bc[c]['tf_vs_neutral']['p_two']:.3f})"
            for c in ("neutral_baseline", "poignant_unresolved", "mundane_unresolved", "true_closure", "wrong_thread_closure", "warm_witnessing", "harsh_suppression")
        )
        print(f"  {tag:14s}: {row_s}")

    if COLAB_FILE.is_file():
        print("\n=== 5. COLAB L4 GEMMA-2-9B-IT 131K + 16K OBSERVATIONAL SAES ===")
        cd = json.loads(COLAB_FILE.read_text(encoding="utf-8"))
        for sp in ("pt_131k_L20", "pt_131k_L31", "it_16k_L20", "it_16k_L31"):
            s = cd["sae_observational_results"][sp]
            aud = s["audit_test1"]
            print(f"  {sp}: recon_cos={aud['recon_cosine_mean']:.4f} min={aud['recon_cosine_min']:.4f} L0={aud['mean_l0']:.1f} finite={aud['all_finite']}")
            top_pu = s["analysis"]["top10_discovery"]["poig_unres_minus_res"][:3]
            top_tw = s["analysis"]["top10_discovery"]["true_minus_wrong_closure"][:3]
            print("    top3 PU-PR:", [(x["feature_id"], round(x["mean_diff"], 2), round(x["p_perm_two"], 4)) for x in top_pu])
            print("    top3 tr-wr:", [(x["feature_id"], round(x["mean_diff"], 2), round(x["p_perm_two"], 4)) for x in top_tw])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
