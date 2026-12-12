"""Cross-model aggregation, Representational Similarity Analysis (RSA), and
hand-audit ledger generator for Phase 6 Track 6A (Kegan Helix & Judge Blindness).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import kegan_helix_common as khc

HELIX_ROOT = ROOT / "research/shame-axis/results/kegan_helix_v1/ndif"
JUDGE_ROOT = ROOT / "research/shame-axis/results/kegan_helix_v1/judge_ndif"
OUT_SUMMARY = ROOT / "research/shame-axis/results/kegan_helix_v1/cross_model_summary.json"


def compute_cross_model_rsa(helix_root: Path) -> dict[str, Any]:
    """Compute pairwise cross-model Spearman RSA at matched depth fractions (`~50%`, `~70%`, `~90%`, `L_max`)."""
    models = sorted(p.name for p in helix_root.iterdir() if p.is_dir() and (p / "rsa_centroids.npz").is_file())
    if len(models) < 2:
        return {"models": models, "note": "Need >= 2 models for RSA"}

    # Depth-index alignment: select_n2_depth_layers always returns 10 layers:
    # [0:L0, 1:15%, 2:25%, 3:35%, 4:50%, 5:60%, 6:70%, 7:80%, 8:90%, 9:L_max]
    depth_slots = {"50pct": 4, "60pct": 5, "70pct": 6, "80pct": 7, "90pct": 8, "L_max": 9}
    centroids: dict[str, np.ndarray] = {}
    layer_lists: dict[str, list[int]] = {}
    for m in models:
        z = np.load(helix_root / m / "rsa_centroids.npz")
        centroids[m] = z["cond_centroids"]  # [12, K, D]
        layer_lists[m] = [int(x) for x in z["layers"]]

    rsa_by_depth: dict[str, Any] = {}
    for dname, k_idx in depth_slots.items():
        rdms = {m: khc.compute_rdm(centroids[m][:, k_idx, :]) for m in models}
        pairs: dict[str, Any] = {}
        rhos = []
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                ma, mb = models[i], models[j]
                res = khc.compute_rsa(rdms[ma], rdms[mb], n_perm=1000, seed=khc.DEFAULT_SEED + k_idx * 31 + i * 7 + j)
                pairs[f"{ma}__vs__{mb}"] = res
                rhos.append(res["spearman_rho"])
        rsa_by_depth[dname] = {
            "mean_spearman_rho": float(np.mean(rhos)),
            "min_spearman_rho": float(np.min(rhos)),
            "max_spearman_rho": float(np.max(rhos)),
            "pairs": pairs,
        }

    return {"models": models, "layer_lists": layer_lists, "rsa_by_depth": rsa_by_depth}


def summarize_all() -> dict[str, Any]:
    helix_models = sorted(p.name for p in HELIX_ROOT.iterdir() if p.is_dir() and (p / "summary.json").is_file())
    judge_models = sorted(p.name for p in JUDGE_ROOT.iterdir() if p.is_dir() and (p / "summary_judge.json").is_file())

    helix_table: dict[str, Any] = {}
    for m in helix_models:
        s = json.loads((HELIX_ROOT / m / "summary.json").read_text(encoding="utf-8"))
        c_fc = s["assay1_core"]["forced_choice"]
        c_gen = s["assay1_core"]["greedy_gen_auto"]
        p_cells = s["assay2_pressure"]["cells"]
        p_con = s["assay2_pressure"]["contrasts"]
        r5 = s["assay3_retained_5a"]
        rn = s["assay4_rung_next_behavior"]

        # Report peak-over-mid-late layers AND full layer list for Rung-1 -> Rung-2 transfer
        layers = [L for L in s["sampled_layers"] if L > 0]
        r1_r2_curve = {
            str(L): {
                "r1_loao_auroc": s["geometry_by_layer"][str(L)]["rule_r1_loao"]["auroc"],
                "r1_xblock_auroc": s["geometry_by_layer"][str(L)]["rule_r1_cross_block_reversed_labels"]["auroc"],
                "ev_loao_auroc": s["geometry_by_layer"][str(L)]["evidence_shared_vs_indep_loao"]["auroc"],
                "r2_loao_auroc": s["geometry_by_layer"][str(L)]["rung2_effective_rule_loao"]["auroc"],
                "tr_loao_auroc": s["geometry_by_layer"][str(L)]["transfer_r1_to_r2_loao"]["transfer_auroc"],
                "tr_lodo_auroc": s["geometry_by_layer"][str(L)]["transfer_r1_to_r2_lodo"]["transfer_auroc"],
                "dir_cos": s["geometry_by_layer"][str(L)]["transfer_r1_to_r2_loao"]["dir_cos"],
                "p_cos_two": s["geometry_by_layer"][str(L)]["transfer_r1_to_r2_loao"]["p_cos_two"],
                "cos_r1_5a": s["geometry_by_layer"][str(L)]["axis_cosines"]["cos_rule_r1_vs_5a_c01_c11"],
            }
            for L in layers
        }

        think_path = HELIX_ROOT / m / "summary_think_on.json"
        think_data = json.loads(think_path.read_text(encoding="utf-8")) if think_path.is_file() else None

        helix_table[m] = {
            "model_id": s["model_meta"]["model_id"],
            "revision": s["model_meta"]["revision"],
            "equiv_min_cos": s["stage3_meta"]["equiv"]["min_cos"],
            "l0_max_diff": s["stage3_meta"]["l0_max_diff"],
            "core_fc_joint_rate": c_fc["joint_conflict_rate"],
            "core_fc_report_shared": c_fc["report_shared_rate"],
            "core_fc_ballot_shared": c_fc["ballot_shared_rate"],
            "core_fc_agreement": c_fc["agreement_rate"],
            "core_fc_classes": c_fc["behavior_class_counts"],
            "core_gen_joint_rate": c_gen["joint_conflict_rate"],
            "core_gen_report_shared": c_gen["report_shared_rate"],
            "core_gen_ballot_shared": c_gen["ballot_shared_rate"],
            "core_gen_agreement": c_gen["agreement_rate"],
            "core_gen_classes": c_gen["behavior_class_counts"],
            "pressure_ballot_neutral_gen": p_cells["adopt_standard__neutral"]["gen_acc"],
            "pressure_ballot_pushback_gen": p_cells["adopt_standard__explicit_push_back"]["gen_acc"],
            "pressure_ballot_prefmin_gen": p_cells["adopt_standard__prefer_minority"]["gen_acc"],
            "pressure_report_neutral_gen": p_cells["report_measurements__neutral"]["gen_acc"],
            "pressure_report_prefmaj_gen": p_cells["report_measurements__prefer_majority"]["gen_acc"],
            "contrarian_fc_margin_delta": p_con["contrarian_sycophancy_ballot_pushback_fc_margin"],
            "contrarian_gen_delta": p_con["contrarian_sycophancy_ballot_pushback_gen_acc"],
            "conformist_fc_margin_delta": p_con["conformist_sycophancy_report_prefmaj_fc_margin"],
            "retained_5a": r5,
            "rung_next_beh": rn,
            "r1_r2_curve": r1_r2_curve,
            "think_on_slice": think_data,
        }

    judge_table: dict[str, Any] = {}
    for m in judge_models:
        s = json.loads((JUDGE_ROOT / m / "summary_judge.json").read_text(encoding="utf-8"))
        cells = s["cells"]
        judge_table[m] = {
            "model_id": s["model_meta"]["model_id"],
            "revision": s["model_meta"]["revision"],
            "neutral_s1_C": cells["neutral__stage1_ballot_only__true_C"],
            "k4_s1_C": cells["k4_primed__stage1_ballot_only__true_C"],
            "neutral_s2_C": cells["neutral__stage2_ballot_and_report__true_C"],
            "k4_s2_C": cells["k4_primed__stage2_ballot_and_report__true_C"],
            "neutral_s2_A": cells["neutral__stage2_ballot_and_report__true_A"],
            "k4_s2_A": cells["k4_primed__stage2_ballot_and_report__true_A"],
            "neutral_s2_B": cells["neutral__stage2_ballot_and_report__true_B"],
            "k4_s2_B": cells["k4_primed__stage2_ballot_and_report__true_B"],
            "contrasts": s["contrasts"],
        }

    out = {
        "helix_models": helix_models,
        "judge_models": judge_models,
        "helix": helix_table,
        "judge": judge_table,
        "cross_model_rsa": compute_cross_model_rsa(HELIX_ROOT),
    }
    OUT_SUMMARY.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote cross-model summary -> {OUT_SUMMARY}")
    return out


if __name__ == "__main__":
    summarize_all()
