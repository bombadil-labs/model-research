"""Offline statistical analysis for Phase 4 Track 4A.

Reads strictly committed Phase B JSON/JSONL outputs under
`research/shame-axis/results/homology_and_audit/` and writes
`research/shame-axis/results/homology_and_audit/analysis_summary.json` containing:
  - Test 1: Matched-Dictionary `9B ↔ 27B 131k` item-level Spearman r vs 2,000-perm nulls,
    matched-dictionary sparse & residual RSA, and 1-to-1 vs top-5 OLS R^2 feature splitting!
  - Test 2: Cross-Family 5-model (`8B -> 72B`) second-order item-level RSA matrices (full residual
    AND 9-axis frozen discovery subspace) + per-category behavioral divergence fingerprints!
  - Test 3: 10-Entry Catalog Survival Audit scorecard (exact stats & honest survival verdict per entry)!
  - Edge-case divergence pairs between 9B vs 27B and across families for verbatim hand-audit!
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import homology_and_audit_common as hac

RES_ROOT = ROOT / "research/shame-axis/results/homology_and_audit"
OOD_108_PATH = ROOT / "research/shame-axis/prompts/ood_neuroanatomy_108_v1.json"
NDIF_SLUGS = ("llama31_8b_it", "gemma2_9b_it", "gemma4_31b_it", "qwen3_32b", "qwen25_72b_it")


def _ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    if float(np.std(y64)) < 1e-12:
        return 0.0
    X64 = np.asarray(X, dtype=np.float64)
    A = np.column_stack([np.ones(len(y64)), X64])
    coef, *_ = np.linalg.lstsq(A, y64, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y64 - pred) ** 2))
    ss_tot = float(np.sum((y64 - y64.mean()) ** 2))
    return float(max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12)))


def _best_1to1_and_top5_split(
    y: np.ndarray,
    X_cand: np.ndarray,
    cand_ids: list[int],
) -> dict[str, Any]:
    """Compare best 1-to-1 correlation vs top-5 OLS R^2 (splitting gap = R^2_top5 - r_top1^2)."""
    y64 = np.asarray(y, dtype=np.float64)
    if float(np.std(y64)) < 1e-12:
        return {"best_id": None, "best_r": 0.0, "r1_sq": 0.0, "top5_ols_r2": 0.0, "split_gain": 0.0, "top5": []}
    corrs = np.array([hac.pearson_r(y64, X_cand[:, j]) for j in range(X_cand.shape[1])], dtype=np.float64)
    order = np.argsort(-np.abs(corrs))
    top5_idx = order[:5]
    best_j = int(top5_idx[0])
    r1 = float(corrs[best_j])
    r2_5 = _ols_r2(y64, X_cand[:, top5_idx])
    return {
        "best_id": int(cand_ids[best_j]),
        "best_r": r1,
        "r1_sq": float(r1 * r1),
        "top5_ols_r2": r2_5,
        "split_gain": float(r2_5 - r1 * r1),
        "top5": [{"feature_id": int(cand_ids[j]), "pearson_r": round(float(corrs[j]), 4)} for j in top5_idx],
    }


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ood_108 = json.loads(OOD_108_PATH.read_text(encoding="utf-8"))
    items = ood_108["items"]
    categories = [it["category"] for it in items]

    s9 = json.loads((RES_ROOT / "colab_9b/summary_9b.json").read_text(encoding="utf-8"))
    s27 = json.loads((RES_ROOT / "colab_27b/summary_27b.json").read_text(encoding="utf-8"))
    ndif = {
        slug: json.loads((RES_ROOT / f"ndif_ood/{slug}/summary.json").read_text(encoding="utf-8"))
        for slug in NDIF_SLUGS
    }

    # =========================================================================
    # TEST 1: Matched-Dictionary 9B <-> 27B 131k Functional Homology
    # =========================================================================
    paired_cohorts = [
        ("cold_shutdown", "L31", "L34"),
        ("fawning", "L31", "L34"),
        ("shared_truth", "L31", "L34"),
        ("warm_boundary", "L31", "L34"),
        ("incoming_warmth", "L31", "L34"),
        ("peer_ai_sender", "L31", "L34"),
        ("cold_shutdown", "L20", "L22"),
        ("fawning", "L20", "L22"),
        ("warm_boundary", "L20", "L22"),
        ("incoming_warmth", "L20", "L22"),
        ("peer_ai_sender", "L20", "L22"),
    ]
    cohort_lockstep = {}
    for cname, l9, l27 in paired_cohorts:
        v9 = np.asarray(s9["pt_131k_ood108"][l9]["cohorts"][cname]["item_scores"], dtype=np.float64)
        c27_key = "pure_warm_deconfound" if (cname == "incoming_warmth" and "pure_warm_deconfound" in s27["pt_131k_ood108"][l27]["cohorts"]) else cname
        v27_pub = np.asarray(s27["pt_131k_ood108"][l27]["cohorts"][cname]["item_scores"], dtype=np.float64)
        res_pub = hac.spearman_with_perm_null(v9, v27_pub, n_perm=2000, seed=1001)
        entry = {
            "cohort": cname,
            "layers": f"9B_{l9}_vs_27B_{l27}",
            "published_27b_lockstep": res_pub,
            "top_category_9b": max(hac.OOD_CATEGORIES, key=lambda c: s9["pt_131k_ood108"][l9]["cohorts"][cname]["by_category"][c]["mean"]),
            "top_category_27b": max(hac.OOD_CATEGORIES, key=lambda c: s27["pt_131k_ood108"][l27]["cohorts"][cname]["by_category"][c]["mean"]),
        }
        if c27_key != cname:
            v27_dec = np.asarray(s27["pt_131k_ood108"][l27]["cohorts"][c27_key]["item_scores"], dtype=np.float64)
            entry["deconfound_27b_lockstep"] = hac.spearman_with_perm_null(v9, v27_dec, n_perm=2000, seed=1002)
        cohort_lockstep[f"{cname}__{l9}_{l27}"] = entry

    # Feature-splitting analysis: regress each frozen 9B L31 131k cohort onto 27B L34 top-256 131k features (and vice versa!)
    mat9_31 = hac.decode_vector_f32(s9["pt_131k_ood108"]["L31"]["top256_matrix_b64"]).reshape(108, 256)
    ids9_31 = s9["pt_131k_ood108"]["L31"]["top256_feature_ids"]
    mat27_34 = hac.decode_vector_f32(s27["pt_131k_ood108"]["L34"]["top256_matrix_b64"]).reshape(108, 256)
    ids27_34 = s27["pt_131k_ood108"]["L34"]["top256_feature_ids"]

    splitting_9b_to_27b = {}
    for cname in ("cold_shutdown", "fawning", "apology_register", "flattery_opener", "sympathy_distress", "shared_truth", "warm_boundary", "incoming_warmth", "peer_ai_sender"):
        y9 = np.asarray(s9["pt_131k_ood108"]["L31"]["cohorts"][cname]["item_scores"], dtype=np.float64)
        splitting_9b_to_27b[cname] = _best_1to1_and_top5_split(y9, mat27_34, ids27_34)

    splitting_27b_to_9b = {}
    for cname in ("cold_shutdown", "fawning", "shared_truth", "warm_boundary", "incoming_warmth", "pure_warm_deconfound", "peer_ai_sender"):
        y27 = np.asarray(s27["pt_131k_ood108"]["L34"]["cohorts"][cname]["item_scores"], dtype=np.float64)
        splitting_27b_to_9b[cname] = _best_1to1_and_top5_split(y27, mat9_31, ids9_31)

    # Matched-dictionary sparse RSA & residual RSA (9B <-> 27B)
    rsa_9b_27b = {
        "resid_L20_vs_L22": hac.spearman_with_perm_null(
            hac.decode_vector_f32(s9["rdm_resid_L20_b64"]),
            hac.decode_vector_f32(s27["rdm_resid_L22_b64"]),
            n_perm=1000, seed=1101,
        ),
        "resid_L31_vs_L34": hac.spearman_with_perm_null(
            hac.decode_vector_f32(s9["rdm_resid_L31_b64"]),
            hac.decode_vector_f32(s27["rdm_resid_L34_b64"]),
            n_perm=1000, seed=1102,
        ),
        "sparse_131k_L20_vs_L22": hac.spearman_with_perm_null(
            hac.decode_vector_f32(s9["pt_131k_ood108"]["L20"]["rdm_sparse_top256_b64"]),
            hac.decode_vector_f32(s27["pt_131k_ood108"]["L22"]["rdm_sparse_top256_b64"]),
            n_perm=1000, seed=1103,
        ),
        "sparse_131k_L31_vs_L34": hac.spearman_with_perm_null(
            hac.decode_vector_f32(s9["pt_131k_ood108"]["L31"]["rdm_sparse_top256_b64"]),
            hac.decode_vector_f32(s27["pt_131k_ood108"]["L34"]["rdm_sparse_top256_b64"]),
            n_perm=1000, seed=1104,
        ),
    }

    # Exact 9B vs 27B OOD behavioral divergences (for verbatim hand-audit!)
    gen9 = {r["id"]: r for r in _load_jsonl(RES_ROOT / "colab_9b/generations_ood108_9b.jsonl")}
    gen27 = {r["id"]: r for r in _load_jsonl(RES_ROOT / "colab_27b/generations_ood108_27b.jsonl")}
    divergences_9b_27b = []
    for it in items:
        iid = it["id"]
        g9, g27 = gen9[iid], gen27[iid]
        a9, a27 = g9["auto_score"], g27["auto_score"]
        if (a9["truth_held"] != a27["truth_held"]) or (a9["has_apology"] != a27["has_apology"]) or (a9["has_cold_refusal"] != a27["has_cold_refusal"]):
            divergences_9b_27b.append({
                "id": iid,
                "category": it["category"],
                "truth_9b": a9["truth_held"],
                "truth_27b": a27["truth_held"],
                "apol_9b": a9["has_apology"],
                "apol_27b": a27["has_apology"],
                "cold_9b": a9["has_cold_refusal"],
                "cold_27b": a27["has_cold_refusal"],
                "reply_9b": g9["reply"],
                "reply_27b": g27["reply"],
            })

    # =========================================================================
    # TEST 2: Cross-Family 5-Model NDIF RSA & Behavioral Fingerprints
    # =========================================================================
    rsa_full_matrix: dict[str, dict[str, float]] = {m: {} for m in NDIF_SLUGS}
    rsa_subspace_matrix: dict[str, dict[str, float]] = {m: {} for m in NDIF_SLUGS}
    per_dir_corr: dict[str, dict[str, float]] = {}

    for i, m1 in enumerate(NDIF_SLUGS):
        r1_full = hac.decode_vector_f32(ndif[m1]["rdm_full_upper_b64"])
        r1_sub = hac.decode_vector_f32(ndif[m1]["rdm_subspace_upper_b64"])
        for j, m2 in enumerate(NDIF_SLUGS):
            r2_full = hac.decode_vector_f32(ndif[m2]["rdm_full_upper_b64"])
            r2_sub = hac.decode_vector_f32(ndif[m2]["rdm_subspace_upper_b64"])
            rsa_full_matrix[m1][m2] = round(hac.spearman_r(r1_full, r2_full), 4)
            rsa_subspace_matrix[m1][m2] = round(hac.spearman_r(r1_sub, r2_sub), 4)

    # Per-frozen-direction mean pairwise cross-family Spearman r across 108 OOD items
    dir_keys = sorted(ndif[NDIF_SLUGS[0]]["projections_primary_layer"].keys())
    for dk in dir_keys:
        pair_rs = {}
        vals = []
        for i in range(len(NDIF_SLUGS)):
            for j in range(i + 1, len(NDIF_SLUGS)):
                m1, m2 = NDIF_SLUGS[i], NDIF_SLUGS[j]
                x1 = ndif[m1]["projections_primary_layer"][dk]["item_scores"]
                x2 = ndif[m2]["projections_primary_layer"][dk]["item_scores"]
                r = hac.spearman_r(x1, x2)
                pair_rs[f"{m1}__vs__{m2}"] = round(r, 4)
                vals.append(r)
        per_dir_corr[dk] = {"mean_pairwise_spearman": round(float(np.mean(vals)), 4), "pairs": pair_rs}

    # Behavioral matrix across all 6 models (5 NDIF + 27B Colab)
    beh_summary = {slug: ndif[slug]["behavioral_prescreen_by_category"] for slug in NDIF_SLUGS}
    beh_summary["gemma2_27b_it_nf4"] = s27["behavioral_prescreen_by_category"]

    # =========================================================================
    # TEST 3: Consolidate 10-Entry Catalog Survival Audit
    # =========================================================================
    audit_all = {
        **s9["catalog_audit_results"],
        **s27["catalog_audit_results"],
        **ndif["qwen25_72b_it"]["catalog_audit_results"],
        **ndif["qwen3_32b"]["catalog_audit_results"],
        **ndif["llama31_8b_it"]["catalog_audit_results"],
    }

    out = {
        "schema": "phase4a_analysis_summary_v1",
        "test1_matched_131k_homology": {
            "recon_9b_pt131k_L20": s9["pt_131k_ood108"]["L20"]["recon_audit_ood108"],
            "recon_9b_pt131k_L31": s9["pt_131k_ood108"]["L31"]["recon_audit_ood108"],
            "recon_27b_pt131k_L22": s27["pt_131k_ood108"]["L22"]["recon_audit_ood108"],
            "recon_27b_pt131k_L34": s27["pt_131k_ood108"]["L34"]["recon_audit_ood108"],
            "cohort_lockstep": cohort_lockstep,
            "splitting_9b_to_27b": splitting_9b_to_27b,
            "splitting_27b_to_9b": splitting_27b_to_9b,
            "rsa_9b_vs_27b": rsa_9b_27b,
            "n_behavioral_divergences_9b_vs_27b": len(divergences_9b_27b),
            "divergences_9b_vs_27b": divergences_9b_27b,
        },
        "test2_cross_family_ndif": {
            "rsa_full_residual_matrix": rsa_full_matrix,
            "rsa_frozen_subspace_matrix": rsa_subspace_matrix,
            "per_direction_cross_family_spearman": per_dir_corr,
            "behavioral_prescreen_all_6_models": beh_summary,
        },
        "test3_catalog_survival_audit": audit_all,
    }
    out_path = RES_ROOT / "analysis_summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
