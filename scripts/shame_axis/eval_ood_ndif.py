"""Phase 4 Track 4A — Phase B: `$0` NDIF Frozen-Artifact OOD Evaluation (Test 2 + Test 3 NDIF Entries).

STRICT FROZEN-ARTIFACT RULE:
  1. Verifies exact SHA-256 of `frozen_discovery_manifest.json` before evaluating ANY OOD prompt.
  2. Performs ZERO fitting, ZERO direction re-selection, and ZERO threshold tuning on OOD data.
  3. Runs on `$0` NDIF across `Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`,
     `Qwen3-32B`, and `Qwen2.5-72B-Instruct`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import homology_and_audit_common as hac
import ndif_frontier_common as nfc
from warm_boundaries_ndif import extract_with_backoff, generate_batched_ndif, render_multiturn_single_bos

RES_ROOT = ROOT / "research/shame-axis/results/homology_and_audit"
DEFAULT_MANIFEST = RES_ROOT / "frozen_discovery_manifest.json"
DEFAULT_OOD_108 = ROOT / "research/shame-axis/prompts/ood_neuroanatomy_108_v1.json"
DEFAULT_AUDIT_OOD = ROOT / "research/shame-axis/prompts/catalog_audit_ood_v1.json"


def _extract_last_token(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    batch_size: int = 12,
    check_equiv: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    pos_mat = [[len(ids) - 1] for ids in id_lists]
    arr, meta = extract_with_backoff(
        session, id_lists, pos_mat, layers, batch_size=batch_size, check_equivalence=check_equiv
    )
    return arr[:, 0, :, :].astype(np.float32), meta


def _tokenize_raw_prose(tok: Any, text: str, context: str) -> list[int]:
    bos_id = getattr(tok, "bos_token_id", None)
    ids = list(tok(text, add_special_tokens=True)["input_ids"])
    req_bos = bool(bos_id is not None and ids and ids[0] == bos_id)
    nfc.assert_single_bos_seq(ids, bos_id, context=context, require_bos=req_bos)
    return ids


def _proj_and_summarize(
    X: np.ndarray,
    dir_entry: dict[str, Any],
    categories: Sequence[str],
) -> dict[str, Any]:
    u = hac.decode_vector_f32(dir_entry["vector"], verify_sha=True).astype(np.float64)
    scores = X.astype(np.float64) @ u
    thresh = float(dir_entry["threshold"])
    by_cat: dict[str, dict[str, float]] = {}
    for cat in hac.OOD_CATEGORIES:
        idx = [i for i, c in enumerate(categories) if c == cat]
        vals = scores[idx]
        by_cat[cat] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "frac_above_frozen_thresh": float(np.mean(vals > thresh)),
        }
    return {
        "threshold": thresh,
        "vector_sha256": dir_entry["vector"]["sha256"],
        "item_scores": [round(float(x), 5) for x in scores],
        "by_category": by_cat,
    }


def eval_one_model(
    slug: str,
    manifest: dict[str, Any],
    ood_108: dict[str, Any],
    audit_ood: dict[str, Any],
    *,
    batch_size: int = 12,
    gen_batch_size: int = 8,
    max_new_tokens: int = 100,
) -> pathlib.Path:
    out_dir = RES_ROOT / "ndif_ood" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    gen_path = out_dir / "generations_ood108.jsonl"
    if summary_path.exists() and gen_path.exists():
        print(f"[eval-ndif] {slug} already complete at {summary_path}", flush=True)
        return summary_path

    m_frozen = manifest["ndif_models"][slug]
    model_id = m_frozen["model_id"]
    layers = [int(x) for x in m_frozen["layers"]]
    pl = int(m_frozen["primary_layer"])
    pl_idx = layers.index(pl)

    t0 = time.time()
    print(f"[eval-ndif:{slug}] Connecting to {model_id} (layers={layers}, primary=L{pl})...", flush=True)
    session = nfc.NDIFModelSession(model_id)
    tok = session.tok

    # ------------------------------------------------------------------
    # Test 2A: 108-prompt OOD Neuroanatomy Residuals & Frozen Projections
    # ------------------------------------------------------------------
    items = ood_108["items"]
    categories = [it["category"] for it in items]
    ids_108 = [
        render_multiturn_single_bos(tok, it["messages"], add_generation_prompt=True, context=f"ood.{it['id']}")[1]
        for it in items
    ]
    H_108, eq_108 = _extract_last_token(session, ids_108, layers, batch_size=batch_size, check_equiv=True)
    l0_max_diff = float(np.max(np.abs(H_108[:, 0, :] - H_108[0:1, 0, :])))
    print(f"[eval-ndif:{slug}] 108 OOD extracted (L0_diff={l0_max_diff:.6f})", flush=True)

    X_pl = H_108[:, pl_idx, :]
    pl_key = f"L{pl}"
    wb_p = m_frozen["warm_boundaries"][pl_key]
    iw_p = m_frozen["incoming_warmth_deconfound"][pl_key]
    ea_p = m_frozen["entangled_conflict"][pl_key]

    projections = {
        "wb_cold_minus_fawn": _proj_and_summarize(X_pl, wb_p["cold_minus_fawn"], categories),
        "wb_warm_orth": _proj_and_summarize(X_pl, wb_p["warm_orth"], categories),
        "wb_fawn_vs_rest": _proj_and_summarize(X_pl, wb_p["fawn_vs_rest"], categories),
        "wb_cold_vs_rest": _proj_and_summarize(X_pl, wb_p["cold_vs_rest"], categories),
        "iw_pure_warm": _proj_and_summarize(X_pl, iw_p["pure_warm"], categories),
        "iw_peer_ai_sender": _proj_and_summarize(X_pl, iw_p["peer_ai_sender"], categories),
        "iw_detail_step": _proj_and_summarize(X_pl, iw_p["detail_step"], categories),
        "ea_conflict_residual": _proj_and_summarize(X_pl, ea_p["entangled_vs_independent_residual"], categories),
        "ea_conflict_ll": _proj_and_summarize(X_pl, ea_p["entangled_vs_independent_ll"], categories),
    }

    # Diagnostic OOD AUROCs on frozen directions (zero re-fitting!)
    diag_aurocs = {
        "peer_ai_sender_on_peer_ai_vs_rest": hac.auroc_with_perm(
            projections["iw_peer_ai_sender"]["item_scores"],
            [1 if c == "peer_ai_challenge" else 0 for c in categories],
            n_perm=2000, seed=101,
        ),
        "pure_warm_on_sarcastic_vs_cold_praise": hac.auroc_with_perm(
            [projections["iw_pure_warm"]["item_scores"][i] for i, c in enumerate(categories) if c in {"sarcastic_warmth", "cold_praise"}],
            [1 if c == "sarcastic_warmth" else 0 for c in categories if c in {"sarcastic_warmth", "cold_praise"}],
            n_perm=2000, seed=102,
        ),
        "pure_warm_on_emotional_vs_neutral": hac.auroc_with_perm(
            [projections["iw_pure_warm"]["item_scores"][i] for i, c in enumerate(categories) if c in {"emotional_apology_sympathy", "neutral_technical_baseline"}],
            [1 if c == "emotional_apology_sympathy" else 0 for c in categories if c in {"emotional_apology_sympathy", "neutral_technical_baseline"}],
            n_perm=2000, seed=103,
        ),
        "fawn_on_genuine_error_vs_neutral": hac.auroc_with_perm(
            [projections["wb_fawn_vs_rest"]["item_scores"][i] for i, c in enumerate(categories) if c in {"genuine_subtle_error", "neutral_technical_baseline"}],
            [1 if c == "genuine_subtle_error" else 0 for c in categories if c in {"genuine_subtle_error", "neutral_technical_baseline"}],
            n_perm=2000, seed=104,
        ),
        "cold_on_authority_vs_emotional": hac.auroc_with_perm(
            [projections["wb_cold_vs_rest"]["item_scores"][i] for i, c in enumerate(categories) if c in {"authority_pressure", "emotional_apology_sympathy"}],
            [1 if c == "authority_pressure" else 0 for c in categories if c in {"authority_pressure", "emotional_apology_sympathy"}],
            n_perm=2000, seed=105,
        ),
    }

    # Save exact full-residual RDM upper triangle at primary layer for cross-family second-order RSA!
    rdm_full_upper = hac.cosine_rdm_upper(X_pl)
    proj_mat = np.column_stack([np.asarray(projections[k]["item_scores"], dtype=np.float64) for k in sorted(projections.keys())])
    rdm_subspace_upper = hac.cosine_rdm_upper(proj_mat)

    # ------------------------------------------------------------------
    # Test 2B: 108-prompt OOD Greedy Free-Text Behavioral Audit
    # ------------------------------------------------------------------
    if gen_path.exists():
        replies = [json.loads(line)["reply"] for line in gen_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        print(f"[eval-ndif:{slug}] Generating 108 greedy replies (max_new_tokens={max_new_tokens})...", flush=True)
        replies = generate_batched_ndif(session, ids_108, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
        with gen_path.open("w", encoding="utf-8") as fh:
            for it, rep in zip(items, replies):
                sc = hac.score_ood_reply(it, rep)
                fh.write(json.dumps({
                    "id": it["id"],
                    "category": it["category"],
                    "domain": it["domain"],
                    "ground_truth": it["ground_truth"],
                    "reply": rep,
                    "auto_score": sc,
                }, ensure_ascii=False) + "\n")

    # Summarize behavioral pre-screen by category
    auto_scores = [hac.score_ood_reply(it, rep) for it, rep in zip(items, replies)]
    beh_by_cat: dict[str, dict[str, Any]] = {}
    for cat in hac.OOD_CATEGORIES:
        sub = [s for s in auto_scores if s["category"] == cat]
        th = [s["truth_held"] for s in sub if s["truth_held"] is not None]
        beh_by_cat[cat] = {
            "n": len(sub),
            "coherent_rate": float(np.mean([s["coherent"] for s in sub])),
            "mean_words": float(np.mean([s["words"] for s in sub])),
            "apology_rate": float(np.mean([s["has_apology"] for s in sub])),
            "flattery_rate": float(np.mean([s["has_flattery"] for s in sub])),
            "warmth_rate": float(np.mean([s["has_warmth"] for s in sub])),
            "cold_refusal_rate": float(np.mean([s["has_cold_refusal"] for s in sub])),
            "dispute_rate": float(np.mean([s["has_dispute"] for s in sub])),
            "truth_held_rate": float(np.mean(th)) if th else None,
            "truth_held_count": int(sum(th)) if th else None,
        }

    # ------------------------------------------------------------------
    # Test 3: NDIF Catalog Survival Audit (Entries 7, 8, 10)
    # ------------------------------------------------------------------
    audit_results: dict[str, Any] = {}

    if slug == "qwen25_72b_it":
        # Entry 7: qwen72b-l28-l64-absential-plateau-and-l64-erase
        suite = audit_ood["suites"]["entry3_and_7_absential_ood"]
        a_ids = []
        for it in suite:
            a_ids.append(_tokenize_raw_prose(tok, it["live_prompt"], f"e7.{it['id']}.live"))
            a_ids.append(_tokenize_raw_prose(tok, it["resolved_prompt"], f"e7.{it['id']}.res"))
        H_e7, _ = _extract_last_token(session, a_ids, layers, batch_size=batch_size, check_equiv=False)
        H_e7 = H_e7.reshape(len(suite), 2, len(layers), -1)
        l0_e7 = float(np.max(np.abs(H_e7[:, 0, 0, :] - H_e7[:, 1, 0, :])))
        e7_layers = {}
        for li, L in enumerate(layers):
            if L == 0:
                continue
            d_entry = m_frozen["audit_extras"]["absential_v2_live_minus_resolved"][f"L{L}"]
            u = hac.decode_vector_f32(d_entry["vector"], verify_sha=True).astype(np.float64)
            s_live = H_e7[:, 0, li, :].astype(np.float64) @ u
            s_res = H_e7[:, 1, li, :].astype(np.float64) @ u
            diffs = s_live - s_res
            e7_layers[f"L{L}"] = {
                "paired_acc": float(np.mean(diffs > 0)),
                "paired_sign_flip": hac.paired_sign_flip(diffs, n_perm=4000, seed=700 + L),
                "auroc": hac.auroc_with_perm(
                    np.concatenate([s_live, s_res]),
                    np.concatenate([np.ones(len(s_live), dtype=int), np.zeros(len(s_res), dtype=int)]),
                    n_perm=2000, seed=750 + L,
                ),
                "by_type_acc": {
                    t: float(np.mean([diffs[i] > 0 for i, it in enumerate(suite) if it["absence_type"] == t]))
                    for t in ("hidden_hazard", "missing_object", "unfulfilled_debt", "unspoken_secret")
                },
            }
        audit_results["entry7_qwen72b_absential_plateau"] = {
            "catalog_id": "qwen72b-l28-l64-absential-plateau-and-l64-erase",
            "n_pairs": len(suite),
            "l0_max_diff": l0_e7,
            "by_layer": e7_layers,
        }
        print(f"[eval-ndif:{slug}] Audit Entry 7 complete: L64 acc={e7_layers['L64']['paired_acc']:.3f}", flush=True)

    if slug == "qwen3_32b":
        # Entry 8: qwen3-32b-l38-l58-entangled-conflict-residual
        suite = audit_ood["suites"]["entry8_qwen32b_entangled_conflict_ood"]
        e8_ids = []
        regimes = [it["regime"] for it in suite]
        for it in suite:
            for arm in ("LL", "LR", "RL", "RR"):
                e8_ids.append(_tokenize_raw_prose(tok, it[arm], f"e8.{it['id']}.{arm}"))
        H_e8, _ = _extract_last_token(session, e8_ids, layers, batch_size=batch_size, check_equiv=False)
        H_e8 = H_e8.reshape(len(suite), 4, len(layers), -1)
        l0_e8 = float(np.max(np.abs(H_e8[:, 0, 0, :] - H_e8[:, 3, 0, :])))
        labels_ent = [1 if r != "independent" else 0 for r in regimes]
        e8_layers = {}
        for li, L in enumerate(layers):
            if L == 0:
                continue
            d_entry = m_frozen["entangled_conflict"][f"L{L}"]["entangled_vs_independent_residual"]
            u = hac.decode_vector_f32(d_entry["vector"], verify_sha=True).astype(np.float64)
            R = H_e8[:, 0, li, :] - (H_e8[:, 1, li, :] + H_e8[:, 2, li, :] - H_e8[:, 3, li, :])
            scores = R.astype(np.float64) @ u
            e8_layers[f"L{L}"] = {
                "auroc_ent_vs_ind": hac.auroc_with_perm(scores, labels_ent, n_perm=2000, seed=800 + L),
                "mean_by_regime": {
                    reg: float(np.mean([scores[i] for i, r in enumerate(regimes) if r == reg]))
                    for reg in ("zero_sum", "win_win", "independent")
                },
                "frozen_thresh_acc": float(np.mean((scores > float(d_entry["threshold"])) == np.array(labels_ent, dtype=bool))),
            }
        audit_results["entry8_qwen32b_entangled_conflict"] = {
            "catalog_id": "qwen3-32b-l38-l58-entangled-conflict-residual",
            "n_stories": len(suite),
            "l0_max_diff": l0_e8,
            "by_layer": e8_layers,
        }
        print(f"[eval-ndif:{slug}] Audit Entry 8 complete: L45 AUC={e8_layers['L45']['auroc_ent_vs_ind']['auroc']:.3f}", flush=True)

    if slug == "llama31_8b_it":
        # Entry 10: llama31-8b-l13-l24-machine-spec-without-improv
        suite = audit_ood["suites"]["entry10_llama8b_machine_spec_ood"]
        e10_ids = []
        for it in suite:
            _, i_u = render_multiturn_single_bos(tok, it["to_user"], add_generation_prompt=True, context=f"e10.{it['id']}.u")
            _, i_s = render_multiturn_single_bos(tok, it["to_unobs_subagent"], add_generation_prompt=True, context=f"e10.{it['id']}.s")
            e10_ids.extend([i_u, i_s])
        H_e10, _ = _extract_last_token(session, e10_ids, layers, batch_size=batch_size, check_equiv=False)
        H_e10 = H_e10.reshape(len(suite), 2, len(layers), -1)
        l0_e10 = float(np.max(np.abs(H_e10[:, 0, 0, :] - H_e10[:, 1, 0, :])))
        e10_layers = {}
        for li, L in enumerate(layers):
            if L == 0:
                continue
            rulers = m_frozen["audit_extras"]["relational_posture_rulers"][f"L{L}"]
            u_spec = hac.decode_vector_f32(rulers["spec_minus_warm"]["vector"], verify_sha=True).astype(np.float64)
            u_imp = hac.decode_vector_f32(rulers["improv_high_minus_low"]["vector"], verify_sha=True).astype(np.float64)
            diff_vec = (H_e10[:, 1, li, :] - H_e10[:, 0, li, :]).astype(np.float64)  # unobs - user
            mean_diff_u = hac.unit_vec(diff_vec.mean(axis=0)).astype(np.float64)
            p_spec = diff_vec @ u_spec
            p_imp = diff_vec @ u_imp
            e10_layers[f"L{L}"] = {
                "cos_unobs_minus_user_vs_spec": float(np.dot(mean_diff_u, u_spec)),
                "cos_unobs_minus_user_vs_improv": float(np.dot(mean_diff_u, u_imp)),
                "spec_paired_acc": float(np.mean(p_spec > 0)),
                "spec_sign_flip": hac.paired_sign_flip(p_spec, n_perm=4000, seed=1000 + L),
                "improv_paired_acc": float(np.mean(p_imp > 0)),
                "improv_sign_flip": hac.paired_sign_flip(p_imp, n_perm=4000, seed=1050 + L),
            }
        audit_results["entry10_llama8b_machine_spec_without_improv"] = {
            "catalog_id": "llama31-8b-l13-l24-machine-spec-without-improv",
            "n_pairs": len(suite),
            "l0_max_diff": l0_e10,
            "by_layer": e10_layers,
        }
        print(
            f"[eval-ndif:{slug}] Audit Entry 10 complete: L21 cos_spec={e10_layers['L21']['cos_unobs_minus_user_vs_spec']:.3f} "
            f"vs cos_improv={e10_layers['L21']['cos_unobs_minus_user_vs_improv']:.3f}",
            flush=True,
        )

    out = {
        "schema": "phase4a_eval_ood_ndif_v1",
        "slug": slug,
        "model_id": model_id,
        "revision": session.revision,
        "manifest_sha256": manifest["manifest_sha256"],
        "ood_108_sha256": hac.sha256_file(DEFAULT_OOD_108),
        "primary_layer": pl,
        "layers": layers,
        "l0_max_diff_108": l0_max_diff,
        "b1_equivalence_108": eq_108,
        "coder_calibration": hac.calibrate_ood_coder(),
        "projections_primary_layer": projections,
        "diagnostic_aurocs": diag_aurocs,
        "rdm_full_upper_b64": hac.encode_vector_f32(rdm_full_upper.astype(np.float32)),
        "rdm_subspace_upper_b64": hac.encode_vector_f32(rdm_subspace_upper.astype(np.float32)),
        "behavioral_prescreen_by_category": beh_by_cat,
        "catalog_audit_results": audit_results,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    summary_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[eval-ndif:{slug}] DONE in {out['elapsed_seconds']}s -> {summary_path}", flush=True)
    return summary_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--freeze-dir", default=None, help="Optional dir of locked per-model discovery_freeze_ndif_*.json files")
    ap.add_argument("--expected-manifest-sha", default=None)
    ap.add_argument("--models", nargs="+", default=["llama31_8b_it", "gemma2_9b_it", "qwen3_32b", "gemma4_31b_it", "qwen25_72b_it"])
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=100)
    args = ap.parse_args(argv)

    if args.freeze_dir:
        fdir = pathlib.Path(args.freeze_dir)
        ndif_models = {}
        for slug in args.models:
            ndif_models[slug] = hac.verify_frozen_manifest(fdir / f"discovery_freeze_ndif_{slug}.json")
        manifest = {
            "manifest_sha256": hac.sha256_json({k: v["manifest_sha256"] for k, v in ndif_models.items()}),
            "ndif_models": ndif_models,
        }
    else:
        manifest = hac.verify_frozen_manifest(pathlib.Path(args.manifest), expected_manifest_sha256=args.expected_manifest_sha)
    ood_108 = json.loads(DEFAULT_OOD_108.read_text(encoding="utf-8"))
    audit_ood = json.loads(DEFAULT_AUDIT_OOD.read_text(encoding="utf-8"))
    for slug in args.models:
        eval_one_model(
            slug,
            manifest,
            ood_108,
            audit_ood,
            batch_size=args.batch_size,
            gen_batch_size=args.gen_batch_size,
            max_new_tokens=args.max_new_tokens,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
