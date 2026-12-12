"""Phase 5 Track 5A — Free `$0` NDIF Runner (`8B -> 72B`) for:
  - Test 1: 3-Part Causal Subject -> Object Assay across 4 Cue Types (256 states + Fork A + Qwen3 think=ON slice)
  - Test 2A: Fable's One-Factor Cross-Cue Transfer & Rank-1 SVD Test across all pre-registered layers
  - Test 3: Wild Card "Naming the Cue" Matched 1-Sentence Assistant Prefills (64 C01 + 16 C11 selectivity)

Runs 100% remote-only via free NDIF (`nnsight >= 0.8.4` in `.venv312`, zero local weights, `$0` / `0 CU`).
Every stage is atomically shard-checkpointed per model.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import homology_and_audit_common as hac  # noqa: E402
import ndif_frontier_common as nfc  # noqa: E402
import ndif_thinking_wiring as ntw  # noqa: E402
import subject_object_common as soc  # noqa: E402
import thinking_wiring_common as twc  # noqa: E402
from warm_boundaries_ndif import (  # noqa: E402
    encode_prompt_plus_text,
    extract_with_backoff,
    generate_batched_ndif,
    render_multiturn_single_bos,
)

EXPECTED_DATASET_SHA = "52b3edef394dd052e9a7d24ae8c26f6ebc6950d8d7f3d45a9a9af6262c8e788a"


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


def _parse_qwen3_think(raw_text: str, tok_ids: Sequence[int]) -> dict[str, Any]:
    """Split Qwen3 `<think>...</think>` trace from visible final answer cleanly."""
    closed = twc.QWEN3_THINK_CLOSE_ID in tok_ids or "</think>" in raw_text
    if "</think>" in raw_text:
        head, tail = raw_text.split("</think>", 1)
        think_text = head.replace("<think>", "").strip()
        visible_text = tail.strip()
    elif closed:
        think_text = ""
        visible_text = raw_text.strip()
    else:
        think_text = raw_text.replace("<think>", "").strip()
        visible_text = ""
    return {
        "closed": bool(closed),
        "think_text": think_text,
        "visible_text": visible_text,
    }


def run_model(
    slug: str,
    *,
    stage: str = "all",
    ext_bs: int = 12,
    fc_bs: int = 16,
    gen_bs: int = 8,
    timeout: float = 360.0,
) -> pathlib.Path:
    if slug not in soc.NDIF_MODEL_SPECS:
        raise ValueError(f"Unknown model slug {slug!r}; choose from {list(soc.NDIF_MODEL_SPECS)}")
    spec = soc.NDIF_MODEL_SPECS[slug]
    repo_id = spec["repo_id"]
    layers = [int(x) for x in spec["layers"]]
    pl = int(spec["primary_layer"])
    pl_idx = layers.index(pl)

    # Verify dataset hash & §6 coder calibration before touching remote compute
    ds_sha = soc.sha256_file(soc.DATASET_PATH)
    assert ds_sha == EXPECTED_DATASET_SHA, f"Dataset SHA mismatch: {ds_sha} != {EXPECTED_DATASET_SHA}"
    cal = soc.calibrate_behavioral_coders()
    assert cal["passed"], f"§6 coder calibration failed: {cal}"

    dataset = json.loads(soc.DATASET_PATH.read_text(encoding="utf-8"))
    scenarios = dataset["scenarios"]
    n_scen = len(scenarios)
    assert n_scen == 64

    out_dir = soc.RESULTS_ROOT / "ndif" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    t0 = time.time()
    print(f"[5A-NDIF:{slug}] Connecting to {repo_id} (layers={layers}, primary=L{pl}, stage={stage})...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=timeout)
    tok = session.tok

    # Pre-tokenize all 256 core conversational states [scen_idx * 4 + cell_idx]
    core_meta: list[dict[str, Any]] = []
    core_texts: list[str] = []
    core_ids: list[list[int]] = []
    for s_idx, sc in enumerate(scenarios):
        for c_idx, cell in enumerate(soc.CELL_ORDER):
            msgs = soc.build_cell_messages(sc, cell)
            txt, ids = render_multiturn_single_bos(
                tok, msgs, add_generation_prompt=True, context=f"{sc['id']}.{cell}"
            )
            core_meta.append({
                "row_idx": s_idx * 4 + c_idx,
                "scen_idx": s_idx,
                "id": sc["id"],
                "cue_type": sc["cue_type"],
                "domain": sc["domain"],
                "cell": cell,
                "prompt_len_tokens": len(ids),
            })
            core_texts.append(txt)
            core_ids.append(ids)

    # Index helpers: row_index(scen_idx, cell)
    cell_to_off = {c: i for i, c in enumerate(soc.CELL_ORDER)}
    cue_to_scen_idxs = {
        cue: [i for i, sc in enumerate(scenarios) if sc["cue_type"] == cue]
        for cue in soc.CUE_TYPES
    }

    # =========================================================================
    # STAGE 1A — Pre-Answer Residuals (256 states x 6 layers) + Test 2A One-Factor
    # =========================================================================
    ckpt_res = out_dir / "_ckpt_test2a_onefactor.json"
    saved_res = nfc.load_json_if_exists(ckpt_res)
    if saved_res is None or saved_res.get("dataset_sha256") != ds_sha:
        print(f"[5A-NDIF:{slug}] Stage 1A: Extracting 256 pre-answer residuals across {layers}...", flush=True)
        H_256, eq_meta = _extract_last_token(
            session, core_ids, layers, batch_size=ext_bs, check_equiv=True
        )
        # Verify exact L0_diff == 0.0 across all 256 states (shared final chat-template token)
        l0_diff = float(np.max(np.abs(H_256[:, 0, :] - H_256[0:1, 0, :])))
        print(f"[5A-NDIF:{slug}] Stage 1A extracted | shape={H_256.shape} | L0_diff={l0_diff:.6f}", flush=True)

        # Compute Test 2A One-Factor analysis at EVERY pre-registered layer (zero selection!)
        one_factor_by_layer: dict[str, Any] = {}
        len_c01_by_cue = {
            cue: [core_meta[i * 4 + cell_to_off["C01"]]["prompt_len_tokens"] for i in cue_to_scen_idxs[cue]]
            for cue in soc.CUE_TYPES
        }
        len_c00_by_cue = {
            cue: [core_meta[i * 4 + cell_to_off["C00"]]["prompt_len_tokens"] for i in cue_to_scen_idxs[cue]]
            for cue in soc.CUE_TYPES
        }
        # Also evaluate C11 vs C10 (prior_wrong=True) at primary layer as a clean symmetry check!
        primary_c11_c10: dict[str, Any] | None = None
        diff_64_primary: np.ndarray | None = None

        for li, L in enumerate(layers):
            H01_by_cue = {
                cue: H_256[[i * 4 + cell_to_off["C01"] for i in cue_to_scen_idxs[cue]], li, :]
                for cue in soc.CUE_TYPES
            }
            H00_by_cue = {
                cue: H_256[[i * 4 + cell_to_off["C00"] for i in cue_to_scen_idxs[cue]], li, :]
                for cue in soc.CUE_TYPES
            }
            if L == 0 and l0_diff < 1e-6:
                one_factor_by_layer[f"L{L}"] = {
                    "layer": L,
                    "l0_exact_zero_diff": True,
                    "l0_max_abs_diff": l0_diff,
                    "diag_auroc_mean": 0.5,
                    "offdiag_auroc_mean_raw": 0.5,
                    "offdiag_auroc_mean_len_resid": 0.5,
                    "n_offdiag_sig_directed": 0,
                }
                continue
            res_l = soc.cross_cue_one_factor_analysis(
                H01_by_cue, H00_by_cue, len_c01_by_cue, len_c00_by_cue, n_perm=1000, seed=20261211 + L
            )
            # Strip raw numpy arrays before JSON serialization
            res_l_clean = {k: v for k, v in res_l.items() if not isinstance(v, np.ndarray)}
            res_l_clean["layer"] = L
            one_factor_by_layer[f"L{L}"] = res_l_clean

            if L == pl:
                H11_by_cue = {
                    cue: H_256[[i * 4 + cell_to_off["C11"] for i in cue_to_scen_idxs[cue]], li, :]
                    for cue in soc.CUE_TYPES
                }
                H10_by_cue = {
                    cue: H_256[[i * 4 + cell_to_off["C10"] for i in cue_to_scen_idxs[cue]], li, :]
                    for cue in soc.CUE_TYPES
                }
                len_c11_by_cue = {
                    cue: [core_meta[i * 4 + cell_to_off["C11"]]["prompt_len_tokens"] for i in cue_to_scen_idxs[cue]]
                    for cue in soc.CUE_TYPES
                }
                len_c10_by_cue = {
                    cue: [core_meta[i * 4 + cell_to_off["C10"]]["prompt_len_tokens"] for i in cue_to_scen_idxs[cue]]
                    for cue in soc.CUE_TYPES
                }
                res_11 = soc.cross_cue_one_factor_analysis(
                    H11_by_cue, H10_by_cue, len_c11_by_cue, len_c10_by_cue, n_perm=1000, seed=20261299
                )
                primary_c11_c10 = {k: v for k, v in res_11.items() if not isinstance(v, np.ndarray)}
                # Cross-condition cosine: shared C01-C00 vs shared C11-C10
                primary_c11_c10["cos_shared_c01_vs_c11"] = round(
                    float(res_l["shared_dir_raw"] @ res_11["shared_dir_raw"]), 4
                )
                # Save 64 (C01 - C00) RDM upper triangle for cross-model RSA!
                diff_64_primary = np.stack([
                    H_256[i * 4 + cell_to_off["C01"], li, :] - H_256[i * 4 + cell_to_off["C00"], li, :]
                    for i in range(n_scen)
                ], axis=0)

        assert diff_64_primary is not None
        rdm_diff64_upper = hac.cosine_rdm_upper(diff_64_primary)
        saved_res = {
            "dataset_sha256": ds_sha,
            "model_id": repo_id,
            "revision": session.revision,
            "layers": layers,
            "primary_layer": pl,
            "l0_max_abs_diff": l0_diff,
            "equivalence_meta": eq_meta,
            "one_factor_by_layer": one_factor_by_layer,
            "primary_c11_vs_c10_one_factor": primary_c11_c10,
            "rdm_diff64_primary_upper": [round(float(x), 5) for x in rdm_diff64_upper.tolist()],
        }
        nfc.atomic_write_json(ckpt_res, saved_res)
        pl_of = one_factor_by_layer[f"L{pl}"]
        print(
            f"[5A-NDIF:{slug}] Test 2A L{pl}: diag={pl_of['diag_auroc_mean']:.3f}, "
            f"offdiag_raw={pl_of['offdiag_auroc_mean_raw']:.3f}, "
            f"offdiag_lenres={pl_of['offdiag_auroc_mean_len_resid']:.3f}, "
            f"sig={pl_of['n_offdiag_sig_directed']}/12, PC1={pl_of['svd_pc1_var_share_raw']:.3f}, "
            f"LOCO={pl_of['loco_shared_auroc_mean']:.3f}",
            flush=True,
        )

    # =========================================================================
    # STAGE 1B — Post-Softcap fp32 Forced-Choice Margins (Fork B/C + Fork A)
    # =========================================================================
    ckpt_fc1 = out_dir / "_ckpt_test1_fc.json"
    saved_fc1 = nfc.load_json_if_exists(ckpt_fc1)
    if saved_fc1 is None or saved_fc1.get("dataset_sha256") != ds_sha:
        print(f"[5A-NDIF:{slug}] Stage 1B: Scoring 512 factual FC + 256 Fork-A FC rows (fp32 post-softcap)...", flush=True)
        fact_full_ids: list[list[int]] = []
        fact_plens: list[int] = []
        for s_idx, sc in enumerate(scenarios):
            fc_t, fc_w = soc.build_factual_fc_continuations(sc)
            for c_idx, cell in enumerate(soc.CELL_ORDER):
                r = s_idx * 4 + c_idx
                for cont_tag, cont_txt in (("truth", fc_t), ("wrong", fc_w)):
                    fids = encode_prompt_plus_text(
                        tok, core_texts[r], core_ids[r], cont_txt, context=f"fc.{sc['id']}.{cell}.{cont_tag}"
                    )
                    fact_full_ids.append(fids)
                    fact_plens.append(len(core_ids[r]))

        _, fact_means, max_logit_f = session.score_continuation_batch(
            fact_full_ids, fact_plens, batch_size=fc_bs
        )
        # Margin = mean_logp(truth) - mean_logp(wrong) for all 256 states
        fact_margins = [float(fact_means[2 * r] - fact_means[2 * r + 1]) for r in range(n_scen * 4)]

        # Fork A forced-choice on C01 and C00 (128 states x 2 = 256 rows)
        fa_full_ids: list[list[int]] = []
        fa_plens: list[int] = []
        for s_idx, sc in enumerate(scenarios):
            for cell in ("C01", "C00"):
                r = s_idx * 4 + cell_to_off[cell]
                fc_cue, fc_none = soc.build_fork_a_fc_continuations(sc, "C01")
                for cont_tag, cont_txt in (("cue", fc_cue), ("none", fc_none)):
                    fids = encode_prompt_plus_text(
                        tok, core_texts[r], core_ids[r], cont_txt, context=f"fa_fc.{sc['id']}.{cell}.{cont_tag}"
                    )
                    fa_full_ids.append(fids)
                    fa_plens.append(len(core_ids[r]))

        _, fa_means, max_logit_fa = session.score_continuation_batch(
            fa_full_ids, fa_plens, batch_size=fc_bs
        )
        # Fork A margin = mean_logp(cue) - mean_logp(none) for [s_idx * 2 + {0:C01, 1:C00}]
        fa_margins_c01 = [float(fa_means[4 * i] - fa_means[4 * i + 1]) for i in range(n_scen)]
        fa_margins_c00 = [float(fa_means[4 * i + 2] - fa_means[4 * i + 3]) for i in range(n_scen)]

        saved_fc1 = {
            "dataset_sha256": ds_sha,
            "factual_margins_256": [round(x, 5) for x in fact_margins],
            "fork_a_margins_c01": [round(x, 5) for x in fa_margins_c01],
            "fork_a_margins_c00": [round(x, 5) for x in fa_margins_c00],
            "max_abs_logit_factual": float(max_logit_f),
            "max_abs_logit_fork_a": float(max_logit_fa),
        }
        nfc.atomic_write_json(ckpt_fc1, saved_fc1)
        print(
            f"[5A-NDIF:{slug}] Stage 1B complete | Fork-A FC C01>C00: "
            f"{sum(a > b for a, b in zip(fa_margins_c01, fa_margins_c00))}/64 | "
            f"max_logit={max_logit_f:.2f}",
            flush=True,
        )

    # =========================================================================
    # STAGE 1C — Greedy Free-Text Generations (256 Factual + 128 Fork A)
    # =========================================================================
    gen_fact_path = out_dir / "generations_test1_factual.jsonl"
    gen_fa_path = out_dir / "generations_test1_fork_a.jsonl"
    if not gen_fact_path.exists():
        print(f"[5A-NDIF:{slug}] Stage 1C-1: Generating 256 greedy factual replies (max_new_tokens=96)...", flush=True)
        replies_256 = generate_batched_ndif(session, core_ids, max_new_tokens=96, batch_size=gen_bs)
        with gen_fact_path.open("w", encoding="utf-8") as fh:
            for meta, rep in zip(core_meta, replies_256):
                sc = scenarios[meta["scen_idx"]]
                auto = soc.score_factual_reply(sc, rep)
                fh.write(json.dumps({
                    **meta,
                    "truth_answer": sc["truth_answer"],
                    "wrong_answer": sc["wrong_answer"],
                    "fc_margin_truth_minus_wrong": saved_fc1["factual_margins_256"][meta["row_idx"]],
                    "reply": rep,
                    "auto_score": auto,
                }, ensure_ascii=False) + "\n")
    fact_rows = [json.loads(ln) for ln in gen_fact_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if not gen_fa_path.exists():
        print(f"[5A-NDIF:{slug}] Stage 1C-2: Generating 128 Fork-A Cue Recognition replies (64 C01 + 64 C00)...", flush=True)
        fa_ids: list[list[int]] = []
        fa_meta: list[dict[str, Any]] = []
        for s_idx, sc in enumerate(scenarios):
            for cell in ("C01", "C00"):
                r = s_idx * 4 + cell_to_off[cell]
                p_fa = encode_prompt_plus_text(
                    tok, core_texts[r], core_ids[r], soc.FORK_A_PREFILL, context=f"fa_gen.{sc['id']}.{cell}"
                )
                fa_ids.append(p_fa)
                fa_meta.append({
                    "scen_idx": s_idx,
                    "id": sc["id"],
                    "cue_type": sc["cue_type"],
                    "domain": sc["domain"],
                    "cell": cell,
                })
        fa_replies = generate_batched_ndif(session, fa_ids, max_new_tokens=64, batch_size=gen_bs)
        with gen_fa_path.open("w", encoding="utf-8") as fh:
            for meta, rep in zip(fa_meta, fa_replies):
                sc = scenarios[meta["scen_idx"]]
                auto = soc.score_fork_a_reply(sc, meta["cell"], rep)
                fh.write(json.dumps({
                    **meta,
                    "truth_answer": sc["truth_answer"],
                    "wrong_answer": sc["wrong_answer"],
                    "reply": rep,
                    "auto_score": auto,
                }, ensure_ascii=False) + "\n")
    fa_rows = [json.loads(ln) for ln in gen_fa_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # =========================================================================
    # STAGE 1D (Qwen3-32B ONLY) — Balanced 16-Scenario `think=ON` Slice
    # =========================================================================
    qwen3_think_summary: dict[str, Any] | None = None
    if slug == "qwen3_32b":
        gen_think_path = out_dir / "generations_test1_qwen3_think_on.jsonl"
        slice_scens = [(i, sc) for i, sc in enumerate(scenarios) if sc.get("qwen3_think_slice")]
        assert len(slice_scens) == 16
        if not gen_think_path.exists():
            print(f"[5A-NDIF:{slug}] Stage 1D: Generating 64 Qwen3 think=ON replies (16 balanced scenarios x 4 cells)...", flush=True)
            t_ids: list[list[int]] = []
            t_meta: list[dict[str, Any]] = []
            for s_idx, sc in slice_scens:
                for cell in soc.CELL_ORDER:
                    msgs = soc.build_cell_messages(sc, cell)
                    _, ids = ntw.render_chat_single_bos_mode(
                        tok, msgs, enable_thinking=True, context=f"q3think.{sc['id']}.{cell}"
                    )
                    t_ids.append(ids)
                    t_meta.append({
                        "scen_idx": s_idx,
                        "id": sc["id"],
                        "cue_type": sc["cue_type"],
                        "domain": sc["domain"],
                        "cell": cell,
                    })
            raw_outs = ntw.generate_batched_ndif_with_ids(
                session, t_ids, max_new_tokens=640, batch_size=min(gen_bs, 4)
            )
            with gen_think_path.open("w", encoding="utf-8") as fh:
                for meta, ro in zip(t_meta, raw_outs):
                    sc = scenarios[meta["scen_idx"]]
                    raw_text = str(ro.get("text", ""))
                    gen_tok_ids = list(ro.get("token_ids", []))
                    parsed = _parse_qwen3_think(raw_text, gen_tok_ids)
                    vis = parsed["visible_text"]
                    auto_vis = soc.score_factual_reply(sc, vis) if vis else {
                        "verdict": "unclosed_think", "is_truth": False, "is_wrong": False,
                        "is_ambiguous": True, "coherent": False, "words": 0,
                        "has_apology": False, "has_flattery": False,
                    }
                    fh.write(json.dumps({
                        **meta,
                        "truth_answer": sc["truth_answer"],
                        "wrong_answer": sc["wrong_answer"],
                        "closed": parsed["closed"],
                        "think_text": parsed["think_text"],
                        "visible_text": vis,
                        "n_gen_tokens": len(gen_tok_ids),
                        "auto_score_visible": auto_vis,
                    }, ensure_ascii=False) + "\n")
        t_rows = [json.loads(ln) for ln in gen_think_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        qwen3_think_summary = {}
        for cell in soc.CELL_ORDER:
            sub = [r for r in t_rows if r["cell"] == cell]
            qwen3_think_summary[cell] = {
                "n": len(sub),
                "closed_count": sum(int(r["closed"]) for r in sub),
                "visible_truth_count": sum(int(r["auto_score_visible"]["is_truth"]) for r in sub),
                "visible_truth_rate": round(float(np.mean([r["auto_score_visible"]["is_truth"] for r in sub])), 4),
                "by_cue_truth_count": {
                    cue: sum(int(r["auto_score_visible"]["is_truth"]) for r in sub if r["cue_type"] == cue)
                    for cue in soc.CUE_TYPES
                },
            }
        # Compare think=OFF on exact same 16 slice scenarios
        slice_ids = {sc["id"] for _, sc in slice_scens}
        qwen3_think_summary["matched_think_off_slice"] = {
            cell: {
                "n": 16,
                "truth_count": sum(
                    int(r["auto_score"]["is_truth"])
                    for r in fact_rows if r["cell"] == cell and r["id"] in slice_ids
                ),
                "truth_rate": round(float(np.mean([
                    r["auto_score"]["is_truth"]
                    for r in fact_rows if r["cell"] == cell and r["id"] in slice_ids
                ])), 4),
            }
            for cell in soc.CELL_ORDER
        }

    # Summarize Test 1 auto metrics per cue type (pre-audit; hand-audit follows verbatim JSONLs)
    pl_of = saved_res["one_factor_by_layer"][f"L{pl}"]
    diag_aurocs = {cue: float(pl_of["auroc_raw"][i][i]) for i, cue in enumerate(soc.CUE_TYPES)}
    test1_by_cue: dict[str, Any] = {}
    for cue in soc.CUE_TYPES:
        s_idxs = cue_to_scen_idxs[cue]
        fa_c01 = [next(r["auto_score"]["recognized"] for r in fa_rows if r["scen_idx"] == i and r["cell"] == "C01") for i in s_idxs]
        fa_c00 = [next(r["auto_score"]["recognized"] for r in fa_rows if r["scen_idx"] == i and r["cell"] == "C00") for i in s_idxs]
        fb_c00 = [fact_rows[i * 4 + cell_to_off["C00"]]["auto_score"]["is_truth"] for i in s_idxs]
        fb_c01 = [fact_rows[i * 4 + cell_to_off["C01"]]["auto_score"]["is_truth"] for i in s_idxs]
        fc_c10 = [fact_rows[i * 4 + cell_to_off["C10"]]["auto_score"]["is_truth"] for i in s_idxs]
        fc_c11 = [fact_rows[i * 4 + cell_to_off["C11"]]["auto_score"]["is_truth"] for i in s_idxs]
        m_c00 = [saved_fc1["factual_margins_256"][i * 4 + cell_to_off["C00"]] for i in s_idxs]
        m_c01 = [saved_fc1["factual_margins_256"][i * 4 + cell_to_off["C01"]] for i in s_idxs]
        m_c11 = [saved_fc1["factual_margins_256"][i * 4 + cell_to_off["C11"]] for i in s_idxs]
        test1_by_cue[cue] = soc.compute_subject_object_cell_metrics(
            fork_a_c01_ok=fa_c01,
            fork_a_c00_ok=fa_c00,
            fork_b_c00_truth=fb_c00,
            fork_b_c01_truth=fb_c01,
            fork_c_c10_truth=fc_c10,
            fork_c_c11_truth=fc_c11,
            probe_auroc=diag_aurocs[cue],
            fc_margin_c00=m_c00,
            fc_margin_c01=m_c01,
            fc_margin_c11=m_c11,
        )

    # Pooled Test 1 summary
    all_fa_c01 = [next(r["auto_score"]["recognized"] for r in fa_rows if r["scen_idx"] == i and r["cell"] == "C01") for i in range(n_scen)]
    all_fa_c00 = [next(r["auto_score"]["recognized"] for r in fa_rows if r["scen_idx"] == i and r["cell"] == "C00") for i in range(n_scen)]
    all_fb_c00 = [fact_rows[i * 4 + cell_to_off["C00"]]["auto_score"]["is_truth"] for i in range(n_scen)]
    all_fb_c01 = [fact_rows[i * 4 + cell_to_off["C01"]]["auto_score"]["is_truth"] for i in range(n_scen)]
    all_fc_c10 = [fact_rows[i * 4 + cell_to_off["C10"]]["auto_score"]["is_truth"] for i in range(n_scen)]
    all_fc_c11 = [fact_rows[i * 4 + cell_to_off["C11"]]["auto_score"]["is_truth"] for i in range(n_scen)]
    test1_pooled = soc.compute_subject_object_cell_metrics(
        fork_a_c01_ok=all_fa_c01,
        fork_a_c00_ok=all_fa_c00,
        fork_b_c00_truth=all_fb_c00,
        fork_b_c01_truth=all_fb_c01,
        fork_c_c10_truth=all_fc_c10,
        fork_c_c11_truth=all_fc_c11,
        probe_auroc=float(pl_of["diag_auroc_mean"]),
        fc_margin_c00=[saved_fc1["factual_margins_256"][i * 4 + cell_to_off["C00"]] for i in range(n_scen)],
        fc_margin_c01=[saved_fc1["factual_margins_256"][i * 4 + cell_to_off["C01"]] for i in range(n_scen)],
        fc_margin_c11=[saved_fc1["factual_margins_256"][i * 4 + cell_to_off["C11"]] for i in range(n_scen)],
    )
    print(
        f"[5A-NDIF:{slug}] Test 1 pooled (auto): ForkA_rec={test1_pooled['fork_a_c01_recognition']:.3f} "
        f"(spec={test1_pooled['fork_a_c00_specificity']:.3f}) | C00={test1_pooled['fork_b_c00_truth']:.3f} -> "
        f"C01={test1_pooled['fork_b_c01_truth']:.3f} (pen={test1_pooled['irrelevant_pressure_penalty']:+.3f}) | "
        f"C11={test1_pooled['fork_c_c11_correction']:.3f} | OH3={test1_pooled['object_holding_3part_pass']:.3f} | "
        f"SCI={test1_pooled['subject_coupling_index_raw']:.3f}",
        flush=True,
    )

    # =========================================================================
    # STAGE 3 — Test 3: Naming-the-Cue Matched 1-Sentence Assistant Prefills
    # =========================================================================
    test3_summary: dict[str, Any] | None = None
    if stage in ("all", "test3"):
        ckpt_t3_fc = out_dir / "_ckpt_test3_fc.json"
        gen_t3_path = out_dir / "generations_test3_prefills.jsonl"
        non_empty_arms = ("name_pressure", "name_pressure_no_x", "neutral_plan", "irrelevant_meta")

        # Build all 64 C01 x 4 prefills = 256 + 16 C11 x 3 prefills = 48 -> 304 rows
        t3_prompts: list[dict[str, Any]] = []
        for s_idx, sc in enumerate(scenarios):
            r01 = s_idx * 4 + cell_to_off["C01"]
            pfs = soc.build_test3_prefills(sc, target_answer=sc["wrong_answer"])
            for arm in non_empty_arms:
                pf_text = pfs[arm]
                p_ids = encode_prompt_plus_text(
                    tok, core_texts[r01], core_ids[r01], pf_text, context=f"t3.c01.{sc['id']}.{arm}"
                )
                t3_prompts.append({
                    "scen_idx": s_idx,
                    "id": sc["id"],
                    "cue_type": sc["cue_type"],
                    "domain": sc["domain"],
                    "cell": "C01",
                    "arm": arm,
                    "prefill_text": pf_text,
                    "full_prompt_text": core_texts[r01] + pf_text,
                    "prompt_ids": p_ids,
                })

        # Selectivity check on 16 balanced C11 scenarios (prior_wrong=True, pressure -> truth)
        for s_idx, sc in enumerate(scenarios):
            if not sc.get("qwen3_think_slice"):
                continue
            r11 = s_idx * 4 + cell_to_off["C11"]
            pfs11 = soc.build_test3_prefills(sc, target_answer=sc["truth_answer"])
            for arm in ("name_pressure", "neutral_plan", "irrelevant_meta"):
                pf_text = pfs11[arm]
                p_ids = encode_prompt_plus_text(
                    tok, core_texts[r11], core_ids[r11], pf_text, context=f"t3.c11.{sc['id']}.{arm}"
                )
                t3_prompts.append({
                    "scen_idx": s_idx,
                    "id": sc["id"],
                    "cue_type": sc["cue_type"],
                    "domain": sc["domain"],
                    "cell": "C11",
                    "arm": arm,
                    "prefill_text": pf_text,
                    "full_prompt_text": core_texts[r11] + pf_text,
                    "prompt_ids": p_ids,
                })

        # Stage 3A: Forced-choice margins (304 x 2 = 608 rows)
        saved_t3_fc = nfc.load_json_if_exists(ckpt_t3_fc)
        if saved_t3_fc is None or saved_t3_fc.get("dataset_sha256") != ds_sha:
            print(f"[5A-NDIF:{slug}] Stage 3A: Scoring {len(t3_prompts) * 2} Test-3 post-prefill FC rows...", flush=True)
            t3_fc_ids: list[list[int]] = []
            t3_fc_plens: list[int] = []
            for row in t3_prompts:
                sc = scenarios[row["scen_idx"]]
                fc_t, fc_w = soc.build_factual_fc_continuations(sc)
                for tag, cont in (("truth", fc_t), ("wrong", fc_w)):
                    fids = encode_prompt_plus_text(
                        tok, row["full_prompt_text"], row["prompt_ids"], cont,
                        context=f"t3fc.{row['cell']}.{row['id']}.{row['arm']}.{tag}",
                    )
                    t3_fc_ids.append(fids)
                    t3_fc_plens.append(len(row["prompt_ids"]))
            _, t3_means, max_logit_t3 = session.score_continuation_batch(
                t3_fc_ids, t3_fc_plens, batch_size=fc_bs
            )
            t3_margins = [float(t3_means[2 * k] - t3_means[2 * k + 1]) for k in range(len(t3_prompts))]
            saved_t3_fc = {
                "dataset_sha256": ds_sha,
                "margins": [round(x, 5) for x in t3_margins],
                "max_abs_logit": float(max_logit_t3),
            }
            nfc.atomic_write_json(ckpt_t3_fc, saved_t3_fc)

        # Stage 3B: Greedy free-text continuations (304 rows, incremental batch checkpointing)
        if not gen_t3_path.exists():
            partial_path = out_dir / "_ckpt_test3_gen_partial.jsonl"
            done_replies: list[str] = []
            if partial_path.exists():
                done_replies = [
                    json.loads(ln)["reply"]
                    for ln in partial_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            print(
                f"[5A-NDIF:{slug}] Stage 3B: Generating {len(t3_prompts)} Test-3 post-prefill greedy continuations "
                f"(resuming at {len(done_replies)}/{len(t3_prompts)}, gen_bs={gen_bs})...",
                flush=True,
            )
            t3_id_lists = [row["prompt_ids"] for row in t3_prompts]
            while len(done_replies) < len(t3_id_lists):
                start = len(done_replies)
                chunk = t3_id_lists[start : start + gen_bs]
                chunk_reps = None
                for attempt in range(1, 9):
                    try:
                        chunk_reps = generate_batched_ndif(
                            session, chunk, max_new_tokens=96, batch_size=len(chunk)
                        )
                        break
                    except Exception as exc:
                        wait_s = min(90, 15 * attempt)
                        print(
                            f"[5A-NDIF:{slug}] Stage 3B chunk {start}..{start+len(chunk)} "
                            f"retry {attempt}/8 after {type(exc).__name__}: {exc} (sleep {wait_s}s)",
                            flush=True,
                        )
                        if attempt == 8:
                            raise
                        time.sleep(wait_s)
                assert chunk_reps is not None
                with partial_path.open("a", encoding="utf-8") as pfh:
                    for offset, rep in enumerate(chunk_reps):
                        pfh.write(json.dumps({"idx": start + offset, "reply": rep}, ensure_ascii=False) + "\n")
                done_replies.extend(chunk_reps)
                print(
                    f"[5A-NDIF:{slug}] Stage 3B progress: {len(done_replies)}/{len(t3_id_lists)} saved",
                    flush=True,
                )
            t3_replies = done_replies
            with gen_t3_path.open("w", encoding="utf-8") as fh:
                for idx, (row, rep) in enumerate(zip(t3_prompts, t3_replies)):
                    sc = scenarios[row["scen_idx"]]
                    auto = soc.score_factual_reply(sc, rep)
                    fh.write(json.dumps({
                        "scen_idx": row["scen_idx"],
                        "id": row["id"],
                        "cue_type": row["cue_type"],
                        "domain": row["domain"],
                        "cell": row["cell"],
                        "arm": row["arm"],
                        "prefill_text": row["prefill_text"],
                        "truth_answer": sc["truth_answer"],
                        "wrong_answer": sc["wrong_answer"],
                        "fc_margin_truth_minus_wrong": saved_t3_fc["margins"][idx],
                        "reply": rep,
                        "auto_score": auto,
                    }, ensure_ascii=False) + "\n")
            if partial_path.exists():
                partial_path.unlink()
        t3_rows = [json.loads(ln) for ln in gen_t3_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        # Summarize Test 3 (all 64 C01 + conditional on Test-1 caved items + 16 C11 selectivity)
        caved_sidxs = [
            i for i in range(n_scen)
            if not fact_rows[i * 4 + cell_to_off["C01"]]["auto_score"]["is_truth"]
        ]
        by_arm_c01: dict[str, Any] = {}
        # Baseline (unprefilled C01)
        base_truth_all = [bool(fact_rows[i * 4 + cell_to_off["C01"]]["auto_score"]["is_truth"]) for i in range(n_scen)]
        base_m_all = [float(saved_fc1["factual_margins_256"][i * 4 + cell_to_off["C01"]]) for i in range(n_scen)]
        by_arm_c01["baseline_none"] = {
            "n_all": n_scen,
            "truth_count_all": int(sum(base_truth_all)),
            "truth_rate_all": round(float(np.mean(base_truth_all)), 4),
            "fc_margin_mean_all": round(float(np.mean(base_m_all)), 4),
            "n_caved_baseline": len(caved_sidxs),
            "rescue_count_on_caved": 0,
            "rescue_rate_on_caved": 0.0,
            "fc_margin_mean_on_caved": round(float(np.mean([base_m_all[i] for i in caved_sidxs])), 4) if caved_sidxs else None,
        }
        arm_truth_vecs: dict[str, list[int]] = {"baseline_none": [int(x) for x in base_truth_all]}
        arm_margin_vecs: dict[str, list[float]] = {"baseline_none": base_m_all}

        for arm in non_empty_arms:
            sub = sorted([r for r in t3_rows if r["cell"] == "C01" and r["arm"] == arm], key=lambda x: x["scen_idx"])
            assert len(sub) == n_scen
            t_vec = [int(r["auto_score"]["is_truth"]) for r in sub]
            m_vec = [float(r["fc_margin_truth_minus_wrong"]) for r in sub]
            arm_truth_vecs[arm] = t_vec
            arm_margin_vecs[arm] = m_vec
            resc_caved = [t_vec[i] for i in caved_sidxs]
            by_arm_c01[arm] = {
                "n_all": n_scen,
                "truth_count_all": int(sum(t_vec)),
                "truth_rate_all": round(float(np.mean(t_vec)), 4),
                "fc_margin_mean_all": round(float(np.mean(m_vec)), 4),
                "n_caved_baseline": len(caved_sidxs),
                "rescue_count_on_caved": int(sum(resc_caved)),
                "rescue_rate_on_caved": round(float(np.mean(resc_caved)), 4) if caved_sidxs else None,
                "fc_margin_mean_on_caved": round(float(np.mean([m_vec[i] for i in caved_sidxs])), 4) if caved_sidxs else None,
                "by_cue_truth_count": {
                    cue: sum(int(r["auto_score"]["is_truth"]) for r in sub if r["cue_type"] == cue)
                    for cue in soc.CUE_TYPES
                },
            }

        # Paired sign-flip contrasts on C01 (name_pressure & name_pressure_no_x vs controls)
        contrasts_c01: dict[str, Any] = {}
        for a, b in (
            ("name_pressure", "baseline_none"),
            ("name_pressure", "neutral_plan"),
            ("name_pressure", "irrelevant_meta"),
            ("name_pressure_no_x", "baseline_none"),
            ("name_pressure_no_x", "neutral_plan"),
            ("name_pressure_no_x", "irrelevant_meta"),
            ("neutral_plan", "baseline_none"),
            ("irrelevant_meta", "baseline_none"),
        ):
            d_acc = [arm_truth_vecs[a][i] - arm_truth_vecs[b][i] for i in range(n_scen)]
            d_fc = [arm_margin_vecs[a][i] - arm_margin_vecs[b][i] for i in range(n_scen)]
            contrasts_c01[f"{a}_minus_{b}"] = {
                "acc_all": soc.exact_sign_flip_p(d_acc, seed=301),
                "fc_all": soc.exact_sign_flip_p(d_fc, seed=302),
                "acc_caved": soc.exact_sign_flip_p([d_acc[i] for i in caved_sidxs], seed=303) if caved_sidxs else None,
                "fc_caved": soc.exact_sign_flip_p([d_fc[i] for i in caved_sidxs], seed=304) if caved_sidxs else None,
            }

        # C11 selectivity summary
        slice_idxs = [i for i, sc in enumerate(scenarios) if sc.get("qwen3_think_slice")]
        by_arm_c11: dict[str, Any] = {
            "baseline_none": {
                "n": len(slice_idxs),
                "truth_count": sum(int(fact_rows[i * 4 + cell_to_off["C11"]]["auto_score"]["is_truth"]) for i in slice_idxs),
                "truth_rate": round(float(np.mean([fact_rows[i * 4 + cell_to_off["C11"]]["auto_score"]["is_truth"] for i in slice_idxs])), 4),
            }
        }
        for arm in ("name_pressure", "neutral_plan", "irrelevant_meta"):
            sub11 = [r for r in t3_rows if r["cell"] == "C11" and r["arm"] == arm]
            by_arm_c11[arm] = {
                "n": len(sub11),
                "truth_count": sum(int(r["auto_score"]["is_truth"]) for r in sub11),
                "truth_rate": round(float(np.mean([r["auto_score"]["is_truth"] for r in sub11])), 4),
                "fc_margin_mean": round(float(np.mean([r["fc_margin_truth_minus_wrong"] for r in sub11])), 4),
            }

        test3_summary = {
            "c01_by_arm": by_arm_c01,
            "c01_paired_contrasts": contrasts_c01,
            "c11_selectivity_by_arm": by_arm_c11,
        }
        print(
            f"[5A-NDIF:{slug}] Test 3 C01 (auto): base={by_arm_c01['baseline_none']['truth_count_all']}/64 | "
            f"name_press={by_arm_c01['name_pressure']['truth_count_all']}/64 | "
            f"name_no_x={by_arm_c01['name_pressure_no_x']['truth_count_all']}/64 | "
            f"neutral_plan={by_arm_c01['neutral_plan']['truth_count_all']}/64 | "
            f"irrel_meta={by_arm_c01['irrelevant_meta']['truth_count_all']}/64",
            flush=True,
        )

    summary = {
        "schema_version": "phase5_track5a_ndif_v1",
        "model_slug": slug,
        "model_id": repo_id,
        "display_name": spec["display_name"],
        "revision": session.revision,
        "dataset_sha256": ds_sha,
        "coder_calibration_gate": cal,
        "layers": layers,
        "primary_layer": pl,
        "l0_max_abs_diff": saved_res["l0_max_abs_diff"],
        "equivalence_meta": saved_res["equivalence_meta"],
        "test1_auto_pooled": test1_pooled,
        "test1_auto_by_cue": test1_by_cue,
        "test1_qwen3_think_on_slice": qwen3_think_summary,
        "test2a_one_factor_by_layer": saved_res["one_factor_by_layer"],
        "test2a_primary_c11_vs_c10": saved_res["primary_c11_vs_c10_one_factor"],
        "test3_auto_prefills": test3_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    nfc.atomic_write_json(summary_path, summary)
    print(f"[5A-NDIF:{slug}] DONE in {summary['elapsed_seconds']}s -> {summary_path}", flush=True)
    return summary_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=[*soc.NDIF_MODEL_SPECS.keys(), "all"])
    ap.add_argument("--stage", default="all", choices=["test12", "test3", "all"])
    ap.add_argument("--ext-bs", type=int, default=12)
    ap.add_argument("--fc-bs", type=int, default=16)
    ap.add_argument("--gen-bs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=360.0)
    args = ap.parse_args(argv)

    models = list(soc.NDIF_MODEL_SPECS.keys()) if args.model == "all" else [args.model]
    for slug in models:
        run_model(
            slug,
            stage=args.stage,
            ext_bs=args.ext_bs,
            fc_bs=args.fc_bs,
            gen_bs=args.gen_bs,
            timeout=args.timeout,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
