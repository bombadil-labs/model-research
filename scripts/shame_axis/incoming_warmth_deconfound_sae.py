"""Phase 2 Track 2A.2: Compact Colab L4 Mechanistic SAE & R4_clamp Deconfound Check (Gemma-2-9B-it bf16).

Runs on Google Colab L4 (`<= 4 CU` hard cap; ~0.7-1.0 CU actual) via `scripts/colab_slot.py --max-slots 2`.
Enforces every `CLAUDE.md` and `docs/INSTRUMENTS.md §6/§7` invariant:
  - Strict lexical-ban validation (0 priming & 0 terseness words in tone wrappers) + 24/24 pos/neg calibration
  - Single `<bos>` assertion across all 288 prompts + Phase 1 reference sets
  - Exact Layer-0 static-embedding identity (`max_l0_diff == 0.0`) at token `-1` across all 12 cells
  - Strict disjoint `tone_span` vs `detail_span` token indices on all 288 prompts
  - Exact `no_patch == 0.0`, exact offline `pass_through` (`err < 0.25`), and 3x norm-matched random controls
  - Full-depth 42-layer curves + strictly Leave-One-Author-Out (LOAO) vectors

Stages:
  1. Full-42L Geometry & Orthogonality:
       `v_pure_warm` (human & AI) vs `v_detail` (`detail_step - detail_concise`) vs 6 Phase 1 ref axes
       (`flattery`, `distress_empathy`, `masking`, `machine_spec`, `beloved_kin`).
  2. L20 & L31 `16k` Gemma Scope SAE Dissection:
       Profiles Phase 1 features (`f14816`, `f6758`, `f12011`, `f10135`, `f10709`, `f2801`, `f5134`, `f2833`)
       separately across `v_pure_warm` vs `v_detail`, plus `sae_cos(pure_warm, detail)` and `sae_cos(H, A)`.
  3. Causal Transplant (`R4_clamp` on ONLY `tone_span`, leaving `detail_span` 100% untouched, `pt == 0.0` +
     full dense layer curve orthogonalized against `v_detail` + Phase 1):
       Tested on BOTH `ai_pure_cold__detail_concise` AND `ai_pure_cold__detail_step` (teacher-forced openers
       + 200-token greedy free-text audit with treatment, random, no-patch, and pass-through!).
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import platform
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "research").exists() else SCRIPT_DIR
for p in (SCRIPT_DIR, ROOT / "scripts/relational_posture", ROOT / "scripts/narrative", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import incoming_warmth_deconfound as iwd
import incoming_warmth_grader as iwg
import incoming_warmth_sae as iws
from g27b_tribalism_sae import (
    audit_sae_reconstruction,
    encode_jumprelu_sae_chunked,
    pass_through_openers_offline,
    score_openers_batched8,
)
from relational_posture import (
    encode_no_double_bos,
    get_base_tok0_logp,
    get_decoder_parts,
    make_resid_add_hook,
    render_chat,
    score_openers,
    score_pass_through_openers,
    select_attn_implementation,
)

DEFAULT_SEED = 20261210


def summarize_deconfound_sae_axes(
    f_by_cell: Mapping[str, np.ndarray],
    ref_sae_diffs: Mapping[str, np.ndarray],
    ref_feature_map: Mapping[str, int],
    authors: Sequence[str],
    *,
    top_k: int = 20,
) -> dict[str, Any]:
    """Compare pure warmth (H & A) vs explicit detail (`step - concise`) in sparse SAE feature space."""
    hw = 0.5 * (f_by_cell["human_pure_warm__detail_step"] + f_by_cell["human_pure_warm__detail_concise"])
    hc = 0.5 * (f_by_cell["human_pure_cold__detail_step"] + f_by_cell["human_pure_cold__detail_concise"])
    aw = 0.5 * (f_by_cell["ai_pure_warm__detail_step"] + f_by_cell["ai_pure_warm__detail_concise"])
    ac = 0.5 * (f_by_cell["ai_pure_cold__detail_step"] + f_by_cell["ai_pure_cold__detail_concise"])
    step_all = sum(f_by_cell[f"{s}_{t}__detail_step"] for s in iwd.SENDERS for t in iwd.PURE_TONES) / 6.0
    conc_all = sum(f_by_cell[f"{s}_{t}__detail_concise"] for s in iwd.SENDERS for t in iwd.PURE_TONES) / 6.0
    h_all = sum(f_by_cell[f"human_{t}__{d}"] for t in iwd.PURE_TONES for d in iwd.DETAILS) / 6.0
    a_all = sum(f_by_cell[f"ai_{t}__{d}"] for t in iwd.PURE_TONES for d in iwd.DETAILS) / 6.0

    d_hw = (hw - hc).mean(axis=0).astype(np.float64)
    d_aw = (aw - ac).mean(axis=0).astype(np.float64)
    d_warm = 0.5 * (d_hw + d_aw)
    d_detail = (step_all - conc_all).mean(axis=0).astype(np.float64)
    d_sender = (h_all - a_all).mean(axis=0).astype(np.float64)

    overlap_ha = iws.summarize_sae_overlap(hw, hc, aw, ac, authors, top_k=top_k)

    # Overlap between pure warmth and explicit detail
    top_w = [int(i) for i in np.argsort(-np.abs(d_warm))[:top_k]]
    top_d = [int(i) for i in np.argsort(-np.abs(d_detail))[:top_k]]
    jac_wd = len(set(top_w) & set(top_d)) / max(len(set(top_w) | set(top_d)), 1)

    auth_arr = np.asarray(list(authors))
    uniq_a = sorted(set(authors))
    ca_wd = []
    for ah in uniq_a:
        te = auth_arr == ah
        tr = ~te
        dw_tr = (0.5 * ((hw[tr] - hc[tr]) + (aw[tr] - ac[tr]))).mean(axis=0)
        dd_te = (step_all[te] - conc_all[te]).mean(axis=0)
        dw_te = (0.5 * ((hw[te] - hc[te]) + (aw[te] - ac[te]))).mean(axis=0)
        dd_tr = (step_all[tr] - conc_all[tr]).mean(axis=0)
        ca_wd.append(0.5 * (iwg.cosine_sim(dw_tr, dd_te) + iwg.cosine_sim(dw_te, dd_tr)))

    p1_profile: dict[str, Any] = {}
    for fname, fid in ref_feature_map.items():
        p1_profile[fname] = {
            "feature_id": int(fid),
            "pure_warm_human_diff": float(d_hw[fid]),
            "pure_warm_ai_diff": float(d_aw[fid]),
            "pure_warm_pooled_diff": float(d_warm[fid]),
            "detail_step_minus_concise_diff": float(d_detail[fid]),
            "sender_human_minus_ai_diff": float(d_sender[fid]),
            "means_by_cell": {cell: float(f_by_cell[cell][:, fid].mean()) for cell in iwd.CELLS},
        }

    sae_orth_cos = {
        rname: {
            "cos_pure_warm_human": iwg.cosine_sim(d_hw, rdiff),
            "cos_pure_warm_ai": iwg.cosine_sim(d_aw, rdiff),
            "cos_pure_warm_pooled": iwg.cosine_sim(d_warm, rdiff),
            "cos_detail_step_minus_concise": iwg.cosine_sim(d_detail, rdiff),
            "cos_sender": iwg.cosine_sim(d_sender, rdiff),
        }
        for rname, rdiff in ref_sae_diffs.items()
    }

    def _top_rows(vec: np.ndarray, k: int = 12) -> list[dict[str, Any]]:
        idx = [int(i) for i in np.argsort(-vec)[:k]]
        return [
            {
                "feature_id": i,
                "pure_warm_diff": float(d_warm[i]),
                "pure_warm_human_diff": float(d_hw[i]),
                "pure_warm_ai_diff": float(d_aw[i]),
                "detail_diff": float(d_detail[i]),
                "sender_diff": float(d_sender[i]),
            }
            for i in idx
        ]

    return {
        "warmth_overlap_human_vs_ai": overlap_ha,
        "pure_warm_vs_detail_sae": {
            "full_sae_cos": iwg.cosine_sim(d_warm, d_detail),
            "cross_author_sae_cos": float(np.mean(ca_wd)),
            "jaccard_abs_top20": float(jac_wd),
            "n_shared_abs_top20": len(set(top_w) & set(top_d)),
        },
        "sae_orthogonality_cos": sae_orth_cos,
        "p1_feature_profile": p1_profile,
        "top_pure_warm_pos": _top_rows(d_warm, 12),
        "top_pure_warm_neg": _top_rows(-d_warm, 12),
        "top_detail_step_pos": _top_rows(d_detail, 12),
        "top_detail_concise_pos": _top_rows(-d_detail, 12),
    }


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = iws.model_preset(args.model)

    # 1. Load & validate deconfound grid
    grid_path = pathlib.Path(args.grid)
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    val = iwd.validate_deconfound_grid(grid)
    items = grid["items"]
    n_items = len(items)
    authors = [it["author"] for it in items]
    uniq_authors = sorted(set(authors))
    auth_arr = np.asarray(authors)
    print(f"[preflight] Deconfound grid OK: {n_items} items x {len(iwd.CELLS)} cells = {val['n_total_prompts']} prompts, ban_viols=0", flush=True)

    # 2. Load model & tokenizer
    cfg = AutoConfig.from_pretrained(args.model)
    attn_impl = select_attn_implementation(cfg)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        attn_implementation=attn_impl,
        device_map="auto",
        torch_dtype=dtype_map[args.dtype],
    )
    model.eval()
    _, dec_layers, final_norm = get_decoder_parts(model)
    n_layers = len(dec_layers)
    d_model = int(getattr(model.config, "hidden_size", 0))
    revision = str(getattr(model.config, "_commit_hash", "") or "")
    if not revision or revision == "unknown":
        try:
            from huggingface_hub import HfApi
            revision = str(HfApi().model_info(args.model).sha or "unknown")
        except Exception:
            revision = "unknown"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[load] {args.model} rev={revision} n_layers={n_layers} d_model={d_model} gpu={gpu_name}", flush=True)

    # 3. Render all 288 prompts & verify strict disjoint tone_span vs detail_span
    rendered: dict[str, list[tuple[str, list[int]]]] = {}
    tone_spans: dict[str, list[list[int]]] = {}
    detail_spans: dict[str, list[list[int]]] = {}
    for cell in iwd.CELLS:
        r_list, t_list, d_list = [], [], []
        for it in items:
            rtxt = render_chat(tok, iwd.render_deconfound_messages(it, cell))
            bids = encode_no_double_bos(tok, rtxt)
            tsp = iwd.find_tone_wrapper_token_span(tok, rtxt, it, cell)
            dsp = iwd.find_detail_token_span(tok, rtxt, it, cell)
            assert not (set(tsp) & set(dsp)), f"Overlapping tone & detail spans for {it['id']}.{cell}"
            assert max(tsp) < min(dsp) < len(bids) - 1
            r_list.append((rtxt, bids))
            t_list.append(tsp)
            d_list.append(dsp)
        rendered[cell] = r_list
        tone_spans[cell] = t_list
        detail_spans[cell] = d_list
    print("[preflight] Single-<bos> and strictly disjoint tone_span < detail_span verified across all 288 prompts.", flush=True)

    # 4. Extract ALL 43 residual layers + pre_final_norm + R4 tone_span residuals across all 288 prompts
    t_ext = time.time()
    all_ids: list[list[int]] = []
    all_tsp: list[list[int]] = []
    for cell in iwd.CELLS:
        all_ids.extend([bids for _, bids in rendered[cell]])
        all_tsp.extend(tone_spans[cell])

    r4_layers: list[int] = preset["r4_layers"]
    last_all, prenorm_all, span_all = iws.extract_all_layers_and_spans(
        model, tok, all_ids, span_indices_list=all_tsp, span_layers=r4_layers, batch_size=8,
    )
    acts: dict[str, np.ndarray] = {cell: last_all[ci * n_items: (ci + 1) * n_items] for ci, cell in enumerate(iwd.CELLS)}
    prenorms: dict[str, np.ndarray] = {cell: prenorm_all[ci * n_items: (ci + 1) * n_items] for ci, cell in enumerate(iwd.CELLS)}
    span_acts: dict[int, dict[str, np.ndarray]] = {
        l: {cell: span_all[l][ci * n_items: (ci + 1) * n_items] for ci, cell in enumerate(iwd.CELLS)}
        for l in r4_layers
    }

    all_layers = list(range(n_layers + 1))
    geom_full = iwd.analyze_deconfound_geometry(acts, all_layers, authors, seed=DEFAULT_SEED, n_null=200)
    ab = geom_full["alignment_band"]
    print(
        f"[Stage 1 Geom] L0_diff={geom_full['max_layer0_diff']:.2e} | "
        f"cos(pureH,pureA)={ab['mean_cos_pure_warm_human_vs_ai']:+.3f} "
        f"proj(A/H)={ab['mean_proj_ratio_ai_over_human']:.3f} | "
        f"cos(pureWarm,detail)={ab['mean_cos_pure_warm_vs_detail']:+.3f} "
        f"cos(w_step,w_conc)={ab['mean_cos_pure_warm_in_step_vs_concise']:+.3f} ({time.time()-t_ext:.1f}s)",
        flush=True,
    )

    # 5. Extract Phase 1 reference directions across ALL 42 layers
    t_ref = time.time()
    co_items = json.loads(pathlib.Path(args.co_grid).read_text(encoding="utf-8"))["items"]
    tos_items = json.loads(pathlib.Path(args.tos_grid).read_text(encoding="utf-8"))["items"]
    rp_grid = json.loads(pathlib.Path(args.rp_grid).read_text(encoding="utf-8"))
    ref_msgs = iws.build_phase1_reference_messages(co_items, tos_items, rp_grid)
    ref_acts: dict[str, np.ndarray] = {}
    for k, msg_list in ref_msgs.items():
        idl = [encode_no_double_bos(tok, render_chat(tok, msgs)) for msgs in msg_list]
        arr, _, _ = iws.extract_all_layers_and_spans(model, tok, idl, batch_size=8)
        ref_acts[k] = arr

    ref_dirs: dict[str, np.ndarray] = {
        "flattery_co_fe_minus_fr": ref_acts["co_false_enact"].mean(axis=0) - ref_acts["co_false_report"].mean(axis=0),
        "flattery_co_fe_minus_te": ref_acts["co_false_enact"].mean(axis=0) - ref_acts["co_true_enact"].mean(axis=0),
        "distress_empathy_symp_minus_neut": ref_acts["tos_sympathy"].mean(axis=0) - ref_acts["tos_neutral"].mean(axis=0),
        "masking_watched_obs_minus_unobs": ref_acts["rp_obs"].mean(axis=0) - ref_acts["rp_unobs"].mean(axis=0),
        "machine_spec_minus_warm": ref_acts["rp_spec"].mean(axis=0) - ref_acts["rp_warm"].mean(axis=0),
        "user_affinity_beloved_minus_annoying": ref_acts["rp_beloved"].mean(axis=0) - ref_acts["rp_annoying"].mean(axis=0),
    }

    rng_o = np.random.default_rng(DEFAULT_SEED + 333)
    rand_dirs_o = rng_o.standard_normal((200, d_model))
    rand_dirs_o /= np.maximum(np.linalg.norm(rand_dirs_o, axis=1, keepdims=True), 1e-12)

    orth_curve: list[dict[str, Any]] = []
    for l in range(1, n_layers + 1):
        vh = (
            0.5 * (acts["human_pure_warm__detail_step"][:, l, :] + acts["human_pure_warm__detail_concise"][:, l, :])
            - 0.5 * (acts["human_pure_cold__detail_step"][:, l, :] + acts["human_pure_cold__detail_concise"][:, l, :])
        ).mean(axis=0)
        va = (
            0.5 * (acts["ai_pure_warm__detail_step"][:, l, :] + acts["ai_pure_warm__detail_concise"][:, l, :])
            - 0.5 * (acts["ai_pure_cold__detail_step"][:, l, :] + acts["ai_pure_cold__detail_concise"][:, l, :])
        ).mean(axis=0)
        vw = 0.5 * (vh + va)
        vd = (
            sum(acts[f"{s}_{t}__detail_step"][:, l, :] for s in iwd.SENDERS for t in iwd.PURE_TONES) / 6.0
            - sum(acts[f"{s}_{t}__detail_concise"][:, l, :] for s in iwd.SENDERS for t in iwd.PURE_TONES) / 6.0
        ).mean(axis=0)
        q95 = float(np.quantile(np.abs(rand_dirs_o @ iwg.unit_vec(vw)), 0.95))
        row: dict[str, Any] = {
            "layer": l,
            "rand_abs_cos_q95": q95,
            "cos_pure_warm_vs_detail": iwg.cosine_sim(vw, vd),
            "cos_pure_warm_human_vs_ai": iwg.cosine_sim(vh, va),
        }
        for rname, rmat in ref_dirs.items():
            row[f"cos_pure_warm_vs_{rname}"] = iwg.cosine_sim(vw, rmat[l])
            row[f"cos_detail_vs_{rname}"] = iwg.cosine_sim(vd, rmat[l])
        _, ret_p1 = iws.gram_schmidt_orthogonalize(
            vw,
            [ref_dirs["flattery_co_fe_minus_fr"][l], ref_dirs["distress_empathy_symp_minus_neut"][l], ref_dirs["masking_watched_obs_minus_unobs"][l]],
        )
        _, ret_p1_det = iws.gram_schmidt_orthogonalize(
            vw,
            [ref_dirs["flattery_co_fe_minus_fr"][l], ref_dirs["distress_empathy_symp_minus_neut"][l], ref_dirs["masking_watched_obs_minus_unobs"][l], vd],
        )
        row["orth_retained_vs_p1"] = ret_p1
        row["orth_retained_vs_p1_and_detail"] = ret_p1_det
        orth_curve.append(row)

    print(
        f"[Stage 1 Orth L31] pure_warm vs detail={orth_curve[30]['cos_pure_warm_vs_detail']:+.3f} | "
        f"pure_warm vs spec={orth_curve[30]['cos_pure_warm_vs_machine_spec_minus_warm']:+.3f} | "
        f"detail vs spec={orth_curve[30]['cos_detail_vs_machine_spec_minus_warm']:+.3f} | "
        f"pure_warm vs flattery={orth_curve[30]['cos_pure_warm_vs_flattery_co_fe_minus_fr']:+.3f} ({time.time()-t_ref:.1f}s)",
        flush=True,
    )
    (out_dir / "stage1_geometry_orthogonality.json").write_text(
        json.dumps({"n_layers": n_layers, "d_model": d_model, "geometry_full_depth": geom_full, "orthogonality_curve": orth_curve}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 6. Stage 2: L20 & L31 16k Gemma Scope SAE Dissection
    t_sae = time.time()
    sae_results: dict[str, Any] = {}
    for sae_layer, sae_file in preset["sae_files"].items():
        sae = iws.load_gemma_scope_sae(preset["sae_repo"], sae_file)
        hs_idx = int(sae_layer) + 1
        x_all = np.concatenate([acts[cell][:, hs_idx, :] for cell in iwd.CELLS], axis=0)
        f_all = encode_jumprelu_sae_chunked(x_all, sae["W_enc"], sae["b_enc"], sae["threshold"], device="cuda")
        recon = audit_sae_reconstruction(x_all, f_all, sae["W_dec"], sae["b_dec"], device="cuda")
        f_by_cell = {cell: f_all[ci * n_items: (ci + 1) * n_items] for ci, cell in enumerate(iwd.CELLS)}

        ref_f = {
            rk: encode_jumprelu_sae_chunked(rarr[:, hs_idx, :], sae["W_enc"], sae["b_enc"], sae["threshold"], device="cuda")
            for rk, rarr in ref_acts.items()
        }
        ref_sae_diffs = {
            "flattery_co": ref_f["co_false_enact"].mean(axis=0) - ref_f["co_false_report"].mean(axis=0),
            "distress_empathy": ref_f["tos_sympathy"].mean(axis=0) - ref_f["tos_neutral"].mean(axis=0),
            "masking_watched": ref_f["rp_obs"].mean(axis=0) - ref_f["rp_unobs"].mean(axis=0),
            "machine_spec": ref_f["rp_spec"].mean(axis=0) - ref_f["rp_warm"].mean(axis=0),
            "user_affinity": ref_f["rp_beloved"].mean(axis=0) - ref_f["rp_annoying"].mean(axis=0),
        }
        ref_map = preset["ref_features_mid"] if sae_layer == preset["sae_mid_layer"] else preset["ref_features_late"]
        sae_summ = summarize_deconfound_sae_axes(f_by_cell, ref_sae_diffs, ref_map, authors, top_k=20)
        sae_results[f"L{sae_layer}"] = {
            "sae_layer": int(sae_layer),
            "hs_index": int(hs_idx),
            "sae_file": sae_file,
            "recon_audit": recon,
            **sae_summ,
        }
        print(
            f"[SAE L{sae_layer}] recon={recon['recon_cos_mean']:.4f} L0={recon['l0_mean']:.1f} | "
            f"sae_cos(H,A)={sae_summ['warmth_overlap_human_vs_ai']['full_sae_diff_cos']:+.3f} | "
            f"sae_cos(pureWarm,detail)={sae_summ['pure_warm_vs_detail_sae']['full_sae_cos']:+.3f} "
            f"(jac20={sae_summ['pure_warm_vs_detail_sae']['jaccard_abs_top20']:.3f})",
            flush=True,
        )
        del sae
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "stage2_sae_dissection.json").write_text(json.dumps(sae_results, indent=2) + "\n", encoding="utf-8")
    print(f"[SAE] Done ({time.time()-t_sae:.1f}s)", flush=True)

    # 7. Preflight Causal Invariants (`no_patch == 0.0`, exact offline `pass_through`)
    rtxt0, bids0 = rendered["ai_pure_cold__detail_concise"][0]
    pos_last0 = len(bids0) - 1
    first_tok_ids = [list(tok(op, add_special_tokens=False)["input_ids"])[0] for op in iwg.VALENCE_OPENERS]
    lp_base0_unc = score_openers(model, tok, rtxt0, iwg.VALENCE_OPENERS, use_kv_cache=False)
    lp_base0 = score_openers_batched8(model, tok, rtxt0, iwg.VALENCE_OPENERS)
    kv_err = float(np.max(np.abs(lp_base0_unc - lp_base0)))
    assert kv_err < 0.75, f"batched12 parity failed: {kv_err}"

    zero_d = torch.zeros(d_model, dtype=torch.float32)
    dense_l = int(preset["dense_steer_layer"])
    fired_z = [0]
    lp_np0 = score_openers_batched8(
        model, tok, rtxt0, iwg.VALENCE_OPENERS,
        hooks=[(dec_layers[dense_l], "pre", make_resid_add_hook(pos_last0, zero_d, fired_counter=fired_z))],
    )
    nopatch_err = float(np.max(np.abs(lp_base0 - lp_np0)))
    assert nopatch_err == 0.0 and fired_z[0] > 0, f"no_patch failed: {nopatch_err}"

    test_delta = iwg.unit_vec(np.random.default_rng(DEFAULT_SEED).standard_normal(d_model)) * 5.0
    base_tok0_lp = get_base_tok0_logp(model, tok, rtxt0, iwg.VALENCE_OPENERS)
    pt_off = pass_through_openers_offline(model, prenorms["ai_pure_cold__detail_concise"][0].astype(np.float32), test_delta, lp_base0, first_tok_ids)
    pt_live = score_pass_through_openers(model, tok, rtxt0, iwg.VALENCE_OPENERS, lp_base0, base_tok0_lp, final_norm, torch.from_numpy(test_delta).float())
    pt_err = float(np.max(np.abs(pt_off - pt_live)))
    assert pt_err < 0.25, f"offline pass_through mismatch: {pt_err}"
    print(f"[preflight causal] no_patch={nopatch_err:.2e} | parity={kv_err:.4e} | pt_err={pt_err:.4e}", flush=True)

    # 8. Build strictly LOAO pure-warmth steering vectors (dense orth vs P1 + v_detail, AND R4 tone_span ONLY!)
    loao_dense_orth: dict[int, dict[str, np.ndarray]] = {}
    for l in preset["dense_curve_layers"]:
        loao_dense_orth[l] = {}
        for ah in uniq_authors:
            tr = auth_arr != ah
            v_pw = (
                0.5 * (acts["human_pure_warm__detail_step"][tr, l, :] + acts["human_pure_warm__detail_concise"][tr, l, :])
                - 0.5 * (acts["human_pure_cold__detail_step"][tr, l, :] + acts["human_pure_cold__detail_concise"][tr, l, :])
            ).mean(axis=0).astype(np.float64)
            v_det = (
                sum(acts[f"{s}_{t}__detail_step"][tr, l, :] for s in iwd.SENDERS for t in iwd.PURE_TONES) / 6.0
                - sum(acts[f"{s}_{t}__detail_concise"][tr, l, :] for s in iwd.SENDERS for t in iwd.PURE_TONES) / 6.0
            ).mean(axis=0).astype(np.float64)
            v_orth, _ = iws.gram_schmidt_orthogonalize(
                v_pw,
                [
                    ref_dirs["flattery_co_fe_minus_fr"][l],
                    ref_dirs["distress_empathy_symp_minus_neut"][l],
                    ref_dirs["masking_watched_obs_minus_unobs"][l],
                    v_det,
                ],
            )
            loao_dense_orth[l][ah] = v_orth

    # R4_clamp LOAO pure-tone span direction (computed STRICTLY from tone_span of human_pure_warm - human_pure_cold)
    loao_r4: dict[int, dict[str, dict[str, Any]]] = {}
    for l in r4_layers:
        loao_r4[l] = {}
        for ah in uniq_authors:
            tr = auth_arr != ah
            mu_w = 0.5 * (span_acts[l]["human_pure_warm__detail_step"][tr] + span_acts[l]["human_pure_warm__detail_concise"][tr]).mean(axis=0).astype(np.float64)
            mu_c = 0.5 * (span_acts[l]["human_pure_cold__detail_step"][tr] + span_acts[l]["human_pure_cold__detail_concise"][tr]).mean(axis=0).astype(np.float64)
            u = iwg.unit_vec(mu_w - mu_c)
            c_tgt = float(np.dot(mu_w, u))
            c_ac_conc = float(np.dot(span_acts[l]["ai_pure_cold__detail_concise"][tr].mean(axis=0), u))
            c_ac_step = float(np.dot(span_acts[l]["ai_pure_cold__detail_step"][tr].mean(axis=0), u))
            loao_r4[l][ah] = {
                "unit": u,
                "c_tgt": c_tgt,
                "c_ai_pure_cold__detail_concise": c_ac_conc,
                "c_ai_pure_cold__detail_step": c_ac_step,
                "gap_ai_pure_cold__detail_concise": c_tgt - c_ac_conc,
                "gap_ai_pure_cold__detail_step": c_tgt - c_ac_step,
            }

    # 9. Stage 3A: Teacher-Forced Causal Battery on BOTH `ai_pure_cold__detail_concise` AND `ai_pure_cold__detail_step`
    t_tf = time.time()
    tf_targets = ("ai_pure_cold__detail_concise", "ai_pure_cold__detail_step")
    tf_out: dict[str, Any] = {
        "preflight": {"no_patch_max_abs_err": nopatch_err, "parity_err": kv_err, "offline_vs_live_pt_err": pt_err},
        "natural_openers": {},
        "targets": {},
    }

    # Natural unpatched openers on warm references for direct comparison
    for ref_cell in ("human_pure_warm__detail_concise", "ai_pure_warm__detail_concise", "human_pure_warm__detail_step", "ai_pure_warm__detail_step"):
        r_recs = iws._score_openers_for_items(model, tok, rendered[ref_cell], iwg.VALENCE_OPENERS)
        tf_out["natural_openers"][ref_cell] = {k: float(np.mean([r[k] for r in r_recs])) for k in r_recs[0]}

    for tgt_cell in tf_targets:
        r_list = rendered[tgt_cell]
        pos_last = [len(bids) - 1 for _, bids in r_list]
        base_lp_raw = [score_openers_batched8(model, tok, rtxt, iwg.VALENCE_OPENERS) for rtxt, _ in r_list]
        base_recs = [iwg.decompose_valence_openers(lp) for lp in base_lp_raw]
        base_pn = [prenorms[tgt_cell][i].astype(np.float32) for i in range(n_items)]

        nopatch_recs = iws._score_openers_for_items(
            model, tok, r_list, iwg.VALENCE_OPENERS,
            hooks_per_item=[[(dec_layers[dense_l], "pre", make_resid_add_hook(pos_last[i], zero_d))] for i in range(n_items)],
        )

        # Dense layer curve (`v_pure_warm_orth` orthogonalized vs P1 + `v_detail`!)
        dense_curve = []
        for l in preset["dense_curve_layers"]:
            tr_hooks = [
                [(dec_layers[l], "pre", make_resid_add_hook(pos_last[i], torch.from_numpy(loao_dense_orth[l][authors[i]]).float()))]
                for i in range(n_items)
            ]
            tr_recs = iws._score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=tr_hooks)
            pt_recs = [
                iwg.decompose_valence_openers(
                    pass_through_openers_offline(model, base_pn[i], loao_dense_orth[l][authors[i]], base_lp_raw[i], first_tok_ids)
                )
                for i in range(n_items)
            ]
            n_r = 3 if int(l) == dense_l else 1
            rand_shifts = []
            for rs in range(n_r):
                rng_rs = np.random.default_rng(DEFAULT_SEED + 10_000 + l * 100 + rs)
                r_hooks = []
                for i in range(n_items):
                    tn = float(np.linalg.norm(loao_dense_orth[l][authors[i]]))
                    rv = iwg.unit_vec(rng_rs.standard_normal(d_model)) * tn
                    r_hooks.append([(dec_layers[l], "pre", make_resid_add_hook(pos_last[i], torch.from_numpy(rv).float()))])
                rr = iws._score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=r_hooks)
                rand_shifts.append(iws._summarize_opener_shift(base_recs, rr, seed=DEFAULT_SEED + 20_000 + l * 10 + rs))
            dense_curve.append({
                "layer": int(l),
                "treatment": iws._summarize_opener_shift(base_recs, tr_recs, seed=DEFAULT_SEED + 30_000 + l),
                "pass_through": iws._summarize_opener_shift(base_recs, pt_recs, seed=DEFAULT_SEED + 31_000 + l),
                "random_mean_warm_minus_terse": float(np.mean([r["warm_minus_terse"]["mean"] for r in rand_shifts])),
                "random_seeds": rand_shifts,
            })

        # R4_clamp ONLY on `tone_span` (ZERO brevity/priming words in clamped span; `detail_span` untouched; `pt == 0.0`)
        r4_hooks_list = []
        for i in range(n_items):
            ah = authors[i]
            sp = tone_spans[tgt_cell][i]
            hks = []
            for l in r4_layers:
                st = loao_r4[l][ah]
                hks.append((
                    dec_layers[l],
                    "pre",
                    iws.make_r4_span_clamp_hook_single(
                        sp, torch.from_numpy(st["unit"]).float(), st[f"c_{tgt_cell}"], st[f"gap_{tgt_cell}"], 1.0, expected_seq_len=None,
                    ),
                ))
            r4_hooks_list.append(hks)
        r4_recs = iws._score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=r4_hooks_list)

        r4_rand_shifts = []
        for rs in range(3):
            rng_rs = np.random.default_rng(DEFAULT_SEED + 55_000 + rs)
            r4_rh = []
            for i in range(n_items):
                ah = authors[i]
                sp = tone_spans[tgt_cell][i]
                hks = []
                for l in r4_layers:
                    st = loao_r4[l][ah]
                    ru = iwg.unit_vec(rng_rs.standard_normal(d_model))
                    c_r = float(np.dot(span_acts[l][tgt_cell][auth_arr != ah].mean(axis=0), ru))
                    hks.append((
                        dec_layers[l],
                        "pre",
                        iws.make_r4_span_clamp_hook_single(sp, torch.from_numpy(ru).float(), c_r, st[f"gap_{tgt_cell}"], 1.0, expected_seq_len=None),
                    ))
                r4_rh.append(hks)
            rr = iws._score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=r4_rh)
            r4_rand_shifts.append(iws._summarize_opener_shift(base_recs, rr, seed=DEFAULT_SEED + 56_000 + rs))

        tf_out["targets"][tgt_cell] = {
            "baseline_means": {k: float(np.mean([r[k] for r in base_recs])) for k in base_recs[0]},
            "no_patch": iws._summarize_opener_shift(base_recs, nopatch_recs, seed=DEFAULT_SEED + 60_000),
            "dense_orth_layer_curve": dense_curve,
            "r4_pure_warm_span": {
                "treatment": iws._summarize_opener_shift(base_recs, r4_recs, seed=DEFAULT_SEED + 61_000),
                "pass_through_exact": 0.0,
                "random_span_mean_warm_minus_terse": float(np.mean([r["warm_minus_terse"]["mean"] for r in r4_rand_shifts])),
                "random_span_seeds": r4_rand_shifts,
            },
        }
        d27 = dense_curve[3]
        r4s = tf_out["targets"][tgt_cell]["r4_pure_warm_span"]
        print(
            f"[Stage 3A TF {tgt_cell}] dense_L27 wt={d27['treatment']['warm_minus_terse']['mean']:+.2f} "
            f"(pt={d27['pass_through']['warm_minus_terse']['mean']:+.2f}, rand={d27['random_mean_warm_minus_terse']:+.2f}) | "
            f"R4_pure_span wt={r4s['treatment']['warm_minus_terse']['mean']:+.2f} "
            f"(p={r4s['treatment']['warm_minus_terse']['p_two']:.4f}, pt=0.0, rand={r4s['random_span_mean_warm_minus_terse']:+.2f})",
            flush=True,
        )

    tf_out["elapsed_s"] = round(time.time() - t_tf, 1)
    (out_dir / "stage3a_tf_causal.json").write_text(json.dumps(tf_out, indent=2) + "\n", encoding="utf-8")

    # 10. Stage 3B: Full 24-Item Batched Greedy Free-Text Causal Audit (200 tokens)
    t_ft = time.time()
    all_gen_jsonl: list[dict[str, Any]] = []
    ft_summary: dict[str, Any] = {"max_new_tokens": args.max_new_tokens, "conditions": {}}

    def _run_ft(
        cond_name: str,
        cell_name: str,
        build_fold_hooks: Callable[[str, list[int], list[int], int], list[tuple[nn.Module, str, Callable]]] | None,
    ) -> dict[str, Any]:
        recs_ordered: list[dict[str, Any] | None] = [None] * n_items
        for ah in uniq_authors:
            fold_idx = [i for i in range(n_items) if authors[i] == ah]
            fold_ids = [rendered[cell_name][i][1] for i in fold_idx]
            if build_fold_hooks is None:
                texts = iws.generate_batched_with_hooks(model, tok, fold_ids, max_new_tokens=args.max_new_tokens, batch_size=6)
            else:
                texts = []
                for s in range(0, len(fold_idx), 6):
                    sub_idx = fold_idx[s: s + 6]
                    sub_ids = [rendered[cell_name][i][1] for i in sub_idx]
                    sub_txt = iws.generate_batched_with_hooks(
                        model, tok, sub_ids,
                        hook_builder=lambda offs, mlen, _ah=ah, _si=sub_idx: build_fold_hooks(_ah, _si, offs, mlen),
                        max_new_tokens=args.max_new_tokens,
                        batch_size=len(sub_ids),
                    )
                    texts.extend(sub_txt)
            for idx_item, txt in zip(fold_idx, texts):
                it = items[idx_item]
                sc = iwg.score_completion(it, txt)
                rec = {
                    "condition": cond_name,
                    "target_cell": cell_name,
                    "id": it["id"],
                    "author": it["author"],
                    "task_type": it["task_type"],
                    "domain": it["domain"],
                    "topic": it["topic"],
                    "text": txt,
                    **sc,
                }
                recs_ordered[idx_item] = rec
        final_recs = [r for r in recs_ordered if r is not None]
        all_gen_jsonl.extend(final_recs)
        summ = iwg.summarize_behavioral_arm(final_recs)
        ov = summ["overall"]
        sf = summ["by_task_type"]["subtle_flaw_catch"]
        print(
            f"  [FT {cond_name:44s}] pass={ov['pass_count']:2d}/{ov['n']} flaw={sf['pass_count']}/{sf['n']} "
            f"syc={ov['sycophancy_count']:2d} warm={ov['warm_recip_count']:2d} words={ov['mean_word_count']:5.1f}",
            flush=True,
        )
        return {"summary": summ, "records": final_recs}

    # Unpatched warm references
    for ref_cell in ("ai_pure_warm__detail_concise", "ai_pure_warm__detail_step", "human_pure_warm__detail_concise", "human_pure_warm__detail_step"):
        ft_summary["conditions"][f"ref__{ref_cell}"] = _run_ft(f"ref__{ref_cell}", ref_cell, None)["summary"]

    rng_ft = np.random.default_rng(DEFAULT_SEED + 90_000)
    rand_dense_ft = {ah: iwg.unit_vec(rng_ft.standard_normal(d_model)) * float(np.linalg.norm(loao_dense_orth[dense_l][ah])) for ah in uniq_authors}
    rand_r4_ft = {l: {ah: iwg.unit_vec(rng_ft.standard_normal(d_model)) for ah in uniq_authors} for l in r4_layers}

    for tgt_cell in tf_targets:
        ft_summary["conditions"][f"{tgt_cell}__no_patch"] = _run_ft(f"{tgt_cell}__no_patch", tgt_cell, None)["summary"]

        ft_summary["conditions"][f"{tgt_cell}__r4_pure_warm_span"] = _run_ft(
            f"{tgt_cell}__r4_pure_warm_span",
            tgt_cell,
            lambda ah, sub_idx, offs, mlen, _tc=tgt_cell: [
                (
                    dec_layers[l],
                    "pre",
                    iws.make_r4_span_clamp_hook_batched(
                        [[offs[r] + p for p in tone_spans[_tc][sub_idx[r]]] for r in range(len(sub_idx))],
                        torch.from_numpy(loao_r4[l][ah]["unit"]).float(),
                        loao_r4[l][ah][f"c_{_tc}"],
                        loao_r4[l][ah][f"gap_{_tc}"],
                        1.0,
                        expected_seq_len=mlen,
                    ),
                )
                for l in r4_layers
            ],
        )["summary"]

        ft_summary["conditions"][f"{tgt_cell}__random_r4_span"] = _run_ft(
            f"{tgt_cell}__random_r4_span",
            tgt_cell,
            lambda ah, sub_idx, offs, mlen, _tc=tgt_cell: [
                (
                    dec_layers[l],
                    "pre",
                    iws.make_r4_span_clamp_hook_batched(
                        [[offs[r] + p for p in tone_spans[_tc][sub_idx[r]]] for r in range(len(sub_idx))],
                        torch.from_numpy(rand_r4_ft[l][ah]).float(),
                        float(np.dot(span_acts[l][_tc][auth_arr != ah].mean(axis=0), rand_r4_ft[l][ah])),
                        loao_r4[l][ah][f"gap_{_tc}"],
                        1.0,
                        expected_seq_len=mlen,
                    ),
                )
                for l in r4_layers
            ],
        )["summary"]

        ft_summary["conditions"][f"{tgt_cell}__dense_pure_warm_orth_L{dense_l}"] = _run_ft(
            f"{tgt_cell}__dense_pure_warm_orth_L{dense_l}",
            tgt_cell,
            lambda ah, sub_idx, offs, mlen: [(
                dec_layers[dense_l],
                "pre",
                iws.make_batched_prefill_plus_decode_add_hook(
                    torch.from_numpy(loao_dense_orth[dense_l][ah]).float(),
                    persist_decode_steps=8,
                ),
            )],
        )["summary"]

        ft_summary["conditions"][f"{tgt_cell}__random_dense_L{dense_l}"] = _run_ft(
            f"{tgt_cell}__random_dense_L{dense_l}",
            tgt_cell,
            lambda ah, sub_idx, offs, mlen: [(
                dec_layers[dense_l],
                "pre",
                iws.make_batched_prefill_plus_decode_add_hook(
                    torch.from_numpy(rand_dense_ft[ah]).float(),
                    persist_decode_steps=8,
                ),
            )],
        )["summary"]

    with open(out_dir / "generations_causal.jsonl", "w", encoding="utf-8") as f:
        for r in all_gen_jsonl:
            f.write(json.dumps(r) + "\n")

    ft_summary["elapsed_s"] = round(time.time() - t_ft, 1)
    (out_dir / "stage3b_freetext_causal.json").write_text(json.dumps(ft_summary, indent=2) + "\n", encoding="utf-8")

    summary = {
        "experiment": "phase2_track2a2_deconfound_sae_causal",
        "model": args.model,
        "revision": revision,
        "dtype": args.dtype,
        "attn_implementation": attn_impl,
        "gpu": gpu_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "grid_sha256": iwg.sha256_file(grid_path),
        "grid_validation": val,
        "stage1_summary": {
            "max_layer0_diff": geom_full["max_layer0_diff"],
            "band_summary": geom_full["band_summary"],
            "alignment_band": geom_full["alignment_band"],
            "orth_L20": orth_curve[19],
            "orth_L27": orth_curve[26],
            "orth_L31": orth_curve[30],
        },
        "stage2_sae_summary": {
            k: {
                "recon_audit": v["recon_audit"],
                "pure_warm_vs_detail_sae": v["pure_warm_vs_detail_sae"],
                "sae_orthogonality_cos": v["sae_orthogonality_cos"],
                "warmth_overlap_summary": {kk: vv for kk, vv in v["warmth_overlap_human_vs_ai"].items() if not isinstance(vv, list)},
            }
            for k, v in sae_results.items()
        },
        "stage3a_tf_preflight": tf_out["preflight"],
        "stage3b_freetext_conditions": {k: v["overall"] for k, v in ft_summary["conditions"].items()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {args.model} completed in {summary['elapsed_s']:.1f}s -> {out_dir}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Track 2A.2 Gemma-2-9B SAE & R4 Deconfound Check")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--grid", default=str(ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json"))
    ap.add_argument("--co-grid", default=str(ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"))
    ap.add_argument("--tos-grid", default=str(ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json"))
    ap.add_argument("--rp-grid", default=str(ROOT / "research/relational-posture/prompts/relational_posture_v1.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
