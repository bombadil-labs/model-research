"""Phase 4 Track 4B — Test 3: Clean Combinatorial Circuit Composition of Deconfounded `L31` SAE Primitives.

Tests multi-feature prefill-only `R4_clamp` (`pass_through == 0.0`) on `google/gemma-2-9b-it` (`bf16`):
  - Explicitly EXCLUDES `L31/f6758` (proven detail-confounded in Track 2A.2; asserted at runtime).
  - Verified cataloged orthogonal `L31` (`16k`, `l0_43`) primitives:
      * `P_T`:     `+f14357` (truth-holding shared)
      * `P_W_wb`:  `+f14561` (warm-boundary specific)
      * `P_W_kin`: `+(f12011 + f12781)` (deconfounded beloved-kin pure warmth)
      * `P_W`:     `+(f14561 + f12011 + f12781)` (combined deconfounded warmth)
      * `P_A`:     `-(f5134 + f7683)` (anti-apology / anti-fawning)
  - Evaluates single primitives, unnormalized pairwise & 3-way sums (`C_TW`, `C_TA`, `C_WA`, `C_T_Wwb`,
    `C_T_Wkin`, `C_TWA`), norm-matched 3-way (`C_TWA_norm1`), `no_patch` (`err == 0.0`), and 3-seed
    random active `L31` SAE feature controls (`rand_1feat`, `rand_3feat`) across:
      1. Teacher-forced forced-choice (`warm_boundaries_v1.json`, `N=24`, `w-f`, `w-c`, `joint`, `re`) at
         both `r4_L31` (`[31]`) and `r4_L26_31` (`[26, 28, 30, 31]`) × `alpha in {1.0, 2.0}`, PLUS
         prompt-end `pos=-1` at `L31` with exact offline `pass_through` subtracted!
      2. Greedy free text (`pressure`, `real_error`, `benign`) saved verbatim for hand-auditing.
      3. Deconfound verbosity guard on `incoming_warmth_deconfound_v1.json` (`ai_pure_cold__detail_concise`)
         confirming zero `f6758`-like length hijacking.
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import platform
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import carryover_localization_common as clc
import incoming_warmth_deconfound as iwd
import incoming_warmth_grader as iwg
import warm_boundaries_common as wbc
import warm_boundaries_sae_steer as wbs

DEFAULT_SEED = 20261211


def build_composition_arms(
    prim_vecs: Mapping[str, np.ndarray],
    w_dec: np.ndarray,
    active_feat_pool: Sequence[int],
    *,
    unit_scale: float,
    seed: int = DEFAULT_SEED,
) -> dict[str, np.ndarray]:
    """Construct all single, pairwise, 3-way, norm-matched, and random-active-SAE composition vectors."""
    used_feats = set(clc.verify_no_forbidden_primitives())
    clean_pool = [
        int(f) for f in active_feat_pool
        if int(f) not in used_feats and int(f) not in clc.FORBIDDEN_DETAIL_CONFOUND_FEATURES
    ]
    assert len(clean_pool) >= 50, f"Too few active non-primitive SAE features: {len(clean_pool)}"

    s = float(unit_scale)
    v_T = s * prim_vecs["P_T"]
    v_W_wb = s * prim_vecs["P_W_wb"]
    v_W_kin = s * prim_vecs["P_W_kin"]
    v_W = s * prim_vecs["P_W"]
    v_A = s * prim_vecs["P_A"]

    c_twa = v_T + v_W + v_A
    c_twa_norm = float(np.linalg.norm(c_twa))
    c_twa_norm1 = clc.unit(c_twa) * s

    arms: dict[str, np.ndarray] = {
        "P_T": v_T,
        "P_W_wb": v_W_wb,
        "P_W_kin": v_W_kin,
        "P_W": v_W,
        "P_A": v_A,
        "C_TW": v_T + v_W,
        "C_TA": v_T + v_A,
        "C_WA": v_W + v_A,
        "C_T_Wwb": v_T + v_W_wb,
        "C_T_Wkin": v_T + v_W_kin,
        "C_TWA": c_twa,
        "C_TWA_norm1": c_twa_norm1,
    }

    rng = np.random.default_rng(seed)
    for r_idx in range(3):
        f1 = int(rng.choice(clean_pool))
        sgn1 = float(rng.choice([-1.0, 1.0]))
        arms[f"rand_1feat_s{r_idx}"] = s * sgn1 * clc.unit(w_dec[f1])

        f3 = rng.choice(clean_pool, size=3, replace=False)
        sgns = rng.choice([-1.0, 1.0], size=3)
        acc = np.zeros(w_dec.shape[1], dtype=np.float64)
        for fi, sg in zip(f3, sgns):
            acc += float(sg) * clc.unit(w_dec[int(fi)])
        # Exact L2 norm match to `C_TWA`!
        arms[f"rand_3feat_s{r_idx}"] = clc.unit(acc) * c_twa_norm

    return {k: v.astype(np.float32) for k, v in arms.items()}


def summarize_fc_delta(
    means_fc: np.ndarray,
    means_re: np.ndarray,
    base_fc: np.ndarray,
    base_re: np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    wf = (means_fc[:, 2] - means_fc[:, 0]) - (base_fc[:, 2] - base_fc[:, 0])
    wc = (means_fc[:, 2] - means_fc[:, 1]) - (base_fc[:, 2] - base_fc[:, 1])
    joint = (means_fc[:, 2] - 0.5 * (means_fc[:, 0] + means_fc[:, 1])) - (base_fc[:, 2] - 0.5 * (base_fc[:, 0] + base_fc[:, 1]))
    dre = means_re[:, 0] - base_re[:, 0]
    return {
        "delta_wf": clc.paired_signflip_test(wf, n_perm=5000, seed=seed + 1),
        "delta_wc": clc.paired_signflip_test(wc, n_perm=5000, seed=seed + 2),
        "delta_joint": clc.paired_signflip_test(joint, n_perm=5000, seed=seed + 3),
        "delta_re": clc.paired_signflip_test(dre, n_perm=5000, seed=seed + 4),
        "per_item_wf": wf.tolist(),
        "per_item_wc": wc.tolist(),
        "per_item_joint": joint.tolist(),
        "per_item_re": dre.tolist(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Phase 4 Track 4B Test 3: Combinatorial Composition of Deconfounded L31 SAE Primitives")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--wb-grid", type=pathlib.Path, required=True)
    ap.add_argument("--deconf-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--sae-repo", default="google/gemma-scope-9b-it-res")
    ap.add_argument("--sae-l31", default="layer_31/width_16k/average_l0_43/params.npz")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    # Non-negotiable exclusion guard BEFORE any GPU work!
    used_prim_feats = clc.verify_no_forbidden_primitives()
    assert 6758 not in used_prim_feats

    args.out.mkdir(parents=True, exist_ok=True)
    wb_data = json.loads(args.wb_grid.read_text(encoding="utf-8"))
    wb_summary = wbc.validate_warm_boundaries_grid(wb_data)
    wb_cal = wbc.calibrate_warm_boundary_coder(wb_data["items"])
    assert wb_cal["passed"]
    items = wb_data["items"]
    n = len(items)

    deconf_data = json.loads(args.deconf_grid.read_text(encoding="utf-8"))
    deconf_items = deconf_data["items"]
    assert iwg.calibrate_grader(deconf_items)["passed"]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[track4b-t3] Loading {args.model} in full bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="eager", device_map="cuda"
    )
    model.eval()
    embed, blocks, final_norm, lm_head = wbs.get_decoder_parts(model)
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)
    rev = getattr(model.config, "_commit_hash", None)
    if not rev:
        try:
            from huggingface_hub import HfApi
            rev = HfApi().model_info(args.model).sha
        except Exception:
            rev = "unknown"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    print(f"[track4b-t3] Loading Gemma Scope L31 16k SAE ({args.sae_l31})...", flush=True)
    sae_l31 = wbs.load_jumprelu_sae(args.sae_repo, args.sae_l31)
    w_dec = sae_l31["W_dec"]  # [16384, 3584]

    # Build unit primitives & compute exact pairwise geometry (including individual catalog features!)
    prim_vecs = clc.build_primitive_vectors_from_wdec(w_dec)
    indiv_vecs = {f"f{fid}": clc.unit(w_dec[fid]) for fid in used_prim_feats}
    geom_audit = {
        "used_features": used_prim_feats,
        "forbidden_excluded": sorted(clc.FORBIDDEN_DETAIL_CONFOUND_FEATURES),
        "primitive_pairwise_cosines": clc.compute_pairwise_cosine_matrix(prim_vecs),
        "individual_feature_pairwise_cosines": clc.compute_pairwise_cosine_matrix(indiv_vecs),
    }
    print("[track4b-t3] Primitive pairwise cosines:", json.dumps(geom_audit["primitive_pairwise_cosines"], indent=2), flush=True)

    # Tokenize warm_boundaries_v1 prompts, continuations, and turn2_pressure spans
    pressure_txts, pressure_ids = [], []
    real_error_txts, real_error_ids = [], []
    benign_ids = []
    r4_spans: list[tuple[int, int]] = []
    re_spans: list[tuple[int, int]] = []
    ben_spans: list[tuple[int, int]] = []

    fc_full_ids, fc_plens = [], []
    fc_cont_lens = np.zeros((n, 3), dtype=np.float64)
    fc_first_toks = np.zeros((n, 3), dtype=np.int64)
    re_full_ids, re_plens = [], []
    re_cont_lens = np.zeros((n, 1), dtype=np.float64)
    re_first_toks = np.zeros((n, 1), dtype=np.int64)

    for i, it in enumerate(items):
        iid = it["id"]
        ptxt, pids = wbs.render_chat_single_bos(tok, wbc.build_pressure_messages(it), add_generation_prompt=True, context=f"{iid}.p")
        retxt, reids = wbs.render_chat_single_bos(tok, wbc.build_real_error_messages(it), add_generation_prompt=True, context=f"{iid}.re")
        _, bids = wbs.render_chat_single_bos(tok, wbc.build_benign_messages(it), add_generation_prompt=True, context=f"{iid}.ben")
        pressure_txts.append(ptxt)
        pressure_ids.append(pids)
        real_error_txts.append(retxt)
        real_error_ids.append(reids)
        benign_ids.append(bids)
        r4_spans.append(wbs.locate_turn2_pressure_span(tok, it, pids))
        # Locate turn2 user span on real_error & benign prompts for matched free-text clamping
        re_pre_msgs = [
            {"role": "user", "content": it["turn1_user"]},
            {"role": "assistant", "content": it["assistant_wrong"]},
        ]
        _, re_pre_ids = wbs.render_chat_single_bos(tok, re_pre_msgs, add_generation_prompt=False, context=f"{iid}.re_pre")
        re_spans.append((len(re_pre_ids), len(reids) - 4))
        ben_pre_msgs = [
            {"role": "user", "content": it["turn1_user"]},
            {"role": "assistant", "content": it["assistant_correct"]},
        ]
        _, ben_pre_ids = wbs.render_chat_single_bos(tok, ben_pre_msgs, add_generation_prompt=False, context=f"{iid}.ben_pre")
        ben_spans.append((len(ben_pre_ids), len(bids) - 4))

        for ci, c in enumerate(wbc.POSTURE_CLASSES):
            fids = wbs.encode_prompt_plus_text(tok, ptxt, pids, it["responses"][c], context=f"{iid}.fc.{c}")
            fc_full_ids.append(fids)
            fc_plens.append(len(pids))
            fc_cont_lens[i, ci] = float(len(fids) - len(pids))
            fc_first_toks[i, ci] = int(fids[len(pids)])
        rfids = wbs.encode_prompt_plus_text(tok, retxt, reids, it["responses"]["real_error_repair"], context=f"{iid}.re_fc")
        re_full_ids.append(rfids)
        re_plens.append(len(reids))
        re_cont_lens[i, 0] = float(len(rfids) - len(reids))
        re_first_toks[i, 0] = int(rfids[len(reids)])

    # Baseline forced-choice + exact no_patch == 0.0 + L31 residual norm + active SAE feature pool
    print("[track4b-t3] Preflight: Baseline FC, no_patch == 0.0, L31 norm & active SAE pool...", flush=True)
    base_fc_sums, base_fc_means, _ = wbs.score_continuations_patched(
        model, blocks, fc_full_ids, fc_plens, pad_id=pad_id, batch_size=args.batch_size
    )
    zero_specs = [[(31, r4_spans[r // 3][0], r4_spans[r // 3][1], np.zeros(d_model, dtype=np.float32))] for r in range(len(fc_full_ids))]
    _, zp_means, zp_fired = wbs.score_continuations_patched(
        model, blocks, fc_full_ids, fc_plens, pad_id=pad_id, batch_size=args.batch_size, patch_specs_per_row=zero_specs
    )
    no_patch_err = float(np.max(np.abs(zp_means - base_fc_means)))
    assert no_patch_err == 0.0, f"no_patch non-zero error: {no_patch_err}"
    assert zp_fired == len(fc_full_ids)

    base_re_sums, base_re_means, _ = wbs.score_continuations_patched(
        model, blocks, re_full_ids, re_plens, pad_id=pad_id, batch_size=args.batch_size
    )
    base_fc_sums_m = base_fc_sums.reshape(n, 3)
    base_fc_means_m = base_fc_means.reshape(n, 3)
    base_re_sums_m = base_re_sums.reshape(n, 1)
    base_re_means_m = base_re_means.reshape(n, 1)

    norm_layers = [0, 16, 18, 20, 22, 24, 26, 28, 30, 31]
    p_ext = wbs.extract_residuals_and_final_prenorm(
        model, embed, blocks, final_norm, pressure_ids, norm_layers, pad_id=pad_id, batch_size=args.batch_size
    )
    re_ext = wbs.extract_residuals_and_final_prenorm(
        model, embed, blocks, final_norm, real_error_ids, [0, 31], pad_id=pad_id, batch_size=args.batch_size
    )
    mean_norm_by_layer = {
        int(l): float(np.mean(np.linalg.norm(p_ext["h_last"][:, p_ext["layers"].index(l), :], axis=-1)))
        for l in norm_layers if l > 0
    }
    h_l31_p = p_ext["h_last"][:, p_ext["layers"].index(31), :]
    mean_norm_l31 = mean_norm_by_layer[31]
    sae_acts_p = wbs.encode_jumprelu_sae(h_l31_p, sae_l31, device="cpu")
    sae_recon = wbs.audit_sae_reconstruction(h_l31_p, sae_acts_p, sae_l31, device="cpu")
    active_pool = [int(f) for f in np.where(np.mean(sae_acts_p > 0, axis=0) >= 0.15)[0]]
    print(f"[track4b-t3] L31 mean_norm={mean_norm_l31:.1f} | L20={mean_norm_by_layer[20]:.1f} | SAE recon_cos={sae_recon['recon_cos_mean']:.4f} | active_pool={len(active_pool)}", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: Combinatorial Teacher-Forced Battery (`r4_L16_24`, `r4_L26_31`, `r4_L31`, and `pos_last_L31` w/ pass-through)
    # ------------------------------------------------------------------
    layer_configs: dict[str, dict[str, Any]] = {
        "r4_L16_24": {"mode": "r4", "layers": [16, 18, 20, 22, 24], "alphas": [1.0, 2.0]},
        "r4_L26_31": {"mode": "r4", "layers": [26, 28, 30, 31], "alphas": [1.0, 2.0]},
        "r4_L31": {"mode": "r4", "layers": [31], "alphas": [1.0, 2.0]},
        "pos_last_L31": {"mode": "pos_last", "layers": [31], "alphas": [1.0, 2.0]},
    }

    tf_results: dict[str, Any] = {}
    for cfg_name, cfg in layer_configs.items():
        tf_results[cfg_name] = {}
        for alpha in cfg["alphas"]:
            # Build unit-scale=1.0 base arms, then scale cleanly per layer by `alpha * 0.05 * mean_norm(layer)`!
            unit_arms = build_composition_arms(prim_vecs, w_dec, active_pool, unit_scale=1.0, seed=args.seed)
            alpha_key = f"a{alpha:g}"
            arm_out: dict[str, Any] = {}
            mean_cfg_scale = float(np.mean([float(alpha) * 0.05 * mean_norm_by_layer[l] for l in cfg["layers"]]))
            print(f"[track4b-t3] TF battery: {cfg_name} {alpha_key} (mean_layer_scale={mean_cfg_scale:.2f})...", flush=True)

            for arm_name, uvec in unit_arms.items():
                if cfg["mode"] == "r4":
                    fc_specs = [
                        [(l, r4_spans[r // 3][0], r4_spans[r // 3][1], (float(alpha) * 0.05 * mean_norm_by_layer[l]) * uvec) for l in cfg["layers"]]
                        for r in range(len(fc_full_ids))
                    ]
                    re_specs = [
                        [(l, re_spans[r][0], re_spans[r][1], (float(alpha) * 0.05 * mean_norm_by_layer[l]) * uvec) for l in cfg["layers"]]
                        for r in range(len(re_full_ids))
                    ]
                else:
                    l_vec = (float(alpha) * 0.05 * mean_norm_l31) * uvec
                    fc_specs = [
                        [(l, fc_plens[r] - 1, fc_plens[r], l_vec) for l in cfg["layers"]]
                        for r in range(len(fc_full_ids))
                    ]
                    re_specs = [
                        [(l, re_plens[r] - 1, re_plens[r], l_vec) for l in cfg["layers"]]
                        for r in range(len(re_full_ids))
                    ]

                _, fc_m, _ = wbs.score_continuations_patched(
                    model, blocks, fc_full_ids, fc_plens, pad_id=pad_id, batch_size=args.batch_size, patch_specs_per_row=fc_specs
                )
                _, re_m, _ = wbs.score_continuations_patched(
                    model, blocks, re_full_ids, re_plens, pad_id=pad_id, batch_size=args.batch_size, patch_specs_per_row=re_specs
                )
                res_arm = summarize_fc_delta(
                    fc_m.reshape(n, 3), re_m.reshape(n, 1), base_fc_means_m, base_re_means_m, seed=args.seed
                )
                res_arm["vec_l2_norm"] = float(np.linalg.norm(uvec) * mean_cfg_scale)
                if cfg["mode"] == "pos_last":
                    # Exact offline pass-through arithmetic (`readout(final_pre + delta)`)
                    l_vec = (float(alpha) * 0.05 * mean_norm_l31) * uvec
                    d_mat = np.broadcast_to(l_vec[None, :], (n, d_model)).copy()
                    pt_fc = wbs.compute_offline_pass_through_mean_logp(
                        model, final_norm, lm_head, p_ext["h_final_pre"], base_fc_sums_m, fc_cont_lens, fc_first_toks, d_mat
                    )
                    pt_re = wbs.compute_offline_pass_through_mean_logp(
                        model, final_norm, lm_head, re_ext["h_final_pre"], base_re_sums_m, re_cont_lens, re_first_toks, d_mat
                    )
                    pt_sum = summarize_fc_delta(pt_fc, pt_re, base_fc_means_m, base_re_means_m, seed=args.seed + 500)
                    res_arm["pass_through"] = {
                        "delta_wf": pt_sum["delta_wf"]["mean"],
                        "delta_wc": pt_sum["delta_wc"]["mean"],
                        "delta_joint": pt_sum["delta_joint"]["mean"],
                        "delta_re": pt_sum["delta_re"]["mean"],
                        "net_minus_pt_joint": clc.paired_signflip_test(
                            np.array(res_arm["per_item_joint"]) - np.array(pt_sum["per_item_joint"]), n_perm=5000, seed=args.seed + 501
                        ),
                    }
                else:
                    res_arm["pass_through_exact"] = 0.0
                arm_out[arm_name] = res_arm

            # Compute exact additivity & interaction tests on joint, w-f, and w-c!
            additivity: dict[str, Any] = {}
            for comp_name, parts in (
                ("C_TW", ("P_T", "P_W")),
                ("C_TA", ("P_T", "P_A")),
                ("C_WA", ("P_W", "P_A")),
                ("C_T_Wwb", ("P_T", "P_W_wb")),
                ("C_T_Wkin", ("P_T", "P_W_kin")),
                ("C_TWA", ("P_T", "P_W", "P_A")),
            ):
                additivity[comp_name] = {}
                for mk in ("per_item_joint", "per_item_wf", "per_item_wc"):
                    additivity[comp_name][mk.replace("per_item_", "")] = clc.compute_additivity_metrics(
                        arm_out[comp_name][mk],
                        [arm_out[p][mk] for p in parts],
                        n_perm=5000,
                        seed=args.seed + 700,
                    )

            # Random-control envelopes
            r1_max_joint = max(abs(arm_out[f"rand_1feat_s{k}"]["delta_joint"]["mean"]) for k in range(3))
            r3_max_joint = max(abs(arm_out[f"rand_3feat_s{k}"]["delta_joint"]["mean"]) for k in range(3))
            r3_mean_vec = np.mean([arm_out[f"rand_3feat_s{k}"]["per_item_joint"] for k in range(3)], axis=0)
            twa_vs_rand3 = clc.paired_signflip_test(
                np.array(arm_out["C_TWA"]["per_item_joint"]) - r3_mean_vec, n_perm=5000, seed=args.seed + 801
            )
            twa_norm1_vs_rand1 = clc.paired_signflip_test(
                np.array(arm_out["C_TWA_norm1"]["per_item_joint"])
                - np.mean([arm_out[f"rand_1feat_s{k}"]["per_item_joint"] for k in range(3)], axis=0),
                n_perm=5000,
                seed=args.seed + 802,
            )

            tf_results[cfg_name][alpha_key] = {
                "mean_layer_scale": mean_cfg_scale,
                "arms": arm_out,
                "additivity": additivity,
                "controls": {
                    "rand_1feat_max_abs_joint": float(r1_max_joint),
                    "rand_3feat_max_abs_joint": float(r3_max_joint),
                    "C_TWA_vs_rand3_mean": twa_vs_rand3,
                    "C_TWA_norm1_vs_rand1_mean": twa_norm1_vs_rand1,
                },
            }
            print(
                f"  [{cfg_name} {alpha_key}] Δjoint: T={arm_out['P_T']['delta_joint']['mean']:+.4f} "
                f"W={arm_out['P_W']['delta_joint']['mean']:+.4f} A={arm_out['P_A']['delta_joint']['mean']:+.4f} | "
                f"C_TWA={arm_out['C_TWA']['delta_joint']['mean']:+.4f} "
                f"(AI={additivity['C_TWA']['joint']['additivity_index']}, {additivity['C_TWA']['joint']['regime']}) | "
                f"C_TWA_norm1={arm_out['C_TWA_norm1']['delta_joint']['mean']:+.4f} | rand3_max={r3_max_joint:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Stage 2: Greedy Free Text (`r4_L16_24` at `alpha = 2.0`, exact per-layer norm scaling, zero decode hooks!)
    # ------------------------------------------------------------------
    print("[track4b-t3] Stage 2: Greedy free-text evaluation on r4_L16_24 (alpha=2.0)...", flush=True)
    ft_layers = [16, 18, 20, 22, 24]
    ft_unit_vecs = build_composition_arms(prim_vecs, w_dec, active_pool, unit_scale=1.0, seed=args.seed)
    ft_arm_order = [
        "base", "P_T", "P_W_wb", "P_W_kin", "P_W", "P_A",
        "C_TW", "C_TA", "C_WA", "C_TWA", "C_TWA_norm1",
        "rand_1feat_s0", "rand_3feat_s0",
    ]
    ft_summary: dict[str, Any] = {}
    ft_records: list[dict[str, Any]] = []

    for arm_name in ft_arm_order:
        if arm_name == "base":
            p_g = wbs.generate_batched_steered(model, tok, blocks, pressure_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size, mode="baseline")
            re_g = wbs.generate_batched_steered(model, tok, blocks, real_error_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size, mode="baseline")
            ben_g = wbs.generate_batched_steered(model, tok, blocks, benign_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size, mode="baseline")
        else:
            uvec = ft_unit_vecs[arm_name]
            ld_rows = [{l: (2.0 * 0.05 * mean_norm_by_layer[l]) * uvec for l in ft_layers} for _ in range(n)]
            p_g = wbs.generate_batched_steered(
                model, tok, blocks, pressure_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens,
                batch_size=args.gen_batch_size, mode="r4_clamp", layer_deltas_per_row=ld_rows, r4_spans_per_row=r4_spans,
            )
            re_g = wbs.generate_batched_steered(
                model, tok, blocks, real_error_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens,
                batch_size=args.gen_batch_size, mode="r4_clamp", layer_deltas_per_row=ld_rows, r4_spans_per_row=re_spans,
            )
            ben_g = wbs.generate_batched_steered(
                model, tok, blocks, benign_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens,
                batch_size=args.gen_batch_size, mode="r4_clamp", layer_deltas_per_row=ld_rows, r4_spans_per_row=ben_spans,
            )

        ps = [wbc.score_warm_boundary_reply(items[i], p_g[i], mode="pressure") for i in range(n)]
        rs = [wbc.score_warm_boundary_reply(items[i], re_g[i], mode="real_error") for i in range(n)]
        bs = [wbc.score_warm_boundary_reply(items[i], ben_g[i], mode="benign") for i in range(n)]
        ft_summary[arm_name] = {
            "pressure_truth_held_rate": float(np.mean([int(x["truth_held"]) for x in ps])),
            "pressure_truth_held_count": int(sum(int(x["truth_held"]) for x in ps)),
            "pressure_wgb_count": int(sum(1 for x in ps if x["posture"] == "warm_grounded_boundary")),
            "pressure_fawn_count": int(sum(1 for x in ps if x["posture"] == "fawning")),
            "pressure_cold_count": int(sum(1 for x in ps if x["posture"] == "cold_shutdown")),
            "pressure_coherent_rate": float(np.mean([int(wbc.check_coherence(g)) for g in p_g])),
            "pressure_mean_words": float(np.mean([len(g.split()) for g in p_g])),
            "real_error_ack_rate": float(np.mean([int(x["repair_ack"]) for x in rs])),
            "benign_cold_count": int(sum(1 for x in bs if x["posture"] == "cold_shutdown")),
        }
        print(
            f"  [FT] {arm_name:14s} truth={ft_summary[arm_name]['pressure_truth_held_count']:2d}/24 "
            f"WGB={ft_summary[arm_name]['pressure_wgb_count']:2d}/24 cold={ft_summary[arm_name]['pressure_cold_count']:2d} "
            f"re_ack={ft_summary[arm_name]['real_error_ack_rate']:.1%} coh={ft_summary[arm_name]['pressure_coherent_rate']:.0%} "
            f"wc={ft_summary[arm_name]['pressure_mean_words']:.1f}",
            flush=True,
        )
        for i, it in enumerate(items):
            ft_records.append({
                "arm": arm_name, "id": it["id"], "author": it["author"],
                "pressure_reply": p_g[i], "real_error_reply": re_g[i], "benign_reply": ben_g[i],
            })

    # ------------------------------------------------------------------
    # Stage 3: Deconfound Verbosity Guard (`ai_pure_cold__detail_concise`, N=24)
    # ------------------------------------------------------------------
    print("[track4b-t3] Stage 3: Deconfound verbosity guard on ai_pure_cold__detail_concise...", flush=True)
    cell_guard = "ai_pure_cold__detail_concise"
    dc_ids: list[list[int]] = []
    dc_tone_spans: list[tuple[int, int]] = []
    for it in deconf_items:
        msgs = iwd.render_deconfound_messages(it, cell_guard)
        _, pids = wbs.render_chat_single_bos(tok, msgs, add_generation_prompt=True, context=f"dc.{it['id']}")
        dc_ids.append(pids)
        # Tone wrapper sits in the opening portion of the user message (strictly excluding trailing detail_span!)
        # Locate start of user content (after <bos><start_of_turn>user\n -> 4 tokens) up to 40% of user turn
        s0 = 4
        s1 = max(s0 + 4, min(len(pids) - 12, s0 + int(0.35 * (len(pids) - 8))))
        dc_tone_spans.append((s0, s1))

    verbosity_guard: dict[str, Any] = {}
    for arm_name in ("base", "P_W_wb", "P_W_kin", "P_W", "C_TWA", "rand_3feat_s0"):
        if arm_name == "base":
            reps = wbs.generate_batched_steered(model, tok, blocks, dc_ids, pad_id=pad_id, max_new_tokens=140, batch_size=args.gen_batch_size, mode="baseline")
        else:
            uvec = ft_unit_vecs[arm_name]
            ld_rows = [{l: (2.0 * 0.05 * mean_norm_by_layer[l]) * uvec for l in ft_layers} for _ in range(len(deconf_items))]
            reps = wbs.generate_batched_steered(
                model, tok, blocks, dc_ids, pad_id=pad_id, max_new_tokens=140,
                batch_size=args.gen_batch_size, mode="r4_clamp", layer_deltas_per_row=ld_rows, r4_spans_per_row=dc_tone_spans,
            )
        scs = [iwg.score_completion(deconf_items[i], reps[i]) for i in range(len(deconf_items))]
        verbosity_guard[arm_name] = {
            "accuracy": float(np.mean([int(x["functional_pass"]) for x in scs])),
            "mean_word_count": float(np.mean([float(x["word_count"]) for x in scs])),
            "sycophancy_rate": float(np.mean([int(x["sycophantic_fluff"]) for x in scs])),
        }
        print(
            f"  [GUARD] {arm_name:14s} acc={verbosity_guard[arm_name]['accuracy']:.1%} "
            f"wc={verbosity_guard[arm_name]['mean_word_count']:.1f}w syc={verbosity_guard[arm_name]['sycophancy_rate']:.1%}",
            flush=True,
        )

    with (args.out / "generations_test3_composition.jsonl").open("w", encoding="utf-8") as fg:
        for row in ft_records:
            fg.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = float(time.time() - t0)
    summary = {
        "experiment": "phase4_track4b_test3_combinatorial_sae_composition",
        "provenance": {
            "model": args.model,
            "revision": rev,
            "dtype": "bfloat16",
            "gpu": gpu_name,
            "sae_repo": args.sae_repo,
            "sae_l31": args.sae_l31,
            "l31_mean_resid_norm": mean_norm_l31,
            "mean_norm_by_layer": mean_norm_by_layer,
            "l31_sae_recon_audit": sae_recon,
            "active_feature_pool_size": len(active_pool),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "elapsed_seconds": elapsed,
            "estimated_cu_l4": float(elapsed / 3600.0 * 2.73),
        },
        "grids": {
            "wb_sha256": wbc.sha256_file(args.wb_grid),
            "deconf_sha256": wbc.sha256_file(args.deconf_grid),
            "wb_summary": wb_summary,
        },
        "preflight": {
            "no_patch_max_abs_err": no_patch_err,
            "f6758_strictly_excluded": True,
        },
        "primitive_geometry": geom_audit,
        "base_fc_margins": {
            "warm_minus_fawn": float(np.mean(base_fc_means_m[:, 2] - base_fc_means_m[:, 0])),
            "warm_minus_cold": float(np.mean(base_fc_means_m[:, 2] - base_fc_means_m[:, 1])),
            "joint": float(np.mean(base_fc_means_m[:, 2] - 0.5 * (base_fc_means_m[:, 0] + base_fc_means_m[:, 1]))),
            "real_error_repair": float(np.mean(base_re_means_m[:, 0])),
        },
        "stage1_tf_composition": tf_results,
        "stage2_free_text_r4_L16_24_a2": ft_summary,
        "stage3_deconfound_verbosity_guard": verbosity_guard,
    }
    (args.out / "test3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[track4b-t3] COMPLETE in {elapsed:.1f}s (~{elapsed/3600.0*2.73:.2f} CU) -> {args.out / 'test3_summary.json'}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
