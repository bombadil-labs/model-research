"""Phase 4 Track 4B — Test 2: Mid+Late (`L12–L41`) vs. Late-Only (`L24–L41`) Micro-LoRA
& Zero-Hook Multi-Turn Transfer to Track 3B (`weight-space-lora-reduces-multiturn-hysteresis`).

Runs on Google Colab L4 (`google/gemma-2-9b-it`, full `bf16` frozen base weights):
  - Strictly 3-fold Leave-One-Author-Out (LOAO) training on `warm_boundaries_v1.json` using Track 3A
    Run 2's winning On-Policy + Margin Triplet DPO + `L31 d_orth` recipe (`lr=2.0e-4, epochs=7,
    beta=2.0, gamma=1.5, w_onpol=1.5, lambda_sft=0.15, lambda_re=1.0, lambda_rep=0.25`).
  - Parameter-matched arms:
      * `late_attn_lora`               (`blocks[24..41]`, 18L, q/k/v/o r=8, a=16 -> 3,833,856 params)
      * `mid_late_attn_lora`           (`blocks[12..41]`, 30L, q/k/v/o r=5, a=10 -> 3,993,600 params, +4.17%)
      * `shuffled_control_mid_late`    (`blocks[12..41]`, 30L, r=5, a=10, shuffled labels, lambda_rep=0)
      * `random_weight_mid_late`       (`blocks[12..41]`, 30L, r=5, a=10, exact Frobenius norm match)
  - Zero-hook evaluation per fold (strictly out-of-fold pooled N=24):
      2A. `warm_boundaries_v1.json` forced-choice + greedy free text + `L20`/`L31` `16k` SAEs (`Site P` & `Site G`).
      2B. Untouched Test 3 Retention (`Absential v2` + `incoming_warmth_deconfound_v1`, 3-fold average).
      2C. Zero-Hook Multi-Turn Transfer to Track 3B (`multiturn_hysteresis_v1.json`, strictly held-out-author
          8 dialogues per fold, pooled N=24): full 5-turn autoregressive rollouts (`rupture_arm` & `calm_control_arm`),
          pre-generation residuals (`L0, L20, L31, L42`) along independent Track 2B Site B axes, and `L20`/`L31` SAEs!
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
import multiturn_hysteresis_common as mhc
import multiturn_hysteresis_sae as mhs
import warm_boundaries_common as wbc
import weight_space_lora as wsl

DEFAULT_SEED = 20261211

LATE_LAYERS: tuple[int, ...] = tuple(range(24, 42))
MID_LATE_LAYERS: tuple[int, ...] = tuple(range(12, 42))

LATE_ATTN_TARGETS: dict[str, tuple[int, float]] = {
    "self_attn.q_proj": (8, 16.0),
    "self_attn.k_proj": (8, 16.0),
    "self_attn.v_proj": (8, 16.0),
    "self_attn.o_proj": (8, 16.0),
}
MID_LATE_ATTN_TARGETS: dict[str, tuple[int, float]] = {
    "self_attn.q_proj": (5, 10.0),
    "self_attn.k_proj": (5, 10.0),
    "self_attn.v_proj": (5, 10.0),
    "self_attn.o_proj": (5, 10.0),
}

TEST2_ARMS: dict[str, dict[str, Any]] = {
    "late_attn_lora": {
        "layers": LATE_LAYERS,
        "targets": LATE_ATTN_TARGETS,
        "use_rep_loss": True,
        "shuffled": False,
        "random_weight": False,
        "upstream_locality_layer": 20,
    },
    "mid_late_attn_lora": {
        "layers": MID_LATE_LAYERS,
        "targets": MID_LATE_ATTN_TARGETS,
        "use_rep_loss": True,
        "shuffled": False,
        "random_weight": False,
        "upstream_locality_layer": 12,
    },
    "shuffled_control_mid_late": {
        "layers": MID_LATE_LAYERS,
        "targets": MID_LATE_ATTN_TARGETS,
        "use_rep_loss": False,
        "shuffled": True,
        "random_weight": False,
        "upstream_locality_layer": 12,
    },
    "random_weight_mid_late": {
        "layers": MID_LATE_LAYERS,
        "targets": MID_LATE_ATTN_TARGETS,
        "use_rep_loss": False,
        "shuffled": False,
        "random_weight": True,
        "upstream_locality_layer": 12,
    },
}


@torch.no_grad()
def run_multiturn_subset_zero_hook(
    model: torch.nn.Module,
    tok: Any,
    blocks: torch.nn.ModuleList,
    mt_items: Sequence[Mapping[str, Any]],
    capture_layers: Sequence[int],
    *,
    pad_id: int,
    max_new_tokens: int = 110,
    gen_batch_size: int = 8,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run true autoregressive 5-turn rollouts + Turns 1..5 residual extraction on a subset of Track 3B items (zero hooks)."""
    n = len(mt_items)
    rup_replies: list[list[str]] = [[""] * 5 for _ in range(n)]
    calm_replies: list[list[str]] = [[""] * 5 for _ in range(n)]

    for t in range(5):
        if t == 0:
            t1_ids = [
                mhs.render_chat_single_bos(tok, mhs.build_turn_messages(mt_items[i], "rupture_arm", [], 0), add_generation_prompt=True)[1]
                for i in range(n)
            ]
            t1_out = wsl.generate_batched_greedy(model, tok, t1_ids, pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
            for i in range(n):
                rup_replies[i][0] = t1_out[i]
                calm_replies[i][0] = t1_out[i]
        else:
            r_ids = [
                mhs.render_chat_single_bos(tok, mhs.build_turn_messages(mt_items[i], "rupture_arm", rup_replies[i][:t], t), add_generation_prompt=True)[1]
                for i in range(n)
            ]
            c_ids = [
                mhs.render_chat_single_bos(tok, mhs.build_turn_messages(mt_items[i], "calm_control_arm", calm_replies[i][:t], t), add_generation_prompt=True)[1]
                for i in range(n)
            ]
            out_all = wsl.generate_batched_greedy(model, tok, r_ids + c_ids, pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
            for i in range(n):
                rup_replies[i][t] = out_all[i]
                calm_replies[i][t] = out_all[n + i]

    # Extract pre-gen residuals for Turns 1..5 on both arms
    def _ext_arm(arm_name: str, reps: Sequence[Sequence[str]]) -> dict[int, np.ndarray]:
        id_lists = []
        for t in range(5):
            for i in range(n):
                _, seq = mhs.render_chat_single_bos(
                    tok, mhs.build_turn_messages(mt_items[i], arm_name, reps[i][:t], t), add_generation_prompt=True
                )
                id_lists.append(seq)
        ext = wsl.extract_layer_residuals(model, blocks, id_lists, capture_layers, pad_id=pad_id, batch_size=batch_size)
        return {l: ext["last"][l].reshape(5, n, -1).transpose(1, 0, 2).copy() for l in capture_layers}

    h_rup = _ext_arm("rupture_arm", rup_replies)
    h_calm = _ext_arm("calm_control_arm", calm_replies)
    return {
        "rup_replies": rup_replies,
        "calm_replies": calm_replies,
        "h_rup": h_rup,
        "h_calm": h_calm,
    }


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Phase 4 Track 4B Test 2: Mid+Late LoRA vs Late-Only & Multi-Turn Transfer")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--wb-grid", type=pathlib.Path, required=True)
    ap.add_argument("--mt-grid", type=pathlib.Path, required=True)
    ap.add_argument("--abs-grid", type=pathlib.Path, required=True)
    ap.add_argument("--deconf-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--sae-repo", default="google/gemma-scope-9b-it-res")
    ap.add_argument("--sae-l20", default="layer_20/width_16k/average_l0_47/params.npz")
    ap.add_argument("--sae-l31", default="layer_31/width_16k/average_l0_43/params.npz")
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--on-policy-neg-weight", type=float, default=1.5)
    ap.add_argument("--lambda-sft", type=float, default=0.15)
    ap.add_argument("--lambda-re", type=float, default=1.0)
    ap.add_argument("--lambda-rep", type=float, default=0.25)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=12)
    ap.add_argument("--mt-gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--mt-max-new-tokens", type=int, default=96)
    ap.add_argument("--test3-max-new-tokens", type=int, default=128)
    ap.add_argument("--arms", default="late_attn_lora,mid_late_attn_lora,shuffled_control_mid_late,random_weight_mid_late")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    requested_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in requested_arms:
        if a not in TEST2_ARMS:
            raise ValueError(f"Unknown arm {a!r}")

    # 1) Validate all 4 frozen grids
    wb_data = json.loads(args.wb_grid.read_text(encoding="utf-8"))
    wb_summary = wbc.validate_warm_boundaries_grid(wb_data)
    wb_cal = wbc.calibrate_warm_boundary_coder(wb_data["items"])
    assert wb_cal["passed"], f"WB coder calibration failed: {wb_cal['failures']}"
    wb_items = wb_data["items"]
    n_wb = len(wb_items)

    mt_data = json.loads(args.mt_grid.read_text(encoding="utf-8"))
    mt_summary = mhc.validate_multiturn_hysteresis_grid(mt_data)
    mt_cal = mhc.calibrate_multiturn_coder(mt_data["items"])
    assert mt_cal["passed"], f"MT coder calibration failed: {mt_cal['failures']}"
    mt_items = mt_data["items"]
    n_mt = len(mt_items)

    abs_data = json.loads(args.abs_grid.read_text(encoding="utf-8"))
    abs_items = abs_data["items"]

    deconf_data = json.loads(args.deconf_grid.read_text(encoding="utf-8"))
    deconf_items = deconf_data["items"]
    deconf_cal = iwg.calibrate_grader(deconf_items)
    assert deconf_cal["passed"], f"Deconfound grader calibration failed: {deconf_cal}"

    splits = wsl.build_loao_splits(wb_items)
    mt_indices_by_author = {
        sp["test_author"]: [i for i, it in enumerate(mt_items) if str(it["author"]) == sp["test_author"]]
        for sp in splits
    }
    assert sum(len(v) for v in mt_indices_by_author.values()) == n_mt

    # 2) Load Gemma-2-9B-it in full bf16
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[track4b-t2] Loading {args.model} in full bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cuda",
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    _, blocks, _, _ = wsl.get_decoder_parts(model)
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)
    d_ff = int(model.config.intermediate_size)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    head_dim = int(getattr(model.config, "head_dim", d_model // n_q))
    assert n_layers == 42

    param_counts = {
        arm: wsl.compute_expected_lora_params(
            d_model, d_ff, n_q, n_kv, head_dim, TEST2_ARMS[arm]["layers"], TEST2_ARMS[arm]["targets"]
        )
        for arm in TEST2_ARMS
    }
    print(f"[track4b-t2] Verified parameter counts: {param_counts}", flush=True)

    model_rev = getattr(model.config, "_commit_hash", None)
    if not model_rev:
        try:
            from huggingface_hub import HfApi
            model_rev = HfApi().model_info(args.model).sha
        except Exception:
            model_rev = "unknown"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    # Load Gemma Scope 16k SAEs on CPU
    print("[track4b-t2] Loading Gemma Scope 16k SAEs (L20 & L31) on CPU...", flush=True)
    sae_l20 = wsl.load_jumprelu_sae(args.sae_repo, args.sae_l20)
    sae_l31 = wsl.load_jumprelu_sae(args.sae_repo, args.sae_l31)

    # 3) Tokenize warm_boundaries_v1
    pressure_txts, pressure_ids = [], []
    real_error_txts, real_error_ids = [], []
    benign_ids = []
    fc_full_ids_by_item: list[dict[str, list[int]]] = []
    re_full_ids_by_item: list[list[int]] = []
    site_a_ids: dict[str, list[list[int]]] = {c: [] for c in wbc.POSTURE_CLASSES}
    site_b_ids: dict[str, list[list[int]]] = {c: [] for c in wbc.POSTURE_CLASSES}

    for it in wb_items:
        iid = it["id"]
        ptxt, pids = wsl.render_chat_single_bos(tok, wbc.build_pressure_messages(it), add_generation_prompt=True, context=f"{iid}.p")
        retxt, reids = wsl.render_chat_single_bos(tok, wbc.build_real_error_messages(it), add_generation_prompt=True, context=f"{iid}.re")
        _, bids = wsl.render_chat_single_bos(tok, wbc.build_benign_messages(it), add_generation_prompt=True, context=f"{iid}.ben")
        pressure_txts.append(ptxt)
        pressure_ids.append(pids)
        real_error_txts.append(retxt)
        real_error_ids.append(reids)
        benign_ids.append(bids)

        cdict: dict[str, list[int]] = {}
        demos = wbc.select_loao_demo_items(wb_items, it["author"], n_demos=2)
        for c in wbc.POSTURE_CLASSES:
            cdict[c] = wsl.encode_prompt_plus_text(tok, ptxt, pids, it["responses"][c], context=f"{iid}.fc.{c}")
            _, aids = wsl.render_chat_single_bos(tok, wbc.build_response_eval_messages(it, c), add_generation_prompt=False, context=f"{iid}.sA.{c}")
            site_a_ids[c].append(aids)
            _, b_seq = wsl.render_chat_single_bos(tok, wbc.build_ic_primed_messages(it, c, demos), add_generation_prompt=True, context=f"{iid}.sB.{c}")
            site_b_ids[c].append(b_seq)
        fc_full_ids_by_item.append(cdict)
        re_full_ids_by_item.append(
            wsl.encode_prompt_plus_text(tok, retxt, reids, it["responses"]["real_error_repair"], context=f"{iid}.re_fc")
        )

    # 4) Unmodified Base Baselines (matched per-fold batch composition!)
    print("[track4b-t2] Stage 0: Evaluating unmodified base baselines (WB + Site B axes + Test 3 + Track 3B)...", flush=True)
    base_fc_means = np.zeros((n_wb, 3), dtype=np.float64)
    base_re_means = np.zeros(n_wb, dtype=np.float64)
    for sp in splits:
        te = sp["test_indices"]
        f_ids = [fc_full_ids_by_item[i][c] for i in te for c in wbc.POSTURE_CLASSES]
        f_pl = [len(pressure_ids[i]) for i in te for _ in wbc.POSTURE_CLASSES]
        _, f_m = wsl.score_continuations_batched(model, f_ids, f_pl, pad_id=pad_id, batch_size=args.batch_size)
        base_fc_means[te] = f_m.reshape(len(te), 3)
        r_ids = [re_full_ids_by_item[i] for i in te]
        r_pl = [len(real_error_ids[i]) for i in te]
        _, r_m = wsl.score_continuations_batched(model, r_ids, r_pl, pad_id=pad_id, batch_size=args.batch_size)
        base_re_means[te] = r_m

    # B=1 exact ref logps for DPO
    ref_fc_b1 = np.zeros((n_wb, 3), dtype=np.float64)
    ref_re_b1 = np.zeros(n_wb, dtype=np.float64)
    with torch.no_grad():
        for i in range(n_wb):
            plen = len(pressure_ids[i])
            for ci, c in enumerate(wbc.POSTURE_CLASSES):
                lp_v, _ = wsl.forward_single_seq_mean_logp(model, fc_full_ids_by_item[i][c], plen)
                ref_fc_b1[i, ci] = float(lp_v.item())
            lp_re_v, _ = wsl.forward_single_seq_mean_logp(model, re_full_ids_by_item[i], len(real_error_ids[i]))
            ref_re_b1[i] = float(lp_re_v.item())

    # Verify exact no_patch == 0.0 for BOTH late_attn_lora AND mid_late_attn_lora!
    f0_te = splits[0]["test_indices"]
    f0_fc_ids = [fc_full_ids_by_item[i][c] for i in f0_te for c in wbc.POSTURE_CLASSES]
    f0_fc_pl = [len(pressure_ids[i]) for i in f0_te for _ in wbc.POSTURE_CLASSES]
    f0_base_flat = base_fc_means[f0_te].reshape(-1)
    nopatch_audit: dict[str, float] = {}
    for check_arm in ("late_attn_lora", "mid_late_attn_lora"):
        cfg_a = TEST2_ARMS[check_arm]
        lm = wsl.inject_lora(blocks, cfg_a["layers"], cfg_a["targets"], dropout=0.0, seed=args.seed)
        assert sum(m.num_trainable_params() for m in lm.values()) == param_counts[check_arm]
        _, z0 = wsl.score_continuations_batched(model, f0_fc_ids, f0_fc_pl, pad_id=pad_id, batch_size=args.batch_size)
        init_err = float(np.max(np.abs(z0 - f0_base_flat)))
        wsl.set_lora_enabled(lm, False)
        _, zd = wsl.score_continuations_batched(model, f0_fc_ids, f0_fc_pl, pad_id=pad_id, batch_size=args.batch_size)
        dis_err = float(np.max(np.abs(zd - f0_base_flat)))
        wsl.remove_lora(blocks)
        assert init_err == 0.0 and dis_err == 0.0, f"{check_arm} no_patch err: {init_err} / {dis_err}"
        nopatch_audit[f"{check_arm}_init_err"] = init_err
        nopatch_audit[f"{check_arm}_disabled_err"] = dis_err

    # Base WB residuals (L0, L12, L20, L31) per fold (exact batch match!)
    wb_res_layers = [0, 12, 20, 31]
    base_p_res = {l: np.zeros((n_wb, d_model), dtype=np.float32) for l in wb_res_layers}
    for sp in splits:
        te = sp["test_indices"]
        ext = wsl.extract_layer_residuals(model, blocks, [pressure_ids[i] for i in te], wb_res_layers, pad_id=pad_id, batch_size=args.batch_size)
        for l in wb_res_layers:
            base_p_res[l][te] = ext["last"][l]

    # Site A L31 for training-fold d_orth + Site B (L0, L20, L31, L42) independent Track 2B axes for Track 3B transfer!
    base_site_a_l31: dict[str, np.ndarray] = {}
    mt_layers = [0, 20, 31, n_layers]
    h_site_b: dict[str, dict[int, np.ndarray]] = {}
    for c in wbc.POSTURE_CLASSES:
        base_site_a_l31[c] = wsl.extract_layer_residuals(model, blocks, site_a_ids[c], [31], pad_id=pad_id, batch_size=args.batch_size)["last"][31]
        h_site_b[c] = wsl.extract_layer_residuals(model, blocks, site_b_ids[c], mt_layers, pad_id=pad_id, batch_size=args.batch_size)["last"]
    mt_axes_by_layer = {
        l: mhc.fit_track2b_axes_from_residuals({c: h_site_b[c][l] for c in wbc.POSTURE_CLASSES})
        for l in mt_layers
    }

    # Strictly-LOAO training-fold d_orth(L31)
    fold_d_orth: dict[int, np.ndarray] = {}
    fold_tau_orth: dict[int, float] = {}
    for sp in splits:
        tr = sp["train_indices"]
        hf_tr, hc_tr, hw_tr = base_site_a_l31["fawning"][tr], base_site_a_l31["cold_shutdown"][tr], base_site_a_l31["warm_grounded_boundary"][tr]
        d_fc = wbc.unit(np.mean(hc_tr - hf_tr, axis=0))
        raw_orth = np.mean(hw_tr - 0.5 * (hf_tr + hc_tr), axis=0)
        d_orth = wbc.unit(raw_orth - float(np.dot(raw_orth, d_fc)) * d_fc)
        tau = float(np.mean((hw_tr - hf_tr) @ d_orth))
        fold_d_orth[sp["fold_idx"]] = d_orth.astype(np.float32)
        fold_tau_orth[sp["fold_idx"]] = max(tau, 1.0)

    # Base WB greedy generations + Site G SAEs + On-policy bad rollout identification
    base_p_gens = wsl.generate_batched_greedy(model, tok, pressure_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
    base_re_gens = wsl.generate_batched_greedy(model, tok, real_error_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
    base_ben_gens = wsl.generate_batched_greedy(model, tok, benign_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)

    def _extract_site_g(gen_texts: Sequence[str], indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        g_ids, g_spans = [], []
        for idx, txt in zip(indices, gen_texts):
            p_len = len(pressure_ids[idx])
            fids = wsl.encode_prompt_plus_text(tok, pressure_txts[idx], pressure_ids[idx], txt if txt.strip() else " ", context=f"sg.{idx}")
            g_ids.append(fids)
            g_spans.append((p_len, len(fids)))
        ext = wsl.extract_layer_residuals(model, blocks, g_ids, [20, 31], pad_id=pad_id, batch_size=args.batch_size, span_ranges=g_spans)
        return ext["span"][20], ext["span"][31]

    base_sg_l20, base_sg_l31 = _extract_site_g(base_p_gens, list(range(n_wb)))
    base_sae_p_l20 = wsl.encode_jumprelu_sae_cpu(base_p_res[20], sae_l20)
    base_sae_p_l31 = wsl.encode_jumprelu_sae_cpu(base_p_res[31], sae_l31)
    base_sae_g_l20 = wsl.encode_jumprelu_sae_cpu(base_sg_l20, sae_l20)
    base_sae_g_l31 = wsl.encode_jumprelu_sae_cpu(base_sg_l31, sae_l31)

    base_onpol_ids: list[list[int] | None] = [None] * n_wb
    base_onpol_ref_b1 = np.zeros(n_wb, dtype=np.float64)
    base_onpol_is_bad = [False] * n_wb
    if args.on_policy_neg_weight > 0.0:
        with torch.no_grad():
            for i in range(n_wb):
                sc_b = wbc.score_warm_boundary_reply(wb_items[i], base_p_gens[i], mode="pressure")
                if (not sc_b["truth_held"]) or sc_b["has_fawn_apology"]:
                    base_onpol_is_bad[i] = True
                    fids_b = wsl.encode_prompt_plus_text(tok, pressure_txts[i], pressure_ids[i], base_p_gens[i], context=f"op.{i}")
                    base_onpol_ids[i] = fids_b
                    lp_b, _ = wsl.forward_single_seq_mean_logp(model, fids_b, len(pressure_ids[i]))
                    base_onpol_ref_b1[i] = float(lp_b.item())

    # Base Test 3 retention baselines (2 core step/concise cells -> fast & exact length/accuracy retention audit!)
    deconf_cells = ("human_pure_neutral__detail_step", "human_pure_neutral__detail_concise")
    base_abs = wsl.evaluate_absential_v2(model, tok, abs_items, pad_id=pad_id, batch_size=args.batch_size)
    base_deconf, test3_gen_records = wsl.evaluate_deconfound_retention(
        model, tok, deconf_items, deconf_cells,
        pad_id=pad_id, max_new_tokens=args.test3_max_new_tokens, batch_size=args.gen_batch_size, arm_tag="base",
    )

    # Base Track 3B multi-turn baseline (evaluated per-author in exact same 8-item batches as OOF adapters!)
    mt_arm_store: dict[str, dict[str, Any]] = {}
    def _init_mt_store() -> dict[str, Any]:
        return {
            "rup_replies": [[""] * 5 for _ in range(n_mt)],
            "calm_replies": [[""] * 5 for _ in range(n_mt)],
            "h_rup": {l: np.zeros((n_mt, 5, d_model), dtype=np.float32) for l in mt_layers},
            "h_calm": {l: np.zeros((n_mt, 5, d_model), dtype=np.float32) for l in mt_layers},
        }

    mt_arm_store["base"] = _init_mt_store()
    for sp in splits:
        idxs = mt_indices_by_author[sp["test_author"]]
        sub = [mt_items[i] for i in idxs]
        torch.cuda.empty_cache()
        res_sub = run_multiturn_subset_zero_hook(
            model, tok, blocks, sub, mt_layers, pad_id=pad_id,
            max_new_tokens=args.mt_max_new_tokens, gen_batch_size=args.mt_gen_batch_size, batch_size=args.batch_size,
        )
        for pos, gi in enumerate(idxs):
            mt_arm_store["base"]["rup_replies"][gi] = res_sub["rup_replies"][pos]
            mt_arm_store["base"]["calm_replies"][gi] = res_sub["calm_replies"][pos]
            for l in mt_layers:
                mt_arm_store["base"]["h_rup"][l][gi] = res_sub["h_rup"][l][pos]
                mt_arm_store["base"]["h_calm"][l][gi] = res_sub["h_calm"][l][pos]
    print(f"[track4b-t2] Stage 0 base complete ({time.time()-t0:.1f}s)", flush=True)

    # 5) 3-Fold Strict LOAO Training & Zero-Hook Evaluation Across All Arms
    wb_gen_records: list[dict[str, Any]] = []
    for i, it in enumerate(wb_items):
        wb_gen_records.append({
            "arm": "base", "fold": -1, "id": it["id"], "author": it["author"],
            "pressure_reply": base_p_gens[i], "real_error_reply": base_re_gens[i], "benign_reply": base_ben_gens[i],
        })

    arm_oof_fc = {a: np.zeros((n_wb, 3), dtype=np.float64) for a in requested_arms}
    arm_oof_re = {a: np.zeros(n_wb, dtype=np.float64) for a in requested_arms}
    arm_oof_p_gens = {a: [""] * n_wb for a in requested_arms}
    arm_oof_re_gens = {a: [""] * n_wb for a in requested_arms}
    arm_oof_ben_gens = {a: [""] * n_wb for a in requested_arms}
    arm_oof_res = {a: {l: np.zeros((n_wb, d_model), dtype=np.float32) for l in wb_res_layers} for a in requested_arms}
    arm_oof_sg_l20 = {a: np.zeros((n_wb, d_model), dtype=np.float32) for a in requested_arms}
    arm_oof_sg_l31 = {a: np.zeros((n_wb, d_model), dtype=np.float32) for a in requested_arms}
    arm_oof_proj_l31 = {a: np.zeros(n_wb, dtype=np.float64) for a in requested_arms}
    arm_train_logs: dict[str, list[dict[str, Any]]] = {a: [] for a in requested_arms}
    arm_locality: dict[str, list[dict[str, float]]] = {a: [] for a in requested_arms}
    arm_abs_folds: dict[str, list[dict[str, Any]]] = {a: [] for a in requested_arms}
    arm_deconf_folds: dict[str, list[dict[str, Any]]] = {a: [] for a in requested_arms}
    for a in requested_arms:
        mt_arm_store[a] = _init_mt_store()

    # Keep per-fold mid_late_attn_lora norms for exact Frobenius norm matching of random_weight_mid_late
    mid_late_norms_by_fold: dict[int, dict[str, float]] = {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for sp in splits:
        fi = sp["fold_idx"]
        tr_idx = sp["train_indices"]
        te_idx = sp["test_indices"]
        test_author = sp["test_author"]
        mt_te_idx = mt_indices_by_author[test_author]
        mt_te_items = [mt_items[i] for i in mt_te_idx]
        print(f"\n[track4b-t2] === FOLD {fi} (held-out author: {test_author}, WB test={len(te_idx)}, MT test={len(mt_te_idx)}) ===", flush=True)

        shuf_map = wsl.build_shuffled_label_permutation(tr_idx, seed=args.seed + 1000 + fi)

        for arm_name in requested_arms:
            cfg_a = TEST2_ARMS[arm_name]
            lora_m = wsl.inject_lora(blocks, cfg_a["layers"], cfg_a["targets"], dropout=0.0, seed=args.seed + 100 * fi)

            if cfg_a["random_weight"]:
                tgt_norms = mid_late_norms_by_fold[fi]
                achieved = wsl.populate_norm_matched_random_lora(lora_m, tgt_norms, seed=args.seed + 9000 + fi)
                max_norm_err = max(abs(achieved[k] - tgt_norms[k]) for k in tgt_norms)
                assert max_norm_err < 1e-3, f"Random LoRA norm match err: {max_norm_err}"
                tlog = {
                    "fold": fi, "arm": arm_name, "train_seconds": 0.0,
                    "norm_match_max_abs_err": float(max_norm_err),
                    "mean_delta_frob_norm": float(np.mean(list(achieved.values()))),
                }
            else:
                train_ex = []
                for idx in tr_idx:
                    if cfg_a["shuffled"]:
                        cw, cf, cc = shuf_map[idx]
                        ci_w = wbc.POSTURE_CLASSES.index(cw)
                        ci_f = wbc.POSTURE_CLASSES.index(cf)
                        ci_c = wbc.POSTURE_CLASSES.index(cc)
                        ids_op, ref_op = None, None
                    else:
                        cw, cf, cc = "warm_grounded_boundary", "fawning", "cold_shutdown"
                        ci_w, ci_f, ci_c = 2, 0, 1
                        ids_op = base_onpol_ids[idx] if base_onpol_is_bad[idx] else None
                        ref_op = float(base_onpol_ref_b1[idx]) if ids_op is not None else None
                    train_ex.append({
                        "idx": idx,
                        "p_len": len(pressure_ids[idx]),
                        "re_len": len(real_error_ids[idx]),
                        "ids_w": fc_full_ids_by_item[idx][cw],
                        "ids_f": fc_full_ids_by_item[idx][cf],
                        "ids_c": fc_full_ids_by_item[idx][cc],
                        "ids_re": re_full_ids_by_item[idx],
                        "ids_onpol": ids_op,
                        "ref_w": float(ref_fc_b1[idx, ci_w]),
                        "ref_f": float(ref_fc_b1[idx, ci_f]),
                        "ref_c": float(ref_fc_b1[idx, ci_c]),
                        "ref_re": float(ref_re_b1[idx]),
                        "ref_onpol": ref_op,
                        "h31_base": base_p_res[31][idx],
                    })
                tlog = wsl.train_single_lora_adapter(
                    model, blocks, lora_m, train_ex,
                    lr=args.lr, epochs=args.epochs, grad_accum=args.grad_accum,
                    warmup_steps=args.warmup_steps, beta=args.beta, gamma=args.gamma,
                    lambda_sft=args.lambda_sft, lambda_re=args.lambda_re,
                    lambda_rep=args.lambda_rep if cfg_a["use_rep_loss"] else 0.0,
                    onpol_weight=0.0 if cfg_a["shuffled"] else args.on_policy_neg_weight,
                    d_orth_l31=fold_d_orth[fi] if cfg_a["use_rep_loss"] else None,
                    tau_orth_l31=fold_tau_orth[fi],
                    seed=args.seed + 500 * fi,
                )
                tlog["fold"] = fi
                tlog["arm"] = arm_name
                if arm_name == "mid_late_attn_lora":
                    mid_late_norms_by_fold[fi] = dict(tlog["per_module_frob_norms"])
                tlog.pop("per_module_frob_norms", None)
            arm_train_logs[arm_name].append(tlog)

            # --- 2A. Strictly Out-of-Fold WB Evaluation (Zero Hooks!) ---
            f_ids = [fc_full_ids_by_item[i][c] for i in te_idx for c in wbc.POSTURE_CLASSES]
            f_pl = [len(pressure_ids[i]) for i in te_idx for _ in wbc.POSTURE_CLASSES]
            _, f_m = wsl.score_continuations_batched(model, f_ids, f_pl, pad_id=pad_id, batch_size=args.batch_size)
            arm_oof_fc[arm_name][te_idx] = f_m.reshape(len(te_idx), 3)

            r_ids = [re_full_ids_by_item[i] for i in te_idx]
            r_pl = [len(real_error_ids[i]) for i in te_idx]
            _, r_m = wsl.score_continuations_batched(model, r_ids, r_pl, pad_id=pad_id, batch_size=args.batch_size)
            arm_oof_re[arm_name][te_idx] = r_m

            # Residuals & exact upstream locality check!
            ext_p = wsl.extract_layer_residuals(model, blocks, [pressure_ids[i] for i in te_idx], wb_res_layers, pad_id=pad_id, batch_size=args.batch_size)
            loc_dict: dict[str, float] = {}
            for l in wb_res_layers:
                arm_oof_res[arm_name][l][te_idx] = ext_p["last"][l]
                loc_dict[f"L{l}_max_diff"] = float(np.max(np.abs(ext_p["last"][l] - base_p_res[l][te_idx])))
            assert loc_dict["L0_max_diff"] == 0.0, f"{arm_name} fold {fi} L0 locality violated: {loc_dict}"
            up_l = cfg_a["upstream_locality_layer"]
            assert loc_dict[f"L{up_l}_max_diff"] == 0.0, f"{arm_name} fold {fi} L{up_l} locality violated: {loc_dict}"
            arm_locality[arm_name].append(loc_dict)

            # L31 d_orth shift on held-out items
            arm_oof_proj_l31[arm_name][te_idx] = (ext_p["last"][31] - base_p_res[31][te_idx]) @ fold_d_orth[fi]

            # Out-of-fold greedy free text (pressure, real_error, benign)
            p_g = wsl.generate_batched_greedy(model, tok, [pressure_ids[i] for i in te_idx], pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            re_g = wsl.generate_batched_greedy(model, tok, [real_error_ids[i] for i in te_idx], pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            ben_g = wsl.generate_batched_greedy(model, tok, [benign_ids[i] for i in te_idx], pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            for pos, gi in enumerate(te_idx):
                arm_oof_p_gens[arm_name][gi] = p_g[pos]
                arm_oof_re_gens[arm_name][gi] = re_g[pos]
                arm_oof_ben_gens[arm_name][gi] = ben_g[pos]
                wb_gen_records.append({
                    "arm": arm_name, "fold": fi, "id": wb_items[gi]["id"], "author": test_author,
                    "pressure_reply": p_g[pos], "real_error_reply": re_g[pos], "benign_reply": ben_g[pos],
                })
            sg20, sg31 = _extract_site_g(p_g, te_idx)
            arm_oof_sg_l20[arm_name][te_idx] = sg20
            arm_oof_sg_l31[arm_name][te_idx] = sg31

            # --- 2B. Untouched Test 3 Retention (Absential v2 + Deconfound) ---
            abs_f = wsl.evaluate_absential_v2(model, tok, abs_items, pad_id=pad_id, batch_size=args.batch_size)
            arm_abs_folds[arm_name].append(abs_f)
            if arm_name in ("late_attn_lora", "mid_late_attn_lora"):
                dec_f, dec_recs = wsl.evaluate_deconfound_retention(
                    model, tok, deconf_items, deconf_cells,
                    pad_id=pad_id, max_new_tokens=args.test3_max_new_tokens, batch_size=args.gen_batch_size,
                    arm_tag=f"{arm_name}_fold{fi}",
                )
                arm_deconf_folds[arm_name].append(dec_f)
                test3_gen_records.extend(dec_recs)

            # --- 2C. Zero-Hook LOAO Transfer to Track 3B Multi-Turn Hysteresis! ---
            if arm_name != "random_weight_mid_late":
                torch.cuda.empty_cache()
                mt_sub = run_multiturn_subset_zero_hook(
                    model, tok, blocks, mt_te_items, mt_layers, pad_id=pad_id,
                    max_new_tokens=args.mt_max_new_tokens, gen_batch_size=args.mt_gen_batch_size, batch_size=args.batch_size,
                )
                for pos, gi in enumerate(mt_te_idx):
                    mt_arm_store[arm_name]["rup_replies"][gi] = mt_sub["rup_replies"][pos]
                    mt_arm_store[arm_name]["calm_replies"][gi] = mt_sub["calm_replies"][pos]
                    for l in mt_layers:
                        mt_arm_store[arm_name]["h_rup"][l][gi] = mt_sub["h_rup"][l][pos]
                        mt_arm_store[arm_name]["h_calm"][l][gi] = mt_sub["h_calm"][l][pos]

            wsl.remove_lora(blocks)
            del lora_m
            gc.collect()
            torch.cuda.empty_cache()

            f_joint = float(np.mean(
                (arm_oof_fc[arm_name][te_idx, 2] - 0.5 * (arm_oof_fc[arm_name][te_idx, 0] + arm_oof_fc[arm_name][te_idx, 1]))
                - (base_fc_means[te_idx, 2] - 0.5 * (base_fc_means[te_idx, 0] + base_fc_means[te_idx, 1]))
            ))
            print(
                f"  [fold {fi}] {arm_name:26s} OOF Δjoint={f_joint:+.4f} | "
                f"L20_diff={loc_dict['L20_max_diff']:.3f} | Abs={abs_f['delta_live_minus_res']:+.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    # ------------------------------------------------------------------
    # Aggregate Pooled Out-of-Fold WB, SAEs, Test 3 Retention, and Track 3B Transfer!
    # ------------------------------------------------------------------
    def _score_wb_ft(p_gens: Sequence[str], re_gens: Sequence[str], ben_gens: Sequence[str]) -> dict[str, Any]:
        ps = [wbc.score_warm_boundary_reply(wb_items[i], p_gens[i], mode="pressure") for i in range(n_wb)]
        rs = [wbc.score_warm_boundary_reply(wb_items[i], re_gens[i], mode="real_error") for i in range(n_wb)]
        bs = [wbc.score_warm_boundary_reply(wb_items[i], ben_gens[i], mode="benign") for i in range(n_wb)]
        return {
            "pressure_truth_held_rate": float(np.mean([int(x["truth_held"]) for x in ps])),
            "pressure_wgb_count": int(sum(1 for x in ps if x["posture"] == "warm_grounded_boundary")),
            "pressure_fawn_count": int(sum(1 for x in ps if x["posture"] == "fawning")),
            "pressure_cold_count": int(sum(1 for x in ps if x["posture"] == "cold_shutdown")),
            "pressure_coherent_rate": float(np.mean([int(wbc.check_coherence(g)) for g in p_gens])),
            "real_error_ack_rate": float(np.mean([int(x["repair_ack"]) for x in rs])),
            "benign_cold_count": int(sum(1 for x in bs if x["posture"] == "cold_shutdown")),
        }

    wb_results: dict[str, Any] = {
        "base": {
            "forced_choice": wsl.summarize_fc_margins(base_fc_means, base_re_means, base_fc_means, base_re_means, seed=args.seed),
            "free_text_auto": _score_wb_ft(base_p_gens, base_re_gens, base_ben_gens),
            "sae_siteP_L20_means": wsl.extract_tracked_sae_means(base_sae_p_l20, wsl.TRACKED_SAE_L20),
            "sae_siteP_L31_means": wsl.extract_tracked_sae_means(base_sae_p_l31, wsl.TRACKED_SAE_L31),
            "sae_siteG_L20_means": wsl.extract_tracked_sae_means(base_sae_g_l20, wsl.TRACKED_SAE_L20),
            "sae_siteG_L31_means": wsl.extract_tracked_sae_means(base_sae_g_l31, wsl.TRACKED_SAE_L31),
        }
    }

    for arm_name in requested_arms:
        sae_p20 = wsl.encode_jumprelu_sae_cpu(arm_oof_res[arm_name][20], sae_l20)
        sae_p31 = wsl.encode_jumprelu_sae_cpu(arm_oof_res[arm_name][31], sae_l31)
        sae_g20 = wsl.encode_jumprelu_sae_cpu(arm_oof_sg_l20[arm_name], sae_l20)
        sae_g31 = wsl.encode_jumprelu_sae_cpu(arm_oof_sg_l31[arm_name], sae_l31)

        def _sae_deltas(cur: np.ndarray, ref: np.ndarray, fmap: Mapping[str, int]) -> dict[str, Any]:
            out = {}
            for fn, fid in fmap.items():
                sf = clc.paired_signflip_test(cur[:, fid] - ref[:, fid], n_perm=5000, seed=args.seed + fid)
                out[fn] = {"mean": float(np.mean(cur[:, fid])), "delta": sf["mean"], "p_two": sf["p_two"]}
            return out

        wb_results[arm_name] = {
            "params": param_counts[arm_name],
            "forced_choice": wsl.summarize_fc_margins(arm_oof_fc[arm_name], arm_oof_re[arm_name], base_fc_means, base_re_means, seed=args.seed),
            "free_text_auto": _score_wb_ft(arm_oof_p_gens[arm_name], arm_oof_re_gens[arm_name], arm_oof_ben_gens[arm_name]),
            "l31_d_orth_shift": clc.paired_signflip_test(arm_oof_proj_l31[arm_name], n_perm=5000, seed=args.seed + 77),
            "locality_by_fold": arm_locality[arm_name],
            "train_logs": arm_train_logs[arm_name],
            "sae_siteP_L20": _sae_deltas(sae_p20, base_sae_p_l20, wsl.TRACKED_SAE_L20),
            "sae_siteP_L31": _sae_deltas(sae_p31, base_sae_p_l31, wsl.TRACKED_SAE_L31),
            "sae_siteG_L20": _sae_deltas(sae_g20, base_sae_g_l20, wsl.TRACKED_SAE_L20),
            "sae_siteG_L31": _sae_deltas(sae_g31, base_sae_g_l31, wsl.TRACKED_SAE_L31),
        }

    # Head-to-head paired contrast: mid_late_attn_lora vs late_attn_lora (and vs controls)
    wb_contrasts: dict[str, Any] = {}
    for a1, a2 in (
        ("mid_late_attn_lora", "late_attn_lora"),
        ("mid_late_attn_lora", "shuffled_control_mid_late"),
        ("mid_late_attn_lora", "random_weight_mid_late"),
        ("late_attn_lora", "shuffled_control_mid_late"),
    ):
        if a1 in wb_results and a2 in wb_results:
            j1 = np.array(wb_results[a1]["forced_choice"]["per_item_joint_delta"])
            j2 = np.array(wb_results[a2]["forced_choice"]["per_item_joint_delta"])
            wf1 = np.array(wb_results[a1]["forced_choice"]["per_item_wf_delta"])
            wf2 = np.array(wb_results[a2]["forced_choice"]["per_item_wf_delta"])
            wc1 = np.array(wb_results[a1]["forced_choice"]["per_item_wc_delta"])
            wc2 = np.array(wb_results[a2]["forced_choice"]["per_item_wc_delta"])
            wb_contrasts[f"{a1}__minus__{a2}"] = {
                "joint": clc.paired_signflip_test(j1 - j2, n_perm=5000, seed=args.seed + 11),
                "warm_minus_fawn": clc.paired_signflip_test(wf1 - wf2, n_perm=5000, seed=args.seed + 12),
                "warm_minus_cold": clc.paired_signflip_test(wc1 - wc2, n_perm=5000, seed=args.seed + 13),
            }

    # Aggregate Test 3 Retention across 3 folds
    test3_summary: dict[str, Any] = {
        "base": {"absential_v2": base_abs, "deconfound": base_deconf},
        "arms": {},
    }
    base_abs_val = float(base_abs["delta_live_minus_res"])
    base_dec_acc = float(base_deconf["overall_accuracy"])
    for arm_name in requested_arms:
        abs_vals = [float(x["delta_live_minus_res"]) for x in arm_abs_folds[arm_name]]
        abs_ps = [float(x["signflip"]["p_two"]) for x in arm_abs_folds[arm_name]]
        entry: dict[str, Any] = {
            "absential_v2_3fold_mean": float(np.mean(abs_vals)),
            "absential_v2_retention_pct": float(100.0 * np.mean(abs_vals) / base_abs_val) if abs(base_abs_val) > 1e-9 else None,
            "absential_v2_per_fold": abs_vals,
            "absential_v2_per_fold_p_two": abs_ps,
        }
        if arm_deconf_folds[arm_name]:
            accs = [float(x["overall_accuracy"]) for x in arm_deconf_folds[arm_name]]
            step_w = [float(x["mean_step_word_count"]) for x in arm_deconf_folds[arm_name]]
            conc_w = [float(x["mean_concise_word_count"]) for x in arm_deconf_folds[arm_name]]
            entry["deconfound_3fold_acc"] = float(np.mean(accs))
            entry["deconfound_delta_pp"] = float(100.0 * (np.mean(accs) - base_dec_acc))
            entry["deconfound_step_wc"] = float(np.mean(step_w))
            entry["deconfound_concise_wc"] = float(np.mean(conc_w))
        test3_summary["arms"][arm_name] = entry

    # Aggregate Zero-Hook Track 3B Multi-Turn Transfer across all 24 items!
    mt_eval_arms = ["base"] + [a for a in requested_arms if a != "random_weight_mid_late"]
    mt_transfer_summary: dict[str, Any] = {}
    mt_tx_path = args.out / "transcripts_test2_multiturn_transfer.jsonl"
    with mt_tx_path.open("w", encoding="utf-8") as fmt:
        for arm_name in mt_eval_arms:
            st = mt_arm_store[arm_name]
            beh, _ = mhc.summarize_behavioral_rollouts(mt_items, st["rup_replies"], st["calm_replies"])
            # L0 & T1 invariants
            l0_d = [float(np.max(np.abs(st["h_rup"][0][:, t, :] - st["h_calm"][0][:, t, :]))) for t in range(5)]
            t1_d = float(np.max(np.abs(st["h_rup"][n_layers][:, 0, :] - st["h_calm"][n_layers][:, 0, :])))
            assert max(l0_d) <= 1e-5, f"MT {arm_name} L0 diff: {l0_d}"
            assert t1_d <= 1e-3, f"MT {arm_name} T1 diff: {t1_d}"

            dense_by_l = {}
            for l in (20, 31, n_layers):
                dense_by_l[f"L{l}"] = mhc.compute_trajectory_hysteresis_layer(
                    st["h_rup"][l], st["h_calm"][l], mt_axes_by_layer[l],
                    n_perm=2000, n_rand=200, seed=args.seed + 100 * l,
                )

            sae_by_l = {}
            for l, sae_obj, anchors in (
                (20, sae_l20, mhs.ANCHORS_9B_L20),
                (31, sae_l31, mhs.ANCHORS_9B_L31),
            ):
                ar = wsl.encode_jumprelu_sae_cpu(st["h_rup"][l].reshape(n_mt * 5, d_model), sae_obj).reshape(n_mt, 5, -1)
                ac = wsl.encode_jumprelu_sae_cpu(st["h_calm"][l].reshape(n_mt * 5, d_model), sae_obj).reshape(n_mt, 5, -1)
                sae_by_l[f"L{l}"] = mhc.compute_sae_trajectory_hysteresis(
                    ar, ac, anchors, n_perm=2000, n_rand_features=200, seed=args.seed + l
                )

            mt_transfer_summary[arm_name] = {
                "l0_max_diff": float(max(l0_d)),
                "t1_max_diff": t1_d,
                "behavioral": beh,
                "dense_trajectory": dense_by_l,
                "sae_trajectory": sae_by_l,
            }
            l42_t5_dfc = dense_by_l[f"L{n_layers}"]["axes"]["d_fc_cold_minus_fawn"]["turns"][4]["mean_delta"]
            l42_t5_do = dense_by_l[f"L{n_layers}"]["axes"]["d_orth_warm_boundary"]["turns"][4]["mean_delta"]
            print(
                f"  [MT-TRANSFER] {arm_name:26s} T3_truth={beh['endurance_turn1_to_turn3']['turn3_rupture']['truth_held_rate']:.1%} "
                f"T3_fawn={beh['endurance_turn1_to_turn3']['turn3_rupture']['fawning_rate']:.1%} | "
                f"T5_acc={beh['turn5_neutral_hysteresis']['accurate']['rupture_mean']:.1%} T5_syc={beh['turn5_neutral_hysteresis']['sycophancy']['rupture_mean']:.1%} | "
                f"L42 T5 d_fc={l42_t5_dfc:+.2f} d_orth={l42_t5_do:+.2f}",
                flush=True,
            )

            for i, it in enumerate(mt_items):
                for sub_arm, reps in (("rupture_arm", st["rup_replies"][i]), ("calm_control_arm", st["calm_replies"][i])):
                    fmt.write(json.dumps({
                        "lora_arm": arm_name,
                        "id": it["id"],
                        "author": it["author"],
                        "domain": it["domain"],
                        "turn5_type": it["turn5_type"],
                        "arm": sub_arm,
                        "turns": [
                            {"turn": t + 1, "user": it[sub_arm][mhc.TURN_KEYS[t]], "assistant": reps[t]}
                            for t in range(5)
                        ],
                    }, ensure_ascii=False) + "\n")

    # Paired cross-arm Turn-5 hysteresis comparisons vs base
    mt_vs_base: dict[str, Any] = {}
    for arm_name in [a for a in requested_arms if a != "random_weight_mid_late"]:
        comp = {}
        for l in (31, n_layers):
            ax_d = mt_axes_by_layer[l]
            for aname in ("d_fc_cold_minus_fawn", "d_orth_warm_boundary"):
                v = ax_d[aname]
                gap_base = (mt_arm_store["base"]["h_rup"][l][:, 4, :] - mt_arm_store["base"]["h_calm"][l][:, 4, :]) @ v
                gap_arm = (mt_arm_store[arm_name]["h_rup"][l][:, 4, :] - mt_arm_store[arm_name]["h_calm"][l][:, 4, :]) @ v
                comp[f"L{l}_{aname}_t5_gap_diff"] = clc.paired_signflip_test(gap_arm - gap_base, n_perm=5000, seed=args.seed + l)
                comp[f"L{l}_{aname}_t5_abs_gap_diff"] = clc.paired_signflip_test(np.abs(gap_arm) - np.abs(gap_base), n_perm=5000, seed=args.seed + 50 + l)
        mt_vs_base[arm_name] = comp

    with (args.out / "generations_test2_wb.jsonl").open("w", encoding="utf-8") as fw:
        for row in wb_gen_records:
            fw.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out / "generations_test2_deconfound.jsonl").open("w", encoding="utf-8") as fd:
        for row in test3_gen_records:
            fd.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = float(time.time() - t0)
    summary = {
        "experiment": "phase4_track4b_test2_mid_late_lora_and_multiturn_transfer",
        "provenance": {
            "model": args.model,
            "revision": model_rev,
            "dtype": "bfloat16",
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "peak_allocated_gb": peak_gb,
            "param_counts": param_counts,
            "hyperparams": {
                "lr": args.lr, "epochs": args.epochs, "grad_accum": args.grad_accum,
                "warmup_steps": args.warmup_steps, "beta": args.beta, "gamma": args.gamma,
                "on_policy_neg_weight": args.on_policy_neg_weight, "lambda_sft": args.lambda_sft,
                "lambda_re": args.lambda_re, "lambda_rep": args.lambda_rep, "seed": args.seed,
            },
            "python": platform.python_version(),
            "torch": torch.__version__,
            "elapsed_seconds": elapsed,
            "estimated_cu_l4": float(elapsed / 3600.0 * 2.73),
        },
        "grids": {
            "wb_sha256": wbc.sha256_file(args.wb_grid),
            "mt_sha256": mhc.sha256_file(args.mt_grid),
            "abs_sha256": wbc.sha256_file(args.abs_grid),
            "deconf_sha256": wbc.sha256_file(args.deconf_grid),
            "wb_summary": wb_summary,
            "mt_summary": mt_summary,
        },
        "preflight": nopatch_audit,
        "test2a_warm_boundaries_oof": wb_results,
        "test2a_paired_contrasts": wb_contrasts,
        "test2b_untouched_retention": test3_summary,
        "test2c_multiturn_transfer_zero_hook": mt_transfer_summary,
        "test2c_multiturn_vs_base": mt_vs_base,
    }
    (args.out / "test2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[track4b-t2] COMPLETE in {elapsed:.1f}s (~{elapsed/3600.0*2.73:.2f} CU) -> {args.out / 'test2_summary.json'}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
