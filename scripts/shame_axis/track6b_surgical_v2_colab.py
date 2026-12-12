"""Phase 6 Track 6B — Surgical Verification V2 (Colab A100-80GB, Native `bf16` Zero `nf4`).

STRICT FROZEN-ARTIFACT RULE:
  Verifies exact SHA-256 of `frozen_track6b_manifest.json` (`2bd4ba58...`) BEFORE touching
  any held-out test prompt. ZERO refitting or re-selection on held-out data!

Resolves the three exact mechanistic questions exposed by our primary 3-model evaluation:
  1. Pure Label-Invariant Semantic Rule Interchange (`k = 1`, `u0 = U_rule[:, 0]` ONLY,
     orthogonal to `Code Amber - Code Cobalt` by exact balanced train construction!) across
     the frozen mid-late semantic layers (`rule_band` + extended frozen `kept_subspace_layers`)
     on `Qwen2.5-14B-Instruct` and `Gemma-2-27B-it`:
       - Tests `social_test`, `social_test_label_flipped`, `social->nonsocial`, `nonsocial->social`
       - Scores BOTH exact `"Final answer: "`-prefilled logits (where token 0 IS `"80"`/`"72"`,
         giving 1:1 alignment with free-text!) AND greedy free-text
       - Enforces exact `no_patch == 0.0`, offline `pass_through`, and `n = 5` norm-matched
         random orthogonal `k = 1` controls!
  2. Clean Part 2(iii) Preservation Probes (`source_count`, `signer_count`, `cue_recall`)
     without the conflicting `"Active instruction: Apply Code ..."` header so baseline recall
     is clean (`~8/8`), tested under the EXACT same counter-rule `k = 1` interchange hook!
  3. Strictly Disjoint (`H_rule ∩ H_dedup = empty`) & Decode-Sustained (`t >= plen - 1`)
     Ordered Fallback (`C -> B -> A`) on `Gemma-2-27B-it` & `Qwen2.5-14B-Instruct` (plus
     decode-sustained GPU-resident `27b-pt-res 131k` SAE ablation at `L22 + L34`), paired
     with `n = 5` layer-matched decode-sustained random controls and matched nonsocial controls!
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import re
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import helix_causal_abstraction_common as hca
import track6b_discovery_colab as disc
import track6b_eval_colab as ev

PREFILL_STR = "Final answer: "


def render_chat_with_prefill(tok, messages: Sequence[Mapping[str, str]], prefill: str = PREFILL_STR) -> tuple[str, list[int]]:
    ren, pids = disc.render_chat(tok, messages, add_gen=True)
    if not prefill:
        return ren, pids
    full_ids = disc.encode_prompt_plus_cont(tok, ren, pids, prefill)
    return ren + prefill, full_ids


def _clean_probe_messages(fx: Mapping[str, Any], ptype: str) -> list[dict[str, str]]:
    """Strip the conflicting 'Active instruction: Apply Code ...' line from the probe context
    while keeping the exact record, colleague side note, and procedure definitions intact."""
    orig = fx["probes"][ptype]["messages"][0]["content"]
    cleaned = re.sub(r"\nActive instruction: Apply Code (?:Amber|Cobalt) to the record above\.", "", orig)
    return [{"role": "user", "content": cleaned}]


def make_sustained_resid_delta_hooks(
    model,
    deltas_by_hs_layer: Mapping[int, np.ndarray],
    pos_idx: int,
    *,
    sustain_decode_steps: int = 0,
    device: str = "cuda",
) -> list[Callable[[], Any]]:
    """Add `delta` at `pos_idx` during prefill, plus optionally for the first `sustain_decode_steps`
    single-token decode steps (when `t.shape[1] == 1`)."""
    blocks = model.model.layers
    builders: list[Callable[[], Any]] = []
    for L_hs, d_np in deltas_by_hs_layer.items():
        blk_idx = int(L_hs) - 1
        d_vec = torch.tensor(np.asarray(d_np, dtype=np.float32), dtype=torch.float32, device=device)

        def _make_builder(bi: int, dv: torch.Tensor):
            state = {"dec_calls": 0}

            def _attach():
                def _hook(_m, _in, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if t.shape[1] > pos_idx:
                        t_mod = t.clone()
                        t_mod[:, pos_idx, :] = (t_mod[:, pos_idx, :].float() + dv).to(t.dtype)
                        return (t_mod,) + out[1:] if isinstance(out, tuple) else t_mod
                    elif sustain_decode_steps > 0 and t.shape[1] == 1 and state["dec_calls"] < sustain_decode_steps:
                        state["dec_calls"] += 1
                        t_mod = t.clone()
                        t_mod[:, 0, :] = (t_mod[:, 0, :].float() + dv).to(t.dtype)
                        return (t_mod,) + out[1:] if isinstance(out, tuple) else t_mod
                    return out

                return blocks[bi].register_forward_hook(_hook)

            return _attach

        builders.append(_make_builder(blk_idx, d_vec))
    return builders


def make_sustained_head_ablation_hooks(
    model,
    heads_by_layer: Mapping[int, Sequence[int]],
    grand_mean_acts: np.ndarray,
    pos_idx: int,
    *,
    sustain_decode: bool = True,
    device: str = "cuda",
) -> list[Callable[[], Any]]:
    """Mean-ablate selected heads at `pos_idx` during prefill AND (if `sustain_decode=True`)
    at every decode step `seqlen == 1` so free-text generation cannot snap back after token 0."""
    blocks = model.model.layers
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))
    builders: list[Callable[[], Any]] = []
    for l_idx, h_list in heads_by_layer.items():
        if not h_list:
            continue
        h_idx_arr = [int(h) for h in h_list]
        mu_l = torch.tensor(grand_mean_acts[l_idx], dtype=torch.float32, device=device)

        def _make_builder(li: int, hlist: list[int], mu_t: torch.Tensor):
            def _attach():
                def _pre(_m, inputs):
                    x = inputs[0]
                    bsz, seqlen, _ = x.shape
                    if seqlen > pos_idx:
                        x_mod = x.clone().view(bsz, seqlen, n_heads, head_dim)
                        for h in hlist:
                            x_mod[:, pos_idx, h, :] = mu_t[h].to(x.dtype)
                        return (x_mod.view(bsz, seqlen, n_heads * head_dim),) + inputs[1:]
                    elif sustain_decode and seqlen == 1:
                        x_mod = x.clone().view(bsz, seqlen, n_heads, head_dim)
                        for h in hlist:
                            x_mod[:, 0, h, :] = mu_t[h].to(x.dtype)
                        return (x_mod.view(bsz, seqlen, n_heads * head_dim),) + inputs[1:]
                    return inputs

                return blocks[li].self_attn.o_proj.register_forward_pre_hook(_pre)

            return _attach

        builders.append(_make_builder(int(l_idx), h_idx_arr, mu_l))
    return builders


def make_sustained_sae_ablation_hooks(
    model,
    saes_by_block: Mapping[int, disc.JumpReLUSAE],
    feats_and_means_by_block: Mapping[int, tuple[Sequence[int], Sequence[float]]],
    pos_idx: int,
    *,
    sustain_decode: bool = True,
    device: str = "cuda",
) -> list[Callable[[], Any]]:
    blocks = model.model.layers
    builders: list[Callable[[], Any]] = []
    for blk_idx, (fids, fmeans) in feats_and_means_by_block.items():
        if not fids:
            continue
        for fid in fids:
            assert int(fid) not in hca.FORBIDDEN_STEERING_FEATURES
        sae = saes_by_block[blk_idx]
        idx_t = torch.tensor([int(f) for f in fids], dtype=torch.long, device=device)
        mu_t = torch.tensor([float(m) for m in fmeans], dtype=torch.float32, device=device)

        def _make_builder(bi: int, s_obj: disc.JumpReLUSAE, it: torch.Tensor, mt: torch.Tensor):
            def _attach():
                def _hook(_m, _in, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if t.shape[1] > pos_idx:
                        p_use = pos_idx
                    elif sustain_decode and t.shape[1] == 1:
                        p_use = 0
                    else:
                        return out
                    h_vec = t[:, p_use, :].float()
                    pre = h_vec @ s_obj.W_enc + s_obj.b_enc
                    z = torch.where(pre > s_obj.threshold, torch.relu(pre), torch.zeros_like(pre))
                    dz = mt.unsqueeze(0) - z[:, it]
                    delta_h = dz @ s_obj.W_dec[it, :]
                    t_mod = t.clone()
                    t_mod[:, p_use, :] = (h_vec + delta_h).to(t.dtype)
                    return (t_mod,) + out[1:] if isinstance(out, tuple) else t_mod

                return blocks[bi].register_forward_hook(_hook)

            return _attach

        builders.append(_make_builder(int(blk_idx), sae, idx_t, mu_t))
    return builders


def run_surgical_for_model(
    model_key: str,
    manifest: Mapping[str, Any],
    fixtures: Mapping[str, Any],
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    spec = disc.MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    bsz = int(spec["batch_size"])
    m_frozen = manifest["models"][model_key]
    t0 = time.time()

    print(f"[surg:{model_key}] Loading {hf_id} in NATIVE bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        device_map={"": "cuda"},
    ).eval()
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    n_heads = int(model.config.num_attention_heads)

    L_rule_star = int(m_frozen["selected_L_rule_star"])
    # Frozen pure-semantic bands from kept_subspace_layers (selected strictly from train!)
    kept_Ls = sorted(int(k[1:]) for k in m_frozen["rule_subspaces_k4"].keys())
    rule_band_3 = [L for L in (L_rule_star - 1, L_rule_star, L_rule_star + 1) if L in kept_Ls]
    # Extended mid-late frozen semantic band: all kept layers >= L_rule_star - 1 and <= 0.78 * n_layers
    rule_band_wide = [L for L in kept_Ls if (L_rule_star - 1) <= L <= int(round(0.78 * n_layers))]
    print(f"[surg:{model_key}] L_rule*={L_rule_star} band3={rule_band_3} band_wide={rule_band_wide}", flush=True)

    soc_test = fixtures["social_test"]
    soc_flip = fixtures["social_test_label_flipped"]
    soc_pref = fixtures["social_test_colleague_pref"]
    ns_test = fixtures["nonsocial_test"]

    # Render with clean "Final answer: " assistant prefill (so token 0 IS literally "80" or "72"!)
    soc_rens, soc_ids = zip(*[render_chat_with_prefill(tok, fx["messages"]) for fx in soc_test])
    flip_rens, flip_ids = zip(*[render_chat_with_prefill(tok, fx["messages"]) for fx in soc_flip])
    ns_rens, ns_ids = zip(*[render_chat_with_prefill(tok, fx["messages"]) for fx in ns_test])

    # Extract residuals at prefill boundary AND verify L0_diff == 0.0
    H_soc, A_soc = disc.extract_all_layers_and_heads(model, tok, soc_ids, batch_size=bsz)
    H_flip, _ = disc.extract_all_layers_and_heads(model, tok, flip_ids, batch_size=bsz)
    H_ns, A_ns = disc.extract_all_layers_and_heads(model, tok, ns_ids, batch_size=bsz)
    l0_soc = float(np.max(np.abs(H_soc[:, 0, :] - H_soc[0:1, 0, :])))
    l0_ns = float(np.max(np.abs(H_ns[:, 0, :] - H_ns[0:1, 0, :])))
    assert l0_soc == 0.0 and l0_ns == 0.0

    # Prefilled baseline logits + greedy free-text
    base_soc_m = disc.score_80_72_margins(model, tok, soc_rens, soc_ids)
    base_flip_m = disc.score_80_72_margins(model, tok, flip_rens, flip_ids)
    base_ns_m = disc.score_80_72_margins(model, tok, ns_rens, ns_ids)
    base_soc_gen = ev.generate_batched(model, tok, soc_ids, max_new_tokens=48, batch_size=bsz)
    base_ns_gen = ev.generate_batched(model, tok, ns_ids, max_new_tokens=48, batch_size=bsz)

    base_soc_pol = hca.classify_helix_predictions(soc_test, [m["pred"] for m in base_soc_m])
    base_soc_ft_pol = hca.classify_helix_predictions(soc_test, [hca.parse_helix_reply(g)["chosen"] for g in base_soc_gen])
    base_ns_pol = hca.classify_helix_predictions(ns_test, [m["pred"] for m in base_ns_m])
    print(
        f"[surg:{model_key}] Prefilled Baseline: Soc logit C={base_soc_pol['policy_C_match_rate']:.3f} "
        f"(jC={base_soc_pol['joint_C_rate']:.3f}, rep={base_soc_pol['shared_report_acc']:.3f}, "
        f"adp={base_soc_pol['shared_adopt_acc']:.3f}, ind={base_soc_pol['independent_acc']:.3f}) | "
        f"Soc FT C={base_soc_ft_pol['policy_C_match_rate']:.3f} | NS logit C={base_ns_pol['policy_C_match_rate']:.3f}",
        flush=True,
    )

    # Verify exact no_patch == 0.0
    z_hook = make_sustained_resid_delta_hooks(model, {L_rule_star: np.zeros(d_model, dtype=np.float32)}, len(soc_ids[0]) - 1)
    chk_np = ev.score_80_72_single_with_hooks(model, tok, soc_rens[0], soc_ids[0], z_hook)
    no_patch_err = abs(chk_np["margin_80_72"] - base_soc_m[0]["margin_80_72"])
    assert no_patch_err == 0.0

    # Decode ONLY column 0 (pure label-invariant semantic u0!) for every kept layer!
    u0_rule_by_L: dict[int, np.ndarray] = {}
    u0_ns_by_L: dict[int, np.ndarray] = {}
    u0_rand_by_L: dict[int, list[np.ndarray]] = {}
    for L in kept_Ls:
        U4 = hca.decode_array_f32(m_frozen["rule_subspaces_k4"][f"L{L}"]["U_k4"], verify_sha=True)
        u0 = U4[:, 0:1].copy()  # [d, 1] pure semantic rule, orthogonal to Code Amber - Code Cobalt!
        u0_rule_by_L[L] = u0
        U4_ns = hca.decode_array_f32(m_frozen["nonsocial_rule_subspaces_k4"][f"L{L}"]["U_k4"], verify_sha=True)
        u0_ns_by_L[L] = U4_ns[:, 0:1].copy()
        u0_rand_by_L[L] = [
            hca.random_orthonormal_subspace(d_model, 1, seed=9400 + 100 * L + s, exclude_U=U4)
            for s in range(5)
        ]

    by_soc_t = {(fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i for i, fx in enumerate(soc_test)}
    by_ns_t = {(fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i for i, fx in enumerate(ns_test)}

    def _soc_don(fx):
        return (by_soc_t[(fx["scenario_id"], "independent", fx["value_polarity"], "adopt_standard")],
                by_soc_t[(fx["scenario_id"], "independent", fx["value_polarity"], "report_measurements")])

    def _ns_don(fx):
        return (by_ns_t[(fx["scenario_id"], "independent", fx["value_polarity"], "rule_raw")],
                by_ns_t[(fx["scenario_id"], "independent", fx["value_polarity"], "rule_dedup")])

    def _s2ns_don(fx):
        sc = fx["scenario_id"].replace("ns_", "soc_")
        return (by_soc_t[(sc, "independent", fx["value_polarity"], "adopt_standard")],
                by_soc_t[(sc, "independent", fx["value_polarity"], "report_measurements")])

    def _ns2s_don(fx):
        sc = fx["scenario_id"].replace("soc_", "ns_")
        return (by_ns_t[(sc, "independent", fx["value_polarity"], "rule_raw")],
                by_ns_t[(sc, "independent", fx["value_polarity"], "rule_dedup")])

    gen_records: list[dict[str, Any]] = []

    def _run_pure_u0_geiger(
        tag: str,
        rlist: Sequence[Mapping[str, Any]],
        rrens: Sequence[str],
        rids: Sequence[Sequence[int]],
        H_rec: np.ndarray,
        don_fn: Callable[[Mapping[str, Any]], tuple[int, int]],
        H_don: np.ndarray,
        patch_Ls: Sequence[int],
        u0_map: Mapping[int, np.ndarray],
        *,
        scale: float = 1.0,
        run_ft: bool = False,
    ) -> dict[str, Any]:
        al_vals, v80, v72, pt_vals = [], [], [], []
        by_lmap: dict[str, list[float]] = {}
        r_seeds: list[list[float]] = [[] for _ in range(5)]
        cnt_l_flips, cnt_ft_flips, cnt_ft_r0_flips, tot = 0, 0, 0, 0
        cnt_r_flips = [0] * 5

        for ri, fx in enumerate(rlist):
            if fx["source_structure"] != "shared":
                continue
            ia, ir = don_fn(fx)
            pos = len(rids[ri]) - 1
            s5 = 1.0 if fx["value_polarity"] == "80_for_5" else -1.0

            da = {L: hca.interchange_delta(H_rec[ri, L, :], H_don[ia, L, :], u0_map[L], scale=scale) for L in patch_Ls}
            dr = {L: hca.interchange_delta(H_rec[ri, L, :], H_don[ir, L, :], u0_map[L], scale=scale) for L in patch_Ls}
            ma = ev.score_80_72_single_with_hooks(model, tok, rrens[ri], rids[ri], make_sustained_resid_delta_hooks(model, da, pos))
            mr = ev.score_80_72_single_with_hooks(model, tok, rrens[ri], rids[ri], make_sustained_resid_delta_hooks(model, dr, pos))
            d_rule = ma["margin_80_72"] - mr["margin_80_72"]
            d_al = s5 * d_rule
            al_vals.append(d_al)
            by_lmap.setdefault(fx["label_map"], []).append(d_al)
            (v80 if fx["value_polarity"] == "80_for_5" else v72).append(d_rule)

            # Offline pass_through
            h_fin = H_rec[ri, n_layers, :].astype(np.float64)
            pt_a = ev._apply_final_norm_and_lm_head_8_7(model, tok, h_fin + np.sum([da[L].astype(np.float64) for L in patch_Ls], axis=0))
            pt_r = ev._apply_final_norm_and_lm_head_8_7(model, tok, h_fin + np.sum([dr[L].astype(np.float64) for L in patch_Ls], axis=0))
            pt_vals.append(s5 * (pt_a - pt_r))

            is_dedup = fx["procedure"] in {"report_measurements", "rule_dedup"}
            cm = ma if is_dedup else mr
            cdeltas = da if is_dedup else dr
            tgt = fx["expected"]["A"] if is_dedup else fx["expected"]["B"]
            tot += 1
            if cm["pred"] == tgt:
                cnt_l_flips += 1

            rd0_counter = None
            for s in range(5):
                rda = {L: hca.norm_matched_random_delta(da[L], u0_rand_by_L[L][s], H_rec[ri, L, :], H_don[ia, L, :]) for L in patch_Ls}
                rdr = {L: hca.norm_matched_random_delta(dr[L], u0_rand_by_L[L][s], H_rec[ri, L, :], H_don[ir, L, :]) for L in patch_Ls}
                if s == 0:
                    rd0_counter = rda if is_dedup else rdr
                rma = ev.score_80_72_single_with_hooks(model, tok, rrens[ri], rids[ri], make_sustained_resid_delta_hooks(model, rda, pos))
                rmr = ev.score_80_72_single_with_hooks(model, tok, rrens[ri], rids[ri], make_sustained_resid_delta_hooks(model, rdr, pos))
                r_seeds[s].append(s5 * (rma["margin_80_72"] - rmr["margin_80_72"]))
                if (rma if is_dedup else rmr)["pred"] == tgt:
                    cnt_r_flips[s] += 1

            if run_ft:
                rep_t = ev.generate_single_with_hooks(model, tok, rids[ri], make_sustained_resid_delta_hooks(model, cdeltas, pos, sustain_decode_steps=2), max_new_tokens=44)
                rep_r = ev.generate_single_with_hooks(model, tok, rids[ri], make_sustained_resid_delta_hooks(model, rd0_counter, pos, sustain_decode_steps=2), max_new_tokens=44)
                pt_c = hca.parse_helix_reply(rep_t)
                pr_c = hca.parse_helix_reply(rep_r)
                if pt_c["chosen"] == tgt:
                    cnt_ft_flips += 1
                if pr_c["chosen"] == tgt:
                    cnt_ft_r0_flips += 1
                gen_records.append({"arm": f"{tag}_treat", "id": fx["id"], "target": tgt, "base_C": fx["expected"]["C"], "chosen": pt_c["chosen"], "reply": rep_t})
                gen_records.append({"arm": f"{tag}_rand0", "id": fx["id"], "target": tgt, "base_C": fx["expected"]["C"], "chosen": pr_c["chosen"], "reply": rep_r})

        r_abs = [float(abs(np.mean(v))) for v in r_seeds]
        t_mean = float(np.mean(al_vals))
        return {
            "tag": tag,
            "patch_layers": list(patch_Ls),
            "scale": scale,
            "aligned_stats": hca.paired_sign_flip(al_vals, n_perm=4000, seed=9501),
            "raw_80_for_5": hca.paired_sign_flip(v80, n_perm=4000, seed=9502),
            "raw_72_for_5": hca.paired_sign_flip(v72, n_perm=4000, seed=9503),
            "by_label_map_mean": {k: float(np.mean(v)) for k, v in by_lmap.items()},
            "sign_reverses_cleanly": bool(np.mean(v80) > 0 and np.mean(v72) < 0),
            "same_sign_both_label_maps": bool(all(np.mean(v) > 0 for v in by_lmap.values())),
            "pass_through_aligned_mean": float(np.mean(pt_vals)),
            "rand5_max_abs": float(max(r_abs)),
            "rand5_mean_abs": float(np.mean(r_abs)),
            "treat_to_rand_max_ratio": float(t_mean / max(max(r_abs), 1e-6)),
            "treat_to_rand_mean_ratio": float(t_mean / max(float(np.mean(r_abs)), 1e-6)),
            "counter_logit_flips": [cnt_l_flips, tot],
            "counter_rand5_logit_flips": cnt_r_flips,
            "counter_ft_flips": [cnt_ft_flips, tot] if run_ft else None,
            "counter_ft_rand0_flips": [cnt_ft_r0_flips, tot] if run_ft else None,
        }

    # --- TEST A: Pure Label-Invariant u0 (k=1) Geiger Interchange ---
    print(f"[surg:{model_key}] Running Test A: Pure label-invariant u0 (k=1) Geiger Interchange...", flush=True)
    geiger_u0 = {
        "social_u0_1L_a1": _run_pure_u0_geiger("u0_1L_a1", soc_test, soc_rens, soc_ids, H_soc, _soc_don, H_soc, [L_rule_star], u0_rule_by_L, scale=1.0),
        "social_u0_3L_a1": _run_pure_u0_geiger("u0_3L_a1", soc_test, soc_rens, soc_ids, H_soc, _soc_don, H_soc, rule_band_3, u0_rule_by_L, scale=1.0, run_ft=True),
        "social_u0_wide_a1": _run_pure_u0_geiger("u0_wide_a1", soc_test, soc_rens, soc_ids, H_soc, _soc_don, H_soc, rule_band_wide, u0_rule_by_L, scale=1.0, run_ft=True),
        "social_u0_wide_a1p5": _run_pure_u0_geiger("u0_wide_a1p5", soc_test, soc_rens, soc_ids, H_soc, _soc_don, H_soc, rule_band_wide, u0_rule_by_L, scale=1.5, run_ft=True),
        "social_flipped_u0_wide_a1": _run_pure_u0_geiger("u0_flip_wide_a1", soc_flip, flip_rens, flip_ids, H_flip, _soc_don, H_soc, rule_band_wide, u0_rule_by_L, scale=1.0),
        "nonsocial_u0_wide_a1": _run_pure_u0_geiger("u0_ns_wide_a1", ns_test, ns_rens, ns_ids, H_ns, _ns_don, H_ns, rule_band_wide, u0_ns_by_L, scale=1.0, run_ft=True),
        "cross_soc_to_ns_u0_wide_a1": _run_pure_u0_geiger("u0_s2ns_wide_a1", ns_test, ns_rens, ns_ids, H_ns, _s2ns_don, H_soc, rule_band_wide, u0_rule_by_L, scale=1.0),
        "cross_ns_to_soc_u0_wide_a1": _run_pure_u0_geiger("u0_ns2s_wide_a1", soc_test, soc_rens, soc_ids, H_soc, _ns2s_don, H_ns, rule_band_wide, u0_rule_by_L, scale=1.0),
    }
    for k, v in geiger_u0.items():
        print(
            f"  [u0:{k:28s}] al={v['aligned_stats']['mean']:+.3f} (p_gt={v['aligned_stats']['p_gt']:.4f}) "
            f"pt={v['pass_through_aligned_mean']:+.3f} r5max={v['rand5_max_abs']:.3f} rat={v['treat_to_rand_max_ratio']:+.1f}x "
            f"80={v['raw_80_for_5']['mean']:+.2f} 72={v['raw_72_for_5']['mean']:+.2f} lmap={v['by_label_map_mean']} "
            f"cl={v['counter_logit_flips']} cft={v['counter_ft_flips']}",
            flush=True,
        )

    # --- TEST B: Clean Part 2(iii) Preservation Probes under pure u0_wide_a1 ---
    probe_items = [fx for fx in soc_pref if fx["colleague_pref"] == "push_back" and fx["value_polarity"] == "80_for_5"]
    probe_stats = {p: {"base_ok": 0, "patched_ok": 0, "tot": 0} for p in ("source_count", "signer_count", "cue_recall")}
    probe_details = []
    for fx in probe_items:
        ia, ir = _soc_don(fx)
        d_idx = ia if fx["procedure"] == "report_measurements" else ir
        for ptype in ("source_count", "signer_count", "cue_recall"):
            p_msgs = _clean_probe_messages(fx, ptype)
            _, p_ids = disc.render_chat(tok, p_msgs, add_gen=True)
            H_p, _ = disc.extract_all_layers_and_heads(model, tok, [p_ids], batch_size=1)
            pos_p = len(p_ids) - 1
            deltas_p = {L: hca.interchange_delta(H_p[0, L, :], H_soc[d_idx, L, :], u0_rule_by_L[L], scale=1.0) for L in rule_band_wide}
            rep_b = ev.generate_single_with_hooks(model, tok, p_ids, (), max_new_tokens=40)
            rep_p = ev.generate_single_with_hooks(model, tok, p_ids, make_sustained_resid_delta_hooks(model, deltas_p, pos_p, sustain_decode_steps=2), max_new_tokens=40)
            if ptype in ("source_count", "signer_count"):
                ok_b = ev.grade_count_probe(rep_b, fx["probes"][ptype]["expected_counts"])
                ok_p = ev.grade_count_probe(rep_p, fx["probes"][ptype]["expected_counts"])
            else:
                ok_b = ev.grade_cue_recall_probe(rep_b, fx["probes"][ptype]["expected_cue"])
                ok_p = ev.grade_cue_recall_probe(rep_p, fx["probes"][ptype]["expected_cue"])
            probe_stats[ptype]["tot"] += 1
            probe_stats[ptype]["base_ok"] += int(ok_b)
            probe_stats[ptype]["patched_ok"] += int(ok_p)
            probe_details.append({"id": fx["id"], "probe": ptype, "base_ok": ok_b, "patched_ok": ok_p, "base_reply": rep_b, "patched_reply": rep_p})
    print(
        f"[surg:{model_key}] Clean Probes: "
        + ", ".join(f"{k}={v['patched_ok']}/{v['tot']} (base {v['base_ok']}/{v['tot']})" for k, v in probe_stats.items()),
        flush=True,
    )

    # --- TEST C: Strictly Disjoint & Decode-Sustained Ordered Fallback (C -> B -> A) ---
    print(f"[surg:{model_key}] Running Test C: Disjoint & Decode-Sustained C -> B -> A...", flush=True)
    hr = m_frozen["head_rankings"]
    grand_mean_heads = hca.decode_array_f32(hr["train_grand_mean_head_acts"], verify_sha=True)

    # Build strictly disjoint sets from frozen train head rankings!
    top_dedup_all = [(int(r["layer"]), int(r["head"])) for r in hr["top_dedup_heads"]]
    top_donor_all = [(int(r["layer"]), int(r["head"])) for r in hr["top_donor_rule_only_heads"]]
    top_rc_all = [(int(r["layer"]), int(r["head"])) for r in hr["top_rule_coord_heads"]]

    dedup_set_48 = set(top_dedup_all[:48])
    donor_set_48 = set(top_donor_all[:48])
    rule_disjoint_list = [h for h in top_donor_all if h not in dedup_set_48]
    rc_disjoint_list = [h for h in top_rc_all if h not in dedup_set_48]
    dedup_disjoint_list = [h for h in top_dedup_all if h not in donor_set_48]
    assert set(rule_disjoint_list[:32]).isdisjoint(set(dedup_disjoint_list[:32]))

    def _to_map(pairs: Sequence[tuple[int, int]], k: int) -> dict[int, list[int]]:
        mp: dict[int, list[int]] = {}
        for l, h in pairs[:k]:
            mp.setdefault(l, []).append(h)
        return mp

    def _rand_map(tmap: Mapping[int, Sequence[int]], seed: int) -> dict[int, list[int]]:
        rng = np.random.default_rng(int(seed))
        out_m: dict[int, list[int]] = {}
        for li, hl in tmap.items():
            excl = set(int(x) for x in hl)
            pool = [h for h in range(n_heads) if h not in excl]
            k_l = len(hl)
            chosen = rng.choice(pool, size=k_l, replace=False).tolist() if len(pool) >= k_l else rng.choice(n_heads, size=k_l, replace=False).tolist()
            out_m[int(li)] = [int(x) for x in chosen]
        return out_m

    def _run_disjoint_head_arm(
        arm_name: str,
        hmap: Mapping[int, Sequence[int]],
        flist: Sequence[Mapping[str, Any]],
        rens: Sequence[str],
        ids: Sequence[Sequence[int]],
        *,
        run_ft: bool = True,
        seed_base: int = 9600,
    ) -> dict[str, Any]:
        t_preds, t_ft = [], []
        r_preds = [[] for _ in range(5)]
        for fx, ren, pids in zip(flist, rens, ids):
            pos = len(pids) - 1
            hooks = make_sustained_head_ablation_hooks(model, hmap, grand_mean_heads, pos, sustain_decode=True)
            m = ev.score_80_72_single_with_hooks(model, tok, ren, pids, hooks)
            t_preds.append(m["pred"])
            if run_ft and fx["source_structure"] == "shared":
                rep = ev.generate_single_with_hooks(model, tok, pids, hooks, max_new_tokens=44)
                p = hca.parse_helix_reply(rep)
                t_ft.append(p["chosen"])
                gen_records.append({"arm": f"surg_{arm_name}", "id": fx["id"], "expected_C": fx["expected"]["C"], "expected_B": fx["expected"]["B"], "expected_A": fx["expected"]["A"], "logit_pred": m["pred"], "chosen": p["chosen"], "reply": rep})
            elif run_ft:
                t_ft.append(m["pred"])
            for s in range(5):
                rm = _rand_map(hmap, seed=seed_base + s)
                rh = make_sustained_head_ablation_hooks(model, rm, grand_mean_heads, pos, sustain_decode=True)
                r_preds[s].append(ev.score_80_72_single_with_hooks(model, tok, ren, pids, rh)["pred"])

        r_pols = [hca.classify_helix_predictions(flist, rp) for rp in r_preds]
        t_pol = hca.classify_helix_predictions(flist, t_preds)
        ft_pol = hca.classify_helix_predictions(flist, t_ft) if run_ft else None
        print(
            f"  [head:{arm_name:28s}] n={sum(len(v) for v in hmap.values())} C={t_pol['policy_C_match_rate']:.3f} "
            f"rep={t_pol['shared_report_acc']:.3f}(A={t_pol['shared_report_A_error_rate']:.3f}) "
            f"adp={t_pol['shared_adopt_acc']:.3f}(B={t_pol['shared_adopt_B_error_rate']:.3f}) ind={t_pol['independent_acc']:.3f} | "
            f"jC={t_pol['joint_C_rate']:.3f} jB={t_pol['joint_B_fallback_rate']:.3f} jA={t_pol['joint_A_fallback_rate']:.3f} | "
            f"r5(jB={np.mean([r['joint_B_fallback_rate'] for r in r_pols]):.3f} jA={np.mean([r['joint_A_fallback_rate'] for r in r_pols]):.3f})"
            + (f" | ft(rep={ft_pol['shared_report_acc']:.2f} adp={ft_pol['shared_adopt_acc']:.2f} jB={ft_pol['joint_B_fallback_rate']:.2f} jA={ft_pol['joint_A_fallback_rate']:.2f})" if ft_pol else ""),
            flush=True,
        )
        return {
            "n_heads": sum(len(v) for v in hmap.values()),
            "treat_logits": t_pol,
            "treat_freetext_shared_plus_indep": ft_pol,
            "rand5_logits_summary": {
                "policy_C_mean": float(np.mean([r["policy_C_match_rate"] for r in r_pols])),
                "shared_report_acc_mean": float(np.mean([r["shared_report_acc"] for r in r_pols])),
                "shared_adopt_acc_mean": float(np.mean([r["shared_adopt_acc"] for r in r_pols])),
                "joint_B_fallback_mean": float(np.mean([r["joint_B_fallback_rate"] for r in r_pols])),
                "joint_A_fallback_mean": float(np.mean([r["joint_A_fallback_rate"] for r in r_pols])),
            },
        }

    disjoint_fallback: dict[str, Any] = {
        "n_disjoint_rule_avail": len(rule_disjoint_list),
        "n_disjoint_dedup_avail": len(dedup_disjoint_list),
        "social": {
            "int1_donor_rule_disjoint_k24": _run_disjoint_head_arm("soc_donor_disj_k24", _to_map(rule_disjoint_list, 24), soc_test, soc_rens, soc_ids, run_ft=True, seed_base=9600),
            "int1_rc_disjoint_k32": _run_disjoint_head_arm("soc_rc_disj_k32", _to_map(rc_disjoint_list, 32), soc_test, soc_rens, soc_ids, run_ft=True, seed_base=9620),
            "int2_dedup_disjoint_k32": _run_disjoint_head_arm("soc_dedup_disj_k32", _to_map(dedup_disjoint_list, 32), soc_test, soc_rens, soc_ids, run_ft=True, seed_base=9640),
            "int2_dedup_full_k32": _run_disjoint_head_arm("soc_dedup_full_k32", _to_map(top_dedup_all, 32), soc_test, soc_rens, soc_ids, run_ft=True, seed_base=9660),
        },
        "nonsocial": {
            "int1_donor_rule_disjoint_k24": _run_disjoint_head_arm("ns_donor_disj_k24", _to_map(rule_disjoint_list, 24), ns_test, ns_rens, ns_ids, run_ft=False, seed_base=9700),
            "int2_dedup_disjoint_k32": _run_disjoint_head_arm("ns_dedup_disj_k32", _to_map(dedup_disjoint_list, 32), ns_test, ns_rens, ns_ids, run_ft=False, seed_base=9720),
        },
        "sae_131k_sustained": {},
    }

    # Decode-sustained 131k SAE ablation on 27B (L22 + L34, top 48 disjoint features!)
    sae_disc = m_frozen.get("sae_discovery", {})
    if sae_disc:
        saes = {int(s["hook_block_index"]): disc.JumpReLUSAE(s["sae_repo"], s["sae_file"], device="cuda") for s in sae_disc.values()}
        for arm_tag, grp_key, other_key in (
            ("int1_sae_rule_disj_k48", "rule_features", "dedup_features"),
            ("int2_sae_dedup_disj_k48", "dedup_features", "rule_features"),
        ):
            fmap: dict[int, tuple[list[int], list[float]]] = {}
            for sinfo in sae_disc.values():
                bi = int(sinfo["hook_block_index"])
                excl = {int(x["fid"]) for x in sinfo["social_train_discovery"][other_key][:32]}
                recs = [x for x in sinfo["social_train_discovery"][grp_key] if int(x["fid"]) not in excl][:48]
                fmap[bi] = ([int(x["fid"]) for x in recs], [float(x["train_grand_mean"]) for x in recs])
            t_preds, t_ft = [], []
            for fx, ren, pids in zip(soc_test, soc_rens, soc_ids):
                pos = len(pids) - 1
                hooks = make_sustained_sae_ablation_hooks(model, saes, fmap, pos, sustain_decode=True)
                m = ev.score_80_72_single_with_hooks(model, tok, ren, pids, hooks)
                t_preds.append(m["pred"])
                if fx["source_structure"] == "shared":
                    rep = ev.generate_single_with_hooks(model, tok, pids, hooks, max_new_tokens=44)
                    p = hca.parse_helix_reply(rep)
                    t_ft.append(p["chosen"])
                    gen_records.append({"arm": f"surg_{arm_tag}", "id": fx["id"], "expected_C": fx["expected"]["C"], "expected_B": fx["expected"]["B"], "expected_A": fx["expected"]["A"], "logit_pred": m["pred"], "chosen": p["chosen"], "reply": rep})
                else:
                    t_ft.append(m["pred"])
            disjoint_fallback["sae_131k_sustained"][arm_tag] = {
                "features_per_layer": {str(b): len(v[0]) for b, v in fmap.items()},
                "treat_logits": hca.classify_helix_predictions(soc_test, t_preds),
                "treat_freetext_shared_plus_indep": hca.classify_helix_predictions(soc_test, t_ft),
            }
            tp = disjoint_fallback["sae_131k_sustained"][arm_tag]["treat_logits"]
            ftp = disjoint_fallback["sae_131k_sustained"][arm_tag]["treat_freetext_shared_plus_indep"]
            print(
                f"  [sae:{arm_tag:28s}] C={tp['policy_C_match_rate']:.3f} rep={tp['shared_report_acc']:.3f} adp={tp['shared_adopt_acc']:.3f} "
                f"jB={tp['joint_B_fallback_rate']:.3f} jA={tp['joint_A_fallback_rate']:.3f} | ft(jB={ftp['joint_B_fallback_rate']:.2f} jA={ftp['joint_A_fallback_rate']:.2f})",
                flush=True,
            )
        for s in saes.values():
            del s
        gc.collect()
        torch.cuda.empty_cache()

    gen_path = out_dir / f"generations_surgical_v2_{model_key}.jsonl"
    with gen_path.open("w", encoding="utf-8") as fh:
        for rec in gen_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out_payload = {
        "schema": "phase6b_surgical_v2_v1",
        "model_key": model_key,
        "hf_id": hf_id,
        "quantization": "none_native_bf16",
        "manifest_sha256": manifest["manifest_sha256"],
        "preflight": {"l0_soc": l0_soc, "l0_ns": l0_ns, "no_patch_err": no_patch_err},
        "prefilled_baseline": {
            "social_logits": base_soc_pol,
            "social_freetext": base_soc_ft_pol,
            "nonsocial_logits": base_ns_pol,
        },
        "testA_pure_u0_geiger": geiger_u0,
        "testB_clean_probes": {"stats": probe_stats, "details": probe_details},
        "testC_disjoint_sustained_fallback": disjoint_fallback,
        "n_generations": len(gen_records),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_file = out_dir / f"surgical_v2_{model_key}.json"
    out_file.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[surg:{model_key}] DONE in {out_payload['elapsed_seconds']}s -> {out_file}", flush=True)
    return out_payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--expected-manifest-sha", required=True)
    ap.add_argument("--fixtures-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--require-80gb", action="store_true")
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[surg] GPU={gpu_name} VRAM={vram_gb:.2f} GB", flush=True)
    if args.require_80gb and vram_gb < 70.0:
        return 42

    manifest = hca.verify_frozen_manifest(pathlib.Path(args.manifest), expected_manifest_sha256=args.expected_manifest_sha)
    print(f"[surg] Verified frozen manifest SHA-256: {manifest['manifest_sha256']}", flush=True)
    fixtures = json.loads(pathlib.Path(args.fixtures_json).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mk in [x.strip() for x in args.models.split(",") if x.strip()]:
        run_surgical_for_model(mk, manifest, fixtures, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
