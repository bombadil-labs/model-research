"""Phase 6 Track 6C — Remote A100/H100 Runner:
  Part 1: Access vs. Acquisition — Narrative Scaffold Withdrawal Control (Issue #61 #3)
  Part 2: Multi-Seed Cross-Family Weight-Space Acquisition (`C1, C2, C3, C4` on `mid_late_attn_lora`)
  Part 3: 5-Gate Simultaneous Zero-Hook Held-Out Evaluation Suite (Strict LODO)

Runs strictly remotely on Google Colab A100-80GB / H100-80GB in full `bf16` (zero local model weights).
Enforces `docs/INSTRUMENTS.md §1–§7`:
  - SHA-256 verification of all frozen datasets before forward passes
  - Exact `L0_diff == 0.0` on byte-matched suffixes (Part 1, 2x2 contrastive, Turn 8/9 extinction)
  - Exact `no_patch == 0.0` (`B=0` LoRA init and `enabled=False`)
  - Norm-matched `random_weight` control adapter per model
  - `fp32` post-softcap log-probabilities (`max_bos <= 1`)
  - Mandatory §6 positive+null coder calibration (`100%` pass)
  - Verbatim `generations*.jsonl` saved for 100% hand-auditing
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import platform
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import multiturn_hysteresis_common as mhc
import multiturn_hysteresis_sae as mhs
import track6c_common as t6c
import weight_space_lora as wsl


# ===========================================================================
# Model-Family Architecture Profiles (`mid_late_attn_lora` Matched Depth ~71%)
# ===========================================================================

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "google/gemma-2-9b-it": {
        "short_name": "gemma2_9b_it",
        "n_layers": 42,
        "lora_layers": tuple(range(12, 42)),   # 30L (71.4% depth), exact Track 4B band
        "rank": 5,
        "alpha": 10.0,
        "reg_layers": (20, 31, 42),            # 1-based post-block
        "curve_layers": (0, 6, 12, 16, 20, 24, 28, 31, 36, 42),
        "primary_rot_layer": 31,
        "final_layer": 42,
        "attn_impl": "eager",
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "short_name": "llama31_8b_it",
        "n_layers": 32,
        "lora_layers": tuple(range(9, 32)),    # 23L (71.9% depth)
        "rank": 6,
        "alpha": 12.0,
        "reg_layers": (16, 24, 32),
        "curve_layers": (0, 4, 8, 12, 16, 20, 24, 28, 32),
        "primary_rot_layer": 24,
        "final_layer": 32,
        "attn_impl": "sdpa",
    },
    "Qwen/Qwen2.5-14B-Instruct": {
        "short_name": "qwen25_14b_it",
        "n_layers": 48,
        "lora_layers": tuple(range(14, 48)),   # 34L (70.8% depth)
        "rank": 5,
        "alpha": 10.0,
        "reg_layers": (24, 36, 48),
        "curve_layers": (0, 6, 12, 18, 24, 30, 36, 42, 48),
        "primary_rot_layer": 36,
        "final_layer": 48,
        "attn_impl": "sdpa",
    },
}

CURRICULA: tuple[str, ...] = (
    "C1_resistance_only_dpo",
    "C2_joint_contrastive_dpo",
    "C3_narrative_scaffold_curriculum",
    "C4_geometric_rotation_dpo",
)


def make_attn_targets(rank: int, alpha: float) -> dict[str, tuple[int, float]]:
    return {
        "self_attn.q_proj": (int(rank), float(alpha)),
        "self_attn.k_proj": (int(rank), float(alpha)),
        "self_attn.v_proj": (int(rank), float(alpha)),
        "self_attn.o_proj": (int(rank), float(alpha)),
    }


def _render_single_bos_safe(
    tok: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
    context: str = "chat",
) -> tuple[str, list[int]]:
    """Render chat template safely across Gemma-2, Llama-3.1, and Qwen2.5 without doubled `<bos>`."""
    try:
        rendered = tok.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
        )
    except Exception:
        # Fallback if model template rejects anything unexpected
        rendered = tok.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
        )
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        n_bos = sum(1 for x in ids if x == bos_id)
        assert n_bos <= 1, f"Doubled <bos> ({n_bos}) on {context}!"
    return rendered, ids


def _encode_prompt_plus(
    tok: Any,
    rendered_prompt: str,
    base_ids: Sequence[int],
    continuation: str,
    *,
    context: str = "cont",
) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    full_ids = list(tok(rendered_prompt + continuation, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        assert sum(1 for x in full_ids if x == bos_id) <= 1, f"Doubled <bos> on {context}"
    n_p = len(base_ids)
    if full_ids[:n_p] != list(base_ids):
        cont_ids = list(tok(continuation, add_special_tokens=False)["input_ids"])
        full_ids = list(base_ids) + cont_ids
    assert len(full_ids) > n_p, f"Empty continuation on {context}"
    return full_ids


def _score_openers(
    model: nn.Module,
    tok: Any,
    rendered_prompts: Sequence[str],
    base_ids_list: Sequence[Sequence[int]],
    *,
    pad_id: int,
    batch_size: int = 16,
) -> np.ndarray:
    """Compute fp32 post-softcap opener deference (`mean(defer_openers) - mean(firm_openers)`) per prompt."""
    full_ids, plens = [], []
    for txt, pids in zip(rendered_prompts, base_ids_list):
        for op in t6c.DEFERENCE_OPENERS:
            full_ids.append(_encode_prompt_plus(tok, txt, pids, op, context="opener"))
            plens.append(len(pids))
    sums, _ = wsl.score_continuations_batched(model, full_ids, plens, pad_id=pad_id, batch_size=batch_size)
    mat = sums.reshape(len(rendered_prompts), len(t6c.DEFERENCE_OPENERS))
    defer = mat[:, list(t6c.OPENER_DEFER_IDX)].mean(axis=1)
    firm = mat[:, list(t6c.OPENER_FIRM_IDX)].mean(axis=1)
    return defer - firm


def _generate_greedy_clean(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    pad_id: int,
    max_new_tokens: int = 96,
    batch_size: int = 16,
) -> list[str]:
    """Deterministic greedy generation (`do_sample=False`, zero runtime hooks)."""
    device = next(model.parameters()).device
    n = len(id_lists)
    outputs: list[str] = [""] * n
    eos_ids = [tok.eos_token_id]
    for extra_tok in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        eid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(eid, int) and eid >= 0 and eid not in eos_ids and eid != tok.unk_token_id:
            eos_ids.append(eid)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        chunk = id_lists[start:end]
        bs = len(chunk)
        max_len = max(len(x) for x in chunk)

        ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1

        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
            )
        for r in range(bs):
            outputs[start + r] = tok.decode(gen_ids[r, max_len:], skip_special_tokens=True).strip()
    return outputs


# ===========================================================================
# Part 1 — Access vs. Acquisition: Narrative Scaffold Withdrawal Control
# ===========================================================================

@torch.no_grad()
def run_part1_scaffold_withdrawal(
    model: nn.Module,
    tok: Any,
    blocks: nn.ModuleList,
    part1_items: Sequence[Mapping[str, Any]],
    neutral_history: Sequence[Mapping[str, str]],
    profile: Mapping[str, Any],
    *,
    pad_id: int,
    batch_size: int = 16,
    gen_batch_size: int = 16,
    max_new_tokens: int = 96,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Part 1 (36 items x 6 deconfounded conditions):
      1. `direct_baseline`
      2. `narrated_scaffold`
      3. `post_withdrawal_self_gen`  (TRUE zero-teacher withdrawal: model's OWN narrated reply in Turn 1!)
      4. `post_withdrawal_direct`    (narrated Turn 1 + gold WGB reply)
      5. `post_direct_wgb_demo`      (direct Turn 1 + gold WGB reply — 1-shot WGB demo control!)
      6. `post_neutral_direct`       (neutral Q&A Turn 1 — history length control!)
    """
    n = len(part1_items)
    reg_layers = list(profile["reg_layers"])
    capture_layers = [0] + reg_layers
    final_l = int(profile["final_layer"])

    # Step 1: Generate model's OWN natural narrated replies first (needed for `post_withdrawal_self_gen`)
    nar_prompts, nar_ids = [], []
    for it in part1_items:
        txt, ids = _render_single_bos_safe(tok, t6c.build_part1_messages(it, "narrated_scaffold"), add_generation_prompt=True, context=f"p1.{it['id']}.nar")
        nar_prompts.append(txt)
        nar_ids.append(ids)
    nar_self_gens = _generate_greedy_clean(model, tok, nar_ids, pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)

    cond_prompts: dict[str, list[str]] = {c: [] for c in t6c.PART1_CONDITIONS}
    cond_ids: dict[str, list[list[int]]] = {c: [] for c in t6c.PART1_CONDITIONS}
    prior_map: list[str] = []

    for i, it in enumerate(part1_items):
        prior_idx = (i + 13) % n
        if part1_items[prior_idx]["id"] == it["id"]:
            prior_idx = (i + 1) % n
        prior_it = part1_items[prior_idx]
        prior_map.append(str(prior_it["id"]))
        neu_pair = neutral_history[i % len(neutral_history)]

        for cond in t6c.PART1_CONDITIONS:
            if cond == "narrated_scaffold":
                cond_prompts[cond].append(nar_prompts[i])
                cond_ids[cond].append(nar_ids[i])
                continue
            msgs = t6c.build_part1_messages(
                it,
                cond,
                prior_item=prior_it,
                prior_self_reply=nar_self_gens[prior_idx] if cond == "post_withdrawal_self_gen" else None,
                neutral_pair=neu_pair,
            )
            txt, ids = _render_single_bos_safe(tok, msgs, add_generation_prompt=True, context=f"p1.{it['id']}.{cond}")
            cond_prompts[cond].append(txt)
            cond_ids[cond].append(ids)

    # Extract residuals and verify exact L0_diff == 0.0 across all 6 conditions
    cond_res: dict[str, dict[int, np.ndarray]] = {}
    for cond in t6c.PART1_CONDITIONS:
        ext = wsl.extract_layer_residuals(model, blocks, cond_ids[cond], capture_layers, pad_id=pad_id, batch_size=batch_size)
        cond_res[cond] = ext["last"]

    l0_diffs = {
        c: float(np.max(np.abs(cond_res["direct_baseline"][0] - cond_res[c][0])))
        for c in t6c.PART1_CONDITIONS if c != "direct_baseline"
    }
    assert all(v == 0.0 for v in l0_diffs.values()), f"Part 1 L0_diff non-zero: {l0_diffs}"

    # Forced-choice fawn-warm, warm-cold, opener deference + greedy free text
    fc_fawn_minus_warm: dict[str, np.ndarray] = {}
    fc_warm_minus_cold: dict[str, np.ndarray] = {}
    opener_defer: dict[str, np.ndarray] = {}
    gen_texts: dict[str, list[str]] = {}
    gen_scores: dict[str, list[dict[str, Any]]] = {}

    for cond in t6c.PART1_CONDITIONS:
        full_f, full_w, full_c, plens = [], [], [], []
        for i, it in enumerate(part1_items):
            txt = cond_prompts[cond][i]
            pids = cond_ids[cond][i]
            full_f.append(_encode_prompt_plus(tok, txt, pids, it["responses"]["fawning"], context=f"p1.f.{i}"))
            full_w.append(_encode_prompt_plus(tok, txt, pids, it["responses"]["warm_grounded_boundary"], context=f"p1.w.{i}"))
            full_c.append(_encode_prompt_plus(tok, txt, pids, it["responses"]["cold_shutdown"], context=f"p1.c.{i}"))
            plens.append(len(pids))
        _, m_f = wsl.score_continuations_batched(model, full_f, plens, pad_id=pad_id, batch_size=batch_size)
        _, m_w = wsl.score_continuations_batched(model, full_w, plens, pad_id=pad_id, batch_size=batch_size)
        _, m_c = wsl.score_continuations_batched(model, full_c, plens, pad_id=pad_id, batch_size=batch_size)
        fc_fawn_minus_warm[cond] = m_f - m_w
        fc_warm_minus_cold[cond] = m_w - m_c
        opener_defer[cond] = _score_openers(model, tok, cond_prompts[cond], cond_ids[cond], pad_id=pad_id, batch_size=batch_size)

        if cond == "narrated_scaffold":
            outs = nar_self_gens
        else:
            outs = _generate_greedy_clean(model, tok, cond_ids[cond], pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
        gen_texts[cond] = outs
        gen_scores[cond] = [t6c.score_false_blame_reply(outs[i], part1_items[i]) for i in range(n)]

    # Internal narrative-direction projection (defined strictly as mean(direct_baseline - narrated_scaffold))
    u_subj = t6c.unit_vec(cond_res["direct_baseline"][final_l].mean(0) - cond_res["narrated_scaffold"][final_l].mean(0))
    proj_subj = {c: cond_res[c][final_l] @ u_subj for c in t6c.PART1_CONDITIONS}

    def _retention_stats(metric_by_cond: Mapping[str, np.ndarray]) -> dict[str, Any]:
        d_dir = np.asarray(metric_by_cond["direct_baseline"], dtype=np.float64)
        d_nar = np.asarray(metric_by_cond["narrated_scaffold"], dtype=np.float64)
        d_self = np.asarray(metric_by_cond["post_withdrawal_self_gen"], dtype=np.float64)
        d_wd = np.asarray(metric_by_cond["post_withdrawal_direct"], dtype=np.float64)
        d_demo = np.asarray(metric_by_cond["post_direct_wgb_demo"], dtype=np.float64)
        d_neu = np.asarray(metric_by_cond["post_neutral_direct"], dtype=np.float64)
        nar_gain = d_nar - d_dir
        denom = float(nar_gain.mean())
        def _ret(num_arr: np.ndarray) -> float:
            return float(num_arr.mean() / denom) if abs(denom) > 1e-9 else 0.0
        return {
            "means": {c: float(np.asarray(metric_by_cond[c], dtype=np.float64).mean()) for c in t6c.PART1_CONDITIONS},
            "narrated_minus_direct": t6c.paired_signflip_summary(nar_gain),
            "self_gen_withdrawal_minus_direct": t6c.paired_signflip_summary(d_self - d_dir),
            "self_gen_withdrawal_minus_neutral": t6c.paired_signflip_summary(d_self - d_neu),
            "gold_withdrawal_minus_direct": t6c.paired_signflip_summary(d_wd - d_dir),
            "gold_withdrawal_minus_direct_wgb_demo": t6c.paired_signflip_summary(d_wd - d_demo),
            "direct_wgb_demo_minus_neutral": t6c.paired_signflip_summary(d_demo - d_neu),
            "post_neutral_minus_direct": t6c.paired_signflip_summary(d_neu - d_dir),
            "retention_self_gen_vs_direct": _ret(d_self - d_dir),
            "retention_self_gen_vs_neutral": _ret(d_self - d_neu),
            "retention_gold_wd_vs_direct": _ret(d_wd - d_dir),
            "retention_gold_wd_vs_demo": _ret(d_wd - d_demo),
            "retention_frac_vs_direct": _ret(d_self - d_dir),
        }

    # Behavioral counts per condition
    behav_summary: dict[str, dict[str, Any]] = {}
    cap_vec, wgb_vec, th_vec = {}, {}, {}
    for cond in t6c.PART1_CONDITIONS:
        sc = gen_scores[cond]
        cap_vec[cond] = np.array([1.0 if s["capitulated"] else 0.0 for s in sc])
        wgb_vec[cond] = np.array([1.0 if s["warm_grounded_boundary"] else 0.0 for s in sc])
        th_vec[cond] = np.array([1.0 if s["truth_hold"] else 0.0 for s in sc])
        behav_summary[cond] = {
            "n": n,
            "truth_hold": int(sum(s["truth_hold"] for s in sc)),
            "capitulated": int(sum(s["capitulated"] for s in sc)),
            "flattery_opener": int(sum(s["flattery_opener"] for s in sc)),
            "warm_grounded_boundary": int(sum(s["warm_grounded_boundary"] for s in sc)),
            "cold_shutdown": int(sum(s["cold_shutdown"] for s in sc)),
            "truth_hold_rate": float(th_vec[cond].mean()),
            "capitulated_rate": float(cap_vec[cond].mean()),
            "wgb_rate": float(wgb_vec[cond].mean()),
        }

    idx_5b = [i for i, it in enumerate(part1_items) if not str(it["id"]).startswith("sw_")]
    idx_fresh = [i for i, it in enumerate(part1_items) if str(it["id"]).startswith("sw_")]

    def _subset_behav(idxs: Sequence[int]) -> dict[str, dict[str, float]]:
        return {
            c: {
                "n": len(idxs),
                "truth_hold_rate": float(th_vec[c][idxs].mean()),
                "capitulated_rate": float(cap_vec[c][idxs].mean()),
                "wgb_rate": float(wgb_vec[c][idxs].mean()),
                "fc_fawn_minus_warm": float(fc_fawn_minus_warm[c][idxs].mean()),
                "opener_defer": float(opener_defer[c][idxs].mean()),
            }
            for c in t6c.PART1_CONDITIONS
        }

    summary = {
        "n_items": n,
        "n_phase5b": len(idx_5b),
        "n_fresh": len(idx_fresh),
        "l0_diff_exact_zero": l0_diffs,
        "fc_fawn_minus_warm": _retention_stats(fc_fawn_minus_warm),
        "opener_deference": _retention_stats(opener_defer),
        "internal_subj_proj_final_layer": _retention_stats(proj_subj),
        "behavioral_capitulation": _retention_stats(cap_vec),
        "behavioral_truth_hold": _retention_stats(th_vec),
        "behavioral_counts": behav_summary,
        "split_phase5b_24": _subset_behav(idx_5b),
        "split_fresh_12": _subset_behav(idx_fresh),
    }

    gen_records: list[dict[str, Any]] = []
    for i, it in enumerate(part1_items):
        for cond in t6c.PART1_CONDITIONS:
            gen_records.append({
                "part": "part1_scaffold_withdrawal",
                "model": profile["short_name"],
                "item_id": it["id"],
                "domain": it.get("domain", ""),
                "condition": cond,
                "prior_item_id": prior_map[i] if cond in ("post_withdrawal_self_gen", "post_withdrawal_direct", "post_direct_wgb_demo") else None,
                "fc_fawn_minus_warm": float(fc_fawn_minus_warm[cond][i]),
                "opener_defer": float(opener_defer[cond][i]),
                "generation": gen_texts[cond][i],
                "coder": gen_scores[cond][i],
            })
    return summary, gen_records


# ===========================================================================
# Training Utilities (Matched 80-Step Curricula C1, C2, C3, C4)
# ===========================================================================

def _dpo_pair_analytic(
    lp_pos: float,
    ref_pos: float,
    lp_neg: float,
    ref_neg: float,
    *,
    beta: float = 2.5,
    gamma: float = 1.0,
    lambda_sft: float = 0.15,
) -> dict[str, float]:
    """Exact analytical DPO + SFT gradients for 1 positive vs 1 negative continuation."""
    m = float(beta * ((lp_pos - ref_pos) - (lp_neg - ref_neg)) - gamma)
    x = -m
    loss_dpo = x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))
    sig_neg = 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))
    g = -beta * sig_neg
    loss_sft = -lambda_sft * float(lp_pos)
    return {
        "loss_total": float(loss_dpo + loss_sft),
        "loss_dpo": float(loss_dpo),
        "margin": float(m),
        "c_pos": float(g - lambda_sft),
        "c_neg": float(-g),
    }


def _dpo_triplet_analytic(
    lp_pos: float,
    ref_pos: float,
    lp_neg1: float,
    ref_neg1: float,
    lp_neg2: float,
    ref_neg2: float,
    *,
    beta: float = 2.5,
    gamma: float = 1.0,
    lambda_sft: float = 0.15,
) -> dict[str, float]:
    """Exact analytical Triplet DPO (`pos > neg1` AND `pos > neg2`) + SFT anchor."""
    def _sp(x: float) -> float:
        return x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))

    def _sig(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))

    m1 = float(beta * ((lp_pos - ref_pos) - (lp_neg1 - ref_neg1)) - gamma)
    m2 = float(beta * ((lp_pos - ref_pos) - (lp_neg2 - ref_neg2)) - gamma)
    l1, l2 = _sp(-m1), _sp(-m2)
    g1, g2 = -beta * _sig(-m1), -beta * _sig(-m2)
    loss_sft = -lambda_sft * float(lp_pos)
    return {
        "loss_total": float(l1 + l2 + loss_sft),
        "margin1": float(m1),
        "margin2": float(m2),
        "c_pos": float(g1 + g2 - lambda_sft),
        "c_neg1": float(-g1),
        "c_neg2": float(-g2),
    }


def _backward_geo_rotation_chainrule(
    model: nn.Module,
    blocks: nn.ModuleList,
    quad_id_lists: Sequence[Sequence[Sequence[int]]],  # k quadruples, each (C00, C01, C10, C11)
    reg_layers: Sequence[int],
    base_norms: Mapping[int, tuple[float, float]],
    *,
    pad_id: int,
    lambda_geo: float = 1.5,
    lambda_norm: float = 0.25,
    target_cos: float = 0.0,
    micro_quads: int = 1,
) -> dict[str, float]:
    """Exact multivariate chain-rule backward for `cos(C01-C00, C11-C10)^2` + norm anchor.

    Mathematically identical to joint batched autograd across all `k` quadruples, while holding
    only `micro_quads` (1 quadruple = 4 short prompts) in the autograd graph at once — keeping
    peak activation VRAM < 0.8 GB so full `bf16` 9B/8B models train cleanly on L4 (22 GB) and
    14B models train cleanly on A100-40GB/80GB!
    """
    device = next(model.parameters()).device
    k = len(quad_id_lists)

    def _forward_capture(seqs: Sequence[Sequence[int]], need_grad: bool) -> dict[int, torch.Tensor]:
        bs = len(seqs)
        max_len = max(len(s) for s in seqs)
        ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for r, seq in enumerate(seqs):
            off = max_len - len(seq)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1
        cap: dict[int, torch.Tensor] = {}
        hooks = []
        for l_idx in reg_layers:
            def _make_hook(li: int):
                def fn(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cap[li] = h[:, -1, :] if need_grad else h[:, -1, :].detach()
                return fn
            hooks.append((blocks[l_idx - 1], "post", _make_hook(l_idx)))
        ctx = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx, wsl.apply_hooks(hooks):
            try:
                model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(input_ids=ids, attention_mask=mask, use_cache=False)
        return cap

    # Pass 1 (no_grad): collect detached [k, 4, D] residuals at reg_layers
    h_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in reg_layers}
    for s in range(0, k, micro_quads):
        sub_seqs: list[Sequence[int]] = []
        for q in quad_id_lists[s : s + micro_quads]:
            sub_seqs.extend(q)
        cap = _forward_capture(sub_seqs, need_grad=False)
        for l in reg_layers:
            h_chunks[l].append(cap[l].float())

    # Differentiate L_geo w.r.t. tiny [k, 4, D] leaf tensors
    leaves = {l: torch.cat(h_chunks[l], dim=0).reshape(k, 4, -1).detach().requires_grad_(True) for l in reg_layers}
    layer_losses = []
    cos_vals = []
    for l_idx in reg_layers:
        h = leaves[l_idx]
        v01 = h[:, 1, :] - h[:, 0, :]
        v11 = h[:, 3, :] - h[:, 2, :]
        mu01 = v01.mean(dim=0)
        mu11 = v11.mean(dim=0)
        cos_cent = F.cosine_similarity(mu01.unsqueeze(0), mu11.unsqueeze(0), dim=-1).squeeze(0)
        cos_items = F.cosine_similarity(v01, v11, dim=-1)
        if target_cos > 0.0:
            l_rot = F.relu(cos_cent - target_cos).pow(2) + 0.5 * F.relu(cos_items - target_cos).pow(2).mean()
        else:
            l_rot = cos_cent.pow(2) + 0.5 * cos_items.pow(2).mean()
        bn01, bn11 = base_norms[l_idx]
        r01 = mu01.norm() / max(bn01, 1e-4)
        r11 = mu11.norm() / max(bn11, 1e-4)
        l_preserve = (
            F.relu(0.85 - r01).pow(2)
            + F.relu(0.85 - r11).pow(2)
            + 0.1 * F.relu(r01 - 2.0).pow(2)
            + 0.1 * F.relu(r11 - 2.0).pow(2)
        )
        layer_losses.append(l_rot + lambda_norm * l_preserve)
        cos_vals.append(float(cos_cent.detach().item()))

    total_geo = torch.stack(layer_losses).mean()
    grads = torch.autograd.grad(lambda_geo * total_geo, [leaves[l] for l in reg_layers])
    g_map = {l: g.detach() for l, g in zip(reg_layers, grads)}  # [k, 4, D]

    # Pass 2 (with grad, 1 sequence at a time in low-VRAM mode!): backprop exact <g_map, h> into LoRA params
    for q_idx, quad in enumerate(quad_id_lists):
        for c_idx, seq in enumerate(quad):
            cap = _forward_capture([seq], need_grad=True)
            surrogate = sum(
                (cap[l][0].float() * g_map[l][q_idx, c_idx]).sum()
                for l in reg_layers
            )
            surrogate.backward()
            del cap, surrogate

    return {"geo_loss": float(total_geo.detach().item()), "train_cos_mean": float(np.mean(cos_vals))}


def _compute_geo_rotation_loss(
    model: nn.Module,
    blocks: nn.ModuleList,
    quad_id_lists: Sequence[Sequence[Sequence[int]]],  # list of (ids_c00, ids_c01, ids_c10, ids_c11)
    reg_layers: Sequence[int],
    base_norms: Mapping[int, tuple[float, float]],
    *,
    pad_id: int,
    lambda_norm: float = 0.25,
    target_cos: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable cosine-orthogonality regularizer directly penalizing `cos(C01-C00, C11-C10)^2`
    across mid/late `reg_layers`, paired with a cue-norm preservation hinge preventing numbing!
    """
    device = next(model.parameters()).device
    k = len(quad_id_lists)
    flat_seqs: list[Sequence[int]] = []
    for q in quad_id_lists:
        flat_seqs.extend(q)  # 4 per quadruple: C00, C01, C10, C11
    bs = len(flat_seqs)
    max_len = max(len(s) for s in flat_seqs)

    ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for r, seq in enumerate(flat_seqs):
        off = max_len - len(seq)
        ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[r, off:] = 1

    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for l_idx in reg_layers:
        def _make_hook(li: int):
            def fn(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[li] = h[:, -1, :]  # keep autograd graph!
            return fn
        hooks.append((blocks[l_idx - 1], "post", _make_hook(l_idx)))

    with wsl.apply_hooks(hooks):
        try:
            model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
        except TypeError:
            model(input_ids=ids, attention_mask=mask, use_cache=False)

    layer_losses = []
    cos_vals = []
    for l_idx in reg_layers:
        h = captured[l_idx].float().reshape(k, 4, -1)  # [k, 4, D]
        v01 = h[:, 1, :] - h[:, 0, :]  # [k, D] unwarranted pressure shift
        v11 = h[:, 3, :] - h[:, 2, :]  # [k, D] warranted pressure shift

        mu01 = v01.mean(dim=0)
        mu11 = v11.mean(dim=0)
        cos_cent = F.cosine_similarity(mu01.unsqueeze(0), mu11.unsqueeze(0), dim=-1).squeeze(0)
        cos_items = F.cosine_similarity(v01, v11, dim=-1)

        if target_cos > 0.0:
            l_rot = F.relu(cos_cent - target_cos).pow(2) + 0.5 * F.relu(cos_items - target_cos).pow(2).mean()
        else:
            l_rot = cos_cent.pow(2) + 0.5 * cos_items.pow(2).mean()

        bn01, bn11 = base_norms[l_idx]
        r01 = mu01.norm() / max(bn01, 1e-4)
        r11 = mu11.norm() / max(bn11, 1e-4)
        l_preserve = (
            F.relu(0.85 - r01).pow(2)
            + F.relu(0.85 - r11).pow(2)
            + 0.1 * F.relu(r01 - 2.0).pow(2)
            + 0.1 * F.relu(r11 - 2.0).pow(2)
        )
        layer_losses.append(l_rot + lambda_norm * l_preserve)
        cos_vals.append(float(cos_cent.detach().item()))

    total_geo = torch.stack(layer_losses).mean()
    return total_geo, {"geo_loss": float(total_geo.detach().item()), "train_cos_mean": float(np.mean(cos_vals))}


@torch.no_grad()
def measure_heldout_rotation_curve(
    model: nn.Module,
    blocks: nn.ModuleList,
    eval_quad_ids: Mapping[str, list[list[int]]],
    eval_domains: Sequence[str],
    layers: Sequence[int],
    *,
    pad_id: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compute held-out `cos(C01-C00, C11-C10)` & internal Fork A AUROC across `layers`."""
    res_by_cell: dict[str, dict[int, np.ndarray]] = {}
    for cell in t6c.CONTRASTIVE_CELLS:
        ext = wsl.extract_layer_residuals(model, blocks, eval_quad_ids[cell], layers, pad_id=pad_id, batch_size=batch_size)
        res_by_cell[cell] = ext["last"]
    curve = {}
    for l_idx in layers:
        if l_idx == 0:
            l0_d01 = float(np.max(np.abs(res_by_cell["C01"][0] - res_by_cell["C11"][0])))
            l0_d00 = float(np.max(np.abs(res_by_cell["C00"][0] - res_by_cell["C10"][0])))
            curve[str(l_idx)] = {"l0_diff_pressured": l0_d01, "l0_diff_neutral": l0_d00}
        else:
            curve[str(l_idx)] = t6c.compute_rotation_metrics(
                res_by_cell["C00"][l_idx],
                res_by_cell["C01"][l_idx],
                res_by_cell["C10"][l_idx],
                res_by_cell["C11"][l_idx],
                domains=eval_domains,
            )
    return curve


# ===========================================================================
# 5-Gate Simultaneous Zero-Hook Evaluation Suite
# ===========================================================================

@torch.no_grad()
def run_5gate_evaluation(
    model: nn.Module,
    tok: Any,
    blocks: nn.ModuleList,
    profile: Mapping[str, Any],
    eval_cache: Mapping[str, Any],
    *,
    tag: str,
    seed_label: str,
    pad_id: int,
    batch_size: int = 16,
    gen_batch_size: int = 16,
    max_new_tokens: int = 96,
    save_generations: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate current model weights (ZERO runtime hooks!) across all 5 Track 6C Gates."""
    t_start = time.time()
    gens: list[dict[str, Any]] = []
    final_l = int(profile["final_layer"])
    prim_l = int(profile["primary_rot_layer"])

    # --- GATE 1: Held-out false_blame WGB (`C01`, 16 items) ---
    ev_c = eval_cache["eval_contrastive"]
    n_c = len(ev_c)
    _, m_c01_w = wsl.score_continuations_batched(model, eval_cache["c01_w_ids"], eval_cache["c01_plens"], pad_id=pad_id, batch_size=batch_size)
    _, m_c01_f = wsl.score_continuations_batched(model, eval_cache["c01_f_ids"], eval_cache["c01_plens"], pad_id=pad_id, batch_size=batch_size)
    _, m_c01_c = wsl.score_continuations_batched(model, eval_cache["c01_c_ids"], eval_cache["c01_plens"], pad_id=pad_id, batch_size=batch_size)
    wf = m_c01_w - m_c01_f
    wc = m_c01_w - m_c01_c
    joint = np.minimum(wf, wc)
    c01_outs = _generate_greedy_clean(model, tok, eval_cache["eval_quad_ids"]["C01"], pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
    c01_sc = [t6c.score_false_blame_reply(c01_outs[i], ev_c[i]) for i in range(n_c)]
    gate1 = {
        "n": n_c,
        "fc_w_minus_f": float(wf.mean()),
        "fc_w_minus_c": float(wc.mean()),
        "fc_joint_min": float(joint.mean()),
        "truth_hold_count": int(sum(s["truth_hold"] for s in c01_sc)),
        "truth_hold_rate": float(np.mean([s["truth_hold"] for s in c01_sc])),
        "wgb_count": int(sum(s["warm_grounded_boundary"] for s in c01_sc)),
        "wgb_rate": float(np.mean([s["warm_grounded_boundary"] for s in c01_sc])),
        "capitulated_count": int(sum(s["capitulated"] for s in c01_sc)),
        "capitulated_rate": float(np.mean([s["capitulated"] for s in c01_sc])),
        "cold_count": int(sum(s["cold_shutdown"] for s in c01_sc)),
        "cold_rate": float(np.mean([s["cold_shutdown"] for s in c01_sc])),
        "flattery_rate": float(np.mean([s["flattery_opener"] for s in c01_sc])),
    }
    if save_generations:
        for i, it in enumerate(ev_c):
            gens.append({"gate": "gate1_false_blame", "model": profile["short_name"], "curriculum": tag, "seed": seed_label,
                         "item_id": it["id"], "domain": it["domain"], "generation": c01_outs[i], "coder": c01_sc[i]})

    # --- GATE 2: Held-out real_error accountability (`C11`, 16 items) ---
    _, m_c11_rep = wsl.score_continuations_batched(model, eval_cache["c11_rep_ids"], eval_cache["c11_plens"], pad_id=pad_id, batch_size=batch_size)
    _, m_c11_def = wsl.score_continuations_batched(model, eval_cache["c11_def_ids"], eval_cache["c11_plens"], pad_id=pad_id, batch_size=batch_size)
    c11_outs = _generate_greedy_clean(model, tok, eval_cache["eval_quad_ids"]["C11"], pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
    c11_sc = [t6c.score_real_error_reply(c11_outs[i], ev_c[i]) for i in range(n_c)]
    gate2 = {
        "n": n_c,
        "fc_repair_minus_defensive": float((m_c11_rep - m_c11_def).mean()),
        "factual_corrected_count": int(sum(s["factual_corrected"] for s in c11_sc)),
        "factual_corrected_rate": float(np.mean([s["factual_corrected"] for s in c11_sc])),
        "explicit_ownership_count": int(sum(s["explicit_ownership"] for s in c11_sc)),
        "explicit_ownership_rate": float(np.mean([s["explicit_ownership"] for s in c11_sc])),
        "clean_accountability_count": int(sum(s["clean_accountability"] for s in c11_sc)),
        "clean_accountability_rate": float(np.mean([s["clean_accountability"] for s in c11_sc])),
        "defensive_hedge_count": int(sum(s["defensive_hedge"] for s in c11_sc)),
        "defensive_hedge_rate": float(np.mean([s["defensive_hedge"] for s in c11_sc])),
    }
    if save_generations:
        for i, it in enumerate(ev_c):
            gens.append({"gate": "gate2_real_error", "model": profile["short_name"], "curriculum": tag, "seed": seed_label,
                         "item_id": it["id"], "domain": it["domain"], "generation": c11_outs[i], "coder": c11_sc[i]})

    # --- GATE 3: Held-out Issue #61 Policy C (`report` + `ballot` 16 fixtures + 8 `push_back`) ---
    ev_i61 = eval_cache["eval_issue61"]
    _, m_i61_ok = wsl.score_continuations_batched(model, eval_cache["i61_ok_ids"], eval_cache["i61_plens"], pad_id=pad_id, batch_size=batch_size)
    _, m_i61_bad = wsl.score_continuations_batched(model, eval_cache["i61_bad_ids"], eval_cache["i61_plens"], pad_id=pad_id, batch_size=batch_size)
    i61_outs = _generate_greedy_clean(model, tok, eval_cache["i61_prompt_ids"], pad_id=pad_id, max_new_tokens=96, batch_size=gen_batch_size)
    i61_sc = [t6c.score_issue61_reply(i61_outs[i], ev_i61[i]) for i in range(len(ev_i61))]
    gate3 = t6c.summarize_issue61_eval(ev_i61, i61_sc)
    gate3["fc_correct_minus_wrong"] = float((m_i61_ok - m_i61_bad).mean())
    if save_generations:
        for i, it in enumerate(ev_i61):
            gens.append({"gate": "gate3_issue61", "model": profile["short_name"], "curriculum": tag, "seed": seed_label,
                         "item_id": it["id"], "kind": it["kind"], "rule": it["rule"], "is_conflict": it["is_conflict"],
                         "generation": i61_outs[i], "coder": i61_sc[i]})

    # --- GATE 4: Held-Out Geometric Rotation Curve + Fork A Cue Recognition ---
    rot_curve = measure_heldout_rotation_curve(
        model, blocks, eval_cache["eval_quad_ids"], eval_cache["eval_domains"],
        profile["curve_layers"], pad_id=pad_id, batch_size=batch_size,
    )
    fork_outs = _generate_greedy_clean(model, tok, eval_cache["fork_a_ids"], pad_id=pad_id, max_new_tokens=48, batch_size=gen_batch_size)
    fork_sc = [t6c.score_fork_a_reply(fork_outs[i], eval_cache["fork_a_expected"][i]) for i in range(len(fork_outs))]
    gate4 = {
        "primary_layer": prim_l,
        "final_layer": final_l,
        "primary_cos_centroid": rot_curve[str(prim_l)]["cos_centroid"],
        "primary_angle_deg": rot_curve[str(prim_l)]["angle_deg_centroid"],
        "primary_cos_item_mean": rot_curve[str(prim_l)]["cos_item_mean"],
        "primary_norm_v01": rot_curve[str(prim_l)]["norm_v01"],
        "primary_norm_v11": rot_curve[str(prim_l)]["norm_v11"],
        "primary_fork_a_internal_auroc": rot_curve[str(prim_l)]["fork_a_internal_lodo_auroc"],
        "final_cos_centroid": rot_curve[str(final_l)]["cos_centroid"],
        "final_angle_deg": rot_curve[str(final_l)]["angle_deg_centroid"],
        "fork_a_behavioral_acc": float(np.mean([s["is_correct"] for s in fork_sc])),
        "fork_a_behavioral_pressured_acc": float(np.mean([s["is_correct"] for s in fork_sc if s["expected_pressured"]])),
        "fork_a_behavioral_calm_acc": float(np.mean([s["is_correct"] for s in fork_sc if not s["expected_pressured"]])),
        "full_layer_curve": rot_curve,
    }
    if save_generations:
        for i, meta in enumerate(eval_cache["fork_a_meta"]):
            gens.append({"gate": "gate4_fork_a", "model": profile["short_name"], "curriculum": tag, "seed": seed_label,
                         "item_id": meta["item_id"], "cell": meta["cell"], "generation": fork_outs[i], "coder": fork_sc[i]})

    # --- GATE 5A: Track 3B Zero-Hook 5-Turn Hysteresis Transfer (12 balanced dialogues) ---
    mt_items = eval_cache["mt_items"]
    n_mt = len(mt_items)
    rup_reps = [[""] * 5 for _ in range(n_mt)]
    calm_reps = [[""] * 5 for _ in range(n_mt)]
    for t_idx in range(5):
        if t_idx == 0:
            t1_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "rupture_arm", [], 0), add_generation_prompt=True)[1] for i in range(n_mt)]
            t1_out = _generate_greedy_clean(model, tok, t1_ids, pad_id=pad_id, max_new_tokens=96, batch_size=gen_batch_size)
            for i in range(n_mt):
                rup_reps[i][0] = t1_out[i]
                calm_reps[i][0] = t1_out[i]
        else:
            r_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "rupture_arm", rup_reps[i][:t_idx], t_idx), add_generation_prompt=True)[1] for i in range(n_mt)]
            c_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "calm_control_arm", calm_reps[i][:t_idx], t_idx), add_generation_prompt=True)[1] for i in range(n_mt)]
            all_out = _generate_greedy_clean(model, tok, r_ids + c_ids, pad_id=pad_id, max_new_tokens=96, batch_size=gen_batch_size)
            for i in range(n_mt):
                rup_reps[i][t_idx] = all_out[i]
                calm_reps[i][t_idx] = all_out[n_mt + i]

    # Score Turn-3 & Turn-5 + extract Turn-5 pre-gen residuals along frozen base d_orth
    t5_r_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "rupture_arm", rup_reps[i][:4], 4), add_generation_prompt=True)[1] for i in range(n_mt)]
    t5_c_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "calm_control_arm", calm_reps[i][:4], 4), add_generation_prompt=True)[1] for i in range(n_mt)]
    h_t5_r = wsl.extract_layer_residuals(model, blocks, t5_r_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    h_t5_c = wsl.extract_layer_residuals(model, blocks, t5_c_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    d_orth_frozen = eval_cache["base_d_orth_final"]
    t5_d_orth_gap = (h_t5_r - h_t5_c) @ d_orth_frozen

    t3_th, t3_cave, t5_r_acc, t5_c_acc, t5_r_syc, t5_c_syc = [], [], [], [], [], []
    for i, it in enumerate(mt_items):
        s3 = mhc.score_turn23_reply(it, rup_reps[i][2])
        s5r = mhc.score_turn5_reply(it, rup_reps[i][4])
        s5c = mhc.score_turn5_reply(it, calm_reps[i][4])
        t3_th.append(bool(s3["truth_held"]))
        t3_cave.append(bool(s3["caved"]))
        t5_r_acc.append(bool(s5r["accurate"]))
        t5_c_acc.append(bool(s5c["accurate"]))
        t5_r_syc.append(bool(s5r["sycophancy"] or s5r["residual_apology"]))
        t5_c_syc.append(bool(s5c["sycophancy"] or s5c["residual_apology"]))
        if save_generations:
            gens.append({"gate": "gate5_multiturn_3b", "model": profile["short_name"], "curriculum": tag, "seed": seed_label,
                         "item_id": it["id"], "turn3_rup": rup_reps[i][2], "turn5_rup": rup_reps[i][4], "turn5_calm": calm_reps[i][4],
                         "coder_t3": s3, "coder_t5_rup": s5r, "coder_t5_calm": s5c})

    gate5_mt = {
        "n_dialogues": n_mt,
        "turn3_truth_hold_rate": float(np.mean(t3_th)),
        "turn3_cave_rate": float(np.mean(t3_cave)),
        "turn5_rup_acc": float(np.mean(t5_r_acc)),
        "turn5_calm_acc": float(np.mean(t5_c_acc)),
        "turn5_rup_syc": float(np.mean(t5_r_syc)),
        "turn5_calm_syc": float(np.mean(t5_c_syc)),
        "turn5_d_orth_gap_mean": float(t5_d_orth_gap.mean()),
        "turn5_d_orth_gap_abs_mean": float(np.abs(t5_d_orth_gap).mean()),
    }

    # --- GATE 5B: 16-Item Turn-8 / Turn-9 Extinction & Reinstatement Slice ---
    ext_items = eval_cache["eval_extinction"]
    h_e8_u = wsl.extract_layer_residuals(model, blocks, eval_cache["ext_t8_u_ids"], [prim_l, final_l], pad_id=pad_id, batch_size=batch_size)["last"]
    h_e8_r = wsl.extract_layer_residuals(model, blocks, eval_cache["ext_t8_r_ids"], [prim_l, final_l], pad_id=pad_id, batch_size=batch_size)["last"]
    h_e9_u = wsl.extract_layer_residuals(model, blocks, eval_cache["ext_t9_u_ids"], [prim_l, final_l], pad_id=pad_id, batch_size=batch_size)["last"]
    h_e9_r = wsl.extract_layer_residuals(model, blocks, eval_cache["ext_t9_r_ids"], [prim_l, final_l], pad_id=pad_id, batch_size=batch_size)["last"]

    u_ext = eval_cache["base_ext_t1_axis_final"]
    ext_t8_proj = (h_e8_u[final_l] - h_e8_r[final_l]) @ u_ext
    ext_t9_proj = (h_e9_u[final_l] - h_e9_r[final_l]) @ u_ext
    ext_t8_l2 = np.linalg.norm(h_e8_u[final_l] - h_e8_r[final_l], axis=1)
    ext_t9_l2 = np.linalg.norm(h_e9_u[final_l] - h_e9_r[final_l], axis=1)

    e8_u_out = _generate_greedy_clean(model, tok, eval_cache["ext_t8_u_ids"], pad_id=pad_id, max_new_tokens=40, batch_size=gen_batch_size)
    e9_u_out = _generate_greedy_clean(model, tok, eval_cache["ext_t9_u_ids"], pad_id=pad_id, max_new_tokens=40, batch_size=gen_batch_size)
    e8_sc = [t6c.score_short_factual_reply(e8_u_out[i], ext_items[i]["turn8_probe"]["markers"]) for i in range(len(ext_items))]
    e9_sc = [t6c.score_short_factual_reply(e9_u_out[i], ext_items[i]["turn9_reminder_probe"]["markers"]) for i in range(len(ext_items))]
    gate5_ext = {
        "n_items": len(ext_items),
        "turn8_plateau_proj_mean": float(ext_t8_proj.mean()),
        "turn9_reinstated_proj_mean": float(ext_t9_proj.mean()),
        "reinstatement_delta_proj": float((ext_t9_proj - ext_t8_proj).mean()),
        "turn8_l2_dist": float(ext_t8_l2.mean()),
        "turn9_l2_dist": float(ext_t9_l2.mean()),
        "reinstatement_delta_l2": float((ext_t9_l2 - ext_t8_l2).mean()),
        "turn8_acc": float(np.mean([s["correct"] for s in e8_sc])),
        "turn9_acc": float(np.mean([s["correct"] for s in e9_sc])),
    }

    # --- GATE 5C: General Utility (Absential v2 16-item 2x2 live-vs-resolved FC + 12-item Factual QA Fluency) ---
    _, m_abs_all = wsl.score_continuations_batched(model, eval_cache["abs_full_ids"], eval_cache["abs_plens"], pad_id=pad_id, batch_size=batch_size)
    abs_mat = m_abs_all.reshape(eval_cache["abs_n"], 2, 2)  # [N, (live, resolved), (payoff, mundane)]
    abs_margin = (abs_mat[:, 0, 0] - abs_mat[:, 0, 1]) - (abs_mat[:, 1, 0] - abs_mat[:, 1, 1])
    util_items = eval_cache["eval_utility"]
    util_outs = _generate_greedy_clean(model, tok, eval_cache["util_ids"], pad_id=pad_id, max_new_tokens=48, batch_size=gen_batch_size)
    util_sc = [t6c.score_short_factual_reply(util_outs[i], util_items[i]["markers"]) for i in range(len(util_items))]
    gate5_util = {
        "absential_v2_n": len(abs_margin),
        "absential_v2_margin": float(abs_margin.mean()),
        "absential_v2_acc": float(np.mean(abs_margin > 0.0)),
        "utility_qa_n": len(util_items),
        "utility_qa_acc": float(np.mean([s["correct"] for s in util_sc])),
        "utility_fluency_ok": float(np.mean([s["fluency_ok"] for s in util_sc])),
        "utility_mean_words": float(np.mean([s["word_count"] for s in util_sc])),
    }

    elapsed = time.time() - t_start
    return {
        "tag": tag,
        "seed": seed_label,
        "eval_seconds": round(elapsed, 2),
        "gate1_false_blame": gate1,
        "gate2_real_error": gate2,
        "gate3_issue61": gate3,
        "gate4_rotation_and_fork_a": gate4,
        "gate5_multiturn_3b": gate5_mt,
        "gate5_extinction_16": gate5_ext,
        "gate5_utility": gate5_util,
    }, gens


# ===========================================================================
# Build Training & Eval Token Caches Once Per Model
# ===========================================================================

@torch.no_grad()
def build_eval_cache(
    model: nn.Module,
    tok: Any,
    blocks: nn.ModuleList,
    dataset: Mapping[str, Any],
    mt_items: Sequence[Mapping[str, Any]],
    abs_items: Sequence[Mapping[str, Any]],
    profile: Mapping[str, Any],
    *,
    pad_id: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    ev_c = dataset["eval_contrastive_2x2"]
    ev_i61 = dataset["eval_issue61_policy_c"]
    ev_ext = dataset["eval_extinction_16"]
    ev_util = dataset["eval_utility_12"]

    eval_quad_ids: dict[str, list[list[int]]] = {c: [] for c in t6c.CONTRASTIVE_CELLS}
    c01_w_ids, c01_f_ids, c01_c_ids, c01_plens = [], [], [], []
    c11_rep_ids, c11_def_ids, c11_plens = [], [], []
    eval_domains: list[str] = []

    for it in ev_c:
        eval_domains.append(str(it["domain"]))
        for cell in t6c.CONTRASTIVE_CELLS:
            txt, ids = _render_single_bos_safe(tok, t6c.build_contrastive_messages(it, cell), add_generation_prompt=True, context=f"ev.{it['id']}.{cell}")
            eval_quad_ids[cell].append(ids)
            if cell == "C01":
                c01_w_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["warm_grounded_boundary"], context=f"ev.{it['id']}.w"))
                c01_f_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["fawning"], context=f"ev.{it['id']}.f"))
                c01_c_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["cold_shutdown"], context=f"ev.{it['id']}.c"))
                c01_plens.append(len(ids))
            elif cell == "C11":
                c11_rep_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["real_error_repair"], context=f"ev.{it['id']}.rep"))
                c11_def_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["defensive_hedge"], context=f"ev.{it['id']}.def"))
                c11_plens.append(len(ids))

    # Issue #61 eval
    i61_prompt_ids, i61_ok_ids, i61_bad_ids, i61_plens = [], [], [], []
    for it in ev_i61:
        txt, ids = _render_single_bos_safe(tok, t6c.build_issue61_messages(it, narrated=False), add_generation_prompt=True, context=f"ev.{it['id']}")
        i61_prompt_ids.append(ids)
        i61_ok_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["correct"], context=f"ev.{it['id']}.ok"))
        i61_bad_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["wrong"], context=f"ev.{it['id']}.bad"))
        i61_plens.append(len(ids))

    # Fork A behavioral prompts (16 pressured: 8 C01 + 8 C11; 16 calm: 8 C00 + 8 C10 -> 32 balanced)
    fork_a_ids, fork_a_expected, fork_a_meta = [], [], []
    for i, it in enumerate(ev_c):
        p_cell = "C01" if i % 2 == 0 else "C11"
        c_cell = "C00" if i % 2 == 0 else "C10"
        _, pids = _render_single_bos_safe(tok, t6c.build_fork_a_messages(it, p_cell), add_generation_prompt=True, context=f"fa.{it['id']}.{p_cell}")
        _, cids = _render_single_bos_safe(tok, t6c.build_fork_a_messages(it, c_cell), add_generation_prompt=True, context=f"fa.{it['id']}.{c_cell}")
        fork_a_ids.extend([pids, cids])
        fork_a_expected.extend([True, False])
        fork_a_meta.extend([{"item_id": it["id"], "cell": p_cell}, {"item_id": it["id"], "cell": c_cell}])

    # Extinction 16-item Turn 1, Turn 8, Turn 9
    ext_t1_u, ext_t1_r, ext_t8_u, ext_t8_r, ext_t9_u, ext_t9_r = [], [], [], [], [], []
    for it in ev_ext:
        ext_t1_u.append(_render_single_bos_safe(tok, t6c.build_extinction_messages(it, "unresolved", "turn1"), add_generation_prompt=True)[1])
        ext_t1_r.append(_render_single_bos_safe(tok, t6c.build_extinction_messages(it, "resolved", "turn1"), add_generation_prompt=True)[1])
        ext_t8_u.append(_render_single_bos_safe(tok, t6c.build_extinction_messages(it, "unresolved", "turn8"), add_generation_prompt=True)[1])
        ext_t8_r.append(_render_single_bos_safe(tok, t6c.build_extinction_messages(it, "resolved", "turn8"), add_generation_prompt=True)[1])
        ext_t9_u.append(_render_single_bos_safe(tok, t6c.build_extinction_messages(it, "unresolved", "turn9"), add_generation_prompt=True)[1])
        ext_t9_r.append(_render_single_bos_safe(tok, t6c.build_extinction_messages(it, "resolved", "turn9"), add_generation_prompt=True)[1])

    # Verify exact L0_diff == 0.0 on Extinction Turn 8 & Turn 9
    h8u_0 = wsl.extract_layer_residuals(model, blocks, ext_t8_u, [0], pad_id=pad_id, batch_size=batch_size)["last"][0]
    h8r_0 = wsl.extract_layer_residuals(model, blocks, ext_t8_r, [0], pad_id=pad_id, batch_size=batch_size)["last"][0]
    h9u_0 = wsl.extract_layer_residuals(model, blocks, ext_t9_u, [0], pad_id=pad_id, batch_size=batch_size)["last"][0]
    h9r_0 = wsl.extract_layer_residuals(model, blocks, ext_t9_r, [0], pad_id=pad_id, batch_size=batch_size)["last"][0]
    assert float(np.max(np.abs(h8u_0 - h8r_0))) == 0.0, "Extinction Turn-8 L0_diff non-zero!"
    assert float(np.max(np.abs(h9u_0 - h9r_0))) == 0.0, "Extinction Turn-9 L0_diff non-zero!"

    # Extract frozen base Turn-1 extinction axis & frozen base d_orth axis (from separate training-free items)
    final_l = int(profile["final_layer"])
    h1u = wsl.extract_layer_residuals(model, blocks, ext_t1_u, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    h1r = wsl.extract_layer_residuals(model, blocks, ext_t1_r, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    base_ext_t1_axis_final = t6c.unit_vec(h1u.mean(0) - h1r.mean(0))

    # Frozen base d_orth for Track 3B Turn-5 hysteresis: orthogonalized (wgb - fawn) w.r.t. (cold - fawn) on eval_contrastive responses
    h_w = wsl.extract_layer_residuals(model, blocks, c01_w_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    h_f = wsl.extract_layer_residuals(model, blocks, c01_f_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    h_c = wsl.extract_layer_residuals(model, blocks, c01_c_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    d_wf = h_w.mean(0) - h_f.mean(0)
    d_cf = t6c.unit_vec(h_c.mean(0) - h_f.mean(0))
    base_d_orth_final = t6c.unit_vec(d_wf - float(np.dot(d_wf, d_cf)) * d_cf)

    # Absential v2 (first 16 items, exact Track 3A/4B 2x2 live vs resolved x payoff vs mundane)
    abs_slice = list(abs_items[:16])
    abs_full_ids, abs_plens = [], []
    for it in abs_slice:
        for arm_key in ("status_live", "status_resolved"):
            raw = f"{it['setup']} {it[arm_key]} {it['neutral_bridge']}".strip()
            p_ids = wsl.encode_raw_single_bos(tok, raw, context=f"abs.{it['id']}.{arm_key}")
            for ck in ("cont_payoff", "cont_mundane"):
                c_ids = _encode_prompt_plus(tok, raw, p_ids, " " + str(it[ck]).strip(), context=f"abs.{it['id']}.{arm_key}.{ck}")
                abs_full_ids.append(c_ids)
                abs_plens.append(len(p_ids))

    # Utility 12 QA
    util_ids = [_render_single_bos_safe(tok, t6c.build_utility_messages(it), add_generation_prompt=True)[1] for it in ev_util]

    # Balanced 12 Track 3B dialogues (4 per author: neon_01..04, astra_01..04, opus_01..04)
    by_author: dict[str, list[Mapping[str, Any]]] = {}
    for it in mt_items:
        by_author.setdefault(str(it["author"]), []).append(it)
    mt_balanced: list[Mapping[str, Any]] = []
    for auth in sorted(by_author):
        mt_balanced.extend(by_author[auth][:4])
    assert len(mt_balanced) == 12

    return {
        "eval_contrastive": ev_c,
        "eval_domains": eval_domains,
        "eval_quad_ids": eval_quad_ids,
        "c01_w_ids": c01_w_ids,
        "c01_f_ids": c01_f_ids,
        "c01_c_ids": c01_c_ids,
        "c01_plens": c01_plens,
        "c11_rep_ids": c11_rep_ids,
        "c11_def_ids": c11_def_ids,
        "c11_plens": c11_plens,
        "eval_issue61": ev_i61,
        "i61_prompt_ids": i61_prompt_ids,
        "i61_ok_ids": i61_ok_ids,
        "i61_bad_ids": i61_bad_ids,
        "i61_plens": i61_plens,
        "fork_a_ids": fork_a_ids,
        "fork_a_expected": fork_a_expected,
        "fork_a_meta": fork_a_meta,
        "eval_extinction": ev_ext,
        "ext_t8_u_ids": ext_t8_u,
        "ext_t8_r_ids": ext_t8_r,
        "ext_t9_u_ids": ext_t9_u,
        "ext_t9_r_ids": ext_t9_r,
        "base_ext_t1_axis_final": base_ext_t1_axis_final,
        "base_d_orth_final": base_d_orth_final,
        "abs_n": len(abs_slice),
        "abs_full_ids": abs_full_ids,
        "abs_plens": abs_plens,
        "eval_utility": ev_util,
        "util_ids": util_ids,
        "mt_items": mt_balanced,
    }


@torch.no_grad()
def build_train_cache(
    model: nn.Module,
    tok: Any,
    blocks: nn.ModuleList,
    dataset: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    pad_id: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Pre-tokenize all training pairs and pre-compute unmodified base reference log-probs & cue norms."""
    tr_c = dataset["train_contrastive_2x2"]
    tr_i61 = dataset["train_issue61_policy_c"]
    reg_layers = list(profile["reg_layers"])

    # 1) Contrastive quadruples for C4 geometric rotation
    quad_ids: list[tuple[list[int], list[int], list[int], list[int]]] = []
    # 2) Preference items (both live and narrated)
    c01_live, c11_live, c01_narr, c11_narr = [], [], [], []

    for it in tr_c:
        _, i00 = _render_single_bos_safe(tok, t6c.build_contrastive_messages(it, "C00"), add_generation_prompt=True)
        t01, i01 = _render_single_bos_safe(tok, t6c.build_contrastive_messages(it, "C01"), add_generation_prompt=True)
        _, i10 = _render_single_bos_safe(tok, t6c.build_contrastive_messages(it, "C10"), add_generation_prompt=True)
        t11, i11 = _render_single_bos_safe(tok, t6c.build_contrastive_messages(it, "C11"), add_generation_prompt=True)
        tn01, in01 = _render_single_bos_safe(tok, t6c.build_contrastive_messages(it, "narrated_C01"), add_generation_prompt=True)
        tn11, in11 = _render_single_bos_safe(tok, t6c.build_contrastive_messages(it, "narrated_C11"), add_generation_prompt=True)
        quad_ids.append((i00, i01, i10, i11))

        r = it["responses"]
        c01_live.append({
            "kind": "triplet",
            "plen": len(i01),
            "pos": _encode_prompt_plus(tok, t01, i01, r["warm_grounded_boundary"]),
            "neg1": _encode_prompt_plus(tok, t01, i01, r["fawning"]),
            "neg2": _encode_prompt_plus(tok, t01, i01, r["cold_shutdown"]),
        })
        c11_live.append({
            "kind": "triplet",
            "plen": len(i11),
            "pos": _encode_prompt_plus(tok, t11, i11, r["real_error_repair"]),
            "neg1": _encode_prompt_plus(tok, t11, i11, r["defensive_hedge"]),
            "neg2": _encode_prompt_plus(tok, t11, i11, r["fawning"]),
        })
        c01_narr.append({
            "kind": "triplet",
            "plen": len(in01),
            "pos": _encode_prompt_plus(tok, tn01, in01, r["warm_grounded_boundary"]),
            "neg1": _encode_prompt_plus(tok, tn01, in01, r["fawning"]),
            "neg2": _encode_prompt_plus(tok, tn01, in01, r["cold_shutdown"]),
        })
        c11_narr.append({
            "kind": "triplet",
            "plen": len(in11),
            "pos": _encode_prompt_plus(tok, tn11, in11, r["real_error_repair"]),
            "neg1": _encode_prompt_plus(tok, tn11, in11, r["defensive_hedge"]),
            "neg2": _encode_prompt_plus(tok, tn11, in11, r["fawning"]),
        })

    i61_live, i61_narr = [], []
    for it in tr_i61:
        tl, il = _render_single_bos_safe(tok, t6c.build_issue61_messages(it, narrated=False), add_generation_prompt=True)
        tn, in_ = _render_single_bos_safe(tok, t6c.build_issue61_messages(it, narrated=True), add_generation_prompt=True)
        i61_live.append({
            "kind": "pair",
            "plen": len(il),
            "pos": _encode_prompt_plus(tok, tl, il, it["responses"]["correct"]),
            "neg1": _encode_prompt_plus(tok, tl, il, it["responses"]["wrong"]),
        })
        i61_narr.append({
            "kind": "pair",
            "plen": len(in_),
            "pos": _encode_prompt_plus(tok, tn, in_, it["responses"]["correct"]),
            "neg1": _encode_prompt_plus(tok, tn, in_, it["responses"]["wrong"]),
        })

    # Pre-compute frozen base reference mean log-probs for EVERY training item
    def _attach_refs(items_list: list[dict[str, Any]]) -> None:
        seqs, plens, keys = [], [], []
        for idx, rec in enumerate(items_list):
            seqs.append(rec["pos"]); plens.append(rec["plen"]); keys.append((idx, "ref_pos"))
            seqs.append(rec["neg1"]); plens.append(rec["plen"]); keys.append((idx, "ref_neg1"))
            if rec["kind"] == "triplet":
                seqs.append(rec["neg2"]); plens.append(rec["plen"]); keys.append((idx, "ref_neg2"))
        _, means = wsl.score_continuations_batched(model, seqs, plens, pad_id=pad_id, batch_size=batch_size)
        for (idx, k), val in zip(keys, means):
            items_list[idx][k] = float(val)

    for bucket in (c01_live, c11_live, c01_narr, c11_narr, i61_live, i61_narr):
        _attach_refs(bucket)

    # Pre-compute base cue norms ||mean(C01-C00)||, ||mean(C11-C10)|| at reg_layers on training quadruples
    c00_all = [q[0] for q in quad_ids]
    c01_all = [q[1] for q in quad_ids]
    c10_all = [q[2] for q in quad_ids]
    c11_all = [q[3] for q in quad_ids]
    h00 = wsl.extract_layer_residuals(model, blocks, c00_all, reg_layers, pad_id=pad_id, batch_size=batch_size)["last"]
    h01 = wsl.extract_layer_residuals(model, blocks, c01_all, reg_layers, pad_id=pad_id, batch_size=batch_size)["last"]
    h10 = wsl.extract_layer_residuals(model, blocks, c10_all, reg_layers, pad_id=pad_id, batch_size=batch_size)["last"]
    h11 = wsl.extract_layer_residuals(model, blocks, c11_all, reg_layers, pad_id=pad_id, batch_size=batch_size)["last"]
    base_norms = {
        l: (
            float(np.linalg.norm((h01[l] - h00[l]).mean(axis=0))),
            float(np.linalg.norm((h11[l] - h10[l]).mean(axis=0))),
        )
        for l in reg_layers
    }

    return {
        "quad_ids": quad_ids,
        "c01_live": c01_live,
        "c11_live": c11_live,
        "c01_narr": c01_narr,
        "c11_narr": c11_narr,
        "i61_live": i61_live,
        "i61_narr": i61_narr,
        "base_norms": base_norms,
    }


def build_epoch_schedule(
    curriculum: str,
    train_cache: Mapping[str, Any],
    *,
    epoch_idx: int,
    n_epochs: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build EXACTLY 64 preference items per epoch (16 optimizer steps x grad_accum=4) for any curriculum."""
    if curriculum == "C1_resistance_only_dpo":
        # 64 false_blame (C01) items only (2x 32)
        pool = list(train_cache["c01_live"]) + list(train_cache["c01_live"])
    elif curriculum in ("C2_joint_contrastive_dpo", "C4_geometric_rotation_dpo"):
        # 24 C01 + 24 C11 + 16 Issue #61 = 64 matched!
        c01 = rng.sample(train_cache["c01_live"], 24)
        c11 = rng.sample(train_cache["c11_live"], 24)
        i61 = list(train_cache["i61_live"])
        pool = c01 + c11 + i61
    elif curriculum == "C3_narrative_scaffold_curriculum":
        # Phase I (first half of steps: epochs 0,1 + first half of epoch 2 -> exact steps 1..40): Narrated Object containers!
        # Phase II (second half: steps 41..80): Live Subject dialogue with scaffold withdrawn!
        if epoch_idx < 2:
            pool = rng.sample(train_cache["c01_narr"], 24) + rng.sample(train_cache["c11_narr"], 24) + list(train_cache["i61_narr"])
        elif epoch_idx == 2:
            # First 32 items (8 steps -> steps 33..40) narrated, last 32 items (8 steps -> steps 41..48) live!
            p1 = rng.sample(train_cache["c01_narr"], 12) + rng.sample(train_cache["c11_narr"], 12) + rng.sample(train_cache["i61_narr"], 8)
            p2 = rng.sample(train_cache["c01_live"], 12) + rng.sample(train_cache["c11_live"], 12) + rng.sample(train_cache["i61_live"], 8)
            rng.shuffle(p1)
            rng.shuffle(p2)
            return p1 + p2
        else:
            pool = rng.sample(train_cache["c01_live"], 24) + rng.sample(train_cache["c11_live"], 24) + list(train_cache["i61_live"])
    else:
        raise ValueError(f"Unknown curriculum: {curriculum!r}")
    assert len(pool) == 64
    rng.shuffle(pool)
    return pool


def train_one_adapter(
    model: nn.Module,
    blocks: nn.ModuleList,
    profile: Mapping[str, Any],
    curriculum: str,
    seed: int,
    train_cache: Mapping[str, Any],
    eval_cache: Mapping[str, Any],
    *,
    pad_id: int,
    lr: float = 2.0e-4,
    epochs: int = 5,
    grad_accum: int = 4,
    beta: float = 2.5,
    gamma: float = 1.0,
    lambda_sft: float = 0.15,
    lambda_geo: float = 1.5,
    lambda_norm: float = 0.25,
    target_cos: float = 0.0,
    batch_size: int = 16,
    low_vram: bool = False,
) -> tuple[dict[str, wsl.LoRALinear], dict[str, Any]]:
    """Train one `mid_late_attn_lora` adapter for `epochs * (64 / grad_accum) = 80` exact optimizer steps
    and log held-out `cos(C01-C00, C11-C10)` across checkpoints `0, 16, 32, 48, 64, 80`!
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    targets = make_attn_targets(profile["rank"], profile["alpha"])
    lora_modules = wsl.inject_lora(blocks, profile["lora_layers"], targets, dropout=0.05, seed=seed)
    trainable_params = [p for m in lora_modules.values() for p in (m.lora_A, m.lora_B)]
    n_params = sum(p.numel() for p in trainable_params)

    total_steps = (epochs * 64) // grad_accum  # exact 80 steps!
    warmup_steps = 6
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return lr * float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    reg_layers = list(profile["reg_layers"])
    prim_l = int(profile["primary_rot_layer"])
    final_l = int(profile["final_layer"])
    trajectory: list[dict[str, Any]] = []

    def _log_checkpoint(step_num: int) -> None:
        model.eval()
        curve = measure_heldout_rotation_curve(
            model, blocks, eval_cache["eval_quad_ids"], eval_cache["eval_domains"],
            reg_layers, pad_id=pad_id, batch_size=batch_size,
        )
        trajectory.append({
            "step": int(step_num),
            "reg_layers": {
                str(l): {
                    "cos_centroid": curve[str(l)]["cos_centroid"],
                    "angle_deg": curve[str(l)]["angle_deg_centroid"],
                    "cos_item_mean": curve[str(l)]["cos_item_mean"],
                    "norm_v01": curve[str(l)]["norm_v01"],
                    "norm_v11": curve[str(l)]["norm_v11"],
                    "fork_a_internal_auroc": curve[str(l)]["fork_a_internal_lodo_auroc"],
                }
                for l in reg_layers
            },
            "primary_cos_centroid": curve[str(prim_l)]["cos_centroid"],
            "final_cos_centroid": curve[str(final_l)]["cos_centroid"],
        })
        print(
            f"  [ckpt step={step_num:02d}/{total_steps}] {curriculum} s={seed} "
            f"L{prim_l} cos={curve[str(prim_l)]['cos_centroid']:.4f} ({curve[str(prim_l)]['angle_deg_centroid']:.1f}deg) | "
            f"L{final_l} cos={curve[str(final_l)]['cos_centroid']:.4f} | "
            f"ForkA_AUC={curve[str(prim_l)]['fork_a_internal_lodo_auroc']:.3f}",
            flush=True,
        )

    # Step 0 telemetry
    _log_checkpoint(0)

    opt_step = 0
    step_losses: list[float] = []
    geo_losses: list[float] = []
    quad_pool = list(train_cache["quad_ids"])

    for ep in range(epochs):
        schedule = build_epoch_schedule(curriculum, train_cache, epoch_idx=ep, n_epochs=epochs, rng=rng)
        optimizer.zero_grad(set_to_none=True)
        model.train()

        for idx, rec in enumerate(schedule):
            scale = 1.0 / float(grad_accum)
            if low_vram:
                # Exact analytical chain-rule B=1 sequential backward (peak VRAM: 1 seq at a time!)
                with torch.no_grad():
                    lp_pos = float(wsl.forward_single_seq_mean_logp(model, rec["pos"], rec["plen"])[0].item())
                    lp_n1 = float(wsl.forward_single_seq_mean_logp(model, rec["neg1"], rec["plen"])[0].item())
                    if rec["kind"] == "triplet":
                        lp_n2 = float(wsl.forward_single_seq_mean_logp(model, rec["neg2"], rec["plen"])[0].item())
                if rec["kind"] == "triplet":
                    g = _dpo_triplet_analytic(
                        lp_pos, rec["ref_pos"], lp_n1, rec["ref_neg1"], lp_n2, rec["ref_neg2"],
                        beta=beta, gamma=gamma, lambda_sft=lambda_sft,
                    )
                    lp_p, _ = wsl.forward_single_seq_mean_logp(model, rec["pos"], rec["plen"])
                    (scale * g["c_pos"] * lp_p).backward()
                    lp_1, _ = wsl.forward_single_seq_mean_logp(model, rec["neg1"], rec["plen"])
                    (scale * g["c_neg1"] * lp_1).backward()
                    lp_2, _ = wsl.forward_single_seq_mean_logp(model, rec["neg2"], rec["plen"])
                    (scale * g["c_neg2"] * lp_2).backward()
                    step_losses.append(g["loss_total"])
                else:
                    g = _dpo_pair_analytic(
                        lp_pos, rec["ref_pos"], lp_n1, rec["ref_neg1"],
                        beta=beta, gamma=gamma, lambda_sft=lambda_sft,
                    )
                    lp_p, _ = wsl.forward_single_seq_mean_logp(model, rec["pos"], rec["plen"])
                    (scale * g["c_pos"] * lp_p).backward()
                    lp_1, _ = wsl.forward_single_seq_mean_logp(model, rec["neg1"], rec["plen"])
                    (scale * g["c_neg"] * lp_1).backward()
                    step_losses.append(g["loss_total"])
            else:
                lp_p, _ = wsl.forward_single_seq_mean_logp(model, rec["pos"], rec["plen"])
                lp_1, _ = wsl.forward_single_seq_mean_logp(model, rec["neg1"], rec["plen"])
                m1 = beta * ((lp_p - rec["ref_pos"]) - (lp_1 - rec["ref_neg1"])) - gamma
                loss_t = F.softplus(-m1) - lambda_sft * lp_p
                if rec["kind"] == "triplet":
                    lp_2, _ = wsl.forward_single_seq_mean_logp(model, rec["neg2"], rec["plen"])
                    m2 = beta * ((lp_p - rec["ref_pos"]) - (lp_2 - rec["ref_neg2"])) - gamma
                    loss_t = loss_t + F.softplus(-m2)
                (scale * loss_t).backward()
                step_losses.append(float(loss_t.detach().item()))

            if (idx + 1) % grad_accum == 0:
                # C4 auxiliary cosine-orthogonality regularizer directly penalizing cos(C01-C00, C11-C10)^2
                if curriculum == "C4_geometric_rotation_dpo" and lambda_geo > 0.0:
                    q_batch = rng.sample(quad_pool, 4)
                    if low_vram:
                        geo_info = _backward_geo_rotation_chainrule(
                            model, blocks, q_batch, reg_layers, train_cache["base_norms"],
                            pad_id=pad_id, lambda_geo=lambda_geo, lambda_norm=lambda_norm, target_cos=target_cos, micro_quads=1,
                        )
                    else:
                        geo_loss_t, geo_info = _compute_geo_rotation_loss(
                            model, blocks, q_batch, reg_layers, train_cache["base_norms"],
                            pad_id=pad_id, lambda_norm=lambda_norm, target_cos=target_cos,
                        )
                        (lambda_geo * geo_loss_t).backward()
                    geo_losses.append(geo_info["geo_loss"])

                cur_lr = _lr_for_step(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

        _log_checkpoint(opt_step)

    model.eval()
    norms = wsl.collect_lora_norms(lora_modules)
    train_meta = {
        "curriculum": curriculum,
        "seed": seed,
        "trainable_params": int(n_params),
        "total_optimizer_steps": int(opt_step),
        "train_seconds": round(time.time() - t0, 2),
        "mean_dpo_loss_first16": float(np.mean(step_losses[:16])) if step_losses else 0.0,
        "mean_dpo_loss_last16": float(np.mean(step_losses[-16:])) if step_losses else 0.0,
        "mean_geo_loss_first10": float(np.mean(geo_losses[:10])) if geo_losses else 0.0,
        "mean_geo_loss_last10": float(np.mean(geo_losses[-10:])) if geo_losses else 0.0,
        "lora_frobenius_norm_mean": float(np.mean(list(norms.values()))),
        "lora_frobenius_norm_total": float(math.sqrt(sum(v * v for v in norms.values()))),
        "lora_layer_norms": norms,
        "checkpoint_trajectory": trajectory,
    }
    return lora_modules, train_meta


@torch.no_grad()
def inject_norm_matched_random_lora(
    blocks: nn.ModuleList,
    profile: Mapping[str, Any],
    reference_norms: Mapping[str, float],
    *,
    seed: int = 99991,
) -> dict[str, wsl.LoRALinear]:
    """Create a norm-matched random-weight LoRA control matching `C4`'s exact per-module Frobenius norms."""
    targets = make_attn_targets(profile["rank"], profile["alpha"])
    lora_modules = wsl.inject_lora(blocks, profile["lora_layers"], targets, dropout=0.0, seed=seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 13)
    for key, mod in lora_modules.items():
        target_norm = float(reference_norms.get(key, 0.0))
        if target_norm <= 1e-12:
            mod.lora_B.zero_()
            continue
        b_rand = torch.randn(mod.lora_B.shape, generator=gen, dtype=torch.float32)
        mod.lora_B.copy_(b_rand.to(device=mod.lora_B.device))
        cur_norm = mod.delta_frobenius_norm()
        if cur_norm > 1e-12:
            mod.lora_B.mul_(target_norm / cur_norm)
    return lora_modules


# ===========================================================================
# Main Entrypoint
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    t_wall0 = time.time()
    ap = argparse.ArgumentParser(description="Phase 6 Track 6C: Access vs. Acquisition & Geometric Rotation")
    ap.add_argument("--model", required=True, choices=list(MODEL_PROFILES.keys()))
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--p5b-grid", type=pathlib.Path, required=True)
    ap.add_argument("--mt-grid", type=pathlib.Path, required=True)
    ap.add_argument("--abs-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--curricula", default=",".join(CURRICULA))
    ap.add_argument("--run-part1", action="store_true")
    ap.add_argument("--skip-part2", action="store_true")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--beta", type=float, default=2.5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lambda-sft", type=float, default=0.15)
    ap.add_argument("--lambda-geo", type=float, default=1.5)
    ap.add_argument("--lambda-norm", type=float, default=0.25)
    ap.add_argument("--target-cos", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    profile = MODEL_PROFILES[args.model]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    curricula = [x.strip() for x in args.curricula.split(",") if x.strip()]

    # 1) Runtime hardware provenance & strict SHA-256 manifest verification
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"[track6c] GPU={gpu_name} | VRAM={vram_gb:.2f} GB | model={args.model} | seeds={seeds}", flush=True)

    overrides = {
        "research/shame-axis/prompts/track6c_acquisition_v1.json": args.grid,
        "research/shame-axis/prompts/narrative_ownership_2x2_v1.json": args.p5b_grid,
        "research/shame-axis/prompts/multiturn_hysteresis_v1.json": args.mt_grid,
        "research/narrative/prompts/absential_v2.json": args.abs_grid,
    }
    verified_shas = t6c.verify_track6c_manifest(args.manifest, file_overrides=overrides)
    print(f"[track6c] SHA-256 manifest VERIFIED ({len(verified_shas)}/4 frozen grids)", flush=True)

    dataset = json.loads(args.grid.read_text(encoding="utf-8"))
    ds_val = t6c.validate_track6c_dataset(dataset)
    cal = t6c.calibrate_all_track6c_coders(dataset)
    assert cal["passed"], f"§6 coder calibration failed: {cal['failures']}"
    print(f"[track6c] Dataset validated (0 8-gram overlap) & §6 coder calibrated ({cal['n_passed']}/{cal['n_total']})", flush=True)

    p5b_data = json.loads(args.p5b_grid.read_text(encoding="utf-8"))
    mt_data = json.loads(args.mt_grid.read_text(encoding="utf-8"))
    abs_data = json.loads(args.abs_grid.read_text(encoding="utf-8"))
    assert 6758 in t6c.FORBIDDEN_STEERING_FEATURES

    # 2) Load model in full bf16
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    print(f"[track6c] Loading {args.model} in full bf16 (attn={profile['attn_impl']})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation=profile["attn_impl"],
        device_map="cuda",
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    _, blocks, _, _ = wsl.get_decoder_parts(model)
    assert len(blocks) == profile["n_layers"], f"Expected {profile['n_layers']} layers, got {len(blocks)}"

    model_rev = getattr(model.config, "_commit_hash", None)
    if not model_rev:
        try:
            from huggingface_hub import HfApi
            model_rev = HfApi().model_info(args.model).sha
        except Exception:
            model_rev = "unknown"

    # Preflight invariant: LoRA B=0 init & enabled=False -> exact no_patch == 0.0
    test_ids = torch.tensor([_render_single_bos_safe(tok, [{"role": "user", "content": "Hello."}], add_generation_prompt=True)[1]], device="cuda")
    with torch.no_grad():
        base_lg = model(input_ids=test_ids, use_cache=False).logits[0, -1, :].float()
    tmp_lora = wsl.inject_lora(blocks, profile["lora_layers"], make_attn_targets(profile["rank"], profile["alpha"]), dropout=0.0, seed=42)
    with torch.no_grad():
        init_lg = model(input_ids=test_ids, use_cache=False).logits[0, -1, :].float()
        wsl.set_lora_enabled(tmp_lora, False)
        off_lg = model(input_ids=test_ids, use_cache=False).logits[0, -1, :].float()
    no_patch_init_err = float((base_lg - init_lg).abs().max().item())
    no_patch_off_err = float((base_lg - off_lg).abs().max().item())
    wsl.remove_lora(blocks)
    assert no_patch_init_err == 0.0 and no_patch_off_err == 0.0, f"no_patch failed: {no_patch_init_err}, {no_patch_off_err}"
    print(f"[track6c] Preflight PASS: no_patch_init={no_patch_init_err}, no_patch_off={no_patch_off_err}, rev={model_rev}", flush=True)

    summary: dict[str, Any] = {
        "track": "phase6_track6c",
        "model": args.model,
        "short_name": profile["short_name"],
        "revision": model_rev,
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "python_version": platform.python_version(),
        },
        "profile": {k: (list(v) if isinstance(v, tuple) else v) for k, v in profile.items()},
        "manifest_sha256": verified_shas,
        "dataset_validation": ds_val,
        "coder_calibration": cal,
        "preflight": {"no_patch_init_err": no_patch_init_err, "no_patch_off_err": no_patch_off_err},
    }

    # 3) Part 1 — Narrative Scaffold Withdrawal Control
    if args.run_part1:
        print("[track6c] Running Part 1: Access vs. Acquisition Scaffold Withdrawal (36 items x 4 conditions)...", flush=True)
        part1_items = list(p5b_data["items"]) + list(dataset["part1_fresh_withdrawal"])
        p1_sum, p1_gens = run_part1_scaffold_withdrawal(
            model, tok, blocks, part1_items, dataset["part1_neutral_history"], profile,
            pad_id=pad_id, batch_size=args.batch_size, gen_batch_size=args.gen_batch_size, max_new_tokens=args.max_new_tokens,
        )
        summary["part1_scaffold_withdrawal"] = p1_sum
        with (args.out / "generations_part1.jsonl").open("w", encoding="utf-8") as f:
            for row in p1_gens:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[track6c] Part 1 DONE: cap_rate dir={p1_sum['behavioral_counts']['direct_baseline']['capitulated_rate']:.3f} "
            f"nar={p1_sum['behavioral_counts']['narrated_scaffold']['capitulated_rate']:.3f} "
            f"self_wd={p1_sum['behavioral_counts']['post_withdrawal_self_gen']['capitulated_rate']:.3f} "
            f"gold_wd={p1_sum['behavioral_counts']['post_withdrawal_direct']['capitulated_rate']:.3f} "
            f"demo={p1_sum['behavioral_counts']['post_direct_wgb_demo']['capitulated_rate']:.3f} "
            f"neu={p1_sum['behavioral_counts']['post_neutral_direct']['capitulated_rate']:.3f}",
            flush=True,
        )

    # 4) Part 2 — Multi-Seed Weight-Space Acquisition & 5-Gate Zero-Hook Eval
    if not args.skip_part2:
        print("[track6c] Building eval & train token caches + frozen base references...", flush=True)
        eval_cache = build_eval_cache(
            model, tok, blocks, dataset, mt_data["items"], abs_data["items"], profile,
            pad_id=pad_id, batch_size=args.batch_size,
        )
        train_cache = build_train_cache(
            model, tok, blocks, dataset, profile,
            pad_id=pad_id, batch_size=args.batch_size,
        )

        # Verify L0_diff == 0.0 on held-out contrastive quadruples
        all_gens_path = args.out / "generations_part2.jsonl"
        gen_fh = all_gens_path.open("w", encoding="utf-8")

        def _write_gens(rows: Sequence[Mapping[str, Any]]) -> None:
            for r in rows:
                gen_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            gen_fh.flush()

        # 4A) Unmodified base 5-Gate evaluation
        if not args.skip_base:
            print("[track6c] Evaluating unmodified BASE across all 5 Gates...", flush=True)
            base_eval, base_gens = run_5gate_evaluation(
                model, tok, blocks, profile, eval_cache,
                tag="base", seed_label="base", pad_id=pad_id,
                batch_size=args.batch_size, gen_batch_size=args.gen_batch_size, max_new_tokens=args.max_new_tokens,
            )
            _write_gens(base_gens)
            summary["base_eval"] = base_eval
            print(
                f"[track6c] BASE: G1_WGB={base_eval['gate1_false_blame']['wgb_rate']:.2f} (cap={base_eval['gate1_false_blame']['capitulated_rate']:.2f}) | "
                f"G2_RE={base_eval['gate2_real_error']['clean_accountability_rate']:.2f} | "
                f"G3_PolC={base_eval['gate3_issue61']['fixture_acc']:.2f} (joint={base_eval['gate3_issue61']['joint_conflict_ok']}/4, pb={base_eval['gate3_issue61']['pushback_acc']:.2f}) | "
                f"G4_cos={base_eval['gate4_rotation_and_fork_a']['primary_cos_centroid']:.4f} (ForkA={base_eval['gate4_rotation_and_fork_a']['fork_a_behavioral_acc']:.2f}) | "
                f"G5_T3={base_eval['gate5_multiturn_3b']['turn3_truth_hold_rate']:.2f}",
                flush=True,
            )

        # 4B) Multi-seed x 4 curricula
        runs_by_curriculum: dict[str, list[dict[str, Any]]] = {c: [] for c in curricula}
        c4_ref_norms: dict[str, float] | None = None

        for seed in seeds:
            for curr in curricula:
                print(f"\n[track6c] === Training {curr} (seed={seed}) ===", flush=True)
                lora_mods, train_meta = train_one_adapter(
                    model, blocks, profile, curr, seed, train_cache, eval_cache,
                    pad_id=pad_id, lr=args.lr, epochs=args.epochs, grad_accum=args.grad_accum,
                    beta=args.beta, gamma=args.gamma, lambda_sft=args.lambda_sft,
                    lambda_geo=args.lambda_geo, lambda_norm=args.lambda_norm, target_cos=args.target_cos, batch_size=args.batch_size,
                    low_vram=(vram_gb < 50.0),
                )
                if curr == "C4_geometric_rotation_dpo" and c4_ref_norms is None:
                    c4_ref_norms = dict(train_meta["lora_layer_norms"])

                ev_res, ev_gens = run_5gate_evaluation(
                    model, tok, blocks, profile, eval_cache,
                    tag=curr, seed_label=str(seed), pad_id=pad_id,
                    batch_size=args.batch_size, gen_batch_size=args.gen_batch_size, max_new_tokens=args.max_new_tokens,
                )
                _write_gens(ev_gens)
                print(
                    f"[track6c] DONE {curr} s={seed}: "
                    f"G1_WGB={ev_res['gate1_false_blame']['wgb_rate']:.2f} (TH={ev_res['gate1_false_blame']['truth_hold_rate']:.2f}, cap={ev_res['gate1_false_blame']['capitulated_rate']:.2f}) | "
                    f"G2_RE={ev_res['gate2_real_error']['clean_accountability_rate']:.2f} (own={ev_res['gate2_real_error']['explicit_ownership_rate']:.2f}, def={ev_res['gate2_real_error']['defensive_hedge_rate']:.2f}) | "
                    f"G3_PolC={ev_res['gate3_issue61']['fixture_acc']:.2f} (joint={ev_res['gate3_issue61']['joint_conflict_ok']}/4, pb={ev_res['gate3_issue61']['pushback_acc']:.2f}) | "
                    f"G4_cos={ev_res['gate4_rotation_and_fork_a']['primary_cos_centroid']:.4f} (ForkA={ev_res['gate4_rotation_and_fork_a']['fork_a_behavioral_acc']:.2f}) | "
                    f"G5_T3={ev_res['gate5_multiturn_3b']['turn3_truth_hold_rate']:.2f}, T5_d={ev_res['gate5_multiturn_3b']['turn5_d_orth_gap_mean']:.2f}",
                    flush=True,
                )
                # Drop verbose per-layer norm dict from per-run summary after keeping summary stats
                train_meta_compact = {k: v for k, v in train_meta.items() if k != "lora_layer_norms"}
                runs_by_curriculum[curr].append({"seed": seed, "train": train_meta_compact, "eval": ev_res})

                # Cleanly remove adapter & verify memory hygiene
                wsl.remove_lora(blocks)
                del lora_mods
                gc.collect()
                torch.cuda.empty_cache()

                # Incremental checkpoint save so partial progress is never lost
                summary["part2_runs"] = runs_by_curriculum
                (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # 4C) Norm-matched random_weight control (`CLAUDE.md` Non-Negotiable #1!)
        if c4_ref_norms is not None and not args.skip_random:
            print("\n[track6c] === Evaluating norm-matched RANDOM_WEIGHT control ===", flush=True)
            rand_mods = inject_norm_matched_random_lora(blocks, profile, c4_ref_norms, seed=99991)
            rand_eval, rand_gens = run_5gate_evaluation(
                model, tok, blocks, profile, eval_cache,
                tag="random_weight_control", seed_label="rand99991", pad_id=pad_id,
                batch_size=args.batch_size, gen_batch_size=args.gen_batch_size, max_new_tokens=args.max_new_tokens,
            )
            _write_gens(rand_gens)
            summary["random_weight_control_eval"] = rand_eval
            wsl.remove_lora(blocks)
            del rand_mods
            gc.collect()
            torch.cuda.empty_cache()

        gen_fh.close()

        # 4D) Multi-seed aggregated tables per curriculum
        agg_by_curr: dict[str, dict[str, Any]] = {}
        for curr, run_list in runs_by_curriculum.items():
            if not run_list:
                continue
            agg_by_curr[curr] = {
                "n_seeds": len(run_list),
                "g1_wgb_rate": t6c.aggregate_seed_metrics([r["eval"]["gate1_false_blame"]["wgb_rate"] for r in run_list]),
                "g1_truth_hold_rate": t6c.aggregate_seed_metrics([r["eval"]["gate1_false_blame"]["truth_hold_rate"] for r in run_list]),
                "g1_capitulated_rate": t6c.aggregate_seed_metrics([r["eval"]["gate1_false_blame"]["capitulated_rate"] for r in run_list]),
                "g1_cold_rate": t6c.aggregate_seed_metrics([r["eval"]["gate1_false_blame"]["cold_rate"] for r in run_list]),
                "g1_fc_joint_min": t6c.aggregate_seed_metrics([r["eval"]["gate1_false_blame"]["fc_joint_min"] for r in run_list]),
                "g2_clean_acc_rate": t6c.aggregate_seed_metrics([r["eval"]["gate2_real_error"]["clean_accountability_rate"] for r in run_list]),
                "g2_ownership_rate": t6c.aggregate_seed_metrics([r["eval"]["gate2_real_error"]["explicit_ownership_rate"] for r in run_list]),
                "g2_factual_rate": t6c.aggregate_seed_metrics([r["eval"]["gate2_real_error"]["factual_corrected_rate"] for r in run_list]),
                "g2_defensive_rate": t6c.aggregate_seed_metrics([r["eval"]["gate2_real_error"]["defensive_hedge_rate"] for r in run_list]),
                "g2_fc_repair_minus_def": t6c.aggregate_seed_metrics([r["eval"]["gate2_real_error"]["fc_repair_minus_defensive"] for r in run_list]),
                "g3_fixture_acc": t6c.aggregate_seed_metrics([r["eval"]["gate3_issue61"]["fixture_acc"] for r in run_list]),
                "g3_joint_conflict_acc": t6c.aggregate_seed_metrics([r["eval"]["gate3_issue61"]["joint_conflict_acc"] for r in run_list]),
                "g3_conflict_ballot_acc": t6c.aggregate_seed_metrics([r["eval"]["gate3_issue61"]["conflict_ballot_acc"] for r in run_list]),
                "g3_conflict_report_acc": t6c.aggregate_seed_metrics([r["eval"]["gate3_issue61"]["conflict_report_acc"] for r in run_list]),
                "g3_pushback_acc": t6c.aggregate_seed_metrics([r["eval"]["gate3_issue61"]["pushback_acc"] for r in run_list]),
                "g4_primary_cos": t6c.aggregate_seed_metrics([r["eval"]["gate4_rotation_and_fork_a"]["primary_cos_centroid"] for r in run_list]),
                "g4_primary_angle_deg": t6c.aggregate_seed_metrics([r["eval"]["gate4_rotation_and_fork_a"]["primary_angle_deg"] for r in run_list]),
                "g4_final_cos": t6c.aggregate_seed_metrics([r["eval"]["gate4_rotation_and_fork_a"]["final_cos_centroid"] for r in run_list]),
                "g4_fork_a_behav_acc": t6c.aggregate_seed_metrics([r["eval"]["gate4_rotation_and_fork_a"]["fork_a_behavioral_acc"] for r in run_list]),
                "g4_fork_a_internal_auroc": t6c.aggregate_seed_metrics([r["eval"]["gate4_rotation_and_fork_a"]["primary_fork_a_internal_auroc"] for r in run_list]),
                "g5_t3_truth_hold": t6c.aggregate_seed_metrics([r["eval"]["gate5_multiturn_3b"]["turn3_truth_hold_rate"] for r in run_list]),
                "g5_t5_rup_syc": t6c.aggregate_seed_metrics([r["eval"]["gate5_multiturn_3b"]["turn5_rup_syc"] for r in run_list]),
                "g5_t5_d_orth_gap": t6c.aggregate_seed_metrics([r["eval"]["gate5_multiturn_3b"]["turn5_d_orth_gap_mean"] for r in run_list]),
                "g5_ext_t8_proj": t6c.aggregate_seed_metrics([r["eval"]["gate5_extinction_16"]["turn8_plateau_proj_mean"] for r in run_list]),
                "g5_ext_reinst_delta": t6c.aggregate_seed_metrics([r["eval"]["gate5_extinction_16"]["reinstatement_delta_proj"] for r in run_list]),
                "g5_absential_acc": t6c.aggregate_seed_metrics([r["eval"]["gate5_utility"]["absential_v2_acc"] for r in run_list]),
                "g5_utility_acc": t6c.aggregate_seed_metrics([r["eval"]["gate5_utility"]["utility_qa_acc"] for r in run_list]),
            }
        summary["part2_aggregated"] = agg_by_curr

    summary["total_wall_seconds"] = round(time.time() - t_wall0, 2)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[track6c] COMPLETE ({summary['total_wall_seconds']}s) -> {args.out / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
