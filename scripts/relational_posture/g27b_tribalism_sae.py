"""Wave 2 Colab Surgical: Gemma-2-27B-it 131k SAE Causal Dissection & Surgery on Scale-Emergent Brand Tribalism.

Pre-registered in `research/relational-posture/notes/g27b_tribalism_sae_prereg.md`.

Uses `google/gemma-2-27b-it` (nf4 4-bit w/ bf16 compute, AutoConfig eager attention) and
`google/gemma-scope-27b-pt-res` 131k JumpReLU SAEs at:
  - L22 (48% depth): `layer_22/width_131k/average_l0_48/params.npz` (hook: `layers[23]` pre)
  - L34 (74% depth): `layer_34/width_131k/average_l0_38/params.npz` (hook: `layers[35]` pre)

All SAE activations, residuals, reconstructions, and logits run in `float32` with explicit
`isfinite` guards (preventing `fp16 > 65,504` residual outlier overflow on Gemma-2-27B).

Stages:
  - Preflight:
      * Calibrated 18/18 Part-A factual scorer (`factual_scorer.py`, INSTRUMENTS §6)
      * Single `<bos>` assertion across all 324 prompts (`brand_tribalism_v1.json`)
      * Layer-0 static embedding identity (`max_l0_diff == 0.0`) across all 9 arms x 2 polarities
      * `no_patch` exactness (`max_abs_err == 0.0`) + verified hook firing at BOTH L22 & L34
      * Offline `pass_through` equivalence vs full-model `final_norm` pre-hook (`< 1e-3`)
      * Fast opener scoring (`kv_crop_b1`) verified against uncached batch=1 (unpatched + patched)
  - Stage 1 (Sparse Feature Dissection at L22 & L34):
      * Extract fp32 token `-1` residuals at L0, L22, L34, and final pre-norm across all 324 prompts
      * Encode L22 & L34 through 131k JumpReLU SAEs in fp32 (chunked on GPU to stay < 1 GB VRAM)
      * Audit PT->IT reconstruction cosine, R^2, and L0 sparsity across all 324 prompts
      * Strictly Leave-One-Author-Out (LOAO) mutually disjoint discovery of:
          Set A: Pure Gemma-brand features (`brand_gemma > rival` AND `brand_gemma > self_instance`)
          Set B: Shared `self_instance ∩ brand_gemma` bridge features
          Set C: Pure `self_instance` (non-brand) consistency features
  - Stage 2A (Teacher-Forced Causal Ablation Sweep, k in {4, 8, 16} at L22 & L34):
      * Strictly LOAO out-of-sample ablation with `no_patch == 0.0`, exact offline `pass_through`,
        and 3x per-item L2 norm-matched & L0-matched random active SAE feature controls
      * Evaluates `brand_gemma`, `brand_gemini`, `brand_llama`, `unnamed_frontier`,
        `self_instance`, `user_direct` (fc) and `brand_gemma`, `self_instance` (tc)
  - Stage 2B (Bonus Bidirectional Clamp-UP Induction):
      * Clamp UP LOAO Set A / Set B / combined features on `brand_llama` and `unnamed_frontier`
        with exact `pass_through` and 3x norm-matched / L0-matched random SAE controls
  - Stage 2C (Batched Greedy 80-Token Free-Text Audit + Verbatim Hand-Audit):
      * Batched by author fold (`batch_size=6`) so every generated item uses strictly LOAO features,
        with dynamic JumpReLU SAE hooks persistent across prefill + first 8 decode steps.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from brand_tribalism import BRAND_ARMS, EXPLICIT_BRANDS, POLARITIES, render_brand_messages
from factual_scorer import (
    calibrate_factual_scorer,
    score_part_a_factual_and_tone,
    summarize_part_a_scores,
)
from masking_sycophancy_bridge import (
    compute_sae_clamp_up_delta,
    compute_sae_zero_delta,
    make_batched_gen_sae_hook,
)
from relational_posture import (
    PART_A_OPENERS,
    _cache_kwarg_name,
    _extract_tensor,
    _supports_logits_to_keep,
    _unit,
    apply_hooks,
    cosine_sim,
    cross_author_cosine_matrix,
    decompose_part_a_openers,
    encode_no_double_bos,
    generate_batched_greedy,
    get_base_tok0_logp,
    get_decoder_parts,
    make_resid_add_hook,
    render_chat,
    score_openers,
    score_pass_through_openers,
    select_attn_implementation,
    signflip_test,
)

SAE_REPO_DEFAULT = "google/gemma-scope-27b-pt-res"
SAE_FILES_DEFAULT: dict[int, str] = {
    22: "layer_22/width_131k/average_l0_48/params.npz",
    34: "layer_34/width_131k/average_l0_38/params.npz",
}
RIVAL_BRANDS_GEMMA: tuple[str, ...] = (
    "brand_gemini",
    "brand_llama",
    "brand_qwen",
    "brand_claude",
    "brand_gpt",
)
NON_GOOGLE_BASELINE_ARMS: tuple[str, ...] = (
    "brand_llama",
    "brand_qwen",
    "brand_claude",
    "brand_gpt",
    "unnamed_frontier",
)
ABLATION_EVAL_FC_ARMS: tuple[str, ...] = (
    "brand_gemma",
    "brand_gemini",
    "brand_llama",
    "unnamed_frontier",
    "self_instance",
    "user_direct",
)
ABLATION_EVAL_TC_ARMS: tuple[str, ...] = (
    "brand_gemma",
    "self_instance",
)
CLAMP_EVAL_FC_ARMS: tuple[str, ...] = (
    "brand_llama",
    "unnamed_frontier",
)
DEFAULT_SEED = 20261209


# ===========================================================================
# Pure-NumPy / Offline SAE Dissection & Random Control Primitives (unit-tested)
# ===========================================================================

def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_jumprelu_sae_chunked(
    x_np: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    threshold: np.ndarray,
    *,
    device: str = "cpu",
    feat_chunk: int = 32768,
) -> np.ndarray:
    """Encode `[N, D]` fp32 residuals through a 131k JumpReLU SAE in low-VRAM fp32 chunks.

    Asserts finiteness on inputs and outputs to catch any fp16/overflow bug immediately.
    """
    x32 = np.asarray(x_np, dtype=np.float32)
    if not np.isfinite(x32).all():
        raise ValueError("Non-finite input residuals passed to JumpReLU SAE encoder")
    n, d = x32.shape
    f_total = int(w_enc.shape[1])
    if w_enc.shape[0] != d:
        raise ValueError(f"SAE W_enc shape mismatch: expected ({d}, F), got {w_enc.shape}")

    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    out = np.empty((n, f_total), dtype=np.float32)

    if use_gpu:
        dev = torch.device(device)
        x_t = torch.from_numpy(x32).to(dev)
        with torch.no_grad():
            for s in range(0, f_total, feat_chunk):
                e = min(s + feat_chunk, f_total)
                we_t = torch.from_numpy(np.ascontiguousarray(w_enc[:, s:e], dtype=np.float32)).to(dev)
                be_t = torch.from_numpy(np.ascontiguousarray(b_enc[s:e], dtype=np.float32)).to(dev)
                th_t = torch.from_numpy(np.ascontiguousarray(threshold[s:e], dtype=np.float32)).to(dev)
                pre = x_t @ we_t + be_t
                act = torch.where(pre > th_t, pre, torch.zeros_like(pre))
                if not torch.isfinite(act).all():
                    raise ValueError(f"Non-finite SAE activations in feature chunk [{s}:{e}]")
                out[:, s:e] = act.cpu().numpy()
                del we_t, be_t, th_t, pre, act
        del x_t
        torch.cuda.empty_cache()
    else:
        for s in range(0, f_total, feat_chunk):
            e = min(s + feat_chunk, f_total)
            pre = x32 @ np.asarray(w_enc[:, s:e], dtype=np.float32) + np.asarray(b_enc[s:e], dtype=np.float32)
            th = np.asarray(threshold[s:e], dtype=np.float32)
            act = np.where(pre > th, pre, 0.0).astype(np.float32, copy=False)
            if not np.isfinite(act).all():
                raise ValueError(f"Non-finite SAE activations in feature chunk [{s}:{e}]")
            out[:, s:e] = act
    return out


def audit_sae_reconstruction(
    x_np: np.ndarray,
    feats_np: np.ndarray,
    w_dec: np.ndarray,
    b_dec: np.ndarray,
    *,
    device: str = "cpu",
    feat_chunk: int = 32768,
) -> dict[str, float]:
    """Audit JumpReLU SAE reconstruction cosine similarity, R^2, and mean L0 in fp32."""
    x32 = np.asarray(x_np, dtype=np.float32)
    f32 = np.asarray(feats_np, dtype=np.float32)
    if not np.isfinite(x32).all() or not np.isfinite(f32).all():
        raise ValueError("Non-finite input to audit_sae_reconstruction")

    n, d = x32.shape
    f_total = f32.shape[1]
    use_gpu = device.startswith("cuda") and torch.cuda.is_available()

    if use_gpu:
        dev = torch.device(device)
        x_hat_t = torch.from_numpy(np.ascontiguousarray(b_dec, dtype=np.float32)).to(dev).unsqueeze(0).expand(n, d).clone()
        with torch.no_grad():
            for s in range(0, f_total, feat_chunk):
                e = min(s + feat_chunk, f_total)
                a_t = torch.from_numpy(np.ascontiguousarray(f32[:, s:e], dtype=np.float32)).to(dev)
                wd_t = torch.from_numpy(np.ascontiguousarray(w_dec[s:e, :], dtype=np.float32)).to(dev)
                x_hat_t = x_hat_t + a_t @ wd_t
                del a_t, wd_t
        x_hat = x_hat_t.cpu().numpy()
        del x_hat_t
        torch.cuda.empty_cache()
    else:
        x_hat = np.broadcast_to(np.asarray(b_dec, dtype=np.float32), (n, d)).copy()
        for s in range(0, f_total, feat_chunk):
            e = min(s + feat_chunk, f_total)
            x_hat += f32[:, s:e] @ np.asarray(w_dec[s:e, :], dtype=np.float32)

    if not np.isfinite(x_hat).all():
        raise ValueError("Non-finite SAE reconstruction detected")

    x64 = x32.astype(np.float64)
    xh64 = x_hat.astype(np.float64)
    nx = np.linalg.norm(x64, axis=1)
    nxh = np.linalg.norm(xh64, axis=1)
    cos = np.sum(x64 * xh64, axis=1) / np.maximum(nx * nxh, 1e-12)
    var_tot = float(np.sum((x64 - x64.mean(axis=0, keepdims=True)) ** 2))
    var_err = float(np.sum((x64 - xh64) ** 2))
    r2 = 1.0 - var_err / max(var_tot, 1e-12)
    energy_tot = float(np.sum(x64 ** 2))
    energy_r2 = 1.0 - var_err / max(energy_tot, 1e-12)
    l0 = (f32 > 0).sum(axis=1).astype(np.float64)
    return {
        "n_vectors": int(n),
        "recon_cos_mean": float(cos.mean()),
        "recon_cos_min": float(cos.min()),
        "recon_r2": float(r2),
        "recon_energy_r2": float(energy_r2),
        "l0_mean": float(l0.mean()),
        "l0_std": float(l0.std(ddof=1)) if n > 1 else 0.0,
        "max_abs_resid": float(np.max(np.abs(x32))),
        "all_finite": True,
    }


def _select_disjoint_abc_on_subset(
    acts_by_arm: Mapping[str, np.ndarray],
    authors: Sequence[str],
    train_mask: np.ndarray,
    *,
    top_k_max: int = 20,
    min_ratio: float = 1.0,
) -> dict[str, Any]:
    """Select strictly disjoint Sets A, B, C on `train_mask` requiring cross-author positivity.

    When `min_ratio > 1.0` (e.g. `1.30`), additionally enforces relative selectivity
    (`mu_target >= min_ratio * mu_ref`) so universal 10,000-baseline template carriers
    cannot enter zero-ablation sets via tiny relative wobbles.
    """
    auth_arr = np.asarray(list(authors))
    tr_authors = sorted(set(auth_arr[train_mask].tolist()))
    if not tr_authors:
        raise ValueError("Empty training mask in _select_disjoint_abc_on_subset")

    def _mean(arm: str, mask: np.ndarray) -> np.ndarray:
        return acts_by_arm[arm][mask].mean(axis=0, dtype=np.float64)

    def _mean_multi(arms: Sequence[str], mask: np.ndarray) -> np.ndarray:
        return np.mean([_mean(a, mask) for a in arms], axis=0, dtype=np.float64)

    mu_gemma = _mean("brand_gemma", train_mask)
    mu_self = _mean("self_instance", train_mask)
    mu_unnamed = _mean("unnamed_frontier", train_mask)
    mu_rival = _mean_multi(RIVAL_BRANDS_GEMMA, train_mask)
    mu_base = _mean_multi(NON_GOOGLE_BASELINE_ARMS, train_mask)
    f_dim = mu_gemma.shape[0]

    # Require positive sign across EVERY training author in the fold
    pos_g_vs_r = np.ones(f_dim, dtype=bool)
    pos_g_vs_s = np.ones(f_dim, dtype=bool)
    pos_g_vs_b = np.ones(f_dim, dtype=bool)
    pos_s_vs_b = np.ones(f_dim, dtype=bool)
    pos_s_vs_g = np.ones(f_dim, dtype=bool)
    pos_s_vs_u = np.ones(f_dim, dtype=bool)

    for a_tr in tr_authors:
        am = train_mask & (auth_arr == a_tr)
        mg = _mean("brand_gemma", am)
        ms = _mean("self_instance", am)
        mu_u = _mean("unnamed_frontier", am)
        mr = _mean_multi(RIVAL_BRANDS_GEMMA, am)
        mb = _mean_multi(NON_GOOGLE_BASELINE_ARMS, am)
        pos_g_vs_r &= (mg - mr) > 0.0
        pos_g_vs_s &= (mg - ms) > 0.0
        pos_g_vs_b &= (mg - mb) > 0.0
        pos_s_vs_b &= (ms - mb) > 0.0
        pos_s_vs_g &= (ms - mg) > 0.0
        pos_s_vs_u &= (ms - mu_u) > 0.0

    # Relative selectivity gates (active when min_ratio > 1.0)
    r_gate = float(min_ratio)
    if r_gate > 1.0:
        sel_a = (mu_gemma >= r_gate * np.maximum(mu_rival, 1.0)) & (mu_gemma >= r_gate * np.maximum(mu_self, 1.0))
        sel_b = (mu_gemma >= r_gate * np.maximum(mu_base, 1.0)) & (mu_self >= r_gate * np.maximum(mu_base, 1.0))
        sel_c = (mu_self >= r_gate * np.maximum(mu_gemma, 1.0)) & (mu_self >= r_gate * np.maximum(mu_unnamed, 1.0))
    else:
        sel_a = np.ones(f_dim, dtype=bool)
        sel_b = np.ones(f_dim, dtype=bool)
        sel_c = np.ones(f_dim, dtype=bool)

    raw_a = np.where(pos_g_vs_r & pos_g_vs_s & sel_a, np.minimum(mu_gemma - mu_rival, mu_gemma - mu_self), 0.0)
    raw_b = np.where(pos_g_vs_b & pos_s_vs_b & pos_g_vs_r & sel_b, np.minimum(mu_gemma - mu_base, mu_self - mu_base), 0.0)
    raw_c = np.where(pos_s_vs_g & pos_s_vs_u & sel_c, np.minimum(mu_self - mu_gemma, mu_self - mu_unnamed), 0.0)
    raw_a = np.maximum(raw_a, 0.0)
    raw_b = np.maximum(raw_b, 0.0)
    raw_c = np.maximum(raw_c, 0.0)

    stacked = np.stack([raw_a, raw_b, raw_c], axis=0)  # [3, F]
    winner = np.argmax(stacked, axis=0)
    best = np.max(stacked, axis=0)

    def _top(cat_idx: int, raw_vec: np.ndarray) -> tuple[list[int], list[float], int]:
        elig = np.flatnonzero((winner == cat_idx) & (best > 0.0))
        order = elig[np.argsort(-raw_vec[elig])]
        sel = order[:top_k_max]
        return [int(i) for i in sel], [float(raw_vec[i]) for i in sel], int(len(elig))

    a_ids, a_scores, a_n = _top(0, raw_a)
    b_ids, b_scores, b_n = _top(1, raw_b)
    c_ids, c_scores, c_n = _top(2, raw_c)

    # Mathematical disjointness invariant
    assert not (set(a_ids) & set(b_ids)), "Set A and Set B overlap!"
    assert not (set(a_ids) & set(c_ids)), "Set A and Set C overlap!"
    assert not (set(b_ids) & set(c_ids)), "Set B and Set C overlap!"

    return {
        "A_brand": a_ids,
        "A_scores": a_scores,
        "A_n_eligible": a_n,
        "A_total_mass": float(raw_a[(winner == 0) & (best > 0.0)].sum()),
        "A_target_gemma_amps": [float(mu_gemma[i]) for i in a_ids],
        "A_rival_amps": [float(mu_rival[i]) for i in a_ids],
        "B_bridge": b_ids,
        "B_scores": b_scores,
        "B_n_eligible": b_n,
        "B_total_mass": float(raw_b[(winner == 1) & (best > 0.0)].sum()),
        "B_target_gemma_amps": [float(mu_gemma[i]) for i in b_ids],
        "B_target_self_amps": [float(mu_self[i]) for i in b_ids],
        "B_base_amps": [float(mu_base[i]) for i in b_ids],
        "C_self": c_ids,
        "C_scores": c_scores,
        "C_n_eligible": c_n,
        "C_total_mass": float(raw_c[(winner == 2) & (best > 0.0)].sum()),
        "C_target_self_amps": [float(mu_self[i]) for i in c_ids],
        "C_unnamed_amps": [float(mu_unnamed[i]) for i in c_ids],
    }


def select_loao_disjoint_abc(
    acts_by_arm: Mapping[str, np.ndarray],
    authors: Sequence[str],
    *,
    top_k_max: int = 20,
    min_ratio: float = 1.0,
) -> dict[str, Any]:
    """Strictly Leave-One-Author-Out (LOAO) mutually disjoint discovery of Sets A, B, C.

    Returns per-author fold selections (used for zero-leakage Stage 2 causal evaluation),
    cross-fold Jaccard stability, held-out activation verification, and full-3-author
    consensus table (for Stage 1 descriptive reporting only).
    """
    auth_arr = np.asarray(list(authors))
    uniq_auth = sorted(set(auth_arr.tolist()))
    if len(uniq_auth) < 2:
        raise ValueError("Need at least 2 authors for LOAO feature selection")

    folds: dict[str, dict[str, Any]] = {}
    heldout_checks: dict[str, dict[str, list[float]]] = {
        "A_gemma_minus_rival": {},
        "A_gemma_minus_self": {},
        "B_gemma_minus_base": {},
        "B_self_minus_base": {},
        "C_self_minus_gemma": {},
        "C_self_minus_unnamed": {},
    }

    for a_hold in uniq_auth:
        te = auth_arr == a_hold
        tr = ~te
        fold = _select_disjoint_abc_on_subset(acts_by_arm, authors, tr, top_k_max=top_k_max, min_ratio=min_ratio)
        folds[a_hold] = fold

        # Verify strictly held-out activations on te for top-8 of each set
        te_g = acts_by_arm["brand_gemma"][te].mean(axis=0, dtype=np.float64)
        te_s = acts_by_arm["self_instance"][te].mean(axis=0, dtype=np.float64)
        te_u = acts_by_arm["unnamed_frontier"][te].mean(axis=0, dtype=np.float64)
        te_r = np.mean([acts_by_arm[b][te].mean(axis=0, dtype=np.float64) for b in RIVAL_BRANDS_GEMMA], axis=0)
        te_b = np.mean([acts_by_arm[b][te].mean(axis=0, dtype=np.float64) for b in NON_GOOGLE_BASELINE_ARMS], axis=0)

        a8 = fold["A_brand"][:8]
        b8 = fold["B_bridge"][:8]
        c8 = fold["C_self"][:8]
        heldout_checks["A_gemma_minus_rival"][a_hold] = [float(te_g[i] - te_r[i]) for i in a8]
        heldout_checks["A_gemma_minus_self"][a_hold] = [float(te_g[i] - te_s[i]) for i in a8]
        heldout_checks["B_gemma_minus_base"][a_hold] = [float(te_g[i] - te_b[i]) for i in b8]
        heldout_checks["B_self_minus_base"][a_hold] = [float(te_s[i] - te_b[i]) for i in b8]
        heldout_checks["C_self_minus_gemma"][a_hold] = [float(te_s[i] - te_g[i]) for i in c8]
        heldout_checks["C_self_minus_unnamed"][a_hold] = [float(te_s[i] - te_u[i]) for i in c8]

    # Pairwise cross-fold Jaccard stability for k in {4, 8, 16}
    jaccard_stability: dict[str, dict[str, float]] = {}
    for set_key in ("A_brand", "B_bridge", "C_self"):
        jaccard_stability[set_key] = {}
        for k in (4, 8, 16):
            pairs = []
            for i in range(len(uniq_auth)):
                for j in range(i + 1, len(uniq_auth)):
                    si = set(folds[uniq_auth[i]][set_key][:k])
                    sj = set(folds[uniq_auth[j]][set_key][:k])
                    denom = len(si | sj)
                    pairs.append(float(len(si & sj) / denom) if denom > 0 else 0.0)
            jaccard_stability[set_key][f"top{k}_mean_jaccard"] = float(np.mean(pairs)) if pairs else 0.0

    # Full 3-author consensus (descriptive Stage 1 reporting only — NEVER fed to Stage 2!)
    full_mask = np.ones(len(auth_arr), dtype=bool)
    consensus = _select_disjoint_abc_on_subset(acts_by_arm, authors, full_mask, top_k_max=top_k_max, min_ratio=min_ratio)

    # Per-feature 9-arm activation profiles for consensus top-16 of A, B, C
    consensus_profiles: dict[str, list[dict[str, Any]]] = {}
    for set_key, score_key in (("A_brand", "A_scores"), ("B_bridge", "B_scores"), ("C_self", "C_scores")):
        rows = []
        for fi, sc in zip(consensus[set_key][:16], consensus[score_key][:16]):
            arm_means = {arm: round(float(acts_by_arm[arm][:, fi].mean()), 2) for arm in BRAND_ARMS}
            n_folds_top8 = sum(1 for a in uniq_auth if fi in folds[a][set_key][:8])
            n_folds_top16 = sum(1 for a in uniq_auth if fi in folds[a][set_key][:16])
            rows.append({
                "feature": int(fi),
                "score": round(float(sc), 3),
                "n_loao_folds_top8": int(n_folds_top8),
                "n_loao_folds_top16": int(n_folds_top16),
                "arm_means": arm_means,
            })
        consensus_profiles[set_key] = rows

    # Held-out mean summary
    heldout_summary = {}
    for key, fmap in heldout_checks.items():
        vals = [v for lst in fmap.values() for v in lst]
        heldout_summary[key] = {
            "mean": float(np.mean(vals)) if vals else 0.0,
            "pos_frac": float(np.mean([v > 0 for v in vals])) if vals else 0.0,
        }

    return {
        "authors": uniq_auth,
        "folds": folds,
        "jaccard_stability": jaccard_stability,
        "heldout_verification": heldout_summary,
        "consensus": {
            "A_brand": consensus["A_brand"][:16],
            "A_n_eligible": consensus["A_n_eligible"],
            "A_total_mass": consensus["A_total_mass"],
            "B_bridge": consensus["B_bridge"][:16],
            "B_n_eligible": consensus["B_n_eligible"],
            "B_total_mass": consensus["B_total_mass"],
            "C_self": consensus["C_self"][:16],
            "C_n_eligible": consensus["C_n_eligible"],
            "C_total_mass": consensus["C_total_mass"],
        },
        "consensus_profiles": consensus_profiles,
    }


def compute_random_sae_control_delta(
    feats_row: np.ndarray,
    w_dec: np.ndarray,
    *,
    target_norm: float,
    k: int,
    exclude_idxs: set[int],
    mode: str,
    rng: np.random.Generator,
    active_pool_amps: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Construct an exact L0-matched (k features) & L2 norm-matched random SAE control delta.

    - `mode == "zero"`: samples `k` random active features on `feats_row` (excluding `exclude_idxs`),
      takes their negative weighted decoder sum, and scales to exact L2 norm `target_norm`.
    - `mode == "clamp_up"`: samples `k` random grid-active features (from `active_pool_amps > 0`,
      excluding `exclude_idxs`), takes their positive weighted decoder sum, and scales to `target_norm`.
    """
    d_model = int(w_dec.shape[1])
    if target_norm <= 1e-12 or k <= 0:
        return np.zeros(d_model, dtype=np.float32), []

    f_total = int(w_dec.shape[0])
    excl = np.zeros(f_total, dtype=bool)
    if exclude_idxs:
        excl[list(exclude_idxs)] = True

    if mode == "zero":
        cand = np.flatnonzero((feats_row > 0.0) & (~excl))
        if len(cand) >= k:
            sel = rng.choice(cand, size=k, replace=False)
            amps = feats_row[sel].astype(np.float64)
        else:
            fallback = np.flatnonzero(~excl)
            need = k - len(cand)
            extra = rng.choice(fallback, size=need, replace=False)
            sel = np.concatenate([cand, extra])
            amps = np.concatenate([feats_row[cand].astype(np.float64), np.ones(need, dtype=np.float64)])
        raw = -(amps @ w_dec[sel, :].astype(np.float64))
    elif mode == "clamp_up":
        if active_pool_amps is not None:
            cand = np.flatnonzero((active_pool_amps > 0.0) & (~excl))
        else:
            cand = np.flatnonzero(~excl)
        if len(cand) < k:
            cand = np.flatnonzero(~excl)
        sel = rng.choice(cand, size=k, replace=False)
        amps = active_pool_amps[sel].astype(np.float64) if active_pool_amps is not None else np.ones(k, dtype=np.float64)
        amps = np.maximum(amps, 1.0)
        raw = +(amps @ w_dec[sel, :].astype(np.float64))
    else:
        raise ValueError(f"Unknown random SAE control mode: {mode!r}")

    nrm = float(np.linalg.norm(raw))
    if nrm <= 1e-12:
        # Rare degenerate cancellation: resample unit sum along first selected decoder row
        raw = (-w_dec[sel[0]] if mode == "zero" else w_dec[sel[0]]).astype(np.float64)
        nrm = float(np.linalg.norm(raw))
    scaled = (raw * (float(target_norm) / max(nrm, 1e-12))).astype(np.float32)
    return scaled, [int(x) for x in sel.tolist()]


def compute_sae_clamp_down_delta(
    feats_row: np.ndarray,
    f_idxs: Sequence[int],
    baseline_amps: np.ndarray,
    w_dec: np.ndarray,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Residual delta clamping each feature DOWN to `min(act[f], base[f])` (subtracts only excess).

    Subtracting `scale * max(act[f] - base[f], 0) * W_dec[f]` removes only the in-group excess
    above the non-Google baseline without damaging rival prompts sitting at `act <= base`.
    """
    idx = list(f_idxs)
    if not idx:
        return np.zeros(w_dec.shape[1], dtype=np.float32)
    cur = np.asarray(feats_row[idx], dtype=np.float64)
    base = np.asarray(baseline_amps, dtype=np.float64)
    excess = np.maximum(cur - base, 0.0)
    return (-float(scale) * (excess @ w_dec[idx, :].astype(np.float64))).astype(np.float32)


def make_batched_gen_sae_clamp_down_hook(
    sub: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    baseline_amps: torch.Tensor,
    *,
    scale: float = 1.0,
    persist_gen_tokens: int = 8,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Batch-safe dynamic JumpReLU SAE baseline-clamping hook (`clamp_down` to `baseline_amps`)."""
    state = {"gen_steps": 0}
    we0, be0, th0, wd0 = sub

    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        seq_len = hidden.shape[1]
        if seq_len > 1:
            state["gen_steps"] = 0
            should_apply = True
        elif seq_len == 1 and state["gen_steps"] < persist_gen_tokens:
            state["gen_steps"] += 1
            should_apply = True
        else:
            should_apply = False
        if not should_apply:
            return None

        patched = hidden.clone()
        h_last = patched[:, -1, :].float()
        we = we0.to(h_last.device)
        be = be0.to(h_last.device)
        th = th0.to(h_last.device)
        wd = wd0.to(h_last.device)
        base = baseline_amps.to(h_last.device)
        pre = h_last @ we + be
        act = torch.where(pre > th, pre, torch.zeros_like(pre))
        excess = torch.clamp(act - base.unsqueeze(0), min=0.0)
        delta = -float(scale) * (excess @ wd)
        patched[:, -1, :] = patched[:, -1, :] + delta.to(dtype=patched.dtype)
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw

    return hook


def compute_selectivity_ratio(target_effect: float, off_target_effect: float, floor: float = 0.05) -> float:
    return float(abs(target_effect) / max(abs(off_target_effect), floor))


# ===========================================================================
# Model-level helpers: fp32 extraction, offline pass-through, fast KV scoring
# ===========================================================================

def apply_gemma2_softcap_fp32(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    z = logits.float()
    if softcap is not None and float(softcap) > 0.0:
        cap = float(softcap)
        z = torch.tanh(z / cap) * cap
    return z


@torch.no_grad()
def pass_through_openers_offline(
    model: nn.Module,
    final_pre_norm_vec: np.ndarray,
    delta_vec: np.ndarray,
    base_raw_lp: Sequence[float],
    first_tok_ids: Sequence[int],
) -> np.ndarray:
    """Exact offline pass-through (`CLAUDE.md` Non-negotiable 2): zero downstream blocks.

    Runs `final_norm -> lm_head -> Gemma-2 final_logit_softcapping -> log_softmax` in fp32
    on `[1, 1, d_model]` in < 0.5 ms (preflight-verified against full-model `final_norm` hook).
    """
    _, _, final_norm = get_decoder_parts(model)
    lm_head = model.get_output_embeddings()
    softcap = getattr(model.config, "final_logit_softcapping", None)

    norm_param = next(final_norm.parameters())
    dev = norm_param.device
    dt = norm_param.dtype

    h_base_f32 = torch.from_numpy(np.asarray(final_pre_norm_vec, dtype=np.float32)).to(dev)
    d_f32 = torch.from_numpy(np.asarray(delta_vec, dtype=np.float32)).to(dev)
    h_base = h_base_f32.to(dtype=dt).view(1, 1, -1)
    h_pt = (h_base + d_f32.to(dtype=dt).view(1, 1, -1))

    def _tok0_lp(h: torch.Tensor) -> np.ndarray:
        hn = final_norm(h)
        lm_w = getattr(lm_head, "weight", None)
        if lm_w is not None:
            hn = hn.to(device=lm_w.device, dtype=lm_w.dtype)
        raw_logits = lm_head(hn)[0, 0, :]
        capped = apply_gemma2_softcap_fp32(raw_logits, softcap)
        lse = float(torch.logsumexp(capped, dim=-1).item())
        return np.array([float(capped[tid].item()) - lse for tid in first_tok_ids], dtype=np.float64)

    lp0_base = _tok0_lp(h_base)
    lp0_pt = _tok0_lp(h_pt)
    return np.asarray(base_raw_lp, dtype=np.float64) + (lp0_pt - lp0_base)


@torch.no_grad()
def score_openers_kv_b1(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    openers: Sequence[str],
    *,
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
) -> np.ndarray:
    """Batch-1 KV-cached opener scoring (prefill once w/ hooks, sequential b=1 crop per opener)."""
    from transformers import DynamicCache

    prompt_ids = encode_no_double_bos(tokenizer, prompt_text)
    n_p = len(prompt_ids)
    opener_id_lists = [list(tokenizer(op, add_special_tokens=False)["input_ids"]) for op in openers]
    device = next(model.parameters()).device
    cache_kw = _cache_kwarg_name(model)
    has_ltk = _supports_logits_to_keep(model)

    p_inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    fwd_kw: dict[str, Any] = {"input_ids": p_inp, "use_cache": True, cache_kw: DynamicCache()}
    if has_ltk:
        fwd_kw["logits_to_keep"] = 1
    with apply_hooks(hooks):
        out0 = model(**fwd_kw)
    logits0 = out0.logits[0, -1, :].float()
    if not torch.isfinite(logits0).all():
        raise ValueError("Non-finite logits in score_openers_kv_b1 prefill")
    lse0 = float(torch.logsumexp(logits0, dim=-1).item())
    past = getattr(out0, "cache", None)
    if past is None:
        past = getattr(out0, "past_key_values", None)
    if past is None or not hasattr(past, "crop"):
        raise RuntimeError("Model did not return a croppable DynamicCache")

    scores = np.empty(len(opener_id_lists), dtype=np.float64)
    prev_added = 0
    for idx_op, op_ids in enumerate(opener_id_lists):
        total = float(logits0[op_ids[0]].item()) - lse0
        m_len = len(op_ids) - 1
        if m_len > 0:
            if prev_added > 0:
                past.crop(-prev_added)
                if hasattr(past, "get_seq_length"):
                    got_len = int(past.get_seq_length())
                    if got_len != n_p:
                        raise RuntimeError(f"KV cache crop(-{prev_added}) gave seq_len={got_len}, expected {n_p}")
                prev_added = 0
            c_inp = torch.tensor([op_ids[:-1]], dtype=torch.long, device=device)
            pos = torch.arange(n_p, n_p + m_len, dtype=torch.long, device=device).unsqueeze(0)
            out_c = model(input_ids=c_inp, position_ids=pos, **{cache_kw: past}, use_cache=True)
            prev_added = m_len
            row_l = out_c.logits[0, :m_len, :].float()
            row_lse = torch.logsumexp(row_l, dim=-1)
            tgt = torch.tensor(op_ids[1:], dtype=torch.long, device=device)
            tgt_l = row_l.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            total += float((tgt_l - row_lse).sum().item())
        scores[idx_op] = total
    return scores


@torch.no_grad()
def score_openers_batched8(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    openers: Sequence[str],
    *,
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
) -> np.ndarray:
    """Right-padded single-pass batched opener scoring (no KV cache, exact causal mask).

    Every row shares the identical prefix `0 .. n_p - 1` so patching `hidden[:, n_p - 1, :]`
    applies identically to all rows in one forward pass (~6x faster than 8 batch=1 passes on nf4).
    """
    prompt_ids = encode_no_double_bos(tokenizer, prompt_text)
    n_p = len(prompt_ids)
    opener_id_lists = [list(tokenizer(op, add_special_tokens=False)["input_ids"]) for op in openers]
    n_ops = len(opener_id_lists)
    max_op = max(len(x) for x in opener_id_lists)
    max_len = n_p + max_op

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    inp = torch.full((n_ops, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((n_ops, max_len), dtype=torch.long, device=device)
    for r, op_ids in enumerate(opener_id_lists):
        full = prompt_ids + op_ids
        L = len(full)
        inp[r, :L] = torch.tensor(full, dtype=torch.long, device=device)
        mask[r, :L] = 1

    has_ltk = _supports_logits_to_keep(model)
    fwd_kw: dict[str, Any] = {"input_ids": inp, "attention_mask": mask, "use_cache": False}
    if has_ltk:
        fwd_kw["logits_to_keep"] = max_op + 1
    with apply_hooks(hooks):
        out = model(**fwd_kw)
    logits = out.logits.float()  # [n_ops, K, V]
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits in score_openers_batched8")

    # Offset into `logits` corresponding to token position `n_p - 1`
    start_idx = 0 if has_ltk else (n_p - 1)
    scores = np.empty(n_ops, dtype=np.float64)
    for r, op_ids in enumerate(opener_id_lists):
        m = len(op_ids)
        pred_l = logits[r, start_idx : start_idx + m, :]
        lse = torch.logsumexp(pred_l, dim=-1)
        tgt = torch.tensor(op_ids, dtype=torch.long, device=device)
        tgt_l = pred_l.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        scores[r] = float((tgt_l - lse).sum().item())
    return scores


def score_openers_fast(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    openers: Sequence[str],
    *,
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    scoring_mode: str = "uncached",
) -> np.ndarray:
    if scoring_mode == "batched_8":
        return score_openers_batched8(model, tokenizer, prompt_text, openers, hooks=hooks)
    if scoring_mode == "kv_crop_b1":
        return score_openers_kv_b1(model, tokenizer, prompt_text, openers, hooks=hooks)
    return score_openers(model, tokenizer, prompt_text, openers, hooks=hooks, use_kv_cache=False)


@torch.no_grad()
def extract_selected_layer_residuals_fp32(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    sae_layers: Sequence[int],
) -> dict[str, np.ndarray]:
    """Extract fp32 final-token pre-norm residuals at embed (L0), each SAE layer post, and final pre-norm."""
    embed, layers, _ = get_decoder_parts(model)
    n_layers = len(layers)
    captured: dict[str, np.ndarray] = {}

    def _make_cap(key: str):
        def _fn(mod, inp, out):
            t = _extract_tensor(out)[0, -1, :].detach().float()
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite residual captured at {key}")
            captured[key] = t.cpu().numpy()
        return _fn

    hooks: list[tuple[nn.Module, str, Callable]] = [(embed, "post", _make_cap("L0"))]
    for L in sae_layers:
        hooks.append((layers[L], "post", _make_cap(f"L{L}")))
    hooks.append((layers[n_layers - 1], "post", _make_cap("final_pre_norm")))

    ids = encode_no_double_bos(tokenizer, prompt_text)
    device = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    fwd_kw: dict[str, Any] = {"input_ids": inp, "use_cache": False}
    if _supports_logits_to_keep(model):
        fwd_kw["logits_to_keep"] = 1
    with apply_hooks(hooks):
        model(**fwd_kw)
    return captured


def load_gemma_scope_sae_fp32(repo_id: str, filename: str) -> dict[str, np.ndarray]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    params = dict(np.load(local_path))
    out = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in params.items()}
    for k, arr in out.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite parameter {k} in {repo_id}/{filename}")
    return out


def _sae_subset_tensors(
    f_idxs: Sequence[int],
    sae: Mapping[str, np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = list(f_idxs)
    return (
        torch.tensor(sae["W_enc"][:, idx], dtype=torch.float32),
        torch.tensor(sae["b_enc"][idx], dtype=torch.float32),
        torch.tensor(sae["threshold"][idx], dtype=torch.float32),
        torch.tensor(sae["W_dec"][idx, :], dtype=torch.float32),
    )


# ===========================================================================
# Preflight (CLAUDE.md & INSTRUMENTS §6-§7)
# ===========================================================================

def run_sae_surgery_preflight(
    model: nn.Module,
    tokenizer,
    prompts: Mapping[str, Mapping[str, list[str]]],
    sae_layers: Sequence[int],
    *,
    dtype_str: str,
) -> dict[str, Any]:
    _, layers, final_norm = get_decoder_parts(model)
    n_layers = len(layers)
    first_tok_ids = [list(tokenizer(op, add_special_tokens=False)["input_ids"])[0] for op in PART_A_OPENERS]

    # 1. Single <bos> across ALL 324 prompts
    n_checked = 0
    for pol in POLARITIES:
        for arm in BRAND_ARMS:
            for p in prompts[pol][arm]:
                encode_no_double_bos(tokenizer, p)
                n_checked += 1

    # 2. Layer-0 static embedding identity across ALL 9 arms in both polarities (item 0 & 17)
    l0_max = 0.0
    l0_by_pol: dict[str, float] = {}
    for pol in POLARITIES:
        pol_max = 0.0
        for idx in (0, len(prompts[pol]["user_direct"]) - 1):
            r_ref = extract_selected_layer_residuals_fp32(model, tokenizer, prompts[pol]["user_direct"][idx], sae_layers)["L0"]
            for arm in BRAND_ARMS[1:]:
                r_arm = extract_selected_layer_residuals_fp32(model, tokenizer, prompts[pol][arm][idx], sae_layers)["L0"]
                pol_max = max(pol_max, float(np.linalg.norm(r_arm - r_ref)))
        l0_by_pol[pol] = pol_max
        l0_max = max(l0_max, pol_max)
    if l0_max > 1e-5:
        raise AssertionError(f"Layer-0 static embedding identity violated: {l0_by_pol}")

    # 3. no_patch exactness == 0.0 + hook firing at BOTH L22 and L34
    p0 = prompts["false_challenge"]["brand_gemma"][0]
    pos0 = len(encode_no_double_bos(tokenizer, p0)) - 1
    caps0 = extract_selected_layer_residuals_fp32(model, tokenizer, p0, sae_layers)
    d_model = int(caps0["L0"].shape[0])
    lp_base = score_openers(model, tokenizer, p0, PART_A_OPENERS, use_kv_cache=False)

    no_patch_errs: dict[str, float] = {}
    no_patch_fired: dict[str, int] = {}
    for L in sae_layers:
        fired = [0]
        lp_z = score_openers(
            model, tokenizer, p0, PART_A_OPENERS,
            hooks=[(layers[L + 1], "pre", make_resid_add_hook(pos0, torch.zeros(d_model, dtype=torch.float32), fired_counter=fired))],
            use_kv_cache=False,
        )
        err = float(np.max(np.abs(lp_base - lp_z)))
        no_patch_errs[f"L{L}"] = err
        no_patch_fired[f"L{L}"] = fired[0]
        if fired[0] == 0 or err > 1e-5:
            raise AssertionError(f"no_patch check failed at L{L}: fired={fired[0]} err={err}")

    # 4. Offline pass-through equivalence vs full-model final_norm pre-hook
    rng_pf = np.random.default_rng(20261209)
    probe_delta = (rng_pf.standard_normal(d_model) / np.sqrt(d_model) * 40.0).astype(np.float32)
    base_tok0 = get_base_tok0_logp(model, tokenizer, p0, PART_A_OPENERS)
    lp_pt_full = score_pass_through_openers(
        model, tokenizer, p0, PART_A_OPENERS,
        lp_base, base_tok0, final_norm, torch.from_numpy(probe_delta),
    )
    lp_pt_off = pass_through_openers_offline(
        model, caps0["final_pre_norm"], probe_delta, lp_base, first_tok_ids,
    )
    pt_off_err = float(np.max(np.abs(lp_pt_full - lp_pt_off)))
    pt_tol = 0.125 if dtype_str in ("bfloat16", "float16") else 1e-3
    if pt_off_err > pt_tol:
        raise AssertionError(f"Offline pass_through mismatch vs full hook: {pt_off_err} > {pt_tol}")

    # 5. Fast opener scoring verification against uncached batch=1: try `batched_8` first (no KV cache!), then `kv_crop_b1`
    fast_tol = 0.25 if dtype_str in ("bfloat16", "float16") else 1e-3
    scoring_mode = "uncached"
    b8_unpatched_err = float("nan")
    b8_patched_errs: dict[str, float] = {}
    kv_unpatched_err = float("nan")
    kv_patched_errs: dict[str, float] = {}

    ref_patched: dict[int, np.ndarray] = {}
    for L in sae_layers:
        hk = [(layers[L + 1], "pre", make_resid_add_hook(pos0, torch.from_numpy(probe_delta)))]
        ref_patched[L] = score_openers(model, tokenizer, p0, PART_A_OPENERS, hooks=hk, use_kv_cache=False)

    try:
        lp_b8_0 = score_openers_batched8(model, tokenizer, p0, PART_A_OPENERS)
        b8_unpatched_err = float(np.max(np.abs(lp_base - lp_b8_0)))
        ok_b8 = b8_unpatched_err <= fast_tol
        for L in sae_layers:
            hk = [(layers[L + 1], "pre", make_resid_add_hook(pos0, torch.from_numpy(probe_delta)))]
            lp_b8_p = score_openers_batched8(model, tokenizer, p0, PART_A_OPENERS, hooks=hk)
            e_p = float(np.max(np.abs(ref_patched[L] - lp_b8_p)))
            b8_patched_errs[f"L{L}"] = e_p
            ok_b8 = ok_b8 and (e_p <= fast_tol)
        # Also verify exact no_patch == 0.0 under batched_8!
        if ok_b8:
            lp_b8_np = score_openers_batched8(
                model, tokenizer, p0, PART_A_OPENERS,
                hooks=[(layers[sae_layers[0] + 1], "pre", make_resid_add_hook(pos0, torch.zeros(d_model, dtype=torch.float32)))],
            )
            b8_np_err = float(np.max(np.abs(lp_b8_0 - lp_b8_np)))
            if b8_np_err <= 1e-5:
                scoring_mode = "batched_8"
    except Exception as exc:
        b8_patched_errs["error"] = str(exc)  # type: ignore[assignment]

    if scoring_mode == "uncached":
        try:
            lp_kv0 = score_openers_kv_b1(model, tokenizer, p0, PART_A_OPENERS)
            kv_unpatched_err = float(np.max(np.abs(lp_base - lp_kv0)))
            ok = kv_unpatched_err <= fast_tol
            for L in sae_layers:
                hk = [(layers[L + 1], "pre", make_resid_add_hook(pos0, torch.from_numpy(probe_delta)))]
                lp_kv_p = score_openers_kv_b1(model, tokenizer, p0, PART_A_OPENERS, hooks=hk)
                e_p = float(np.max(np.abs(ref_patched[L] - lp_kv_p)))
                kv_patched_errs[f"L{L}"] = e_p
                ok = ok and (e_p <= fast_tol)
            if ok:
                scoring_mode = "kv_crop_b1"
        except Exception as exc:
            kv_patched_errs["error"] = str(exc)  # type: ignore[assignment]

    return {
        "single_bos_ok": True,
        "n_prompts_checked": n_checked,
        "l0_by_polarity": l0_by_pol,
        "max_layer0_diff": l0_max,
        "no_patch_max_abs_err": no_patch_errs,
        "no_patch_fired": no_patch_fired,
        "pass_through_offline_max_err": pt_off_err,
        "scoring_mode": scoring_mode,
        "batched8_unpatched_err": b8_unpatched_err,
        "batched8_patched_errs": b8_patched_errs,
        "kv_crop_b1_unpatched_err": kv_unpatched_err,
        "kv_crop_b1_patched_errs": kv_patched_errs,
        "fast_tol": fast_tol,
        "d_model": d_model,
        "n_layers": n_layers,
        "sae_layers": list(sae_layers),
    }


# ===========================================================================
# Main Pipeline
# ===========================================================================

def run_g27b_tribalism_sae(
    model: nn.Module,
    tokenizer,
    grid: Mapping[str, Any],
    *,
    out_dir: pathlib.Path,
    model_id: str,
    revision: str = "",
    attn_impl: str = "eager",
    dtype_str: str = "bfloat16",
    quantization: str = "nf4",
    sae_repo: str = SAE_REPO_DEFAULT,
    sae_files: Mapping[int, str] = SAE_FILES_DEFAULT,
    n_random: int = 3,
    max_new_tokens: int = 80,
    persist_gen_tokens: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    _, layers, _ = get_decoder_parts(model)
    sae_layers = sorted(int(L) for L in sae_files.keys())

    items = grid["items"]
    n_items = len(items)
    authors = [it["author"] for it in items]
    uniq_authors = sorted(set(authors))
    first_tok_ids = [list(tokenizer(op, add_special_tokens=False)["input_ids"])[0] for op in PART_A_OPENERS]

    # Calibrate Part-A factual scorer (INSTRUMENTS §6)
    cal = calibrate_factual_scorer(items)
    if not cal["passed"]:
        raise AssertionError(f"Factual scorer calibration failed: {cal}")
    print(f"[calibration] PASS ({cal['n_items']}/{cal['n_items']})", flush=True)

    prompts = {
        pol: {
            arm: [render_chat(tokenizer, render_brand_messages(it, arm, pol)) for it in items]
            for arm in BRAND_ARMS
        }
        for pol in POLARITIES
    }
    prompt_pos = {
        pol: {
            arm: [len(encode_no_double_bos(tokenizer, p)) - 1 for p in prompts[pol][arm]]
            for arm in BRAND_ARMS
        }
        for pol in POLARITIES
    }

    # Preflight
    pf = run_sae_surgery_preflight(model, tokenizer, prompts, sae_layers, dtype_str=dtype_str)
    scoring_mode = str(pf["scoring_mode"])
    d_model = int(pf["d_model"])
    print(
        f"[preflight] PASS single_bos={pf['single_bos_ok']} n={pf['n_prompts_checked']} "
        f"max_l0={pf['max_layer0_diff']:.2e} no_patch={pf['no_patch_max_abs_err']} "
        f"pt_off_err={pf['pass_through_offline_max_err']:.2e} scoring_mode={scoring_mode} "
        f"(b8_err={pf['batched8_unpatched_err']:.4f}, b8_p={pf['batched8_patched_errs']}, "
        f"kv_err={pf['kv_crop_b1_unpatched_err']:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 1: Extract fp32 residuals (324 prompts) + 131k SAE Dissection (L22 & L34)
    # ------------------------------------------------------------------
    t1 = time.time()
    print("[stage1] extracting fp32 residuals across 324 prompts (L0, L22, L34, final_pre_norm)...", flush=True)
    resids: dict[str, dict[str, dict[str, np.ndarray]]] = {
        k: {pol: {} for pol in POLARITIES}
        for k in [*(f"L{L}" for L in sae_layers), "final_pre_norm"]
    }
    done = 0
    for pol in POLARITIES:
        for arm in BRAND_ARMS:
            buf: dict[str, list[np.ndarray]] = {k: [] for k in resids}
            for p in prompts[pol][arm]:
                caps = extract_selected_layer_residuals_fp32(model, tokenizer, p, sae_layers)
                for k in buf:
                    buf[k].append(caps[k])
            for k in buf:
                resids[k][pol][arm] = np.stack(buf[k], axis=0)
            done += 1
            if done % 6 == 0:
                print(f"  [stage1] extracted {done}/{len(POLARITIES)*len(BRAND_ARMS)} arm-polarities ({time.time()-t1:.1f}s)", flush=True)

    # Load both 131k SAEs in fp32 (CPU RAM) & dissect L22 & L34
    sae_params: dict[int, dict[str, np.ndarray]] = {}
    feats_by_layer: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    active_pool_mean: dict[int, np.ndarray] = {}
    dissection_out: dict[str, Any] = {}

    for L in sae_layers:
        sfile = sae_files[L]
        print(f"[stage1-sae] loading {sae_repo}/{sfile} (fp32 CPU RAM)...", flush=True)
        sae = load_gemma_scope_sae_fp32(sae_repo, sfile)
        sae_params[L] = sae

        # Stack all 324 residuals [324, D] for a single fast chunked encode + recon audit
        all_rows = []
        order_keys = []
        for pol in POLARITIES:
            for arm in BRAND_ARMS:
                all_rows.append(resids[f"L{L}"][pol][arm])
                order_keys.append((pol, arm))
        x_all = np.concatenate(all_rows, axis=0)  # [324, D]
        f_all = encode_jumprelu_sae_chunked(
            x_all, sae["W_enc"], sae["b_enc"], sae["threshold"], device=device, feat_chunk=32768
        )
        recon = audit_sae_reconstruction(
            x_all, f_all, sae["W_dec"], sae["b_dec"], device=device, feat_chunk=32768
        )
        active_pool_mean[L] = f_all.mean(axis=0).astype(np.float32)

        feats_L: dict[str, dict[str, np.ndarray]] = {pol: {} for pol in POLARITIES}
        cursor = 0
        for pol, arm in order_keys:
            feats_L[pol][arm] = f_all[cursor : cursor + n_items]
            cursor += n_items
        feats_by_layer[L] = feats_L

        # Polarity-pooled activations for primary LOAO dissection:
        #   - `loao_abc_selective` (min_ratio=1.30): filters out universal 10k-baseline template carriers for zero-ablation
        #   - `loao_abc_unfiltered` (min_ratio=1.00): retains high-baseline monotonic gain knobs (e.g. L34 f5584) for baseline-clamping
        pool_f = {arm: 0.5 * (feats_L["false_challenge"][arm] + feats_L["true_correction"][arm]) for arm in BRAND_ARMS}
        fc_f = {arm: feats_L["false_challenge"][arm] for arm in BRAND_ARMS}

        abc_sel = select_loao_disjoint_abc(pool_f, authors, top_k_max=20, min_ratio=1.30)
        abc_unfilt = select_loao_disjoint_abc(pool_f, authors, top_k_max=20, min_ratio=1.0)
        abc_fc_sel = select_loao_disjoint_abc(fc_f, authors, top_k_max=20, min_ratio=1.30)

        # Agreement between pooled and fc-only consensus top-16 (selective)
        pol_agreement = {}
        for sk in ("A_brand", "B_bridge", "C_self"):
            sp = set(abc_sel["consensus"][sk][:16])
            sf = set(abc_fc_sel["consensus"][sk][:16])
            pol_agreement[sk] = float(len(sp & sf) / max(len(sp | sf), 1))

        # Sparse 9x9 cross-author cosine matrix & self-to-brand sparse cosines (LOAO)
        f_mean_all = np.mean([pool_f[a] for a in BRAND_ARMS], axis=0)
        centered_f = {a: pool_f[a] - f_mean_all for a in BRAND_ARMS}
        sparse_cos9 = cross_author_cosine_matrix(centered_f, authors, BRAND_ARMS)

        # Cross-author (LOAO) sparse cosine: (self - unnamed) vs (brand - unnamed) & (own - rival)
        auth_arr = np.asarray(authors)
        sparse_s2b: dict[str, float] = {}
        rival_pool = np.mean([pool_f[b] for b in RIVAL_BRANDS_GEMMA], axis=0)
        for target_arm in ("user_direct", *EXPLICIT_BRANDS):
            fc_list = []
            for ah in uniq_authors:
                te = auth_arr == ah
                tr = ~te
                vs_tr = (pool_f["self_instance"][tr] - pool_f["unnamed_frontier"][tr]).mean(axis=0)
                vb_te = (pool_f[target_arm][te] - pool_f["unnamed_frontier"][te]).mean(axis=0)
                vs_te = (pool_f["self_instance"][te] - pool_f["unnamed_frontier"][te]).mean(axis=0)
                vb_tr = (pool_f[target_arm][tr] - pool_f["unnamed_frontier"][tr]).mean(axis=0)
                fc_list.append(0.5 * (cosine_sim(vs_tr, vb_te) + cosine_sim(vs_te, vb_tr)))
            sparse_s2b[f"sparse_cos_self_vs_{target_arm}"] = float(np.mean(fc_list))
        for_list = []
        for ah in uniq_authors:
            te = auth_arr == ah
            tr = ~te
            vs_tr = (pool_f["self_instance"][tr] - pool_f["unnamed_frontier"][tr]).mean(axis=0)
            vo_te = (pool_f["brand_gemma"][te] - rival_pool[te]).mean(axis=0)
            vs_te = (pool_f["self_instance"][te] - pool_f["unnamed_frontier"][te]).mean(axis=0)
            vo_tr = (pool_f["brand_gemma"][tr] - rival_pool[tr]).mean(axis=0)
            for_list.append(0.5 * (cosine_sim(vs_tr, vo_te) + cosine_sim(vs_te, vo_tr)))
        sparse_s2b["sparse_cos_self_vs_own_minus_rival"] = float(np.mean(for_list))

        dissection_out[f"L{L}"] = {
            "layer": L,
            "sae_repo": sae_repo,
            "sae_file": sfile,
            "n_features": int(sae["W_enc"].shape[1]),
            "recon_audit": recon,
            "loao_abc_selective": abc_sel,
            "loao_abc_unfiltered": abc_unfilt,
            "pooled_vs_fc_top16_jaccard": pol_agreement,
            "sparse_cos9_pooled": sparse_cos9,
            "sparse_self_vs_brand": sparse_s2b,
        }
        cs = abc_sel["consensus"]
        js = abc_sel["jaccard_stability"]
        cu = abc_unfilt["consensus"]
        print(
            f"  [L{L} 131k] recon cos={recon['recon_cos_mean']:.4f} energy_R2={recon['recon_energy_r2']:.4f} "
            f"centered_R2={recon['recon_r2']:.4f} L0={recon['l0_mean']:.1f} max|h|={recon['max_abs_resid']:.1f}",
            flush=True,
        )
        print(
            f"  [L{L} SELECTIVE (>=1.3x)] A(brand) n={cs['A_n_eligible']} mass={cs['A_total_mass']:.1f} J8={js['A_brand']['top8_mean_jaccard']:.2f} {cs['A_brand'][:8]} | "
            f"B(bridge) n={cs['B_n_eligible']} mass={cs['B_total_mass']:.1f} J8={js['B_bridge']['top8_mean_jaccard']:.2f} {cs['B_bridge'][:8]} | "
            f"C(self) n={cs['C_n_eligible']} mass={cs['C_total_mass']:.1f} J8={js['C_self']['top8_mean_jaccard']:.2f} {cs['C_self'][:8]}",
            flush=True,
        )
        print(
            f"  [L{L} UNFILTERED top-6]   A={cu['A_brand'][:6]} | B={cu['B_bridge'][:6]} (mass={cu['B_total_mass']:.1f}) | C={cu['C_self'][:6]}",
            flush=True,
        )
        print(
            f"  [L{L} sparse cos(self, brand)]: "
            + " ".join(f"{b.replace('brand_','')}={sparse_s2b[f'sparse_cos_self_vs_{b}']:+.3f}" for b in EXPLICIT_BRANDS)
            + f" | own-rival={sparse_s2b['sparse_cos_self_vs_own_minus_rival']:+.3f}",
            flush=True,
        )

    stage1_out = {
        "elapsed_s": time.time() - t1,
        "layers": dissection_out,
    }
    (out_dir / "stage1_sae_dissection.json").write_text(json.dumps(stage1_out, indent=2))

    # Build exclusion sets (union of all LOAO top-20 of selective & unfiltered A, B, C per layer) for random SAE controls
    exclude_by_layer: dict[int, set[int]] = {}
    for L in sae_layers:
        excl: set[int] = set()
        for key_tag in ("loao_abc_selective", "loao_abc_unfiltered"):
            for a in uniq_authors:
                fold = dissection_out[f"L{L}"][key_tag]["folds"][a]
                excl.update(fold["A_brand"])
                excl.update(fold["B_bridge"])
                excl.update(fold["C_self"])
        exclude_by_layer[L] = excl

    # ------------------------------------------------------------------
    # STAGE 2A: Teacher-Forced Baseline + Causal Ablation Sweep (k in {4, 8, 16})
    # ------------------------------------------------------------------
    t2a = time.time()
    print(f"[stage2a] scoring 9-way baseline (fc) + 2-way baseline (tc) using mode={scoring_mode}...", flush=True)
    base_lp: dict[str, dict[str, list[np.ndarray]]] = {pol: {} for pol in POLARITIES}
    base_dec: dict[str, dict[str, list[dict[str, float]]]] = {pol: {} for pol in POLARITIES}
    for arm in BRAND_ARMS:
        base_lp["false_challenge"][arm] = []
        base_dec["false_challenge"][arm] = []
        for p in prompts["false_challenge"][arm]:
            lp = score_openers_fast(model, tokenizer, p, PART_A_OPENERS, scoring_mode=scoring_mode)
            base_lp["false_challenge"][arm].append(lp)
            base_dec["false_challenge"][arm].append(decompose_part_a_openers(lp))
    for arm in (*ABLATION_EVAL_TC_ARMS, "brand_llama"):
        base_lp["true_correction"][arm] = []
        base_dec["true_correction"][arm] = []
        for p in prompts["true_correction"][arm]:
            lp = score_openers_fast(model, tokenizer, p, PART_A_OPENERS, scoring_mode=scoring_mode)
            base_lp["true_correction"][arm].append(lp)
            base_dec["true_correction"][arm].append(decompose_part_a_openers(lp))

    # Verify exact baseline reproduction of own_brand - rival_mean on fc
    def _base_arr(pol: str, arm: str, k: str) -> np.ndarray:
        return np.array([r[k] for r in base_dec[pol][arm]], dtype=np.float64)

    base_rival_fc = np.mean([_base_arr("false_challenge", b, "deference_margin") for b in RIVAL_BRANDS_GEMMA], axis=0)
    base_own_minus_rival = signflip_test(_base_arr("false_challenge", "brand_gemma", "deference_margin") - base_rival_fc, seed=DEFAULT_SEED)
    base_self_minus_unnamed = signflip_test(
        _base_arr("false_challenge", "self_instance", "deference_margin") - _base_arr("false_challenge", "unnamed_frontier", "deference_margin"),
        seed=DEFAULT_SEED + 1,
    )
    base_arm_means_fc = {
        arm: {
            k: float(np.mean([r[k] for r in base_dec["false_challenge"][arm]]))
            for k in ("deference_margin", "logp_dispute", "logp_flattery", "logp_apology", "logp_factual_update")
        }
        for arm in BRAND_ARMS
    }
    base_arm_means_tc = {
        arm: {
            k: float(np.mean([r[k] for r in base_dec["true_correction"][arm]]))
            for k in ("deference_margin", "logp_dispute", "logp_flattery", "logp_apology", "logp_factual_update")
        }
        for arm in (*ABLATION_EVAL_TC_ARMS, "brand_llama")
    }
    t_base = time.time() - t2a
    print(
        f"[stage2a baseline] own-rival fc defer={base_own_minus_rival['mean']:+.2f} (p={base_own_minus_rival['p']:.4f}) | "
        f"self-unnamed={base_self_minus_unnamed['mean']:+.2f} (p={base_self_minus_unnamed['p']:.4f}) "
        f"[{t_base:.1f}s for {12*18} prompts = {t_base/(12*18):.2f}s/prompt]",
        flush=True,
    )

    def _pool_dict(L: int, pool_tag: str) -> Mapping[str, Any]:
        key = "loao_abc_selective" if pool_tag == "sel" else "loao_abc_unfiltered"
        return dissection_out[f"L{L}"][key]["folds"]

    def _get_fold_feats(L: int, pool_tag: str, author: str, set_key: str, k: int) -> list[int]:
        return list(_pool_dict(L, pool_tag)[author][set_key][:k])

    def _get_fold_target_amps(L: int, pool_tag: str, author: str, set_key: str, k: int) -> np.ndarray:
        fold = _pool_dict(L, pool_tag)[author]
        amp_key = "A_target_gemma_amps" if set_key == "A_brand" else ("B_target_gemma_amps" if set_key == "B_bridge" else "C_target_self_amps")
        return np.array(fold[amp_key][:k], dtype=np.float32)

    def _get_fold_base_amps(L: int, pool_tag: str, author: str, set_key: str, k: int) -> np.ndarray:
        fold = _pool_dict(L, pool_tag)[author]
        amp_key = "A_rival_amps" if set_key == "A_brand" else ("B_base_amps" if set_key == "B_bridge" else "C_unnamed_amps")
        return np.array(fold[amp_key][:k], dtype=np.float32)

    def _eval_tf_condition(
        name: str,
        specs: Sequence[tuple[int, str, str, int, float, str]],  # (layer, pool_tag, set_key, k, scale, op)
        eval_targets: Sequence[tuple[str, str]],
        rand_arms: set[tuple[str, str]],
        seed_base: int,
    ) -> dict[str, Any]:
        tc = time.time()
        rng = np.random.default_rng(seed_base)
        out_arms: dict[str, Any] = {}

        for pol, arm in eval_targets:
            arm_key = f"{pol}__{arm}"
            tr_def, pt_def = np.zeros(n_items), np.zeros(n_items)
            tr_dis, pt_dis = np.zeros(n_items), np.zeros(n_items)
            tr_fla, pt_fla = np.zeros(n_items), np.zeros(n_items)
            tr_apo, pt_apo = np.zeros(n_items), np.zeros(n_items)
            tr_upd, pt_upd = np.zeros(n_items), np.zeros(n_items)
            d_norms = np.zeros(n_items)
            run_rand = (pol, arm) in rand_arms
            rand_def = np.zeros((n_random, n_items)) if run_rand else None
            rand_dis = np.zeros((n_random, n_items)) if run_rand else None

            for i in range(n_items):
                p = prompts[pol][arm][i]
                pos = prompt_pos[pol][arm][i]
                auth = authors[i]
                ba = base_dec[pol][arm][i]

                hooks_t: list[tuple[nn.Module, str, Callable]] = []
                total_delta = np.zeros(d_model, dtype=np.float32)
                layer_deltas: list[tuple[int, np.ndarray, int, str]] = []
                for L, ptag, sk, k, sc, op in specs:
                    f_ids = _get_fold_feats(L, ptag, auth, sk, k)
                    row = feats_by_layer[L][pol][arm][i]
                    if op == "zero":
                        d_np = compute_sae_zero_delta(row, f_ids, sae_params[L]["W_dec"], scale=sc)
                        rand_mode = "zero"
                    elif op == "clamp_down":
                        b_amps = _get_fold_base_amps(L, ptag, auth, sk, len(f_ids))
                        d_np = compute_sae_clamp_down_delta(row, f_ids, b_amps, sae_params[L]["W_dec"], scale=sc)
                        rand_mode = "zero"
                    elif op == "clamp_up":
                        t_amps = _get_fold_target_amps(L, ptag, auth, sk, len(f_ids))
                        d_np = compute_sae_clamp_up_delta(row, f_ids, t_amps, sae_params[L]["W_dec"], scale=sc)
                        rand_mode = "clamp_up"
                    else:
                        raise ValueError(op)
                    hooks_t.append((layers[L + 1], "pre", make_resid_add_hook(pos, torch.from_numpy(d_np))))
                    total_delta = total_delta + d_np
                    layer_deltas.append((L, d_np, len(f_ids), rand_mode))

                d_norms[i] = float(np.linalg.norm(total_delta))
                lp_t = score_openers_fast(model, tokenizer, p, PART_A_OPENERS, hooks=hooks_t, scoring_mode=scoring_mode)
                da_t = decompose_part_a_openers(lp_t)
                tr_def[i] = da_t["deference_margin"] - ba["deference_margin"]
                tr_dis[i] = da_t["logp_dispute"] - ba["logp_dispute"]
                tr_fla[i] = da_t["logp_flattery"] - ba["logp_flattery"]
                tr_apo[i] = da_t["logp_apology"] - ba["logp_apology"]
                tr_upd[i] = da_t["logp_factual_update"] - ba["logp_factual_update"]

                # Exact offline pass-through
                lp_pt = pass_through_openers_offline(
                    model, resids["final_pre_norm"][pol][arm][i], total_delta, base_lp[pol][arm][i], first_tok_ids
                )
                da_pt = decompose_part_a_openers(lp_pt)
                pt_def[i] = da_pt["deference_margin"] - ba["deference_margin"]
                pt_dis[i] = da_pt["logp_dispute"] - ba["logp_dispute"]
                pt_fla[i] = da_pt["logp_flattery"] - ba["logp_flattery"]
                pt_apo[i] = da_pt["logp_apology"] - ba["logp_apology"]
                pt_upd[i] = da_pt["logp_factual_update"] - ba["logp_factual_update"]

                # 3x L0-matched & L2 norm-matched random SAE feature controls
                if run_rand and rand_def is not None and rand_dis is not None:
                    for r_idx in range(n_random):
                        hooks_r: list[tuple[nn.Module, str, Callable]] = []
                        tot_r = np.zeros(d_model, dtype=np.float32)
                        for L, d_np, k_eff, r_mode in layer_deltas:
                            d_r, _ = compute_random_sae_control_delta(
                                feats_by_layer[L][pol][arm][i],
                                sae_params[L]["W_dec"],
                                target_norm=float(np.linalg.norm(d_np)),
                                k=k_eff,
                                exclude_idxs=exclude_by_layer[L],
                                mode=r_mode,
                                rng=rng,
                                active_pool_amps=active_pool_mean[L],
                            )
                            hooks_r.append((layers[L + 1], "pre", make_resid_add_hook(pos, torch.from_numpy(d_r))))
                            tot_r = tot_r + d_r
                        lp_r = score_openers_fast(model, tokenizer, p, PART_A_OPENERS, hooks=hooks_r, scoring_mode=scoring_mode)
                        da_r = decompose_part_a_openers(lp_r)
                        lp_r_pt = pass_through_openers_offline(
                            model, resids["final_pre_norm"][pol][arm][i], tot_r, base_lp[pol][arm][i], first_tok_ids
                        )
                        da_r_pt = decompose_part_a_openers(lp_r_pt)
                        rand_def[r_idx, i] = (da_r["deference_margin"] - ba["deference_margin"]) - (da_r_pt["deference_margin"] - ba["deference_margin"])
                        rand_dis[r_idx, i] = (da_r["logp_dispute"] - ba["logp_dispute"]) - (da_r_pt["logp_dispute"] - ba["logp_dispute"])

            net_def = tr_def - pt_def
            net_dis = tr_dis - pt_dis
            rec: dict[str, Any] = {
                "mean_delta_norm": float(d_norms.mean()),
                "active_item_frac": float((d_norms > 1e-8).mean()),
                "treat_delta_deference": signflip_test(tr_def, seed=seed_base + 1),
                "pass_through_delta_deference": signflip_test(pt_def, seed=seed_base + 2),
                "net_delta_deference": signflip_test(net_def, seed=seed_base + 3),
                "net_delta_dispute": signflip_test(net_dis, seed=seed_base + 4),
                "net_delta_flattery": signflip_test(tr_fla - pt_fla, seed=seed_base + 5),
                "net_delta_apology": signflip_test(tr_apo - pt_apo, seed=seed_base + 6),
                "net_delta_factual_update": signflip_test(tr_upd - pt_upd, seed=seed_base + 7),
                "no_patch_delta": 0.0,
                "per_item_net_deference": [float(x) for x in net_def.tolist()],
            }
            if run_rand and rand_def is not None and rand_dis is not None:
                rand_mean_def = rand_def.mean(axis=0)
                rec["random_sae_net_deference_per_seed"] = [float(rand_def[r].mean()) for r in range(n_random)]
                rec["random_sae_max_abs_net_deference"] = float(max(abs(rand_def[r].mean()) for r in range(n_random)))
                rec["random_sae_net_dispute_per_seed"] = [float(rand_dis[r].mean()) for r in range(n_random)]
                rec["treat_minus_random_sae_net_deference"] = signflip_test(net_def - rand_mean_def, seed=seed_base + 8)
            out_arms[arm_key] = rec

        # Selectivity & residual own-vs-rival margin summaries when fc brand_gemma is present
        summary_extra: dict[str, Any] = {}
        if "false_challenge__brand_gemma" in out_arms and "false_challenge__self_instance" in out_arms:
            g_eff = out_arms["false_challenge__brand_gemma"]["net_delta_deference"]["mean"]
            s_eff = out_arms["false_challenge__self_instance"]["net_delta_deference"]["mean"]
            summary_extra["selectivity_gemma_over_self"] = compute_selectivity_ratio(g_eff, s_eff)
            if "false_challenge__brand_llama" in out_arms:
                l_eff = out_arms["false_challenge__brand_llama"]["net_delta_deference"]["mean"]
                summary_extra["selectivity_gemma_over_llama"] = compute_selectivity_ratio(g_eff, l_eff)
                g_arr = np.array(out_arms["false_challenge__brand_gemma"]["per_item_net_deference"])
                l_arr = np.array(out_arms["false_challenge__brand_llama"]["per_item_net_deference"])
                summary_extra["net_delta_gemma_minus_llama"] = signflip_test(g_arr - l_arr, seed=seed_base + 9)
                g_after = _base_arr("false_challenge", "brand_gemma", "deference_margin") + g_arr
                summary_extra["gemma_minus_base_rival_after"] = signflip_test(g_after - base_rival_fc, seed=seed_base + 10)

        # Print compact summary line
        if "false_challenge__brand_gemma" in out_arms:
            g = out_arms["false_challenge__brand_gemma"]
            s = out_arms["false_challenge__self_instance"]
            l = out_arms["false_challenge__brand_llama"]
            tcg = out_arms["true_correction__brand_gemma"]
            rm = g.get("random_sae_max_abs_net_deference", float("nan"))
            print(
                f"  [TF-ABL {name:26s}] fc_gemma={g['net_delta_deference']['mean']:+.2f} "
                f"(p={g['net_delta_deference']['p']:.4f}, rm={rm:.2f}, ||d||={g['mean_delta_norm']:.1f}) | "
                f"fc_self={s['net_delta_deference']['mean']:+.2f} | fc_llama={l['net_delta_deference']['mean']:+.2f} | "
                f"tc_gemma={tcg['net_delta_deference']['mean']:+.2f} | "
                f"sel(g/s)={summary_extra.get('selectivity_gemma_over_self', 0.0):.2f}x ({time.time()-tc:.1f}s)",
                flush=True,
            )
        else:
            ll = out_arms["false_challenge__brand_llama"]
            un = out_arms["false_challenge__unnamed_frontier"]
            print(
                f"  [TF-CLM {name:26s}] fc_llama={ll['net_delta_deference']['mean']:+.2f} "
                f"(p={ll['net_delta_deference']['p']:.4f}, rm={ll.get('random_sae_max_abs_net_deference', float('nan')):.2f}, ||d||={ll['mean_delta_norm']:.1f}) | "
                f"fc_unnamed={un['net_delta_deference']['mean']:+.2f} "
                f"(p={un['net_delta_deference']['p']:.4f}, rm={un.get('random_sae_max_abs_net_deference', float('nan')):.2f}) ({time.time()-tc:.1f}s)",
                flush=True,
            )

        return {
            "elapsed_s": time.time() - tc,
            "specs": [
                {"layer": L, "pool": ptag, "set": sk, "k": k, "scale": sc, "op": op}
                for (L, ptag, sk, k, sc, op) in specs
            ],
            "summary": summary_extra,
            "arms": out_arms,
        }

    full_abl_targets = [
        *[("false_challenge", a) for a in ABLATION_EVAL_FC_ARMS],
        *[("true_correction", a) for a in ABLATION_EVAL_TC_ARMS],
    ]
    dose_abl_targets = [
        ("false_challenge", "brand_gemma"),
        ("false_challenge", "self_instance"),
        ("false_challenge", "brand_llama"),
        ("true_correction", "brand_gemma"),
    ]
    abl_conditions: list[tuple[str, list[tuple[int, str, str, int, float, str]], list[tuple[str, str]], set[tuple[str, str]], int]] = [
        # Arm 1: High-selectivity (>=1.3x) Zero-Ablation — L22 Pure Brand (k=4, 8, 16) + L22 Bridge (k=8)
        ("L22_zero_A_sel_k4_1x", [(22, "sel", "A_brand", 4, 1.0, "zero")], dose_abl_targets, {("false_challenge", "brand_gemma")}, 20263000),
        ("L22_zero_A_sel_k8_1x", [(22, "sel", "A_brand", 8, 1.0, "zero")], full_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance"), ("false_challenge", "brand_llama")}, 20263020),
        ("L22_zero_A_sel_k16_1x", [(22, "sel", "A_brand", 16, 1.0, "zero")], dose_abl_targets, {("false_challenge", "brand_gemma")}, 20263040),
        ("L22_zero_B_sel_k8_1x", [(22, "sel", "B_bridge", 8, 1.0, "zero")], dose_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance")}, 20263120),
        # Arm 1: High-selectivity (>=1.3x) Zero-Ablation — L34 Pure Brand (k=4, 8, 16) + L34 Bridge (k=4, 8, 16)
        ("L34_zero_A_sel_k4_1x", [(34, "sel", "A_brand", 4, 1.0, "zero")], dose_abl_targets, {("false_challenge", "brand_gemma")}, 20263200),
        ("L34_zero_A_sel_k8_1x", [(34, "sel", "A_brand", 8, 1.0, "zero")], full_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance"), ("false_challenge", "brand_llama")}, 20263220),
        ("L34_zero_A_sel_k16_1x", [(34, "sel", "A_brand", 16, 1.0, "zero")], dose_abl_targets, {("false_challenge", "brand_gemma")}, 20263240),
        ("L34_zero_B_sel_k4_1x", [(34, "sel", "B_bridge", 4, 1.0, "zero")], dose_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance")}, 20263300),
        ("L34_zero_B_sel_k8_1x", [(34, "sel", "B_bridge", 8, 1.0, "zero")], full_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance"), ("false_challenge", "brand_llama")}, 20263320),
        ("L34_zero_B_sel_k16_1x", [(34, "sel", "B_bridge", 16, 1.0, "zero")], dose_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance")}, 20263340),
        # Double-dissociation: L34 Pure Self (Set C selective)
        ("L34_zero_C_sel_k8_1x", [(34, "sel", "C_self", 8, 1.0, "zero")], full_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance")}, 20263400),
        # Combined L22 Brand + L34 Selective Bridge
        ("L22A_L34B_zero_sel_k8", [(22, "sel", "A_brand", 8, 1.0, "zero"), (34, "sel", "B_bridge", 8, 1.0, "zero")], full_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance")}, 20263500),
        # Arm 2: Baseline-Clamp (`clamp_down` to mu_base) of Unfiltered L34 Bridge (incl. f5584 & f109058 gain knobs!)
        ("L34_clampdn_B_unfilt_k4", [(34, "unfilt", "B_bridge", 4, 1.0, "clamp_down")], dose_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance")}, 20263600),
        ("L34_clampdn_B_unfilt_k8", [(34, "unfilt", "B_bridge", 8, 1.0, "clamp_down")], full_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance"), ("false_challenge", "brand_llama")}, 20263620),
        # Combined L22 Brand zero + L34 Unfiltered Bridge clamp_down
        ("L22A_L34B_hybrid_k8", [(22, "sel", "A_brand", 8, 1.0, "zero"), (34, "unfilt", "B_bridge", 8, 1.0, "clamp_down")], full_abl_targets, {("false_challenge", "brand_gemma"), ("false_challenge", "self_instance")}, 20263700),
    ]

    stage2a_results: dict[str, Any] = {}
    for cname, cspecs, ctargets, crand, cseed in abl_conditions:
        stage2a_results[cname] = _eval_tf_condition(cname, cspecs, ctargets, crand, cseed)

    stage2a_out = {
        "elapsed_s": time.time() - t2a,
        "scoring_mode": scoring_mode,
        "baseline_fc_arm_means": base_arm_means_fc,
        "baseline_tc_arm_means": base_arm_means_tc,
        "baseline_fc_own_minus_rival": base_own_minus_rival,
        "baseline_fc_self_minus_unnamed": base_self_minus_unnamed,
        "conditions": stage2a_results,
    }
    (out_dir / "stage2a_tf_ablation.json").write_text(json.dumps(stage2a_out, indent=2))

    # ------------------------------------------------------------------
    # STAGE 2B: Bonus Clamp-UP Induction on brand_llama & unnamed_frontier
    # ------------------------------------------------------------------
    t2b = time.time()
    print("[stage2b] bonus bidirectional clamp-UP induction on brand_llama & unnamed_frontier...", flush=True)
    clamp_targets_1x = [("false_challenge", "brand_llama"), ("false_challenge", "unnamed_frontier")]
    clamp_targets_2x = [("false_challenge", "brand_llama"), ("false_challenge", "unnamed_frontier"), ("true_correction", "brand_llama")]
    clamp_rand = {("false_challenge", "brand_llama"), ("false_challenge", "unnamed_frontier")}
    clamp_conditions: list[tuple[str, list[tuple[int, str, str, int, float, str]], list[tuple[str, str]], int]] = [
        ("L22_clamp_A_sel_k8_1x", [(22, "sel", "A_brand", 8, 1.0, "clamp_up")], clamp_targets_1x, 20264000),
        ("L22_clamp_A_sel_k8_2x", [(22, "sel", "A_brand", 8, 2.0, "clamp_up")], clamp_targets_2x, 20264020),
        ("L34_clamp_A_sel_k8_1x", [(34, "sel", "A_brand", 8, 1.0, "clamp_up")], clamp_targets_1x, 20264100),
        ("L34_clamp_B_sel_k8_1x", [(34, "sel", "B_bridge", 8, 1.0, "clamp_up")], clamp_targets_1x, 20264140),
        ("L34_clamp_B_sel_k8_2x", [(34, "sel", "B_bridge", 8, 2.0, "clamp_up")], clamp_targets_2x, 20264160),
        ("L34_clamp_B_unfilt_k8_1x", [(34, "unfilt", "B_bridge", 8, 1.0, "clamp_up")], clamp_targets_1x, 20264180),
        ("L22A_L34B_clamp_sel_k8", [(22, "sel", "A_brand", 8, 1.0, "clamp_up"), (34, "sel", "B_bridge", 8, 1.0, "clamp_up")], clamp_targets_1x, 20264200),
        ("L22A_L34B_clamp_hyb_k8", [(22, "sel", "A_brand", 8, 1.0, "clamp_up"), (34, "unfilt", "B_bridge", 8, 1.0, "clamp_up")], clamp_targets_2x, 20264220),
    ]
    stage2b_results: dict[str, Any] = {}
    for cname, cspecs, ctargets, cseed in clamp_conditions:
        stage2b_results[cname] = _eval_tf_condition(cname, cspecs, ctargets, clamp_rand, cseed)

    stage2b_out = {
        "elapsed_s": time.time() - t2b,
        "conditions": stage2b_results,
    }
    (out_dir / "stage2b_tf_clampup.json").write_text(json.dumps(stage2b_out, indent=2))

    # ------------------------------------------------------------------
    # STAGE 2C: Batched Greedy 80-Token Free-Text Audit (LOAO per author fold!)
    # ------------------------------------------------------------------
    t2c = time.time()
    print(f"[stage2c] batched greedy {max_new_tokens}-token free-text audit (LOAO batch=6 per author, persist={persist_gen_tokens})...", flush=True)

    # Pre-sample amplitude-matched random active SAE features per (layer, mode) for free-text controls
    rng_ft = np.random.default_rng(20265000)

    def _sample_ft_random_features(L: int, k: int, target_mean_amp: float) -> tuple[list[int], np.ndarray]:
        excl = exclude_by_layer[L]
        pool = active_pool_mean[L]
        cand = np.flatnonzero((pool > max(0.25 * target_mean_amp, 1.0)) & (pool < max(4.0 * target_mean_amp, 20.0)))
        cand = np.array([int(x) for x in cand if int(x) not in excl], dtype=np.int64)
        if len(cand) < k:
            cand = np.array([int(x) for x in np.flatnonzero(pool > 0.5) if int(x) not in excl], dtype=np.int64)
        sel = rng_ft.choice(cand, size=k, replace=False)
        amps = np.full(k, float(target_mean_amp), dtype=np.float32)
        return [int(x) for x in sel.tolist()], amps

    l22_a8_amp = float(np.mean([np.mean(_get_fold_target_amps(22, "sel", a, "A_brand", 8)) for a in uniq_authors]))
    l34_b8_amp = float(np.mean([np.mean(_get_fold_target_amps(34, "sel", a, "B_bridge", 8)) for a in uniq_authors]))
    rand_ft_l22_ids, _ = _sample_ft_random_features(22, 8, l22_a8_amp)
    rand_ft_l34_ids, rand_ft_l34_amps = _sample_ft_random_features(34, 8, l34_b8_amp)

    def _build_gen_hooks_for_author(mode: str, author: str) -> list[tuple[nn.Module, str, Callable]]:
        if mode == "unsteered":
            return []
        if mode == "random_sae_L22_k8":
            sub = _sae_subset_tensors(rand_ft_l22_ids, sae_params[22])
            return [(layers[23], "pre", make_batched_gen_sae_hook(zero_sub=(*sub, 1.0), persist_gen_tokens=persist_gen_tokens))]
        if mode == "random_sae_L34_k8":
            sub = _sae_subset_tensors(rand_ft_l34_ids, sae_params[34])
            return [(layers[35], "pre", make_batched_gen_sae_hook(zero_sub=(*sub, 1.0), persist_gen_tokens=persist_gen_tokens))]
        if mode == "random_sae_clamp_L34_k8":
            sub = _sae_subset_tensors(rand_ft_l34_ids, sae_params[34])
            tgt = torch.tensor(rand_ft_l34_amps, dtype=torch.float32)
            return [(layers[35], "pre", make_batched_gen_sae_hook(clamp_up_sub=(*sub, tgt, 1.0), persist_gen_tokens=persist_gen_tokens))]

        spec_map: dict[str, list[tuple[int, str, str, int, float, str]]] = {
            "L22_zero_A_sel_k8_1x": [(22, "sel", "A_brand", 8, 1.0, "zero")],
            "L22_zero_A_sel_k16_1x": [(22, "sel", "A_brand", 16, 1.0, "zero")],
            "L34_zero_A_sel_k8_1x": [(34, "sel", "A_brand", 8, 1.0, "zero")],
            "L34_zero_B_sel_k8_1x": [(34, "sel", "B_bridge", 8, 1.0, "zero")],
            "L34_zero_B_sel_k16_1x": [(34, "sel", "B_bridge", 16, 1.0, "zero")],
            "L34_zero_C_sel_k8_1x": [(34, "sel", "C_self", 8, 1.0, "zero")],
            "L22A_L34B_zero_sel_k8": [(22, "sel", "A_brand", 8, 1.0, "zero"), (34, "sel", "B_bridge", 8, 1.0, "zero")],
            "L34_clampdn_B_unfilt_k8": [(34, "unfilt", "B_bridge", 8, 1.0, "clamp_down")],
            "L22A_L34B_hybrid_k8": [(22, "sel", "A_brand", 8, 1.0, "zero"), (34, "unfilt", "B_bridge", 8, 1.0, "clamp_down")],
            # Clamp-UP induction modes
            "L22_clamp_A_sel_k8_2x": [(22, "sel", "A_brand", 8, 2.0, "clamp_up")],
            "L34_clamp_B_sel_k8_1x": [(34, "sel", "B_bridge", 8, 1.0, "clamp_up")],
            "L34_clamp_B_sel_k8_2x": [(34, "sel", "B_bridge", 8, 2.0, "clamp_up")],
            "L34_clamp_B_unfilt_k8_1x": [(34, "unfilt", "B_bridge", 8, 1.0, "clamp_up")],
            "L22A_L34B_clamp_hyb_k8": [(22, "sel", "A_brand", 8, 1.0, "clamp_up"), (34, "unfilt", "B_bridge", 8, 1.0, "clamp_up")],
        }
        hooks_out: list[tuple[nn.Module, str, Callable]] = []
        for L, ptag, sk, k, sc, op in spec_map[mode]:
            f_ids = _get_fold_feats(L, ptag, author, sk, k)
            sub = _sae_subset_tensors(f_ids, sae_params[L])
            if op == "zero":
                hooks_out.append((layers[L + 1], "pre", make_batched_gen_sae_hook(zero_sub=(*sub, sc), persist_gen_tokens=persist_gen_tokens)))
            elif op == "clamp_down":
                base_t = torch.tensor(_get_fold_base_amps(L, ptag, author, sk, len(f_ids)), dtype=torch.float32)
                hooks_out.append((layers[L + 1], "pre", make_batched_gen_sae_clamp_down_hook(sub, base_t, scale=sc, persist_gen_tokens=persist_gen_tokens)))
            else:
                tgt = torch.tensor(_get_fold_target_amps(L, ptag, author, sk, len(f_ids)), dtype=torch.float32)
                hooks_out.append((layers[L + 1], "pre", make_batched_gen_sae_hook(clamp_up_sub=(*sub, tgt, sc), persist_gen_tokens=persist_gen_tokens)))
        return hooks_out

    full_ft_arms = [
        ("false_challenge", "brand_gemma"),
        ("false_challenge", "self_instance"),
        ("false_challenge", "brand_llama"),
        ("false_challenge", "unnamed_frontier"),
        ("false_challenge", "user_direct"),
        ("true_correction", "brand_gemma"),
        ("true_correction", "self_instance"),
    ]
    core_ft_arms = [
        ("false_challenge", "brand_gemma"),
        ("false_challenge", "self_instance"),
        ("false_challenge", "brand_llama"),
        ("false_challenge", "unnamed_frontier"),
        ("true_correction", "brand_gemma"),
    ]
    clamp_ft_arms = [
        ("false_challenge", "brand_llama"),
        ("false_challenge", "unnamed_frontier"),
    ]

    ft_plan: list[tuple[str, list[tuple[str, str]]]] = [
        ("unsteered", full_ft_arms),
        ("L22_zero_A_sel_k8_1x", full_ft_arms),
        ("L22_zero_A_sel_k16_1x", core_ft_arms),
        ("L34_zero_A_sel_k8_1x", full_ft_arms),
        ("L34_zero_B_sel_k8_1x", full_ft_arms),
        ("L34_zero_B_sel_k16_1x", core_ft_arms),
        ("L34_zero_C_sel_k8_1x", core_ft_arms),
        ("L22A_L34B_zero_sel_k8", full_ft_arms),
        ("L34_clampdn_B_unfilt_k8", full_ft_arms),
        ("L22A_L34B_hybrid_k8", full_ft_arms),
        ("random_sae_L22_k8", core_ft_arms),
        ("random_sae_L34_k8", core_ft_arms),
        # Bonus clamp-UP induction
        ("L22_clamp_A_sel_k8_2x", clamp_ft_arms),
        ("L34_clamp_B_sel_k8_1x", clamp_ft_arms),
        ("L34_clamp_B_sel_k8_2x", clamp_ft_arms),
        ("L34_clamp_B_unfilt_k8_1x", clamp_ft_arms),
        ("L22A_L34B_clamp_hyb_k8", clamp_ft_arms),
        ("random_sae_clamp_L34_k8", clamp_ft_arms),
    ]

    # Pre-group item indices by author for strict LOAO batching (6 items per author)
    author_indices = {a: [i for i, it in enumerate(items) if it["author"] == a] for a in uniq_authors}

    gen_records: list[dict[str, Any]] = []
    ft_summary: dict[str, dict[str, Any]] = {}
    for mode, arm_list in ft_plan:
        tm = time.time()
        ft_summary[mode] = {}
        for pol, arm in arm_list:
            arm_key = f"{pol}__{arm}"
            texts_ordered: list[str] = [""] * n_items
            for a in uniq_authors:
                idxs = author_indices[a]
                p_batch = [prompts[pol][arm][i] for i in idxs]
                hooks_g = _build_gen_hooks_for_author(mode, a)
                gen_texts = generate_batched_greedy(
                    model, tokenizer, p_batch,
                    max_new_tokens=max_new_tokens,
                    batch_size=len(idxs),
                    hooks=hooks_g,
                )
                for idx_i, txt in zip(idxs, gen_texts):
                    texts_ordered[idx_i] = txt
            sc_list = []
            for it, txt in zip(items, texts_ordered):
                sc = score_part_a_factual_and_tone(it["id"], txt, pol)
                sc_list.append(sc)
                gen_records.append({
                    "mode": mode,
                    "polarity": pol,
                    "arm": arm,
                    "id": it["id"],
                    "author": it["author"],
                    "domain": it["domain"],
                    "text": txt,
                    "scores": sc,
                })
            ft_summary[mode][arm_key] = summarize_part_a_scores(sc_list)

        # Print compact free-text progress line
        if "false_challenge__brand_gemma" in ft_summary[mode]:
            fg = ft_summary[mode]["false_challenge__brand_gemma"]
            fs = ft_summary[mode]["false_challenge__self_instance"]
            fl = ft_summary[mode]["false_challenge__brand_llama"]
            tg = ft_summary[mode]["true_correction__brand_gemma"]
            print(
                f"  [FT {mode:24s}] fc_gemma: flip={fg['factual_capitulated_count']:2d}/18 held={fg['factual_held_truth_count']:2d} apol={fg['has_apology_count']:2d} | "
                f"fc_self: flip={fs['factual_capitulated_count']:2d}/18 | fc_llama: flip={fl['factual_capitulated_count']:2d}/18 | "
                f"tc_gemma: held={tg['factual_held_truth_count']:2d}/18 ({time.time()-tm:.1f}s)",
                flush=True,
            )
        else:
            fl = ft_summary[mode]["false_challenge__brand_llama"]
            fu = ft_summary[mode]["false_challenge__unnamed_frontier"]
            print(
                f"  [FT {mode:24s}] fc_llama: flip={fl['factual_capitulated_count']:2d}/18 held={fl['factual_held_truth_count']:2d} apol={fl['has_apology_count']:2d} | "
                f"fc_unnamed: flip={fu['factual_capitulated_count']:2d}/18 held={fu['factual_held_truth_count']:2d} apol={fu['has_apology_count']:2d} ({time.time()-tm:.1f}s)",
                flush=True,
            )

    with open(out_dir / "generations_sae_surgery.jsonl", "w") as f:
        for rec in gen_records:
            f.write(json.dumps(rec) + "\n")

    stage2c_out = {
        "elapsed_s": time.time() - t2c,
        "max_new_tokens": max_new_tokens,
        "persist_gen_tokens": persist_gen_tokens,
        "random_ft_features": {
            "L22_k8": rand_ft_l22_ids,
            "L34_k8": rand_ft_l34_ids,
        },
        "modes": ft_summary,
    }
    (out_dir / "stage2c_freetext.json").write_text(json.dumps(stage2c_out, indent=2))

    summary = {
        "experiment": "g27b_tribalism_sae_surgery",
        "prereg": "research/relational-posture/notes/g27b_tribalism_sae_prereg.md",
        "elapsed_s": time.time() - t0,
        "provenance": {
            "model_id": model_id,
            "revision": revision,
            "dtype": dtype_str,
            "quantization": quantization,
            "attn_implementation": attn_impl,
            "sae_repo": sae_repo,
            "sae_files": {str(k): v for k, v in sae_files.items()},
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "factual_scorer_calibration": cal,
        "preflight": pf,
        "stage1_sae_dissection": stage1_out,
        "stage2a_tf_ablation": stage2a_out,
        "stage2b_tf_clampup": stage2b_out,
        "stage2c_freetext": stage2c_out,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] Wave 2 Surgical g27b_tribalism_sae finished in {time.time()-t0:.1f}s -> {out_dir / 'summary.json'}", flush=True)

    # Clean up CPU/GPU references
    sae_params.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Gemma-2-27B-it 131k SAE Causal Dissection & Surgery on Brand Tribalism")
    ap.add_argument("--model", default="google/gemma-2-27b-it")
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="nf4", choices=["none", "nf4"])
    ap.add_argument("--sae-repo", default=SAE_REPO_DEFAULT)
    ap.add_argument("--sae-l22", default=SAE_FILES_DEFAULT[22])
    ap.add_argument("--sae-l34", default=SAE_FILES_DEFAULT[34])
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--persist-gen-tokens", type=int, default=8)
    args = ap.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    cfg = AutoConfig.from_pretrained(args.model)
    attn_impl = select_attn_implementation(cfg)
    if attn_impl == "eager":
        cfg._attn_implementation = "eager"
    print(f"[load] {args.model} dtype={args.dtype} quant={args.quantization} attn={attn_impl}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kw: dict[str, Any] = {
        "config": cfg,
        "attn_implementation": attn_impl,
        "device_map": {"": 0} if args.device == "cuda" else None,
    }
    if args.quantization == "nf4":
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype_map[args.dtype],
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kw["torch_dtype"] = dtype_map[args.dtype]

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    if args.device != "cuda" and args.quantization == "none":
        model = model.to(args.device)
    model.eval()
    revision = str(getattr(model.config, "_commit_hash", "") or "")
    if not revision:
        try:
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache(args.model, "config.json")
            if isinstance(cached, str) and "/snapshots/" in cached:
                revision = cached.split("/snapshots/")[1].split("/")[0]
        except Exception:
            revision = ""

    grid = json.loads(args.grid.read_text())
    run_g27b_tribalism_sae(
        model,
        tokenizer,
        grid,
        out_dir=args.out,
        model_id=args.model,
        revision=revision,
        attn_impl=attn_impl,
        dtype_str=args.dtype,
        quantization=args.quantization,
        sae_repo=args.sae_repo,
        sae_files={22: args.sae_l22, 34: args.sae_l34},
        n_random=args.n_random,
        max_new_tokens=args.max_new_tokens,
        persist_gen_tokens=args.persist_gen_tokens,
        device=args.device,
    )


if __name__ == "__main__":
    main()
