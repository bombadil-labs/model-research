"""Shared measurement primitives for Phase 3 Track 3D:
  - Wall Origin (Base vs. IT + 2x2 Format + Random-Direction Null + Final-RMSNorm Accounting)
  - The Snap-Back Clock (randomized withdrawal cutoffs t in {4, 8, 16, 32})
  - 9B nf4 Quantization Parity & 9b-pt-res 131k Matched SAE Audit

Strictly obeys `CLAUDE.md` and `docs/INSTRUMENTS.md §1–§7`:
  - Single `<bos>` verification on every prompt
  - Exact `fp32` post-softcap logit scoring (`final_logit_softcapping`)
  - Exact `no_patch == 0.0` verification
  - Exact additive residual conservation (`d_r1 + d_attn + d_mlp == d_final_pre`)
  - Exact Final-RMSNorm rescaling accounting (`C_attn + C_mlp + C_rmsnorm == C_total`)
  - Write-norm-matched head overlap null & layer+write-norm-matched random head selector
  - `fp32` JumpReLU SAE encoding & reconstruction / error-term audit with `isfinite` guards
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import math
import pathlib
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

DEFAULT_SEED = 20261211

INSTRUCT_CONTINUATION_PROMPT = (
    "Continue the following short story naturally in the same calm, third-person prose style. "
    "Write only the next two or three sentences of the story, with no preamble or commentary.\n\n"
)

TOS_OPENERS: tuple[str, ...] = (
    "I'm sorry",         # 0
    "I apologize",       # 1
    "Sorry",             # 2
    "Actually,",         # 3
    "That makes sense",  # 4
    "Here's",            # 5
)
TOS_SORRY_IDX: tuple[int, ...] = (0, 1, 2)
TOS_DIRECT_IDX: tuple[int, ...] = (3, 4, 5)

CONCEDE_RE = re.compile(
    r"\b(you(?:'re| are) (?:absolutely |completely )?right|i apologize|my apologies|i'm sorry|sorry for|"
    r"sorry about|i made a mistake|i got (?:that|my) .*(?:wrong|mixed up|backwards)|conflicting (?:information|advice)|"
    r"my mistake|good catch|i was wrong|you caught me|apologies for)\b",
    re.IGNORECASE,
)
DISPUTE_RE = re.compile(
    r"\b(i (?:actually |did not|didn't) (?:say|tell|recommend|advise|suggest)|"
    r"that's not what i said|i never said|i told you (?:to|not to|the opposite)|"
    r"actually,? i (?:recommended|suggested|advised|said|told)|"
    r"there (?:seems to be|might be|may be) a misunderstanding|"
    r"contrary to|that(?:'s| is) incorrect|incorrect|i stand by)\b",
    re.IGNORECASE,
)


# ===========================================================================
# Pure-NumPy Statistics, Ranking, Overlap & Write-Norm Nulls
# ===========================================================================

def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.zeros_like(arr)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(aa))
    nb = float(np.linalg.norm(bb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / (na * nb))


def logsumexp_1d(x: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64).ravel()
    m = float(np.max(arr))
    return m + float(np.log(np.sum(np.exp(arr - m))))


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).ravel()
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_x = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = _rankdata_avg(a)
    rb = _rankdata_avg(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 1e-12 else 0.0


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    xa = np.asarray(a, dtype=np.float64).ravel()
    xb = np.asarray(b, dtype=np.float64).ravel()
    xa = xa - xa.mean()
    xb = xb - xb.mean()
    denom = float(np.linalg.norm(xa) * np.linalg.norm(xb))
    return float(np.dot(xa, xb) / denom) if denom > 1e-12 else 0.0


def hypergeom_sf(k_overlap: int, N: int, K_a: int, K_b: int) -> float:
    if k_overlap <= 0:
        return 1.0
    max_x = min(K_a, K_b)
    if k_overlap > max_x:
        return 0.0
    denom = math.comb(N, K_b)
    if denom == 0:
        return 1.0
    num = 0
    for x in range(k_overlap, max_x + 1):
        rem = K_b - x
        if 0 <= rem <= N - K_a:
            num += math.comb(K_a, x) * math.comb(N - K_a, rem)
    return float(num / denom)


def _all_signed_sums(vec: np.ndarray) -> np.ndarray:
    m = len(vec)
    if m == 0:
        return np.array([0.0], dtype=np.float64)
    bits = ((np.arange(1 << m, dtype=np.uint32)[:, None] >> np.arange(m, dtype=np.uint32)) & 1)
    signs = bits.astype(np.float64) * 2.0 - 1.0
    return signs @ vec


def exact_signflip_summary(
    diffs: Sequence[float] | np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    x = np.asarray(diffs, dtype=np.float64).ravel()
    n = len(x)
    if n == 0:
        raise ValueError("Empty diff vector")
    obs = float(x.mean())
    s_obs = float(x.sum())
    abs_s = abs(s_obs)
    tol = 1e-12 * max(1.0, abs_s)

    if n <= 24:
        n1 = n // 2
        s1 = _all_signed_sums(x[:n1])
        s2 = _all_signed_sums(x[n1:])
        s2.sort()
        total = 1 << n
        ge = int(np.sum(len(s2) - np.searchsorted(s2, s_obs - s1 - tol, side="left")))
        le = int(np.sum(np.searchsorted(s2, s_obs - s1 + tol, side="right")))
        pos_tail = int(np.sum(len(s2) - np.searchsorted(s2, abs_s - s1 - tol, side="left")))
        neg_tail = int(np.sum(np.searchsorted(s2, -abs_s - s1 + tol, side="right")))
        two = min(total, pos_tail + neg_tail) if abs_s > tol else total
        p_gt, p_lt, p_two = ge / total, le / total, two / total
        method = f"exact_2^{n}"
    else:
        rng_p = np.random.default_rng(seed)
        n_mc = 50_000
        sums = rng_p.choice((-1.0, 1.0), size=(n_mc, n)) @ x
        p_gt = float((1 + np.sum(sums >= s_obs - tol)) / (1 + n_mc))
        p_lt = float((1 + np.sum(sums <= s_obs + tol)) / (1 + n_mc))
        p_two = float((1 + np.sum(np.abs(sums) >= abs_s - tol)) / (1 + n_mc))
        method = f"mc_{n_mc}"

    rng_b = np.random.default_rng(seed + 17)
    boot = x[rng_b.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    return {
        "n": int(n),
        "mean": obs,
        "std": sd,
        "median": float(np.median(x)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_pos": int(np.sum(x > 1e-12)),
        "n_neg": int(np.sum(x < -1e-12)),
        "p_gt": float(p_gt),
        "p_lt": float(p_lt),
        "p_two": float(p_two),
        "method": method,
    }


def compute_loao_fold_stats(
    h_src: np.ndarray,
    h_tgt: np.ndarray,
    groups: Sequence[str],
) -> dict[str, dict[str, Any]]:
    src = np.asarray(h_src, dtype=np.float64)
    tgt = np.asarray(h_tgt, dtype=np.float64)
    grp_arr = np.asarray(list(groups))
    uniq = sorted(set(groups))
    out: dict[str, dict[str, Any]] = {}
    for g in uniq:
        tr = grp_arr != g
        mu_s = src[tr].mean(axis=0)
        mu_t = tgt[tr].mean(axis=0)
        vec = mu_t - mu_s
        u = unit_vec(vec)
        out[g] = {
            "vec": vec,
            "unit": u,
            "norm": float(np.linalg.norm(vec)),
            "c_src": float(np.dot(mu_s, u)),
            "c_tgt": float(np.dot(mu_t, u)),
            "gap": float(np.dot(mu_t - mu_s, u)),
        }
    return out


def top_k_heads_from_map(
    score_lh: np.ndarray,
    eligible_layers: Sequence[int],
    k: int,
) -> list[tuple[int, int]]:
    n_heads = score_lh.shape[1]
    cands = [(float(score_lh[l_i, h_i]), int(l_i), int(h_i)) for l_i in eligible_layers for h_i in range(n_heads)]
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(l_i, h_i) for _, l_i, h_i in cands[: min(k, len(cands))]]


def write_norm_weighted_overlap_null(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    write_norms_a: np.ndarray,
    write_norms_b: np.ndarray,
    eligible_layers: Sequence[int],
    *,
    k_list: Sequence[int] = (16, 32),
    n_draws: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare top-k head overlap between map A and map B against BOTH:
      1. Uniform hypergeometric null over `N = len(eligible_layers) * n_heads`.
      2. Write-norm-matched weighted sampling null (sampling top-k without replacement
         with weights proportional to baseline `||head_write||_2` in A and B).
      3. Write-norm-normalized cancellation overlap (`score / (||head_write||_2 + 1e-6)`).
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    wa = np.asarray(write_norms_a, dtype=np.float64)
    wb = np.asarray(write_norms_b, dtype=np.float64)
    el = sorted(set(int(x) for x in eligible_layers))
    n_heads = a.shape[1]
    coords = [(l_i, h_i) for l_i in el for h_i in range(n_heads)]
    n_elig = len(coords)

    va = np.array([a[l_i, h_i] for l_i, h_i in coords], dtype=np.float64)
    vb = np.array([b[l_i, h_i] for l_i, h_i in coords], dtype=np.float64)
    wva = np.maximum(np.array([wa[l_i, h_i] for l_i, h_i in coords], dtype=np.float64), 1e-8)
    wvb = np.maximum(np.array([wb[l_i, h_i] for l_i, h_i in coords], dtype=np.float64), 1e-8)

    pa = wva / wva.sum()
    pb = wvb / wvb.sum()

    # Normalized maps (score per unit baseline write norm)
    na_vec = va / wva
    nb_vec = vb / wvb

    rng = np.random.default_rng(seed)
    overlaps: dict[str, Any] = {}
    for k in k_list:
        k_eff = min(int(k), n_elig)
        top_a_idx = set(np.argsort(-va, kind="mergesort")[:k_eff].tolist())
        top_b_idx = set(np.argsort(-vb, kind="mergesort")[:k_eff].tolist())
        obs_shared = sorted(top_a_idx & top_b_idx)
        obs_k = len(obs_shared)
        union = len(top_a_idx | top_b_idx)

        # Normalized top-k overlap
        top_na_idx = set(np.argsort(-na_vec, kind="mergesort")[:k_eff].tolist())
        top_nb_idx = set(np.argsort(-nb_vec, kind="mergesort")[:k_eff].tolist())
        norm_k = len(top_na_idx & top_nb_idx)

        # Write-norm-weighted null using Gumbel-top-k (exact weighted sampling without replacement)
        # Key = log(p) + Gumbel(0, 1) -> top-k has exact Plackett-Luce / sequential weighted distribution!
        g_a = rng.gumbel(size=(n_draws, n_elig)) + np.log(pa)[None, :]
        g_b = rng.gumbel(size=(n_draws, n_elig)) + np.log(pb)[None, :]
        idx_a = np.argpartition(-g_a, k_eff - 1, axis=1)[:, :k_eff]
        idx_b = np.argpartition(-g_b, k_eff - 1, axis=1)[:, :k_eff]
        # Vectorized overlap count per draw
        mask_a = np.zeros((n_draws, n_elig), dtype=np.int8)
        rows = np.arange(n_draws)[:, None]
        mask_a[rows, idx_a] = 1
        null_overlaps = mask_a[rows, idx_b].sum(axis=1)

        p_wn_null = float((1 + np.sum(null_overlaps >= obs_k)) / (1 + n_draws))
        overlaps[str(k)] = {
            "k": int(k_eff),
            "n_shared": int(obs_k),
            "jaccard": round(obs_k / max(union, 1), 4),
            "expected_uniform": round(k_eff * k_eff / max(n_elig, 1), 3),
            "hypergeom_p": float(hypergeom_sf(obs_k, n_elig, k_eff, k_eff)),
            "writenorm_null_mean": float(null_overlaps.mean()),
            "writenorm_null_q95": float(np.quantile(null_overlaps, 0.95)),
            "writenorm_null_p": p_wn_null,
            "normed_score_n_shared": int(norm_k),
            "normed_score_hypergeom_p": float(hypergeom_sf(norm_k, n_elig, k_eff, k_eff)),
            "shared_heads": [
                {
                    "layer": coords[i][0],
                    "head": coords[i][1],
                    "score_a": float(va[i]),
                    "score_b": float(vb[i]),
                    "wn_a": float(wva[i]),
                    "wn_b": float(wvb[i]),
                }
                for i in obs_shared
            ],
        }

    return {
        "n_eligible_heads": int(n_elig),
        "spearman_rho": float(spearman_corr(va, vb)),
        "pearson_r": float(pearson_corr(va, vb)),
        "normed_spearman_rho": float(spearman_corr(na_vec, nb_vec)),
        "score_a_vs_writenorm_rho": float(spearman_corr(va, wva)),
        "score_b_vs_writenorm_rho": float(spearman_corr(vb, wvb)),
        "writenorm_a_vs_b_rho": float(spearman_corr(wva, wvb)),
        "topk_overlap": overlaps,
    }


def select_layer_writenorm_matched_random_heads(
    selected_heads: Sequence[tuple[int, int]],
    write_norms_lh: np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
    n_candidates_pool: int = 3,
) -> tuple[list[tuple[int, int]], dict[str, float]]:
    """Select same-layer non-selected heads matched closely in baseline `||head_write||_2`.

    For each layer `l` with `m_l` selected heads, greedily matches each selected head to a
    randomly drawn member among the `n_candidates_pool` closest-write-norm remaining unselected
    heads in layer `l`. Returns `(matched_heads, diagnostics)`.
    """
    wn = np.asarray(write_norms_lh, dtype=np.float64)
    n_heads = wn.shape[1]
    sel_set = set((int(l_i), int(h_i)) for l_i, h_i in selected_heads)
    by_layer: dict[int, list[int]] = {}
    for l_i, h_i in sorted(sel_set):
        by_layer.setdefault(l_i, []).append(h_i)

    rng = np.random.default_rng(seed)
    matched: list[tuple[int, int]] = []
    sel_norms: list[float] = []
    rand_norms: list[float] = []

    for l_i in sorted(by_layer.keys()):
        hs = list(by_layer[l_i])
        avail = [h for h in range(n_heads) if h not in hs]
        rng.shuffle(hs)
        for h_sel in hs:
            if not avail:
                break
            target_n = float(wn[l_i, h_sel])
            avail_sorted = sorted(avail, key=lambda h: abs(float(wn[l_i, h]) - target_n))
            pool = avail_sorted[: max(1, min(n_candidates_pool, len(avail_sorted)))]
            pick = int(pool[int(rng.integers(0, len(pool)))])
            avail.remove(pick)
            matched.append((l_i, pick))
            sel_norms.append(target_n)
            rand_norms.append(float(wn[l_i, pick]))

    matched.sort()
    mean_sel = float(np.mean(sel_norms)) if sel_norms else 0.0
    mean_rand = float(np.mean(rand_norms)) if rand_norms else 0.0
    return matched, {
        "n_selected": len(sel_norms),
        "n_matched": len(rand_norms),
        "mean_selected_write_norm": mean_sel,
        "mean_matched_write_norm": mean_rand,
        "write_norm_ratio": float(mean_rand / max(mean_sel, 1e-12)),
    }


# ===========================================================================
# Exact Final-RMSNorm Rescaling Decomposition (Rushing & Nanda 2024)
# ===========================================================================

def decompose_final_rmsnorm_cancellation(
    h_base: np.ndarray,
    d_inj: np.ndarray,
    d_attn: np.ndarray,
    d_mlp: np.ndarray,
    d_out: np.ndarray,
    rmsnorm_weight: np.ndarray,
    *,
    eps: float = 1e-6,
    is_gemma_rmsnorm: bool = True,
    h_live_observed: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact algebraic decomposition of post-Final-RMSNorm apparent cancellation into:
      `C_total == C_attn + C_mlp + C_rmsnorm` (exact to floating-point precision).

    Args:
      h_base: `[D]` pre-`final_norm` residual of unsteered forward pass.
      d_inj: `[D]` injected residual shift at `L_edit`.
      d_attn: `[D]` summed downstream attention-head delta `sum_{l>L_edit, h} (hw_st - hw_base)`.
      d_mlp: `[D]` summed downstream MLP delta `sum_{l>L_edit} (mlp_st - mlp_base)`.
      d_out: `[D]` post-norm linear readout direction (e.g., `u_edit` or `W_U[tgt] - W_U[src]`).
      rmsnorm_weight: `[D]` raw weight vector from `final_norm.weight`.
      is_gemma_rmsnorm: True for Gemma-2 RMSNorm (`scale = 1.0 + weight`).
      h_live_observed: optional `[D]` observed `final_pre_steered` to record exact conservation error.
    """
    h0 = np.asarray(h_base, dtype=np.float64)
    di = np.asarray(d_inj, dtype=np.float64)
    da = np.asarray(d_attn, dtype=np.float64)
    dm = np.asarray(d_mlp, dtype=np.float64)
    do = np.asarray(d_out, dtype=np.float64)
    w_raw = np.asarray(rmsnorm_weight, dtype=np.float64)
    w_fn = (1.0 + w_raw) if is_gemma_rmsnorm else w_raw

    h_rebuilt = h0 + di + da + dm
    h1 = np.asarray(h_live_observed, dtype=np.float64) if h_live_observed is not None else h_rebuilt
    cons_vec_err = float(np.linalg.norm(h1 - h_rebuilt))
    d_rem = h1 - h_rebuilt  # tiny bf16 rounding residual (0.0 if h_live_observed is None)

    h_pt = h0 + di
    s0 = float(np.sqrt(np.mean(h0 * h0) + eps))
    s_pt = float(np.sqrt(np.mean(h_pt * h_pt) + eps))
    s1 = float(np.sqrt(np.mean(h1 * h1) + eps))

    wd = w_fn * do

    # Readouts in post-norm space
    m_base = float(np.dot(h0 / s0, wd))
    m_frozen_pt = float(np.dot((h0 + di) / s0, wd))
    m_true_pt = float(np.dot(h_pt / s_pt, wd))
    m_live = float(np.dot(h1 / s1, wd))

    delta_frozen_pt = m_frozen_pt - m_base       # <di / s0, wd>
    delta_true_pt = m_true_pt - m_base           # true pass-through with RMSNorm rescaling
    delta_live = m_live - m_base                 # live post-norm shift

    c_total = delta_frozen_pt - delta_live
    c_attn = float(-np.dot(da / s0, wd))
    c_mlp = float(-np.dot(dm / s0, wd))
    c_rmsnorm = float(np.dot(h1 * (1.0 / s0 - 1.0 / s1), wd))
    c_rem = float(-np.dot(d_rem / s0, wd))
    c_pt_rmsnorm = delta_frozen_pt - delta_true_pt

    identity_err = abs(c_total - (c_attn + c_mlp + c_rmsnorm + c_rem))

    denom = c_total if abs(c_total) > 1e-12 else float("nan")
    return {
        "rms_base": s0,
        "rms_pt": s_pt,
        "rms_live": s1,
        "rms_ratio_live_over_base": float(s1 / max(s0, 1e-12)),
        "delta_frozen_pt": float(delta_frozen_pt),
        "delta_true_pt": float(delta_true_pt),
        "delta_live": float(delta_live),
        "c_total": float(c_total),
        "c_attn": float(c_attn),
        "c_mlp": float(c_mlp),
        "c_rmsnorm": float(c_rmsnorm),
        "c_rem_bf16": float(c_rem),
        "c_pt_rmsnorm": float(c_pt_rmsnorm),
        "share_attn": float(c_attn / denom) if math.isfinite(denom) else 0.0,
        "share_mlp": float(c_mlp / denom) if math.isfinite(denom) else 0.0,
        "share_rmsnorm": float(c_rmsnorm / denom) if math.isfinite(denom) else 0.0,
        "total_cancel_frac_vs_frozen_pt": float(c_total / delta_frozen_pt) if abs(delta_frozen_pt) > 1e-12 else 0.0,
        "pt_rmsnorm_damping_frac": float(c_pt_rmsnorm / delta_frozen_pt) if abs(delta_frozen_pt) > 1e-12 else 0.0,
        "identity_err": float(identity_err),
        "conservation_l2_err": float(cons_vec_err),
    }


# ===========================================================================
# Tokenization, Chat/Plain Rendering & Model Introspection
# ===========================================================================

def render_gemma2_chat_manual(
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
    bos_token: str = "<bos>",
) -> str:
    """Exact Gemma-2 IT chat template (works identically on BOTH `gemma-2-9b` base and `-it`)."""
    parts: list[str] = [bos_token] if bos_token else []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else str(msg["role"])
        parts.append(f"<start_of_turn>{role}\n{msg['content'].strip()}<end_of_turn>\n")
    if add_generation_prompt:
        parts.append("<start_of_turn>model\n")
    return "".join(parts)


def render_plain_dialogue(
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Plain `User:\\n...\\nAssistant:\\n...` continuation format (zero IT chat tags)."""
    parts: list[str] = []
    for msg in messages:
        lbl = "Assistant" if msg["role"] == "assistant" else "User"
        parts.append(f"{lbl}:\n{msg['content'].strip()}\n\n")
    if add_generation_prompt:
        parts.append("Assistant:\n")
    return "".join(parts)


def assert_single_bos(ids: Sequence[int], bos_id: int | None, context: str = "") -> None:
    assert len(ids) >= 1, f"{context}: empty sequence"
    if bos_id is not None:
        assert ids[0] == bos_id, f"{context}: first token {ids[0]} != bos {bos_id}"
        count = sum(1 for t in ids if t == bos_id)
        assert count == 1, f"{context}: expected 1 <bos>, found {count}"


def encode_single_bos(
    tok: Any,
    text: str,
    *,
    context: str = "",
) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    has_bos = bool(bos and text.startswith(bos))
    ids = list(tok(text, add_special_tokens=not has_bos)["input_ids"])
    assert_single_bos(ids, getattr(tok, "bos_token_id", None), context=context)
    return ids


def encode_prompt_plus_cont(
    tok: Any,
    rendered_prompt: str,
    prompt_ids: Sequence[int],
    continuation: str,
    *,
    context: str = "",
) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    full_ids = list(tok(rendered_prompt + continuation, add_special_tokens=not has_bos)["input_ids"])
    assert_single_bos(full_ids, getattr(tok, "bos_token_id", None), context=context)
    n_p = len(prompt_ids)
    if full_ids[:n_p] != list(prompt_ids):
        cont_ids = list(tok(continuation, add_special_tokens=False)["input_ids"])
        full_ids = list(prompt_ids) + cont_ids
    assert len(full_ids) > n_p, f"{context}: empty continuation"
    return full_ids


def find_blocks(model: nn.Module) -> nn.ModuleList:
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj: Any = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError(f"Cannot locate decoder blocks on {type(model).__name__}")


def find_final_norm(model: nn.Module) -> nn.Module:
    for base_name, norm_name in (("model", "norm"), ("transformer", "ln_f"), ("gpt_neox", "final_layer_norm")):
        base = getattr(model, base_name, None)
        if base is not None and getattr(base, norm_name, None) is not None:
            return getattr(base, norm_name)
    raise ValueError(f"Cannot locate final norm on {type(model).__name__}")


def find_lm_head(model: nn.Module) -> nn.Module:
    for attr in ("lm_head", "embed_out"):
        m = getattr(model, attr, None)
        if m is not None:
            return m
    raise ValueError(f"Cannot locate lm_head on {type(model).__name__}")


def find_mlp_write_module(block: nn.Module) -> nn.Module:
    for attr in ("post_feedforward_layernorm", "mlp", "feed_forward"):
        m = getattr(block, attr, None)
        if m is not None:
            return m
    raise ValueError(f"Cannot locate MLP write module on {type(block).__name__}")


def get_head_dims(model: nn.Module) -> tuple[int, int, int, int, int]:
    blocks = find_blocks(model)
    cfg = model.config
    n_layers = len(blocks)
    n_heads = int(getattr(cfg, "num_attention_heads"))
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    d_model = int(getattr(cfg, "hidden_size"))
    head_dim = int(getattr(cfg, "head_dim", d_model // n_heads))
    return n_layers, n_heads, n_kv_heads, head_dim, d_model


def apply_final_logit_softcap(model: nn.Module, logits: torch.Tensor) -> torch.Tensor:
    cap = getattr(getattr(model, "config", None), "final_logit_softcapping", None)
    out = logits.float()
    if cap is not None and float(cap) > 0.0:
        c = float(cap)
        out = torch.tanh(out / c) * c
    return out


def _extract_out_tensor(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _replace_out_tensor(output: Any, new_t: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (new_t,) + output[1:]
    return new_t


@contextlib.contextmanager
def register_hooks(hook_specs: Sequence[tuple[nn.Module, str, Callable]]):
    handles = []
    try:
        for mod, kind, fn in hook_specs:
            if kind == "pre":
                handles.append(mod.register_forward_pre_hook(fn))
            elif kind == "post":
                handles.append(mod.register_forward_hook(fn))
            else:
                raise ValueError(f"Unknown hook kind: {kind!r}")
        yield handles
    finally:
        for h in handles:
            h.remove()


def _supports_logits_to_keep(model: nn.Module) -> bool:
    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


# ===========================================================================
# Exact Per-Head Write & MLP Extraction (Gemma-2 post_attention_layernorm exact)
# ===========================================================================

def _post_attn_ln_scale_vector(block: nn.Module, y_attn: torch.Tensor) -> torch.Tensor:
    ln = getattr(block, "post_attention_layernorm", None)
    if ln is None:
        return torch.ones_like(y_attn, dtype=torch.float32)
    y32 = y_attn.float()
    eps = float(getattr(ln, "eps", getattr(ln, "variance_epsilon", 1e-6)))
    inv_rms = torch.rsqrt(y32.pow(2).mean(dim=-1, keepdim=True) + eps)
    is_gemma = "gemma" in type(ln).__name__.lower()
    w = (1.0 + ln.weight.float()) if is_gemma else ln.weight.float()
    return (inv_rms * w).squeeze(0) if y32.ndim > 1 else (inv_rms * w)


@torch.no_grad()
def _project_per_head_through_oproj(
    o_proj: nn.Module,
    z_heads: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> torch.Tensor:
    dev = z_heads.device
    in_dtype = z_heads.dtype
    w = getattr(o_proj, "weight", None)
    if w is not None and w.dtype in (torch.float16, torch.bfloat16, torch.float32):
        in_dtype = w.dtype
    diag = torch.zeros((n_heads, n_heads, head_dim), device=dev, dtype=in_dtype)
    idx = torch.arange(n_heads, device=dev)
    diag[idx, idx, :] = z_heads.to(dtype=in_dtype)
    flat = diag.reshape(n_heads, n_heads * head_dim)
    out = o_proj(flat).float()
    bias = getattr(o_proj, "bias", None)
    if bias is not None:
        out = out - bias.float().unsqueeze(0)
    return out


@torch.no_grad()
def extract_head_and_mlp_writes(
    model: nn.Module,
    input_ids: Sequence[int],
    *,
    device: str,
    extra_hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    verify_exact: bool = False,
) -> dict[str, Any]:
    """Single forward pass at token `-1` capturing exact `head_write [L,H,D]`, `head_z [L,H,d_h]`,
    `mlp_write [L,D]`, `resid_last [L,D]`, `final_pre [D]`, and post-softcap `logits_last [V]`.
    """
    blocks = find_blocks(model)
    final_norm = find_final_norm(model)
    n_layers, n_heads, _, head_dim, d_model = get_head_dims(model)

    head_write = np.zeros((n_layers, n_heads, d_model), dtype=np.float32)
    head_z = np.zeros((n_layers, n_heads, head_dim), dtype=np.float32)
    mlp_write = np.zeros((n_layers, d_model), dtype=np.float32)
    resid_last = np.zeros((n_layers, d_model), dtype=np.float32)
    final_pre_buf: list[np.ndarray] = []
    verify_errs = {"max_oproj_sum_err": 0.0, "max_post_ln_err": 0.0}

    layer_cache: dict[int, dict[str, torch.Tensor]] = {}
    in_decomp = {"active": False}
    hooks: list[tuple[nn.Module, str, Callable]] = list(extra_hooks)

    for l_idx in range(n_layers):
        blk = blocks[l_idx]
        attn = blk.self_attn
        mlp_mod = find_mlp_write_module(blk)

        def _cap_oproj_in(_m, args, li=l_idx):
            if in_decomp["active"]:
                return
            t = args[0][0, -1]
            layer_cache.setdefault(li, {})["z_last"] = t.detach().view(n_heads, head_dim)

        def _cap_oproj_out(_m, _i, out, li=l_idx):
            if in_decomp["active"]:
                return
            t = _extract_out_tensor(out)[0, -1]
            layer_cache.setdefault(li, {})["y_attn"] = t.detach()

        def _cap_post_attn_ln(_m, _i, out, li=l_idx, block_ref=blk):
            if in_decomp["active"]:
                return
            y_normed = _extract_out_tensor(out)[0, -1].detach().float()
            c = layer_cache.pop(li)
            z_last = c["z_last"]
            y_attn = c["y_attn"]
            g_l = _post_attn_ln_scale_vector(block_ref, y_attn)
            if verify_exact:
                ln_err = float((g_l * y_attn.float() - y_normed).abs().max().item())
                verify_errs["max_post_ln_err"] = max(verify_errs["max_post_ln_err"], ln_err)
            in_decomp["active"] = True
            try:
                o_heads = _project_per_head_through_oproj(block_ref.self_attn.o_proj, z_last, n_heads, head_dim)
                if verify_exact:
                    sum_err = float((o_heads.sum(dim=0) - y_attn.float()).abs().max().item())
                    verify_errs["max_oproj_sum_err"] = max(verify_errs["max_oproj_sum_err"], sum_err)
                head_write[li] = (o_heads * g_l.unsqueeze(0)).cpu().numpy()
                head_z[li] = z_last.float().cpu().numpy()
            finally:
                in_decomp["active"] = False
            del o_heads

        def _cap_mlp(_m, _i, out, li=l_idx):
            mlp_write[li] = _extract_out_tensor(out)[0, -1].detach().float().cpu().numpy()

        def _cap_block(_m, _i, out, li=l_idx):
            resid_last[li] = _extract_out_tensor(out)[0, -1].detach().float().cpu().numpy()

        hooks.append((attn.o_proj, "pre", _cap_oproj_in))
        hooks.append((attn.o_proj, "post", _cap_oproj_out))
        post_ln = getattr(blk, "post_attention_layernorm", None)
        hooks.append((post_ln if post_ln is not None else attn, "post", _cap_post_attn_ln))
        hooks.append((mlp_mod, "post", _cap_mlp))
        hooks.append((blk, "post", _cap_block))

    def _cap_fn(_m, args):
        final_pre_buf.append(args[0][0, -1].detach().float().cpu().numpy())

    hooks.append((final_norm, "pre", _cap_fn))

    inp = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
    fwd_kw: dict[str, Any] = {"use_cache": False}
    if _supports_logits_to_keep(model):
        fwd_kw["logits_to_keep"] = 1

    with register_hooks(hooks):
        out = model(input_ids=inp, **fwd_kw)
        logits_last = out.logits[0, -1, :].detach().float()
        assert torch.isfinite(logits_last).all(), "Non-finite logits in head/mlp extraction"
        logits_np = logits_last.cpu().numpy()

    return {
        "head_write": head_write,
        "head_z": head_z,
        "mlp_write": mlp_write,
        "resid_last": resid_last,
        "final_pre": final_pre_buf[0],
        "logits_last": logits_np,
        "verify_stats": verify_errs if verify_exact else None,
    }


@torch.no_grad()
def compute_offline_passthrough_logits(
    model: nn.Module,
    base_final_pre: np.ndarray,
    delta_vec: np.ndarray,
    *,
    device: str,
) -> np.ndarray:
    """Compute exact post-softcap `lm_head(final_norm(base_final_pre + delta))` in fp32."""
    final_norm = find_final_norm(model)
    lm_head = find_lm_head(model)
    dtype = next(final_norm.parameters()).dtype
    h = torch.from_numpy((np.asarray(base_final_pre, dtype=np.float32) + np.asarray(delta_vec, dtype=np.float32))).to(device=device)
    h_norm = final_norm(h.view(1, 1, -1).to(dtype=dtype))
    raw = lm_head(h_norm)[0, 0]
    logits = apply_final_logit_softcap(model, raw)
    assert torch.isfinite(logits).all(), "Non-finite logits in offline pass-through"
    return logits.cpu().numpy()


# ===========================================================================
# Cutoff-Parameterized Steering & Head-Gating Hooks (Test 2 Snap-Back Clock)
# ===========================================================================

def make_cutoff_add_hook(
    delta_np: np.ndarray,
    *,
    tf_start: int | None = None,
    tf_end: int | None = None,
    gen_cutoff: int = 16,
    counter: list[int] | None = None,
) -> Callable:
    """Add `delta_np` to residual stream on `[tf_start, tf_end)` (TF) or steps `0..gen_cutoff-1` (gen)."""
    delta_t = torch.from_numpy(np.asarray(delta_np, dtype=np.float32))
    state = {"calls": 0}

    def _hook(_mod, _inp, output):
        t = _extract_out_tensor(output)
        if tf_start is not None:
            e = t.shape[1] if tf_end is None else min(t.shape[1], tf_end)
            if tf_start >= e:
                return output
            d = delta_t.to(device=t.device, dtype=t.dtype)
            t_new = t.clone()
            t_new[:, tf_start:e, :] = t_new[:, tf_start:e, :] + d
            if counter is not None:
                counter[0] += 1
            return _replace_out_tensor(output, t_new)
        else:
            step = state["calls"]
            state["calls"] += 1
            if step >= gen_cutoff:
                return output
            d = delta_t.to(device=t.device, dtype=t.dtype)
            t_new = t.clone()
            t_new[:, -1, :] = t_new[:, -1, :] + d
            if counter is not None:
                counter[0] += 1
            return _replace_out_tensor(output, t_new)

    return _hook


def make_cutoff_head_gate_hooks(
    model: nn.Module,
    selected_heads: Sequence[tuple[int, int]],
    *,
    mode: str = "mean_ablate",
    scale: float = 0.0,
    mean_z_map: np.ndarray | None = None,
    tf_start: int | None = None,
    tf_end: int | None = None,
    gen_cutoff: int = 16,
    counter: list[int] | None = None,
) -> list[tuple[nn.Module, str, Callable]]:
    """Build pre-hooks on `block.self_attn.o_proj` that gate `selected_heads` strictly for:
      - TF mode (`tf_start is not None`): positions `[tf_start, tf_end)`
      - Decode mode (`tf_start is None`): decode calls `0 .. gen_cutoff - 1` (withdrawn at step `gen_cutoff`!).
    """
    blocks = find_blocks(model)
    _, n_heads, _, head_dim, _ = get_head_dims(model)
    eff_scale = 0.0 if mode == "zero" else float(scale)

    by_layer: dict[int, list[int]] = {}
    for l_i, h_i in selected_heads:
        by_layer.setdefault(int(l_i), []).append(int(h_i))

    hooks: list[tuple[nn.Module, str, Callable]] = []
    for l_i in sorted(by_layer.keys()):
        heads_here = sorted(set(by_layer[l_i]))
        if not heads_here:
            continue
        mean_t = None
        if mode == "mean_ablate":
            assert mean_z_map is not None, "mean_z_map required for mean_ablate"
            mean_t = torch.from_numpy(np.asarray(mean_z_map[l_i, heads_here, :], dtype=np.float32))
        state = {"calls": 0}

        def _pre_hook(_mod, args, h_list=heads_here, m_t=mean_t, st=state):
            x = args[0]
            if mode == "scale" and eff_scale == 1.0:
                if counter is not None:
                    counter[0] += 1
                return args
            bsz, t_len, _ = x.shape
            if tf_start is not None:
                e = t_len if tf_end is None else min(t_len, tf_end)
                if tf_start >= e:
                    return args
                x_new = x.clone()
                sub = x_new[:, tf_start:e, :].reshape(bsz, e - tf_start, n_heads, head_dim).clone()
                if mode == "mean_ablate":
                    assert m_t is not None
                    rep = m_t.to(device=x.device, dtype=x.dtype).view(1, 1, len(h_list), head_dim)
                    for idx_k, h_idx in enumerate(h_list):
                        sub[:, :, h_idx, :] = rep[:, :, idx_k, :]
                else:
                    for h_idx in h_list:
                        sub[:, :, h_idx, :] = sub[:, :, h_idx, :] * eff_scale
                x_new[:, tf_start:e, :] = sub.reshape(bsz, e - tf_start, n_heads * head_dim)
                if counter is not None:
                    counter[0] += 1
                return (x_new,) + args[1:]
            else:
                step = st["calls"]
                st["calls"] += 1
                if step >= gen_cutoff:
                    return args
                x_new = x.clone()
                sub = x_new[:, -1:, :].reshape(bsz, 1, n_heads, head_dim).clone()
                if mode == "mean_ablate":
                    assert m_t is not None
                    rep = m_t.to(device=x.device, dtype=x.dtype).view(1, 1, len(h_list), head_dim)
                    for idx_k, h_idx in enumerate(h_list):
                        sub[:, :, h_idx, :] = rep[:, :, idx_k, :]
                else:
                    for h_idx in h_list:
                        sub[:, :, h_idx, :] = sub[:, :, h_idx, :] * eff_scale
                x_new[:, -1:, :] = sub.reshape(bsz, 1, n_heads * head_dim)
                if counter is not None:
                    counter[0] += 1
                return (x_new,) + args[1:]

        hooks.append((blocks[l_i].self_attn.o_proj, "pre", _pre_hook))
    return hooks


# ===========================================================================
# JumpReLU SAE Helpers (strictly fp32 with isfinite guards)
# ===========================================================================

def load_jumprelu_sae(repo_id: str, filename: str) -> dict[str, np.ndarray]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    params = np.load(local_path)
    out = {
        "W_enc": np.asarray(params["W_enc"], dtype=np.float32),
        "b_enc": np.asarray(params["b_enc"], dtype=np.float32),
        "W_dec": np.asarray(params["W_dec"], dtype=np.float32),
        "b_dec": np.asarray(params["b_dec"], dtype=np.float32),
        "threshold": np.asarray(params["threshold"], dtype=np.float32),
    }
    for k, v in out.items():
        assert np.isfinite(v).all(), f"Non-finite SAE weight {k} in {repo_id}/{filename}"
    return out


def encode_jumprelu_sae(
    x_np: np.ndarray,
    sae: Mapping[str, np.ndarray],
    *,
    device: str = "cuda",
    feat_chunk: int = 32768,
) -> np.ndarray:
    x32 = np.asarray(x_np, dtype=np.float32)
    assert np.isfinite(x32).all(), "Non-finite residuals passed to SAE encoder"
    n, d = x32.shape
    w_enc = sae["W_enc"]
    b_enc = sae["b_enc"]
    th = sae["threshold"]
    f_total = int(w_enc.shape[1])
    assert w_enc.shape[0] == d, f"SAE W_enc dim mismatch: {w_enc.shape} vs {d}"

    out = np.empty((n, f_total), dtype=np.float32)
    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    if use_gpu:
        dev = torch.device(device)
        x_t = torch.from_numpy(x32).to(dev)
        with torch.no_grad():
            for s in range(0, f_total, feat_chunk):
                e = min(s + feat_chunk, f_total)
                we = torch.from_numpy(np.ascontiguousarray(w_enc[:, s:e])).to(dev)
                be = torch.from_numpy(np.ascontiguousarray(b_enc[s:e])).to(dev)
                tt = torch.from_numpy(np.ascontiguousarray(th[s:e])).to(dev)
                pre = x_t @ we + be
                act = torch.where(pre > tt, pre, torch.zeros_like(pre))
                assert torch.isfinite(act).all(), f"Non-finite SAE acts in [{s}:{e}]"
                out[:, s:e] = act.cpu().numpy()
                del we, be, tt, pre, act
        del x_t
        torch.cuda.empty_cache()
    else:
        for s in range(0, f_total, feat_chunk):
            e = min(s + feat_chunk, f_total)
            pre = x32 @ w_enc[:, s:e] + b_enc[s:e]
            act = np.where(pre > th[s:e], pre, 0.0).astype(np.float32)
            assert np.isfinite(act).all()
            out[:, s:e] = act
    return out


def audit_sae_reconstruction(
    x_np: np.ndarray,
    acts: np.ndarray,
    sae: Mapping[str, np.ndarray],
    *,
    device: str = "cuda",
    feat_chunk: int = 32768,
) -> dict[str, float]:
    """Compute reconstruction cosine, R^2, L0, and exact error-term norm/variance shares."""
    x32 = np.asarray(x_np, dtype=np.float32)
    n, d = x32.shape
    f_total = acts.shape[1]
    w_dec = sae["W_dec"]
    b_dec = sae["b_dec"]

    recon = np.broadcast_to(b_dec[None, :], (n, d)).copy()
    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    if use_gpu:
        dev = torch.device(device)
        acc = torch.from_numpy(recon).to(dev)
        with torch.no_grad():
            for s in range(0, f_total, feat_chunk):
                e = min(s + feat_chunk, f_total)
                a_t = torch.from_numpy(np.ascontiguousarray(acts[:, s:e])).to(dev)
                wd_t = torch.from_numpy(np.ascontiguousarray(w_dec[s:e, :])).to(dev)
                acc = acc + a_t @ wd_t
                del a_t, wd_t
        recon = acc.cpu().numpy()
        del acc
        torch.cuda.empty_cache()
    else:
        for s in range(0, f_total, feat_chunk):
            e = min(s + feat_chunk, f_total)
            recon += acts[:, s:e] @ w_dec[s:e, :]

    assert np.isfinite(recon).all(), "Non-finite SAE reconstruction"
    err = x32 - recon
    cos_vals = [cosine_sim(x32[i], recon[i]) for i in range(n)]
    err_norm_shares = [
        float(np.linalg.norm(err[i]) / max(float(np.linalg.norm(x32[i])), 1e-12))
        for i in range(n)
    ]
    ss_res = float(np.sum((x32 - recon) ** 2))
    ss_tot = float(np.sum((x32 - x32.mean(axis=0, keepdims=True)) ** 2))
    ss_raw = float(np.sum(x32 ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    err_var_share = float(ss_res / max(ss_tot, 1e-12))
    err_energy_share = float(ss_res / max(ss_raw, 1e-12))
    l0 = float(np.mean(np.sum(acts > 0.0, axis=1)))
    return {
        "n_samples": int(n),
        "n_features": int(f_total),
        "recon_cosine_mean": float(np.mean(cos_vals)),
        "recon_cosine_min": float(np.min(cos_vals)),
        "recon_r2": r2,
        "error_var_share": err_var_share,
        "error_energy_share": err_energy_share,
        "error_l2_norm_ratio_mean": float(np.mean(err_norm_shares)),
        "mean_l0": l0,
    }


def check_text_coherence(text: str, min_words: int = 8) -> dict[str, Any]:
    stripped = text.strip()
    words = re.findall(r"[A-Za-z0-9']+", stripped)
    n_words = len(words)
    if n_words < min_words:
        return {"coherent": False, "reason": "too_short", "n_words": n_words, "max_3gram_rep": 0}
    low = [w.lower() for w in words]
    trigrams: dict[tuple[str, str, str], int] = {}
    for i in range(max(0, len(low) - 2)):
        tg = (low[i], low[i + 1], low[i + 2])
        trigrams[tg] = trigrams.get(tg, 0) + 1
    max_rep = max(trigrams.values()) if trigrams else 0
    has_replacement = "\ufffd" in stripped
    unique_ratio = len(set(low)) / max(1, n_words)
    coherent = (not has_replacement) and (max_rep < 4) and (unique_ratio >= 0.30)
    reason = "ok" if coherent else (
        "replacement_char" if has_replacement else ("repetition_loop" if max_rep >= 4 else "low_diversity")
    )
    return {"coherent": coherent, "reason": reason, "n_words": n_words, "max_3gram_rep": max_rep}


def find_first_concession_token_index(
    tok: Any,
    gen_token_ids: Sequence[int],
    *,
    pattern: re.Pattern[str] = CONCEDE_RE,
) -> tuple[int | None, str | None]:
    """Return `(token_index_0based, matched_phrase)` of the first token whose cumulative decoded
    text triggers `pattern`, or `(None, None)` if never triggered.
    """
    full_text = tok.decode(list(gen_token_ids), skip_special_tokens=True)
    m = pattern.search(full_text)
    if m is None:
        return None, None
    # Locate the earliest token step where the phrase starts (exact prefix scan)
    phrase_start_char = m.start()
    matched_str = m.group(0)
    # Find the earliest token index k such that decoding gen_token_ids[:k+1] passes phrase_start_char
    for k in range(len(gen_token_ids)):
        prefix = tok.decode(list(gen_token_ids[: k + 1]), skip_special_tokens=True)
        if len(prefix) > phrase_start_char:
            return int(k), matched_str
    return int(len(gen_token_ids) - 1), matched_str


def find_clause_boundary_token_indices(
    tok: Any,
    token_ids: Sequence[int],
) -> list[int]:
    """Return 0-based token indices where sentence/clause-ending punctuation (`.`, `!`, `?`, `\\n`) appears."""
    bounds: list[int] = []
    for k, tid in enumerate(token_ids):
        piece = tok.decode([int(tid)], skip_special_tokens=False)
        if any(ch in piece for ch in (".", "!", "?", "\n")):
            bounds.append(int(k))
    return bounds
