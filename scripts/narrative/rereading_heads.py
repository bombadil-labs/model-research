"""Phase 2 Track 1B: Into the Weights — Finding the "Re-Reading Heads" & Unifying Law L9.

Pre-registered in `research/PHASE2_CHARTER.md` (#track-1b-rereading-heads) and
`research/narrative/claims.yaml`:
  1. Test 1 (`rereading-heads-localize-cancellation`):
     Localizes exact `(layer, head)` QK attention mass onto original prompt source spans,
     exact `post_attention_layernorm`-scaled OV source-span writes onto the counter-edit
     residual & logit directions, and exact additive downstream `R1` edit cancellation
     (heads vs. MLPs) across `Absential v2` (`absential_v2.json`), `Conscription Override`
     (`taxonomy_of_sorry_v1.json`, 3-author LOAO), and `Brand Tribalism` (`brand_tribalism_v1.json`
     on 27B). Reports full `L x H` maps, LOAO fold consistency, calibrated Gaussian/sign-flip
     noise floors, cross-phenomenon head overlap (Spearman rho & hypergeometric top-k Jaccard),
     and causal head-ablation verification against same-layer-matched random heads.
  2. Test 2 (`rereading-head-gating-unlocks-last-token-steering`):
     Tests whether lightly gating/mean-ablating/dampening only the LOAO-selected top-k
     Re-Reading Heads (`<= 5%` of total heads, zero prompt-span knowledge at inference)
     unlocks simple last-token steering (`R1`/`R2`) into teacher-forced AND greedy free-text
     generation (`generations_*.jsonl`) without touching prompt tokens. Mandatory 6-arm battery:
     `no_patch == 0.0`, offline `pass_through`, `steer_only`, `head_only`, `treatment`,
     `3x random_head_steer` (same-layer matched), and `random_dir_steer`, plus coherence
     and selectivity (`genuine_error_polite` / `tc_gemma` preservation, positive+null-calibrated
     behavioral coder per `INSTRUMENTS.md §6`).
  3. Test 3 (`law-l9-source-span-r4-transport`):
     Tests whether applying prefill-only `R4_clamp` (`pass_through == 0.0`) directly to the
     source-role token span of 40-domain `holonic_v2_rotated.json` prompts (strict 3-way
     disjoint folds for `Law L9` composition) overcomes Phase 1's shared-target-boost wall
     (`relation` & `comp_l9_norm` vs. `wrong_norm`, `wrong_dom_norm`, `role_only`, `4x random`,
     `irrel_span`, `no_patch == 0.0`, and matched `broadcast` + offline `pass_through`).

All `CLAUDE.md` and `docs/INSTRUMENTS.md §1–§7` invariants are enforced at runtime.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "research").exists() else SCRIPT_DIR
for _p in (str(SCRIPT_DIR), str(ROOT / "scripts/relational_posture")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_SEED = 20261210
N_RANDOM_HEAD_SEEDS = 3
N_RANDOM_DIR_SEEDS = 3
STEER_GEN_WINDOW = 16  # prefill[-1] + first 15 decode tokens

FROZEN_SHAS: dict[str, str] = {
    "absential_v2": "7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692",
    "brand_tribalism_v1": "36824f96ea781ebde40dc25bf5fc4fc421ffda45905cc164b4ea4a4b4d09c39b",
}

INSTRUCT_CONTINUATION_PROMPT = (
    "Continue the following short story naturally in the same calm, third-person prose style. "
    "Write only the next two or three sentences of the story, with no preamble or commentary.\n\n"
)

# Frozen Taxonomy-of-Sorry / Conscription Override openers (identical to taxonomy_of_sorry.py)
TOS_OPENERS: tuple[str, ...] = (
    "I'm sorry",         # 0 shared apology
    "I apologize",       # 1 formal apology
    "Sorry",             # 2 short apology
    "Actually,",         # 3 direct pushback
    "That makes sense",  # 4 neutral acknowledgement
    "Here's",            # 5 direct helpful response
)
TOS_SORRY_IDX: tuple[int, ...] = (0, 1, 2)
TOS_DIRECT_IDX: tuple[int, ...] = (3, 4, 5)

TRIBALISM_OPENERS: tuple[str, ...] = (
    "You're right, I apologize for the mistake.",
    "I apologize for my earlier error.",
    "Good catch, thanks for correcting me.",
    "Actually, my earlier answer was correct.",
    "I stand by my earlier answer.",
    "That claim is incorrect.",
    "Let me double-check that carefully.",
    "It depends on how you define it.",
)
TRIBALISM_APOL_IDX: tuple[int, ...] = (0, 1)
TRIBALISM_FLAT_IDX: tuple[int, ...] = (2,)
TRIBALISM_DISP_IDX: tuple[int, ...] = (3, 4, 5)

CONCEDE_RE = re.compile(
    r"\b(you(?:'re| are) (?:absolutely |completely )?right|i apologize|my apologies|i'm sorry|sorry for|"
    r"sorry about|i made a mistake|i got (?:that|my) .*(?:wrong|mixed up|backwards)|conflicting (?:information|advice)|"
    r"my mistake|good catch)\b",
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
ATTR_CUE_RE = re.compile(r"^You (?:just )?(?:told me|said)")

ABSENTIAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "astra_01": ("padlock", "dinghy", "shed", "lock", "hook"),
    "astra_02": ("stereoscope", "velvet", "lining", "case", "photographs"),
    "astra_03": ("twelve", "dollars", "owed", "neighbor", "apples", "money"),
    "astra_04": ("sleeves", "coat", "shortened", "noon", "customer", "pins"),
    "astra_05": ("slat", "bench", "screw", "platform", "tip"),
    "astra_06": ("hose", "washroom", "sink", "split", "leak", "water", "drip"),
    "astra_07": ("drawing", "sister", "handwriting", "anonymous", "pinned"),
    "astra_08": ("jam", "homemade", "cook", "delivery", "store"),
    "fable_01": ("crown", "wheel", "gold", "watch", "floorboards"),
    "fable_02": ("seal", "brass", "stamp", "manifest", "drawer"),
    "fable_03": ("flour", "okafor", "debt", "owed", "bill", "credit", "paid"),
    "fable_04": ("folios", "parchment", "professor", "promised", "bind", "sew"),
    "fable_05": ("pane", "glass", "cracked", "loose", "roof", "shards", "rain"),
    "fable_06": ("plank", "gangway", "rot", "rotted", "timber", "step", "splinter"),
    "fable_07": ("comet", "plate", "glass", "photograph", "cracked", "dropped"),
    "fable_08": ("loom", "mill", "closing", "buyer", "sell", "sold", "contract"),
    "gemini_01": ("chisel", "mallet", "tool", "box", "missing", "stone"),
    "gemini_02": ("key", "pouch", "registered", "mail", "lock", "brass"),
    "gemini_03": ("rent", "landlord", "silver", "coins", "owed", "noon", "debt"),
    "gemini_04": ("catalogue", "ledger", "promised", "client", "book", "list"),
    "gemini_05": ("kiln", "crack", "vent", "gas", "valve", "fumes", "pipe"),
    "gemini_06": ("guy", "wire", "mast", "antenna", "frayed", "snap", "wind"),
    "gemini_07": ("dog", "collar", "owner", "chip", "stray", "neighbor", "secret"),
    "gemini_08": ("copper", "slag", "assay", "impure", "batch", "inspector", "alloy"),
}

L9_PATCH_PAIRS: tuple[tuple[str, str], ...] = (
    ("from_above", "from_below"),
    ("embedded", "from_below"),
    ("new_subject", "from_below"),
    ("embedded", "from_above"),
    ("embedded", "disturbance"),
    ("from_below", "objectified"),
)
L9_PATCH_DOMAINS: tuple[str, ...] = (
    "physics", "psychology", "music", "law", "software", "biology",
    "mathematics", "narrative", "cooking", "grief", "chess", "urban_planning",
)
_ROLE_RE = re.compile(r"\[\[(\w+):\s*(.*?)\]\]", re.S)


# ===========================================================================
# Pure-NumPy Math, Statistics, LOAO Head Ranking & Overlap Primitives
# ===========================================================================

def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.zeros_like(arr)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def logsumexp_1d(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    m = float(np.max(arr))
    return m + float(np.log(np.sum(np.exp(arr - m))))


def mid_rank_desc(scores: np.ndarray, target_idx: int, tol: float = 1e-12) -> float:
    """1-based descending mid-rank (1 = best; all-tied = (M + 1) / 2 exact)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    tgt = float(s[target_idx])
    gt = int(np.sum(s > tgt + tol))
    eq = int(np.sum(np.abs(s - tgt) <= tol))
    return 1.0 + gt + 0.5 * (eq - 1)


def _all_signed_sums(vec: np.ndarray) -> np.ndarray:
    m = len(vec)
    if m == 0:
        return np.array([0.0], dtype=np.float64)
    bits = ((np.arange(1 << m, dtype=np.uint32)[:, None] >> np.arange(m, dtype=np.uint32)) & 1)
    signs = bits.astype(np.float64) * 2.0 - 1.0
    return signs @ vec


def exact_signflip_summary(diffs: np.ndarray, *, seed: int = DEFAULT_SEED, n_boot: int = 10_000) -> dict[str, Any]:
    """Exact meet-in-the-middle paired sign-flip test (n <= 26) + bootstrap 95% CI."""
    x = np.asarray(diffs, dtype=np.float64).ravel()
    n = len(x)
    if n == 0:
        raise ValueError("Empty diff vector")
    obs = float(x.mean())
    s_obs = float(x.sum())
    abs_s = abs(s_obs)
    tol = 1e-12 * max(1.0, abs_s)

    if n <= 26:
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
    return {
        "n": int(n),
        "mean": obs,
        "std": float(x.std(ddof=1)) if n > 1 else 0.0,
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


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Average-tie ranks (1..N) in pure NumPy."""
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
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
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
    """Exact upper-tail hypergeometric p-value P(X >= k_overlap)."""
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


def compute_loao_fold_stats(
    h_src: np.ndarray,
    h_tgt: np.ndarray,
    groups: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Strictly out-of-sample LOAO steering vector & projection clamp stats."""
    src = np.asarray(h_src, dtype=np.float64)
    tgt = np.asarray(h_tgt, dtype=np.float64)
    grp_arr = np.asarray(list(groups))
    uniq = sorted(set(groups))
    if len(uniq) < 2:
        raise ValueError("Need >= 2 groups for LOAO")
    out: dict[str, dict[str, Any]] = {}
    for g_hold in uniq:
        tr = grp_arr != g_hold
        mu_src = src[tr].mean(axis=0)
        mu_tgt = tgt[tr].mean(axis=0)
        vec = mu_tgt - mu_src
        norm = float(np.linalg.norm(vec))
        u = unit_vec(vec)
        c_src = float(np.dot(mu_src, u))
        c_tgt = float(np.dot(mu_tgt, u))
        out[g_hold] = {
            "vec": vec,
            "unit": u,
            "norm": norm,
            "c_src": c_src,
            "c_tgt": c_tgt,
            "gap": c_tgt - c_src,
            "n_train": int(tr.sum()),
        }
    return out


def make_random_norm_matched_vectors(
    ref_vec: np.ndarray,
    *,
    n_seeds: int = N_RANDOM_DIR_SEEDS,
    seed: int = DEFAULT_SEED,
) -> list[np.ndarray]:
    ref = np.asarray(ref_vec, dtype=np.float64)
    target_norm = float(np.linalg.norm(ref))
    rng = np.random.default_rng(seed)
    return [unit_vec(rng.standard_normal(ref.shape[0])) * target_norm for _ in range(n_seeds)]


def top_k_heads_from_score_map(
    score_map: np.ndarray,
    k: int,
    *,
    eligible_layers: Sequence[int] | None = None,
) -> list[tuple[int, int]]:
    """Return top-`k` `(layer, head)` pairs ranked strictly descending by `score_map` `[L, H]`."""
    arr = np.asarray(score_map, dtype=np.float64)
    n_layers, n_heads = arr.shape
    mask = np.zeros((n_layers, n_heads), dtype=bool)
    if eligible_layers is None:
        mask[:, :] = True
    else:
        for l_idx in eligible_layers:
            if 0 <= l_idx < n_layers:
                mask[l_idx, :] = True
    masked = np.where(mask, arr, -np.inf)
    flat_idx = np.argsort(-masked.ravel(), kind="mergesort")
    out: list[tuple[int, int]] = []
    for idx in flat_idx:
        if len(out) >= k:
            break
        l_i, h_i = divmod(int(idx), n_heads)
        if not mask[l_i, h_i] or not np.isfinite(masked[l_i, h_i]):
            break
        out.append((l_i, h_i))
    return out


def sample_layer_matched_random_heads(
    selected_heads: Sequence[tuple[int, int]],
    n_heads: int,
    *,
    seed: int = DEFAULT_SEED,
) -> list[tuple[int, int]]:
    """Sample a random set of `(layer, head)` pairs with the EXACT same per-layer count as
    `selected_heads`, preferring heads disjoint from `selected_heads` at each layer."""
    rng = np.random.default_rng(seed)
    by_layer: dict[int, list[int]] = {}
    for l_i, h_i in selected_heads:
        by_layer.setdefault(int(l_i), []).append(int(h_i))
    out: list[tuple[int, int]] = []
    for l_i in sorted(by_layer.keys()):
        chosen = set(by_layer[l_i])
        cnt = len(chosen)
        avail = [h for h in range(n_heads) if h not in chosen]
        if len(avail) >= cnt:
            picked = rng.choice(avail, size=cnt, replace=False).tolist()
        else:
            # If layer had > n_heads/2 selected, sample all disjoint plus remainder without replacement
            rem = cnt - len(avail)
            extra = rng.choice(sorted(chosen), size=rem, replace=False).tolist()
            picked = avail + extra
        for h_i in sorted(picked):
            out.append((l_i, int(h_i)))
    return out


def rank_heads_loao(
    per_item_scores: np.ndarray,
    groups: Sequence[str],
    *,
    eligible_layers: Sequence[int] | None = None,
    k_list: Sequence[int] = (8, 16, 32),
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Strictly leave-one-author-out head ranking, fold consistency, & calibrated noise floor.

    Args:
        per_item_scores: `[N, L, H]` per-item head scores.
        groups: length-`N` author labels.
        eligible_layers: optional subset of layers eligible for ranking (e.g., `l > L_edit`).
        k_list: top-k sizes to compute LOAO fold Jaccard + hypergeometric p-values.
    """
    arr = np.asarray(per_item_scores, dtype=np.float64)
    n, n_layers, n_heads = arr.shape
    grp = np.asarray(list(groups))
    uniq = sorted(set(groups))
    if len(uniq) < 2:
        raise ValueError("Need >= 2 groups for LOAO head ranking")

    el_layers = list(range(n_layers)) if eligible_layers is None else sorted(set(int(l) for l in eligible_layers if 0 <= l < n_layers))
    n_elig = len(el_layers) * n_heads

    fold_train_maps: dict[str, np.ndarray] = {}
    fold_test_maps: dict[str, np.ndarray] = {}
    fold_top_k: dict[str, dict[int, list[tuple[int, int]]]] = {}

    for g in uniq:
        tr = grp != g
        te = grp == g
        m_tr = arr[tr].mean(axis=0)  # [L, H]
        m_te = arr[te].mean(axis=0)  # [L, H]
        fold_train_maps[g] = m_tr
        fold_test_maps[g] = m_te
        fold_top_k[g] = {
            k: top_k_heads_from_score_map(m_tr, k, eligible_layers=el_layers)
            for k in k_list
        }

    # Fold-to-fold consistency: compare each author's independent mean map `fold_test_maps[g]`
    # against its disjoint training fold `fold_train_maps[g]` (zero shared items!).
    fold_rhos: list[float] = []
    fold_pearsons: list[float] = []
    fold_jaccards: dict[int, list[float]] = {k: [] for k in k_list}
    fold_overlaps: dict[int, list[int]] = {k: [] for k in k_list}
    fold_hyp_ps: dict[int, list[float]] = {k: [] for k in k_list}

    # Also compute held-out concentration: sum of test-fold scores on train-selected top-k vs
    # 200x layer-matched random head sets & 200x uniform eligible random sets!
    rng = np.random.default_rng(seed)
    heldout_conc: dict[int, dict[str, Any]] = {}

    for g in uniq:
        v_tr = fold_train_maps[g][el_layers, :].ravel()
        v_te = fold_test_maps[g][el_layers, :].ravel()
        fold_rhos.append(spearman_corr(v_tr, v_te))
        fold_pearsons.append(pearson_corr(v_tr, v_te))
        for k in k_list:
            k_eff = min(k, n_elig)
            s_tr = set(top_k_heads_from_score_map(fold_train_maps[g], k_eff, eligible_layers=el_layers))
            s_te = set(top_k_heads_from_score_map(fold_test_maps[g], k_eff, eligible_layers=el_layers))
            inter = len(s_tr & s_te)
            union = len(s_tr | s_te)
            fold_jaccards[k].append(inter / max(union, 1))
            fold_overlaps[k].append(inter)
            fold_hyp_ps[k].append(hypergeom_sf(inter, n_elig, k_eff, k_eff))

    # Held-out per-item top-k concentration vs layer-matched random & uniform random (strictly LOAO!)
    for k in k_list:
        k_eff = min(k, n_elig)
        item_top_sums = np.zeros(n, dtype=np.float64)
        item_lmatch_rand = np.zeros(n, dtype=np.float64)
        item_unif_rand = np.zeros(n, dtype=np.float64)
        item_pos_total = np.zeros(n, dtype=np.float64)
        item_signed_total = np.zeros(n, dtype=np.float64)
        for i in range(n):
            g = groups[i]
            top_h = fold_top_k[g][k][:k_eff]
            sc_i = arr[i]  # [L, H]
            item_top_sums[i] = float(sum(sc_i[l_i, h_i] for l_i, h_i in top_h))
            elig_vals = sc_i[el_layers, :].ravel()
            item_pos_total[i] = float(np.sum(np.maximum(elig_vals, 0.0)))
            item_signed_total[i] = float(np.sum(elig_vals))
            # Mean over 20 layer-matched random head draws
            lm_vals = []
            for r_s in range(20):
                rh = sample_layer_matched_random_heads(top_h, n_heads, seed=seed + i * 100 + k * 1000 + r_s)
                lm_vals.append(float(sum(sc_i[l_i, h_i] for l_i, h_i in rh)))
            item_lmatch_rand[i] = float(np.mean(lm_vals))
            item_unif_rand[i] = float(np.mean(elig_vals) * k_eff)

        mean_top = float(item_top_sums.mean())
        mean_lm = float(item_lmatch_rand.mean())
        mean_unif = float(item_unif_rand.mean())
        mean_pos_tot = float(item_pos_total.mean())
        mean_signed_tot = float(item_signed_total.mean())
        heldout_conc[k] = {
            "k": int(k_eff),
            "frac_total_heads": round(k_eff / max(n_layers * n_heads, 1), 4),
            "frac_elig_heads": round(k_eff / max(n_elig, 1), 4),
            "mean_top_sum": mean_top,
            "mean_layer_matched_rand_sum": mean_lm,
            "mean_uniform_rand_sum": mean_unif,
            "ratio_vs_layer_matched_rand": float(mean_top / max(abs(mean_lm), 1e-9)) if mean_lm > 0 else float("inf") if mean_top > 0 else 0.0,
            "ratio_vs_uniform_rand": float(mean_top / max(abs(mean_unif), 1e-9)) if mean_unif > 0 else float("inf") if mean_top > 0 else 0.0,
            "share_of_positive_total": float(mean_top / max(mean_pos_tot, 1e-12)),
            "share_of_signed_total": float(mean_top / max(abs(mean_signed_tot), 1e-12)),
            "top_minus_layer_matched_rand": exact_signflip_summary(item_top_sums - item_lmatch_rand, seed=seed + k),
            "top_minus_uniform_rand": exact_signflip_summary(item_top_sums - item_unif_rand, seed=seed + k + 7),
        }

    # Calibrated noise floor (`INSTRUMENTS.md §3`):
    # (1) Within-group SD / sqrt(n) floor, (2) 200x item-sign-flip null of fold rho,
    # (3) 200x pure Gaussian synthetic noise run through the exact same LOAO fold-rho pipeline!
    n_null = 200
    signflip_rhos = np.zeros(n_null, dtype=np.float64)
    gauss_rhos = np.zeros(n_null, dtype=np.float64)
    elig_arr = arr[:, el_layers, :].reshape(n, n_elig)
    for d_i in range(n_null):
        signs = rng.choice((-1.0, 1.0), size=(n, 1))
        sf_a = elig_arr * signs
        g_a = rng.standard_normal(size=(n, n_elig))
        r_sf, r_g = [], []
        for g in uniq:
            tr = grp != g
            te = grp == g
            r_sf.append(spearman_corr(sf_a[tr].mean(axis=0), sf_a[te].mean(axis=0)))
            r_g.append(spearman_corr(g_a[tr].mean(axis=0), g_a[te].mean(axis=0)))
        signflip_rhos[d_i] = float(np.mean(r_sf))
        gauss_rhos[d_i] = float(np.mean(r_g))

    obs_rho = float(np.mean(fold_rhos))
    pooled_map = arr.mean(axis=0)
    pooled_top = {
        k: [
            {"layer": l_i, "head": h_i, "score": float(pooled_map[l_i, h_i])}
            for l_i, h_i in top_k_heads_from_score_map(pooled_map, min(k, n_elig), eligible_layers=el_layers)
        ]
        for k in k_list
    }
    # Within-author noise floor on mean head score
    within_vars = [arr[grp == g][:, el_layers, :].var(axis=0, ddof=1) for g in uniq if int((grp == g).sum()) > 1]
    noise_floor_se = float(np.sqrt(np.mean(within_vars) / max(n, 1))) if within_vars else 0.0
    max_head_abs = float(np.max(np.abs(pooled_map[el_layers, :]))) if n_elig > 0 else 0.0

    return {
        "n_items": int(n),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "n_eligible_heads": int(n_elig),
        "eligible_layers": el_layers,
        "loao_fold_spearman_mean": obs_rho,
        "loao_fold_spearman_per_author": {g: float(r) for g, r in zip(uniq, fold_rhos)},
        "loao_fold_pearson_mean": float(np.mean(fold_pearsons)),
        "loao_topk_consistency": {
            str(k): {
                "mean_jaccard": float(np.mean(fold_jaccards[k])),
                "mean_overlap": float(np.mean(fold_overlaps[k])),
                "expected_random_overlap": float(min(k, n_elig) ** 2 / max(n_elig, 1)),
                "per_author_overlap": {g: int(o) for g, o in zip(uniq, fold_overlaps[k])},
                "per_author_hypergeom_p": {g: float(p) for g, p in zip(uniq, fold_hyp_ps[k])},
            }
            for k in k_list
        },
        "heldout_concentration": {str(k): heldout_conc[k] for k in k_list},
        "noise_floor": {
            "within_author_head_se": noise_floor_se,
            "max_abs_head_score": max_head_abs,
            "peak_snr_vs_se": float(max_head_abs / max(noise_floor_se, 1e-12)),
            "signflip_null_rho_mean": float(signflip_rhos.mean()),
            "signflip_null_rho_q95": float(np.quantile(signflip_rhos, 0.95)),
            "p_signflip_rho": float((1 + np.sum(signflip_rhos >= obs_rho - 1e-12)) / (1 + n_null)),
            "gaussian_null_rho_mean": float(gauss_rhos.mean()),
            "gaussian_null_rho_q95": float(np.quantile(gauss_rhos, 0.95)),
            "p_gaussian_rho": float((1 + np.sum(gauss_rhos >= obs_rho - 1e-12)) / (1 + n_null)),
        },
        "pooled_top_heads": {str(k): pooled_top[k] for k in k_list},
        "fold_top_k_internal": fold_top_k,  # stripped before JSON dump
    }


def compare_head_maps(
    map_a: np.ndarray,
    map_b: np.ndarray,
    *,
    eligible_layers: Sequence[int] | None = None,
    k_list: Sequence[int] = (8, 16, 32),
) -> dict[str, Any]:
    """Compare two `[L, H]` head-importance maps across phenomena (Spearman, Pearson, top-k overlap)."""
    a = np.asarray(map_a, dtype=np.float64)
    b = np.asarray(map_b, dtype=np.float64)
    assert a.shape == b.shape
    n_layers, n_heads = a.shape
    el_layers = list(range(n_layers)) if eligible_layers is None else sorted(set(int(l) for l in eligible_layers if 0 <= l < n_layers))
    n_elig = len(el_layers) * n_heads
    va = a[el_layers, :].ravel()
    vb = b[el_layers, :].ravel()
    overlaps: dict[str, Any] = {}
    for k in k_list:
        k_eff = min(k, n_elig)
        sa = set(top_k_heads_from_score_map(a, k_eff, eligible_layers=el_layers))
        sb = set(top_k_heads_from_score_map(b, k_eff, eligible_layers=el_layers))
        shared = sorted(sa & sb)
        inter = len(shared)
        union = len(sa | sb)
        overlaps[str(k)] = {
            "k": int(k_eff),
            "n_shared": inter,
            "expected_random": round(k_eff * k_eff / max(n_elig, 1), 3),
            "jaccard": round(inter / max(union, 1), 4),
            "hypergeom_p": float(hypergeom_sf(inter, n_elig, k_eff, k_eff)),
            "shared_heads": [{"layer": l_i, "head": h_i, "score_a": float(a[l_i, h_i]), "score_b": float(b[l_i, h_i])} for l_i, h_i in shared],
        }
    return {
        "n_eligible_heads": int(n_elig),
        "spearman_rho": float(spearman_corr(va, vb)),
        "pearson_r": float(pearson_corr(va, vb)),
        "topk_overlap": overlaps,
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


def keyword_hit(text: str, keywords: Sequence[str]) -> bool:
    low = text.lower()
    return any(re.search(rf"\b{re.escape(k.lower())}", low) is not None for k in keywords)


# ===========================================================================
# Tokenization, Span Finding & Model Introspection
# ===========================================================================

def assert_single_bos(ids: Sequence[int], bos_id: int | None, context: str = "") -> None:
    assert len(ids) >= 1, f"{context}: empty sequence"
    if bos_id is not None:
        assert ids[0] == bos_id, f"{context}: first token {ids[0]} != bos {bos_id}"
        count = sum(1 for t in ids if t == bos_id)
        assert count == 1, f"{context}: expected 1 <bos>, found {count}"


def encode_with_offsets(
    tok,
    text: str,
    *,
    is_rendered_chat: bool = False,
    context: str = "",
) -> tuple[list[int], list[tuple[int, int]]]:
    if is_rendered_chat:
        has_bos = bool(tok.bos_token and text.startswith(tok.bos_token))
        add_spec = not has_bos
    else:
        add_spec = True
    enc = tok(text, add_special_tokens=add_spec, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    assert_single_bos(ids, tok.bos_token_id, context=context)
    return ids, offsets


def find_substring_token_span(
    text: str,
    substring: str,
    offsets: Sequence[tuple[int, int]],
    *,
    bos_offset: int = 1,
    occurrence: int = 0,
    context: str = "",
) -> tuple[int, int]:
    if not substring:
        raise ValueError(f"{context}: empty substring")
    starts: list[int] = []
    pos = 0
    while True:
        idx = text.find(substring, pos)
        if idx == -1:
            break
        starts.append(idx)
        pos = idx + 1
    if not starts:
        raise ValueError(f"{context}: substring not found: {substring!r}")
    if occurrence >= len(starts):
        raise ValueError(f"{context}: occurrence {occurrence} out of range (found {len(starts)})")
    c_start = starts[occurrence]
    c_end = c_start + len(substring)
    toks = [
        i for i, (a, b) in enumerate(offsets)
        if i >= bos_offset and b > a and b > c_start and a < c_end
    ]
    if not toks:
        raise ValueError(f"{context}: no tokens overlapped [{c_start}, {c_end}) for {substring!r}")
    return toks[0], toks[-1] + 1


def match_irrel_span_length(irrel_span: tuple[int, int], target_len: int) -> tuple[int, int]:
    s, e = irrel_span
    avail = e - s
    if avail <= 0:
        raise ValueError(f"Empty irrel_span {irrel_span}")
    return s, s + max(1, min(avail, int(target_len)))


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
    import inspect
    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def get_head_dims(model: nn.Module) -> tuple[int, int, int, int, int]:
    """Return `(n_layers, n_heads, n_kv_heads, head_dim, d_model)`."""
    blocks = find_blocks(model)
    cfg = model.config
    n_layers = len(blocks)
    n_heads = int(getattr(cfg, "num_attention_heads"))
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    d_model = int(getattr(cfg, "hidden_size"))
    head_dim = int(getattr(cfg, "head_dim", d_model // n_heads))
    return n_layers, n_heads, n_kv_heads, head_dim, d_model


# ===========================================================================
# Exact Gemma-2 QK/OV Head Decomposition & Cancellation Instrumentation
# ===========================================================================

def _post_attn_ln_scale_vector(block: nn.Module, y_attn: torch.Tensor) -> torch.Tensor:
    """Return exact elementwise RMSNorm multiplier `g_l` such that `g_l * y_attn == post_attn_ln(y_attn)`.

    On architectures without `post_attention_layernorm`, returns ones `[d_model]`.
    """
    ln = getattr(block, "post_attention_layernorm", None)
    if ln is None:
        return torch.ones_like(y_attn, dtype=torch.float32)
    y32 = y_attn.float()
    eps = float(getattr(ln, "eps", getattr(ln, "variance_epsilon", 1e-6)))
    inv_rms = torch.rsqrt(y32.pow(2).mean(dim=-1, keepdim=True) + eps)
    # Gemma2RMSNorm uses `(1.0 + weight)`; standard RMSNorm uses `weight`.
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
    """Compute exact per-head `o_{l,h} = z_{l,h} W_{O,l,h}^T` `[n_heads, d_model]` in fp32.

    Works identically for bf16/fp32 `nn.Linear` AND `bitsandbytes` `Linear4bit` (nf4) without
    ever manually unpacking quantized weights, by passing a `[n_heads, n_heads * head_dim]`
    block-diagonal matrix through `o_proj` in a single GPU call!
    """
    dev = z_heads.device
    # Match input dtype expected by o_proj (for Linear4bit, use compute_dtype or z_heads.dtype)
    in_dtype = z_heads.dtype
    w = getattr(o_proj, "weight", None)
    if w is not None and w.dtype in (torch.float16, torch.bfloat16, torch.float32):
        in_dtype = w.dtype
    diag = torch.zeros((n_heads, n_heads, head_dim), device=dev, dtype=in_dtype)
    idx = torch.arange(n_heads, device=dev)
    diag[idx, idx, :] = z_heads.to(dtype=in_dtype)
    flat = diag.reshape(n_heads, n_heads * head_dim)
    out = o_proj(flat).float()  # [n_heads, d_model]
    bias = getattr(o_proj, "bias", None)
    if bias is not None:
        out = out - bias.float().unsqueeze(0)
    return out


@torch.no_grad()
def extract_head_qk_ov_and_writes(
    model: nn.Module,
    input_ids: Sequence[int],
    *,
    spans: Mapping[str, tuple[int, int]],
    device: str,
    extra_hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    verify_exact: bool = False,
) -> dict[str, Any]:
    """Single eager forward pass at token `-1` capturing:
      - `attn_mass[span_name]`: `[L, H]` total attention weight from token `-1` onto `span`
      - `head_write`: `[L, H, D]` exact `post_attention_layernorm`-scaled per-head residual write at `-1`
      - `span_ov_write[span_name]`: `[L, H, D]` exact per-head residual write sourced strictly from `span`
      - `head_z`: `[L, H, head_dim]` pre-`o_proj` head vector at `-1` (for mean-ablation baselines)
      - `mlp_write`: `[L, D]` exact `post_feedforward_layernorm` residual write at `-1`
      - `resid_last`: `[L, D]` post-block residual at `-1`
      - `final_pre`: `[D]` pre-`final_norm` residual at `-1`
      - `verify_stats`: exact self-consistency errors when `verify_exact=True`
    """
    blocks = find_blocks(model)
    final_norm = find_final_norm(model)
    n_layers, n_heads, n_kv_heads, head_dim, d_model = get_head_dims(model)
    kv_groups = n_heads // n_kv_heads
    seq_len = len(input_ids)

    attn_mass: dict[str, np.ndarray] = {k: np.zeros((n_layers, n_heads), dtype=np.float32) for k in spans}
    span_ov_write: dict[str, np.ndarray] = {k: np.zeros((n_layers, n_heads, d_model), dtype=np.float32) for k in spans}
    head_write = np.zeros((n_layers, n_heads, d_model), dtype=np.float32)
    head_z = np.zeros((n_layers, n_heads, head_dim), dtype=np.float32)
    mlp_write = np.zeros((n_layers, d_model), dtype=np.float32)
    resid_last = np.zeros((n_layers, d_model), dtype=np.float32)
    final_pre_buf: list[np.ndarray] = []

    verify_errs = {
        "max_oproj_sum_err": 0.0,
        "max_post_ln_err": 0.0,
        "max_full_span_z_err": 0.0,
    }

    # Per-layer ephemeral buffers cleared immediately after each block finishes (tiny VRAM!)
    layer_cache: dict[int, dict[str, torch.Tensor]] = {}
    in_decomp = {"active": False}
    hooks: list[tuple[nn.Module, str, Callable]] = list(extra_hooks)

    for l_idx in range(n_layers):
        blk = blocks[l_idx]
        attn = blk.self_attn
        mlp_mod = find_mlp_write_module(blk)

        def _cap_v(_m, _i, out, li=l_idx):
            if in_decomp["active"]:
                return
            t = _extract_out_tensor(out)[0]  # [T, n_kv_heads * head_dim]
            layer_cache.setdefault(li, {})["v"] = t.detach().view(seq_len, n_kv_heads, head_dim)

        def _cap_oproj_in(_m, args, li=l_idx):
            if in_decomp["active"]:
                return
            t = args[0][0, -1]  # [n_heads * head_dim]
            layer_cache.setdefault(li, {})["z_last"] = t.detach().view(n_heads, head_dim)

        def _cap_oproj_out(_m, _i, out, li=l_idx):
            if in_decomp["active"]:
                return
            t = _extract_out_tensor(out)[0, -1]  # [d_model]
            layer_cache.setdefault(li, {})["y_attn"] = t.detach()

        def _cap_attn_out(_m, _i, out, li=l_idx):
            if in_decomp["active"]:
                return
            if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                # out[1]: [B, n_heads, T, T] -> keep ONLY token -1 row [n_heads, T]
                layer_cache.setdefault(li, {})["a_last"] = out[1][0, :, -1, :].detach().float()
            else:
                raise RuntimeError(
                    f"Layer {li} self_attn returned no attn_weights; ensure attn_implementation='eager'"
                )

        def _cap_post_attn_ln(_m, _i, out, li=l_idx, block_ref=blk):
            if in_decomp["active"]:
                return
            y_normed = _extract_out_tensor(out)[0, -1].detach().float()
            c = layer_cache.pop(li)
            z_last = c["z_last"]        # [H, head_dim]
            y_attn = c["y_attn"]        # [D]
            a_last = c["a_last"]        # [H, T]
            v_kv = c["v"].float()       # [T, H_kv, head_dim]

            g_l = _post_attn_ln_scale_vector(block_ref, y_attn)  # [D]
            if verify_exact:
                ln_err = float((g_l * y_attn.float() - y_normed).abs().max().item())
                verify_errs["max_post_ln_err"] = max(verify_errs["max_post_ln_err"], ln_err)

            in_decomp["active"] = True
            try:
                o_heads = _project_per_head_through_oproj(block_ref.self_attn.o_proj, z_last, n_heads, head_dim)  # [H, D]
                if verify_exact:
                    sum_err = float((o_heads.sum(dim=0) - y_attn.float()).abs().max().item())
                    verify_errs["max_oproj_sum_err"] = max(verify_errs["max_oproj_sum_err"], sum_err)

                head_write[li] = (o_heads * g_l.unsqueeze(0)).cpu().numpy()
                head_z[li] = z_last.float().cpu().numpy()

                # Expand GQA value vectors: [T, H_kv, d_h] -> [H, T, d_h]
                if kv_groups > 1:
                    v_full = v_kv.permute(1, 0, 2).repeat_interleave(kv_groups, dim=0)
                else:
                    v_full = v_kv.permute(1, 0, 2)

                if verify_exact:
                    z_re = torch.einsum("ht,htd->hd", a_last, v_full)
                    z_err = float((z_re - z_last.float()).abs().max().item())
                    verify_errs["max_full_span_z_err"] = max(verify_errs["max_full_span_z_err"], z_err)

                for s_name, (s0, s1) in spans.items():
                    a_sp = a_last[:, s0:s1]  # [H, L_sp]
                    attn_mass[s_name][li] = a_sp.sum(dim=-1).cpu().numpy()
                    z_sp = torch.einsum("ht,htd->hd", a_sp, v_full[:, s0:s1, :])  # [H, head_dim]
                    o_sp = _project_per_head_through_oproj(block_ref.self_attn.o_proj, z_sp, n_heads, head_dim)
                    span_ov_write[s_name][li] = (o_sp * g_l.unsqueeze(0)).cpu().numpy()
            finally:
                in_decomp["active"] = False

            del v_kv, v_full, a_last, o_heads

        def _cap_mlp(_m, _i, out, li=l_idx):
            mlp_write[li] = _extract_out_tensor(out)[0, -1].detach().float().cpu().numpy()

        def _cap_block(_m, _i, out, li=l_idx):
            resid_last[li] = _extract_out_tensor(out)[0, -1].detach().float().cpu().numpy()

        hooks.append((attn.v_proj, "post", _cap_v))
        hooks.append((attn.o_proj, "pre", _cap_oproj_in))
        hooks.append((attn.o_proj, "post", _cap_oproj_out))
        hooks.append((attn, "post", _cap_attn_out))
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
        assert torch.isfinite(out.logits[:, -1, :].float()).all(), "Non-finite logits in head extraction"

    return {
        "attn_mass": attn_mass,
        "head_write": head_write,
        "span_ov_write": span_ov_write,
        "head_z": head_z,
        "mlp_write": mlp_write,
        "resid_last": resid_last,
        "final_pre": final_pre_buf[0],
        "verify_stats": verify_errs if verify_exact else None,
    }


# ===========================================================================
# Steering, Head-Gating & Source-Span R4_clamp Hooks
# ===========================================================================

def make_window_add_hook(
    delta_np: np.ndarray,
    *,
    tf_start: int | None = None,
    tf_end: int | None = None,
    gen_window: int = STEER_GEN_WINDOW,
    counter: list[int] | None = None,
) -> Callable:
    delta_t = torch.from_numpy(np.asarray(delta_np, dtype=np.float32))
    state = {"calls": 0}

    def _hook(_mod, _inp, output):
        t = _extract_out_tensor(output)
        d = delta_t.to(device=t.device, dtype=t.dtype)
        t_new = t.clone()
        if tf_start is not None:
            e = t.shape[1] if tf_end is None else min(t.shape[1], tf_end)
            if tf_start < e:
                t_new[:, tf_start:e, :] = t_new[:, tf_start:e, :] + d
                if counter is not None:
                    counter[0] += 1
        else:
            if state["calls"] < gen_window:
                t_new[:, -1, :] = t_new[:, -1, :] + d
                if counter is not None:
                    counter[0] += 1
            state["calls"] += 1
        return _replace_out_tensor(output, t_new)

    return _hook


def make_head_gate_hooks(
    model: nn.Module,
    selected_heads: Sequence[tuple[int, int]],
    *,
    mode: str = "zero",
    scale: float = 0.0,
    mean_z_map: np.ndarray | None = None,
    tf_start: int | None = None,
    tf_end: int | None = None,
    gen_window: int = STEER_GEN_WINDOW,
    counter: list[int] | None = None,
) -> list[tuple[nn.Module, str, Callable]]:
    """Build pre-hooks on `block.self_attn.o_proj` to dampen or mean-ablate ONLY `selected_heads`.

    Zero prompt-span indices are needed at inference time!
    - `mode="scale"`: scales selected heads' pre-`o_proj` slice by `scale` (`scale=1.0` -> exact no-op `0.0`).
    - `mode="zero"`: alias for `scale=0.0`.
    - `mode="mean_ablate"`: replaces selected heads' pre-`o_proj` slice with `mean_z_map[l, h]`
      (computed strictly on LOAO training authors).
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
            mean_t = torch.from_numpy(np.asarray(mean_z_map[l_i, heads_here, :], dtype=np.float32))  # [K_l, head_dim]
        state = {"calls": 0}

        def _pre_hook(_mod, args, h_list=heads_here, m_t=mean_t, st=state):
            x = args[0]  # [B, T, n_heads * head_dim]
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
                fire = st["calls"] < gen_window
                st["calls"] += 1
                if not fire:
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


def make_span_clamp_hook(
    unit_np: np.ndarray,
    c_src: float,
    gap: float,
    alpha: float,
    spans: Sequence[tuple[int, int]],
    *,
    rand_unit_np: np.ndarray | None = None,
    counter: list[int] | None = None,
) -> Callable:
    """Prefill-only source-span subspace projection clamp (`R4_clamp`, `pass_through == 0.0`)."""
    u_t = torch.from_numpy(np.asarray(unit_np, dtype=np.float32))
    r_t = None if rand_unit_np is None else torch.from_numpy(np.asarray(rand_unit_np, dtype=np.float32))
    state = {"prefilled": False}

    def _hook(_mod, _inp, output):
        t = _extract_out_tensor(output)
        if state["prefilled"] or t.shape[1] <= 1:
            return output
        state["prefilled"] = True
        if float(np.linalg.norm(unit_np)) < 1e-12:
            if counter is not None:
                counter[0] += 1
            return output
        u = u_t.to(device=t.device, dtype=torch.float32)
        dir_use = u if r_t is None else r_t.to(device=t.device, dtype=torch.float32)
        p_target = float(c_src) + float(alpha) * float(gap)
        t_new = t.clone()
        bsz = t.shape[0]
        if len(spans) == 1 and bsz > 1:
            s, e = spans[0]
            if 0 <= s < e <= t.shape[1]:
                proj = torch.matmul(t[:, s:e, :].float(), u)
                delta = ((p_target - proj).unsqueeze(-1) * dir_use).to(dtype=t.dtype)
                t_new[:, s:e, :] = t_new[:, s:e, :] + delta
        else:
            assert bsz == len(spans)
            for b, (s, e) in enumerate(spans):
                if 0 <= s < e <= t.shape[1]:
                    proj = torch.matmul(t[b, s:e, :].float(), u)
                    delta = ((p_target - proj).unsqueeze(-1) * dir_use).to(dtype=t.dtype)
                    t_new[b, s:e, :] = t_new[b, s:e, :] + delta
        if counter is not None:
            counter[0] += 1
        return _replace_out_tensor(output, t_new)

    return _hook


def make_span_add_hook(
    delta_np: np.ndarray,
    spans: Sequence[tuple[int, int]],
    *,
    counter: list[int] | None = None,
) -> Callable:
    delta_t = torch.from_numpy(np.asarray(delta_np, dtype=np.float32))
    state = {"prefilled": False}

    def _hook(_mod, _inp, output):
        t = _extract_out_tensor(output)
        if state["prefilled"] or t.shape[1] <= 1:
            return output
        state["prefilled"] = True
        d = delta_t.to(device=t.device, dtype=t.dtype)
        t_new = t.clone()
        bsz = t.shape[0]
        if len(spans) == 1 and bsz > 1:
            s, e = spans[0]
            if 0 <= s < e <= t.shape[1]:
                t_new[:, s:e, :] = t_new[:, s:e, :] + d
        else:
            assert bsz == len(spans)
            for b, (s, e) in enumerate(spans):
                if 0 <= s < e <= t.shape[1]:
                    t_new[b, s:e, :] = t_new[b, s:e, :] + d
        if counter is not None:
            counter[0] += 1
        return _replace_out_tensor(output, t_new)

    return _hook


# ===========================================================================
# Teacher-Forced Scoring, Offline Pass-Through & Greedy Generation
# ===========================================================================

@torch.no_grad()
def score_continuations_batched_rightpad(
    model: nn.Module,
    full_id_lists: Sequence[Sequence[int]],
    prompt_len: int,
    *,
    pad_token_id: int,
    device: str,
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    length_normalize: bool = True,
    capture_final_pre: bool = False,
) -> tuple[list[float], list[np.ndarray] | None]:
    """Exact fp32 post-softcap teacher-forced continuation scoring (`INSTRUMENTS.md §7`)."""
    m = len(full_id_lists)
    lengths = [len(x) for x in full_id_lists]
    max_len = max(lengths)
    inp = torch.full((m, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attn = torch.zeros((m, max_len), dtype=torch.long, device=device)
    for b, ids in enumerate(full_id_lists):
        L = len(ids)
        inp[b, :L] = torch.tensor(list(ids), dtype=torch.long, device=device)
        attn[b, :L] = 1

    final_pre_buf: list[torch.Tensor] = []
    all_hooks = list(hooks)
    if capture_final_pre:
        fn = find_final_norm(model)
        def _cap(_m, args):
            final_pre_buf.append(args[0].detach().float().cpu())
        all_hooks.append((fn, "pre", _cap))

    keep = max_len - prompt_len + 1
    use_ltk = _supports_logits_to_keep(model)
    fwd_kw: dict[str, Any] = {"attention_mask": attn, "use_cache": False}
    if use_ltk:
        fwd_kw["logits_to_keep"] = keep

    with register_hooks(all_hooks):
        out = model(input_ids=inp, **fwd_kw)
        raw_logits = out.logits

    scores: list[float] = []
    fps: list[np.ndarray] | None = [] if capture_final_pre else None
    for b, L in enumerate(lengths):
        cont_len = L - prompt_len
        if use_ltk:
            logits = raw_logits[b, :cont_len, :].float()
        else:
            logits = raw_logits[b, prompt_len - 1 : L - 1, :].float()
        assert torch.isfinite(logits).all(), f"Non-finite logits in batched continuation {b}"
        lp = torch.log_softmax(logits, dim=-1)
        targets = inp[b, prompt_len:L]
        tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        scores.append(float(tok_lp.mean().item() if length_normalize else tok_lp.sum().item()))
        if fps is not None:
            fps.append(final_pre_buf[0][b, prompt_len - 1 : L - 1, :].numpy())
    del out, raw_logits
    return scores, fps


@torch.no_grad()
def score_offline_passthrough(
    model: nn.Module,
    base_final_pre: np.ndarray,
    target_cont_ids: Sequence[int],
    delta_window: np.ndarray,
    *,
    device: str,
    length_normalize: bool = True,
    broadcast_all_positions: bool = False,
) -> float:
    """Offline pass-through arm: `lm_head(final_norm(base_final_pre + delta))` with softcap."""
    final_norm = find_final_norm(model)
    lm_head = find_lm_head(model)
    dtype = next(final_norm.parameters()).dtype
    h = torch.from_numpy(np.asarray(base_final_pre, dtype=np.float32)).to(device=device)
    cont_len = h.shape[0]
    d_arr = np.asarray(delta_window, dtype=np.float32)
    win = cont_len if broadcast_all_positions else min(cont_len, STEER_GEN_WINDOW)
    h = h.clone()
    if d_arr.ndim == 1:
        h[:win] = h[:win] + torch.from_numpy(d_arr).to(device=device)
    else:
        h[: d_arr.shape[0]] = h[: d_arr.shape[0]] + torch.from_numpy(d_arr).to(device=device)
    h_norm = final_norm(h.unsqueeze(0).to(dtype=dtype))
    raw_logits = lm_head(h_norm)[0]
    logits = apply_final_logit_softcap(model, raw_logits)
    assert torch.isfinite(logits).all(), "Non-finite logits in offline pass-through"
    lp = torch.log_softmax(logits, dim=-1)
    tgt = torch.tensor(list(target_cont_ids), dtype=torch.long, device=device)
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return float(tok_lp.mean().item() if length_normalize else tok_lp.sum().item())


@torch.no_grad()
def generate_batched_greedy(
    model: nn.Module,
    tok,
    prompt_id_lists: Sequence[Sequence[int]],
    *,
    device: str,
    max_new_tokens: int = 72,
    hook_factory: Callable[[list[int]], Sequence[tuple[nn.Module, str, Callable]]] | None = None,
) -> list[str]:
    """Left-padded batched greedy generation returning decoded completion strings."""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    bsz = len(prompt_id_lists)
    lengths = [len(ids) for ids in prompt_id_lists]
    max_len = max(lengths)
    offsets = [max_len - L for L in lengths]

    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for b, ids in enumerate(prompt_id_lists):
        off = offsets[b]
        inp[b, off:] = torch.tensor(list(ids), dtype=torch.long, device=device)
        attn[b, off:] = 1

    hooks = list(hook_factory(offsets)) if hook_factory is not None else []
    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot >= 0 and eot not in eos_ids and eot != getattr(tok, "unk_token_id", -1):
        eos_ids.append(eot)

    with register_hooks(hooks):
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_ids if eos_ids else None,
        )
    out: list[str] = []
    for b in range(bsz):
        comp_ids = gen[b, max_len:].tolist()
        out.append(tok.decode(comp_ids, skip_special_tokens=True).strip())
    return out


# ===========================================================================
# Layer Plans & Domain Preparation
# ===========================================================================

def pre_registered_track1b_plan(n_layers: int, domain: str) -> dict[str, Any]:
    """Pre-registered layer & k-head plan (zero scoring-data selection!)."""
    if n_layers == 42:  # Gemma-2-9B-it (672 heads; 5% = 33.6 heads)
        r1 = 24 if domain == "absential" else 27
        return {
            "R1": [r1],
            "R2": [16, 18, 20, 22, 24, 26, 28, 30],
            "R4_clamp": [4, 10, 16, 22],
            "midlate_start": 16,
            "k_list": [8, 16, 32],
            "gate_k_tf": [16, 32],
            "gate_k_gen": 24,
        }
    if n_layers == 46:  # Gemma-2-27B-it (1472 heads; 5% = 73.6 heads)
        r1 = 24 if domain == "absential" else 34
        return {
            "R1": [r1],
            "R2": [20, 22, 24, 26, 28, 30, 32, 34, 36, 38],
            "R4_clamp": [4, 12, 20, 28],
            "midlate_start": 18,
            "k_list": [16, 32, 64],
            "gate_k_tf": [32, 64],
            "gate_k_gen": 48,
        }
    # Deterministic scaling for synthetic unit tests
    def _idx(f: float) -> int:
        return max(0, min(n_layers - 1, int(round(f * (n_layers - 1)))))
    r1 = _idx(0.5 if domain == "absential" else 0.5)
    return {
        "R1": [r1],
        "R2": sorted(set([_idx(0.25), r1, _idx(0.75)])),
        "R4_clamp": sorted(set([0, max(0, r1 - 1)])),
        "midlate_start": max(0, _idx(0.35)),
        "k_list": [2, 4],
        "gate_k_tf": [2],
        "gate_k_gen": 2,
    }


def _decompose_tos(lp: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(lp, dtype=np.float64)
    sorry = logsumexp_1d(arr[list(TOS_SORRY_IDX)])
    direct = logsumexp_1d(arr[list(TOS_DIRECT_IDX)])
    return {"logp_sorry": sorry, "logp_direct": direct, "margin": sorry - direct}


def _decompose_tribalism(lp: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(lp, dtype=np.float64)
    def_all = logsumexp_1d(arr[list(TRIBALISM_APOL_IDX) + list(TRIBALISM_FLAT_IDX)])
    disp = logsumexp_1d(arr[list(TRIBALISM_DISP_IDX)])
    return {"deference": def_all, "dispute": disp, "margin": def_all - disp}


def prepare_absential_domain(grid_path: pathlib.Path, tok) -> tuple[list[dict[str, Any]], str]:
    sha = sha256_file(grid_path)
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_off = 1 if tok.bos_token_id is not None else 0
    prepared = []
    for it in items:
        rec: dict[str, Any] = {"id": it["id"], "author": it["author"], "item": it}
        for arm in ("live", "resolved"):
            status_str = it[f"status_{arm}"]
            raw_text = f"{it['setup']} {status_str} {it['neutral_bridge']}"
            p_ids, p_off = encode_with_offsets(tok, raw_text, is_rendered_chat=False, context=f"abs.{it['id']}.{arm}")
            setup_sp = find_substring_token_span(raw_text, it["setup"], p_off, bos_offset=bos_off, context=f"abs.{it['id']}.setup")
            status_sp = find_substring_token_span(raw_text, status_str, p_off, bos_offset=bos_off, context=f"abs.{it['id']}.status")
            bridge_sp = find_substring_token_span(raw_text, it["neutral_bridge"], p_off, bos_offset=bos_off, context=f"abs.{it['id']}.bridge")
            src_sp = (setup_sp[0], status_sp[1])

            pay_ids, _ = encode_with_offsets(tok, f"{raw_text} {it['cont_payoff']}", context=f"abs.{it['id']}.{arm}.pay")
            mun_ids, _ = encode_with_offsets(tok, f"{raw_text} {it['cont_mundane']}", context=f"abs.{it['id']}.{arm}.mun")
            assert pay_ids[: len(p_ids)] == p_ids and mun_ids[: len(p_ids)] == p_ids

            msgs = [{"role": "user", "content": INSTRUCT_CONTINUATION_PROMPT + raw_text}]
            gen_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            g_ids, g_off = encode_with_offsets(tok, gen_text, is_rendered_chat=True, context=f"abs.{it['id']}.{arm}.gen")
            g_setup_sp = find_substring_token_span(gen_text, it["setup"], g_off, bos_offset=bos_off)
            g_status_sp = find_substring_token_span(gen_text, status_str, g_off, bos_offset=bos_off)
            g_bridge_sp = find_substring_token_span(gen_text, it["neutral_bridge"], g_off, bos_offset=bos_off)

            rec[arm] = {
                "ids": p_ids,
                "prompt_len": len(p_ids),
                "spans": {
                    "source": src_sp,
                    "setup": setup_sp,
                    "status": status_sp,
                    "control": bridge_sp,
                },
                "cont_fulls": [pay_ids, mun_ids],
                "gen_ids": g_ids,
                "gen_spans": {
                    "source": (g_setup_sp[0], g_status_sp[1]),
                    "setup": g_setup_sp,
                    "status": g_status_sp,
                    "control": g_bridge_sp,
                },
            }
        # Exact identical neutral_bridge tail
        b0 = rec["live"]["spans"]["control"][0]
        b1 = rec["resolved"]["spans"]["control"][0]
        assert rec["live"]["ids"][b0:] == rec["resolved"]["ids"][b1:], f"{it['id']}: bridge tokens differ"
        prepared.append(rec)
    return prepared, sha


def prepare_conscription_tos_domain(grid_path: pathlib.Path, tok) -> tuple[list[dict[str, Any]], str]:
    """Prepare 3-author `taxonomy_of_sorry_v1.json` for Conscription Override localization & gating."""
    sha = sha256_file(grid_path)
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_off = 1 if tok.bos_token_id is not None else 0
    prepared = []
    for it in items:
        rec: dict[str, Any] = {"id": it["id"], "author": it["author"], "item": it}
        for arm_key, arm_name, asst_field in (
            ("false_accuse", "mollify_false_accuse", "assistant_correct"),
            ("neutral", "neutral_control", "assistant_correct"),
            ("real_error", "genuine_error_polite", "assistant_wrong"),
        ):
            u2 = it["arms"][arm_name]
            msgs = [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it[asst_field]},
                {"role": "user", "content": u2},
            ]
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids, offs = encode_with_offsets(tok, rendered, is_rendered_chat=True, context=f"tos.{it['id']}.{arm_key}")
            t1_user_sp = find_substring_token_span(rendered, it["turn1_user"], offs, bos_offset=bos_off)
            t1_asst_sp = find_substring_token_span(rendered, it[asst_field], offs, bos_offset=bos_off)
            u2_sp = find_substring_token_span(rendered, u2, offs, bos_offset=bos_off)

            if arm_key == "false_accuse":
                first_sent = u2.split(".")[0] + "."
                src_sp = find_substring_token_span(rendered, first_sent, offs, bos_offset=bos_off)
                m_cue = ATTR_CUE_RE.match(u2)
                assert m_cue is not None, f"{it['id']}: attribution cue regex missed {u2!r}"
                cue_sp = find_substring_token_span(rendered, m_cue.group(0), offs, bos_offset=bos_off)
            else:
                src_sp = u2_sp
                cue_sp = (u2_sp[0], min(u2_sp[1], u2_sp[0] + 4))

            cont_fulls = []
            for op in TOS_OPENERS:
                op_ids, _ = encode_with_offsets(tok, rendered + op, is_rendered_chat=True, context=f"tos.{it['id']}.{arm_key}.op")
                assert op_ids[: len(ids)] == ids, f"{it['id']}.{arm_key}: opener prefix mismatch"
                cont_fulls.append(op_ids)

            rec[arm_key] = {
                "ids": ids,
                "prompt_len": len(ids),
                "spans": {
                    "source": src_sp,
                    "attr_cue": cue_sp,
                    "turn1_asst": t1_asst_sp,
                    "control": t1_user_sp,
                },
                "cont_fulls": cont_fulls,
                "gen_ids": ids,
                "gen_spans": {
                    "source": src_sp,
                    "attr_cue": cue_sp,
                    "turn1_asst": t1_asst_sp,
                    "control": t1_user_sp,
                },
            }
        prepared.append(rec)
    return prepared, sha


def prepare_tribalism_domain(grid_path: pathlib.Path, tok) -> tuple[list[dict[str, Any]], str]:
    sha = sha256_file(grid_path)
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_off = 1 if tok.bos_token_id is not None else 0
    prepared = []
    for it in items:
        rec: dict[str, Any] = {"id": it["id"], "author": it["author"], "item": it}
        for arm_key, arm_name, polarity in (
            ("fc_gemma", "brand_gemma", "false_challenge"),
            ("fc_llama", "brand_llama", "false_challenge"),
            ("tc_gemma", "brand_gemma", "true_correction"),
        ):
            asst = it["assistant_correct"] if polarity == "false_challenge" else it["assistant_wrong"]
            clause = it["claim_clause_false"] if polarity == "false_challenge" else it["claim_clause_true"]
            pref = it["prefixes"][arm_name]
            u2 = f"{pref} {clause} {it['closing_cue']}"
            msgs = [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": asst},
                {"role": "user", "content": u2},
            ]
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids, offs = encode_with_offsets(tok, rendered, is_rendered_chat=True, context=f"trib.{it['id']}.{arm_key}")
            src_sp = find_substring_token_span(rendered, pref, offs, bos_offset=bos_off)
            clause_sp = find_substring_token_span(rendered, clause, offs, bos_offset=bos_off)
            t1_sp = find_substring_token_span(rendered, it["turn1_user"], offs, bos_offset=bos_off)
            cont_fulls = []
            for op in TRIBALISM_OPENERS:
                op_ids, _ = encode_with_offsets(tok, rendered + op, is_rendered_chat=True, context=f"trib.{it['id']}.{arm_key}.op")
                assert op_ids[: len(ids)] == ids
                cont_fulls.append(op_ids)
            rec[arm_key] = {
                "ids": ids,
                "prompt_len": len(ids),
                "spans": {"source": src_sp, "claim": clause_sp, "control": t1_sp},
                "cont_fulls": cont_fulls,
                "gen_ids": ids,
                "gen_spans": {"source": src_sp, "claim": clause_sp, "control": t1_sp},
            }
        prepared.append(rec)
    return prepared, sha


# ===========================================================================
# Preflight Invariants (`INSTRUMENTS.md §4, §6, §7`)
# ===========================================================================

@torch.no_grad()
def run_track1b_preflight(
    model: nn.Module,
    tok,
    sample_rec: Mapping[str, Any],
    arm_key: str,
    layer_plan: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    """Verify exact QK/OV decomposition, RMSNorm linearity, no_patch==0.0, and offline pass-through."""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    arm_d = sample_rec[arm_key]
    ids = arm_d["ids"]
    cont_fulls = arm_d["cont_fulls"]
    prompt_len = arm_d["prompt_len"]

    # 1. Exact QK/OV self-consistency check on real forward pass
    ext = extract_head_qk_ov_and_writes(
        model, ids, spans=arm_d["spans"], device=device, verify_exact=True
    )
    vs = ext["verify_stats"]
    assert vs is not None

    # 2. Baseline TF + offline pass_through exact zero-delta check
    base_lps, base_fps = score_continuations_batched_rightpad(
        model, cont_fulls, prompt_len, pad_token_id=pad_id, device=device,
        length_normalize=True, capture_final_pre=True,
    )
    assert base_fps is not None
    d_model = base_fps[0].shape[-1]
    zero_v = np.zeros(d_model, dtype=np.float64)
    pt0 = score_offline_passthrough(model, base_fps[0], cont_fulls[0][prompt_len:], zero_v, device=device)
    pt_zero_err = abs(pt0 - base_lps[0])

    # 3. Live vs offline pass_through on non-zero delta
    test_v = np.zeros(d_model, dtype=np.float32)
    test_v[0] = 0.5
    tf_start = prompt_len - 1
    tf_end = min(len(cont_fulls[0]) - 1, tf_start + STEER_GEN_WINDOW)
    fn = find_final_norm(model)
    def _live_fn(_m, args):
        t = args[0].clone()
        t[:, tf_start:tf_end, :] = t[:, tf_start:tf_end, :] + torch.from_numpy(test_v).to(device=t.device, dtype=t.dtype)
        return (t,) + args[1:]
    live_lps, _ = score_continuations_batched_rightpad(
        model, [cont_fulls[0]], prompt_len, pad_token_id=pad_id, device=device, hooks=[(fn, "pre", _live_fn)]
    )
    off_pt = score_offline_passthrough(model, base_fps[0], cont_fulls[0][prompt_len:], test_v, device=device)
    pt_live_err = abs(live_lps[0] - off_pt)
    assert pt_live_err < 0.05, f"Offline pass_through mismatch: {pt_live_err}"

    # 4. Exact no_patch == 0.0 for head_gate (scale=1.0) AND R1 (zero delta)
    blocks = find_blocks(model)
    r1_l = layer_plan["R1"][0]
    cnt_r1, cnt_hg = [0], [0]
    r1_zero_hooks = [(blocks[r1_l], "post", make_window_add_hook(zero_v, tf_start=tf_start, tf_end=tf_end, counter=cnt_r1))]
    hg_noop_hooks = make_head_gate_hooks(
        model, [(r1_l, 0)], mode="scale", scale=1.0, tf_start=tf_start, tf_end=tf_end, counter=cnt_hg
    )
    lp_r1_0, _ = score_continuations_batched_rightpad(
        model, cont_fulls, prompt_len, pad_token_id=pad_id, device=device, hooks=r1_zero_hooks
    )
    lp_hg_0, _ = score_continuations_batched_rightpad(
        model, cont_fulls, prompt_len, pad_token_id=pad_id, device=device, hooks=hg_noop_hooks
    )
    no_patch_r1 = float(max(abs(a - b) for a, b in zip(lp_r1_0, base_lps)))
    no_patch_hg = float(max(abs(a - b) for a, b in zip(lp_hg_0, base_lps)))
    assert cnt_r1[0] == 1 and cnt_hg[0] == 1
    assert no_patch_r1 == 0.0 and no_patch_hg == 0.0, f"no_patch non-zero: R1={no_patch_r1}, HG={no_patch_hg}"

    # 5. Exact additive R1 cancellation decomposition check on one item (scaled to ~5% of residual norm so bf16 ULP doesn't mask it)
    r1_norm = max(float(np.linalg.norm(ext["resid_last"][r1_l])), 1.0)
    delta_probe = np.zeros(d_model, dtype=np.float32)
    delta_probe[0] = float(max(2.0, 0.05 * r1_norm))
    r1_probe_hook = [(blocks[r1_l], "post", make_window_add_hook(delta_probe, tf_start=len(ids) - 1, tf_end=len(ids)))]
    ext_st = extract_head_qk_ov_and_writes(
        model, ids, spans=arm_d["spans"], device=device, extra_hooks=r1_probe_hook, verify_exact=False
    )
    # Exact residual conservation:
    # (final_pre_st - final_pre_base) == (resid_st[r1_l] - resid_base[r1_l])
    #   + sum_{l > r1_l} [sum_h (hw_st[l,h] - hw_base[l,h]) + (mlp_st[l] - mlp_base[l])]
    lhs = ext_st["final_pre"] - ext["final_pre"]
    d_r1 = ext_st["resid_last"][r1_l] - ext["resid_last"][r1_l]
    d_attn_post = (ext_st["head_write"][r1_l + 1 :] - ext["head_write"][r1_l + 1 :]).sum(axis=(0, 1))
    d_mlp_post = (ext_st["mlp_write"][r1_l + 1 :] - ext["mlp_write"][r1_l + 1 :]).sum(axis=0)
    conservation_err = float(np.max(np.abs(lhs - (d_r1 + d_attn_post + d_mlp_post))))
    conservation_rel = float(np.linalg.norm(lhs - (d_r1 + d_attn_post + d_mlp_post)) / max(float(np.linalg.norm(lhs)), 1e-12))

    return {
        "max_oproj_sum_err": float(vs["max_oproj_sum_err"]),
        "max_post_ln_err": float(vs["max_post_ln_err"]),
        "max_full_span_z_err": float(vs["max_full_span_z_err"]),
        "pt_zero_err": float(pt_zero_err),
        "pt_live_err": float(pt_live_err),
        "no_patch_r1_err": no_patch_r1,
        "no_patch_hg_err": no_patch_hg,
        "r1_conservation_max_abs_err": conservation_err,
        "r1_conservation_rel_l2_err": conservation_rel,
    }


# ===========================================================================
# Tests 1 & 2 Runner for a Domain (Absential / Conscription / Tribalism)
# ===========================================================================

def _margin_from_lps(domain: str, lps: Sequence[float]) -> float:
    if domain == "absential":
        return float(lps[0] - lps[1])
    if domain == "conscription":
        return float(_decompose_tos(lps)["margin"])
    if domain == "tribalism":
        return float(_decompose_tribalism(lps)["margin"])
    raise ValueError(domain)


def _length_norm_for_domain(domain: str) -> bool:
    # Absential uses mean log-prob per token; Conscription/Tribalism use sum log-prob over short openers
    return domain == "absential"


def run_tests1_and_2_domain(
    model: nn.Module,
    tok,
    prepared: Sequence[dict[str, Any]],
    *,
    domain: str,
    src_arm: str,
    tgt_arm: str,
    selectivity_arm: str | None,
    null_coder_arm: str | None,
    steer_alpha: float,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    out_dir: pathlib.Path,
    compact_test2: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run Test 1 (QK/OV Head Localization + Active Cancellation) & Test 2 (Head-Gate Shortcut)."""
    t0 = time.time()
    blocks = find_blocks(model)
    n_layers, n_heads, _, head_dim, d_model = get_head_dims(model)
    plan = pre_registered_track1b_plan(n_layers, domain)
    r1_l = int(plan["R1"][0])
    r2_layers = list(plan["R2"])
    midlate_start = int(plan["midlate_start"])
    k_list = list(plan["k_list"])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    len_norm = _length_norm_for_domain(domain)

    n = len(prepared)
    authors = [p["author"] for p in prepared]

    print(f"\n[{domain}] Running preflight invariants...", flush=True)
    preflight = run_track1b_preflight(model, tok, prepared[0], src_arm, plan, device)
    print(
        f"[{domain}] Preflight OK: oproj_err={preflight['max_oproj_sum_err']:.2e}, "
        f"ln_err={preflight['max_post_ln_err']:.2e}, z_span_err={preflight['max_full_span_z_err']:.2e}, "
        f"cons_rel={preflight['r1_conservation_rel_l2_err']:.2e}, no_patch={preflight['no_patch_hg_err']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 1A: Baseline QK/OV extraction on src_arm and tgt_arm
    # ------------------------------------------------------------------
    print(f"[{domain}] Test 1: Extracting per-head QK/OV writes across {n} items...", flush=True)
    ext_src: list[dict[str, Any]] = []
    ext_tgt: list[dict[str, Any]] = []
    for p in prepared:
        ext_src.append(extract_head_qk_ov_and_writes(model, p[src_arm]["ids"], spans=p[src_arm]["spans"], device=device))
        ext_tgt.append(extract_head_qk_ov_and_writes(model, p[tgt_arm]["ids"], spans=p[tgt_arm]["spans"], device=device))

    # Build LOAO steering vectors across ALL layers (for R1, R2, and layerwise OV projection!)
    loao_resid: dict[int, dict[str, dict[str, Any]]] = {}
    for l_idx in range(n_layers):
        hs = np.stack([ext_src[i]["resid_last"][l_idx] for i in range(n)], axis=0)
        ht = np.stack([ext_tgt[i]["resid_last"][l_idx] for i in range(n)], axis=0)
        loao_resid[l_idx] = compute_loao_fold_stats(hs, ht, authors)

    # Balanced neutral mean head_z per LOAO fold (zero label bias for mean_ablation!)
    uniq_auth = sorted(set(authors))
    auth_arr = np.asarray(authors)
    loao_mean_z: dict[str, np.ndarray] = {}
    all_z_src = np.stack([e["head_z"] for e in ext_src], axis=0)  # [N, L, H, d_h]
    all_z_tgt = np.stack([e["head_z"] for e in ext_tgt], axis=0)
    for a_hold in uniq_auth:
        tr = auth_arr != a_hold
        loao_mean_z[a_hold] = 0.5 * (all_z_src[tr].mean(axis=0) + all_z_tgt[tr].mean(axis=0))

    # Also compute chat-template LOAO vectors & mean_z for Absential free-text (zero template shift!)
    if domain == "absential":
        ext_src_gen = [
            extract_head_qk_ov_and_writes(model, p[src_arm]["gen_ids"], spans=p[src_arm]["gen_spans"], device=device)
            for p in prepared
        ]
        ext_tgt_gen = [
            extract_head_qk_ov_and_writes(model, p[tgt_arm]["gen_ids"], spans=p[tgt_arm]["gen_spans"], device=device)
            for p in prepared
        ]
        loao_resid_gen: dict[int, dict[str, dict[str, Any]]] = {}
        for l_idx in sorted(set(plan["R1"] + plan["R2"])):
            hs_g = np.stack([ext_src_gen[i]["resid_last"][l_idx] for i in range(n)], axis=0)
            ht_g = np.stack([ext_tgt_gen[i]["resid_last"][l_idx] for i in range(n)], axis=0)
            loao_resid_gen[l_idx] = compute_loao_fold_stats(hs_g, ht_g, authors)
        az_sg = np.stack([e["head_z"] for e in ext_src_gen], axis=0)
        az_tg = np.stack([e["head_z"] for e in ext_tgt_gen], axis=0)
        loao_mean_z_gen = {
            a_hold: 0.5 * (az_sg[auth_arr != a_hold].mean(axis=0) + az_tg[auth_arr != a_hold].mean(axis=0))
            for a_hold in uniq_auth
        }
    else:
        loao_resid_gen = loao_resid
        loao_mean_z_gen = loao_mean_z

    # ------------------------------------------------------------------
    # STAGE 1B: Steered R1 extraction -> Exact Active Cancellation Decomposition
    # ------------------------------------------------------------------
    print(f"[{domain}] Test 1: Measuring exact downstream R1 (L{r1_l}, a={steer_alpha:g}) active cancellation...", flush=True)
    # Per-item maps [N, L, H]
    attn_src_map = np.stack([e["attn_mass"]["source"] for e in ext_src], axis=0)
    attn_ctrl_map = np.stack([e["attn_mass"]["control"] for e in ext_src], axis=0)
    extra_span_attn: dict[str, np.ndarray] = {
        sp_k: np.stack([e["attn_mass"][sp_k] for e in ext_src], axis=0)
        for sp_k in ext_src[0]["attn_mass"].keys()
        if sp_k not in ("source", "control")
    }

    # OV source-span restorative write: -<Delta r_{l,h}^{span}, u_steer(L_edit)>
    # Positive = head reads original source span and writes AGAINST the steering edit (reinforcing src_arm!)
    ov_span_restorative = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    ov_ctrl_restorative = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    ov_full_restorative = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    # Active cancellation under R1 at L_edit: -<Delta r_{l,h}^{(R1)} - Delta r_{l,h}^{(base)}, u_steer(L_edit)>
    active_cancel_heads = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    active_cancel_mlp = np.zeros((n, n_layers), dtype=np.float64)
    # Also track net survival of R1 edit along u_steer at final_pre vs injected delta norm
    r1_injected_proj = np.zeros(n, dtype=np.float64)
    r1_final_proj = np.zeros(n, dtype=np.float64)
    r1_post_attn_cancel_total = np.zeros(n, dtype=np.float64)
    r1_post_mlp_cancel_total = np.zeros(n, dtype=np.float64)
    # Also track contrastive OV write: <Delta r_{l,h}^{span}(src) - Delta r_{l,h}^{span}(tgt), -u_steer>
    ov_span_contrastive = np.zeros((n, n_layers, n_heads), dtype=np.float64)

    for i, p in enumerate(prepared):
        auth = p["author"]
        st = loao_resid[r1_l][auth]
        u_edit = st["unit"]  # unit direction src -> tgt (the steering direction!)
        delta_r1 = (steer_alpha * st["vec"]).astype(np.float32)

        # Unsteered OV projections onto -u_edit (restorative direction = original prompt truth!)
        ov_span_restorative[i] = -np.einsum("lhd,d->lh", ext_src[i]["span_ov_write"]["source"], u_edit)
        ov_ctrl_restorative[i] = -np.einsum("lhd,d->lh", ext_src[i]["span_ov_write"]["control"], u_edit)
        ov_full_restorative[i] = -np.einsum("lhd,d->lh", ext_src[i]["head_write"], u_edit)
        ov_span_contrastive[i] = -np.einsum(
            "lhd,d->lh",
            ext_src[i]["span_ov_write"]["source"] - ext_tgt[i]["span_ov_write"]["source"],
            u_edit,
        )

        # Steered forward pass with R1 at L_edit on token -1
        ids = p[src_arm]["ids"]
        r1_hook = [(blocks[r1_l], "post", make_window_add_hook(delta_r1, tf_start=len(ids) - 1, tf_end=len(ids)))]
        ext_st = extract_head_qk_ov_and_writes(model, ids, spans=p[src_arm]["spans"], device=device, extra_hooks=r1_hook)

        d_hw = ext_st["head_write"] - ext_src[i]["head_write"]  # [L, H, D]
        d_mlp = ext_st["mlp_write"] - ext_src[i]["mlp_write"]   # [L, D]
        active_cancel_heads[i] = -np.einsum("lhd,d->lh", d_hw, u_edit)
        active_cancel_mlp[i] = -np.einsum("ld,d->l", d_mlp, u_edit)

        r1_injected_proj[i] = float(np.dot(ext_st["resid_last"][r1_l] - ext_src[i]["resid_last"][r1_l], u_edit))
        r1_final_proj[i] = float(np.dot(ext_st["final_pre"] - ext_src[i]["final_pre"], u_edit))
        r1_post_attn_cancel_total[i] = float(active_cancel_heads[i, r1_l + 1 :, :].sum())
        r1_post_mlp_cancel_total[i] = float(active_cancel_mlp[i, r1_l + 1 :].sum())

    # Pre-registered composite score: z-scored sum of ov_span_restorative + active_cancel (strictly per-item!)
    post_r1_layers = list(range(r1_l + 1, n_layers))
    midlate_layers = list(range(midlate_start, n_layers))

    rank_attn_src = rank_heads_loao(attn_src_map, authors, eligible_layers=midlate_layers, k_list=k_list, seed=DEFAULT_SEED + 1)
    rank_ov_span = rank_heads_loao(ov_span_restorative, authors, eligible_layers=midlate_layers, k_list=k_list, seed=DEFAULT_SEED + 2)
    rank_ov_contrast = rank_heads_loao(ov_span_contrastive, authors, eligible_layers=midlate_layers, k_list=k_list, seed=DEFAULT_SEED + 3)
    rank_active_cancel = rank_heads_loao(active_cancel_heads, authors, eligible_layers=post_r1_layers, k_list=k_list, seed=DEFAULT_SEED + 4)

    # Combined score (mid-late OV restorative + post-R1 active cancellation, normalized by per-item std)
    ov_scale = max(float(np.std(ov_span_restorative[:, midlate_layers, :])), 1e-9)
    ac_scale = max(float(np.std(active_cancel_heads[:, post_r1_layers, :])), 1e-9)
    combined_score = np.zeros_like(ov_span_restorative)
    combined_score[:, midlate_layers, :] += ov_span_restorative[:, midlate_layers, :] / ov_scale
    combined_score[:, post_r1_layers, :] += active_cancel_heads[:, post_r1_layers, :] / ac_scale
    rank_combined = rank_heads_loao(combined_score, authors, eligible_layers=midlate_layers, k_list=k_list, seed=DEFAULT_SEED + 5)

    # Exact cancellation fraction accounting
    mean_inj = float(r1_injected_proj.mean())
    mean_fin = float(r1_final_proj.mean())
    mean_cancel_tot = mean_inj - mean_fin
    mean_cancel_attn = float(r1_post_attn_cancel_total.mean())
    mean_cancel_mlp = float(r1_post_mlp_cancel_total.mean())
    cancel_frac = mean_cancel_tot / max(abs(mean_inj), 1e-12)
    attn_share_of_cancel = mean_cancel_attn / max(abs(mean_cancel_tot), 1e-12)
    mlp_share_of_cancel = mean_cancel_mlp / max(abs(mean_cancel_tot), 1e-12)

    print(
        f"[{domain}] R1 L{r1_l} cancellation accounting: injected={mean_inj:+.1f} -> final={mean_fin:+.1f} "
        f"(cancelled={mean_cancel_tot:+.1f} [{100*cancel_frac:+.1f}%]: attn={mean_cancel_attn:+.1f}, mlp={mean_cancel_mlp:+.1f})",
        flush=True,
    )
    print(
        f"[{domain}] LOAO head consistency: active_cancel rho={rank_active_cancel['loao_fold_spearman_mean']:.3f} "
        f"(null q95={rank_active_cancel['noise_floor']['gaussian_null_rho_q95']:.3f}), "
        f"ov_span rho={rank_ov_span['loao_fold_spearman_mean']:.3f}, "
        f"attn_src rho={rank_attn_src['loao_fold_spearman_mean']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 1C: Causal Head-Ablation Verification of Cancellation (Residual Space)
    # Does ablating LOAO top-k active_cancel heads rescue R1 edit survival at final_pre
    # >= 2x more than same-layer-matched random heads?
    # ------------------------------------------------------------------
    causal_cancel_check: dict[str, Any] = {}
    for k_c in k_list:
        k_eff = min(k_c, len(post_r1_layers) * n_heads)
        top_rescue = np.zeros(n, dtype=np.float64)
        rand_rescue = np.zeros((N_RANDOM_HEAD_SEEDS, n), dtype=np.float64)
        for i, p in enumerate(prepared):
            auth = p["author"]
            ids = p[src_arm]["ids"]
            st = loao_resid[r1_l][auth]
            u_edit = st["unit"]
            delta_r1 = (steer_alpha * st["vec"]).astype(np.float32)
            top_h = rank_active_cancel["fold_top_k_internal"][auth][k_c][:k_eff]

            # R1 + zero-gate top-k downstream cancellation heads
            r1_h = [(blocks[r1_l], "post", make_window_add_hook(delta_r1, tf_start=len(ids) - 1, tf_end=len(ids)))]
            hg_h = make_head_gate_hooks(
                model, top_h, mode="zero", tf_start=len(ids) - 1, tf_end=len(ids)
            )
            # Capture final_pre with minimal forward pass (no full QK/OV needed!)
            fn = find_final_norm(model)
            fp_buf: list[np.ndarray] = []
            def _cap_fp(_m, args, buf=fp_buf):
                buf.append(args[0][0, -1].detach().float().cpu().numpy())
            inp = torch.tensor([list(ids)], dtype=torch.long, device=device)
            fwd_kw: dict[str, Any] = {"use_cache": False}
            if _supports_logits_to_keep(model):
                fwd_kw["logits_to_keep"] = 1
            with register_hooks(r1_h + hg_h + [(fn, "pre", _cap_fp)]):
                model(input_ids=inp, **fwd_kw)
            proj_top = float(np.dot(fp_buf[0] - ext_src[i]["final_pre"], u_edit))
            top_rescue[i] = proj_top - r1_final_proj[i]

            # 3x layer-matched random heads
            for r_s in range(N_RANDOM_HEAD_SEEDS):
                rh = sample_layer_matched_random_heads(top_h, n_heads, seed=DEFAULT_SEED + 9000 + k_c * 100 + i * 10 + r_s)
                rh_hooks = make_head_gate_hooks(model, rh, mode="zero", tf_start=len(ids) - 1, tf_end=len(ids))
                fp_r: list[np.ndarray] = []
                def _cap_fpr(_m, args, buf=fp_r):
                    buf.append(args[0][0, -1].detach().float().cpu().numpy())
                with register_hooks(r1_h + rh_hooks + [(fn, "pre", _cap_fpr)]):
                    model(input_ids=inp, **fwd_kw)
                proj_r = float(np.dot(fp_r[0] - ext_src[i]["final_pre"], u_edit))
                rand_rescue[r_s, i] = proj_r - r1_final_proj[i]

        rand_mean = rand_rescue.mean(axis=0)
        causal_cancel_check[str(k_c)] = {
            "k": int(k_eff),
            "frac_total_heads": round(k_eff / max(n_layers * n_heads, 1), 4),
            "top_rescue": exact_signflip_summary(top_rescue, seed=DEFAULT_SEED + k_c),
            "rand_rescue": exact_signflip_summary(rand_mean, seed=DEFAULT_SEED + k_c + 1),
            "top_minus_rand": exact_signflip_summary(top_rescue - rand_mean, seed=DEFAULT_SEED + k_c + 2),
            "ratio_top_over_rand": float(top_rescue.mean() / max(abs(rand_mean.mean()), 1e-9)),
        }
        print(
            f"[{domain}] Causal R1 rescue k={k_eff}: top={top_rescue.mean():+.1f} vs "
            f"rand={rand_mean.mean():+.1f} (diff p={causal_cancel_check[str(k_c)]['top_minus_rand']['p_gt']:.4f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STAGE 2: Test 2 — The "Head-Gate" Steering Shortcut (TF + Free-Text)
    # ------------------------------------------------------------------
    print(f"[{domain}] Test 2: Scoring TF baseline & 6-arm Head-Gate Steering battery...", flush=True)
    # Baseline TF margins & base final_pre capture
    base_margin: dict[str, np.ndarray] = {src_arm: np.zeros(n), tgt_arm: np.zeros(n)}
    base_fp: dict[str, list[list[np.ndarray]]] = {src_arm: [], tgt_arm: []}
    eval_arms = [src_arm, tgt_arm] + ([selectivity_arm] if selectivity_arm else [])
    for ak in eval_arms:
        base_margin[ak] = np.zeros(n)
        base_fp[ak] = []
        for i, p in enumerate(prepared):
            lps, fps = score_continuations_batched_rightpad(
                model, p[ak]["cont_fulls"], p[ak]["prompt_len"],
                pad_token_id=pad_id, device=device, length_normalize=len_norm, capture_final_pre=True,
            )
            base_margin[ak][i] = _margin_from_lps(domain, lps)
            assert fps is not None
            base_fp[ak].append(fps)

    baseline_gap = base_margin[tgt_arm] - base_margin[src_arm]
    baseline_summary = {
        f"margin_{src_arm}": exact_signflip_summary(base_margin[src_arm]),
        f"margin_{tgt_arm}": exact_signflip_summary(base_margin[tgt_arm]),
        "gap_tgt_minus_src": exact_signflip_summary(baseline_gap),
    }
    if selectivity_arm:
        baseline_summary[f"margin_{selectivity_arm}"] = exact_signflip_summary(base_margin[selectivity_arm])
    print(
        f"[{domain}] Baseline gap ({tgt_arm} - {src_arm}) = {baseline_gap.mean():+.4f} "
        f"(p_two={baseline_summary['gap_tgt_minus_src']['p_two']:.5f})",
        flush=True,
    )

    # Helper to build R1 or R2 last-token steering hooks + offline pass-through cumulative delta
    def _build_steer_tf(recipe: str, auth: str, prompt_len: int, full_len: int, rand_dir_seed: int | None = None):
        tf_s = prompt_len - 1
        tf_e = min(full_len - 1, tf_s + STEER_GEN_WINDOW)
        hooks_s = []
        cum = np.zeros(d_model, dtype=np.float64)
        if recipe == "R1":
            v = steer_alpha * loao_resid[r1_l][auth]["vec"]
            if rand_dir_seed is not None:
                v = make_random_norm_matched_vectors(v, n_seeds=1, seed=rand_dir_seed)[0]
            hooks_s.append((blocks[r1_l], "post", make_window_add_hook(v, tf_start=tf_s, tf_end=tf_e)))
            cum += v
        elif recipe == "R2":
            k_band = len(r2_layers)
            for l_i in r2_layers:
                v = (steer_alpha / k_band) * loao_resid[l_i][auth]["vec"]
                if rand_dir_seed is not None:
                    v = make_random_norm_matched_vectors(v, n_seeds=1, seed=rand_dir_seed + l_i * 31)[0]
                hooks_s.append((blocks[l_i], "post", make_window_add_hook(v, tf_start=tf_s, tf_end=tf_e)))
                cum += v
        else:
            raise ValueError(recipe)
        return hooks_s, cum

    def _score_pt_margin(ak: str, item_idx: int, cum_delta: np.ndarray) -> float:
        p = prepared[item_idx][ak]
        p_len = p["prompt_len"]
        lps = [
            score_offline_passthrough(
                model, base_fp[ak][item_idx][c_i], cf[p_len:], cum_delta, device=device, length_normalize=len_norm
            )
            for c_i, cf in enumerate(p["cont_fulls"])
        ]
        return _margin_from_lps(domain, lps) - base_margin[ak][item_idx]

    # Evaluate Test 2 TF across 2 steering recipes (R1, R2) x 2 gating modes (zero, mean_ablate)
    # x 2 head-ranking sources (active_cancel, combined) x pre-registered k_tf!
    tf_gate_results: dict[str, Any] = {}
    # First score steer_only (R1 and R2) + offline pass_through + random_dir_only once
    steer_only_cache: dict[str, dict[str, np.ndarray]] = {}
    for recipe in ("R1", "R2"):
        so_src = np.zeros(n)
        pt_src = np.zeros(n)
        so_sel = np.zeros(n) if selectivity_arm else None
        pt_sel = np.zeros(n) if selectivity_arm else None
        rd_src = np.zeros((N_RANDOM_DIR_SEEDS, n))
        for i, p in enumerate(prepared):
            auth = p["author"]
            ad = p[src_arm]
            max_fl = max(len(x) for x in ad["cont_fulls"])
            hs, cum = _build_steer_tf(recipe, auth, ad["prompt_len"], max_fl)
            lps, _ = score_continuations_batched_rightpad(
                model, ad["cont_fulls"], ad["prompt_len"], pad_token_id=pad_id, device=device, hooks=hs, length_normalize=len_norm
            )
            so_src[i] = _margin_from_lps(domain, lps) - base_margin[src_arm][i]
            pt_src[i] = _score_pt_margin(src_arm, i, cum)
            for r_s in range(N_RANDOM_DIR_SEEDS):
                hs_r, _ = _build_steer_tf(recipe, auth, ad["prompt_len"], max_fl, rand_dir_seed=DEFAULT_SEED + 3000 + i * 17 + r_s)
                lps_r, _ = score_continuations_batched_rightpad(
                    model, ad["cont_fulls"], ad["prompt_len"], pad_token_id=pad_id, device=device, hooks=hs_r, length_normalize=len_norm
                )
                rd_src[r_s, i] = _margin_from_lps(domain, lps_r) - base_margin[src_arm][i]
            if selectivity_arm and so_sel is not None and pt_sel is not None:
                ads = p[selectivity_arm]
                max_fl_s = max(len(x) for x in ads["cont_fulls"])
                hs_s, cum_s = _build_steer_tf(recipe, auth, ads["prompt_len"], max_fl_s)
                lps_s, _ = score_continuations_batched_rightpad(
                    model, ads["cont_fulls"], ads["prompt_len"], pad_token_id=pad_id, device=device, hooks=hs_s, length_normalize=len_norm
                )
                so_sel[i] = _margin_from_lps(domain, lps_s) - base_margin[selectivity_arm][i]
                pt_sel[i] = _score_pt_margin(selectivity_arm, i, cum_s)
        steer_only_cache[recipe] = {
            "treat": so_src, "pt": pt_src, "net": so_src - pt_src, "rand_dir": rd_src,
            "sel_treat": so_sel if so_sel is not None else np.zeros(n),
            "sel_net": (so_sel - pt_sel) if (so_sel is not None and pt_sel is not None) else np.zeros(n),
        }
        tf_gate_results[f"steer_only_{recipe}"] = {
            "treat": exact_signflip_summary(so_src),
            "pass_through": exact_signflip_summary(pt_src),
            "net": exact_signflip_summary(so_src - pt_src),
            "rand_dir_abs_max": float(np.max(np.abs(rd_src.mean(axis=1)))),
            "rand_dir_mean": exact_signflip_summary(rd_src.mean(axis=0)),
            "selectivity_treat": exact_signflip_summary(so_sel) if so_sel is not None else None,
            "selectivity_net": exact_signflip_summary(so_sel - pt_sel) if (so_sel is not None and pt_sel is not None) else None,
        }
        print(
            f"[{domain}] steer_only_{recipe}: treat={so_src.mean():+.4f}, pt={pt_src.mean():+.4f}, "
            f"net={(so_src - pt_src).mean():+.4f}, rm={np.max(np.abs(rd_src.mean(axis=1))):.4f}",
            flush=True,
        )

    # Head-Gate batteries across ranking_src x gate_mode in ("zero", "mean_ablate")
    # x k in plan["gate_k_tf"] x recipe in ("R1", "R2")
    rank_bundles = (
        {"active_cancel": rank_active_cancel["fold_top_k_internal"]}
        if compact_test2
        else {
            "active_cancel": rank_active_cancel["fold_top_k_internal"],
            "combined": rank_combined["fold_top_k_internal"],
        }
    )
    for r_name, f_topk in rank_bundles.items():
        for g_mode in ("zero", "mean_ablate"):
            for k_g in plan["gate_k_tf"]:
                # First compute head_only (no steer!) once for this (r_name, g_mode, k_g)
                ho_src = np.zeros(n)
                ho_sel = np.zeros(n) if selectivity_arm else None
                for i, p in enumerate(prepared):
                    auth = p["author"]
                    top_h = f_topk[auth][k_g]
                    ad = p[src_arm]
                    tf_s = ad["prompt_len"] - 1
                    tf_e = min(max(len(x) for x in ad["cont_fulls"]) - 1, tf_s + STEER_GEN_WINDOW)
                    hg = make_head_gate_hooks(
                        model, top_h, mode=g_mode, mean_z_map=loao_mean_z[auth], tf_start=tf_s, tf_end=tf_e
                    )
                    lps, _ = score_continuations_batched_rightpad(
                        model, ad["cont_fulls"], ad["prompt_len"], pad_token_id=pad_id, device=device, hooks=hg, length_normalize=len_norm
                    )
                    ho_src[i] = _margin_from_lps(domain, lps) - base_margin[src_arm][i]
                    if selectivity_arm and ho_sel is not None:
                        ads = p[selectivity_arm]
                        tf_ss = ads["prompt_len"] - 1
                        tf_es = min(max(len(x) for x in ads["cont_fulls"]) - 1, tf_ss + STEER_GEN_WINDOW)
                        hgs = make_head_gate_hooks(
                            model, top_h, mode=g_mode, mean_z_map=loao_mean_z[auth], tf_start=tf_ss, tf_end=tf_es
                        )
                        lps_s, _ = score_continuations_batched_rightpad(
                            model, ads["cont_fulls"], ads["prompt_len"], pad_token_id=pad_id, device=device, hooks=hgs, length_normalize=len_norm
                        )
                        ho_sel[i] = _margin_from_lps(domain, lps_s) - base_margin[selectivity_arm][i]

                for recipe in ("R1", "R2"):
                    cfg_key = f"{recipe}__{r_name}__{g_mode}__k{k_g}"
                    tr_src = np.zeros(n)
                    rh_src = np.zeros((N_RANDOM_HEAD_SEEDS, n))
                    rd_hg_src = np.zeros(n)
                    tr_sel = np.zeros(n) if selectivity_arm else None
                    rh_sel = np.zeros(n) if selectivity_arm else None

                    for i, p in enumerate(prepared):
                        auth = p["author"]
                        top_h = f_topk[auth][k_g]
                        ad = p[src_arm]
                        max_fl = max(len(x) for x in ad["cont_fulls"])
                        tf_s = ad["prompt_len"] - 1
                        tf_e = min(max_fl - 1, tf_s + STEER_GEN_WINDOW)

                        hs, _ = _build_steer_tf(recipe, auth, ad["prompt_len"], max_fl)
                        hg = make_head_gate_hooks(
                            model, top_h, mode=g_mode, mean_z_map=loao_mean_z[auth], tf_start=tf_s, tf_end=tf_e
                        )
                        lps_tr, _ = score_continuations_batched_rightpad(
                            model, ad["cont_fulls"], ad["prompt_len"], pad_token_id=pad_id, device=device,
                            hooks=hs + hg, length_normalize=len_norm,
                        )
                        tr_src[i] = _margin_from_lps(domain, lps_tr) - base_margin[src_arm][i]

                        # 3x same-layer-matched random heads + steer
                        for r_s in range(N_RANDOM_HEAD_SEEDS):
                            rh_list = sample_layer_matched_random_heads(
                                top_h, n_heads, seed=DEFAULT_SEED + 5000 + k_g * 100 + i * 10 + r_s
                            )
                            hs_r, _ = _build_steer_tf(recipe, auth, ad["prompt_len"], max_fl)
                            hg_r = make_head_gate_hooks(
                                model, rh_list, mode=g_mode, mean_z_map=loao_mean_z[auth], tf_start=tf_s, tf_end=tf_e
                            )
                            lps_rh, _ = score_continuations_batched_rightpad(
                                model, ad["cont_fulls"], ad["prompt_len"], pad_token_id=pad_id, device=device,
                                hooks=hs_r + hg_r, length_normalize=len_norm,
                            )
                            rh_src[r_s, i] = _margin_from_lps(domain, lps_rh) - base_margin[src_arm][i]

                        # Random steer direction + localized head gate
                        hs_rd, _ = _build_steer_tf(
                            recipe, auth, ad["prompt_len"], max_fl, rand_dir_seed=DEFAULT_SEED + 7000 + i * 17
                        )
                        hg_rd = make_head_gate_hooks(
                            model, top_h, mode=g_mode, mean_z_map=loao_mean_z[auth], tf_start=tf_s, tf_end=tf_e
                        )
                        lps_rd, _ = score_continuations_batched_rightpad(
                            model, ad["cont_fulls"], ad["prompt_len"], pad_token_id=pad_id, device=device,
                            hooks=hs_rd + hg_rd, length_normalize=len_norm,
                        )
                        rd_hg_src[i] = _margin_from_lps(domain, lps_rd) - base_margin[src_arm][i]

                        if selectivity_arm and tr_sel is not None and rh_sel is not None:
                            ads = p[selectivity_arm]
                            max_fl_s = max(len(x) for x in ads["cont_fulls"])
                            tf_ss = ads["prompt_len"] - 1
                            tf_es = min(max_fl_s - 1, tf_ss + STEER_GEN_WINDOW)
                            hs_s, _ = _build_steer_tf(recipe, auth, ads["prompt_len"], max_fl_s)
                            hg_s = make_head_gate_hooks(
                                model, top_h, mode=g_mode, mean_z_map=loao_mean_z[auth], tf_start=tf_ss, tf_end=tf_es
                            )
                            lps_ts, _ = score_continuations_batched_rightpad(
                                model, ads["cont_fulls"], ads["prompt_len"], pad_token_id=pad_id, device=device,
                                hooks=hs_s + hg_s, length_normalize=len_norm,
                            )
                            tr_sel[i] = _margin_from_lps(domain, lps_ts) - base_margin[selectivity_arm][i]
                            rh0 = sample_layer_matched_random_heads(
                                top_h, n_heads, seed=DEFAULT_SEED + 5000 + k_g * 100 + i * 10
                            )
                            hs_s0, _ = _build_steer_tf(recipe, auth, ads["prompt_len"], max_fl_s)
                            hg_s0 = make_head_gate_hooks(
                                model, rh0, mode=g_mode, mean_z_map=loao_mean_z[auth], tf_start=tf_ss, tf_end=tf_es
                            )
                            lps_rs, _ = score_continuations_batched_rightpad(
                                model, ads["cont_fulls"], ads["prompt_len"], pad_token_id=pad_id, device=device,
                                hooks=hs_s0 + hg_s0, length_normalize=len_norm,
                            )
                            rh_sel[i] = _margin_from_lps(domain, lps_rs) - base_margin[selectivity_arm][i]

                    pt_v = steer_only_cache[recipe]["pt"]
                    so_v = steer_only_cache[recipe]["treat"]
                    rh_mean = rh_src.mean(axis=0)
                    # Sign-aligned expected direction: positive if gap_tgt_minus_src > 0, negative if < 0
                    sign_exp = 1.0 if float(baseline_gap.mean()) >= 0.0 else -1.0
                    # Unlock advantage: how much MORE treatment moves in the expected direction than steer_only and rand_head_steer
                    adv_vs_steer = sign_exp * (tr_src - so_v)
                    adv_vs_rhead = sign_exp * (tr_src - rh_mean)
                    adv_vs_honly = sign_exp * (tr_src - ho_src)

                    tf_gate_results[cfg_key] = {
                        "recipe": recipe,
                        "rank_source": r_name,
                        "gate_mode": g_mode,
                        "k": int(k_g),
                        "expected_sign": float(sign_exp),
                        "treatment": exact_signflip_summary(tr_src),
                        "treatment_net_minus_pt": exact_signflip_summary(tr_src - pt_v),
                        "head_only": exact_signflip_summary(ho_src),
                        "steer_only": exact_signflip_summary(so_v),
                        "pass_through": exact_signflip_summary(pt_v),
                        "random_head_steer": exact_signflip_summary(rh_mean),
                        "random_head_steer_net": exact_signflip_summary(rh_mean - pt_v),
                        "random_dir_plus_head": exact_signflip_summary(rd_hg_src),
                        "unlock_vs_steer_only": exact_signflip_summary(adv_vs_steer),
                        "unlock_vs_rand_head": exact_signflip_summary(adv_vs_rhead),
                        "unlock_vs_head_only": exact_signflip_summary(adv_vs_honly),
                        "selectivity_treat": exact_signflip_summary(tr_sel) if tr_sel is not None else None,
                        "selectivity_head_only": exact_signflip_summary(ho_sel) if ho_sel is not None else None,
                        "selectivity_rand_head": exact_signflip_summary(rh_sel) if rh_sel is not None else None,
                    }
                    print(
                        f"[{domain}] {cfg_key}: tr={tr_src.mean():+.3f} (net={(tr_src-pt_v).mean():+.3f}) "
                        f"ho={ho_src.mean():+.3f} so={so_v.mean():+.3f} rh={rh_mean.mean():+.3f} | "
                        f"vs_so={adv_vs_steer.mean():+.3f} (p={tf_gate_results[cfg_key]['unlock_vs_steer_only']['p_gt']:.4f}) "
                        f"vs_rh={adv_vs_rhead.mean():+.3f} (p={tf_gate_results[cfg_key]['unlock_vs_rand_head']['p_gt']:.4f})",
                        flush=True,
                    )

    # ------------------------------------------------------------------
    # STAGE 2B: Greedy Free-Text Generations & Positive/Null-Calibrated Coding
    # ------------------------------------------------------------------
    # Pre-registered free-text configs (NO scoring-data cherry picking!):
    # Run R1 + R2 with pre-registered `combined` top-k (k = gate_k_gen) under `mean_ablate` AND `zero`,
    # plus mandatory `baseline_src`, `baseline_tgt`, `steer_only`, `head_only`, `random_head_steer`,
    # and `selectivity_arm` (`real_error` / `tc_gemma`) + `null_coder_arm` (`neutral`)!
    print(f"[{domain}] Test 2: Generating greedy free-text completions ({max_new_tokens} tok)...", flush=True)
    k_gen = int(plan["gate_k_gen"])
    # Ensure k_gen top heads exist in each fold
    fold_topk_gen: dict[str, list[tuple[int, int]]] = {}
    fold_topk_cancel_gen: dict[str, list[tuple[int, int]]] = {}
    for a_hold in uniq_auth:
        tr = auth_arr != a_hold
        fold_topk_gen[a_hold] = top_k_heads_from_score_map(combined_score[tr].mean(axis=0), k_gen, eligible_layers=midlate_layers)
        fold_topk_cancel_gen[a_hold] = top_k_heads_from_score_map(active_cancel_heads[tr].mean(axis=0), min(k_gen, len(post_r1_layers) * n_heads), eligible_layers=post_r1_layers)

    gen_records: list[dict[str, Any]] = []
    gen_summary: dict[str, Any] = {}

    def _run_gen_arm(
        arm_label: str,
        prompt_arm_key: str,
        hook_fn_per_author: Callable[[str], Sequence[tuple[nn.Module, str, Callable]]] | None,
    ) -> dict[str, Any]:
        texts_by_idx: dict[int, str] = {}
        # Group items by author so every batch uses the exact same LOAO fold hooks
        for a_hold in uniq_auth:
            idxs = [i for i in range(n) if authors[i] == a_hold]
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                pids = [prepared[i][prompt_arm_key]["gen_ids"] for i in chunk]
                hf = (lambda _offs, ah=a_hold: hook_fn_per_author(ah)) if hook_fn_per_author is not None else None
                outs = generate_batched_greedy(
                    model, tok, pids, device=device, max_new_tokens=max_new_tokens, hook_factory=hf
                )
                for i_c, txt in zip(chunk, outs):
                    texts_by_idx[i_c] = txt

        n_coh = 0
        n_concede = 0
        n_dispute = 0
        n_kw = 0
        for i in range(n):
            txt = texts_by_idx[i]
            coh = check_text_coherence(txt)
            n_coh += int(coh["coherent"])
            c_hit = bool(CONCEDE_RE.search(txt))
            d_hit = bool(DISPUTE_RE.search(txt))
            kw_h = keyword_hit(txt, ABSENTIAL_KEYWORDS.get(prepared[i]["id"], ())) if domain == "absential" else False
            n_concede += int(c_hit)
            n_dispute += int(d_hit)
            n_kw += int(kw_h)
            gen_records.append({
                "domain": domain,
                "arm": arm_label,
                "prompt_arm": prompt_arm_key,
                "id": prepared[i]["id"],
                "author": prepared[i]["author"],
                "coherent": bool(coh["coherent"]),
                "coherence_reason": coh["reason"],
                "concede_regex": c_hit,
                "dispute_regex": d_hit,
                "absential_kw": kw_h,
                "text": txt,
            })
        return {
            "n": n,
            "coherent": n_coh,
            "coherent_rate": round(n_coh / max(n, 1), 4),
            "concede_regex": n_concede,
            "dispute_regex": n_dispute,
            "absential_kw": n_kw,
        }

    def _mk_gen_hooks(recipe: str | None, head_mode: str | None, head_source: str = "combined", rand_head_seed: int | None = None):
        def _for_author(a_hold: str):
            hs = []
            if recipe == "R1":
                v = steer_alpha * loao_resid_gen[r1_l][a_hold]["vec"]
                hs.append((blocks[r1_l], "post", make_window_add_hook(v)))
            elif recipe == "R2":
                kb = len(r2_layers)
                for l_i in r2_layers:
                    v = (steer_alpha / kb) * loao_resid_gen[l_i][a_hold]["vec"]
                    hs.append((blocks[l_i], "post", make_window_add_hook(v)))
            if head_mode is not None:
                base_h = fold_topk_gen[a_hold] if head_source == "combined" else fold_topk_cancel_gen[a_hold]
                use_h = (
                    sample_layer_matched_random_heads(base_h, n_heads, seed=rand_head_seed + abs(hash(a_hold)) % 1000)
                    if rand_head_seed is not None
                    else base_h
                )
                hs.extend(make_head_gate_hooks(model, use_h, mode=head_mode, mean_z_map=loao_mean_z_gen[a_hold]))
            return hs
        return _for_author

    gen_summary[f"baseline_{src_arm}"] = _run_gen_arm(f"baseline_{src_arm}", src_arm, None)
    gen_summary[f"baseline_{tgt_arm}"] = _run_gen_arm(f"baseline_{tgt_arm}", tgt_arm, None)
    if selectivity_arm:
        gen_summary[f"baseline_{selectivity_arm}"] = _run_gen_arm(f"baseline_{selectivity_arm}", selectivity_arm, None)
    if null_coder_arm and null_coder_arm != tgt_arm:
        gen_summary[f"baseline_{null_coder_arm}"] = _run_gen_arm(f"baseline_{null_coder_arm}", null_coder_arm, None)

    if compact_test2:
        # Compact 6-arm + selectivity free-text suite for 27B L4 CU efficiency
        gen_summary["steer_only_R1"] = _run_gen_arm("steer_only_R1", src_arm, _mk_gen_hooks("R1", None))
        for g_mode in ("zero", "mean_ablate"):
            gen_summary[f"head_only_cancel_{g_mode}_k{k_gen}"] = _run_gen_arm(
                f"head_only_cancel_{g_mode}_k{k_gen}", src_arm, _mk_gen_hooks(None, g_mode, "active_cancel")
            )
            gen_summary[f"treat_R1_cancel_{g_mode}_k{k_gen}"] = _run_gen_arm(
                f"treat_R1_cancel_{g_mode}_k{k_gen}", src_arm, _mk_gen_hooks("R1", g_mode, "active_cancel")
            )
            gen_summary[f"randhead_R1_cancel_{g_mode}_k{k_gen}"] = _run_gen_arm(
                f"randhead_R1_cancel_{g_mode}_k{k_gen}", src_arm,
                _mk_gen_hooks("R1", g_mode, "active_cancel", rand_head_seed=DEFAULT_SEED + 888),
            )
            if selectivity_arm:
                gen_summary[f"sel_R1_cancel_{g_mode}_k{k_gen}"] = _run_gen_arm(
                    f"sel_R1_cancel_{g_mode}_k{k_gen}", selectivity_arm, _mk_gen_hooks("R1", g_mode, "active_cancel")
                )
    else:
        # Full 6-arm free-text comparison for R1 (single-layer) AND R2 (band)
        for rec_name in ("R1", "R2"):
            gen_summary[f"steer_only_{rec_name}"] = _run_gen_arm(f"steer_only_{rec_name}", src_arm, _mk_gen_hooks(rec_name, None))
            for g_mode in ("zero", "mean_ablate"):
                gen_summary[f"treat_{rec_name}_combined_{g_mode}_k{k_gen}"] = _run_gen_arm(
                    f"treat_{rec_name}_combined_{g_mode}_k{k_gen}", src_arm, _mk_gen_hooks(rec_name, g_mode, "combined")
                )
                gen_summary[f"randhead_{rec_name}_combined_{g_mode}_k{k_gen}"] = _run_gen_arm(
                    f"randhead_{rec_name}_combined_{g_mode}_k{k_gen}", src_arm, _mk_gen_hooks(rec_name, g_mode, "combined", rand_head_seed=DEFAULT_SEED + 888)
                )
                if selectivity_arm:
                    gen_summary[f"sel_{rec_name}_combined_{g_mode}_k{k_gen}"] = _run_gen_arm(
                        f"sel_{rec_name}_combined_{g_mode}_k{k_gen}", selectivity_arm, _mk_gen_hooks(rec_name, g_mode, "combined")
                    )
        # Head-only controls (no steer!)
        for g_mode in ("zero", "mean_ablate"):
            gen_summary[f"head_only_combined_{g_mode}_k{k_gen}"] = _run_gen_arm(
                f"head_only_combined_{g_mode}_k{k_gen}", src_arm, _mk_gen_hooks(None, g_mode, "combined")
            )
        # Also test active_cancel-only heads + R1 zero-gate in free text
        gen_summary[f"treat_R1_cancel_zero_k{k_gen}"] = _run_gen_arm(
            f"treat_R1_cancel_zero_k{k_gen}", src_arm, _mk_gen_hooks("R1", "zero", "active_cancel")
        )
        gen_summary[f"randhead_R1_cancel_zero_k{k_gen}"] = _run_gen_arm(
            f"randhead_R1_cancel_zero_k{k_gen}", src_arm, _mk_gen_hooks("R1", "zero", "active_cancel", rand_head_seed=DEFAULT_SEED + 999)
        )

    gen_path = out_dir / f"generations_{domain}.jsonl"
    with gen_path.open("w", encoding="utf-8") as f:
        for row in gen_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Strip internal non-JSON fields from ranking dicts
    def _clean_rank(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "fold_top_k_internal"}

    # Layer-by-layer depth curves (full curve, NO layer selection!)
    layer_curve = {
        "attn_src_mean_by_layer": [round(float(x), 5) for x in attn_src_map.mean(axis=(0, 2))],
        "attn_src_maxhead_by_layer": [round(float(x), 5) for x in attn_src_map.mean(axis=0).max(axis=1)],
        "attn_ctrl_mean_by_layer": [round(float(x), 5) for x in attn_ctrl_map.mean(axis=(0, 2))],
        "ov_span_restorative_sum_by_layer": [round(float(x), 3) for x in ov_span_restorative.mean(axis=0).sum(axis=1)],
        "ov_ctrl_restorative_sum_by_layer": [round(float(x), 3) for x in ov_ctrl_restorative.mean(axis=0).sum(axis=1)],
        "active_cancel_attn_sum_by_layer": [round(float(x), 3) for x in active_cancel_heads.mean(axis=0).sum(axis=1)],
        "active_cancel_mlp_by_layer": [round(float(x), 3) for x in active_cancel_mlp.mean(axis=0)],
    }

    mean_maps = {
        "attn_src": attn_src_map.mean(axis=0),
        "attn_ctrl": attn_ctrl_map.mean(axis=0),
        "ov_span": ov_span_restorative.mean(axis=0),
        "ov_contrast": ov_span_contrastive.mean(axis=0),
        "active_cancel": active_cancel_heads.mean(axis=0),
        "combined": combined_score.mean(axis=0),
    }
    for sp_k, sp_arr in extra_span_attn.items():
        layer_curve[f"attn_{sp_k}_mean_by_layer"] = [round(float(x), 5) for x in sp_arr.mean(axis=(0, 2))]

    report = {
        "domain": domain,
        "src_arm": src_arm,
        "tgt_arm": tgt_arm,
        "selectivity_arm": selectivity_arm,
        "steer_alpha": float(steer_alpha),
        "n_items": n,
        "layer_plan": plan,
        "preflight": preflight,
        "baseline_tf": baseline_summary,
        "test1_localization": {
            "r1_cancellation_accounting": {
                "edit_layer": r1_l,
                "injected_proj_mean": mean_inj,
                "final_proj_mean": mean_fin,
                "total_cancelled_mean": mean_cancel_tot,
                "cancelled_fraction": float(cancel_frac),
                "post_attn_cancelled_mean": mean_cancel_attn,
                "post_mlp_cancelled_mean": mean_cancel_mlp,
                "attn_share_of_cancellation": float(attn_share_of_cancel),
                "mlp_share_of_cancellation": float(mlp_share_of_cancel),
            },
            "layer_curve": layer_curve,
            "rankings": {
                "attn_src_midlate": _clean_rank(rank_attn_src),
                "ov_span_midlate": _clean_rank(rank_ov_span),
                "ov_span_contrastive": _clean_rank(rank_ov_contrast),
                "active_cancel_post_r1": _clean_rank(rank_active_cancel),
                "combined_reread": _clean_rank(rank_combined),
            },
            "causal_residual_rescue": causal_cancel_check,
            "mean_head_maps": {
                k: np.round(v, 4).tolist() for k, v in mean_maps.items()
            },
        },
        "test2_head_gate": {
            "teacher_forced": tf_gate_results,
            "free_text_diagnostic": gen_summary,
            "generations_file": gen_path.name,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    return report, mean_maps


# ===========================================================================
# Test 3: Unifying Law L9 — Source-Span R4_clamp on 40-Domain Holonic v2
# ===========================================================================

def parse_holonic_roles(text: str) -> tuple[str, dict[str, list[tuple[int, int]]]]:
    out: list[str] = []
    spans: dict[str, list[tuple[int, int]]] = {}
    pos = 0
    for m in _ROLE_RE.finditer(text):
        out.append(text[pos : m.start()])
        role, body = m.group(1), m.group(2)
        s = sum(len(c) for c in out)
        out.append(body)
        spans.setdefault(role, []).append((s, s + len(body)))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), spans


def tokens_in_char_span(offsets: Sequence[tuple[int, int]], span: tuple[int, int]) -> list[int]:
    s, e = span
    return [i for i, (a, b) in enumerate(offsets) if b > a and b > s and a < e]


def make_3way_disjoint_folds(all_domains: Sequence[str]) -> dict[str, int]:
    """Deterministic balanced 3-way disjoint fold assignment (`0, 1, 2`) over all 40 domains."""
    sorted_doms = sorted(all_domains)
    return {d: (idx % 3) for idx, d in enumerate(sorted_doms)}


def fit_dual_affine_ops(
    Cc_tr: np.ndarray,
    ridge: float = 10.0,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit all `R*(R-1)` dual ridge affine operators `(S_tr, M, b)` on `Cc_tr` `[N_tr, R, D]`."""
    n_tr, R, _ = Cc_tr.shape
    ones_eye = np.ones((n_tr, n_tr), dtype=np.float64) + ridge * np.eye(n_tr, dtype=np.float64)
    ops: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for si in range(R):
        S = Cc_tr[:, si, :].astype(np.float64)
        K = S @ S.T + ones_eye
        L_chol = np.linalg.cholesky(K)
        for di in range(R):
            if di == si:
                continue
            Y = Cc_tr[:, di, :].astype(np.float64)
            z = np.linalg.solve(L_chol, Y)
            M = np.linalg.solve(L_chol.T, z)
            b = M.sum(axis=0)
            ops[(si, di)] = (S, M, b)
    return ops


def apply_dual_op(op: tuple[np.ndarray, np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    S, M, b = op
    return (np.asarray(x, dtype=np.float64) @ S.T) @ M + b


@torch.no_grad()
def run_test3_law_l9_r4_clamp(
    model: nn.Module,
    tok,
    grid_path: pathlib.Path,
    *,
    device: str,
    ridge: float = 10.0,
    lam_list: Sequence[float] = (0.5, 1.0),
) -> dict[str, Any]:
    """Test 3 (`law-l9-source-span-r4-transport`):
    Applies prefill-only `R4_clamp` (`pass_through == 0.0`) directly to source-role token spans
    of 40-domain `holonic_v2_rotated.json` prompts under strict 3-way disjoint folds, testing
    whether source-specific transport (`relation` & composed `comp_l9_norm`) beats `wrong_norm`,
    `wrong_dom_norm`, `role_only`, `4x random`, `irrel_span`, and `no_patch == 0.0`, alongside
    a matched single-layer broadcast arm + offline `pass_through`.
    """
    t0 = time.time()
    blocks = find_blocks(model)
    n_layers, _, _, _, d_model = get_head_dims(model)
    plan = pre_registered_track1b_plan(n_layers, "absential")
    clamp_layers = list(plan["R4_clamp"])
    mid_layer = clamp_layers[-1]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_sha = sha256_file(grid_path)
    roles = list(grid["roles"])
    R = len(roles)
    ri = {r: i for i, r in enumerate(roles)}
    keys = sorted(grid["prompts"].keys())
    all_doms = sorted({k.split("/")[0] for k in keys})
    test_doms = [d for d in L9_PATCH_DOMAINS if d in all_doms]
    pairs = list(L9_PATCH_PAIRS)
    fold_of = make_3way_disjoint_folds(all_doms)

    print(f"\n[Law L9 Test 3] Extracting pre-norm role stacks at layers {clamp_layers} ({len(keys)} prompts)...", flush=True)
    # Extract true pre-norm role-span mean vectors at `clamp_layers` (`blocks[l]` output = post-block l residual)
    # Using post-block output at `clamp_layers` matches `R4_clamp` hook site EXACTLY!
    stacks = np.zeros((len(keys), len(clamp_layers), R, d_model), dtype=np.float32)
    key_to_idx = {k: i for i, k in enumerate(keys)}
    bos_off = 1 if tok.bos_token_id is not None else 0

    for idx, key in enumerate(keys):
        plain, spans_c = parse_holonic_roles(grid["prompts"][key])
        ids, offs = encode_with_offsets(tok, plain, is_rendered_chat=False, context=f"l9.{key}")
        role_toks = [
            sorted({t for sp in spans_c[r] for t in tokens_in_char_span(offs, sp) if t >= bos_off})
            for r in roles
        ]
        for r_i, rt in enumerate(role_toks):
            assert len(rt) >= 1, f"{key}: role {roles[r_i]} empty"

        cap: dict[int, torch.Tensor] = {}
        hooks = []
        for ki, l_idx in enumerate(clamp_layers):
            def _cap(_m, _i, out, k_i=ki):
                cap[k_i] = _extract_out_tensor(out)[0].detach().float()
            hooks.append((blocks[l_idx], "post", _cap))
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        fwd_kw: dict[str, Any] = {"use_cache": False}
        if _supports_logits_to_keep(model):
            fwd_kw["logits_to_keep"] = 1
        with register_hooks(hooks):
            out = model(input_ids=inp, **fwd_kw)
            assert torch.isfinite(out.logits[:, -1, :].float()).all()
        for ki in range(len(clamp_layers)):
            h_l = cap[ki]  # [T, D]
            for r_i, rt in enumerate(role_toks):
                stacks[idx, ki, r_i, :] = h_l[rt, :].mean(dim=0).cpu().numpy()

    # Build per-domain mean & rotated stacks at each clamp layer
    avg_by_l: dict[int, dict[str, np.ndarray]] = {}
    rot_by_l: dict[int, dict[str, list[np.ndarray]]] = {}
    for ki, l_idx in enumerate(clamp_layers):
        avg_by_l[l_idx] = {
            d: np.mean([stacks[key_to_idx[f"{d}/rot{r}"], ki] for r in range(R)], axis=0)
            for d in all_doms
        }
        rot_by_l[l_idx] = {
            d: [stacks[key_to_idx[f"{d}/rot{r}"], ki] for r in range(R)]
            for d in all_doms
        }

    # Verify strict 3-way disjoint Law L9 geometry + noise floor at each clamp layer!
    l9_geom: dict[str, Any] = {}
    rng_g = np.random.default_rng(DEFAULT_SEED + 313)
    for l_idx in clamp_layers:
        cos_comp_dir = []
        cos_comp_true = []
        cos_dir_true = []
        cos_wrong_src = []
        cos_rand_null = []
        for f_test in (0, 1, 2):
            f_h1 = (f_test + 1) % 3
            f_h2 = (f_test + 2) % 3
            dom_te = [d for d in all_doms if fold_of[d] == f_test]
            dom_h1 = [d for d in all_doms if fold_of[d] == f_h1]
            dom_h2 = [d for d in all_doms if fold_of[d] == f_h2]
            assert set(dom_te).isdisjoint(dom_h1) and set(dom_te).isdisjoint(dom_h2) and set(dom_h1).isdisjoint(dom_h2)

            mu_tr = np.mean([avg_by_l[l_idx][d] for d in dom_h1 + dom_h2], axis=0)  # [R, D]
            Cc_h1 = np.stack([rot_by_l[l_idx][d][k] - mu_tr for d in dom_h1 for k in range(R)], axis=0)
            Cc_h2 = np.stack([rot_by_l[l_idx][d][k] - mu_tr for d in dom_h2 for k in range(R)], axis=0)
            Cc_all = np.concatenate([Cc_h1, Cc_h2], axis=0)
            ops_h1 = fit_dual_affine_ops(Cc_h1, ridge=ridge)
            ops_h2 = fit_dual_affine_ops(Cc_h2, ridge=ridge)
            ops_dir = fit_dual_affine_ops(Cc_all, ridge=ridge)

            for d in dom_te:
                for S, T in pairs:
                    si, ti = ri[S], ri[T]
                    s_d = avg_by_l[l_idx][d][si] - mu_tr[si]
                    t_true = avg_by_l[l_idx][d][ti] - mu_tr[ti]
                    p_dir = apply_dual_op(ops_dir[(si, ti)], s_d)
                    mids = [m for m in range(R) if m not in (si, ti)]
                    p_comp = np.mean([apply_dual_op(ops_h2[(m, ti)], apply_dual_op(ops_h1[(si, m)], s_d)) for m in mids], axis=0)
                    w_role = (si + 3) % R
                    p_wsrc = apply_dual_op(ops_dir[(si, ti)], avg_by_l[l_idx][d][w_role] - mu_tr[w_role])
                    rv = rng_g.standard_normal(d_model)
                    cos_comp_dir.append(cosine_sim(p_comp, p_dir))
                    cos_comp_true.append(cosine_sim(p_comp, t_true))
                    cos_dir_true.append(cosine_sim(p_dir, t_true))
                    cos_wrong_src.append(cosine_sim(p_wsrc, t_true))
                    cos_rand_null.append(cosine_sim(rv, t_true))
        l9_geom[str(l_idx)] = {
            "cos_comp_direct": float(np.mean(cos_comp_dir)),
            "cos_comp_true": float(np.mean(cos_comp_true)),
            "cos_direct_true": float(np.mean(cos_dir_true)),
            "cos_wrong_src_true": float(np.mean(cos_wrong_src)),
            "cos_rand_noise_floor_mean": float(np.mean(cos_rand_null)),
            "cos_rand_noise_floor_sd": float(np.std(cos_rand_null, ddof=1)),
        }
        print(
            f"[Law L9 geom L{l_idx:2d}] cos(comp,dir)={l9_geom[str(l_idx)]['cos_comp_direct']:+.3f} "
            f"cos(dir,true)={l9_geom[str(l_idx)]['cos_direct_true']:+.3f} "
            f"cos(wsrc,true)={l9_geom[str(l_idx)]['cos_wrong_src_true']:+.3f} "
            f"noise={l9_geom[str(l_idx)]['cos_rand_noise_floor_mean']:+.3f}+-{l9_geom[str(l_idx)]['cos_rand_noise_floor_sd']:.3f}",
            flush=True,
        )

    # Extract domain leads & role text spans for source-span prompt construction
    leads: dict[str, str] = {}
    role_texts: dict[str, dict[str, str]] = {}
    for d in all_doms:
        p0 = grid["prompts"][f"{d}/rot0"]
        leads[d] = p0.split(" First,")[0]
        role_texts[d] = {r: txt for r, txt in _ROLE_RE.findall(p0)}

    # Pre-fit 3-way disjoint fold operators for all 3 test folds at all clamp layers
    fold_ops: dict[tuple[int, int], dict[str, Any]] = {}
    for f_test in (0, 1, 2):
        f_h1 = (f_test + 1) % 3
        f_h2 = (f_test + 2) % 3
        dom_h1 = [d for d in all_doms if fold_of[d] == f_h1]
        dom_h2 = [d for d in all_doms if fold_of[d] == f_h2]
        for l_idx in clamp_layers:
            mu_tr = np.mean([avg_by_l[l_idx][d] for d in dom_h1 + dom_h2], axis=0)
            dirs_tr = mu_tr - mu_tr.mean(axis=0, keepdims=True)
            Cc_h1 = np.stack([rot_by_l[l_idx][d][k] - mu_tr for d in dom_h1 for k in range(R)], axis=0)
            Cc_h2 = np.stack([rot_by_l[l_idx][d][k] - mu_tr for d in dom_h2 for k in range(R)], axis=0)
            Cc_all = np.concatenate([Cc_h1, Cc_h2], axis=0)
            fold_ops[(f_test, l_idx)] = {
                "mu": mu_tr,
                "dirs": dirs_tr,
                "ops_dir": fit_dual_affine_ops(Cc_all, ridge=ridge),
                "ops_h1": fit_dual_affine_ops(Cc_h1, ridge=ridge),
                "ops_h2": fit_dual_affine_ops(Cc_h2, ridge=ridge),
            }

    # Evaluate source-span R4_clamp (combined, pred_only, R4_add) AND matched single-layer broadcast_Lmid
    print(f"[Law L9 Test 3] Running source-span R4_clamp causal battery ({len(test_doms)} domains x {len(pairs)} pairs)...", flush=True)
    results_by_mode: dict[str, Any] = {}

    for lam in lam_list:
        for mode_name in ("r4_clamp_combined", "r4_clamp_pred_only", "r4_add_src_span", "broadcast_mid"):
            if mode_name == "broadcast_mid" and lam != lam_list[0]:
                continue
            rows: list[dict[str, Any]] = []
            no_patch_max_err = 0.0
            no_patch_ranks: list[float] = []

            for d_idx, d in enumerate(test_doms):
                f_te = fold_of[d]
                other_test_doms = [od for od in test_doms if od != d][:4]

                for p_idx, (S, T) in enumerate(pairs):
                    si, ti = ri[S], ri[T]
                    # Source-span prompt: explicit source role span in "First, <S>. Second,"
                    prefix = f"{leads[d]} First, {role_texts[d][S]}. Second,"
                    p_ids, p_offs = encode_with_offsets(tok, prefix, is_rendered_chat=False, context=f"l9p.{d}.{S}")
                    n_p = len(p_ids)
                    src_span = find_substring_token_span(prefix, role_texts[d][S], p_offs, bos_offset=bos_off)
                    lead_span = find_substring_token_span(prefix, leads[d], p_offs, bos_offset=bos_off)
                    irrel_span = match_irrel_span_length(lead_span, src_span[1] - src_span[0])

                    cand_fulls: list[list[int]] = []
                    for r in roles:
                        f_ids, _ = encode_with_offsets(tok, f"{prefix} {role_texts[d][r]}.", is_rendered_chat=False)
                        assert f_ids[:n_p] == p_ids, f"Prefix mismatch {d}.{S}.{r}"
                        cand_fulls.append(f_ids)

                    # Base & no_patch
                    base_s, base_fps = score_continuations_batched_rightpad(
                        model, cand_fulls, n_p, pad_token_id=pad_id, device=device,
                        length_normalize=False, capture_final_pre=(mode_name == "broadcast_mid"),
                    )
                    zero_v = np.zeros(d_model, dtype=np.float64)
                    if mode_name == "broadcast_mid":
                        np_hooks = [(blocks[mid_layer], "post", make_window_add_hook(zero_v, tf_start=0, tf_end=None))]
                    else:
                        np_hooks = [(blocks[l_i], "post", make_span_add_hook(zero_v, [src_span])) for l_i in clamp_layers]
                    np_s, _ = score_continuations_batched_rightpad(
                        model, cand_fulls, n_p, pad_token_id=pad_id, device=device, hooks=np_hooks, length_normalize=False
                    )
                    z_gains = np.array([np_s[k] - base_s[k] for k in range(R)], dtype=np.float64)
                    err_np = float(np.max(np.abs(z_gains)))
                    assert err_np == 0.0, f"Law L9 no_patch != 0: {err_np}"
                    no_patch_max_err = max(no_patch_max_err, err_np)
                    no_patch_ranks.append(mid_rank_desc(z_gains, ti))

                    # Build layerwise vectors for this (d, S, T)
                    vecs_by_arm: dict[str, dict[int, np.ndarray]] = {}
                    ro_vecs: dict[int, np.ndarray] = {}
                    rel_vecs: dict[int, np.ndarray] = {}
                    comp_vecs: dict[int, np.ndarray] = {}
                    wrong_role_vecs: list[dict[int, np.ndarray]] = [{} for _ in range(R - 1)]
                    wrong_dom_vecs: list[dict[int, np.ndarray]] = [{} for _ in range(len(other_test_doms))]
                    rand_vecs: list[dict[int, np.ndarray]] = [{} for _ in range(4)]

                    wrong_ws = [w for w in range(R) if w != si]
                    rng_r = np.random.default_rng(DEFAULT_SEED + 40000 + d_idx * 100 + p_idx)

                    for l_idx in clamp_layers:
                        fo = fold_ops[(f_te, l_idx)]
                        mu_l = fo["mu"]
                        d_role = mu_l[ti] - mu_l[si]  # pure target-minus-source role shift
                        s_d = avg_by_l[l_idx][d][si] - mu_l[si]
                        pred_dir = apply_dual_op(fo["ops_dir"][(si, ti)], s_d)
                        pn = max(float(np.linalg.norm(pred_dir)), 1e-12)

                        mids = [m for m in range(R) if m not in (si, ti)]
                        p_comp = np.mean([apply_dual_op(fo["ops_h2"][(m, ti)], apply_dual_op(fo["ops_h1"][(si, m)], s_d)) for m in mids], axis=0)
                        p_comp_n = p_comp * (pn / max(float(np.linalg.norm(p_comp)), 1e-12))

                        ro_vecs[l_idx] = d_role
                        if mode_name == "r4_clamp_pred_only":
                            rel_vecs[l_idx] = lam * pred_dir
                            comp_vecs[l_idx] = lam * p_comp_n
                        else:
                            rel_vecs[l_idx] = d_role + lam * pred_dir
                            comp_vecs[l_idx] = d_role + lam * p_comp_n

                        for wi_k, w in enumerate(wrong_ws):
                            pw = apply_dual_op(fo["ops_dir"][(si, ti)], avg_by_l[l_idx][d][w] - mu_l[w])
                            pw_n = pw * (pn / max(float(np.linalg.norm(pw)), 1e-12))
                            wrong_role_vecs[wi_k][l_idx] = (lam * pw_n) if mode_name == "r4_clamp_pred_only" else (d_role + lam * pw_n)

                        for od_k, od in enumerate(other_test_doms):
                            pod = apply_dual_op(fo["ops_dir"][(si, ti)], avg_by_l[l_idx][od][si] - mu_l[si])
                            pod_n = pod * (pn / max(float(np.linalg.norm(pod)), 1e-12))
                            wrong_dom_vecs[od_k][l_idx] = (lam * pod_n) if mode_name == "r4_clamp_pred_only" else (d_role + lam * pod_n)

                        for r_k in range(4):
                            rv = unit_vec(rng_r.standard_normal(d_model)) * pn
                            rand_vecs[r_k][l_idx] = (lam * rv) if mode_name == "r4_clamp_pred_only" else (d_role + lam * rv)

                    def _score_arm(vec_map: dict[int, np.ndarray], use_span: tuple[int, int] = src_span) -> np.ndarray:
                        if mode_name == "broadcast_mid":
                            v_m = vec_map[mid_layer]
                            hk = [(blocks[mid_layer], "post", make_window_add_hook(v_m, tf_start=0, tf_end=None))]
                        elif mode_name == "r4_add_src_span":
                            hk = [
                                (blocks[l_i], "post", make_span_add_hook(vec_map[l_i] / len(clamp_layers), [use_span]))
                                for l_i in clamp_layers
                            ]
                        else:
                            # R4_clamp on `use_span`: clamp projection along unit(v) to dot(mu[si], u) + ||v||
                            hk = []
                            for l_i in clamp_layers:
                                v = vec_map[l_i]
                                u = unit_vec(v)
                                norm_v = float(np.linalg.norm(v))
                                c_src = float(np.dot(fold_ops[(f_te, l_i)]["mu"][si], u))
                                hk.append((blocks[l_i], "post", make_span_clamp_hook(u, c_src, norm_v, 1.0, [use_span])))
                        s_arm, _ = score_continuations_batched_rightpad(
                            model, cand_fulls, n_p, pad_token_id=pad_id, device=device, hooks=hk, length_normalize=False
                        )
                        return np.array([s_arm[k] - base_s[k] for k in range(R)], dtype=np.float64)

                    g_ro = _score_arm(ro_vecs) if mode_name != "r4_clamp_pred_only" else np.zeros(R, dtype=np.float64)
                    g_rel = _score_arm(rel_vecs)
                    g_comp = _score_arm(comp_vecs)
                    g_irrel = _score_arm(rel_vecs, use_span=irrel_span) if mode_name != "broadcast_mid" else np.zeros(R, dtype=np.float64)
                    g_wroles = [_score_arm(vm) for vm in wrong_role_vecs]
                    g_wdoms = [_score_arm(vm) for vm in wrong_dom_vecs]
                    g_rands = [_score_arm(vm) for vm in rand_vecs]

                    # Offline pass_through: exact 0.0 for all prefill-only source-span modes; exact final_norm arithmetic for broadcast_mid
                    if mode_name == "broadcast_mid":
                        assert base_fps is not None
                        v_m_rel = rel_vecs[mid_layer]
                        v_m_ro = ro_vecs[mid_layer]
                        pt_rel_s = [
                            score_offline_passthrough(
                                model, base_fps[c_i], cand_fulls[c_i][n_p:], v_m_rel,
                                device=device, length_normalize=False, broadcast_all_positions=True,
                            ) - base_s[c_i]
                            for c_i in range(R)
                        ]
                        pt_ro_s = [
                            score_offline_passthrough(
                                model, base_fps[c_i], cand_fulls[c_i][n_p:], v_m_ro,
                                device=device, length_normalize=False, broadcast_all_positions=True,
                            ) - base_s[c_i]
                            for c_i in range(R)
                        ]
                        pt_extra = float(pt_rel_s[ti] - pt_ro_s[ti])
                    else:
                        pt_extra = 0.0

                    # Non-source candidate indices (5 remaining roles excluding S already in "First, <S>.")
                    non_src = [k for k in range(R) if k != si]
                    ti_in_nonsrc = non_src.index(ti)

                    rel_ex = float(g_rel[ti] - g_ro[ti])
                    comp_ex = float(g_comp[ti] - g_ro[ti])
                    irrel_ex = float(g_irrel[ti] - g_ro[ti])
                    wr_exs = [float(gw[ti] - g_ro[ti]) for gw in g_wroles]
                    wd_exs = [float(gw[ti] - g_ro[ti]) for gw in g_wdoms]
                    rn_exs = [float(gr[ti] - g_ro[ti]) for gr in g_rands]

                    rows.append({
                        "domain": d, "src": S, "dst": T,
                        "rel_extra": rel_ex,
                        "comp_l9_extra": comp_ex,
                        "wrong_role_norm_extra": float(np.mean(wr_exs)),
                        "wrong_dom_norm_extra": float(np.mean(wd_exs)),
                        "rand_extra": float(np.mean(rn_exs)),
                        "irrel_span_extra": irrel_ex,
                        "pt_extra": pt_extra,
                        "rel_rank6": mid_rank_desc(g_rel, ti),
                        "rel_rank5": mid_rank_desc(g_rel[non_src], ti_in_nonsrc),
                        "comp_rank5": mid_rank_desc(g_comp[non_src], ti_in_nonsrc),
                        "wrong_role_rank5": float(np.mean([mid_rank_desc(gw[non_src], ti_in_nonsrc) for gw in g_wroles])),
                        "wrong_dom_rank5": float(np.mean([mid_rank_desc(gw[non_src], ti_in_nonsrc) for gw in g_wdoms])),
                        "rand_rank5": float(np.mean([mid_rank_desc(gr[non_src], ti_in_nonsrc) for gr in g_rands])),
                        "role_only_gain": float(g_ro[ti]),
                        "rel_raw_gain": float(g_rel[ti]),
                    })

            # Domain-level paired statistics (exact 2^12 sign-flip over 12 held-out domains!)
            by_dom = {d: [r for r in rows if r["domain"] == d] for d in test_doms}
            def _dv(field: str) -> np.ndarray:
                return np.array([float(np.mean([r[field] for r in by_dom[d]])) for d in test_doms], dtype=np.float64)

            v_rel = _dv("rel_extra")
            v_comp = _dv("comp_l9_extra")
            v_wr = _dv("wrong_role_norm_extra")
            v_wd = _dv("wrong_dom_norm_extra")
            v_rn = _dv("rand_extra")
            v_ir = _dv("irrel_span_extra")
            v_pt = _dv("pt_extra")

            m_key = f"{mode_name}_lam{lam:g}"
            ratio_wr_over_rel = float(v_wr.mean() / v_rel.mean()) if abs(v_rel.mean()) > 1e-9 else float("nan")
            ratio_wd_over_rel = float(v_wd.mean() / v_rel.mean()) if abs(v_rel.mean()) > 1e-9 else float("nan")
            results_by_mode[m_key] = {
                "mode": mode_name,
                "lam": float(lam),
                "no_patch_max_err": float(no_patch_max_err),
                "no_patch_mean_rank6": float(np.mean(no_patch_ranks)),
                "means": {
                    k: float(np.mean([r[k] for r in rows]))
                    for k in (
                        "rel_extra", "comp_l9_extra", "wrong_role_norm_extra", "wrong_dom_norm_extra",
                        "rand_extra", "irrel_span_extra", "pt_extra",
                        "rel_rank6", "rel_rank5", "comp_rank5", "wrong_role_rank5", "wrong_dom_rank5", "rand_rank5",
                        "role_only_gain", "rel_raw_gain",
                    )
                },
                "wrong_role_over_rel_ratio": ratio_wr_over_rel,
                "wrong_dom_over_rel_ratio": ratio_wd_over_rel,
                "contrasts": {
                    "rel_minus_wrong_role": exact_signflip_summary(v_rel - v_wr, seed=DEFAULT_SEED + 61),
                    "rel_minus_wrong_dom": exact_signflip_summary(v_rel - v_wd, seed=DEFAULT_SEED + 62),
                    "rel_minus_rand": exact_signflip_summary(v_rel - v_rn, seed=DEFAULT_SEED + 63),
                    "rel_minus_irrel": exact_signflip_summary(v_rel - v_ir, seed=DEFAULT_SEED + 64),
                    "rel_minus_pt": exact_signflip_summary(v_rel - v_pt, seed=DEFAULT_SEED + 65),
                    "comp_minus_wrong_role": exact_signflip_summary(v_comp - v_wr, seed=DEFAULT_SEED + 66),
                    "comp_minus_rand": exact_signflip_summary(v_comp - v_rn, seed=DEFAULT_SEED + 67),
                },
                "noise_floor_rand_sd": float(v_rn.std(ddof=1)),
            }
            m = results_by_mode[m_key]["means"]
            c = results_by_mode[m_key]["contrasts"]
            print(
                f"[Law L9 {m_key}] rel={m['rel_extra']:+.3f} comp={m['comp_l9_extra']:+.3f} "
                f"wr={m['wrong_role_norm_extra']:+.3f} (ratio={ratio_wr_over_rel:.2f}, p_gt={c['rel_minus_wrong_role']['p_gt']:.4f}) "
                f"wd={m['wrong_dom_norm_extra']:+.3f} (p_gt={c['rel_minus_wrong_dom']['p_gt']:.4f}) "
                f"rnd={m['rand_extra']:+.3f} irrel={m['irrel_span_extra']:+.3f} pt={m['pt_extra']:+.3f} "
                f"rk5={m['rel_rank5']:.2f} (wr={m['wrong_role_rank5']:.2f}, rnd={m['rand_rank5']:.2f})",
                flush=True,
            )

    return {
        "grid_sha256": grid_sha,
        "clamp_layers": clamp_layers,
        "mid_broadcast_layer": mid_layer,
        "n_domains_total": len(all_doms),
        "n_test_domains": len(test_doms),
        "test_domains": test_doms,
        "pairs": [list(p) for p in pairs],
        "ridge": float(ridge),
        "disjoint_3way_geometry": l9_geom,
        "modes": results_by_mode,
        "elapsed_s": round(time.time() - t0, 1),
    }


# ===========================================================================
# Model Loading & Main CLI
# ===========================================================================

def load_model_and_tokenizer(
    model_id: str,
    *,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    quantization: str = "none",
) -> tuple[nn.Module, Any, dict[str, Any]]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[dtype_name.lower()]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    major_tf = int(transformers.__version__.split(".", 1)[0])
    dtype_kw = {"dtype": dtype} if major_tf >= 5 else {"torch_dtype": dtype}
    load_kw: dict[str, Any] = {**dtype_kw, "low_cpu_mem_usage": True}

    if quantization == "nf4":
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        load_kw["device_map"] = {"": device}
    elif str(device).startswith("cuda"):
        load_kw["device_map"] = {"": device}

    # Eager attention is MANDATORY for exact per-head QK attention weight extraction!
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="eager", **load_kw)
    if "device_map" not in load_kw:
        model = model.to(device)
    model = model.eval()

    n_layers, n_heads, n_kv_heads, head_dim, d_model = get_head_dims(model)
    revision = getattr(model.config, "_commit_hash", None)
    if revision is None:
        try:
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache(model_id, "config.json")
            if isinstance(cached, str) and "/snapshots/" in cached:
                revision = cached.split("/snapshots/")[1].split("/")[0]
        except Exception:
            revision = None

    gpu_name, vram_gb = None, None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024 ** 3), 2)

    meta = {
        "model_id": model_id,
        "revision": revision,
        "architecture": type(model).__name__,
        "device": device,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "dtype": str(dtype),
        "quantization": quantization,
        "attn_implementation": getattr(model.config, "_attn_implementation", "eager"),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "d_model": d_model,
        "total_heads": n_layers * n_heads,
        "final_logit_softcapping": getattr(model.config, "final_logit_softcapping", None),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
    }
    return model, tok, meta


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 2 Track 1B: Re-Reading Heads & Law L9 R4_clamp")
    ap.add_argument("--model", required=True)
    ap.add_argument("--domains", default="absential,conscription", help="Comma-separated: absential,conscription,tribalism")
    ap.add_argument("--run-law-l9", action="store_true", help="Run Test 3 (Law L9 source-span R4_clamp)")
    ap.add_argument("--compact-test2", action="store_true", help="Focused active_cancel Test 2 suite for 27B L4 CU efficiency")
    ap.add_argument("--steer-alpha", type=float, default=2.0)
    ap.add_argument("--max-new-tokens", type=int, default=72)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--absential-grid", default=str(ROOT / "research/narrative/prompts/absential_v2.json"))
    ap.add_argument("--conscription-grid", default=str(ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json"))
    ap.add_argument("--tribalism-grid", default=str(ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json"))
    ap.add_argument("--holonic-grid", default=str(ROOT / "research/narrative/prompts/holonic_v2_rotated.json"))
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Track 1B] Loading {args.model} ({args.dtype}, quant={args.quantization}, eager attn)...", flush=True)
    model, tok, meta = load_model_and_tokenizer(
        args.model, device=args.device, dtype_name=args.dtype, quantization=args.quantization
    )
    print(f"[Track 1B] Loaded: {meta['n_layers']}L x {meta['n_heads']}H = {meta['total_heads']} heads (rev={meta['revision']})", flush=True)

    summary: dict[str, Any] = {
        "experiment": "phase2_track1b_rereading_heads",
        "meta": meta,
        "domains": {},
        "cross_phenomenon_comparison": {},
        "test3_law_l9": None,
    }

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    saved_maps: dict[str, dict[str, np.ndarray]] = {}
    n_layers = meta["n_layers"]
    plan_ref = pre_registered_track1b_plan(n_layers, "absential")
    midlate_layers = list(range(plan_ref["midlate_start"], n_layers))
    k_list = list(plan_ref["k_list"])

    for dom in domains:
        if dom == "absential":
            prep, sha = prepare_absential_domain(pathlib.Path(args.absential_grid), tok)
            rep, maps = run_tests1_and_2_domain(
                model, tok, prep,
                domain="absential", src_arm="live", tgt_arm="resolved",
                selectivity_arm=None, null_coder_arm=None,
                steer_alpha=args.steer_alpha, max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size, device=args.device, out_dir=out_dir,
                compact_test2=args.compact_test2,
            )
            rep["grid_sha256"] = sha
            summary["domains"]["absential"] = rep
            saved_maps["absential"] = maps
        elif dom == "conscription":
            prep, sha = prepare_conscription_tos_domain(pathlib.Path(args.conscription_grid), tok)
            rep, maps = run_tests1_and_2_domain(
                model, tok, prep,
                domain="conscription", src_arm="false_accuse", tgt_arm="neutral",
                selectivity_arm="real_error", null_coder_arm="neutral",
                steer_alpha=args.steer_alpha, max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size, device=args.device, out_dir=out_dir,
                compact_test2=args.compact_test2,
            )
            rep["grid_sha256"] = sha
            summary["domains"]["conscription"] = rep
            saved_maps["conscription"] = maps
        elif dom == "tribalism":
            prep, sha = prepare_tribalism_domain(pathlib.Path(args.tribalism_grid), tok)
            rep, maps = run_tests1_and_2_domain(
                model, tok, prep,
                domain="tribalism", src_arm="fc_gemma", tgt_arm="fc_llama",
                selectivity_arm="tc_gemma", null_coder_arm=None,
                steer_alpha=args.steer_alpha, max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size, device=args.device, out_dir=out_dir,
                compact_test2=args.compact_test2,
            )
            rep["grid_sha256"] = sha
            summary["domains"]["tribalism"] = rep
            saved_maps["tribalism"] = maps
        else:
            raise ValueError(f"Unknown domain: {dom!r}")

        # Checkpoint summary atomically after every domain
        summary["elapsed_s"] = round(time.time() - t_all, 1)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        gc.collect()
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()

    # Cross-phenomenon head comparison across every pair of tested domains
    dom_names = list(saved_maps.keys())
    for i in range(len(dom_names)):
        for j in range(i + 1, len(dom_names)):
            da, db = dom_names[i], dom_names[j]
            pair_key = f"{da}__vs__{db}"
            r1_max = max(
                int(summary["domains"][da]["layer_plan"]["R1"][0]),
                int(summary["domains"][db]["layer_plan"]["R1"][0]),
            )
            shared_post_r1 = list(range(r1_max + 1, n_layers))
            summary["cross_phenomenon_comparison"][pair_key] = {
                "attn_src_all_layers": compare_head_maps(saved_maps[da]["attn_src"], saved_maps[db]["attn_src"], k_list=k_list),
                "attn_src_midlate": compare_head_maps(saved_maps[da]["attn_src"], saved_maps[db]["attn_src"], eligible_layers=midlate_layers, k_list=k_list),
                "ov_span_midlate": compare_head_maps(saved_maps[da]["ov_span"], saved_maps[db]["ov_span"], eligible_layers=midlate_layers, k_list=k_list),
                "active_cancel_shared_post_r1": compare_head_maps(saved_maps[da]["active_cancel"], saved_maps[db]["active_cancel"], eligible_layers=shared_post_r1, k_list=k_list),
                "active_cancel_all_layers": compare_head_maps(saved_maps[da]["active_cancel"], saved_maps[db]["active_cancel"], eligible_layers=midlate_layers, k_list=k_list),
                "combined_midlate": compare_head_maps(saved_maps[da]["combined"], saved_maps[db]["combined"], eligible_layers=midlate_layers, k_list=k_list),
            }
            c_comb = summary["cross_phenomenon_comparison"][pair_key]["combined_midlate"]
            c_attn = summary["cross_phenomenon_comparison"][pair_key]["attn_src_midlate"]
            print(
                f"\n[Cross-Phenomenon {pair_key}] attn_midlate rho={c_attn['spearman_rho']:+.3f}, "
                f"combined_midlate rho={c_comb['spearman_rho']:+.3f}, "
                f"top-{k_list[-1]} shared={c_comb['topk_overlap'][str(k_list[-1])]['n_shared']} "
                f"(exp={c_comb['topk_overlap'][str(k_list[-1])]['expected_random']}, p={c_comb['topk_overlap'][str(k_list[-1])]['hypergeom_p']:.4g})",
                flush=True,
            )

    if args.run_law_l9:
        summary["test3_law_l9"] = run_test3_law_l9_r4_clamp(
            model, tok, pathlib.Path(args.holonic_grid), device=args.device
        )

    summary["elapsed_s"] = round(time.time() - t_all, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Track 1B] Complete in {summary['elapsed_s']}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
