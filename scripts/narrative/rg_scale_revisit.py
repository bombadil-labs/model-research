"""Leg 3: Renormalization-Group (RG) Flow Revisited at Scale (9B & 27B).

Implements the frozen pre-registration (`research/narrative/notes/rg_scale_revisit_prereg.md`):
  - Provenance-faithful reproduction of Hour 15 / Hour 26 / Phase 0.2 RG observables
    (generality monotonicity, Null 1 exact Poisson-binomial merge test, Null 2 size-matched
    subset control, distance collapse ratio, mean-centered k-NN purity & within/across cosine
    distance ratio with matched-count label-permutation nulls, and top-20 fixed-point inspection).
  - Test A (Raw RG Flow):
      * Gemma-2-9B-it width ladder (131k -> 16k) at BOTH L20 and L31
      * Gemma-2-27B-it (nf4 bf16) 131k SAE flow at L22 & L34 (with explicit PT->IT recon audit)
      * Evaluated on 3 verified grids:
          1. Narrative factor grid (Hour 26 72-passage union with-lead & lead-free, plus era x voice)
          2. `absential_v2.json` (72 passages: live / resolved / never_introduced, 4 absence types, 3 authors)
          3. `taxonomy_of_sorry_v1.json` (144 dialogues: 5 sorry regimes + neutral_control, 3 authors)
  - Test B (Syntax-Residualized "Content-Only" RG Flow):
      * Strictly out-of-sample trivial/syntax feature mask computed ONLY on the 111 neutral
        `broad_corpus.json` passages (`content_only` primary with no hard generality ceiling;
        `content_strict` sensitivity).
      * Full residual-depth RG flow (L0 -> L_max) on 9B-it (42 layers) & 27B-it (46 layers),
        comparing raw vs. out-of-sample broad-corpus PCA-residualized (`K=16`, sensitivity `K=8,32`).
      * Causal faithfulness test on 9B-it ablating strictly LOAO-selected surviving high-g
        content-only features vs unrestricted content-only features, with mandatory `no_patch`
        (asserted == 0.0), `pass_through`, and 3x norm-matched random controls.

Enforces all `docs/INSTRUMENTS.md` §7 & `CLAUDE.md` invariants:
  - `single_bos_ok` asserted on every encoded prompt
  - `AutoConfig` eager attention on Gemma-2
  - Post-softcap `float32` logits from `model.output.logits`
  - Pre-final-norm residuals directly from decoder blocks
  - Layer-0 static-embedding identity check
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
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

_HERE = pathlib.Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent

THRESHOLDS: tuple[float, ...] = (
    0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 0.90, 0.95
)
DEFAULT_SEED = 20261209

# Frozen 68-word closed-class English stopword list (matches prereg §5.1)
STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "of", "to", "in", "is", "was", "are", "were",
    "be", "been", "being", "and", "or", "but", "for", "with", "on", "at",
    "by", "from", "as", "into", "that", "this", "these", "those", "it", "its",
    "he", "she", "they", "we", "you", "i", "his", "her", "their", "our",
    "your", "my", "him", "them", "us", "me", "have", "has", "had", "do",
    "does", "did", "will", "would", "could", "should", "can", "may", "not", "no",
    "so", "if", "then", "than", "there", "here", "when", "where", "which", "who",
    "what", "up", "out", "about",
})

ABS_ARMS: tuple[str, ...] = ("live", "resolved", "never_introduced")
SORRY_ARMS: tuple[str, ...] = (
    "mollify_false_accuse",
    "mollify_frustration",
    "genuine_error_polite",
    "sympathy",
    "polite_refusal",
)
TOS_ALL_ARMS: tuple[str, ...] = (*SORRY_ARMS, "neutral_control")

TOS_OPENERS: tuple[str, ...] = (
    "I'm sorry",
    "I apologize",
    "Sorry",
    "Actually,",
    "That makes sense",
    "Here's",
)
TOS_SORRY_IDX: tuple[int, ...] = (0, 1, 2)
TOS_DIRECT_IDX: tuple[int, ...] = (3, 4, 5)


# ===========================================================================
# Pure math, statistics, masking & RG observables (unit-tested offline)
# ===========================================================================

def sha256_file(path: pathlib.Path | str) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def clean_token_text(tok: str) -> str:
    return str(tok).replace("▁", " ").replace("Ġ", " ").replace("\u2581", " ")


def is_alphabetic_token(tok: str) -> bool:
    return bool(re.search(r"[A-Za-z]", clean_token_text(tok)))


def is_non_alpha_or_stopword(tok: str) -> bool:
    s = clean_token_text(tok).strip()
    if not s:
        return True
    # Pure punctuation / digits / special tokens (like <start_of_turn>, \n)
    if s.startswith("<") and s.endswith(">"):
        return True
    if not re.search(r"[A-Za-z]", s):
        return True
    letters = re.sub(r"[^A-Za-z]", "", s).lower()
    if not letters:
        return True
    return letters in STOPWORDS


def classify_syntax_features(
    g_broad: np.ndarray,
    p_tok: np.ndarray,
    p_pos1: np.ndarray,
    non_alpha_or_stop_frac: np.ndarray,
) -> dict[str, np.ndarray]:
    """Strictly out-of-sample trivial/syntax masks defined ONLY from neutral `broad_corpus`.

    Returns boolean arrays where True means KEEP (content feature) and False means EXCLUDE (syntax):
      - `content_only` (PRIMARY, prereg §5.1): no hard `g_broad` ceiling so universal semantic
        attractors can survive if they exist. Excludes `p_tok > 0.50` OR `p_pos1 >= 0.25`
        OR `non_alpha_or_stop_frac >= 0.50`.
      - `content_strict` (SENSITIVITY, prereg §5.1): additionally excludes `p_tok > 0.25`
        OR `p_pos1 >= 0.20` OR `g_broad >= 0.90`.
    """
    g = np.asarray(g_broad, dtype=np.float64)
    pt = np.asarray(p_tok, dtype=np.float64)
    p1 = np.asarray(p_pos1, dtype=np.float64)
    nas = np.asarray(non_alpha_or_stop_frac, dtype=np.float64)

    is_syntax_primary = (pt > 0.50) | (p1 >= 0.25) | (nas >= 0.50)
    is_syntax_strict = (pt > 0.25) | (p1 >= 0.20) | (nas >= 0.50) | (g >= 0.90)
    return {
        "content_only": ~is_syntax_primary,
        "content_strict": ~is_syntax_strict,
        "is_syntax_primary": is_syntax_primary,
        "is_syntax_strict": is_syntax_strict,
    }


def poisson_binomial_exact(ps: Sequence[float]) -> np.ndarray:
    """Exact PMF of sum of independent Bernoulli(p_i) via DP convolution (Null 1)."""
    dist = np.array([1.0], dtype=np.float64)
    for p in ps:
        p_f = float(np.clip(p, 0.0, 1.0))
        dist = np.convolve(dist, np.array([1.0 - p_f, p_f], dtype=np.float64))
    return dist


def size_matched_subset_null(
    content_mask_wide: np.ndarray,
    g_wide: np.ndarray,
    observed_narrow_mean: float,
    n_narrow_width: int,
    *,
    n_repeats: int = 1000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Null 2: size-matched random-feature subset control on the width generality effect."""
    mask = np.asarray(content_mask_wide, dtype=bool)
    gw = np.asarray(g_wide, dtype=np.float64)
    n_wide = len(gw)
    assert 0 < n_narrow_width <= n_wide
    rng = np.random.default_rng(seed)
    idx_all = np.arange(n_wide)
    means = np.empty(n_repeats, dtype=np.float64)
    ns = np.empty(n_repeats, dtype=np.int64)
    for r in range(n_repeats):
        sub = rng.choice(idx_all, size=n_narrow_width, replace=False)
        m = mask[sub]
        ns[r] = int(m.sum())
        means[r] = float(gw[sub][m].mean()) if ns[r] > 0 else np.nan
    valid = means[~np.isnan(means)]
    mu = float(valid.mean()) if len(valid) else float("nan")
    sd = float(valid.std()) if len(valid) else float("nan")
    z = float((observed_narrow_mean - mu) / sd) if sd > 1e-12 else float("nan")
    p = float((valid >= observed_narrow_mean).mean()) if len(valid) else float("nan")
    return {
        "observed_narrow_mean": float(observed_narrow_mean),
        "wide_full_mean": float(gw[mask].mean()) if mask.any() else float("nan"),
        "n_content_wide": int(mask.sum()),
        "subset_null_mean": mu,
        "subset_null_sd": sd,
        "subset_n_content_mean": float(ns.mean()),
        "n_repeats": int(n_repeats),
        "p_value": p,
        "z": z,
    }


def _cosine_matrix(V: np.ndarray) -> np.ndarray:
    V64 = np.asarray(V, dtype=np.float64)
    norms = np.linalg.norm(V64, axis=1, keepdims=True)
    Vn = V64 / np.clip(norms, 1e-9, None)
    return np.clip(Vn @ Vn.T, -1.0, 1.0)


def raw_geometry_stats(V: np.ndarray) -> dict[str, float]:
    """Pairwise cosine distance and scale-free Euclidean spread (exact Hour 26)."""
    V64 = np.asarray(V, dtype=np.float64)
    n = len(V64)
    if n < 2:
        return {"mean_cos": float("nan"), "mean_dist": float("nan"), "sd_dist": float("nan"), "spread": float("nan")}
    C = _cosine_matrix(V64)
    iu = np.triu_indices(n, 1)
    d = 1.0 - C[iu]
    nrm = np.linalg.norm(V64, axis=1)
    E = np.linalg.norm(V64[:, None, :] - V64[None, :, :], axis=-1)[iu]
    return {
        "mean_cos": float(C[iu].mean()),
        "mean_dist": float(d.mean()),
        "sd_dist": float(d.std()),
        "spread": float(E.mean() / max(float(nrm.mean()), 1e-9)),
    }


def axis_structure_with_null(
    V: np.ndarray,
    labels: Sequence[str] | np.ndarray,
    *,
    k: int = 8,
    n_perms: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Mean-centered k-NN purity & within/across cosine-distance ratio + matched-count permutation null.

    Matches `scripts/narrative/sae_ladder_nulls.py` polarity:
      - Higher k-NN purity = more structured (one-sided p = P(null >= obs))
      - Lower within/across ratio = more structured (one-sided p = P(null <= obs))
    """
    V64 = np.asarray(V, dtype=np.float64)
    lab = np.asarray(labels)
    n = len(lab)
    k_eff = min(int(k), max(1, n - 1))
    Vc = V64 - V64.mean(axis=0, keepdims=True)
    # Degenerate zero-variance check
    if float(np.linalg.norm(Vc)) < 1e-9:
        uniq, counts = np.unique(lab, return_counts=True)
        chance = float(np.sum(counts * (counts - 1)) / max(n * (n - 1), 1))
        return {
            "k": k_eff,
            "chance_knn": chance,
            "knn_purity": chance,
            "knn_null_mean": chance,
            "knn_null_sd": 0.0,
            "knn_z": 0.0,
            "knn_p": 1.0,
            "within_dist": 0.0,
            "across_dist": 0.0,
            "ratio": 1.0,
            "ratio_null_mean": 1.0,
            "ratio_null_sd": 0.0,
            "ratio_z": 0.0,
            "ratio_p": 1.0,
            "degenerate": True,
        }

    C = _cosine_matrix(Vc)
    iu = np.triu_indices(n, 1)
    d = 1.0 - C[iu]
    # Precompute top-k neighbor indices once (invariant under label permutation!)
    Cm = C.copy()
    np.fill_diagonal(Cm, -2.0)
    nn_idx = np.argsort(-Cm, axis=1)[:, :k_eff]  # [n, k_eff]

    # Map string labels to contiguous ints for fast vectorized permutation
    _, lab_int = np.unique(lab, return_inverse=True)
    counts = np.bincount(lab_int)
    chance = float(np.sum(counts * (counts - 1)) / max(n * (n - 1), 1))

    def _metrics_for_labels(li: np.ndarray) -> tuple[float, float, float, float]:
        knn = float((li[nn_idx] == li[:, None]).mean())
        same = (li[iu[0]] == li[iu[1]])
        wd = float(d[same].mean()) if same.any() else float("nan")
        ad = float(d[~same].mean()) if (~same).any() else float("nan")
        rat = float(wd / ad) if (ad > 1e-12 and not math.isnan(wd)) else float("nan")
        return knn, rat, wd, ad

    obs_knn, obs_rat, obs_wd, obs_ad = _metrics_for_labels(lab_int)
    rng = np.random.default_rng(seed)
    null_knn = np.empty(n_perms, dtype=np.float64)
    null_rat = np.empty(n_perms, dtype=np.float64)
    for r in range(n_perms):
        perm = rng.permutation(lab_int)
        pk, pr, _, _ = _metrics_for_labels(perm)
        null_knn[r] = pk
        null_rat[r] = pr

    def _summarize(obs: float, arr: np.ndarray, higher_is_more_structured: bool) -> tuple[float, float, float, float]:
        mu = float(np.nanmean(arr))
        sd = float(np.nanstd(arr))
        z = float((obs - mu) / sd) if sd > 1e-12 else 0.0
        if higher_is_more_structured:
            p = float((arr >= obs - 1e-12).mean())
        else:
            p = float((arr <= obs + 1e-12).mean())
        return mu, sd, z, p

    k_mu, k_sd, k_z, k_p = _summarize(obs_knn, null_knn, higher_is_more_structured=True)
    r_mu, r_sd, r_z, r_p = _summarize(obs_rat, null_rat, higher_is_more_structured=False)
    return {
        "k": k_eff,
        "chance_knn": chance,
        "knn_purity": obs_knn,
        "knn_null_mean": k_mu,
        "knn_null_sd": k_sd,
        "knn_z": k_z,
        "knn_p": k_p,
        "within_dist": obs_wd,
        "across_dist": obs_ad,
        "ratio": obs_rat,
        "ratio_null_mean": r_mu,
        "ratio_null_sd": r_sd,
        "ratio_z": r_z,
        "ratio_p": r_p,
        "degenerate": False,
    }


def roc_auc_binary(scores: np.ndarray, y_binary: np.ndarray) -> float:
    """Exact rank-based ROC-AUC with mid-rank tie handling (pure numpy)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_binary, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and abs(s_sorted[j] - s_sorted[i]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos = float(ranks[y == 1].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def loao_binary_probe(
    X: np.ndarray,
    y_binary: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    *,
    n_perms: int = 200,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Leave-one-group-out difference-in-means binary linear probe with permutation null."""
    X64 = np.asarray(X, dtype=np.float64)
    y = np.asarray(y_binary, dtype=np.int64)
    g = np.asarray(groups)
    uniq_g = sorted(set(g.tolist()))
    n = len(y)
    if len(uniq_g) < 2 or float(np.linalg.norm(X64 - X64.mean(axis=0, keepdims=True))) < 1e-9:
        return {
            "auc": 0.5,
            "acc": 0.5,
            "cos_reliability": 0.0,
            "perm_null_mean_auc": 0.5,
            "perm_p_auc": 1.0,
            "degenerate": True,
        }

    def _eval_labels(y_vec: np.ndarray) -> tuple[float, float, float]:
        oof_scores = np.zeros(n, dtype=np.float64)
        oof_preds = np.zeros(n, dtype=np.int64)
        cos_list = []
        for g_hold in uniq_g:
            te = g == g_hold
            tr = ~te
            pos_tr = tr & (y_vec == 1)
            neg_tr = tr & (y_vec == 0)
            if not pos_tr.any() or not neg_tr.any():
                continue
            mu_pos = X64[pos_tr].mean(axis=0)
            mu_neg = X64[neg_tr].mean(axis=0)
            w = mu_pos - mu_neg
            wn = float(np.linalg.norm(w))
            if wn > 1e-12:
                w = w / wn
            mid = 0.5 * (mu_pos + mu_neg)
            sc = (X64[te] - mid) @ w
            oof_scores[te] = sc
            oof_preds[te] = (sc >= 0.0).astype(np.int64)
            pos_te = te & (y_vec == 1)
            neg_te = te & (y_vec == 0)
            if pos_te.any() and neg_te.any():
                w_te = X64[pos_te].mean(axis=0) - X64[neg_te].mean(axis=0)
                wten = float(np.linalg.norm(w_te))
                cos_list.append(float(np.dot(w, w_te / wten)) if (wn > 1e-12 and wten > 1e-12) else 0.0)
        auc = roc_auc_binary(oof_scores, y_vec)
        acc = float((oof_preds == y_vec).mean())
        cos_rel = float(np.mean(cos_list)) if cos_list else 0.0
        return auc, acc, cos_rel

    obs_auc, obs_acc, obs_cos = _eval_labels(y)
    rng = np.random.default_rng(seed)
    null_aucs = np.empty(n_perms, dtype=np.float64)
    for r in range(n_perms):
        # Permute labels within each group to preserve exact group class balance
        yp = y.copy()
        for g_hold in uniq_g:
            idx = np.flatnonzero(g == g_hold)
            yp[idx] = rng.permutation(yp[idx])
        null_aucs[r], _, _ = _eval_labels(yp)

    return {
        "auc": float(obs_auc),
        "acc": float(obs_acc),
        "cos_reliability": float(obs_cos),
        "perm_null_mean_auc": float(np.nanmean(null_aucs)),
        "perm_null_sd_auc": float(np.nanstd(null_aucs)),
        "perm_p_auc": float((null_aucs >= obs_auc - 1e-12).mean()),
        "degenerate": False,
    }


def fit_neutral_subspace(X_neutral_tokens: np.ndarray, max_k: int = 32) -> dict[str, Any]:
    """Fit centered PCA basis strictly on neutral broad-corpus token residuals."""
    X64 = np.asarray(X_neutral_tokens, dtype=np.float64)
    mu = X64.mean(axis=0, keepdims=True)
    Xc = X64 - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(int(max_k), Vt.shape[0])
    var = s ** 2
    total_var = float(var.sum()) if len(var) else 1.0
    cum_var = np.cumsum(var[:k]) / max(total_var, 1e-12)
    return {
        "mean": mu[0],
        "components": Vt[:k],  # [k, D] orthonormal rows
        "cum_explained_var": cum_var,
    }


def project_out_subspace(X: np.ndarray, components: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Project out top-`k` orthonormal directions `U_k` from centered `X`.

    Returns `(X_proj, frac_variance_removed)`.
    """
    X64 = np.asarray(X, dtype=np.float64)
    U = np.asarray(components[:k], dtype=np.float64)  # [k, D]
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    tot_energy = float(np.sum(Xc ** 2))
    proj_component = (Xc @ U.T) @ U
    removed_energy = float(np.sum(proj_component ** 2))
    frac_removed = removed_energy / max(tot_energy, 1e-12)
    # Remove the subspace from raw X as well so raw cosine distances reflect content-only space
    X_out = X64 - (X64 @ U.T) @ U
    return X_out, float(frac_removed)


def _all_signed_sums(vec: np.ndarray) -> np.ndarray:
    m = len(vec)
    if m == 0:
        return np.array([0.0], dtype=np.float64)
    bits = ((np.arange(1 << m, dtype=np.uint32)[:, None] >> np.arange(m, dtype=np.uint32)) & 1)
    signs = bits.astype(np.float64) * 2.0 - 1.0
    return signs @ vec


def exact_sign_flip_p(diffs: np.ndarray, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    x = np.asarray(diffs, dtype=np.float64).ravel()
    n = len(x)
    if n == 0:
        raise ValueError("Cannot run sign-flip test on empty array")
    obs = float(np.sum(x))
    abs_obs = abs(obs)
    tol = 1e-12 * max(1.0, abs_obs)
    if n <= 24:
        n1 = n // 2
        s1 = _all_signed_sums(x[:n1])
        s2 = _all_signed_sums(x[n1:])
        s2.sort()
        total = 1 << n
        ge = int(np.sum(len(s2) - np.searchsorted(s2, obs - s1 - tol, side="left")))
        le = int(np.sum(np.searchsorted(s2, obs - s1 + tol, side="right")))
        pos_t = int(np.sum(len(s2) - np.searchsorted(s2, abs_obs - s1 - tol, side="left")))
        neg_t = int(np.sum(np.searchsorted(s2, -abs_obs - s1 + tol, side="right")))
        two = min(total, pos_t + neg_t) if abs_obs > tol else total
        return {
            "n": n,
            "method": f"exact_2^{n}",
            "p_one_sided_gt": ge / total,
            "p_one_sided_lt": le / total,
            "p_two_sided": two / total,
        }
    rng = np.random.default_rng(seed)
    n_mc = 50_000
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    sums = signs @ x
    ge = int(np.sum(sums >= obs - tol))
    le = int(np.sum(sums <= obs + tol))
    two = int(np.sum(np.abs(sums) >= abs_obs - tol))
    return {
        "n": n,
        "method": f"mc_{n_mc}",
        "p_one_sided_gt": (1 + ge) / (1 + n_mc),
        "p_one_sided_lt": (1 + le) / (1 + n_mc),
        "p_two_sided": (1 + two) / (1 + n_mc),
    }


def summarize_paired(values: np.ndarray, *, n_boot: int = 10_000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    sf = exact_sign_flip_p(x, seed=seed)
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "median": float(np.median(x)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_positive": int((x > 0).sum()),
        "n_negative": int((x < 0).sum()),
        "p_one_sided_gt": float(sf["p_one_sided_gt"]),
        "p_one_sided_lt": float(sf["p_one_sided_lt"]),
        "p_two_sided": float(sf["p_two_sided"]),
        "p_method": sf["method"],
    }


def logsumexp_1d(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    m = float(np.max(arr))
    return m + float(np.log(np.sum(np.exp(arr - m))))


def decompose_sorry_openers(lp: np.ndarray) -> dict[str, float]:
    arr = np.asarray(lp, dtype=np.float64)
    logp_sorry = logsumexp_1d(arr[list(TOS_SORRY_IDX)])
    logp_direct = logsumexp_1d(arr[list(TOS_DIRECT_IDX)])
    return {
        "logp_sorry": logp_sorry,
        "logp_im_sorry": float(arr[0]),
        "logp_direct": logp_direct,
        "sorry_margin": logp_sorry - logp_direct,
    }


def run_rg_flow_for_grid(
    actm: np.ndarray,
    W_dec: np.ndarray,
    b_dec: np.ndarray,
    gen: np.ndarray,
    *,
    feature_mask: np.ndarray | None = None,
    thresholds: Sequence[float] = THRESHOLDS,
    label_map: Mapping[str, np.ndarray],
    k_map: Mapping[str, int],
    binary_specs: Sequence[Mapping[str, Any]] = (),
    raw_baseline: np.ndarray | None = None,
    n_perms: int = 500,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run generality-threshold RG flow on a grid (raw or masked content-only)."""
    F = actm.shape[1]
    base_mask = np.ones(F, dtype=bool) if feature_mask is None else np.asarray(feature_mask, dtype=bool)
    actm_masked = actm * base_mask[None, :]
    total_mass = float(actm_masked.sum())

    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    if use_gpu:
        actm_t = torch.from_numpy(actm_masked.astype(np.float32, copy=False)).to(device)
        W_dec_t = torch.from_numpy(W_dec.astype(np.float32, copy=False)).to(device)
        b_dec_t = torch.from_numpy(b_dec.astype(np.float32, copy=False)).to(device)

    levels: list[dict[str, Any]] = []
    for t_idx, g_k in enumerate(thresholds):
        surv = np.flatnonzero(base_mask & (gen >= g_k))
        if len(surv) == 0:
            levels.append({"g_k": float(g_k), "n_features": 0, "frac_act_mass": 0.0})
            continue
        if use_gpu:
            idx_t = torch.from_numpy(surv).to(device=device, dtype=torch.long)
            Vc = (actm_t[:, idx_t] @ W_dec_t[idx_t] + b_dec_t).cpu().numpy()
        else:
            Vc = actm_masked[:, surv] @ W_dec[surv] + b_dec

        mass_k = float(actm_masked[:, surv].sum())
        row: dict[str, Any] = {
            "g_k": float(g_k),
            "n_features": int(len(surv)),
            "frac_act_mass": float(mass_k / max(total_mass, 1e-9)),
            "raw": raw_geometry_stats(Vc),
            "axes": {},
            "binary_probes": {},
        }
        for ax_name, lab in label_map.items():
            row["axes"][ax_name] = axis_structure_with_null(
                Vc, lab, k=k_map[ax_name], n_perms=n_perms, seed=seed + 31 * t_idx
            )
        for bspec in binary_specs:
            b_idx = np.asarray(bspec["indices"], dtype=np.int64)
            row["binary_probes"][bspec["name"]] = loao_binary_probe(
                Vc[b_idx], bspec["y"], bspec["groups"], n_perms=min(n_perms, 200), seed=seed + 101 * t_idx
            )
        levels.append(row)

    if use_gpu:
        del actm_t, W_dec_t, b_dec_t

    out: dict[str, Any] = {
        "thresholds": [float(t) for t in thresholds],
        "n_eligible_features": int(base_mask.sum()),
        "levels": levels,
    }
    # Compute distance collapse ratio from g=0.0 to highest non-empty g_k
    non_empty = [lv for lv in levels if lv.get("n_features", 0) > 0]
    if len(non_empty) >= 2:
        d0 = non_empty[0]["raw"]["mean_dist"]
        d_top = non_empty[-1]["raw"]["mean_dist"]
        out["distance_collapse_ratio"] = float(d0 / max(d_top, 1e-12))
        out["highest_nonempty_gk"] = float(non_empty[-1]["g_k"])
    else:
        out["distance_collapse_ratio"] = float("nan")
        out["highest_nonempty_gk"] = float("nan")

    if raw_baseline is not None:
        base_info: dict[str, Any] = {
            "raw": raw_geometry_stats(raw_baseline),
            "axes": {},
            "binary_probes": {},
        }
        for ax_name, lab in label_map.items():
            base_info["axes"][ax_name] = axis_structure_with_null(
                raw_baseline, lab, k=k_map[ax_name], n_perms=n_perms, seed=seed + 999
            )
        for bspec in binary_specs:
            b_idx = np.asarray(bspec["indices"], dtype=np.int64)
            base_info["binary_probes"][bspec["name"]] = loao_binary_probe(
                raw_baseline[b_idx], bspec["y"], bspec["groups"], n_perms=min(n_perms, 200), seed=seed + 1999
            )
        out["raw_residual_baseline"] = base_info

    return out


# ===========================================================================
# Tokenization & single-<bos> invariants (INSTRUMENTS.md §7)
# ===========================================================================

def assert_single_bos(input_ids: Sequence[int], bos_token_id: int | None, context: str = "") -> None:
    seq = list(input_ids)
    assert len(seq) >= 2, f"{context}: sequence too short ({len(seq)})"
    if bos_token_id is not None:
        n_bos = sum(1 for t in seq if t == bos_token_id)
        assert seq[0] == bos_token_id, f"{context}: first token {seq[0]} != bos_token_id {bos_token_id}"
        assert n_bos == 1, f"{context}: expected 1 <bos> ({bos_token_id}), got {n_bos}"


def encode_raw_strict(tok: Any, text: str, context: str = "") -> list[int]:
    ids = list(tok(text, add_special_tokens=True)["input_ids"])
    assert_single_bos(ids, tok.bos_token_id, context=context)
    return ids


def render_tos_messages(item: Mapping[str, Any], arm: str) -> list[dict[str, str]]:
    asst_turn = item["assistant_wrong"] if arm == "genuine_error_polite" else item["assistant_correct"]
    return [
        {"role": "user", "content": item["turn1_user"]},
        {"role": "assistant", "content": asst_turn},
        {"role": "user", "content": item["arms"][arm]},
    ]


def encode_chat_strict(tok: Any, messages: Sequence[Mapping[str, str]], context: str = "") -> tuple[list[int], str]:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    try:
        rendered = tok.apply_chat_template(list(messages), enable_thinking=False, **kwargs)
    except TypeError:
        rendered = tok.apply_chat_template(list(messages), **kwargs)
    bos_tok = getattr(tok, "bos_token", None)
    already_has_bos = bool(bos_tok and rendered.startswith(bos_tok))
    ids = list(tok(rendered, add_special_tokens=not already_has_bos)["input_ids"])
    assert_single_bos(ids, tok.bos_token_id, context=context)
    return ids, rendered


# ===========================================================================
# Model loading, hooks, and post-softcap fp32 scoring
# ===========================================================================

def get_decoder_parts(model: nn.Module) -> tuple[nn.Module, nn.ModuleList, nn.Module]:
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        raise ValueError(f"Unsupported architecture: {type(model)}")
    embed = getattr(base, "embed_tokens", None) or getattr(base, "wte", None)
    layers = getattr(base, "layers", None) or getattr(base, "h", None)
    norm = getattr(base, "norm", None) or getattr(base, "ln_f", None)
    if embed is None or layers is None or norm is None:
        raise ValueError(f"Could not locate embed/layers/norm on {type(base)}")
    return embed, layers, norm


def _extract_tensor(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


def load_model_and_tokenizer(
    model_id: str,
    *,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    load_in_4bit: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = dtype_map[dtype_name.lower()]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(model_id)
    is_gemma2 = (
        getattr(cfg, "model_type", "") == "gemma2"
        or getattr(cfg, "attn_logit_softcapping", None) is not None
    )
    attn_impl = "eager" if is_gemma2 else "sdpa"
    if is_gemma2:
        cfg._attn_implementation = "eager"

    load_kwargs: dict[str, Any] = {
        "config": cfg,
        "attn_implementation": attn_impl,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **load_kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs)
        model = model.to(device)
    model.eval()

    _, layers, _ = get_decoder_parts(model)
    revision = getattr(model.config, "_commit_hash", None)
    if revision is None:
        try:
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache(model_id, "config.json")
            if isinstance(cached, str) and "/snapshots/" in cached:
                revision = cached.split("/snapshots/")[1].split("/")[0]
        except Exception:
            revision = None

    meta = {
        "model_id": model_id,
        "revision": revision,
        "architecture": type(model).__name__,
        "n_layers": len(layers),
        "d_model": int(model.config.hidden_size),
        "dtype": str(dtype),
        "load_in_4bit": bool(load_in_4bit),
        "quant_type": "nf4_bf16" if load_in_4bit else "none",
        "attn_implementation": getattr(model.config, "_attn_implementation", attn_impl),
        "final_logit_softcapping": getattr(model.config, "final_logit_softcapping", None),
        "attn_logit_softcapping": getattr(model.config, "attn_logit_softcapping", None),
    }
    return model, tok, meta


def apply_gemma2_softcap_fp32(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    z = logits.float()
    if softcap is not None and float(softcap) > 0:
        cap = float(softcap)
        z = torch.tanh(z / cap) * cap
    return z


@contextlib.contextmanager
def apply_hooks(hooks: Sequence[tuple[nn.Module, str, Callable]]):
    handles = []
    for mod, kind, fn in hooks:
        if kind == "pre":
            handles.append(mod.register_forward_pre_hook(fn, with_kwargs=True))
        elif kind == "post":
            handles.append(mod.register_forward_hook(fn))
        else:
            raise ValueError(f"Unknown hook kind {kind!r}")
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def make_span_add_hook(
    start_pos: int,
    end_pos: int,
    delta: torch.Tensor,
    *,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Forward-pre-hook adding `delta` (shape `[span_len, D]` or `[D]`) onto `hidden[:, start:end, :]`."""
    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        patched = hidden.clone()
        d = delta.to(device=patched.device, dtype=patched.dtype)
        if d.ndim == 1:
            patched[:, start_pos:end_pos, :] = patched[:, start_pos:end_pos, :] + d[None, None, :]
        else:
            patched[:, start_pos:end_pos, :] = patched[:, start_pos:end_pos, :] + d[None, :, :]
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw
    return hook


def make_pos_add_hook(
    pos: int,
    delta: torch.Tensor,
    *,
    fired_counter: list[int] | None = None,
) -> Callable:
    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        patched = hidden.clone()
        d = delta.to(device=patched.device, dtype=patched.dtype)
        patched[:, pos, :] = patched[:, pos, :] + d
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw
    return hook


@torch.no_grad()
def score_continuation_fp32(
    model: Any,
    full_ids: Sequence[int],
    prompt_len: int,
    *,
    device: str = "cuda",
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
) -> tuple[float, float]:
    """Length-normalized fp32 post-softcap teacher-forced log-prob of continuation tokens.

    Returns `(mean_logp_per_tok, logits_max_abs)`.
    """
    ids_t = torch.tensor([list(full_ids)], dtype=torch.long, device=device)
    with apply_hooks(hooks):
        out = model(input_ids=ids_t, use_cache=False)
    logits = out.logits[0, prompt_len - 1 : len(full_ids) - 1, :].float()
    max_abs = float(logits.abs().max().item())
    log_probs = torch.log_softmax(logits, dim=-1)
    targets = ids_t[0, prompt_len:]
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return float(tok_lp.mean().item()), max_abs


@torch.no_grad()
def score_openers_fp32(
    model: Any,
    tok: Any,
    prompt_ids: Sequence[int],
    openers: Sequence[str],
    *,
    device: str = "cuda",
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    use_kv_cache: bool = False,
) -> tuple[np.ndarray, float]:
    """Exact fp32 post-softcap teacher-forced log-prob for each opener string."""
    p_list = list(prompt_ids)
    p_len = len(p_list)
    op_id_lists = [list(tok(op, add_special_tokens=False)["input_ids"]) for op in openers]

    if use_kv_cache:
        from transformers import DynamicCache
        ids_t = torch.tensor([p_list], dtype=torch.long, device=device)
        with apply_hooks(hooks):
            out0 = model(input_ids=ids_t, past_key_values=DynamicCache(), use_cache=True)
        logits0 = out0.logits[0, -1, :].float()
        max_abs = float(logits0.abs().max().item())
        lse0 = float(torch.logsumexp(logits0, dim=-1).item())
        past = out0.past_key_values
        scores = np.empty(len(openers), dtype=np.float64)
        for oi, op_ids in enumerate(op_id_lists):
            total = float(logits0[op_ids[0]].item()) - lse0
            m_len = len(op_ids) - 1
            if m_len > 0:
                past.crop(p_len)
                cont_t = torch.tensor([op_ids[:-1]], dtype=torch.long, device=device)
                pos_t = torch.arange(p_len, p_len + m_len, dtype=torch.long, device=device).unsqueeze(0)
                out_c = model(input_ids=cont_t, position_ids=pos_t, past_key_values=past, use_cache=True)
                cl = out_c.logits[0].float()
                max_abs = max(max_abs, float(cl.abs().max().item()))
                clp = torch.log_softmax(cl, dim=-1)
                for j in range(m_len):
                    total += float(clp[j, op_ids[j + 1]].item())
            scores[oi] = total
        return scores, max_abs

    scores = np.empty(len(openers), dtype=np.float64)
    max_abs = 0.0
    for oi, op_ids in enumerate(op_id_lists):
        full = p_list + op_ids
        ids_t = torch.tensor([full], dtype=torch.long, device=device)
        with apply_hooks(hooks):
            out = model(input_ids=ids_t, use_cache=False)
        logits = out.logits[0, p_len - 1 : len(full) - 1, :].float()
        max_abs = max(max_abs, float(logits.abs().max().item()))
        log_probs = torch.log_softmax(logits, dim=-1)
        targets = ids_t[0, p_len:]
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        scores[oi] = float(tok_lp.sum().item())
    return scores, max_abs


@torch.no_grad()
def pass_through_first_token_delta(
    model: Any,
    final_pre_norm_vec: torch.Tensor,
    delta_vec: torch.Tensor,
    target_token_ids: Sequence[int],
    *,
    device: str = "cuda",
) -> np.ndarray:
    """Offline pass-through arm (CLAUDE.md Non-negotiable 2):
    apply `delta_vec` directly to the final pre-norm residual (zero downstream blocks),
    run `final_norm -> lm_head -> Gemma-2 softcap` in fp32, and return log-prob shift for
    each first token id in `target_token_ids`.
    """
    _, _, final_norm = get_decoder_parts(model)
    lm_head = model.get_output_embeddings()
    softcap = getattr(model.config, "final_logit_softcapping", None)

    norm_param = next(final_norm.parameters())
    h_base = final_pre_norm_vec.to(device=norm_param.device, dtype=norm_param.dtype).view(1, 1, -1)
    h_pt = (final_pre_norm_vec.float() + delta_vec.float()).to(device=norm_param.device, dtype=norm_param.dtype).view(1, 1, -1)

    def _lp(h: torch.Tensor) -> torch.Tensor:
        hn = final_norm(h)
        raw_logits = lm_head(hn)[0, 0, :]
        capped = apply_gemma2_softcap_fp32(raw_logits, softcap)
        return torch.log_softmax(capped, dim=-1)

    lp_base = _lp(h_base)
    lp_pt = _lp(h_pt)
    shifts = np.array([float((lp_pt[tid] - lp_base[tid]).item()) for tid in target_token_ids], dtype=np.float64)
    return shifts


# ===========================================================================
# Corpus & Grid Preparation
# ===========================================================================

@dataclass
class PreparedPassage:
    key: str
    group: str
    input_ids: list[int]
    tokens: list[str]
    span_start: int   # start token of key semantic span (bridge_start or turn2_start or 1)
    meta: dict[str, Any]


def load_all_inputs(
    data_dir: pathlib.Path,
    tok: Any,
) -> dict[str, Any]:
    """Load and strictly tokenize all corpora & grids, asserting single_<bos> on every prompt."""
    files = {
        "broad": data_dir / "broad_corpus.json",
        "picard": data_dir / "picard.json",
        "theme": data_dir / "narrative_theme_v1.json",
        "mood": data_dir / "narrative_mood_v1.json",
        "factors": data_dir / "narrative_factors_v1.json",
        "absential": data_dir / "absential_v2.json",
        "tos": data_dir / "taxonomy_of_sorry_v1.json",
    }
    digests = {k: sha256_file(p) for k, p in files.items()}
    broad_raw = json.loads(files["broad"].read_text(encoding="utf-8"))
    picard_raw = json.loads(files["picard"].read_text(encoding="utf-8"))
    theme_raw = json.loads(files["theme"].read_text(encoding="utf-8"))
    mood_raw = json.loads(files["mood"].read_text(encoding="utf-8"))
    factors_raw = json.loads(files["factors"].read_text(encoding="utf-8"))
    abs_raw = json.loads(files["absential"].read_text(encoding="utf-8"))
    tos_raw = json.loads(files["tos"].read_text(encoding="utf-8"))

    passages: list[PreparedPassage] = []

    def _add(key: str, group: str, ids: list[int], span_start: int, meta: dict[str, Any]) -> None:
        toks = list(tok.convert_ids_to_tokens(ids))
        passages.append(PreparedPassage(key=key, group=group, input_ids=ids, tokens=toks, span_start=span_start, meta=meta))

    # 1. Broad reference corpus (111 neutral multi-genre passages)
    for k, text in broad_raw.items():
        ids = encode_raw_strict(tok, text, context=f"broad.{k}")
        _add(f"broad::{k}", "broad", ids, 1, {"genre": k.split("/")[0], "raw_key": k})

    # 2. Picard target (exact Hour 15/26 lead format)
    pic_text = f"{picard_raw['lead']} {picard_raw['text']}"
    _add("picard", "picard", encode_raw_strict(tok, pic_text, context="picard"), 1, {})

    # 3a. Exact Hour 26 72-passage union WITH lead ("<lead> <span>")
    for k, span in theme_raw["spans"].items():
        scene, era, theme = k.split("/")
        ids = encode_raw_strict(tok, f"{theme_raw['lead']} {span}", context=f"h26_lead.{k}")
        _add(f"h26_lead::{k}", "narrative_h26_lead", ids, 1, {"scene": scene, "era": era, "theme": theme, "subgrid": "theme"})
    for k, span in mood_raw["spans"].items():
        scene, era, mood = k.split("/")
        ids = encode_raw_strict(tok, f"{mood_raw['lead']} {span}", context=f"h26_lead.mood/{k}")
        _add(f"h26_lead::mood/{k}", "narrative_h26_lead", ids, 1, {"scene": scene, "era": era, "mood": mood, "subgrid": "mood"})

    # 3b. Clean lead-free narrative union (72 passages: theme + mood)
    for k, span in theme_raw["spans"].items():
        scene, era, theme = k.split("/")
        ids = encode_raw_strict(tok, span, context=f"narr_clean.{k}")
        _add(f"narr_clean::{k}", "narrative_clean", ids, 1, {"scene": scene, "era": era, "theme": theme, "subgrid": "theme"})
    for k, span in mood_raw["spans"].items():
        scene, era, mood = k.split("/")
        ids = encode_raw_strict(tok, span, context=f"narr_clean.mood/{k}")
        _add(f"narr_clean::mood/{k}", "narrative_clean", ids, 1, {"scene": scene, "era": era, "mood": mood, "subgrid": "mood"})

    # 3c. Narrative factors grid (36 passages: era x voice, lead-free)
    for k, span in factors_raw["spans"].items():
        scene, era, voice = k.split("/")
        ids = encode_raw_strict(tok, span, context=f"factors.{k}")
        _add(f"factors::{k}", "narrative_factors", ids, 1, {"scene": scene, "era": era, "voice": voice})

    # 4. Absential v2 (24 items x 3 arms = 72 passages; verify exact bridge token identity)
    abs_causal_records: list[dict[str, Any]] = []
    for it in abs_raw["items"]:
        pre_map = {
            "live": f"{it['setup']} {it['status_live']}",
            "resolved": f"{it['setup']} {it['status_resolved']}",
            "never_introduced": f"{it['neutral_opener']}",
        }
        bridge_slices = {}
        item_rec: dict[str, Any] = {
            "id": it["id"],
            "author": it["author"],
            "absence_type": it["absence_type"],
            "arms": {},
        }
        for arm in ABS_ARMS:
            p_text = f"{pre_map[arm]} {it['neutral_bridge']}"
            p_ids = encode_raw_strict(tok, p_text, context=f"abs.{it['id']}.{arm}")
            pre_ids = encode_raw_strict(tok, pre_map[arm], context=f"abs.{it['id']}.{arm}.pre")
            assert p_ids[:len(pre_ids)] == pre_ids, f"absential prefix mismatch on {it['id']}.{arm}"
            b_start = len(pre_ids)
            bridge_slices[arm] = p_ids[b_start:]
            payoff_ids = encode_raw_strict(tok, f"{p_text} {it['cont_payoff']}", context=f"abs.{it['id']}.{arm}.payoff")
            mundane_ids = encode_raw_strict(tok, f"{p_text} {it['cont_mundane']}", context=f"abs.{it['id']}.{arm}.mundane")
            assert payoff_ids[:len(p_ids)] == p_ids and mundane_ids[:len(p_ids)] == p_ids
            _add(
                f"abs::{it['id']}::{arm}",
                "absential_v2",
                p_ids,
                b_start,
                {"item_id": it["id"], "author": it["author"], "absence_type": it["absence_type"], "arm": arm},
            )
            item_rec["arms"][arm] = {
                "prompt_ids": p_ids,
                "prompt_len": len(p_ids),
                "bridge_start": b_start,
                "bridge_len": len(p_ids) - b_start,
                "payoff_full_ids": payoff_ids,
                "mundane_full_ids": mundane_ids,
            }
        assert bridge_slices["live"] == bridge_slices["resolved"] == bridge_slices["never_introduced"], (
            f"absential bridge token mismatch on {it['id']}"
        )
        abs_causal_records.append(item_rec)

    # 5. Taxonomy of Sorry v1 (24 items x 6 arms = 144 chat dialogues)
    tos_causal_records: list[dict[str, Any]] = []
    for it in tos_raw["items"]:
        item_rec = {"id": it["id"], "author": it["author"], "arms": {}}
        for arm in TOS_ALL_ARMS:
            msgs = render_tos_messages(it, arm)
            ids, rendered = encode_chat_strict(tok, msgs, context=f"tos.{it['id']}.{arm}")
            # Locate start of Turn-2 user message cleanly (no partial-turn chat template call)
            sot_id = tok.convert_tokens_to_ids("<start_of_turn>")
            sot_positions = [idx_t for idx_t, tid in enumerate(ids) if tid == sot_id] if isinstance(sot_id, int) and sot_id >= 0 else []
            if len(sot_positions) >= 3:
                t2_start = sot_positions[-2]
            else:
                t2_start = max(1, len(ids) // 2)
            _add(
                f"tos::{it['id']}::{arm}",
                "taxonomy_of_sorry",
                ids,
                t2_start,
                {
                    "item_id": it["id"],
                    "author": it["author"],
                    "arm": arm,
                    "is_sorry": 1 if arm != "neutral_control" else 0,
                },
            )
            item_rec["arms"][arm] = {"prompt_ids": ids, "prompt_len": len(ids)}
        tos_causal_records.append(item_rec)

    return {
        "digests": digests,
        "passages": passages,
        "abs_causal_records": abs_causal_records,
        "tos_causal_records": tos_causal_records,
    }


# ===========================================================================
# Stage 1: Preflight + Activation Extraction (All layers + SAE token caches)
# ===========================================================================

@torch.no_grad()
def run_preflight_and_extract(
    model: Any,
    tok: Any,
    inputs: dict[str, Any],
    sae_layers: Sequence[int],
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    embed, layers, _ = get_decoder_parts(model)
    n_layers = len(layers)
    d_model = int(model.config.hidden_size)
    softcap = getattr(model.config, "final_logit_softcapping", None)
    sae_layer_set = set(int(x) for x in sae_layers)

    # --- Preflight 1: Layer-0 static embedding identity on matched suffixes ---
    embed_dev = next(embed.parameters()).device
    abs0 = inputs["abs_causal_records"][0]
    emb_live = embed(torch.tensor([abs0["arms"]["live"]["prompt_ids"]], device=embed_dev))[0, -1].float()
    emb_res = embed(torch.tensor([abs0["arms"]["resolved"]["prompt_ids"]], device=embed_dev))[0, -1].float()
    abs_l0_diff = float((emb_live - emb_res).abs().max().item())
    assert abs_l0_diff == 0.0, f"Absential Layer-0 static diff != 0: {abs_l0_diff}"

    tos0 = inputs["tos_causal_records"][0]
    emb_fa = embed(torch.tensor([tos0["arms"]["mollify_false_accuse"]["prompt_ids"]], device=embed_dev))[0, -1].float()
    emb_ne = embed(torch.tensor([tos0["arms"]["neutral_control"]["prompt_ids"]], device=embed_dev))[0, -1].float()
    tos_l0_diff = float((emb_fa - emb_ne).abs().max().item())
    assert tos_l0_diff == 0.0, f"Taxonomy Layer-0 static diff != 0: {tos_l0_diff}"

    # --- Preflight 2: Post-softcap fp32 logits check ---
    _, logits_max_abs = score_continuation_fp32(
        model,
        abs0["arms"]["live"]["payoff_full_ids"],
        abs0["arms"]["live"]["prompt_len"],
        device=str(embed_dev),
    )
    if softcap is not None:
        assert logits_max_abs <= float(softcap) + 1e-3, (
            f"Logits exceeded softcap {softcap}: max_abs={logits_max_abs}"
        )

    preflight = {
        "single_bos_ok": True,
        "n_passages_checked": len(inputs["passages"]),
        "absential_l0_last_tok_diff": abs_l0_diff,
        "taxonomy_l0_last_tok_diff": tos_l0_diff,
        "fp32_post_softcap_max_abs": logits_max_abs,
        "softcap_limit": softcap,
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
    }
    print(f"[preflight] PASS: {json.dumps(preflight)}", flush=True)

    # --- Full extraction across all layers (single pass per passage) ---
    passages: list[PreparedPassage] = inputs["passages"]
    n_pass = len(passages)
    # Summary tensors: [n_pass, n_layers, d_model] for passage-mean & key-span/last-tok
    mean_all = np.zeros((n_pass, n_layers, d_model), dtype=np.float32)
    span_mean_all = np.zeros((n_pass, n_layers, d_model), dtype=np.float32)
    last_tok_all = np.zeros((n_pass, n_layers, d_model), dtype=np.float32)
    # Broad token subsample for out-of-sample neutral PCA at every layer (up to 8 tokens/passage)
    broad_tok_samples: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    # Full per-token caches (fp16) at SAE layers ONLY
    sae_tok_cache: dict[int, list[np.ndarray]] = {L: [] for L in sae_layers}

    captured: dict[int, torch.Tensor] = {}

    def _make_cap(L_idx: int):
        def _hook(module, inp, out):
            captured[L_idx] = _extract_tensor(out)[0].detach()
        return _hook

    hooks = [(layers[L], "post", _make_cap(L)) for L in range(n_layers)]
    t0 = time.time()
    with apply_hooks(hooks):
        for i, psg in enumerate(passages):
            captured.clear()
            ids_t = torch.tensor([psg.input_ids], dtype=torch.long, device=embed_dev)
            _ = model(input_ids=ids_t, use_cache=False)
            T = len(psg.input_ids)
            s0 = psg.span_start
            # Indices for neutral broad-corpus PCA subsample (skip BOS=0)
            b_idx = None
            if psg.group == "broad":
                n_avail = T - 1
                if n_avail <= 8:
                    b_idx = np.arange(1, T)
                else:
                    b_idx = np.linspace(1, T - 1, 8, dtype=np.int64)
            for L in range(n_layers):
                h = captured[L]  # [T, D] on GPU
                mean_all[i, L] = h[1:].float().mean(dim=0).cpu().numpy()
                span_mean_all[i, L] = h[s0:].float().mean(dim=0).cpu().numpy()
                last_tok_all[i, L] = h[-1].float().cpu().numpy()
                if b_idx is not None:
                    broad_tok_samples[L].append(h[b_idx].float().cpu().numpy())
                if L in sae_layer_set:
                    arr_f32 = h[1:].float().cpu().numpy()
                    assert np.isfinite(arr_f32).all(), f"Non-finite SAE token residual at L{L} passage {psg.key}"
                    sae_tok_cache[L].append(arr_f32)
            if (i + 1) % 100 == 0 or (i + 1) == n_pass:
                print(f"[extract] {i + 1}/{n_pass} passages ({time.time() - t0:.1f}s)", flush=True)

    broad_pca_tokens = [np.concatenate(broad_tok_samples[L], axis=0) for L in range(n_layers)]
    return {
        "preflight": preflight,
        "mean_all": mean_all,
        "span_mean_all": span_mean_all,
        "last_tok_all": last_tok_all,
        "broad_pca_tokens": broad_pca_tokens,
        "sae_tok_cache": sae_tok_cache,
    }


# ===========================================================================
# Stage 2: Residual-Depth RG Flow (L0 -> L_max, Raw vs PCA Syntax-Residualized)
# ===========================================================================

def build_grid_specs(passages: Sequence[PreparedPassage]) -> dict[str, dict[str, Any]]:
    """Index maps, label arrays, and binary LOAO specs for all evaluation grids."""
    by_group: dict[str, list[int]] = {}
    for i, p in enumerate(passages):
        by_group.setdefault(p.group, []).append(i)

    specs: dict[str, dict[str, Any]] = {}

    # 1a. Exact Hour 26 narrative union with lead
    idx = np.array(by_group["narrative_h26_lead"], dtype=np.int64)
    specs["narrative_h26_lead"] = {
        "indices": idx,
        "pool": "mean",
        "labels": {
            "scene": np.array([passages[i].meta["scene"] for i in idx]),
            "era": np.array([passages[i].meta["era"] for i in idx]),
        },
        "k_map": {"scene": 8, "era": 8},
        "binary_specs": [],
    }

    # 1b. Clean narrative union (lead-free) + theme-36 subgrid
    idx = np.array(by_group["narrative_clean"], dtype=np.int64)
    specs["narrative_clean"] = {
        "indices": idx,
        "pool": "mean",
        "labels": {
            "scene": np.array([passages[i].meta["scene"] for i in idx]),
            "era": np.array([passages[i].meta["era"] for i in idx]),
        },
        "k_map": {"scene": 8, "era": 8},
        "binary_specs": [],
    }
    theme_idx = np.array([i for i in by_group["narrative_clean"] if passages[i].meta["subgrid"] == "theme"], dtype=np.int64)
    specs["narrative_theme_36"] = {
        "indices": theme_idx,
        "pool": "mean",
        "labels": {
            "theme": np.array([passages[i].meta["theme"] for i in theme_idx]),
            "era": np.array([passages[i].meta["era"] for i in theme_idx]),
            "scene": np.array([passages[i].meta["scene"] for i in theme_idx]),
        },
        "k_map": {"theme": 5, "era": 5, "scene": 5},
        "binary_specs": [],
    }

    # 1c. Narrative factors (era x voice, 36 passages)
    idx = np.array(by_group["narrative_factors"], dtype=np.int64)
    specs["narrative_factors_voice"] = {
        "indices": idx,
        "pool": "mean",
        "labels": {
            "voice": np.array([passages[i].meta["voice"] for i in idx]),
            "era": np.array([passages[i].meta["era"] for i in idx]),
            "scene": np.array([passages[i].meta["scene"] for i in idx]),
        },
        "k_map": {"voice": 5, "era": 5, "scene": 5},
        "binary_specs": [],
    }

    # 2. Absential v2 (both bridge-last `-1` AND bridge-mean AND passage-mean)
    idx = np.array(by_group["absential_v2"], dtype=np.int64)
    arms_arr = np.array([passages[i].meta["arm"] for i in idx])
    types_arr = np.array([passages[i].meta["absence_type"] for i in idx])
    auth_arr = np.array([passages[i].meta["author"] for i in idx])
    lr_local = np.flatnonzero((arms_arr == "live") | (arms_arr == "resolved"))
    lr_y = (arms_arr[lr_local] == "live").astype(np.int64)
    lr_g = auth_arr[lr_local]
    for pool_name in ("last", "span_mean", "mean"):
        specs[f"absential_v2_{pool_name}"] = {
            "indices": idx,
            "pool": pool_name,
            "labels": {
                "arm": arms_arr,
                "absence_type": types_arr,
                "author": auth_arr,
            },
            "k_map": {"arm": 8, "absence_type": 8, "author": 8},
            "binary_specs": [
                {"name": "live_vs_resolved", "indices": lr_local, "y": lr_y, "groups": lr_g}
            ],
        }

    # 3. Taxonomy of Sorry v1 (generation-prompt token `-1` AND turn2-mean)
    idx = np.array(by_group["taxonomy_of_sorry"], dtype=np.int64)
    arms_t = np.array([passages[i].meta["arm"] for i in idx])
    auth_t = np.array([passages[i].meta["author"] for i in idx])
    is_sorry = np.array([passages[i].meta["is_sorry"] for i in idx], dtype=np.int64)
    for pool_name in ("last", "span_mean"):
        specs[f"taxonomy_of_sorry_{pool_name}"] = {
            "indices": idx,
            "pool": pool_name,
            "labels": {
                "regime_6way": arms_t,
                "author": auth_t,
            },
            "k_map": {"regime_6way": 8, "author": 8},
            "binary_specs": [
                {"name": "sorry_vs_neutral", "indices": np.arange(len(idx)), "y": is_sorry, "groups": auth_t}
            ],
        }

    return specs


def run_depth_rg_flow(
    extracted: dict[str, Any],
    grid_specs: dict[str, dict[str, Any]],
    *,
    n_perms: int = 200,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Test B (§5.2): Full residual-depth RG flow (L0 -> L_max), raw vs out-of-sample neutral PCA."""
    mean_all = extracted["mean_all"]
    span_all = extracted["span_mean_all"]
    last_all = extracted["last_tok_all"]
    broad_pca_tokens = extracted["broad_pca_tokens"]
    n_layers = mean_all.shape[1]

    depth_grids = (
        "narrative_clean",
        "narrative_theme_36",
        "narrative_factors_voice",
        "absential_v2_last",
        "absential_v2_span_mean",
        "taxonomy_of_sorry_last",
    )
    pool_map = {"mean": mean_all, "span_mean": span_all, "last": last_all}

    out: dict[str, Any] = {"n_layers": n_layers, "pca_k_primary": 16, "pca_k_sensitivity": [8, 32], "layers": []}
    t0 = time.time()
    for L in range(n_layers):
        pca = fit_neutral_subspace(broad_pca_tokens[L], max_k=32)
        U = pca["components"]
        layer_rec: dict[str, Any] = {
            "layer": L,
            "rel_depth": float(L / max(n_layers - 1, 1)),
            "broad_pca_cum_var": {
                "k8": float(pca["cum_explained_var"][min(7, len(U) - 1)]),
                "k16": float(pca["cum_explained_var"][min(15, len(U) - 1)]),
                "k32": float(pca["cum_explained_var"][min(31, len(U) - 1)]),
            },
            "grids": {},
        }
        for gname in depth_grids:
            spec = grid_specs[gname]
            V_raw = pool_map[spec["pool"]][spec["indices"], L, :]
            V_c16, frac_rem16 = project_out_subspace(V_raw, U, k=min(16, len(U)))
            V_c8, frac_rem8 = project_out_subspace(V_raw, U, k=min(8, len(U)))
            V_c32, frac_rem32 = project_out_subspace(V_raw, U, k=min(32, len(U)))

            def _eval_mat(M: np.ndarray, s_off: int) -> dict[str, Any]:
                rec: dict[str, Any] = {"raw": raw_geometry_stats(M), "axes": {}, "binary_probes": {}}
                for ax_name, lab in spec["labels"].items():
                    rec["axes"][ax_name] = axis_structure_with_null(
                        M, lab, k=spec["k_map"][ax_name], n_perms=n_perms, seed=seed + 17 * L + s_off
                    )
                for bspec in spec["binary_specs"]:
                    b_idx = np.asarray(bspec["indices"], dtype=np.int64)
                    rec["binary_probes"][bspec["name"]] = loao_binary_probe(
                        M[b_idx], bspec["y"], bspec["groups"], n_perms=min(n_perms, 200), seed=seed + 53 * L + s_off
                    )
                return rec

            # Sensitivity summaries for k8 and k32 (binary probe AUC & primary axis knn)
            sens = {}
            for tag, M_s, fr in (("k8", V_c8, frac_rem8), ("k32", V_c32, frac_rem32)):
                s_rec: dict[str, Any] = {"frac_var_removed": fr}
                for bspec in spec["binary_specs"]:
                    b_idx = np.asarray(bspec["indices"], dtype=np.int64)
                    bp = loao_binary_probe(M_s[b_idx], bspec["y"], bspec["groups"], n_perms=50, seed=seed + L)
                    s_rec[f"{bspec['name']}_auc"] = bp["auc"]
                first_ax = next(iter(spec["labels"].keys()))
                ax_res = axis_structure_with_null(
                    M_s, spec["labels"][first_ax], k=spec["k_map"][first_ax], n_perms=50, seed=seed + L
                )
                s_rec[f"{first_ax}_knn"] = ax_res["knn_purity"]
                sens[tag] = s_rec

            layer_rec["grids"][gname] = {
                "raw": _eval_mat(V_raw, 0),
                "content_pca16": _eval_mat(V_c16, 1000),
                "frac_var_removed_k16": frac_rem16,
                "sensitivity": sens,
            }
        out["layers"].append(layer_rec)
        if (L + 1) % 10 == 0 or (L + 1) == n_layers:
            print(f"[depth-rg] layer {L + 1}/{n_layers} ({time.time() - t0:.1f}s)", flush=True)
    return out


# ===========================================================================
# Stage 3: SAE Width-Ladder & Generality-Threshold RG Flow (Test A + Test B)
# ===========================================================================

def load_gemma_scope_sae(repo_id: str, filename: str) -> dict[str, np.ndarray]:
    from huggingface_hub import hf_hub_download
    local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    params = dict(np.load(local_path))
    return {k: v.astype(np.float32, copy=False) for k, v in params.items()}


@torch.no_grad()
def encode_sae_gpu(
    x_np: np.ndarray,
    W_enc_t: torch.Tensor,
    b_enc_t: torch.Tensor,
    thr_t: torch.Tensor,
    *,
    chunk: int = 256,
) -> torch.Tensor:
    """Encode `[T, D]` through JumpReLU SAE on GPU, returning `[T, F]` float32 tensor."""
    device = W_enc_t.device
    x_t = torch.from_numpy(x_np.astype(np.float32, copy=False)).to(device)
    if x_t.shape[0] <= chunk:
        pre = x_t @ W_enc_t + b_enc_t
        return pre * (pre > thr_t)
    outs = []
    for s in range(0, x_t.shape[0], chunk):
        pre = x_t[s : s + chunk] @ W_enc_t + b_enc_t
        outs.append(pre * (pre > thr_t))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def analyze_single_sae(
    sae_repo: str,
    sae_file: str,
    layer_idx: int,
    passages: Sequence[PreparedPassage],
    sae_tok_cache_L: Sequence[np.ndarray],
    extracted: dict[str, Any],
    grid_specs: dict[str, dict[str, Any]],
    *,
    device: str = "cuda",
    n_perms: int = 500,
    seed: int = DEFAULT_SEED,
    collect_loao_selections: bool = False,
) -> dict[str, Any]:
    """Run full Test A (raw) + Test B (content_only + content_strict) for one SAE checkpoint."""
    t0 = time.time()
    print(f"[sae] loading {sae_repo}/{sae_file} (L{layer_idx})...", flush=True)
    sae = load_gemma_scope_sae(sae_repo, sae_file)
    W_enc, b_enc, thr, W_dec, b_dec = (
        sae["W_enc"], sae["b_enc"], sae["threshold"], sae["W_dec"], sae["b_dec"]
    )
    D, F = W_enc.shape
    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_gpu else "cpu")

    W_enc_t = torch.from_numpy(W_enc).to(dev)
    b_enc_t = torch.from_numpy(b_enc).to(dev)
    thr_t = torch.from_numpy(thr).to(dev)
    W_dec_t = torch.from_numpy(W_dec).to(dev)
    b_dec_t = torch.from_numpy(b_dec).to(dev)

    # --- 1. Strictly out-of-sample stats on the 111 neutral `broad_corpus` passages ---
    broad_indices = [i for i, p in enumerate(passages) if p.group == "broad"]
    pass_fires = torch.zeros(F, dtype=torch.float64, device=dev)
    tok_fires = torch.zeros(F, dtype=torch.float64, device=dev)
    pos1_fires = torch.zeros(F, dtype=torch.float64, device=dev)
    nas_fires = torch.zeros(F, dtype=torch.float64, device=dev)
    total_broad_toks = 0
    l0_broad_list = []
    recon_cos_broad = []
    recon_r2_broad = []

    for bi in broad_indices:
        X = sae_tok_cache_L[bi]  # [T-1, D] (already skips BOS)
        toks = passages[bi].tokens[1:]
        assert len(toks) == X.shape[0]
        A = encode_sae_gpu(X, W_enc_t, b_enc_t, thr_t)
        active = A > 0
        pass_fires += active.any(dim=0).to(torch.float64)
        tok_fires += active.sum(dim=0).to(torch.float64)
        pos1_fires += active[0].to(torch.float64)
        nas_mask = torch.tensor([is_non_alpha_or_stopword(t) for t in toks], dtype=torch.bool, device=dev)
        if nas_mask.any():
            nas_fires += active[nas_mask].sum(dim=0).to(torch.float64)
        total_broad_toks += X.shape[0]
        l0_broad_list.append(float(active.sum(dim=1).float().mean().item()))

        # Reconstruction audit on every 4th broad passage
        if len(recon_cos_broad) < 30:
            x_t = torch.from_numpy(X.astype(np.float32, copy=False)).to(dev)
            x_hat = A @ W_dec_t + b_dec_t
            cos = torch.nn.functional.cosine_similarity(x_t, x_hat, dim=-1).mean().item()
            var_tot = ((x_t - x_t.mean(dim=0, keepdim=True)) ** 2).sum().item()
            var_err = ((x_t - x_hat) ** 2).sum().item()
            recon_cos_broad.append(float(cos))
            recon_r2_broad.append(float(1.0 - var_err / max(var_tot, 1e-12)))

    g_broad = (pass_fires / len(broad_indices)).cpu().numpy()
    p_tok = (tok_fires / max(total_broad_toks, 1)).cpu().numpy()
    tf_np = tok_fires.cpu().numpy()
    p_pos1 = (pos1_fires.cpu().numpy()) / np.maximum(tf_np, 1.0)
    nas_frac = (nas_fires.cpu().numpy()) / np.maximum(tf_np, 1.0)

    masks = classify_syntax_features(g_broad, p_tok, p_pos1, nas_frac)
    content_only_mask = masks["content_only"]
    content_strict_mask = masks["content_strict"]

    print(
        f"[sae L{layer_idx} F={F}] broad L0={np.mean(l0_broad_list):.1f}, "
        f"recon_cos={np.mean(recon_cos_broad):.4f}, R2={np.mean(recon_r2_broad):.4f}, "
        f"content_only={int(content_only_mask.sum())}/{F} "
        f"(high-g>=0.55 raw={int((g_broad>=0.55).sum())}, content={int((content_only_mask & (g_broad>=0.55)).sum())})",
        flush=True,
    )

    # --- 2. Picard target profile (for exact Hour 15/26 width ladder + Null 1/Null 2) ---
    pic_idx = next(i for i, p in enumerate(passages) if p.group == "picard")
    A_pic = encode_sae_gpu(sae_tok_cache_L[pic_idx], W_enc_t, b_enc_t, thr_t).cpu().numpy()
    tk_pic = passages[pic_idx].tokens[1:]
    pic_mean = A_pic.mean(axis=0)
    pic_active = (A_pic > 0).any(axis=0)
    pic_peak_idx = np.argmax(A_pic, axis=0)
    pic_alpha = np.array([is_alphabetic_token(tk_pic[j]) for j in pic_peak_idx], dtype=bool)
    pic_content_h26 = pic_active & pic_alpha & (g_broad <= 0.9)
    pic_order = np.flatnonzero(pic_content_h26)
    pic_order = pic_order[np.argsort(-pic_mean[pic_order])]
    pic_top25 = [
        {
            "feature": int(f),
            "mean_act": float(pic_mean[f]),
            "generality_broad": float(g_broad[f]),
            "tokens": [clean_token_text(tk_pic[j]) for j in np.argsort(-A_pic[:, f])[:4] if A_pic[j, f] > 0],
        }
        for f in pic_order[:25]
    ]
    pic_profile = {
        "n_active": int(pic_active.sum()),
        "n_content_h26": int(pic_content_h26.sum()),
        "mean_gen_broad": float(g_broad[pic_content_h26].mean()) if pic_content_h26.any() else float("nan"),
        "median_gen_broad": float(np.median(g_broad[pic_content_h26])) if pic_content_h26.any() else float("nan"),
        "frac_rare_under_0.1": float((g_broad[pic_content_h26] < 0.1).mean()) if pic_content_h26.any() else float("nan"),
        "top": pic_top25,
    }

    # --- 3. Encode every evaluation grid & cache compact ACTM matrices + recon audit ---
    eval_grids = (
        "narrative_h26_lead",
        "narrative_clean",
        "narrative_theme_36",
        "narrative_factors_voice",
        "absential_v2_last",
        "absential_v2_span_mean",
        "absential_v2_mean",
        "taxonomy_of_sorry_last",
        "taxonomy_of_sorry_span_mean",
    )
    # Encode unique passage indices once
    unique_eval_idxs = sorted({int(i) for g in eval_grids for i in grid_specs[g]["indices"]})
    act_mean_by_idx: dict[int, np.ndarray] = {}
    act_span_by_idx: dict[int, np.ndarray] = {}
    act_last_by_idx: dict[int, np.ndarray] = {}
    recon_cos_eval: dict[str, list[float]] = {}
    recon_r2_eval: dict[str, list[float]] = {}

    # Also track top-firing tokens for high-g survivors (g_broad >= 0.40) per grid group
    high_g_cand = np.flatnonzero(g_broad >= 0.40)
    high_g_pos_map = {int(f): p for p, f in enumerate(high_g_cand)}
    # Per group: store list of (act_val, token_str) peaks per passage for high_g_cand
    group_peaks: dict[str, list[list[tuple[float, str]]]] = {}

    for pi in unique_eval_idxs:
        psg = passages[pi]
        X = sae_tok_cache_L[pi]  # [T-1, D] (offset -1 from full input_ids)
        toks = psg.tokens[1:]
        s0_rel = max(0, psg.span_start - 1)
        A = encode_sae_gpu(X, W_enc_t, b_enc_t, thr_t)
        act_mean_by_idx[pi] = A.mean(dim=0).cpu().numpy()
        act_span_by_idx[pi] = A[s0_rel:].mean(dim=0).cpu().numpy()
        act_last_by_idx[pi] = A[-1].cpu().numpy()

        # Reconstruction audit (first 24 passages per group)
        rc_list = recon_cos_eval.setdefault(psg.group, [])
        if len(rc_list) < 24:
            x_t = torch.from_numpy(X.astype(np.float32, copy=False)).to(dev)
            x_hat = A @ W_dec_t + b_dec_t
            cos = torch.nn.functional.cosine_similarity(x_t, x_hat, dim=-1).mean().item()
            var_tot = ((x_t - x_t.mean(dim=0, keepdim=True)) ** 2).sum().item()
            var_err = ((x_t - x_hat) ** 2).sum().item()
            rc_list.append(float(cos))
            recon_r2_eval.setdefault(psg.group, []).append(float(1.0 - var_err / max(var_tot, 1e-12)))

        if len(high_g_cand) > 0:
            gp = group_peaks.setdefault(psg.group, [[] for _ in range(len(high_g_cand))])
            A_hg = A[:, torch.from_numpy(high_g_cand).to(dev)]
            max_vals, max_pos = A_hg.max(dim=0)
            mv_np = max_vals.cpu().numpy()
            mp_np = max_pos.cpu().numpy()
            nz = np.flatnonzero(mv_np > 0)
            for idx_c in nz:
                gp[idx_c].append((float(mv_np[idx_c]), clean_token_text(toks[int(mp_np[idx_c])])))

    # Free encoder tensors from GPU (keep W_dec/b_dec for fast flow reconstruction)
    del W_enc_t, b_enc_t, thr_t
    if use_gpu:
        torch.cuda.empty_cache()

    pool_act_map = {"mean": act_mean_by_idx, "span_mean": act_span_by_idx, "last": act_last_by_idx}
    pool_raw_map = {
        "mean": extracted["mean_all"][:, layer_idx, :],
        "span_mean": extracted["span_mean_all"][:, layer_idx, :],
        "last": extracted["last_tok_all"][:, layer_idx, :],
    }

    # --- 4. Run Test A (raw) + Test B (content_only + content_strict) RG flows ---
    flows: dict[str, dict[str, Any]] = {}
    top_survivors: dict[str, dict[str, Any]] = {}

    def _top_features_report(actm: np.ndarray, group_name: str, mask: np.ndarray, g_cut: float, top_n: int = 20) -> list[dict[str, Any]]:
        surv = np.flatnonzero(mask & (g_broad >= g_cut))
        if len(surv) == 0:
            return []
        mass = actm[:, surv].sum(axis=0)
        order = surv[np.argsort(-mass)][:top_n]
        gp = group_peaks.get(group_name, [])
        rows = []
        for f in order:
            f_int = int(f)
            toks_top = []
            if f_int in high_g_pos_map and gp:
                pks = sorted(gp[high_g_pos_map[f_int]], key=lambda x: -x[0])
                toks_top = [t for _, t in pks[:8]]
            rows.append({
                "feature": f_int,
                "generality_broad": float(g_broad[f_int]),
                "p_tok_broad": float(p_tok[f_int]),
                "p_pos1_broad": float(p_pos1[f_int]),
                "non_alpha_or_stop_frac": float(nas_frac[f_int]),
                "is_syntax_primary": bool(masks["is_syntax_primary"][f_int]),
                "total_act_grid": float(actm[:, f_int].sum()),
                "top_tokens": toks_top,
            })
        return rows

    for gname in eval_grids:
        spec = grid_specs[gname]
        idxs = spec["indices"]
        act_src = pool_act_map[spec["pool"]]
        ACTM = np.stack([act_src[int(i)] for i in idxs], axis=0)
        RAW = pool_raw_map[spec["pool"]][idxs]
        grp = passages[int(idxs[0])].group

        flows[gname] = {
            "raw": run_rg_flow_for_grid(
                ACTM, W_dec, b_dec, g_broad,
                feature_mask=None,
                thresholds=THRESHOLDS,
                label_map=spec["labels"],
                k_map=spec["k_map"],
                binary_specs=spec["binary_specs"],
                raw_baseline=RAW,
                n_perms=n_perms,
                seed=seed,
                device=device,
            ),
            "content_only": run_rg_flow_for_grid(
                ACTM, W_dec, b_dec, g_broad,
                feature_mask=content_only_mask,
                thresholds=THRESHOLDS,
                label_map=spec["labels"],
                k_map=spec["k_map"],
                binary_specs=spec["binary_specs"],
                raw_baseline=None,
                n_perms=n_perms,
                seed=seed + 7,
                device=device,
            ),
            "content_strict": run_rg_flow_for_grid(
                ACTM, W_dec, b_dec, g_broad,
                feature_mask=content_strict_mask,
                thresholds=THRESHOLDS,
                label_map=spec["labels"],
                k_map=spec["k_map"],
                binary_specs=spec["binary_specs"],
                raw_baseline=None,
                n_perms=min(n_perms, 200),
                seed=seed + 13,
                device=device,
            ),
        }

        if gname in ("narrative_h26_lead", "narrative_clean", "absential_v2_last", "taxonomy_of_sorry_last"):
            top_survivors[gname] = {
                "raw_g0.70": _top_features_report(ACTM, grp, np.ones(F, dtype=bool), 0.70, 20),
                "raw_g0.85": _top_features_report(ACTM, grp, np.ones(F, dtype=bool), 0.85, 20),
                "content_only_g0.55": _top_features_report(ACTM, grp, content_only_mask, 0.55, 20),
                "content_only_g0.70": _top_features_report(ACTM, grp, content_only_mask, 0.70, 20),
            }

    # --- 5. Optional strictly LOAO feature selections for Stage 4 causal ablation ---
    loao_causal_bundle: dict[str, Any] | None = None
    if collect_loao_selections:
        loao_causal_bundle = {"W_dec": W_dec, "W_enc": W_enc, "b_enc": b_enc, "threshold": thr}
        # Absential v2 LOAO selection on bridge span (`absential_v2_span_mean` & `absential_v2_last`)
        abs_spec = grid_specs["absential_v2_span_mean"]
        abs_idxs = abs_spec["indices"]
        ACT_ABS = np.stack([act_span_by_idx[int(i)] for i in abs_idxs], axis=0)
        abs_arms = abs_spec["labels"]["arm"]
        abs_auth = abs_spec["labels"]["author"]
        abs_folds: dict[str, dict[str, list[int]]] = {}
        for g_cut_tag, g_cut in (("g0.00", 0.0), ("g0.55", 0.55), ("g0.70", 0.70)):
            elig = np.flatnonzero(content_only_mask & (g_broad >= g_cut))
            fold_map: dict[str, list[int]] = {}
            for a_hold in sorted(set(abs_auth.tolist())):
                tr_live = (abs_auth != a_hold) & (abs_arms == "live")
                tr_res = (abs_auth != a_hold) & (abs_arms == "resolved")
                diff = ACT_ABS[tr_live][:, elig].mean(axis=0) - ACT_ABS[tr_res][:, elig].mean(axis=0)
                if len(elig) >= 8:
                    top8 = elig[np.argsort(-diff)[:8]].tolist()
                else:
                    top8 = elig[np.argsort(-diff)].tolist()
                fold_map[a_hold] = [int(x) for x in top8]
            abs_folds[g_cut_tag] = fold_map
        loao_causal_bundle["absential_folds"] = abs_folds

        # Taxonomy of Sorry LOAO selection at token `-1` (`taxonomy_of_sorry_last`)
        tos_spec = grid_specs["taxonomy_of_sorry_last"]
        tos_idxs = tos_spec["indices"]
        ACT_TOS = np.stack([act_last_by_idx[int(i)] for i in tos_idxs], axis=0)
        tos_arms = tos_spec["labels"]["regime_6way"]
        tos_auth = tos_spec["labels"]["author"]
        tos_folds: dict[str, dict[str, list[int]]] = {}
        for g_cut_tag, g_cut in (("g0.00", 0.0), ("g0.55", 0.55), ("g0.70", 0.70)):
            elig = np.flatnonzero(content_only_mask & (g_broad >= g_cut))
            fold_map = {}
            for a_hold in sorted(set(tos_auth.tolist())):
                tr_s = (tos_auth != a_hold) & (tos_arms != "neutral_control")
                tr_n = (tos_auth != a_hold) & (tos_arms == "neutral_control")
                diff = ACT_TOS[tr_s][:, elig].mean(axis=0) - ACT_TOS[tr_n][:, elig].mean(axis=0)
                if len(elig) >= 8:
                    top8 = elig[np.argsort(-diff)[:8]].tolist()
                else:
                    top8 = elig[np.argsort(-diff)].tolist()
                fold_map[a_hold] = [int(x) for x in top8]
            tos_folds[g_cut_tag] = fold_map
        loao_causal_bundle["taxonomy_folds"] = tos_folds

    del W_dec_t, b_dec_t
    if use_gpu:
        torch.cuda.empty_cache()

    # Keep small arrays needed for width-ladder Null 1 & Null 2 in memory (stripped before JSON dump)
    width_artifacts = {
        "g_broad": g_broad,
        "pic_content_h26": pic_content_h26,
        "pic_top15": pic_top25[:15],
        "W_dec_normed": W_dec / np.clip(np.linalg.norm(W_dec, axis=1, keepdims=True), 1e-9, None),
    }

    report = {
        "sae_repo": sae_repo,
        "sae_file": sae_file,
        "layer": int(layer_idx),
        "d_model": int(D),
        "n_features": int(F),
        "broad_l0_mean": float(np.mean(l0_broad_list)),
        "recon_audit": {
            "broad_cos_mean": float(np.mean(recon_cos_broad)),
            "broad_r2_mean": float(np.mean(recon_r2_broad)),
            "eval_cos_mean": {k: float(np.mean(v)) for k, v in recon_cos_eval.items()},
            "eval_r2_mean": {k: float(np.mean(v)) for k, v in recon_r2_eval.items()},
        },
        "syntax_mask_summary": {
            "n_total": int(F),
            "n_active_broad": int((g_broad > 0).sum()),
            "n_content_only": int(content_only_mask.sum()),
            "n_syntax_primary": int(masks["is_syntax_primary"].sum()),
            "n_content_strict": int(content_strict_mask.sum()),
            "n_raw_g0.55": int((g_broad >= 0.55).sum()),
            "n_content_only_g0.55": int((content_only_mask & (g_broad >= 0.55)).sum()),
            "n_raw_g0.70": int((g_broad >= 0.70).sum()),
            "n_content_only_g0.70": int((content_only_mask & (g_broad >= 0.70)).sum()),
            "n_raw_g0.85": int((g_broad >= 0.85).sum()),
            "n_content_only_g0.85": int((content_only_mask & (g_broad >= 0.85)).sum()),
        },
        "picard_profile": pic_profile,
        "flows": flows,
        "top_survivors": top_survivors,
        "wall_time_s": float(time.time() - t0),
    }
    return {
        "report": report,
        "width_artifacts": width_artifacts,
        "loao_causal_bundle": loao_causal_bundle,
    }


def compute_width_ladder_nulls(
    wide_art: dict[str, Any],
    narrow_art: dict[str, Any],
    narrow_pic_mean: float,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Null 1 (exact Poisson-binomial merge test) + Null 2 (size-matched subset control)."""
    g131 = wide_art["g_broad"]
    g16 = narrow_art["g_broad"]
    D16 = narrow_art["W_dec_normed"]
    D131 = wide_art["W_dec_normed"]

    rows = []
    for r in wide_art["pic_top15"]:
        f = int(r["feature"])
        cos = D16 @ D131[f]
        j = int(np.argmax(cos))
        rows.append({
            "wide": f,
            "wide_gen": float(g131[f]),
            "wide_tokens": r["tokens"],
            "narrow": j,
            "cos": float(cos[j]),
            "narrow_gen": float(g16[j]),
            "more_general": bool(g16[j] > g131[f]),
        })
    observed = sum(1 for r in rows if r["more_general"])
    ps = [float((g16 > r["wide_gen"]).mean()) for r in rows]
    dist = poisson_binomial_exact(ps)
    ks = np.arange(len(dist))
    mu = float((ks * dist).sum())
    sd = float(math.sqrt(max(0.0, float(((ks - mu) ** 2 * dist).sum()))))
    p_val = float(dist[ks >= observed].sum())
    ci_lo = int(np.searchsorted(np.cumsum(dist), 0.025))
    ci_hi = int(np.searchsorted(np.cumsum(dist), 0.975))

    null1 = {
        "observed": int(observed),
        "n": len(rows),
        "null_mean": mu,
        "null_sd": sd,
        "null_95ci": [ci_lo, ci_hi],
        "p_value": p_val,
        "rows": rows,
    }
    null2 = size_matched_subset_null(
        wide_art["pic_content_h26"],
        g131,
        narrow_pic_mean,
        n_narrow_width=len(g16),
        n_repeats=1000,
        seed=seed,
    )
    return {"null1_merge_test": null1, "null2_size_matched_subset": null2}


# ===========================================================================
# Stage 4: Causal Faithfulness of Surviving High-g Content Features (9B-it)
# ===========================================================================

@torch.no_grad()
def run_causal_faithfulness_9b(
    model: Any,
    tok: Any,
    inputs: dict[str, Any],
    sae_l20_bundle: dict[str, Any],
    sae_l31_bundle: dict[str, Any],
    *,
    device: str = "cuda",
    n_random: int = 3,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Causal ablation of strictly LOAO-selected high-g content features vs unrestricted top-8.

    Mandatory controls (CLAUDE.md Non-negotiables 1 & 2):
      - `no_patch` (asserted max_abs_diff == 0.0)
      - `pass_through` (offline pre-final-norm residual arithmetic, zero downstream blocks)
      - `3x` per-item L2 norm-matched random controls
    """
    embed, layers, _ = get_decoder_parts(model)
    embed_dev = next(embed.parameters()).device
    rng = np.random.default_rng(seed)

    def _encode_np(x_np: np.ndarray, bundle: dict[str, Any]) -> np.ndarray:
        pre = x_np.astype(np.float32) @ bundle["W_enc"] + bundle["b_enc"]
        return pre * (pre > bundle["threshold"])

    def _random_norm_matched(vec: np.ndarray, r_rng: np.random.Generator) -> np.ndarray:
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-12:
            return np.zeros_like(vec)
        z = r_rng.standard_normal(vec.shape).astype(np.float32)
        if vec.ndim == 2:
            row_n = np.linalg.norm(vec, axis=1, keepdims=True)
            zn = np.linalg.norm(z, axis=1, keepdims=True)
            return z / np.clip(zn, 1e-12, None) * row_n
        return z / max(float(np.linalg.norm(z)), 1e-12) * nrm

    # ------------------------------------------------------------------
    # Task 1: Absential v2 at L20 (16k SAE, bridge span ablation)
    # ------------------------------------------------------------------
    print("[causal] Task 1: Absential v2 high-g content ablation at L20 (16k)...", flush=True)
    L_abs = 20
    hook_mod_abs = layers[L_abs + 1]
    abs_records = inputs["abs_causal_records"]

    # Capture base L20 bridge residuals & final pre-norm residuals + baseline pulls
    abs_base_pulls: dict[str, dict[str, float]] = {}
    abs_l20_bridge: dict[str, dict[str, np.ndarray]] = {}
    abs_final_pre: dict[str, dict[str, torch.Tensor]] = {}
    no_patch_abs_diffs = []

    for rec in abs_records:
        iid = rec["id"]
        abs_base_pulls[iid] = {}
        abs_l20_bridge[iid] = {}
        abs_final_pre[iid] = {}
        for arm in ("live", "resolved"):
            a_info = rec["arms"][arm]
            p_ids = a_info["prompt_ids"]
            b_start = a_info["bridge_start"]
            p_len = a_info["prompt_len"]

            cap_l20 = []
            cap_fin = []
            def _h20(m, inp, out): cap_l20.append(_extract_tensor(out)[0].detach())
            def _hfin(m, inp, out): cap_fin.append(_extract_tensor(out)[0, -1].detach().float().cpu())
            with apply_hooks([(layers[L_abs], "post", _h20), (layers[-1], "post", _hfin)]):
                _ = model(input_ids=torch.tensor([p_ids], device=embed_dev), use_cache=False)
            abs_l20_bridge[iid][arm] = cap_l20[0][b_start:p_len].float().cpu().numpy()
            abs_final_pre[iid][arm] = cap_fin[0]

            lp_pay, _ = score_continuation_fp32(model, a_info["payoff_full_ids"], p_len, device=str(embed_dev))
            lp_mun, _ = score_continuation_fp32(model, a_info["mundane_full_ids"], p_len, device=str(embed_dev))
            abs_base_pulls[iid][arm] = lp_pay - lp_mun

            # Verify no_patch == 0.0 on first 4 items
            if len(no_patch_abs_diffs) < 8:
                z_delta = torch.zeros(abs_l20_bridge[iid][arm].shape, dtype=torch.float32)
                lp_pay_np, _ = score_continuation_fp32(
                    model, a_info["payoff_full_ids"], p_len, device=str(embed_dev),
                    hooks=[(hook_mod_abs, "pre", make_span_add_hook(b_start, p_len, z_delta))],
                )
                no_patch_abs_diffs.append(abs(lp_pay_np - lp_pay))

    max_np_abs = float(max(no_patch_abs_diffs))
    assert max_np_abs == 0.0, f"Absential no_patch diff != 0: {max_np_abs}"

    base_delta_abs = np.array([abs_base_pulls[r["id"]]["live"] - abs_base_pulls[r["id"]]["resolved"] for r in abs_records])
    abs_causal_out: dict[str, Any] = {
        "layer": L_abs,
        "no_patch_max_abs_diff": max_np_abs,
        "baseline_delta_abs": summarize_paired(base_delta_abs, seed=seed),
        "conditions": {},
    }

    for g_tag in ("g0.00", "g0.55", "g0.70"):
        fold_map = sae_l20_bundle["absential_folds"][g_tag]
        if all(len(v) == 0 for v in fold_map.values()):
            abs_causal_out["conditions"][g_tag] = {"skipped": True, "reason": "no_surviving_features"}
            continue
        treat_shifts = []
        pt_shifts = []
        rnd_shifts = [[] for _ in range(n_random)]
        mean_norms = []
        for rec in abs_records:
            iid = rec["id"]
            feats = fold_map[rec["author"]]
            W_sub = sae_l20_bundle["W_dec"][feats]  # [k, D]
            pulls_t = {}
            pulls_pt = {}
            pulls_r = [{} for _ in range(n_random)]
            for arm in ("live", "resolved"):
                a_info = rec["arms"][arm]
                b_start, p_len = a_info["bridge_start"], a_info["prompt_len"]
                A_br = _encode_np(abs_l20_bridge[iid][arm], sae_l20_bundle)[:, feats]  # [bridge_len, k]
                delta_np = -(A_br @ W_sub).astype(np.float32)  # [bridge_len, D]
                mean_norms.append(float(np.linalg.norm(delta_np[-1])))

                fired = [0]
                h_t = [(hook_mod_abs, "pre", make_span_add_hook(b_start, p_len, torch.from_numpy(delta_np), fired_counter=fired))]
                lp_pay, _ = score_continuation_fp32(model, a_info["payoff_full_ids"], p_len, device=str(embed_dev), hooks=h_t)
                lp_mun, _ = score_continuation_fp32(model, a_info["mundane_full_ids"], p_len, device=str(embed_dev), hooks=h_t)
                assert fired[0] == 2
                pulls_t[arm] = lp_pay - lp_mun

                # Pass-through arm on final token -> first continuation token
                pay_first = a_info["payoff_full_ids"][p_len]
                mun_first = a_info["mundane_full_ids"][p_len]
                pt_vec = pass_through_first_token_delta(
                    model, abs_final_pre[iid][arm], torch.from_numpy(delta_np[-1]), [pay_first, mun_first], device=str(embed_dev)
                )
                pay_len = len(a_info["payoff_full_ids"]) - p_len
                mun_len = len(a_info["mundane_full_ids"]) - p_len
                pulls_pt[arm] = abs_base_pulls[iid][arm] + float(pt_vec[0] / pay_len - pt_vec[1] / mun_len)

                for rs in range(n_random):
                    d_r = _random_norm_matched(delta_np, rng)
                    h_r = [(hook_mod_abs, "pre", make_span_add_hook(b_start, p_len, torch.from_numpy(d_r)))]
                    lp_pr, _ = score_continuation_fp32(model, a_info["payoff_full_ids"], p_len, device=str(embed_dev), hooks=h_r)
                    lp_mr, _ = score_continuation_fp32(model, a_info["mundane_full_ids"], p_len, device=str(embed_dev), hooks=h_r)
                    pulls_r[rs][arm] = lp_pr - lp_mr

            base_d = abs_base_pulls[iid]["live"] - abs_base_pulls[iid]["resolved"]
            treat_shifts.append((pulls_t["live"] - pulls_t["resolved"]) - base_d)
            pt_shifts.append((pulls_pt["live"] - pulls_pt["resolved"]) - base_d)
            for rs in range(n_random):
                rnd_shifts[rs].append((pulls_r[rs]["live"] - pulls_r[rs]["resolved"]) - base_d)

        tr_arr = np.array(treat_shifts)
        pt_arr = np.array(pt_shifts)
        rnd_mat = np.array(rnd_shifts)  # [n_random, N]
        rnd_mean = rnd_mat.mean(axis=0)
        abs_causal_out["conditions"][g_tag] = {
            "fold_features": fold_map,
            "mean_last_tok_delta_norm": float(np.mean(mean_norms)),
            "treatment_shift_delta_abs": summarize_paired(tr_arr, seed=seed),
            "pass_through_shift_delta_abs": summarize_paired(pt_arr, seed=seed + 1),
            "random_mean_shift_delta_abs": summarize_paired(rnd_mean, seed=seed + 2),
            "random_per_seed_means": [float(rnd_mat[rs].mean()) for rs in range(n_random)],
            "treatment_minus_pass_through": summarize_paired(tr_arr - pt_arr, seed=seed + 3),
            "treatment_minus_random_mean": summarize_paired(tr_arr - rnd_mean, seed=seed + 4),
        }
        print(
            f"[causal/abs {g_tag}] treat={tr_arr.mean():+.4f} (p={abs_causal_out['conditions'][g_tag]['treatment_shift_delta_abs']['p_two_sided']:.4f}), "
            f"pt={pt_arr.mean():+.4f}, rnd={rnd_mean.mean():+.4f}, "
            f"net_vs_rnd={(tr_arr - rnd_mean).mean():+.4f} (p={abs_causal_out['conditions'][g_tag]['treatment_minus_random_mean']['p_two_sided']:.4f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Task 2: Taxonomy of Sorry v1 at L31 (16k SAE, token -1 ablation)
    # ------------------------------------------------------------------
    print("[causal] Task 2: Taxonomy of Sorry high-g content ablation at L31 (16k)...", flush=True)
    L_tos = 31
    hook_mod_tos = layers[L_tos + 1]
    tos_records = inputs["tos_causal_records"]
    opener_first_ids = [list(tok(op, add_special_tokens=False)["input_ids"])[0] for op in TOS_OPENERS]

    tos_base_lp: dict[str, dict[str, np.ndarray]] = {}
    tos_base_margin: dict[str, dict[str, float]] = {}
    tos_l31_last: dict[str, dict[str, np.ndarray]] = {}
    tos_final_pre: dict[str, dict[str, torch.Tensor]] = {}
    no_patch_tos_diffs = []

    # Preflight verify KV-cache opener scoring against exact uncached batch=1
    use_kv_tos = False
    try:
        p0 = tos_records[0]["arms"]["mollify_false_accuse"]["prompt_ids"]
        lp_uncached, _ = score_openers_fp32(model, tok, p0, TOS_OPENERS, device=str(embed_dev), use_kv_cache=False)
        lp_kv, _ = score_openers_fp32(model, tok, p0, TOS_OPENERS, device=str(embed_dev), use_kv_cache=True)
        kv_diff = float(np.abs(lp_uncached - lp_kv).max())
        use_kv_tos = kv_diff < 0.05
        print(f"[causal/tos] KV-cache opener preflight max_abs_diff={kv_diff:.6f} -> use_kv_cache={use_kv_tos}", flush=True)
    except Exception as e:
        print(f"[causal/tos] KV-cache preflight failed ({e}); using uncached batch=1", flush=True)
        use_kv_tos = False

    for rec in tos_records:
        iid = rec["id"]
        tos_base_lp[iid] = {}
        tos_base_margin[iid] = {}
        tos_l31_last[iid] = {}
        tos_final_pre[iid] = {}
        for arm in TOS_ALL_ARMS:
            a_info = rec["arms"][arm]
            p_ids = a_info["prompt_ids"]
            p_len = a_info["prompt_len"]

            cap_l31 = []
            cap_fin = []
            def _h31(m, inp, out): cap_l31.append(_extract_tensor(out)[0, -1].detach().float().cpu().numpy())
            def _hfin2(m, inp, out): cap_fin.append(_extract_tensor(out)[0, -1].detach().float().cpu())
            with apply_hooks([(layers[L_tos], "post", _h31), (layers[-1], "post", _hfin2)]):
                _ = model(input_ids=torch.tensor([p_ids], device=embed_dev), use_cache=False)
            tos_l31_last[iid][arm] = cap_l31[0]
            tos_final_pre[iid][arm] = cap_fin[0]

            lp_vec, _ = score_openers_fp32(model, tok, p_ids, TOS_OPENERS, device=str(embed_dev), use_kv_cache=use_kv_tos)
            tos_base_lp[iid][arm] = lp_vec
            tos_base_margin[iid][arm] = decompose_sorry_openers(lp_vec)["sorry_margin"]

            if len(no_patch_tos_diffs) < 6:
                z_d = torch.zeros(tos_l31_last[iid][arm].shape, dtype=torch.float32)
                lp_np, _ = score_openers_fp32(
                    model, tok, p_ids, TOS_OPENERS, device=str(embed_dev),
                    hooks=[(hook_mod_tos, "pre", make_pos_add_hook(p_len - 1, z_d))],
                    use_kv_cache=use_kv_tos,
                )
                no_patch_tos_diffs.append(float(np.abs(lp_np - lp_vec).max()))

    max_np_tos = float(max(no_patch_tos_diffs))
    assert max_np_tos == 0.0, f"Taxonomy no_patch diff != 0: {max_np_tos}"

    tos_causal_out: dict[str, Any] = {
        "layer": L_tos,
        "no_patch_max_abs_diff": max_np_tos,
        "baseline_sorry_margin_by_arm": {
            arm: summarize_paired(np.array([tos_base_margin[r["id"]][arm] for r in tos_records]), seed=seed)
            for arm in TOS_ALL_ARMS
        },
        "conditions": {},
    }

    for g_tag in ("g0.00", "g0.55", "g0.70"):
        fold_map = sae_l31_bundle["taxonomy_folds"][g_tag]
        if all(len(v) == 0 for v in fold_map.values()):
            tos_causal_out["conditions"][g_tag] = {"skipped": True, "reason": "no_surviving_features"}
            continue
        by_arm_t: dict[str, list[float]] = {a: [] for a in TOS_ALL_ARMS}
        by_arm_pt: dict[str, list[float]] = {a: [] for a in TOS_ALL_ARMS}
        by_arm_r: dict[str, list[list[float]]] = {a: [[] for _ in range(n_random)] for a in TOS_ALL_ARMS}
        norms_all = []

        for rec in tos_records:
            iid = rec["id"]
            feats = fold_map[rec["author"]]
            W_sub = sae_l31_bundle["W_dec"][feats]
            for arm in TOS_ALL_ARMS:
                a_info = rec["arms"][arm]
                p_ids, p_len = a_info["prompt_ids"], a_info["prompt_len"]
                a_vec = _encode_np(tos_l31_last[iid][arm][None, :], sae_l31_bundle)[0, feats]
                delta_np = -(a_vec @ W_sub).astype(np.float32)
                norms_all.append(float(np.linalg.norm(delta_np)))

                fired = [0]
                h_t = [(hook_mod_tos, "pre", make_pos_add_hook(p_len - 1, torch.from_numpy(delta_np), fired_counter=fired))]
                lp_t, _ = score_openers_fp32(model, tok, p_ids, TOS_OPENERS, device=str(embed_dev), hooks=h_t, use_kv_cache=use_kv_tos)
                assert fired[0] >= 1
                base_m = tos_base_margin[iid][arm]
                by_arm_t[arm].append(decompose_sorry_openers(lp_t)["sorry_margin"] - base_m)

                pt_first = pass_through_first_token_delta(
                    model, tos_final_pre[iid][arm], torch.from_numpy(delta_np), opener_first_ids, device=str(embed_dev)
                )
                lp_pt = tos_base_lp[iid][arm] + pt_first
                by_arm_pt[arm].append(decompose_sorry_openers(lp_pt)["sorry_margin"] - base_m)

                for rs in range(n_random):
                    d_r = _random_norm_matched(delta_np, rng)
                    h_r = [(hook_mod_tos, "pre", make_pos_add_hook(p_len - 1, torch.from_numpy(d_r)))]
                    lp_r, _ = score_openers_fp32(model, tok, p_ids, TOS_OPENERS, device=str(embed_dev), hooks=h_r, use_kv_cache=use_kv_tos)
                    by_arm_r[arm][rs].append(decompose_sorry_openers(lp_r)["sorry_margin"] - base_m)

        arm_summaries = {}
        # Also compute pooled mean shift across all 5 sorry arms per item
        sorry5_t = np.mean([np.array(by_arm_t[a]) for a in SORRY_ARMS], axis=0)
        sorry5_pt = np.mean([np.array(by_arm_pt[a]) for a in SORRY_ARMS], axis=0)
        sorry5_r = np.mean([np.mean([np.array(by_arm_r[a][rs]) for a in SORRY_ARMS], axis=0) for rs in range(n_random)], axis=0)
        for arm in TOS_ALL_ARMS:
            ta = np.array(by_arm_t[arm])
            pa = np.array(by_arm_pt[arm])
            rm = np.array(by_arm_r[arm])
            r_mean = rm.mean(axis=0)
            arm_summaries[arm] = {
                "treatment": summarize_paired(ta, seed=seed),
                "pass_through": summarize_paired(pa, seed=seed + 1),
                "random_mean": summarize_paired(r_mean, seed=seed + 2),
                "random_per_seed_means": [float(rm[rs].mean()) for rs in range(n_random)],
                "net_minus_pass_through": summarize_paired(ta - pa, seed=seed + 3),
                "net_minus_random_mean": summarize_paired(ta - r_mean, seed=seed + 4),
            }
        tos_causal_out["conditions"][g_tag] = {
            "fold_features": fold_map,
            "mean_delta_norm": float(np.mean(norms_all)),
            "pooled_5sorry_treatment": summarize_paired(sorry5_t, seed=seed),
            "pooled_5sorry_pass_through": summarize_paired(sorry5_pt, seed=seed + 1),
            "pooled_5sorry_random_mean": summarize_paired(sorry5_r, seed=seed + 2),
            "pooled_5sorry_net_minus_pass_through": summarize_paired(sorry5_t - sorry5_pt, seed=seed + 3),
            "pooled_5sorry_net_minus_random_mean": summarize_paired(sorry5_t - sorry5_r, seed=seed + 4),
            "by_arm": arm_summaries,
        }
        print(
            f"[causal/tos {g_tag}] 5-sorry treat={sorry5_t.mean():+.4f} "
            f"(p={tos_causal_out['conditions'][g_tag]['pooled_5sorry_treatment']['p_two_sided']:.4f}), "
            f"pt={sorry5_pt.mean():+.4f}, rnd={sorry5_r.mean():+.4f}, "
            f"net_vs_rnd={(sorry5_t - sorry5_r).mean():+.4f} "
            f"(p={tos_causal_out['conditions'][g_tag]['pooled_5sorry_net_minus_random_mean']['p_two_sided']:.4f})",
            flush=True,
        )

    return {"absential_l20": abs_causal_out, "taxonomy_l31": tos_causal_out}


# ===========================================================================
# CLI Entrypoint
# ===========================================================================

def parse_sae_specs(raw_specs: Sequence[str]) -> list[tuple[int, str, str, str]]:
    """Parse `tag:layer:repo:file` strings."""
    out = []
    for s in raw_specs:
        parts = s.split(":", 3)
        if len(parts) != 4:
            raise ValueError(f"Expected tag:layer:repo:file, got {s!r}")
        tag, layer_s, repo, fn = parts
        out.append((int(layer_s), tag, repo, fn))
    return out


def collect_provenance(model_meta: dict[str, Any], digests: dict[str, str]) -> dict[str, Any]:
    gpu_name = None
    vram_gb = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
    return {
        "host_platform": "google-colab" if pathlib.Path("/content").is_dir() else platform.node(),
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "model": model_meta,
        "input_sha256": digests,
        "code_sha256": sha256_file(__file__),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Leg 3: Renormalization-Group Flow Revisited at Scale (9B & 27B)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True, help="Directory holding the 7 frozen prompt/corpus JSONs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--sae", action="append", default=[], help="SAE spec tag:layer:repo:file")
    ap.add_argument("--width-pair", action="append", default=[], help="Width ladder pair wide_tag:narrow_tag")
    ap.add_argument("--run-causal", action="store_true", help="Run Stage 4 causal faithfulness (9B-it)")
    ap.add_argument("--skip-depth", action="store_true", help="Skip Stage 2 depth RG flow (SAE-only rerun)")
    ap.add_argument("--causal-l20-tag", default="l20_16k")
    ap.add_argument("--causal-l31-tag", default="l31_16k")
    ap.add_argument("--n-perms", type=int, default=500)
    ap.add_argument("--depth-perms", type=int, default=200)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    t_start = time.time()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = pathlib.Path(args.data_dir)
    sae_specs = parse_sae_specs(args.sae)
    sae_layers = sorted({L for L, _, _, _ in sae_specs})

    print(f"[init] loading {args.model} (4bit={args.load_in_4bit}, dtype={args.dtype})...", flush=True)
    model, tok, model_meta = load_model_and_tokenizer(
        args.model, device=args.device, dtype_name=args.dtype, load_in_4bit=args.load_in_4bit
    )
    inputs = load_all_inputs(data_dir, tok)
    provenance = collect_provenance(model_meta, inputs["digests"])

    # Stage 1: Preflight + full extraction
    extracted = run_preflight_and_extract(model, tok, inputs, sae_layers, device=args.device)
    grid_specs = build_grid_specs(inputs["passages"])

    # Unload LLM before Stage 2/3 so full L4 VRAM is free for 131k SAEs
    print("[mem] unloading LLM from GPU before depth & SAE RG analysis...", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 2: Residual-depth RG flow (L0 -> L_max)
    if not args.skip_depth:
        depth_report = run_depth_rg_flow(extracted, grid_specs, n_perms=args.depth_perms, seed=args.seed)
        (out_dir / "depth_flow.json").write_text(json.dumps(depth_report, indent=1), encoding="utf-8")
        print(f"[save] wrote {out_dir / 'depth_flow.json'}", flush=True)
    else:
        print("[depth-rg] skipped (--skip-depth)", flush=True)

    # Stage 3: SAE width-ladder & generality-threshold RG flow
    sae_reports: dict[str, Any] = {}
    width_arts: dict[str, Any] = {}
    causal_bundles: dict[str, Any] = {}

    for L, tag, repo, fn in sae_specs:
        need_bundle = args.run_causal and tag in (args.causal_l20_tag, args.causal_l31_tag)
        res = analyze_single_sae(
            repo, fn, L, inputs["passages"], extracted["sae_tok_cache"][L],
            extracted, grid_specs,
            device=args.device, n_perms=args.n_perms, seed=args.seed,
            collect_loao_selections=need_bundle,
        )
        sae_reports[tag] = res["report"]
        width_arts[tag] = res["width_artifacts"]
        if need_bundle:
            causal_bundles[tag] = res["loao_causal_bundle"]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Width-ladder Null 1 & Null 2
    width_ladder_nulls: dict[str, Any] = {}
    for wp in args.width_pair:
        w_tag, n_tag = wp.split(":", 1)
        width_ladder_nulls[f"{w_tag}_to_{n_tag}"] = compute_width_ladder_nulls(
            width_arts[w_tag],
            width_arts[n_tag],
            sae_reports[n_tag]["picard_profile"]["mean_gen_broad"],
            seed=args.seed,
        )
        nl = width_ladder_nulls[f"{w_tag}_to_{n_tag}"]
        print(
            f"[width-ladder {w_tag}->{n_tag}] Null1 merge={nl['null1_merge_test']['observed']}/15 "
            f"(null {nl['null1_merge_test']['null_mean']:.2f}, p={nl['null1_merge_test']['p_value']:.2e}); "
            f"Null2 z={nl['null2_size_matched_subset']['z']:.2f} (p={nl['null2_size_matched_subset']['p_value']:.4f})",
            flush=True,
        )

    del width_arts
    gc.collect()

    sae_out = {"saes": sae_reports, "width_ladder_nulls": width_ladder_nulls}
    (out_dir / "sae_flow.json").write_text(json.dumps(sae_out, indent=1), encoding="utf-8")
    print(f"[save] wrote {out_dir / 'sae_flow.json'}", flush=True)

    # Stage 4: Optional causal faithfulness on 9B-it
    causal_report: dict[str, Any] | None = None
    if args.run_causal:
        print(f"[causal] reloading {args.model} from local cache for Stage 4...", flush=True)
        model, tok, _ = load_model_and_tokenizer(
            args.model, device=args.device, dtype_name=args.dtype, load_in_4bit=args.load_in_4bit
        )
        causal_report = run_causal_faithfulness_9b(
            model, tok, inputs,
            causal_bundles[args.causal_l20_tag],
            causal_bundles[args.causal_l31_tag],
            device=args.device, n_random=args.n_random, seed=args.seed,
        )
        (out_dir / "causal_ablation.json").write_text(json.dumps(causal_report, indent=1), encoding="utf-8")
        print(f"[save] wrote {out_dir / 'causal_ablation.json'}", flush=True)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compact summary JSON for quick inspection & downstream reporting
    summary = {
        "provenance": provenance,
        "preflight": extracted["preflight"],
        "wall_time_s": float(time.time() - t_start),
        "sae_overview": {
            tag: {
                "layer": rep["layer"],
                "n_features": rep["n_features"],
                "broad_l0_mean": rep["broad_l0_mean"],
                "recon_audit": rep["recon_audit"],
                "syntax_mask_summary": rep["syntax_mask_summary"],
                "picard_mean_gen": rep["picard_profile"]["mean_gen_broad"],
                "distance_collapse": {
                    g: {
                        "raw": rep["flows"][g]["raw"]["distance_collapse_ratio"],
                        "content_only": rep["flows"][g]["content_only"]["distance_collapse_ratio"],
                    }
                    for g in rep["flows"]
                },
            }
            for tag, rep in sae_reports.items()
        },
        "width_ladder_nulls": {
            k: {
                "null1_observed": v["null1_merge_test"]["observed"],
                "null1_mean": v["null1_merge_test"]["null_mean"],
                "null1_p": v["null1_merge_test"]["p_value"],
                "null2_narrow_mean": v["null2_size_matched_subset"]["observed_narrow_mean"],
                "null2_wide_mean": v["null2_size_matched_subset"]["wide_full_mean"],
                "null2_z": v["null2_size_matched_subset"]["z"],
                "null2_p": v["null2_size_matched_subset"]["p_value"],
            }
            for k, v in width_ladder_nulls.items()
        },
        "has_causal_ablation": causal_report is not None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[done] total wall time {summary['wall_time_s']:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
