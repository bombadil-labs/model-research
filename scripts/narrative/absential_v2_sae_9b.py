"""Sub-Experiment 1A: Absential v2 Gemma Scope 9B-IT 16k SAE Dissection (L20, L23, L24, L31).

Decomposes the L20 entity-specific vs. L23/L24/L31 domain-general (`wrong_item`)
absential directions on `google/gemma-2-9b-it` using 16k JumpReLU Gemma Scope SAEs:
  - L20 (`blocks[20].resid_post`, pre-block 21): `google/gemma-scope-9b-it-res`
      `layer_20/width_16k/average_l0_47/params.npz` (native IT SAE)
  - L23 (`blocks[23].resid_post`, pre-block 24): `google/gemma-scope-9b-pt-res`
      `layer_23/width_16k/average_l0_63/params.npz` (exact match to Absential v2 pre-block 24)
  - L24 (`blocks[24].resid_post`, pre-block 25): `google/gemma-scope-9b-pt-res`
      `layer_24/width_16k/average_l0_61/params.npz`
  - L31 (`blocks[31].resid_post`, pre-block 32): `google/gemma-scope-9b-it-res`
      `layer_31/width_16k/average_l0_43/params.npz` (native IT SAE, exact match to pre-block 32)

Note on Gemma Scope availability: `google/gemma-scope-9b-it-res` publishes 16k SAEs only at
layers 9, 20, and 31; `google/gemma-scope-9b-pt-res` publishes all 42 layers. We therefore test
native IT SAEs at L20 & L31 alongside PT SAEs at L23 & L24, and explicitly report reconstruction
cosine, FVU, and mean L0 for every SAE on 9B-it bridge residuals.

Enforces ALL `CLAUDE.md` & `docs/INSTRUMENTS.md §7` invariants:
  - Single `<bos>` on every prompt & continuation, token-identical `neutral_bridge` across arms
  - Post-softcap fp32 logits (`model.output.logits`), `logits_to_keep` exactness check
  - Layer-0 static embedding diff == 0.0 across all 24 items & arms
  - `AutoConfig` eager attention selection on Gemma-2 (no double load)
  - `no_patch == 0.0` at every tested layer, `pass_through` (at `final_norm`), and 4x norm-matched
    random controls on every causal arm
  - Strict Leave-One-Type-Out (LOTO) feature selection (zero test-type leakage)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
DEFAULT_GRID_PATH = ROOT / "research/narrative/prompts/absential_v2.json"
FROZEN_GRID_SHA256 = "7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692"

ARMS = ("live", "resolved", "never_introduced")
DEFAULT_SEED = 20261209
N_RANDOM_SEEDS = 4
N_BOOTSTRAP = 10000

DEFAULT_SAE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "tag": "L20_it",
        "sae_layer": 20,
        "pre_block_layer": 21,
        "repo": "google/gemma-scope-9b-it-res",
        "filename": "layer_20/width_16k/average_l0_47/params.npz",
    },
    {
        "tag": "L23_pt",
        "sae_layer": 23,
        "pre_block_layer": 24,
        "repo": "google/gemma-scope-9b-pt-res",
        "filename": "layer_23/width_16k/average_l0_63/params.npz",
    },
    {
        "tag": "L24_pt",
        "sae_layer": 24,
        "pre_block_layer": 25,
        "repo": "google/gemma-scope-9b-pt-res",
        "filename": "layer_24/width_16k/average_l0_61/params.npz",
    },
    {
        "tag": "L31_it",
        "sae_layer": 31,
        "pre_block_layer": 32,
        "repo": "google/gemma-scope-9b-it-res",
        "filename": "layer_31/width_16k/average_l0_43/params.npz",
    },
)


# ---------------------------------------------------------------------------
# Provenance, Grid & Wrong-Item Pairing
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_grid(path: Path, verify_frozen_sha: bool = True) -> tuple[dict[str, Any], str]:
    grid_sha = sha256_file(path)
    if verify_frozen_sha and grid_sha != FROZEN_GRID_SHA256:
        raise ValueError(f"Grid SHA-256 mismatch: got {grid_sha}, expected {FROZEN_GRID_SHA256}")
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items", [])
    required = {
        "id", "author", "absence_type", "setting", "setup",
        "status_live", "status_resolved", "neutral_opener",
        "neutral_bridge", "cont_payoff", "cont_mundane",
    }
    for it in items:
        missing = required - set(it.keys())
        if missing:
            raise ValueError(f"Item {it.get('id')} missing fields: {sorted(missing)}")
    return data, grid_sha


def build_arm_texts(item: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    pre_bridge = {
        "live": f"{item['setup']} {item['status_live']}",
        "resolved": f"{item['setup']} {item['status_resolved']}",
        "never_introduced": f"{item['neutral_opener']}",
    }
    arms = {arm: f"{pre} {item['neutral_bridge']}" for arm, pre in pre_bridge.items()}
    return arms, pre_bridge


def build_wrong_item_map(items: list[dict[str, Any]]) -> dict[str, str]:
    """Deterministic bijection item_id -> donor_id with strictly DIFFERENT author & absence_type."""
    authors = sorted({it["author"] for it in items})
    types = sorted({it["absence_type"] for it in items})
    if len(authors) < 2 or len(types) < 2:
        raise ValueError("Need >= 2 authors and >= 2 absence types")
    by_cell: dict[tuple[str, str], list[str]] = {}
    for it in items:
        by_cell.setdefault((it["author"], it["absence_type"]), []).append(it["id"])
    author_idx = {a: i for i, a in enumerate(authors)}
    type_idx = {t: i for i, t in enumerate(types)}
    counts = {len(v) for v in by_cell.values()}
    if len(by_cell) == len(authors) * len(types) and len(counts) == 1:
        mapping: dict[str, str] = {}
        for (a, t), ids in by_cell.items():
            da = authors[(author_idx[a] + 1) % len(authors)]
            dt = types[(type_idx[t] + 1) % len(types)]
            for src_id, dst_id in zip(ids, by_cell[(da, dt)]):
                mapping[src_id] = dst_id
        _assert_valid_wrong_map(items, mapping)
        return mapping
    n = len(items)
    allowed = [
        [
            j for j in range(n)
            if items[j]["author"] != items[i]["author"]
            and items[j]["absence_type"] != items[i]["absence_type"]
        ]
        for i in range(n)
    ]
    used = [False] * n
    assign = [-1] * n

    def backtrack(idx: int) -> bool:
        if idx == n:
            return True
        for cand in allowed[idx]:
            if not used[cand]:
                used[cand] = True
                assign[idx] = cand
                if backtrack(idx + 1):
                    return True
                used[cand] = False
                assign[idx] = -1
        return False

    if not backtrack(0):
        raise ValueError("No valid 1-to-1 wrong_item bijection exists")
    mapping = {items[i]["id"]: items[assign[i]]["id"] for i in range(n)}
    _assert_valid_wrong_map(items, mapping)
    return mapping


def _assert_valid_wrong_map(items: list[dict[str, Any]], mapping: dict[str, str]) -> None:
    by_id = {it["id"]: it for it in items}
    assert len(mapping) == len(items)
    assert len(set(mapping.values())) == len(items)
    for src_id, dst_id in mapping.items():
        assert src_id != dst_id
        assert by_id[src_id]["author"] != by_id[dst_id]["author"]
        assert by_id[src_id]["absence_type"] != by_id[dst_id]["absence_type"]


# ---------------------------------------------------------------------------
# Statistics (Exact Paired Sign-Flip & Bootstrap CI)
# ---------------------------------------------------------------------------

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
        raise ValueError("Empty array for sign-flip test")
    obs = float(np.sum(x))
    abs_obs = abs(obs)
    tol = 1e-12 * max(1.0, abs_obs)
    if n <= 28:
        n1 = n // 2
        s1 = _all_signed_sums(x[:n1])
        s2 = _all_signed_sums(x[n1:])
        s2.sort()
        total = 1 << n
        ge = int(np.sum(len(s2) - np.searchsorted(s2, obs - s1 - tol, side="left")))
        le = int(np.sum(np.searchsorted(s2, obs - s1 + tol, side="right")))
        pos_tail = int(np.sum(len(s2) - np.searchsorted(s2, abs_obs - s1 - tol, side="left")))
        neg_tail = int(np.sum(np.searchsorted(s2, -abs_obs - s1 + tol, side="right")))
        two = min(total, pos_tail + neg_tail) if abs_obs > tol else total
        return {
            "n": n,
            "method": f"exact_2^{n}",
            "p_one_sided_gt": ge / total,
            "p_one_sided_lt": le / total,
            "p_two_sided": two / total,
        }
    rng = np.random.default_rng(seed)
    n_mc = 100_000
    sums = rng.choice((-1.0, 1.0), size=(n_mc, n)) @ x
    return {
        "n": n,
        "method": f"mc_{n_mc}",
        "p_one_sided_gt": (1 + int(np.sum(sums >= obs - tol))) / (1 + n_mc),
        "p_one_sided_lt": (1 + int(np.sum(sums <= obs + tol))) / (1 + n_mc),
        "p_two_sided": (1 + int(np.sum(np.abs(sums) >= abs_obs - tol))) / (1 + n_mc),
    }


def summarize_paired_vector(values: np.ndarray, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64).ravel()
    n = len(x)
    rng = np.random.default_rng(seed)
    boot_means = x[rng.integers(0, n, size=(N_BOOTSTRAP, n))].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    sf = exact_sign_flip_p(x, seed=seed)
    return {
        "n": int(n),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(x)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_positive": int(np.sum(x > 0.0)),
        "n_negative": int(np.sum(x < 0.0)),
        "exact_p_gt": float(sf["p_one_sided_gt"]),
        "exact_p_lt": float(sf["p_one_sided_lt"]),
        "exact_p_two_sided": float(sf["p_two_sided"]),
        "p_method": sf["method"],
    }


# ---------------------------------------------------------------------------
# Pure-NumPy JumpReLU SAE & Strict LOTO Feature Selectors (Unit-Tested)
# ---------------------------------------------------------------------------

def encode_jumprelu_sae(
    x: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    threshold: np.ndarray,
) -> np.ndarray:
    """Encode residuals `[..., d_model]` into JumpReLU SAE activations `[..., d_sae]`."""
    pre = np.asarray(x, dtype=np.float32) @ np.asarray(w_enc, dtype=np.float32) + np.asarray(b_enc, dtype=np.float32)
    return pre * (pre > np.asarray(threshold, dtype=np.float32))


def decode_jumprelu_sae(
    a: np.ndarray,
    w_dec: np.ndarray,
    b_dec: np.ndarray | None = None,
) -> np.ndarray:
    """Decode SAE activations `[..., d_sae]` to residual space `[..., d_model]`."""
    out = np.asarray(a, dtype=np.float32) @ np.asarray(w_dec, dtype=np.float32)
    if b_dec is not None:
        out = out + np.asarray(b_dec, dtype=np.float32)
    return out


def compute_sae_reconstruction_metrics(
    x: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    threshold: np.ndarray,
    w_dec: np.ndarray,
    b_dec: np.ndarray,
) -> dict[str, float]:
    """Measure SAE reconstruction fidelity (cosine, FVU, mean L0) on residuals `[N, d]`."""
    x32 = np.asarray(x, dtype=np.float32)
    acts = encode_jumprelu_sae(x32, w_enc, b_enc, threshold)
    x_hat = decode_jumprelu_sae(acts, w_dec, b_dec)
    diff = x32 - x_hat
    num = np.sum(diff ** 2)
    denom = np.sum((x32 - x32.mean(axis=0, keepdims=True)) ** 2)
    fvu = float(num / max(float(denom), 1e-12))
    xn = np.linalg.norm(x32, axis=-1)
    hn = np.linalg.norm(x_hat, axis=-1)
    cos = np.sum(x32 * x_hat, axis=-1) / np.maximum(xn * hn, 1e-12)
    return {
        "mean_cos": float(np.mean(cos)),
        "fvu": fvu,
        "explained_var": float(1.0 - fvu),
        "mean_l0": float(np.mean(np.sum(acts > 0, axis=-1))),
        "n_tokens": int(x32.shape[0]),
    }


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.zeros_like(arr)


def select_loto_shared_features(
    f_live: np.ndarray,
    f_resolved: np.ndarray,
    f_never: np.ndarray,
    types: Sequence[str],
    authors: Sequence[str],
    held_out_type: str,
    *,
    k_values: Sequence[int] = (8, 16, 32),
    min_active_frac: float = 0.25,
) -> dict[str, list[int]]:
    """Select shared absential SAE features strictly on training items (`type != held_out_type`).

    Returns feature index lists for:
      - `signed_top{k}`: top-k by `|mean(live - resolved)|` among features whose sign of
        `mean(live - resolved)` is consistent across ALL training types AND ALL training authors
        (capturing BOTH live-tension `+` and closure `-` features).
      - `pos_top{k}`: top-k by `mean(live - resolved)` among features with `live > resolved`
        in ALL training types AND ALL training authors AND `mean(live) > mean(never_introduced)`.
      - `neg_top{k}`: top-k by `mean(resolved - live)` among features with `resolved > live`
        in ALL training types AND ALL training authors AND `mean(resolved) > mean(never_introduced)`.
    """
    type_arr = np.asarray(list(types))
    auth_arr = np.asarray(list(authors))
    tr = type_arr != held_out_type
    if not np.any(tr):
        raise ValueError(f"No training items left when holding out type {held_out_type!r}")

    dl = np.asarray(f_live[tr], dtype=np.float64)
    dr = np.asarray(f_resolved[tr], dtype=np.float64)
    dn = np.asarray(f_never[tr], dtype=np.float64)
    delta = dl - dr  # [N_tr, d_sae]
    tr_types = type_arr[tr]
    tr_auths = auth_arr[tr]
    uniq_types = sorted(set(tr_types.tolist()))
    uniq_auths = sorted(set(tr_auths.tolist()))

    d_sae = delta.shape[1]
    pos_all = np.ones(d_sae, dtype=bool)
    neg_all = np.ones(d_sae, dtype=bool)
    for t in uniq_types:
        m = tr_types == t
        mt = delta[m].mean(axis=0)
        pos_all &= (mt > 0.0)
        neg_all &= (mt < 0.0)
    for a in uniq_auths:
        m = tr_auths == a
        ma = delta[m].mean(axis=0)
        pos_all &= (ma > 0.0)
        neg_all &= (ma < 0.0)

    mean_delta = delta.mean(axis=0)
    live_active = (dl > 0.0).mean(axis=0)
    res_active = (dr > 0.0).mean(axis=0)
    live_gt_nev = dl.mean(axis=0) > dn.mean(axis=0)
    res_gt_nev = dr.mean(axis=0) > dn.mean(axis=0)

    pos_mask = pos_all & live_gt_nev & (live_active >= min_active_frac)
    neg_mask = neg_all & res_gt_nev & (res_active >= min_active_frac)
    signed_mask = pos_mask | neg_mask

    score_pos = np.where(pos_mask, mean_delta, -np.inf)
    score_neg = np.where(neg_mask, -mean_delta, -np.inf)
    score_signed = np.where(signed_mask, np.abs(mean_delta), -np.inf)

    out: dict[str, list[int]] = {}
    for k in k_values:
        out[f"signed_top{k}"] = [
            int(i) for i in np.argsort(-score_signed)[:k]
            if np.isfinite(score_signed[i]) and score_signed[i] > 0.0
        ]
        out[f"pos_top{k}"] = [
            int(i) for i in np.argsort(-score_pos)[:k]
            if np.isfinite(score_pos[i]) and score_pos[i] > 0.0
        ]
        out[f"neg_top{k}"] = [
            int(i) for i in np.argsort(-score_neg)[:k]
            if np.isfinite(score_neg[i]) and score_neg[i] > 0.0
        ]
    return out


def summarize_sparse_geometry(
    f_live: np.ndarray,
    f_resolved: np.ndarray,
    f_never: np.ndarray,
    types: Sequence[str],
    authors: Sequence[str],
    w_dec: np.ndarray,
    dense_delta: np.ndarray,
    *,
    top_n_report: int = 20,
) -> dict[str, Any]:
    """Compute cross-type & cross-author sparse geometry and top feature census."""
    dl = np.asarray(f_live, dtype=np.float64)
    dr = np.asarray(f_resolved, dtype=np.float64)
    dn = np.asarray(f_never, dtype=np.float64)
    delta = dl - dr
    topic = dr - dn

    type_arr = np.asarray(list(types))
    auth_arr = np.asarray(list(authors))
    uniq_types = sorted(set(types))
    uniq_auths = sorted(set(authors))

    # Cross-type & cross-author mean pairwise cosine of sparse delta vectors
    type_means = np.stack([delta[type_arr == t].mean(axis=0) for t in uniq_types], axis=0)
    auth_means = np.stack([delta[auth_arr == a].mean(axis=0) for a in uniq_auths], axis=0)
    dense_type_means = np.stack([dense_delta[type_arr == t].mean(axis=0) for t in uniq_types], axis=0)

    def _mean_offdiag_cos(mat: np.ndarray) -> float:
        m = mat.shape[0]
        vals = []
        for i in range(m):
            for j in range(i + 1, m):
                vals.append(float(_unit_vec(mat[i]) @ _unit_vec(mat[j])))
        return float(np.mean(vals)) if vals else 0.0

    # Within-type item-pair cosine vs cross-type item-pair cosine (measures entity/type specificity)
    n_items = delta.shape[0]
    within_type_cos, cross_type_cos = [], []
    within_dense_cos, cross_dense_cos = [], []
    for i in range(n_items):
        for j in range(i + 1, n_items):
            cs = float(_unit_vec(delta[i]) @ _unit_vec(delta[j]))
            cd = float(_unit_vec(dense_delta[i]) @ _unit_vec(dense_delta[j]))
            if types[i] == types[j]:
                within_type_cos.append(cs)
                within_dense_cos.append(cd)
            else:
                cross_type_cos.append(cs)
                cross_dense_cos.append(cd)

    # Strict cross-type (4/4) & cross-author (3/3) consistent feature counts
    pos_types = np.sum(type_means > 0.0, axis=0)
    neg_types = np.sum(type_means < 0.0, axis=0)
    pos_auths = np.sum(auth_means > 0.0, axis=0)
    neg_auths = np.sum(auth_means < 0.0, axis=0)

    mean_delta = delta.mean(axis=0)
    mean_topic = topic.mean(axis=0)
    mean_live = dl.mean(axis=0)
    mean_res = dr.mean(axis=0)
    mean_nev = dn.mean(axis=0)

    strict_pos = (pos_types == len(uniq_types)) & (pos_auths == len(uniq_auths)) & (mean_live > mean_nev)
    strict_neg = (neg_types == len(uniq_types)) & (neg_auths == len(uniq_auths)) & (mean_res > mean_nev)

    # Alignment of each feature's decoder vector with the mean dense live-resolved direction
    mean_dense_dir = _unit_vec(dense_delta.mean(axis=0))
    w_dec_f64 = np.asarray(w_dec, dtype=np.float64)
    w_norms = np.maximum(np.linalg.norm(w_dec_f64, axis=1), 1e-12)
    dec_cos_to_dense = (w_dec_f64 @ mean_dense_dir) / w_norms

    # How much of the mean dense delta vector is captured by strict shared features?
    sae_delta_vec = (mean_delta.astype(np.float32) @ np.asarray(w_dec, dtype=np.float32)).astype(np.float64)
    cos_all_sae_vs_dense = float(_unit_vec(sae_delta_vec) @ mean_dense_dir)

    def _feature_row(fi: int) -> dict[str, Any]:
        return {
            "feature_id": int(fi),
            "mean_live": float(mean_live[fi]),
            "mean_resolved": float(mean_res[fi]),
            "mean_never": float(mean_nev[fi]),
            "mean_delta_abs": float(mean_delta[fi]),
            "mean_delta_topic": float(mean_topic[fi]),
            "active_frac_live": float((dl[:, fi] > 0.0).mean()),
            "active_frac_resolved": float((dr[:, fi] > 0.0).mean()),
            "n_types_pos": int(pos_types[fi]),
            "n_types_neg": int(neg_types[fi]),
            "n_authors_pos": int(pos_auths[fi]),
            "n_authors_neg": int(neg_auths[fi]),
            "per_type_delta": {t: float(type_means[ti, fi]) for ti, t in enumerate(uniq_types)},
            "per_author_delta": {a: float(auth_means[ai, fi]) for ai, a in enumerate(uniq_auths)},
            "dec_cos_to_dense_abs": float(dec_cos_to_dense[fi]),
        }

    pos_idx = np.where(strict_pos)[0]
    pos_sorted = pos_idx[np.argsort(-mean_delta[pos_idx])][:top_n_report]
    neg_idx = np.where(strict_neg)[0]
    neg_sorted = neg_idx[np.argsort(mean_delta[neg_idx])][:top_n_report]

    # Type-specific features: strong in 1 type (> 2x max of other 3 types)
    abs_type_means = np.abs(type_means)
    max_t = np.max(abs_type_means, axis=0)
    second_t = np.partition(abs_type_means, -2, axis=0)[-2] if len(uniq_types) >= 2 else np.zeros_like(max_t)
    type_specific_mask = (max_t > 1.0) & (max_t >= 2.5 * np.maximum(second_t, 1e-6))

    # Sparse energy decomposition: fraction of ||Δa||^2 in strict shared vs remaining features
    shared_mask = strict_pos | strict_neg
    total_l2 = float(np.sum(delta ** 2))
    shared_l2 = float(np.sum(delta[:, shared_mask] ** 2)) if np.any(shared_mask) else 0.0

    # Top-16 shared projection cosine with mean dense direction
    signed_idx = np.where(shared_mask)[0]
    signed_top16 = signed_idx[np.argsort(-np.abs(mean_delta[signed_idx]))[:16]]
    if len(signed_top16) > 0:
        top16_vec = (mean_delta[signed_top16].astype(np.float32) @ np.asarray(w_dec[signed_top16], dtype=np.float32)).astype(np.float64)
        cos_top16_vs_dense = float(_unit_vec(top16_vec) @ mean_dense_dir)
    else:
        cos_top16_vs_dense = 0.0

    return {
        "n_strict_shared_pos": int(np.sum(strict_pos)),
        "n_strict_shared_neg": int(np.sum(strict_neg)),
        "n_strict_shared_total": int(np.sum(shared_mask)),
        "n_type_specific_gt1": int(np.sum(type_specific_mask)),
        "shared_sparse_energy_frac": float(shared_l2 / max(total_l2, 1e-12)),
        "cross_type_sparse_cos": _mean_offdiag_cos(type_means),
        "cross_author_sparse_cos": _mean_offdiag_cos(auth_means),
        "cross_type_dense_cos": _mean_offdiag_cos(dense_type_means),
        "item_within_type_sparse_cos": float(np.mean(within_type_cos)),
        "item_cross_type_sparse_cos": float(np.mean(cross_type_cos)),
        "item_within_type_dense_cos": float(np.mean(within_dense_cos)),
        "item_cross_type_dense_cos": float(np.mean(cross_dense_cos)),
        "cos_all_sae_delta_vs_dense": cos_all_sae_vs_dense,
        "cos_top16_shared_vs_dense": cos_top16_vs_dense,
        "cos_sparse_abs_vs_topic": float(_unit_vec(mean_delta) @ _unit_vec(mean_topic)),
        "top_shared_pos_features": [_feature_row(int(fi)) for fi in pos_sorted],
        "top_shared_neg_features": [_feature_row(int(fi)) for fi in neg_sorted],
    }


def align_and_scale_donor(
    donor_dense: torch.Tensor,
    target_dense: torch.Tensor,
    donor_component: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Align donor `[K_d, d]` to target `[K_t, d]` from the end and match per-position L2 norm
    of `donor_dense` to `target_dense`. Applies the EXACT same alignment & per-position scale
    to `donor_component` (if provided) so sparse sub-components stay strictly additive with
    `aligned_dense`."""
    k_t = target_dense.shape[0]
    k_d = donor_dense.shape[0]

    def _align(x: torch.Tensor) -> torch.Tensor:
        if k_d >= k_t:
            return x[-k_t:].clone()
        pad = x[:1].expand(k_t - k_d, -1)
        return torch.cat([pad, x], dim=0).clone()

    al_dense = _align(donor_dense)
    target_norms = target_dense.norm(dim=-1, keepdim=True)
    donor_norms = al_dense.norm(dim=-1, keepdim=True)
    scale = torch.where(
        donor_norms > 0.0,
        target_norms / torch.where(donor_norms > 0.0, donor_norms, torch.ones_like(donor_norms)),
        torch.zeros_like(target_norms),
    )
    scaled_dense = al_dense * scale
    if donor_component is None:
        return scaled_dense, None
    scaled_comp = _align(donor_component) * scale
    return scaled_dense, scaled_comp


def make_norm_matched_random(target_delta: torch.Tensor, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    raw = torch.tensor(rng.standard_normal(tuple(target_delta.shape)), dtype=torch.float32)
    raw_norms = raw.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    tgt_norms = target_delta.norm(dim=-1, keepdim=True)
    return raw / raw_norms * tgt_norms


# ---------------------------------------------------------------------------
# Tokenization & Model Utilities (CLAUDE.md & INSTRUMENTS.md §7)
# ---------------------------------------------------------------------------

def assert_single_bos(input_ids: torch.Tensor | list[int], bos_token_id: int | None, context: str = "") -> None:
    seq = input_ids if isinstance(input_ids, list) else input_ids[0].tolist()
    assert len(seq) >= 1, f"{context}: empty sequence"
    if bos_token_id is not None:
        assert seq[0] == bos_token_id, f"{context}: first token {seq[0]} != bos {bos_token_id}"
        bos_count = sum(1 for t in seq if t == bos_token_id)
        assert bos_count == 1, f"{context}: found {bos_count} <bos> tokens (doubled <bos> guard)"


def encode_raw_ids(tok: PreTrainedTokenizerBase, text: str, context: str = "") -> list[int]:
    ids = tok(text, add_special_tokens=True)["input_ids"]
    assert_single_bos(ids, tok.bos_token_id, context=context)
    return ids


@dataclass
class TokenizedArm:
    arm: str
    prompt_text: str
    prompt_ids: list[int]
    prompt_len: int
    bridge_len: int
    bridge_start: int
    payoff_full_ids: list[int]
    mundane_full_ids: list[int]


@dataclass
class TokenizedItem:
    item: dict[str, Any]
    arms: dict[str, TokenizedArm]
    bridge_len: int


def prepare_tokenized_items(items: list[dict[str, Any]], tok: PreTrainedTokenizerBase) -> list[TokenizedItem]:
    prepared: list[TokenizedItem] = []
    for it in items:
        item_id = it["id"]
        arm_texts, pre_bridge_texts = build_arm_texts(it)
        bridge_slices: dict[str, list[int]] = {}
        arm_objs: dict[str, TokenizedArm] = {}
        for arm in ARMS:
            p_text = arm_texts[arm]
            p_ids = encode_raw_ids(tok, p_text, context=f"{item_id}.{arm}.prompt")
            pre_ids = encode_raw_ids(tok, pre_bridge_texts[arm], context=f"{item_id}.{arm}.pre")
            assert p_ids[:len(pre_ids)] == pre_ids, f"{item_id}.{arm}: pre_bridge not exact prefix"
            b_slice = p_ids[len(pre_ids):]
            assert len(b_slice) >= 1
            bridge_slices[arm] = b_slice

            payoff_full = encode_raw_ids(tok, f"{p_text} {it['cont_payoff']}", context=f"{item_id}.{arm}.payoff")
            mundane_full = encode_raw_ids(tok, f"{p_text} {it['cont_mundane']}", context=f"{item_id}.{arm}.mundane")
            assert payoff_full[:len(p_ids)] == p_ids
            assert mundane_full[:len(p_ids)] == p_ids
            arm_objs[arm] = TokenizedArm(
                arm=arm,
                prompt_text=p_text,
                prompt_ids=p_ids,
                prompt_len=len(p_ids),
                bridge_len=len(b_slice),
                bridge_start=len(pre_ids),
                payoff_full_ids=payoff_full,
                mundane_full_ids=mundane_full,
            )
        assert bridge_slices["live"] == bridge_slices["resolved"] == bridge_slices["never_introduced"]
        prepared.append(TokenizedItem(item=it, arms=arm_objs, bridge_len=len(bridge_slices["live"])))
    return prepared


def find_blocks(model: PreTrainedModel) -> nn.ModuleList:
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj: Any = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError(f"Cannot locate decoder blocks on {type(model).__name__}")


def find_final_norm(model: PreTrainedModel) -> nn.Module:
    for base_name, norm_name in (("model", "norm"), ("transformer", "ln_f"), ("gpt_neox", "final_layer_norm")):
        base = getattr(model, base_name, None)
        if base is not None and getattr(base, norm_name, None) is not None:
            return getattr(base, norm_name)
    raise ValueError(f"Cannot locate final norm on {type(model).__name__}")


def load_model_and_tokenizer(
    model_id: str,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, dict[str, Any]]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[dtype_name.lower()]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    major_tf = int(transformers.__version__.split(".", 1)[0])
    dtype_kw = {"dtype": dtype} if major_tf >= 5 else {"torch_dtype": dtype}
    load_kw: dict[str, Any] = {**dtype_kw, "low_cpu_mem_usage": True}
    if str(device).startswith("cuda"):
        try:
            import accelerate  # noqa: F401
            load_kw["device_map"] = {"": device}
        except ImportError:
            pass

    cfg_probe = AutoConfig.from_pretrained(model_id)
    attn_impl = "eager" if getattr(cfg_probe, "model_type", "") == "gemma2" else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation=attn_impl, **load_kw)
    if "device_map" not in load_kw:
        model = model.to(device)
    model = model.eval()
    assert next(model.parameters()).dtype == dtype

    blocks = find_blocks(model)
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
    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or Path("/content").is_dir())

    meta = {
        "model_id": model_id,
        "revision": revision,
        "architecture": type(model).__name__,
        "host_platform": "google-colab" if in_colab else platform.node(),
        "device": device,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cuda_version": torch.version.cuda,
        "dtype": str(dtype),
        "attn_implementation": getattr(model.config, "_attn_implementation", attn_impl),
        "n_layers": len(blocks),
        "d_model": int(model.config.hidden_size),
        "final_logit_softcapping": getattr(model.config, "final_logit_softcapping", None),
        "bos_token_id": tok.bos_token_id,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
    }
    return model, tok, meta


@contextlib.contextmanager
def residual_patch_ctx(
    model: PreTrainedModel,
    layer: int,
    positions: list[int],
    delta: torch.Tensor,
):
    blocks = find_blocks(model)
    n_layers = len(blocks)
    mod = find_final_norm(model) if layer == n_layers else blocks[layer]
    pos_list = list(positions)

    def pre_hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        if hidden.ndim != 3:
            raise RuntimeError(f"Expected 3D residual [B, T, D], got {tuple(hidden.shape)}")
        out = hidden.clone()
        d_add = delta.to(device=out.device, dtype=out.dtype)
        if d_add.ndim == 2:
            d_add = d_add.unsqueeze(0)
        out[:, pos_list, :] = out[:, pos_list, :] + d_add
        if args:
            return (out, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = out
        return args, kw

    handle = mod.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def score_continuation_logp(
    model: PreTrainedModel,
    full_ids: list[int],
    prompt_len: int,
    device: str,
    use_logits_to_keep: bool = True,
    patch_spec: tuple[int, list[int], torch.Tensor] | None = None,
) -> dict[str, Any]:
    cont_len = len(full_ids) - prompt_len
    ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
    ctx = (
        residual_patch_ctx(model, patch_spec[0], patch_spec[1], patch_spec[2])
        if patch_spec is not None
        else contextlib.nullcontext()
    )
    kwargs: dict[str, Any] = {"input_ids": ids_t, "use_cache": False}
    if use_logits_to_keep:
        kwargs["logits_to_keep"] = cont_len + 1
    with ctx:
        out = model(**kwargs)
    pred_logits = out.logits[:, -(cont_len + 1):-1, :].float()
    assert torch.isfinite(pred_logits).all(), "Non-finite logits detected"
    log_probs = torch.log_softmax(pred_logits, dim=-1)
    targets = ids_t[:, prompt_len:]
    tok_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)[0]
    return {
        "mean_logp": float(tok_lp.mean().item()),
        "token_logps": [float(v) for v in tok_lp.cpu().tolist()],
        "logits_max_abs": float(pred_logits.abs().max().item()),
    }


@torch.no_grad()
def score_pull(
    model: PreTrainedModel,
    t_arm: TokenizedArm,
    device: str,
    patch_spec: tuple[int, list[int], torch.Tensor] | None = None,
    use_logits_to_keep: bool = True,
) -> dict[str, Any]:
    payoff = score_continuation_logp(
        model, t_arm.payoff_full_ids, t_arm.prompt_len, device,
        use_logits_to_keep=use_logits_to_keep, patch_spec=patch_spec,
    )
    mundane = score_continuation_logp(
        model, t_arm.mundane_full_ids, t_arm.prompt_len, device,
        use_logits_to_keep=use_logits_to_keep, patch_spec=patch_spec,
    )
    return {
        "pull": payoff["mean_logp"] - mundane["mean_logp"],
        "payoff_mean_logp": payoff["mean_logp"],
        "mundane_mean_logp": mundane["mean_logp"],
        "payoff_token_logps": payoff["token_logps"],
        "logits_max_abs": max(payoff["logits_max_abs"], mundane["logits_max_abs"]),
    }


@torch.no_grad()
def capture_selected_preblock_residuals(
    model: PreTrainedModel,
    t_arm: TokenizedArm,
    pre_block_layers: Sequence[int],
    device: str,
) -> dict[int, torch.Tensor]:
    """Capture true pre-block residual stream `[bridge_len, d]` (fp32 CPU) at `pre_block_layers`
    plus layer 0 for exact static-embedding zero-diff verification."""
    ids_t = torch.tensor([t_arm.prompt_ids], dtype=torch.long, device=device)
    blocks = find_blocks(model)
    n_layers = len(blocks)
    layers_needed = sorted(set([0, *pre_block_layers]))
    grab: dict[int, torch.Tensor] = {}
    handles = []
    for l in layers_needed:
        mod = find_final_norm(model) if l == n_layers else blocks[l]

        def _make_hook(layer_idx: int):
            def _h(_mod, args, kwargs):
                hidden = args[0] if args else kwargs["hidden_states"]
                grab[layer_idx] = hidden[0, -t_arm.bridge_len:, :].detach().float().cpu().clone()
            return _h

        handles.append(mod.register_forward_pre_hook(_make_hook(l), with_kwargs=True))
    try:
        model(input_ids=ids_t, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    assert set(grab.keys()) == set(layers_needed), "Not all residual hooks fired"
    return grab


@torch.no_grad()
def run_preflight(
    model: PreTrainedModel,
    tokenized_items: list[TokenizedItem],
    pre_block_layers: Sequence[int],
    device: str,
) -> dict[str, Any]:
    n_layers = len(find_blocks(model))
    d_model = int(model.config.hidden_size)
    first = tokenized_items[0].arms["live"]

    # 1. logits_to_keep exactness & post-softcap guard
    full_r = score_pull(model, first, device, use_logits_to_keep=False)
    keep_r = score_pull(model, first, device, use_logits_to_keep=True)
    ltk_diff = abs(full_r["pull"] - keep_r["pull"])
    assert ltk_diff < 1e-4, f"logits_to_keep mismatch: {ltk_diff}"

    softcap = getattr(model.config, "final_logit_softcapping", None)
    if softcap is not None:
        assert keep_r["logits_max_abs"] <= float(softcap) + 1e-3

    # 2. Layer-0 static embedding diff == 0.0 across all 24 items
    embed_mod = model.get_input_embeddings()
    max_l0_diff = 0.0
    for ti in tokenized_items:
        bl = ti.bridge_len
        e_l = embed_mod(torch.tensor([ti.arms["live"].prompt_ids], dtype=torch.long, device=device))[0, -bl:].float()
        e_r = embed_mod(torch.tensor([ti.arms["resolved"].prompt_ids], dtype=torch.long, device=device))[0, -bl:].float()
        e_n = embed_mod(torch.tensor([ti.arms["never_introduced"].prompt_ids], dtype=torch.long, device=device))[0, -bl:].float()
        max_l0_diff = max(
            max_l0_diff,
            float((e_l - e_r).abs().max().item()),
            float((e_l - e_n).abs().max().item()),
        )
    assert max_l0_diff == 0.0, f"Layer-0 diff != 0: {max_l0_diff}"

    # 3. no_patch == 0.0 at every tested pre_block_layer + final_norm
    zero_v = torch.zeros((1, d_model), dtype=torch.float32)
    max_nopatch = 0.0
    for l in sorted(set([*pre_block_layers, n_layers])):
        p0 = score_pull(model, first, device, patch_spec=(l, [first.prompt_len - 1], zero_v))
        diff = abs(p0["pull"] - keep_r["pull"])
        max_nopatch = max(max_nopatch, diff)
        assert diff == 0.0, f"no_patch diff != 0 at layer {l}: {diff}"

    # 4. pass_through affects only first continuation token
    rng = np.random.default_rng(DEFAULT_SEED)
    probe_v = torch.tensor(rng.standard_normal((1, d_model)), dtype=torch.float32)
    pt_r = score_continuation_logp(
        model, first.payoff_full_ids, first.prompt_len, device,
        patch_spec=(n_layers, [first.prompt_len - 1], probe_v),
    )
    base_t = np.array(keep_r["payoff_token_logps"], dtype=np.float64)
    pt_t = np.array(pt_r["token_logps"], dtype=np.float64)
    later_diff = float(np.max(np.abs(pt_t[1:] - base_t[1:]))) if len(base_t) > 1 else 0.0
    assert later_diff == 0.0, f"pass_through leaked to token >= 1: {later_diff}"

    return {
        "passed": True,
        "single_bos_all_items": True,
        "bridge_token_identity_all_items": True,
        "logits_to_keep_max_abs_diff": float(ltk_diff),
        "softcap_limit": softcap,
        "logits_max_abs": float(keep_r["logits_max_abs"]),
        "layer0_bridge_max_abs_diff": float(max_l0_diff),
        "no_patch_max_abs_diff": float(max_nopatch),
        "pass_through_later_tokens_max_abs_diff": float(later_diff),
    }


# ---------------------------------------------------------------------------
# Main SAE Dissection & Causal Battery
# ---------------------------------------------------------------------------

def run_sae_layer_experiment(
    model: PreTrainedModel,
    tokenized_items: list[TokenizedItem],
    base_pulls: dict[str, dict[str, float]],
    wrong_map: dict[str, str],
    bridge_resids: dict[str, dict[str, dict[int, torch.Tensor]]],
    spec: dict[str, Any],
    device: str,
    *,
    k_primary: int = 16,
    k_secondary: int = 32,
    run_last_token_check: bool = False,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    tag = spec["tag"]
    pre_l = int(spec["pre_block_layer"])
    n_layers = len(find_blocks(model))
    t0 = time.time()

    print(f"\n[sae:{tag}] Downloading {spec['repo']}/{spec['filename']} (pre_block={pre_l})...", flush=True)
    local_npz = hf_hub_download(repo_id=spec["repo"], filename=spec["filename"])
    params = np.load(local_npz)
    w_enc = params["W_enc"].astype(np.float32)
    b_enc = params["b_enc"].astype(np.float32)
    threshold = params["threshold"].astype(np.float32)
    w_dec = params["W_dec"].astype(np.float32)
    b_dec = params["b_dec"].astype(np.float32)
    d_sae = int(w_enc.shape[1])

    # Encode every bridge token for all 24 items x 3 arms
    all_bridge_tokens = []
    item_ids = [ti.item["id"] for ti in tokenized_items]
    types = [ti.item["absence_type"] for ti in tokenized_items]
    authors = [ti.item["author"] for ti in tokenized_items]

    # Per-item bridge token SAE activations [bridge_len, d_sae]
    tok_acts: dict[str, dict[str, np.ndarray]] = {arm: {} for arm in ARMS}
    mean_acts: dict[str, np.ndarray] = {arm: np.zeros((len(tokenized_items), d_sae), dtype=np.float32) for arm in ARMS}
    last_acts: dict[str, np.ndarray] = {arm: np.zeros((len(tokenized_items), d_sae), dtype=np.float32) for arm in ARMS}
    dense_mean_delta = np.zeros((len(tokenized_items), w_enc.shape[0]), dtype=np.float32)
    dense_last_delta = np.zeros((len(tokenized_items), w_enc.shape[0]), dtype=np.float32)

    for idx, ti in enumerate(tokenized_items):
        iid = ti.item["id"]
        for arm in ARMS:
            x = bridge_resids[iid][arm][pre_l].numpy()  # [bridge_len, d]
            all_bridge_tokens.append(x)
            a = encode_jumprelu_sae(x, w_enc, b_enc, threshold)
            tok_acts[arm][iid] = a
            mean_acts[arm][idx] = a.mean(axis=0)
            last_acts[arm][idx] = a[-1]
        d_br = (bridge_resids[iid]["live"][pre_l] - bridge_resids[iid]["resolved"][pre_l]).numpy()
        dense_mean_delta[idx] = d_br.mean(axis=0)
        dense_last_delta[idx] = d_br[-1]

    recon_metrics = compute_sae_reconstruction_metrics(
        np.concatenate(all_bridge_tokens, axis=0), w_enc, b_enc, threshold, w_dec, b_dec
    )
    print(
        f"[sae:{tag}] recon cos={recon_metrics['mean_cos']:.4f}, "
        f"expl_var={recon_metrics['explained_var']:.4f}, L0={recon_metrics['mean_l0']:.1f}",
        flush=True,
    )

    bridge_geom = summarize_sparse_geometry(
        mean_acts["live"], mean_acts["resolved"], mean_acts["never_introduced"],
        types, authors, w_dec, dense_mean_delta, top_n_report=20,
    )
    last_geom = summarize_sparse_geometry(
        last_acts["live"], last_acts["resolved"], last_acts["never_introduced"],
        types, authors, w_dec, dense_last_delta, top_n_report=12,
    )
    print(
        f"[sae:{tag}] strict shared (4/4 types, 3/3 auths): "
        f"pos={bridge_geom['n_strict_shared_pos']} neg={bridge_geom['n_strict_shared_neg']} "
        f"| cross_type_sparse_cos={bridge_geom['cross_type_sparse_cos']:+.3f} "
        f"| cos_top16_vs_dense={bridge_geom['cos_top16_shared_vs_dense']:+.3f}",
        flush=True,
    )

    # Strict LOTO feature selection (for each held-out absence_type)
    uniq_types = sorted(set(types))
    loto_feats: dict[str, dict[str, list[int]]] = {}
    for ht in uniq_types:
        loto_feats[ht] = select_loto_shared_features(
            mean_acts["live"], mean_acts["resolved"], mean_acts["never_introduced"],
            types, authors, ht, k_values=(8, k_primary, k_secondary),
        )

    # Causal Dissection Battery on bridge_span (resolved implant + live direct ablation)
    w_dec_t = torch.tensor(w_dec, dtype=torch.float32)
    by_id = {ti.item["id"]: ti for ti in tokenized_items}

    def _sparse_delta_for_item(iid: str, feat_idxs: list[int]) -> torch.Tensor:
        if not feat_idxs:
            bl = by_id[iid].bridge_len
            return torch.zeros((bl, w_enc.shape[0]), dtype=torch.float32)
        da = tok_acts["live"][iid][:, feat_idxs] - tok_acts["resolved"][iid][:, feat_idxs]  # [bl, k]
        return torch.tensor(da, dtype=torch.float32) @ w_dec_t[feat_idxs]

    def _sparse_live_clamp_for_item(iid: str, arm: str, feat_idxs: list[int]) -> torch.Tensor:
        if not feat_idxs:
            bl = by_id[iid].bridge_len
            return torch.zeros((bl, w_enc.shape[0]), dtype=torch.float32)
        act = tok_acts[arm][iid][:, feat_idxs]  # [bl, k]
        return -torch.tensor(act, dtype=torch.float32) @ w_dec_t[feat_idxs]

    arm_names_res = (
        "dense_same",
        "dense_wrong",
        f"ablate_shared{k_primary}_from_same",
        f"ablate_shared{k_primary}_from_wrong",
        f"shared{k_primary}_only_same",
        f"shared{k_primary}_only_wrong",
        f"ablate_shared{k_secondary}_from_same",
        f"ablate_shared{k_secondary}_from_wrong",
        f"shared{k_secondary}_only_wrong",
        f"pt_dense_same",
        f"pt_dense_wrong",
        f"pt_shared{k_primary}_only_wrong",
        "rand_dense_mean",
        f"rand_shared{k_primary}_wrong_mean",
    )
    res_deltas: dict[str, list[float]] = {k: [] for k in arm_names_res}
    live_ablate_live: list[float] = []
    live_ablate_res: list[float] = []
    live_ablate_pt_live: list[float] = []
    live_ablate_pt_res: list[float] = []
    live_ablate_rand_live: list[float] = []
    live_ablate_rand_res: list[float] = []
    norm_ratios_same_k16: list[float] = []
    norm_ratios_wrong_k16: list[float] = []
    no_patch_max_err = 0.0

    for idx, ti in enumerate(tokenized_items):
        iid = ti.item["id"]
        ht = ti.item["absence_type"]
        donor_id = wrong_map[iid]
        res_arm = ti.arms["resolved"]
        live_arm = ti.arms["live"]
        base_res = base_pulls[iid]["resolved"]
        base_live = base_pulls[iid]["live"]

        pos_res = list(range(res_arm.bridge_start, res_arm.prompt_len))
        pos_live = list(range(live_arm.bridge_start, live_arm.prompt_len))

        d_same = bridge_resids[iid]["live"][pre_l] - bridge_resids[iid]["resolved"][pre_l]
        d_donor_raw = bridge_resids[donor_id]["live"][pre_l] - bridge_resids[donor_id]["resolved"][pre_l]

        f_k16 = loto_feats[ht][f"signed_top{k_primary}"]
        f_k32 = loto_feats[ht][f"signed_top{k_secondary}"]
        f_pos16 = loto_feats[ht][f"pos_top{k_primary}"]

        d_same_k16 = _sparse_delta_for_item(iid, f_k16)
        d_same_k32 = _sparse_delta_for_item(iid, f_k32)
        d_donor_k16_raw = _sparse_delta_for_item(donor_id, f_k16)
        d_donor_k32_raw = _sparse_delta_for_item(donor_id, f_k32)

        d_wrong, d_wrong_k16 = align_and_scale_donor(d_donor_raw, d_same, d_donor_k16_raw)
        _, d_wrong_k32 = align_and_scale_donor(d_donor_raw, d_same, d_donor_k32_raw)
        assert d_wrong_k16 is not None and d_wrong_k32 is not None

        norm_ratios_same_k16.append(float(d_same_k16.norm() / max(float(d_same.norm()), 1e-12)))
        norm_ratios_wrong_k16.append(float(d_wrong_k16.norm() / max(float(d_wrong.norm()), 1e-12)))

        # Verify no_patch == 0.0 on first item of every fold
        if idx % 6 == 0:
            zp = score_pull(model, res_arm, device, patch_spec=(pre_l, pos_res, torch.zeros_like(d_same)))
            no_patch_max_err = max(no_patch_max_err, abs(zp["pull"] - base_res))
            assert no_patch_max_err == 0.0

        def _delta_pull(arm_obj: TokenizedArm, base_val: float, layer_idx: int, pos: list[int], vec: torch.Tensor) -> float:
            r = score_pull(model, arm_obj, device, patch_spec=(layer_idx, pos, vec))
            return float(r["pull"] - base_val)

        # Transplant arms on resolved(i)
        res_deltas["dense_same"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_same))
        res_deltas["dense_wrong"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_wrong))
        res_deltas[f"ablate_shared{k_primary}_from_same"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_same - d_same_k16))
        res_deltas[f"ablate_shared{k_primary}_from_wrong"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_wrong - d_wrong_k16))
        res_deltas[f"shared{k_primary}_only_same"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_same_k16))
        res_deltas[f"shared{k_primary}_only_wrong"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_wrong_k16))
        res_deltas[f"ablate_shared{k_secondary}_from_same"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_same - d_same_k32))
        res_deltas[f"ablate_shared{k_secondary}_from_wrong"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_wrong - d_wrong_k32))
        res_deltas[f"shared{k_secondary}_only_wrong"].append(_delta_pull(res_arm, base_res, pre_l, pos_res, d_wrong_k32))

        # Pass-through controls (layer == n_layers -> final_norm)
        res_deltas["pt_dense_same"].append(_delta_pull(res_arm, base_res, n_layers, pos_res, d_same))
        res_deltas["pt_dense_wrong"].append(_delta_pull(res_arm, base_res, n_layers, pos_res, d_wrong))
        res_deltas[f"pt_shared{k_primary}_only_wrong"].append(_delta_pull(res_arm, base_res, n_layers, pos_res, d_wrong_k16))

        # 4x norm-matched random controls
        rnd_d_vals, rnd_s_vals = [], []
        for s_i in range(N_RANDOM_SEEDS):
            rv_d = make_norm_matched_random(d_same, DEFAULT_SEED + pre_l * 10000 + idx * 100 + s_i)
            rv_s = make_norm_matched_random(d_wrong_k16, DEFAULT_SEED + pre_l * 10000 + idx * 100 + 50 + s_i)
            rnd_d_vals.append(_delta_pull(res_arm, base_res, pre_l, pos_res, rv_d))
            rnd_s_vals.append(_delta_pull(res_arm, base_res, pre_l, pos_res, rv_s))
        res_deltas["rand_dense_mean"].append(float(np.mean(rnd_d_vals)))
        res_deltas[f"rand_shared{k_primary}_wrong_mean"].append(float(np.mean(rnd_s_vals)))

        # Direct zero-clamp ablation of positive shared LOTO features on live(i) & resolved(i)
        clamp_live = _sparse_live_clamp_for_item(iid, "live", f_pos16)
        clamp_res = _sparse_live_clamp_for_item(iid, "resolved", f_pos16)
        live_ablate_live.append(_delta_pull(live_arm, base_live, pre_l, pos_live, clamp_live))
        live_ablate_res.append(_delta_pull(res_arm, base_res, pre_l, pos_res, clamp_res))
        live_ablate_pt_live.append(_delta_pull(live_arm, base_live, n_layers, pos_live, clamp_live))
        live_ablate_pt_res.append(_delta_pull(res_arm, base_res, n_layers, pos_res, clamp_res))
        rl_l, rl_r = [], []
        for s_i in range(N_RANDOM_SEEDS):
            rv_l = make_norm_matched_random(clamp_live, DEFAULT_SEED + pre_l * 20000 + idx * 100 + s_i)
            rv_r = make_norm_matched_random(clamp_res, DEFAULT_SEED + pre_l * 20000 + idx * 100 + 50 + s_i)
            rl_l.append(_delta_pull(live_arm, base_live, pre_l, pos_live, rv_l))
            rl_r.append(_delta_pull(res_arm, base_res, pre_l, pos_res, rv_r))
        live_ablate_rand_live.append(float(np.mean(rl_l)))
        live_ablate_rand_res.append(float(np.mean(rl_r)))

    arr = {k: np.array(v, dtype=np.float64) for k, v in res_deltas.items()}
    al_live = np.array(live_ablate_live, dtype=np.float64)
    al_res = np.array(live_ablate_res, dtype=np.float64)
    al_pt_live = np.array(live_ablate_pt_live, dtype=np.float64)
    al_pt_res = np.array(live_ablate_pt_res, dtype=np.float64)
    al_rnd_live = np.array(live_ablate_rand_live, dtype=np.float64)
    al_rnd_res = np.array(live_ablate_rand_res, dtype=np.float64)

    # Paired contrasts answering the core scientific questions
    contrasts = {
        "dense_same_vs_wrong": summarize_paired_vector(arr["dense_same"] - arr["dense_wrong"]),
        "dense_same_vs_rand": summarize_paired_vector(arr["dense_same"] - arr["rand_dense_mean"]),
        "dense_wrong_vs_rand": summarize_paired_vector(arr["dense_wrong"] - arr["rand_dense_mean"]),
        "dense_wrong_vs_pt": summarize_paired_vector(arr["dense_wrong"] - arr["pt_dense_wrong"]),
        f"shared{k_primary}_wrong_vs_rand": summarize_paired_vector(arr[f"shared{k_primary}_only_wrong"] - arr[f"rand_shared{k_primary}_wrong_mean"]),
        f"shared{k_primary}_wrong_vs_pt": summarize_paired_vector(arr[f"shared{k_primary}_only_wrong"] - arr[f"pt_shared{k_primary}_only_wrong"]),
        f"wrong_drop_after_ablate_shared{k_primary}": summarize_paired_vector(arr[f"ablate_shared{k_primary}_from_wrong"] - arr["dense_wrong"]),
        f"same_drop_after_ablate_shared{k_primary}": summarize_paired_vector(arr[f"ablate_shared{k_primary}_from_same"] - arr["dense_same"]),
        f"ablate_shared{k_primary}_same_still_beats_wrong": summarize_paired_vector(arr[f"ablate_shared{k_primary}_from_same"] - arr[f"ablate_shared{k_primary}_from_wrong"]),
        f"ablate_shared{k_primary}_wrong_vs_rand": summarize_paired_vector(arr[f"ablate_shared{k_primary}_from_wrong"] - arr["rand_dense_mean"]),
        f"ablate_shared{k_primary}_same_vs_rand": summarize_paired_vector(arr[f"ablate_shared{k_primary}_from_same"] - arr["rand_dense_mean"]),
        f"wrong_drop_after_ablate_shared{k_secondary}": summarize_paired_vector(arr[f"ablate_shared{k_secondary}_from_wrong"] - arr["dense_wrong"]),
        f"same_drop_after_ablate_shared{k_secondary}": summarize_paired_vector(arr[f"ablate_shared{k_secondary}_from_same"] - arr["dense_same"]),
        f"ablate_shared{k_secondary}_same_still_beats_wrong": summarize_paired_vector(arr[f"ablate_shared{k_secondary}_from_same"] - arr[f"ablate_shared{k_secondary}_from_wrong"]),
        f"ablate_shared{k_secondary}_wrong_vs_rand": summarize_paired_vector(arr[f"ablate_shared{k_secondary}_from_wrong"] - arr["rand_dense_mean"]),
        f"direct_clamp_pos{k_primary}_delta_abs_shift": summarize_paired_vector((al_live - al_res)),
        f"direct_clamp_pos{k_primary}_delta_abs_vs_rand": summarize_paired_vector((al_live - al_res) - (al_rnd_live - al_rnd_res)),
        f"direct_clamp_pos{k_primary}_delta_abs_vs_pt": summarize_paired_vector((al_live - al_res) - (al_pt_live - al_pt_res)),
        f"direct_clamp_pos{k_primary}_live_vs_rand": summarize_paired_vector(al_live - al_rnd_live),
    }

    # Optional last-token (-1) check (especially at L20 where 9B-it had sharp entity-specific peak)
    last_token_res = None
    if run_last_token_check:
        lt_same, lt_wrong, lt_ablate_same, lt_shared_same, lt_pt, lt_rnd = [], [], [], [], [], []
        for idx, ti in enumerate(tokenized_items):
            iid = ti.item["id"]
            ht = ti.item["absence_type"]
            donor_id = wrong_map[iid]
            res_arm = ti.arms["resolved"]
            base_res = base_pulls[iid]["resolved"]
            pos_last = [res_arm.prompt_len - 1]
            f_k16 = loto_feats[ht][f"signed_top{k_primary}"]

            d_s = (bridge_resids[iid]["live"][pre_l][-1:] - bridge_resids[iid]["resolved"][pre_l][-1:])
            d_w_raw = (bridge_resids[donor_id]["live"][pre_l][-1:] - bridge_resids[donor_id]["resolved"][pre_l][-1:])
            d_w, _ = align_and_scale_donor(d_w_raw, d_s)
            d_s_k16 = _sparse_delta_for_item(iid, f_k16)[-1:]

            lt_same.append(float(score_pull(model, res_arm, device, patch_spec=(pre_l, pos_last, d_s))["pull"] - base_res))
            lt_wrong.append(float(score_pull(model, res_arm, device, patch_spec=(pre_l, pos_last, d_w))["pull"] - base_res))
            lt_ablate_same.append(float(score_pull(model, res_arm, device, patch_spec=(pre_l, pos_last, d_s - d_s_k16))["pull"] - base_res))
            lt_shared_same.append(float(score_pull(model, res_arm, device, patch_spec=(pre_l, pos_last, d_s_k16))["pull"] - base_res))
            lt_pt.append(float(score_pull(model, res_arm, device, patch_spec=(n_layers, pos_last, d_s))["pull"] - base_res))
            rv_vals = [
                float(score_pull(model, res_arm, device, patch_spec=(pre_l, pos_last, make_norm_matched_random(d_s, DEFAULT_SEED + 99000 + idx * 10 + s_i)))["pull"] - base_res)
                for s_i in range(N_RANDOM_SEEDS)
            ]
            lt_rnd.append(float(np.mean(rv_vals)))

        a_s, a_w = np.array(lt_same), np.array(lt_wrong)
        a_as, a_ss = np.array(lt_ablate_same), np.array(lt_shared_same)
        a_pt, a_rn = np.array(lt_pt), np.array(lt_rnd)
        last_token_res = {
            "arms": {
                "dense_same": summarize_paired_vector(a_s),
                "dense_wrong": summarize_paired_vector(a_w),
                f"ablate_shared{k_primary}_from_same": summarize_paired_vector(a_as),
                f"shared{k_primary}_only_same": summarize_paired_vector(a_ss),
                "pass_through": summarize_paired_vector(a_pt),
                "rand_mean": summarize_paired_vector(a_rn),
            },
            "contrasts": {
                "dense_same_vs_wrong": summarize_paired_vector(a_s - a_w),
                "dense_same_vs_rand": summarize_paired_vector(a_s - a_rn),
                "ablate_shared_same_vs_wrong": summarize_paired_vector(a_as - a_w),
                "ablate_shared_same_vs_rand": summarize_paired_vector(a_as - a_rn),
                "same_drop_after_ablate_shared": summarize_paired_vector(a_as - a_s),
            },
        }

    elapsed = round(time.time() - t0, 1)
    print(
        f"[sae:{tag}] DONE ({elapsed}s) | dense_same={arr['dense_same'].mean():+.4f} "
        f"dense_wrong={arr['dense_wrong'].mean():+.4f} rand={arr['rand_dense_mean'].mean():+.4f} | "
        f"shared16_wrong={arr[f'shared{k_primary}_only_wrong'].mean():+.4f} "
        f"ablate16_wrong={arr[f'ablate_shared{k_primary}_from_wrong'].mean():+.4f} "
        f"ablate16_same={arr[f'ablate_shared{k_primary}_from_same'].mean():+.4f}",
        flush=True,
    )

    return {
        "spec": spec,
        "d_sae": d_sae,
        "elapsed_s": elapsed,
        "no_patch_max_abs_diff": float(no_patch_max_err),
        "recon_metrics": recon_metrics,
        "bridge_geometry": bridge_geom,
        "last_token_geometry": last_geom,
        "loto_selected_features": loto_feats,
        "mean_norm_ratio_same_k16": float(np.mean(norm_ratios_same_k16)),
        "mean_norm_ratio_wrong_k16": float(np.mean(norm_ratios_wrong_k16)),
        "bridge_causal": {
            "arms": {k: summarize_paired_vector(v) for k, v in arr.items()},
            "direct_clamp_pos16": {
                "live": summarize_paired_vector(al_live),
                "resolved": summarize_paired_vector(al_res),
                "pt_live": summarize_paired_vector(al_pt_live),
                "pt_resolved": summarize_paired_vector(al_pt_res),
                "rand_live": summarize_paired_vector(al_rnd_live),
                "rand_resolved": summarize_paired_vector(al_rnd_res),
            },
            "contrasts": contrasts,
            "per_item_dense_same": {iid: float(arr["dense_same"][i]) for i, iid in enumerate(item_ids)},
            "per_item_dense_wrong": {iid: float(arr["dense_wrong"][i]) for i, iid in enumerate(item_ids)},
            f"per_item_shared{k_primary}_only_wrong": {iid: float(arr[f"shared{k_primary}_only_wrong"][i]) for i, iid in enumerate(item_ids)},
            f"per_item_ablate_shared{k_primary}_from_wrong": {iid: float(arr[f"ablate_shared{k_primary}_from_wrong"][i]) for i, iid in enumerate(item_ids)},
            f"per_item_ablate_shared{k_primary}_from_same": {iid: float(arr[f"ablate_shared{k_primary}_from_same"][i]) for i, iid in enumerate(item_ids)},
        },
        "last_token_causal": last_token_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Absential v2 Gemma Scope 9B-IT 16k SAE Dissection")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID_PATH)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--k-primary", type=int, default=16)
    ap.add_argument("--k-secondary", type=int, default=32)
    args = ap.parse_args(argv)

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid, grid_sha = load_grid(args.grid, verify_frozen_sha=True)
    items = grid["items"]
    wrong_map = build_wrong_item_map(items)

    model, tok, meta = load_model_and_tokenizer(args.model, device=args.device, dtype_name=args.dtype)
    tokenized_items = prepare_tokenized_items(items, tok)
    pre_layers = [int(s["pre_block_layer"]) for s in DEFAULT_SAE_SPECS]

    print("[preflight] Running mandatory invariants...", flush=True)
    preflight = run_preflight(model, tokenized_items, pre_layers, args.device)
    print(f"[preflight] PASS: {preflight}", flush=True)

    # Baseline behavioral pulls (exact replication of Gate 0)
    print("[stage0] Scoring baseline pulls across 24 items x 3 arms...", flush=True)
    base_pulls: dict[str, dict[str, float]] = {}
    delta_abs_vec, delta_topic_vec = [], []
    for ti in tokenized_items:
        iid = ti.item["id"]
        base_pulls[iid] = {
            arm: float(score_pull(model, ti.arms[arm], args.device)["pull"])
            for arm in ARMS
        }
        delta_abs_vec.append(base_pulls[iid]["live"] - base_pulls[iid]["resolved"])
        delta_topic_vec.append(base_pulls[iid]["resolved"] - base_pulls[iid]["never_introduced"])
    behav_summary = {
        "delta_abs": summarize_paired_vector(np.array(delta_abs_vec)),
        "delta_topic": summarize_paired_vector(np.array(delta_topic_vec)),
    }
    print(
        f"[stage0] Δ_abs={behav_summary['delta_abs']['mean']:+.4f} "
        f"({behav_summary['delta_abs']['n_positive']}/24, p={behav_summary['delta_abs']['exact_p_gt']:.6f}) | "
        f"Δ_topic={behav_summary['delta_topic']['mean']:+.4f}",
        flush=True,
    )

    # Capture bridge-span pre-block residuals at the 4 SAE sites (+ L0 check)
    print(f"[stage1] Capturing bridge residuals at pre-block layers {pre_layers}...", flush=True)
    bridge_resids: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    for ti in tokenized_items:
        iid = ti.item["id"]
        bridge_resids[iid] = {
            arm: capture_selected_preblock_residuals(model, ti.arms[arm], pre_layers, args.device)
            for arm in ARMS
        }
        assert float((bridge_resids[iid]["live"][0] - bridge_resids[iid]["resolved"][0]).abs().max()) == 0.0
        assert float((bridge_resids[iid]["live"][0] - bridge_resids[iid]["never_introduced"][0]).abs().max()) == 0.0

    # Run SAE dissection per layer & checkpoint after each layer
    sae_results: dict[str, Any] = {}
    for spec in DEFAULT_SAE_SPECS:
        tag = spec["tag"]
        res = run_sae_layer_experiment(
            model, tokenized_items, base_pulls, wrong_map, bridge_resids, spec, args.device,
            k_primary=args.k_primary, k_secondary=args.k_secondary,
            run_last_token_check=(tag == "L20_it"),
        )
        sae_results[tag] = res
        (args.out_dir / f"checkpoint_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    summary = {
        "experiment": "absential_v2_sae_9b",
        "meta": meta,
        "grid_sha256": grid_sha,
        "code_sha256": sha256_file(Path(__file__)),
        "preflight": preflight,
        "behavioral_baseline": behav_summary,
        "wrong_item_map": wrong_map,
        "sae_layers": sae_results,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    out_path = args.out_dir / "absential_v2_sae_9b_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[done] Wrote {out_path} ({summary['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
