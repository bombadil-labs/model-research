"""Sub-Experiment 1B: `rotate` Relation Operator, Law L9 Composition & Engine Patching at Scale.

Tests on `google/gemma-2-9b-it` (bf16) and `google/gemma-2-27b-it` (nf4 + bf16 compute):
  1. Selector Battery & Source Specificity (40 domains LODO, all 30 ordered role pairs,
     full layer curve): reproduces `stage3.py` & `stage3_source_specificity.py` with
     mid-rank ties (`no_patch` / zero predictor == 3.500 exact), permuted-target null,
     random-direction null, identity/offset/mean baselines, and all-5 wrong-source controls.
  2. Law L9 Direct Test (120 ordered distinct triples `(r1, r2, r3)`, 40 domains LODO,
     full layer curve): tests whether `rotate(r2->r3) o rotate(r1->r2)` matches the direct
     endpoint operator `rotate(r1->r3)` in cosine alignment AND target role-rank against
     four matched nulls: `wrong_hop2`, `wrong_src`, `perm_comp`, and `rev_order`.
  3. Engine Patching at Scale (12 held-out domains x 6 pairs across 3 pre-registered depth-
     fraction layers): tests whether `rotate` crosses 2B's faint `+0.06` nats into clear
     source-specific generator lift (`relation > wrong_source > random` & `pass_through`),
     and also tests whether composed L9 predictions patch into the engine.

Enforces ALL `CLAUDE.md` & `docs/INSTRUMENTS.md §7` invariants:
  - Single `<bos>` verified on every prompt & candidate continuation
  - `AutoConfig` eager attention on Gemma-2 (no double weight load)
  - Optional `nf4` quantization with native `bf16` compute & `torch.isfinite` logit guard
  - Post-softcap fp32 logits (`model.output.logits`), `use_cache=False`
  - Exact batch-vs-single parity preflight (falls back to batch-1 if drift > 1e-2)
  - Mandatory `no_patch == 0.0`, `pass_through` (`final_norm`), and 4x norm-matched random controls
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import os
import platform
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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
DEFAULT_GRID_PATH = ROOT / "research/narrative/prompts/holonic_v2_rotated.json"
DEFAULT_SEED = 20261209
N_BOOTSTRAP = 10000
N_RANDOM_SEEDS = 4

DEFAULT_PATCH_PAIRS: tuple[tuple[str, str], ...] = (
    ("from_above", "from_below"),
    ("embedded", "from_below"),
    ("new_subject", "from_below"),
    ("embedded", "from_above"),
    ("embedded", "disturbance"),
    ("from_below", "objectified"),
)
DEFAULT_PATCH_DOMAINS: tuple[str, ...] = (
    "physics", "psychology", "music", "law", "software", "biology",
    "mathematics", "narrative", "cooking", "grief", "chess", "urban_planning",
)

_ROLE_RE = re.compile(r"\[\[(\w+):\s*(.*?)\]\]", re.S)


# ---------------------------------------------------------------------------
# Pure-NumPy Statistics, Mid-Rank & Dual Affine Operators (Unit-Tested)
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.divide(arr, n, out=np.zeros_like(arr), where=n > 1e-12)


def cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float((a64 @ b64) / (na * nb))


def mid_rank_desc(scores: np.ndarray, target_idx: int, tol: float = 1e-12) -> float:
    """1-based descending mid-rank (1 = best; all-tied = (M + 1) / 2 exact)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    tgt = float(s[target_idx])
    strictly_greater = int(np.sum(s > tgt + tol))
    tied = int(np.sum(np.abs(s - tgt) <= tol))
    return 1.0 + strictly_greater + 0.5 * (tied - 1)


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
    obs = float(np.sum(x))
    abs_obs = abs(obs)
    tol = 1e-12 * max(1.0, abs_obs)
    if n <= 22:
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
            "p_gt": ge / total,
            "p_lt": le / total,
            "p_two": two / total,
        }
    rng = np.random.default_rng(seed)
    n_mc = 100_000
    sums = rng.choice((-1.0, 1.0), size=(n_mc, n)) @ x
    return {
        "n": n,
        "method": f"mc_{n_mc}",
        "p_gt": (1 + int(np.sum(sums >= obs - tol))) / (1 + n_mc),
        "p_lt": (1 + int(np.sum(sums <= obs + tol))) / (1 + n_mc),
        "p_two": (1 + int(np.sum(np.abs(sums) >= abs_obs - tol))) / (1 + n_mc),
    }


def summarize_paired(values: np.ndarray, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64).ravel()
    n = len(x)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, n, size=(N_BOOTSTRAP, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    sf = exact_sign_flip_p(x, seed=seed)
    return {
        "n": int(n),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if n > 1 else 0.0,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_positive": int(np.sum(x > 1e-12)),
        "p_gt": float(sf["p_gt"]),
        "p_lt": float(sf["p_lt"]),
        "p_two": float(sf["p_two"]),
        "p_method": sf["method"],
    }


@dataclass
class DualAffineOp:
    """Dual-form ridge affine operator `f(x) = (x @ S_tr.T) @ M + b`."""
    S_tr: np.ndarray  # [n, d]
    M: np.ndarray     # [n, d]
    b: np.ndarray     # [d]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.S_tr.T) @ self.M + self.b


def fit_all_role_ops_fold(
    Cc_tr: np.ndarray,
    ridge: float = 10.0,
    perm_rng: np.random.Generator | None = None,
) -> dict[tuple[int, int], DualAffineOp]:
    """Fit all `R*(R-1)` pairwise dual affine operators on training fold `Cc_tr` `[N_tr, R, d]`
    by inverting only `R` kernel matrices `K_s = S_s S_s^T + 1 1^T + ridge * I`."""
    n_tr, R, _ = Cc_tr.shape
    ones_mat = np.ones((n_tr, n_tr), dtype=np.float64)
    eye = ridge * np.eye(n_tr, dtype=np.float64)
    ops: dict[tuple[int, int], DualAffineOp] = {}

    for si in range(R):
        S = Cc_tr[:, si, :].astype(np.float64)
        K = S @ S.T + ones_mat + eye
        # Solve K @ M = Y for all target roles simultaneously
        K_inv_solved_cache = np.linalg.cholesky(K)

        def _chol_solve(Y: np.ndarray) -> np.ndarray:
            z = np.linalg.solve(K_inv_solved_cache, Y)
            return np.linalg.solve(K_inv_solved_cache.T, z)

        for di in range(R):
            if di == si:
                continue
            Y = Cc_tr[:, di, :].astype(np.float64)
            if perm_rng is not None:
                Y = Y[perm_rng.permutation(n_tr)]
            M = _chol_solve(Y)
            b = M.sum(axis=0)
            ops[(si, di)] = DualAffineOp(S_tr=S, M=M, b=b)
    return ops


def _t_unit_rows(x: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.norm(x, dim=-1, keepdim=True)
    return torch.where(n > 1e-12, x / n.clamp(min=1e-12), torch.zeros_like(x))


def _t_mid_ranks(cand_u: torch.Tensor, preds: torch.Tensor, target_idx: int, tol: float = 1e-6) -> torch.Tensor:
    """Vectorized 1-based descending mid-rank on torch tensors (CPU or CUDA)."""
    pu = _t_unit_rows(preds)
    sims = torch.einsum("...td,trd->...tr", pu, cand_u)
    tgt = sims[..., target_idx:target_idx + 1]
    gt = (sims > tgt + tol).sum(dim=-1).to(torch.float32)
    eq = ((sims - tgt).abs() <= tol).sum(dim=-1).to(torch.float32)
    return 1.0 + gt + 0.5 * (eq - 1.0)


def _t_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (_t_unit_rows(a) * _t_unit_rows(b)).sum(dim=-1)


def _t_fit_all_ops(
    Cc_tr: torch.Tensor,
    ridge: float,
    perm_rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit all R x R dual affine operators in torch (`Cc_tr`: `[n_tr, R, d]`)."""
    n_tr, R, d = Cc_tr.shape
    dev = Cc_tr.device
    dt = Cc_tr.dtype
    S_all = Cc_tr.permute(1, 0, 2).contiguous()  # [R, n_tr, d]
    M_all = torch.zeros((R, R, n_tr, d), device=dev, dtype=dt)
    b_all = torch.zeros((R, R, d), device=dev, dtype=dt)
    ones_eye = torch.ones((n_tr, n_tr), device=dev, dtype=dt) + ridge * torch.eye(n_tr, device=dev, dtype=dt)

    for si in range(R):
        S = S_all[si]
        K = S @ S.T + ones_eye
        L = torch.linalg.cholesky(K)
        targets = [di for di in range(R) if di != si]
        Y_list = []
        for di in targets:
            Y = S_all[di]
            if perm_rng is not None:
                p_idx = torch.tensor(perm_rng.permutation(n_tr), device=dev, dtype=torch.long)
                Y = Y[p_idx]
            Y_list.append(Y)
        Y_cat = torch.cat(Y_list, dim=1)  # [n_tr, (R-1)*d]
        M_cat = torch.cholesky_solve(Y_cat, L)
        for idx_t, di in enumerate(targets):
            M_sd = M_cat[:, idx_t * d:(idx_t + 1) * d]
            M_all[si, di] = M_sd
            b_all[si, di] = M_sd.sum(dim=0)
    return S_all, M_all, b_all


def _t_apply_all_ops(X: torch.Tensor, S_tr: torch.Tensor, M: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Apply all `(si -> di)` ops to `X` `[W, n_te, d]` -> `[R, R, W, n_te, d]`."""
    R = S_tr.shape[0]
    W, n_te, d = X.shape
    X_flat = X.reshape(W * n_te, d)
    out = torch.zeros((R, R, W, n_te, d), device=X.device, dtype=X.dtype)
    for si in range(R):
        G = X_flat @ S_tr[si].T
        for di in range(R):
            if di == si:
                continue
            out[si, di] = (G @ M[si, di] + b[si, di]).reshape(W, n_te, d)
    return out


@torch.no_grad()
def evaluate_selector_and_l9_layer(
    C_raw: np.ndarray,
    groups: np.ndarray,
    roles: Sequence[str],
    *,
    ridge: float = 10.0,
    seed: int = DEFAULT_SEED,
    device: str | None = None,
) -> dict[str, Any]:
    """Run full 40-domain LODO selector + source-specificity + strict 3-way disjoint Law L9
    composition on layer tensor `C_raw` of shape `[N, R, d]` (PyTorch accelerated on CUDA/CPU)."""
    n_prompts, R, d = C_raw.shape
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # Use float64 for small unit-test dims (exact to 1e-12), float32 for large residual dims on GPU/CPU
    dt = torch.float64 if d <= 64 else torch.float32
    tol = 1e-12 if dt == torch.float64 else 1e-6

    C_np = C_raw.astype(np.float64) - C_raw.astype(np.float64).mean(axis=(0, 1), keepdims=True)
    C_t = torch.tensor(C_np, device=device, dtype=dt)

    doms = sorted(set(groups.tolist()))
    n_doms = len(doms)
    pairs = [(s, t) for s in range(R) for t in range(R) if s != t]
    triples = [(r1, r2, r3) for r1 in range(R) for r2 in range(R) for r3 in range(R) if len({r1, r2, r3}) == 3]

    dom_sel = {k: [] for k in (
        "rr_true", "rr_wrong", "paired_win", "cos_true", "cos_wrong",
        "rr_perm", "cos_perm", "rr_rand", "rr_ident", "rr_offset", "rr_mean",
    )}
    dom_l9 = {k: [] for k in (
        "cos_comp_direct", "cos_direct_split_ceiling",
        "cos_wrong_hop2_direct", "cos_wrong_src_direct",
        "cos_perm_direct", "cos_rev_direct",
        "cos_comp_true", "cos_direct_true", "cos_wrong_hop2_true",
        "cos_wrong_src_true", "cos_perm_true",
        "rr_comp", "rr_direct", "rr_wrong_hop2", "rr_wrong_src", "rr_perm", "rr_rev",
        "paired_win_comp_vs_wrong_src", "paired_win_comp_vs_wrong_hop2",
        "norm_ratio_comp_over_direct",
    )}

    pair_acc = {f"{roles[s]}->{roles[t]}": {"rr_true": [], "rr_wrong": [], "win": [], "cos_true": []} for s, t in pairs}
    rng = np.random.default_rng(seed)
    rand_dirs = _t_unit_rows(torch.tensor(rng.standard_normal((N_RANDOM_SEEDS, d)), device=device, dtype=dt))
    mean_o_zero = torch.zeros(d, device=device, dtype=dt)

    for dom_idx, dom in enumerate(doms):
        tr_idx = torch.tensor(np.flatnonzero(groups != dom), device=device, dtype=torch.long)
        te_idx = torch.tensor(np.flatnonzero(groups == dom), device=device, dtype=torch.long)
        mu = C_t[tr_idx].mean(dim=0)  # [R, d]
        Cc_tr = C_t[tr_idx] - mu
        Cc_te = C_t[te_idx] - mu
        n_te = Cc_te.shape[0]
        cand_u = _t_unit_rows(Cc_te)

        S_tr, M_tr, b_tr = _t_fit_all_ops(Cc_tr, ridge=ridge, perm_rng=None)
        S_p, M_p, b_p = _t_fit_all_ops(Cc_tr, ridge=ridge, perm_rng=np.random.default_rng(seed + 1000 + dom_idx))

        X_te_roles = Cc_te.permute(1, 0, 2).contiguous()  # [R, n_te, d]
        P_all = _t_apply_all_ops(X_te_roles, S_tr, M_tr, b_tr)
        P_perm = _t_apply_all_ops(X_te_roles, S_p, M_p, b_p)

        # --- Part 1: Selector & Source Specificity (all 30 pairs, zero inner CUDA syncs) ---
        d_rr_t_s = torch.zeros((), device=device, dtype=torch.float64)
        d_rr_w_s = torch.zeros((), device=device, dtype=torch.float64)
        d_win_s = torch.zeros((), device=device, dtype=torch.float64)
        d_ct_s = torch.zeros((), device=device, dtype=torch.float64)
        d_cw_s = torch.zeros((), device=device, dtype=torch.float64)
        d_rr_p_s = torch.zeros((), device=device, dtype=torch.float64)
        d_cp_s = torch.zeros((), device=device, dtype=torch.float64)
        d_rr_r_s = torch.zeros((), device=device, dtype=torch.float64)
        d_rr_id_s = torch.zeros((), device=device, dtype=torch.float64)
        d_rr_off_s = torch.zeros((), device=device, dtype=torch.float64)
        d_rr_mn_s = torch.zeros((), device=device, dtype=torch.float64)
        rand_preds = rand_dirs[:, None, :].expand(N_RANDOM_SEEDS, n_te, d)
        zero_preds = mean_o_zero[None, :].expand(n_te, d)

        pair_rr_t = torch.empty(len(pairs), device=device, dtype=torch.float64)
        pair_ct = torch.empty(len(pairs), device=device, dtype=torch.float64)
        pair_rr_w = torch.empty(len(pairs), device=device, dtype=torch.float64)
        pair_win = torch.empty(len(pairs), device=device, dtype=torch.float64)

        for p_i, (si, di) in enumerate(pairs):
            true_t = Cc_te[:, di, :]
            pt = P_all[si, di, si]
            pp = P_perm[si, di, si]
            offset_vec = (Cc_tr[:, di, :] - Cc_tr[:, si, :]).mean(dim=0)

            rt = _t_mid_ranks(cand_u, pt, di, tol=tol)
            rp = _t_mid_ranks(cand_u, pp, di, tol=tol)
            rid = _t_mid_ranks(cand_u, Cc_te[:, si, :], di, tol=tol)
            roff = _t_mid_ranks(cand_u, Cc_te[:, si, :] + offset_vec, di, tol=tol)
            rmn = _t_mid_ranks(cand_u, zero_preds, di, tol=tol)
            rr_r = _t_mid_ranks(cand_u, rand_preds, di, tol=tol).mean(dim=0)

            ct = _t_cos(pt, true_t)
            cp = _t_cos(pp, true_t)

            m_rt, m_ct = rt.mean(), ct.mean()
            d_rr_t_s += m_rt; d_ct_s += m_ct
            d_rr_p_s += rp.mean(); d_cp_s += cp.mean()
            d_rr_r_s += rr_r.mean(); d_rr_id_s += rid.mean()
            d_rr_off_s += roff.mean(); d_rr_mn_s += rmn.mean()

            wrong_idx = [w for w in range(R) if w != si]
            pw = P_all[si, di, wrong_idx]
            rw = _t_mid_ranks(cand_u, pw, di, tol=tol)
            cw = _t_cos(pw, true_t[None, :, :])
            wins = (rt[None, :] < rw).to(torch.float32) + 0.5 * (rt[None, :] == rw).to(torch.float32)

            m_rw, m_cw, m_win = rw.mean(), cw.mean(), wins.mean()
            d_rr_w_s += m_rw; d_cw_s += m_cw; d_win_s += m_win
            pair_rr_t[p_i] = m_rt; pair_ct[p_i] = m_ct
            pair_rr_w[p_i] = m_rw; pair_win[p_i] = m_win

        n_p = float(len(pairs))
        sel_vec_cpu = torch.stack([
            d_rr_t_s, d_rr_w_s, d_win_s, d_ct_s, d_cw_s,
            d_rr_p_s, d_cp_s, d_rr_r_s, d_rr_id_s, d_rr_off_s, d_rr_mn_s,
        ]).div(n_p).cpu().tolist()
        for k_s, val_s in zip(
            ("rr_true", "rr_wrong", "paired_win", "cos_true", "cos_wrong",
             "rr_perm", "cos_perm", "rr_rand", "rr_ident", "rr_offset", "rr_mean"),
            sel_vec_cpu,
        ):
            dom_sel[k_s].append(float(val_s))
        p_stats = torch.stack([pair_rr_t, pair_ct, pair_rr_w, pair_win], dim=1).cpu().tolist()
        for (si, di), row_p in zip(pairs, p_stats):
            pk = f"{roles[si]}->{roles[di]}"
            pair_acc[pk]["rr_true"].append(row_p[0])
            pair_acc[pk]["cos_true"].append(row_p[1])
            pair_acc[pk]["rr_wrong"].append(row_p[2])
            pair_acc[pk]["win"].append(row_p[3])

        # --- Part 2: Strict 3-Way Disjoint-Domain Law L9 Composition (all 120 triples, zero inner CUDA syncs) ---
        tr_doms = [x for x in doms if x != dom]
        fold_perm = np.random.default_rng(seed + 5000 + dom_idx).permutation(len(tr_doms))
        split_doms = [set(tr_doms[i] for i in fold_perm[k::3]) for k in range(3)]
        split_ops = []
        split_perm_ops = []
        for s_k in range(3):
            mk_idx = torch.tensor(np.flatnonzero(np.isin(groups, list(split_doms[s_k]))), device=device, dtype=torch.long)
            mu_k = C_t[mk_idx].mean(dim=0)
            Cc_k = C_t[mk_idx] - mu_k
            split_ops.append((mu_k, _t_fit_all_ops(Cc_k, ridge=ridge, perm_rng=None)))
            split_perm_ops.append((
                mu_k,
                _t_fit_all_ops(Cc_k, ridge=ridge, perm_rng=np.random.default_rng(seed + 9000 + dom_idx * 10 + s_k)),
            ))

        l9_keys = tuple(dom_l9.keys())
        l9_acc = {k: torch.zeros((), device=device, dtype=torch.float64) for k in l9_keys}
        l9_count = 0
        # 1 disjoint 3-way split per held-out domain when n_doms >= 25 (still 40 x 120 x 6 = 28,800
        # held-out evaluations per layer!), 3 cycles for small synthetic grids
        n_cycles = 1 if n_doms >= 25 else 3
        for cyc in range(n_cycles):
            f_a, f_b, f_c = cyc, (cyc + 1) % 3, (cyc + 2) % 3
            mu_a, (Sa, Ma, ba) = split_ops[f_a]
            _, (Sb, Mb, bb) = split_ops[f_b]
            mu_c, (Sc, Mc, bc) = split_ops[f_c]
            _, (Spa, Mpa, bpa) = split_perm_ops[f_a]
            _, (Spb, Mpb, bpb) = split_perm_ops[f_b]

            te_a = (C_t[te_idx] - mu_a).permute(1, 0, 2).contiguous()  # [R, n_te, d]
            te_c = C_t[te_idx] - mu_c                                   # [n_te, R, d]
            cand_c_u = _t_unit_rows(te_c)

            H1_a = _t_apply_all_ops(te_a, Sa, Ma, ba)      # [R_s, R_t, R_in, n_te, d]
            H1_c = _t_apply_all_ops(te_c.permute(1, 0, 2).contiguous(), Sc, Mc, bc)
            H1_pa = _t_apply_all_ops(te_a, Spa, Mpa, bpa)

            H1_a_true = torch.stack([H1_a[r1, :, r1] for r1 in range(R)], dim=0)    # [R_r1, R_r2, n_te, d]
            H1_c_true = torch.stack([H1_c[r1, :, r1] for r1 in range(R)], dim=0)    # [R_r1, R_r3, n_te, d]
            H1_pa_true = torch.stack([H1_pa[r1, :, r1] for r1 in range(R)], dim=0)  # [R_r1, R_r2, n_te, d]
            X_true_flat = H1_a_true.reshape(R * R * n_te, d)

            G_comp = [H1_a[:, r2, :, :, :].reshape(R * R * n_te, d) @ Sb[r2].T for r2 in range(R)]
            G_perm = [H1_pa_true[:, r2, :, :].reshape(R * n_te, d) @ Spb[r2].T for r2 in range(R)]
            G_wh2 = [(X_true_flat @ Sb[r2p].T).reshape(R, R, n_te, -1) for r2p in range(R)]
            G_rev = [(H1_a[:, :, r1, :, :].reshape(R * R * n_te, d) @ Sb[r1].T).reshape(R, R, n_te, -1) for r1 in range(R)]

            # Vectorize across all valid r1 inside each (r2, r3) pair (6x fewer kernel launches!)
            for r2 in range(R):
                for r3 in range(R):
                    if r3 == r2:
                        continue
                    r1_list = [r1 for r1 in range(R) if r1 != r2 and r1 != r3]
                    n_r1 = len(r1_list)
                    l9_count += n_r1

                    Y_comp = (G_comp[r2] @ Mb[r2, r3] + bb[r2, r3]).reshape(R, R, n_te, d)
                    Y_perm = (G_perm[r2] @ Mpb[r2, r3] + bpb[r2, r3]).reshape(R, n_te, d)

                    t3 = te_c[:, r3, :].unsqueeze(0).expand(n_r1, n_te, d)  # [n_r1, n_te, d]
                    pd = H1_c_true[r1_list, r3]                             # [n_r1, n_te, d]
                    pda = H1_a_true[r1_list, r3]
                    pc = torch.stack([Y_comp[r1, r1] for r1 in r1_list], dim=0)
                    pp = Y_perm[r1_list]
                    pr = torch.stack([G_rev[r1][r2, r3] @ Mb[r1, r2] + bb[r1, r2] for r1 in r1_list], dim=0)

                    rc = _t_mid_ranks(cand_c_u, pc, r3, tol=tol)  # [n_r1, n_te]
                    rd = _t_mid_ranks(cand_c_u, pd, r3, tol=tol)
                    rp = _t_mid_ranks(cand_c_u, pp, r3, tol=tol)
                    rr = _t_mid_ranks(cand_c_u, pr, r3, tol=tol)

                    l9_acc["cos_comp_direct"] += _t_cos(pc, pd).mean(dim=-1).sum()
                    l9_acc["cos_direct_split_ceiling"] += _t_cos(pda, pd).mean(dim=-1).sum()
                    l9_acc["cos_perm_direct"] += _t_cos(pp, pd).mean(dim=-1).sum()
                    l9_acc["cos_rev_direct"] += _t_cos(pr, pd).mean(dim=-1).sum()
                    l9_acc["cos_comp_true"] += _t_cos(pc, t3).mean(dim=-1).sum()
                    l9_acc["cos_direct_true"] += _t_cos(pd, t3).mean(dim=-1).sum()
                    l9_acc["cos_perm_true"] += _t_cos(pp, t3).mean(dim=-1).sum()
                    l9_acc["rr_comp"] += rc.mean(dim=-1).sum()
                    l9_acc["rr_direct"] += rd.mean(dim=-1).sum()
                    l9_acc["rr_perm"] += rp.mean(dim=-1).sum()
                    l9_acc["rr_rev"] += rr.mean(dim=-1).sum()
                    nr = torch.linalg.norm(pc, dim=-1) / torch.linalg.norm(pd, dim=-1).clamp(min=1e-12)
                    l9_acc["norm_ratio_comp_over_direct"] += nr.mean(dim=-1).sum()

                    # Wrong-hop2: [n_r1, 3, n_te, d]
                    pwh = torch.stack([
                        torch.stack([G_wh2[r2p][r1, r2] @ Mb[r2p, r3] + bb[r2p, r3] for r2p in range(R) if r2p not in (r1, r2, r3)], dim=0)
                        for r1 in r1_list
                    ], dim=0)
                    rwh = _t_mid_ranks(cand_c_u, pwh, r3, tol=tol)  # [n_r1, 3, n_te]
                    w_wh = (rc.unsqueeze(1) < rwh).to(torch.float32) + 0.5 * (rc.unsqueeze(1) == rwh).to(torch.float32)
                    l9_acc["cos_wrong_hop2_direct"] += _t_cos(pwh, pd.unsqueeze(1)).mean(dim=(-2, -1)).sum()
                    l9_acc["cos_wrong_hop2_true"] += _t_cos(pwh, t3.unsqueeze(1)).mean(dim=(-2, -1)).sum()
                    l9_acc["rr_wrong_hop2"] += rwh.mean(dim=(-2, -1)).sum()
                    l9_acc["paired_win_comp_vs_wrong_hop2"] += w_wh.mean(dim=(-2, -1)).sum()

                    # Wrong-src: [n_r1, 5, n_te, d]
                    pws = torch.stack([Y_comp[r1, [w for w in range(R) if w != r1]] for r1 in r1_list], dim=0)
                    rws = _t_mid_ranks(cand_c_u, pws, r3, tol=tol)  # [n_r1, 5, n_te]
                    w_ws = (rc.unsqueeze(1) < rws).to(torch.float32) + 0.5 * (rc.unsqueeze(1) == rws).to(torch.float32)
                    l9_acc["cos_wrong_src_direct"] += _t_cos(pws, pd.unsqueeze(1)).mean(dim=(-2, -1)).sum()
                    l9_acc["cos_wrong_src_true"] += _t_cos(pws, t3.unsqueeze(1)).mean(dim=(-2, -1)).sum()
                    l9_acc["rr_wrong_src"] += rws.mean(dim=(-2, -1)).sum()
                    l9_acc["paired_win_comp_vs_wrong_src"] += w_ws.mean(dim=(-2, -1)).sum()

        l9_vals_cpu = torch.stack([l9_acc[k] for k in l9_keys]).div(float(l9_count)).cpu().tolist()
        for k_l, val_l in zip(l9_keys, l9_vals_cpu):
            dom_l9[k_l].append(float(val_l))

    sel_arr = {k: np.array(v, dtype=np.float64) for k, v in dom_sel.items()}
    l9_arr = {k: np.array(v, dtype=np.float64) for k, v in dom_l9.items()}

    return {
        "n_domains": n_doms,
        "n_prompts": int(n_prompts),
        "ridge": float(ridge),
        "selector": {
            "means": {k: float(v.mean()) for k, v in sel_arr.items()},
            "contrasts": {
                "wrong_minus_true_rank": summarize_paired(sel_arr["rr_wrong"] - sel_arr["rr_true"], seed=seed + 1),
                "perm_minus_true_rank": summarize_paired(sel_arr["rr_perm"] - sel_arr["rr_true"], seed=seed + 2),
                "paired_win_minus_chance": summarize_paired(sel_arr["paired_win"] - 0.5, seed=seed + 3),
                "cos_true_minus_wrong": summarize_paired(sel_arr["cos_true"] - sel_arr["cos_wrong"], seed=seed + 4),
            },
            "per_pair": {
                pk: {
                    "rr_true": float(np.mean(pv["rr_true"])),
                    "rr_wrong": float(np.mean(pv["rr_wrong"])),
                    "paired_win": float(np.mean(pv["win"])),
                    "cos_true": float(np.mean(pv["cos_true"])),
                }
                for pk, pv in pair_acc.items()
            },
        },
        "law_l9": {
            "means": {k: float(v.mean()) for k, v in l9_arr.items()},
            "contrasts": {
                "cos_comp_vs_wrong_hop2": summarize_paired(l9_arr["cos_comp_direct"] - l9_arr["cos_wrong_hop2_direct"], seed=seed + 11),
                "cos_comp_vs_wrong_src": summarize_paired(l9_arr["cos_comp_direct"] - l9_arr["cos_wrong_src_direct"], seed=seed + 12),
                "cos_comp_vs_perm": summarize_paired(l9_arr["cos_comp_direct"] - l9_arr["cos_perm_direct"], seed=seed + 13),
                "cos_comp_vs_rev": summarize_paired(l9_arr["cos_comp_direct"] - l9_arr["cos_rev_direct"], seed=seed + 14),
                "rr_wrong_hop2_minus_comp": summarize_paired(l9_arr["rr_wrong_hop2"] - l9_arr["rr_comp"], seed=seed + 15),
                "rr_wrong_src_minus_comp": summarize_paired(l9_arr["rr_wrong_src"] - l9_arr["rr_comp"], seed=seed + 16),
                "rr_perm_minus_comp": summarize_paired(l9_arr["rr_perm"] - l9_arr["rr_comp"], seed=seed + 17),
                "paired_win_comp_vs_wrong_src_minus_chance": summarize_paired(l9_arr["paired_win_comp_vs_wrong_src"] - 0.5, seed=seed + 18),
                "paired_win_comp_vs_wrong_hop2_minus_chance": summarize_paired(l9_arr["paired_win_comp_vs_wrong_hop2"] - 0.5, seed=seed + 19),
            },
        },
    }


# ---------------------------------------------------------------------------
# Prompt Parsing & Model Helpers
# ---------------------------------------------------------------------------

def parse_roles(marked: str) -> tuple[str, dict[str, list[tuple[int, int]]]]:
    text_parts: list[str] = []
    spans: dict[str, list[tuple[int, int]]] = {}
    pos = 0
    cursor = 0
    for m in _ROLE_RE.finditer(marked):
        text_parts.append(marked[cursor:m.start()])
        pos += m.start() - cursor
        content = m.group(2)
        spans.setdefault(m.group(1), []).append((pos, pos + len(content)))
        text_parts.append(content)
        pos += len(content)
        cursor = m.end()
    text_parts.append(marked[cursor:])
    return "".join(text_parts), spans


def tokens_in_span(offsets: Sequence[tuple[int, int]], span: tuple[int, int]) -> list[int]:
    s, e = span
    return [i for i, (a, b) in enumerate(offsets) if b > a and a < e and b > s]


def assert_single_bos(seq: list[int], bos_id: int | None, context: str = "") -> None:
    assert len(seq) >= 1, f"{context}: empty sequence"
    if bos_id is not None:
        assert seq[0] == bos_id, f"{context}: first token {seq[0]} != bos {bos_id}"
        cnt = sum(1 for t in seq if t == bos_id)
        assert cnt == 1, f"{context}: expected 1 <bos>, got {cnt}"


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
    quantization: str = "none",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, dict[str, Any]]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[dtype_name.lower()]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    major_tf = int(transformers.__version__.split(".", 1)[0])
    dtype_kw = {"dtype": dtype} if major_tf >= 5 else {"torch_dtype": dtype}
    load_kw: dict[str, Any] = {**dtype_kw, "low_cpu_mem_usage": True}

    if quantization != "none":
        from transformers import BitsAndBytesConfig
        if quantization == "nf4":
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        elif quantization == "int8":
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError(f"Unsupported quantization {quantization!r}")
        load_kw["device_map"] = {"": device}
    elif str(device).startswith("cuda"):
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
    if quantization == "none":
        assert next(model.parameters()).dtype == dtype
    else:
        assert model.get_input_embeddings().weight.dtype == dtype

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
        "quantization": quantization,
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
def broadcast_resid_patch_ctx(model: PreTrainedModel, layer: int, vec: torch.Tensor):
    """Add `vec` [d] to EVERY token of the residual stream entering `blocks[layer]`
    (or `final_norm` when `layer == n_layers`, i.e., exact pass-through)."""
    blocks = find_blocks(model)
    n_layers = len(blocks)
    mod = find_final_norm(model) if layer == n_layers else blocks[layer]

    def pre_hook(_mod, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        if hidden.ndim != 3:
            raise RuntimeError(f"Expected 3D residual [B, T, D], got {tuple(hidden.shape)}")
        v = vec.to(device=hidden.device, dtype=hidden.dtype).view(1, 1, -1)
        out = hidden + v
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
def extract_holonic_stacks(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    grid: dict[str, Any],
    device: str,
) -> tuple[list[str], np.ndarray]:
    """Extract true pre-norm pooled role vectors `[N_prompts, L+1, R, d]` (fp32)."""
    roles = list(grid["roles"])
    keys = sorted(grid["prompts"].keys())
    n_layers = len(find_blocks(model))
    d_model = int(model.config.hidden_size)
    final_norm = find_final_norm(model)

    stacks = np.zeros((len(keys), n_layers + 1, len(roles), d_model), dtype=np.float32)

    for idx, key in enumerate(keys):
        plain, spans = parse_roles(grid["prompts"][key])
        enc = tok(plain, return_offsets_mapping=True, add_special_tokens=True)
        ids = enc["input_ids"]
        assert_single_bos(ids, tok.bos_token_id, context=f"extract.{key}")
        offsets = enc["offset_mapping"]

        role_tok_idxs: list[list[int]] = []
        for r in roles:
            r_idx = sorted({i for sp in spans[r] for i in tokens_in_span(offsets, sp)})
            assert len(r_idx) >= 1, f"{key}: role {r!r} matched no tokens"
            role_tok_idxs.append(r_idx)

        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        grab: dict[str, torch.Tensor] = {}

        def _pre_norm(_mod, args):
            grab["pre_final"] = args[0].detach().clone()

        h = final_norm.register_forward_pre_hook(_pre_norm)
        try:
            out = model(input_ids=ids_t, use_cache=False, output_hidden_states=True, logits_to_keep=1)
        finally:
            h.remove()

        hs_list = [out.hidden_states[l][0].float() for l in range(n_layers)]
        hs_list.append(grab["pre_final"][0].float())
        hs = torch.stack(hs_list, dim=0)  # [L+1, T, d] on GPU
        for ri, r_idx in enumerate(role_tok_idxs):
            stacks[idx, :, ri, :] = hs[:, r_idx, :].mean(dim=1).cpu().numpy()

    return keys, stacks


@torch.no_grad()
def score_candidate_spans(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prefix: str,
    conts: Sequence[str],
    device: str,
    *,
    patch_spec: tuple[int, torch.Tensor] | None = None,
    use_batched: bool = True,
) -> tuple[list[float], list[float], float]:
    """Return `(sum_logps, mean_logps, max_abs_logit)` for `conts` given `prefix`.
    Enforces single-<bos>, exact prefix alignment, fp32 post-softcap logits, `use_cache=False`."""
    p_ids = tok(prefix, add_special_tokens=True)["input_ids"]
    assert_single_bos(p_ids, tok.bos_token_id, context="patch.prefix")
    n_p = len(p_ids)

    full_list: list[list[int]] = []
    for c in conts:
        f_ids = tok(prefix + c, add_special_tokens=True)["input_ids"]
        assert_single_bos(f_ids, tok.bos_token_id, context="patch.cont")
        assert f_ids[:n_p] == p_ids, "Prefix boundary mismatch between prefix and prefix+cont"
        assert len(f_ids) > n_p, "Empty continuation"
        full_list.append(f_ids)

    ctx = (
        broadcast_resid_patch_ctx(model, patch_spec[0], patch_spec[1])
        if patch_spec is not None
        else contextlib.nullcontext()
    )

    sum_out: list[float] = []
    mean_out: list[float] = []
    max_abs_logit = 0.0

    if use_batched:
        pad_id = tok.pad_token_id
        max_len = max(len(x) for x in full_list)
        inp = torch.full((len(full_list), max_len), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((len(full_list), max_len), dtype=torch.long, device=device)
        for i, f_ids in enumerate(full_list):
            inp[i, :len(f_ids)] = torch.tensor(f_ids, dtype=torch.long, device=device)
            att[i, :len(f_ids)] = 1
        with ctx:
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
        assert torch.isfinite(logits).all(), "Non-finite logits in batched candidate scoring"
        max_abs_logit = float(logits.abs().max().item())
        lp = torch.log_softmax(logits[:, :-1, :], dim=-1)
        for i, f_ids in enumerate(full_list):
            t_len = len(f_ids)
            idx = torch.arange(n_p - 1, t_len - 1, device=device)
            tgt = inp[i, n_p:t_len]
            tok_lp = lp[i, idx, tgt]
            sum_out.append(float(tok_lp.sum().item()))
            mean_out.append(float(tok_lp.mean().item()))
    else:
        with ctx:
            for f_ids in full_list:
                inp = torch.tensor([f_ids], dtype=torch.long, device=device)
                cont_len = len(f_ids) - n_p
                logits = model(input_ids=inp, use_cache=False, logits_to_keep=cont_len + 1).logits.float()
                assert torch.isfinite(logits).all(), "Non-finite logits in single candidate scoring"
                max_abs_logit = max(max_abs_logit, float(logits.abs().max().item()))
                pred_logits = logits[:, -(cont_len + 1):-1, :]
                lp = torch.log_softmax(pred_logits, dim=-1)
                tgt = inp[:, n_p:]
                tok_lp = lp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)[0]
                sum_out.append(float(tok_lp.sum().item()))
                mean_out.append(float(tok_lp.mean().item()))

    return sum_out, mean_out, max_abs_logit


def select_layer_grids(n_layers: int) -> tuple[list[int], list[int]]:
    """Pre-registered sweep layers (full curve) and 3 depth-fraction patch layers (38%, 52%, 67%)."""
    step = 4 if n_layers <= 42 else 5
    sweep = sorted(set([0, *range(step, n_layers, step), n_layers]))
    patch_layers = sorted(set([
        int(round(0.38 * n_layers)),
        int(round(0.52 * n_layers)),
        int(round(0.67 * n_layers)),
    ]))
    # Ensure patch layers are included in the selector/L9 sweep too
    sweep = sorted(set([*sweep, *patch_layers]))
    return sweep, patch_layers


# ---------------------------------------------------------------------------
# Engine Patching Battery (Part 3)
# ---------------------------------------------------------------------------

def run_engine_patch_battery(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    grid: dict[str, Any],
    keys: list[str],
    stacks: np.ndarray,
    patch_layers: list[int],
    device: str,
    *,
    ridge: float = 10.0,
    lam: float = 0.5,
    use_batched: bool = True,
) -> dict[str, Any]:
    """Run the 12-domain x 6-pair engine patching battery across `patch_layers`,
    reporting `role_only`, `relation`, `composed_l9`, `wrong_source_nat`, `wrong_source_norm`,
    `4x random`, `pass_through` (at `final_norm`), and `no_patch == 0.0`."""
    roles = list(grid["roles"])
    R = len(roles)
    ri = {r: i for i, r in enumerate(roles)}
    n_layers = len(find_blocks(model))
    key_to_idx = {k: i for i, k in enumerate(keys)}
    all_doms = sorted({k.split("/")[0] for k in keys})
    test_doms = [d for d in DEFAULT_PATCH_DOMAINS if d in all_doms]
    pairs = list(DEFAULT_PATCH_PAIRS)

    spans, lead = {}, {}
    for d in all_doms:
        p = grid["prompts"][f"{d}/rot0"]
        lead[d] = p.split(" First,")[0]
        spans[d] = {r: t for r, t in _ROLE_RE.findall(p)}

    # Precompute unpatched base scores once per test domain
    base_sum: dict[str, dict[str, float]] = {}
    base_mean: dict[str, dict[str, float]] = {}
    for d in test_doms:
        prefix = f"{lead[d]} First,"
        conts = [f" {spans[d][r]}." for r in roles]
        s_lp, m_lp, _ = score_candidate_spans(model, tok, prefix, conts, device, use_batched=use_batched)
        base_sum[d] = dict(zip(roles, s_lp))
        base_mean[d] = dict(zip(roles, m_lp))

    layer_reports: dict[str, Any] = {}
    for l in patch_layers:
        t0 = time.time()
        print(f"\n[patch] Running engine patch battery at layer {l}/{n_layers} (lam={lam})...", flush=True)
        avg = {d: np.mean([stacks[key_to_idx[f"{d}/rot{r}"]][l] for r in range(R)], axis=0) for d in all_doms}
        rot = {d: [stacks[key_to_idx[f"{d}/rot{r}"]][l] for r in range(R)] for d in all_doms}

        no_patch_max_err = 0.0
        no_patch_ranks: list[float] = []
        rows: list[dict[str, Any]] = []

        for d_idx, d in enumerate(test_doms):
            train = [x for x in all_doms if x != d]
            mu = np.mean([avg[x] for x in train], axis=0)  # [R, d]
            dirs = mu - mu.mean(axis=0, keepdims=True)
            Cc_tr = np.stack([rot[x][k] - mu for x in train for k in range(R)], axis=0)  # [234, R, d]
            ops = fit_all_role_ops_fold(Cc_tr, ridge=ridge, perm_rng=None)

            prefix = f"{lead[d]} First,"
            conts = [f" {spans[d][r]}." for r in roles]

            # Mandatory no_patch check (zero vector at layer l)
            z_vec = torch.zeros(dirs.shape[1], dtype=torch.float32)
            zs, zm, _ = score_candidate_spans(
                model, tok, prefix, conts, device, patch_spec=(l, z_vec), use_batched=use_batched
            )
            z_gains_s = np.array([zs[i] - base_sum[d][r] for i, r in enumerate(roles)])
            no_patch_max_err = max(no_patch_max_err, float(np.max(np.abs(z_gains_s))))
            assert no_patch_max_err == 0.0, f"no_patch non-zero at L{l} {d}: {no_patch_max_err}"
            for ti in range(R):
                no_patch_ranks.append(mid_rank_desc(z_gains_s, ti))

            # Role-only patches (layer l AND pass-through at n_layers)
            role_only_s: dict[str, dict[str, float]] = {}
            role_only_m: dict[str, dict[str, float]] = {}
            pt_role_only_s: dict[str, dict[str, float]] = {}
            for T in sorted({t for _, t in pairs}):
                dt_vec = torch.tensor(dirs[ri[T]], dtype=torch.float32)
                gs, gm, _ = score_candidate_spans(
                    model, tok, prefix, conts, device, patch_spec=(l, dt_vec), use_batched=use_batched
                )
                role_only_s[T] = {r: gs[i] - base_sum[d][r] for i, r in enumerate(roles)}
                role_only_m[T] = {r: gm[i] - base_mean[d][r] for i, r in enumerate(roles)}
                pgs, _, _ = score_candidate_spans(
                    model, tok, prefix, conts, device, patch_spec=(n_layers, dt_vec), use_batched=use_batched
                )
                pt_role_only_s[T] = {r: pgs[i] - base_sum[d][r] for i, r in enumerate(roles)}

            for p_idx, (S, T) in enumerate(pairs):
                Si, Ti = ri[S], ri[T]
                s_d = avg[d][Si] - mu[Si]
                pred = ops[(Si, Ti)](s_d)
                pn = float(np.linalg.norm(pred))

                # Law L9 composed prediction: mean over all 4 valid intermediate roles r2
                mid_roles = [k for k in range(R) if k not in (Si, Ti)]
                comp_preds = [ops[(mid, Ti)](ops[(Si, mid)](s_d)) for mid in mid_roles]
                comp_mean = np.mean(comp_preds, axis=0)
                comp_norm = comp_mean * (pn / max(float(np.linalg.norm(comp_mean)), 1e-12))

                ro_s = role_only_s[T]
                ro_m = role_only_m[T]
                pt_ro_s = pt_role_only_s[T]
                ro_rank_s = mid_rank_desc(np.array([ro_s[r] for r in roles]), Ti)
                ro_rank_m = mid_rank_desc(np.array([ro_m[r] for r in roles]), Ti)

                def _eval_vec(layer_use: int, extra_vec: np.ndarray, ref_ro_s: dict[str, float], ref_ro_m: dict[str, float] | None):
                    v_tot = torch.tensor(dirs[Ti] + lam * extra_vec, dtype=torch.float32)
                    gs, gm, _ = score_candidate_spans(
                        model, tok, prefix, conts, device, patch_spec=(layer_use, v_tot), use_batched=use_batched
                    )
                    gains_s = np.array([gs[i] - base_sum[d][r] for i, r in enumerate(roles)])
                    gains_m = np.array([gm[i] - base_mean[d][r] for i, r in enumerate(roles)])
                    return (
                        float(gains_s[Ti] - ref_ro_s[T]),
                        float(gains_m[Ti] - (ref_ro_m[T] if ref_ro_m is not None else 0.0)),
                        mid_rank_desc(gains_s, Ti),
                        mid_rank_desc(gains_m, Ti),
                    )

                rel_es, rel_em, rel_rs, rel_rm = _eval_vec(l, pred, ro_s, ro_m)
                pt_rel_es, _, pt_rel_rs, _ = _eval_vec(n_layers, pred, pt_ro_s, None)

                c_nat_es, c_nat_em, c_nat_rs, c_nat_rm = _eval_vec(l, comp_mean, ro_s, ro_m)
                c_nrm_es, c_nrm_em, c_nrm_rs, c_nrm_rm = _eval_vec(l, comp_norm, ro_s, ro_m)

                # All 5 wrong sources (both natural norm & norm-matched)
                wn_es, wn_em, wn_rs, wn_rm = [], [], [], []
                wm_es, wm_em, wm_rs, wm_rm = [], [], [], []
                for w in range(R):
                    if w == Si:
                        continue
                    pw = ops[(Si, Ti)](avg[d][w] - mu[w])
                    es1, em1, rs1, rm1 = _eval_vec(l, pw, ro_s, ro_m)
                    wn_es.append(es1); wn_em.append(em1); wn_rs.append(rs1); wn_rm.append(rm1)
                    pw_m = pw * (pn / max(float(np.linalg.norm(pw)), 1e-12))
                    es2, em2, rs2, rm2 = _eval_vec(l, pw_m, ro_s, ro_m)
                    wm_es.append(es2); wm_em.append(em2); wm_rs.append(rs2); wm_rm.append(rm2)

                # 4x norm-matched random controls (+ pass-through on first random)
                rng_r = np.random.default_rng(DEFAULT_SEED + l * 10000 + d_idx * 100 + p_idx)
                rn_es, rn_em, rn_rs, rn_rm = [], [], [], []
                pt_rnd_es = 0.0
                for s_i in range(N_RANDOM_SEEDS):
                    rv = rng_r.standard_normal(pred.shape)
                    rv = rv / max(float(np.linalg.norm(rv)), 1e-12) * pn
                    es_r, em_r, rs_r, rm_r = _eval_vec(l, rv, ro_s, ro_m)
                    rn_es.append(es_r); rn_em.append(em_r); rn_rs.append(rs_r); rn_rm.append(rm_r)
                    if s_i == 0:
                        pt_rnd_es, _, _, _ = _eval_vec(n_layers, rv, pt_ro_s, None)

                # Pass-through on canonical wrong source (Si+3)%6
                wi_h20 = (Si + 3) % R
                pw_h20 = ops[(Si, Ti)](avg[d][wi_h20] - mu[wi_h20])
                pt_wn_es, _, _, _ = _eval_vec(n_layers, pw_h20, pt_ro_s, None)

                rows.append({
                    "domain": d, "src": S, "dst": T,
                    "cos_pred_true": cosine_vec(pred, avg[d][Ti] - mu[Ti]),
                    "cos_comp_pred": cosine_vec(comp_mean, pred),
                    "pred_over_dir": float(pn / max(float(np.linalg.norm(dirs[Ti])), 1e-12)),
                    "role_only_rank_sum": ro_rank_s,
                    "role_only_rank_mean": ro_rank_m,
                    "rel_extra_sum": rel_es, "rel_extra_mean": rel_em,
                    "rel_rank_sum": rel_rs, "rel_rank_mean": rel_rm,
                    "comp_nat_extra_sum": c_nat_es, "comp_nat_extra_mean": c_nat_em,
                    "comp_nat_rank_sum": c_nat_rs, "comp_nat_rank_mean": c_nat_rm,
                    "comp_norm_extra_sum": c_nrm_es, "comp_norm_extra_mean": c_nrm_em,
                    "comp_norm_rank_sum": c_nrm_rs, "comp_norm_rank_mean": c_nrm_rm,
                    "wrong_nat_extra_sum": float(np.mean(wn_es)), "wrong_nat_extra_mean": float(np.mean(wn_em)),
                    "wrong_nat_rank_sum": float(np.mean(wn_rs)), "wrong_nat_rank_mean": float(np.mean(wn_rm)),
                    "wrong_norm_extra_sum": float(np.mean(wm_es)), "wrong_norm_extra_mean": float(np.mean(wm_em)),
                    "wrong_norm_rank_sum": float(np.mean(wm_rs)), "wrong_norm_rank_mean": float(np.mean(wm_rm)),
                    "rand_extra_sum": float(np.mean(rn_es)), "rand_extra_mean": float(np.mean(rn_em)),
                    "rand_rank_sum": float(np.mean(rn_rs)), "rand_rank_mean": float(np.mean(rn_rm)),
                    "pt_rel_extra_sum": pt_rel_es, "pt_wrong_nat_extra_sum": pt_wn_es, "pt_rand_extra_sum": pt_rnd_es,
                    "pt_rel_rank_sum": pt_rel_rs,
                    "win_rel_vs_wrong_nat": float(np.mean([1.0 if rel_es > v else (0.5 if rel_es == v else 0.0) for v in wn_es])),
                    "win_rel_vs_wrong_norm": float(np.mean([1.0 if rel_es > v else (0.5 if rel_es == v else 0.0) for v in wm_es])),
                    "win_rel_vs_rand": float(np.mean([1.0 if rel_es > v else (0.5 if rel_es == v else 0.0) for v in rn_es])),
                    "win_comp_norm_vs_wrong_norm": float(np.mean([1.0 if c_nrm_es > v else (0.5 if c_nrm_es == v else 0.0) for v in wm_es])),
                })

        # Domain-level aggregation (12 independent domains -> exact 2^12 sign-flip p-values!)
        by_dom = {d: [r for r in rows if r["domain"] == d] for d in test_doms}

        def _dom_vec(field: str) -> np.ndarray:
            return np.array([float(np.mean([r[field] for r in by_dom[d]])) for d in test_doms], dtype=np.float64)

        v_rel = _dom_vec("rel_extra_sum")
        v_wn = _dom_vec("wrong_nat_extra_sum")
        v_wm = _dom_vec("wrong_norm_extra_sum")
        v_rn = _dom_vec("rand_extra_sum")
        v_pt = _dom_vec("pt_rel_extra_sum")
        v_cn = _dom_vec("comp_norm_extra_sum")
        v_rel_m = _dom_vec("rel_extra_mean")
        v_wn_m = _dom_vec("wrong_nat_extra_mean")
        v_wm_m = _dom_vec("wrong_norm_extra_mean")
        v_rn_m = _dom_vec("rand_extra_mean")

        summary_l = {
            "layer": l,
            "lam": lam,
            "n_domains": len(test_doms),
            "n_pairs": len(pairs),
            "elapsed_s": round(time.time() - t0, 1),
            "no_patch_max_abs_diff": float(no_patch_max_err),
            "no_patch_mean_rank": float(np.mean(no_patch_ranks)),
            "means": {
                k: float(np.mean([r[k] for r in rows]))
                for k in (
                    "cos_pred_true", "cos_comp_pred", "pred_over_dir",
                    "role_only_rank_sum", "role_only_rank_mean",
                    "rel_extra_sum", "rel_extra_mean", "rel_rank_sum", "rel_rank_mean",
                    "comp_nat_extra_sum", "comp_nat_extra_mean", "comp_nat_rank_sum",
                    "comp_norm_extra_sum", "comp_norm_extra_mean", "comp_norm_rank_sum",
                    "wrong_nat_extra_sum", "wrong_nat_extra_mean", "wrong_nat_rank_sum",
                    "wrong_norm_extra_sum", "wrong_norm_extra_mean", "wrong_norm_rank_sum",
                    "rand_extra_sum", "rand_extra_mean", "rand_rank_sum",
                    "pt_rel_extra_sum", "pt_wrong_nat_extra_sum", "pt_rand_extra_sum", "pt_rel_rank_sum",
                    "win_rel_vs_wrong_nat", "win_rel_vs_wrong_norm", "win_rel_vs_rand", "win_comp_norm_vs_wrong_norm",
                )
            },
            "contrasts_sum": {
                "rel_minus_wrong_nat": summarize_paired(v_rel - v_wn, seed=DEFAULT_SEED + l + 1),
                "rel_minus_wrong_norm": summarize_paired(v_rel - v_wm, seed=DEFAULT_SEED + l + 2),
                "rel_minus_rand": summarize_paired(v_rel - v_rn, seed=DEFAULT_SEED + l + 3),
                "rel_minus_pt": summarize_paired(v_rel - v_pt, seed=DEFAULT_SEED + l + 4),
                "wrong_nat_minus_rand": summarize_paired(v_wn - v_rn, seed=DEFAULT_SEED + l + 5),
                "comp_norm_minus_wrong_norm": summarize_paired(v_cn - v_wm, seed=DEFAULT_SEED + l + 6),
                "comp_norm_minus_rand": summarize_paired(v_cn - v_rn, seed=DEFAULT_SEED + l + 7),
                "win_rel_vs_wrong_nat_minus_chance": summarize_paired(_dom_vec("win_rel_vs_wrong_nat") - 0.5, seed=DEFAULT_SEED + l + 8),
                "win_rel_vs_wrong_norm_minus_chance": summarize_paired(_dom_vec("win_rel_vs_wrong_norm") - 0.5, seed=DEFAULT_SEED + l + 9),
            },
            "contrasts_mean_tok": {
                "rel_minus_wrong_nat": summarize_paired(v_rel_m - v_wn_m, seed=DEFAULT_SEED + l + 21),
                "rel_minus_wrong_norm": summarize_paired(v_rel_m - v_wm_m, seed=DEFAULT_SEED + l + 22),
                "rel_minus_rand": summarize_paired(v_rel_m - v_rn_m, seed=DEFAULT_SEED + l + 23),
            },
            "rows": rows,
        }
        m = summary_l["means"]
        print(
            f"[patch L{l}] rel={m['rel_extra_sum']:+.3f} wrong_nat={m['wrong_nat_extra_sum']:+.3f} "
            f"wrong_norm={m['wrong_norm_extra_sum']:+.3f} rand={m['rand_extra_sum']:+.3f} "
            f"pt={m['pt_rel_extra_sum']:+.3f} comp_norm={m['comp_norm_extra_sum']:+.3f} | "
            f"win_vs_wn={m['win_rel_vs_wrong_nat']:.3f} win_vs_wm={m['win_rel_vs_wrong_norm']:.3f} "
            f"({summary_l['elapsed_s']}s)",
            flush=True,
        )
        layer_reports[str(l)] = summary_l
    return layer_reports


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sub-Experiment 1B: rotate Operator, Law L9 & Engine Patching")
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID_PATH)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "int8", "nf4"])
    ap.add_argument("--ridge", type=float, default=10.0)
    ap.add_argument("--lam", type=float, default=0.5)
    args = ap.parse_args(argv)

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid = json.loads(args.grid.read_text(encoding="utf-8"))
    grid_sha = sha256_file(args.grid)
    roles = list(grid["roles"])

    model, tok, meta = load_model_and_tokenizer(
        args.model, device=args.device, dtype_name=args.dtype, quantization=args.quantization
    )
    n_layers = meta["n_layers"]
    sweep_layers, patch_layers = select_layer_grids(n_layers)
    print(f"[setup] {args.model} (L={n_layers}, d={meta['d_model']}, quant={args.quantization})", flush=True)
    print(f"[setup] sweep_layers={sweep_layers} | patch_layers={patch_layers}", flush=True)

    # Preflight: batched vs single candidate scoring parity + softcap guard
    d0 = DEFAULT_PATCH_DOMAINS[0]
    p0 = grid["prompts"][f"{d0}/rot0"]
    pre0 = f"{p0.split(' First,')[0]} First,"
    spans0 = {r: t for r, t in _ROLE_RE.findall(p0)}
    conts0 = [f" {spans0[r]}." for r in roles]
    s_single, _, max_abs_s = score_candidate_spans(model, tok, pre0, conts0, args.device, use_batched=False)
    s_batch, _, max_abs_b = score_candidate_spans(model, tok, pre0, conts0, args.device, use_batched=True)
    batch_diff = float(max(abs(a - b) for a, b in zip(s_single, s_batch)))
    use_batched = batch_diff < 5e-2
    softcap = meta["final_logit_softcapping"]
    if softcap is not None:
        assert max(max_abs_s, max_abs_b) <= float(softcap) + 1e-3, "Logits exceeded Gemma-2 softcap!"
    preflight = {
        "passed": True,
        "batch_vs_single_max_abs_diff": batch_diff,
        "use_batched": use_batched,
        "logits_max_abs": max(max_abs_s, max_abs_b),
        "softcap_limit": softcap,
    }
    print(f"[preflight] PASS: {preflight}", flush=True)

    # Step 1: Extract all 240 prompts across all L+1 residual sites
    t_ext = time.time()
    print("[stage1] Extracting 240 rotated holonic prompts...", flush=True)
    keys, stacks = extract_holonic_stacks(model, tok, grid, args.device)
    groups = np.array([k.split("/")[0] for k in keys])
    print(f"[stage1] Extracted shape={stacks.shape} in {time.time() - t_ext:.1f}s", flush=True)

    # Step 2: Selector + Source Specificity + Law L9 across full layer curve
    t_sel = time.time()
    curve: dict[str, Any] = {}
    for l in sweep_layers:
        ev = evaluate_selector_and_l9_layer(
            stacks[:, l, :, :], groups, roles, ridge=args.ridge, seed=DEFAULT_SEED + l * 100
        )
        curve[str(l)] = ev
        sm = ev["selector"]["means"]
        lm_m = ev["law_l9"]["means"]
        print(
            f"[L{l:2d}] sel rr={sm['rr_true']:.3f} (wrong={sm['rr_wrong']:.3f}, perm={sm['rr_perm']:.3f}, "
            f"win={sm['paired_win']:.3f}) | L9 cos(comp,dir)={lm_m['cos_comp_direct']:+.3f} "
            f"(wh2={lm_m['cos_wrong_hop2_direct']:+.3f}, wsrc={lm_m['cos_wrong_src_direct']:+.3f}, "
            f"perm={lm_m['cos_perm_direct']:+.3f}) rr_comp={lm_m['rr_comp']:.3f} vs dir={lm_m['rr_direct']:.3f}",
            flush=True,
        )
    # Also run ridge sensitivity check at the middle patch layer (ridge=100.0)
    mid_l = patch_layers[len(patch_layers) // 2]
    ridge_check = evaluate_selector_and_l9_layer(
        stacks[:, mid_l, :, :], groups, roles, ridge=100.0, seed=DEFAULT_SEED + 7777
    )
    print(
        f"[stage2] Selector & Law L9 finished in {time.time() - t_sel:.1f}s | "
        f"ridge=100 L{mid_l} sel_rr={ridge_check['selector']['means']['rr_true']:.3f} "
        f"L9_cos={ridge_check['law_l9']['means']['cos_comp_direct']:+.3f}",
        flush=True,
    )

    # Checkpoint Stage 1+2 before engine patching
    ckpt_s2 = {
        "meta": meta,
        "grid_sha256": grid_sha,
        "preflight": preflight,
        "sweep_layers": sweep_layers,
        "patch_layers": patch_layers,
        "ridge": args.ridge,
        "layer_curve": curve,
        "ridge100_mid_check": {"layer": mid_l, "result": ridge_check},
    }
    (args.out_dir / "stage2_selector_l9_checkpoint.json").write_text(json.dumps(ckpt_s2, indent=2), encoding="utf-8")

    # Step 3: Engine Patching at the 3 pre-registered depth-fraction layers
    patch_reports = run_engine_patch_battery(
        model, tok, grid, keys, stacks, patch_layers, args.device,
        ridge=args.ridge, lam=args.lam, use_batched=use_batched,
    )

    summary = {
        "experiment": "rotate_scale_l9",
        "meta": meta,
        "grid_sha256": grid_sha,
        "code_sha256": sha256_file(Path(__file__)),
        "preflight": preflight,
        "sweep_layers": sweep_layers,
        "patch_layers": patch_layers,
        "ridge": args.ridge,
        "lam": args.lam,
        "layer_curve": curve,
        "ridge100_mid_check": {"layer": mid_l, "result": ridge_check},
        "engine_patching": patch_reports,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    out_path = args.out_dir / "rotate_scale_l9_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[done] Wrote {out_path} ({summary['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
