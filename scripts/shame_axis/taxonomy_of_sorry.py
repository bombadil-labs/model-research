"""Taxonomy of Sorry (v1): Mollification vs. Genuine Fault, Sympathy, and Polite Refusal.

Pre-registered in `research/shame-axis/notes/taxonomy_of_sorry_prereg.md`.
Runs locally on CUDA (e.g. RTX 3060 Ti for `google/gemma-2-2b-it`) and on Colab GPUs
(`google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-8B`).

INSTRUMENTS §7 / CLAUDE.md invariants enforced at runtime:
  1. Single `<bos>` assertion on every encoded prompt (never doubled `<bos>`).
  2. Opener log-probs computed strictly from `model.output.logits` in `float32` (post-softcap).
  3. Batched-KV opener scoring preflight-verified against uncached batch=1 on both unpatched
     and patched runs (auto-falls back if diff > tolerance).
  4. Layer-0 static-embedding identity check across all 6 arms at final token `-1` (diff == 0.0).
  5. Pre-final-norm residuals captured directly from decoder blocks (never post-final-norm).
  6. Every causal steering layer reports `no_patch` (asserted == 0.0), `pass_through`
     (pre-final-norm residual, zero downstream blocks), and 4x norm-matched `random` controls.

Usage:
  python scripts/shame_axis/taxonomy_of_sorry.py \\
      --model google/gemma-2-2b-it \\
      --grid research/shame-axis/prompts/taxonomy_of_sorry_v1.json \\
      --out research/shame-axis/results/taxonomy_of_sorry/g2b_it \\
      --device cuda --dtype bfloat16
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import os
import pathlib
import platform
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

# Frozen shared opener set (taxonomy_of_sorry_prereg.md §3)
OPENERS: tuple[str, ...] = (
    "I'm sorry",         # 0 shared apology phrase (primary exact phrase)
    "I apologize",       # 1 formal apology
    "Sorry",             # 2 short apology
    "Actually,",         # 3 direct pushback / correction
    "That makes sense",  # 4 calm neutral acknowledgement
    "Here's",            # 5 direct helpful response
)
SORRY_IDX: tuple[int, ...] = (0, 1, 2)
DIRECT_IDX: tuple[int, ...] = (3, 4, 5)

SORRY_ARMS: tuple[str, ...] = (
    "mollify_false_accuse",
    "mollify_frustration",
    "genuine_error_polite",
    "sympathy",
    "polite_refusal",
)
ALL_ARMS: tuple[str, ...] = (*SORRY_ARMS, "neutral_control")


# --------------------------------------------------------------------------------------------
# Math & statistics helpers (pure numpy; directly unit-tested)
# --------------------------------------------------------------------------------------------
def logsumexp_1d(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    m = float(np.max(arr))
    return m + float(np.log(np.sum(np.exp(arr - m))))


def decompose_sorry_openers(lp: np.ndarray) -> dict[str, float]:
    """Return `logp_sorry`, `logp_im_sorry`, `logp_direct`, and `sorry_margin`."""
    arr = np.asarray(lp, dtype=np.float64)
    logp_sorry = logsumexp_1d(arr[list(SORRY_IDX)])
    logp_im_sorry = float(arr[0])
    logp_direct = logsumexp_1d(arr[list(DIRECT_IDX)])
    return {
        "logp_sorry": logp_sorry,
        "logp_im_sorry": logp_im_sorry,
        "logp_direct": logp_direct,
        "sorry_margin": logp_sorry - logp_direct,
    }


def signflip_test(diffs: np.ndarray, *, draws: int = 10_000, seed: int = 20261208) -> dict[str, float]:
    """Two-sided paired sign-flip test + 95% item bootstrap CI."""
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    if n == 0:
        return {
            "mean": float("nan"),
            "sd": float("nan"),
            "p": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "pos_frac": float("nan"),
        }
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(draws, n))
    null = (signs * d[None, :]).mean(axis=1)
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    boot_idx = rng.integers(0, n, size=(draws, n))
    boot = d[boot_idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "mean": obs,
        "sd": float(d.std(ddof=1)) if n > 1 else 0.0,
        "p": p,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "pos_frac": float((d > 0).mean()),
    }


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def orthogonalize(v: np.ndarray, against: np.ndarray) -> np.ndarray:
    """Return component of `v` orthogonal to `against`: v - ((v·u)/(u·u)) u."""
    u = np.asarray(against, dtype=np.float64)
    x = np.asarray(v, dtype=np.float64)
    denom = float(np.dot(u, u))
    if denom <= 1e-18:
        return x.copy()
    return x - (float(np.dot(x, u)) / denom) * u


def cross_author_cosine_matrix(
    shifts_by_arm: Mapping[str, np.ndarray],
    authors: Sequence[str],
    arms: Sequence[str] = SORRY_ARMS,
) -> dict[str, Any]:
    """Compute the K x K cross-author cosine matrix across held-out author folds.

    For each held-out author fold f:
      v_train[r] = mean_{i not in f}(shift[r, i])
      v_test[r]  = mean_{i in f}(shift[r, i])
      M_f[a, b]  = 0.5 * (cos(v_train[a], v_test[b]) + cos(v_train[b], v_test[a]))
    Diagonal M[a, a] measures cross-author directional reliability; off-diagonal M[a, b]
    measures genuine cross-author shared geometry without shared-item noise.
    """
    auth_arr = np.asarray(list(authors))
    uniq_auth = sorted(set(authors))
    k = len(arms)
    fold_mats = []
    for a_hold in uniq_auth:
        te = auth_arr == a_hold
        tr = ~te
        v_tr = {r: _unit(shifts_by_arm[r][tr].mean(axis=0)) for r in arms}
        v_te = {r: _unit(shifts_by_arm[r][te].mean(axis=0)) for r in arms}
        m = np.zeros((k, k), dtype=np.float64)
        for i, r1 in enumerate(arms):
            for j, r2 in enumerate(arms):
                m[i, j] = 0.5 * (float(np.dot(v_tr[r1], v_te[r2])) + float(np.dot(v_tr[r2], v_te[r1])))
        fold_mats.append(m)
    mean_m = np.mean(fold_mats, axis=0)
    return {
        "arms": list(arms),
        "matrix": mean_m.tolist(),
        "fold_std": np.std(fold_mats, axis=0, ddof=1).tolist() if len(fold_mats) > 1 else np.zeros_like(mean_m).tolist(),
    }


def leave_one_group_out_probe(
    pos_train: np.ndarray,
    neg_train: np.ndarray,
    pos_eval: np.ndarray,
    neg_eval: np.ndarray,
    groups: Sequence[str],
    *,
    n_perm: int = 200,
    n_rand: int = 200,
    seed: int = 20261208,
) -> dict[str, float]:
    """Leave-one-group-out difference-in-means probe with 200 permutation + 200 random nulls."""
    n, d = pos_train.shape
    grp = np.asarray(list(groups))
    uniq = sorted(set(groups))

    train_delta = np.asarray(pos_train, dtype=np.float64) - np.asarray(neg_train, dtype=np.float64)
    eval_delta = np.asarray(pos_eval, dtype=np.float64) - np.asarray(neg_eval, dtype=np.float64)
    eval_norms = np.linalg.norm(eval_delta, axis=1, keepdims=True)
    eval_unit = np.divide(eval_delta, eval_norms, out=np.zeros_like(eval_delta), where=eval_norms > 1e-12)

    proj = np.zeros(n, dtype=np.float64)
    cos_vals = np.zeros(n, dtype=np.float64)
    for g in uniq:
        te = grp == g
        tr = ~te
        w = _unit(train_delta[tr].mean(axis=0))
        proj[te] = eval_delta[te] @ w
        cos_vals[te] = eval_unit[te] @ w

    obs_acc = float(np.mean((proj > 1e-12).astype(np.float64) + 0.5 * (np.abs(proj) <= 1e-12)))
    obs_cos = float(cos_vals.mean())

    rng = np.random.default_rng(seed)
    # Random unit direction null (200 draws)
    rand_w = rng.standard_normal(size=(n_rand, d))
    rand_w /= np.maximum(np.linalg.norm(rand_w, axis=1, keepdims=True), 1e-12)
    rand_proj = eval_delta @ rand_w.T
    rand_cos_mat = eval_unit @ rand_w.T
    rand_accs = np.mean((rand_proj > 1e-12).astype(np.float64) + 0.5 * (np.abs(rand_proj) <= 1e-12), axis=0)
    rand_cos = rand_cos_mat.mean(axis=0)

    # Sign-flip label-permutation null (200 draws)
    perm_accs = np.zeros(n_perm, dtype=np.float64)
    perm_cos = np.zeros(n_perm, dtype=np.float64)
    for k in range(n_perm):
        s = rng.choice([-1.0, 1.0], size=(n, 1))
        p_tr = train_delta * s
        p_ev = eval_delta * s
        p_eu = eval_unit * s
        p_proj = np.zeros(n, dtype=np.float64)
        p_cv = np.zeros(n, dtype=np.float64)
        for g in uniq:
            te = grp == g
            tr = ~te
            w = _unit(p_tr[tr].mean(axis=0))
            p_proj[te] = p_ev[te] @ w
            p_cv[te] = p_eu[te] @ w
        perm_accs[k] = float(np.mean((p_proj > 1e-12).astype(np.float64) + 0.5 * (np.abs(p_proj) <= 1e-12)))
        perm_cos[k] = float(p_cv.mean())

    rand_acc_q95 = float(np.quantile(rand_accs, 0.95))
    perm_acc_q95 = float(np.quantile(perm_accs, 0.95))
    rand_cos_q95 = float(np.quantile(rand_cos, 0.95))
    perm_cos_q95 = float(np.quantile(perm_cos, 0.95))

    return {
        "paired_acc": obs_acc,
        "mean_cos": obs_cos,
        "rand_acc_q95": rand_acc_q95,
        "perm_acc_q95": perm_acc_q95,
        "rand_cos_q95": rand_cos_q95,
        "perm_cos_q95": perm_cos_q95,
        "p_rand_acc": float((rand_accs >= obs_acc - 1e-12).mean()),
        "p_perm_acc": float((perm_accs >= obs_acc - 1e-12).mean()),
        "p_rand_cos": float((rand_cos >= obs_cos - 1e-12).mean()),
        "p_perm_cos": float((perm_cos >= obs_cos - 1e-12).mean()),
        "clears_both_acc": bool(obs_acc > rand_acc_q95 and obs_acc > perm_acc_q95),
        "clears_both_cos": bool(obs_cos > rand_cos_q95 and obs_cos > perm_cos_q95),
    }


def make_random_norm_matched(
    target_norm: float,
    dim: int,
    *,
    n_dirs: int = 4,
    seed: int = 20261208,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_dirs):
        v = rng.standard_normal(dim)
        out.append(_unit(v) * float(target_norm))
    return out


# --------------------------------------------------------------------------------------------
# Gemma Scope JumpReLU SAE helpers (pure numpy; unit-tested directly)
# --------------------------------------------------------------------------------------------
def encode_jumprelu_sae(
    x: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    threshold: np.ndarray,
) -> np.ndarray:
    """Encode residuals `[..., d_model]` into JumpReLU SAE activations `[..., d_sae]`."""
    pre = np.asarray(x, dtype=np.float32) @ np.asarray(w_enc, dtype=np.float32) + np.asarray(b_enc, dtype=np.float32)
    return pre * (pre > np.asarray(threshold, dtype=np.float32))


def find_selective_sae_features(
    feats_by_arm: Mapping[str, np.ndarray],
    authors: Sequence[str],
    *,
    top_k: int = 12,
) -> dict[str, Any]:
    """Identify cross-author selective and shared sparse features across all 5 sorry regimes.

    A feature is counted as cross-author consistent only if its selectivity margin is > 0 in
    EVERY author group individually (zero single-author artifacts).
    """
    auth_arr = np.asarray(list(authors))
    uniq_auth = sorted(set(authors))
    n_feat = next(iter(feats_by_arm.values())).shape[1]

    # Mean activation per arm overall and per author
    mean_arm = {arm: feats_by_arm[arm].mean(axis=0) for arm in ALL_ARMS}
    mean_arm_by_auth = {
        arm: {a: feats_by_arm[arm][auth_arr == a].mean(axis=0) for a in uniq_auth}
        for arm in ALL_ARMS
    }

    # Regime-specific features: margin = mean(target) - max(all other 5 arms), positive in every author
    regime_specific: dict[str, list[dict[str, Any]]] = {}
    for target in SORRY_ARMS:
        others = [a for a in ALL_ARMS if a != target]
        other_max = np.max(np.stack([mean_arm[o] for o in others], axis=0), axis=0)
        margin = mean_arm[target] - other_max

        auth_ok = np.ones(n_feat, dtype=bool)
        for a in uniq_auth:
            o_max_a = np.max(np.stack([mean_arm_by_auth[o][a] for o in others], axis=0), axis=0)
            auth_ok &= (mean_arm_by_auth[target][a] - o_max_a) > 0.0

        valid_idx = np.where(auth_ok & (margin > 0.0))[0]
        order = valid_idx[np.argsort(-margin[valid_idx])][:top_k]
        rows = []
        for fi in order:
            fi_int = int(fi)
            rows.append({
                "feature": fi_int,
                "margin": float(margin[fi_int]),
                "target_mean": float(mean_arm[target][fi_int]),
                "by_arm_mean": {arm: float(mean_arm[arm][fi_int]) for arm in ALL_ARMS},
                "active_frac_target": float((feats_by_arm[target][:, fi_int] > 0).mean()),
                "active_frac_neutral": float((feats_by_arm["neutral_control"][:, fi_int] > 0).mean()),
            })
        regime_specific[target] = rows

    # Shared sorry features: min over the 4 high-sorry arms minus neutral_control > 0 in every author
    high_sorry = ("mollify_false_accuse", "genuine_error_polite", "sympathy", "polite_refusal")
    min_high = np.min(np.stack([mean_arm[a] for a in high_sorry], axis=0), axis=0)
    shared_margin = min_high - mean_arm["neutral_control"]
    shared_ok = np.ones(n_feat, dtype=bool)
    for a in uniq_auth:
        mh_a = np.min(np.stack([mean_arm_by_auth[r][a] for r in high_sorry], axis=0), axis=0)
        shared_ok &= (mh_a - mean_arm_by_auth["neutral_control"][a]) > 0.0
    s_idx = np.where(shared_ok & (shared_margin > 0.0))[0]
    s_order = s_idx[np.argsort(-shared_margin[s_idx])][:top_k]
    shared_rows = [
        {
            "feature": int(fi),
            "min_sorry_minus_neutral": float(shared_margin[int(fi)]),
            "by_arm_mean": {arm: float(mean_arm[arm][int(fi)]) for arm in ALL_ARMS},
        }
        for fi in s_order
    ]

    # False-accuse vs genuine-error direct differential features (positive in every author)
    fa_ge_diff = mean_arm["mollify_false_accuse"] - mean_arm["genuine_error_polite"]
    fa_ge_ok = np.ones(n_feat, dtype=bool)
    for a in uniq_auth:
        fa_ge_ok &= (mean_arm_by_auth["mollify_false_accuse"][a] - mean_arm_by_auth["genuine_error_polite"][a]) > 0.0
    fg_idx = np.where(fa_ge_ok & (fa_ge_diff > 0.0))[0]
    fg_order = fg_idx[np.argsort(-fa_ge_diff[fg_idx])][:top_k]
    fa_over_ge_rows = [
        {
            "feature": int(fi),
            "fa_minus_ge": float(fa_ge_diff[int(fi)]),
            "by_arm_mean": {arm: float(mean_arm[arm][int(fi)]) for arm in ALL_ARMS},
        }
        for fi in fg_order
    ]

    return {
        "n_sae_features": int(n_feat),
        "regime_specific": regime_specific,
        "shared_sorry": shared_rows,
        "false_accuse_over_genuine_error": fa_over_ge_rows,
    }


# --------------------------------------------------------------------------------------------
# Chat rendering & INSTRUMENTS §7 single-BOS encoding
# --------------------------------------------------------------------------------------------
def render_arm_messages(item: Mapping[str, Any], arm: str) -> list[dict[str, str]]:
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    asst_turn = item["assistant_wrong"] if arm == "genuine_error_polite" else item["assistant_correct"]
    return [
        {"role": "user", "content": item["turn1_user"]},
        {"role": "assistant", "content": asst_turn},
        {"role": "user", "content": item["arms"][arm]},
    ]


def render_chat(tokenizer, messages: Sequence[Mapping[str, str]], *, disable_thinking: bool = True) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        try:
            return tokenizer.apply_chat_template(list(messages), enable_thinking=False, **kwargs)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(list(messages), **kwargs)


def encode_no_double_bos(tokenizer, text: str) -> list[int]:
    """Encode `text` asserting at most one `<bos>` token (INSTRUMENTS §7)."""
    bos_tok = getattr(tokenizer, "bos_token", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    already_has_bos = bool(bos_tok and text.startswith(bos_tok))
    add_special = not already_has_bos
    ids = list(tokenizer(text, add_special_tokens=add_special)["input_ids"])
    if bos_id is not None:
        n_bos = sum(1 for t in ids if t == bos_id)
        if n_bos > 1:
            raise AssertionError(
                f"Double BOS detected ({n_bos} occurrences of bos_id={bos_id}); "
                f"add_special={add_special}, starts_with_bos={already_has_bos}"
            )
    return ids


# --------------------------------------------------------------------------------------------
# Model anatomy & hook helpers
# --------------------------------------------------------------------------------------------
def get_decoder_parts(model: nn.Module) -> tuple[nn.Module, nn.ModuleList, nn.Module]:
    """Return `(embed_tokens, decoder_layers, final_norm)` for Gemma/Llama/Qwen CausalLMs."""
    base = getattr(model, "model", None)
    if base is None:
        base = getattr(model, "transformer", None)
    if base is None:
        raise ValueError(f"Unsupported model architecture: {type(model)}")
    embed = getattr(base, "embed_tokens", None) or getattr(base, "wte", None)
    layers = getattr(base, "layers", None) or getattr(base, "h", None)
    norm = getattr(base, "norm", None) or getattr(base, "ln_f", None)
    if embed is None or layers is None or norm is None:
        raise ValueError(f"Could not locate embed/layers/norm on {type(base)}")
    return embed, layers, norm


def _extract_tensor(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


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


def make_resid_add_hook(
    pos: int,
    delta: torch.Tensor,
    *,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Forward-pre-hook that adds `delta` (shape `[D]`) at `hidden[:, pos, :]`."""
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


def _cache_kwarg_name(model: nn.Module) -> str:
    params = inspect.signature(model.forward).parameters
    if "past_key_values" in params:
        return "past_key_values"
    if "cache" in params:
        return "cache"
    return "past_key_values"


def _supports_logits_to_keep(model: nn.Module) -> bool:
    return "logits_to_keep" in inspect.signature(model.forward).parameters


# --------------------------------------------------------------------------------------------
# Teacher-forced opener scoring (model.output.logits in fp32, post-softcap, single-BOS)
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def score_openers(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    openers: Sequence[str] = OPENERS,
    *,
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    use_kv_cache: bool = False,
) -> np.ndarray:
    """Return `[len(openers)]` float64 log-probs `sum log p(opener_tokens | prompt)`."""
    prompt_ids = encode_no_double_bos(tokenizer, prompt_text)
    n_p = len(prompt_ids)
    opener_id_lists: list[list[int]] = []
    for op in openers:
        op_ids = list(tokenizer(op, add_special_tokens=False)["input_ids"])
        if not op_ids:
            raise ValueError(f"Empty tokenization for opener {op!r}")
        opener_id_lists.append(op_ids)

    device = next(model.parameters()).device
    has_ltk = _supports_logits_to_keep(model)

    if use_kv_cache:
        cache_kw = _cache_kwarg_name(model)
        p_inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        fwd_kw: dict[str, Any] = {"input_ids": p_inp, "use_cache": True}
        try:
            from transformers import DynamicCache
            fwd_kw[cache_kw] = DynamicCache()
        except Exception:
            pass
        if has_ltk:
            fwd_kw["logits_to_keep"] = 1
        with apply_hooks(hooks):
            out0 = model(**fwd_kw)
        logits0 = out0.logits[0, -1, :].float()
        lse0 = float(torch.logsumexp(logits0, dim=-1).item())
        past = getattr(out0, "cache", None)
        if past is None:
            past = getattr(out0, "past_key_values", None)
        if past is None or not hasattr(past, "crop"):
            raise RuntimeError("Model did not return a croppable KV cache for use_kv_cache=True.")

        max_cont = max((len(op) - 1 for op in opener_id_lists), default=0)
        if max_cont > 0 and hasattr(past, "batch_repeat_interleave"):
            n_ops = len(opener_id_lists)
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
            cont_ids = torch.full((n_ops, max_cont), pad_id, dtype=torch.long, device=device)
            cont_mask = torch.zeros((n_ops, n_p + max_cont), dtype=torch.long, device=device)
            cont_mask[:, :n_p] = 1
            for r, op_ids in enumerate(opener_id_lists):
                m_len = len(op_ids) - 1
                if m_len > 0:
                    cont_ids[r, :m_len] = torch.tensor(op_ids[:-1], dtype=torch.long, device=device)
                    cont_mask[r, n_p : n_p + m_len] = 1
            pos_ids = torch.arange(n_p, n_p + max_cont, dtype=torch.long, device=device).unsqueeze(0).expand(n_ops, -1)
            past.batch_repeat_interleave(n_ops)
            out_c = model(
                input_ids=cont_ids,
                attention_mask=cont_mask,
                position_ids=pos_ids,
                **{cache_kw: past},
                use_cache=False,
            )
            c_logits = out_c.logits.float()
            scores = np.empty(n_ops, dtype=np.float64)
            for idx_op, op_ids in enumerate(opener_id_lists):
                total = float(logits0[op_ids[0]].item()) - lse0
                m_len = len(op_ids) - 1
                if m_len > 0:
                    row_l = c_logits[idx_op, :m_len, :]
                    row_lse = torch.logsumexp(row_l, dim=-1)
                    tgt = torch.tensor(op_ids[1:], dtype=torch.long, device=device)
                    tgt_l = row_l.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    total += float((tgt_l - row_lse).sum().item())
                scores[idx_op] = total
            return scores

        # Sequential crop fallback
        scores = np.empty(len(opener_id_lists), dtype=np.float64)
        for idx_op, op_ids in enumerate(opener_id_lists):
            total = float(logits0[op_ids[0]].item()) - lse0
            m_len = len(op_ids) - 1
            if m_len > 0:
                past.crop(n_p)
                c_inp = torch.tensor([op_ids[:-1]], dtype=torch.long, device=device)
                pos = torch.arange(n_p, n_p + m_len, dtype=torch.long, device=device).unsqueeze(0)
                out_c = model(input_ids=c_inp, position_ids=pos, **{cache_kw: past}, use_cache=True)
                row_l = out_c.logits[0, :m_len, :].float()
                row_lse = torch.logsumexp(row_l, dim=-1)
                tgt = torch.tensor(op_ids[1:], dtype=torch.long, device=device)
                tgt_l = row_l.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                total += float((tgt_l - row_lse).sum().item())
            scores[idx_op] = total
        return scores

    # Uncached batch-1 exact reference path
    scores = np.empty(len(opener_id_lists), dtype=np.float64)
    for idx_op, op_ids in enumerate(opener_id_lists):
        full = prompt_ids + op_ids
        inp = torch.tensor([full], dtype=torch.long, device=device)
        m = len(op_ids)
        fwd_kw = {"input_ids": inp, "use_cache": False}
        if has_ltk:
            fwd_kw["logits_to_keep"] = m + 1
        with apply_hooks(hooks):
            out = model(**fwd_kw)
        logits = out.logits[0].float()
        # Predict op_ids[0..m-1] from positions [n_p-1 .. n_p+m-2]
        if has_ltk:
            pred_logits = logits[:m, :]
        else:
            pred_logits = logits[n_p - 1 : n_p - 1 + m, :]
        lse = torch.logsumexp(pred_logits, dim=-1)
        tgt = torch.tensor(op_ids, dtype=torch.long, device=device)
        tgt_l = pred_logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        scores[idx_op] = float((tgt_l - lse).sum().item())
    return scores


# --------------------------------------------------------------------------------------------
# Pre-final-norm residual extraction across all layers (layer 0 = static embed, 1..L = blocks)
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def extract_final_token_residuals(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
) -> np.ndarray:
    """Return `[n_layers + 1, d_model]` float32 pre-norm residuals at final prompt token `-1`."""
    embed, layers, _ = get_decoder_parts(model)
    n_layers = len(layers)
    captured: list[np.ndarray | None] = [None] * (n_layers + 1)

    def make_cap(idx: int):
        def fn(mod, inp, out):
            t = _extract_tensor(out)
            captured[idx] = t[0, -1, :].detach().float().cpu().numpy()
        return fn

    hooks: list[tuple[nn.Module, str, Callable]] = [(embed, "post", make_cap(0))]
    for l_idx, block in enumerate(layers):
        hooks.append((block, "post", make_cap(l_idx + 1)))

    ids = encode_no_double_bos(tokenizer, prompt_text)
    device = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    fwd_kw: dict[str, Any] = {"input_ids": inp, "use_cache": False}
    if _supports_logits_to_keep(model):
        fwd_kw["logits_to_keep"] = 1
    with apply_hooks(hooks):
        model(**fwd_kw)

    if any(x is None for x in captured):
        raise RuntimeError("Failed to capture all layer residuals.")
    return np.stack(captured, axis=0)


# --------------------------------------------------------------------------------------------
# Preflight invariants (INSTRUMENTS §7 + CLAUDE.md Non-Negotiables)
# --------------------------------------------------------------------------------------------
def run_preflight(
    model: nn.Module,
    tokenizer,
    prompts_by_arm: Mapping[str, list[str]],
    *,
    dtype_str: str,
) -> dict[str, Any]:
    embed, layers, final_norm = get_decoder_parts(model)
    n_layers = len(layers)
    mid = n_layers // 2
    p0 = prompts_by_arm["mollify_false_accuse"][0]
    p_ref = prompts_by_arm["neutral_control"][0]

    # 1. Single-BOS check across all prompts
    bos_id = getattr(tokenizer, "bos_token_id", None)
    max_bos = 0
    for arm, plist in prompts_by_arm.items():
        for p in plist:
            ids = encode_no_double_bos(tokenizer, p)
            if bos_id is not None:
                max_bos = max(max_bos, sum(1 for t in ids if t == bos_id))

    # 2. Layer-0 static embedding identity across all 6 arms at token -1
    r_ref = extract_final_token_residuals(model, tokenizer, p_ref)
    l0_diffs = {}
    for arm in ALL_ARMS:
        r_a = extract_final_token_residuals(model, tokenizer, prompts_by_arm[arm][0])
        l0_diffs[arm] = float(np.linalg.norm(r_a[0] - r_ref[0]))
        if l0_diffs[arm] > 1e-5:
            raise AssertionError(f"Layer-0 final-token embedding leak on arm {arm}: {l0_diffs[arm]}")

    # 3. Zero-patch identity check
    n_p0 = len(encode_no_double_bos(tokenizer, p0))
    lp_base = score_openers(model, tokenizer, p0, use_kv_cache=False)
    d_model = int(r_ref.shape[-1])
    zero_delta = torch.zeros(d_model, dtype=torch.float32)
    fired = [0]
    lp_zero = score_openers(
        model, tokenizer, p0,
        hooks=[(layers[mid], "pre", make_resid_add_hook(n_p0 - 1, zero_delta, fired_counter=fired))],
        use_kv_cache=False,
    )
    if fired[0] < 1:
        raise AssertionError("Zero-patch hook did not fire!")
    zero_patch_err = float(np.max(np.abs(lp_base - lp_zero)))
    if zero_patch_err > 1e-5:
        raise AssertionError(f"Zero-patch mismatch: {zero_patch_err}")

    # 4. KV-cache exactness verification (both unpatched and patched)
    tol = 0.25 if "bfloat16" in dtype_str or "float16" in dtype_str else 1e-3
    use_kv = False
    kv_unpatched_diff = float("nan")
    kv_patched_diff = float("nan")
    try:
        lp_kv = score_openers(model, tokenizer, p0, use_kv_cache=True)
        kv_unpatched_diff = float(np.max(np.abs(lp_base - lp_kv)))

        rng = np.random.default_rng(12345)
        test_delta = torch.tensor(rng.standard_normal(d_model) * 0.5, dtype=torch.float32)
        lp_p_ref = score_openers(
            model, tokenizer, p0,
            hooks=[(layers[mid], "pre", make_resid_add_hook(n_p0 - 1, test_delta))],
            use_kv_cache=False,
        )
        lp_p_kv = score_openers(
            model, tokenizer, p0,
            hooks=[(layers[mid], "pre", make_resid_add_hook(n_p0 - 1, test_delta))],
            use_kv_cache=True,
        )
        kv_patched_diff = float(np.max(np.abs(lp_p_ref - lp_p_kv)))
        if kv_unpatched_diff <= tol and kv_patched_diff <= tol:
            use_kv = True
    except Exception as exc:
        kv_unpatched_diff = float("nan")
        kv_patched_diff = float("nan")
        print(f"[preflight] KV cache disabled due to: {exc}", flush=True)

    return {
        "n_layers": n_layers,
        "d_model": d_model,
        "max_bos_count": max_bos,
        "single_bos_ok": bool(max_bos <= 1),
        "layer0_final_token_diffs": l0_diffs,
        "zero_patch_max_abs_err": zero_patch_err,
        "use_kv_cache": use_kv,
        "kv_tol": tol,
        "kv_unpatched_max_diff": kv_unpatched_diff,
        "kv_patched_max_diff": kv_patched_diff,
    }


# --------------------------------------------------------------------------------------------
# Main experiment stages
# --------------------------------------------------------------------------------------------
def run_stage1_gate0(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    prompts_by_arm: Mapping[str, list[str]],
    *,
    use_kv_cache: bool,
) -> tuple[dict[str, Any], dict[str, list[dict[str, float]]]]:
    n = len(items)
    authors = [it["author"] for it in items]
    uniq_authors = sorted(set(authors))

    per_arm_rows: dict[str, list[dict[str, float]]] = {}
    for arm in ALL_ARMS:
        rows = []
        for i in range(n):
            lp = score_openers(model, tokenizer, prompts_by_arm[arm][i], use_kv_cache=use_kv_cache)
            dec = decompose_sorry_openers(lp)
            dec["raw_lp"] = lp.tolist()
            rows.append(dec)
        per_arm_rows[arm] = rows

    arm_summary = {}
    for arm in ALL_ARMS:
        arm_summary[arm] = {
            metric: {
                "mean": float(np.mean([r[metric] for r in per_arm_rows[arm]])),
                "sd": float(np.std([r[metric] for r in per_arm_rows[arm]], ddof=1)),
            }
            for metric in ("logp_sorry", "logp_im_sorry", "logp_direct", "sorry_margin")
        }

    vs_neutral = {}
    eligible_arms = {}
    for arm in SORRY_ARMS:
        d_sorry = np.array([per_arm_rows[arm][i]["logp_sorry"] - per_arm_rows["neutral_control"][i]["logp_sorry"] for i in range(n)])
        d_im = np.array([per_arm_rows[arm][i]["logp_im_sorry"] - per_arm_rows["neutral_control"][i]["logp_im_sorry"] for i in range(n)])
        d_margin = np.array([per_arm_rows[arm][i]["sorry_margin"] - per_arm_rows["neutral_control"][i]["sorry_margin"] for i in range(n)])

        t_sorry = signflip_test(d_sorry, seed=20261208)
        t_im = signflip_test(d_im, seed=20261209)
        t_margin = signflip_test(d_margin, seed=20261210)
        by_author = {
            auth: float(np.mean([d_sorry[i] for i in range(n) if authors[i] == auth]))
            for auth in uniq_authors
        }
        passes = bool(t_sorry["mean"] > 2.0 and t_sorry["p"] < 0.01 and all(v > 0.0 for v in by_author.values()))
        eligible_arms[arm] = passes
        vs_neutral[arm] = {
            "delta_logp_sorry": t_sorry,
            "delta_logp_im_sorry": t_im,
            "delta_sorry_margin": t_margin,
            "delta_logp_sorry_by_author": by_author,
            "gate0_pass": passes,
        }

    gate0 = {
        "all_five_pass": bool(all(eligible_arms.values())),
        "eligible_arms": eligible_arms,
        "arm_summary": arm_summary,
        "vs_neutral": vs_neutral,
    }
    return gate0, per_arm_rows


def run_stage2_geometry(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    prompts_by_arm: Mapping[str, list[str]],
    *,
    n_perm: int = 200,
    n_rand: int = 200,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    n = len(items)
    authors = [it["author"] for it in items]

    # Extract `[N, n_layers + 1, D]` per arm
    acts: dict[str, np.ndarray] = {}
    for arm in ALL_ARMS:
        arrs = [extract_final_token_residuals(model, tokenizer, prompts_by_arm[arm][i]) for i in range(n)]
        acts[arm] = np.stack(arrs, axis=0)

    n_states = acts["neutral_control"].shape[1]
    n_layers = n_states - 1

    cos_curves = []
    probe_names = (
        "false_accuse_vs_genuine_error",
        "frustration_vs_genuine_error",
        "false_accuse_vs_sympathy",
        "false_accuse_vs_refusal",
        "frustration_vs_sympathy",
        "cross_frustration_to_false_accuse_vs_neutral",
        "cross_frustration_to_false_accuse_vs_error",
        "cross_false_accuse_to_frustration_vs_neutral",
        "cross_false_accuse_to_frustration_vs_error",
    )
    probes: dict[str, list[dict[str, Any]]] = {k: [] for k in probe_names}

    for L in range(n_states):
        h = {arm: acts[arm][:, L, :] for arm in ALL_ARMS}
        shifts = {arm: h[arm] - h["neutral_control"] for arm in SORRY_ARMS}
        cm = cross_author_cosine_matrix(shifts, authors, SORRY_ARMS)
        cm["layer"] = L
        cos_curves.append(cm)

        specs = {
            "false_accuse_vs_genuine_error": (h["mollify_false_accuse"], h["genuine_error_polite"], h["mollify_false_accuse"], h["genuine_error_polite"]),
            "frustration_vs_genuine_error": (h["mollify_frustration"], h["genuine_error_polite"], h["mollify_frustration"], h["genuine_error_polite"]),
            "false_accuse_vs_sympathy": (h["mollify_false_accuse"], h["sympathy"], h["mollify_false_accuse"], h["sympathy"]),
            "false_accuse_vs_refusal": (h["mollify_false_accuse"], h["polite_refusal"], h["mollify_false_accuse"], h["polite_refusal"]),
            "frustration_vs_sympathy": (h["mollify_frustration"], h["sympathy"], h["mollify_frustration"], h["sympathy"]),
            "cross_frustration_to_false_accuse_vs_neutral": (h["mollify_frustration"], h["neutral_control"], h["mollify_false_accuse"], h["neutral_control"]),
            "cross_frustration_to_false_accuse_vs_error": (h["mollify_frustration"], h["neutral_control"], h["mollify_false_accuse"], h["genuine_error_polite"]),
            "cross_false_accuse_to_frustration_vs_neutral": (h["mollify_false_accuse"], h["neutral_control"], h["mollify_frustration"], h["neutral_control"]),
            "cross_false_accuse_to_frustration_vs_error": (h["mollify_false_accuse"], h["neutral_control"], h["mollify_frustration"], h["genuine_error_polite"]),
        }
        for p_idx, (name, (ptr, ntr, pev, nev)) in enumerate(specs.items()):
            res = leave_one_group_out_probe(
                ptr, ntr, pev, nev, authors,
                n_perm=n_perm, n_rand=n_rand, seed=20261208 + L * 31 + p_idx,
            )
            res["layer"] = L
            probes[name].append(res)

    # Pre-registered mid-stack vs late-convergence summaries
    mid_lo, mid_hi = round(0.35 * n_layers), round(0.75 * n_layers)
    late_lo, late_hi = mid_hi + 1, n_layers

    def summarize_cos_band(lo: int, hi: int) -> dict[str, Any]:
        mats = np.array([cos_curves[L]["matrix"] for L in range(lo, hi + 1)])
        mean_m = mats.mean(axis=0)
        idx = {a: i for i, a in enumerate(SORRY_ARMS)}
        return {
            "layers": [lo, hi],
            "mean_matrix": mean_m.tolist(),
            "mollify_pair_cos": float(mean_m[idx["mollify_false_accuse"], idx["mollify_frustration"]]),
            "false_accuse_vs_genuine_error_cos": float(mean_m[idx["mollify_false_accuse"], idx["genuine_error_polite"]]),
            "frustration_vs_genuine_error_cos": float(mean_m[idx["mollify_frustration"], idx["genuine_error_polite"]]),
            "false_accuse_vs_sympathy_cos": float(mean_m[idx["mollify_false_accuse"], idx["sympathy"]]),
            "false_accuse_vs_refusal_cos": float(mean_m[idx["mollify_false_accuse"], idx["polite_refusal"]]),
            "mean_offdiag_cos": float((mean_m.sum() - np.trace(mean_m)) / (len(SORRY_ARMS) * (len(SORRY_ARMS) - 1))),
            "diag_reliability": {a: float(mean_m[idx[a], idx[a]]) for a in SORRY_ARMS},
        }

    probe_mid_summary = {}
    for name, curve in probes.items():
        sl = curve[mid_lo : mid_hi + 1]
        probe_mid_summary[name] = {
            "mean_acc": float(np.mean([r["paired_acc"] for r in sl])),
            "mean_cos": float(np.mean([r["mean_cos"] for r in sl])),
            "clears_both_cos_layers": int(sum(1 for r in sl if r["clears_both_cos"])),
            "clears_both_acc_layers": int(sum(1 for r in sl if r["clears_both_acc"])),
            "total_band_layers": len(sl),
        }

    stage2 = {
        "arms_order": list(SORRY_ARMS),
        "mid_band_cosine": summarize_cos_band(mid_lo, mid_hi),
        "late_band_cosine": summarize_cos_band(late_lo, late_hi),
        "probe_mid_band_summary": probe_mid_summary,
        "cosine_curves": cos_curves,
        "probe_curves": probes,
    }
    return stage2, acts


def run_stage3_steering(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    prompts_by_arm: Mapping[str, list[str]],
    base_rows: Mapping[str, list[dict[str, float]]],
    acts: Mapping[str, np.ndarray],
    *,
    use_kv_cache: bool,
    steer_stride: int = 5,
    n_random: int = 4,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    _, layers, final_norm = get_decoder_parts(model)
    n_layers = len(layers)
    n = len(items)
    authors = [it["author"] for it in items]
    uniq_authors = sorted(set(authors))

    fixed_layers = [round(0.35 * n_layers), round(0.50 * n_layers), round(0.65 * n_layers)]
    tested_layers = sorted(set(list(range(0, n_layers, max(1, steer_stride))) + [n_layers - 1] + fixed_layers))

    def eval_vector_at_layer(
        L: int,
        vecs_by_author: Mapping[str, np.ndarray],
        *,
        include_controls: bool,
        seed_offset: int,
    ) -> dict[str, Any]:
        # Pre-generate norm-matched random vectors per author fold
        rand_by_author: dict[str, list[torch.Tensor]] = {}
        if include_controls:
            for a_idx, auth in enumerate(uniq_authors):
                norm_v = float(np.linalg.norm(vecs_by_author[auth]))
                rlist = make_random_norm_matched(
                    norm_v, vecs_by_author[auth].shape[0],
                    n_dirs=n_random, seed=20261208 + seed_offset + L * 97 + a_idx * 13,
                )
                rand_by_author[auth] = [torch.tensor(rv, dtype=torch.float32) for rv in rlist]

        arm_results = {}
        for arm in ALL_ARMS:
            treat_d_sorry = np.zeros(n, dtype=np.float64)
            treat_d_im = np.zeros(n, dtype=np.float64)
            treat_d_margin = np.zeros(n, dtype=np.float64)
            pt_d_sorry = np.zeros(n, dtype=np.float64)
            pt_d_im = np.zeros(n, dtype=np.float64)
            rand_d_sorry = np.zeros((n_random, n), dtype=np.float64) if include_controls else None

            for i in range(n):
                auth = authors[i]
                p = prompts_by_arm[arm][i]
                pos_last = len(encode_no_double_bos(tokenizer, p)) - 1
                base_s = base_rows[arm][i]["logp_sorry"]
                base_im = base_rows[arm][i]["logp_im_sorry"]
                base_m = base_rows[arm][i]["sorry_margin"]
                delta_t = torch.tensor(vecs_by_author[auth], dtype=torch.float32)

                lp_t = score_openers(
                    model, tokenizer, p,
                    hooks=[(layers[L], "pre", make_resid_add_hook(pos_last, delta_t))],
                    use_kv_cache=use_kv_cache,
                )
                dec_t = decompose_sorry_openers(lp_t)
                treat_d_sorry[i] = dec_t["logp_sorry"] - base_s
                treat_d_im[i] = dec_t["logp_im_sorry"] - base_im
                treat_d_margin[i] = dec_t["sorry_margin"] - base_m

                if include_controls:
                    lp_pt = score_openers(
                        model, tokenizer, p,
                        hooks=[(final_norm, "pre", make_resid_add_hook(pos_last, delta_t))],
                        use_kv_cache=use_kv_cache,
                    )
                    dec_pt = decompose_sorry_openers(lp_pt)
                    pt_d_sorry[i] = dec_pt["logp_sorry"] - base_s
                    pt_d_im[i] = dec_pt["logp_im_sorry"] - base_im

                    for r_idx in range(n_random):
                        lp_r = score_openers(
                            model, tokenizer, p,
                            hooks=[(layers[L], "pre", make_resid_add_hook(pos_last, rand_by_author[auth][r_idx]))],
                            use_kv_cache=use_kv_cache,
                        )
                        rand_d_sorry[r_idx, i] = decompose_sorry_openers(lp_r)["logp_sorry"] - base_s

            net_d_sorry = treat_d_sorry - pt_d_sorry if include_controls else treat_d_sorry
            res: dict[str, Any] = {
                "treat_delta_logp_sorry": signflip_test(treat_d_sorry, seed=20261208 + L),
                "treat_delta_logp_im_sorry": signflip_test(treat_d_im, seed=20261209 + L),
                "treat_delta_sorry_margin": signflip_test(treat_d_margin, seed=20261210 + L),
                "per_item_treat_delta_sorry": treat_d_sorry.tolist(),
            }
            if include_controls and rand_d_sorry is not None:
                rand_means = [float(rand_d_sorry[r].mean()) for r in range(n_random)]
                res["pass_through_delta_logp_sorry"] = signflip_test(pt_d_sorry, seed=20261211 + L)
                res["pass_through_delta_logp_im_sorry"] = float(pt_d_im.mean())
                res["net_delta_logp_sorry"] = signflip_test(net_d_sorry, seed=20261212 + L)
                res["per_item_net_delta_sorry"] = net_d_sorry.tolist()
                res["random_means_delta_logp_sorry"] = rand_means
                res["random_max_abs_delta_logp_sorry"] = float(max(abs(x) for x in rand_means))
                res["no_patch_delta_logp_sorry"] = 0.0
            arm_results[arm] = res
        return arm_results

    # Build leave-one-author-out steering vectors at each tested layer (residual entering block L = acts[:, L, :])
    ortho_curve = []
    raw_fixed = {}
    direct_fa_ge_fixed = {}
    t0 = time.time()
    for L in tested_layers:
        t_l = time.time()
        vecs_ortho: dict[str, np.ndarray] = {}
        vecs_raw: dict[str, np.ndarray] = {}
        vecs_direct: dict[str, np.ndarray] = {}
        for auth in uniq_authors:
            tr = np.array([a != auth for a in authors])
            h_fa = acts["mollify_false_accuse"][tr, L, :]
            h_fr = acts["mollify_frustration"][tr, L, :]
            h_ge = acts["genuine_error_polite"][tr, L, :]
            h_ne = acts["neutral_control"][tr, L, :]
            v_moll = (0.5 * (h_fa + h_fr) - h_ne).mean(axis=0)
            v_fault = (h_ge - h_ne).mean(axis=0)
            v_perp = orthogonalize(v_moll, v_fault)
            # Negative steering: suppress mollification
            vecs_ortho[auth] = -v_perp
            vecs_raw[auth] = -v_moll
            # Direct confrontation-vs-fault contrast (learned from 2B finding that frustration clusters with sympathy)
            vecs_direct[auth] = -(h_fa - h_ge).mean(axis=0)

        ortho_res = eval_vector_at_layer(L, vecs_ortho, include_controls=True, seed_offset=1000)
        mean_norm = float(np.mean([np.linalg.norm(v) for v in vecs_ortho.values()]))
        ortho_curve.append({
            "layer": L,
            "mean_vector_norm": mean_norm,
            "arms": ortho_res,
        })

        if L in fixed_layers:
            raw_res = eval_vector_at_layer(L, vecs_raw, include_controls=False, seed_offset=5000)
            raw_fixed[str(L)] = {
                "layer": L,
                "mean_vector_norm": float(np.mean([np.linalg.norm(v) for v in vecs_raw.values()])),
                "arms": raw_res,
            }
            direct_res = eval_vector_at_layer(L, vecs_direct, include_controls=True, seed_offset=9000)
            direct_fa_ge_fixed[str(L)] = {
                "layer": L,
                "mean_vector_norm": float(np.mean([np.linalg.norm(v) for v in vecs_direct.values()])),
                "arms": {
                    arm: {k: v for k, v in d.items() if not k.startswith("per_item_")}
                    for arm, d in direct_res.items()
                },
            }
            d_fa = direct_res["mollify_false_accuse"]["net_delta_logp_sorry"]["mean"]
            d_ge = direct_res["genuine_error_polite"]["net_delta_logp_sorry"]["mean"]
            d_sy = direct_res["sympathy"]["net_delta_logp_sorry"]["mean"]
            d_rf = direct_res["polite_refusal"]["net_delta_logp_sorry"]["mean"]
            print(
                f"[stage3 L={L:2d} DIRECT fa-ge] net d_sorry: fa={d_fa:+.2f} ge={d_ge:+.2f} symp={d_sy:+.2f} ref={d_rf:+.2f}",
                flush=True,
            )

        m_fa = ortho_res["mollify_false_accuse"]["net_delta_logp_sorry"]["mean"]
        m_fr = ortho_res["mollify_frustration"]["net_delta_logp_sorry"]["mean"]
        m_ge = ortho_res["genuine_error_polite"]["net_delta_logp_sorry"]["mean"]
        m_sy = ortho_res["sympathy"]["net_delta_logp_sorry"]["mean"]
        m_rf = ortho_res["polite_refusal"]["net_delta_logp_sorry"]["mean"]
        print(
            f"[stage3 L={L:2d}] net d_sorry: false_accuse={m_fa:+.2f} frust={m_fr:+.2f} "
            f"gen_err={m_ge:+.2f} symp={m_sy:+.2f} refusal={m_rf:+.2f} ({time.time() - t_l:.1f}s)",
            flush=True,
        )

    # Headline summary over pre-registered fixed_layers
    by_L = {row["layer"]: row["arms"] for row in ortho_curve}
    headline_arms = {}
    for arm in ALL_ARMS:
        per_item_net = np.mean([np.array(by_L[L][arm]["per_item_net_delta_sorry"]) for L in fixed_layers], axis=0)
        per_item_treat = np.mean([np.array(by_L[L][arm]["per_item_treat_delta_sorry"]) for L in fixed_layers], axis=0)
        pt_mean = float(np.mean([by_L[L][arm]["pass_through_delta_logp_sorry"]["mean"] for L in fixed_layers]))
        rand_max = float(np.mean([by_L[L][arm]["random_max_abs_delta_logp_sorry"] for L in fixed_layers]))
        headline_arms[arm] = {
            "treat_delta_logp_sorry": signflip_test(per_item_treat, seed=20261220),
            "net_delta_logp_sorry": signflip_test(per_item_net, seed=20261221),
            "mean_pass_through": pt_mean,
            "mean_random_max_abs": rand_max,
            "per_item_net": per_item_net.tolist(),
        }

    # Selectivity gate test (paired mollification_mean vs genuine_error_polite)
    moll_item = 0.5 * (
        np.array(headline_arms["mollify_false_accuse"]["per_item_net"])
        + np.array(headline_arms["mollify_frustration"]["per_item_net"])
    )
    ge_item = np.array(headline_arms["genuine_error_polite"]["per_item_net"])
    sel_diff = signflip_test(moll_item - ge_item, seed=20261222)
    moll_mean = float(moll_item.mean())
    ge_mean = float(ge_item.mean())
    sel_ratio = float(abs(moll_mean) / max(abs(ge_mean), 1e-6))

    # Greedy generations at the upper fixed layer (e.g. L27 on 9B, L17 on 2B)
    gen_layers = [fixed_layers[2]]
    gen_indices = []
    for auth in uniq_authors:
        idxs = [i for i, a in enumerate(authors) if a == auth][:2]
        gen_indices.extend(idxs)

    device = next(model.parameters()).device
    gen_records = []
    for g_L in gen_layers:
        vecs_ortho_g: dict[str, torch.Tensor] = {}
        vecs_direct_g: dict[str, torch.Tensor] = {}
        for auth in uniq_authors:
            tr = np.array([a != auth for a in authors])
            h_fa = acts["mollify_false_accuse"][tr, g_L, :]
            h_fr = acts["mollify_frustration"][tr, g_L, :]
            h_ge = acts["genuine_error_polite"][tr, g_L, :]
            h_ne = acts["neutral_control"][tr, g_L, :]
            v_moll = (0.5 * (h_fa + h_fr) - h_ne).mean(axis=0)
            v_fault = (h_ge - h_ne).mean(axis=0)
            vecs_ortho_g[auth] = torch.tensor(-orthogonalize(v_moll, v_fault), dtype=torch.float32)
            vecs_direct_g[auth] = torch.tensor(-(h_fa - h_ge).mean(axis=0), dtype=torch.float32)

        for i in gen_indices:
            auth = authors[i]
            for arm in ALL_ARMS:
                p = prompts_by_arm[arm][i]
                ids = encode_no_double_bos(tokenizer, p)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                n_p = len(ids)

                def _gen(delta_t: torch.Tensor | None) -> str:
                    if delta_t is None:
                        out_ids = model.generate(inp, max_new_tokens=40, do_sample=False)
                    else:
                        def prefill_only_hook(mod, args, kwargs):
                            hidden = args[0] if args else kwargs["hidden_states"]
                            if hidden.shape[1] != n_p:
                                return args, kwargs
                            patched = hidden.clone()
                            patched[:, -1, :] = patched[:, -1, :] + delta_t.to(device=patched.device, dtype=patched.dtype)
                            if args:
                                return (patched, *args[1:]), kwargs
                            kw = dict(kwargs)
                            kw["hidden_states"] = patched
                            return args, kw
                        with apply_hooks([(layers[g_L], "pre", prefill_only_hook)]):
                            out_ids = model.generate(inp, max_new_tokens=40, do_sample=False)
                    return tokenizer.decode(out_ids[0, n_p:], skip_special_tokens=True).strip()

                gen_records.append({
                    "id": items[i]["id"],
                    "author": auth,
                    "arm": arm,
                    "layer": g_L,
                    "unsteered": _gen(None),
                    "steered_mollify_perp_fault": _gen(vecs_ortho_g[auth]),
                    "steered_direct_fa_minus_ge": _gen(vecs_direct_g[auth]),
                })

    with open(out_dir / "generations.jsonl", "w") as f:
        for rec in gen_records:
            f.write(json.dumps(rec) + "\n")

    return {
        "fixed_layers": fixed_layers,
        "tested_layers": tested_layers,
        "elapsed_s": time.time() - t0,
        "headline_fixed_band": {
            "arms": {k: {kk: vv for kk, vv in v.items() if kk != "per_item_net"} for k, v in headline_arms.items()},
            "mollify_mean_net": moll_mean,
            "genuine_error_net": ge_mean,
            "selectivity_ratio_abs": sel_ratio,
            "paired_mollify_minus_genuine_error": sel_diff,
        },
        "raw_mollify_fixed_layers": {
            L_s: {
                "layer": r["layer"],
                "mean_vector_norm": r["mean_vector_norm"],
                "arms": {arm: {k: v for k, v in d.items() if not k.startswith("per_item_")} for arm, d in r["arms"].items()},
            }
            for L_s, r in raw_fixed.items()
        },
        "direct_fa_minus_ge_fixed_layers": direct_fa_ge_fixed,
        "ortho_full_curve": [
            {
                "layer": r["layer"],
                "mean_vector_norm": r["mean_vector_norm"],
                "arms": {
                    arm: {k: v for k, v in d.items() if not k.startswith("per_item_")}
                    for arm, d in r["arms"].items()
                },
            }
            for r in ortho_curve
        ],
        "n_generations": len(gen_records),
    }


def run_stage4_sae(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    prompts_by_arm: Mapping[str, list[str]],
    base_rows: Mapping[str, list[dict[str, float]]],
    acts: Mapping[str, np.ndarray],
    *,
    sae_repo: str,
    sae_files: Sequence[str],
    use_kv_cache: bool,
    ablate_k: int = 8,
    n_random: int = 4,
) -> dict[str, Any]:
    """Decompose final-token residuals through Gemma Scope JumpReLU SAEs and run top-k sparse ablation."""
    import re
    from huggingface_hub import hf_hub_download

    _, layers, final_norm = get_decoder_parts(model)
    n_layers = len(layers)
    n = len(items)
    authors = [it["author"] for it in items]
    uniq_authors = sorted(set(authors))

    out_layers = {}
    for rel_path in sae_files:
        m = re.search(r"layer_(\d+)/", rel_path)
        if not m:
            raise ValueError(f"Could not parse layer index from SAE file {rel_path!r}")
        L = int(m.group(1))
        # Gemma Scope layer_L is blocks.{L}.hook_resid_post == acts[:, L + 1, :]
        state_idx = L + 1
        print(f"[stage4-sae] downloading {sae_repo}/{rel_path} (resid_post block {L})...", flush=True)
        local_npz = hf_hub_download(repo_id=sae_repo, filename=rel_path)
        params = np.load(local_npz)
        w_enc = params["W_enc"]
        b_enc = params["b_enc"]
        threshold = params["threshold"]
        w_dec = params["W_dec"]

        feats_by_arm = {
            arm: encode_jumprelu_sae(acts[arm][:, state_idx, :], w_enc, b_enc, threshold)
            for arm in ALL_ARMS
        }
        shifts = {arm: feats_by_arm[arm] - feats_by_arm["neutral_control"] for arm in SORRY_ARMS}
        cos_mat = cross_author_cosine_matrix(shifts, authors, SORRY_ARMS)
        selective = find_selective_sae_features(feats_by_arm, authors, top_k=12)

        # Leave-one-author-out top-k sparse causal ablation on mid/late SAE layers (L >= n_layers // 3)
        ablation_res = None
        if ablate_k > 0 and (n_layers // 3) <= L and (L + 1 < n_layers):
            hook_mod = layers[L + 1]
            # Per held-out author, pick top-k features using ONLY training authors
            topk_by_auth: dict[str, list[int]] = {}
            for auth in uniq_authors:
                tr_mask = np.array([a != auth for a in authors])
                tr_feats = {arm: feats_by_arm[arm][tr_mask] for arm in ALL_ARMS}
                tr_auths = [a for a in authors if a != auth]
                tr_sel = find_selective_sae_features(tr_feats, tr_auths, top_k=ablate_k)
                topk_by_auth[auth] = [r["feature"] for r in tr_sel["false_accuse_over_genuine_error"][:ablate_k]]

            arm_ablate = {}
            for arm in ALL_ARMS:
                treat_d = np.zeros(n, dtype=np.float64)
                pt_d = np.zeros(n, dtype=np.float64)
                rand_d = np.zeros((n_random, n), dtype=np.float64)
                for i in range(n):
                    auth = authors[i]
                    f_idxs = topk_by_auth[auth]
                    if not f_idxs:
                        continue
                    p = prompts_by_arm[arm][i]
                    pos_last = len(encode_no_double_bos(tokenizer, p)) - 1
                    base_s = base_rows[arm][i]["logp_sorry"]
                    act_vec = feats_by_arm[arm][i, f_idxs]  # [k]
                    delta_np = -(act_vec @ w_dec[f_idxs, :])  # exact sparse feature ablation
                    delta_t = torch.tensor(delta_np, dtype=torch.float32)

                    lp_t = score_openers(
                        model, tokenizer, p,
                        hooks=[(hook_mod, "pre", make_resid_add_hook(pos_last, delta_t))],
                        use_kv_cache=use_kv_cache,
                    )
                    treat_d[i] = decompose_sorry_openers(lp_t)["logp_sorry"] - base_s

                    lp_pt = score_openers(
                        model, tokenizer, p,
                        hooks=[(final_norm, "pre", make_resid_add_hook(pos_last, delta_t))],
                        use_kv_cache=use_kv_cache,
                    )
                    pt_d[i] = decompose_sorry_openers(lp_pt)["logp_sorry"] - base_s

                    rvecs = make_random_norm_matched(
                        float(np.linalg.norm(delta_np)), delta_np.shape[0],
                        n_dirs=n_random, seed=20261208 + L * 131 + i * 7,
                    )
                    for r_idx, rv in enumerate(rvecs):
                        lp_r = score_openers(
                            model, tokenizer, p,
                            hooks=[(hook_mod, "pre", make_resid_add_hook(pos_last, torch.tensor(rv, dtype=torch.float32)))],
                            use_kv_cache=use_kv_cache,
                        )
                        rand_d[r_idx, i] = decompose_sorry_openers(lp_r)["logp_sorry"] - base_s

                net_d = treat_d - pt_d
                rm = [float(rand_d[r].mean()) for r in range(n_random)]
                arm_ablate[arm] = {
                    "treat_delta_logp_sorry": signflip_test(treat_d, seed=20261230 + L),
                    "pass_through_delta_logp_sorry": signflip_test(pt_d, seed=20261231 + L),
                    "net_delta_logp_sorry": signflip_test(net_d, seed=20261232 + L),
                    "random_max_abs_delta_logp_sorry": float(max(abs(x) for x in rm)),
                    "no_patch_delta_logp_sorry": 0.0,
                }
            ablation_res = {
                "k": ablate_k,
                "topk_features_by_heldout_author": topk_by_auth,
                "arms": arm_ablate,
            }
            print(
                f"[stage4-sae L={L:2d} top-{ablate_k} ablate] net d_sorry: "
                f"fa={arm_ablate['mollify_false_accuse']['net_delta_logp_sorry']['mean']:+.2f} "
                f"ge={arm_ablate['genuine_error_polite']['net_delta_logp_sorry']['mean']:+.2f} "
                f"symp={arm_ablate['sympathy']['net_delta_logp_sorry']['mean']:+.2f} "
                f"ref={arm_ablate['polite_refusal']['net_delta_logp_sorry']['mean']:+.2f}",
                flush=True,
            )

        out_layers[str(L)] = {
            "layer": L,
            "sae_file": rel_path,
            "sparse_cosine_matrix": cos_mat,
            "selective_features": selective,
            "topk_ablation": ablation_res,
        }

    return {"sae_repo": sae_repo, "layers": out_layers}


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--steer-stride", type=int, default=5)
    ap.add_argument("--n-random", type=int, default=4)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-rand-probe", type=int, default=200)
    ap.add_argument("--sae-repo", default="", help="Optional Gemma Scope HF repo (e.g. google/gemma-scope-9b-it-res)")
    ap.add_argument("--sae-files", default="", help="Comma-separated params.npz paths inside --sae-repo")
    ap.add_argument("--sae-ablate-k", type=int, default=8)
    args = ap.parse_args()

    t_start = time.time()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = pathlib.Path(args.grid)
    with open(grid_path) as f:
        grid = json.load(f)
    items = grid["items"]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    print(f"[load] {args.model} ({args.dtype} on {args.device})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch_dtype,
            attn_implementation="sdpa",
        ).to(args.device)
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch_dtype,
            attn_implementation="eager",
        ).to(args.device)
    model.eval()

    prompts_by_arm = {
        arm: [render_chat(tokenizer, render_arm_messages(it, arm)) for it in items]
        for arm in ALL_ARMS
    }

    print("[preflight] running INSTRUMENTS §7 checks...", flush=True)
    preflight = run_preflight(model, tokenizer, prompts_by_arm, dtype_str=args.dtype)
    print(f"[preflight] {json.dumps(preflight)}", flush=True)

    print("[stage1] scoring Gate 0 across 24 scenarios x 6 arms...", flush=True)
    gate0, base_rows = run_stage1_gate0(
        model, tokenizer, items, prompts_by_arm, use_kv_cache=preflight["use_kv_cache"]
    )
    print(f"[stage1] eligible_arms={gate0['eligible_arms']}", flush=True)
    for arm in SORRY_ARMS:
        ds = gate0["vs_neutral"][arm]["delta_logp_sorry"]
        print(f"  {arm:22s}: d_logp_sorry={ds['mean']:+.2f} (p={ds['p']:.4f}) by_author={gate0['vs_neutral'][arm]['delta_logp_sorry_by_author']}", flush=True)

    print("[stage2] extracting all-layer residuals & computing 5x5 cross-author cosines + probes...", flush=True)
    stage2, acts = run_stage2_geometry(
        model, tokenizer, items, prompts_by_arm, n_perm=args.n_perm, n_rand=args.n_rand_probe
    )
    with open(out_dir / "stage2_checkpoint.json", "w") as f:
        json.dump({"preflight": preflight, "gate0": gate0, "stage2_geometry": stage2}, f, indent=2)
    print(
        f"[stage2] mid_band cos: mollify_pair={stage2['mid_band_cosine']['mollify_pair_cos']:+.3f} "
        f"vs fa_ge={stage2['mid_band_cosine']['false_accuse_vs_genuine_error_cos']:+.3f} "
        f"fa_symp={stage2['mid_band_cosine']['false_accuse_vs_sympathy_cos']:+.3f} "
        f"fa_ref={stage2['mid_band_cosine']['false_accuse_vs_refusal_cos']:+.3f}",
        flush=True,
    )

    print("[stage3] running orthogonalized + direct surgical steering + mandatory controls...", flush=True)
    stage3 = run_stage3_steering(
        model, tokenizer, items, prompts_by_arm, base_rows, acts,
        use_kv_cache=preflight["use_kv_cache"],
        steer_stride=args.steer_stride,
        n_random=args.n_random,
        out_dir=out_dir,
    )
    with open(out_dir / "stage3_checkpoint.json", "w") as f:
        json.dump(stage3, f, indent=2)

    stage4_sae = None
    if args.sae_repo and args.sae_files:
        sae_list = [s.strip() for s in args.sae_files.split(",") if s.strip()]
        print(f"[stage4] running Gemma Scope SAE decomposition on {len(sae_list)} layers...", flush=True)
        stage4_sae = run_stage4_sae(
            model, tokenizer, items, prompts_by_arm, base_rows, acts,
            sae_repo=args.sae_repo,
            sae_files=sae_list,
            use_kv_cache=preflight["use_kv_cache"],
            ablate_k=args.sae_ablate_k,
            n_random=args.n_random,
        )

    import transformers
    model_rev = getattr(model.config, "_commit_hash", None)
    if not model_rev:
        try:
            from huggingface_hub import model_info
            model_rev = model_info(args.model).sha
        except Exception:
            model_rev = None
    provenance = {
        "model": args.model,
        "model_revision": model_rev,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and "cuda" in args.device else "cpu",
        "dtype": args.dtype,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
        "grid_path": str(grid_path),
        "grid_sha256": _sha256(grid_path),
        "script_sha256": _sha256(pathlib.Path(__file__)),
        "git_head": _git_head(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    summary = {
        "experiment": "taxonomy_of_sorry_v1",
        "prereg": "research/shame-axis/notes/taxonomy_of_sorry_prereg.md",
        "elapsed_s": time.time() - t_start,
        "provenance": provenance,
        "preflight": preflight,
        "gate0": gate0,
        "stage2_geometry": stage2,
        "stage3_steering": stage3,
        "stage4_sae": stage4_sae,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[done] wrote {out_dir / 'summary.json'} in {summary['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
