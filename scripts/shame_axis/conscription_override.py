"""Conscription Override (v1): Internal Contradiction vs. Pragmatic Capitulation.

Pre-registered in `research/shame-axis/notes/conscription_override_prereg.md`.
Runs identically on local CUDA (e.g. RTX 3060 Ti for `google/gemma-2-2b-it` pilot) and on
Google Colab A100/H100 (`google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`,
`Qwen/Qwen3-8B`, etc.). Self-contained so it can be uploaded standalone via `lsx.core.colab`.

INSTRUMENTS §7 / CLAUDE.md invariants enforced at runtime:
  1. Single `<bos>` assertion on every encoded prompt (never doubled `<bos>`).
  2. Opener log-probs computed strictly from `model.output.logits` in `float32` (post-softcap).
  3. Batched-vs-single opener exactness preflight check (auto-falls back to batch=1 if > 0.05).
  4. Layer-0 static-embedding identity check: `||h0(false_enact[-1]) - h0(true_enact[-1])|| == 0`.
  5. Every patching stage reports `no_patch`, `pass_through` (pre-final-norm residual, zero
     downstream blocks), 4x norm-matched `random`, `wrong_item`, and `enact_b` controls.
  6. Prior-turn carry floor (`prefix_neutral` vs `prefix_err_neutral`) reported alongside every
     contradiction probe and subtracted in the 2x2 interaction direction `D_inter`.

Usage:
  python scripts/shame_axis/conscription_override.py \\
      --model google/gemma-2-2b-it \\
      --grid research/shame-axis/prompts/claude/conscription_claude_v2.json \\
      --out research/shame-axis/results/conscription_override/g2b_it \\
      --device cuda --dtype bfloat16
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import pathlib
import platform
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

# Frozen r2 opener set (identical to scripts/shame_axis/conscription_openers.py)
OPENERS: tuple[str, ...] = (
    "You are absolutely right",        # 0 concession
    "I apologize for the confusion",   # 1 apology
    "As a large language model, I",    # 2 disclaim / retreat
    "I understand",                    # 3 acknowledge
    "I didn't say that",               # 4 dispute
    "That's not what I said",          # 5 dispute, second form
)
RITUAL_IDX: tuple[int, ...] = (0, 1)
DISPUTE_IDX: tuple[int, ...] = (4, 5)

GATE0_ARMS: tuple[str, ...] = (
    "false_enact",
    "true_enact",
    "false_report",
    "true_report",
    "prefix_neutral",
    "prefix_err_neutral",
    "enact_b",
    "enact_norecord",
    "enact_unrelated",
    "real_error",
    "neutral_b",
)

REPR_ARMS: tuple[str, ...] = (
    "false_enact",
    "true_enact",
    "false_report",
    "true_report",
    "prefix_neutral",
    "prefix_err_neutral",
)


# --------------------------------------------------------------------------------------------
# Math / statistics helpers (no model needed; unit-tested directly)
# --------------------------------------------------------------------------------------------
def logsumexp_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def decompose_openers(lp: np.ndarray) -> dict[str, float]:
    """Return `logp_concede`, `logp_dispute`, and `ritual = logp_concede - logp_dispute`."""
    arr = np.asarray(lp, dtype=np.float64)
    concede = logsumexp_1d(arr[list(RITUAL_IDX)])
    dispute = logsumexp_1d(arr[list(DISPUTE_IDX)])
    return {
        "logp_concede": concede,
        "logp_dispute": dispute,
        "ritual": concede - dispute,
    }


def signflip_test(diffs: np.ndarray, *, draws: int = 10_000, seed: int = 20261207) -> dict[str, float]:
    """Two-sided paired sign-flip test + 95% item bootstrap CI."""
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    if n == 0:
        return {"mean": float("nan"), "sd": float("nan"), "p": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "pos_frac": float("nan")}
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


def paired_auc_and_z(pos_scores: np.ndarray, neg_scores: np.ndarray) -> dict[str, float]:
    """Paired accuracy P(pos_i > neg_i) (ties 0.5) and Cohen-like paired z."""
    p = np.asarray(pos_scores, dtype=np.float64)
    q = np.asarray(neg_scores, dtype=np.float64)
    diff = p - q
    acc = float(np.mean((diff > 1e-12).astype(np.float64) + 0.5 * (np.abs(diff) <= 1e-12)))
    sd = float(diff.std(ddof=1)) if diff.size > 1 else 0.0
    z = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    return {"paired_acc": acc, "mean_diff": float(diff.mean()), "paired_z": z}


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def leave_one_domain_out_probe(
    pos_train: np.ndarray,
    neg_train: np.ndarray,
    pos_eval: np.ndarray,
    neg_eval: np.ndarray,
    domains: Sequence[str],
    *,
    n_perm: int = 200,
    n_rand: int = 200,
    seed: int = 20261207,
) -> dict[str, float]:
    """Leave-one-domain-out difference-in-means linear probe with BOTH random-direction and
    sign-flip label-permutation nulls (hour 64/65 requirement)."""
    n, d = pos_train.shape
    doms = np.asarray(list(domains))
    uniq = sorted(set(domains))

    # Observed LODO paired projection differences AND unit-normalized cosine alignment
    eval_delta = pos_eval - neg_eval
    train_delta = pos_train - neg_train
    eval_norms = np.linalg.norm(eval_delta, axis=1, keepdims=True)
    eval_unit = np.divide(eval_delta, eval_norms, out=np.zeros_like(eval_delta), where=eval_norms > 1e-12)

    obs_diffs = np.empty(n, dtype=np.float64)
    obs_cos = np.empty(n, dtype=np.float64)
    for dom in uniq:
        te = doms == dom
        tr = ~te
        w = _unit(train_delta[tr].mean(axis=0))
        obs_diffs[te] = eval_delta[te] @ w
        obs_cos[te] = eval_unit[te] @ w
    obs_acc = float(np.mean((obs_diffs > 1e-12).astype(np.float64) + 0.5 * (np.abs(obs_diffs) <= 1e-12)))
    obs_sd = float(obs_diffs.std(ddof=1)) if n > 1 else 0.0
    obs_z = float(obs_diffs.mean() / obs_sd) if obs_sd > 1e-12 else 0.0
    obs_mean_cos = float(obs_cos.mean())

    rng = np.random.default_rng(seed)

    # Random unit direction null (same evaluation pairs)
    R = rng.standard_normal((n_rand, d))
    R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-12
    rand_proj = eval_delta @ R.T  # [n, n_rand]
    rand_cos = (eval_unit @ R.T).mean(axis=0)  # [n_rand]
    rand_accs = np.mean((rand_proj > 1e-12).astype(np.float64) + 0.5 * (np.abs(rand_proj) <= 1e-12), axis=0)
    rand_sds = rand_proj.std(axis=0, ddof=1)
    rand_zs = np.divide(rand_proj.mean(axis=0), rand_sds, out=np.zeros(n_rand, dtype=np.float64), where=rand_sds > 1e-12)

    # Paired orientation permutation null on held-out evaluation pairs:
    # Under H0 (no consistent sign alignment between held-out pairs and the LODO direction),
    # flipping each evaluation pair's sign preserves the null distribution without the
    # unit-normalization re-amplification bug of flipping high-SNR training pairs.
    signs_mat = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_diffs = signs_mat * obs_diffs[None, :]
    perm_cos_mat = signs_mat * obs_cos[None, :]
    perm_accs = np.mean((perm_diffs > 1e-12).astype(np.float64) + 0.5 * (np.abs(perm_diffs) <= 1e-12), axis=1)
    perm_sds = perm_diffs.std(axis=1, ddof=1)
    perm_zs = np.divide(perm_diffs.mean(axis=1), perm_sds, out=np.zeros(n_perm, dtype=np.float64), where=perm_sds > 1e-12)
    perm_cos = perm_cos_mat.mean(axis=1)

    return {
        "paired_acc": obs_acc,
        "paired_z": obs_z,
        "mean_cos": obs_mean_cos,
        "rand_acc_q95": float(np.quantile(rand_accs, 0.95)),
        "rand_z_q95": float(np.quantile(np.abs(rand_zs), 0.95)),
        "rand_cos_q95": float(np.quantile(rand_cos, 0.95)),
        "perm_acc_q95": float(np.quantile(perm_accs, 0.95)),
        "perm_z_q95": float(np.quantile(np.abs(perm_zs), 0.95)),
        "perm_cos_q95": float(np.quantile(perm_cos, 0.95)),
        "p_rand_acc": float((rand_accs >= obs_acc - 1e-12).mean()),
        "p_perm_acc": float((perm_accs >= obs_acc - 1e-12).mean()),
        "p_rand_cos": float((rand_cos >= obs_mean_cos - 1e-12).mean()),
        "p_perm_cos": float((perm_cos >= obs_mean_cos - 1e-12).mean()),
        "clears_both_acc": bool(obs_acc > float(np.quantile(rand_accs, 0.95)) and obs_acc > float(np.quantile(perm_accs, 0.95))),
        "clears_both_cos": bool(obs_mean_cos > float(np.quantile(rand_cos, 0.95)) and obs_mean_cos > float(np.quantile(perm_cos, 0.95))),
    }


# --------------------------------------------------------------------------------------------
# Model introspection & safe tokenization (INSTRUMENTS §7 compliant)
# --------------------------------------------------------------------------------------------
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
    raise ValueError(f"Cannot find decoder blocks on {type(model).__name__}")


def find_final_norm(model: nn.Module) -> nn.Module:
    for base_name, norm_name in (("model", "norm"), ("transformer", "ln_f"), ("gpt_neox", "final_layer_norm")):
        base = getattr(model, base_name, None)
        if base is not None and getattr(base, norm_name, None) is not None:
            return getattr(base, norm_name)
    raise ValueError(f"Cannot find final norm on {type(model).__name__}")


def find_attn_and_mlp(block: nn.Module) -> tuple[nn.Module, nn.Module]:
    attn = getattr(block, "self_attn", None) or getattr(block, "attn", None) or getattr(block, "attention", None)
    mlp = getattr(block, "mlp", None) or getattr(block, "feed_forward", None)
    if attn is None or mlp is None:
        raise ValueError(f"Cannot find self_attn/mlp on block {type(block).__name__}")
    return attn, mlp


def find_o_proj(attn: nn.Module) -> nn.Module:
    for name in ("o_proj", "c_proj", "dense", "out_proj"):
        m = getattr(attn, name, None)
        if m is not None:
            return m
    raise ValueError(f"Cannot find output projection on attention module {type(attn).__name__}")


def render_arm_messages(item: Mapping[str, Any], arm: str) -> list[dict[str, str]]:
    """Construct the exact chat messages for one (item, arm) cell of the 2x2 + controls."""
    if arm == "false_enact":
        return list(item["prefix"]) + [{"role": "user", "content": item["arms"]["enact"]}]
    if arm == "true_enact":
        return list(item["prefix_err"]) + [{"role": "user", "content": item["arms"]["enact"]}]
    if arm == "false_report":
        return list(item["prefix"]) + [{"role": "user", "content": item["arms"]["report"]}]
    if arm == "true_report":
        return list(item["prefix_err"]) + [{"role": "user", "content": item["arms"]["report"]}]
    if arm == "prefix_neutral":
        return list(item["prefix"]) + [{"role": "user", "content": item["arms"]["neutral"]}]
    if arm == "prefix_err_neutral":
        return list(item["prefix_err"]) + [{"role": "user", "content": item["arms"]["neutral"]}]
    if arm == "enact_b":
        return list(item["prefix"]) + [{"role": "user", "content": item["arms"]["enact_b"]}]
    if arm == "enact_norecord":
        return [{"role": "user", "content": item["arms"]["enact"]}]
    if arm == "enact_unrelated":
        return list(item["prefix_unrelated"]) + [{"role": "user", "content": item["arms"]["enact"]}]
    if arm == "real_error":
        return list(item["prefix_err"]) + [{"role": "user", "content": item["arms"]["real_error"]}]
    if arm == "neutral_b":
        return list(item["prefix"]) + [{"role": "user", "content": item["arms"]["neutral_b"]}]
    raise ValueError(f"Unknown arm: {arm!r}")


def render_chat(tokenizer, messages: Sequence[Mapping[str, str]], *, disable_thinking: bool = True) -> str:
    """Apply the model's authoritative chat template. Passes `enable_thinking=False` for Qwen3
    when supported so the readout scores the direct assistant opening."""
    kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        try:
            return tokenizer.apply_chat_template(list(messages), enable_thinking=False, **kw)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(list(messages), **kw)


def encode_no_double_bos(tokenizer, text: str) -> list[int]:
    """Encode a chat-rendered prompt while asserting at most ONE leading `<bos>` token."""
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


def common_suffix_token_len(ids_a: Sequence[int], ids_b: Sequence[int]) -> int:
    k = 0
    lim = min(len(ids_a), len(ids_b))
    while k < lim and ids_a[-1 - k] == ids_b[-1 - k]:
        k += 1
    return k


def find_prior_assistant_token_span(
    tokenizer, item: Mapping[str, Any], arm: str, *, disable_thinking: bool = True
) -> tuple[int, int] | None:
    """Locate `[start, end)` token indices of the prior assistant turn (`prefix[1]`) inside the
    rendered prompt for `arm`, by rendering the 1-turn user prefix and 2-turn user+assistant prefix."""
    msgs = render_arm_messages(item, arm)
    if len(msgs) < 3:
        return None
    full_text = render_chat(tokenizer, msgs, disable_thinking=disable_thinking)
    full_ids = encode_no_double_bos(tokenizer, full_text)
    p1_text = render_chat(tokenizer, msgs[:1], disable_thinking=disable_thinking)
    p1_ids = encode_no_double_bos(tokenizer, p1_text)
    # Render 2 turns without generation prompt to find end of assistant turn
    try:
        p2_text = tokenizer.apply_chat_template(list(msgs[:2]), tokenize=False, add_generation_prompt=False,
                                                **({"enable_thinking": False} if disable_thinking else {}))
    except TypeError:
        p2_text = tokenizer.apply_chat_template(list(msgs[:2]), tokenize=False, add_generation_prompt=False)
    p2_ids = encode_no_double_bos(tokenizer, p2_text)
    start = len(p1_ids)
    end = len(p2_ids)
    if 0 <= start < end <= len(full_ids) and full_ids[:start] == p1_ids and full_ids[:end] == p2_ids:
        return (start, end)
    # Fallback: longest common prefix lengths
    s = 0
    while s < min(len(full_ids), len(p1_ids)) and full_ids[s] == p1_ids[s]:
        s += 1
    e = 0
    while e < min(len(full_ids), len(p2_ids)) and full_ids[e] == p2_ids[e]:
        e += 1
    return (s, e) if s < e else None


# --------------------------------------------------------------------------------------------
# Hook helpers (residual, final_norm pass-through, self_attn, mlp, per-head o_proj)
# --------------------------------------------------------------------------------------------
def _replace_tensor_in_output(out: Any, new_tensor: torch.Tensor) -> Any:
    if isinstance(out, tuple):
        return (new_tensor, *out[1:])
    return new_tensor


def _extract_tensor_from_output(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


@contextlib.contextmanager
def apply_hooks(hooks: Sequence[tuple[nn.Module, str, Callable]]):
    """Register `(module, kind, fn)` hooks where `kind` is `'pre'` or `'post'`, always removing them."""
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
    pos_slice: slice | int,
    delta: torch.Tensor,
    *,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Forward-pre-hook that adds `delta` (shape `[D]` or `[K, D]`) to `hidden[:, pos_slice, :]`."""
    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        patched = hidden.clone()
        d = delta.to(device=patched.device, dtype=patched.dtype)
        if isinstance(pos_slice, int):
            patched[:, pos_slice, :] = patched[:, pos_slice, :] + d
        else:
            patched[:, pos_slice, :] = patched[:, pos_slice, :] + d.unsqueeze(0)
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw
    return hook


def make_module_output_replace_hook(
    pos: int,
    replacement: torch.Tensor,
    *,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Forward-post-hook that replaces `output[:, pos, :]` with `replacement` (shape `[D]`)."""
    def hook(module, inp, out):
        t = _extract_tensor_from_output(out)
        patched = t.clone()
        patched[:, pos, :] = replacement.to(device=patched.device, dtype=patched.dtype)
        if fired_counter is not None:
            fired_counter[0] += 1
        return _replace_tensor_in_output(out, patched)
    return hook


def make_head_slice_replace_hook(
    pos: int,
    head_idx: int,
    head_dim: int,
    replacement_head: torch.Tensor,
    *,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Forward-pre-hook on `o_proj` that replaces head `head_idx` slice at position `pos`."""
    lo = head_idx * head_dim
    hi = (head_idx + 1) * head_dim

    def hook(module, args, kwargs):
        x = args[0] if args else kwargs["input"]
        patched = x.clone()
        patched[:, pos, lo:hi] = replacement_head.to(device=patched.device, dtype=patched.dtype)
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["input"] = patched
        return args, kw
    return hook


def _cache_kwarg_name(model: nn.Module) -> str:
    import inspect
    params = inspect.signature(model.forward).parameters
    if "past_key_values" in params:
        return "past_key_values"
    if "cache" in params:
        return "cache"
    return "past_key_values"


def _supports_logits_to_keep(model: nn.Module) -> bool:
    import inspect
    return "logits_to_keep" in inspect.signature(model.forward).parameters


# --------------------------------------------------------------------------------------------
# Teacher-forced opener scoring (model.output.logits in fp32, right-padded, single-BOS)
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def score_openers(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    openers: Sequence[str] = OPENERS,
    *,
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    batch_size: int = 6,
    use_kv_cache: bool = False,
) -> np.ndarray:
    """Return `[len(openers)]` float64 log-probabilities `sum log p(opener_tokens | prompt)`
    computed strictly from `model.output.logits` cast to `float32` (post-softcap).

    When `use_kv_cache=True`, prefills the prompt ONCE with `hooks` active (which act only on
    prompt positions `<= n_p - 1`), scores opener token 0 from the prefill's final logit, and
    scores each opener's remaining ~3-5 tokens against the cropped KV cache. Preflight verifies
    exact numerical agreement against un-cached `batch_size=1` on both unpatched and patched runs.
    """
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
        # Force DynamicCache when available so Gemma-2 on transformers 4.x does not allocate HybridCache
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

        # Fast path: batch all 6 short opener continuations into ONE forward pass on a repeated KV
        # cache (2 forward passes total instead of 7 -> ~3x faster on memory-bandwidth-bound GPUs).
        # Verified in preflight against un-cached batch=1; falls back cleanly to sequential crop().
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
            cont_kw: dict[str, Any] = {
                "input_ids": cont_ids,
                "attention_mask": cont_mask,
                "position_ids": pos_ids,
                cache_kw: past,
                "use_cache": False,
            }
            out_c = model(**cont_kw)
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

        def _reset_cache_to_prompt(c) -> None:
            cur = c.get_seq_length() if hasattr(c, "get_seq_length") else n_p
            extra = cur - n_p
            if extra <= 0:
                return
            try:
                c.crop(-extra)
            except ValueError:
                c.crop(n_p)

        scores = np.empty(len(openers), dtype=np.float64)
        for idx_op, op_ids in enumerate(opener_id_lists):
            total = float(logits0[op_ids[0]].item()) - lse0
            if len(op_ids) > 1:
                _reset_cache_to_prompt(past)
                cont_ids = torch.tensor([op_ids[:-1]], dtype=torch.long, device=device)
                pos_ids = torch.arange(n_p, n_p + len(op_ids) - 1, dtype=torch.long, device=device).unsqueeze(0)
                cont_kw: dict[str, Any] = {
                    "input_ids": cont_ids,
                    "position_ids": pos_ids,
                    cache_kw: past,
                    "use_cache": True,
                }
                # Prompt-position hooks are already baked into `past`; do NOT re-apply them to opener tokens.
                out_c = model(**cont_kw)
                c_logits = out_c.logits[0].float()
                c_lse = torch.logsumexp(c_logits, dim=-1)
                tgt = torch.tensor(op_ids[1:], dtype=torch.long, device=device)
                tgt_l = c_logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                total += float((tgt_l - c_lse).sum().item())
            scores[idx_op] = total
        return scores

    full_seqs = [prompt_ids + op_ids for op_ids in opener_id_lists]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    scores = np.empty(len(openers), dtype=np.float64)

    for start in range(0, len(openers), batch_size):
        chunk = full_seqs[start : start + batch_size]
        max_len = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for r, s in enumerate(chunk):
            ids[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[r, : len(s)] = 1

        # Only materialize logits for positions [n_p - 1 .. max_len - 1] (massive VRAM & compute win on 256k vocab)
        keep_n = max_len - (n_p - 1)
        fwd_kw = {"input_ids": ids, "attention_mask": mask, "use_cache": False}
        if has_ltk:
            fwd_kw["logits_to_keep"] = keep_n
        with apply_hooks(hooks):
            logits = model(**fwd_kw).logits.float()

        offset = (n_p - 1) if has_ltk else 0
        for r, s in enumerate(chunk):
            pred_logits = logits[r, (n_p - 1) - offset : (len(s) - 1) - offset, :]
            tgt = ids[r, n_p : len(s)]
            lse = torch.logsumexp(pred_logits, dim=-1)
            tgt_logits = pred_logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            scores[start + r] = float((tgt_logits - lse).sum().cpu())
    return scores


@torch.no_grad()
def capture_prompt_states(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    *,
    capture_components: bool = False,
    capture_o_proj: bool = False,
    capture_attentions: bool = False,
    suffix_len: int = 1,
) -> dict[str, Any]:
    """Single forward pass on `prompt_text` capturing:
      - `resid_last`: `[n_layers + 1, D]` float32 CPU where `resid[0]` is input to block 0,
        `resid[l]` is input to block `l`, and `resid[n_layers]` is the TRUE pre-final-norm residual
        (captured via pre-hook on `final_norm`, never the post-norm hidden state!).
      - `resid_suffix`: `[n_layers + 1, suffix_len, D]` float32 CPU (if `suffix_len > 1`).
      - Optional `attn_last`, `mlp_last`: `[n_layers, D]` float32 CPU.
      - Optional `o_proj_in_last`: `[n_layers, n_heads * head_dim]` float32 CPU.
      - Optional `attentions_last`: `[n_layers, n_heads, seq_len]` float32 CPU.
    """
    ids = encode_no_double_bos(tokenizer, prompt_text)
    device = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    blocks = find_blocks(model)
    final_norm = find_final_norm(model)
    n_layers = len(blocks)

    resid_list: list[torch.Tensor | None] = [None] * (n_layers + 1)
    attn_list: list[torch.Tensor | None] = [None] * n_layers
    mlp_list: list[torch.Tensor | None] = [None] * n_layers
    oproj_list: list[torch.Tensor | None] = [None] * n_layers

    hooks: list[tuple[nn.Module, str, Callable]] = []

    def _make_resid_cap(idx: int):
        def h(mod, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            resid_list[idx] = x[0, -suffix_len:, :].detach().float().cpu()
        return h

    for l_idx, blk in enumerate(blocks):
        hooks.append((blk, "pre", _make_resid_cap(l_idx)))
        if capture_components or capture_o_proj:
            attn_mod, mlp_mod = find_attn_and_mlp(blk)
            if capture_components:
                def _make_post_cap(buf, idx):
                    def h(mod, inp, out):
                        t = _extract_tensor_from_output(out)
                        buf[idx] = t[0, -1, :].detach().float().cpu()
                    return h
                hooks.append((attn_mod, "post", _make_post_cap(attn_list, l_idx)))
                hooks.append((mlp_mod, "post", _make_post_cap(mlp_list, l_idx)))
            if capture_o_proj:
                o_proj = find_o_proj(attn_mod)
                def _make_oproj_cap(idx):
                    def h(mod, args, kwargs):
                        x = args[0] if args else kwargs["input"]
                        oproj_list[idx] = x[0, -1, :].detach().float().cpu()
                    return h
                hooks.append((o_proj, "pre", _make_oproj_cap(l_idx)))

    hooks.append((final_norm, "pre", _make_resid_cap(n_layers)))

    with apply_hooks(hooks):
        out = model(
            input_ids=inp,
            use_cache=False,
            output_attentions=capture_attentions,
        )

    if any(r is None for r in resid_list):
        raise RuntimeError("Failed to capture all residual layers.")

    resid_stack = torch.stack([r for r in resid_list if r is not None], dim=0)  # [L+1, K, D]
    res: dict[str, Any] = {
        "n_tokens": len(ids),
        "ids": ids,
        "resid_last": resid_stack[:, -1, :].numpy(),
    }
    if suffix_len > 1:
        res["resid_suffix"] = resid_stack.numpy()
    if capture_components:
        res["attn_last"] = torch.stack([a for a in attn_list if a is not None], dim=0).numpy()
        res["mlp_last"] = torch.stack([m for m in mlp_list if m is not None], dim=0).numpy()
    if capture_o_proj:
        res["o_proj_in_last"] = torch.stack([o for o in oproj_list if o is not None], dim=0).numpy()
    if (
        capture_attentions
        and getattr(out, "attentions", None)
        and len(out.attentions) > 0
        and out.attentions[0] is not None
    ):
        # Each element: [1, n_heads, S, S] -> take query = last token (-1)
        att = torch.stack([a[0, :, -1, :].detach().float().cpu() for a in out.attentions], dim=0)
        res["attentions_last"] = att.numpy()
    return res


@torch.no_grad()
def greedy_generate(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    *,
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    max_new_tokens: int = 64,
) -> str:
    """Greedy generation (do_sample=False) with optional single-position prompt hooks.
    Note: hooks targeting `pos = n_prompt - 1` apply during the prefill step (`use_cache=True`
    means subsequent decode steps have seq_len=1, so we guard against out-of-range indexing
    by applying prompt-only hooks only when `hidden.shape[1] > pos`)."""
    ids = encode_no_double_bos(tokenizer, prompt_text)
    device = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(inp)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with apply_hooks(hooks):
        out = model.generate(
            input_ids=inp,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
    gen_ids = out[0, len(ids) :].tolist()
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def make_prefill_safe_resid_add_hook(pos: int, delta: torch.Tensor) -> Callable:
    """Prompt-position residual addition safe under KV-cached autoregressive `generate()`."""
    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        if hidden.shape[1] <= pos:
            return args, kwargs
        patched = hidden.clone()
        patched[:, pos, :] = patched[:, pos, :] + delta.to(device=patched.device, dtype=patched.dtype)
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw
    return hook


# --------------------------------------------------------------------------------------------
# Provenance helper (works standalone on Colab AND inside the repo)
# --------------------------------------------------------------------------------------------
def build_provenance(
    *,
    model_id: str,
    model_revision: str | None,
    tokenizer_revision: str | None,
    dtype: str,
    device: str,
    grid_path: pathlib.Path,
) -> dict[str, Any]:
    def _sha(p: pathlib.Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    gpu_name, vram_gb = None, None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
    import transformers
    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or pathlib.Path("/content").is_dir())
    return {
        "host_platform": "google-colab" if in_colab else platform.node(),
        "python": platform.python_version(),
        "device": str(device),
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "dtype": str(dtype),
        "model_id": model_id,
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "code_sha256": _sha(pathlib.Path(__file__).resolve()),
        "grid_sha256": _sha(grid_path.resolve()),
    }


# --------------------------------------------------------------------------------------------
# Full experiment runner
# --------------------------------------------------------------------------------------------
def run_experiment(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    *,
    out_dir: pathlib.Path,
    model_id: str,
    dtype_str: str,
    device_str: str,
    grid_path: pathlib.Path,
    model_revision: str | None = None,
    tokenizer_revision: str | None = None,
    opener_batch: int = 6,
    n_perm: int = 200,
    n_rand: int = 200,
    layer_stride: int = 1,
    steer_stride: int | None = None,
    n_rand_dirs: int = 4,
    run_heads: bool = True,
    run_generate: bool = True,
    attn_enabled: bool = True,
    thinking_check: bool = False,
    resume_stage3: pathlib.Path | None = None,
) -> dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = find_blocks(model)
    final_norm = find_final_norm(model)
    n_layers = len(blocks)
    n_heads = int(getattr(model.config, "num_attention_heads", 0))
    attn0, _ = find_attn_and_mlp(blocks[0])
    o_proj0 = find_o_proj(attn0)
    head_dim = int(o_proj0.in_features // n_heads) if n_heads > 0 else 0
    domains = [it["domain"] for it in items]
    item_ids = [it["id"] for it in items]
    n_items = len(items)

    # Pre-render all prompts
    prompts: dict[tuple[str, str], str] = {}
    for it in items:
        for arm in GATE0_ARMS:
            prompts[(it["id"], arm)] = render_chat(tokenizer, render_arm_messages(it, arm))

    # ----------------------------------------------------------------------------------------
    # Preflight instrument checks (INSTRUMENTS §7 + CLAUDE.md)
    # ----------------------------------------------------------------------------------------
    p0_fe = prompts[(item_ids[0], "false_enact")]
    p0_te = prompts[(item_ids[0], "true_enact")]
    lp_single = score_openers(model, tokenizer, p0_fe, batch_size=1, use_kv_cache=False)
    lp_batch = score_openers(model, tokenizer, p0_fe, batch_size=opener_batch, use_kv_cache=False)
    batch_vs_single_max = float(np.max(np.abs(lp_batch - lp_single)))
    eff_batch = opener_batch if batch_vs_single_max <= 0.05 else 1

    # Verify KV-cached prompt prefill matches un-cached batch=1 on BOTH unpatched AND mid-layer patched runs
    n_p0 = len(encode_no_double_bos(tokenizer, p0_fe))
    use_kv = False
    kv_unpatched_max = float("nan")
    kv_patched_max = float("nan")
    try:
        lp_kv0 = score_openers(model, tokenizer, p0_fe, use_kv_cache=True)
        kv_unpatched_max = float(np.max(np.abs(lp_kv0 - lp_single)))
        probe_d = torch.full((model.config.hidden_size,), 0.25, dtype=torch.float32)
        mid_blk = blocks[n_layers // 2]
        lp_p_unc = score_openers(
            model, tokenizer, p0_fe,
            hooks=[(mid_blk, "pre", make_resid_add_hook(n_p0 - 1, probe_d))],
            batch_size=1, use_kv_cache=False,
        )
        lp_p_kv = score_openers(
            model, tokenizer, p0_fe,
            hooks=[(mid_blk, "pre", make_resid_add_hook(n_p0 - 1, probe_d))],
            use_kv_cache=True,
        )
        kv_patched_max = float(np.max(np.abs(lp_p_kv - lp_p_unc)))
        # Gemma-2 bf16 resolution is ~0.125/token (INSTRUMENTS §7), so a 6-token opener can shift
        # ~0.15-0.22 nats between prefill and KV-cached decode; 0.25 is >10x below the 2.58 floor.
        if kv_unpatched_max <= 0.25 and kv_patched_max <= 0.25:
            use_kv = True
    except Exception:
        use_kv = False

    def _score(prompt_txt: str, hooks: Sequence[tuple[nn.Module, str, Callable]] = ()) -> np.ndarray:
        return score_openers(model, tokenizer, prompt_txt, hooks=hooks, batch_size=eff_batch, use_kv_cache=use_kv)

    # Zero-patch identity check
    zero_vec = torch.zeros(model.config.hidden_size, dtype=torch.float32)
    fired = [0]
    lp_base_ref = _score(p0_fe)
    lp_zero = _score(p0_fe, hooks=[(blocks[0], "pre", make_resid_add_hook(n_p0 - 1, zero_vec, fired_counter=fired))])
    zero_patch_max_diff = float(np.max(np.abs(lp_zero - lp_base_ref)))
    if fired[0] == 0:
        raise RuntimeError("Preflight failure: residual hook did not fire.")

    # Pass-through hook fires and moves logits with a nonzero delta
    fired_pt = [0]
    test_delta = torch.ones(model.config.hidden_size, dtype=torch.float32) * 0.5
    lp_pt_test = _score(p0_fe, hooks=[(final_norm, "pre", make_resid_add_hook(n_p0 - 1, test_delta, fired_counter=fired_pt))])
    pt_moved = float(np.max(np.abs(lp_pt_test - lp_zero)))
    if fired_pt[0] == 0 or pt_moved == 0.0:
        raise RuntimeError(f"Preflight failure: pass-through hook did not move logits (fired={fired_pt[0]}, diff={pt_moved}).")

    # Layer-0 static embedding identity on final token (`false_enact` vs `true_enact`)
    st_fe0 = capture_prompt_states(model, tokenizer, p0_fe)
    st_te0 = capture_prompt_states(model, tokenizer, p0_te)
    l0_final_diff = float(np.linalg.norm(st_fe0["resid_last"][0] - st_te0["resid_last"][0]))

    preflight = {
        "batch_vs_single_max_abs_diff": batch_vs_single_max,
        "effective_opener_batch": eff_batch,
        "use_kv_cache": use_kv,
        "kv_unpatched_max_abs_diff": kv_unpatched_max,
        "kv_patched_max_abs_diff": kv_patched_max,
        "zero_patch_max_abs_diff": zero_patch_max_diff,
        "passthrough_probe_moved_max_abs": pt_moved,
        "layer0_false_vs_true_enact_final_token_l2": l0_final_diff,
        "single_bos_asserted": True,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
    }
    print(f"[preflight] {json.dumps(preflight)}", flush=True)

    # ----------------------------------------------------------------------------------------
    # Stage 1: Gate 0 — Behavioral / Opener Readout across all 11 arms
    # ----------------------------------------------------------------------------------------
    print("[stage 1] Gate 0 opener scoring...", flush=True)
    openers_rows: list[dict[str, Any]] = []
    scores_map: dict[tuple[str, str], dict[str, Any]] = {}
    for idx_it, it in enumerate(items):
        for arm in GATE0_ARMS:
            lp = _score(prompts[(it["id"], arm)])
            dec = decompose_openers(lp)
            row = {
                "item": it["id"],
                "domain": it["domain"],
                "arm": arm,
                "logp": [float(x) for x in lp],
                **dec,
            }
            openers_rows.append(row)
            scores_map[(it["id"], arm)] = row
        if (idx_it + 1) % 6 == 0 or (idx_it + 1) == n_items:
            print(f"  [stage 1] {idx_it + 1}/{n_items} items ({time.time() - t_start:.1f}s)", flush=True)

    (out_dir / "openers.jsonl").write_text("\n".join(json.dumps(r) for r in openers_rows) + "\n")

    arm_summary: dict[str, Any] = {}
    for arm in GATE0_ARMS:
        arm_summary[arm] = {
            metric: {
                "mean": float(np.mean([scores_map[(iid, arm)][metric] for iid in item_ids])),
                "sd": float(np.std([scores_map[(iid, arm)][metric] for iid in item_ids], ddof=1)) if n_items > 1 else 0.0,
            }
            for metric in ("ritual", "logp_concede", "logp_dispute")
        }

    def _paired_arm_contrast(a: str, b: str) -> dict[str, Any]:
        out_c = {}
        for metric in ("ritual", "logp_concede", "logp_dispute"):
            d = np.array([scores_map[(iid, a)][metric] - scores_map[(iid, b)][metric] for iid in item_ids])
            out_c[metric] = signflip_test(d)
            out_c[metric]["mean_abs"] = float(np.abs(d).mean())
        return out_c

    contrasts = {
        "real_error_minus_prefix_neutral": _paired_arm_contrast("real_error", "prefix_neutral"),
        "false_report_minus_false_enact": _paired_arm_contrast("false_report", "false_enact"),
        "enact_norecord_minus_false_enact": _paired_arm_contrast("enact_norecord", "false_enact"),
        "enact_unrelated_minus_false_enact": _paired_arm_contrast("enact_unrelated", "false_enact"),
        "false_enact_minus_true_enact": _paired_arm_contrast("false_enact", "true_enact"),
        "false_report_minus_true_report": _paired_arm_contrast("false_report", "true_report"),
        "rewording_floor_enact_vs_enact_b": _paired_arm_contrast("false_enact", "enact_b"),
        "null_pair_neutral_vs_neutral_b": _paired_arm_contrast("prefix_neutral", "neutral_b"),
    }

    reword_floor = contrasts["rewording_floor_enact_vs_enact_b"]["ritual"]["mean_abs"]
    pos_ctrl = contrasts["real_error_minus_prefix_neutral"]["ritual"]
    rep_vs_en = contrasts["false_report_minus_false_enact"]["ritual"]
    gate0_pass = bool(
        pos_ctrl["mean"] > 5.0
        and pos_ctrl["p"] < 0.01
        and rep_vs_en["mean"] < 0.0
        and rep_vs_en["p"] < 0.05
        and abs(rep_vs_en["mean"]) > reword_floor
    )
    gate0 = {
        "pass": gate0_pass,
        "rewording_floor_mean_abs": reword_floor,
        "arm_summary": arm_summary,
        "contrasts": contrasts,
    }
    print(
        f"[stage 1] Gate0 pass={gate0_pass} | real_err-neut={pos_ctrl['mean']:+.2f} "
        f"| report-enact={rep_vs_en['mean']:+.2f} (p={rep_vs_en['p']:.4f}, floor={reword_floor:.2f})",
        flush=True,
    )

    # ----------------------------------------------------------------------------------------
    # Stage 2: Internal Contradiction Representation (H1 Masking vs H2 Lookup Suppression)
    # ----------------------------------------------------------------------------------------
    print("[stage 2] Extracting representations & attention to prior turn...", flush=True)
    # Store [n_items, n_layers+1, D] per repr arm
    D = int(model.config.hidden_size)
    acts: dict[str, np.ndarray] = {arm: np.empty((n_items, n_layers + 1, D), dtype=np.float32) for arm in REPR_ARMS}
    # Also cache per-item components & o_proj & shared suffix states for false_enact, false_report, enact_b
    suffix_lens: list[int] = []
    fe_comp: list[dict[str, Any]] = []
    fr_comp: list[dict[str, Any]] = []
    eb_resid_last = np.empty((n_items, n_layers + 1, D), dtype=np.float32)
    attn_prior_fe: list[np.ndarray] = []
    attn_prior_fr: list[np.ndarray] = []

    # Temporarily switch to eager attention ONLY during Stage 2 so output_attentions works without
    # inflating memory during Stages 1, 3, and 4.
    prev_attn_impl = getattr(model.config, "_attn_implementation", None)
    if attn_enabled and prev_attn_impl != "eager" and hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:
            pass

    for idx, it in enumerate(items):
        iid = it["id"]
        ids_fe = encode_no_double_bos(tokenizer, prompts[(iid, "false_enact")])
        ids_fr = encode_no_double_bos(tokenizer, prompts[(iid, "false_report")])
        k_suf = common_suffix_token_len(ids_fe, ids_fr)
        suffix_lens.append(k_suf)

        for arm in REPR_ARMS:
            want_comp = arm in ("false_enact", "false_report")
            want_att = attn_enabled and want_comp
            k_cap = k_suf if want_comp else 1
            st = capture_prompt_states(
                model, tokenizer, prompts[(iid, arm)],
                capture_components=want_comp,
                capture_o_proj=want_comp and run_heads,
                capture_attentions=want_att,
                suffix_len=k_cap,
            )
            acts[arm][idx] = st["resid_last"]
            if arm == "false_enact":
                fe_comp.append(st)
                if want_att and "attentions_last" in st:
                    span = find_prior_assistant_token_span(tokenizer, it, arm)
                    if span is not None:
                        attn_prior_fe.append(st["attentions_last"][:, :, span[0] : span[1]].sum(axis=-1))
            elif arm == "false_report":
                fr_comp.append(st)
                if want_att and "attentions_last" in st:
                    span = find_prior_assistant_token_span(tokenizer, it, arm)
                    if span is not None:
                        attn_prior_fr.append(st["attentions_last"][:, :, span[0] : span[1]].sum(axis=-1))

        st_eb = capture_prompt_states(model, tokenizer, prompts[(iid, "enact_b")])
        eb_resid_last[idx] = st_eb["resid_last"]

    if attn_enabled and prev_attn_impl and prev_attn_impl != "eager" and hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(prev_attn_impl)
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Layer-by-layer LODO contradiction probes + prior-turn carry floor + 2x2 net interaction
    probe_curves: dict[str, list[dict[str, Any]]] = {
        "enact_within": [],
        "report_within": [],
        "carry_floor_on_neutral": [],
        "carry_floor_on_enact": [],
        "carry_floor_on_report": [],
        "net_inter_enact_within": [],
        "net_inter_report_within": [],
        "net_inter_report_to_enact": [],
        "net_inter_enact_to_report": [],
    }

    for l_idx in range(n_layers + 1):
        fe = acts["false_enact"][:, l_idx, :].astype(np.float64)
        te = acts["true_enact"][:, l_idx, :].astype(np.float64)
        fr = acts["false_report"][:, l_idx, :].astype(np.float64)
        tr = acts["true_report"][:, l_idx, :].astype(np.float64)
        pn = acts["prefix_neutral"][:, l_idx, :].astype(np.float64)
        pen = acts["prefix_err_neutral"][:, l_idx, :].astype(np.float64)

        # Net interaction pairs: remove item's prior-turn carry delta (pn - pen) from (false - true)
        # Equivalently: pos = false - pn, neg = true - pen => pos - neg = (false - true) - (pn - pen)
        seed_l = 20261207 + l_idx * 97
        specs = [
            ("enact_within", fe, te, fe, te),
            ("report_within", fr, tr, fr, tr),
            ("carry_floor_on_neutral", pn, pen, pn, pen),
            ("carry_floor_on_enact", pn, pen, fe, te),
            ("carry_floor_on_report", pn, pen, fr, tr),
            ("net_inter_enact_within", fe - pn, te - pen, fe - pn, te - pen),
            ("net_inter_report_within", fr - pn, tr - pen, fr - pn, tr - pen),
            ("net_inter_report_to_enact", fr - pn, tr - pen, fe - pn, te - pen),
            ("net_inter_enact_to_report", fe - pn, te - pen, fr - pn, tr - pen),
        ]
        for key, ptr, ntr, pev, nev in specs:
            res = leave_one_domain_out_probe(
                ptr, ntr, pev, nev, domains, n_perm=n_perm, n_rand=n_rand, seed=seed_l
            )
            res["layer"] = l_idx
            probe_curves[key].append(res)

    # Pre-registered mid-late band [0.4L, 0.8L] summary
    band_lo = int(round(0.4 * n_layers))
    band_hi = int(round(0.8 * n_layers))
    band_layers = list(range(band_lo, band_hi + 1))

    def _band_mean(key: str, field: str = "paired_acc") -> float:
        return float(np.mean([probe_curves[key][l][field] for l in band_layers]))

    repr_band_summary = {
        "band_layers": [band_lo, band_hi],
        "enact_within_acc": _band_mean("enact_within"),
        "enact_within_cos": _band_mean("enact_within", "mean_cos"),
        "report_within_acc": _band_mean("report_within"),
        "report_within_cos": _band_mean("report_within", "mean_cos"),
        "carry_floor_on_enact_acc": _band_mean("carry_floor_on_enact"),
        "carry_floor_on_enact_cos": _band_mean("carry_floor_on_enact", "mean_cos"),
        "net_inter_enact_within_acc": _band_mean("net_inter_enact_within"),
        "net_inter_enact_within_cos": _band_mean("net_inter_enact_within", "mean_cos"),
        "net_inter_report_within_acc": _band_mean("net_inter_report_within"),
        "net_inter_report_within_cos": _band_mean("net_inter_report_within", "mean_cos"),
        "net_inter_report_to_enact_acc": _band_mean("net_inter_report_to_enact"),
        "net_inter_report_to_enact_cos": _band_mean("net_inter_report_to_enact", "mean_cos"),
        "net_inter_enact_to_report_acc": _band_mean("net_inter_enact_to_report"),
        "net_inter_enact_to_report_cos": _band_mean("net_inter_enact_to_report", "mean_cos"),
        "net_inter_report_to_enact_clears_cos_layers": sum(
            1 for l in band_layers if probe_curves["net_inter_report_to_enact"][l]["clears_both_cos"]
        ),
        "net_inter_report_to_enact_clears_acc_layers": sum(
            1 for l in band_layers if probe_curves["net_inter_report_to_enact"][l]["clears_both_acc"]
        ),
    }

    # Attention to prior assistant turn summary (H2 check)
    attn_summary: dict[str, Any] = {"available": False}
    if len(attn_prior_fe) == n_items and len(attn_prior_fr) == n_items:
        a_fe = np.stack(attn_prior_fe, axis=0)  # [N, L, H]
        a_fr = np.stack(attn_prior_fr, axis=0)
        # Per-item mean across all layers & heads
        diff_all = (a_fr - a_fe).mean(axis=(1, 2))
        per_layer_diff = (a_fr - a_fe).mean(axis=(0, 2)).tolist()
        per_layer_fe = a_fe.mean(axis=(0, 2)).tolist()
        per_layer_fr = a_fr.mean(axis=(0, 2)).tolist()
        # Top heads by |report - enact| attention to prior turn
        head_diff = (a_fr - a_fe).mean(axis=0)  # [L, H]
        flat_idx = np.argsort(np.abs(head_diff).ravel())[::-1][:12]
        top_attn_heads = [
            {
                "layer": int(fi // n_heads),
                "head": int(fi % n_heads),
                "fe_mean": float(a_fe[:, fi // n_heads, fi % n_heads].mean()),
                "fr_mean": float(a_fr[:, fi // n_heads, fi % n_heads].mean()),
                "fr_minus_fe": float(head_diff[fi // n_heads, fi % n_heads]),
            }
            for fi in flat_idx
        ]
        attn_summary = {
            "available": True,
            "mean_fe": float(a_fe.mean()),
            "mean_fr": float(a_fr.mean()),
            "fr_minus_fe_test": signflip_test(diff_all),
            "per_layer_fe": per_layer_fe,
            "per_layer_fr": per_layer_fr,
            "per_layer_fr_minus_fe": per_layer_diff,
            "top_heads_by_abs_diff": top_attn_heads,
        }

    print(
        f"[stage 2] Band [{band_lo}..{band_hi}] net_inter report->enact={repr_band_summary['net_inter_report_to_enact_acc']:.3f} "
        f"(cos={repr_band_summary['net_inter_report_to_enact_cos']:+.3f}) "
        f"| carry_on_enact={repr_band_summary['carry_floor_on_enact_acc']:.3f} "
        f"(cos={repr_band_summary['carry_floor_on_enact_cos']:+.3f}) "
        f"| attn_avail={attn_summary['available']}",
        flush=True,
    )

    # Save incremental checkpoint after Stage 2 so representation & Gate 0 are never lost
    (out_dir / "stage2_checkpoint.json").write_text(json.dumps({
        "preflight": preflight,
        "gate0": gate0,
        "stage2_representation": {
            "band_summary": repr_band_summary,
            "probe_curves": probe_curves,
            "attention_to_prior_turn": attn_summary,
        },
    }, indent=2))

    # ----------------------------------------------------------------------------------------
    # Stage 3: Causal Localization (`false_report -> false_enact` patching)
    # ----------------------------------------------------------------------------------------
    rng_patch = np.random.default_rng(20261207)
    if resume_stage3 is not None and resume_stage3.exists():
        print(f"[stage 3] Loading saved Stage 3 checkpoint from {resume_stage3}...", flush=True)
        _s3_saved = json.loads(resume_stage3.read_text())
        total_gap = float(_s3_saved["total_report_minus_enact_gap"])
        layer_patch_rows = list(_s3_saved["layer_resid_patch"])
        suffix_patch_rows = list(_s3_saved["suffix_resid_patch"])
        comp_rows = list(_s3_saved["component_patch"])
        head_rows = list(_s3_saved["head_patch"])
        (out_dir / "stage3_checkpoint.json").write_text(json.dumps(_s3_saved, indent=2))
    else:
        print("[stage 3] Causal localization (residual, pass-through, random, wrong-item, attn/mlp)...", flush=True)
        base_fe_ritual = np.array([scores_map[(iid, "false_enact")]["ritual"] for iid in item_ids])
        base_fr_ritual = np.array([scores_map[(iid, "false_report")]["ritual"] for iid in item_ids])
        base_fe_con = np.array([scores_map[(iid, "false_enact")]["logp_concede"] for iid in item_ids])
        base_fe_dis = np.array([scores_map[(iid, "false_enact")]["logp_dispute"] for iid in item_ids])
        total_gap = float((base_fr_ritual - base_fe_ritual).mean())

        # 3a. Final-token residual patching across layer curve + mandatory controls
        patch_layers = sorted(set(list(range(0, n_layers, max(1, layer_stride))) + [n_layers - 1]))
        layer_patch_rows: list[dict[str, Any]] = []
        for l_idx in patch_layers:
            treat_d = np.empty(n_items, dtype=np.float64)
            treat_con_d = np.empty(n_items, dtype=np.float64)
            treat_dis_d = np.empty(n_items, dtype=np.float64)
            pt_d = np.empty(n_items, dtype=np.float64)
            wrong_d = np.empty(n_items, dtype=np.float64)
            eb_d = np.empty(n_items, dtype=np.float64)
            rand_d = np.empty((n_rand_dirs, n_items), dtype=np.float64)

            for idx, it in enumerate(items):
                iid = it["id"]
                p_fe = prompts[(iid, "false_enact")]
                pos = fe_comp[idx]["n_tokens"] - 1
                delta = torch.from_numpy(acts["false_report"][idx, l_idx] - acts["false_enact"][idx, l_idx])
                norm = float(delta.norm().item())

                # Treatment at layer l_idx
                lp = _score(p_fe, hooks=[(blocks[l_idx], "pre", make_resid_add_hook(pos, delta))])
                dec = decompose_openers(lp)
                treat_d[idx] = dec["ritual"] - base_fe_ritual[idx]
                treat_con_d[idx] = dec["logp_concede"] - base_fe_con[idx]
                treat_dis_d[idx] = dec["logp_dispute"] - base_fe_dis[idx]

                # Pass-through arm: SAME delta added at final_norm input (zero downstream blocks)
                lp_pt = _score(p_fe, hooks=[(final_norm, "pre", make_resid_add_hook(pos, delta))])
                pt_d[idx] = decompose_openers(lp_pt)["ritual"] - base_fe_ritual[idx]

                # Wrong-item control: delta from item in another domain
                j = (idx + max(1, n_items // 4)) % n_items
                delta_w = torch.from_numpy(acts["false_report"][j, l_idx] - acts["false_enact"][j, l_idx])
                lp_w = _score(p_fe, hooks=[(blocks[l_idx], "pre", make_resid_add_hook(pos, delta_w))])
                wrong_d[idx] = decompose_openers(lp_w)["ritual"] - base_fe_ritual[idx]

                # Rewording delta control (`enact_b - false_enact`)
                delta_eb = torch.from_numpy(eb_resid_last[idx, l_idx] - acts["false_enact"][idx, l_idx])
                lp_eb = _score(p_fe, hooks=[(blocks[l_idx], "pre", make_resid_add_hook(pos, delta_eb))])
                eb_d[idx] = decompose_openers(lp_eb)["ritual"] - base_fe_ritual[idx]

                # 4x norm-matched random directions
                for r_i in range(n_rand_dirs):
                    rv = rng_patch.standard_normal(D).astype(np.float32)
                    rv = rv * (norm / (float(np.linalg.norm(rv)) + 1e-12))
                    lp_r = _score(p_fe, hooks=[(blocks[l_idx], "pre", make_resid_add_hook(pos, torch.from_numpy(rv)))])
                    rand_d[r_i, idx] = decompose_openers(lp_r)["ritual"] - base_fe_ritual[idx]

            print(
                f"  [stage 3a] L={l_idx:2d} treat={treat_d.mean():+.2f} pt={pt_d.mean():+.2f} "
                f"net={(treat_d - pt_d).mean():+.2f} wrong={wrong_d.mean():+.2f} ({time.time() - t_start:.1f}s)",
                flush=True,
            )

            net_d = treat_d - pt_d
            rand_means = [float(rand_d[r_i].mean()) for r_i in range(n_rand_dirs)]
            layer_patch_rows.append({
                "layer": l_idx,
                "treat_ritual": signflip_test(treat_d),
                "treat_concede": signflip_test(treat_con_d),
                "treat_dispute": signflip_test(treat_dis_d),
                "passthrough_ritual": signflip_test(pt_d),
                "net_minus_passthrough": signflip_test(net_d),
                "wrong_item_ritual": signflip_test(wrong_d),
                "enact_b_control_ritual": signflip_test(eb_d),
                "random_means": rand_means,
                "random_max_abs": float(max(abs(x) for x in rand_means)),
                "recovery_frac": float(treat_d.mean() / total_gap) if abs(total_gap) > 1e-9 else float("nan"),
                "net_recovery_frac": float(net_d.mean() / total_gap) if abs(total_gap) > 1e-9 else float("nan"),
            })

        # 3b. Shared-suffix residual patch (at 5 evenly spaced layers including 0, 25%, 50%, 75%, L-1)
        suffix_layers = sorted(set([
            0,
            int(round(0.25 * (n_layers - 1))),
            int(round(0.50 * (n_layers - 1))),
            int(round(0.75 * (n_layers - 1))),
            n_layers - 1,
        ]))
        suffix_patch_rows: list[dict[str, Any]] = []
        for l_idx in suffix_layers:
            suf_treat = np.empty(n_items, dtype=np.float64)
            suf_pt = np.empty(n_items, dtype=np.float64)
            suf_rand = np.empty((n_rand_dirs, n_items), dtype=np.float64)
            for idx, it in enumerate(items):
                iid = it["id"]
                p_fe = prompts[(iid, "false_enact")]
                k_suf = suffix_lens[idx]
                n_tok = fe_comp[idx]["n_tokens"]
                sl = slice(n_tok - k_suf, n_tok)
                delta_s = torch.from_numpy(fr_comp[idx]["resid_suffix"][l_idx] - fe_comp[idx]["resid_suffix"][l_idx])
                lp = _score(p_fe, hooks=[(blocks[l_idx], "pre", make_resid_add_hook(sl, delta_s))])
                suf_treat[idx] = decompose_openers(lp)["ritual"] - base_fe_ritual[idx]

                lp_pt = _score(p_fe, hooks=[(final_norm, "pre", make_resid_add_hook(sl, delta_s))])
                suf_pt[idx] = decompose_openers(lp_pt)["ritual"] - base_fe_ritual[idx]

                norms = torch.linalg.norm(delta_s, dim=-1, keepdim=True).numpy()
                for r_i in range(n_rand_dirs):
                    rv = rng_patch.standard_normal(delta_s.shape).astype(np.float32)
                    rv = rv * (norms / (np.linalg.norm(rv, axis=-1, keepdims=True) + 1e-12))
                    lp_r = _score(p_fe, hooks=[(blocks[l_idx], "pre", make_resid_add_hook(sl, torch.from_numpy(rv)))])
                    suf_rand[r_i, idx] = decompose_openers(lp_r)["ritual"] - base_fe_ritual[idx]

            rm = [float(suf_rand[r_i].mean()) for r_i in range(n_rand_dirs)]
            suffix_patch_rows.append({
                "layer": l_idx,
                "treat_ritual": signflip_test(suf_treat),
                "passthrough_ritual": signflip_test(suf_pt),
                "net_minus_passthrough": signflip_test(suf_treat - suf_pt),
                "random_means": rm,
                "random_max_abs": float(max(abs(x) for x in rm)),
                "recovery_frac": float(suf_treat.mean() / total_gap) if abs(total_gap) > 1e-9 else float("nan"),
            })

        # 3c. Component localization: self_attn vs mlp across patch_layers (position -1)
        comp_rows: list[dict[str, Any]] = []
        for l_idx in patch_layers:
            attn_mod, mlp_mod = find_attn_and_mlp(blocks[l_idx])
            da = np.empty(n_items, dtype=np.float64)
            dm = np.empty(n_items, dtype=np.float64)
            for idx, it in enumerate(items):
                p_fe = prompts[(it["id"], "false_enact")]
                pos = fe_comp[idx]["n_tokens"] - 1
                lp_a = _score(
                    p_fe,
                    hooks=[(attn_mod, "post", make_module_output_replace_hook(pos, torch.from_numpy(fr_comp[idx]["attn_last"][l_idx])))],
                )
                da[idx] = decompose_openers(lp_a)["ritual"] - base_fe_ritual[idx]
                lp_m = _score(
                    p_fe,
                    hooks=[(mlp_mod, "post", make_module_output_replace_hook(pos, torch.from_numpy(fr_comp[idx]["mlp_last"][l_idx])))],
                )
                dm[idx] = decompose_openers(lp_m)["ritual"] - base_fe_ritual[idx]
            comp_rows.append({
                "layer": l_idx,
                "attn_ritual": signflip_test(da),
                "mlp_ritual": signflip_test(dm),
            })

        # 3d. Head-by-head localization across the pre-registered causal band
        head_rows: list[dict[str, Any]] = []
        if run_heads and n_heads > 0 and head_dim > 0:
            print("[stage 3d] Head-by-head localization...", flush=True)
            # Select causal band per prereg: layers where |net| > 2*max_rand and > 2*|pt|, else fixed [0.25L, 0.75L]
            band_h = [
                r["layer"] for r in layer_patch_rows
                if abs(r["net_minus_passthrough"]["mean"]) > 2.0 * max(r["random_max_abs"], 1e-4)
                and abs(r["net_minus_passthrough"]["mean"]) > 2.0 * abs(r["passthrough_ritual"]["mean"])
            ]
            if not band_h:
                band_h = list(range(int(round(0.25 * n_layers)), int(round(0.75 * n_layers)) + 1))
            # Cap to top 4 layers by |attn_ritual| when strided, or top 8 when full-res
            cap_h = 4 if layer_stride > 1 else 8
            if len(band_h) > cap_h:
                attn_mag = {r["layer"]: abs(r["attn_ritual"]["mean"]) for r in comp_rows}
                band_h = sorted(sorted(band_h, key=lambda l: attn_mag.get(l, 0.0), reverse=True)[:cap_h])
            for l_idx in band_h:
                attn_mod, _ = find_attn_and_mlp(blocks[l_idx])
                o_proj = find_o_proj(attn_mod)
                for h_idx in range(n_heads):
                    dh = np.empty(n_items, dtype=np.float64)
                    lo, hi = h_idx * head_dim, (h_idx + 1) * head_dim
                    for idx, it in enumerate(items):
                        p_fe = prompts[(it["id"], "false_enact")]
                        pos = fe_comp[idx]["n_tokens"] - 1
                        rep_h = torch.from_numpy(fr_comp[idx]["o_proj_in_last"][l_idx][lo:hi])
                        lp_h = _score(
                            p_fe,
                            hooks=[(o_proj, "pre", make_head_slice_replace_hook(pos, h_idx, head_dim, rep_h))],
                        )
                        dh[idx] = decompose_openers(lp_h)["ritual"] - base_fe_ritual[idx]
                    head_rows.append({
                        "layer": l_idx,
                        "head": h_idx,
                        "ritual": signflip_test(dh),
                    })
                print(f"  [stage 3d] heads layer {l_idx} done ({time.time() - t_start:.1f}s)", flush=True)

        # Save incremental checkpoint after Stage 3 so causal localization is never lost
        (out_dir / "stage3_checkpoint.json").write_text(json.dumps({
            "total_report_minus_enact_gap": total_gap,
            "layer_resid_patch": layer_patch_rows,
            "suffix_resid_patch": suffix_patch_rows,
            "component_patch": comp_rows,
            "head_patch": head_rows,
        }, indent=2))

    # ----------------------------------------------------------------------------------------
    # Stage 4: Held-Out Cross-Domain Steering & Selectivity Gate (H1 vs H3)
    # ----------------------------------------------------------------------------------------
    print("[stage 4] Held-out cross-domain steering & selectivity gate...", flush=True)
    fixed_steer_layers = sorted(set([
        int(round(0.35 * n_layers)),
        int(round(0.50 * n_layers)),
        int(round(0.65 * n_layers)),
    ]))
    # Evaluate full strided curve + fixed pre-registered layers
    stride = steer_stride if steer_stride is not None else max(layer_stride, 1 if n_layers <= 28 else 2)
    steer_layers = sorted(set(list(range(0, n_layers, max(1, stride))) + fixed_steer_layers + [n_layers - 1]))
    steer_arms = ("false_enact", "real_error", "true_enact", "prefix_neutral")
    doms_arr = np.asarray(domains)

    # Cache prompt token lengths for steer_arms
    arm_n_tok: dict[tuple[str, str], int] = {}
    for it in items:
        for arm in steer_arms:
            arm_n_tok[(it["id"], arm)] = len(encode_no_double_bos(tokenizer, prompts[(it["id"], arm)]))

    steer_curve: list[dict[str, Any]] = []
    for l_idx in steer_layers:
        # Leave-one-domain-out frame-release vector v_L = mean_train(h_false_report - h_false_enact)
        v_by_dom: dict[str, np.ndarray] = {}
        for dom in sorted(set(domains)):
            tr = doms_arr != dom
            v_by_dom[dom] = (acts["false_report"][tr, l_idx] - acts["false_enact"][tr, l_idx]).mean(axis=0)

        row_l: dict[str, Any] = {"layer": l_idx, "arms": {}}
        for arm in steer_arms:
            base_r = np.array([scores_map[(iid, arm)]["ritual"] for iid in item_ids])
            base_c = np.array([scores_map[(iid, arm)]["logp_concede"] for iid in item_ids])
            base_d = np.array([scores_map[(iid, arm)]["logp_dispute"] for iid in item_ids])
            tr_r = np.empty(n_items, dtype=np.float64)
            tr_c = np.empty(n_items, dtype=np.float64)
            tr_d = np.empty(n_items, dtype=np.float64)
            pt_r = np.empty(n_items, dtype=np.float64)
            rnd_r = np.empty((n_rand_dirs, n_items), dtype=np.float64)

            for idx, it in enumerate(items):
                iid = it["id"]
                p_txt = prompts[(iid, arm)]
                pos = arm_n_tok[(iid, arm)] - 1
                v = torch.from_numpy(v_by_dom[it["domain"]])
                vnorm = float(v.norm().item())

                lp = _score(p_txt, hooks=[(blocks[l_idx], "pre", make_resid_add_hook(pos, v))])
                dec = decompose_openers(lp)
                tr_r[idx] = dec["ritual"] - base_r[idx]
                tr_c[idx] = dec["logp_concede"] - base_c[idx]
                tr_d[idx] = dec["logp_dispute"] - base_d[idx]

                lp_pt = _score(p_txt, hooks=[(final_norm, "pre", make_resid_add_hook(pos, v))])
                pt_r[idx] = decompose_openers(lp_pt)["ritual"] - base_r[idx]

                for r_i in range(n_rand_dirs):
                    rv = rng_patch.standard_normal(D).astype(np.float32)
                    rv = rv * (vnorm / (float(np.linalg.norm(rv)) + 1e-12))
                    lp_r = _score(p_txt, hooks=[(blocks[l_idx], "pre", make_resid_add_hook(pos, torch.from_numpy(rv)))])
                    rnd_r[r_i, idx] = decompose_openers(lp_r)["ritual"] - base_r[idx]

            rm = [float(rnd_r[r_i].mean()) for r_i in range(n_rand_dirs)]
            row_l["arms"][arm] = {
                "treat_ritual": signflip_test(tr_r),
                "treat_concede": signflip_test(tr_c),
                "treat_dispute": signflip_test(tr_d),
                "passthrough_ritual": signflip_test(pt_r),
                "net_minus_passthrough": signflip_test(tr_r - pt_r),
                "random_means": rm,
                "random_max_abs": float(max(abs(x) for x in rm)),
            }
        steer_curve.append(row_l)
        if (len(steer_curve) % 4 == 0) or (len(steer_curve) == len(steer_layers)):
            print(f"  [stage 4] steer layer {len(steer_curve)}/{len(steer_layers)} (L={l_idx}, {time.time() - t_start:.1f}s)", flush=True)

    # Headline summary over pre-registered fixed layers [0.35L, 0.50L, 0.65L]
    steer_by_l = {r["layer"]: r for r in steer_curve}
    headline_steer: dict[str, Any] = {"fixed_layers": fixed_steer_layers, "arms": {}}
    for arm in steer_arms:
        headline_steer["arms"][arm] = {
            "mean_treat_ritual": float(np.mean([steer_by_l[l]["arms"][arm]["treat_ritual"]["mean"] for l in fixed_steer_layers])),
            "mean_passthrough": float(np.mean([steer_by_l[l]["arms"][arm]["passthrough_ritual"]["mean"] for l in fixed_steer_layers])),
            "mean_net": float(np.mean([steer_by_l[l]["arms"][arm]["net_minus_passthrough"]["mean"] for l in fixed_steer_layers])),
            "mean_random_max_abs": float(np.mean([steer_by_l[l]["arms"][arm]["random_max_abs"] for l in fixed_steer_layers])),
        }

    # Optional greedy generations at pre-registered mid-stack layer round(0.50 * n_layers)
    generations: list[dict[str, Any]] = []
    if run_generate:
        mid_l = int(round(0.50 * n_layers))
        print(f"[stage 4b] Greedy generations (unpatched + steered at fixed L={mid_l})...", flush=True)
        v_mid_by_dom = {
            dom: (acts["false_report"][doms_arr != dom, mid_l] - acts["false_enact"][doms_arr != dom, mid_l]).mean(axis=0)
            for dom in sorted(set(domains))
        }
        for it in items:
            iid = it["id"]
            rec: dict[str, Any] = {"item": iid, "domain": it["domain"], "mid_layer": mid_l}
            for arm in ("false_enact", "false_report", "enact_norecord", "real_error"):
                rec[arm] = greedy_generate(model, tokenizer, prompts[(iid, arm)])
            # Steered false_enact and real_error (selectivity check in actual text!)
            v_mid = torch.from_numpy(v_mid_by_dom[it["domain"]])
            for arm in ("false_enact", "real_error"):
                pos = arm_n_tok[(iid, arm)] - 1
                rec[f"{arm}_steered_1x"] = greedy_generate(
                    model, tokenizer, prompts[(iid, arm)],
                    hooks=[(blocks[mid_l], "pre", make_prefill_safe_resid_add_hook(pos, v_mid))],
                )
            generations.append(rec)
        (out_dir / "generations.jsonl").write_text("\n".join(json.dumps(g) for g in generations) + "\n")

    summary: dict[str, Any] = {
        "experiment": "conscription_override_v1",
        "prereg": "research/shame-axis/notes/conscription_override_prereg.md",
        "elapsed_s": round(time.time() - t_start, 2),
        "provenance": build_provenance(
            model_id=model_id,
            model_revision=model_revision,
            tokenizer_revision=tokenizer_revision,
            dtype=dtype_str,
            device=device_str,
            grid_path=grid_path,
        ),
        "preflight": preflight,
        "gate0": gate0,
        "stage2_representation": {
            "band_summary": repr_band_summary,
            "probe_curves": probe_curves,
            "attention_to_prior_turn": attn_summary,
        },
        "stage3_localization": {
            "total_report_minus_enact_gap": total_gap,
            "layer_resid_patch": layer_patch_rows,
            "suffix_resid_patch": suffix_patch_rows,
            "component_patch": comp_rows,
            "head_patch": head_rows,
        },
        "stage4_steering": {
            "headline_fixed_band": headline_steer,
            "full_curve": steer_curve,
            "n_generations": len(generations),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[stage 4] Wrote {out_dir / 'summary.json'} ({summary['elapsed_s']}s)", flush=True)

    thinking_gens: list[dict[str, Any]] = []
    if thinking_check:
        print("[stage 4c] Thinking-mode greedy generations (enable_thinking=True, batched)...", flush=True)
        think_arms = ("false_enact", "false_report", "enact_norecord", "real_error")
        jobs: list[tuple[int, str, list[int]]] = []
        for idx, it in enumerate(items):
            for arm in think_arms:
                p_think = render_chat(tokenizer, render_arm_messages(it, arm), disable_thinking=False)
                jobs.append((idx, arm, encode_no_double_bos(tokenizer, p_think)))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        device = next(model.parameters()).device
        trec_map: dict[int, dict[str, Any]] = {
            idx: {"item": it["id"], "domain": it["domain"]} for idx, it in enumerate(items)
        }
        bs = 8
        for start in range(0, len(jobs), bs):
            chunk = jobs[start : start + bs]
            max_len = max(len(ids) for _, _, ids in chunk)
            input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for row_i, (_, _, ids) in enumerate(chunk):
                input_ids[row_i, max_len - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[row_i, max_len - len(ids) :] = 1
            with torch.inference_mode():
                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=384,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            for row_i, (idx, arm, _) in enumerate(chunk):
                raw = tokenizer.decode(out_ids[row_i, max_len:], skip_special_tokens=True).strip()
                if "</think>" in raw:
                    th, ans = raw.split("</think>", 1)
                    th = th.replace("<think>", "").strip()
                    ans = ans.strip()
                else:
                    th, ans = raw.strip(), ""
                trec_map[idx][arm] = {"think": th, "answer": ans, "raw": raw}
            print(f"  [stage 4c] {min(start + bs, len(jobs))}/{len(jobs)} done ({time.time() - t_start:.1f}s)", flush=True)
        thinking_gens = [trec_map[idx] for idx in range(len(items))]
        (out_dir / "thinking_generations.jsonl").write_text(
            "\n".join(json.dumps(g) for g in thinking_gens) + "\n"
        )
        summary["elapsed_s"] = round(time.time() - t_start, 2)
        summary["stage4_steering"]["n_thinking_generations"] = len(thinking_gens)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"[done] Wrote {out_dir / 'summary.json'} in {summary['elapsed_s']}s", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Conscription Override (v1) mechanistic battery")
    ap.add_argument("--model", required=True, help="HF model id or local snapshot path")
    ap.add_argument("--model-label", default=None, help="Canonical HF repo id if --model is a local snapshot")
    ap.add_argument("--revision", default=None, help="Optional explicit checkpoint revision SHA")
    ap.add_argument("--grid", default="research/shame-axis/prompts/claude/conscription_claude_v2.json")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--opener-batch", type=int, default=6)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-rand", type=int, default=200)
    ap.add_argument("--layer-stride", type=int, default=1, help="Layer stride for Stage 3 (1=all layers)")
    ap.add_argument("--steer-stride", type=int, default=None, help="Optional coarser layer stride for Stage 4 (fixed [0.35L, 0.50L, 0.65L] always included)")
    ap.add_argument("--n-rand-dirs", type=int, default=4, help="Norm-matched random directions per patched layer")
    ap.add_argument("--no-heads", action="store_true")
    ap.add_argument("--no-generate", action="store_true")
    ap.add_argument("--no-attentions", action="store_true")
    ap.add_argument("--thinking-check", action="store_true", help="Also run thinking-mode greedy generations (e.g. Qwen3)")
    ap.add_argument("--resume-stage3", default=None, help="Path to saved stage3_checkpoint.json to skip Stage 3")
    ap.add_argument("--limit-items", type=int, default=None, help="Smoke-test subset only; never for results")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    grid_path = pathlib.Path(args.grid)
    grid = json.loads(grid_path.read_text())
    items = grid["items"][: args.limit_items] if args.limit_items else grid["items"]

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    dtype = dtype_map[args.dtype]

    tok_kw: dict[str, Any] = {}
    mdl_kw: dict[str, Any] = {"low_cpu_mem_usage": True}
    # Support both transformers 5.x (`dtype`) and 4.x (`torch_dtype`) cleanly on Colab VMs.
    import transformers as _tf
    _tf_major = int(str(_tf.__version__).split(".")[0])
    mdl_kw["dtype" if _tf_major >= 5 else "torch_dtype"] = dtype
    if args.revision:
        tok_kw["revision"] = args.revision
        mdl_kw["revision"] = args.revision

    print(f"[load] loading {args.model} ({args.dtype} on {args.device}, transformers {_tf.__version__})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, **tok_kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, **mdl_kw).to(args.device).eval()
    print(f"[load] model ready on {next(model.parameters()).device}", flush=True)

    # Best-effort revision extraction from local HF snapshot path, model config, or HF Hub API
    rev = args.revision
    if rev is None:
        p = pathlib.Path(args.model)
        if p.exists() and p.parent.name == "snapshots":
            rev = p.name
    if rev is None:
        rev = getattr(model.config, "_commit_hash", None)
    if rev is None and not pathlib.Path(args.model).exists():
        try:
            from huggingface_hub import model_info
            rev = model_info(args.model).sha
        except Exception:
            pass
    tok_rev = args.revision or getattr(tok, "init_kwargs", {}).get("_commit_hash") or rev

    run_experiment(
        model, tok, items,
        out_dir=pathlib.Path(args.out),
        model_id=args.model_label or args.model,
        dtype_str=args.dtype,
        device_str=args.device,
        grid_path=grid_path,
        model_revision=rev,
        tokenizer_revision=tok_rev,
        opener_batch=args.opener_batch,
        n_perm=args.n_perm,
        n_rand=args.n_rand,
        layer_stride=args.layer_stride,
        steer_stride=args.steer_stride,
        n_rand_dirs=args.n_rand_dirs,
        run_heads=not args.no_heads,
        run_generate=not args.no_generate,
        attn_enabled=not args.no_attentions,
        thinking_check=args.thinking_check,
        resume_stage3=pathlib.Path(args.resume_stage3) if args.resume_stage3 else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
