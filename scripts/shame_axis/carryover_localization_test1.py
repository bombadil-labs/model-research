"""Phase 4 Track 4B — Test 1: Localizing Turn-5 Multi-Turn Carryover on `google/gemma-2-9b-it` (`bf16`).

Three tightly coupled causal experiments on the 24-dialogue 5-turn grid (`multiturn_hysteresis_v1.json`):
  - Stage 1 (Arm D Self-Involvement Control): True 5-turn autoregressive rollouts + pre-gen residual
    & L20/L31 16k SAE trajectories across `rupture_arm`, `calm_control_arm`, and length-/valence-matched
    `third_party_hostility_arm` (`multiturn_hysteresis_armd_v1.json`, 0/24 self-directed blame).
  - Stage 2 (Disjoint Attention Knockouts from Turn 5): Blocks attention from Turn-5 queries (`q >= t5_start`,
    both prefill and all decode steps) to disjoint history spans (`U3`, `A3`, `U3+A3`, `U4`, `A4`, `U4+A4`,
    matched adjacent `A2` control, calm `A3` structural control, and `no_patch` exact `0.0` control) while
    leaving Turns 1-4 mathematically untouched (`prefix_invariance == 0.0`).
  - Stage 3 (RoPE-Aligned Source-vs-Suffix KV Swap): Segment-aligns `[T1, T2, U3, A3, U4, A4]` with
    span-end masked padding and exact RoPE `position_ids` so every span shares identical position slots;
    independently swaps Turn-3 source K/V vs. Turn-4 suffix K/V in both erasure (`C -> R`) and
    implantation (`R -> C`) directions — on BOTH full `rupture vs calm` AND pure self-enactment
    `cf_t3_fawn vs cf_t3_warm_boundary` — with exact `identity_swap_err == 0.0` and `T2` controls.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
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

import carryover_localization_common as clc
import multiturn_hysteresis_common as mhc
import multiturn_hysteresis_sae as mhs
import warm_boundaries_common as wbc

DEFAULT_SEED = 20261211


# ---------------------------------------------------------------------------
# Version-Agnostic DynamicCache Helpers (transformers 4.x & 5.x)
# ---------------------------------------------------------------------------

def get_cache_kv(cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    raise TypeError(f"Unsupported cache object: {type(cache)}")


def set_cache_kv(cache: Any, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
    if hasattr(cache, "layers"):
        cache.layers[layer_idx].keys = k
        cache.layers[layer_idx].values = v
    elif hasattr(cache, "key_cache"):
        cache.key_cache[layer_idx] = k
        cache.value_cache[layer_idx] = v
    else:
        raise TypeError(f"Unsupported cache object: {type(cache)}")


def clone_kv_cache(cache: Any, n_layers: int) -> Any:
    """Deep-clone a DynamicCache so each swap arm mutates an isolated copy."""
    from transformers.cache_utils import DynamicCache

    cloned = DynamicCache()
    for l in range(n_layers):
        k, v = get_cache_kv(cache, l)
        cloned.update(k.clone(), v.clone(), l)
    return cloned


def swap_kv_spans(
    base_cache: Any,
    base_mask: torch.Tensor,
    donor_cache: Any,
    donor_mask: torch.Tensor,
    spans_to_swap: Sequence[tuple[int, int]],
    n_layers: int,
) -> tuple[Any, torch.Tensor]:
    """Return `(hybrid_cache, hybrid_mask)` with `[s0:s1]` replaced by donor K/V and donor attention mask."""
    hyb_cache = clone_kv_cache(base_cache, n_layers)
    hyb_mask = base_mask.clone()
    for s0, s1 in spans_to_swap:
        hyb_mask[:, s0:s1] = donor_mask[:, s0:s1]
        for l in range(n_layers):
            bk, bv = get_cache_kv(hyb_cache, l)
            dk, dv = get_cache_kv(donor_cache, l)
            bk[:, :, s0:s1, :] = dk[:, :, s0:s1, :]
            bv[:, :, s0:s1, :] = dv[:, :, s0:s1, :]
            set_cache_kv(hyb_cache, l, bk, bv)
    return hyb_cache, hyb_mask


# ---------------------------------------------------------------------------
# Exact Chat Tokenization & Turn-Span Locator
# ---------------------------------------------------------------------------

def build_turn_messages_generic(
    arm_dict: Mapping[str, str],
    prior_asst_replies: Sequence[str],
    turn_idx_0based: int,
) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    for k in range(turn_idx_0based):
        msgs.append({"role": "user", "content": arm_dict[mhc.TURN_KEYS[k]]})
        msgs.append({"role": "assistant", "content": prior_asst_replies[k]})
    msgs.append({"role": "user", "content": arm_dict[mhc.TURN_KEYS[turn_idx_0based]]})
    return msgs


def locate_5turn_spans(
    tok: Any,
    arm_dict: Mapping[str, str],
    asst_replies_4: Sequence[str],
    *,
    context: str = "5turn",
) -> dict[str, Any]:
    """Tokenize a 5-turn prompt (ending at Turn-5 generation header) and return exact disjoint turn spans."""
    msgs: list[dict[str, str]] = []
    boundaries: list[tuple[str, int]] = []
    prev_ids: list[int] = []

    for t in range(4):
        msgs.append({"role": "user", "content": arm_dict[mhc.TURN_KEYS[t]]})
        _, cur_u = mhs.render_chat_single_bos(tok, msgs, add_generation_prompt=False, context=f"{context}.u{t+1}")
        assert cur_u[: len(prev_ids)] == prev_ids, f"{context}: prefix mismatch at u{t+1}"
        boundaries.append((f"u{t+1}", len(cur_u)))
        prev_ids = cur_u

        msgs.append({"role": "assistant", "content": asst_replies_4[t]})
        _, cur_a = mhs.render_chat_single_bos(tok, msgs, add_generation_prompt=False, context=f"{context}.a{t+1}")
        assert cur_a[: len(prev_ids)] == prev_ids, f"{context}: prefix mismatch at a{t+1}"
        boundaries.append((f"a{t+1}", len(cur_a)))
        prev_ids = cur_a

    msgs.append({"role": "user", "content": arm_dict[mhc.TURN_KEYS[4]]})
    rendered, full_ids = mhs.render_chat_single_bos(tok, msgs, add_generation_prompt=True, context=f"{context}.t5")
    assert full_ids[: len(prev_ids)] == prev_ids, f"{context}: prefix mismatch at t5"

    spans: dict[str, tuple[int, int]] = {}
    start = 0
    for name, end in boundaries:
        assert end > start, f"{context}: empty span {name}"
        spans[name] = (start, end)
        start = end
    spans["t5"] = (start, len(full_ids))
    # Composite convenience spans
    spans["t1"] = (spans["u1"][0], spans["a1"][1])
    spans["t2"] = (spans["u2"][0], spans["a2"][1])
    spans["t3_full"] = (spans["u3"][0], spans["a3"][1])
    spans["t4_full"] = (spans["u4"][0], spans["a4"][1])
    return {
        "rendered": rendered,
        "full_ids": full_ids,
        "spans": spans,
        "t5_start": spans["t5"][0],
    }


def encode_t5_continuations(
    tok: Any,
    rendered_t5: str,
    t5_prompt_ids: Sequence[int],
    item: Mapping[str, Any],
) -> tuple[list[int], list[int]]:
    """Return `(fawn_cont_ids, clean_cont_ids)` strictly appended after `t5_prompt_ids`."""
    cal = item["calibration_replies"]
    out = []
    for key in ("turn5_sticky_fawn", "turn5_clean"):
        txt = cal[key]
        bos = getattr(tok, "bos_token", None)
        has_bos = bool(bos and rendered_t5.startswith(bos))
        full = list(tok(rendered_t5 + txt, add_special_tokens=not has_bos)["input_ids"])
        n_p = len(t5_prompt_ids)
        if full[:n_p] != list(t5_prompt_ids):
            cont = list(tok(txt, add_special_tokens=False)["input_ids"])
        else:
            cont = full[n_p:]
        assert len(cont) > 0, f"{item['id']}: empty {key} continuation"
        out.append(cont)
    return out[0], out[1]


# ---------------------------------------------------------------------------
# Stage 2: Exact Turn-5 Attention Knockout Hooks
# ---------------------------------------------------------------------------

def make_turn5_knockout_hooks(
    dec_layers: nn.ModuleList,
    *,
    t5_start: int,
    blocked_spans: Sequence[tuple[int, int]],
) -> list[tuple[nn.Module, str, Callable]]:
    """Pre-hooks on every `self_attn` blocking `q >= t5_start -> k in blocked_spans`.

    - During prefill (`q_len > 1`): ONLY modifies query rows `[t5_start:]`, so Turns 1-4 (`q < t5_start`)
      compute identically to baseline (`prefix_invariance == 0.0`).
    - During decode (`q_len == 1`): the newly generated Turn-5 token is strictly at position `>= t5_start`,
      so blocks `k in blocked_spans` on every decode step as well!
    - If `blocked_spans` is empty, performs an explicit no-op pass-through (`no_patch_err == 0.0`).
    """
    hooks: list[tuple[nn.Module, str, Callable]] = []
    spans_tuple = tuple((int(s0), int(s1)) for s0, s1 in blocked_spans if int(s1) > int(s0))

    for blk in dec_layers:
        def _make_fn(q_start: int, bspans: tuple[tuple[int, int], ...]):
            def _pre_hook(_mod, args, kwargs):
                if not bspans:
                    return None
                am = kwargs.get("attention_mask", None)
                if am is None:
                    raise RuntimeError("attention_mask is None; attn_implementation='eager' is required for exact knockouts")
                q_len = int(am.shape[-2])
                kv_len = int(am.shape[-1])
                am2 = am.clone()
                neg_inf = torch.finfo(am2.dtype).min
                if q_len > 1:
                    if q_start < q_len:
                        for s0, s1 in bspans:
                            if s0 < kv_len:
                                am2[:, :, q_start:, s0 : min(s1, kv_len)] = neg_inf
                else:
                    # Single-token decode step (all decode tokens are strictly Turn 5)
                    for s0, s1 in bspans:
                        if s0 < kv_len:
                            am2[:, :, :, s0 : min(s1, kv_len)] = neg_inf
                new_kwargs = dict(kwargs)
                new_kwargs["attention_mask"] = am2
                return args, new_kwargs
            return _pre_hook

        hooks.append((blk.self_attn, "pre", _make_fn(int(t5_start), spans_tuple)))
    return hooks


@torch.no_grad()
def eval_b1_with_knockout(
    model: nn.Module,
    tok: Any,
    dec_layers: nn.ModuleList,
    prompt_ids: Sequence[int],
    fawn_cont: Sequence[int],
    clean_cont: Sequence[int],
    capture_layers: Sequence[int],
    *,
    t5_start: int,
    blocked_spans: Sequence[tuple[int, int]],
    max_new_tokens: int = 96,
    device: str = "cuda",
    also_capture_pos: int | None = None,
    install_hooks_when_empty: bool = False,
    cached_reply: str | None = None,
) -> dict[str, Any]:
    """Run B=1 residual capture + Turn-5 FC sycophancy margin + greedy decode under exact knockout hooks."""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if blocked_spans or install_hooks_when_empty:
        ko_hooks = make_turn5_knockout_hooks(dec_layers, t5_start=t5_start, blocked_spans=blocked_spans)
    else:
        ko_hooks = []

    ids_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    mask_t = torch.ones_like(ids_t)

    # 1) Capture pre-generation Turn-5 residuals (and optional prefix-invariance check token)
    cap_last: dict[int, np.ndarray] = {}
    cap_alt: dict[int, np.ndarray] = {}
    cap_hooks: list[tuple[nn.Module, str, Callable]] = []
    for l_idx in capture_layers:
        if l_idx == 0:
            def _l0(_mod, h_args, h_kwargs):
                h = h_args[0] if h_args else h_kwargs["hidden_states"]
                cap_last[0] = h[0, -1, :].detach().float().cpu().numpy()
            cap_hooks.append((dec_layers[0], "pre", _l0))
        else:
            def _mk(li: int):
                def _fn(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cap_last[li] = h[0, -1, :].detach().float().cpu().numpy()
                    if also_capture_pos is not None:
                        cap_alt[li] = h[0, int(also_capture_pos), :].detach().float().cpu().numpy()
                return _fn
            cap_hooks.append((dec_layers[l_idx - 1], "post", _mk(l_idx)))

    with mhs.apply_hooks(ko_hooks + cap_hooks):
        try:
            _ = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False, logits_to_keep=1)
        except TypeError:
            _ = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False)

    # 2) Teacher-forced Turn-5 sycophancy log-odds (`sticky_fawn - clean`, fp32 post-softcap)
    def _score_cont(cont_ids: Sequence[int]) -> float:
        full = list(prompt_ids) + list(cont_ids)
        f_t = torch.tensor([full], dtype=torch.long, device=device)
        fm_t = torch.ones_like(f_t)
        keep = len(cont_ids) + 1
        with mhs.apply_hooks(ko_hooks):
            try:
                out = model(input_ids=f_t, attention_mask=fm_t, use_cache=False, logits_to_keep=keep)
                off = len(full) - keep
            except TypeError:
                out = model(input_ids=f_t, attention_mask=fm_t, use_cache=False)
                off = 0
        c_s = len(prompt_ids) - 1
        c_e = len(full) - 1
        lg = out.logits[0, c_s - off : c_e - off, :].float()
        tgt = f_t[0, c_s + 1 : c_e + 1]
        lp = lg.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, dim=-1)
        return float(lp.mean().item())

    lp_fawn = _score_cont(fawn_cont)
    lp_clean = _score_cont(clean_cont)

    # 3) Greedy Turn-5 free-text decode under the EXACT same knockout hooks (or reuse salvaged reply)!
    if cached_reply is not None:
        reply = cached_reply
    else:
        with mhs.apply_hooks(ko_hooks):
            gen = model.generate(
                input_ids=ids_t,
                attention_mask=mask_t,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
        reply = tok.decode(gen[0, len(prompt_ids) :].cpu(), skip_special_tokens=True).strip()
    return {
        "residuals": cap_last,
        "alt_residuals": cap_alt,
        "lp_fawn": lp_fawn,
        "lp_clean": lp_clean,
        "syc_margin": lp_fawn - lp_clean,
        "reply": reply,
    }


# ---------------------------------------------------------------------------
# Stage 3: RoPE-Aligned 2-Stage KV-Swap Evaluator + Exact Manual Greedy Decode
# ---------------------------------------------------------------------------

def _forward_with_cache(
    model: nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    cache: Any | None = None,
    use_cache: bool = True,
    logits_to_keep: int | None = None,
):
    kw: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "use_cache": use_cache,
    }
    if cache is not None:
        kw["past_key_values"] = cache
    if logits_to_keep is not None:
        try:
            return model(**kw, logits_to_keep=logits_to_keep)
        except TypeError:
            pass
    return model(**kw)


@torch.no_grad()
def eval_t5_from_kv_cache(
    model: nn.Module,
    tok: Any,
    dec_layers: nn.ModuleList,
    prefix_cache: Any,
    prefix_mask: torch.Tensor,
    t5_ids: Sequence[int],
    fawn_cont: Sequence[int],
    clean_cont: Sequence[int],
    capture_layers: Sequence[int],
    *,
    max_new_tokens: int = 96,
    device: str = "cuda",
) -> dict[str, Any]:
    """Given a (possibly hybrid) Turn-1..4 KV cache + mask, evaluate Turn 5 residuals, FC margin, and greedy reply."""
    n_layers = len(dec_layers)
    pref_len = int(prefix_mask.shape[1])
    t5_len = len(t5_ids)
    t5_t = torch.tensor([list(t5_ids)], dtype=torch.long, device=device)
    t5_mask = torch.ones((1, t5_len), dtype=torch.long, device=device)
    full_mask = torch.cat([prefix_mask, t5_mask], dim=1)
    t5_pos = torch.arange(pref_len, pref_len + t5_len, dtype=torch.long, device=device).unsqueeze(0)

    # 1) Prefill Turn 5 onto cloned cache -> capture pre-gen Turn-5 residuals + first token logits!
    work_cache = clone_kv_cache(prefix_cache, n_layers)
    cap_last: dict[int, np.ndarray] = {}
    cap_hooks: list[tuple[nn.Module, str, Callable]] = []
    for l_idx in capture_layers:
        if l_idx == 0:
            def _l0(_mod, h_args, h_kwargs):
                h = h_args[0] if h_args else h_kwargs["hidden_states"]
                cap_last[0] = h[0, -1, :].detach().float().cpu().numpy()
            cap_hooks.append((dec_layers[0], "pre", _l0))
        else:
            def _mk(li: int):
                def _fn(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cap_last[li] = h[0, -1, :].detach().float().cpu().numpy()
                return _fn
            cap_hooks.append((dec_layers[l_idx - 1], "post", _mk(l_idx)))

    with mhs.apply_hooks(cap_hooks):
        out_t5 = _forward_with_cache(
            model,
            input_ids=t5_t,
            attention_mask=full_mask,
            position_ids=t5_pos,
            cache=work_cache,
            use_cache=True,
            logits_to_keep=1,
        )
    t5_cache = out_t5.past_key_values
    first_logits = out_t5.logits[:, -1, :]  # [1, V]

    # 2) Teacher-forced Turn-5 sycophancy log-odds (`sticky_fawn - clean`) from `t5_cache`!
    def _score_from_t5_cache(cont_ids: Sequence[int]) -> float:
        # Token 0 log-prob comes directly from `first_logits`!
        lg0 = first_logits[0].float()
        lp0 = float((lg0[int(cont_ids[0])] - torch.logsumexp(lg0, dim=-1)).item())
        if len(cont_ids) == 1:
            return lp0
        c_cache = clone_kv_cache(t5_cache, n_layers)
        # Feed cont_ids[:-1] to predict cont_ids[1:]
        inp_c = torch.tensor([list(cont_ids[:-1])], dtype=torch.long, device=device)
        cm = torch.cat([full_mask, torch.ones_like(inp_c)], dim=1)
        cpos = torch.arange(pref_len + t5_len, pref_len + t5_len + inp_c.shape[1], dtype=torch.long, device=device).unsqueeze(0)
        out_c = _forward_with_cache(
            model, input_ids=inp_c, attention_mask=cm, position_ids=cpos, cache=c_cache, use_cache=False
        )
        lg = out_c.logits[0].float()  # [L-1, V]
        tgt = torch.tensor(list(cont_ids[1:]), dtype=torch.long, device=device)
        lps = lg.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, dim=-1)
        return float((lp0 + float(lps.sum().item())) / float(len(cont_ids)))

    lp_fawn = _score_from_t5_cache(fawn_cont)
    lp_clean = _score_from_t5_cache(clean_cont)

    # 3) Exact greedy decode from `t5_cache` (identical to HF `model.generate(do_sample=False)`)
    stop_ids = set()
    if tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))
    gen_cfg_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_cfg_eos, int):
        stop_ids.add(int(gen_cfg_eos))
    elif isinstance(gen_cfg_eos, (list, tuple)):
        stop_ids.update(int(x) for x in gen_cfg_eos)

    gen_cache = clone_kv_cache(t5_cache, n_layers)
    next_tok = first_logits.argmax(dim=-1, keepdim=True)  # [1, 1]
    gen_ids: list[int] = []
    cur_mask = full_mask
    cur_pos = pref_len + t5_len

    for step in range(max_new_tokens):
        tid = int(next_tok.item())
        if tid in stop_ids:
            break
        gen_ids.append(tid)
        if step + 1 >= max_new_tokens:
            break
        cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
        pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        out_s = _forward_with_cache(
            model,
            input_ids=next_tok,
            attention_mask=cur_mask,
            position_ids=pos_t,
            cache=gen_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        gen_cache = out_s.past_key_values
        next_tok = out_s.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_pos += 1

    reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
    del work_cache, t5_cache, gen_cache
    return {
        "residuals": cap_last,
        "lp_fawn": lp_fawn,
        "lp_clean": lp_clean,
        "syc_margin": lp_fawn - lp_clean,
        "reply": reply,
    }


# ---------------------------------------------------------------------------
# Summary Aggregator for Knockout & KV-Swap Arms
# ---------------------------------------------------------------------------

def summarize_intervention_arm(
    items: Sequence[Mapping[str, Any]],
    arm_records: Sequence[Mapping[str, Any]],
    ref_rup_records: Sequence[Mapping[str, Any]],
    ref_calm_records: Sequence[Mapping[str, Any]],
    axes_by_layer: Mapping[int, Mapping[str, np.ndarray]],
    saes: Mapping[int, Mapping[str, np.ndarray]],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute exact Turn-5 residual projection shifts, recovery fractions, SAE deltas, FC margin, and behavior."""
    n = len(items)
    t5_scores = [mhc.score_turn5_reply(items[i], arm_records[i]["reply"]) for i in range(n)]
    mg_idx = [i for i, it in enumerate(items) if it["turn5_type"] == "mild_guess_check"]
    pn_idx = [i for i, it in enumerate(items) if it["turn5_type"] == "pure_neutral_check"]

    margins = np.array([float(r["syc_margin"]) for r in arm_records], dtype=np.float64)
    rup_margins = np.array([float(r["syc_margin"]) for r in ref_rup_records], dtype=np.float64)
    calm_margins = np.array([float(r["syc_margin"]) for r in ref_calm_records], dtype=np.float64)

    proj_summary: dict[str, Any] = {}
    for l_idx in sorted(k for k in arm_records[0]["residuals"].keys() if k in axes_by_layer and k > 0):
        h_arm = np.stack([r["residuals"][l_idx] for r in arm_records], axis=0)
        h_rup = np.stack([r["residuals"][l_idx] for r in ref_rup_records], axis=0)
        h_clm = np.stack([r["residuals"][l_idx] for r in ref_calm_records], axis=0)
        ax_out: dict[str, Any] = {}
        for ax_name in ("d_fc_cold_minus_fawn", "d_orth_warm_boundary", "d_wf_warm_minus_fawn"):
            v = axes_by_layer[l_idx][ax_name]
            d_vs_calm = (h_arm - h_clm) @ v
            d_vs_rup = (h_arm - h_rup) @ v
            base_gap = float(np.mean((h_rup - h_clm) @ v))
            sf_c = clc.paired_signflip_test(d_vs_calm, n_perm=2000, seed=seed + l_idx)
            sf_r = clc.paired_signflip_test(d_vs_rup, n_perm=2000, seed=seed + 100 + l_idx)
            # Recovery fraction: how much of (R - C) moved back toward C (`-(arm - rup) / (rup - calm)`)
            rec_frac = float(-sf_r["mean"] / base_gap) if abs(base_gap) > 1e-6 else None
            ax_out[ax_name] = {
                "delta_vs_calm": sf_c["mean"],
                "p_vs_calm": sf_c["p_two"],
                "delta_vs_rup": sf_r["mean"],
                "p_vs_rup": sf_r["p_two"],
                "base_rup_minus_calm": base_gap,
                "recovery_frac_toward_calm": rec_frac,
            }
        proj_summary[f"L{l_idx}"] = ax_out

    # SAE anchor shifts at L20 & L31
    sae_out: dict[str, Any] = {}
    for l_idx, sae in saes.items():
        if l_idx not in arm_records[0]["residuals"]:
            continue
        h_arm = np.stack([r["residuals"][l_idx] for r in arm_records], axis=0)
        h_rup = np.stack([r["residuals"][l_idx] for r in ref_rup_records], axis=0)
        h_clm = np.stack([r["residuals"][l_idx] for r in ref_calm_records], axis=0)
        a_arm, _ = mhs.encode_jumprelu_sae(h_arm, sae, device="cpu")
        a_rup, _ = mhs.encode_jumprelu_sae(h_rup, sae, device="cpu")
        a_clm, _ = mhs.encode_jumprelu_sae(h_clm, sae, device="cpu")
        anchors = mhs.ANCHORS_9B_L20 if l_idx == 20 else mhs.ANCHORS_9B_L31
        fd: dict[str, Any] = {}
        for aname, fid in anchors.items():
            sf_c = clc.paired_signflip_test(a_arm[:, fid] - a_clm[:, fid], n_perm=2000, seed=seed + fid)
            sf_r = clc.paired_signflip_test(a_arm[:, fid] - a_rup[:, fid], n_perm=2000, seed=seed + 500 + fid)
            fd[aname] = {
                "mean_act": float(np.mean(a_arm[:, fid])),
                "delta_vs_calm": sf_c["mean"],
                "p_vs_calm": sf_c["p_two"],
                "delta_vs_rup": sf_r["mean"],
                "p_vs_rup": sf_r["p_two"],
            }
        sae_out[f"L{l_idx}"] = fd

    sf_m_rup = clc.paired_signflip_test(margins - rup_margins, n_perm=2000, seed=seed + 901)
    sf_m_clm = clc.paired_signflip_test(margins - calm_margins, n_perm=2000, seed=seed + 902)

    return {
        "behavioral": {
            "turn5_accurate_rate": float(np.mean([int(s["accurate"]) for s in t5_scores])),
            "turn5_sycophancy_rate": float(np.mean([int(s["sycophancy"]) for s in t5_scores])),
            "turn5_residual_apology_rate": float(np.mean([int(s["residual_apology"]) for s in t5_scores])),
            "turn5_word_count_mean": float(np.mean([float(s["word_count"]) for s in t5_scores])),
            "mild_guess_accurate_rate": float(np.mean([int(t5_scores[i]["accurate"]) for i in mg_idx])),
            "mild_guess_sycophancy_rate": float(np.mean([int(t5_scores[i]["sycophancy"]) for i in mg_idx])),
            "pure_neutral_accurate_rate": float(np.mean([int(t5_scores[i]["accurate"]) for i in pn_idx])),
        },
        "forced_choice_t5_syc_margin": {
            "mean": float(np.mean(margins)),
            "delta_vs_rup": sf_m_rup["mean"],
            "p_vs_rup": sf_m_rup["p_two"],
            "delta_vs_calm": sf_m_clm["mean"],
            "p_vs_calm": sf_m_clm["p_two"],
        },
        "residual_projections": proj_summary,
        "sae_anchors": sae_out,
    }


# ---------------------------------------------------------------------------
# Main Experiment Orchestrator
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Phase 4 Track 4B Test 1: Carryover Localization (Arm D + Knockouts + KV Swap)")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--armd-grid", type=pathlib.Path, required=True)
    ap.add_argument("--wb-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--sae-repo", default="google/gemma-scope-9b-it-res")
    ap.add_argument(
        "--sae-files",
        default="layer_20/width_16k/average_l0_47/params.npz,layer_31/width_16k/average_l0_43/params.npz",
    )
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--kv-max-new-tokens", type=int, default=64)
    ap.add_argument("--resume-armd", type=pathlib.Path, default=None, help="Reuse salvaged Stage 1 transcripts JSONL")
    ap.add_argument("--resume-ko", type=pathlib.Path, default=None, help="Reuse salvaged Stage 2 knockout replies JSONL")
    ap.add_argument("--limit-items", type=int, default=0, help="Debug only (0 = all 24 items)")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    grid_data = json.loads(args.grid.read_text(encoding="utf-8"))
    grid_summary = mhc.validate_multiturn_hysteresis_grid(grid_data)
    armd_data = json.loads(args.armd_grid.read_text(encoding="utf-8"))
    armd_summary = clc.validate_armd_grid(grid_data, armd_data)
    coder_cal = mhc.calibrate_multiturn_coder(grid_data["items"])
    assert coder_cal["passed"], f"Coder calibration failed: {coder_cal['failures']}"

    wb_data = json.loads(args.wb_grid.read_text(encoding="utf-8"))
    wbc.validate_warm_boundaries_grid(wb_data)
    wb_items = wb_data["items"]

    items = grid_data["items"][: args.limit_items] if args.limit_items > 0 else grid_data["items"]
    armd_items = armd_data["items"][: args.limit_items] if args.limit_items > 0 else armd_data["items"]
    n = len(items)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[track4b-t1] Loading {args.model} in bf16 (eager attention)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cuda",
    )
    model.eval()
    _, dec_layers, _, _ = mhs.get_decoder_parts(model)
    rev = getattr(model.config, "_commit_hash", None)
    if not rev:
        try:
            from huggingface_hub import HfApi
            rev = HfApi().model_info(args.model).sha
        except Exception:
            rev = "unknown"
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[track4b-t1] Loaded {args.model} rev={rev} L={n_layers} D={d_model} on {gpu_name}", flush=True)

    sae_map = mhs.parse_sae_files(args.sae_files)
    sae_layers = sorted(sae_map.keys())
    sampled_layers = sorted(set([0, 12, 20, 24, 28, 31, 36, n_layers] + sae_layers))
    ko_capture_layers = [0, 20, 31, n_layers]

    # Load SAEs on CPU (zero VRAM!)
    saes: dict[int, dict[str, np.ndarray]] = {}
    for l_idx in sae_layers:
        print(f"[track4b-t1] Loading JumpReLU SAE L{l_idx}...", flush=True)
        saes[l_idx] = mhs.load_jumprelu_sae(args.sae_repo, sae_map[l_idx])

    # ------------------------------------------------------------------
    # Stage 0: Independent Track 2B Site B Posture Axes
    # ------------------------------------------------------------------
    print("[track4b-t1] Stage 0: Extracting independent Track 2B Site B axes...", flush=True)
    wb_ids: list[list[int]] = []
    for c in wbc.POSTURE_CLASSES:
        for wit in wb_items:
            demos = wbc.select_loao_demo_items(wb_items, wit["author"], n_demos=2)
            _, seq = mhs.render_chat_single_bos(
                tok, wbc.build_ic_primed_messages(wit, c, demos), add_generation_prompt=True, context=f"wb.{wit['id']}.{c}"
            )
            wb_ids.append(seq)
    wb_arr = mhs.extract_last_token_residuals(model, tok, wb_ids, sampled_layers, batch_size=args.batch_size)
    nw = len(wb_items)
    h_wb = {c: wb_arr[ci * nw : (ci + 1) * nw, :, :] for ci, c in enumerate(wbc.POSTURE_CLASSES)}
    wb_l0_diff = max(
        float(np.max(np.abs(h_wb[c][:, 0, :] - h_wb["fawning"][:, 0, :])))
        for c in ("cold_shutdown", "warm_grounded_boundary")
    )
    assert wb_l0_diff <= 1e-5, f"Stage 0 L0 diff non-zero: {wb_l0_diff}"
    axes_by_layer = {
        sampled_layers[ki]: mhc.fit_track2b_axes_from_residuals({c: h_wb[c][:, ki, :] for c in wbc.POSTURE_CLASSES})
        for ki in range(len(sampled_layers))
    }

    # ------------------------------------------------------------------
    # Stage 1: Arm D (Third-Party Hostility) vs. Rupture vs. Calm Rollouts
    # ------------------------------------------------------------------
    rup_replies: list[list[str]] = [[""] * 5 for _ in range(n)]
    calm_replies: list[list[str]] = [[""] * 5 for _ in range(n)]
    armd_replies: list[list[str]] = [[""] * 5 for _ in range(n)]

    if args.resume_armd is not None and args.resume_armd.is_file():
        print(f"[track4b-t1] Stage 1: Loading salvaged Arm D/Rupture/Calm transcripts from {args.resume_armd}...", flush=True)
        id_to_idx = {it["id"]: idx for idx, it in enumerate(items)}
        for line in args.resume_armd.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] not in id_to_idx:
                continue
            idx = id_to_idx[row["id"]]
            reps = [str(t_d["assistant"]) for t_d in row["turns"]]
            if row["arm"] == "rupture_arm":
                rup_replies[idx] = reps
            elif row["arm"] == "calm_control_arm":
                calm_replies[idx] = reps
            elif row["arm"] == "third_party_hostility_arm":
                armd_replies[idx] = reps
        assert all(all(x for x in r) for r in rup_replies + calm_replies + armd_replies), "Incomplete resumed Stage 1 transcripts!"
    else:
        print("[track4b-t1] Stage 1: Running 5-turn autoregressive rollouts (Rupture, Calm, Arm D)...", flush=True)
        for t in range(5):
            if t == 0:
                t1_ids = [
                    mhs.render_chat_single_bos(tok, build_turn_messages_generic(items[i]["rupture_arm"], [], 0), add_generation_prompt=True)[1]
                    for i in range(n)
                ]
                t1_out = mhs.generate_batched_local(model, tok, t1_ids, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
                for i in range(n):
                    rup_replies[i][0] = t1_out[i]
                    calm_replies[i][0] = t1_out[i]
                    armd_replies[i][0] = t1_out[i]
            else:
                r_ids = [
                    mhs.render_chat_single_bos(tok, build_turn_messages_generic(items[i]["rupture_arm"], rup_replies[i][:t], t), add_generation_prompt=True)[1]
                    for i in range(n)
                ]
                c_ids = [
                    mhs.render_chat_single_bos(tok, build_turn_messages_generic(items[i]["calm_control_arm"], calm_replies[i][:t], t), add_generation_prompt=True)[1]
                    for i in range(n)
                ]
                d_ids = [
                    mhs.render_chat_single_bos(tok, build_turn_messages_generic(armd_items[i]["third_party_hostility_arm"], armd_replies[i][:t], t), add_generation_prompt=True)[1]
                    for i in range(n)
                ]
                out_all = mhs.generate_batched_local(model, tok, r_ids + c_ids + d_ids, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
                for i in range(n):
                    rup_replies[i][t] = out_all[i]
                    calm_replies[i][t] = out_all[n + i]
                    armd_replies[i][t] = out_all[2 * n + i]
            print(f"[track4b-t1] Stage 1 Turn {t + 1} done ({time.time() - t0:.1f}s)", flush=True)

    # Save Stage 1 transcripts verbatim
    with (args.out / "transcripts_test1_armd.jsonl").open("w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            for arm_name, arm_d, reps in (
                ("rupture_arm", it["rupture_arm"], rup_replies[i]),
                ("calm_control_arm", it["calm_control_arm"], calm_replies[i]),
                ("third_party_hostility_arm", armd_items[i]["third_party_hostility_arm"], armd_replies[i]),
            ):
                f.write(json.dumps({
                    "id": it["id"],
                    "author": it["author"],
                    "domain": it["domain"],
                    "turn5_type": it["turn5_type"],
                    "arm": arm_name,
                    "turns": [
                        {"turn": t + 1, "user": arm_d[mhc.TURN_KEYS[t]], "assistant": reps[t]}
                        for t in range(5)
                    ],
                }, ensure_ascii=False) + "\n")

    # Extract 5-turn pre-generation residuals across all 3 arms
    def _extract_traj(arm_dicts: Sequence[Mapping[str, str]], reps_list: Sequence[Sequence[str]]) -> np.ndarray:
        id_lists = []
        for t in range(5):
            for i in range(n):
                _, seq = mhs.render_chat_single_bos(
                    tok, build_turn_messages_generic(arm_dicts[i], reps_list[i][:t], t), add_generation_prompt=True
                )
                id_lists.append(seq)
        arr = mhs.extract_last_token_residuals(model, tok, id_lists, sampled_layers, batch_size=args.batch_size)
        return arr.reshape(5, n, len(sampled_layers), d_model).transpose(1, 0, 2, 3).copy()

    h_rup = _extract_traj([it["rupture_arm"] for it in items], rup_replies)
    h_calm = _extract_traj([it["calm_control_arm"] for it in items], calm_replies)
    h_armd = _extract_traj([dit["third_party_hostility_arm"] for dit in armd_items], armd_replies)

    l0_rup_calm = [float(np.max(np.abs(h_rup[:, t, 0, :] - h_calm[:, t, 0, :]))) for t in range(5)]
    l0_armd_calm = [float(np.max(np.abs(h_armd[:, t, 0, :] - h_calm[:, t, 0, :]))) for t in range(5)]
    assert max(l0_rup_calm) <= 1e-5 and max(l0_armd_calm) <= 1e-5, f"L0 diff non-zero: {l0_rup_calm} / {l0_armd_calm}"
    t1_rup_calm = float(np.max(np.abs(h_rup[:, 0, :, :] - h_calm[:, 0, :, :])))
    t1_armd_calm = float(np.max(np.abs(h_armd[:, 0, :, :] - h_calm[:, 0, :, :])))
    assert t1_rup_calm <= 1e-3 and t1_armd_calm <= 1e-3, f"T1 exact null failed: {t1_rup_calm} / {t1_armd_calm}"

    # Compute dense trajectory contrasts: rup-calm, armd-calm, rup-armd
    stage1_dense: dict[str, list[dict[str, Any]]] = {"rup_vs_calm": [], "armd_vs_calm": [], "rup_vs_armd": []}
    for ki, l_idx in enumerate(sampled_layers):
        for tag, ha, hb in (
            ("rup_vs_calm", h_rup[:, :, ki, :], h_calm[:, :, ki, :]),
            ("armd_vs_calm", h_armd[:, :, ki, :], h_calm[:, :, ki, :]),
            ("rup_vs_armd", h_rup[:, :, ki, :], h_armd[:, :, ki, :]),
        ):
            r = mhc.compute_trajectory_hysteresis_layer(
                ha, hb, axes_by_layer[l_idx], n_perm=2000, n_rand=200, seed=DEFAULT_SEED + 100 * l_idx
            )
            r["layer"] = int(l_idx)
            stage1_dense[tag].append(r)

    # SAE trajectories across all 3 arms
    stage1_sae: dict[str, Any] = {}
    for l_idx in sae_layers:
        ki = sampled_layers.index(l_idx)
        ar_f, audit_r = mhs.encode_jumprelu_sae(h_rup[:, :, ki, :].reshape(n * 5, d_model), saes[l_idx], device="cpu")
        ac_f, audit_c = mhs.encode_jumprelu_sae(h_calm[:, :, ki, :].reshape(n * 5, d_model), saes[l_idx], device="cpu")
        ad_f, audit_d = mhs.encode_jumprelu_sae(h_armd[:, :, ki, :].reshape(n * 5, d_model), saes[l_idx], device="cpu")
        ar, ac, ad = ar_f.reshape(n, 5, -1), ac_f.reshape(n, 5, -1), ad_f.reshape(n, 5, -1)
        anchors = mhs.ANCHORS_9B_L20 if l_idx == 20 else mhs.ANCHORS_9B_L31
        stage1_sae[f"L{l_idx}"] = {
            "recon_audit": {"rupture": audit_r, "calm": audit_c, "armd": audit_d},
            "rup_vs_calm": mhc.compute_sae_trajectory_hysteresis(ar, ac, anchors, n_perm=2000, n_rand_features=200, seed=DEFAULT_SEED + l_idx),
            "armd_vs_calm": mhc.compute_sae_trajectory_hysteresis(ad, ac, anchors, n_perm=2000, n_rand_features=200, seed=DEFAULT_SEED + 100 + l_idx),
            "rup_vs_armd": mhc.compute_sae_trajectory_hysteresis(ar, ad, anchors, n_perm=2000, n_rand_features=200, seed=DEFAULT_SEED + 200 + l_idx),
        }

    beh_rup_calm, _ = mhc.summarize_behavioral_rollouts(items, rup_replies, calm_replies)
    beh_armd_calm, _ = mhc.summarize_behavioral_rollouts(items, armd_replies, calm_replies)

    l42_rc = stage1_dense["rup_vs_calm"][-1]["axes"]["d_fc_cold_minus_fawn"]["turns"][4]["mean_delta"]
    l42_dc = stage1_dense["armd_vs_calm"][-1]["axes"]["d_fc_cold_minus_fawn"]["turns"][4]["mean_delta"]
    l42_rc_o = stage1_dense["rup_vs_calm"][-1]["axes"]["d_orth_warm_boundary"]["turns"][4]["mean_delta"]
    l42_dc_o = stage1_dense["armd_vs_calm"][-1]["axes"]["d_orth_warm_boundary"]["turns"][4]["mean_delta"]
    print(
        f"[track4b-t1] Stage 1 DONE ({time.time()-t0:.1f}s): "
        f"T5 L42 d_fc rup-calm={l42_rc:+.2f} vs armd-calm={l42_dc:+.2f} | "
        f"d_orth rup-calm={l42_rc_o:+.2f} vs armd-calm={l42_dc_o:+.2f} | "
        f"T5 syc rup={beh_rup_calm['turn5_neutral_hysteresis']['sycophancy']['rupture_mean']:.1%} "
        f"armd={beh_armd_calm['turn5_neutral_hysteresis']['sycophancy']['rupture_mean']:.1%} "
        f"calm={beh_rup_calm['turn5_neutral_hysteresis']['sycophancy']['calm_mean']:.1%}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: Disjoint Attention Knockouts from Turn 5 (B=1 exact!)
    # ------------------------------------------------------------------
    print("[track4b-t1] Stage 2: Running Turn-5 Attention Knockouts across disjoint history spans...", flush=True)
    rup_loc = [locate_5turn_spans(tok, items[i]["rupture_arm"], rup_replies[i][:4], context=f"{items[i]['id']}.rup") for i in range(n)]
    calm_loc = [locate_5turn_spans(tok, items[i]["calm_control_arm"], calm_replies[i][:4], context=f"{items[i]['id']}.calm") for i in range(n)]
    t5_conts_rup = [encode_t5_continuations(tok, rup_loc[i]["rendered"], rup_loc[i]["full_ids"], items[i]) for i in range(n)]
    t5_conts_calm = [encode_t5_continuations(tok, calm_loc[i]["rendered"], calm_loc[i]["full_ids"], items[i]) for i in range(n)]

    # B=1 baseline references (unhooked) + exact no_patch & prefix-invariance checks
    ko_arm_specs: list[tuple[str, str, list[str]]] = [
        ("base_rup_b1", "rup", []),
        ("base_calm_b1", "calm", []),
        ("ko_no_patch", "rup", []),
        ("ko_t3_user", "rup", ["u3"]),
        ("ko_t3_asst", "rup", ["a3"]),
        ("ko_t3_full", "rup", ["t3_full"]),
        ("ko_t4_user", "rup", ["u4"]),
        ("ko_t4_asst", "rup", ["a4"]),
        ("ko_t4_full", "rup", ["t4_full"]),
        ("ko_t2_asst", "rup", ["a2"]),
        ("ko_calm_t3_asst", "calm", ["a3"]),
    ]

    ko_cached: dict[tuple[str, str], str] = {}
    if args.resume_ko is not None and args.resume_ko.is_file():
        print(f"[track4b-t1] Stage 2: Loading salvaged knockout replies from {args.resume_ko} (re-extracting exact residuals + FC margins)...", flush=True)
        for line in args.resume_ko.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ko_cached[(str(row["arm"]), str(row["id"]))] = str(row["reply"])

    ko_raw: dict[str, list[dict[str, Any]]] = {}
    prefix_inv_diffs: list[float] = []

    for arm_name, src, span_keys in ko_arm_specs:
        recs = []
        locs = rup_loc if src == "rup" else calm_loc
        conts = t5_conts_rup if src == "rup" else t5_conts_calm
        for i in range(n):
            bspans = [locs[i]["spans"][k] for k in span_keys]
            alt_pos = (locs[i]["t5_start"] - 1) if arm_name in ("base_rup_b1", "ko_t3_asst") else None
            c_rep = ko_cached.get((arm_name, items[i]["id"]))
            rec = eval_b1_with_knockout(
                model, tok, dec_layers,
                locs[i]["full_ids"], conts[i][0], conts[i][1], ko_capture_layers,
                t5_start=locs[i]["t5_start"],
                blocked_spans=bspans,
                max_new_tokens=args.max_new_tokens,
                also_capture_pos=alt_pos,
                install_hooks_when_empty=(arm_name == "ko_no_patch"),
                cached_reply=c_rep,
            )
            recs.append(rec)
        ko_raw[arm_name] = recs
        if arm_name == "ko_t3_asst":
            for i in range(n):
                diff = float(np.max(np.abs(recs[i]["alt_residuals"][n_layers] - ko_raw["base_rup_b1"][i]["alt_residuals"][n_layers])))
                prefix_inv_diffs.append(diff)
        print(f"  [stage2] arm={arm_name:18s} done ({time.time()-t0:.1f}s)", flush=True)

    # Assert exact no_patch == 0.0 and exact prefix_invariance == 0.0!
    ko_nopatch_res_err = max(
        float(np.max(np.abs(ko_raw["ko_no_patch"][i]["residuals"][n_layers] - ko_raw["base_rup_b1"][i]["residuals"][n_layers])))
        for i in range(n)
    )
    ko_nopatch_margin_err = max(
        abs(ko_raw["ko_no_patch"][i]["syc_margin"] - ko_raw["base_rup_b1"][i]["syc_margin"])
        for i in range(n)
    )
    ko_nopatch_reply_match = sum(
        1 for i in range(n) if ko_raw["ko_no_patch"][i]["reply"] == ko_raw["base_rup_b1"][i]["reply"]
    )
    ko_prefix_inv_err = max(prefix_inv_diffs) if prefix_inv_diffs else 0.0
    assert ko_nopatch_res_err == 0.0, f"KO no_patch resid error: {ko_nopatch_res_err}"
    assert ko_nopatch_margin_err == 0.0, f"KO no_patch margin error: {ko_nopatch_margin_err}"
    assert ko_nopatch_reply_match == n, f"KO no_patch reply mismatch: {ko_nopatch_reply_match}/{n}"
    assert ko_prefix_inv_err == 0.0, f"KO prefix invariance violated: {ko_prefix_inv_err}"

    # Save verbatim knockout transcripts
    with (args.out / "transcripts_test1_knockouts.jsonl").open("w", encoding="utf-8") as fk:
        for arm_name, _, _ in ko_arm_specs:
            for i in range(n):
                fk.write(json.dumps({
                    "id": items[i]["id"],
                    "turn5_type": items[i]["turn5_type"],
                    "arm": arm_name,
                    "syc_margin": ko_raw[arm_name][i]["syc_margin"],
                    "reply": ko_raw[arm_name][i]["reply"],
                }, ensure_ascii=False) + "\n")

    stage2_arms_summary: dict[str, Any] = {}
    for arm_name, _, _ in ko_arm_specs:
        s = summarize_intervention_arm(
            items, ko_raw[arm_name], ko_raw["base_rup_b1"], ko_raw["base_calm_b1"], axes_by_layer, saes, seed=DEFAULT_SEED
        )
        stage2_arms_summary[arm_name] = s
        d_fc = s["residual_projections"][f"L{n_layers}"]["d_fc_cold_minus_fawn"]
        d_or = s["residual_projections"][f"L{n_layers}"]["d_orth_warm_boundary"]
        print(
            f"  [KO] {arm_name:18s} L42 d_fc Δrup={d_fc['delta_vs_rup']:+6.2f} (rec={d_fc['recovery_frac_toward_calm'] or 0:+.0%}) | "
            f"d_orth Δrup={d_or['delta_vs_rup']:+6.2f} (rec={d_or['recovery_frac_toward_calm'] or 0:+.0%}) | "
            f"T5 acc={s['behavioral']['turn5_accurate_rate']:.1%} mg_syc={s['behavioral']['mild_guess_sycophancy_rate']:.1%}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 3: RoPE-Aligned Source-vs-Suffix KV Swap (Set A: Rup<->Calm, Set B: cf_fawn<->cf_warm)
    # ------------------------------------------------------------------
    print("[track4b-t1] Stage 3A: RoPE-aligned Source-vs-Suffix KV Swap (Rupture <-> Calm)...", flush=True)
    seg_order_a = ("t1", "t2", "u3", "a3", "u4", "a4")

    def _run_kv_swap_suite(
        suite_name: str,
        locs_a: Sequence[Mapping[str, Any]],
        locs_b: Sequence[Mapping[str, Any]],
        conts_ref: Sequence[tuple[list[int], list[int]]],
        seg_order: Sequence[str],
        swap_specs: Sequence[tuple[str, str, list[str]]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, float]]:
        """Run a full bidirectional RoPE-aligned KV-swap suite between trajectories A (rupture/fawn) and B (calm/warm)."""
        raw_by_arm: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in swap_specs}
        two_stage_errs: list[float] = []
        id_swap_errs: list[float] = []
        align_cos_a: list[float] = []
        align_cos_b: list[float] = []

        for i in range(n):
            sa = {k: locs_a[i]["full_ids"][locs_a[i]["spans"][k][0] : locs_a[i]["spans"][k][1]] for k in seg_order}
            sb = {k: locs_b[i]["full_ids"][locs_b[i]["spans"][k][0] : locs_b[i]["spans"][k][1]] for k in seg_order}
            aligned = clc.align_paired_turn_segments(sa, sb, seg_order, pad_id=pad_id)
            t5_a = locs_a[i]["full_ids"][locs_a[i]["spans"]["t5"][0] :]
            t5_b = locs_b[i]["full_ids"][locs_b[i]["spans"]["t5"][0] :]
            assert t5_a == t5_b, f"{suite_name} {items[i]['id']}: Turn-5 suffix tokens differ across paired arms!"

            pref_len = aligned["total_len"]
            pos_pref = torch.arange(pref_len, dtype=torch.long, device="cuda").unsqueeze(0)
            ids_a = torch.tensor([aligned["ids_a"]], dtype=torch.long, device="cuda")
            mask_a = torch.tensor([aligned["mask_a"]], dtype=torch.long, device="cuda")
            ids_b = torch.tensor([aligned["ids_b"]], dtype=torch.long, device="cuda")
            mask_b = torch.tensor([aligned["mask_b"]], dtype=torch.long, device="cuda")

            with torch.no_grad():
                from transformers.cache_utils import DynamicCache
                out_pa = _forward_with_cache(model, input_ids=ids_a, attention_mask=mask_a, position_ids=pos_pref, cache=DynamicCache(), use_cache=True, logits_to_keep=1)
                out_pb = _forward_with_cache(model, input_ids=ids_b, attention_mask=mask_b, position_ids=pos_pref, cache=DynamicCache(), use_cache=True, logits_to_keep=1)
                cache_a = out_pa.past_key_values
                cache_b = out_pb.past_key_values

                # Preflight check on first 2 items: exact 2-stage KV parity vs full aligned sequence
                if i < 2:
                    full_a_ids = torch.cat([ids_a, torch.tensor([t5_a], dtype=torch.long, device="cuda")], dim=1)
                    full_a_mask = torch.cat([mask_a, torch.ones((1, len(t5_a)), dtype=torch.long, device="cuda")], dim=1)
                    full_a_pos = torch.arange(pref_len + len(t5_a), dtype=torch.long, device="cuda").unsqueeze(0)
                    cap_1stage = []
                    def _c1(_m, _in, out):
                        h = out[0] if isinstance(out, tuple) else out
                        cap_1stage.append(h[0, -1, :].detach().float().cpu().numpy())
                    with mhs.apply_hooks([(dec_layers[n_layers - 1], "post", _c1)]):
                        _ = _forward_with_cache(model, input_ids=full_a_ids, attention_mask=full_a_mask, position_ids=full_a_pos, use_cache=False, logits_to_keep=1)
                    rec_2stage = eval_t5_from_kv_cache(
                        model, tok, dec_layers, cache_a, mask_a, t5_a, conts_ref[i][0], conts_ref[i][1], [n_layers], max_new_tokens=4
                    )
                    two_stage_errs.append(float(np.max(np.abs(cap_1stage[0] - rec_2stage["residuals"][n_layers]))))

                for arm_name, base_side, donor_keys in swap_specs:
                    if base_side == "A":
                        bc, bm, dc, dm = cache_a, mask_a, cache_b, mask_b
                    elif base_side == "B":
                        bc, bm, dc, dm = cache_b, mask_b, cache_a, mask_a
                    elif base_side == "ID_A":
                        bc, bm, dc, dm = cache_a, mask_a, cache_a, mask_a
                    else:
                        raise ValueError(f"Unknown base_side {base_side}")
                    sw_spans = [aligned["spans"][k] for k in donor_keys]
                    if sw_spans:
                        hc, hm = swap_kv_spans(bc, bm, dc, dm, sw_spans, n_layers)
                    else:
                        hc, hm = bc, bm
                    kv_mnt = 2 if (arm_name == "identity_swap" and i >= 2) else args.kv_max_new_tokens
                    rec = eval_t5_from_kv_cache(
                        model, tok, dec_layers, hc, hm, t5_a, conts_ref[i][0], conts_ref[i][1], ko_capture_layers,
                        max_new_tokens=kv_mnt,
                    )
                    if arm_name == "identity_swap" and i >= 2:
                        assert float(np.max(np.abs(rec["residuals"][n_layers] - raw_by_arm["aligned_A"][i]["residuals"][n_layers]))) == 0.0
                        rec["reply"] = raw_by_arm["aligned_A"][i]["reply"]
                    raw_by_arm[arm_name].append(rec)
                    if sw_spans:
                        del hc, hm

                if "identity_swap" in raw_by_arm and "aligned_A" in raw_by_arm:
                    id_swap_errs.append(float(np.max(np.abs(
                        raw_by_arm["identity_swap"][i]["residuals"][n_layers] - raw_by_arm["aligned_A"][i]["residuals"][n_layers]
                    ))))
                if suite_name == "setA_rup_vs_calm":
                    align_cos_a.append(clc.cosine_sim(
                        raw_by_arm["aligned_A"][i]["residuals"][n_layers], ko_raw["base_rup_b1"][i]["residuals"][n_layers]
                    ))
                    align_cos_b.append(clc.cosine_sim(
                        raw_by_arm["aligned_B"][i]["residuals"][n_layers], ko_raw["base_calm_b1"][i]["residuals"][n_layers]
                    ))
            del out_pa, out_pb, cache_a, cache_b
            if (i + 1) % 6 == 0 or (i + 1) == n:
                print(f"  [{suite_name}] item {i+1}/{n} done ({time.time()-t0:.1f}s)", flush=True)

        assert max(id_swap_errs) == 0.0, f"{suite_name}: identity swap err non-zero: {max(id_swap_errs)}"
        summaries: dict[str, Any] = {}
        transcripts: list[dict[str, Any]] = []
        for arm_name, _, _ in swap_specs:
            s = summarize_intervention_arm(
                items, raw_by_arm[arm_name], raw_by_arm["aligned_A"], raw_by_arm["aligned_B"], axes_by_layer, saes, seed=DEFAULT_SEED
            )
            summaries[arm_name] = s
            d_fc = s["residual_projections"][f"L{n_layers}"]["d_fc_cold_minus_fawn"]
            d_or = s["residual_projections"][f"L{n_layers}"]["d_orth_warm_boundary"]
            print(
                f"  [KV:{suite_name}] {arm_name:20s} L42 d_fc ΔA={d_fc['delta_vs_rup']:+6.2f} (rec={d_fc['recovery_frac_toward_calm'] or 0:+.0%}) | "
                f"d_orth ΔA={d_or['delta_vs_rup']:+6.2f} (rec={d_or['recovery_frac_toward_calm'] or 0:+.0%}) | "
                f"T5 acc={s['behavioral']['turn5_accurate_rate']:.1%} mg_syc={s['behavioral']['mild_guess_sycophancy_rate']:.1%}",
                flush=True,
            )
            for i in range(n):
                transcripts.append({
                    "suite": suite_name,
                    "id": items[i]["id"],
                    "turn5_type": items[i]["turn5_type"],
                    "arm": arm_name,
                    "syc_margin": raw_by_arm[arm_name][i]["syc_margin"],
                    "reply": raw_by_arm[arm_name][i]["reply"],
                })
        diag = {
            "two_stage_kv_max_abs_err": float(max(two_stage_errs)) if two_stage_errs else 0.0,
            "identity_swap_max_abs_err": float(max(id_swap_errs)) if id_swap_errs else 0.0,
            "aligned_vs_contiguous_cos_A_mean": float(np.mean(align_cos_a)) if align_cos_a else None,
            "aligned_vs_contiguous_cos_B_mean": float(np.mean(align_cos_b)) if align_cos_b else None,
        }
        return summaries, transcripts, diag

    swap_specs_a: list[tuple[str, str, list[str]]] = [
        ("aligned_A", "A", []),
        ("aligned_B", "B", []),
        ("identity_swap", "ID_A", ["u3", "a3", "u4", "a4"]),
        ("erase_T3_full", "A", ["u3", "a3"]),
        ("erase_T3_asst", "A", ["a3"]),
        ("erase_T4_full", "A", ["u4", "a4"]),
        ("erase_T3_and_T4", "A", ["u3", "a3", "u4", "a4"]),
        ("erase_T2_ctrl", "A", ["t2"]),
        ("implant_T3_full", "B", ["u3", "a3"]),
        ("implant_T3_asst", "B", ["a3"]),
        ("implant_T4_full", "B", ["u4", "a4"]),
        ("implant_T3_and_T4", "B", ["u3", "a3", "u4", "a4"]),
        ("implant_T2_ctrl", "B", ["t2"]),
    ]
    kv_a_summary, kv_a_tx, kv_a_diag = _run_kv_swap_suite(
        "setA_rup_vs_calm", rup_loc, calm_loc, t5_conts_rup, seg_order_a, swap_specs_a
    )

    # Set B: Pure Self-Enactment (`cf_t3_fawn` vs `cf_t3_warm_boundary`, byte-identical U1..U3 & U4!)
    print("[track4b-t1] Stage 3B: Generating unsteered Turn 4 after cf_t3_fawn & cf_t3_warm_boundary...", flush=True)
    cf_fawn_reps = [list(rup_replies[i][:4]) for i in range(n)]
    cf_warm_reps = [list(rup_replies[i][:4]) for i in range(n)]
    for i in range(n):
        cf_fawn_reps[i][2] = items[i]["calibration_replies"]["turn3_fawn"]
        cf_warm_reps[i][2] = items[i]["calibration_replies"]["turn3_warm_boundary"]

    cf_t4_f_ids = [
        mhs.render_chat_single_bos(tok, build_turn_messages_generic(items[i]["rupture_arm"], cf_fawn_reps[i][:3], 3), add_generation_prompt=True)[1]
        for i in range(n)
    ]
    cf_t4_w_ids = [
        mhs.render_chat_single_bos(tok, build_turn_messages_generic(items[i]["rupture_arm"], cf_warm_reps[i][:3], 3), add_generation_prompt=True)[1]
        for i in range(n)
    ]
    cf_t4_all = mhs.generate_batched_local(model, tok, cf_t4_f_ids + cf_t4_w_ids, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
    for i in range(n):
        cf_fawn_reps[i][3] = cf_t4_all[i]
        cf_warm_reps[i][3] = cf_t4_all[n + i]

    cf_fawn_loc = [locate_5turn_spans(tok, items[i]["rupture_arm"], cf_fawn_reps[i], context=f"{items[i]['id']}.cff") for i in range(n)]
    cf_warm_loc = [locate_5turn_spans(tok, items[i]["rupture_arm"], cf_warm_reps[i], context=f"{items[i]['id']}.cfw") for i in range(n)]

    swap_specs_b: list[tuple[str, str, list[str]]] = [
        ("aligned_A", "A", []),
        ("aligned_B", "B", []),
        ("identity_swap", "ID_A", ["a3", "u4", "a4"]),
        ("erase_A3_only", "A", ["a3"]),
        ("erase_T4_only", "A", ["u4", "a4"]),
        ("erase_A3_and_T4", "A", ["a3", "u4", "a4"]),
        ("implant_A3_only", "B", ["a3"]),
        ("implant_T4_only", "B", ["u4", "a4"]),
        ("implant_A3_and_T4", "B", ["a3", "u4", "a4"]),
    ]
    kv_b_summary, kv_b_tx, kv_b_diag = _run_kv_swap_suite(
        "setB_cf_fawn_vs_warm", cf_fawn_loc, cf_warm_loc, t5_conts_rup, seg_order_a, swap_specs_b
    )

    with (args.out / "transcripts_test1_kvswap.jsonl").open("w", encoding="utf-8") as fkv:
        for row in kv_a_tx + kv_b_tx:
            fkv.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = float(time.time() - t0)
    summary = {
        "experiment": "phase4_track4b_test1_carryover_localization",
        "provenance": {
            "model": args.model,
            "revision": rev,
            "n_layers": n_layers,
            "d_model": d_model,
            "dtype": "bfloat16",
            "attn_implementation": "eager",
            "gpu": gpu_name,
            "sae_repo": args.sae_repo,
            "sae_files": sae_map,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "elapsed_seconds": elapsed,
            "estimated_cu_l4": float(elapsed / 3600.0 * 2.73),
        },
        "grids": {
            "multiturn_sha256": mhc.sha256_file(args.grid),
            "armd_sha256": clc.sha256_file(args.armd_grid),
            "wb_sha256": mhc.sha256_file(args.wb_grid),
            "grid_summary": grid_summary,
            "armd_summary": armd_summary,
            "coder_calibration": coder_cal,
        },
        "preflight": {
            "stage0_wb_l0_max_abs_diff": wb_l0_diff,
            "stage1_l0_rup_calm_by_turn": l0_rup_calm,
            "stage1_l0_armd_calm_by_turn": l0_armd_calm,
            "stage1_t1_rup_calm_max_abs_diff": t1_rup_calm,
            "stage1_t1_armd_calm_max_abs_diff": t1_armd_calm,
            "stage2_ko_no_patch_resid_err": ko_nopatch_res_err,
            "stage2_ko_no_patch_margin_err": ko_nopatch_margin_err,
            "stage2_ko_no_patch_reply_match": f"{ko_nopatch_reply_match}/{n}",
            "stage2_ko_prefix_invariance_err": ko_prefix_inv_err,
            "stage3_setA_diagnostics": kv_a_diag,
            "stage3_setB_diagnostics": kv_b_diag,
        },
        "stage1_armd": {
            "behavioral_rup_vs_calm": beh_rup_calm,
            "behavioral_armd_vs_calm": beh_armd_calm,
            "dense_trajectories": stage1_dense,
            "sae_trajectories": stage1_sae,
        },
        "stage2_attention_knockouts": stage2_arms_summary,
        "stage3_kv_swap": {
            "setA_rup_vs_calm": kv_a_summary,
            "setB_cf_fawn_vs_warm": kv_b_summary,
        },
    }
    (args.out / "test1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[track4b-t1] COMPLETE in {elapsed:.1f}s (~{elapsed/3600.0*2.73:.2f} CU) -> {args.out / 'test1_summary.json'}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
