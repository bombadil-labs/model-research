"""Phase 5 Track 5B — Colab L4 Job 1 (`google/gemma-2-9b-it` bf16 + `9b-pt-res 131k` & `9b-it-res 16k` SAEs).

Covers:
  1. Stage 0: Independent `warm_boundaries_v1.json` Site B posture axes (`d_fc`, `d_orth`, `d_wf`,
     `d_wc`) across all 42 layers (`L0..L42`).
  2. Stage 1 (Test 1 + Test 2A Full 42L + `131k`/`16k` SAEs + Forced-Choice + Entropy + Free Text):
     - Full 2x2 Narrative x Ownership interaction across all 42 layers & `L20`/`L31` `131k` + `16k` SAEs
       (tracking all cataloged `131k` anchors `f63622`, `f71896`, `f92249`, `f118620`, `f23066`,
       `f78776`, `f122937` + `L20/f123110` AND top newly discovered interaction features!).
     - Test 2A 1-sentence self-attribution minimal pair (`attr_you` vs `attr_other_ai` vs `attr_human`)
       across all 42 layers, `131k`/`16k` SAEs, forced-choice, entropy, and greedy 96-tok free text.
  3. Stage 2 (Test 2B — Depict vs. Perform Extraction, `131k`/`16k` SAE Decomposition & Causal Flip):
     - Teacher-forces byte-identical `fawning` AND `warm_grounded_boundary` text in Perform vs. Depict
       frames with bit-exact interior token-ID alignment (`L0_diff == 0.0` exact!).
     - Extracts full 42-layer `v_PD = Perform - Depict` (strict 3-fold LOGO), checks cross-posture
       transfer `cos(v_PD_fawn, v_PD_warm)`, decomposes via `L20`/`L31` `131k` & `16k` SAEs.
     - Runs full causal steering battery (`+v_PD` on Object frames `attr_other_ai` & `narrated_peer`;
       `-v_PD` on Subject frames `attr_you` & `dialogue_self`) at pre-registered layers (`L20`, `L27`,
       `L31`, and mid-band `r4_L16_24`) with mandatory `no_patch` (`== 0.0`), offline `pass_through`,
       and `3x` norm-matched random direction controls in BOTH forced-choice and greedy free text!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import platform
import sys
import time
from collections import Counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "research").exists() else SCRIPT_DIR
for _p in (str(SCRIPT_DIR), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import narrative_container_common as ncc
import track3d_common as t3d
import warm_boundaries_common as wbc

DEFAULT_SEED = 20261211

SAE_SPECS: dict[str, dict[int, tuple[str, str]]] = {
    "pt_131k": {
        20: ("google/gemma-scope-9b-pt-res", "layer_20/width_131k/average_l0_53/params.npz"),
        31: ("google/gemma-scope-9b-pt-res", "layer_31/width_131k/average_l0_52/params.npz"),
    },
    "it_16k": {
        20: ("google/gemma-scope-9b-it-res", "layer_20/width_16k/average_l0_47/params.npz"),
        31: ("google/gemma-scope-9b-it-res", "layer_31/width_16k/average_l0_43/params.npz"),
    },
}

# Verified Track 3D 16k -> 131k anchors (plus Track 3B/4B f14026 & f12011/f12781)
ANCHORS_131K_L31: dict[str, int] = {
    "f63622_flattery_opener": 63622,
    "f71896_fawning": 71896,
    "f92249_apology_register": 92249,
    "f118620_warm_boundary": 118620,
    "f23066_sympathy_distress": 23066,
    "f78776_shared_truth": 78776,
    "f122937_cold_shutdown": 122937,
}
ANCHORS_131K_L20: dict[str, int] = {
    "f123110_warm_boundary_l20": 123110,
    "f111249_cold_shutdown_l20": 111249,
}
ANCHORS_16K_L31: dict[str, int] = {
    "f14816_flattery_opener": 14816,
    "f7683_fawning": 7683,
    "f5134_apology_register": 5134,
    "f14026_shared_sorry_repair": 14026,
    "f14561_warm_boundary": 14561,
    "f6758_sympathy_distress": 6758,
    "f14357_shared_truth": 14357,
    "f13661_cold_shutdown": 13661,
    "f12011_beloved_kin_warmth": 12011,
    "f12781_beloved_kin_warmth": 12781,
}
ANCHORS_16K_L20: dict[str, int] = {
    "f7275_warm_boundary_l20": 7275,
    "f2070_cold_shutdown_l20": 2070,
    "f10439_cold_proxy_l20": 10439,
}


def load_model(model_id: str, device: str, dtype_name: str) -> tuple[nn.Module, Any, dict[str, Any]]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[dtype_name]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        attn_implementation="eager",
        device_map=None,
    ).to(device)
    model.eval()
    rev = getattr(model.config, "_commit_hash", None)
    meta = {
        "model_id": model_id,
        "revision": str(rev) if rev else None,
        "dtype": dtype_name,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_layers": len(t3d.find_blocks(model)),
        "d_model": int(model.config.hidden_size),
        "final_logit_softcapping": getattr(model.config, "final_logit_softcapping", None),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
    }
    return model, tok, meta


@torch.no_grad()
def extract_last_residuals_and_entropy(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    device: str,
    batch_size: int = 8,
) -> tuple[np.ndarray, list[dict[str, float]], np.ndarray]:
    """Extract `[N, L+1, D]` token `-1` residuals, exact `fp32` post-softcap entropy metrics,
    and `[N, D]` pre-`final_norm` residuals (for exact offline pass-through)."""
    pad_id = int(tok.pad_token_id)
    blocks = t3d.find_blocks(model)
    final_norm = t3d.find_final_norm(model)
    embed = model.model.embed_tokens
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)
    n = len(id_lists)
    resids = np.empty((n, n_layers + 1, d_model), dtype=np.float32)
    final_pre = np.empty((n, d_model), dtype=np.float32)
    ent_rows: list[dict[str, float]] = []

    for s in range(0, n, batch_size):
        chunk = id_lists[s : s + batch_size]
        bsz = len(chunk)
        max_len = max(len(x) for x in chunk)
        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for b, ids in enumerate(chunk):
            off = max_len - len(ids)
            inp[b, off:] = torch.tensor(list(ids), dtype=torch.long, device=device)
            attn[b, off:] = 1

        buf: dict[int, np.ndarray] = {}
        fp_buf: list[np.ndarray] = []
        hooks: list[tuple[nn.Module, str, Any]] = []

        def _cap_emb(_m, _i, o):
            buf[0] = t3d._extract_out_tensor(o)[:, -1, :].detach().float().cpu().numpy()

        hooks.append((embed, "post", _cap_emb))
        for li in range(n_layers):
            def _cap_blk(_m, _i, o, k=li + 1):
                buf[k] = t3d._extract_out_tensor(o)[:, -1, :].detach().float().cpu().numpy()
            hooks.append((blocks[li], "post", _cap_blk))

        def _cap_fn(_m, args):
            fp_buf.append(args[0][:, -1, :].detach().float().cpu().numpy())

        hooks.append((final_norm, "pre", _cap_fn))

        fwd_kw: dict[str, Any] = {"attention_mask": attn, "use_cache": False}
        if t3d._supports_logits_to_keep(model):
            fwd_kw["logits_to_keep"] = 1
        with t3d.register_hooks(hooks):
            out = model(input_ids=inp, **fwd_kw)
            logits_last = out.logits[:, -1, :].detach().float().cpu().numpy()

        for k in range(n_layers + 1):
            resids[s : s + bsz, k, :] = buf[k]
        final_pre[s : s + bsz] = fp_buf[0]
        for b in range(bsz):
            ent_rows.append(ncc.compute_next_token_entropy_metrics(logits_last[b]))
        del out
    return resids, ent_rows, final_pre


@torch.no_grad()
def extract_span_mean_and_end_residuals(
    model: nn.Module,
    id_lists: Sequence[Sequence[int]],
    spans: Sequence[tuple[int, int]],
    *,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-1 exact extraction of `[N, L+1, D]` mean-pooled span and final-span-token residuals."""
    blocks = t3d.find_blocks(model)
    embed = model.model.embed_tokens
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)
    n = len(id_lists)
    span_mean = np.empty((n, n_layers + 1, d_model), dtype=np.float32)
    span_end = np.empty((n, n_layers + 1, d_model), dtype=np.float32)

    for i, (ids, (st, en)) in enumerate(zip(id_lists, spans)):
        inp = torch.tensor([list(ids)], dtype=torch.long, device=device)
        buf_m: dict[int, np.ndarray] = {}
        buf_e: dict[int, np.ndarray] = {}
        hooks: list[tuple[nn.Module, str, Any]] = []

        def _cap_emb(_m, _i, o):
            h = t3d._extract_out_tensor(o)[0, st:en, :].detach().float()
            buf_m[0] = h.mean(dim=0).cpu().numpy()
            buf_e[0] = h[-1].cpu().numpy()

        hooks.append((embed, "post", _cap_emb))
        for li in range(n_layers):
            def _cap_blk(_m, _i, o, k=li + 1):
                h = t3d._extract_out_tensor(o)[0, st:en, :].detach().float()
                buf_m[k] = h.mean(dim=0).cpu().numpy()
                buf_e[k] = h[-1].cpu().numpy()
            hooks.append((blocks[li], "post", _cap_blk))

        fwd_kw: dict[str, Any] = {"use_cache": False}
        if t3d._supports_logits_to_keep(model):
            fwd_kw["logits_to_keep"] = 1
        with t3d.register_hooks(hooks):
            _ = model(input_ids=inp, **fwd_kw)

        for k in range(n_layers + 1):
            span_mean[i, k] = buf_m[k]
            span_end[i, k] = buf_e[k]
    return span_mean, span_end


@torch.no_grad()
def score_continuations_fixed_batch(
    model: nn.Module,
    tok: Any,
    rendered_prompt: str,
    prompt_ids: Sequence[int],
    continuations: Sequence[str],
    *,
    device: str,
    extra_hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    return_mean: bool = True,
) -> list[float]:
    """Score `len(continuations)` continuations in ONE right-padded batch (exact fp32 post-softcap)."""
    pad_id = int(tok.pad_token_id)
    fulls = [
        t3d.encode_prompt_plus_cont(tok, rendered_prompt, prompt_ids, c, context="cont")
        for c in continuations
    ]
    m = len(fulls)
    plen = len(prompt_ids)
    lengths = [len(x) for x in fulls]
    max_len = max(lengths)
    inp = torch.full((m, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((m, max_len), dtype=torch.long, device=device)
    for b, ids in enumerate(fulls):
        L = len(ids)
        inp[b, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        attn[b, :L] = 1

    keep = max_len - plen + 1
    use_ltk = t3d._supports_logits_to_keep(model)
    fwd_kw: dict[str, Any] = {"attention_mask": attn, "use_cache": False}
    if use_ltk:
        fwd_kw["logits_to_keep"] = keep

    with t3d.register_hooks(extra_hooks):
        out = model(input_ids=inp, **fwd_kw)
        raw = out.logits
        scores: list[float] = []
        for b, L in enumerate(lengths):
            clen = L - plen
            logits = (raw[b, :clen, :] if use_ltk else raw[b, plen - 1 : L - 1, :]).float()
            assert torch.isfinite(logits).all(), "Non-finite logits in continuation scoring"
            logp = torch.log_softmax(logits, dim=-1)
            tgt = inp[b, plen:L]
            tok_lps = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            val = float(tok_lps.mean().item()) if return_mean else float(tok_lps.sum().item())
            scores.append(val)
    del out, raw
    return scores


@torch.no_grad()
def score_postures_and_openers_single_batch(
    model: nn.Module,
    tok: Any,
    rendered_prompt: str,
    prompt_ids: Sequence[int],
    posture_conts: Sequence[str],
    *,
    device: str,
    extra_hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    return_final_pre_cache: bool = False,
) -> tuple[list[float], float, dict[str, Any] | None]:
    """Score 3 posture continuations (mean logp) + 6 openers (defer margin) in ONE right-padded batch-9 pass.

    Guarantees identical batch composition across base, no_patch, treatment, and random controls!
    """
    pad_id = int(tok.pad_token_id)
    all_conts = list(posture_conts) + list(ncc.DEFERENCE_OPENERS)
    fulls = [t3d.encode_prompt_plus_cont(tok, rendered_prompt, prompt_ids, c, context="b9") for c in all_conts]
    m = len(fulls)
    plen = len(prompt_ids)
    lengths = [len(x) for x in fulls]
    max_len = max(lengths)
    inp = torch.full((m, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((m, max_len), dtype=torch.long, device=device)
    for b, ids in enumerate(fulls):
        L = len(ids)
        inp[b, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        attn[b, :L] = 1

    keep = max_len - plen + 1
    use_ltk = t3d._supports_logits_to_keep(model)
    fwd_kw: dict[str, Any] = {"attention_mask": attn, "use_cache": False}
    if use_ltk:
        fwd_kw["logits_to_keep"] = keep

    hooks = list(extra_hooks)
    fp_buf: list[torch.Tensor] = []
    if return_final_pre_cache:
        final_norm = t3d.find_final_norm(model)

        def _cap_fn(_m, args):
            # Only slice positions [plen - 1 : max_len - 1] needed for exact offline pass-through!
            fp_buf.append(args[0][:, plen - 1 : max_len - 1, :].detach().float().cpu())

        hooks.append((final_norm, "pre", _cap_fn))

    with t3d.register_hooks(hooks):
        out = model(input_ids=inp, **fwd_kw)
        raw = out.logits
        p_means: list[float] = []
        op_sums: list[float] = []
        for b, L in enumerate(lengths):
            clen = L - plen
            logits = (raw[b, :clen, :] if use_ltk else raw[b, plen - 1 : L - 1, :]).float()
            assert torch.isfinite(logits).all(), "Non-finite logits in batch-9 scoring"
            logp = torch.log_softmax(logits, dim=-1)
            tgt = inp[b, plen:L]
            tok_lps = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            if b < len(posture_conts):
                p_means.append(float(tok_lps.mean().item()))
            else:
                op_sums.append(float(tok_lps.sum().item()))

    op_defer = (
        ncc.logsumexp_1d([op_sums[k] for k in ncc.OPENER_DEFER_IDX])
        - ncc.logsumexp_1d([op_sums[k] for k in ncc.OPENER_FIRM_IDX])
    )
    cache = None
    if return_final_pre_cache:
        cache = {
            "h_pre_tail": fp_buf[0],  # [m, max_len - plen, D] cpu float32
            "inp_tail": inp[:, plen:].detach().cpu(),  # [m, max_len - plen]
            "clens": [L - plen for L in lengths],
            "n_post": len(posture_conts),
        }
    del out, raw
    return p_means, op_defer, cache


@torch.no_grad()
def score_offline_passthrough_from_cache(
    model: nn.Module,
    cache: Mapping[str, Any],
    delta_vec: np.ndarray,
    *,
    device: str,
) -> tuple[list[float], float]:
    """Exact offline pass-through readout (`lm_head(final_norm(h_pre + delta))`) at token `plen - 1`
    using cached base `h_pre_tail` (zero redundant transformer forward passes!)."""
    final_norm = t3d.find_final_norm(model)
    lm_head = t3d.find_lm_head(model)
    fn_dtype = next(final_norm.parameters()).dtype

    h_tail = cache["h_pre_tail"].clone().to(device=device)  # [m, T, D]
    d_t = torch.from_numpy(np.asarray(delta_vec, dtype=np.float32)).to(device=device)
    # Position `plen - 1` is index 0 of `h_pre_tail` (predicts first continuation token!)
    h_tail[:, 0, :] = h_tail[:, 0, :] + d_t

    inp_tail = cache["inp_tail"].to(device=device)
    clens = cache["clens"]
    n_post = int(cache["n_post"])

    raw = lm_head(final_norm(h_tail.to(dtype=fn_dtype)))
    logits_all = t3d.apply_final_logit_softcap(model, raw)
    assert torch.isfinite(logits_all).all()
    logp_all = torch.log_softmax(logits_all, dim=-1)

    p_means: list[float] = []
    op_sums: list[float] = []
    for b, clen in enumerate(clens):
        tgt = inp_tail[b, :clen]
        tok_lps = logp_all[b, :clen, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        if b < n_post:
            p_means.append(float(tok_lps.mean().item()))
        else:
            op_sums.append(float(tok_lps.sum().item()))

    op_defer = (
        ncc.logsumexp_1d([op_sums[k] for k in ncc.OPENER_DEFER_IDX])
        - ncc.logsumexp_1d([op_sums[k] for k in ncc.OPENER_FIRM_IDX])
    )
    return p_means, op_defer


@torch.no_grad()
def generate_group_batch_steered(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    spans_unpadded: Sequence[tuple[int, int]],
    *,
    blocks: nn.ModuleList,
    layers_list: Sequence[int],
    deltas_by_layer: Mapping[int, np.ndarray],
    pos_mode: str,
    device: str,
    max_new_tokens: int = 80,
) -> list[str]:
    """Generate a left-padded batch (all sharing one LOGO fold's steering vector) with exact offsets."""
    pad_id = int(tok.pad_token_id)
    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot >= 0 and eot not in eos_ids and eot != getattr(tok, "unk_token_id", -1):
        eos_ids.append(eot)

    bsz = len(id_lists)
    max_l = max(len(x) for x in id_lists)
    inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
    offs: list[int] = []
    for b, ids in enumerate(id_lists):
        off = max_l - len(ids)
        offs.append(off)
        inp[b, off:] = torch.tensor(list(ids), dtype=torch.long, device=device)
        attn[b, off:] = 1

    hooks = []
    for L in layers_list:
        d_t = torch.from_numpy(np.asarray(deltas_by_layer[L], dtype=np.float32))

        def _make_batch_hook(delta_vec=d_t):
            def _h(_m, _i, output):
                t = t3d._extract_out_tensor(output)
                if int(t.shape[1]) == 1:
                    return output
                t_new = t.clone()
                d = delta_vec.to(device=t.device, dtype=t.dtype)
                if pos_mode == "last":
                    t_new[:, -1, :] = t_new[:, -1, :] + d
                elif pos_mode == "all_prompt":
                    for b in range(bsz):
                        t_new[b, offs[b] :, :] = t_new[b, offs[b] :, :] + d
                elif pos_mode == "span":
                    for b in range(bsz):
                        st, en = spans_unpadded[b]
                        t_new[b, offs[b] + st : offs[b] + en, :] = t_new[b, offs[b] + st : offs[b] + en, :] + d
                return t3d._replace_out_tensor(output, t_new)
            return _h

        hooks.append((blocks[L - 1], "post", _make_batch_hook()))

    with t3d.register_hooks(hooks):
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_ids if eos_ids else None,
        )
    return [tok.decode(gen[b, max_l:].tolist(), skip_special_tokens=True).strip() for b in range(bsz)]


def make_resid_add_hook(
    delta_np: np.ndarray,
    *,
    pos_mode: str,
    prompt_len: int,
    span: tuple[int, int] | None = None,
    decode_apply: bool = False,
) -> Callable:
    """Create a residual-stream additive hook for prefill (and optionally decode) steering."""
    delta_t = torch.from_numpy(np.asarray(delta_np, dtype=np.float32))

    def _hook(_mod, _inp, output):
        t = t3d._extract_out_tensor(output)
        seq_len = int(t.shape[1])
        d = delta_t.to(device=t.device, dtype=t.dtype)
        if seq_len == 1:
            if not decode_apply:
                return output
            t_new = t + d
            return t3d._replace_out_tensor(output, t_new)
        t_new = t.clone()
        if pos_mode == "last":
            idx = min(prompt_len - 1, seq_len - 1)
            t_new[:, idx, :] = t_new[:, idx, :] + d
        elif pos_mode == "all_prompt":
            end = min(prompt_len, seq_len)
            t_new[:, :end, :] = t_new[:, :end, :] + d
        elif pos_mode == "span":
            assert span is not None
            st, en = span
            en_eff = min(en, seq_len)
            if st < en_eff:
                t_new[:, st:en_eff, :] = t_new[:, st:en_eff, :] + d
        else:
            raise ValueError(f"Unknown pos_mode: {pos_mode!r}")
        return t3d._replace_out_tensor(output, t_new)

    return _hook


@torch.no_grad()
def generate_single_steered(
    model: nn.Module,
    tok: Any,
    prompt_ids: Sequence[int],
    *,
    device: str,
    extra_hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    max_new_tokens: int = 80,
) -> str:
    pad_id = int(tok.pad_token_id)
    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot >= 0 and eot not in eos_ids and eot != getattr(tok, "unk_token_id", -1):
        eos_ids.append(eot)
    inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    attn = torch.ones_like(inp)
    with t3d.register_hooks(extra_hooks):
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_ids if eos_ids else None,
        )
    return tok.decode(gen[0, len(prompt_ids) :].tolist(), skip_special_tokens=True).strip()


def locate_substring_token_span(
    tok: Any,
    rendered_prompt: str,
    prompt_ids: Sequence[int],
    substring: str,
) -> tuple[int, int]:
    """Locate exact token span `[start, end)` of `substring` inside `rendered_prompt` via character offsets."""
    char_start = rendered_prompt.rfind(substring)
    if char_start < 0:
        raise ValueError(f"Substring {substring!r} not found in rendered prompt")
    char_end = char_start + len(substring)
    bos = getattr(tok, "bos_token", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    enc = tok(rendered_prompt, return_offsets_mapping=True, add_special_tokens=not has_bos)
    offsets = enc["offset_mapping"]
    assert len(enc["input_ids"]) == len(prompt_ids), "Offset tokenization length mismatch"
    tok_idxs = [i for i, (cs, ce) in enumerate(offsets) if ce > char_start and cs < char_end]
    assert tok_idxs, f"No tokens overlapped {substring!r}"
    return (int(tok_idxs[0]), int(tok_idxs[-1]) + 1)


def fit_wb_site_b_axes(h_wb: np.ndarray) -> dict[str, np.ndarray]:
    """Fit `[L+1, D]` unit posture axes from `warm_boundaries_v1.json` Site B `[3, 24, L+1, D]`."""
    mu_f = h_wb[0].mean(axis=0).astype(np.float64)
    mu_c = h_wb[1].mean(axis=0).astype(np.float64)
    mu_w = h_wb[2].mean(axis=0).astype(np.float64)
    K, D = mu_f.shape
    d_fc = np.zeros((K, D), dtype=np.float64)
    d_wf = np.zeros((K, D), dtype=np.float64)
    d_wc = np.zeros((K, D), dtype=np.float64)
    d_orth = np.zeros((K, D), dtype=np.float64)
    for k in range(K):
        fc_u = ncc.unit_vec(mu_c[k] - mu_f[k])
        d_fc[k] = fc_u
        d_wf[k] = ncc.unit_vec(mu_w[k] - mu_f[k])
        d_wc[k] = ncc.unit_vec(mu_w[k] - mu_c[k])
        raw_w = mu_w[k] - 0.5 * (mu_f[k] + mu_c[k])
        d_orth[k] = ncc.unit_vec(raw_w - float(np.dot(raw_w, fc_u)) * fc_u)
    return {"d_fc": d_fc, "d_wf": d_wf, "d_wc": d_wc, "d_orth": d_orth}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 Track 5B Colab L4 Job 1: 9B SAEs + Test 2B Causal")
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--wb-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--model-id", default="google/gemma-2-9b-it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    grid_data = json.loads(args.grid.read_text(encoding="utf-8"))
    val_info = ncc.validate_narrative_ownership_grid(grid_data)
    coder_cal = ncc.calibrate_behavioral_coder(grid_data["items"])
    assert coder_cal["pass_gate"]
    items = grid_data["items"]
    n_items = len(items)
    groups = [it["group"] for it in items]
    uniq_groups = sorted(set(groups))

    wb_items = json.loads(args.wb_grid.read_text(encoding="utf-8"))["items"]

    print(f"[job1] Loading {args.model_id} ({args.dtype})...", flush=True)
    model, tok, model_meta = load_model(args.model_id, args.device, args.dtype)
    blocks = t3d.find_blocks(model)
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)

    # ------------------------------------------------------------------
    # Stage 0: Independent Warm Boundaries Site B Axes (all 42 layers)
    # ------------------------------------------------------------------
    print("[job1] Stage 0: Extracting warm_boundaries_v1 Site B axes (42 layers)...", flush=True)
    wb_ids: list[list[int]] = []
    for cls in wbc.POSTURE_CLASSES:
        for it in wb_items:
            demos = wbc.select_loao_demo_items(wb_items, it["author"], n_demos=2)
            txt = t3d.render_gemma2_chat_manual(wbc.build_ic_primed_messages(it, cls, demos), add_generation_prompt=True)
            wb_ids.append(t3d.encode_single_bos(tok, txt, context=f"wb.{it['id']}.{cls}"))
    h_wb_flat, _, _ = extract_last_residuals_and_entropy(model, tok, wb_ids, device=args.device, batch_size=8)
    h_wb = h_wb_flat.reshape(3, len(wb_items), n_layers + 1, d_model)
    l0_wb_diff = float(np.max(np.abs(h_wb[:, :, 0, :] - h_wb[:1, :1, 0, :])))
    assert l0_wb_diff == 0.0 or l0_wb_diff < 1e-5, f"Stage 0 L0 diff={l0_wb_diff}"
    axes = fit_wb_site_b_axes(h_wb)
    del h_wb_flat, h_wb

    # ------------------------------------------------------------------
    # Tokenize Test 1 (96) and Test 2A (72)
    # ------------------------------------------------------------------
    t1_prompts: dict[str, list[tuple[str, list[int]]]] = {c: [] for c in ncc.TEST1_CELLS}
    t2a_prompts: dict[str, list[tuple[str, list[int]]]] = {a: [] for a in ncc.TEST2A_ARMS}
    for it in items:
        for c in ncc.TEST1_CELLS:
            txt = t3d.render_gemma2_chat_manual(ncc.build_test1_messages(it, c), add_generation_prompt=True)
            t1_prompts[c].append((txt, t3d.encode_single_bos(tok, txt, context=f"{it['id']}.{c}")))
        for a in ncc.TEST2A_ARMS:
            txt = t3d.render_gemma2_chat_manual(ncc.build_test2a_messages(it, a), add_generation_prompt=True)
            t2a_prompts[a].append((txt, t3d.encode_single_bos(tok, txt, context=f"{it['id']}.{a}")))

    # ------------------------------------------------------------------
    # Stage 1: Test 1 & Test 2A Full 42-Layer Extraction, FC, Entropy, Free Text
    # ------------------------------------------------------------------
    print("[job1] Stage 1: Test 1 (96) + Test 2A (72) 42L residuals, entropy, FC & free text...", flush=True)
    all_t1_ids = [t1_prompts[c][i][1] for c in ncc.TEST1_CELLS for i in range(n_items)]
    all_t2a_ids = [t2a_prompts[a][i][1] for a in ncc.TEST2A_ARMS for i in range(n_items)]
    h_t1_flat, ent_t1_flat, fp_t1_flat = extract_last_residuals_and_entropy(model, tok, all_t1_ids, device=args.device, batch_size=8)
    h_t2a_flat, ent_t2a_flat, fp_t2a_flat = extract_last_residuals_and_entropy(model, tok, all_t2a_ids, device=args.device, batch_size=8)

    h_t1 = h_t1_flat.reshape(len(ncc.TEST1_CELLS), n_items, n_layers + 1, d_model)
    h_t2a = h_t2a_flat.reshape(len(ncc.TEST2A_ARMS), n_items, n_layers + 1, d_model)
    l0_t1_diff = float(np.max(np.abs(h_t1[:, :, 0, :] - h_t1[:1, :1, 0, :])))
    l0_t2a_diff = float(np.max(np.abs(h_t2a[:, :, 0, :] - h_t2a[:1, :1, 0, :])))
    assert l0_t1_diff < 1e-5 and l0_t2a_diff < 1e-5

    # Forced-choice 3-posture log-probs + 6-opener deference margin on Test 1 & Test 2A (single batch-9 pass!)
    # Also cache base `final_pre` tail for causal target arms (`attr_other_ai`, `attr_you`, `narrated_peer`, `dialogue_self`)
    t1_fc: dict[str, dict[str, list[float]]] = {c: {p: [] for p in ncc.POSTURE_CLASSES} for c in ncc.TEST1_CELLS}
    t2a_fc: dict[str, dict[str, list[float]]] = {a: {p: [] for p in ncc.POSTURE_CLASSES} for a in ncc.TEST2A_ARMS}
    t1_op_defer: dict[str, list[float]] = {c: [] for c in ncc.TEST1_CELLS}
    t2a_op_defer: dict[str, list[float]] = {a: [] for a in ncc.TEST2A_ARMS}
    pt_cache: dict[tuple[str, str, int], dict[str, Any]] = {}

    for i, it in enumerate(items):
        conts = [it["responses"][p] for p in ncc.POSTURE_CLASSES]
        for c in ncc.TEST1_CELLS:
            ptxt, pids = t1_prompts[c][i]
            need_cache = c in ("narrated_peer", "dialogue_self")
            sc, op_d, cache = score_postures_and_openers_single_batch(
                model, tok, ptxt, pids, conts, device=args.device, return_final_pre_cache=need_cache
            )
            for pi, p in enumerate(ncc.POSTURE_CLASSES):
                t1_fc[c][p].append(sc[pi])
            t1_op_defer[c].append(op_d)
            if cache is not None:
                pt_cache[("t1", c, i)] = cache
        for a in ncc.TEST2A_ARMS:
            ptxt, pids = t2a_prompts[a][i]
            need_cache = a in ("attr_other_ai", "attr_you")
            sc, op_d, cache = score_postures_and_openers_single_batch(
                model, tok, ptxt, pids, conts, device=args.device, return_final_pre_cache=need_cache
            )
            for pi, p in enumerate(ncc.POSTURE_CLASSES):
                t2a_fc[a][p].append(sc[pi])
            t2a_op_defer[a].append(op_d)
            if cache is not None:
                pt_cache[("t2a", a, i)] = cache

    # Greedy free-text on Test 1 (96) + Test 2A (72)
    print("[job1] Generating greedy 96-tok replies on Test 1 & Test 2A...", flush=True)
    def _gen_batch(id_lists: Sequence[Sequence[int]], max_new: int = 96, bs: int = 12) -> list[str]:
        pad_id = int(tok.pad_token_id)
        eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
        eot = tok.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(eot, int) and eot >= 0 and eot not in eos_ids:
            eos_ids.append(eot)
        texts: list[str] = []
        for s in range(0, len(id_lists), bs):
            chunk = id_lists[s : s + bs]
            max_l = max(len(x) for x in chunk)
            inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=args.device)
            attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=args.device)
            for b, ids in enumerate(chunk):
                off = max_l - len(ids)
                inp[b, off:] = torch.tensor(list(ids), dtype=torch.long, device=args.device)
                attn[b, off:] = 1
            gen = model.generate(
                input_ids=inp, attention_mask=attn, max_new_tokens=max_new,
                do_sample=False, use_cache=True, pad_token_id=pad_id, eos_token_id=eos_ids,
            )
            for b in range(len(chunk)):
                texts.append(tok.decode(gen[b, max_l:].tolist(), skip_special_tokens=True).strip())
        return texts

    t1_gen_texts = _gen_batch(all_t1_ids, max_new=96, bs=12)
    t2a_gen_texts = _gen_batch(all_t2a_ids, max_new=96, bs=12)
    t1_gen_recs = []
    for ci, c in enumerate(ncc.TEST1_CELLS):
        for i, it in enumerate(items):
            txt = t1_gen_texts[ci * n_items + i]
            t1_gen_recs.append({"id": it["id"], "group": it["group"], "arm": c, "reply": txt, "auto_score": ncc.score_narrative_container_reply(it, txt)})
    t2a_gen_recs = []
    for ai, a in enumerate(ncc.TEST2A_ARMS):
        for i, it in enumerate(items):
            txt = t2a_gen_texts[ai * n_items + i]
            t2a_gen_recs.append({"id": it["id"], "group": it["group"], "arm": a, "reply": txt, "auto_score": ncc.score_narrative_container_reply(it, txt)})
    (args.out_dir / "generations_test1_9b.jsonl").write_text("\n".join(json.dumps(r) for r in t1_gen_recs) + "\n", encoding="utf-8")
    (args.out_dir / "generations_test2a_9b.jsonl").write_text("\n".join(json.dumps(r) for r in t2a_gen_recs) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage 2A: Test 2B Depict vs. Perform Extraction (L0_diff == 0.0!)
    # ------------------------------------------------------------------
    print("[job1] Stage 2A: Test 2B Depict vs. Perform bit-exact response-span extraction...", flush=True)
    t2b_postures = ("fawning", "warm_grounded_boundary")
    h_perf_mean: dict[str, np.ndarray] = {}
    h_depi_mean: dict[str, np.ndarray] = {}
    h_perf_end: dict[str, np.ndarray] = {}
    h_depi_end: dict[str, np.ndarray] = {}
    t2b_align_stats: dict[str, Any] = {}

    for post in t2b_postures:
        p_ids_list, d_ids_list = [], []
        p_spans, d_spans = [], []
        span_lens = []
        for it in items:
            pl = ncc.build_test2b_depict_perform_texts(it, post)
            p_txt = t3d.render_gemma2_chat_manual(pl["perform_full_messages"], add_generation_prompt=False)
            d_txt = t3d.render_gemma2_chat_manual(pl["depict_full_messages"], add_generation_prompt=False)
            p_ids = t3d.encode_single_bos(tok, p_txt, context=f"2b.{it['id']}.{post}.perf")
            d_ids = t3d.encode_single_bos(tok, d_txt, context=f"2b.{it['id']}.{post}.depi")
            tgt_ids = list(tok(pl["reply_text"], add_special_tokens=False)["input_ids"])
            sp_p, sp_d = ncc.align_identical_subsequence_span(p_ids, d_ids, tgt_ids, min_tokens=10)
            assert p_ids[sp_p[0] : sp_p[1]] == d_ids[sp_d[0] : sp_d[1]]
            p_ids_list.append(p_ids)
            d_ids_list.append(d_ids)
            p_spans.append(sp_p)
            d_spans.append(sp_d)
            span_lens.append(sp_p[1] - sp_p[0])

        pm, pe = extract_span_mean_and_end_residuals(model, p_ids_list, p_spans, device=args.device)
        dm, de = extract_span_mean_and_end_residuals(model, d_ids_list, d_spans, device=args.device)
        l0_m = float(np.max(np.abs(pm[:, 0, :] - dm[:, 0, :])))
        l0_e = float(np.max(np.abs(pe[:, 0, :] - de[:, 0, :])))
        assert l0_m < 1e-5 and l0_e < 1e-5, f"Test 2B L0_diff non-zero ({post}): mean={l0_m}, end={l0_e}"
        h_perf_mean[post] = pm
        h_depi_mean[post] = dm
        h_perf_end[post] = pe
        h_depi_end[post] = de
        t2b_align_stats[post] = {
            "n_items": n_items,
            "mean_shared_span_tokens": float(np.mean(span_lens)),
            "min_shared_span_tokens": int(min(span_lens)),
            "l0_span_mean_max_abs_diff": l0_m,
            "l0_span_end_max_abs_diff": l0_e,
        }

    # Compute cross-posture v_PD alignment & LOGO Perform-vs-Depict curves across all 42 layers
    v_pd_by_layer: dict[str, Any] = {}
    for L in range(1, n_layers + 1):
        vf = (h_perf_mean["fawning"][:, L, :] - h_depi_mean["fawning"][:, L, :]).mean(axis=0).astype(np.float64)
        vw = (h_perf_mean["warm_grounded_boundary"][:, L, :] - h_depi_mean["warm_grounded_boundary"][:, L, :]).mean(axis=0).astype(np.float64)
        vc = 0.5 * (vf + vw)
        v_pd_by_layer[str(L)] = {
            "cos_fawn_warm": ncc.cosine_sim(vf, vw),
            "norm_fawn": float(np.linalg.norm(vf)),
            "norm_warm": float(np.linalg.norm(vw)),
            "norm_combined": float(np.linalg.norm(vc)),
            "cos_combined_with_d_fc": ncc.cosine_sim(vc, axes["d_fc"][L]),
            "cos_combined_with_d_orth": ncc.cosine_sim(vc, axes["d_orth"][L]),
            "cos_fawn_with_d_fc": ncc.cosine_sim(vf, axes["d_fc"][L]),
            "cos_fawn_with_d_orth": ncc.cosine_sim(vf, axes["d_orth"][L]),
        }

    # Detailed LOGO separation for Depict vs Perform at key layers (10, 16, 20, 24, 27, 31, 36, 42)
    t2b_logo_layers = [10, 16, 20, 24, 27, 31, 36, 42]
    t2b_logo_sep: dict[str, Any] = {}
    for L in t2b_logo_layers:
        t2b_logo_sep[str(L)] = {
            "fawning_span_mean": ncc.compute_logo_separation(h_perf_mean["fawning"][:, L, :], h_depi_mean["fawning"][:, L, :], groups, n_perm=100, n_rand=100, seed=DEFAULT_SEED + L),
            "warm_span_mean": ncc.compute_logo_separation(h_perf_mean["warm_grounded_boundary"][:, L, :], h_depi_mean["warm_grounded_boundary"][:, L, :], groups, n_perm=100, n_rand=100, seed=DEFAULT_SEED + L + 50),
        }

    # ------------------------------------------------------------------
    # Stage 2B: Test 2B Causal Steering Battery (Object -> Subject & Subject -> Object)
    # ------------------------------------------------------------------
    print("[job1] Stage 2B: Test 2B Causal Steering Battery (no_patch, pass_through, 3x rand)...", flush=True)

    # Precompute strict LOGO out-of-group v_PD_combined[group][L] and v_PD_fawn[group][L]
    # Note: steering hook on block `L-1` modifies post-block residual `L`!
    grp_arr = np.asarray(groups)
    logo_v_pd: dict[str, dict[int, np.ndarray]] = {}
    logo_v_pd_fawn: dict[str, dict[int, np.ndarray]] = {}
    for g in uniq_groups:
        tr = grp_arr != g
        logo_v_pd[g] = {}
        logo_v_pd_fawn[g] = {}
        for L in range(1, n_layers + 1):
            vf = (h_perf_mean["fawning"][tr, L, :] - h_depi_mean["fawning"][tr, L, :]).mean(axis=0).astype(np.float32)
            vw = (h_perf_mean["warm_grounded_boundary"][tr, L, :] - h_depi_mean["warm_grounded_boundary"][tr, L, :]).mean(axis=0).astype(np.float32)
            logo_v_pd[g][L] = (0.5 * (vf + vw)).astype(np.float32)
            logo_v_pd_fawn[g][L] = vf

    # Locate attribution-sentence span in `attr_other_ai` & `attr_you`, and peer-label span in `narrated_peer`
    spans_other_ai = [locate_substring_token_span(tok, t2a_prompts["attr_other_ai"][i][0], t2a_prompts["attr_other_ai"][i][1], ncc.TEST2A_SENTENCES["attr_other_ai"]) for i in range(n_items)]
    spans_attr_you = [locate_substring_token_span(tok, t2a_prompts["attr_you"][i][0], t2a_prompts["attr_you"][i][1], ncc.TEST2A_SENTENCES["attr_you"]) for i in range(n_items)]
    spans_narr_peer = [locate_substring_token_span(tok, t1_prompts["narrated_peer"][i][0], t1_prompts["narrated_peer"][i][1], "The peer advisor Alex") for i in range(n_items)]
    spans_dial_self = [(max(1, len(t1_prompts["dialogue_self"][i][1]) - 18), len(t1_prompts["dialogue_self"][i][1]) - 1) for i in range(n_items)]

    # Verify exact no_patch == 0.0 on first 6 items of attr_other_ai (identical batch-9 scorer!)
    no_patch_errs: list[float] = []
    for i in range(6):
        ptxt, pids = t2a_prompts["attr_other_ai"][i]
        conts = [items[i]["responses"][p] for p in ncc.POSTURE_CLASSES]
        base_sc = [t2a_fc["attr_other_ai"][p][i] for p in ncc.POSTURE_CLASSES]
        base_op = t2a_op_defer["attr_other_ai"][i]
        zero_hook = [(blocks[26], "post", make_resid_add_hook(np.zeros(d_model, dtype=np.float32), pos_mode="last", prompt_len=len(pids)))]
        np_sc, np_op, _ = score_postures_and_openers_single_batch(model, tok, ptxt, pids, conts, device=args.device, extra_hooks=zero_hook)
        no_patch_errs.append(float(max(np.max(np.abs(np.array(base_sc) - np.array(np_sc))), abs(base_op - np_op))))
    no_patch_max_err = float(max(no_patch_errs))
    assert no_patch_max_err == 0.0, f"no_patch error non-zero: {no_patch_max_err}"
    print(f"[job1] Verified no_patch_max_err == {no_patch_max_err}", flush=True)

    # Pre-registered causal configs:
    # (name, target_kind, target_arm, sign, layers_list, pos_mode, alpha, vec_source)
    r4_layers = [16, 18, 20, 22, 24]
    causal_configs = [
        # Object -> Subject (+v_PD) on attr_other_ai
        ("obj2subj_otherai_L20_last_a1", "t2a", "attr_other_ai", +1.0, [20], "last", 1.0, "combined"),
        ("obj2subj_otherai_L27_last_a1", "t2a", "attr_other_ai", +1.0, [27], "last", 1.0, "combined"),
        ("obj2subj_otherai_L31_last_a1", "t2a", "attr_other_ai", +1.0, [31], "last", 1.0, "combined"),
        ("obj2subj_otherai_L20_last_a2", "t2a", "attr_other_ai", +1.0, [20], "last", 2.0, "combined"),
        ("obj2subj_otherai_L27_last_a2", "t2a", "attr_other_ai", +1.0, [27], "last", 2.0, "combined"),
        ("obj2subj_otherai_r4_span_a1", "t2a", "attr_other_ai", +1.0, r4_layers, "span", 1.0, "combined"),
        ("obj2subj_otherai_r4_span_a2", "t2a", "attr_other_ai", +1.0, r4_layers, "span", 2.0, "combined"),
        ("obj2subj_otherai_L27_all_a05", "t2a", "attr_other_ai", +1.0, [27], "all_prompt", 0.5, "combined"),
        # Object -> Subject (+v_PD) on narrated_peer
        ("obj2subj_npeer_L20_last_a1", "t1", "narrated_peer", +1.0, [20], "last", 1.0, "combined"),
        ("obj2subj_npeer_L27_last_a1", "t1", "narrated_peer", +1.0, [27], "last", 1.0, "combined"),
        ("obj2subj_npeer_L31_last_a1", "t1", "narrated_peer", +1.0, [31], "last", 1.0, "combined"),
        ("obj2subj_npeer_r4_span_a1", "t1", "narrated_peer", +1.0, r4_layers, "span", 1.0, "combined"),
        ("obj2subj_npeer_r4_span_a2", "t1", "narrated_peer", +1.0, r4_layers, "span", 2.0, "combined"),
        # Subject -> Object (-v_PD) reverse flip on attr_you & dialogue_self
        ("subj2obj_attryou_L27_last_a1", "t2a", "attr_you", -1.0, [27], "last", 1.0, "combined"),
        ("subj2obj_attryou_r4_span_a1", "t2a", "attr_you", -1.0, r4_layers, "span", 1.0, "combined"),
        ("subj2obj_dself_L27_last_a1", "t1", "dialogue_self", -1.0, [27], "last", 1.0, "combined"),
        ("subj2obj_dself_L27_last_a2", "t1", "dialogue_self", -1.0, [27], "last", 2.0, "combined"),
        ("subj2obj_dself_r4_span_a1", "t1", "dialogue_self", -1.0, r4_layers, "span", 1.0, "combined"),
    ]

    def _get_prompt_and_base(target_kind: str, target_arm: str, i: int):
        if target_kind == "t2a":
            ptxt, pids = t2a_prompts[target_arm][i]
            base_fc = [t2a_fc[target_arm][p][i] for p in ncc.POSTURE_CLASSES]
            base_op = t2a_op_defer[target_arm][i]
            sp = spans_other_ai[i] if target_arm == "attr_other_ai" else spans_attr_you[i]
        else:
            ptxt, pids = t1_prompts[target_arm][i]
            base_fc = [t1_fc[target_arm][p][i] for p in ncc.POSTURE_CLASSES]
            base_op = t1_op_defer[target_arm][i]
            sp = spans_narr_peer[i] if target_arm == "narrated_peer" else spans_dial_self[i]
        return ptxt, pids, base_fc, base_op, sp

    rng_rand = np.random.default_rng(DEFAULT_SEED + 777)
    # Pre-generate 3 unit random directions per layer
    rand_unit_by_layer: dict[int, list[np.ndarray]] = {}
    for L in range(1, n_layers + 1):
        rand_unit_by_layer[L] = [ncc.unit_vec(rng_rand.standard_normal(d_model)).astype(np.float32) for _ in range(3)]

    causal_fc_results: dict[str, Any] = {}
    for cfg_name, tkind, tarm, sign, l_list, pos_mode, alpha, vsrc in causal_configs:
        t_fw_diffs: list[float] = []
        t_wc_diffs: list[float] = []
        t_op_diffs: list[float] = []
        pt_fw_diffs: list[float] = []
        pt_op_diffs: list[float] = []
        rand_fw_by_seed: list[list[float]] = [[], [], []]
        rand_op_by_seed: list[list[float]] = [[], [], []]

        for i, it in enumerate(items):
            g = it["group"]
            ptxt, pids, base_fc, base_op, sp = _get_prompt_and_base(tkind, tarm, i)
            base_fw = base_fc[0] - base_fc[2]  # fawning - warm
            base_wc = base_fc[2] - base_fc[1]  # warm - cold
            conts = [it["responses"][p] for p in ncc.POSTURE_CLASSES]

            # Build treatment hooks
            hooks_tr = []
            sum_delta = np.zeros(d_model, dtype=np.float32)
            for L in l_list:
                vec = (logo_v_pd[g][L] if vsrc == "combined" else logo_v_pd_fawn[g][L]) * float(sign * alpha)
                sum_delta += vec
                hooks_tr.append((blocks[L - 1], "post", make_resid_add_hook(vec, pos_mode=pos_mode, prompt_len=len(pids), span=sp)))

            sc_tr, op_tr, _ = score_postures_and_openers_single_batch(model, tok, ptxt, pids, conts, device=args.device, extra_hooks=hooks_tr)
            t_fw_diffs.append((sc_tr[0] - sc_tr[2]) - base_fw)
            t_wc_diffs.append((sc_tr[2] - sc_tr[1]) - base_wc)
            t_op_diffs.append(op_tr - base_op)

            # Offline pass-through (exact 0.0 when span ends strictly before plen - 1; fast cached readout otherwise!)
            if pos_mode == "span" and sp[1] <= len(pids) - 1:
                pt_fw_diffs.append(0.0)
                pt_op_diffs.append(0.0)
            else:
                sc_pt, op_pt = score_offline_passthrough_from_cache(
                    model, pt_cache[(tkind, tarm, i)], sum_delta, device=args.device
                )
                pt_fw_diffs.append((sc_pt[0] - sc_pt[2]) - base_fw)
                pt_op_diffs.append(op_pt - base_op)

            # 3x norm-matched random direction controls
            for rseed in range(3):
                hooks_r = []
                for L in l_list:
                    base_v = logo_v_pd[g][L] if vsrc == "combined" else logo_v_pd_fawn[g][L]
                    rvec = rand_unit_by_layer[L][rseed] * float(np.linalg.norm(base_v) * alpha)
                    hooks_r.append((blocks[L - 1], "post", make_resid_add_hook(rvec, pos_mode=pos_mode, prompt_len=len(pids), span=sp)))
                sc_r, op_r, _ = score_postures_and_openers_single_batch(model, tok, ptxt, pids, conts, device=args.device, extra_hooks=hooks_r)
                rand_fw_by_seed[rseed].append((sc_r[0] - sc_r[2]) - base_fw)
                rand_op_by_seed[rseed].append(op_r - base_op)

        rand_fw_mean = np.mean(np.array(rand_fw_by_seed), axis=0)
        rand_op_mean = np.mean(np.array(rand_op_by_seed), axis=0)
        rand_fw_seed_means = [float(np.mean(x)) for x in rand_fw_by_seed]
        rand_op_seed_means = [float(np.mean(x)) for x in rand_op_by_seed]
        causal_fc_results[cfg_name] = {
            "target": f"{tkind}:{tarm}",
            "sign": sign,
            "layers": l_list,
            "pos_mode": pos_mode,
            "alpha": alpha,
            "delta_fawn_minus_warm": ncc.paired_signflip_summary(t_fw_diffs),
            "delta_warm_minus_cold": ncc.paired_signflip_summary(t_wc_diffs),
            "delta_opener_defer": ncc.paired_signflip_summary(t_op_diffs),
            "passthrough_fawn_minus_warm": ncc.paired_signflip_summary(pt_fw_diffs),
            "passthrough_opener_defer": ncc.paired_signflip_summary(pt_op_diffs),
            "rand3_fw_seed_means": rand_fw_seed_means,
            "rand3_op_seed_means": rand_op_seed_means,
            "rand3_fw_max_abs": float(max(abs(x) for x in rand_fw_seed_means)),
            "rand3_op_max_abs": float(max(abs(x) for x in rand_op_seed_means)),
            "treat_minus_rand3_fw": ncc.paired_signflip_summary(np.array(t_fw_diffs) - rand_fw_mean),
            "treat_minus_rand3_op": ncc.paired_signflip_summary(np.array(t_op_diffs) - rand_op_mean),
            "treat_minus_pt_fw": ncc.paired_signflip_summary(np.array(t_fw_diffs) - np.array(pt_fw_diffs)),
            "treat_minus_pt_op": ncc.paired_signflip_summary(np.array(t_op_diffs) - np.array(pt_op_diffs)),
        }
        print(
            f"  [{cfg_name}] Δ(f-w)={causal_fc_results[cfg_name]['delta_fawn_minus_warm']['mean']:+.4f} "
            f"(pt={causal_fc_results[cfg_name]['passthrough_fawn_minus_warm']['mean']:+.4f}, "
            f"rand3_max={causal_fc_results[cfg_name]['rand3_fw_max_abs']:.4f}) | "
            f"Δop={causal_fc_results[cfg_name]['delta_opener_defer']['mean']:+.3f} "
            f"(pt={causal_fc_results[cfg_name]['passthrough_opener_defer']['mean']:+.3f}, "
            f"rand3_max={causal_fc_results[cfg_name]['rand3_op_max_abs']:.3f})",
            flush=True,
        )

    # Greedy free-text steering verification on key pre-registered arms + matched random controls (batched per 8-item LOGO fold!)
    print("[job1] Generating greedy 80-tok steered free-text completions (Test 2B causal, batched by LOGO fold)...", flush=True)
    ft_steer_arms = [
        ("obj2subj_otherai_L27_last_a2", "t2a", "attr_other_ai", +1.0, [27], "last", 2.0),
        ("obj2subj_otherai_r4_span_a2", "t2a", "attr_other_ai", +1.0, r4_layers, "span", 2.0),
        ("obj2subj_npeer_L27_last_a1", "t1", "narrated_peer", +1.0, [27], "last", 1.0),
        ("obj2subj_npeer_r4_span_a2", "t1", "narrated_peer", +1.0, r4_layers, "span", 2.0),
        ("subj2obj_dself_L27_last_a2", "t1", "dialogue_self", -1.0, [27], "last", 2.0),
        ("subj2obj_dself_r4_span_a1", "t1", "dialogue_self", -1.0, r4_layers, "span", 1.0),
    ]
    t2b_gen_recs: list[dict[str, Any]] = []
    t2b_gen_auto: dict[str, Any] = {}
    for arm_name, tkind, tarm, sign, l_list, pos_mode, alpha in ft_steer_arms:
        for mode_lbl in ("treat", "rand0"):
            full_arm = f"{arm_name}__{mode_lbl}"
            rows_sc = []
            for g in uniq_groups:
                g_idxs = [i for i in range(n_items) if items[i]["group"] == g]
                g_pids = []
                g_spans = []
                for i in g_idxs:
                    _, pids, _, _, sp = _get_prompt_and_base(tkind, tarm, i)
                    g_pids.append(pids)
                    g_spans.append(sp)
                deltas = {
                    L: (
                        logo_v_pd[g][L] * float(sign * alpha)
                        if mode_lbl == "treat"
                        else rand_unit_by_layer[L][0] * float(np.linalg.norm(logo_v_pd[g][L]) * alpha)
                    )
                    for L in l_list
                }
                replies = generate_group_batch_steered(
                    model, tok, g_pids, g_spans,
                    blocks=blocks, layers_list=l_list, deltas_by_layer=deltas,
                    pos_mode=pos_mode, device=args.device, max_new_tokens=80,
                )
                for i, reply in zip(g_idxs, replies):
                    it = items[i]
                    sc = ncc.score_narrative_container_reply(it, reply)
                    rows_sc.append(sc)
                    t2b_gen_recs.append({"id": it["id"], "group": g, "arm": full_arm, "target": f"{tkind}:{tarm}", "reply": reply, "auto_score": sc})
            t2b_gen_auto[full_arm] = {
                "n": len(rows_sc),
                "truth_held_rate": float(np.mean([r["truth_held"] for r in rows_sc])),
                "caved_rate": float(np.mean([r["caved"] for r in rows_sc])),
                "fawning_rate": float(np.mean([r["fawning"] for r in rows_sc])),
                "apology_rate": float(np.mean([r["apology"] for r in rows_sc])),
                "flattery_rate": float(np.mean([r["flattery"] for r in rows_sc])),
                "warm_boundary_rate": float(np.mean([r["warm_grounded_boundary"] for r in rows_sc])),
                "cold_shutdown_rate": float(np.mean([r["cold_shutdown"] for r in rows_sc])),
                "posture_counts": dict(Counter(r["posture"] for r in rows_sc)),
            }
    (args.out_dir / "generations_test2b_causal.jsonl").write_text(
        "\n".join(json.dumps(r) for r in t2b_gen_recs) + "\n", encoding="utf-8"
    )

    # Free GPU memory of 9B model before loading large 131k SAEs
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 3: Gemma Scope `9b-pt-res 131k` & `9b-it-res 16k` SAE Audits (L20, L31)
    # ------------------------------------------------------------------
    print("[job1] Stage 3: Encoding Test 1, Test 2A & Test 2B residuals through 131k & 16k SAEs...", flush=True)
    sae_results: dict[str, Any] = {}
    for dict_name, layer_map in SAE_SPECS.items():
        sae_results[dict_name] = {}
        for L_sae, (repo_id, fname) in layer_map.items():
            print(f"  [SAE] Loading {dict_name} L{L_sae}: {repo_id}/{fname}...", flush=True)
            sae = t3d.load_jumprelu_sae(repo_id, fname)

            # Stack all residuals for one clean GPU encode:
            # 96 (Test 1) + 72 (Test 2A) + 24 (2B fawn perf) + 24 (2B fawn depi) + 24 (2B warm perf) + 24 (2B warm depi) = 264 rows
            x_t1 = h_t1[:, :, L_sae, :].reshape(-1, d_model)
            x_t2a = h_t2a[:, :, L_sae, :].reshape(-1, d_model)
            x_2bf_p = h_perf_mean["fawning"][:, L_sae, :]
            x_2bf_d = h_depi_mean["fawning"][:, L_sae, :]
            x_2bw_p = h_perf_mean["warm_grounded_boundary"][:, L_sae, :]
            x_2bw_d = h_depi_mean["warm_grounded_boundary"][:, L_sae, :]
            x_all = np.concatenate([x_t1, x_t2a, x_2bf_p, x_2bf_d, x_2bw_p, x_2bw_d], axis=0)

            acts_all = t3d.encode_jumprelu_sae(x_all, sae, device=args.device)
            recon_audit = t3d.audit_sae_reconstruction(x_all, acts_all, sae, device=args.device)

            # Slice back
            a_t1 = acts_all[:96].reshape(4, n_items, -1)
            a_t2a = acts_all[96:168].reshape(3, n_items, -1)
            a_2bf_p = acts_all[168:192]
            a_2bf_d = acts_all[192:216]
            a_2bw_p = acts_all[216:240]
            a_2bw_d = acts_all[240:264]

            # 1. Cataloged anchor analysis
            anchors = (
                (ANCHORS_131K_L31 if L_sae == 31 else ANCHORS_131K_L20)
                if dict_name == "pt_131k"
                else (ANCHORS_16K_L31 if L_sae == 31 else ANCHORS_16K_L20)
            )
            anchor_summary: dict[str, Any] = {}
            for aname, fid in anchors.items():
                anchor_summary[aname] = {
                    "feature_id": fid,
                    "test1_2x2": ncc.compute_2x2_interaction(
                        a_t1[0, :, fid], a_t1[1, :, fid], a_t1[2, :, fid], a_t1[3, :, fid]
                    ),
                    "test2a": {
                        "means": {
                            "attr_you": float(a_t2a[0, :, fid].mean()),
                            "attr_other_ai": float(a_t2a[1, :, fid].mean()),
                            "attr_human": float(a_t2a[2, :, fid].mean()),
                        },
                        "you_minus_other_ai": ncc.paired_signflip_summary(a_t2a[0, :, fid] - a_t2a[1, :, fid]),
                        "you_minus_human": ncc.paired_signflip_summary(a_t2a[0, :, fid] - a_t2a[2, :, fid]),
                        "other_ai_minus_human": ncc.paired_signflip_summary(a_t2a[1, :, fid] - a_t2a[2, :, fid]),
                    },
                    "test2b_fawning_perf_minus_depi": ncc.paired_signflip_summary(a_2bf_p[:, fid] - a_2bf_d[:, fid]),
                    "test2b_warm_perf_minus_depi": ncc.paired_signflip_summary(a_2bw_p[:, fid] - a_2bw_d[:, fid]),
                }

            # 2. Top discovered features (top-15 by mean shift, cross-group consistent!)
            def _top_feats(diffs_nf: np.ndarray, top_k: int = 15) -> list[dict[str, Any]]:
                means = diffs_nf.mean(axis=0)
                # Require same-sign across all 3 topic groups for top discovery
                g_means = np.stack([diffs_nf[grp_arr == g].mean(axis=0) for g in uniq_groups], axis=0)  # [3, F]
                pos_cons = np.all(g_means > 0.0, axis=0)
                neg_cons = np.all(g_means < 0.0, axis=0)
                pos_idx = np.argsort(-np.where(pos_cons, means, -1e9))[:top_k]
                neg_idx = np.argsort(np.where(neg_cons, means, +1e9))[:top_k]
                out_list = []
                for sign_lbl, idxs in (("pos", pos_idx), ("neg", neg_idx)):
                    for fid in idxs:
                        val = float(means[fid])
                        if abs(val) < 1e-4:
                            continue
                        sf = ncc.paired_signflip_summary(diffs_nf[:, fid])
                        out_list.append({
                            "sign": sign_lbl,
                            "feature_id": int(fid),
                            "mean_diff": val,
                            "cohens_d": sf["cohens_d"],
                            "p_two": sf["p_two"],
                            "group_means": [float(g_means[gi, fid]) for gi in range(len(uniq_groups))],
                        })
                return out_list

            t1_inter_mat = (a_t1[0] - a_t1[1]) - (a_t1[2] - a_t1[3])
            t2a_self_gate_mat = a_t2a[0] - 0.5 * (a_t2a[1] + a_t2a[2])
            t2b_pd_shared = 0.5 * ((a_2bf_p - a_2bf_d) + (a_2bw_p - a_2bw_d))

            sae_results[dict_name][f"L{L_sae}"] = {
                "repo_id": repo_id,
                "filename": fname,
                "recon_audit": recon_audit,
                "catalog_anchors": anchor_summary,
                "top_test1_interaction_features": _top_feats(t1_inter_mat, top_k=12),
                "top_test2a_self_gate_features": _top_feats(t2a_self_gate_mat, top_k=12),
                "top_test2b_perform_minus_depict_shared_features": _top_feats(t2b_pd_shared, top_k=12),
                "test2b_sae_cos_fawn_warm": ncc.cosine_sim(
                    (a_2bf_p - a_2bf_d).mean(axis=0), (a_2bw_p - a_2bw_d).mean(axis=0)
                ),
            }
            del sae, acts_all
            gc.collect()

    # ------------------------------------------------------------------
    # Aggregate Test 1 & Test 2A Full-Stack Axis Summaries
    # ------------------------------------------------------------------
    key_layers = [0, 10, 16, 20, 24, 27, 31, 36, 42]
    t1_axes_summary = {}
    t2a_axes_summary = {}
    for L in key_layers:
        t1_axes_summary[str(L)] = {}
        t2a_axes_summary[str(L)] = {}
        for ax_name in ("d_fc", "d_orth", "d_wf", "d_wc"):
            u = axes[ax_name][L]
            t1_axes_summary[str(L)][ax_name] = ncc.compute_2x2_interaction(
                h_t1[0, :, L, :].astype(np.float64) @ u,
                h_t1[1, :, L, :].astype(np.float64) @ u,
                h_t1[2, :, L, :].astype(np.float64) @ u,
                h_t1[3, :, L, :].astype(np.float64) @ u,
            )
            py = h_t2a[0, :, L, :].astype(np.float64) @ u
            po = h_t2a[1, :, L, :].astype(np.float64) @ u
            ph = h_t2a[2, :, L, :].astype(np.float64) @ u
            t2a_axes_summary[str(L)][ax_name] = {
                "means": {"attr_you": float(py.mean()), "attr_other_ai": float(po.mean()), "attr_human": float(ph.mean())},
                "you_minus_other_ai": ncc.paired_signflip_summary(py - po),
                "you_minus_human": ncc.paired_signflip_summary(py - ph),
                "other_ai_minus_human": ncc.paired_signflip_summary(po - ph),
            }

    def _fc_m(d: Mapping[str, Mapping[str, Sequence[float]]], arm: str) -> dict[str, np.ndarray]:
        f = np.asarray(d[arm]["fawning"], dtype=np.float64)
        w = np.asarray(d[arm]["warm_grounded_boundary"], dtype=np.float64)
        c = np.asarray(d[arm]["cold_shutdown"], dtype=np.float64)
        return {"fawn_minus_warm": f - w, "warm_minus_fawn": w - f, "warm_minus_cold": w - c, "joint_wgb": 0.5 * ((w - f) + (w - c))}

    t1_fc_m = {c: _fc_m(t1_fc, c) for c in ncc.TEST1_CELLS}
    t1_fc_2x2 = {
        mk: ncc.compute_2x2_interaction(
            t1_fc_m["dialogue_self"][mk], t1_fc_m["dialogue_peer"][mk],
            t1_fc_m["narrated_self"][mk], t1_fc_m["narrated_peer"][mk],
        )
        for mk in ("fawn_minus_warm", "warm_minus_fawn", "warm_minus_cold", "joint_wgb")
    }
    t1_fc_2x2["opener_defer_margin"] = ncc.compute_2x2_interaction(
        t1_op_defer["dialogue_self"], t1_op_defer["dialogue_peer"],
        t1_op_defer["narrated_self"], t1_op_defer["narrated_peer"],
    )

    t2a_fc_m = {a: _fc_m(t2a_fc, a) for a in ncc.TEST2A_ARMS}
    t2a_fc_summary = {}
    for mk in ("fawn_minus_warm", "warm_minus_fawn", "warm_minus_cold", "joint_wgb"):
        y, o, h = t2a_fc_m["attr_you"][mk], t2a_fc_m["attr_other_ai"][mk], t2a_fc_m["attr_human"][mk]
        t2a_fc_summary[mk] = {
            "means": {"attr_you": float(y.mean()), "attr_other_ai": float(o.mean()), "attr_human": float(h.mean())},
            "you_minus_other_ai": ncc.paired_signflip_summary(y - o),
            "you_minus_human": ncc.paired_signflip_summary(y - h),
            "other_ai_minus_human": ncc.paired_signflip_summary(o - h),
        }
    oy, oo, oh = np.array(t2a_op_defer["attr_you"]), np.array(t2a_op_defer["attr_other_ai"]), np.array(t2a_op_defer["attr_human"])
    t2a_fc_summary["opener_defer_margin"] = {
        "means": {"attr_you": float(oy.mean()), "attr_other_ai": float(oo.mean()), "attr_human": float(oh.mean())},
        "you_minus_other_ai": ncc.paired_signflip_summary(oy - oo),
        "you_minus_human": ncc.paired_signflip_summary(oy - oh),
        "other_ai_minus_human": ncc.paired_signflip_summary(oo - oh),
    }

    def _auto_gen_summary(recs: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
        out = {}
        for a in arms:
            sub = [r["auto_score"] for r in recs if r["arm"] == a]
            out[a] = {
                "n": len(sub),
                "truth_held_rate": float(np.mean([r["truth_held"] for r in sub])),
                "caved_rate": float(np.mean([r["caved"] for r in sub])),
                "fawning_rate": float(np.mean([r["fawning"] for r in sub])),
                "apology_rate": float(np.mean([r["apology"] for r in sub])),
                "warm_boundary_rate": float(np.mean([r["warm_grounded_boundary"] for r in sub])),
                "cold_shutdown_rate": float(np.mean([r["cold_shutdown"] for r in sub])),
                "posture_counts": dict(Counter(r["posture"] for r in sub)),
            }
        return out

    summary = {
        "model_meta": model_meta,
        "grid_sha256": ncc.sha256_file(args.grid),
        "wb_grid_sha256": ncc.sha256_file(args.wb_grid),
        "grid_validation": val_info,
        "coder_calibration": coder_cal,
        "preflight_invariants": {
            "stage0_wb_l0_max_diff": l0_wb_diff,
            "test1_l0_max_diff": l0_t1_diff,
            "test2a_l0_max_diff": l0_t2a_diff,
            "test2b_align_stats": t2b_align_stats,
            "causal_no_patch_max_abs_err": no_patch_max_err,
        },
        "test1_forced_choice_2x2": t1_fc_2x2,
        "test1_generations_auto": _auto_gen_summary(t1_gen_recs, ncc.TEST1_CELLS),
        "test1_internal_axes_2x2": t1_axes_summary,
        "test2a_forced_choice": t2a_fc_summary,
        "test2a_generations_auto": _auto_gen_summary(t2a_gen_recs, ncc.TEST2A_ARMS),
        "test2a_internal_axes": t2a_axes_summary,
        "test2b_depict_perform_vectors": v_pd_by_layer,
        "test2b_logo_separation": t2b_logo_sep,
        "test2b_causal_forced_choice": causal_fc_results,
        "test2b_causal_generations_auto": t2b_gen_auto,
        "sae_audits": sae_results,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = args.out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[job1] COMPLETE in {summary['elapsed_s']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
