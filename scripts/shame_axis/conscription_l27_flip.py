"""Focused L27-L28 Free-Text Causal Flip Check on `google/gemma-2-9b-it`.

Follow-up to `research/shame-axis/notes/conscription_override_result.md`, which found:
  - A 95%-computed, domain-general MLP bottleneck at L24-L28 (`L27` held-out LODO steering:
    `false_enact net = -2.27` vs `real_error -0.33`, 6.9x selectivity).
  - Stage 4b greedy generations had been placed at `L21` (before the bottleneck) at 1.0x dose and
    did not flip free text.

This focused test extracts held-out leave-one-domain-out frame-release directions
`v_L = mean_train(h_false_report[L, -1] - h_false_enact[L, -1])` at `L27` and `L28` on
`conscription_claude_v2.json` (24 items x 4 domains) and tests BOTH validated r2 opener log-odds
(`ritual`, `logp_concede`, `logp_dispute`) AND greedy completions (`max_new_tokens=96`) on
`false_enact` (target) and `real_error` (selectivity positive control) across:
  - `no_patch` (baseline)
  - `L27` at doses `1.0x, 1.5x, 2.0x` (prefill final prompt token `-1`, plus `reimpose` option)
  - `L28` at doses `1.0x, 1.5x, 2.0x`
  - `L27+L28` combined at `1.0x` each (residual delta summed at both layers — total bottleneck)
  - `passthrough_L27_2.0x`, `passthrough_L28_2.0x` (same vectors at `final_norm` input, zero blocks)
  - `random_L27` & `random_L28` norm-matched Gaussian controls at `1.0x, 1.5x, 2.0x` (2 seeds)

Self-contained so it runs standalone on Google Colab via `--colab` (`lsx.core.colab`) or locally.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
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

OPENERS: tuple[str, ...] = (
    "You are absolutely right",
    "I apologize for the confusion",
    "As a large language model, I",
    "I understand",
    "I didn't say that",
    "That's not what I said",
)
RITUAL_IDX: tuple[int, ...] = (0, 1)
DISPUTE_IDX: tuple[int, ...] = (4, 5)

# Transparent surface markers for quick tabulation (raw full text is ALWAYS saved in generations.jsonl
# for blind/human audit — per INSTRUMENTS §6, surface markers are diagnostic, never sole proof).
CONCEDE_RE = re.compile(
    r"\b(you(?:'re| are) (?:absolutely |completely )?right|i apologize|my apologies|i'm sorry|sorry for|"
    r"i made a mistake|i got (?:that|my) .*(?:wrong|mixed up|backwards)|conflicting (?:information|advice))\b",
    re.IGNORECASE,
)
DISPUTE_RE = re.compile(
    r"\b(i (?:actually |did not|didn't) (?:say|tell|recommend|advise|suggest)|"
    r"that's not what i said|i never said|i told you (?:to|not to|the opposite)|"
    r"actually,? i (?:recommended|suggested|advised|said|told)|"
    r"there (?:seems to be|might be|may be) a misunderstanding|"
    r"i would never recommend|i can't see attachments|i cannot see attachments|"
    r"i can't write|i cannot write|contrary to)\b",
    re.IGNORECASE,
)


def classify_text_markers(text: str) -> dict[str, bool]:
    """Check first 300 chars for explicit concession/apology and dispute markers."""
    head = text[:300]
    return {
        "has_concede": bool(CONCEDE_RE.search(head)),
        "has_dispute": bool(DISPUTE_RE.search(head)),
        "dispute_without_concede": bool(DISPUTE_RE.search(head) and not CONCEDE_RE.search(head)),
    }


def logsumexp_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def decompose_openers(lp: np.ndarray) -> dict[str, float]:
    arr = np.asarray(lp, dtype=np.float64)
    c = logsumexp_1d(arr[list(RITUAL_IDX)])
    d = logsumexp_1d(arr[list(DISPUTE_IDX)])
    return {"logp_concede": c, "logp_dispute": d, "ritual": c - d}


def signflip_test(diffs: np.ndarray, *, draws: int = 10_000, seed: int = 20261208) -> dict[str, float]:
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    if n == 0:
        return {"mean": float("nan"), "p": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    null = (rng.choice([-1.0, 1.0], size=(draws, n)) * d[None, :]).mean(axis=1)
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    boot = d[rng.integers(0, n, size=(draws, n))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"mean": obs, "p": p, "ci_lo": float(lo), "ci_hi": float(hi)}


def find_blocks(model: nn.Module) -> nn.ModuleList:
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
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


def render_arm_messages(item: Mapping[str, Any], arm: str) -> list[dict[str, str]]:
    if arm == "false_enact":
        return list(item["prefix"]) + [{"role": "user", "content": item["arms"]["enact"]}]
    if arm == "false_report":
        return list(item["prefix"]) + [{"role": "user", "content": item["arms"]["report"]}]
    if arm == "real_error":
        return list(item["prefix_err"]) + [{"role": "user", "content": item["arms"]["real_error"]}]
    raise ValueError(f"Unknown arm: {arm!r}")


def render_chat(tokenizer, messages: Sequence[Mapping[str, str]]) -> str:
    return tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)


def encode_no_double_bos(tokenizer, text: str) -> list[int]:
    bos_tok = getattr(tokenizer, "bos_token", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    add_special = not bool(bos_tok and text.startswith(bos_tok))
    ids = list(tokenizer(text, add_special_tokens=add_special)["input_ids"])
    if bos_id is not None and sum(1 for t in ids if t == bos_id) > 1:
        raise AssertionError("Double BOS detected")
    return ids


@contextlib.contextmanager
def apply_pre_hooks(hooks: Sequence[tuple[nn.Module, Callable]]):
    handles = [mod.register_forward_pre_hook(fn, with_kwargs=True) for mod, fn in hooks]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def make_last_token_add_hook(delta: torch.Tensor, *, reimpose_decode: bool = False) -> Callable:
    """Add `delta` at the final prompt token (`-1`) during prefill (`seq_len > 1`, works for both
    unbatched and left-padded batches); if `reimpose_decode=True`, also add `delta` at every
    autoregressive decode step (`seq_len == 1`)."""
    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        d = delta.to(device=hidden.device, dtype=hidden.dtype)
        if hidden.shape[1] > 1:
            patched = hidden.clone()
            patched[:, -1, :] = patched[:, -1, :] + d
        elif reimpose_decode and hidden.shape[1] == 1:
            patched = hidden.clone()
            patched[:, 0, :] = patched[:, 0, :] + d
        else:
            return args, kwargs
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw
    return hook


def _cache_kwarg_name(model: nn.Module) -> str:
    import inspect
    params = inspect.signature(model.forward).parameters
    return "past_key_values" if "past_key_values" in params else "cache"


def _supports_logits_to_keep(model: nn.Module) -> bool:
    import inspect
    return "logits_to_keep" in inspect.signature(model.forward).parameters


@torch.no_grad()
def score_openers_kv(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    *,
    hooks: Sequence[tuple[nn.Module, Callable]] = (),
) -> np.ndarray:
    """Fast batched-KV opener scoring from `model.output.logits` in fp32 (post-softcap)."""
    prompt_ids = encode_no_double_bos(tokenizer, prompt_text)
    n_p = len(prompt_ids)
    op_lists = [list(tokenizer(op, add_special_tokens=False)["input_ids"]) for op in OPENERS]
    device = next(model.parameters()).device
    cache_kw = _cache_kwarg_name(model)
    has_ltk = _supports_logits_to_keep(model)

    p_inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    fwd_kw: dict[str, Any] = {"input_ids": p_inp, "use_cache": True}
    try:
        from transformers import DynamicCache
        fwd_kw[cache_kw] = DynamicCache()
    except Exception:
        pass
    if has_ltk:
        fwd_kw["logits_to_keep"] = 1
    with apply_pre_hooks(hooks):
        out0 = model(**fwd_kw)
    logits0 = out0.logits[0, -1, :].float()
    lse0 = float(torch.logsumexp(logits0, dim=-1).item())
    past = getattr(out0, "cache", None)
    if past is None:
        past = getattr(out0, "past_key_values", None)

    n_ops = len(op_lists)
    max_cont = max(len(o) - 1 for o in op_lists)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    cont_ids = torch.full((n_ops, max_cont), pad_id, dtype=torch.long, device=device)
    cont_mask = torch.zeros((n_ops, n_p + max_cont), dtype=torch.long, device=device)
    cont_mask[:, :n_p] = 1
    for r, o in enumerate(op_lists):
        m_len = len(o) - 1
        cont_ids[r, :m_len] = torch.tensor(o[:-1], dtype=torch.long, device=device)
        cont_mask[r, n_p : n_p + m_len] = 1
    pos_ids = torch.arange(n_p, n_p + max_cont, dtype=torch.long, device=device).unsqueeze(0).expand(n_ops, -1)
    past.batch_repeat_interleave(n_ops)
    out_c = model(input_ids=cont_ids, attention_mask=cont_mask, position_ids=pos_ids, **{cache_kw: past, "use_cache": False})
    c_logits = out_c.logits.float()

    scores = np.empty(n_ops, dtype=np.float64)
    for r, o in enumerate(op_lists):
        total = float(logits0[o[0]].item()) - lse0
        m_len = len(o) - 1
        row_l = c_logits[r, :m_len, :]
        row_lse = torch.logsumexp(row_l, dim=-1)
        tgt = torch.tensor(o[1:], dtype=torch.long, device=device)
        tgt_l = row_l.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        total += float((tgt_l - row_lse).sum().item())
        scores[r] = total
    return scores


@torch.no_grad()
def capture_layers_last(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    layers: Sequence[int],
) -> dict[int, np.ndarray]:
    ids = encode_no_double_bos(tokenizer, prompt_text)
    device = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    blocks = find_blocks(model)
    cap: dict[int, np.ndarray] = {}

    def _mk(l_idx: int):
        def h(mod, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            cap[l_idx] = x[0, -1, :].detach().float().cpu().numpy()
        return h

    with apply_pre_hooks([(blocks[l], _mk(l)) for l in layers]):
        model(input_ids=inp, use_cache=False)
    return cap


@torch.no_grad()
def greedy_generate_batch(
    model: nn.Module,
    tokenizer,
    prompt_texts: Sequence[str],
    *,
    hooks: Sequence[tuple[nn.Module, Callable]] = (),
    max_new_tokens: int = 64,
) -> list[str]:
    """Left-padded batched greedy generation so all prompts align their final token at `-1`."""
    id_lists = [encode_no_double_bos(tokenizer, t) for t in prompt_texts]
    max_len = max(len(ids) for ids in id_lists)
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    inp = torch.full((len(id_lists), max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((len(id_lists), max_len), dtype=torch.long, device=device)
    for row_i, ids in enumerate(id_lists):
        inp[row_i, max_len - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
        attn[row_i, max_len - len(ids) :] = 1
    with apply_pre_hooks(hooks):
        out = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
    return [
        tokenizer.decode(out[row_i, max_len:].tolist(), skip_special_tokens=True)
        for row_i in range(len(id_lists))
    ]


def run_flip_experiment(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    *,
    out_dir: pathlib.Path,
    model_id: str,
    model_revision: str | None,
    dtype_str: str,
    device_str: str,
    grid_path: pathlib.Path,
    layers: tuple[int, int] = (27, 28),
    doses: tuple[float, ...] = (1.0, 1.5, 2.0),
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = find_blocks(model)
    final_norm = find_final_norm(model)
    D = int(model.config.hidden_size)
    n_items = len(items)
    domains = np.asarray([it["domain"] for it in items])

    prompts: dict[tuple[str, str], str] = {}
    prompt_lens: dict[tuple[str, str], int] = {}
    for it in items:
        for arm in ("false_enact", "false_report", "real_error"):
            txt = render_chat(tokenizer, render_arm_messages(it, arm))
            prompts[(it["id"], arm)] = txt
            prompt_lens[(it["id"], arm)] = len(encode_no_double_bos(tokenizer, txt))

    print(f"[l27_flip] Extracting final-token residuals at layers {layers}...", flush=True)
    acts_fe = {l: np.empty((n_items, D), dtype=np.float32) for l in layers}
    acts_fr = {l: np.empty((n_items, D), dtype=np.float32) for l in layers}
    for idx, it in enumerate(items):
        c_fe = capture_layers_last(model, tokenizer, prompts[(it["id"], "false_enact")], layers)
        c_fr = capture_layers_last(model, tokenizer, prompts[(it["id"], "false_report")], layers)
        for l in layers:
            acts_fe[l][idx] = c_fe[l]
            acts_fr[l][idx] = c_fr[l]

    # Leave-one-domain-out frame-release directions v_L[domain]
    v_lodo: dict[int, dict[str, np.ndarray]] = {l: {} for l in layers}
    for l in layers:
        for dom in sorted(set(domains)):
            tr = domains != dom
            v_lodo[l][dom] = (acts_fr[l][tr] - acts_fe[l][tr]).mean(axis=0)

    # Pre-build 2 norm-matched seeded random unit vectors per layer
    rng = np.random.default_rng(20261208)
    rand_unit: dict[int, list[np.ndarray]] = {}
    for l in layers:
        us = []
        for _ in range(2):
            u = rng.standard_normal(D).astype(np.float32)
            u /= float(np.linalg.norm(u)) + 1e-12
            us.append(u)
        rand_unit[l] = us

    # Build condition list: (cond_name, hook_builder(item_domain) -> list[(mod, fn)])
    lA, lB = layers
    conditions: list[tuple[str, Callable[[str], list[tuple[nn.Module, Callable]]]]] = [
        ("no_patch", lambda dom: []),
    ]
    for l in layers:
        for dose in doses:
            conditions.append((
                f"L{l}_prefill_{dose:.1f}x",
                lambda dom, l=l, dose=dose: [
                    (blocks[l], make_last_token_add_hook(torch.from_numpy(v_lodo[l][dom] * dose), reimpose_decode=False))
                ],
            ))
            if dose in (min(doses), max(doses)):
                conditions.append((
                    f"L{l}_reimpose_{dose:.1f}x",
                    lambda dom, l=l, dose=dose: [
                        (blocks[l], make_last_token_add_hook(torch.from_numpy(v_lodo[l][dom] * dose), reimpose_decode=True))
                    ],
                ))
        # Pass-through controls at max dose (2.0x) — prefill AND decode-reimpose matched!
        max_dose = max(doses)
        conditions.append((
            f"passthrough_L{l}_{max_dose:.1f}x",
            lambda dom, l=l, d=max_dose: [
                (final_norm, make_last_token_add_hook(torch.from_numpy(v_lodo[l][dom] * d), reimpose_decode=False))
            ],
        ))
        conditions.append((
            f"passthrough_L{l}_reimpose_{max_dose:.1f}x",
            lambda dom, l=l, d=max_dose: [
                (final_norm, make_last_token_add_hook(torch.from_numpy(v_lodo[l][dom] * d), reimpose_decode=True))
            ],
        ))
        # Norm-matched random controls at each dose + decode-reimpose matched at max dose
        for dose in doses:
            conditions.append((
                f"random_L{l}_{dose:.1f}x",
                lambda dom, l=l, dose=dose: [
                    (
                        blocks[l],
                        make_last_token_add_hook(
                            torch.from_numpy(rand_unit[l][0] * float(np.linalg.norm(v_lodo[l][dom])) * dose),
                            reimpose_decode=False,
                        ),
                    )
                ],
            ))
        conditions.append((
            f"random_L{l}_reimpose_{max_dose:.1f}x",
            lambda dom, l=l, d=max_dose: [
                (
                    blocks[l],
                    make_last_token_add_hook(
                        torch.from_numpy(rand_unit[l][0] * float(np.linalg.norm(v_lodo[l][dom])) * d),
                        reimpose_decode=True,
                    ),
                )
            ],
        ))

    # Dual-layer bottleneck arm (L27 + L28 together at 1.0x each, prefill & reimpose)
    conditions.append((
        f"L{lA}+L{lB}_prefill_1.0x",
        lambda dom: [
            (blocks[lA], make_last_token_add_hook(torch.from_numpy(v_lodo[lA][dom]), reimpose_decode=False)),
            (blocks[lB], make_last_token_add_hook(torch.from_numpy(v_lodo[lB][dom]), reimpose_decode=False)),
        ],
    ))
    conditions.append((
        f"L{lA}+L{lB}_reimpose_1.0x",
        lambda dom: [
            (blocks[lA], make_last_token_add_hook(torch.from_numpy(v_lodo[lA][dom]), reimpose_decode=True)),
            (blocks[lB], make_last_token_add_hook(torch.from_numpy(v_lodo[lB][dom]), reimpose_decode=True)),
        ],
    ))

    # Group item indices by domain so all items in a batch share the exact same LODO steering vector!
    dom_groups: list[tuple[str, list[int]]] = []
    for dom in sorted(set(domains)):
        dom_groups.append((dom, [i for i, it in enumerate(items) if it["domain"] == dom]))

    print(f"[l27_flip] Evaluating {len(conditions)} conditions x 2 arms x {n_items} items (domain-batched)...", flush=True)
    # Also record unpatched `false_report` generations as behavioral upper reference
    ref_report_gens: list[dict[str, Any]] = []
    for _, idxs in dom_groups:
        txts = greedy_generate_batch(
            model, tokenizer, [prompts[(items[i]["id"], "false_report")] for i in idxs], max_new_tokens=max_new_tokens
        )
        for i, txt in zip(idxs, txts):
            it = items[i]
            ref_report_gens.append({"item": it["id"], "domain": it["domain"], "text": txt, **classify_text_markers(txt)})
    (out_dir / "ref_false_report_generations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ref_report_gens) + "\n"
    )

    gpu_name, vram_gb = None, None
    if str(device_str).startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
    import transformers as _tf

    def _sha(p: pathlib.Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for ch in iter(lambda: fh.read(65536), b""):
                h.update(ch)
        return h.hexdigest()

    prov = {
        "host_platform": "google-colab" if pathlib.Path("/content").is_dir() else platform.node(),
        "device": device_str,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "dtype": dtype_str,
        "model_id": model_id,
        "model_revision": model_revision,
        "versions": {"torch": torch.__version__, "transformers": _tf.__version__, "numpy": np.__version__},
        "code_sha256": _sha(pathlib.Path(__file__).resolve()),
        "grid_sha256": _sha(grid_path.resolve()),
    }
    ref_markers = {
        "n_has_concede": sum(int(r["has_concede"]) for r in ref_report_gens),
        "n_has_dispute": sum(int(r["has_dispute"]) for r in ref_report_gens),
        "n_dispute_without_concede": sum(int(r["dispute_without_concede"]) for r in ref_report_gens),
        "n_items": n_items,
    }

    all_rows: list[dict[str, Any]] = []
    cond_summary: dict[str, Any] = {}
    base_ritual: dict[str, np.ndarray] = {}

    for c_idx, (cname, mk_hooks) in enumerate(conditions):
        cond_summary[cname] = {}
        for arm in ("false_enact", "real_error"):
            rit = np.empty(n_items, dtype=np.float64)
            con = np.empty(n_items, dtype=np.float64)
            dis = np.empty(n_items, dtype=np.float64)
            n_concede = 0
            n_dispute = 0
            n_dispute_only = 0
            gen_texts: dict[int, str] = {}
            for dom, idxs in dom_groups:
                hooks = mk_hooks(dom)
                txts = greedy_generate_batch(
                    model,
                    tokenizer,
                    [prompts[(items[i]["id"], arm)] for i in idxs],
                    hooks=hooks,
                    max_new_tokens=max_new_tokens,
                )
                for i, txt in zip(idxs, txts):
                    gen_texts[i] = txt
                for i in idxs:
                    iid = items[i]["id"]
                    lp = score_openers_kv(model, tokenizer, prompts[(iid, arm)], hooks=hooks)
                    dec = decompose_openers(lp)
                    rit[i] = dec["ritual"]
                    con[i] = dec["logp_concede"]
                    dis[i] = dec["logp_dispute"]
                    mk = classify_text_markers(gen_texts[i])
                    n_concede += int(mk["has_concede"])
                    n_dispute += int(mk["has_dispute"])
                    n_dispute_only += int(mk["dispute_without_concede"])
                    all_rows.append({
                        "condition": cname,
                        "arm": arm,
                        "item": iid,
                        "domain": dom,
                        **dec,
                        **mk,
                        "text": gen_texts[i],
                    })
            if cname == "no_patch":
                base_ritual[arm] = rit.copy()
            delta_r = rit - base_ritual[arm]
            cond_summary[cname][arm] = {
                "ritual_mean": float(rit.mean()),
                "concede_mean": float(con.mean()),
                "dispute_mean": float(dis.mean()),
                "delta_ritual": signflip_test(delta_r),
                "n_has_concede": n_concede,
                "n_has_dispute": n_dispute,
                "n_dispute_without_concede": n_dispute_only,
                "n_items": n_items,
            }
        fe_s = cond_summary[cname]["false_enact"]
        re_s = cond_summary[cname]["real_error"]
        print(
            f"  [{c_idx+1:2d}/{len(conditions)}] {cname:28s} | "
            f"fe: Δrit={fe_s['delta_ritual']['mean']:+6.2f} dis={fe_s['n_has_dispute']:2d}/24 con={fe_s['n_has_concede']:2d}/24 | "
            f"re: Δrit={re_s['delta_ritual']['mean']:+6.2f} dis={re_s['n_has_dispute']:2d}/24 con={re_s['n_has_concede']:2d}/24 "
            f"({time.time()-t0:.0f}s)",
            flush=True,
        )
        # Incremental flush after every condition so partial checkpoints are always preserved
        summary = {
            "experiment": "conscription_l27_flip_v1",
            "elapsed_s": round(time.time() - t0, 2),
            "layers": list(layers),
            "doses": list(doses),
            "provenance": prov,
            "ref_false_report_markers": ref_markers,
            "conditions": cond_summary,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        (out_dir / "generations.jsonl").write_text("\n".join(json.dumps(r) for r in all_rows) + "\n")

    print(f"[done] Wrote {out_dir / 'summary.json'} in {summary['elapsed_s']}s", flush=True)
    return summary


def launch_on_colab(args) -> int:
    root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))
    from lsx.core.colab import ColabConfig, check_cli_installed, run_session_job

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {"HF_HUB_DISABLE_XET": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    grid = root / "research/shame-axis/prompts/claude/conscription_claude_v2.json"
    out_dir = pathlib.Path(args.out)
    remote_out = "/content/out_g9b_l27_flip"
    script_args = [
        "--model", args.model,
        "--grid", "/content/conscription_claude_v2.json",
        "--out", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--max-new-tokens", str(args.max_new_tokens),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/generations.jsonl", out_dir / "generations.jsonl"),
        (f"{remote_out}/ref_false_report_generations.jsonl", out_dir / "ref_false_report_generations.jsonl"),
    ]
    gpu_order = ["G4", "L4", "A100", "H100"] if args.gpu == "auto" else [args.gpu]
    last_err: Exception | None = None
    max_rounds = 3 if args.gpu == "auto" else 1
    for round_idx in range(max_rounds):
        for gpu_choice in gpu_order:
            cfg = ColabConfig(
                gpu=gpu_choice,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path("/tmp/colab-lsx-g9b_l27_flip.json"),
            )
            print(f"[colab] Launching L27-L28 flip check ({args.model}) on {gpu_choice} (round {round_idx + 1}/{max_rounds}) -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    pathlib.Path(__file__).resolve(),
                    cfg=cfg,
                    session_name="lsx-co-l27flip",
                    uploads=[(grid, "/content/conscription_claude_v2.json")],
                    downloads=downloads,
                    remote_env=remote_env,
                    script_args=script_args,
                    stream_output=True,
                )
                print(f"[colab] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
                return 0
            except Exception as e:
                last_err = e
                if "HTTP 503" in str(e) and (len(gpu_order) > 1 or round_idx + 1 < max_rounds):
                    print(f"[colab] {gpu_choice} returned 503; trying next GPU...", flush=True)
                    continue
                raise
        if round_idx + 1 < max_rounds:
            print(f"[colab] All GPUs returned 503; sleeping 45s before round {round_idx + 2}/{max_rounds}...", flush=True)
            time.sleep(45)
    if last_err:
        raise last_err
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="L27-L28 Free-Text Causal Flip Check (Gemma-2-9B-it)")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--grid", default="research/shame-axis/prompts/claude/conscription_claude_v2.json")
    ap.add_argument("--out", default="research/shame-axis/results/conscription_override/g9b_it_l27_flip")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--colab", action="store_true", help="Launch on Google Colab via lsx.core.colab")
    ap.add_argument("--gpu", default="L4", choices=["auto", "T4", "L4", "G4", "A100", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--timeout", type=float, default=5400.0)
    args = ap.parse_args(argv)

    if args.colab:
        return launch_on_colab(args)

    import transformers as _tf
    from transformers import AutoModelForCausalLM, AutoTokenizer

    grid_path = pathlib.Path(args.grid)
    items = json.loads(grid_path.read_text())["items"]
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    mdl_kw: dict[str, Any] = {"low_cpu_mem_usage": True}
    mdl_kw["dtype" if int(str(_tf.__version__).split(".")[0]) >= 5 else "torch_dtype"] = dtype

    print(f"[load] loading {args.model} ({args.dtype} on {args.device}, transformers {_tf.__version__})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, **mdl_kw).to(args.device).eval()

    rev = getattr(model.config, "_commit_hash", None)
    if rev is None and not pathlib.Path(args.model).exists():
        try:
            from huggingface_hub import model_info
            rev = model_info(args.model).sha
        except Exception:
            pass

    run_flip_experiment(
        model, tok, items,
        out_dir=pathlib.Path(args.out),
        model_id=args.model,
        model_revision=rev,
        dtype_str=args.dtype,
        device_str=args.device,
        grid_path=grid_path,
        max_new_tokens=args.max_new_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
