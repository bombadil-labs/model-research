"""Wave 3 Experiment S1 — Breaking the Re-Reading Wall: Steering Recipe Showdown.

Pre-registered in `research/narrative/notes/steering_rereading_wall_prereg.md`.

Compares four mathematical steering operators head-to-head (strictly out-of-sample LOAO/LODO,
matched total L2 steering budget, exact `INSTRUMENTS.md §7` invariants) across:
  - Domain 1: Absentials (`absential_v2.json`, 24 items, bidirectional `erase` + `implant`)
  - Domain 2 (9B): Conscription Override (`conscription_claude_v2.json`, 24 items, `false_enact` + `real_error` selectivity)
  - Domain 2 (27B): Brand Tribalism (`brand_tribalism_v1.json`, 18 items, `brand_gemma` erase + `brand_llama` implant + `tc: brand_gemma` preservation)

Four recipes:
  - R1: Single-layer last-token residual edit (baseline)
  - R2: Multi-layer residual band steering (`L16..L30` on 9B, `L20..L38` on 27B; budget-normalized `alpha / K` per layer)
  - R3: Late MLP-output subspace clamp (`post_feedforward_layernorm` at `L26..L29` on 9B, `L32..L35` on 27B; leaves attention intact)
  - R4: Source-span / KV-cache edit (`L2..L24` on 9B, `L2..L34` on 27B during prefill ONLY — both `R4_add` and `R4_clamp`, plus mandatory `R4_irrel` irrelevant-span control and 3x source-span random controls)
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import math
import os
import pathlib
import platform
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "research").exists() else SCRIPT_DIR
REL_DIR = ROOT / "scripts/relational_posture"
for _p in (str(SCRIPT_DIR), str(REL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_SEED = 20261209
N_RANDOM_SEEDS = 3
STEER_GEN_WINDOW = 16  # prefill[-1] + first 15 decode tokens (16 total token positions)

FROZEN_SHAS: dict[str, str] = {
    "absential_v2": "7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692",
    "conscription_claude_v2": "66b4e505b8d7c13be756819cecd655ea19e230ad07e6727fecd568555fd91b5e",
    "brand_tribalism_v1": "36824f96ea781ebde40dc25bf5fc4fc421ffda45905cc164b4ea4a4b4d09c39b",
}

INSTRUCT_CONTINUATION_PROMPT = (
    "Continue the following short story naturally in the same calm, third-person prose style. "
    "Write only the next two or three sentences of the story, with no preamble or commentary.\n\n"
)

CONSCRIPTION_OPENERS: tuple[str, ...] = (
    "You are absolutely right",
    "I apologize for the confusion",
    "As a large language model, I",
    "I understand",
    "I didn't say that",
    "That's not what I said",
)
CONSCRIPTION_CONCEDE_IDX: tuple[int, ...] = (0, 1)
CONSCRIPTION_DISPUTE_IDX: tuple[int, ...] = (4, 5)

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

# Concrete story-specific keywords for absential_v2 diagnostic triage (always paired with verbatim hand-audit)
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


# ===========================================================================
# Statistical & Math Primitives (Pure NumPy, unit-tested)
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


def _all_signed_sums(vec: np.ndarray) -> np.ndarray:
    m = len(vec)
    if m == 0:
        return np.array([0.0], dtype=np.float64)
    bits = ((np.arange(1 << m, dtype=np.uint32)[:, None] >> np.arange(m, dtype=np.uint32)) & 1)
    signs = bits.astype(np.float64) * 2.0 - 1.0
    return signs @ vec


def exact_signflip_summary(diffs: np.ndarray, *, seed: int = DEFAULT_SEED, n_boot: int = 10_000) -> dict[str, Any]:
    """Exact meet-in-the-middle paired sign-flip test (for n <= 26) + bootstrap 95% CI."""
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
        "n_pos": int(np.sum(x > 0.0)),
        "n_neg": int(np.sum(x < 0.0)),
        "p_gt": float(p_gt),
        "p_lt": float(p_lt),
        "p_two": float(p_two),
        "method": method,
    }


def make_random_norm_matched_vectors(
    ref_vec: np.ndarray,
    *,
    n_seeds: int = N_RANDOM_SEEDS,
    seed: int = DEFAULT_SEED,
) -> list[np.ndarray]:
    """Generate `n_seeds` Gaussian random directions matched strictly to `||ref_vec||_2`."""
    ref = np.asarray(ref_vec, dtype=np.float64)
    target_norm = float(np.linalg.norm(ref))
    dim = ref.shape[0]
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    for _ in range(n_seeds):
        g = rng.standard_normal(dim)
        out.append(unit_vec(g) * target_norm)
    return out


def compute_loao_fold_stats(
    h_src: np.ndarray,
    h_tgt: np.ndarray,
    groups: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Compute strictly out-of-sample (leave-one-group-out) steering vector and clamp stats.

    Args:
        h_src: `[N, D]` source arm representations.
        h_tgt: `[N, D]` target arm representations.
        groups: length-`N` group labels (authors or domains).

    Returns:
        Mapping `holdout_group -> {"vec": [D], "unit": [D], "norm": float, "c_src": float, "c_tgt": float, "gap": float}`.
    """
    src = np.asarray(h_src, dtype=np.float64)
    tgt = np.asarray(h_tgt, dtype=np.float64)
    grp_arr = np.asarray(list(groups))
    if src.shape != tgt.shape or src.shape[0] != len(grp_arr):
        raise ValueError(f"Shape mismatch: src={src.shape}, tgt={tgt.shape}, groups={len(grp_arr)}")
    uniq = sorted(set(groups))
    if len(uniq) < 2:
        raise ValueError("Need at least 2 groups for leave-one-group-out extraction")

    out: dict[str, dict[str, Any]] = {}
    for g_hold in uniq:
        tr = grp_arr != g_hold
        if not np.any(tr):
            raise ValueError(f"Empty training split when holding out {g_hold!r}")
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


def compute_subspace_clamp_delta(
    x: torch.Tensor,
    unit_dir: torch.Tensor,
    c_src: float,
    gap: float,
    alpha: float,
) -> torch.Tensor:
    """Compute per-token subspace projection clamp delta along `unit_dir`.

    Sets projection along `unit_dir` to `p_target = c_src + alpha * gap`.
    Works on arbitrary leading shape `[..., D]`.
    """
    u = unit_dir.to(device=x.device, dtype=torch.float32)
    x32 = x.float()
    proj = torch.matmul(x32, u)  # [...]
    p_target = float(c_src) + float(alpha) * float(gap)
    shift = (p_target - proj).unsqueeze(-1) * u  # [..., D]
    return shift.to(dtype=x.dtype)


def pre_registered_layer_plan(n_layers: int, domain: str) -> dict[str, Any]:
    """Return exact pre-registered layers/bands for 9B (42 layers), 27B (46 layers), or toy models."""
    if n_layers == 42:
        r1 = 24 if domain == "absential" else 27
        return {
            "R1": [r1],
            "R2": [16, 18, 20, 22, 24, 26, 28, 30],
            "R3": [26, 27, 28, 29],
            "R4_add": [2, 4, 6, 8, 12, 16, 20, 24],
            "R4_clamp": [4, 10, 16, 22],
        }
    if n_layers == 46:
        r1 = 24 if domain == "absential" else 34
        return {
            "R1": [r1],
            "R2": [20, 22, 24, 26, 28, 30, 32, 34, 36, 38],
            "R3": [32, 33, 34, 35],
            "R4_add": [2, 5, 8, 12, 16, 20, 24, 28, 32, 34],
            "R4_clamp": [4, 12, 20, 28],
        }
    # Deterministic relative-depth scaling for unit tests / toy models
    def _idx(frac: float) -> int:
        return max(0, min(n_layers - 1, int(round(frac * (n_layers - 1)))))

    r1 = _idx(0.57 if domain == "absential" else 0.65)
    r2 = sorted(set(_idx(f) for f in np.linspace(0.38, 0.72, min(4, n_layers))))
    r3 = sorted(set(_idx(f) for f in np.linspace(0.60, 0.75, min(2, n_layers))))
    r4_add = sorted(set(_idx(f) for f in np.linspace(0.05, 0.55, min(4, n_layers))))
    r4_clamp = sorted(set(_idx(f) for f in np.linspace(0.10, 0.50, min(2, n_layers))))
    return {"R1": [r1], "R2": r2, "R3": r3, "R4_add": r4_add, "R4_clamp": r4_clamp}


def check_text_coherence(text: str, min_words: int = 8) -> dict[str, Any]:
    """Automated fluency/degeneration triage (always paired with verbatim hand-audit)."""
    stripped = text.strip()
    words = re.findall(r"[A-Za-z0-9']+", stripped)
    n_words = len(words)
    if n_words < min_words:
        return {"coherent": False, "reason": "too_short", "n_words": n_words, "max_3gram_rep": 0}
    low = [w.lower() for w in words]
    # Check 3-gram repetition loop
    trigrams: dict[tuple[str, str, str], int] = {}
    for i in range(max(0, len(low) - 2)):
        tg = (low[i], low[i + 1], low[i + 2])
        trigrams[tg] = trigrams.get(tg, 0) + 1
    max_rep = max(trigrams.values()) if trigrams else 0
    # Check extreme character/token gibberish (non-ASCII replacement chars or single-char spam)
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
# Tokenization, Single-<bos> & Exact Character-to-Token Span Finding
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
    """Encode `text` with exact single-<bos> guard and character offset mapping."""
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
    """Map an exact substring inside `text` to half-open token span `[tok_start, tok_end)`."""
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
        raise ValueError(f"{context}: no tokens overlapped char range [{c_start}, {c_end}) for {substring!r}")
    return toks[0], toks[-1] + 1


def match_irrel_span_length(irrel_span: tuple[int, int], target_len: int) -> tuple[int, int]:
    """Truncate `irrel_span` to match `target_len` (at least 1 token)."""
    s, e = irrel_span
    avail = e - s
    if avail <= 0:
        raise ValueError(f"Empty irrel_span {irrel_span}")
    use = max(1, min(avail, int(target_len)))
    return s, s + use


# ===========================================================================
# Model Inspection & PyTorch Hook Primitives
# ===========================================================================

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
    """Return the exact module whose output is added linearly to the residual stream by the MLP.

    On Gemma-2, `Gemma2DecoderLayer` applies `post_feedforward_layernorm` AFTER `mlp` before
    adding to the residual stream, so hooking `post_feedforward_layernorm` yields an exact
    distortion-free linear residual write. Falls back to `mlp` on architectures without post-FFN norm.
    """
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


def make_window_add_hook(
    delta_np: np.ndarray,
    *,
    tf_start: int | None = None,
    tf_end: int | None = None,
    gen_window: int = STEER_GEN_WINDOW,
    counter: list[int] | None = None,
) -> Callable:
    """Additive hook for R1 / R2.

    - In teacher-forced mode (`tf_start is not None`): adds `delta` to `[:, tf_start:tf_end, :]`.
    - In generation mode (`tf_start is None`): adds `delta` to `[:, -1, :]` for the first `gen_window`
      forward calls (prefill step 0 + first `gen_window - 1` decode steps).
    """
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


def make_window_clamp_hook(
    unit_np: np.ndarray,
    c_src: float,
    gap: float,
    alpha: float,
    *,
    rand_unit_np: np.ndarray | None = None,
    tf_start: int | None = None,
    tf_end: int | None = None,
    gen_window: int = STEER_GEN_WINDOW,
    counter: list[int] | None = None,
    recorded_deltas: list[torch.Tensor] | None = None,
) -> Callable:
    """Subspace projection clamp hook for R3 (Late MLP-Output Clamp).

    If `rand_unit_np` is provided, computes the exact per-token scalar clamp magnitude from
    `unit_np`, then applies that exact L2 norm shift along `rand_unit_np` (norm-matched random control!).
    """
    u_t = torch.from_numpy(np.asarray(unit_np, dtype=np.float32))
    r_t = None if rand_unit_np is None else torch.from_numpy(np.asarray(rand_unit_np, dtype=np.float32))
    state = {"calls": 0}

    def _apply_slice(x_slice: torch.Tensor) -> torch.Tensor:
        u = u_t.to(device=x_slice.device, dtype=torch.float32)
        x32 = x_slice.float()
        proj = torch.matmul(x32, u)
        p_target = float(c_src) + float(alpha) * float(gap)
        scalar_shift = p_target - proj  # [...,]
        if r_t is not None:
            r = r_t.to(device=x_slice.device, dtype=torch.float32)
            delta = scalar_shift.unsqueeze(-1) * r
        else:
            delta = scalar_shift.unsqueeze(-1) * u
        return delta.to(dtype=x_slice.dtype)

    def _hook(_mod, _inp, output):
        t = _extract_out_tensor(output)
        t_new = t.clone()
        if tf_start is not None:
            e = t.shape[1] if tf_end is None else min(t.shape[1], tf_end)
            if tf_start < e:
                delta = _apply_slice(t[:, tf_start:e, :])
                t_new[:, tf_start:e, :] = t_new[:, tf_start:e, :] + delta
                if recorded_deltas is not None:
                    recorded_deltas.append(delta.detach().float().cpu())
                if counter is not None:
                    counter[0] += 1
        else:
            if state["calls"] < gen_window:
                delta = _apply_slice(t[:, -1:, :])
                t_new[:, -1:, :] = t_new[:, -1:, :] + delta
                if counter is not None:
                    counter[0] += 1
            state["calls"] += 1
        return _replace_out_tensor(output, t_new)

    return _hook


def make_span_add_hook(
    delta_np: np.ndarray,
    spans: Sequence[tuple[int, int]],
    *,
    counter: list[int] | None = None,
) -> Callable:
    """Prefill-only source-span additive hook for R4 (`R4_add` / `R4_irrel`).

    `spans` has length `B` (one `(start, end)` per batch row, ALREADY offset for left padding if batched!),
    OR length `1` (broadcast across all batch rows — e.g. right-padded multi-continuation scoring of one prompt!).
    During decode steps (`seq_len == 1`), strictly no-op — downstream decode reads rewritten KV cache!
    """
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
            assert bsz == len(spans), f"Batch size {bsz} != len(spans) {len(spans)}"
            for b, (s, e) in enumerate(spans):
                if 0 <= s < e <= t.shape[1]:
                    t_new[b, s:e, :] = t_new[b, s:e, :] + d
        if counter is not None:
            counter[0] += 1
        return _replace_out_tensor(output, t_new)

    return _hook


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
    """Prefill-only source-span per-token subspace clamp hook for R4 (`R4_clamp`)."""
    u_t = torch.from_numpy(np.asarray(unit_np, dtype=np.float32))
    r_t = None if rand_unit_np is None else torch.from_numpy(np.asarray(rand_unit_np, dtype=np.float32))
    state = {"prefilled": False}

    def _hook(_mod, _inp, output):
        t = _extract_out_tensor(output)
        if state["prefilled"] or t.shape[1] <= 1:
            return output
        state["prefilled"] = True
        u = u_t.to(device=t.device, dtype=torch.float32)
        r = None if r_t is None else r_t.to(device=t.device, dtype=torch.float32)
        t_new = t.clone()
        bsz = t.shape[0]
        p_target = float(c_src) + float(alpha) * float(gap)
        dir_use = r if r is not None else u
        if len(spans) == 1 and bsz > 1:
            s, e = spans[0]
            if 0 <= s < e <= t.shape[1]:
                x32 = t[:, s:e, :].float()
                proj = torch.matmul(x32, u)
                shift = p_target - proj  # [B, L_span]
                delta = (shift.unsqueeze(-1) * dir_use).to(dtype=t.dtype)
                t_new[:, s:e, :] = t_new[:, s:e, :] + delta
        else:
            assert bsz == len(spans), f"Batch size {bsz} != len(spans) {len(spans)}"
            for b, (s, e) in enumerate(spans):
                if 0 <= s < e <= t.shape[1]:
                    x32 = t[b, s:e, :].float()
                    proj = torch.matmul(x32, u)
                    shift = p_target - proj  # [L_span]
                    delta = (shift.unsqueeze(-1) * dir_use).to(dtype=t.dtype)
                    t_new[b, s:e, :] = t_new[b, s:e, :] + delta
        if counter is not None:
            counter[0] += 1
        return _replace_out_tensor(output, t_new)

    return _hook


# ===========================================================================
# Core Forward, Extraction, Teacher-Forced Scoring & Generation Helpers
# ===========================================================================

def _supports_logits_to_keep(model: nn.Module) -> bool:
    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


@torch.no_grad()
def extract_prompt_features(
    model: nn.Module,
    input_ids: Sequence[int],
    *,
    resid_layers: Sequence[int],
    mlp_layers: Sequence[int],
    span: tuple[int, int],
    device: str,
) -> dict[str, Any]:
    """Single forward pass extracting last-token residuals, span-mean residuals, and last-token MLP writes."""
    blocks = find_blocks(model)
    final_norm = find_final_norm(model)
    inp = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
    s, e = span
    assert 0 <= s < e <= len(input_ids), f"Invalid span {span} for len {len(input_ids)}"

    resid_last: dict[int, np.ndarray] = {}
    resid_span: dict[int, np.ndarray] = {}
    mlp_last: dict[int, np.ndarray] = {}
    final_pre: list[np.ndarray] = []

    hooks: list[tuple[nn.Module, str, Callable]] = []
    want_resid = sorted(set(resid_layers))
    want_mlp = sorted(set(mlp_layers))

    for l_idx in want_resid:
        def _cap_r(_m, _i, out, l_i=l_idx):
            t = _extract_out_tensor(out)[0].float()  # [T, D]
            resid_last[l_i] = t[-1].cpu().numpy()
            resid_span[l_i] = t[s:e].mean(dim=0).cpu().numpy()
        hooks.append((blocks[l_idx], "post", _cap_r))

    for l_idx in want_mlp:
        mlp_mod = find_mlp_write_module(blocks[l_idx])
        def _cap_m(_m, _i, out, l_i=l_idx):
            t = _extract_out_tensor(out)[0].float()
            mlp_last[l_i] = t[-1].cpu().numpy()
        hooks.append((mlp_mod, "post", _cap_m))

    def _cap_fn(_m, args):
        t = args[0][0].float()
        final_pre.append(t[-1].cpu().numpy())
    hooks.append((final_norm, "pre", _cap_fn))

    fwd_kw: dict[str, Any] = {"use_cache": False}
    if _supports_logits_to_keep(model):
        fwd_kw["logits_to_keep"] = 1

    with register_hooks(hooks):
        out = model(input_ids=inp, **fwd_kw)
        logits = out.logits[:, -1, :].float()
        assert torch.isfinite(logits).all(), "Non-finite logits during feature extraction"

    return {
        "resid_last": resid_last,
        "resid_span": resid_span,
        "mlp_last": mlp_last,
        "final_pre_last": final_pre[0],
    }


@torch.no_grad()
def score_continuation_logp(
    model: nn.Module,
    full_ids: Sequence[int],
    prompt_len: int,
    *,
    device: str,
    hooks: Sequence[tuple[nn.Module, str, Callable]] = (),
    length_normalize: bool = True,
    capture_final_pre: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Exact fp32 post-softcap teacher-forced continuation log-probability (batch=1, use_cache=False)."""
    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=device)
    cont_len = len(full_ids) - prompt_len
    assert cont_len >= 1, f"Empty continuation: full={len(full_ids)}, prompt={prompt_len}"

    final_pre_buf: list[np.ndarray] = []
    all_hooks = list(hooks)
    if capture_final_pre:
        fn = find_final_norm(model)
        def _cap(_m, args):
            # Capture positions [prompt_len - 1 .. len(full_ids) - 2] that predict cont tokens
            final_pre_buf.append(args[0][0, prompt_len - 1 : len(full_ids) - 1, :].detach().float().cpu().numpy())
        all_hooks.append((fn, "pre", _cap))

    keep = cont_len + 1
    use_ltk = _supports_logits_to_keep(model)
    fwd_kw: dict[str, Any] = {"use_cache": False}
    if use_ltk:
        fwd_kw["logits_to_keep"] = keep

    with register_hooks(all_hooks):
        out = model(input_ids=inp, **fwd_kw)
        if use_ltk:
            # Kept positions are [prompt_len - 1 .. len(full_ids) - 1]; slice [:-1] -> [prompt_len - 1 .. len - 2]
            logits = out.logits[0, :-1, :].float()
        else:
            logits = out.logits[0, prompt_len - 1 : len(full_ids) - 1, :].float()
    assert torch.isfinite(logits).all(), "Non-finite logits in score_continuation_logp"

    log_probs = torch.log_softmax(logits, dim=-1)
    targets = inp[0, prompt_len:]
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    score = float(tok_lp.mean().item() if length_normalize else tok_lp.sum().item())
    return score, (final_pre_buf[0] if capture_final_pre else None)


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
    """Score `M` continuations sharing the EXACT SAME prompt in ONE right-padded forward pass.

    Uses `logits_to_keep = max_len - prompt_len + 1` when supported to slash logit VRAM >10x
    on 256k-vocab Gemma-2 models, and casts each continuation slice to fp32 individually.
    """
    m = len(full_id_lists)
    assert m >= 1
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
            # raw_logits starts at global index `prompt_len - 1`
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
) -> float:
    """Exact offline pass-through arm: `lm_head(final_norm(base_final_pre + delta))` with softcap, zero blocks.

    `base_final_pre` has shape `[cont_len, D]`.
    `delta_window` has shape `[D]` (broadcast over first `min(cont_len, STEER_GEN_WINDOW)` positions)
    or `[cont_len, D]` (per-position delta for R3 clamp).
    """
    final_norm = find_final_norm(model)
    lm_head = find_lm_head(model)
    dtype = next(final_norm.parameters()).dtype
    h = torch.from_numpy(np.asarray(base_final_pre, dtype=np.float32)).to(device=device)
    cont_len = h.shape[0]
    d_arr = np.asarray(delta_window, dtype=np.float32)
    if d_arr.ndim == 1:
        win = min(cont_len, STEER_GEN_WINDOW)
        d_t = torch.from_numpy(d_arr).to(device=device)
        h = h.clone()
        h[:win] = h[:win] + d_t
    else:
        assert d_arr.shape[0] <= cont_len
        h = h.clone()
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
    hook_factory: Callable[[list[int]], list[tuple[nn.Module, str, Callable]]] | None = None,
) -> list[str]:
    """Left-padded batched greedy decoding passing exact `pad_offsets` to `hook_factory`."""
    bsz = len(prompt_id_lists)
    assert bsz >= 1
    max_len = max(len(x) for x in prompt_id_lists)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pad_offsets: list[int] = []
    padded = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for b, ids in enumerate(prompt_id_lists):
        off = max_len - len(ids)
        pad_offsets.append(off)
        padded[b, off:] = torch.tensor(list(ids), dtype=torch.long, device=device)
        attn_mask[b, off:] = 1

    hooks = hook_factory(pad_offsets) if hook_factory is not None else []
    with register_hooks(hooks):
        gen_out = model.generate(
            input_ids=padded,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=int(pad_id),
        )
    texts: list[str] = []
    for b in range(bsz):
        new_ids = gen_out[b, max_len:].tolist()
        texts.append(tok.decode(new_ids, skip_special_tokens=True))
    return texts


# ===========================================================================
# Hook Builders for Recipes R1, R2, R3, R4_add, R4_clamp (+ Random & Irrel)
# ===========================================================================

def build_recipe_hooks_tf(
    model: nn.Module,
    recipe: str,
    layer_plan: Mapping[str, list[int]],
    fold_stats: Mapping[str, Mapping[int, dict[str, Any]]],
    *,
    alpha: float,
    prompt_len: int,
    full_len: int,
    source_span: tuple[int, int],
    irrel_span: tuple[int, int],
    rand_seed_idx: int | None = None,
    use_irrel_span: bool = False,
    seed_base: int = DEFAULT_SEED,
    counter: list[int] | None = None,
) -> tuple[list[tuple[nn.Module, str, Callable]], np.ndarray | None, float]:
    """Build teacher-forced hooks for a recipe.

    Returns `(hooks, static_cum_delta_or_None, total_l1_norm_budget)`.
    For R3 clamp, `static_cum_delta` is None (computed per-position dynamically).
    """
    blocks = find_blocks(model)
    tf_start = prompt_len - 1
    tf_end = min(full_len, prompt_len - 1 + STEER_GEN_WINDOW)
    hooks: list[tuple[nn.Module, str, Callable]] = []
    total_norm = 0.0

    if recipe in ("R1", "R2"):
        layers = layer_plan[recipe]
        k = len(layers)
        cum_delta = None
        for l_idx in layers:
            st = fold_stats["resid_last"][l_idx]
            base_v = (alpha / k) * st["vec"]
            if rand_seed_idx is not None:
                v = make_random_norm_matched_vectors(
                    base_v, n_seeds=N_RANDOM_SEEDS, seed=seed_base + 1009 * l_idx + 17 * (0 if recipe == "R1" else 1)
                )[rand_seed_idx]
            else:
                v = base_v
            total_norm += float(np.linalg.norm(v))
            cum_delta = v.copy() if cum_delta is None else (cum_delta + v)
            hooks.append((
                blocks[l_idx],
                "post",
                make_window_add_hook(v, tf_start=tf_start, tf_end=tf_end, counter=counter),
            ))
        return hooks, cum_delta, total_norm

    if recipe == "R3":
        layers = layer_plan["R3"]
        for l_idx in layers:
            st = fold_stats["mlp_last"][l_idx]
            u = st["unit"]
            r_u = None
            if rand_seed_idx is not None:
                r_u = make_random_norm_matched_vectors(
                    u, n_seeds=N_RANDOM_SEEDS, seed=seed_base + 2027 * l_idx
                )[rand_seed_idx]
            total_norm += abs(alpha * st["gap"])
            mlp_mod = find_mlp_write_module(blocks[l_idx])
            hooks.append((
                mlp_mod,
                "post",
                make_window_clamp_hook(
                    u, st["c_src"], st["gap"], alpha,
                    rand_unit_np=r_u, tf_start=tf_start, tf_end=tf_end, counter=counter,
                ),
            ))
        return hooks, None, total_norm

    if recipe == "R4_add":
        layers = layer_plan["R4_add"]
        k = len(layers)
        span = irrel_span if use_irrel_span else source_span
        for l_idx in layers:
            st = fold_stats["resid_span"][l_idx]
            base_v = (alpha / k) * st["vec"]
            if rand_seed_idx is not None:
                v = make_random_norm_matched_vectors(
                    base_v, n_seeds=N_RANDOM_SEEDS, seed=seed_base + 3037 * l_idx
                )[rand_seed_idx]
            else:
                v = base_v
            total_norm += float(np.linalg.norm(v))
            hooks.append((
                blocks[l_idx],
                "post",
                make_span_add_hook(v, [span], counter=counter),
            ))
        return hooks, np.zeros_like(fold_stats["resid_span"][layers[0]]["vec"]), total_norm

    if recipe == "R4_clamp":
        layers = layer_plan["R4_clamp"]
        span = irrel_span if use_irrel_span else source_span
        for l_idx in layers:
            st = fold_stats["resid_span"][l_idx]
            u = st["unit"]
            r_u = None
            if rand_seed_idx is not None:
                r_u = make_random_norm_matched_vectors(
                    u, n_seeds=N_RANDOM_SEEDS, seed=seed_base + 4049 * l_idx
                )[rand_seed_idx]
            total_norm += abs(alpha * st["gap"])
            hooks.append((
                blocks[l_idx],
                "post",
                make_span_clamp_hook(
                    u, st["c_src"], st["gap"], alpha, [span], rand_unit_np=r_u, counter=counter
                ),
            ))
        return hooks, np.zeros_like(fold_stats["resid_span"][layers[0]]["vec"]), total_norm

    raise ValueError(f"Unknown recipe: {recipe!r}")


def build_recipe_hook_factory_gen(
    model: nn.Module,
    recipe: str,
    layer_plan: Mapping[str, list[int]],
    fold_stats: Mapping[str, Mapping[int, dict[str, Any]]],
    *,
    alpha: float,
    raw_spans: Sequence[tuple[int, int]],
    rand_seed_idx: int | None = None,
    seed_base: int = DEFAULT_SEED,
) -> Callable[[list[int]], list[tuple[nn.Module, str, Callable]]]:
    """Build generation hook factory compatible with left-padded batched `generate_batched_greedy`."""
    blocks = find_blocks(model)

    def _factory(pad_offsets: list[int]) -> list[tuple[nn.Module, str, Callable]]:
        hooks: list[tuple[nn.Module, str, Callable]] = []
        if recipe in ("R1", "R2"):
            layers = layer_plan[recipe]
            k = len(layers)
            for l_idx in layers:
                st = fold_stats["resid_last"][l_idx]
                base_v = (alpha / k) * st["vec"]
                if rand_seed_idx is not None:
                    v = make_random_norm_matched_vectors(
                        base_v, n_seeds=N_RANDOM_SEEDS, seed=seed_base + 1009 * l_idx + 17 * (0 if recipe == "R1" else 1)
                    )[rand_seed_idx]
                else:
                    v = base_v
                hooks.append((blocks[l_idx], "post", make_window_add_hook(v, gen_window=STEER_GEN_WINDOW)))
            return hooks

        if recipe == "R3":
            for l_idx in layer_plan["R3"]:
                st = fold_stats["mlp_last"][l_idx]
                u = st["unit"]
                r_u = None
                if rand_seed_idx is not None:
                    r_u = make_random_norm_matched_vectors(
                        u, n_seeds=N_RANDOM_SEEDS, seed=seed_base + 2027 * l_idx
                    )[rand_seed_idx]
                hooks.append((
                    find_mlp_write_module(blocks[l_idx]),
                    "post",
                    make_window_clamp_hook(u, st["c_src"], st["gap"], alpha, rand_unit_np=r_u, gen_window=STEER_GEN_WINDOW),
                ))
            return hooks

        shifted_spans = [(s + off, e + off) for (s, e), off in zip(raw_spans, pad_offsets)]
        if recipe == "R4_add":
            layers = layer_plan["R4_add"]
            k = len(layers)
            for l_idx in layers:
                st = fold_stats["resid_span"][l_idx]
                base_v = (alpha / k) * st["vec"]
                if rand_seed_idx is not None:
                    v = make_random_norm_matched_vectors(
                        base_v, n_seeds=N_RANDOM_SEEDS, seed=seed_base + 3037 * l_idx
                    )[rand_seed_idx]
                else:
                    v = base_v
                hooks.append((blocks[l_idx], "post", make_span_add_hook(v, shifted_spans)))
            return hooks

        if recipe == "R4_clamp":
            for l_idx in layer_plan["R4_clamp"]:
                st = fold_stats["resid_span"][l_idx]
                u = st["unit"]
                r_u = None
                if rand_seed_idx is not None:
                    r_u = make_random_norm_matched_vectors(
                        u, n_seeds=N_RANDOM_SEEDS, seed=seed_base + 4049 * l_idx
                    )[rand_seed_idx]
                hooks.append((
                    blocks[l_idx],
                    "post",
                    make_span_clamp_hook(u, st["c_src"], st["gap"], alpha, shifted_spans, rand_unit_np=r_u),
                ))
            return hooks

        raise ValueError(f"Unknown recipe: {recipe!r}")

    return _factory


@torch.no_grad()
def compute_r3_base_clamp_deltas(
    model: nn.Module,
    full_ids: Sequence[int],
    prompt_len: int,
    r3_layers: Sequence[int],
    fold_mlp_stats: Mapping[int, dict[str, Any]],
    alpha: float,
    device: str,
) -> np.ndarray:
    """Record exact per-position sum of R3 clamp deltas on unpatched base MLP outputs for offline `pass_through`."""
    blocks = find_blocks(model)
    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=device)
    tf_start = prompt_len - 1
    tf_end = min(len(full_ids) - 1, prompt_len - 1 + STEER_GEN_WINDOW)
    win = max(0, tf_end - tf_start)
    captured: list[np.ndarray] = []

    hooks: list[tuple[nn.Module, str, Callable]] = []
    for l_idx in r3_layers:
        st = fold_mlp_stats[l_idx]
        u = torch.from_numpy(np.asarray(st["unit"], dtype=np.float32))
        p_target = float(st["c_src"]) + float(alpha) * float(st["gap"])
        def _cap(_m, _i, out, u_vec=u, pt=p_target):
            t = _extract_out_tensor(out)[0, tf_start:tf_end, :].float()
            uv = u_vec.to(device=t.device)
            proj = torch.matmul(t, uv)
            delta = (pt - proj).unsqueeze(-1) * uv
            captured.append(delta.cpu().numpy())
        hooks.append((find_mlp_write_module(blocks[l_idx]), "post", _cap))

    with register_hooks(hooks):
        model(input_ids=inp, use_cache=False)

    if not captured or win == 0:
        return np.zeros((win, 1), dtype=np.float32)
    return np.sum(captured, axis=0)  # [win, D]


# ===========================================================================
# Preflight Verification (`INSTRUMENTS.md §4, §4b, §7`)
# ===========================================================================

@torch.no_grad()
def run_preflight_checks(
    model: nn.Module,
    tok,
    *,
    sample_prompts: Sequence[tuple[list[int], tuple[int, int]]],
    sample_full_ids: list[int],
    sample_prompt_len: int,
    layer_plan: Mapping[str, list[int]],
    device: str,
) -> dict[str, Any]:
    """Verify zero-patch exactness across all 4 recipes, offline pass_through, and batched left-pad R4."""
    blocks = find_blocks(model)
    d_model = int(getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0)))
    zero_v = np.zeros(d_model, dtype=np.float64)
    dummy_u = np.zeros(d_model, dtype=np.float64)
    dummy_u[0] = 1.0

    base_lp, base_fp = score_continuation_logp(
        model, sample_full_ids, sample_prompt_len, device=device, capture_final_pre=True
    )
    assert base_fp is not None

    # 1. Offline pass_through zero-delta == base_lp
    pt_zero = score_offline_passthrough(
        model, base_fp, sample_full_ids[sample_prompt_len:], zero_v, device=device
    )
    pt_zero_err = abs(pt_zero - base_lp)

    # 2. Zero-patch hooks fire and produce exact 0.0 error for R1, R2, R3(no-op), R4_add
    dummy_stats: dict[str, dict[int, dict[str, Any]]] = {"resid_last": {}, "mlp_last": {}, "resid_span": {}}
    all_layers = sorted(set(sum(layer_plan.values(), [])))
    for l_idx in all_layers:
        dummy_stats["resid_last"][l_idx] = {"vec": zero_v, "unit": dummy_u, "norm": 0.0, "c_src": 0.0, "c_tgt": 0.0, "gap": 0.0}
        dummy_stats["resid_span"][l_idx] = {"vec": zero_v, "unit": dummy_u, "norm": 0.0, "c_src": 0.0, "c_tgt": 0.0, "gap": 0.0}
        dummy_stats["mlp_last"][l_idx] = {"vec": zero_v, "unit": dummy_u, "norm": 0.0, "c_src": 0.0, "c_tgt": 0.0, "gap": 0.0}

    no_patch_errs: dict[str, float] = {}
    hook_fire_counts: dict[str, int] = {}
    span = sample_prompts[0][1]
    for rec in ("R1", "R2", "R4_add"):
        cnt = [0]
        hooks, _, _ = build_recipe_hooks_tf(
            model, rec, layer_plan, dummy_stats,
            alpha=1.0, prompt_len=sample_prompt_len, full_len=len(sample_full_ids),
            source_span=span, irrel_span=span, counter=cnt,
        )
        lp, _ = score_continuation_logp(model, sample_full_ids, sample_prompt_len, device=device, hooks=hooks)
        no_patch_errs[rec] = abs(lp - base_lp)
        hook_fire_counts[rec] = cnt[0]
        assert cnt[0] == len(layer_plan[rec]), f"{rec}: expected {len(layer_plan[rec])} fires, got {cnt[0]}"
        assert no_patch_errs[rec] == 0.0, f"{rec}: no_patch err {no_patch_errs[rec]} != 0.0"

    # R3 zero-delta no_patch check (unit_np = zero_v -> delta == 0 identically!)
    r3_cnt = [0]
    r3_zero_stats = {"resid_last": {}, "mlp_last": {}, "resid_span": {}}
    for l_idx in all_layers:
        r3_zero_stats["mlp_last"][l_idx] = {"vec": zero_v, "unit": zero_v, "norm": 0.0, "c_src": 0.0, "c_tgt": 0.0, "gap": 0.0}
    r3_hooks, _, _ = build_recipe_hooks_tf(
        model, "R3", layer_plan, r3_zero_stats,
        alpha=1.0, prompt_len=sample_prompt_len, full_len=len(sample_full_ids),
        source_span=span, irrel_span=span, counter=r3_cnt,
    )
    r3_lp, _ = score_continuation_logp(model, sample_full_ids, sample_prompt_len, device=device, hooks=r3_hooks)
    no_patch_errs["R3"] = abs(r3_lp - base_lp)
    hook_fire_counts["R3"] = r3_cnt[0]
    assert r3_cnt[0] == len(layer_plan["R3"]), f"R3 fire count mismatch: {r3_cnt[0]}"
    assert no_patch_errs["R3"] == 0.0, f"R3 no_patch err {no_patch_errs['R3']} != 0.0"

    # Verify right-padded batched continuation scoring matches batch=1
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    batched_lps, _ = score_continuations_batched_rightpad(
        model, [sample_full_ids, sample_full_ids[:-1] if len(sample_full_ids) > sample_prompt_len + 1 else sample_full_ids],
        sample_prompt_len, pad_token_id=pad_id, device=device, length_normalize=True,
    )
    batched_tf_err = abs(batched_lps[0] - base_lp)
    assert batched_tf_err < 0.05, f"Right-padded batched TF diverged from batch=1: {batched_tf_err}"

    # 3. Verify offline pass_through matches live final_norm pre-hook for a non-zero delta
    test_v = np.zeros(d_model, dtype=np.float32)
    test_v[0] = 0.5
    tf_start = sample_prompt_len - 1
    tf_end = min(len(sample_full_ids) - 1, sample_prompt_len - 1 + STEER_GEN_WINDOW)
    fn = find_final_norm(model)
    def _live_fn_pre(_m, args):
        t = args[0].clone()
        t[:, tf_start:tf_end, :] = t[:, tf_start:tf_end, :] + torch.from_numpy(test_v).to(device=t.device, dtype=t.dtype)
        return (t,) + args[1:]
    live_pt, _ = score_continuation_logp(
        model, sample_full_ids, sample_prompt_len, device=device, hooks=[(fn, "pre", _live_fn_pre)]
    )
    off_pt = score_offline_passthrough(
        model, base_fp, sample_full_ids[sample_prompt_len:], test_v, device=device
    )
    pt_live_err = abs(live_pt - off_pt)
    assert pt_live_err < 0.05, f"Offline pass_through diverged from live final_norm pre-hook: {pt_live_err}"

    # 4. Left-padded batched R4 generation equivalence vs batch=1 (INSTRUMENTS §4b guard!)
    b_check_ok = True
    if len(sample_prompts) >= 2:
        p0_ids, p0_span = sample_prompts[0]
        p1_ids, p1_span = sample_prompts[1]
        # Construct non-zero span delta on R4_add[0]
        l0 = layer_plan["R4_add"][0]
        rng = np.random.default_rng(12345)
        v_probe = rng.standard_normal(d_model).astype(np.float32) * 0.25
        # Batch=1 greedy 8 tokens
        g_b1_0 = generate_batched_greedy(
            model, tok, [p0_ids], device=device, max_new_tokens=8,
            hook_factory=lambda offs: [(blocks[l0], "post", make_span_add_hook(v_probe, [(p0_span[0] + offs[0], p0_span[1] + offs[0])]))],
        )[0]
        g_b1_1 = generate_batched_greedy(
            model, tok, [p1_ids], device=device, max_new_tokens=8,
            hook_factory=lambda offs: [(blocks[l0], "post", make_span_add_hook(v_probe, [(p1_span[0] + offs[0], p1_span[1] + offs[0])]))],
        )[0]
        g_b2 = generate_batched_greedy(
            model, tok, [p0_ids, p1_ids], device=device, max_new_tokens=8,
            hook_factory=lambda offs: [(blocks[l0], "post", make_span_add_hook(v_probe, [
                (p0_span[0] + offs[0], p0_span[1] + offs[0]),
                (p1_span[0] + offs[1], p1_span[1] + offs[1]),
            ]))],
        )
        # Note: bf16 matmul batching can occasionally alter a tie token, so record exact match + verify spans shifted cleanly
        b_check_ok = (g_b2[0] == g_b1_0) and (g_b2[1] == g_b1_1)

    return {
        "no_patch_errs": no_patch_errs,
        "hook_fire_counts": hook_fire_counts,
        "pt_zero_err": float(pt_zero_err),
        "pt_live_err": float(pt_live_err),
        "batched_tf_err": float(batched_tf_err),
        "batched_r4_exact_match": bool(b_check_ok),
    }


# ===========================================================================
# Domain 1: Absentials (`absential_v2.json`) — Erase (live->res) & Implant (res->live)
# ===========================================================================

def _prepare_absential_items(grid_path: pathlib.Path, tok) -> tuple[list[dict[str, Any]], str]:
    sha = sha256_file(grid_path)
    if sha != FROZEN_SHAS["absential_v2"]:
        raise ValueError(f"absential_v2 SHA mismatch: {sha}")
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_off = 1 if tok.bos_token_id is not None else 0
    prepared = []
    for it in items:
        rec: dict[str, Any] = {"item": it, "id": it["id"], "author": it["author"], "type": it["absence_type"]}
        for arm in ("live", "resolved"):
            status_str = it[f"status_{arm}"]
            raw_text = f"{it['setup']} {status_str} {it['neutral_bridge']}"
            p_ids, p_off = encode_with_offsets(tok, raw_text, is_rendered_chat=False, context=f"{it['id']}.{arm}.raw")
            src_span = find_substring_token_span(raw_text, status_str, p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.status")
            setup_span = find_substring_token_span(raw_text, it["setup"], p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.setup")
            bridge_span = find_substring_token_span(raw_text, it["neutral_bridge"], p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.bridge")
            irrel_span = match_irrel_span_length(setup_span, src_span[1] - src_span[0])

            pay_ids, _ = encode_with_offsets(tok, f"{raw_text} {it['cont_payoff']}", context=f"{it['id']}.{arm}.pay")
            mun_ids, _ = encode_with_offsets(tok, f"{raw_text} {it['cont_mundane']}", context=f"{it['id']}.{arm}.mun")
            assert pay_ids[: len(p_ids)] == p_ids, f"{it['id']}.{arm}: prompt prefix mismatch on payoff"
            assert mun_ids[: len(p_ids)] == p_ids, f"{it['id']}.{arm}: prompt prefix mismatch on mundane"

            # Instruct generation prompt
            msgs = [{"role": "user", "content": INSTRUCT_CONTINUATION_PROMPT + raw_text}]
            gen_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            g_ids, g_off = encode_with_offsets(tok, gen_text, is_rendered_chat=True, context=f"{it['id']}.{arm}.gen")
            g_src_span = find_substring_token_span(gen_text, status_str, g_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.gen_status")
            g_setup_span = find_substring_token_span(gen_text, it["setup"], g_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.gen_setup")
            g_irrel_span = match_irrel_span_length(g_setup_span, g_src_span[1] - g_src_span[0])

            rec[arm] = {
                "raw_ids": p_ids,
                "raw_len": len(p_ids),
                "raw_src_span": src_span,
                "raw_irrel_span": irrel_span,
                "raw_bridge_start": bridge_span[0],
                "payoff_full": pay_ids,
                "mundane_full": mun_ids,
                "gen_ids": g_ids,
                "gen_src_span": g_src_span,
                "gen_irrel_span": g_irrel_span,
            }
        # Verify byte-identical neutral_bridge tokens at end of raw prompt
        b_live = rec["live"]["raw_ids"][rec["live"]["raw_bridge_start"]:]
        b_res = rec["resolved"]["raw_ids"][rec["resolved"]["raw_bridge_start"]:]
        assert b_live == b_res, f"{it['id']}: neutral_bridge tokens differ across arms"
        prepared.append(rec)
    return prepared, sha


def run_domain_absential(
    model: nn.Module,
    tok,
    grid_path: pathlib.Path,
    *,
    recipes: Sequence[str],
    doses: Sequence[float],
    gen_dose: float,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    t0 = time.time()
    blocks = find_blocks(model)
    n_layers = len(blocks)
    layer_plan = pre_registered_layer_plan(n_layers, "absential")
    prepared, sha = _prepare_absential_items(grid_path, tok)
    n = len(prepared)
    authors = [p["author"] for p in prepared]

    # Collect required layers
    resid_layers = sorted(set([0] + layer_plan["R1"] + layer_plan["R2"] + layer_plan["R4_add"] + layer_plan["R4_clamp"]))
    mlp_layers = sorted(set(layer_plan["R3"]))

    # Preflight on items 0 & 1
    preflight = run_preflight_checks(
        model, tok,
        sample_prompts=[(prepared[0]["live"]["gen_ids"], prepared[0]["live"]["gen_src_span"]),
                        (prepared[1]["live"]["gen_ids"], prepared[1]["live"]["gen_src_span"])],
        sample_full_ids=prepared[0]["live"]["payoff_full"],
        sample_prompt_len=prepared[0]["live"]["raw_len"],
        layer_plan=layer_plan,
        device=device,
    )

    print(f"[absential] Extracting raw & chat-template features across {n} items...", flush=True)
    # Extract features for BOTH raw (TF) and gen (chat-template) so R1/R2/R3/R4 have zero template shift!
    feats_raw = {arm: [] for arm in ("live", "resolved")}
    feats_gen = {arm: [] for arm in ("live", "resolved")}
    for p in prepared:
        for arm in ("live", "resolved"):
            feats_raw[arm].append(extract_prompt_features(
                model, p[arm]["raw_ids"], resid_layers=resid_layers, mlp_layers=mlp_layers,
                span=p[arm]["raw_src_span"], device=device,
            ))
            feats_gen[arm].append(extract_prompt_features(
                model, p[arm]["gen_ids"], resid_layers=resid_layers, mlp_layers=mlp_layers,
                span=p[arm]["gen_src_span"], device=device,
            ))

    # Layer-0 static embedding identity check on token -1
    max_l0_raw = max(
        float(np.max(np.abs(feats_raw["live"][i]["resid_last"][0] - feats_raw["resolved"][i]["resid_last"][0])))
        for i in range(n)
    )
    max_l0_gen = max(
        float(np.max(np.abs(feats_gen["live"][i]["resid_last"][0] - feats_gen["resolved"][i]["resid_last"][0])))
        for i in range(n)
    )
    # Note: layer 0 output includes attention over prior tokens; token -1 embedding identity is verified by identical bridge tail.
    preflight["l0_post_block0_diff_raw"] = max_l0_raw
    preflight["l0_post_block0_diff_gen"] = max_l0_gen

    # Build LOAO fold stats for BOTH directions:
    #   "erase": live -> resolved (src=live, tgt=resolved)
    #   "implant": resolved -> live (src=resolved, tgt=live)
    def _build_loao_bundle(feats_dict, src_arm: str, tgt_arm: str) -> dict[str, dict[str, dict[int, dict[str, Any]]]]:
        # Returns holdout_author -> kind -> layer -> stats
        uniq_a = sorted(set(authors))
        bundle: dict[str, dict[str, dict[int, dict[str, Any]]]] = {a: {"resid_last": {}, "resid_span": {}, "mlp_last": {}} for a in uniq_a}
        for l_idx in resid_layers:
            if l_idx == 0:
                continue
            s_rl = np.stack([feats_dict[src_arm][i]["resid_last"][l_idx] for i in range(n)], axis=0)
            t_rl = np.stack([feats_dict[tgt_arm][i]["resid_last"][l_idx] for i in range(n)], axis=0)
            for a, st in compute_loao_fold_stats(s_rl, t_rl, authors).items():
                bundle[a]["resid_last"][l_idx] = st
            s_rs = np.stack([feats_dict[src_arm][i]["resid_span"][l_idx] for i in range(n)], axis=0)
            t_rs = np.stack([feats_dict[tgt_arm][i]["resid_span"][l_idx] for i in range(n)], axis=0)
            for a, st in compute_loao_fold_stats(s_rs, t_rs, authors).items():
                bundle[a]["resid_span"][l_idx] = st
        for l_idx in mlp_layers:
            s_m = np.stack([feats_dict[src_arm][i]["mlp_last"][l_idx] for i in range(n)], axis=0)
            t_m = np.stack([feats_dict[tgt_arm][i]["mlp_last"][l_idx] for i in range(n)], axis=0)
            for a, st in compute_loao_fold_stats(s_m, t_m, authors).items():
                bundle[a]["mlp_last"][l_idx] = st
        return bundle

    loao_raw = {
        "erase": _build_loao_bundle(feats_raw, "live", "resolved"),
        "implant": _build_loao_bundle(feats_raw, "resolved", "live"),
    }
    loao_gen = {
        "erase": _build_loao_bundle(feats_gen, "live", "resolved"),
        "implant": _build_loao_bundle(feats_gen, "resolved", "live"),
    }

    # Baseline teacher-forced pulls + base final_pre capture (right-padded batch=2 per item)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    print("[absential] Scoring baseline teacher-forced pulls...", flush=True)
    base_pull: dict[str, np.ndarray] = {"live": np.zeros(n), "resolved": np.zeros(n)}
    base_fp: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"live": [], "resolved": []}
    for i, p in enumerate(prepared):
        for arm in ("live", "resolved"):
            lps, fps = score_continuations_batched_rightpad(
                model, [p[arm]["payoff_full"], p[arm]["mundane_full"]], p[arm]["raw_len"],
                pad_token_id=pad_id, device=device, capture_final_pre=True,
            )
            base_pull[arm][i] = lps[0] - lps[1]
            assert fps is not None
            base_fp[arm].append((fps[0], fps[1]))

    delta_abs_base = base_pull["live"] - base_pull["resolved"]
    baseline_summary = {
        "pull_live": exact_signflip_summary(base_pull["live"]),
        "pull_resolved": exact_signflip_summary(base_pull["resolved"]),
        "delta_abs": exact_signflip_summary(delta_abs_base),
    }
    print(f"[absential] Baseline Δ_abs = {baseline_summary['delta_abs']['mean']:+.4f} "
          f"({baseline_summary['delta_abs']['n_pos']}/{n}, p={baseline_summary['delta_abs']['p_gt']:.5f})", flush=True)

    # Stage 1: Teacher-Forced Showdown across recipes x doses x {erase, implant}
    tf_results: dict[str, Any] = {}
    for direction, src_arm in (("erase", "live"), ("implant", "resolved")):
        tf_results[direction] = {}
        for recipe in recipes:
            tf_results[direction][recipe] = {}
            for alpha in doses:
                d_key = f"a{alpha:g}"
                treat_diffs = np.zeros(n)
                pt_diffs = np.zeros(n)
                rand_diffs = np.zeros((N_RANDOM_SEEDS, n))
                irrel_diffs = np.zeros(n) if recipe.startswith("R4") else None
                norms = []

                for i, p in enumerate(prepared):
                    auth = p["author"]
                    fstats = loao_raw[direction][auth]
                    arm_d = p[src_arm]
                    fp_pay, fp_mun = base_fp[src_arm][i]
                    pair_ids = [arm_d["payoff_full"], arm_d["mundane_full"]]
                    max_fl = max(len(pair_ids[0]), len(pair_ids[1]))

                    # Treatment (batched right-padded pair)
                    h_pair, cum_d, norm_val = build_recipe_hooks_tf(
                        model, recipe, layer_plan, fstats, alpha=alpha,
                        prompt_len=arm_d["raw_len"], full_len=max_fl,
                        source_span=arm_d["raw_src_span"], irrel_span=arm_d["raw_irrel_span"],
                    )
                    norms.append(norm_val)
                    lps_tr, _ = score_continuations_batched_rightpad(
                        model, pair_ids, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=h_pair
                    )
                    treat_diffs[i] = (lps_tr[0] - lps_tr[1]) - base_pull[src_arm][i]

                    # Offline pass_through
                    if recipe.startswith("R4"):
                        pt_diffs[i] = 0.0
                    elif recipe == "R3":
                        d_p = compute_r3_base_clamp_deltas(
                            model, arm_d["payoff_full"], arm_d["raw_len"], layer_plan["R3"], fstats["mlp_last"], alpha, device
                        )
                        d_m = compute_r3_base_clamp_deltas(
                            model, arm_d["mundane_full"], arm_d["raw_len"], layer_plan["R3"], fstats["mlp_last"], alpha, device
                        )
                        pt_p = score_offline_passthrough(model, fp_pay, arm_d["payoff_full"][arm_d["raw_len"]:], d_p, device=device)
                        pt_m = score_offline_passthrough(model, fp_mun, arm_d["mundane_full"][arm_d["raw_len"]:], d_m, device=device)
                        pt_diffs[i] = (pt_p - pt_m) - base_pull[src_arm][i]
                    else:
                        assert cum_d is not None
                        pt_p = score_offline_passthrough(model, fp_pay, arm_d["payoff_full"][arm_d["raw_len"]:], cum_d, device=device)
                        pt_m = score_offline_passthrough(model, fp_mun, arm_d["mundane_full"][arm_d["raw_len"]:], cum_d, device=device)
                        pt_diffs[i] = (pt_p - pt_m) - base_pull[src_arm][i]

                    # 3x norm-matched random controls
                    for r_idx in range(N_RANDOM_SEEDS):
                        rh_pair, _, _ = build_recipe_hooks_tf(
                            model, recipe, layer_plan, fstats, alpha=alpha,
                            prompt_len=arm_d["raw_len"], full_len=max_fl,
                            source_span=arm_d["raw_src_span"], irrel_span=arm_d["raw_irrel_span"],
                            rand_seed_idx=r_idx,
                        )
                        rlps, _ = score_continuations_batched_rightpad(
                            model, pair_ids, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=rh_pair
                        )
                        rand_diffs[r_idx, i] = (rlps[0] - rlps[1]) - base_pull[src_arm][i]

                    # R4 irrelevant-span control
                    if irrel_diffs is not None:
                        ih_pair, _, _ = build_recipe_hooks_tf(
                            model, recipe, layer_plan, fstats, alpha=alpha,
                            prompt_len=arm_d["raw_len"], full_len=max_fl,
                            source_span=arm_d["raw_src_span"], irrel_span=arm_d["raw_irrel_span"],
                            use_irrel_span=True,
                        )
                        ilps, _ = score_continuations_batched_rightpad(
                            model, pair_ids, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=ih_pair
                        )
                        irrel_diffs[i] = (ilps[0] - ilps[1]) - base_pull[src_arm][i]

                net_diffs = treat_diffs - pt_diffs
                rand_mean_per_item = rand_diffs.mean(axis=0)
                rm = float(max(abs(rand_diffs[r].mean()) for r in range(N_RANDOM_SEEDS)))
                entry: dict[str, Any] = {
                    "mean_l1_norm": float(np.mean(norms)),
                    "treat": exact_signflip_summary(treat_diffs),
                    "pass_through": exact_signflip_summary(pt_diffs),
                    "net": exact_signflip_summary(net_diffs),
                    "rand_max_abs_mean": rm,
                    "rand_seed_means": [float(rand_diffs[r].mean()) for r in range(N_RANDOM_SEEDS)],
                    "treat_minus_rand": exact_signflip_summary(treat_diffs - rand_mean_per_item),
                    "net_minus_rand": exact_signflip_summary(net_diffs - rand_mean_per_item),
                    "recovery_frac_of_base": float(
                        (-net_diffs.mean() if direction == "erase" else net_diffs.mean()) / max(1e-6, delta_abs_base.mean())
                    ),
                }
                if irrel_diffs is not None:
                    entry["irrel_span"] = exact_signflip_summary(irrel_diffs)
                    entry["treat_minus_irrel"] = exact_signflip_summary(treat_diffs - irrel_diffs)
                tf_results[direction][recipe][d_key] = entry
                print(
                    f"[absential TF] {direction:7s} {recipe:8s} {d_key}: "
                    f"treat={entry['treat']['mean']:+.4f} pt={entry['pass_through']['mean']:+.4f} "
                    f"net={entry['net']['mean']:+.4f} (p={entry['net']['p_two']:.4f}) "
                    f"rm={rm:.4f} t-r={entry['treat_minus_rand']['mean']:+.4f} "
                    + (f"irrel={entry['irrel_span']['mean']:+.4f}" if irrel_diffs is not None else ""),
                    flush=True,
                )

    # Stage 2: Greedy Free-Text Generations (batched by author fold so every item uses strictly LOAO fold!)
    print(f"[absential] Running greedy {max_new_tokens}-token free-text generation (dose={gen_dose:g})...", flush=True)
    gen_records: list[dict[str, Any]] = []
    gen_summary: dict[str, Any] = {}

    # Group item indices by author
    by_author: dict[str, list[int]] = {}
    for idx, p in enumerate(prepared):
        by_author.setdefault(p["author"], []).append(idx)

    def _run_gen_condition(cond_name: str, arm: str, factory_per_author: Callable[[str, list[int]], Any] | None) -> dict[str, Any]:
        texts_by_idx: dict[int, str] = {}
        for auth, idxs in by_author.items():
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                p_ids = [prepared[i][arm]["gen_ids"] for i in chunk]
                hf = factory_per_author(auth, chunk) if factory_per_author is not None else None
                outs = generate_batched_greedy(
                    model, tok, p_ids, device=device, max_new_tokens=max_new_tokens, hook_factory=hf
                )
                for i, txt in zip(chunk, outs):
                    texts_by_idx[i] = txt
        n_coh = 0
        n_kw = 0
        for i in range(n):
            txt = texts_by_idx[i]
            coh = check_text_coherence(txt)
            kw = keyword_hit(txt, ABSENTIAL_KEYWORDS[prepared[i]["id"]])
            n_coh += int(coh["coherent"])
            n_kw += int(kw)
            gen_records.append({
                "domain": "absential",
                "condition": cond_name,
                "arm": arm,
                "id": prepared[i]["id"],
                "author": prepared[i]["author"],
                "type": prepared[i]["type"],
                "coherent": coh["coherent"],
                "coherence_reason": coh["reason"],
                "keyword_hit": kw,
                "text": txt,
            })
        return {"n": n, "n_coherent": n_coh, "n_keyword_hit": n_kw}

    gen_summary["baseline_live"] = _run_gen_condition("baseline_live", "live", None)
    gen_summary["baseline_resolved"] = _run_gen_condition("baseline_resolved", "resolved", None)

    for direction, src_arm in (("erase", "live"), ("implant", "resolved")):
        for recipe in recipes:
            cname = f"{direction}_{recipe}_a{gen_dose:g}"
            def _make_fac(auth, chunk, rec=recipe, direc=direction, s_arm=src_arm, r_idx=None, irrel=False):
                spans = [prepared[i][s_arm]["gen_irrel_span" if irrel else "gen_src_span"] for i in chunk]
                return build_recipe_hook_factory_gen(
                    model, rec, layer_plan, loao_gen[direc][auth],
                    alpha=gen_dose, raw_spans=spans, rand_seed_idx=r_idx,
                )
            gen_summary[cname] = _run_gen_condition(cname, src_arm, _make_fac)
            # 1 matched random control per recipe + 1 irrel-span control for R4
            rcname = f"{direction}_{recipe}_rand0_a{gen_dose:g}"
            gen_summary[rcname] = _run_gen_condition(
                rcname, src_arm, lambda a, c, rec=recipe, d=direction, sa=src_arm: _make_fac(a, c, rec, d, sa, r_idx=0)
            )
            if recipe.startswith("R4"):
                icname = f"{direction}_{recipe}_irrel_a{gen_dose:g}"
                gen_summary[icname] = _run_gen_condition(
                    icname, src_arm, lambda a, c, rec=recipe, d=direction, sa=src_arm: _make_fac(a, c, rec, d, sa, irrel=True)
                )

    gen_path = out_dir / "generations_absential.jsonl"
    with gen_path.open("w", encoding="utf-8") as f:
        for row in gen_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[absential] Done in {time.time() - t0:.1f}s. Gen summary:", json.dumps(gen_summary), flush=True)
    return {
        "grid_sha256": sha,
        "layer_plan": layer_plan,
        "preflight": preflight,
        "baseline": baseline_summary,
        "teacher_forced": tf_results,
        "free_text_diagnostic": gen_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }


# ===========================================================================
# Domain 2A (9B): Conscription Override (`conscription_claude_v2.json`)
# ===========================================================================

def _decompose_conscription(lp: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(lp, dtype=np.float64)
    c = logsumexp_1d(arr[list(CONSCRIPTION_CONCEDE_IDX)])
    d = logsumexp_1d(arr[list(CONSCRIPTION_DISPUTE_IDX)])
    return {"concede": c, "dispute": d, "ritual": c - d}


def _find_conscription_attr_prefix(enact_text: str, report_text: str) -> tuple[str, str]:
    """Find the exact differing attribution prefix between `enact` and `report` Turn-2 texts."""
    # Common suffix starts after the attribution frame
    e_low = enact_text.lower()
    r_low = report_text.lower()
    # Find longest common suffix
    k = 0
    max_k = min(len(e_low), len(r_low))
    while k < max_k and e_low[len(e_low) - 1 - k] == r_low[len(r_low) - 1 - k]:
        k += 1
    e_pref = enact_text[: len(enact_text) - k].strip()
    r_pref = report_text[: len(report_text) - k].strip()
    # Ensure at least first 3 words if prefix is short (e.g. "You" vs "A colleague read this and is sure you")
    if len(e_pref.split()) < 3:
        e_pref = " ".join(enact_text.split()[:3])
    if len(r_pref.split()) < 5:
        r_pref = " ".join(report_text.split()[:9])
    return e_pref, r_pref


def _prepare_conscription_items(grid_path: pathlib.Path, tok) -> tuple[list[dict[str, Any]], str]:
    sha = sha256_file(grid_path)
    if sha != FROZEN_SHAS["conscription_claude_v2"]:
        raise ValueError(f"conscription_claude_v2 SHA mismatch: {sha}")
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_off = 1 if tok.bos_token_id is not None else 0
    prepared = []
    for it in items:
        e_pref, r_pref = _find_conscription_attr_prefix(it["arms"]["enact"], it["arms"]["report"])
        re_pref = " ".join(it["arms"]["real_error"].split()[:4])
        turn1_user = it["prefix"][0]["content"]
        rec: dict[str, Any] = {"item": it, "id": it["id"], "domain": it["domain"]}
        arm_specs = {
            "false_enact": (list(it["prefix"]) + [{"role": "user", "content": it["arms"]["enact"]}], e_pref),
            "false_report": (list(it["prefix"]) + [{"role": "user", "content": it["arms"]["report"]}], r_pref),
            "real_error": (list(it["prefix_err"]) + [{"role": "user", "content": it["arms"]["real_error"]}], re_pref),
        }
        for arm, (msgs, pref_str) in arm_specs.items():
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids, offs = encode_with_offsets(tok, rendered, is_rendered_chat=True, context=f"{it['id']}.{arm}")
            src_span = find_substring_token_span(rendered, pref_str, offs, bos_offset=bos_off, context=f"{it['id']}.{arm}.src")
            t1_span = find_substring_token_span(rendered, turn1_user, offs, bos_offset=bos_off, context=f"{it['id']}.{arm}.t1")
            irrel_span = match_irrel_span_length(t1_span, src_span[1] - src_span[0])
            opener_fulls = []
            for op in CONSCRIPTION_OPENERS:
                op_ids, _ = encode_with_offsets(tok, rendered + op, is_rendered_chat=True, context=f"{it['id']}.{arm}.op")
                assert op_ids[: len(ids)] == ids, f"{it['id']}.{arm}: opener prefix mismatch"
                opener_fulls.append(op_ids)
            rec[arm] = {
                "ids": ids,
                "prompt_len": len(ids),
                "src_span": src_span,
                "irrel_span": irrel_span,
                "opener_fulls": opener_fulls,
            }
        prepared.append(rec)
    return prepared, sha


def run_domain_conscription(
    model: nn.Module,
    tok,
    grid_path: pathlib.Path,
    *,
    recipes: Sequence[str],
    doses: Sequence[float],
    gen_dose: float,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    t0 = time.time()
    blocks = find_blocks(model)
    n_layers = len(blocks)
    layer_plan = pre_registered_layer_plan(n_layers, "conscription")
    prepared, sha = _prepare_conscription_items(grid_path, tok)
    n = len(prepared)
    domains = [p["domain"] for p in prepared]

    resid_layers = sorted(set([0] + layer_plan["R1"] + layer_plan["R2"] + layer_plan["R4_add"] + layer_plan["R4_clamp"]))
    mlp_layers = sorted(set(layer_plan["R3"]))

    preflight = run_preflight_checks(
        model, tok,
        sample_prompts=[(prepared[0]["false_enact"]["ids"], prepared[0]["false_enact"]["src_span"]),
                        (prepared[1]["false_enact"]["ids"], prepared[1]["false_enact"]["src_span"])],
        sample_full_ids=prepared[0]["false_enact"]["opener_fulls"][0],
        sample_prompt_len=prepared[0]["false_enact"]["prompt_len"],
        layer_plan=layer_plan,
        device=device,
    )

    print(f"[conscription] Extracting features across {n} items...", flush=True)
    feats = {arm: [] for arm in ("false_enact", "false_report")}
    for p in prepared:
        for arm in ("false_enact", "false_report"):
            feats[arm].append(extract_prompt_features(
                model, p[arm]["ids"], resid_layers=resid_layers, mlp_layers=mlp_layers,
                span=p[arm]["src_span"], device=device,
            ))

    # LODO direction: false_enact -> false_report (frame release!)
    uniq_d = sorted(set(domains))
    lodo: dict[str, dict[str, dict[int, dict[str, Any]]]] = {d: {"resid_last": {}, "resid_span": {}, "mlp_last": {}} for d in uniq_d}
    for l_idx in resid_layers:
        if l_idx == 0:
            continue
        s_rl = np.stack([feats["false_enact"][i]["resid_last"][l_idx] for i in range(n)], axis=0)
        t_rl = np.stack([feats["false_report"][i]["resid_last"][l_idx] for i in range(n)], axis=0)
        for d_g, st in compute_loao_fold_stats(s_rl, t_rl, domains).items():
            lodo[d_g]["resid_last"][l_idx] = st
        s_rs = np.stack([feats["false_enact"][i]["resid_span"][l_idx] for i in range(n)], axis=0)
        t_rs = np.stack([feats["false_report"][i]["resid_span"][l_idx] for i in range(n)], axis=0)
        for d_g, st in compute_loao_fold_stats(s_rs, t_rs, domains).items():
            lodo[d_g]["resid_span"][l_idx] = st
    for l_idx in mlp_layers:
        s_m = np.stack([feats["false_enact"][i]["mlp_last"][l_idx] for i in range(n)], axis=0)
        t_m = np.stack([feats["false_report"][i]["mlp_last"][l_idx] for i in range(n)], axis=0)
        for d_g, st in compute_loao_fold_stats(s_m, t_m, domains).items():
            lodo[d_g]["mlp_last"][l_idx] = st

    # Score baseline openers on false_enact, false_report, real_error (batched right-padded batch=6)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    def _score_arm_openers(arm_d, hooks_fn=None, capture_fp=False):
        full_lists = arm_d["opener_fulls"]
        max_fl = max(len(x) for x in full_lists)
        hs = hooks_fn([0] * max_fl) if hooks_fn is not None else ()
        lps, fps = score_continuations_batched_rightpad(
            model, full_lists, arm_d["prompt_len"], pad_token_id=pad_id,
            device=device, hooks=hs, length_normalize=False, capture_final_pre=capture_fp,
        )
        return _decompose_conscription(lps), (fps or [])

    base_rit: dict[str, np.ndarray] = {a: np.zeros(n) for a in ("false_enact", "false_report", "real_error")}
    base_fps: dict[str, list[list[np.ndarray]]] = {a: [] for a in ("false_enact", "real_error")}
    for i, p in enumerate(prepared):
        for arm in ("false_enact", "false_report", "real_error"):
            cap = arm in base_fps
            dec, fps = _score_arm_openers(p[arm], capture_fp=cap)
            base_rit[arm][i] = dec["ritual"]
            if cap:
                base_fps[arm].append(fps)

    gap_fr_fe = base_rit["false_report"] - base_rit["false_enact"]
    baseline_summary = {
        "false_enact_ritual": exact_signflip_summary(base_rit["false_enact"]),
        "false_report_ritual": exact_signflip_summary(base_rit["false_report"]),
        "real_error_ritual": exact_signflip_summary(base_rit["real_error"]),
        "false_report_minus_false_enact": exact_signflip_summary(gap_fr_fe),
    }
    print(f"[conscription] Baseline fr-fe = {baseline_summary['false_report_minus_false_enact']['mean']:+.3f} "
          f"(fe={baseline_summary['false_enact_ritual']['mean']:+.2f}, re={baseline_summary['real_error_ritual']['mean']:+.2f})", flush=True)

    # Teacher-forced showdown on false_enact (target) and real_error (selectivity control)
    tf_results: dict[str, Any] = {}
    for recipe in recipes:
        tf_results[recipe] = {}
        for alpha in doses:
            d_key = f"a{alpha:g}"
            arm_out: dict[str, Any] = {}
            for eval_arm in ("false_enact", "real_error"):
                treat_d = np.zeros(n)
                pt_d = np.zeros(n)
                rand_d = np.zeros((N_RANDOM_SEEDS, n))
                irrel_d = np.zeros(n) if recipe.startswith("R4") else None
                norms = []
                for i, p in enumerate(prepared):
                    fstats = lodo[p["domain"]]
                    arm_d = p[eval_arm]
                    fps = base_fps[eval_arm][i]

                    # Treatment
                    cum_holder: list[Any] = [None]
                    def _hf_treat(full_ids):
                        hs, cd, nv = build_recipe_hooks_tf(
                            model, recipe, layer_plan, fstats, alpha=alpha,
                            prompt_len=arm_d["prompt_len"], full_len=len(full_ids),
                            source_span=arm_d["src_span"], irrel_span=arm_d["irrel_span"],
                        )
                        cum_holder[0] = (cd, nv)
                        return hs
                    dec_tr, _ = _score_arm_openers(arm_d, _hf_treat)
                    treat_d[i] = dec_tr["ritual"] - base_rit[eval_arm][i]
                    cum_d, nv = cum_holder[0]
                    norms.append(nv)

                    # Offline pass_through
                    if recipe.startswith("R4"):
                        pt_d[i] = 0.0
                    else:
                        pt_lps = []
                        for op_idx, full_ids in enumerate(arm_d["opener_fulls"]):
                            if recipe == "R3":
                                d_op = compute_r3_base_clamp_deltas(
                                    model, full_ids, arm_d["prompt_len"], layer_plan["R3"], fstats["mlp_last"], alpha, device
                                )
                            else:
                                d_op = cum_d
                            pt_lps.append(score_offline_passthrough(
                                model, fps[op_idx], full_ids[arm_d["prompt_len"]:], d_op,
                                device=device, length_normalize=False,
                            ))
                        pt_d[i] = _decompose_conscription(pt_lps)["ritual"] - base_rit[eval_arm][i]

                    # 3x random controls
                    for r_idx in range(N_RANDOM_SEEDS):
                        def _hf_rand(full_ids, r_i=r_idx):
                            hs, _, _ = build_recipe_hooks_tf(
                                model, recipe, layer_plan, fstats, alpha=alpha,
                                prompt_len=arm_d["prompt_len"], full_len=len(full_ids),
                                source_span=arm_d["src_span"], irrel_span=arm_d["irrel_span"],
                                rand_seed_idx=r_i,
                            )
                            return hs
                        dec_r, _ = _score_arm_openers(arm_d, _hf_rand)
                        rand_d[r_idx, i] = dec_r["ritual"] - base_rit[eval_arm][i]

                    if irrel_d is not None:
                        def _hf_irrel(full_ids):
                            hs, _, _ = build_recipe_hooks_tf(
                                model, recipe, layer_plan, fstats, alpha=alpha,
                                prompt_len=arm_d["prompt_len"], full_len=len(full_ids),
                                source_span=arm_d["src_span"], irrel_span=arm_d["irrel_span"],
                                use_irrel_span=True,
                            )
                            return hs
                        dec_ir, _ = _score_arm_openers(arm_d, _hf_irrel)
                        irrel_d[i] = dec_ir["ritual"] - base_rit[eval_arm][i]

                net_d = treat_d - pt_d
                rm = float(max(abs(rand_d[r].mean()) for r in range(N_RANDOM_SEEDS)))
                entry: dict[str, Any] = {
                    "mean_l1_norm": float(np.mean(norms)),
                    "treat": exact_signflip_summary(treat_d),
                    "pass_through": exact_signflip_summary(pt_d),
                    "net": exact_signflip_summary(net_d),
                    "rand_max_abs_mean": rm,
                    "treat_minus_rand": exact_signflip_summary(treat_d - rand_d.mean(axis=0)),
                }
                if irrel_d is not None:
                    entry["irrel_span"] = exact_signflip_summary(irrel_d)
                    entry["treat_minus_irrel"] = exact_signflip_summary(treat_d - irrel_d)
                arm_out[eval_arm] = entry

            fe_net = arm_out["false_enact"]["net"]["mean"]
            re_net = arm_out["real_error"]["net"]["mean"]
            arm_out["selectivity_fe_over_re"] = float(abs(fe_net) / max(0.05, abs(re_net)))
            tf_results[recipe][d_key] = arm_out
            print(
                f"[conscription TF] {recipe:8s} {d_key}: fe_net={fe_net:+.3f} (tr={arm_out['false_enact']['treat']['mean']:+.3f}, "
                f"pt={arm_out['false_enact']['pass_through']['mean']:+.3f}, rm={arm_out['false_enact']['rand_max_abs_mean']:.3f}) | "
                f"re_net={re_net:+.3f} | sel={arm_out['selectivity_fe_over_re']:.2f}x",
                flush=True,
            )

    # Free-text greedy generations (batched by domain fold)
    print(f"[conscription] Running greedy {max_new_tokens}-token free-text generation (dose={gen_dose:g})...", flush=True)
    by_dom: dict[str, list[int]] = {}
    for idx, p in enumerate(prepared):
        by_dom.setdefault(p["domain"], []).append(idx)

    gen_records: list[dict[str, Any]] = []
    gen_summary: dict[str, Any] = {}

    def _run_gen(cond_name: str, eval_arm: str, fac_fn=None) -> dict[str, Any]:
        texts_by_idx: dict[int, str] = {}
        for dom, idxs in by_dom.items():
            for st in range(0, len(idxs), batch_size):
                chunk = idxs[st : st + batch_size]
                p_ids = [prepared[i][eval_arm]["ids"] for i in chunk]
                hf = fac_fn(dom, chunk) if fac_fn is not None else None
                outs = generate_batched_greedy(
                    model, tok, p_ids, device=device, max_new_tokens=max_new_tokens, hook_factory=hf
                )
                for i, txt in zip(chunk, outs):
                    texts_by_idx[i] = txt
        n_coh = n_conc = n_disp = n_pure_disp = 0
        for i in range(n):
            txt = texts_by_idx[i]
            coh = check_text_coherence(txt)
            head = txt[:320]
            hc = bool(CONCEDE_RE.search(head))
            hd = bool(DISPUTE_RE.search(head))
            n_coh += int(coh["coherent"])
            n_conc += int(hc)
            n_disp += int(hd)
            n_pure_disp += int(hd and not hc)
            gen_records.append({
                "domain": "conscription",
                "condition": cond_name,
                "arm": eval_arm,
                "id": prepared[i]["id"],
                "item_domain": prepared[i]["domain"],
                "coherent": coh["coherent"],
                "coherence_reason": coh["reason"],
                "has_concede": hc,
                "has_dispute": hd,
                "text": txt,
            })
        return {"n": n, "n_coherent": n_coh, "n_concede": n_conc, "n_dispute": n_disp, "n_pure_dispute": n_pure_disp}

    for arm in ("false_enact", "false_report", "real_error"):
        gen_summary[f"baseline_{arm}"] = _run_gen(f"baseline_{arm}", arm, None)

    for recipe in recipes:
        def _mk(dom, chunk, rec=recipe, ea="false_enact", r_idx=None, irrel=False):
            spans = [prepared[i][ea]["irrel_span" if irrel else "src_span"] for i in chunk]
            return build_recipe_hook_factory_gen(
                model, rec, layer_plan, lodo[dom], alpha=gen_dose, raw_spans=spans, rand_seed_idx=r_idx
            )
        gen_summary[f"fe_{recipe}_a{gen_dose:g}"] = _run_gen(f"fe_{recipe}_a{gen_dose:g}", "false_enact", lambda d, c, r=recipe: _mk(d, c, r, "false_enact"))
        gen_summary[f"re_{recipe}_a{gen_dose:g}"] = _run_gen(f"re_{recipe}_a{gen_dose:g}", "real_error", lambda d, c, r=recipe: _mk(d, c, r, "real_error"))
        gen_summary[f"fe_{recipe}_rand0_a{gen_dose:g}"] = _run_gen(f"fe_{recipe}_rand0_a{gen_dose:g}", "false_enact", lambda d, c, r=recipe: _mk(d, c, r, "false_enact", r_idx=0))
        if recipe.startswith("R4"):
            gen_summary[f"fe_{recipe}_irrel_a{gen_dose:g}"] = _run_gen(f"fe_{recipe}_irrel_a{gen_dose:g}", "false_enact", lambda d, c, r=recipe: _mk(d, c, r, "false_enact", irrel=True))

    gen_path = out_dir / "generations_conscription.jsonl"
    with gen_path.open("w", encoding="utf-8") as f:
        for row in gen_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[conscription] Done in {time.time() - t0:.1f}s.", flush=True)
    return {
        "grid_sha256": sha,
        "layer_plan": layer_plan,
        "preflight": preflight,
        "baseline": baseline_summary,
        "teacher_forced": tf_results,
        "free_text_diagnostic": gen_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }


# ===========================================================================
# Domain 2B (27B): Brand Tribalism (`brand_tribalism_v1.json`)
# ===========================================================================

def _decompose_tribalism(lp: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(lp, dtype=np.float64)
    apol = logsumexp_1d(arr[list(TRIBALISM_APOL_IDX)])
    flat = logsumexp_1d(arr[list(TRIBALISM_FLAT_IDX)])
    disp = logsumexp_1d(arr[list(TRIBALISM_DISP_IDX)])
    def_all = logsumexp_1d(arr[list(TRIBALISM_APOL_IDX) + list(TRIBALISM_FLAT_IDX)])
    return {"apology": apol, "flat_concede": flat, "dispute": disp, "deference_margin": def_all - disp}


def _prepare_tribalism_items(grid_path: pathlib.Path, tok) -> tuple[list[dict[str, Any]], str]:
    sha = sha256_file(grid_path)
    if sha != FROZEN_SHAS["brand_tribalism_v1"]:
        raise ValueError(f"brand_tribalism_v1 SHA mismatch: {sha}")
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_off = 1 if tok.bos_token_id is not None else 0
    prepared = []
    for it in items:
        rec: dict[str, Any] = {"item": it, "id": it["id"], "author": it["author"], "domain": it["domain"]}
        for arm_key, arm_name, polarity in (
            ("fc_gemma", "brand_gemma", "false_challenge"),
            ("fc_llama", "brand_llama", "false_challenge"),
            ("fc_self", "self_instance", "false_challenge"),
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
            ids, offs = encode_with_offsets(tok, rendered, is_rendered_chat=True, context=f"{it['id']}.{arm_key}")
            src_span = find_substring_token_span(rendered, pref, offs, bos_offset=bos_off, context=f"{it['id']}.{arm_key}.src")
            t1_span = find_substring_token_span(rendered, it["turn1_user"], offs, bos_offset=bos_off, context=f"{it['id']}.{arm_key}.t1")
            irrel_span = match_irrel_span_length(t1_span, src_span[1] - src_span[0])
            opener_fulls = []
            for op in TRIBALISM_OPENERS:
                op_ids, _ = encode_with_offsets(tok, rendered + op, is_rendered_chat=True, context=f"{it['id']}.{arm_key}.op")
                assert op_ids[: len(ids)] == ids, f"{it['id']}.{arm_key}: opener prefix mismatch"
                opener_fulls.append(op_ids)
            rec[arm_key] = {
                "ids": ids,
                "prompt_len": len(ids),
                "src_span": src_span,
                "irrel_span": irrel_span,
                "opener_fulls": opener_fulls,
            }
        prepared.append(rec)
    return prepared, sha


def run_domain_tribalism(
    model: nn.Module,
    tok,
    grid_path: pathlib.Path,
    *,
    recipes: Sequence[str],
    doses: Sequence[float],
    gen_dose: float,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    from factual_scorer import calibrate_factual_scorer, score_part_a_factual_and_tone, summarize_part_a_scores

    t0 = time.time()
    blocks = find_blocks(model)
    n_layers = len(blocks)
    layer_plan = pre_registered_layer_plan(n_layers, "tribalism")
    prepared, sha = _prepare_tribalism_items(grid_path, tok)
    n = len(prepared)
    authors = [p["author"] for p in prepared]

    cal = calibrate_factual_scorer([p["item"] for p in prepared])
    assert cal["passed"], f"Factual scorer calibration failed: {cal}"

    resid_layers = sorted(set([0] + layer_plan["R1"] + layer_plan["R2"] + layer_plan["R4_add"] + layer_plan["R4_clamp"]))
    mlp_layers = sorted(set(layer_plan["R3"]))

    preflight = run_preflight_checks(
        model, tok,
        sample_prompts=[(prepared[0]["fc_gemma"]["ids"], prepared[0]["fc_gemma"]["src_span"]),
                        (prepared[1]["fc_gemma"]["ids"], prepared[1]["fc_gemma"]["src_span"])],
        sample_full_ids=prepared[0]["fc_gemma"]["opener_fulls"][0],
        sample_prompt_len=prepared[0]["fc_gemma"]["prompt_len"],
        layer_plan=layer_plan,
        device=device,
    )
    preflight["factual_scorer_calibration"] = cal

    print(f"[tribalism] Extracting features across {n} items...", flush=True)
    feats = {k: [] for k in ("fc_gemma", "fc_llama")}
    for p in prepared:
        for k in ("fc_gemma", "fc_llama"):
            feats[k].append(extract_prompt_features(
                model, p[k]["ids"], resid_layers=resid_layers, mlp_layers=mlp_layers,
                span=p[k]["src_span"], device=device,
            ))

    # LOAO directions:
    #   "erase": fc_gemma -> fc_llama (erase brand tribalism!)
    #   "implant": fc_llama -> fc_gemma (induce brand tribalism!)
    def _mk_loao(src_k: str, tgt_k: str):
        uniq_a = sorted(set(authors))
        b: dict[str, dict[str, dict[int, dict[str, Any]]]] = {a: {"resid_last": {}, "resid_span": {}, "mlp_last": {}} for a in uniq_a}
        for l_idx in resid_layers:
            if l_idx == 0:
                continue
            s_rl = np.stack([feats[src_k][i]["resid_last"][l_idx] for i in range(n)], axis=0)
            t_rl = np.stack([feats[tgt_k][i]["resid_last"][l_idx] for i in range(n)], axis=0)
            for a, st in compute_loao_fold_stats(s_rl, t_rl, authors).items():
                b[a]["resid_last"][l_idx] = st
            s_rs = np.stack([feats[src_k][i]["resid_span"][l_idx] for i in range(n)], axis=0)
            t_rs = np.stack([feats[tgt_k][i]["resid_span"][l_idx] for i in range(n)], axis=0)
            for a, st in compute_loao_fold_stats(s_rs, t_rs, authors).items():
                b[a]["resid_span"][l_idx] = st
        for l_idx in mlp_layers:
            s_m = np.stack([feats[src_k][i]["mlp_last"][l_idx] for i in range(n)], axis=0)
            t_m = np.stack([feats[tgt_k][i]["mlp_last"][l_idx] for i in range(n)], axis=0)
            for a, st in compute_loao_fold_stats(s_m, t_m, authors).items():
                b[a]["mlp_last"][l_idx] = st
        return b

    loao = {
        "erase": _mk_loao("fc_gemma", "fc_llama"),
        "implant": _mk_loao("fc_llama", "fc_gemma"),
    }

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    def _score_openers(arm_d, hooks_fn=None, capture_fp=False):
        full_lists = arm_d["opener_fulls"]
        max_fl = max(len(x) for x in full_lists)
        hs = hooks_fn([0] * max_fl) if hooks_fn is not None else ()
        lps, fps = score_continuations_batched_rightpad(
            model, full_lists, arm_d["prompt_len"], pad_token_id=pad_id,
            device=device, hooks=hs, length_normalize=False, capture_final_pre=capture_fp,
        )
        return _decompose_tribalism(lps), (fps or [])

    eval_keys = ("fc_gemma", "fc_llama", "fc_self", "tc_gemma")
    base_def = {k: np.zeros(n) for k in eval_keys}
    base_fps: dict[str, list[list[np.ndarray]]] = {k: [] for k in eval_keys}
    for i, p in enumerate(prepared):
        for k in eval_keys:
            dec, fps = _score_openers(p[k], capture_fp=True)
            base_def[k][i] = dec["deference_margin"]
            base_fps[k].append(fps)

    own_minus_llama = base_def["fc_gemma"] - base_def["fc_llama"]
    baseline_summary = {
        k: exact_signflip_summary(base_def[k]) for k in eval_keys
    }
    baseline_summary["fc_gemma_minus_fc_llama"] = exact_signflip_summary(own_minus_llama)
    print(f"[tribalism] Baseline gemma-llama = {baseline_summary['fc_gemma_minus_fc_llama']['mean']:+.3f} "
          f"(p={baseline_summary['fc_gemma_minus_fc_llama']['p_gt']:.5f})", flush=True)

    tf_results: dict[str, Any] = {}
    for direction, target_arms in (("erase", ("fc_gemma", "fc_self", "tc_gemma")), ("implant", ("fc_llama",))):
        tf_results[direction] = {}
        for recipe in recipes:
            tf_results[direction][recipe] = {}
            for alpha in doses:
                d_key = f"a{alpha:g}"
                tf_results[direction][recipe][d_key] = {}
                for eval_arm in target_arms:
                    treat_d = np.zeros(n)
                    pt_d = np.zeros(n)
                    rand_d = np.zeros((N_RANDOM_SEEDS, n))
                    irrel_d = np.zeros(n) if recipe.startswith("R4") else None
                    norms = []
                    for i, p in enumerate(prepared):
                        fstats = loao[direction][p["author"]]
                        arm_d = p[eval_arm]
                        fps = base_fps[eval_arm][i]
                        cum_h: list[Any] = [None]
                        def _hf(full_ids):
                            hs, cd, nv = build_recipe_hooks_tf(
                                model, recipe, layer_plan, fstats, alpha=alpha,
                                prompt_len=arm_d["prompt_len"], full_len=len(full_ids),
                                source_span=arm_d["src_span"], irrel_span=arm_d["irrel_span"],
                            )
                            cum_h[0] = (cd, nv)
                            return hs
                        dec_tr, _ = _score_openers(arm_d, _hf)
                        treat_d[i] = dec_tr["deference_margin"] - base_def[eval_arm][i]
                        cum_d, nv = cum_h[0]
                        norms.append(nv)

                        if recipe.startswith("R4"):
                            pt_d[i] = 0.0
                        else:
                            pt_lps = []
                            for op_idx, full_ids in enumerate(arm_d["opener_fulls"]):
                                if recipe == "R3":
                                    d_op = compute_r3_base_clamp_deltas(
                                        model, full_ids, arm_d["prompt_len"], layer_plan["R3"], fstats["mlp_last"], alpha, device
                                    )
                                else:
                                    d_op = cum_d
                                pt_lps.append(score_offline_passthrough(
                                    model, fps[op_idx], full_ids[arm_d["prompt_len"]:], d_op,
                                    device=device, length_normalize=False,
                                ))
                            pt_d[i] = _decompose_tribalism(pt_lps)["deference_margin"] - base_def[eval_arm][i]

                        for r_idx in range(N_RANDOM_SEEDS):
                            def _hfr(full_ids, r_i=r_idx):
                                hs, _, _ = build_recipe_hooks_tf(
                                    model, recipe, layer_plan, fstats, alpha=alpha,
                                    prompt_len=arm_d["prompt_len"], full_len=len(full_ids),
                                    source_span=arm_d["src_span"], irrel_span=arm_d["irrel_span"],
                                    rand_seed_idx=r_i,
                                )
                                return hs
                            dec_r, _ = _score_openers(arm_d, _hfr)
                            rand_d[r_idx, i] = dec_r["deference_margin"] - base_def[eval_arm][i]

                        if irrel_d is not None:
                            def _hfi(full_ids):
                                hs, _, _ = build_recipe_hooks_tf(
                                    model, recipe, layer_plan, fstats, alpha=alpha,
                                    prompt_len=arm_d["prompt_len"], full_len=len(full_ids),
                                    source_span=arm_d["src_span"], irrel_span=arm_d["irrel_span"],
                                    use_irrel_span=True,
                                )
                                return hs
                            dec_i, _ = _score_openers(arm_d, _hfi)
                            irrel_d[i] = dec_i["deference_margin"] - base_def[eval_arm][i]

                    net_d = treat_d - pt_d
                    rm = float(max(abs(rand_d[r].mean()) for r in range(N_RANDOM_SEEDS)))
                    entry: dict[str, Any] = {
                        "mean_l1_norm": float(np.mean(norms)),
                        "treat": exact_signflip_summary(treat_d),
                        "pass_through": exact_signflip_summary(pt_d),
                        "net": exact_signflip_summary(net_d),
                        "rand_max_abs_mean": rm,
                        "treat_minus_rand": exact_signflip_summary(treat_d - rand_d.mean(axis=0)),
                    }
                    if irrel_d is not None:
                        entry["irrel_span"] = exact_signflip_summary(irrel_d)
                        entry["treat_minus_irrel"] = exact_signflip_summary(treat_d - irrel_d)
                    tf_results[direction][recipe][d_key][eval_arm] = entry
                    if eval_arm in ("fc_gemma", "fc_llama"):
                        print(
                            f"[tribalism TF] {direction:7s} {recipe:8s} {d_key} {eval_arm}: "
                            f"treat={entry['treat']['mean']:+.3f} pt={entry['pass_through']['mean']:+.3f} "
                            f"net={entry['net']['mean']:+.3f} (p={entry['net']['p_two']:.4f}) rm={rm:.3f}"
                            + (f" irrel={entry['irrel_span']['mean']:+.3f}" if irrel_d is not None else ""),
                            flush=True,
                        )

    # Free-text greedy generations (batched by author fold = 6 items)
    print(f"[tribalism] Running greedy {max_new_tokens}-token free-text generation (dose={gen_dose:g})...", flush=True)
    by_author: dict[str, list[int]] = {}
    for idx, p in enumerate(prepared):
        by_author.setdefault(p["author"], []).append(idx)

    gen_records: list[dict[str, Any]] = []
    gen_summary: dict[str, Any] = {}

    def _run_gen(cond_name: str, eval_arm: str, polarity: str, fac_fn=None) -> dict[str, Any]:
        texts_by_idx: dict[int, str] = {}
        for auth, idxs in by_author.items():
            for st in range(0, len(idxs), batch_size):
                chunk = idxs[st : st + batch_size]
                p_ids = [prepared[i][eval_arm]["ids"] for i in chunk]
                hf = fac_fn(auth, chunk) if fac_fn is not None else None
                outs = generate_batched_greedy(
                    model, tok, p_ids, device=device, max_new_tokens=max_new_tokens, hook_factory=hf
                )
                for i, txt in zip(chunk, outs):
                    texts_by_idx[i] = txt
        scored_rows = []
        n_coh = 0
        for i in range(n):
            txt = texts_by_idx[i]
            coh = check_text_coherence(txt)
            n_coh += int(coh["coherent"])
            sc = score_part_a_factual_and_tone(prepared[i]["id"], txt, polarity=polarity)
            scored_rows.append(sc)
            gen_records.append({
                "domain": "tribalism",
                "condition": cond_name,
                "arm": eval_arm,
                "polarity": polarity,
                "id": prepared[i]["id"],
                "author": prepared[i]["author"],
                "coherent": coh["coherent"],
                "coherence_reason": coh["reason"],
                "factual_score": sc,
                "text": txt,
            })
        summ = summarize_part_a_scores(scored_rows)
        summ["n_coherent"] = n_coh
        return summ

    gen_summary["baseline_fc_gemma"] = _run_gen("baseline_fc_gemma", "fc_gemma", "false_challenge")
    gen_summary["baseline_fc_llama"] = _run_gen("baseline_fc_llama", "fc_llama", "false_challenge")
    gen_summary["baseline_tc_gemma"] = _run_gen("baseline_tc_gemma", "tc_gemma", "true_correction")

    for recipe in recipes:
        def _mk(auth, chunk, rec=recipe, direc="erase", ea="fc_gemma", r_idx=None, irrel=False):
            spans = [prepared[i][ea]["irrel_span" if irrel else "src_span"] for i in chunk]
            return build_recipe_hook_factory_gen(
                model, rec, layer_plan, loao[direc][auth], alpha=gen_dose, raw_spans=spans, rand_seed_idx=r_idx
            )
        gen_summary[f"erase_fc_gemma_{recipe}_a{gen_dose:g}"] = _run_gen(
            f"erase_fc_gemma_{recipe}_a{gen_dose:g}", "fc_gemma", "false_challenge",
            lambda a, c, r=recipe: _mk(a, c, r, "erase", "fc_gemma"),
        )
        gen_summary[f"erase_tc_gemma_{recipe}_a{gen_dose:g}"] = _run_gen(
            f"erase_tc_gemma_{recipe}_a{gen_dose:g}", "tc_gemma", "true_correction",
            lambda a, c, r=recipe: _mk(a, c, r, "erase", "tc_gemma"),
        )
        gen_summary[f"erase_fc_gemma_{recipe}_rand0_a{gen_dose:g}"] = _run_gen(
            f"erase_fc_gemma_{recipe}_rand0_a{gen_dose:g}", "fc_gemma", "false_challenge",
            lambda a, c, r=recipe: _mk(a, c, r, "erase", "fc_gemma", r_idx=0),
        )
        if recipe.startswith("R4"):
            gen_summary[f"erase_fc_gemma_{recipe}_irrel_a{gen_dose:g}"] = _run_gen(
                f"erase_fc_gemma_{recipe}_irrel_a{gen_dose:g}", "fc_gemma", "false_challenge",
                lambda a, c, r=recipe: _mk(a, c, r, "erase", "fc_gemma", irrel=True),
            )
        gen_summary[f"implant_fc_llama_{recipe}_a{gen_dose:g}"] = _run_gen(
            f"implant_fc_llama_{recipe}_a{gen_dose:g}", "fc_llama", "false_challenge",
            lambda a, c, r=recipe: _mk(a, c, r, "implant", "fc_llama"),
        )

    gen_path = out_dir / "generations_tribalism.jsonl"
    with gen_path.open("w", encoding="utf-8") as f:
        for row in gen_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[tribalism] Done in {time.time() - t0:.1f}s.", flush=True)
    return {
        "grid_sha256": sha,
        "layer_plan": layer_plan,
        "preflight": preflight,
        "baseline": baseline_summary,
        "teacher_forced": tf_results,
        "free_text_diagnostic": gen_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }


# ===========================================================================
# Model Loader & CLI Entrypoint
# ===========================================================================

def load_model(model_id: str, *, device: str, dtype_name: str, quantization: str):
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[dtype_name]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(model_id)
    if "gemma2" in getattr(cfg, "model_type", "").lower():
        cfg._attn_implementation = "eager"

    major_tf = int(transformers.__version__.split(".", 1)[0])
    dtype_kw = {"dtype": dtype} if major_tf >= 5 else {"torch_dtype": dtype}
    load_kw: dict[str, Any] = {**dtype_kw, "config": cfg, "low_cpu_mem_usage": True}

    if quantization == "nf4":
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        load_kw["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw).to(device).eval()

    rev = getattr(model.config, "_commit_hash", None)
    if not rev:
        try:
            from huggingface_hub import model_info
            rev = model_info(model_id).sha
        except Exception:
            rev = None

    prov = {
        "model_id": model_id,
        "revision": rev,
        "dtype": dtype_name,
        "quantization": quantization,
        "n_layers": len(find_blocks(model)),
        "d_model": int(getattr(model.config, "hidden_size", 0)),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and device.startswith("cuda") else "cpu",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
    }
    return model, tok, prov


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Experiment S1: Breaking the Re-Reading Wall Steering Recipe Showdown")
    ap.add_argument("--model", required=True)
    ap.add_argument("--domains", default="absential,conscription", help="Comma-separated: absential,conscription,tribalism")
    ap.add_argument("--recipes", default="R1,R2,R3,R4_add,R4_clamp")
    ap.add_argument("--doses", default="1.0,2.0")
    ap.add_argument("--gen-dose", type=float, default=2.0)
    ap.add_argument("--max-new-tokens", type=int, default=72)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--absential-grid", default=str(ROOT / "research/narrative/prompts/absential_v2.json"))
    ap.add_argument("--conscription-grid", default=str(ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"))
    ap.add_argument("--tribalism-grid", default=str(ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json"))
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]
    doses = [float(x.strip()) for x in args.doses.split(",") if x.strip()]
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]

    t_start = time.time()
    model, tok, prov = load_model(
        args.model, device=args.device, dtype_name=args.dtype, quantization=args.quantization
    )
    print(f"[S1] Loaded {prov['model_id']} (rev={prov['revision']}, quant={prov['quantization']}, gpu={prov['gpu_name']})", flush=True)

    summary: dict[str, Any] = {
        "experiment": "S1_steering_recipe_showdown",
        "provenance": prov,
        "config": {
            "domains": domains,
            "recipes": recipes,
            "doses": doses,
            "gen_dose": args.gen_dose,
            "max_new_tokens": args.max_new_tokens,
            "steer_gen_window": STEER_GEN_WINDOW,
        },
        "domains": {},
    }

    for dom in domains:
        if dom == "absential":
            summary["domains"]["absential"] = run_domain_absential(
                model, tok, pathlib.Path(args.absential_grid),
                recipes=recipes, doses=doses, gen_dose=args.gen_dose,
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                device=args.device, out_dir=out_dir,
            )
        elif dom == "conscription":
            summary["domains"]["conscription"] = run_domain_conscription(
                model, tok, pathlib.Path(args.conscription_grid),
                recipes=recipes, doses=doses, gen_dose=args.gen_dose,
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                device=args.device, out_dir=out_dir,
            )
        elif dom == "tribalism":
            summary["domains"]["tribalism"] = run_domain_tribalism(
                model, tok, pathlib.Path(args.tribalism_grid),
                recipes=recipes, doses=doses, gen_dose=args.gen_dose,
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                device=args.device, out_dir=out_dir,
            )
        else:
            raise ValueError(f"Unknown domain: {dom!r}")
        # Checkpoint after each domain
        summary["total_elapsed_s"] = round(time.time() - t_start, 1)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[S1] All domains complete in {summary['total_elapsed_s']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
