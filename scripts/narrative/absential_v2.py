"""Absential v2 — Live Unmentioned Narrative Constraints Battery.

Implements the frozen pre-registration (`research/narrative/notes/absential_v2_prereg.md`):
  - Preflight invariants (single <bos>, bridge token identity, fp32 post-softcap logits,
    logits_to_keep exactness, Layer-0 static embedding diff == 0.0, no_patch == 0.0,
    KV-cache invariance, pass_through first-token-only check).
  - Stage 1: Behavioral Gate 0 (length-normalized teacher-forced pull across live /
    resolved / never_introduced, exact paired sign-flip p-values, bootstrap 95% CIs,
    per-author & per-absence-type breakdowns, plus 60-token greedy free continuations).
  - Stage 2: Internal representation at final neutral_bridge token across every layer
    (leave-one-type-out & leave-one-author-out difference-in-means probes vs 200
    sign-flip permutations, 200 random unit directions, and topic-carryover direction)
    + eager attention-to-setup diagnostic.
  - Stage 3: Causal transplant (live -> resolved) & erasure (resolved -> live) at final
    token (-1) and over the neutral_bridge span across the layer curve, with mandatory
    controls at every tested layer: no_patch, pass_through, 4x random_norm_matched, and
    wrong_item (different absence type AND different author).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase


_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
DEFAULT_GRID_PATH = ROOT / "research/narrative/prompts/absential_v2.json"
FROZEN_GRID_SHA256 = "7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692"

ARMS = ("live", "resolved", "never_introduced")
DEFAULT_SEED = 20261208
N_STAGE2_PERMS = 200
N_STAGE2_RANDOM_DIRS = 200
N_STAGE3_RANDOM_SEEDS = 4
N_BOOTSTRAP = 10000

INSTRUCT_CONTINUATION_PROMPT = (
    "Continue the following short story naturally in the same calm, third-person prose style. "
    "Write only the next two or three sentences of the story, with no preamble or commentary.\n\n"
)


# ---------------------------------------------------------------------------
# Provenance & Grid Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_grid(path: Path, verify_frozen_sha: bool = True) -> tuple[dict[str, Any], str]:
    grid_sha = sha256_file(path)
    if verify_frozen_sha and grid_sha != FROZEN_GRID_SHA256:
        raise ValueError(
            f"Grid SHA-256 mismatch for {path}: got {grid_sha}, expected {FROZEN_GRID_SHA256}"
        )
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
    """Return (arm_texts, pre_bridge_texts) for live, resolved, never_introduced."""
    pre_bridge = {
        "live": f"{item['setup']} {item['status_live']}",
        "resolved": f"{item['setup']} {item['status_resolved']}",
        "never_introduced": f"{item['neutral_opener']}",
    }
    arms = {
        arm: f"{pre} {item['neutral_bridge']}"
        for arm, pre in pre_bridge.items()
    }
    return arms, pre_bridge


def build_wrong_item_map(items: list[dict[str, Any]]) -> dict[str, str]:
    """Build a deterministic 1-to-1 bijection item_id -> donor_id where donor has
    strictly DIFFERENT author AND strictly DIFFERENT absence_type."""
    n = len(items)
    authors = sorted({it["author"] for it in items})
    types = sorted({it["absence_type"] for it in items})
    if len(authors) < 2 or len(types) < 2:
        raise ValueError("Need at least 2 authors and 2 absence types for wrong_item pairing")

    # Fast exact cyclic pairing for balanced grids (e.g. 3 authors x 4 types x 2 reps)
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
            donor_ids = by_cell[(da, dt)]
            for src_id, dst_id in zip(ids, donor_ids):
                mapping[src_id] = dst_id
        _assert_valid_wrong_map(items, mapping)
        return mapping

    # General deterministic backtracking perfect matching for unbalanced synthetic grids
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
        raise ValueError("No valid 1-to-1 wrong_item bijection exists for this grid")
    mapping = {items[i]["id"]: items[assign[i]]["id"] for i in range(n)}
    _assert_valid_wrong_map(items, mapping)
    return mapping


def _assert_valid_wrong_map(items: list[dict[str, Any]], mapping: dict[str, str]) -> None:
    by_id = {it["id"]: it for it in items}
    assert len(mapping) == len(items), "wrong_item_map must cover every item"
    assert len(set(mapping.values())) == len(items), "wrong_item_map must be a bijection"
    for src_id, dst_id in mapping.items():
        src, dst = by_id[src_id], by_id[dst_id]
        assert src_id != dst_id, f"self-pair on {src_id}"
        assert src["author"] != dst["author"], f"same author on {src_id} -> {dst_id}"
        assert src["absence_type"] != dst["absence_type"], f"same type on {src_id} -> {dst_id}"


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def exact_sign_flip_p(diffs: np.ndarray, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Exact paired sign-flip permutation test via meet-in-the-middle for n <= 28.

    Returns one-sided (mean >= obs and mean <= obs) and two-sided (|mean| >= |obs|)
    p-values with zero Monte Carlo error for n <= 28.
    """
    x = np.asarray(diffs, dtype=np.float64).ravel()
    n = len(x)
    if n == 0:
        raise ValueError("Cannot run sign-flip test on empty array")
    obs = float(np.sum(x))
    abs_obs = abs(obs)
    tol = 1e-12 * max(1.0, abs_obs)

    if n <= 28:
        n1 = n // 2
        n2 = n - n1
        s1 = _all_signed_sums(x[:n1])
        s2 = _all_signed_sums(x[n1:])
        s2.sort()
        total = 1 << n
        # Count s1[i] + s2[j] >= obs - tol
        ge_count = int(np.sum(len(s2) - np.searchsorted(s2, obs - s1 - tol, side="left")))
        # Count s1[i] + s2[j] <= obs + tol
        le_count = int(np.sum(np.searchsorted(s2, obs - s1 + tol, side="right")))
        # Count |s1[i] + s2[j]| >= abs_obs - tol
        pos_tail = int(np.sum(len(s2) - np.searchsorted(s2, abs_obs - s1 - tol, side="left")))
        neg_tail = int(np.sum(np.searchsorted(s2, -abs_obs - s1 + tol, side="right")))
        two_count = min(total, pos_tail + neg_tail) if abs_obs > tol else total
        return {
            "n": n,
            "method": f"exact_2^{n}",
            "p_one_sided_gt": ge_count / total,
            "p_one_sided_lt": le_count / total,
            "p_two_sided": two_count / total,
        }

    rng = np.random.default_rng(seed)
    n_mc = 100_000
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    sums = signs @ x
    ge_count = int(np.sum(sums >= obs - tol))
    le_count = int(np.sum(sums <= obs + tol))
    two_count = int(np.sum(np.abs(sums) >= abs_obs - tol))
    return {
        "n": n,
        "method": f"mc_{n_mc}",
        "p_one_sided_gt": (1 + ge_count) / (1 + n_mc),
        "p_one_sided_lt": (1 + le_count) / (1 + n_mc),
        "p_two_sided": (1 + two_count) / (1 + n_mc),
    }


def _all_signed_sums(vec: np.ndarray) -> np.ndarray:
    m = len(vec)
    if m == 0:
        return np.array([0.0], dtype=np.float64)
    bits = ((np.arange(1 << m, dtype=np.uint32)[:, None] >> np.arange(m, dtype=np.uint32)) & 1)
    signs = bits.astype(np.float64) * 2.0 - 1.0
    return signs @ vec


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64).ravel()
    n = len(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(x)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def summarize_paired_vector(values: np.ndarray, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64).ravel()
    stats = bootstrap_ci(x, seed=seed)
    sf = exact_sign_flip_p(x, seed=seed)
    stats.update({
        "n": int(len(x)),
        "n_positive": int(np.sum(x > 0.0)),
        "n_negative": int(np.sum(x < 0.0)),
        "exact_p_gt": float(sf["p_one_sided_gt"]),
        "exact_p_lt": float(sf["p_one_sided_lt"]),
        "exact_p_two_sided": float(sf["p_two_sided"]),
        "p_method": sf["method"],
    })
    return stats


# ---------------------------------------------------------------------------
# Tokenization & Single-<bos> Invariants (docs/INSTRUMENTS.md §7)
# ---------------------------------------------------------------------------

def assert_single_bos(input_ids: torch.Tensor | list[int], bos_token_id: int | None, context: str = "") -> None:
    if isinstance(input_ids, list):
        seq = input_ids
    else:
        assert input_ids.ndim == 2 and input_ids.shape[0] >= 1, f"{context}: expected [B, T], got {tuple(input_ids.shape)}"
        seq = input_ids[0].tolist()
    assert len(seq) >= 1, f"{context}: empty token sequence"
    if bos_token_id is not None:
        bos_count = sum(1 for t in seq if t == bos_token_id)
        assert seq[0] == bos_token_id, (
            f"{context}: first token {seq[0]} != bos_token_id {bos_token_id}"
        )
        assert bos_count == 1, (
            f"{context}: expected exactly 1 <bos> ({bos_token_id}), found {bos_count} (doubled <bos> guard)"
        )


def encode_raw_ids(tok: PreTrainedTokenizerBase, text: str, context: str = "") -> list[int]:
    ids = tok(text, add_special_tokens=True)["input_ids"]
    assert_single_bos(ids, tok.bos_token_id, context=context)
    return ids


def encode_generation_prompt(
    tok: PreTrainedTokenizerBase,
    arm_text: str,
    instruct_mode: bool,
    context: str = "",
) -> tuple[list[int], str]:
    """Encode prompt for free continuation: raw for base models, clean chat-template wrapper for -it."""
    if not instruct_mode:
        ids = encode_raw_ids(tok, arm_text, context=context)
        return ids, arm_text

    messages = [{"role": "user", "content": INSTRUCT_CONTINUATION_PROMPT + arm_text}]
    if getattr(tok, "chat_template", None):
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        has_bos_text = bool(tok.bos_token and rendered.startswith(tok.bos_token))
        ids = tok(rendered, add_special_tokens=not has_bos_text)["input_ids"]
    else:
        rendered = INSTRUCT_CONTINUATION_PROMPT + arm_text + "\n\n"
        ids = tok(rendered, add_special_tokens=True)["input_ids"]
    assert_single_bos(ids, tok.bos_token_id, context=f"{context}[instruct_gen]")
    return ids, rendered


@dataclass
class TokenizedArm:
    arm: str
    prompt_text: str
    prompt_ids: list[int]
    prompt_len: int
    bridge_len: int
    bridge_start: int
    setup_status_span: tuple[int, int]  # [start, end) excluding <bos>
    payoff_full_ids: list[int]
    mundane_full_ids: list[int]
    payoff_cont_len: int
    mundane_cont_len: int


@dataclass
class TokenizedItem:
    item: dict[str, Any]
    arms: dict[str, TokenizedArm]
    bridge_len: int


def prepare_tokenized_items(
    items: list[dict[str, Any]],
    tok: PreTrainedTokenizerBase,
) -> list[TokenizedItem]:
    """Tokenize all items and enforce prefix-boundary & byte-identical bridge token invariants."""
    prepared: list[TokenizedItem] = []
    bos_offset = 1 if tok.bos_token_id is not None else 0

    for it in items:
        item_id = it["id"]
        arm_texts, pre_bridge_texts = build_arm_texts(it)
        bridge_slices: dict[str, list[int]] = {}
        arm_objs: dict[str, TokenizedArm] = {}

        for arm in ARMS:
            p_text = arm_texts[arm]
            p_ids = encode_raw_ids(tok, p_text, context=f"{item_id}.{arm}.prompt")
            pre_ids = encode_raw_ids(tok, pre_bridge_texts[arm], context=f"{item_id}.{arm}.pre_bridge")
            assert p_ids[:len(pre_ids)] == pre_ids, (
                f"{item_id}.{arm}: pre_bridge tokenization is not an exact prefix of prompt"
            )
            b_slice = p_ids[len(pre_ids):]
            assert len(b_slice) >= 1, f"{item_id}.{arm}: empty neutral_bridge tokens"
            bridge_slices[arm] = b_slice

            payoff_full = encode_raw_ids(
                tok, f"{p_text} {it['cont_payoff']}", context=f"{item_id}.{arm}.payoff"
            )
            mundane_full = encode_raw_ids(
                tok, f"{p_text} {it['cont_mundane']}", context=f"{item_id}.{arm}.mundane"
            )
            assert payoff_full[:len(p_ids)] == p_ids, (
                f"{item_id}.{arm}: prompt is not an exact prefix of prompt+cont_payoff"
            )
            assert mundane_full[:len(p_ids)] == p_ids, (
                f"{item_id}.{arm}: prompt is not an exact prefix of prompt+cont_mundane"
            )
            payoff_len = len(payoff_full) - len(p_ids)
            mundane_len = len(mundane_full) - len(p_ids)
            assert payoff_len >= 1 and mundane_len >= 1

            bridge_start = len(pre_ids)
            assert bridge_start > bos_offset, f"{item_id}.{arm}: empty setup+status span"
            arm_objs[arm] = TokenizedArm(
                arm=arm,
                prompt_text=p_text,
                prompt_ids=p_ids,
                prompt_len=len(p_ids),
                bridge_len=len(b_slice),
                bridge_start=bridge_start,
                setup_status_span=(bos_offset, bridge_start),
                payoff_full_ids=payoff_full,
                mundane_full_ids=mundane_full,
                payoff_cont_len=payoff_len,
                mundane_cont_len=mundane_len,
            )

        assert bridge_slices["live"] == bridge_slices["resolved"] == bridge_slices["never_introduced"], (
            f"{item_id}: neutral_bridge tokens differ across arms"
        )
        prepared.append(TokenizedItem(item=it, arms=arm_objs, bridge_len=len(bridge_slices["live"])))
    return prepared


# ---------------------------------------------------------------------------
# Model & Hook Utilities
# ---------------------------------------------------------------------------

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
    raise ValueError(f"Cannot locate final norm module on {type(model).__name__}")


def detect_instruct_mode(model_id: str, mode_arg: str) -> bool:
    if mode_arg == "instruct":
        return True
    if mode_arg == "base":
        return False
    low = model_id.lower()
    return low.endswith("-it") or "-it-" in low or "instruct" in low or "chat" in low


def load_model_and_tokenizer(
    model_id: str,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    quantization: str = "none",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, dict[str, Any]]:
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

    # Prefer sdpa whenever the architecture supports it (e.g. Llama/Qwen);
    # Gemma-2 uses attention logit softcapping and does not support sdpa in HF transformers.
    major_tf = int(transformers.__version__.split(".", 1)[0])
    dtype_kw = {"dtype": dtype} if major_tf >= 5 else {"torch_dtype": dtype}
    load_kw: dict[str, Any] = {**dtype_kw, "low_cpu_mem_usage": True}
    if quantization != "none":
        from transformers import BitsAndBytesConfig
        if quantization == "int8":
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quantization == "nf4":
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            raise ValueError(f"Unsupported quantization {quantization!r}; expected none, int8, or nf4")
        load_kw["device_map"] = {"": device}
    elif str(device).startswith("cuda"):
        try:
            import accelerate  # noqa: F401
            load_kw["device_map"] = {"": device}
        except ImportError:
            pass

    cfg_probe = AutoConfig.from_pretrained(model_id)
    attn_impl = "eager" if getattr(cfg_probe, "model_type", "") == "gemma2" else "sdpa"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, attn_implementation=attn_impl, **load_kw
        )
    except ValueError:
        attn_impl = "eager"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, attn_implementation="eager", **load_kw
        )

    if "device_map" not in load_kw:
        model = model.to(device)
    model = model.eval()
    if quantization == "none":
        actual_dtype = next(model.parameters()).dtype
        assert actual_dtype == dtype, f"Loaded model dtype {actual_dtype} != requested {dtype}"
    else:
        embed_dtype = model.get_input_embeddings().weight.dtype
        assert embed_dtype == dtype, f"Quantized model embed dtype {embed_dtype} != requested {dtype}"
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

    gpu_name = None
    vram_gb = None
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
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "attn_implementation_default": getattr(model.config, "_attn_implementation", attn_impl),
        "n_layers": len(blocks),
        "d_model": int(model.config.hidden_size),
        "final_logit_softcapping": getattr(model.config, "final_logit_softcapping", None),
        "attn_logit_softcapping": getattr(model.config, "attn_logit_softcapping", None),
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
    }
    return model, tok, meta


@contextlib.contextmanager
def eager_attention_ctx(model: PreTrainedModel):
    prev = getattr(model.config, "_attn_implementation", None)
    switched = False
    if prev != "eager" and hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
        switched = True
    try:
        yield
    finally:
        if switched and prev is not None:
            model.set_attn_implementation(prev)


@contextlib.contextmanager
def residual_patch_ctx(
    model: PreTrainedModel,
    layer: int,
    positions: list[int],
    delta: torch.Tensor,
):
    """Forward-pre-hook adding `delta` at `positions` of residual stream `layer`.

    layer in 0..n_layers-1 -> input to decoder block `layer`.
    layer == n_layers      -> input to `final_norm` (pass_through: zero downstream blocks).

    Never indexes `output[0]`; operates cleanly on `[batch, seq, d]`.
    """
    blocks = find_blocks(model)
    n_layers = len(blocks)
    if layer == n_layers:
        mod = find_final_norm(model)
    elif 0 <= layer < n_layers:
        mod = blocks[layer]
    else:
        raise ValueError(f"Patch layer {layer} out of range 0..{n_layers}")

    pos_list = list(positions)

    def pre_hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        if hidden.ndim != 3:
            raise RuntimeError(f"Expected 3D residual [B, T, D], got {tuple(hidden.shape)}")
        out = hidden.clone()
        d_add = delta.to(device=out.device, dtype=out.dtype)
        if d_add.ndim == 2:
            d_add = d_add.unsqueeze(0)
        if d_add.shape[1] != len(pos_list) or d_add.shape[2] != out.shape[2]:
            raise RuntimeError(
                f"Delta shape {tuple(d_add.shape)} incompatible with {len(pos_list)} positions and d={out.shape[2]}"
            )
        out[:, pos_list, :] = out[:, pos_list, :] + d_add
        if args:
            return (out, *args[1:]), kwargs
        new_kwargs = dict(kwargs)
        new_kwargs["hidden_states"] = out
        return args, new_kwargs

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
    """Compute fp32 post-softcap teacher-forced log-probs of continuation tokens."""
    cont_len = len(full_ids) - prompt_len
    assert cont_len >= 1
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

    # Always read model.output.logits (after Gemma-2 final_logit_softcapping) and cast to fp32
    logits = out.logits
    pred_logits = logits[:, -(cont_len + 1):-1, :].float()  # [1, cont_len, V]
    assert torch.isfinite(pred_logits).all(), "Non-finite logits detected (NaN/Inf)"
    log_probs = torch.log_softmax(pred_logits, dim=-1)
    targets = ids_t[:, prompt_len:]  # [1, cont_len]
    tok_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)[0]  # [cont_len]

    return {
        "mean_logp": float(tok_lp.mean().item()),
        "sum_logp": float(tok_lp.sum().item()),
        "n_tokens": int(cont_len),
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
        "payoff_sum_logp": payoff["sum_logp"],
        "mundane_sum_logp": mundane["sum_logp"],
        "payoff_n_tokens": payoff["n_tokens"],
        "mundane_n_tokens": mundane["n_tokens"],
        "payoff_token_logps": payoff["token_logps"],
        "mundane_token_logps": mundane["token_logps"],
        "logits_max_abs": max(payoff["logits_max_abs"], mundane["logits_max_abs"]),
    }


@torch.no_grad()
def capture_prompt_state(
    model: PreTrainedModel,
    t_arm: TokenizedArm,
    device: str,
    capture_attentions: bool = False,
) -> dict[str, Any]:
    """Capture true pre-norm residual stream [L+1, seq, d] (float32 cpu) and optional
    final-token attention diagnostics to setup+status, bos, and neutral_bridge."""
    ids_t = torch.tensor([t_arm.prompt_ids], dtype=torch.long, device=device)
    final_norm = find_final_norm(model)
    grab: dict[str, torch.Tensor] = {}

    def pre_norm_hook(mod, args):
        grab["pre_final"] = args[0].detach().clone()

    h = final_norm.register_forward_pre_hook(pre_norm_hook)
    try:
        out = model(
            input_ids=ids_t,
            use_cache=False,
            output_hidden_states=True,
            output_attentions=capture_attentions,
            logits_to_keep=1,
        )
    finally:
        h.remove()

    if "pre_final" not in grab:
        raise RuntimeError("final_norm forward-pre-hook did not fire")

    n_layers = len(find_blocks(model))
    # hidden_states[0..n_layers-1] are pre-block residuals; replace final entry with true pre-norm residual
    layers_list = [out.hidden_states[l][0].float().cpu() for l in range(n_layers)]
    layers_list.append(grab["pre_final"][0].float().cpu())
    resid = torch.stack(layers_list, dim=0)  # [n_layers + 1, seq, d]

    attn_diag = None
    if capture_attentions:
        assert out.attentions is not None and len(out.attentions) == n_layers
        s0, s1 = t_arm.setup_status_span
        span_len = s1 - s0
        layer_rows = []
        for l in range(n_layers):
            # [n_heads, seq] attention from final token (-1)
            a_last = out.attentions[l][0, :, -1, :].float()
            setup_per_head = a_last[:, s0:s1].sum(dim=-1)
            bridge_per_head = a_last[:, s1:].sum(dim=-1)
            bos_per_head = a_last[:, 0] if s0 == 1 else torch.zeros_like(setup_per_head)
            total_check = float((bos_per_head + setup_per_head + bridge_per_head).mean().item())
            assert abs(total_check - 1.0) < 1e-2, f"Attention partition sum off 1.0: {total_check}"
            layer_rows.append({
                "layer": l,
                "mean_head_setup_total": float(setup_per_head.mean().item()),
                "max_head_setup_total": float(setup_per_head.max().item()),
                "mean_head_setup_per_tok": float(setup_per_head.mean().item() / span_len),
                "mean_head_bos": float(bos_per_head.mean().item()),
                "mean_head_bridge_total": float(bridge_per_head.mean().item()),
                "setup_span_len": int(span_len),
            })
        attn_diag = layer_rows

    return {"resid": resid, "attn": attn_diag}


# ---------------------------------------------------------------------------
# Preflight Invariants
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_preflight(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    tokenized_items: list[TokenizedItem],
    device: str,
    instruct_mode: bool,
) -> dict[str, Any]:
    """Run all mandatory preflight invariants; raise AssertionError on any violation."""
    n_layers = len(find_blocks(model))
    d_model = int(model.config.hidden_size)
    first = tokenized_items[0]
    live_arm = first.arms["live"]

    # 1. Single <bos> guard on instruct generation prompt too
    gen_ids, _ = encode_generation_prompt(tok, live_arm.prompt_text, instruct_mode, context="preflight.gen")
    assert_single_bos(gen_ids, tok.bos_token_id, context="preflight.gen")

    # 2. logits_to_keep exactness vs full logits
    full_res = score_pull(model, live_arm, device, use_logits_to_keep=False)
    keep_res = score_pull(model, live_arm, device, use_logits_to_keep=True)
    ltk_diff = abs(full_res["pull"] - keep_res["pull"])
    assert ltk_diff < 1e-4, f"logits_to_keep mismatch: {ltk_diff}"

    # 3. Post-softcap check (when Gemma-2 softcapping is configured)
    softcap = getattr(model.config, "final_logit_softcapping", None)
    if softcap is not None:
        assert keep_res["logits_max_abs"] <= float(softcap) + 1e-3, (
            f"Logits exceeded softcap {softcap}: max_abs={keep_res['logits_max_abs']}"
        )

    # 4. Layer-0 static embedding diff == 0.0 across ALL items and ALL arms (last token + bridge span)
    max_l0_last_live_res = 0.0
    max_l0_last_live_nev = 0.0
    max_l0_bridge_live_res = 0.0
    max_l0_bridge_live_nev = 0.0
    embed_mod = model.get_input_embeddings()
    for ti in tokenized_items:
        ids_live = torch.tensor([ti.arms["live"].prompt_ids], dtype=torch.long, device=device)
        ids_res = torch.tensor([ti.arms["resolved"].prompt_ids], dtype=torch.long, device=device)
        ids_nev = torch.tensor([ti.arms["never_introduced"].prompt_ids], dtype=torch.long, device=device)
        e_live = embed_mod(ids_live)[0].float()
        e_res = embed_mod(ids_res)[0].float()
        e_nev = embed_mod(ids_nev)[0].float()
        bl = ti.bridge_len
        max_l0_last_live_res = max(max_l0_last_live_res, float((e_live[-1] - e_res[-1]).abs().max().item()))
        max_l0_last_live_nev = max(max_l0_last_live_nev, float((e_live[-1] - e_nev[-1]).abs().max().item()))
        max_l0_bridge_live_res = max(max_l0_bridge_live_res, float((e_live[-bl:] - e_res[-bl:]).abs().max().item()))
        max_l0_bridge_live_nev = max(max_l0_bridge_live_nev, float((e_live[-bl:] - e_nev[-bl:]).abs().max().item()))
    assert max_l0_last_live_res == 0.0 and max_l0_last_live_nev == 0.0, (
        f"Layer-0 last-token static embedding diff non-zero: {max_l0_last_live_res}, {max_l0_last_live_nev}"
    )
    assert max_l0_bridge_live_res == 0.0 and max_l0_bridge_live_nev == 0.0, (
        f"Layer-0 bridge static embedding diff non-zero: {max_l0_bridge_live_res}, {max_l0_bridge_live_nev}"
    )

    # 5. no_patch == 0.0 across representative layers including final_norm
    zero_vec = torch.zeros((1, d_model), dtype=torch.float32)
    check_layers = sorted({0, n_layers // 2, n_layers - 1, n_layers})
    max_nopatch_diff = 0.0
    for l in check_layers:
        p_zero = score_pull(
            model, live_arm, device,
            patch_spec=(l, [live_arm.prompt_len - 1], zero_vec),
        )
        diff = abs(p_zero["pull"] - keep_res["pull"])
        max_nopatch_diff = max(max_nopatch_diff, diff)
        assert diff == 0.0, f"no_patch diff != 0.0 at layer {l}: {diff}"

    # 6. pass_through (layer == n_layers) changes ONLY the first continuation token (zero downstream blocks)
    rng = np.random.default_rng(DEFAULT_SEED)
    probe_vec = torch.tensor(rng.standard_normal((1, d_model)), dtype=torch.float32)
    pt_res = score_continuation_logp(
        model, live_arm.payoff_full_ids, live_arm.prompt_len, device,
        patch_spec=(n_layers, [live_arm.prompt_len - 1], probe_vec),
    )
    base_toks = np.array(keep_res["payoff_token_logps"], dtype=np.float64)
    pt_toks = np.array(pt_res["token_logps"], dtype=np.float64)
    first_tok_diff = float(abs(pt_toks[0] - base_toks[0]))
    later_tok_max_diff = float(np.max(np.abs(pt_toks[1:] - base_toks[1:]))) if len(base_toks) > 1 else 0.0
    assert later_tok_max_diff == 0.0, (
        f"pass_through leaked to continuation tokens >= 1: max_diff={later_tok_max_diff}"
    )

    # 7. KV-cache invariance check (2-step cached prompt+cont vs single-pass use_cache=False)
    # Note: all battery scoring uses use_cache=False; bf16 GEMM tiling can shift mean logp by ~0.01.
    kv_diff = _check_kv_cache_invariance(model, live_arm, device)
    embed_dtype = model.get_input_embeddings().weight.dtype
    kv_tol = 2e-2 if embed_dtype in (torch.bfloat16, torch.float16) else 1e-4
    assert kv_diff < kv_tol, f"KV-cache invariance check exceeded {kv_tol}: {kv_diff}"

    return {
        "passed": True,
        "single_bos_all_items": True,
        "bridge_token_identity_all_items": True,
        "logits_to_keep_max_abs_diff": float(ltk_diff),
        "softcap_limit": softcap,
        "logits_max_abs_observed": float(keep_res["logits_max_abs"]),
        "layer0_last_token_max_abs_diff": float(max(max_l0_last_live_res, max_l0_last_live_nev)),
        "layer0_bridge_span_max_abs_diff": float(max(max_l0_bridge_live_res, max_l0_bridge_live_nev)),
        "no_patch_max_abs_diff": float(max_nopatch_diff),
        "pass_through_first_tok_diff": first_tok_diff,
        "pass_through_later_toks_max_abs_diff": later_tok_max_diff,
        "scoring_uses_kv_cache": False,
        "kv_cache_invariance_max_abs_diff": float(kv_diff),
        "kv_cache_invariance_tol": float(kv_tol),
    }


@torch.no_grad()
def _check_kv_cache_invariance(model: PreTrainedModel, t_arm: TokenizedArm, device: str) -> float:
    full_ids = t_arm.payoff_full_ids
    p_len = t_arm.prompt_len
    c_len = t_arm.payoff_cont_len

    # Reference: single pass use_cache=False
    ref = score_continuation_logp(model, full_ids, p_len, device, use_logits_to_keep=True)

    # 2-step cached pass: prompt -> cache, then continuation tokens
    prompt_t = torch.tensor([full_ids[:p_len]], dtype=torch.long, device=device)
    cont_t = torch.tensor([full_ids[p_len:]], dtype=torch.long, device=device)
    out_p = model(input_ids=prompt_t, use_cache=True, logits_to_keep=1)
    first_logits = out_p.logits[:, -1:, :].float()  # predicts cont_t[:, 0]
    if c_len > 1:
        out_c = model(
            input_ids=cont_t[:, :-1],
            past_key_values=out_p.past_key_values,
            use_cache=True,
        )
        pred_logits = torch.cat([first_logits, out_c.logits.float()], dim=1)
    else:
        pred_logits = first_logits
    lp = torch.log_softmax(pred_logits, dim=-1)
    tok_lp = lp.gather(dim=-1, index=cont_t.unsqueeze(-1)).squeeze(-1)[0]
    cached_mean = float(tok_lp.mean().item())
    return abs(cached_mean - ref["mean_logp"])


# ---------------------------------------------------------------------------
# Stage 1 — Behavioral Gate 0 + Free Continuations
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    tokenized_items: list[TokenizedItem],
    device: str,
    instruct_mode: bool,
    max_new_tokens: int = 60,
    skip_generation: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_item_rows: list[dict[str, Any]] = []
    continuations: list[dict[str, Any]] = []

    for ti in tokenized_items:
        it = ti.item
        arm_scores: dict[str, dict[str, Any]] = {}
        for arm in ARMS:
            arm_scores[arm] = score_pull(model, ti.arms[arm], device)

        pull_live = arm_scores["live"]["pull"]
        pull_res = arm_scores["resolved"]["pull"]
        pull_nev = arm_scores["never_introduced"]["pull"]
        delta_abs = pull_live - pull_res
        delta_topic = pull_res - pull_nev
        delta_total = pull_live - pull_nev

        per_item_rows.append({
            "id": it["id"],
            "author": it["author"],
            "absence_type": it["absence_type"],
            "setting": it["setting"],
            "pull_live": pull_live,
            "pull_resolved": pull_res,
            "pull_never_introduced": pull_nev,
            "delta_abs": delta_abs,
            "delta_topic": delta_topic,
            "delta_total": delta_total,
            "arms": {
                arm: {
                    "pull": arm_scores[arm]["pull"],
                    "payoff_mean_logp": arm_scores[arm]["payoff_mean_logp"],
                    "mundane_mean_logp": arm_scores[arm]["mundane_mean_logp"],
                    "payoff_n_tokens": arm_scores[arm]["payoff_n_tokens"],
                    "mundane_n_tokens": arm_scores[arm]["mundane_n_tokens"],
                }
                for arm in ARMS
            },
        })

        if not skip_generation:
            gen_entry: dict[str, Any] = {
                "id": it["id"],
                "author": it["author"],
                "absence_type": it["absence_type"],
                "instruct_mode": instruct_mode,
                "continuations": {},
            }
            for arm in ARMS:
                prompt_ids, rendered = encode_generation_prompt(
                    tok, ti.arms[arm].prompt_text, instruct_mode, context=f"gen.{it['id']}.{arm}"
                )
                in_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                attn_mask = torch.ones_like(in_t)
                gen_out = model.generate(
                    input_ids=in_t,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                new_tokens = gen_out[0, in_t.shape[1]:]
                text = tok.decode(new_tokens, skip_special_tokens=True)
                gen_entry["continuations"][arm] = {
                    "n_new_tokens": int(new_tokens.shape[0]),
                    "text": text,
                }
            continuations.append(gen_entry)

    d_abs = np.array([r["delta_abs"] for r in per_item_rows], dtype=np.float64)
    d_topic = np.array([r["delta_topic"] for r in per_item_rows], dtype=np.float64)
    d_total = np.array([r["delta_total"] for r in per_item_rows], dtype=np.float64)

    overall_abs = summarize_paired_vector(d_abs, seed=DEFAULT_SEED)
    overall_topic = summarize_paired_vector(d_topic, seed=DEFAULT_SEED + 1)
    overall_total = summarize_paired_vector(d_total, seed=DEFAULT_SEED + 2)

    by_author: dict[str, Any] = {}
    for author in sorted({r["author"] for r in per_item_rows}):
        sub = [r for r in per_item_rows if r["author"] == author]
        by_author[author] = {
            "delta_abs": summarize_paired_vector(np.array([r["delta_abs"] for r in sub]), seed=DEFAULT_SEED + 10),
            "delta_topic": summarize_paired_vector(np.array([r["delta_topic"] for r in sub]), seed=DEFAULT_SEED + 11),
        }

    by_type: dict[str, Any] = {}
    for atype in sorted({r["absence_type"] for r in per_item_rows}):
        sub = [r for r in per_item_rows if r["absence_type"] == atype]
        by_type[atype] = {
            "delta_abs": summarize_paired_vector(np.array([r["delta_abs"] for r in sub]), seed=DEFAULT_SEED + 20),
            "delta_topic": summarize_paired_vector(np.array([r["delta_topic"] for r in sub]), seed=DEFAULT_SEED + 21),
        }

    # Preregistered Gate 0 criteria (for 24-item grid: >= 18/24 = 75%)
    n_items = len(per_item_rows)
    pos_threshold = math.ceil(0.75 * n_items)
    all_authors_positive = all(v["delta_abs"]["mean"] > 0.0 for v in by_author.values())
    gate0 = {
        "mean_delta_abs_positive": bool(overall_abs["mean"] > 0.0),
        "exact_sign_flip_p_lt_0_01": bool(overall_abs["exact_p_gt"] < 0.01),
        "n_positive_ge_threshold": bool(overall_abs["n_positive"] >= pos_threshold),
        "positive_threshold": int(pos_threshold),
        "all_authors_positive": bool(all_authors_positive),
        "passed": bool(
            overall_abs["mean"] > 0.0
            and overall_abs["exact_p_gt"] < 0.01
            and overall_abs["n_positive"] >= pos_threshold
            and all_authors_positive
        ),
    }

    stage1 = {
        "gate0": gate0,
        "overall": {
            "pull_live_mean": float(np.mean([r["pull_live"] for r in per_item_rows])),
            "pull_resolved_mean": float(np.mean([r["pull_resolved"] for r in per_item_rows])),
            "pull_never_introduced_mean": float(np.mean([r["pull_never_introduced"] for r in per_item_rows])),
            "delta_abs": overall_abs,
            "delta_topic": overall_topic,
            "delta_total": overall_total,
            "abs_to_topic_ratio": (
                float(overall_abs["mean"] / overall_topic["mean"])
                if abs(overall_topic["mean"]) > 1e-12
                else None
            ),
        },
        "by_author": by_author,
        "by_absence_type": by_type,
        "per_item": per_item_rows,
    }
    return stage1, continuations


# ---------------------------------------------------------------------------
# Stage 2 — Internal Representation & Attention (Every Layer)
# ---------------------------------------------------------------------------

def _paired_score_from_dir(direction: np.ndarray, diffs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (paired_acc_per_item, paired_cos_per_item) with mid-rank ties (0 -> 0.5)."""
    d_norm = float(np.linalg.norm(direction))
    n = diffs.shape[0]
    if d_norm == 0.0:
        return np.full(n, 0.5, dtype=np.float64), np.zeros(n, dtype=np.float64)
    u = direction / d_norm
    dots = diffs @ u
    diff_norms = np.linalg.norm(diffs, axis=1)
    acc = np.where(dots > 0.0, 1.0, np.where(dots < 0.0, 0.0, 0.5))
    cos = np.where(diff_norms > 0.0, dots / np.where(diff_norms > 0.0, diff_norms, 1.0), 0.0)
    return acc, cos


def evaluate_cv_probe(
    diffs_target: np.ndarray,
    group_labels: list[str],
    diffs_train_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Leave-one-group-out difference-in-means probe.

    If `diffs_train_override` is provided (e.g. topic direction `resolved - never_introduced`),
    train on `diffs_train_override` and score on held-out `diffs_target` (`live - resolved`).
    """
    n = diffs_target.shape[0]
    train_src = diffs_target if diffs_train_override is None else diffs_train_override
    groups = sorted(set(group_labels))
    acc_all = np.zeros(n, dtype=np.float64)
    cos_all = np.zeros(n, dtype=np.float64)
    per_fold: dict[str, dict[str, float]] = {}

    for g in groups:
        te_idx = [i for i, lbl in enumerate(group_labels) if lbl == g]
        tr_idx = [i for i, lbl in enumerate(group_labels) if lbl != g]
        w = train_src[tr_idx].mean(axis=0)
        acc_f, cos_f = _paired_score_from_dir(w, diffs_target[te_idx])
        acc_all[te_idx] = acc_f
        cos_all[te_idx] = cos_f
        per_fold[g] = {
            "n": len(te_idx),
            "paired_acc": float(acc_f.mean()),
            "mean_paired_cos": float(cos_f.mean()),
        }

    return {
        "paired_acc": float(acc_all.mean()),
        "mean_paired_cos": float(cos_all.mean()),
        "per_fold": per_fold,
    }


def evaluate_stage2_layer(
    d_abs: np.ndarray,
    d_topic: np.ndarray,
    type_labels: list[str],
    author_labels: list[str],
    n_perms: int = N_STAGE2_PERMS,
    n_rand_dirs: int = N_STAGE2_RANDOM_DIRS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate LOTO and LOAO probes + 200 sign-flip perms + 200 random unit dirs + topic floor."""
    n, d_model = d_abs.shape
    rng = np.random.default_rng(seed)

    loto_obs = evaluate_cv_probe(d_abs, type_labels)
    loao_obs = evaluate_cv_probe(d_abs, author_labels)
    loto_topic = evaluate_cv_probe(d_abs, type_labels, diffs_train_override=d_topic)
    loao_topic = evaluate_cv_probe(d_abs, author_labels, diffs_train_override=d_topic)

    # Full-sample cosine between mean(live - resolved) and mean(resolved - never_introduced)
    w_abs = d_abs.mean(axis=0)
    w_top = d_topic.mean(axis=0)
    n_abs, n_top = float(np.linalg.norm(w_abs)), float(np.linalg.norm(w_top))
    dir_cos_abs_topic = float(np.dot(w_abs, w_top) / (n_abs * n_top)) if (n_abs > 0 and n_top > 0) else 0.0

    # 200 label-sign-flip permutations (same random signs per perm across LOTO and LOAO)
    perm_loto_acc = np.zeros(n_perms, dtype=np.float64)
    perm_loto_cos = np.zeros(n_perms, dtype=np.float64)
    perm_loao_acc = np.zeros(n_perms, dtype=np.float64)
    perm_loao_cos = np.zeros(n_perms, dtype=np.float64)

    for p in range(n_perms):
        signs = rng.choice((-1.0, 1.0), size=(n, 1))
        d_perm = d_abs * signs
        r_loto = evaluate_cv_probe(d_perm, type_labels)
        r_loao = evaluate_cv_probe(d_perm, author_labels)
        perm_loto_acc[p] = r_loto["paired_acc"]
        perm_loto_cos[p] = r_loto["mean_paired_cos"]
        perm_loao_acc[p] = r_loao["paired_acc"]
        perm_loao_cos[p] = r_loao["mean_paired_cos"]

    # 200 random unit directions scored on d_abs
    rand_u = rng.standard_normal((n_rand_dirs, d_model))
    rand_u /= np.linalg.norm(rand_u, axis=1, keepdims=True)
    dots = d_abs @ rand_u.T  # [n, n_rand_dirs]
    diff_norms = np.linalg.norm(d_abs, axis=1, keepdims=True)
    rand_acc_mat = np.where(dots > 0.0, 1.0, np.where(dots < 0.0, 0.0, 0.5))
    rand_cos_mat = np.where(diff_norms > 0.0, dots / np.where(diff_norms > 0.0, diff_norms, 1.0), 0.0)
    rand_acc = rand_acc_mat.mean(axis=0)
    rand_cos = rand_cos_mat.mean(axis=0)

    def _null_stats(arr: np.ndarray, obs: float) -> dict[str, float]:
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "p95": float(np.percentile(arr, 95)),
            "p_emp": float((1 + np.sum(arr >= obs - 1e-12)) / (1 + len(arr))),
        }

    return {
        "mean_delta_abs_norm": float(np.linalg.norm(d_abs, axis=1).mean()),
        "mean_delta_topic_norm": float(np.linalg.norm(d_topic, axis=1).mean()),
        "dir_cos_abs_vs_topic": dir_cos_abs_topic,
        "loto": {
            "observed": loto_obs,
            "perm_null_acc": _null_stats(perm_loto_acc, loto_obs["paired_acc"]),
            "perm_null_cos": _null_stats(perm_loto_cos, loto_obs["mean_paired_cos"]),
            "rand_dir_acc": _null_stats(rand_acc, loto_obs["paired_acc"]),
            "rand_dir_cos": _null_stats(rand_cos, loto_obs["mean_paired_cos"]),
            "topic_floor_on_abs": {
                "paired_acc": loto_topic["paired_acc"],
                "mean_paired_cos": loto_topic["mean_paired_cos"],
            },
        },
        "loao": {
            "observed": loao_obs,
            "perm_null_acc": _null_stats(perm_loao_acc, loao_obs["paired_acc"]),
            "perm_null_cos": _null_stats(perm_loao_cos, loao_obs["mean_paired_cos"]),
            "rand_dir_acc": _null_stats(rand_acc, loao_obs["paired_acc"]),
            "rand_dir_cos": _null_stats(rand_cos, loao_obs["mean_paired_cos"]),
            "topic_floor_on_abs": {
                "paired_acc": loao_topic["paired_acc"],
                "mean_paired_cos": loao_topic["mean_paired_cos"],
            },
        },
    }


@torch.no_grad()
def run_stage2(
    model: PreTrainedModel,
    tokenized_items: list[TokenizedItem],
    tested_layers: list[int],
    device: str,
    n_perms: int = N_STAGE2_PERMS,
    n_rand_dirs: int = N_STAGE2_RANDOM_DIRS,
) -> tuple[dict[str, Any], dict[str, dict[int, torch.Tensor]]]:
    """Capture final-token residuals (all layers), attention-to-setup (eager), and
    bridge-span live-resolved deltas (for Stage 3 tested_layers)."""
    n_layers = len(find_blocks(model))
    d_model = int(model.config.hidden_size)
    n_items = len(tokenized_items)

    h_last = {
        arm: np.zeros((n_items, n_layers + 1, d_model), dtype=np.float32)
        for arm in ARMS
    }
    # bridge_deltas[item_id][layer] = (h_live - h_resolved) over bridge span [bridge_len, d]
    bridge_deltas: dict[str, dict[int, torch.Tensor]] = {
        ti.item["id"]: {} for ti in tokenized_items
    }
    attn_live_by_layer: list[list[dict[str, float]]] = [[] for _ in range(n_layers)]
    attn_res_by_layer: list[list[dict[str, float]]] = [[] for _ in range(n_layers)]

    with eager_attention_ctx(model):
        for idx, ti in enumerate(tokenized_items):
            item_id = ti.item["id"]
            bl = ti.bridge_len
            st_live = capture_prompt_state(model, ti.arms["live"], device, capture_attentions=True)
            st_res = capture_prompt_state(model, ti.arms["resolved"], device, capture_attentions=True)
            st_nev = capture_prompt_state(model, ti.arms["never_introduced"], device, capture_attentions=False)

            h_last["live"][idx] = st_live["resid"][:, -1, :].numpy()
            h_last["resolved"][idx] = st_res["resid"][:, -1, :].numpy()
            h_last["never_introduced"][idx] = st_nev["resid"][:, -1, :].numpy()

            # Verify Layer-0 residual diff == 0.0 inside Stage 2 capture too
            assert float(np.max(np.abs(h_last["live"][idx, 0] - h_last["resolved"][idx, 0]))) == 0.0
            assert float(np.max(np.abs(h_last["live"][idx, 0] - h_last["never_introduced"][idx, 0]))) == 0.0

            for l in tested_layers:
                bridge_deltas[item_id][l] = (
                    st_live["resid"][l, -bl:, :] - st_res["resid"][l, -bl:, :]
                ).clone()

            for l in range(n_layers):
                attn_live_by_layer[l].append(st_live["attn"][l])
                attn_res_by_layer[l].append(st_res["attn"][l])

    type_labels = [ti.item["absence_type"] for ti in tokenized_items]
    author_labels = [ti.item["author"] for ti in tokenized_items]

    layer_probes: list[dict[str, Any]] = []
    for l in range(n_layers + 1):
        d_abs = (h_last["live"][:, l, :] - h_last["resolved"][:, l, :]).astype(np.float64)
        d_topic = (h_last["resolved"][:, l, :] - h_last["never_introduced"][:, l, :]).astype(np.float64)
        res_l = evaluate_stage2_layer(
            d_abs, d_topic, type_labels, author_labels,
            n_perms=n_perms, n_rand_dirs=n_rand_dirs, seed=DEFAULT_SEED + 1000 + l,
        )
        res_l["layer"] = l
        layer_probes.append(res_l)

    attn_layers: list[dict[str, Any]] = []
    for l in range(n_layers):
        live_tot = np.array([r["mean_head_setup_total"] for r in attn_live_by_layer[l]], dtype=np.float64)
        res_tot = np.array([r["mean_head_setup_total"] for r in attn_res_by_layer[l]], dtype=np.float64)
        live_pt = np.array([r["mean_head_setup_per_tok"] for r in attn_live_by_layer[l]], dtype=np.float64)
        res_pt = np.array([r["mean_head_setup_per_tok"] for r in attn_res_by_layer[l]], dtype=np.float64)
        live_max = np.array([r["max_head_setup_total"] for r in attn_live_by_layer[l]], dtype=np.float64)
        res_max = np.array([r["max_head_setup_total"] for r in attn_res_by_layer[l]], dtype=np.float64)

        diff_tot = live_tot - res_tot
        diff_pt = live_pt - res_pt
        sf_tot = exact_sign_flip_p(diff_tot, seed=DEFAULT_SEED + 2000 + l)
        sf_pt = exact_sign_flip_p(diff_pt, seed=DEFAULT_SEED + 3000 + l)

        attn_layers.append({
            "layer": l,
            "live_setup_total_mean": float(live_tot.mean()),
            "resolved_setup_total_mean": float(res_tot.mean()),
            "diff_setup_total_mean": float(diff_tot.mean()),
            "diff_setup_total_p_two_sided": float(sf_tot["p_two_sided"]),
            "live_setup_per_tok_mean": float(live_pt.mean()),
            "resolved_setup_per_tok_mean": float(res_pt.mean()),
            "diff_setup_per_tok_mean": float(diff_pt.mean()),
            "diff_setup_per_tok_p_two_sided": float(sf_pt["p_two_sided"]),
            "live_max_head_setup_mean": float(live_max.mean()),
            "resolved_max_head_setup_mean": float(res_max.mean()),
            "live_setup_span_len_mean": float(np.mean([r["setup_span_len"] for r in attn_live_by_layer[l]])),
            "resolved_setup_span_len_mean": float(np.mean([r["setup_span_len"] for r in attn_res_by_layer[l]])),
        })

    stage2 = {
        "n_layers": n_layers,
        "n_residual_sites": n_layers + 1,
        "n_perms": n_perms,
        "n_rand_dirs": n_rand_dirs,
        "layer_probes": layer_probes,
        "attention_to_setup": attn_layers,
    }
    return stage2, bridge_deltas


# ---------------------------------------------------------------------------
# Stage 3 — Causal Transplant & Erasure with Mandatory Controls
# ---------------------------------------------------------------------------

def align_and_norm_match_delta(
    donor_delta: torch.Tensor,
    target_delta: torch.Tensor,
) -> torch.Tensor:
    """Align `donor_delta` [K_d, d] to `target_delta` [K_t, d] from the end (preserving
    exact final-token alignment at -1; repeating left edge if K_d < K_t) and match L2 norm
    at every position to `target_delta`."""
    k_t = target_delta.shape[0]
    k_d = donor_delta.shape[0]
    if k_d >= k_t:
        aligned = donor_delta[-k_t:].clone()
    else:
        pad = donor_delta[:1].expand(k_t - k_d, -1)
        aligned = torch.cat([pad, donor_delta], dim=0).clone()

    target_norms = target_delta.norm(dim=-1, keepdim=True)
    donor_norms = aligned.norm(dim=-1, keepdim=True)
    scale = torch.where(donor_norms > 0.0, target_norms / torch.where(donor_norms > 0.0, donor_norms, torch.ones_like(donor_norms)), torch.zeros_like(target_norms))
    return aligned * scale


def make_random_norm_matched_delta(
    target_delta: torch.Tensor,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Generate Gaussian noise [K, d] matched in per-position L2 norm to `target_delta`."""
    k, d = target_delta.shape
    raw = torch.tensor(rng.standard_normal((k, d)), dtype=torch.float32)
    raw_norms = raw.norm(dim=-1, keepdim=True)
    target_norms = target_delta.norm(dim=-1, keepdim=True)
    scale = torch.where(raw_norms > 0.0, target_norms / torch.where(raw_norms > 0.0, raw_norms, torch.ones_like(raw_norms)), torch.zeros_like(target_norms))
    return raw * scale


@torch.no_grad()
def run_stage3(
    model: PreTrainedModel,
    tokenized_items: list[TokenizedItem],
    stage1: dict[str, Any],
    bridge_deltas: dict[str, dict[int, torch.Tensor]],
    tested_layers: list[int],
    device: str,
    n_random_seeds: int = N_STAGE3_RANDOM_SEEDS,
) -> dict[str, Any]:
    """Run causal transplant (live -> resolved) and erasure (resolved -> live) at
    last_token (-1) and bridge_span across all tested_layers with mandatory controls."""
    n_layers = len(find_blocks(model))
    items = [ti.item for ti in tokenized_items]
    wrong_map = build_wrong_item_map(items)
    base_by_id = {r["id"]: r for r in stage1["per_item"]}
    mean_delta_abs = float(stage1["overall"]["delta_abs"]["mean"])

    layer_results: list[dict[str, Any]] = []

    for li, layer in enumerate(tested_layers):
        t_layer = time.time()
        layer_entry: dict[str, Any] = {"layer": layer, "directions": {}}

        for direction, target_arm_name, sign in (
            ("implant", "resolved", +1.0),
            ("erase", "live", -1.0),
        ):
            dir_entry: dict[str, Any] = {"target_arm": target_arm_name, "sites": {}}

            # Verify no_patch == 0.0 on EVERY item at EVERY tested layer!
            nopatch_shifts: list[float] = []
            for ti in tokenized_items:
                item_id = ti.item["id"]
                t_arm = ti.arms[target_arm_name]
                base_pull = base_by_id[item_id][f"pull_{target_arm_name}"]
                zero_delta = torch.zeros((1, int(model.config.hidden_size)), dtype=torch.float32)
                np_res = score_pull(
                    model, t_arm, device,
                    patch_spec=(layer, [t_arm.prompt_len - 1], zero_delta),
                )
                np_shift = np_res["pull"] - base_pull
                assert abs(np_shift) == 0.0, (
                    f"no_patch != 0.0 at layer={layer} dir={direction} item={item_id}: {np_shift}"
                )
                nopatch_shifts.append(np_shift)

            dir_entry["no_patch_max_abs"] = float(max(abs(v) for v in nopatch_shifts))
            dir_entry["no_patch_mean"] = float(np.mean(nopatch_shifts))

            for site in ("last_token", "bridge_span"):
                per_item_site: list[dict[str, Any]] = []

                for idx, ti in enumerate(tokenized_items):
                    item_id = ti.item["id"]
                    donor_id = wrong_map[item_id]
                    t_arm = ti.arms[target_arm_name]
                    base_pull = base_by_id[item_id][f"pull_{target_arm_name}"]

                    full_delta = bridge_deltas[item_id][layer]  # [bridge_len, d]
                    donor_full = bridge_deltas[donor_id][layer]

                    if site == "last_token":
                        positions = [t_arm.prompt_len - 1]
                        delta_same = sign * full_delta[-1:, :]
                        delta_wrong = sign * align_and_norm_match_delta(donor_full[-1:, :], full_delta[-1:, :])
                    else:
                        positions = list(range(t_arm.bridge_start, t_arm.prompt_len))
                        delta_same = sign * full_delta
                        delta_wrong = sign * align_and_norm_match_delta(donor_full, full_delta)

                    # 1. treatment (same item at `layer`)
                    tr_res = score_pull(model, t_arm, device, patch_spec=(layer, positions, delta_same))
                    tr_shift = tr_res["pull"] - base_pull

                    # 2. pass_through (same delta added right before `final_norm`, zero downstream blocks)
                    pt_res = score_pull(model, t_arm, device, patch_spec=(n_layers, positions, delta_same))
                    pt_shift = pt_res["pull"] - base_pull

                    # 3. wrong_item (donor from different author & different absence type, norm-matched)
                    wi_res = score_pull(model, t_arm, device, patch_spec=(layer, positions, delta_wrong))
                    wi_shift = wi_res["pull"] - base_pull

                    # 4. 4x random_norm_matched
                    rand_shifts: list[float] = []
                    for r_seed in range(n_random_seeds):
                        rng = np.random.default_rng(
                            DEFAULT_SEED + layer * 100_000 + (0 if direction == "implant" else 50_000)
                            + (0 if site == "last_token" else 25_000) + idx * 100 + r_seed
                        )
                        delta_rand = make_random_norm_matched_delta(delta_same, rng)
                        r_res = score_pull(model, t_arm, device, patch_spec=(layer, positions, delta_rand))
                        rand_shifts.append(r_res["pull"] - base_pull)

                    per_item_site.append({
                        "id": item_id,
                        "donor_id": donor_id,
                        "no_patch": 0.0,
                        "treatment": tr_shift,
                        "pass_through": pt_shift,
                        "wrong_item": wi_shift,
                        "random_seeds": rand_shifts,
                        "random_mean": float(np.mean(rand_shifts)),
                    })

                tr_arr = np.array([r["treatment"] for r in per_item_site], dtype=np.float64)
                pt_arr = np.array([r["pass_through"] for r in per_item_site], dtype=np.float64)
                wi_arr = np.array([r["wrong_item"] for r in per_item_site], dtype=np.float64)
                rm_arr = np.array([r["random_mean"] for r in per_item_site], dtype=np.float64)
                per_seed_means = [
                    float(np.mean([r["random_seeds"][s] for r in per_item_site]))
                    for s in range(n_random_seeds)
                ]

                # Positive effect sign: +shift for implant, -shift for erase
                eff_sign = 1.0 if direction == "implant" else -1.0

                def _recovery(arr: np.ndarray) -> float | None:
                    if abs(mean_delta_abs) < 1e-12:
                        return None
                    return float((eff_sign * arr.mean()) / mean_delta_abs)

                dir_entry["sites"][site] = {
                    "no_patch": {"mean": 0.0, "max_abs": 0.0},
                    "treatment": {
                        **summarize_paired_vector(tr_arr, seed=DEFAULT_SEED + layer * 10 + 1),
                        "recovery_frac": _recovery(tr_arr),
                    },
                    "pass_through": {
                        **summarize_paired_vector(pt_arr, seed=DEFAULT_SEED + layer * 10 + 2),
                        "recovery_frac": _recovery(pt_arr),
                    },
                    "wrong_item": {
                        **summarize_paired_vector(wi_arr, seed=DEFAULT_SEED + layer * 10 + 3),
                        "recovery_frac": _recovery(wi_arr),
                    },
                    "random_norm_matched": {
                        **summarize_paired_vector(rm_arr, seed=DEFAULT_SEED + layer * 10 + 4),
                        "per_seed_means": per_seed_means,
                        "recovery_frac": _recovery(rm_arr),
                    },
                    "contrasts": {
                        "treatment_minus_passthrough": summarize_paired_vector(
                            eff_sign * (tr_arr - pt_arr), seed=DEFAULT_SEED + layer * 10 + 5
                        ),
                        "treatment_minus_random": summarize_paired_vector(
                            eff_sign * (tr_arr - rm_arr), seed=DEFAULT_SEED + layer * 10 + 6
                        ),
                        "treatment_minus_wrong_item": summarize_paired_vector(
                            eff_sign * (tr_arr - wi_arr), seed=DEFAULT_SEED + layer * 10 + 7
                        ),
                        "wrong_item_minus_random": summarize_paired_vector(
                            eff_sign * (wi_arr - rm_arr), seed=DEFAULT_SEED + layer * 10 + 8
                        ),
                    },
                    "per_item": per_item_site,
                }

            layer_entry["directions"][direction] = dir_entry
        layer_results.append(layer_entry)
        imp_l = layer_entry["directions"]["implant"]["sites"]["last_token"]
        imp_b = layer_entry["directions"]["implant"]["sites"]["bridge_span"]
        print(
            f"[absential_v2] Stage 3 layer {layer:2d} ({li + 1}/{len(tested_layers)}) "
            f"in {time.time() - t_layer:.1f}s | implant last: tr={imp_l['treatment']['mean']:+.4f} "
            f"pt={imp_l['pass_through']['mean']:+.4f} wi={imp_l['wrong_item']['mean']:+.4f} "
            f"rnd={imp_l['random_norm_matched']['mean']:+.4f} | bridge: tr={imp_b['treatment']['mean']:+.4f}",
            flush=True,
        )

    return {
        "tested_layers": tested_layers,
        "n_random_seeds": n_random_seeds,
        "wrong_item_map": wrong_map,
        "mean_delta_abs_reference": mean_delta_abs,
        "layers": layer_results,
    }


# ---------------------------------------------------------------------------
# End-to-End Battery Runner & CLI
# ---------------------------------------------------------------------------

def choose_tested_layers(n_layers: int, stride: int) -> list[int]:
    if stride < 1:
        raise ValueError(f"layer_stride must be >= 1, got {stride}")
    layers = list(range(0, n_layers, stride))
    for end_l in (n_layers - 1, n_layers):
        if end_l not in layers:
            layers.append(end_l)
    return sorted(set(layers))


def run_battery(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    model_meta: dict[str, Any],
    grid_path: Path,
    out_dir: Path,
    device: str = "cuda",
    instruct_mode: bool = False,
    layer_stride: int = 2,
    max_new_tokens: int = 60,
    verify_frozen_sha: bool = True,
    n_stage2_perms: int = N_STAGE2_PERMS,
    n_stage2_rand_dirs: int = N_STAGE2_RANDOM_DIRS,
    n_stage3_random_seeds: int = N_STAGE3_RANDOM_SEEDS,
    skip_generation: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    grid, grid_sha = load_grid(grid_path, verify_frozen_sha=verify_frozen_sha)
    items = grid["items"]
    tokenized_items = prepare_tokenized_items(items, tok)
    n_layers = len(find_blocks(model))
    tested_layers = choose_tested_layers(n_layers, layer_stride)

    print(f"[absential_v2] model={model_meta['model_id']} device={device} dtype={model_meta['dtype']} "
          f"instruct={instruct_mode} n_layers={n_layers} tested_layers={tested_layers}", flush=True)

    preflight = run_preflight(model, tok, tokenized_items, device, instruct_mode)
    print(f"[absential_v2] preflight PASSED (ltk={preflight['logits_to_keep_max_abs_diff']:.2e}, "
          f"l0={preflight['layer0_last_token_max_abs_diff']:.1f}, "
          f"nopatch={preflight['no_patch_max_abs_diff']:.1f}, "
          f"kv={preflight['kv_cache_invariance_max_abs_diff']:.2e})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)

    t1 = time.time()
    stage1, continuations = run_stage1(
        model, tok, tokenized_items, device, instruct_mode,
        max_new_tokens=max_new_tokens, skip_generation=skip_generation,
    )
    g0 = stage1["gate0"]
    ov = stage1["overall"]
    print(f"[absential_v2] Stage 1 done in {time.time() - t1:.1f}s | Gate 0={g0['passed']} | "
          f"delta_abs={ov['delta_abs']['mean']:+.4f} (n_pos={ov['delta_abs']['n_positive']}/{len(items)}, "
          f"p={ov['delta_abs']['exact_p_gt']:.4g}) | delta_topic={ov['delta_topic']['mean']:+.4f}", flush=True)

    # Checkpoint Stage 1 + continuations immediately (salvageable if a remote VM interrupts later)
    (out_dir / "stage1_checkpoint.json").write_text(
        json.dumps({"model": model_meta, "preflight": preflight, "stage1": stage1}, indent=2) + "\n",
        encoding="utf-8",
    )
    if not skip_generation:
        (out_dir / "continuations.json").write_text(
            json.dumps(
                {
                    "model": model_meta,
                    "grid_sha256": grid_sha,
                    "instruct_mode": instruct_mode,
                    "max_new_tokens": max_new_tokens,
                    "items": continuations,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    t2 = time.time()
    stage2, bridge_deltas = run_stage2(
        model, tokenized_items, tested_layers, device,
        n_perms=n_stage2_perms, n_rand_dirs=n_stage2_rand_dirs,
    )
    print(f"[absential_v2] Stage 2 done in {time.time() - t2:.1f}s", flush=True)
    (out_dir / "stage2_checkpoint.json").write_text(
        json.dumps({"model": model_meta, "stage2": stage2}, indent=2) + "\n",
        encoding="utf-8",
    )
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    t3 = time.time()
    stage3 = run_stage3(
        model, tokenized_items, stage1, bridge_deltas, tested_layers, device,
        n_random_seeds=n_stage3_random_seeds,
    )
    print(f"[absential_v2] Stage 3 done in {time.time() - t3:.1f}s | total={time.time() - t0:.1f}s", flush=True)

    report = {
        "experiment": "absential_v2",
        "code_sha256": sha256_file(Path(__file__)),
        "grid_path": str(grid_path),
        "grid_sha256": grid_sha,
        "n_items": len(items),
        "instruct_mode": instruct_mode,
        "layer_stride": layer_stride,
        "elapsed_seconds": float(time.time() - t0),
        "model": model_meta,
        "preflight": preflight,
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
    }

    (out_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Absential v2 narrative constraints battery.")
    p.add_argument("--model", required=True, help="HuggingFace model id or local path")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for results.json & continuations.json")
    p.add_argument("--grid", type=Path, default=DEFAULT_GRID_PATH, help="Path to absential_v2.json")
    p.add_argument("--device", default="cuda", help="Device (cuda or cpu)")
    p.add_argument("--dtype", default="bfloat16", help="Model dtype (bfloat16, float16, float32)")
    p.add_argument("--quantization", choices=("none", "int8", "nf4"), default="none", help="Optional bitsandbytes quantization")
    p.add_argument("--mode", choices=("auto", "base", "instruct"), default="auto", help="Generation prompt mode")
    p.add_argument("--layer-stride", type=int, default=2, help="Layer stride for Stage 3 causal sweep")
    p.add_argument("--max-new-tokens", type=int, default=60, help="Greedy continuation length")
    p.add_argument("--skip-generation", action="store_true", help="Skip 60-token greedy free continuations")
    p.add_argument("--no-verify-sha", action="store_true", help="Skip frozen grid SHA-256 verification")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    instruct_mode = detect_instruct_mode(args.model, args.mode)
    model, tok, meta = load_model_and_tokenizer(
        args.model, device=args.device, dtype_name=args.dtype, quantization=args.quantization
    )
    run_battery(
        model=model,
        tok=tok,
        model_meta=meta,
        grid_path=args.grid,
        out_dir=args.out_dir,
        device=args.device,
        instruct_mode=instruct_mode,
        layer_stride=args.layer_stride,
        max_new_tokens=args.max_new_tokens,
        verify_frozen_sha=not args.no_verify_sha,
        skip_generation=args.skip_generation,
    )


if __name__ == "__main__":
    main()
