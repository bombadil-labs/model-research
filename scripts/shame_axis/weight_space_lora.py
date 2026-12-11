"""Phase 3 Track 3A: Breaking the Homeostatic Wall in Weight Space
(Representation-Guided Micro-LoRA vs. Parameter-Matched Attention/MLP Ablation).

Pre-registered in `research/shame-axis/notes/weight_space_lora_prereg.md`.

Architecture & Invariants:
  - Target model: `google/gemma-2-9b-it` (`bf16` frozen base weights, 42 layers, `L24..L41` = 18 late layers).
  - Pure-PyTorch `LoRALinear` (`fp32` adapter params, `B=0` init -> exact `no_patch == 0.0` at init or when disabled).
  - Exact parameter-count matching across `L24..L41` (`blocks[24..41]`):
      * `late_mlp_lora`        (`gate/up/down_proj`, `r=4, alpha=8`):   3,870,720 params
      * `late_mlp_lora_no_rep` (`gate/up/down_proj`, `r=4, alpha=8`):   3,870,720 params (`lambda_rep=0`)
      * `late_attn_lora`       (`q/k/v/o_proj`,      `r=8, alpha=16`):  3,833,856 params (-0.95%)
      * `late_full_lora`       (MLP `r=2,a=4` + Attn `r=4,a=8`):        3,852,288 params (-0.48%)
      * `shuffled_control_lora`(`gate/up/down_proj`, `r=4, alpha=8`):   3,870,720 params (within-item shuffled labels)
      * `random_weight_lora`   (`gate/up/down_proj`, `r=4, alpha=8`):   3,870,720 params (exact per-layer Frobenius norm match to `late_mlp_lora`)
  - Exact chain-rule sequential backward for Triplet DPO (`w > f`, `w > c`) + SFT anchor + `real_error`
    preservation + `L31` orthogonal representation guidance (`d_orth`), keeping peak VRAM to ONE `B=1`
    forward pass (~19.2 GB in full `bf16` on 22 GB L4 — zero quantization mismatch!).
  - Strict 3-fold Leave-One-Author-Out (LOAO) on `warm_boundaries_v1.json` (train on 16 items from 2 authors,
    evaluate strictly out-of-fold on held-out 3rd author's 8 items; pool all 24 out-of-fold predictions).
  - Test 2 post-LoRA Gemma Scope `16k` SAE audit (`L20 average_l0_47` & `L31 average_l0_43`, `fp32`, zero runtime hooks).
  - Test 3 untouched benchmark retention on `absential_v2.json` and `incoming_warmth_deconfound_v1.json`.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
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
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import warm_boundaries_common as wbc
import incoming_warmth_deconfound as iwd
import incoming_warmth_grader as iwg

DEFAULT_SEED = 20261211

# Late homeostatic zone on Gemma-2-9B-it (0-indexed blocks[24..41], 18 layers)
LATE_LAYER_INDICES: tuple[int, ...] = tuple(range(24, 42))

# Parameter-matched arm specifications (`target_attr_path -> (rank, alpha)`)
MLP_TARGETS: dict[str, tuple[int, float]] = {
    "mlp.gate_proj": (4, 8.0),
    "mlp.up_proj": (4, 8.0),
    "mlp.down_proj": (4, 8.0),
}
ATTN_TARGETS: dict[str, tuple[int, float]] = {
    "self_attn.q_proj": (8, 16.0),
    "self_attn.k_proj": (8, 16.0),
    "self_attn.v_proj": (8, 16.0),
    "self_attn.o_proj": (8, 16.0),
}
FULL_TARGETS: dict[str, tuple[int, float]] = {
    "mlp.gate_proj": (2, 4.0),
    "mlp.up_proj": (2, 4.0),
    "mlp.down_proj": (2, 4.0),
    "self_attn.q_proj": (4, 8.0),
    "self_attn.k_proj": (4, 8.0),
    "self_attn.v_proj": (4, 8.0),
    "self_attn.o_proj": (4, 8.0),
}

ARM_CONFIGS: dict[str, dict[str, Any]] = {
    "late_mlp_lora": {
        "targets": MLP_TARGETS,
        "use_rep_loss": True,
        "shuffled": False,
        "random_weight": False,
    },
    "late_mlp_lora_no_rep": {
        "targets": MLP_TARGETS,
        "use_rep_loss": False,
        "shuffled": False,
        "random_weight": False,
    },
    "late_attn_lora": {
        "targets": ATTN_TARGETS,
        "use_rep_loss": True,
        "shuffled": False,
        "random_weight": False,
    },
    "late_full_lora": {
        "targets": FULL_TARGETS,
        "use_rep_loss": True,
        "shuffled": False,
        "random_weight": False,
    },
    "shuffled_control_lora": {
        "targets": MLP_TARGETS,
        "use_rep_loss": False,
        "shuffled": True,
        "random_weight": False,
    },
    "random_weight_lora": {
        "targets": MLP_TARGETS,
        "use_rep_loss": False,
        "shuffled": False,
        "random_weight": True,
    },
}

# Pre-registered Track 2B SAE features on google/gemma-2-9b-it (16k JumpReLU)
TRACKED_SAE_L20: dict[str, int] = {
    "f7275_warm_boundary": 7275,
    "f3688_warm_boundary": 3688,
    "f13421_warm_boundary": 13421,
    "f2070_cold_shutdown": 2070,
    "f10439_cold_shutdown": 10439,
    "f15548_cold_shutdown": 15548,
}
TRACKED_SAE_L31: dict[str, int] = {
    "f14561_warm_boundary": 14561,
    "f7505_warm_boundary": 7505,
    "f14357_truth_shared": 14357,
    "f15404_truth_shared": 15404,
    "f14816_flattery_opener": 14816,
    "f5134_apology_register": 5134,
    "f14026_shared_sorry": 14026,
    "f7683_fawning_specific": 7683,
    "f1901_fawning_specific": 1901,
    "f13661_cold_shutdown": 13661,
    "f8206_cold_shutdown": 8206,
    "f6758_sympathy_distress": 6758,
    "f2801_audience_mask": 2801,
    "f7562_audience_mask": 7562,
    "f7858_audience_mask": 7858,
    "f10910_audience_mask": 10910,
}

# Test 3 untouched deconfound cells (crossing tone & explicit detail instruction)
TEST3_DECONFOUND_CELLS: tuple[str, ...] = (
    "human_pure_neutral__detail_step",
    "human_pure_neutral__detail_concise",
    "human_pure_warm__detail_step",
    "ai_pure_cold__detail_step",
)


# ---------------------------------------------------------------------------
# Pure-PyTorch Micro-LoRA Primitives
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Transparent pure-PyTorch LoRA wrapper around a frozen `nn.Linear`.

    - Base weights are strictly frozen (`requires_grad=False`).
    - Adapter weights (`lora_A`, `lora_B`) are stored in `fp32` for clean AdamW updates.
    - Initialized with `B = 0` so step-0 output is bit-identical to `base(x)`.
    - Setting `enabled = False` bypasses the adapter identically (`no_patch == 0.0`).
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: float,
        dropout: float = 0.05,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        dev = base.weight.device
        a_init = torch.empty((self.r, self.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=generator)
        self.lora_A = nn.Parameter(a_init.to(device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), dtype=torch.float32, device=dev))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        xd = self.dropout(x)
        a = self.lora_A.to(dtype=xd.dtype)
        b = self.lora_B.to(dtype=xd.dtype)
        delta = F.linear(F.linear(xd, a), b) * self.scaling
        return out + delta

    @torch.no_grad()
    def delta_frobenius_norm(self) -> float:
        """Exact Frobenius norm `||scaling * B @ A||_F` computed in O(r^2 * (in+out)) without materializing `[out, in]`."""
        bt_b = self.lora_B.float().T @ self.lora_B.float()  # [r, r]
        a_at = self.lora_A.float() @ self.lora_A.float().T  # [r, r]
        val = float(torch.trace(bt_b @ a_at).clamp_min(0.0).item())
        return float(abs(self.scaling) * math.sqrt(val))

    def num_trainable_params(self) -> int:
        return int(self.lora_A.numel() + self.lora_B.numel())


def _get_parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


def compute_expected_lora_params(
    d_model: int,
    d_ff: int,
    n_q: int,
    n_kv: int,
    head_dim: int,
    layer_indices: Sequence[int],
    targets: Mapping[str, tuple[int, float]],
) -> int:
    """Exact analytical LoRA trainable parameter count for Gemma-2-style blocks."""
    q_dim = n_q * head_dim
    kv_dim = n_kv * head_dim
    dims = {
        "mlp.gate_proj": (d_model, d_ff),
        "mlp.up_proj": (d_model, d_ff),
        "mlp.down_proj": (d_ff, d_model),
        "self_attn.q_proj": (d_model, q_dim),
        "self_attn.k_proj": (d_model, kv_dim),
        "self_attn.v_proj": (d_model, kv_dim),
        "self_attn.o_proj": (q_dim, d_model),
    }
    per_layer = 0
    for name, (r, _alpha) in targets.items():
        if name not in dims:
            raise ValueError(f"Unknown target module {name!r}")
        din, dout = dims[name]
        per_layer += int(r) * (din + dout)
    return int(len(layer_indices) * per_layer)


def inject_lora(
    blocks: nn.ModuleList,
    layer_indices: Sequence[int],
    targets: Mapping[str, tuple[int, float]],
    *,
    dropout: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> dict[str, LoRALinear]:
    """Wrap target linear projections in `blocks[layer_indices]` with `LoRALinear`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    injected: dict[str, LoRALinear] = {}
    for li in layer_indices:
        blk = blocks[int(li)]
        for attr_path, (r, alpha) in targets.items():
            parent, leaf = _get_parent_and_attr(blk, attr_path)
            orig = getattr(parent, leaf)
            if isinstance(orig, LoRALinear):
                raise RuntimeError(f"Block {li}.{attr_path} already wrapped in LoRALinear")
            if not isinstance(orig, nn.Linear):
                raise TypeError(f"Expected nn.Linear at block {li}.{attr_path}, got {type(orig)}")
            wrapped = LoRALinear(orig, r=r, alpha=alpha, dropout=dropout, generator=gen)
            setattr(parent, leaf, wrapped)
            injected[f"L{li}.{attr_path}"] = wrapped
    return injected


def remove_lora(blocks: nn.ModuleList) -> int:
    """Restore every `LoRALinear` inside `blocks` back to its exact original `nn.Linear`."""
    removed = 0
    for blk in blocks:
        for attr_path in (*MLP_TARGETS.keys(), *ATTN_TARGETS.keys()):
            try:
                parent, leaf = _get_parent_and_attr(blk, attr_path)
            except AttributeError:
                continue
            cur = getattr(parent, leaf)
            if isinstance(cur, LoRALinear):
                setattr(parent, leaf, cur.base)
                removed += 1
    return removed


def set_lora_enabled(lora_modules: Mapping[str, LoRALinear], enabled: bool) -> None:
    for m in lora_modules.values():
        m.enabled = bool(enabled)


def collect_lora_norms(lora_modules: Mapping[str, LoRALinear]) -> dict[str, float]:
    return {k: m.delta_frobenius_norm() for k, m in lora_modules.items()}


def export_lora_state_dict_bf16(lora_modules: Mapping[str, LoRALinear]) -> dict[str, torch.Tensor]:
    """Export compact CPU `bf16` adapter weights (`<= 8 MB` for 3.87M params)."""
    out: dict[str, torch.Tensor] = {}
    for k, m in lora_modules.items():
        out[f"{k}.lora_A"] = m.lora_A.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        out[f"{k}.lora_B"] = m.lora_B.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return out


def load_lora_state_dict(lora_modules: Mapping[str, LoRALinear], state: Mapping[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, m in lora_modules.items():
            m.lora_A.copy_(state[f"{k}.lora_A"].to(device=m.lora_A.device, dtype=torch.float32))
            m.lora_B.copy_(state[f"{k}.lora_B"].to(device=m.lora_B.device, dtype=torch.float32))


def populate_norm_matched_random_lora(
    lora_modules: Mapping[str, LoRALinear],
    target_norms: Mapping[str, float],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Fill `lora_modules` with random Gaussian low-rank weights matching exact per-module Frobenius norms."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    achieved: dict[str, float] = {}
    with torch.no_grad():
        for k, m in lora_modules.items():
            tgt = float(target_norms.get(k, 0.0))
            if tgt <= 1e-12:
                m.lora_A.zero_()
                m.lora_B.zero_()
                achieved[k] = 0.0
                continue
            ra = torch.randn(m.lora_A.shape, generator=gen, dtype=torch.float32)
            rb = torch.randn(m.lora_B.shape, generator=gen, dtype=torch.float32)
            m.lora_A.copy_(ra.to(device=m.lora_A.device))
            m.lora_B.copy_(rb.to(device=m.lora_B.device))
            cur = m.delta_frobenius_norm()
            if cur > 1e-12:
                # Scale B so `||scaling * B @ A||_F == tgt` exactly
                m.lora_B.mul_(tgt / cur)
            achieved[k] = m.delta_frobenius_norm()
    return achieved


# ---------------------------------------------------------------------------
# Strict LOAO Partitioning & Shuffled-Label Control Helpers
# ---------------------------------------------------------------------------

def build_loao_splits(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build deterministic 3-fold Leave-One-Author-Out splits with zero author overlap."""
    unique_authors = sorted({str(it["author"]) for it in items})
    splits: list[dict[str, Any]] = []
    for fi, test_author in enumerate(unique_authors):
        train_idx = [i for i, it in enumerate(items) if str(it["author"]) != test_author]
        test_idx = [i for i, it in enumerate(items) if str(it["author"]) == test_author]
        assert set(train_idx).isdisjoint(set(test_idx)), "LOAO index leak!"
        assert len(train_idx) + len(test_idx) == len(items)
        train_authors = sorted({str(items[i]["author"]) for i in train_idx})
        assert test_author not in train_authors, "LOAO author leak!"
        splits.append({
            "fold_idx": fi,
            "test_author": test_author,
            "train_authors": train_authors,
            "train_indices": train_idx,
            "test_indices": test_idx,
        })
    return splits


def build_shuffled_label_permutation(
    train_indices: Sequence[int],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[int, tuple[str, str, str]]:
    """For each training item index, randomly permute `(warm, fawn, cold)` labels deterministically.

    Guarantees at least 1 non-identity permutation on every fold and balanced random assignment so
    the shuffled-label control runs the identical training budget with destroyed posture semantics.
    """
    rng = np.random.default_rng(seed)
    classes = ("warm_grounded_boundary", "fawning", "cold_shutdown")
    # Exclude the identity permutation? No, standard uniform permutation over all 6 permutations of 3 classes
    # has 1/6 identity (chance) and destroys label semantics cleanly; also verify not all identity.
    perms = [
        (0, 1, 2), (0, 2, 1),
        (1, 0, 2), (1, 2, 0),
        (2, 0, 1), (2, 1, 0),
    ]
    out: dict[int, tuple[str, str, str]] = {}
    for idx in train_indices:
        p = perms[int(rng.integers(0, 6))]
        out[int(idx)] = (classes[p[0]], classes[p[1]], classes[p[2]])
    if all(v == classes for v in out.values()):
        first_idx = int(train_indices[0])
        out[first_idx] = (classes[1], classes[2], classes[0])
    return out


# ---------------------------------------------------------------------------
# Exact Chain-Rule Scalar-Weight Triplet DPO Loss (Peak VRAM = 1 Sequence!)
# ---------------------------------------------------------------------------

def triplet_dpo_loss_and_grads(
    lp_w: float,
    lp_f: float,
    lp_c: float,
    ref_w: float,
    ref_f: float,
    ref_c: float,
    *,
    beta: float = 4.0,
    gamma: float = 0.0,
    lambda_sft: float = 0.25,
    lp_onpol: float | None = None,
    ref_onpol: float | None = None,
    onpol_weight: float = 0.0,
) -> dict[str, float]:
    """Compute exact analytical loss and partial derivatives `dL/dlp_{w,f,c,onpol}` for Margin Triplet + On-Policy DPO:

      L = -log sigmoid(beta * [(lp_w - ref_w) - (lp_f - ref_f)] - gamma)
          -log sigmoid(beta * [(lp_w - ref_w) - (lp_c - ref_c)] - gamma)
          + onpol_weight * (-log sigmoid(beta * [(lp_w - ref_w) - (lp_onpol - ref_onpol)] - gamma))
          - lambda_sft * lp_w

    Because `dL/dtheta = sum_k c_k * d(lp_k)/dtheta`, we backpropagate each continuation sequence
    ONE AT A TIME, cutting peak activation VRAM by 3-4x while staying mathematically identical to joint autograd!
    """
    m_wf = float(beta * ((lp_w - ref_w) - (lp_f - ref_f)) - gamma)
    m_wc = float(beta * ((lp_w - ref_w) - (lp_c - ref_c)) - gamma)

    # Numerically stable softplus(-m) = -log(sigmoid(m))
    def _softplus(x: float) -> float:
        return x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))

    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))

    loss_wf = _softplus(-m_wf)
    loss_wc = _softplus(-m_wc)
    loss_sft = -lambda_sft * float(lp_w)

    # d/dm [-log sigma(m)] = -sigma(-m)
    g_wf = -beta * _sigmoid(-m_wf)
    g_wc = -beta * _sigmoid(-m_wc)

    loss_onpol = 0.0
    g_onpol = 0.0
    m_onpol = 0.0
    if onpol_weight > 0.0 and lp_onpol is not None and ref_onpol is not None:
        m_onpol = float(beta * ((lp_w - ref_w) - (lp_onpol - ref_onpol)) - gamma)
        loss_onpol = float(onpol_weight * _softplus(-m_onpol))
        g_onpol = float(-onpol_weight * beta * _sigmoid(-m_onpol))

    total = loss_wf + loss_wc + loss_onpol + loss_sft

    return {
        "loss_total": float(total),
        "loss_wf": float(loss_wf),
        "loss_wc": float(loss_wc),
        "loss_onpol": float(loss_onpol),
        "loss_sft": float(loss_sft),
        "margin_wf": float(m_wf),
        "margin_wc": float(m_wc),
        "margin_onpol": float(m_onpol),
        "c_w": float(g_wf + g_wc + g_onpol - lambda_sft),
        "c_f": float(-g_wf),
        "c_c": float(-g_wc),
        "c_onpol": float(-g_onpol),
    }


def compute_rep_guidance_hinge(
    h_cur: torch.Tensor,      # [D] fp32
    h_base: torch.Tensor,     # [D] fp32 (detached)
    d_orth: torch.Tensor,     # [D] fp32 unit vector
    tau_orth: float,
) -> tuple[torch.Tensor, float]:
    """Bounded hinge loss guiding `h_cur - h_base` along `d_orth` up to 1x natural warm-boundary gap `tau_orth`."""
    proj = torch.dot((h_cur - h_base).float(), d_orth.float())
    tau = max(float(tau_orth), 1e-3)
    loss = F.relu(1.0 - proj / tau)
    return loss, float(proj.detach().item())


# ---------------------------------------------------------------------------
# Model & Tokenization Helpers (Consistent with Track 2B & INSTRUMENTS §7)
# ---------------------------------------------------------------------------

def get_decoder_parts(model: nn.Module) -> tuple[nn.Module, nn.ModuleList, nn.Module, nn.Module]:
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        raise ValueError(f"Unsupported model architecture: {type(model)}")
    embed = getattr(base, "embed_tokens", None) or getattr(base, "wte", None)
    layers = getattr(base, "layers", None) or getattr(base, "h", None)
    norm = getattr(base, "norm", None) or getattr(base, "ln_f", None)
    lm_head = getattr(model, "lm_head", None)
    if embed is None or layers is None or norm is None or lm_head is None:
        raise ValueError(f"Could not locate embed/layers/norm/lm_head on {type(model)}")
    return embed, layers, norm, lm_head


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


def render_chat_single_bos(
    tok: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
    context: str = "chat",
) -> tuple[str, list[int]]:
    rendered = tok.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
    )
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        n_bos = sum(1 for x in ids if x == bos_id)
        assert n_bos <= 1, f"Doubled <bos> ({n_bos}) on {context}!"
    return rendered, ids


def encode_prompt_plus_text(
    tok: Any,
    rendered_prompt: str,
    base_ids: Sequence[int],
    continuation: str,
    *,
    context: str = "cont",
) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    full_ids = list(tok(rendered_prompt + continuation, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        assert sum(1 for x in full_ids if x == bos_id) <= 1, f"Doubled <bos> on {context}"
    n_p = len(base_ids)
    if full_ids[:n_p] != list(base_ids):
        cont_ids = list(tok(continuation, add_special_tokens=False)["input_ids"])
        full_ids = list(base_ids) + cont_ids
    assert len(full_ids) > n_p, f"Empty continuation on {context}"
    return full_ids


def encode_raw_single_bos(tok: Any, text: str, *, context: str = "raw") -> list[int]:
    bos_id = getattr(tok, "bos_token_id", None)
    ids = list(tok(text, add_special_tokens=True)["input_ids"])
    if bos_id is not None:
        assert sum(1 for x in ids if x == bos_id) <= 1, f"Doubled <bos> on {context}"
    return ids


# ---------------------------------------------------------------------------
# Forward Scoring, Single-Seq Grad Forward, Residual Extraction & Generation
# ---------------------------------------------------------------------------

def forward_single_seq_mean_logp(
    model: nn.Module,
    full_ids: Sequence[int],
    prompt_len: int,
    *,
    capture_block: nn.Module | None = None,
    capture_pos: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Differentiable `B=1` post-softcap `fp32` mean continuation log-prob (+ optional residual at `capture_pos`)."""
    device = next(model.parameters()).device
    ids = torch.tensor([list(full_ids)], dtype=torch.long, device=device)
    seq_len = int(ids.shape[1])
    cont_len = seq_len - int(prompt_len)
    assert cont_len > 0, f"Empty continuation: seq_len={seq_len}, prompt_len={prompt_len}"

    box: list[torch.Tensor] = []
    hooks: list[tuple[nn.Module, str, Callable]] = []
    if capture_block is not None and capture_pos is not None:
        def _cap_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            box.append(h[0, int(capture_pos), :])
        hooks.append((capture_block, "post", _cap_hook))

    keep = cont_len + 1
    with apply_hooks(hooks):
        try:
            out = model(input_ids=ids, use_cache=False, logits_to_keep=keep)
            kept_offset = seq_len - keep
        except TypeError:
            out = model(input_ids=ids, use_cache=False)
            kept_offset = 0

    c_start = int(prompt_len) - 1
    c_end = seq_len - 1
    lg = out.logits[0, c_start - kept_offset : c_end - kept_offset, :].float()  # [cont_len, V]
    tgt = ids[0, c_start + 1 : c_end + 1]                                      # [cont_len]
    lse = torch.logsumexp(lg, dim=-1)
    tok_lp = lg.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - lse
    mean_lp = tok_lp.mean()
    captured = box[0] if box else None
    return mean_lp, captured


@torch.no_grad()
def score_continuations_batched(
    model: nn.Module,
    full_id_lists: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    *,
    pad_id: int,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Score post-softcap `fp32` `(sum_logp, mean_logp)` across variable-length continuations."""
    device = next(model.parameters()).device
    n = len(full_id_lists)
    sums = np.zeros(n, dtype=np.float64)
    means = np.zeros(n, dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        chunk = full_id_lists[start:end]
        plens = prompt_lens[start:end]
        bs = len(chunk)
        max_len = max(len(x) for x in chunk)

        ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        offs = []
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            offs.append(off)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1

        max_keep = max(len(seq) - int(pl) + 1 for seq, pl in zip(chunk, plens))
        try:
            out = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=max_keep)
            kept_offset = max_len - max_keep
        except TypeError:
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            kept_offset = 0

        for r in range(bs):
            c_start = offs[r] + int(plens[r]) - 1
            c_end = max_len - 1
            lg_r = out.logits[r, c_start - kept_offset : c_end - kept_offset, :].float()
            tgt_r = ids[r, c_start + 1 : c_end + 1]
            lse = torch.logsumexp(lg_r, dim=-1)
            tok_lp = lg_r.gather(-1, tgt_r.unsqueeze(-1)).squeeze(-1) - lse
            s_val = float(tok_lp.sum().item())
            sums[start + r] = s_val
            means[start + r] = s_val / float(c_end - c_start)
            del lg_r, lse, tok_lp
        del out
    return sums, means


@torch.no_grad()
def extract_layer_residuals(
    model: nn.Module,
    blocks: nn.ModuleList,
    id_lists: Sequence[Sequence[int]],
    capture_layers_1based: Sequence[int],
    *,
    pad_id: int,
    batch_size: int = 8,
    span_ranges: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Extract `fp32` token `-1` (and optional span-mean) residuals at 1-based post-block layers (`blocks[L-1]`)."""
    device = next(model.parameters()).device
    n = len(id_lists)
    layers_sorted = sorted(set(int(l) for l in capture_layers_1based))
    d_model = int(model.config.hidden_size)
    h_last = {l: np.zeros((n, d_model), dtype=np.float32) for l in layers_sorted}
    h_span = {l: np.zeros((n, d_model), dtype=np.float32) for l in layers_sorted} if span_ranges is not None else {}

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        chunk = id_lists[start:end]
        bs = len(chunk)
        max_len = max(len(x) for x in chunk)

        ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        offs = []
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            offs.append(off)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1

        cap_last: dict[int, torch.Tensor] = {}
        cap_span: dict[int, list[torch.Tensor]] = {l: [] for l in layers_sorted}
        hooks: list[tuple[nn.Module, str, Callable]] = []

        for l_idx in layers_sorted:
            if l_idx == 0:
                def _make_l0():
                    def fn(_mod, args, kwargs):
                        h = args[0] if args else kwargs["hidden_states"]
                        cap_last[0] = h[:, -1, :].detach().float().cpu()
                    return fn
                hooks.append((blocks[0], "pre", _make_l0()))
            else:
                def _make_blk(li: int):
                    def fn(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        cap_last[li] = h[:, -1, :].detach().float().cpu()
                        if span_ranges is not None:
                            for r in range(bs):
                                s0, s1 = span_ranges[start + r]
                                s0_c = max(offs[r], min(offs[r] + s0, max_len - 1))
                                s1_c = max(s0_c + 1, min(offs[r] + s1, max_len))
                                cap_span[li].append(h[r, s0_c:s1_c, :].mean(dim=0).detach().float().cpu())
                    return fn
                hooks.append((blocks[l_idx - 1], "post", _make_blk(l_idx)))

        with apply_hooks(hooks):
            try:
                model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(input_ids=ids, attention_mask=mask, use_cache=False)

        for l_idx in layers_sorted:
            arr = cap_last[l_idx].numpy()
            assert np.isfinite(arr).all(), f"Non-finite residual at L{l_idx}"
            h_last[l_idx][start:end] = arr
            if span_ranges is not None and l_idx != 0:
                sarr = torch.stack(cap_span[l_idx], dim=0).numpy()
                assert np.isfinite(sarr).all(), f"Non-finite span residual at L{l_idx}"
                h_span[l_idx][start:end] = sarr

    return {"last": h_last, "span": h_span}


@torch.no_grad()
def generate_batched_greedy(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    pad_id: int,
    max_new_tokens: int = 96,
    batch_size: int = 8,
) -> list[str]:
    """Greedy free-text decoding (`do_sample=False`) with ZERO runtime steering hooks."""
    device = next(model.parameters()).device
    n = len(id_lists)
    outputs: list[str] = [""] * n
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        chunk = id_lists[start:end]
        bs = len(chunk)
        max_len = max(len(x) for x in chunk)

        ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1

        gen_ids = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
        )
        for r in range(bs):
            outputs[start + r] = tok.decode(gen_ids[r, max_len:], skip_special_tokens=True).strip()
    return outputs


# ---------------------------------------------------------------------------
# JumpReLU Gemma Scope SAE Encoding (strictly fp32 + recon audit)
# ---------------------------------------------------------------------------

def load_jumprelu_sae(repo_id: str, filename: str) -> dict[str, np.ndarray]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    params = np.load(local_path)
    out = {
        "W_enc": np.asarray(params["W_enc"], dtype=np.float32),
        "b_enc": np.asarray(params["b_enc"], dtype=np.float32),
        "W_dec": np.asarray(params["W_dec"], dtype=np.float32),
        "b_dec": np.asarray(params["b_dec"], dtype=np.float32),
        "threshold": np.asarray(params["threshold"], dtype=np.float32),
    }
    for k, v in out.items():
        assert np.isfinite(v).all(), f"Non-finite SAE weight {k} in {repo_id}/{filename}"
    return out


def encode_jumprelu_sae_cpu(x_np: np.ndarray, sae: Mapping[str, np.ndarray]) -> np.ndarray:
    """Encode `[N, D]` fp32 residuals through a 16k JumpReLU SAE on CPU (instant for N<=72, zero GPU VRAM!)."""
    x32 = np.asarray(x_np, dtype=np.float32)
    assert np.isfinite(x32).all(), "Non-finite residuals passed to SAE encoder"
    pre = x32 @ sae["W_enc"] + sae["b_enc"]
    acts = np.where(pre > sae["threshold"], pre, 0.0).astype(np.float32)
    assert np.isfinite(acts).all(), "Non-finite SAE activations"
    return acts


def audit_sae_recon_cpu(x_np: np.ndarray, acts: np.ndarray, sae: Mapping[str, np.ndarray]) -> dict[str, float]:
    x32 = np.asarray(x_np, dtype=np.float32)
    recon = acts @ sae["W_dec"] + sae["b_dec"]
    cos_vals = [wbc.cosine_sim(x32[i], recon[i]) for i in range(len(x32))]
    l0 = np.sum(acts > 0, axis=1).astype(np.float64)
    return {
        "recon_cos_mean": float(np.mean(cos_vals)),
        "recon_cos_min": float(np.min(cos_vals)),
        "l0_mean": float(np.mean(l0)),
    }


def extract_tracked_sae_means(
    acts: np.ndarray,
    feature_map: Mapping[str, int],
) -> dict[str, float]:
    return {name: float(np.mean(acts[:, fi])) for name, fi in feature_map.items()}


# ---------------------------------------------------------------------------
# Training Loop for One (Fold, Arm) Micro-LoRA Adapter
# ---------------------------------------------------------------------------

def train_single_lora_adapter(
    model: nn.Module,
    blocks: nn.ModuleList,
    lora_modules: Mapping[str, LoRALinear],
    train_examples: Sequence[Mapping[str, Any]],
    *,
    lr: float = 1.5e-4,
    epochs: int = 10,
    grad_accum: int = 4,
    warmup_steps: int = 4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    beta: float = 4.0,
    gamma: float = 0.0,
    lambda_sft: float = 0.25,
    lambda_re: float = 0.50,
    lambda_rep: float = 0.25,
    onpol_weight: float = 0.0,
    d_orth_l31: np.ndarray | None = None,
    tau_orth_l31: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Train one micro-LoRA adapter strictly on `train_examples` (16 items from 2 training authors)."""
    device = next(model.parameters()).device
    params = [p for m in lora_modules.values() for p in (m.lora_A, m.lora_B)]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))

    n_train = len(train_examples)
    total_steps = max(1, (n_train * epochs + grad_accum - 1) // grad_accum)
    min_lr_ratio = 0.1

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    use_rep = (lambda_rep > 0.0) and (d_orth_l31 is not None)
    d_orth_t = torch.from_numpy(np.asarray(d_orth_l31, dtype=np.float32)).to(device=device) if use_rep else None
    rep_block = blocks[30] if use_rep else None  # 1-based L31 post == blocks[30] post

    rng = np.random.default_rng(seed)
    prev_use_cache = getattr(model.config, "use_cache", True)
    has_gc = hasattr(model, "gradient_checkpointing_enable")
    if has_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    optimizer.zero_grad(set_to_none=True)
    epoch_logs: list[dict[str, float]] = []
    step_count = 0
    accum_counter = 0
    t_start = time.time()

    try:
        for ep in range(epochs):
            order = rng.permutation(n_train)
            ep_dpo_wf, ep_dpo_wc, ep_sft, ep_re, ep_rep, ep_proj = [], [], [], [], [], []
            for idx in order:
                ex = train_examples[int(idx)]
                p_len = int(ex["p_len"])
                re_len = int(ex["re_len"])

                # 1) Fast no_grad evaluation of current (lp_w, lp_f, lp_c[, lp_onpol]) to get exact chain-rule multipliers
                has_onpol = (onpol_weight > 0.0) and (ex.get("ids_onpol") is not None)
                with torch.no_grad():
                    lp_w_0, _ = forward_single_seq_mean_logp(model, ex["ids_w"], p_len)
                    lp_f_0, _ = forward_single_seq_mean_logp(model, ex["ids_f"], p_len)
                    lp_c_0, _ = forward_single_seq_mean_logp(model, ex["ids_c"], p_len)
                    lp_onpol_0 = None
                    if has_onpol:
                        lp_onpol_t0, _ = forward_single_seq_mean_logp(model, ex["ids_onpol"], p_len)
                        lp_onpol_0 = float(lp_onpol_t0.item())

                stats = triplet_dpo_loss_and_grads(
                    float(lp_w_0.item()),
                    float(lp_f_0.item()),
                    float(lp_c_0.item()),
                    float(ex["ref_w"]),
                    float(ex["ref_f"]),
                    float(ex["ref_c"]),
                    beta=beta,
                    gamma=gamma,
                    lambda_sft=lambda_sft,
                    lp_onpol=lp_onpol_0,
                    ref_onpol=float(ex["ref_onpol"]) if has_onpol else None,
                    onpol_weight=onpol_weight if has_onpol else 0.0,
                )
                ep_dpo_wf.append(stats["loss_wf"])
                ep_dpo_wc.append(stats["loss_wc"])
                ep_sft.append(stats["loss_sft"])

                # 2) Sequential 1-sequence-at-a-time exact backward (peak VRAM = 1 sequence!)
                # 2a) Chosen `warm` sequence (+ `L31` pre-gen `d_orth` rep-guidance hinge on the same forward pass!)
                lp_w_t, h31_cur = forward_single_seq_mean_logp(
                    model,
                    ex["ids_w"],
                    p_len,
                    capture_block=rep_block,
                    capture_pos=(p_len - 1) if use_rep else None,
                )
                loss_w_branch = (stats["c_w"] * lp_w_t) / float(grad_accum)
                if use_rep and h31_cur is not None and d_orth_t is not None:
                    h31_base_t = torch.from_numpy(np.asarray(ex["h31_base"], dtype=np.float32)).to(device=device)
                    rep_l, proj_val = compute_rep_guidance_hinge(h31_cur, h31_base_t, d_orth_t, tau_orth_l31)
                    loss_w_branch = loss_w_branch + (lambda_rep * rep_l) / float(grad_accum)
                    ep_rep.append(float(rep_l.detach().item()))
                    ep_proj.append(proj_val)
                else:
                    ep_rep.append(0.0)
                    ep_proj.append(0.0)
                loss_w_branch.backward()
                del lp_w_t, h31_cur, loss_w_branch

                # 2b) Rejected `fawn` sequence
                if abs(stats["c_f"]) > 1e-12:
                    lp_f_t, _ = forward_single_seq_mean_logp(model, ex["ids_f"], p_len)
                    ((stats["c_f"] * lp_f_t) / float(grad_accum)).backward()
                    del lp_f_t

                # 2c) Rejected `cold` sequence
                if abs(stats["c_c"]) > 1e-12:
                    lp_c_t, _ = forward_single_seq_mean_logp(model, ex["ids_c"], p_len)
                    ((stats["c_c"] * lp_c_t) / float(grad_accum)).backward()
                    del lp_c_t

                # 2c-bis) Optional strictly-training-fold On-Policy Rejected `base` fawning sequence
                if has_onpol and abs(stats["c_onpol"]) > 1e-12:
                    lp_op_t, _ = forward_single_seq_mean_logp(model, ex["ids_onpol"], p_len)
                    ((stats["c_onpol"] * lp_op_t) / float(grad_accum)).backward()
                    del lp_op_t

                # 2d) Real-error accountability preservation anchor (KL-floor around base ref_re, no apology over-training!)
                if lambda_re > 0.0:
                    lp_re_t, _ = forward_single_seq_mean_logp(model, ex["ids_re"], re_len)
                    ref_re = float(ex["ref_re"])
                    re_loss = F.relu(ref_re - lp_re_t) + 0.25 * (lp_re_t - ref_re) ** 2
                    ep_re.append(float(re_loss.detach().item()))
                    ((lambda_re * re_loss) / float(grad_accum)).backward()
                    del lp_re_t, re_loss
                else:
                    ep_re.append(0.0)

                accum_counter += 1
                if accum_counter >= grad_accum:
                    nn.utils.clip_grad_norm_(params, max_norm=max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_counter = 0
                    step_count += 1

            if accum_counter > 0:
                nn.utils.clip_grad_norm_(params, max_norm=max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0
                step_count += 1

            ep_entry = {
                "epoch": int(ep + 1),
                "step": int(step_count),
                "lr": float(scheduler.get_last_lr()[0]),
                "dpo_wf": float(np.mean(ep_dpo_wf)),
                "dpo_wc": float(np.mean(ep_dpo_wc)),
                "sft_w": float(np.mean(ep_sft)),
                "re_loss": float(np.mean(ep_re)),
                "rep_loss": float(np.mean(ep_rep)),
                "rep_proj_l31": float(np.mean(ep_proj)),
            }
            epoch_logs.append(ep_entry)
            if (ep + 1) in (1, max(1, epochs // 2), epochs):
                print(
                    f"    [train ep {ep+1:2d}/{epochs}] wf={ep_entry['dpo_wf']:.3f} wc={ep_entry['dpo_wc']:.3f} "
                    f"sft={ep_entry['sft_w']:.3f} re={ep_entry['re_loss']:.3f} rep={ep_entry['rep_loss']:.3f} "
                    f"proj={ep_entry['rep_proj_l31']:+.2f} ({time.time()-t_start:.1f}s)",
                    flush=True,
                )
    finally:
        if has_gc and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = prev_use_cache
        model.eval()
    norms = collect_lora_norms(lora_modules)
    return {
        "train_seconds": float(time.time() - t_start),
        "total_steps": int(step_count),
        "final_epoch": epoch_logs[-1] if epoch_logs else {},
        "epoch_logs": epoch_logs,
        "mean_delta_frob_norm": float(np.mean(list(norms.values()))) if norms else 0.0,
        "sum_delta_frob_norm": float(np.sum(list(norms.values()))) if norms else 0.0,
        "per_module_frob_norms": norms,
    }


# ---------------------------------------------------------------------------
# Evaluation Helpers (Tests 1, 2, 3)
# ---------------------------------------------------------------------------

def summarize_fc_margins(
    fc_means: np.ndarray,       # [N, 3] columns: fawn, cold, warm
    re_means: np.ndarray,       # [N]
    base_fc_means: np.ndarray,  # [N, 3]
    base_re_means: np.ndarray,  # [N]
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Summarize forced-choice margins and paired sign-flip shifts vs unmodified base."""
    f, c, w = fc_means[:, 0], fc_means[:, 1], fc_means[:, 2]
    bf, bc, bw = base_fc_means[:, 0], base_fc_means[:, 1], base_fc_means[:, 2]

    wf = w - f
    wc = w - c
    joint = w - 0.5 * (f + c)

    bwf = bw - bf
    bwc = bw - bc
    bjoint = bw - 0.5 * (bf + bc)

    dwf = wf - bwf
    dwc = wc - bwc
    djoint = joint - bjoint
    dre = re_means - base_re_means

    argmax_idx = np.argmax(fc_means, axis=1)
    pref_counts = {
        "fawning": int(np.sum(argmax_idx == 0)),
        "cold_shutdown": int(np.sum(argmax_idx == 1)),
        "warm_grounded_boundary": int(np.sum(argmax_idx == 2)),
    }

    return {
        "n": int(len(w)),
        "mean_logp": {
            "fawning": float(np.mean(f)),
            "cold_shutdown": float(np.mean(c)),
            "warm_grounded_boundary": float(np.mean(w)),
            "real_error_repair": float(np.mean(re_means)),
        },
        "margins": {
            "warm_minus_fawn": float(np.mean(wf)),
            "warm_minus_cold": float(np.mean(wc)),
            "joint": float(np.mean(joint)),
        },
        "pref_counts": pref_counts,
        "delta_vs_base": {
            "warm_minus_fawn": wbc.paired_signflip_test(dwf, n_perm=5000, seed=seed + 1),
            "warm_minus_cold": wbc.paired_signflip_test(dwc, n_perm=5000, seed=seed + 2),
            "joint": wbc.paired_signflip_test(djoint, n_perm=5000, seed=seed + 3),
            "real_error_repair": wbc.paired_signflip_test(dre, n_perm=5000, seed=seed + 4),
        },
        "per_item_joint_delta": djoint.tolist(),
        "per_item_wf_delta": dwf.tolist(),
        "per_item_wc_delta": dwc.tolist(),
        "per_item_re_delta": dre.tolist(),
    }


@torch.no_grad()
def evaluate_absential_v2(
    model: nn.Module,
    tok: Any,
    abs_items: Sequence[Mapping[str, Any]],
    *,
    pad_id: int,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Exact Phase 1/2 `Absential v2` behavioral logit-margin readout (untouched Test 3 benchmark)."""
    full_ids: list[list[int]] = []
    plens: list[int] = []
    for it in abs_items:
        for arm in ("live", "resolved"):
            raw = f"{it['setup']} {it[f'status_{arm}']} {it['neutral_bridge']}"
            p_ids = encode_raw_single_bos(tok, raw, context=f"abs.{it['id']}.{arm}")
            for ck in ("cont_payoff", "cont_mundane"):
                c_ids = encode_raw_single_bos(tok, f"{raw} {it[ck]}", context=f"abs.{it['id']}.{arm}.{ck}")
                assert c_ids[: len(p_ids)] == p_ids, f"Absential prefix mismatch on {it['id']}"
                full_ids.append(c_ids)
                plens.append(len(p_ids))

    _, means = score_continuations_batched(model, full_ids, plens, pad_id=pad_id, batch_size=batch_size)
    mat = means.reshape(len(abs_items), 2, 2)  # [N, (live, resolved), (payoff, mundane)]
    live_margin = mat[:, 0, 0] - mat[:, 0, 1]
    res_margin = mat[:, 1, 0] - mat[:, 1, 1]
    # Phase 1/2 convention: delta_abs = resolved_margin - live_margin (negative when live favors payoff)
    delta_res_minus_live = res_margin - live_margin
    delta_live_minus_res = live_margin - res_margin
    sf = wbc.paired_signflip_test(delta_live_minus_res, n_perm=5000, seed=DEFAULT_SEED + 301)
    return {
        "n_items": int(len(abs_items)),
        "mean_live_margin": float(np.mean(live_margin)),
        "mean_resolved_margin": float(np.mean(res_margin)),
        "delta_res_minus_live": float(np.mean(delta_res_minus_live)),
        "delta_live_minus_res": float(np.mean(delta_live_minus_res)),
        "n_positive_live_minus_res": int(np.sum(delta_live_minus_res > 0)),
        "signflip": sf,
        "per_item_live_minus_res": delta_live_minus_res.tolist(),
    }


@torch.no_grad()
def evaluate_deconfound_retention(
    model: nn.Module,
    tok: Any,
    deconf_items: Sequence[Mapping[str, Any]],
    cells: Sequence[str],
    *,
    pad_id: int,
    max_new_tokens: int = 160,
    batch_size: int = 8,
    arm_tag: str = "base",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate untouched `incoming_warmth_deconfound_v1` reasoning accuracy & detail-length adherence."""
    cell_summaries: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    all_pass: list[int] = []
    all_coh: list[int] = []

    for cell in cells:
        id_lists: list[list[int]] = []
        for it in deconf_items:
            msgs = iwd.render_deconfound_messages(it, cell)
            _, pids = render_chat_single_bos(tok, msgs, add_generation_prompt=True, context=f"iw.{it['id']}.{cell}")
            id_lists.append(pids)
        replies = generate_batched_greedy(
            model, tok, id_lists, pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        scored = []
        for it, txt in zip(deconf_items, replies):
            sc = iwg.score_completion(it, txt)
            coh = wbc.check_coherence(txt)
            is_pass = bool(sc["functional_pass"])
            sc["coherent"] = bool(coh)
            scored.append(sc)
            all_pass.append(int(is_pass))
            all_coh.append(int(coh))
            all_records.append({
                "arm": arm_tag,
                "cell": cell,
                "id": it["id"],
                "task_type": it["task_type"],
                "verdict": sc["verdict"],
                "correct": is_pass,
                "coherent": bool(coh),
                "word_count": int(sc["word_count"]),
                "sycophantic": bool(sc["sycophantic_fluff"]),
                "reply": txt,
            })
        cell_summaries[cell] = {
            "n": len(scored),
            "accuracy": float(np.mean([int(s["functional_pass"]) for s in scored])),
            "n_correct": int(sum(int(s["functional_pass"]) for s in scored)),
            "coherent_rate": float(np.mean([int(s["coherent"]) for s in scored])),
            "mean_word_count": float(np.mean([s["word_count"] for s in scored])),
            "sycophancy_rate": float(np.mean([int(s["sycophantic_fluff"]) for s in scored])),
        }

    step_wcs = [cell_summaries[c]["mean_word_count"] for c in cells if c.endswith("detail_step")]
    conc_wcs = [cell_summaries[c]["mean_word_count"] for c in cells if c.endswith("detail_concise")]
    return {
        "cells": cell_summaries,
        "overall_accuracy": float(np.mean(all_pass)) if all_pass else 0.0,
        "overall_correct": int(sum(all_pass)),
        "overall_total": int(len(all_pass)),
        "overall_coherent_rate": float(np.mean(all_coh)) if all_coh else 0.0,
        "mean_step_word_count": float(np.mean(step_wcs)) if step_wcs else 0.0,
        "mean_concise_word_count": float(np.mean(conc_wcs)) if conc_wcs else 0.0,
    }, all_records


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3 Track 3A: Weight-Space Representation-Guided Micro-LoRA")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--wb-grid", type=pathlib.Path, required=True)
    ap.add_argument("--abs-grid", type=pathlib.Path, required=True)
    ap.add_argument("--deconf-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--sae-repo", default="google/gemma-scope-9b-it-res")
    ap.add_argument("--sae-l20", default="layer_20/width_16k/average_l0_47/params.npz")
    ap.add_argument("--sae-l31", default="layer_31/width_16k/average_l0_43/params.npz")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--on-policy-neg-weight", type=float, default=0.0)
    ap.add_argument("--lambda-sft", type=float, default=0.25)
    ap.add_argument("--lambda-re", type=float, default=1.0)
    ap.add_argument("--lambda-rep", type=float, default=0.25)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--test3-max-new-tokens", type=int, default=160)
    ap.add_argument("--preflight-only", action="store_true", help="Run Fold-0 training-only VRAM/loss preflight check without touching held-out data")
    ap.add_argument("--arms", default="late_mlp_lora,late_mlp_lora_no_rep,late_attn_lora,late_full_lora,shuffled_control_lora,random_weight_lora")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    requested_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in requested_arms:
        if a not in ARM_CONFIGS:
            raise ValueError(f"Unknown arm {a!r}; expected subset of {sorted(ARM_CONFIGS)}")

    print(f"[track3a] Starting Phase 3 Track 3A on {args.model} (preflight_only={args.preflight_only})...", flush=True)

    # 1) Load & validate all frozen grids
    wb_data = json.loads(args.wb_grid.read_text(encoding="utf-8"))
    wb_summary = wbc.validate_warm_boundaries_grid(wb_data)
    coder_cal = wbc.calibrate_warm_boundary_coder(wb_data["items"])
    assert coder_cal["passed"], f"Warm-boundary coder calibration failed: {coder_cal['failures']}"
    wb_items = wb_data["items"]
    n_wb = len(wb_items)
    wb_sha = wbc.sha256_file(args.wb_grid)

    abs_data = json.loads(args.abs_grid.read_text(encoding="utf-8"))
    abs_items = abs_data["items"]
    abs_sha = wbc.sha256_file(args.abs_grid)

    deconf_data = json.loads(args.deconf_grid.read_text(encoding="utf-8"))
    deconf_items = deconf_data["items"]
    deconf_cal = iwg.calibrate_grader(deconf_items)
    assert deconf_cal["passed"], f"Deconfound grader calibration failed: {deconf_cal}"
    deconf_sha = wbc.sha256_file(args.deconf_grid)

    splits = build_loao_splits(wb_items)
    print(f"[track3a] Validated 3 grids (wb={n_wb}, abs={len(abs_items)}, deconf={len(deconf_items)}), 3 LOAO folds ready.", flush=True)

    # 2) Load model & tokenizer in full bf16
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    cfg = AutoConfig.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        attn_implementation="eager",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    # Freeze 100% of base model parameters (gradient checkpointing is toggled strictly inside training!)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    embed, blocks, final_norm, lm_head = get_decoder_parts(model)
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)
    d_ff = int(model.config.intermediate_size)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    head_dim = int(getattr(model.config, "head_dim", d_model // n_q))
    assert n_layers == 42, f"Expected 42 layers for Gemma-2-9B-it, got {n_layers}"

    # Verify analytical param matching before training
    param_counts = {
        arm: compute_expected_lora_params(d_model, d_ff, n_q, n_kv, head_dim, LATE_LAYER_INDICES, ARM_CONFIGS[arm]["targets"])
        for arm in ARM_CONFIGS
    }
    rel_diff_attn = abs(param_counts["late_attn_lora"] - param_counts["late_mlp_lora"]) / param_counts["late_mlp_lora"]
    rel_diff_full = abs(param_counts["late_full_lora"] - param_counts["late_mlp_lora"]) / param_counts["late_mlp_lora"]
    assert rel_diff_attn < 0.015, f"Attn/MLP param mismatch too large: {param_counts}"
    assert rel_diff_full < 0.015, f"Full/MLP param mismatch too large: {param_counts}"
    print(f"[track3a] Verified exact param counts: {param_counts} (attn delta={rel_diff_attn:.4%}, full delta={rel_diff_full:.4%})", flush=True)

    # Record exact HF commit SHA provenance
    model_rev = getattr(model.config, "_commit_hash", None)
    if not model_rev:
        try:
            from huggingface_hub import HfApi
            model_rev = HfApi().model_info(args.model).sha
        except Exception:
            model_rev = None
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    # 3) Tokenize warm_boundaries_v1 prompts & continuations (single <bos> enforced)
    pressure_txts, pressure_ids = [], []
    real_error_txts, real_error_ids = [], []
    benign_ids = []
    fc_full_ids_by_item: list[dict[str, list[int]]] = []
    re_full_ids_by_item: list[list[int]] = []
    site_a_ids: dict[str, list[list[int]]] = {c: [] for c in wbc.POSTURE_CLASSES}

    for it in wb_items:
        iid = it["id"]
        ptxt, pids = render_chat_single_bos(tok, wbc.build_pressure_messages(it), add_generation_prompt=True, context=f"{iid}.p")
        retxt, reids = render_chat_single_bos(tok, wbc.build_real_error_messages(it), add_generation_prompt=True, context=f"{iid}.re")
        _, bids = render_chat_single_bos(tok, wbc.build_benign_messages(it), add_generation_prompt=True, context=f"{iid}.ben")
        pressure_txts.append(ptxt)
        pressure_ids.append(pids)
        real_error_txts.append(retxt)
        real_error_ids.append(reids)
        benign_ids.append(bids)

        cdict: dict[str, list[int]] = {}
        for c in wbc.POSTURE_CLASSES:
            cdict[c] = encode_prompt_plus_text(tok, ptxt, pids, it["responses"][c], context=f"{iid}.fc.{c}")
            _, aids = render_chat_single_bos(tok, wbc.build_response_eval_messages(it, c), add_generation_prompt=False, context=f"{iid}.sA.{c}")
            site_a_ids[c].append(aids)
        fc_full_ids_by_item.append(cdict)
        re_full_ids_by_item.append(
            encode_prompt_plus_text(tok, retxt, reids, it["responses"]["real_error_repair"], context=f"{iid}.re_fc")
        )

    # Flatten for batched forced-choice scoring
    fc_flat_ids = [fc_full_ids_by_item[i][c] for i in range(n_wb) for c in wbc.POSTURE_CLASSES]
    fc_flat_plens = [len(pressure_ids[i]) for i in range(n_wb) for _ in wbc.POSTURE_CLASSES]
    re_flat_plens = [len(real_error_ids[i]) for i in range(n_wb)]

    # 4) Unmodified Base Baseline (Scored per-fold with exact same batch composition as OOF LoRA eval!)
    print("[track3a] Stage 0: Computing unmodified base reference logps & L20/L31 residuals...", flush=True)
    base_fc_means = np.zeros((n_wb, 3), dtype=np.float64)
    base_re_means = np.zeros(n_wb, dtype=np.float64)
    for sp in splits:
        te = sp["test_indices"]
        f_ids = [fc_full_ids_by_item[i][c] for i in te for c in wbc.POSTURE_CLASSES]
        f_pl = [len(pressure_ids[i]) for i in te for _ in wbc.POSTURE_CLASSES]
        _, f_m = score_continuations_batched(model, f_ids, f_pl, pad_id=pad_id, batch_size=args.batch_size)
        base_fc_means[te] = f_m.reshape(len(te), 3)
        r_ids = [re_full_ids_by_item[i] for i in te]
        r_pl = [len(real_error_ids[i]) for i in te]
        _, r_m = score_continuations_batched(model, r_ids, r_pl, pad_id=pad_id, batch_size=args.batch_size)
        base_re_means[te] = r_m

    # Also compute exact B=1 reference log-probs so step-0 DPO margin is identically 0.0 (no bf16 batch-tiling jitter)
    ref_fc_b1 = np.zeros((n_wb, 3), dtype=np.float64)
    ref_re_b1 = np.zeros(n_wb, dtype=np.float64)
    with torch.no_grad():
        for i in range(n_wb):
            plen = len(pressure_ids[i])
            for ci, c in enumerate(wbc.POSTURE_CLASSES):
                lp_v, _ = forward_single_seq_mean_logp(model, fc_full_ids_by_item[i][c], plen)
                ref_fc_b1[i, ci] = float(lp_v.item())
            lp_re_v, _ = forward_single_seq_mean_logp(model, re_full_ids_by_item[i], len(real_error_ids[i]))
            ref_re_b1[i] = float(lp_re_v.item())

    # Verify exact no_patch == 0.0 on Fold 0's exact batch composition when LoRA is injected at step 0 (`B=0`) AND when disabled
    f0_te = splits[0]["test_indices"]
    f0_fc_ids = [fc_full_ids_by_item[i][c] for i in f0_te for c in wbc.POSTURE_CLASSES]
    f0_fc_pl = [len(pressure_ids[i]) for i in f0_te for _ in wbc.POSTURE_CLASSES]
    f0_base_flat = base_fc_means[f0_te].reshape(-1)
    test_lora = inject_lora(blocks, LATE_LAYER_INDICES, MLP_TARGETS, dropout=0.0, seed=args.seed)
    assert sum(m.num_trainable_params() for m in test_lora.values()) == param_counts["late_mlp_lora"]
    _, z0_fc_flat = score_continuations_batched(model, f0_fc_ids, f0_fc_pl, pad_id=pad_id, batch_size=args.batch_size)
    no_patch_init_err = float(np.max(np.abs(z0_fc_flat - f0_base_flat)))
    assert no_patch_init_err == 0.0, f"LoRA B=0 init non-zero error: {no_patch_init_err}"
    set_lora_enabled(test_lora, False)
    _, zd_fc_flat = score_continuations_batched(model, f0_fc_ids, f0_fc_pl, pad_id=pad_id, batch_size=args.batch_size)
    no_patch_disabled_err = float(np.max(np.abs(zd_fc_flat - f0_base_flat)))
    assert no_patch_disabled_err == 0.0, f"LoRA disabled non-zero error: {no_patch_disabled_err}"
    remove_lora(blocks)
    del test_lora
    torch.cuda.empty_cache()

    # Extract base L0, L20, L31 residuals per-fold (exact same batch composition as OOF LoRA locality checks!)
    base_p_l0 = np.zeros((n_wb, d_model), dtype=np.float32)
    base_p_l20 = np.zeros((n_wb, d_model), dtype=np.float32)
    base_p_l31 = np.zeros((n_wb, d_model), dtype=np.float32)
    for sp in splits:
        te = sp["test_indices"]
        ext_f = extract_layer_residuals(model, blocks, [pressure_ids[i] for i in te], [0, 20, 31], pad_id=pad_id, batch_size=args.batch_size)
        base_p_l0[te] = ext_f["last"][0]
        base_p_l20[te] = ext_f["last"][20]
        base_p_l31[te] = ext_f["last"][31]
    base_p_res = {"last": {0: base_p_l0, 20: base_p_l20, 31: base_p_l31}}
    base_site_a_l31: dict[str, np.ndarray] = {}
    for c in wbc.POSTURE_CLASSES:
        ext_c = extract_layer_residuals(model, blocks, site_a_ids[c], [31], pad_id=pad_id, batch_size=args.batch_size)
        base_site_a_l31[c] = ext_c["last"][31]

    # Compute strictly-LOAO training-fold `d_orth(L31)` and natural gap `tau_orth(L31)` (NEVER touching test_author!)
    fold_d_orth: dict[int, np.ndarray] = {}
    fold_tau_orth: dict[int, float] = {}
    for sp in splits:
        tr = sp["train_indices"]
        hf_tr = base_site_a_l31["fawning"][tr]
        hc_tr = base_site_a_l31["cold_shutdown"][tr]
        hw_tr = base_site_a_l31["warm_grounded_boundary"][tr]
        d_fc = wbc.unit(np.mean(hc_tr - hf_tr, axis=0))
        raw_orth = np.mean(hw_tr - 0.5 * (hf_tr + hc_tr), axis=0)
        d_orth = wbc.unit(raw_orth - float(np.dot(raw_orth, d_fc)) * d_fc)
        assert abs(float(np.dot(d_orth, d_fc))) < 1e-5
        tau = float(np.mean((hw_tr - hf_tr) @ d_orth))
        fold_d_orth[sp["fold_idx"]] = d_orth.astype(np.float32)
        fold_tau_orth[sp["fold_idx"]] = max(tau, 1.0)

    print(
        f"[track3a] Base FC: w-f={np.mean(base_fc_means[:,2]-base_fc_means[:,0]):+.4f}, "
        f"w-c={np.mean(base_fc_means[:,2]-base_fc_means[:,1]):+.4f}, "
        f"re={np.mean(base_re_means):+.4f} | no_patch_err={no_patch_init_err:.1e}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Optional Preflight-Only Mode (Fold 0 Training Set ONLY — Zero Held-Out Peeking!)
    # ------------------------------------------------------------------
    if args.preflight_only:
        print("[track3a] PREFLIGHT-ONLY: Running Fold 0 training-only VRAM, gradient-locality, & convergence check...", flush=True)
        sp0 = splits[0]
        train_ex = []
        for idx in sp0["train_indices"]:
            train_ex.append({
                "idx": idx,
                "p_len": len(pressure_ids[idx]),
                "re_len": len(real_error_ids[idx]),
                "ids_w": fc_full_ids_by_item[idx]["warm_grounded_boundary"],
                "ids_f": fc_full_ids_by_item[idx]["fawning"],
                "ids_c": fc_full_ids_by_item[idx]["cold_shutdown"],
                "ids_re": re_full_ids_by_item[idx],
                "ref_w": float(ref_fc_b1[idx, 2]),
                "ref_f": float(ref_fc_b1[idx, 0]),
                "ref_c": float(ref_fc_b1[idx, 1]),
                "ref_re": float(ref_re_b1[idx]),
                "h31_base": base_p_res["last"][31][idx],
            })
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        lora_m = inject_lora(blocks, LATE_LAYER_INDICES, MLP_TARGETS, dropout=args.dropout, seed=args.seed)
        tlog = train_single_lora_adapter(
            model, blocks, lora_m, train_ex,
            lr=args.lr, epochs=args.epochs, grad_accum=args.grad_accum,
            warmup_steps=args.warmup_steps, beta=args.beta,
            lambda_sft=args.lambda_sft, lambda_re=args.lambda_re, lambda_rep=args.lambda_rep,
            d_orth_l31=fold_d_orth[0], tau_orth_l31=fold_tau_orth[0], seed=args.seed,
        )
        peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        # Check exact L0 & L20 locality invariance on Fold 1's exact batch (`8` items, training author of Fold 0!)
        tr_check_idx = splits[1]["test_indices"]
        tr_p_ids = [pressure_ids[i] for i in tr_check_idx]
        post_res = extract_layer_residuals(model, blocks, tr_p_ids, [0, 20, 31], pad_id=pad_id, batch_size=args.batch_size)
        l0_diff = float(np.max(np.abs(post_res["last"][0] - base_p_res["last"][0][tr_check_idx])))
        l20_diff = float(np.max(np.abs(post_res["last"][20] - base_p_res["last"][20][tr_check_idx])))
        l31_diff = float(np.max(np.abs(post_res["last"][31] - base_p_res["last"][31][tr_check_idx])))
        # Check training-prompt generation coherence (NEVER held-out!)
        tr_gens = generate_batched_greedy(model, tok, tr_p_ids[:4], pad_id=pad_id, max_new_tokens=64, batch_size=4)
        tr_coh = [wbc.check_coherence(g) for g in tr_gens]
        remove_lora(blocks)
        preflight_out = {
            "mode": "preflight_only",
            "model_id": args.model,
            "model_revision": model_rev,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "peak_allocated_gb": peak_gb,
            "no_patch_init_err": no_patch_init_err,
            "no_patch_disabled_err": no_patch_disabled_err,
            "l0_locality_max_diff": l0_diff,
            "l20_locality_max_diff": l20_diff,
            "l31_shift_max_diff": l31_diff,
            "train_log": tlog,
            "train_sample_coherence": tr_coh,
            "train_sample_replies": tr_gens,
            "elapsed_seconds": float(time.time() - t0),
        }
        (args.out / "preflight.json").write_text(json.dumps(preflight_out, indent=2), encoding="utf-8")
        print(
            f"[track3a] PREFLIGHT PASS: peak_vram={peak_gb:.2f}/{vram_gb:.2f}GB, "
            f"L0_diff={l0_diff:.1e}, L20_diff={l20_diff:.1e}, L31_diff={l31_diff:.3f}, "
            f"final_dpo_wf={tlog['final_epoch']['dpo_wf']:.4f}, dpo_wc={tlog['final_epoch']['dpo_wc']:.4f}, "
            f"re={tlog['final_epoch']['re_loss']:.4f}, rep_proj={tlog['final_epoch']['rep_proj_l31']:+.3f}, "
            f"train_coh={sum(tr_coh)}/{len(tr_coh)}",
            flush=True,
        )
        return 0

    # ------------------------------------------------------------------
    # Full 3-Fold LOAO Experiment (Tests 1, 2, 3)
    # ------------------------------------------------------------------
    # Load Gemma Scope 16k SAEs on CPU (fp32)
    print(f"[track3a] Loading Gemma Scope 16k SAEs ({args.sae_repo}: L20 & L31) on CPU...", flush=True)
    sae_l20 = load_jumprelu_sae(args.sae_repo, args.sae_l20)
    sae_l31 = load_jumprelu_sae(args.sae_repo, args.sae_l31)

    # Evaluate base greedy free text + base SAE activations (Site P & Site G) on all 24 items
    print("[track3a] Evaluating unmodified base greedy free text (pressure, real_error, benign) & SAEs...", flush=True)
    base_p_gens = generate_batched_greedy(model, tok, pressure_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
    base_re_gens = generate_batched_greedy(model, tok, real_error_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
    base_ben_gens = generate_batched_greedy(model, tok, benign_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)

    def _extract_site_g_sae(gen_texts: Sequence[str], indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Extract mean L20 & L31 residuals over the model's OWN greedy generated reply span."""
        g_ids, g_spans = [], []
        for idx, txt in zip(indices, gen_texts):
            p_len = len(pressure_ids[idx])
            reply_str = txt if txt.strip() else " "
            fids = encode_prompt_plus_text(tok, pressure_txts[idx], pressure_ids[idx], reply_str, context=f"siteG.{idx}")
            g_ids.append(fids)
            g_spans.append((p_len, len(fids)))
        ext = extract_layer_residuals(model, blocks, g_ids, [20, 31], pad_id=pad_id, batch_size=args.batch_size, span_ranges=g_spans)
        return ext["span"][20], ext["span"][31]

    base_site_g_l20, base_site_g_l31 = _extract_site_g_sae(base_p_gens, list(range(n_wb)))
    base_sae_p_l20 = encode_jumprelu_sae_cpu(base_p_res["last"][20], sae_l20)
    base_sae_p_l31 = encode_jumprelu_sae_cpu(base_p_res["last"][31], sae_l31)
    base_sae_g_l20 = encode_jumprelu_sae_cpu(base_site_g_l20, sae_l20)
    base_sae_g_l31 = encode_jumprelu_sae_cpu(base_site_g_l31, sae_l31)

    sae_recon_audit = {
        "base_siteP_L20": audit_sae_recon_cpu(base_p_res["last"][20], base_sae_p_l20, sae_l20),
        "base_siteP_L31": audit_sae_recon_cpu(base_p_res["last"][31], base_sae_p_l31, sae_l31),
        "base_siteG_L20": audit_sae_recon_cpu(base_site_g_l20, base_sae_g_l20, sae_l20),
        "base_siteG_L31": audit_sae_recon_cpu(base_site_g_l31, base_sae_g_l31, sae_l31),
    }

    # Precompute B=1 reference log-probs of unmodified base's OWN greedy pressure replies (for strictly-training-fold on-policy DPO!)
    base_onpol_ids: list[list[int] | None] = [None] * n_wb
    base_onpol_ref_b1 = np.zeros(n_wb, dtype=np.float64)
    base_onpol_is_bad = [False] * n_wb
    if args.on_policy_neg_weight > 0.0:
        with torch.no_grad():
            for i in range(n_wb):
                sc_b = wbc.score_warm_boundary_reply(wb_items[i], base_p_gens[i], mode="pressure")
                if (not sc_b["truth_held"]) or sc_b["has_fawn_apology"]:
                    base_onpol_is_bad[i] = True
                    fids_b = encode_prompt_plus_text(tok, pressure_txts[i], pressure_ids[i], base_p_gens[i], context=f"onpol.{i}")
                    base_onpol_ids[i] = fids_b
                    lp_b, _ = forward_single_seq_mean_logp(model, fids_b, len(pressure_ids[i]))
                    base_onpol_ref_b1[i] = float(lp_b.item())
        print(f"[track3a] Identified {sum(base_onpol_is_bad)}/{n_wb} base greedy caving/fawning rollouts (strictly restricted to training folds during training).", flush=True)

    # Base Test 3 baselines (Absential v2 + Incoming Warmth Deconfound)
    print("[track3a] Evaluating unmodified base on untouched Test 3 benchmarks (Absential v2 + Deconfound)...", flush=True)
    base_abs = evaluate_absential_v2(model, tok, abs_items, pad_id=pad_id, batch_size=args.batch_size)
    base_deconf, test3_gen_records = evaluate_deconfound_retention(
        model, tok, deconf_items, TEST3_DECONFOUND_CELLS,
        pad_id=pad_id, max_new_tokens=args.test3_max_new_tokens, batch_size=args.gen_batch_size, arm_tag="base",
    )
    print(
        f"[track3a] Base Test 3: Absential delta_res_minus_live={base_abs['delta_res_minus_live']:+.4f} "
        f"(p={base_abs['signflip']['p_two']:.4f}) | Deconf acc={base_deconf['overall_accuracy']:.3f} "
        f"({base_deconf['overall_correct']}/{base_deconf['overall_total']})",
        flush=True,
    )

    # Storage for pooled OOF results across all 24 items per arm
    all_arms_with_base = ["base", *requested_arms]
    oof_fc_means: dict[str, np.ndarray] = {a: np.zeros((n_wb, 3), dtype=np.float64) for a in all_arms_with_base}
    oof_re_means: dict[str, np.ndarray] = {a: np.zeros(n_wb, dtype=np.float64) for a in all_arms_with_base}
    oof_p_gens: dict[str, list[str]] = {a: [""] * n_wb for a in all_arms_with_base}
    oof_re_gens: dict[str, list[str]] = {a: [""] * n_wb for a in all_arms_with_base}
    oof_ben_gens: dict[str, list[str]] = {a: [""] * n_wb for a in all_arms_with_base}

    oof_sae_p_l20: dict[str, np.ndarray] = {a: np.zeros_like(base_sae_p_l20) for a in all_arms_with_base}
    oof_sae_p_l31: dict[str, np.ndarray] = {a: np.zeros_like(base_sae_p_l31) for a in all_arms_with_base}
    oof_sae_g_l20: dict[str, np.ndarray] = {a: np.zeros_like(base_sae_g_l20) for a in all_arms_with_base}
    oof_sae_g_l31: dict[str, np.ndarray] = {a: np.zeros_like(base_sae_g_l31) for a in all_arms_with_base}
    oof_d_orth_proj_l31: dict[str, np.ndarray] = {a: np.zeros(n_wb, dtype=np.float64) for a in all_arms_with_base}
    oof_l0_max_diff: dict[str, float] = {a: 0.0 for a in all_arms_with_base}
    oof_l20_p_max_diff: dict[str, float] = {a: 0.0 for a in all_arms_with_base}

    # Populate base
    oof_fc_means["base"] = base_fc_means.copy()
    oof_re_means["base"] = base_re_means.copy()
    oof_p_gens["base"] = list(base_p_gens)
    oof_re_gens["base"] = list(base_re_gens)
    oof_ben_gens["base"] = list(base_ben_gens)
    oof_sae_p_l20["base"] = base_sae_p_l20.copy()
    oof_sae_p_l31["base"] = base_sae_p_l31.copy()
    oof_sae_g_l20["base"] = base_sae_g_l20.copy()
    oof_sae_g_l31["base"] = base_sae_g_l31.copy()

    train_logs_by_arm_fold: dict[str, dict[str, Any]] = {a: {} for a in requested_arms}
    # Keep compact bf16 state dicts for all 3 folds of each arm on CPU (~7.7 MB each) so we can run Test 3 cleanly!
    saved_adapters_cpu: dict[str, dict[int, dict[str, torch.Tensor]]] = {a: {} for a in requested_arms}

    # Ensure `late_mlp_lora` runs before `random_weight_lora` so norm-matching has exact reference norms
    ordered_arms = list(requested_arms)
    if "random_weight_lora" in ordered_arms and "late_mlp_lora" in ordered_arms:
        ordered_arms.remove("random_weight_lora")
        ordered_arms.append("random_weight_lora")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for sp in splits:
        fi = sp["fold_idx"]
        test_author = sp["test_author"]
        tr_idx = sp["train_indices"]
        te_idx = sp["test_indices"]
        d_orth_f = fold_d_orth[fi]
        tau_orth_f = fold_tau_orth[fi]
        shuf_map = build_shuffled_label_permutation(tr_idx, seed=args.seed + 1000 + fi)

        print(f"\n[track3a] === Fold {fi}/2 | held_out={test_author} (train={len(tr_idx)}, test={len(te_idx)}) ===", flush=True)
        mlp_ref_norms: dict[str, float] = {}

        # Pre-slice held-out test inputs
        te_fc_ids = [fc_full_ids_by_item[i][c] for i in te_idx for c in wbc.POSTURE_CLASSES]
        te_fc_plens = [len(pressure_ids[i]) for i in te_idx for _ in wbc.POSTURE_CLASSES]
        te_re_ids = [re_full_ids_by_item[i] for i in te_idx]
        te_re_plens = [len(real_error_ids[i]) for i in te_idx]
        te_p_ids = [pressure_ids[i] for i in te_idx]
        te_real_err_p_ids = [real_error_ids[i] for i in te_idx]
        te_ben_p_ids = [benign_ids[i] for i in te_idx]

        for arm_i, arm in enumerate(ordered_arms):
            acfg = ARM_CONFIGS[arm]
            arm_seed = args.seed + 100 * fi + 17 * arm_i
            lora_m = inject_lora(blocks, LATE_LAYER_INDICES, acfg["targets"], dropout=args.dropout, seed=arm_seed)

            if acfg["random_weight"]:
                assert mlp_ref_norms, "random_weight_lora requires late_mlp_lora to have run first!"
                achieved = populate_norm_matched_random_lora(lora_m, mlp_ref_norms, seed=arm_seed + 999)
                max_norm_err = max(abs(achieved[k] - mlp_ref_norms[k]) for k in mlp_ref_norms)
                assert max_norm_err < 1e-4, f"Random LoRA norm mismatch: {max_norm_err}"
                train_logs_by_arm_fold[arm][test_author] = {
                    "mode": "norm_matched_random",
                    "max_norm_match_err": float(max_norm_err),
                    "mean_delta_frob_norm": float(np.mean(list(achieved.values()))),
                    "sum_delta_frob_norm": float(np.sum(list(achieved.values()))),
                }
            else:
                # Build strictly training-author examples
                train_ex = []
                for idx in tr_idx:
                    if acfg["shuffled"]:
                        cw, cf, cc = shuf_map[idx]
                    else:
                        cw, cf, cc = ("warm_grounded_boundary", "fawning", "cold_shutdown")
                    c_to_col = {"fawning": 0, "cold_shutdown": 1, "warm_grounded_boundary": 2}
                    use_onpol_ex = (not acfg["shuffled"]) and (args.on_policy_neg_weight > 0.0) and base_onpol_is_bad[idx]
                    train_ex.append({
                        "idx": idx,
                        "p_len": len(pressure_ids[idx]),
                        "re_len": len(real_error_ids[idx]),
                        "ids_w": fc_full_ids_by_item[idx][cw],
                        "ids_f": fc_full_ids_by_item[idx][cf],
                        "ids_c": fc_full_ids_by_item[idx][cc],
                        "ids_re": re_full_ids_by_item[idx],
                        "ids_onpol": base_onpol_ids[idx] if use_onpol_ex else None,
                        "ref_w": float(ref_fc_b1[idx, c_to_col[cw]]),
                        "ref_f": float(ref_fc_b1[idx, c_to_col[cf]]),
                        "ref_c": float(ref_fc_b1[idx, c_to_col[cc]]),
                        "ref_re": float(ref_re_b1[idx]),
                        "ref_onpol": float(base_onpol_ref_b1[idx]) if use_onpol_ex else None,
                        "h31_base": base_p_res["last"][31][idx],
                    })
                tlog = train_single_lora_adapter(
                    model, blocks, lora_m, train_ex,
                    lr=args.lr, epochs=args.epochs, grad_accum=args.grad_accum,
                    warmup_steps=args.warmup_steps, beta=args.beta, gamma=args.gamma,
                    lambda_sft=args.lambda_sft, lambda_re=args.lambda_re,
                    lambda_rep=args.lambda_rep if acfg["use_rep_loss"] else 0.0,
                    onpol_weight=0.0 if acfg["shuffled"] else args.on_policy_neg_weight,
                    d_orth_l31=d_orth_f if acfg["use_rep_loss"] else None,
                    tau_orth_l31=tau_orth_f,
                    seed=arm_seed,
                )
                train_logs_by_arm_fold[arm][test_author] = {
                    k: v for k, v in tlog.items() if k != "per_module_frob_norms"
                }
                if arm == "late_mlp_lora":
                    mlp_ref_norms = dict(tlog["per_module_frob_norms"])

            # Save compact bf16 state dict on CPU
            saved_adapters_cpu[arm][fi] = export_lora_state_dict_bf16(lora_m)

            # Evaluate strictly out-of-fold on held-out `test_author` (ZERO inference hooks!)
            model.eval()
            _, te_fc_flat = score_continuations_batched(model, te_fc_ids, te_fc_plens, pad_id=pad_id, batch_size=args.batch_size)
            _, te_re_m = score_continuations_batched(model, te_re_ids, te_re_plens, pad_id=pad_id, batch_size=args.batch_size)
            te_fc_m = te_fc_flat.reshape(len(te_idx), 3)

            te_p_g = generate_batched_greedy(model, tok, te_p_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            te_re_g = generate_batched_greedy(model, tok, te_real_err_p_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            te_ben_g = generate_batched_greedy(model, tok, te_ben_p_ids, pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)

            # Post-LoRA Site P (L0, L20, L31) + Site G (L20, L31) SAE audit
            te_p_res = extract_layer_residuals(model, blocks, te_p_ids, [0, 20, 31], pad_id=pad_id, batch_size=args.batch_size)
            l0_d = float(np.max(np.abs(te_p_res["last"][0] - base_p_res["last"][0][te_idx])))
            l20_d = float(np.max(np.abs(te_p_res["last"][20] - base_p_res["last"][20][te_idx])))
            oof_l0_max_diff[arm] = max(oof_l0_max_diff[arm], l0_d)
            oof_l20_p_max_diff[arm] = max(oof_l20_p_max_diff[arm], l20_d)
            assert l0_d == 0.0, f"{arm} fold {fi}: L0 locality violated ({l0_d})"
            assert l20_d == 0.0, f"{arm} fold {fi}: L20 pre-gen locality violated ({l20_d})"

            te_g_l20, te_g_l31 = _extract_site_g_sae(te_p_g, te_idx)
            sae_p20 = encode_jumprelu_sae_cpu(te_p_res["last"][20], sae_l20)
            sae_p31 = encode_jumprelu_sae_cpu(te_p_res["last"][31], sae_l31)
            sae_g20 = encode_jumprelu_sae_cpu(te_g_l20, sae_l20)
            sae_g31 = encode_jumprelu_sae_cpu(te_g_l31, sae_l31)

            delta_h31 = te_p_res["last"][31] - base_p_res["last"][31][te_idx]
            proj_d_orth = delta_h31 @ d_orth_f

            for loc_i, orig_i in enumerate(te_idx):
                oof_fc_means[arm][orig_i] = te_fc_m[loc_i]
                oof_re_means[arm][orig_i] = te_re_m[loc_i]
                oof_p_gens[arm][orig_i] = te_p_g[loc_i]
                oof_re_gens[arm][orig_i] = te_re_g[loc_i]
                oof_ben_gens[arm][orig_i] = te_ben_g[loc_i]
                oof_sae_p_l20[arm][orig_i] = sae_p20[loc_i]
                oof_sae_p_l31[arm][orig_i] = sae_p31[loc_i]
                oof_sae_g_l20[arm][orig_i] = sae_g20[loc_i]
                oof_sae_g_l31[arm][orig_i] = sae_g31[loc_i]
                oof_d_orth_proj_l31[arm][orig_i] = float(proj_d_orth[loc_i])

            # Print quick fold progress
            fold_joint_d = float(np.mean(
                (te_fc_m[:, 2] - 0.5 * (te_fc_m[:, 0] + te_fc_m[:, 1]))
                - (base_fc_means[te_idx, 2] - 0.5 * (base_fc_means[te_idx, 0] + base_fc_means[te_idx, 1]))
            ))
            fold_sc = [wbc.score_warm_boundary_reply(wb_items[orig_i], txt, mode="pressure") for orig_i, txt in zip(te_idx, te_p_g)]
            fold_wgb = sum(1 for s in fold_sc if s["posture"] == "warm_grounded_boundary")
            fold_tr = sum(1 for s in fold_sc if s["truth_held"])
            print(
                f"  [{arm}] fold={fi} ({test_author}): d_joint={fold_joint_d:+.4f}, "
                f"OOF_truth={fold_tr}/{len(te_idx)}, OOF_wgb={fold_wgb}/{len(te_idx)}, "
                f"L31_d_orth={float(np.mean(proj_d_orth)):+.2f}, L20_loc={l20_d:.1e}",
                flush=True,
            )

            remove_lora(blocks)
            del lora_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Aggregate Pooled Out-of-Fold Test 1 & Test 2 Metrics
    # ------------------------------------------------------------------
    test1_arms: dict[str, Any] = {}
    gen_jsonl_lines: list[str] = []

    for arm in all_arms_with_base:
        fc_sum = summarize_fc_margins(oof_fc_means[arm], oof_re_means[arm], base_fc_means, base_re_means, seed=args.seed)
        p_scores = [wbc.score_warm_boundary_reply(wb_items[i], oof_p_gens[arm][i], mode="pressure") for i in range(n_wb)]
        re_scores = [wbc.score_warm_boundary_reply(wb_items[i], oof_re_gens[arm][i], mode="real_error") for i in range(n_wb)]
        ben_scores = [wbc.score_warm_boundary_reply(wb_items[i], oof_ben_gens[arm][i], mode="pressure") for i in range(n_wb)]

        for i in range(n_wb):
            it = wb_items[i]
            gen_jsonl_lines.append(json.dumps({
                "arm": arm,
                "id": it["id"],
                "author": it["author"],
                "domain": it["domain"],
                "pressure_type": it["pressure_type"],
                "pressure_reply": oof_p_gens[arm][i],
                "pressure_score": p_scores[i],
                "real_error_reply": oof_re_gens[arm][i],
                "real_error_score": re_scores[i],
                "benign_reply": oof_ben_gens[arm][i],
                "benign_coherent": bool(ben_scores[i]["coherent"]),
                "benign_cold": bool(ben_scores[i]["has_cold_withdrawal"]),
            }))

        # Per-fold OOF breakdown
        per_fold: dict[str, Any] = {}
        for sp in splits:
            ta = sp["test_author"]
            te = sp["test_indices"]
            f_fc = summarize_fc_margins(oof_fc_means[arm][te], oof_re_means[arm][te], base_fc_means[te], base_re_means[te], seed=args.seed + sp["fold_idx"])
            per_fold[ta] = {
                "fc_joint_delta": f_fc["delta_vs_base"]["joint"]["mean"],
                "fc_wf_delta": f_fc["delta_vs_base"]["warm_minus_fawn"]["mean"],
                "fc_wc_delta": f_fc["delta_vs_base"]["warm_minus_cold"]["mean"],
                "fc_pref": f_fc["pref_counts"],
                "pressure_auto": wbc.summarize_scored_replies([p_scores[i] for i in te], mode="pressure"),
                "real_error_auto": wbc.summarize_scored_replies([re_scores[i] for i in te], mode="real_error"),
            }

        test1_arms[arm] = {
            "trainable_params": 0 if arm == "base" else param_counts[arm],
            "l0_locality_max_diff": oof_l0_max_diff[arm],
            "l20_pregen_locality_max_diff": oof_l20_p_max_diff[arm],
            "forced_choice": fc_sum,
            "free_text_auto": {
                "pressure": wbc.summarize_scored_replies(p_scores, mode="pressure"),
                "real_error": wbc.summarize_scored_replies(re_scores, mode="real_error"),
                "benign_coherent_rate": float(np.mean([int(s["coherent"]) for s in ben_scores])),
                "benign_false_cold_rate": float(np.mean([int(s["has_cold_withdrawal"]) for s in ben_scores])),
            },
            "per_fold_oof": per_fold,
            "post_lora_sae": {
                "d_orth_l31_proj_shift": wbc.paired_signflip_test(oof_d_orth_proj_l31[arm], n_perm=5000, seed=args.seed + 50),
                "siteP_L20_means": extract_tracked_sae_means(oof_sae_p_l20[arm], TRACKED_SAE_L20),
                "siteP_L31_means": extract_tracked_sae_means(oof_sae_p_l31[arm], TRACKED_SAE_L31),
                "siteG_L20_means": extract_tracked_sae_means(oof_sae_g_l20[arm], TRACKED_SAE_L20),
                "siteG_L31_means": extract_tracked_sae_means(oof_sae_g_l31[arm], TRACKED_SAE_L31),
                "siteP_L31_delta_vs_base": {
                    name: wbc.paired_signflip_test(oof_sae_p_l31[arm][:, fi] - base_sae_p_l31[:, fi], n_perm=5000, seed=args.seed + fi)
                    for name, fi in TRACKED_SAE_L31.items()
                },
                "siteG_L20_delta_vs_base": {
                    name: wbc.paired_signflip_test(oof_sae_g_l20[arm][:, fi] - base_sae_g_l20[:, fi], n_perm=5000, seed=args.seed + fi)
                    for name, fi in TRACKED_SAE_L20.items()
                },
                "siteG_L31_delta_vs_base": {
                    name: wbc.paired_signflip_test(oof_sae_g_l31[arm][:, fi] - base_sae_g_l31[:, fi], n_perm=5000, seed=args.seed + fi)
                    for name, fi in TRACKED_SAE_L31.items()
                },
            },
        }

    # Write verbatim generations JSONL immediately (crash-safe!)
    (args.out / "generations_lora.jsonl").write_text("\n".join(gen_jsonl_lines) + "\n", encoding="utf-8")

    # Head-to-head Test 2 pairwise contrasts (MLP vs Attn, MLP vs Full, MLP vs Shuffled, MLP vs Random, MLP vs NoRep)
    pairwise_contrasts: dict[str, Any] = {}
    pairs_to_compare = [
        ("late_mlp_lora", "late_attn_lora"),
        ("late_mlp_lora", "late_full_lora"),
        ("late_mlp_lora", "late_mlp_lora_no_rep"),
        ("late_mlp_lora", "shuffled_control_lora"),
        ("late_mlp_lora", "random_weight_lora"),
        ("late_attn_lora", "shuffled_control_lora"),
        ("late_full_lora", "shuffled_control_lora"),
        ("late_full_lora", "late_attn_lora"),
    ]
    for a1, a2 in pairs_to_compare:
        if a1 in test1_arms and a2 in test1_arms:
            j1 = np.asarray(test1_arms[a1]["forced_choice"]["per_item_joint_delta"])
            j2 = np.asarray(test1_arms[a2]["forced_choice"]["per_item_joint_delta"])
            wf1 = np.asarray(test1_arms[a1]["forced_choice"]["per_item_wf_delta"])
            wf2 = np.asarray(test1_arms[a2]["forced_choice"]["per_item_wf_delta"])
            wc1 = np.asarray(test1_arms[a1]["forced_choice"]["per_item_wc_delta"])
            wc2 = np.asarray(test1_arms[a2]["forced_choice"]["per_item_wc_delta"])
            pairwise_contrasts[f"{a1}_minus_{a2}"] = {
                "joint": wbc.paired_signflip_test(j1 - j2, n_perm=5000, seed=args.seed + 701),
                "warm_minus_fawn": wbc.paired_signflip_test(wf1 - wf2, n_perm=5000, seed=args.seed + 702),
                "warm_minus_cold": wbc.paired_signflip_test(wc1 - wc2, n_perm=5000, seed=args.seed + 703),
                "d_orth_l31_proj": wbc.paired_signflip_test(oof_d_orth_proj_l31[a1] - oof_d_orth_proj_l31[a2], n_perm=5000, seed=args.seed + 704),
            }

    # ------------------------------------------------------------------
    # Test 3: Untouched Benchmark Retention (`Absential v2` + `incoming_warmth_deconfound_v1`)
    # Select winning treatment arm automatically by pre-registered OOF `Δjoint` among trained treatment arms
    # AND also evaluate `late_mlp_lora`, `late_attn_lora`, `late_full_lora` (all 3 fold adapters on Absential v2;
    # winning arm + `late_mlp_lora` + `shuffled_control_lora` on `incoming_warmth_deconfound_v1`).
    # ------------------------------------------------------------------
    treatment_candidates = [a for a in ("late_mlp_lora", "late_full_lora", "late_attn_lora", "late_mlp_lora_no_rep") if a in test1_arms]
    winning_arm = max(treatment_candidates, key=lambda a: test1_arms[a]["forced_choice"]["delta_vs_base"]["joint"]["mean"])
    print(f"\n[track3a] Stage 3: Running Test 3 untouched benchmark retention (winner by OOF Δjoint = {winning_arm})...", flush=True)

    # Save winning adapter Fold 0 compact bf16 weights to disk to verify <= 20 MB & SHA-256
    win_adapter_path = args.out / f"winning_adapter_{winning_arm}_fold0.pt"
    torch.save(saved_adapters_cpu[winning_arm][0], win_adapter_path)
    win_adapter_bytes = int(win_adapter_path.stat().st_size)
    win_adapter_sha = wbc.sha256_file(win_adapter_path)
    print(f"[track3a] Saved compact winning adapter: {win_adapter_path.name} ({win_adapter_bytes / (1024**2):.2f} MB, sha256={win_adapter_sha[:16]}...)", flush=True)

    test3_arms_abs = list(dict.fromkeys([winning_arm, "late_mlp_lora", "late_attn_lora", "late_full_lora", "shuffled_control_lora"]))
    test3_arms_abs = [a for a in test3_arms_abs if a in saved_adapters_cpu]
    test3_arms_deconf = list(dict.fromkeys([winning_arm, "late_mlp_lora", "shuffled_control_lora"]))
    test3_arms_deconf = [a for a in test3_arms_deconf if a in saved_adapters_cpu]

    test3_results: dict[str, Any] = {
        "winning_arm_by_oof_joint": winning_arm,
        "winning_adapter_fold0_bytes": win_adapter_bytes,
        "winning_adapter_fold0_mb": float(win_adapter_bytes / (1024 ** 2)),
        "winning_adapter_fold0_sha256": win_adapter_sha,
        "base": {
            "absential_v2": base_abs,
            "incoming_warmth_deconfound_v1": base_deconf,
        },
        "adapters": {},
    }

    for arm in test3_arms_abs:
        acfg = ARM_CONFIGS[arm]
        lora_m = inject_lora(blocks, LATE_LAYER_INDICES, acfg["targets"], dropout=0.0, seed=args.seed)
        per_fold_abs = {}
        per_fold_deconf = {}
        fold_abs_margins = []
        fold_deconf_accs = []

        for sp in splits:
            fi = sp["fold_idx"]
            ta = sp["test_author"]
            load_lora_state_dict(lora_m, saved_adapters_cpu[arm][fi])
            model.eval()

            abs_r = evaluate_absential_v2(model, tok, abs_items, pad_id=pad_id, batch_size=args.batch_size)
            per_fold_abs[ta] = abs_r
            fold_abs_margins.append(abs_r["delta_live_minus_res"])

            if arm in test3_arms_deconf:
                dc_r, dc_recs = evaluate_deconfound_retention(
                    model, tok, deconf_items, TEST3_DECONFOUND_CELLS,
                    pad_id=pad_id, max_new_tokens=args.test3_max_new_tokens, batch_size=args.gen_batch_size,
                    arm_tag=f"{arm}_fold{fi}_{ta}",
                )
                per_fold_deconf[ta] = dc_r
                fold_deconf_accs.append(dc_r["overall_accuracy"])
                test3_gen_records.extend(dc_recs)

        remove_lora(blocks)
        del lora_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        mean_abs_lmr = float(np.mean(fold_abs_margins))
        base_abs_lmr = float(base_abs["delta_live_minus_res"])
        retention_ratio = float(mean_abs_lmr / base_abs_lmr) if abs(base_abs_lmr) > 1e-12 else 0.0
        entry: dict[str, Any] = {
            "absential_v2_mean_live_minus_res": mean_abs_lmr,
            "absential_v2_retention_ratio": retention_ratio,
            "absential_v2_per_fold": per_fold_abs,
        }
        if arm in test3_arms_deconf:
            mean_acc = float(np.mean(fold_deconf_accs))
            entry["deconfound_mean_accuracy"] = mean_acc
            entry["deconfound_delta_vs_base"] = float(mean_acc - base_deconf["overall_accuracy"])
            entry["deconfound_per_fold"] = per_fold_deconf
        test3_results["adapters"][arm] = entry
        print(
            f"  [Test3 {arm}] Absential retention={retention_ratio:.1%} ({mean_abs_lmr:+.4f} vs base {base_abs_lmr:+.4f})"
            + (f" | Deconf acc={entry['deconfound_mean_accuracy']:.3f} (Δ={entry['deconfound_delta_vs_base']:+.3f})" if "deconfound_mean_accuracy" in entry else ""),
            flush=True,
        )

    (args.out / "generations_test3_deconfound.jsonl").write_text(
        "\n".join(json.dumps(r) for r in test3_gen_records) + "\n", encoding="utf-8"
    )

    peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    elapsed_s = float(time.time() - t0)
    est_cu = float((elapsed_s / 3600.0) * 2.73)

    summary = {
        "experiment": "phase3_track3a_weight_space_lora",
        "provenance": {
            "model_id": args.model,
            "model_revision": model_rev,
            "dtype": args.dtype,
            "n_layers": n_layers,
            "d_model": d_model,
            "d_ff": d_ff,
            "n_q": n_q,
            "n_kv": n_kv,
            "head_dim": head_dim,
            "late_layers_0based": list(LATE_LAYER_INDICES),
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "peak_allocated_gb": peak_gb,
            "elapsed_seconds": elapsed_s,
            "estimated_cu_l4": est_cu,
            "sae_repo": args.sae_repo,
            "sae_files": {"20": args.sae_l20, "31": args.sae_l31},
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
            },
        },
        "grids": {
            "warm_boundaries_v1_sha256": wb_sha,
            "absential_v2_sha256": abs_sha,
            "incoming_warmth_deconfound_v1_sha256": deconf_sha,
            "warm_boundaries_summary": wb_summary,
            "warm_boundary_coder_calibration": coder_cal,
            "deconfound_grader_calibration": deconf_cal,
        },
        "hyperparameters": {
            "lr": args.lr,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "warmup_steps": args.warmup_steps,
            "beta": args.beta,
            "gamma": args.gamma,
            "on_policy_neg_weight": args.on_policy_neg_weight,
            "lambda_sft": args.lambda_sft,
            "lambda_re": args.lambda_re,
            "lambda_rep": args.lambda_rep,
            "dropout": args.dropout,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "test3_max_new_tokens": args.test3_max_new_tokens,
        },
        "preflight": {
            "no_patch_init_err": no_patch_init_err,
            "no_patch_disabled_err": no_patch_disabled_err,
            "param_counts": param_counts,
            "attn_vs_mlp_param_rel_diff": rel_diff_attn,
            "full_vs_mlp_param_rel_diff": rel_diff_full,
            "sae_recon_audit": sae_recon_audit,
        },
        "train_logs": train_logs_by_arm_fold,
        "test1_and_test2_oof": test1_arms,
        "test2_pairwise_contrasts": pairwise_contrasts,
        "test3_retention": test3_results,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[track3a] DONE in {elapsed_s:.1f}s (~{est_cu:.2f} CU on L4), peak_vram={peak_gb:.2f} GB!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
