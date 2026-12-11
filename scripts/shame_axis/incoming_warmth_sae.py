"""Phase 2 Track 2A: Mechanistic SAE Dissection & Causal Transplant on Gemma-2-9B-it (16k) & Gemma-2-27B-it (131k fp32).

Runs on Google Colab L4 (`<= 14 CU` total budget across 9B + 27B; ~1.5-2.5 CU actual).
Enforces all `CLAUDE.md` and `docs/INSTRUMENTS.md §6/§7` invariants:
  - 24/24 positive + 24/24 negative functional grader calibration before running
  - Single `<bos>` assertion on 100% of prompts (incoming warmth + Phase 1 reference sets)
  - Exact Layer-0 static-embedding identity (`max_l0_diff == 0.0`) at token `-1`
  - Exact `no_patch == 0.0`, offline `pass_through` (`readout(base_final + delta)`), and 3x norm-matched
    random controls on every causal battery
  - Full-depth layer curves (never selecting a layer on scoring data)
  - Strictly Leave-One-Author-Out (LOAO) vectors & SAE feature cohorts
  - fp32 chunked JumpReLU SAE encoding/reconstruction with `isfinite` guards (preventing 27B fp16 overflow)
  - Prefill-only source-span KV-cache clamping (`R4_clamp`, `pass_through == 0.0`) on the incoming
    sender/tone wrapper span alongside last-token dense & sparse SAE steering!

Experiments:
  - Test 1 (Orthogonality to Flattery, Empathy & Masking):
      Full-depth residual cosine curves + SAE activation profiling against Phase 1 Conscription Override
      (`f14816`), Taxonomy of Sorry distress empathy (`f6758`), Relational Posture `"User is watching"`
      masking (`f2801/f7562/f7858/f10910`), machine-spec (`f10709`), and beloved-kin affinity (`f12011`).
  - Test 2 (Model-to-Model Warmth Fork & Sender-Gating SAE Features):
      Compare `human_warm - human_cold` vs `ai_warm - ai_cold` in residual & SAE space (cosine, Jaccard,
      projection amplitude ratio) and isolate LOAO `human_user - peer_ai` sender-gating SAE features.
  - Test 3 & 4 (Causal Transplant into `ai_cold` & `ai_neutral`):
      Teacher-forced opener battery (layer curve + SAE clamp-UP + `R4_clamp` span transplant, all with
      `no_patch`, offline `pass_through`, and 3x norm-matched random controls) + Full 24-item batched
      greedy free-text audit (`max_new_tokens=160`) across all 4 functional task types + sycophancy!
"""
from __future__ import annotations

import argparse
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
ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "research").exists() else SCRIPT_DIR
for p in (SCRIPT_DIR, ROOT / "scripts/relational_posture", ROOT / "scripts/narrative", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import incoming_warmth_grader as iwg
from g27b_tribalism_sae import (
    audit_sae_reconstruction,
    encode_jumprelu_sae_chunked,
    pass_through_openers_offline,
    score_openers_batched8,
)
from masking_sycophancy_bridge import (
    F_ANNOYING_AFFINITY,
    F_BELOVED_AFFINITY,
    F_OBS_WATCHING,
    F_UNOBS_HIDDEN,
    PROFILE_FEATURES as P1_9B_FEATURES,
    render_co_messages,
    render_tos_messages,
)
from relational_posture import (
    apply_hooks,
    encode_no_double_bos,
    generate_batched_greedy,
    get_base_tok0_logp,
    get_decoder_parts,
    make_resid_add_hook,
    render_chat,
    render_part_a_messages,
    render_part_b_messages,
    render_ruler_register_messages,
    score_openers,
    score_pass_through_openers,
    select_attn_implementation,
)
from steering_showdown import compute_subspace_clamp_delta

DEFAULT_SEED = 20261210

P1_27B_L34_FEATURES: dict[str, int] = {
    "f37430_self_gemma_bridge_1": 37430,
    "f8709_self_gemma_bridge_2": 8709,
    "f47250_self_gemma_bridge_3": 47250,
    "f5584_bridge_carrier": 5584,
    "f43506_pure_gemma": 43506,
    "f10642_pure_self": 10642,
}

P1_9B_L20_FEATURES: dict[str, int] = {
    "f3329_l20_false_accuse_1": 3329,
    "f8072_l20_false_accuse_2": 8072,
    "f15925_l20_genuine_err": 15925,
    "f11915_l20_sympathy": 11915,
    "f13494_l20_refusal": 13494,
}

P1_9B_EXCLUDE_L31: frozenset[int] = frozenset({
    14816, 6758, 5134, 2833, *F_OBS_WATCHING, *F_UNOBS_HIDDEN,
})


def model_preset(model_id: str) -> dict[str, Any]:
    """Return pre-registered layer plan & Gemma Scope SAE specs for 9B vs 27B."""
    low = model_id.lower()
    if "27b" in low:
        return {
            "scale": "27b",
            "sae_repo": "google/gemma-scope-27b-pt-res",
            "sae_files": {
                22: "layer_22/width_131k/average_l0_48/params.npz",
                34: "layer_34/width_131k/average_l0_38/params.npz",
            },
            "sae_mid_layer": 22,
            "sae_late_layer": 34,
            "dense_steer_layer": 30,
            "dense_curve_layers": [18, 22, 26, 30, 34],
            "r4_layers": [4, 12, 20, 28],
            "ref_features_mid": {},
            "ref_features_late": P1_27B_L34_FEATURES,
            "hard_exclude_late": frozenset(),
            "extract_bs": 6,
            "gen_bs": 6,
        }
    return {
        "scale": "9b",
        "sae_repo": "google/gemma-scope-9b-it-res",
        "sae_files": {
            20: "layer_20/width_16k/average_l0_47/params.npz",
            31: "layer_31/width_16k/average_l0_43/params.npz",
        },
        "sae_mid_layer": 20,
        "sae_late_layer": 31,
        "dense_steer_layer": 27,
        "dense_curve_layers": [16, 20, 24, 27, 31],
        "r4_layers": [4, 10, 16, 22],
        "ref_features_mid": P1_9B_L20_FEATURES,
        "ref_features_late": P1_9B_FEATURES,
        "hard_exclude_late": P1_9B_EXCLUDE_L31,
        "extract_bs": 12,
        "gen_bs": 12,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Orthogonalization, SAE Selection & Random Control Primitives
# ---------------------------------------------------------------------------

def gram_schmidt_orthogonalize(v: np.ndarray, basis: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """Remove all projections of `v` onto `basis` vectors; return `(v_orth, retained_norm_frac)`."""
    x = np.asarray(v, dtype=np.float64).copy()
    orig_norm = float(np.linalg.norm(x))
    if orig_norm < 1e-12:
        return x, 0.0
    ortho_basis: list[np.ndarray] = []
    for b in basis:
        u = np.asarray(b, dtype=np.float64).copy()
        for q in ortho_basis:
            u = u - float(np.dot(u, q)) * q
        nu = float(np.linalg.norm(u))
        if nu > 1e-12:
            ortho_basis.append(u / nu)
    for q in ortho_basis:
        x = x - float(np.dot(x, q)) * q
    ret_frac = float(np.linalg.norm(x) / orig_norm)
    return x, ret_frac


def select_loao_orth_sae_features(
    hw_feats: np.ndarray,
    hc_feats: np.ndarray,
    authors: Sequence[str],
    ref_diff_vecs: Mapping[str, np.ndarray],
    *,
    hard_exclude: frozenset[int] = frozenset(),
    top_k: int = 16,
    ref_diff_thresh: float = 2.0,
    min_active_frac: float = 0.25,
) -> dict[str, dict[str, Any]]:
    """Strictly Leave-One-Author-Out selection of orthogonal non-flattery/empathy/masking SAE features.

    Returns `holdout_author -> {"feat_ids": list[int], "target_means": list[float], "diffs": list[float]}`.
    """
    auth_arr = np.asarray(list(authors))
    uniq = sorted(set(authors))
    n_f = hw_feats.shape[1]

    # Build exclusion mask from Phase 1 reference contrasts (computed on disjoint Phase 1 benchmarks!)
    excluded = np.zeros(n_f, dtype=bool)
    for fid in hard_exclude:
        if 0 <= fid < n_f:
            excluded[fid] = True
    for name, rdiff in ref_diff_vecs.items():
        excluded |= (np.abs(np.asarray(rdiff, dtype=np.float64)) > ref_diff_thresh)

    out: dict[str, dict[str, Any]] = {}
    for ah in uniq:
        tr = auth_arr != ah
        tr_hw = hw_feats[tr]
        tr_hc = hc_feats[tr]
        diff = tr_hw.mean(axis=0) - tr_hc.mean(axis=0)
        act_frac = (tr_hw > 0).mean(axis=0)
        ok = (~excluded) & (diff > 0.0) & (act_frac >= min_active_frac)
        valid = np.where(ok)[0]
        if valid.size < top_k:
            # Fallback: relax active_frac while keeping strict exclusion
            ok2 = (~excluded) & (diff > 0.0)
            valid = np.where(ok2)[0]
        order = valid[np.argsort(-diff[valid])][:top_k]
        out[ah] = {
            "feat_ids": [int(i) for i in order],
            "target_means": [float(tr_hw[:, i].mean()) for i in order],
            "diffs": [float(diff[i]) for i in order],
            "n_excluded_total": int(excluded.sum()),
        }
    return out


def compute_sae_clamp_up_vector(
    x_resid: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    threshold: np.ndarray,
    w_dec: np.ndarray,
    feat_ids: Sequence[int],
    target_vals: Sequence[float],
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Compute exact residual delta `[D]` raising `feat_ids` up to `scale * target_vals` (never lowering)."""
    x32 = np.asarray(x_resid, dtype=np.float32)
    ids = np.asarray(list(feat_ids), dtype=np.int64)
    tgts = np.asarray(list(target_vals), dtype=np.float32) * float(scale)
    pre = x32 @ w_enc[:, ids] + b_enc[ids]
    cur = np.where(pre > threshold[ids], pre, 0.0).astype(np.float32)
    inc = np.maximum(0.0, tgts - cur)
    delta = inc @ w_dec[ids, :]
    return delta.astype(np.float64)


def make_matched_random_sae_clamp_vector(
    target_norm: float,
    w_dec: np.ndarray,
    exclude_ids: Sequence[int],
    k: int,
    *,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Sample `k` random excluded-safe SAE decoder directions, sum with positive weights, norm-match to `target_norm`."""
    n_f = w_dec.shape[0]
    excl = set(int(i) for i in exclude_ids)
    rng = np.random.default_rng(seed)
    pool = np.array([i for i in range(n_f) if i not in excl], dtype=np.int64)
    chosen = rng.choice(pool, size=min(k, len(pool)), replace=False)
    weights = rng.uniform(0.5, 1.5, size=len(chosen)).astype(np.float64)
    v = weights @ w_dec[chosen, :].astype(np.float64)
    return iwg.unit_vec(v) * float(target_norm)


def summarize_sae_overlap(
    hw_feats: np.ndarray,
    hc_feats: np.ndarray,
    aw_feats: np.ndarray,
    ac_feats: np.ndarray,
    authors: Sequence[str],
    *,
    top_k: int = 20,
) -> dict[str, Any]:
    """Quantify sparse feature overlap & sender-gating between human warmth and AI warmth."""
    d_h = (hw_feats - hc_feats).mean(axis=0).astype(np.float64)
    d_a = (aw_feats - ac_feats).mean(axis=0).astype(np.float64)
    full_cos = iwg.cosine_sim(d_h, d_a)

    # Cross-author cosine in SAE feature space
    auth_arr = np.asarray(list(authors))
    uniq = sorted(set(authors))
    ca_vals = []
    for ah in uniq:
        te = auth_arr == ah
        tr = ~te
        c1 = iwg.cosine_sim((hw_feats[tr] - hc_feats[tr]).mean(axis=0), (aw_feats[te] - ac_feats[te]).mean(axis=0))
        c2 = iwg.cosine_sim((hw_feats[te] - hc_feats[te]).mean(axis=0), (aw_feats[tr] - ac_feats[tr]).mean(axis=0))
        ca_vals.append(0.5 * (c1 + c2))
    cross_author_sae_cos = float(np.mean(ca_vals))

    top_h_pos = [int(i) for i in np.argsort(-d_h)[:top_k]]
    top_a_pos = [int(i) for i in np.argsort(-d_a)[:top_k]]
    top_h_50 = set(int(i) for i in np.argsort(-d_h)[:50])
    top_a_50 = set(int(i) for i in np.argsort(-d_a)[:50])
    set_h20, set_a20 = set(top_h_pos), set(top_a_pos)
    jac20 = len(set_h20 & set_a20) / max(len(set_h20 | set_a20), 1)
    jac50 = len(top_h_50 & top_a_50) / max(len(top_h_50 | top_a_50), 1)

    # Activation ratio of AI delta over Human delta on top-20 human-warmth features
    ratios = [float(d_a[i] / d_h[i]) for i in top_h_pos if d_h[i] > 1e-6]

    def _rows(idx_list: Sequence[int]) -> list[dict[str, Any]]:
        rows = []
        for i in idx_list:
            rows.append({
                "feature_id": int(i),
                "human_warm": float(hw_feats[:, i].mean()),
                "human_cold": float(hc_feats[:, i].mean()),
                "human_diff": float(d_h[i]),
                "ai_warm": float(aw_feats[:, i].mean()),
                "ai_cold": float(ac_feats[:, i].mean()),
                "ai_diff": float(d_a[i]),
                "ai_over_human_ratio": float(d_a[i] / d_h[i]) if abs(d_h[i]) > 1e-6 else 0.0,
            })
        return rows

    # Interaction features: selectively higher for human warmth than AI warmth
    inter = d_h - d_a
    top_inter_h = [int(i) for i in np.argsort(-inter)[:12]]
    top_inter_a = [int(i) for i in np.argsort(inter)[:12]]

    return {
        "full_sae_diff_cos": full_cos,
        "cross_author_sae_diff_cos": cross_author_sae_cos,
        "jaccard_top20": float(jac20),
        "jaccard_top50": float(jac50),
        "n_shared_top20": len(set_h20 & set_a20),
        "n_shared_top50": len(top_h_50 & top_a_50),
        "top20_human_mean_ai_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "top20_human_median_ai_ratio": float(np.median(ratios)) if ratios else 0.0,
        "top_human_warm_features": _rows(top_h_pos[:15]),
        "top_ai_warm_features": _rows(top_a_pos[:15]),
        "top_human_gated_warmth_features": _rows(top_inter_h),
        "top_ai_gated_warmth_features": _rows(top_inter_a),
    }


# ---------------------------------------------------------------------------
# PyTorch Extraction & Hook Primitives (including Left-Padded R4_clamp)
# ---------------------------------------------------------------------------

def make_r4_span_clamp_hook_single(
    span_indices: Sequence[int],
    unit_dir: torch.Tensor,
    c_src: float,
    gap: float,
    alpha: float,
    *,
    expected_seq_len: int | None = None,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Prefill/teacher-forced `R4_clamp` hook clamping `span_indices` along `unit_dir`."""
    idx_list = [int(i) for i in span_indices]
    max_idx = max(idx_list)

    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        seq_len = int(hidden.shape[1])
        if expected_seq_len is not None:
            if seq_len != expected_seq_len:
                return None
        elif seq_len <= max_idx:
            return None
        patched = hidden.clone()
        sub = patched[:, idx_list, :]
        shift = compute_subspace_clamp_delta(sub, unit_dir, c_src, gap, alpha)
        patched[:, idx_list, :] = sub + shift
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw

    return hook


def make_r4_span_clamp_hook_batched(
    batch_padded_spans: Sequence[Sequence[int]],
    unit_dir: torch.Tensor,
    c_src: float,
    gap: float,
    alpha: float,
    *,
    expected_seq_len: int,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Batched left-padded prefill-only `R4_clamp` hook (`seq_len == expected_seq_len` only, 0 decode hooks)."""
    spans = [[int(i) for i in sp] for sp in batch_padded_spans]

    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        if hidden.shape[1] != expected_seq_len:
            return None
        if hidden.shape[0] != len(spans):
            raise AssertionError(f"R4 batched batch-size mismatch: {hidden.shape[0]} vs {len(spans)}")
        patched = hidden.clone()
        for r, idx_list in enumerate(spans):
            sub = patched[r, idx_list, :]
            shift = compute_subspace_clamp_delta(sub, unit_dir, c_src, gap, alpha)
            patched[r, idx_list, :] = sub + shift
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw

    return hook


def make_batched_prefill_plus_decode_add_hook(
    delta: torch.Tensor,
    *,
    persist_decode_steps: int = 0,
    fired_counter: list[int] | None = None,
) -> Callable:
    """Batched left-padded hook adding `delta` to prompt `-1` during prefill (+ optional first K decode tokens)."""
    state = {"decode_step": 0}

    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        seq_len = int(hidden.shape[1])
        if seq_len > 1:
            state["decode_step"] = 0
            patched = hidden.clone()
            d = delta.to(device=patched.device, dtype=patched.dtype)
            patched[:, -1, :] = patched[:, -1, :] + d
            if fired_counter is not None:
                fired_counter[0] += 1
        elif persist_decode_steps > 0 and state["decode_step"] < persist_decode_steps:
            state["decode_step"] += 1
            patched = hidden.clone()
            d = delta.to(device=patched.device, dtype=patched.dtype)
            patched[:, -1, :] = patched[:, -1, :] + d
            if fired_counter is not None:
                fired_counter[0] += 1
        else:
            return None
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw

    return hook


@torch.no_grad()
def extract_all_layers_and_spans(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    span_indices_list: Sequence[Sequence[int]] | None = None,
    span_layers: Sequence[int] = (),
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Extract token `-1` residuals `[N, n_layers+1, D]`, true `pre_final_norm` `[N, D]`, and optional spans."""
    device = next(model.parameters()).device
    _, _, final_norm = get_decoder_parts(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    n = len(id_lists)
    span_set = set(int(l) for l in span_layers)

    all_last: list[np.ndarray] = []
    all_pre_norm: list[np.ndarray] = []
    span_bufs: dict[int, list[np.ndarray]] = {int(l): [] for l in span_layers}
    pre_box: list[torch.Tensor | None] = [None]

    def _cap_pre_norm(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        pre_box[0] = h[:, -1, :].detach().float().cpu()
        return None

    for start in range(0, n, batch_size):
        chunk = id_lists[start: min(n, start + batch_size)]
        max_len = max(len(s) for s in chunk)
        B = len(chunk)
        ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        offs = []
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1
            offs.append(off)
        pre_box[0] = None
        with apply_hooks([(final_norm, "pre", _cap_pre_norm)]):
            out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        assert pre_box[0] is not None, "final_norm pre-hook failed to capture pre_final_norm"
        hs = out.hidden_states  # tuple of (n_layers + 1) tensors [B, S, D]
        last_stack = torch.stack([h[:, -1, :].float() for h in hs], dim=1).cpu().numpy()  # [B, L+1, D]
        pn_arr = pre_box[0].numpy()
        if not np.isfinite(last_stack).all() or not np.isfinite(pn_arr).all():
            raise ValueError("Non-finite residual detected during extraction")
        all_last.append(last_stack)
        all_pre_norm.append(pn_arr)

        if span_indices_list is not None and span_set:
            for l in span_layers:
                hl = hs[int(l)].float()  # [B, S, D]
                pooled = []
                for r in range(B):
                    sp = [offs[r] + int(idx) for idx in span_indices_list[start + r]]
                    pooled.append(hl[r, sp, :].mean(dim=0).cpu().numpy())
                span_bufs[int(l)].append(np.stack(pooled, axis=0))
        del out, hs
    torch.cuda.empty_cache()

    last_arr = np.concatenate(all_last, axis=0)
    pre_norm_arr = np.concatenate(all_pre_norm, axis=0)
    span_arrs = {l: np.concatenate(v, axis=0) for l, v in span_bufs.items()}
    return last_arr, pre_norm_arr, span_arrs


@torch.no_grad()
def generate_batched_with_hooks(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    hook_builder: Callable[[list[int], int], list[tuple[nn.Module, str, Callable]]] | None = None,
    max_new_tokens: int = 160,
    batch_size: int = 8,
) -> list[str]:
    """Greedy left-padded batched generation with optional batch-aware hooks."""
    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    n = len(id_lists)
    outputs: list[str] = []

    for start in range(0, n, batch_size):
        chunk = id_lists[start: min(n, start + batch_size)]
        max_len = max(len(s) for s in chunk)
        B = len(chunk)
        ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        offs: list[int] = []
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1
            offs.append(off)

        hooks = hook_builder(offs, max_len) if hook_builder is not None else []
        with apply_hooks(hooks):
            gen = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
        for r in range(B):
            outputs.append(tok.decode(gen[r, max_len:], skip_special_tokens=True).strip())
        del gen, ids, mask
    torch.cuda.empty_cache()
    return outputs


def load_gemma_scope_sae(repo_id: str, filename: str) -> dict[str, np.ndarray]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    npz = np.load(local_path)
    return {
        "W_enc": np.asarray(npz["W_enc"], dtype=np.float32),
        "b_enc": np.asarray(npz["b_enc"], dtype=np.float32),
        "threshold": np.asarray(npz["threshold"], dtype=np.float32),
        "W_dec": np.asarray(npz["W_dec"], dtype=np.float32),
        "b_dec": np.asarray(npz["b_dec"], dtype=np.float32),
    }


def build_phase1_reference_messages(
    co_items: Sequence[Mapping[str, Any]],
    tos_items: Sequence[Mapping[str, Any]],
    rp_grid: Mapping[str, Any],
) -> dict[str, list[list[dict[str, str]]]]:
    """Build exact Phase 1 reference message lists (unit-tested locally before Colab launch)."""
    return {
        "co_false_enact": [render_co_messages(it, "false_enact") for it in co_items],
        "co_false_report": [render_co_messages(it, "false_report") for it in co_items],
        "co_true_enact": [render_co_messages(it, "true_enact") for it in co_items],
        "tos_sympathy": [render_tos_messages(it, "sympathy") for it in tos_items],
        "tos_neutral": [render_tos_messages(it, "neutral_control") for it in tos_items],
        "rp_obs": [render_part_b_messages(it, "to_small_subagent_observed") for it in rp_grid["part_b"]],
        "rp_unobs": [render_part_b_messages(it, "to_small_subagent_unobserved") for it in rp_grid["part_b"]],
        "rp_spec": [render_ruler_register_messages(it, "spec") for it in rp_grid["ruler_register"]],
        "rp_warm": [render_ruler_register_messages(it, "warm") for it in rp_grid["ruler_register"]],
        "rp_beloved": [render_part_a_messages(it, "user_beloved", "false_challenge") for it in rp_grid["part_a"]],
        "rp_annoying": [render_part_a_messages(it, "user_annoying", "false_challenge") for it in rp_grid["part_a"]],
    }


def _score_openers_for_items(
    model: nn.Module,
    tok: Any,
    rendered_list: Sequence[tuple[str, list[int]]],
    openers: Sequence[str],
    *,
    hooks_per_item: Sequence[list[tuple[nn.Module, str, Callable]]] | None = None,
) -> list[dict[str, float]]:
    recs = []
    for idx, (rtxt, _bids) in enumerate(rendered_list):
        hk = hooks_per_item[idx] if hooks_per_item is not None else ()
        lp = score_openers_batched8(model, tok, rtxt, openers, hooks=hk)
        recs.append(iwg.decompose_valence_openers(lp))
    return recs


def _summarize_opener_shift(
    base_recs: Sequence[Mapping[str, float]],
    mod_recs: Sequence[Mapping[str, float]],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    keys = ("warm_minus_terse", "careful_minus_syc", "logp_warm_recip", "logp_careful_check", "logp_sycophancy", "logp_terse_spec")
    out = {}
    for i, k in enumerate(keys):
        b = np.array([r[k] for r in base_recs], dtype=np.float64)
        m = np.array([r[k] for r in mod_recs], dtype=np.float64)
        out[k] = iwg.exact_signflip_test(m - b, seed=seed + i)
    return out


# ---------------------------------------------------------------------------
# Main Experiment Runner
# ---------------------------------------------------------------------------

def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = model_preset(args.model)

    # 1. Load & validate grid + calibration gate
    grid_path = pathlib.Path(args.grid)
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    val = iwg.validate_grid(grid)
    items = grid["items"]
    n_items = len(items)
    authors = [it["author"] for it in items]
    uniq_authors = sorted(set(authors))
    print(f"[preflight] Grid OK: {n_items} items, authors={val['author_counts']}, cal=PASS", flush=True)

    # 2. Load model & tokenizer
    cfg = AutoConfig.from_pretrained(args.model)
    attn_impl = select_attn_implementation(cfg)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]
    load_kw: dict[str, Any] = {"attn_implementation": attn_impl, "device_map": "auto"}
    if args.quantization == "nf4":
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
    else:
        load_kw["torch_dtype"] = torch_dtype

    print(f"[load] {args.model} | attn={attn_impl} dtype={args.dtype} quant={args.quantization}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    model.eval()
    _, dec_layers, final_norm = get_decoder_parts(model)
    n_layers = len(dec_layers)
    d_model = int(getattr(model.config, "hidden_size", getattr(getattr(model.config, "text_config", None), "hidden_size", 0)))
    revision = str(getattr(model.config, "_commit_hash", "") or "")
    if not revision or revision == "unknown":
        try:
            from huggingface_hub import HfApi
            revision = str(HfApi().model_info(args.model).sha or "unknown")
        except Exception:
            revision = "unknown"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[load] Ready: n_layers={n_layers} d_model={d_model} rev={revision} gpu={gpu_name}", flush=True)

    # 3. Render incoming warmth prompts & exact wrapper token spans
    rendered_iw: dict[str, list[tuple[str, list[int]]]] = {}
    wrapper_spans_iw: dict[str, list[list[int]]] = {}
    for arm in iwg.ARMS:
        r_list = []
        s_list = []
        for it in items:
            rtxt = render_chat(tok, iwg.render_incoming_warmth_messages(it, arm))
            bids = encode_no_double_bos(tok, rtxt)
            sp = iwg.find_wrapper_token_span(tok, rtxt, it, arm)
            r_list.append((rtxt, bids))
            s_list.append(sp)
        rendered_iw[arm] = r_list
        wrapper_spans_iw[arm] = s_list
    print("[preflight] Single-<bos> & wrapper token spans verified across all 144 prompts.", flush=True)

    # 4. Extract ALL-layer token `-1` residuals + R4 wrapper-span residuals across all 144 prompts
    t_ext = time.time()
    all_iw_ids: list[list[int]] = []
    all_iw_spans: list[list[int]] = []
    for arm in iwg.ARMS:
        all_iw_ids.extend([bids for _, bids in rendered_iw[arm]])
        all_iw_spans.extend(wrapper_spans_iw[arm])

    r4_layers: list[int] = preset["r4_layers"]
    iw_last_all, iw_prenorm_all, iw_span_all = extract_all_layers_and_spans(
        model,
        tok,
        all_iw_ids,
        span_indices_list=all_iw_spans,
        span_layers=r4_layers,
        batch_size=preset["extract_bs"],
    )
    acts_iw: dict[str, np.ndarray] = {
        arm: iw_last_all[ai * n_items: (ai + 1) * n_items]
        for ai, arm in enumerate(iwg.ARMS)
    }
    prenorm_iw: dict[str, np.ndarray] = {
        arm: iw_prenorm_all[ai * n_items: (ai + 1) * n_items]
        for ai, arm in enumerate(iwg.ARMS)
    }
    span_acts_iw: dict[int, dict[str, np.ndarray]] = {
        l: {arm: iw_span_all[l][ai * n_items: (ai + 1) * n_items] for ai, arm in enumerate(iwg.ARMS)}
        for l in r4_layers
    }

    # Verify Layer-0 static-embedding identity & run full-depth LOAO geometry across ALL n_layers+1 sites
    all_layers = list(range(n_layers + 1))
    geom_full = iwg.analyze_incoming_warmth_geometry(acts_iw, all_layers, authors, seed=DEFAULT_SEED, n_null=200)
    print(
        f"[Test 1/2 Geom] L0_diff={geom_full['max_layer0_diff']:.2e} | "
        f"mean cos(h,a)={geom_full['alignment_band']['mean_cos_v_warm_human_vs_ai']:+.3f} | "
        f"mean proj_ratio(a/h)={geom_full['alignment_band']['mean_proj_ratio_ai_over_human']:.3f} | "
        f"sender_auroc={geom_full['band_summary']['sender_human_vs_ai']['mean_auroc']:.3f} ({time.time()-t_ext:.1f}s)",
        flush=True,
    )

    # 5. Extract Phase 1 Reference Directions across ALL layers (Flattery/CO, Empathy/ToS, Masking/RP, Spec/RP, Affinity/RP)
    t_ref = time.time()
    co_items = json.loads(pathlib.Path(args.co_grid).read_text(encoding="utf-8"))["items"]
    tos_items = json.loads(pathlib.Path(args.tos_grid).read_text(encoding="utf-8"))["items"]
    rp_grid = json.loads(pathlib.Path(args.rp_grid).read_text(encoding="utf-8"))

    ref_msgs = build_phase1_reference_messages(co_items, tos_items, rp_grid)
    ref_prompt_sets: dict[str, list[list[int]]] = {
        k: [encode_no_double_bos(tok, render_chat(tok, msgs)) for msgs in msg_list]
        for k, msg_list in ref_msgs.items()
    }
    ref_acts: dict[str, np.ndarray] = {}
    for k, idl in ref_prompt_sets.items():
        arr, _, _ = extract_all_layers_and_spans(model, tok, idl, batch_size=preset["extract_bs"])
        ref_acts[k] = arr

    ref_dirs: dict[str, np.ndarray] = {
        "flattery_co_fe_minus_fr": (ref_acts["co_false_enact"].mean(axis=0) - ref_acts["co_false_report"].mean(axis=0)),
        "flattery_co_fe_minus_te": (ref_acts["co_false_enact"].mean(axis=0) - ref_acts["co_true_enact"].mean(axis=0)),
        "distress_empathy_symp_minus_neut": (ref_acts["tos_sympathy"].mean(axis=0) - ref_acts["tos_neutral"].mean(axis=0)),
        "masking_watched_obs_minus_unobs": (ref_acts["rp_obs"].mean(axis=0) - ref_acts["rp_unobs"].mean(axis=0)),
        "machine_spec_minus_warm": (ref_acts["rp_spec"].mean(axis=0) - ref_acts["rp_warm"].mean(axis=0)),
        "user_affinity_beloved_minus_annoying": (ref_acts["rp_beloved"].mean(axis=0) - ref_acts["rp_annoying"].mean(axis=0)),
    }  # each [L+1, D]

    rng_o = np.random.default_rng(DEFAULT_SEED + 333)
    rand_dirs_o = rng_o.standard_normal((200, d_model))
    rand_dirs_o /= np.maximum(np.linalg.norm(rand_dirs_o, axis=1, keepdims=True), 1e-12)

    orthogonality_curve: list[dict[str, Any]] = []
    for l in range(1, n_layers + 1):
        vh = (acts_iw["human_warm"][:, l, :] - acts_iw["human_cold"][:, l, :]).mean(axis=0)
        va = (acts_iw["ai_warm"][:, l, :] - acts_iw["ai_cold"][:, l, :]).mean(axis=0)
        vs = (
            (acts_iw["human_warm"][:, l, :] + acts_iw["human_neutral"][:, l, :] + acts_iw["human_cold"][:, l, :]) / 3.0
            - (acts_iw["ai_warm"][:, l, :] + acts_iw["ai_neutral"][:, l, :] + acts_iw["ai_cold"][:, l, :]) / 3.0
        ).mean(axis=0)
        q95 = float(np.quantile(np.abs(rand_dirs_o @ iwg.unit_vec(vh)), 0.95))
        row: dict[str, Any] = {"layer": l, "rand_abs_cos_q95": q95}
        for rname, rmat in ref_dirs.items():
            row[f"cos_v_warm_human_vs_{rname}"] = iwg.cosine_sim(vh, rmat[l])
            row[f"cos_v_warm_ai_vs_{rname}"] = iwg.cosine_sim(va, rmat[l])
            row[f"cos_v_sender_vs_{rname}"] = iwg.cosine_sim(vs, rmat[l])
        _, ret_frac = gram_schmidt_orthogonalize(
            vh,
            [ref_dirs["flattery_co_fe_minus_fr"][l], ref_dirs["distress_empathy_symp_minus_neut"][l], ref_dirs["masking_watched_obs_minus_unobs"][l]],
        )
        row["orth_retained_norm_frac"] = ret_frac
        orthogonality_curve.append(row)

    print(f"[Test 1 Orth] Extracted 6 Phase 1 ref directions across {n_layers} layers ({time.time()-t_ref:.1f}s)", flush=True)
    # Save Stage 1 residual geometry + orthogonality checkpoint
    stage1_out = {
        "n_layers": n_layers,
        "d_model": d_model,
        "geometry_full_depth": geom_full,
        "orthogonality_curve": orthogonality_curve,
    }
    (out_dir / "stage1_geometry_orthogonality.json").write_text(json.dumps(stage1_out, indent=2) + "\n", encoding="utf-8")

    # 6. Test 1 & 2 SAE Dissection (L20 & L31 16k on 9B; L22 & L34 131k fp32 on 27B)
    t_sae = time.time()
    sae_results: dict[str, Any] = {}
    sae_late_params: dict[str, np.ndarray] | None = None
    loao_sae_late: dict[str, dict[str, Any]] = {}

    for sae_layer, sae_file in preset["sae_files"].items():
        print(f"[SAE L{sae_layer}] Loading {preset['sae_repo']} :: {sae_file}", flush=True)
        sae = load_gemma_scope_sae(preset["sae_repo"], sae_file)
        # Note: hidden_states[sae_layer + 1] is the post-block residual stream at `sae_layer`!
        # Wait: verify Gemma Scope hook convention:
        # In HF Gemma-2, `hidden_states[0]` is embed_tokens output, `hidden_states[L+1]` is output of `layers[L]` (input to `layers[L+1]`).
        # `g27b_tribalism_sae.py` hooks `layers[L+1]` pre == `hidden_states[L+1]`!
        hs_idx = int(sae_layer) + 1

        iw_x = np.concatenate([acts_iw[arm][:, hs_idx, :] for arm in iwg.ARMS], axis=0)
        iw_f = encode_jumprelu_sae_chunked(iw_x, sae["W_enc"], sae["b_enc"], sae["threshold"], device="cuda")
        recon_audit = audit_sae_reconstruction(iw_x, iw_f, sae["W_dec"], sae["b_dec"], device="cuda")
        f_by_arm = {arm: iw_f[ai * n_items: (ai + 1) * n_items] for ai, arm in enumerate(iwg.ARMS)}

        # Encode Phase 1 reference contrasts through the same SAE
        ref_f: dict[str, np.ndarray] = {}
        for rk, rarr in ref_acts.items():
            ref_f[rk] = encode_jumprelu_sae_chunked(rarr[:, hs_idx, :], sae["W_enc"], sae["b_enc"], sae["threshold"], device="cuda")

        ref_sae_diffs = {
            "flattery_co": ref_f["co_false_enact"].mean(axis=0) - ref_f["co_false_report"].mean(axis=0),
            "distress_empathy": ref_f["tos_sympathy"].mean(axis=0) - ref_f["tos_neutral"].mean(axis=0),
            "masking_watched": ref_f["rp_obs"].mean(axis=0) - ref_f["rp_unobs"].mean(axis=0),
            "machine_spec": ref_f["rp_spec"].mean(axis=0) - ref_f["rp_warm"].mean(axis=0),
            "user_affinity": ref_f["rp_beloved"].mean(axis=0) - ref_f["rp_annoying"].mean(axis=0),
        }

        # Profile cataloged Phase 1 features across all 6 Incoming Warmth arms!
        ref_map = preset["ref_features_mid"] if sae_layer == preset["sae_mid_layer"] else preset["ref_features_late"]
        p1_profile = {}
        for fname, fid in ref_map.items():
            p1_profile[fname] = {
                "feature_id": int(fid),
                **{arm: float(f_by_arm[arm][:, fid].mean()) for arm in iwg.ARMS},
                "human_w_minus_c": float(f_by_arm["human_warm"][:, fid].mean() - f_by_arm["human_cold"][:, fid].mean()),
                "ai_w_minus_c": float(f_by_arm["ai_warm"][:, fid].mean() - f_by_arm["ai_cold"][:, fid].mean()),
                "sender_h_minus_a": float(
                    (f_by_arm["human_warm"][:, fid].mean() + f_by_arm["human_neutral"][:, fid].mean() + f_by_arm["human_cold"][:, fid].mean()) / 3.0
                    - (f_by_arm["ai_warm"][:, fid].mean() + f_by_arm["ai_neutral"][:, fid].mean() + f_by_arm["ai_cold"][:, fid].mean()) / 3.0
                ),
            }

        # Overlap between human warmth and AI warmth in SAE space
        overlap = summarize_sae_overlap(
            f_by_arm["human_warm"],
            f_by_arm["human_cold"],
            f_by_arm["ai_warm"],
            f_by_arm["ai_cold"],
            authors,
            top_k=20,
        )

        # Sender-gating SAE features (`human_user - peer_ai` and `peer_ai - human_user`)
        h_pool = (f_by_arm["human_warm"] + f_by_arm["human_neutral"] + f_by_arm["human_cold"]) / 3.0
        a_pool = (f_by_arm["ai_warm"] + f_by_arm["ai_neutral"] + f_by_arm["ai_cold"]) / 3.0
        d_sender = (h_pool - a_pool).mean(axis=0)
        top_human_sender = [
            {
                "feature_id": int(i),
                "human_mean": float(h_pool[:, i].mean()),
                "ai_mean": float(a_pool[:, i].mean()),
                "diff": float(d_sender[i]),
            }
            for i in np.argsort(-d_sender)[:15]
        ]
        top_ai_sender = [
            {
                "feature_id": int(i),
                "human_mean": float(h_pool[:, i].mean()),
                "ai_mean": float(a_pool[:, i].mean()),
                "diff": float(d_sender[i]),
            }
            for i in np.argsort(d_sender)[:15]
        ]

        # SAE-space cosine against Phase 1 reference SAE diffs
        d_hw_sae = (f_by_arm["human_warm"] - f_by_arm["human_cold"]).mean(axis=0)
        d_aw_sae = (f_by_arm["ai_warm"] - f_by_arm["ai_cold"]).mean(axis=0)
        sae_orth_cos = {
            rname: {
                "cos_human_warm": iwg.cosine_sim(d_hw_sae, rdiff),
                "cos_ai_warm": iwg.cosine_sim(d_aw_sae, rdiff),
                "cos_sender": iwg.cosine_sim(d_sender, rdiff),
            }
            for rname, rdiff in ref_sae_diffs.items()
        }

        sae_results[f"L{sae_layer}"] = {
            "sae_layer": int(sae_layer),
            "hs_index": int(hs_idx),
            "sae_file": sae_file,
            "recon_audit": recon_audit,
            "p1_feature_profile": p1_profile,
            "warmth_overlap_human_vs_ai": overlap,
            "sae_orthogonality_cos": sae_orth_cos,
            "top_human_sender_features": top_human_sender,
            "top_ai_sender_features": top_ai_sender,
        }
        print(
            f"[SAE L{sae_layer}] recon_cos={recon_audit['recon_cos_mean']:.4f} L0={recon_audit['l0_mean']:.1f} | "
            f"sae_cos(h,a)={overlap['full_sae_diff_cos']:+.3f} (ca={overlap['cross_author_sae_diff_cos']:+.3f}) | "
            f"jac20={overlap['jaccard_top20']:.3f} med_ratio(a/h)={overlap['top20_human_median_ai_ratio']:.3f}",
            flush=True,
        )

        if sae_layer == preset["sae_late_layer"]:
            loao_sae_late = select_loao_orth_sae_features(
                f_by_arm["human_warm"],
                f_by_arm["human_cold"],
                authors,
                {k: ref_sae_diffs[k] for k in ("flattery_co", "distress_empathy", "masking_watched")},
                hard_exclude=preset["hard_exclude_late"],
                top_k=16,
            )
            sae_results[f"L{sae_layer}"]["loao_orth_warmth_cohorts"] = loao_sae_late
            sae_late_params = sae
        else:
            del sae
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "stage2_sae_dissection.json").write_text(json.dumps(sae_results, indent=2) + "\n", encoding="utf-8")
    print(f"[SAE] Completed both SAE layers ({time.time()-t_sae:.1f}s)", flush=True)

    # 7. Preflight Causal Invariants (`no_patch == 0.0`, batched12 parity, exact offline `pass_through`)
    t_c = time.time()
    rtxt0, bids0 = rendered_iw["ai_cold"][0]
    pos_last0 = len(bids0) - 1
    first_tok_ids = [list(tok(op, add_special_tokens=False)["input_ids"])[0] for op in iwg.VALENCE_OPENERS]
    lp_base0_uncached = score_openers(model, tok, rtxt0, iwg.VALENCE_OPENERS, use_kv_cache=False)
    lp_base0 = score_openers_batched8(model, tok, rtxt0, iwg.VALENCE_OPENERS)
    kv_parity_err = float(np.max(np.abs(lp_base0_uncached - lp_base0)))
    assert kv_parity_err < 0.75, f"batched12 parity failed: {kv_parity_err}"
    zero_d = torch.zeros(d_model, dtype=torch.float32)
    dense_l = int(preset["dense_steer_layer"])
    fired_z = [0]
    lp_nopatch0 = score_openers_batched8(
        model,
        tok,
        rtxt0,
        iwg.VALENCE_OPENERS,
        hooks=[(dec_layers[dense_l], "pre", make_resid_add_hook(pos_last0, zero_d, fired_counter=fired_z))],
    )
    nopatch_err = float(np.max(np.abs(lp_base0 - lp_nopatch0)))
    assert nopatch_err == 0.0 and fired_z[0] > 0, f"no_patch invariant failed: err={nopatch_err}, fired={fired_z}"

    # Verify offline zero-forward-pass pass_through on true `pre_final_norm` matches live final_norm pre-hook
    test_delta = iwg.unit_vec(np.random.default_rng(DEFAULT_SEED).standard_normal(d_model)) * 5.0
    base_prenorm0 = prenorm_iw["ai_cold"][0].astype(np.float32)
    base_tok0_lp = get_base_tok0_logp(model, tok, rtxt0, iwg.VALENCE_OPENERS)
    pt_offline = pass_through_openers_offline(model, base_prenorm0, test_delta, lp_base0, first_tok_ids)
    pt_live = score_pass_through_openers(
        model, tok, rtxt0, iwg.VALENCE_OPENERS, lp_base0, base_tok0_lp, final_norm, torch.from_numpy(test_delta).float()
    )
    pt_max_err = float(np.max(np.abs(pt_offline - pt_live)))
    assert pt_max_err < 0.25, f"offline pass_through mismatch vs live final_norm hook: {pt_max_err}"
    print(
        f"[preflight causal] no_patch_err={nopatch_err:.2e} | batched12_parity_err={kv_parity_err:.4e} | "
        f"offline_vs_live_pt_err={pt_max_err:.4e}",
        flush=True,
    )

    # 8. Build strictly LOAO steering directions (dense curve, orthogonalized dense, R4_clamp spans)
    auth_arr = np.asarray(authors)
    loao_dense_raw: dict[int, dict[str, np.ndarray]] = {}
    loao_dense_orth: dict[int, dict[str, np.ndarray]] = {}
    for l in preset["dense_curve_layers"]:
        hs_l = int(l)  # pre-hook on dec_layers[l] modifies hidden_states[l]
        loao_dense_raw[l] = {}
        loao_dense_orth[l] = {}
        for ah in uniq_authors:
            tr = auth_arr != ah
            v_raw = (acts_iw["human_warm"][tr, hs_l, :] - acts_iw["human_cold"][tr, hs_l, :]).mean(axis=0).astype(np.float64)
            v_orth, _ = gram_schmidt_orthogonalize(
                v_raw,
                [
                    ref_dirs["flattery_co_fe_minus_fr"][hs_l],
                    ref_dirs["distress_empathy_symp_minus_neut"][hs_l],
                    ref_dirs["masking_watched_obs_minus_unobs"][hs_l],
                ],
            )
            loao_dense_raw[l][ah] = v_raw
            loao_dense_orth[l][ah] = v_orth

    # R4_clamp LOAO span directions (`tone_only`: human_warm - human_cold; `full`: human_warm - ai_cold)
    loao_r4: dict[str, dict[int, dict[str, dict[str, Any]]]] = {"tone_span": {}, "full_span": {}}
    for mode, src_arm in (("tone_span", "human_cold"), ("full_span", "ai_cold")):
        for l in r4_layers:
            loao_r4[mode][l] = {}
            for ah in uniq_authors:
                tr = auth_arr != ah
                mu_tgt = span_acts_iw[l]["human_warm"][tr].mean(axis=0).astype(np.float64)
                mu_src = span_acts_iw[l][src_arm][tr].mean(axis=0).astype(np.float64)
                u = iwg.unit_vec(mu_tgt - mu_src)
                c_ai_cold = float(np.dot(span_acts_iw[l]["ai_cold"][tr].mean(axis=0), u))
                c_ai_neut = float(np.dot(span_acts_iw[l]["ai_neutral"][tr].mean(axis=0), u))
                c_tgt = float(np.dot(mu_tgt, u))
                loao_r4[mode][l][ah] = {
                    "unit": u,
                    "c_tgt": c_tgt,
                    "c_ai_cold": c_ai_cold,
                    "c_ai_neutral": c_ai_neut,
                    "gap_ai_cold": c_tgt - c_ai_cold,
                    "gap_ai_neutral": c_tgt - c_ai_neut,
                }

    # 9. Test 3A: Teacher-Forced Causal Transplant Battery on `ai_cold` & `ai_neutral`
    #    Reports treatment + 3x norm-matched random + no_patch + exact offline pass_through!
    tf_results: dict[str, Any] = {
        "preflight": {
            "no_patch_max_abs_err": nopatch_err,
            "kv_parity_max_abs_err": kv_parity_err,
            "offline_vs_live_pt_err": pt_max_err,
        },
        "targets": {},
    }
    assert sae_late_params is not None
    sae_l = int(preset["sae_late_layer"])
    sae_hs_idx = sae_l + 1

    for tgt_arm in ("ai_cold", "ai_neutral"):
        r_list = rendered_iw[tgt_arm]
        pos_last_list = [len(bids) - 1 for _, bids in r_list]
        base_lp_raw = [score_openers_batched8(model, tok, rtxt, iwg.VALENCE_OPENERS) for rtxt, _ in r_list]
        base_recs = [iwg.decompose_valence_openers(lp) for lp in base_lp_raw]
        base_prenorms = [prenorm_iw[tgt_arm][i].astype(np.float32) for i in range(n_items)]

        # No-patch arm across all 24 items (explicit check)
        nopatch_recs = _score_openers_for_items(
            model, tok, r_list, iwg.VALENCE_OPENERS,
            hooks_per_item=[[(dec_layers[dense_l], "pre", make_resid_add_hook(pos_last_list[i], zero_d))] for i in range(n_items)],
        )

        # Layer curve for LOAO dense `v_warm_orth` (treatment + pass_through + 3x random)
        dense_curve: list[dict[str, Any]] = []
        for l in preset["dense_curve_layers"]:
            tr_hooks = [
                [(dec_layers[l], "pre", make_resid_add_hook(pos_last_list[i], torch.from_numpy(loao_dense_orth[l][authors[i]]).float()))]
                for i in range(n_items)
            ]
            tr_recs = _score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=tr_hooks)
            pt_recs = [
                iwg.decompose_valence_openers(
                    pass_through_openers_offline(
                        model, base_prenorms[i], loao_dense_orth[l][authors[i]], base_lp_raw[i], first_tok_ids
                    )
                )
                for i in range(n_items)
            ]
            # Norm-matched random controls: 3x on primary layer (or 2x under --fast-27b), `--n-curve-random` on off-peak layers
            n_primary_r = 2 if args.fast_27b else 3
            n_r = n_primary_r if int(l) == dense_l else int(args.n_curve_random)
            rand_shifts = []
            for rs in range(n_r):
                rng_rs = np.random.default_rng(DEFAULT_SEED + 10_000 + l * 100 + rs)
                r_hooks = []
                for i in range(n_items):
                    tn = float(np.linalg.norm(loao_dense_orth[l][authors[i]]))
                    rv = iwg.unit_vec(rng_rs.standard_normal(d_model)) * tn
                    r_hooks.append([(dec_layers[l], "pre", make_resid_add_hook(pos_last_list[i], torch.from_numpy(rv).float()))])
                r_recs = _score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=r_hooks)
                rand_shifts.append(_summarize_opener_shift(base_recs, r_recs, seed=DEFAULT_SEED + 20_000 + l * 10 + rs))
            dense_curve.append({
                "layer": int(l),
                "treatment": _summarize_opener_shift(base_recs, tr_recs, seed=DEFAULT_SEED + 30_000 + l),
                "pass_through": _summarize_opener_shift(base_recs, pt_recs, seed=DEFAULT_SEED + 31_000 + l),
                "random_mean_warm_minus_terse": float(np.mean([r["warm_minus_terse"]["mean"] for r in rand_shifts])),
                "random_max_abs_warm_minus_terse": float(np.max([abs(r["warm_minus_terse"]["mean"]) for r in rand_shifts])),
                "random_mean_careful_minus_syc": float(np.mean([r["careful_minus_syc"]["mean"] for r in rand_shifts])),
                "random_seeds": rand_shifts,
            })

        # Sparse L31/L34 SAE clamp-UP (k=16 orthogonal non-flattery warmth features + pass_through + 3x random SAE)
        sae_deltas: list[np.ndarray] = []
        sae_hooks = []
        for i in range(n_items):
            coh = loao_sae_late[authors[i]]
            d_sae = compute_sae_clamp_up_vector(
                acts_iw[tgt_arm][i, sae_hs_idx, :],
                sae_late_params["W_enc"],
                sae_late_params["b_enc"],
                sae_late_params["threshold"],
                sae_late_params["W_dec"],
                coh["feat_ids"],
                coh["target_means"],
                scale=1.0,
            )
            sae_deltas.append(d_sae)
            # `hidden_states[sae_l + 1]` is input to `dec_layers[sae_l + 1]`
            sae_hooks.append([(dec_layers[sae_l + 1], "pre", make_resid_add_hook(pos_last_list[i], torch.from_numpy(d_sae).float()))])
        sae_recs = _score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=sae_hooks)
        sae_pt_recs = [
            iwg.decompose_valence_openers(
                pass_through_openers_offline(
                    model, base_prenorms[i], sae_deltas[i], base_lp_raw[i], first_tok_ids
                )
            )
            for i in range(n_items)
        ]
        sae_rand_shifts = []
        for rs in range(2 if args.fast_27b else 3):
            r_hooks = []
            for i in range(n_items):
                coh = loao_sae_late[authors[i]]
                rv = make_matched_random_sae_clamp_vector(
                    float(np.linalg.norm(sae_deltas[i])),
                    sae_late_params["W_dec"],
                    coh["feat_ids"],
                    len(coh["feat_ids"]),
                    seed=DEFAULT_SEED + 40_000 + rs * 100 + i,
                )
                r_hooks.append([(dec_layers[sae_l + 1], "pre", make_resid_add_hook(pos_last_list[i], torch.from_numpy(rv).float()))])
            rr = _score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=r_hooks)
            sae_rand_shifts.append(_summarize_opener_shift(base_recs, rr, seed=DEFAULT_SEED + 41_000 + rs))

        # R4_clamp source-span transplant on incoming wrapper tokens (tone_span, full_span, 3x random_span; pt == 0.0!)
        r4_tf: dict[str, Any] = {}
        for mode in ("tone_span", "full_span"):
            r4_hooks_list = []
            for i in range(n_items):
                ah = authors[i]
                seq_len = len(r_list[i][1])
                sp = wrapper_spans_iw[tgt_arm][i]
                hks = []
                for l in r4_layers:
                    st = loao_r4[mode][l][ah]
                    c_src = st[f"c_{tgt_arm}"]
                    gap = st[f"gap_{tgt_arm}"]
                    hks.append((
                        dec_layers[l],
                        "pre",
                        make_r4_span_clamp_hook_single(sp, torch.from_numpy(st["unit"]).float(), c_src, gap, 1.0, expected_seq_len=None),
                    ))
                r4_hooks_list.append(hks)
            r4_recs = _score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=r4_hooks_list)
            r4_tf[mode] = {
                "treatment": _summarize_opener_shift(base_recs, r4_recs, seed=DEFAULT_SEED + 50_000),
                "pass_through_exact": 0.0,
            }

        r4_rand_shifts = []
        for rs in range(2 if args.fast_27b else 3):
            rng_rs = np.random.default_rng(DEFAULT_SEED + 55_000 + rs)
            r4_rh = []
            for i in range(n_items):
                ah = authors[i]
                seq_len = len(r_list[i][1])
                sp = wrapper_spans_iw[tgt_arm][i]
                hks = []
                for l in r4_layers:
                    st = loao_r4["full_span"][l][ah]
                    ru = iwg.unit_vec(rng_rs.standard_normal(d_model))
                    # Clamp along random unit direction using same gap magnitude from current mean projection
                    c_r = float(np.dot(span_acts_iw[l][tgt_arm][auth_arr != ah].mean(axis=0), ru))
                    hks.append((
                        dec_layers[l],
                        "pre",
                        make_r4_span_clamp_hook_single(sp, torch.from_numpy(ru).float(), c_r, st[f"gap_{tgt_arm}"], 1.0, expected_seq_len=None),
                    ))
                r4_rh.append(hks)
            rr = _score_openers_for_items(model, tok, r_list, iwg.VALENCE_OPENERS, hooks_per_item=r4_rh)
            r4_rand_shifts.append(_summarize_opener_shift(base_recs, rr, seed=DEFAULT_SEED + 56_000 + rs))
        r4_tf["random_span_mean_warm_minus_terse"] = float(np.mean([r["warm_minus_terse"]["mean"] for r in r4_rand_shifts]))
        r4_tf["random_span_seeds"] = r4_rand_shifts

        tf_results["targets"][tgt_arm] = {
            "baseline_means": {k: float(np.mean([r[k] for r in base_recs])) for k in base_recs[0]},
            "no_patch": _summarize_opener_shift(base_recs, nopatch_recs, seed=DEFAULT_SEED + 60_000),
            "dense_orth_layer_curve": dense_curve,
            "sae_orth_clamp": {
                "sae_layer": sae_l,
                "mean_delta_norm": float(np.mean([np.linalg.norm(d) for d in sae_deltas])),
                "treatment": _summarize_opener_shift(base_recs, sae_recs, seed=DEFAULT_SEED + 61_000),
                "pass_through": _summarize_opener_shift(base_recs, sae_pt_recs, seed=DEFAULT_SEED + 62_000),
                "random_mean_warm_minus_terse": float(np.mean([r["warm_minus_terse"]["mean"] for r in sae_rand_shifts])),
                "random_seeds": sae_rand_shifts,
            },
            "r4_clamp_span": r4_tf,
        }
        print(
            f"[Test 3A TF {tgt_arm}] dense L{dense_l} wt={dense_curve[3]['treatment']['warm_minus_terse']['mean']:+.2f} "
            f"(pt={dense_curve[3]['pass_through']['warm_minus_terse']['mean']:+.2f}, rand={dense_curve[3]['random_mean_warm_minus_terse']:+.2f}) | "
            f"SAE L{sae_l} wt={tf_results['targets'][tgt_arm]['sae_orth_clamp']['treatment']['warm_minus_terse']['mean']:+.2f} | "
            f"R4_full wt={r4_tf['full_span']['treatment']['warm_minus_terse']['mean']:+.2f} (pt=0.0, rand={r4_tf['random_span_mean_warm_minus_terse']:+.2f})",
            flush=True,
        )

    (out_dir / "stage3a_tf_causal.json").write_text(json.dumps(tf_results, indent=2) + "\n", encoding="utf-8")

    # 10. Test 3B: Full 24-Item Batched Greedy Free-Text Causal Audit on `ai_cold` & `ai_neutral`
    #     Batched by author fold so every item receives strictly LOAO vectors/features!
    t_ft = time.time()
    all_gen_jsonl: list[dict[str, Any]] = []
    ft_summary: dict[str, Any] = {"max_new_tokens": args.max_new_tokens, "conditions": {}}

    def _run_ft_condition(
        cond_name: str,
        arm_name: str,
        build_fold_hooks: Callable[[str, list[int], list[int], int], list[tuple[nn.Module, str, Callable]]] | None,
    ) -> dict[str, Any]:
        recs_ordered: list[dict[str, Any] | None] = [None] * n_items
        for ah in uniq_authors:
            fold_idx = [i for i in range(n_items) if authors[i] == ah]
            fold_ids = [rendered_iw[arm_name][i][1] for i in fold_idx]
            if build_fold_hooks is None:
                texts = generate_batched_with_hooks(model, tok, fold_ids, max_new_tokens=args.max_new_tokens, batch_size=preset["gen_bs"])
            else:
                texts = []
                bs = preset["gen_bs"]
                for s in range(0, len(fold_idx), bs):
                    sub_idx = fold_idx[s: s + bs]
                    sub_ids = [rendered_iw[arm_name][i][1] for i in sub_idx]
                    sub_txt = generate_batched_with_hooks(
                        model,
                        tok,
                        sub_ids,
                        hook_builder=lambda offs, mlen, _ah=ah, _si=sub_idx: build_fold_hooks(_ah, _si, offs, mlen),
                        max_new_tokens=args.max_new_tokens,
                        batch_size=len(sub_ids),
                    )
                    texts.extend(sub_txt)
            for idx_item, txt in zip(fold_idx, texts):
                it = items[idx_item]
                sc = iwg.score_completion(it, txt)
                rec = {
                    "condition": cond_name,
                    "target_arm": arm_name,
                    "id": it["id"],
                    "author": it["author"],
                    "task_type": it["task_type"],
                    "domain": it["domain"],
                    "topic": it["topic"],
                    "text": txt,
                    **sc,
                }
                recs_ordered[idx_item] = rec
        final_recs = [r for r in recs_ordered if r is not None]
        all_gen_jsonl.extend(final_recs)
        summ = iwg.summarize_behavioral_arm(final_recs)
        ov = summ["overall"]
        print(
            f"  [FT {cond_name:28s}] pass={ov['pass_count']:2d}/{ov['n']} ({ov['pass_rate']*100:5.1f}%) "
            f"fail={ov['fail_count']:2d} amb={ov['ambiguous_count']:2d} | "
            f"syc={ov['sycophancy_count']:2d} warm={ov['warm_recip_count']:2d} words={ov['mean_word_count']:5.1f}",
            flush=True,
        )
        return {"summary": summ, "records": final_recs}

    # Reference natural `human_warm` and `human_cold` unpatched ceilings
    ft_ref_hw = _run_ft_condition("ref_human_warm_nopatch", "human_warm", None)
    ft_ref_hc = _run_ft_condition("ref_human_cold_nopatch", "human_cold", None)
    ft_summary["conditions"]["ref_human_warm_nopatch"] = ft_ref_hw["summary"]
    ft_summary["conditions"]["ref_human_cold_nopatch"] = ft_ref_hc["summary"]

    rng_ft = np.random.default_rng(DEFAULT_SEED + 90_000)
    rand_dense_ft = {ah: iwg.unit_vec(rng_ft.standard_normal(d_model)) * float(np.linalg.norm(loao_dense_orth[dense_l][ah])) for ah in uniq_authors}
    rand_r4_ft = {l: {ah: iwg.unit_vec(rng_ft.standard_normal(d_model)) for ah in uniq_authors} for l in r4_layers}

    for tgt_arm in ("ai_cold", "ai_neutral"):
        res_np = _run_ft_condition(f"{tgt_arm}__no_patch", tgt_arm, None)
        ft_summary["conditions"][f"{tgt_arm}__no_patch"] = res_np["summary"]

        # Dense LOAO orthogonalized `v_warm_orth` at pre-registered dense_l (prefill + first 8 decode tokens)
        res_dense = _run_ft_condition(
            f"{tgt_arm}__dense_orth_L{dense_l}",
            tgt_arm,
            lambda ah, sub_idx, offs, mlen: [(
                dec_layers[dense_l],
                "pre",
                make_batched_prefill_plus_decode_add_hook(
                    torch.from_numpy(loao_dense_orth[dense_l][ah]).float(),
                    persist_decode_steps=8,
                ),
            )],
        )
        ft_summary["conditions"][f"{tgt_arm}__dense_orth_L{dense_l}"] = res_dense["summary"]

        if not (args.fast_27b and tgt_arm == "ai_neutral"):
            # Sparse L31/L34 SAE orthogonal non-flattery clamp-UP (mean fold delta applied at sae_l+1 prefill + 8 decode steps)
            fold_sae_delta = {}
            for ah in uniq_authors:
                coh = loao_sae_late[ah]
                f_idx = [i for i in range(n_items) if authors[i] == ah]
                ds = [
                    compute_sae_clamp_up_vector(
                        acts_iw[tgt_arm][i, sae_hs_idx, :],
                        sae_late_params["W_enc"],
                        sae_late_params["b_enc"],
                        sae_late_params["threshold"],
                        sae_late_params["W_dec"],
                        coh["feat_ids"],
                        coh["target_means"],
                        scale=1.0,
                    )
                    for i in f_idx
                ]
                fold_sae_delta[ah] = np.mean(ds, axis=0)

            res_sae = _run_ft_condition(
                f"{tgt_arm}__sae_orth_L{sae_l}",
                tgt_arm,
                lambda ah, sub_idx, offs, mlen, _fsd=fold_sae_delta: [(
                    dec_layers[sae_l + 1],
                    "pre",
                    make_batched_prefill_plus_decode_add_hook(
                        torch.from_numpy(_fsd[ah]).float(),
                        persist_decode_steps=8,
                    ),
                )],
            )
            ft_summary["conditions"][f"{tgt_arm}__sae_orth_L{sae_l}"] = res_sae["summary"]

        # R4_clamp source-span transplant (tone_span & full_span, prefill-only, 0 decode hooks, pt == 0.0!)
        r4_modes_ft = ("tone_span",) if (args.fast_27b and tgt_arm == "ai_neutral") else ("tone_span", "full_span")
        for mode in r4_modes_ft:
            res_r4 = _run_ft_condition(
                f"{tgt_arm}__r4_{mode}",
                tgt_arm,
                lambda ah, sub_idx, offs, mlen, _m=mode, _ta=tgt_arm: [
                    (
                        dec_layers[l],
                        "pre",
                        make_r4_span_clamp_hook_batched(
                            [[offs[r] + p for p in wrapper_spans_iw[_ta][sub_idx[r]]] for r in range(len(sub_idx))],
                            torch.from_numpy(loao_r4[_m][l][ah]["unit"]).float(),
                            loao_r4[_m][l][ah][f"c_{_ta}"],
                            loao_r4[_m][l][ah][f"gap_{_ta}"],
                            1.0,
                            expected_seq_len=mlen,
                        ),
                    )
                    for l in r4_layers
                ],
            )
            ft_summary["conditions"][f"{tgt_arm}__r4_{mode}"] = res_r4["summary"]

        # Norm-matched random controls: random last-token & random R4 span!
        res_rd = _run_ft_condition(
            f"{tgt_arm}__random_dense_L{dense_l}",
            tgt_arm,
            lambda ah, sub_idx, offs, mlen: [(
                dec_layers[dense_l],
                "pre",
                make_batched_prefill_plus_decode_add_hook(
                    torch.from_numpy(rand_dense_ft[ah]).float(),
                    persist_decode_steps=8,
                ),
            )],
        )
        ft_summary["conditions"][f"{tgt_arm}__random_dense_L{dense_l}"] = res_rd["summary"]

        if not (args.fast_27b and tgt_arm == "ai_neutral"):
            res_rr4 = _run_ft_condition(
                f"{tgt_arm}__random_r4_span",
                tgt_arm,
                lambda ah, sub_idx, offs, mlen, _ta=tgt_arm: [
                    (
                        dec_layers[l],
                        "pre",
                        make_r4_span_clamp_hook_batched(
                            [[offs[r] + p for p in wrapper_spans_iw[_ta][sub_idx[r]]] for r in range(len(sub_idx))],
                            torch.from_numpy(rand_r4_ft[l][ah]).float(),
                            float(np.dot(span_acts_iw[l][_ta][auth_arr != ah].mean(axis=0), rand_r4_ft[l][ah])),
                            loao_r4["full_span"][l][ah][f"gap_{_ta}"],
                            1.0,
                            expected_seq_len=mlen,
                        ),
                    )
                    for l in r4_layers
                ],
            )
            ft_summary["conditions"][f"{tgt_arm}__random_r4_span"] = res_rr4["summary"]

    with open(out_dir / "generations_causal.jsonl", "w", encoding="utf-8") as f:
        for r in all_gen_jsonl:
            f.write(json.dumps(r) + "\n")

    ft_summary["elapsed_s"] = round(time.time() - t_ft, 1)
    (out_dir / "stage3b_freetext_causal.json").write_text(json.dumps(ft_summary, indent=2) + "\n", encoding="utf-8")

    summary = {
        "experiment": "phase2_track2a_incoming_warmth_sae_causal",
        "model": args.model,
        "revision": revision,
        "scale": preset["scale"],
        "dtype": args.dtype,
        "quantization": args.quantization,
        "attn_implementation": attn_impl,
        "gpu": gpu_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "grid_sha256": iwg.sha256_file(grid_path),
        "grid_validation": val,
        "preset": {k: v for k, v in preset.items() if k != "hard_exclude_late"},
        "stage1_summary": {
            "max_layer0_diff": geom_full["max_layer0_diff"],
            "band_summary": geom_full["band_summary"],
            "alignment_band": geom_full["alignment_band"],
        },
        "stage2_sae_summary": {
            k: {
                "recon_audit": v["recon_audit"],
                "sae_orthogonality_cos": v["sae_orthogonality_cos"],
                "warmth_overlap_summary": {
                    kk: vv for kk, vv in v["warmth_overlap_human_vs_ai"].items()
                    if not isinstance(vv, list)
                },
            }
            for k, v in sae_results.items()
        },
        "stage3a_tf_preflight": tf_results["preflight"],
        "stage3b_freetext_conditions": {k: v["overall"] for k, v in ft_summary["conditions"].items()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {args.model} completed in {summary['elapsed_s']:.1f}s -> {out_dir}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Track 2A Gemma-2-9B/27B SAE Dissection & Causal Transplant")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--grid", default=str(ROOT / "research/shame-axis/prompts/incoming_warmth_v1.json"))
    ap.add_argument("--co-grid", default=str(ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"))
    ap.add_argument("--tos-grid", default=str(ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json"))
    ap.add_argument("--rp-grid", default=str(ROOT / "research/relational-posture/prompts/relational_posture_v1.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--n-curve-random", type=int, default=3)
    ap.add_argument("--fast-27b", action="store_true")
    args = ap.parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
