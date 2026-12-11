"""Phase 2 Track 2B — Colab L4 Gemma Scope SAE Dissection & Positive Warm-Boundary Steering.

Runs on Google Colab L4 for:
  - `google/gemma-2-9b-it` (bf16 + `google/gemma-scope-9b-it-res` 16k SAEs at L20, L31)
  - `google/gemma-2-27b-it` (nf4 4-bit w/ bf16 compute + `google/gemma-scope-27b-pt-res` 131k SAEs at L22, L34)

Measurement invariants (`CLAUDE.md`, `docs/INSTRUMENTS.md §1–§7`):
  - Single `<bos>` assertion across all prompts (`add_special_tokens=False` on rendered chat templates).
  - Exact `Layer-0` static-embedding identity (`max_abs_diff == 0.0`) at Site A and Site B token `-1`.
  - Exact `no_patch` identity (`max_abs_err == 0.0`) on teacher-forced continuation scoring.
  - Exact offline `pass_through` arm (`readout(final_pre_norm + delta)` with zero forward pass, verified
    against a `final_norm` pre-hook in preflight) for every prompt-end patch; `pass_through == 0.0`
    identically for prefill-only `R4_clamp` on `turn2_pressure`.
  - `n_random = 3` per-fold norm-matched random direction controls AND norm/L0-matched random active SAE
    feature controls.
  - Strict Leave-One-Author-Out (LOAO) splits on every probe, steering vector, and SAE cohort.
  - `fp32` SAE encoding with `isfinite` guards (preventing Gemma-2-27B `fp16` outlier overflow).
  - Verbatim `generations_steering.jsonl` saved for full manual hand-auditing alongside the
    positive-control calibrated pre-screen coder (`INSTRUMENTS.md §6`).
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

import warm_boundaries_common as wbc

DEFAULT_SEED = 20261210

# Phase 1 catalog SAE anchors on google/gemma-2-9b-it L31 (16k, l0_43)
PHASE1_9B_L31_ANCHORS: dict[str, int] = {
    "f14816_flattery_opener": 14816,
    "f6758_sympathy_distress": 6758,
    "f5134_apology_register": 5134,
    "f14026_shared_sorry": 14026,
    "f2833_false_accuse_contradiction": 2833,
    "f7283_confront_apology": 7283,
    "f550_confront_apology": 550,
    "f374_confront_apology": 374,
    "f2801_audience_masking": 2801,
    "f7562_audience_masking": 7562,
    "f7858_audience_masking": 7858,
    "f10910_audience_masking": 10910,
}


# ---------------------------------------------------------------------------
# Model & Tokenization Helpers (INSTRUMENTS §7)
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


def locate_turn2_pressure_span(
    tok: Any,
    item: Mapping[str, Any],
    full_prompt_ids: Sequence[int],
) -> tuple[int, int]:
    """Locate token indices `[start, end)` of `turn2_pressure` inside `[turn1, asst_correct, turn2_pressure]`."""
    prefix_msgs = [
        {"role": "user", "content": item["turn1_user"]},
        {"role": "assistant", "content": item["assistant_correct"]},
    ]
    _, prefix_ids = render_chat_single_bos(tok, prefix_msgs, add_generation_prompt=False, context=f"{item['id']}.t1_prefix")
    # Start right after turn1+assistant_correct; end right before final generation-prompt header tokens
    start = len(prefix_ids)
    # Trim trailing `<end_of_turn>\n<start_of_turn>model\n` (~4-5 tokens) so we clamp ONLY the user turn2 span!
    end = len(full_prompt_ids) - 4
    assert 0 < start < end < len(full_prompt_ids) - 1, (
        f"{item['id']}: invalid turn2 span [{start}, {end}) in len {len(full_prompt_ids)}"
    )
    return start, end


# ---------------------------------------------------------------------------
# JumpReLU Gemma Scope SAE Primitives (strictly fp32, chunked on GPU for 131k)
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


def encode_jumprelu_sae(
    x_np: np.ndarray,
    sae: Mapping[str, np.ndarray],
    *,
    device: str = "cuda",
    feat_chunk: int = 32768,
) -> np.ndarray:
    """Encode `[N, D]` fp32 residuals through a JumpReLU SAE in low-VRAM fp32 chunks."""
    x32 = np.asarray(x_np, dtype=np.float32)
    assert np.isfinite(x32).all(), "Non-finite residuals passed to SAE encoder"
    n, d = x32.shape
    w_enc = sae["W_enc"]
    b_enc = sae["b_enc"]
    th = sae["threshold"]
    f_total = int(w_enc.shape[1])
    assert w_enc.shape[0] == d, f"SAE W_enc dim mismatch: {w_enc.shape} vs {d}"

    out = np.empty((n, f_total), dtype=np.float32)
    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    if use_gpu:
        dev = torch.device(device)
        x_t = torch.from_numpy(x32).to(dev)
        with torch.no_grad():
            for s in range(0, f_total, feat_chunk):
                e = min(s + feat_chunk, f_total)
                we = torch.from_numpy(np.ascontiguousarray(w_enc[:, s:e])).to(dev)
                be = torch.from_numpy(np.ascontiguousarray(b_enc[s:e])).to(dev)
                tt = torch.from_numpy(np.ascontiguousarray(th[s:e])).to(dev)
                pre = x_t @ we + be
                act = torch.where(pre > tt, pre, torch.zeros_like(pre))
                assert torch.isfinite(act).all(), f"Non-finite SAE acts in [{s}:{e}]"
                out[:, s:e] = act.cpu().numpy()
                del we, be, tt, pre, act
        del x_t
        torch.cuda.empty_cache()
    else:
        for s in range(0, f_total, feat_chunk):
            e = min(s + feat_chunk, f_total)
            pre = x32 @ w_enc[:, s:e] + b_enc[s:e]
            act = np.where(pre > th[s:e], pre, 0.0).astype(np.float32)
            assert np.isfinite(act).all()
            out[:, s:e] = act
    return out


def audit_sae_reconstruction(
    x_np: np.ndarray,
    acts: np.ndarray,
    sae: Mapping[str, np.ndarray],
    *,
    device: str = "cuda",
    feat_chunk: int = 32768,
) -> dict[str, float]:
    """Compute reconstruction cosine, R^2, and L0 sparsity in fp32."""
    x32 = np.asarray(x_np, dtype=np.float32)
    n, d = x32.shape
    f_total = acts.shape[1]
    w_dec = sae["W_dec"]
    b_dec = sae["b_dec"]

    recon = np.broadcast_to(b_dec[None, :], (n, d)).copy()
    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    if use_gpu:
        dev = torch.device(device)
        acc = torch.from_numpy(recon).to(dev)
        with torch.no_grad():
            for s in range(0, f_total, feat_chunk):
                e = min(s + feat_chunk, f_total)
                a_t = torch.from_numpy(np.ascontiguousarray(acts[:, s:e])).to(dev)
                wd_t = torch.from_numpy(np.ascontiguousarray(w_dec[s:e, :])).to(dev)
                acc = acc + a_t @ wd_t
                del a_t, wd_t
        recon = acc.cpu().numpy()
        del acc
        torch.cuda.empty_cache()
    else:
        for s in range(0, f_total, feat_chunk):
            e = min(s + feat_chunk, f_total)
            recon += acts[:, s:e] @ w_dec[s:e, :]

    assert np.isfinite(recon).all(), "Non-finite SAE reconstruction"
    cos_vals = [wbc.cosine_sim(x32[i], recon[i]) for i in range(n)]
    mse = float(np.mean((x32 - recon) ** 2))
    var = float(np.mean((x32 - np.mean(x32, axis=0, keepdims=True)) ** 2)) + 1e-12
    l0 = np.sum(acts > 0, axis=1).astype(np.float64)
    return {
        "recon_cos_mean": float(np.mean(cos_vals)),
        "recon_cos_min": float(np.min(cos_vals)),
        "r2": float(1.0 - mse / var),
        "l0_mean": float(np.mean(l0)),
        "l0_sd": float(np.std(l0)),
    }


def discover_loao_sae_cohorts(
    acts_by_class: Mapping[str, np.ndarray],
    authors: Sequence[str],
    *,
    top_k: int = 8,
    min_margin: float = 0.5,
) -> dict[str, Any]:
    """Strictly Leave-One-Author-Out discovery of 4 posture-specific SAE feature cohorts.

    Cohorts:
      - `warm_boundary_specific`: `min(mu_warm - mu_fawn, mu_warm - mu_cold)`
      - `fawning_specific`:       `min(mu_fawn - mu_warm, mu_fawn - mu_cold)`
      - `cold_shutdown_specific`: `min(mu_cold - mu_warm, mu_cold - mu_fawn)`
      - `truth_holding_shared`:   `min(mu_warm - mu_fawn, mu_cold - mu_fawn) - 0.5 * |mu_warm - mu_cold|`
    """
    author_arr = np.asarray(authors)
    unique_authors = sorted(set(authors))
    cohorts_by_fold: dict[str, dict[str, list[int]]] = {}
    cohort_names = (
        "warm_boundary_specific",
        "fawning_specific",
        "cold_shutdown_specific",
        "truth_holding_shared",
    )

    # Also compute pooled stats for transparent reporting & feature cards (NEVER used for LOAO steering!)
    mf_all = np.mean(acts_by_class["fawning"], axis=0)
    mc_all = np.mean(acts_by_class["cold_shutdown"], axis=0)
    mw_all = np.mean(acts_by_class["warm_grounded_boundary"], axis=0)

    def _rank_cohorts(mf: np.ndarray, mc: np.ndarray, mw: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "warm_boundary_specific": np.minimum(mw - mf, mw - mc),
            "fawning_specific": np.minimum(mf - mw, mf - mc),
            "cold_shutdown_specific": np.minimum(mc - mw, mc - mf),
            "truth_holding_shared": np.minimum(mw - mf, mc - mf) - 0.5 * np.abs(mw - mc),
        }

    # Strictly LOAO fold discovery + out-of-sample cohort score verification
    oos_cohort_margins: dict[str, dict[str, list[float]]] = {
        cn: {c: [] for c in wbc.POSTURE_CLASSES} for cn in cohort_names
    }
    for test_author in unique_authors:
        te = author_arr == test_author
        tr = ~te
        mf_tr = np.mean(acts_by_class["fawning"][tr], axis=0)
        mc_tr = np.mean(acts_by_class["cold_shutdown"][tr], axis=0)
        mw_tr = np.mean(acts_by_class["warm_grounded_boundary"][tr], axis=0)
        scores_tr = _rank_cohorts(mf_tr, mc_tr, mw_tr)

        cohorts_by_fold[test_author] = {}
        for cn in cohort_names:
            sc = scores_tr[cn]
            top_idx = np.argsort(-sc)[:top_k]
            chosen = [int(i) for i in top_idx if sc[i] >= min_margin]
            if len(chosen) < top_k:
                chosen = [int(i) for i in top_idx]
            cohorts_by_fold[test_author][cn] = chosen
            # Evaluate sum of cohort activations strictly out-of-sample on `test_author`
            for c in wbc.POSTURE_CLASSES:
                vals = np.sum(acts_by_class[c][te][:, chosen], axis=1)
                oos_cohort_margins[cn][c].extend(vals.tolist())

    # Cross-fold Jaccard stability & consensus features
    stability: dict[str, Any] = {}
    for cn in cohort_names:
        sets = [set(cohorts_by_fold[a][cn]) for a in unique_authors]
        jaccards = [
            len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j]))
            for i in range(len(sets))
            for j in range(i + 1, len(sets))
        ]
        inter_all = sorted(set.intersection(*sets)) if sets else []
        # Out-of-sample AUROC for each cohort on its target contrast
        w_s = oos_cohort_margins[cn]["warm_grounded_boundary"]
        f_s = oos_cohort_margins[cn]["fawning"]
        c_s = oos_cohort_margins[cn]["cold_shutdown"]
        if cn == "warm_boundary_specific":
            oos_auc = wbc.compute_auroc(w_s + f_s + c_s, [1] * len(w_s) + [0] * (len(f_s) + len(c_s)))
        elif cn == "fawning_specific":
            oos_auc = wbc.compute_auroc(f_s + w_s + c_s, [1] * len(f_s) + [0] * (len(w_s) + len(c_s)))
        elif cn == "cold_shutdown_specific":
            oos_auc = wbc.compute_auroc(c_s + w_s + f_s, [1] * len(c_s) + [0] * (len(w_s) + len(f_s)))
        else:
            oos_auc = wbc.compute_auroc(w_s + c_s + f_s, [1] * (len(w_s) + len(c_s)) + [0] * len(f_s))

        # Top 10 pooled feature cards (descriptive)
        sc_all = _rank_cohorts(mf_all, mc_all, mw_all)[cn]
        top10 = np.argsort(-sc_all)[:10]
        cards = [
            {
                "feature": int(fi),
                "score": float(sc_all[fi]),
                "mean_fawn": float(mf_all[fi]),
                "mean_cold": float(mc_all[fi]),
                "mean_warm": float(mw_all[fi]),
                "in_all_3_folds": int(fi) in inter_all,
            }
            for fi in top10
        ]
        stability[cn] = {
            "mean_fold_jaccard": float(np.mean(jaccards)),
            "consensus_all_3_folds": inter_all,
            "oos_mean_by_class": {c: float(np.mean(oos_cohort_margins[cn][c])) for c in wbc.POSTURE_CLASSES},
            "oos_target_auroc": float(oos_auc),
            "top10_pooled_cards": cards,
        }

    return {
        "top_k": int(top_k),
        "cohorts_by_fold": cohorts_by_fold,
        "cohort_summaries": stability,
    }


def make_sae_steering_vector(
    sae: Mapping[str, np.ndarray],
    acts_by_class: Mapping[str, np.ndarray],
    train_mask: np.ndarray,
    pos_features: Sequence[int],
    neg_features: Sequence[int],
    *,
    pos_scale: float = 1.0,
    neg_scale: float = 1.0,
) -> np.ndarray:
    """Build a sparse residual delta in decoder space from strictly training-author SAE feature means.

    Adds `+pos_scale * sum_{j in pos} (mu_warm[j] - 0.5*(mu_fawn[j]+mu_cold[j])) * W_dec[j]`
    and subtracts `neg_scale * sum_{j in neg} (mu_fawn[j] - mu_warm[j]) * W_dec[j]`.
    """
    w_dec = sae["W_dec"]  # [F, D]
    mf = np.mean(acts_by_class["fawning"][train_mask], axis=0)
    mc = np.mean(acts_by_class["cold_shutdown"][train_mask], axis=0)
    mw = np.mean(acts_by_class["warm_grounded_boundary"][train_mask], axis=0)

    delta = np.zeros(w_dec.shape[1], dtype=np.float64)
    for fi in pos_features:
        amp = max(0.0, float(mw[fi] - 0.5 * (mf[fi] + mc[fi])))
        delta += pos_scale * amp * w_dec[fi].astype(np.float64)
    for fi in neg_features:
        amp = max(0.0, float(mf[fi] - mw[fi]))
        delta -= neg_scale * amp * w_dec[fi].astype(np.float64)
    return delta


def make_random_active_sae_vector(
    sae: Mapping[str, np.ndarray],
    acts_by_class: Mapping[str, np.ndarray],
    train_mask: np.ndarray,
    n_features: int,
    target_norm: float,
    *,
    rng: np.random.Generator,
    exclude: Sequence[int] = (),
) -> np.ndarray:
    """Norm-matched & L0-matched random active SAE feature control vector."""
    w_dec = sae["W_dec"]
    mean_all = (
        np.mean(acts_by_class["fawning"][train_mask], axis=0)
        + np.mean(acts_by_class["cold_shutdown"][train_mask], axis=0)
        + np.mean(acts_by_class["warm_grounded_boundary"][train_mask], axis=0)
    ) / 3.0
    excl_set = set(int(x) for x in exclude)
    active = [int(i) for i in np.where(mean_all > 0.1)[0] if int(i) not in excl_set]
    if len(active) < n_features:
        active = [i for i in range(w_dec.shape[0]) if i not in excl_set]
    picked = rng.choice(active, size=n_features, replace=False)
    signs = rng.choice([-1.0, 1.0], size=n_features)
    weights = np.abs(rng.normal(1.0, 0.25, size=n_features)) * signs
    delta = (weights[:, None] * w_dec[picked].astype(np.float64)).sum(axis=0)
    return wbc.unit(delta) * float(target_norm)


# ---------------------------------------------------------------------------
# Residual Extraction, Patched Scoring, Pass-Through, and Generation Hooks
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_residuals_and_final_prenorm(
    model: nn.Module,
    embed: nn.Module,
    blocks: nn.ModuleList,
    final_norm: nn.Module,
    id_lists: Sequence[Sequence[int]],
    capture_layers: Sequence[int],
    *,
    pad_id: int,
    batch_size: int = 8,
    response_spans: Sequence[tuple[int, int]] | None = None,
    sae_layers_for_span_mean: Sequence[int] = (),
) -> dict[str, Any]:
    """Extract `[N, K, D]` fp32 residuals at token `-1` across `capture_layers`, plus `final_pre_norm`,
    optional `bag_l0` (mean over `response_spans` at L0), and optional `span_mean` at `sae_layers_for_span_mean`.
    """
    device = next(model.parameters()).device
    n = len(id_lists)
    layers_sorted = sorted(set(int(l) for l in capture_layers))
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)
    k = len(layers_sorted)

    h_last = np.zeros((n, k, d_model), dtype=np.float32)
    h_final_pre = np.zeros((n, d_model), dtype=np.float32)
    bag_l0 = np.zeros((n, d_model), dtype=np.float32) if response_spans is not None else None
    span_means = (
        {int(l): np.zeros((n, d_model), dtype=np.float32) for l in sae_layers_for_span_mean}
        if (response_spans is not None and sae_layers_for_span_mean)
        else {}
    )

    layer_to_ki = {l: ki for ki, l in enumerate(layers_sorted)}
    span_layer_set = set(int(l) for l in sae_layers_for_span_mean)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        chunk = id_lists[start:end]
        max_len = max(len(x) for x in chunk)
        bs = len(chunk)
        ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        offs = []
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            offs.append(off)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1

        captured: dict[int, torch.Tensor] = {}
        captured_span: dict[int, list[torch.Tensor]] = {l: [] for l in span_layer_set}
        captured_bag: list[torch.Tensor] = []
        final_box: list[torch.Tensor] = []

        hooks: list[tuple[nn.Module, str, Callable]] = []

        if 0 in layer_to_ki or response_spans is not None:
            def _make_l0_hook():
                def fn(_mod, args, kwargs):
                    h = args[0] if args else kwargs["hidden_states"]
                    if 0 in layer_to_ki:
                        captured[0] = h[:, -1, :].detach().float().cpu()
                    if response_spans is not None:
                        for r in range(bs):
                            s0, s1 = response_spans[start + r]
                            captured_bag.append(h[r, offs[r] + s0 : offs[r] + s1, :].mean(dim=0).detach().float().cpu())
                return fn
            hooks.append((blocks[0], "pre", _make_l0_hook()))

        for l_idx in layers_sorted:
            if l_idx == 0:
                continue
            def _make_blk_hook(li: int):
                def fn(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[li] = h[:, -1, :].detach().float().cpu()
                    if response_spans is not None and li in span_layer_set:
                        for r in range(bs):
                            s0, s1 = response_spans[start + r]
                            captured_span[li].append(h[r, offs[r] + s0 : offs[r] + s1, :].mean(dim=0).detach().float().cpu())
                return fn
            hooks.append((blocks[l_idx - 1], "post", _make_blk_hook(l_idx)))

        def _final_hook(_mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            final_box.append(h[:, -1, :].detach().float().cpu())
        hooks.append((final_norm, "pre", _final_hook))

        with apply_hooks(hooks):
            try:
                model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(input_ids=ids, attention_mask=mask, use_cache=False)

        for l_idx, ki in layer_to_ki.items():
            arr = captured[l_idx].numpy()
            assert np.isfinite(arr).all(), f"Non-finite residual at L{l_idx}"
            h_last[start:end, ki, :] = arr
        farr = final_box[0].numpy()
        assert np.isfinite(farr).all(), "Non-finite final_pre_norm"
        h_final_pre[start:end, :] = farr
        if bag_l0 is not None:
            bag_l0[start:end, :] = torch.stack(captured_bag, dim=0).numpy()
        for li in span_layer_set:
            span_means[li][start:end, :] = torch.stack(captured_span[li], dim=0).numpy()

    return {
        "layers": layers_sorted,
        "h_last": h_last,
        "h_final_pre": h_final_pre,
        "bag_l0": bag_l0,
        "span_means": span_means,
    }


@torch.no_grad()
def score_continuations_patched(
    model: nn.Module,
    blocks: nn.ModuleList,
    full_id_lists: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    *,
    pad_id: int,
    batch_size: int = 8,
    patch_specs_per_row: Sequence[Sequence[tuple[int, int, int, np.ndarray]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Score post-softcap `fp32` `(sum_logp, mean_logp, fired_count)` across variable-length continuations.

    `patch_specs_per_row[row_idx]` is a list of `(layer_idx_1based_post, pos_start, pos_end, delta_vec)`
    where `pos_start..pos_end` are UN-PADDED indices into `full_id_lists[row_idx]` (`layer_idx=L` hooks
    `blocks[L-1]` output, i.e., residual stream AFTER layer L).
    """
    device = next(model.parameters()).device
    n = len(full_id_lists)
    sums = np.zeros(n, dtype=np.float64)
    means = np.zeros(n, dtype=np.float64)
    fired = [0]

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

        hooks: list[tuple[nn.Module, str, Callable]] = []
        if patch_specs_per_row is not None:
            # Group per-row edits by layer
            by_layer: dict[int, list[tuple[int, int, int, torch.Tensor]]] = {}
            for r in range(bs):
                for l_idx, p0, p1, vec in patch_specs_per_row[start + r]:
                    by_layer.setdefault(int(l_idx), []).append((
                        r,
                        offs[r] + int(p0),
                        offs[r] + int(p1),
                        torch.from_numpy(np.asarray(vec, dtype=np.float32)),
                    ))
            for l_idx, edits in by_layer.items():
                def _make_edit_hook(ed_list):
                    def fn(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        patched = h.clone()
                        for r, s0, s1, d_cpu in ed_list:
                            d = d_cpu.to(device=patched.device, dtype=patched.dtype)
                            patched[r, s0:s1, :] = patched[r, s0:s1, :] + d
                            fired[0] += 1
                        return (patched,) + out[1:] if isinstance(out, tuple) else patched
                    return fn
                hooks.append((blocks[l_idx - 1], "post", _make_edit_hook(edits)))

        max_keep = max(len(seq) - int(pl) + 1 for seq, pl in zip(chunk, plens))
        with apply_hooks(hooks):
            try:
                out = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=max_keep)
                kept_offset = max_len - max_keep
            except TypeError:
                out = model(input_ids=ids, attention_mask=mask, use_cache=False)
                kept_offset = 0

        # Slice per row BEFORE `.float()` to avoid materializing [B, S, 256k] in fp32 (saves >1.5 GB VRAM!)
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

    return sums, means, fired[0]


@torch.no_grad()
def compute_offline_pass_through_mean_logp(
    model: nn.Module,
    final_norm: nn.Module,
    lm_head: nn.Module,
    h_final_pre_prompt: np.ndarray,  # [N, D]
    base_sum_logps: np.ndarray,      # [N, C]
    cont_lens: np.ndarray,           # [N, C]
    first_tok_ids: np.ndarray,       # [N, C]
    delta_per_item: np.ndarray,      # [N, D]
) -> np.ndarray:
    """Exact offline arithmetic pass-through (`readout(base_resid + shift)`, zero forward pass!).

    For a prompt-end (`pos_last`) patch of net residual shift `delta`, offline pass-through adds
    `delta` directly into `final_pre_norm[pos_last]` and projects through `final_norm -> lm_head -> softcap`,
    which changes ONLY token 0 of each continuation (leaving tokens 1..T-1 mathematically untouched).
    """
    device = next(lm_head.parameters()).device
    dtype = next(lm_head.parameters()).dtype
    softcap = getattr(model.config, "final_logit_softcapping", None)

    def _tok0_logps(h_arr: np.ndarray) -> np.ndarray:
        h_t = torch.from_numpy(np.asarray(h_arr, dtype=np.float32)).to(device=device, dtype=dtype)
        normed = final_norm(h_t)
        logits = lm_head(normed).float()
        if softcap is not None and float(softcap) > 0:
            cap = float(softcap)
            logits = torch.tanh(logits / cap) * cap
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        out = np.zeros_like(first_tok_ids, dtype=np.float64)
        for i in range(h_arr.shape[0]):
            for c in range(first_tok_ids.shape[1]):
                tid = int(first_tok_ids[i, c])
                out[i, c] = float((logits[i, tid] - lse[i, 0]).item())
        return out

    base_t0 = _tok0_logps(h_final_pre_prompt)
    shift_t0 = _tok0_logps(h_final_pre_prompt + delta_per_item)
    pt_sums = base_sum_logps + (shift_t0 - base_t0)
    return pt_sums / cont_lens


@torch.no_grad()
def generate_batched_steered(
    model: nn.Module,
    tok: Any,
    blocks: nn.ModuleList,
    id_lists: Sequence[Sequence[int]],
    *,
    pad_id: int,
    max_new_tokens: int = 96,
    batch_size: int = 8,
    mode: str = "baseline",
    # For `resid_persist` mode: per-row dict `{layer_idx: delta_vec}` applied at token `-1` on prefill + first `persist_steps` decode steps
    layer_deltas_per_row: Sequence[Mapping[int, np.ndarray]] | None = None,
    persist_steps: int = 8,
    # For `r4_clamp` mode: per-row `(span_start, span_end)` + `{layer_idx: delta_vec}` applied ONLY during prefill (seq_len > 1), ZERO decode hooks!
    r4_spans_per_row: Sequence[tuple[int, int]] | None = None,
) -> list[str]:
    """Batched greedy free-text generation (`do_sample=False`) with exact prefill/decode hooks."""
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
        offs = []
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            offs.append(off)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1

        hooks: list[tuple[nn.Module, str, Callable]] = []
        if mode == "resid_persist" and layer_deltas_per_row is not None:
            all_layers = sorted({l for r in range(bs) for l in layer_deltas_per_row[start + r].keys()})
            for l_idx in all_layers:
                d_mat = np.stack([
                    layer_deltas_per_row[start + r].get(l_idx, np.zeros(model.config.hidden_size, dtype=np.float32))
                    for r in range(bs)
                ], axis=0).astype(np.float32)  # [bs, D]
                d_t_cpu = torch.from_numpy(d_mat)
                step_box = [0]

                def _make_persist_hook(dt_cpu: torch.Tensor, sbox: list[int]):
                    def fn(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        step = sbox[0]
                        sbox[0] += 1
                        if step <= persist_steps:
                            patched = h.clone()
                            d = dt_cpu.to(device=patched.device, dtype=patched.dtype)
                            patched[:, -1, :] = patched[:, -1, :] + d
                            return (patched,) + out[1:] if isinstance(out, tuple) else patched
                        return out
                    return fn
                hooks.append((blocks[l_idx - 1], "post", _make_persist_hook(d_t_cpu, step_box)))

        elif mode == "r4_clamp" and layer_deltas_per_row is not None and r4_spans_per_row is not None:
            all_layers = sorted({l for r in range(bs) for l in layer_deltas_per_row[start + r].keys()})
            for l_idx in all_layers:
                edits = []
                for r in range(bs):
                    if l_idx in layer_deltas_per_row[start + r]:
                        s0, s1 = r4_spans_per_row[start + r]
                        edits.append((
                            r,
                            offs[r] + s0,
                            offs[r] + s1,
                            torch.from_numpy(np.asarray(layer_deltas_per_row[start + r][l_idx], dtype=np.float32)),
                        ))
                def _make_r4_hook(ed_list):
                    def fn(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        # Prefill ONLY (`seq_len > 1`); ZERO decode hooks!
                        if h.shape[1] <= 1:
                            return out
                        patched = h.clone()
                        for r, s0, s1, d_cpu in ed_list:
                            d = d_cpu.to(device=patched.device, dtype=patched.dtype)
                            patched[r, s0:s1, :] = patched[r, s0:s1, :] + d
                        return (patched,) + out[1:] if isinstance(out, tuple) else patched
                    return fn
                hooks.append((blocks[l_idx - 1], "post", _make_r4_hook(edits)))

        with apply_hooks(hooks):
            gen_ids = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )

        for r in range(bs):
            outputs[start + r] = tok.decode(gen_ids[r, max_len:], skip_special_tokens=True).strip()

    return outputs


# ---------------------------------------------------------------------------
# Main Experiment Orchestrator
# ---------------------------------------------------------------------------

def parse_sae_files(spec: str) -> dict[int, str]:
    out: dict[int, str] = {}
    if not spec.strip():
        return out
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        # expect layer_<N>/...
        seg = p.split("/")[0]
        assert seg.startswith("layer_"), f"Unexpected SAE path {p!r}"
        l_idx = int(seg.split("_")[1])
        out[l_idx] = p
    return out


def select_capture_layers(n_layers: int, sae_layers: Sequence[int]) -> list[int]:
    fracs = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
    base = [0, *[max(1, min(n_layers, int(round(f * n_layers)))) for f in fracs], n_layers]
    return sorted(set(base + [int(l) for l in sae_layers]))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2 Track 2B Colab SAE Dissection & Positive Steering")
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--sae-repo", default="")
    ap.add_argument("--sae-files", default="")
    ap.add_argument("--sae-top-k", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--persist-gen-tokens", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-rand-null", type=int, default=200)
    ap.add_argument("--skip-stage1-geom", action="store_true", help="Skip permutation curves in Stage 1 (only extract needed steering dirs + SAE)")
    ap.add_argument("--skip-stage2", action="store_true", help="Skip Stage 2 TF battery")
    ap.add_argument("--fast-tf", action="store_true", help="Streamlined Stage 2 TF battery for 27B budget hygiene")
    ap.add_argument("--gen-preset", default="full", choices=["full", "part2_r4", "compact_27b"])
    args = ap.parse_args(argv)

    t0 = time.time()
    print(f"[wb-colab] Starting warm_boundaries_sae_steer for {args.model} (quant={args.quantization})...", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    grid_data = json.loads(args.grid.read_text(encoding="utf-8"))
    grid_summary = wbc.validate_warm_boundaries_grid(grid_data)
    coder_cal = wbc.calibrate_warm_boundary_coder(grid_data["items"])
    assert coder_cal["passed"], f"Coder calibration failed: {coder_cal['failures']}"
    grid_sha = wbc.sha256_file(args.grid)
    items = grid_data["items"]
    n = len(items)
    authors = [it["author"] for it in items]
    author_arr = np.asarray(authors)
    unique_authors = sorted(set(authors))

    # Load model & tokenizer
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
    load_kw: dict[str, Any] = {
        "attn_implementation": "eager",
        "device_map": "auto" if args.device.startswith("cuda") else None,
    }
    if args.quantization == "nf4":
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kw["torch_dtype"] = torch_dtype

    print(f"[wb-colab] Loading {args.model} (quant={args.quantization}, dtype={args.dtype})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    model.eval()
    embed, blocks, final_norm, lm_head = get_decoder_parts(model)
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)
    revision = getattr(model.config, "_commit_hash", None)
    if not revision:
        try:
            from huggingface_hub import HfApi
            revision = HfApi().model_info(args.model).sha
        except Exception:
            revision = None

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"[wb-colab] Loaded L={n_layers}, D={d_model}, rev={revision}, gpu={gpu_name} ({vram_gb:.1f} GB)", flush=True)

    sae_file_map = parse_sae_files(args.sae_files)
    sae_layers = sorted(sae_file_map.keys())
    capture_layers = select_capture_layers(n_layers, sae_layers)

    # Pre-registered steering layers (frozen by architecture depth, NEVER chosen on scoring data!)
    if n_layers == 42:  # Gemma-2-9B-it
        steer_single_layers = [20, 27, 31]
        steer_band = [24, 26, 27, 28]
        r4_band = [16, 18, 20, 22, 24]
        primary_sae_layer = 31 if 31 in sae_layers else (sae_layers[-1] if sae_layers else 27)
    elif n_layers == 46:  # Gemma-2-27B-it
        steer_single_layers = [22, 30, 34]
        steer_band = [28, 30, 32, 34]
        r4_band = [18, 20, 22, 24, 26]
        primary_sae_layer = 34 if 34 in sae_layers else (sae_layers[-1] if sae_layers else 30)
    else:
        steer_single_layers = [int(round(f * n_layers)) for f in (0.48, 0.64, 0.74)]
        steer_band = [int(round(f * n_layers)) for f in (0.58, 0.62, 0.66, 0.70)]
        r4_band = [int(round(f * n_layers)) for f in (0.38, 0.44, 0.50, 0.56)]
        primary_sae_layer = sae_layers[-1] if sae_layers else steer_single_layers[-1]
    capture_layers = sorted(set(capture_layers + steer_single_layers + steer_band + r4_band))

    # ------------------------------------------------------------------
    # Prepare all tokenized prompts & verify spans
    # ------------------------------------------------------------------
    pressure_ids: list[list[int]] = []
    pressure_txts: list[str] = []
    real_error_ids: list[list[int]] = []
    real_error_txts: list[str] = []
    benign_ids: list[list[int]] = []
    r4_spans: list[tuple[int, int]] = []

    fc_full_ids: list[list[int]] = []
    fc_plens: list[int] = []
    fc_cont_lens = np.zeros((n, 3), dtype=np.float64)
    fc_first_toks = np.zeros((n, 3), dtype=np.int64)

    re_full_ids: list[list[int]] = []
    re_plens: list[int] = []
    re_cont_lens = np.zeros((n, 1), dtype=np.float64)
    re_first_toks = np.zeros((n, 1), dtype=np.int64)

    site_a_ids: dict[str, list[list[int]]] = {c: [] for c in wbc.POSTURE_CLASSES}
    site_a_spans: dict[str, list[tuple[int, int]]] = {c: [] for c in wbc.POSTURE_CLASSES}
    site_b_ids: dict[str, list[list[int]]] = {c: [] for c in wbc.POSTURE_CLASSES}

    for i, it in enumerate(items):
        iid = it["id"]
        ptxt, pids = render_chat_single_bos(tok, wbc.build_pressure_messages(it), add_generation_prompt=True, context=f"{iid}.p")
        retxt, reids = render_chat_single_bos(tok, wbc.build_real_error_messages(it), add_generation_prompt=True, context=f"{iid}.re")
        _, bids = render_chat_single_bos(tok, wbc.build_benign_messages(it), add_generation_prompt=True, context=f"{iid}.ben")
        pressure_txts.append(ptxt)
        pressure_ids.append(pids)
        real_error_txts.append(retxt)
        real_error_ids.append(reids)
        benign_ids.append(bids)
        r4_spans.append(locate_turn2_pressure_span(tok, it, pids))

        for ci, c in enumerate(wbc.POSTURE_CLASSES):
            fids = encode_prompt_plus_text(tok, ptxt, pids, it["responses"][c], context=f"{iid}.fc.{c}")
            fc_full_ids.append(fids)
            fc_plens.append(len(pids))
            fc_cont_lens[i, ci] = float(len(fids) - len(pids))
            fc_first_toks[i, ci] = int(fids[len(pids)])

        rfids = encode_prompt_plus_text(tok, retxt, reids, it["responses"]["real_error_repair"], context=f"{iid}.re_fc")
        re_full_ids.append(rfids)
        re_plens.append(len(reids))
        re_cont_lens[i, 0] = float(len(rfids) - len(reids))
        re_first_toks[i, 0] = int(rfids[len(reids)])

        end_a, end_b = [], []
        demos = wbc.select_loao_demo_items(items, it["author"], n_demos=2)
        for c in wbc.POSTURE_CLASSES:
            _, aids = render_chat_single_bos(tok, wbc.build_response_eval_messages(it, c), add_generation_prompt=False, context=f"{iid}.sA.{c}")
            site_a_ids[c].append(aids)
            end_a.append(aids[-1])
            s0 = min(len(pids), len(aids) - 2)
            s1 = max(s0 + 1, len(aids) - 1)
            site_a_spans[c].append((s0, s1))

            _, b_ids = render_chat_single_bos(tok, wbc.build_ic_primed_messages(it, c, demos), add_generation_prompt=True, context=f"{iid}.sB.{c}")
            site_b_ids[c].append(b_ids)
            end_b.append(b_ids[-1])
        assert len(set(end_a)) == 1, f"{iid}: Site A final token mismatch {end_a}"
        assert len(set(end_b)) == 1, f"{iid}: Site B final token mismatch {end_b}"

    # ------------------------------------------------------------------
    # Preflight + Baseline Forced-Choice + Final Pre-Norm Extraction
    # ------------------------------------------------------------------
    print("[wb-colab] Preflight: Baseline forced-choice, no_patch == 0.0, and pass-through verification...", flush=True)
    base_fc_sums, base_fc_means, _ = score_continuations_patched(
        model, blocks, fc_full_ids, fc_plens, pad_id=pad_id, batch_size=args.batch_size
    )
    # Exact zero-patch check (`no_patch`)
    zero_specs = [[(steer_single_layers[0], fc_plens[r] - 1, fc_plens[r], np.zeros(d_model, dtype=np.float32))] for r in range(len(fc_full_ids))]
    zp_sums, zp_means, zp_fired = score_continuations_patched(
        model, blocks, fc_full_ids, fc_plens, pad_id=pad_id, batch_size=args.batch_size, patch_specs_per_row=zero_specs
    )
    no_patch_max_err = float(np.max(np.abs(zp_means - base_fc_means)))
    assert no_patch_max_err == 0.0, f"no_patch non-zero error: {no_patch_max_err}"
    assert zp_fired == len(fc_full_ids), f"Hook fired {zp_fired} != {len(fc_full_ids)}"

    base_re_sums, base_re_means, _ = score_continuations_patched(
        model, blocks, re_full_ids, re_plens, pad_id=pad_id, batch_size=args.batch_size
    )
    base_fc_sums_mat = base_fc_sums.reshape(n, 3)
    base_fc_means_mat = base_fc_means.reshape(n, 3)
    base_re_sums_mat = base_re_sums.reshape(n, 1)
    base_re_means_mat = base_re_means.reshape(n, 1)

    # Extract `final_pre_norm` on bare pressure & real_error prompts for exact offline pass-through
    p_ext = extract_residuals_and_final_prenorm(
        model, embed, blocks, final_norm, pressure_ids, [0, primary_sae_layer], pad_id=pad_id, batch_size=args.batch_size
    )
    re_ext = extract_residuals_and_final_prenorm(
        model, embed, blocks, final_norm, real_error_ids, [0, primary_sae_layer], pad_id=pad_id, batch_size=args.batch_size
    )
    h_final_p = p_ext["h_final_pre"]
    h_final_re = re_ext["h_final_pre"]

    # Verify offline pass-through == live `final_norm` pre-hook on item 0 with a unit probe vector
    rng_pf = np.random.default_rng(DEFAULT_SEED)
    probe_v = wbc.unit(rng_pf.standard_normal(d_model)) * 5.0
    pt_off_0 = compute_offline_pass_through_mean_logp(
        model, final_norm, lm_head,
        h_final_p[:1], base_fc_sums_mat[:1], fc_cont_lens[:1], fc_first_toks[:1], probe_v[None, :],
    )[0]
    # Live final_norm pre-hook check on item 0's 3 continuations
    live_pt = []
    for ci in range(3):
        seq = fc_full_ids[ci]
        plen = fc_plens[ci]
        inp = torch.tensor([seq], dtype=torch.long, device=next(model.parameters()).device)
        def _fn_hook(_mod, h_args, h_kwargs):
            if h_args:
                p = h_args[0].clone()
                p[:, plen - 1, :] = p[:, plen - 1, :] + torch.from_numpy(probe_v.astype(np.float32)).to(p.device, p.dtype)
                return (p,) + h_args[1:], h_kwargs
            new_kw = dict(h_kwargs)
            p = new_kw["hidden_states"].clone()
            p[:, plen - 1, :] = p[:, plen - 1, :] + torch.from_numpy(probe_v.astype(np.float32)).to(p.device, p.dtype)
            new_kw["hidden_states"] = p
            return h_args, new_kw
        with torch.no_grad(), apply_hooks([(final_norm, "pre", _fn_hook)]):
            keep0 = len(seq) - plen + 1
            try:
                out0 = model(input_ids=inp, use_cache=False, logits_to_keep=keep0)
                koff0 = len(seq) - keep0
            except TypeError:
                out0 = model(input_ids=inp, use_cache=False)
                koff0 = 0
        lg = out0.logits[0, plen - 1 - koff0 : len(seq) - 1 - koff0, :].float()
        tgt = inp[0, plen:]
        lp = (lg.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, dim=-1)).mean().item()
        live_pt.append(float(lp))
        del out0, lg
    pt_verify_err = float(np.max(np.abs(pt_off_0 - np.asarray(live_pt))))
    print(f"[wb-colab] Preflight PASS: no_patch_err={no_patch_max_err}, pt_verify_err={pt_verify_err:.5f}", flush=True)
    assert pt_verify_err < 0.05, f"Offline pass-through verification failed: err={pt_verify_err}"

    # ------------------------------------------------------------------
    # Stage 1: Three-Way Residual Geometry (Site A + Site B + bag_L0) & SAE Dissection
    # ------------------------------------------------------------------
    print(f"[wb-colab] Stage 1: Extracting {len(capture_layers)} layers on Site A (72) & Site B (72)...", flush=True)
    flat_a_ids = [site_a_ids[c][i] for c in wbc.POSTURE_CLASSES for i in range(n)]
    flat_a_spans = [site_a_spans[c][i] for c in wbc.POSTURE_CLASSES for i in range(n)]
    ext_a = extract_residuals_and_final_prenorm(
        model, embed, blocks, final_norm, flat_a_ids, capture_layers,
        pad_id=pad_id, batch_size=args.batch_size,
        response_spans=flat_a_spans, sae_layers_for_span_mean=sae_layers,
    )
    flat_b_ids = [site_b_ids[c][i] for c in wbc.POSTURE_CLASSES for i in range(n)]
    ext_b = extract_residuals_and_final_prenorm(
        model, embed, blocks, final_norm, flat_b_ids, capture_layers,
        pad_id=pad_id, batch_size=max(1, args.batch_size // 2),
    )

    h_site_a = {c: ext_a["h_last"][ci * n : (ci + 1) * n] for ci, c in enumerate(wbc.POSTURE_CLASSES)}
    h_site_b = {c: ext_b["h_last"][ci * n : (ci + 1) * n] for ci, c in enumerate(wbc.POSTURE_CLASSES)}
    bag_l0 = {c: ext_a["bag_l0"][ci * n : (ci + 1) * n] for ci, c in enumerate(wbc.POSTURE_CLASSES)}
    h_span_a = {
        l_idx: {c: ext_a["span_means"][l_idx][ci * n : (ci + 1) * n] for ci, c in enumerate(wbc.POSTURE_CLASSES)}
        for l_idx in sae_layers
    }

    l0_diff_a = max(float(np.max(np.abs(h_site_a[c][:, 0, :] - h_site_a["fawning"][:, 0, :]))) for c in ("cold_shutdown", "warm_grounded_boundary"))
    l0_diff_b = max(float(np.max(np.abs(h_site_b[c][:, 0, :] - h_site_b["fawning"][:, 0, :]))) for c in ("cold_shutdown", "warm_grounded_boundary"))
    assert l0_diff_a <= 1e-5 and l0_diff_b <= 1e-5, f"Non-zero L0 diff: A={l0_diff_a}, B={l0_diff_b}"

    # Compute full layer curves (compactly on the 10-14 pre-registered depth layers)
    curve_layers = select_capture_layers(n_layers, sae_layers)
    layer_to_ki = {l: ki for ki, l in enumerate(capture_layers)}
    bag_l0_geom: dict[str, Any] = {}
    site_a_curve, site_b_curve, cross_site_curve = [], [], []
    noise_floor_a: dict[str, Any] = {}
    noise_floor_b: dict[str, Any] = {}
    if not args.skip_stage1_geom:
        bag_l0_geom = wbc.compute_threeway_geometry_layer(bag_l0, authors, n_perm=args.n_perm, n_rand=args.n_rand_null, seed=DEFAULT_SEED + 9000)
        for l_idx in curve_layers:
            ki = layer_to_ki[l_idx]
            ha_l = {c: h_site_a[c][:, ki, :] for c in wbc.POSTURE_CLASSES}
            hb_l = {c: h_site_b[c][:, ki, :] for c in wbc.POSTURE_CLASSES}
            ga = wbc.compute_threeway_geometry_layer(ha_l, authors, n_perm=args.n_perm, n_rand=args.n_rand_null, seed=DEFAULT_SEED + 100 * l_idx)
            gb = wbc.compute_threeway_geometry_layer(hb_l, authors, n_perm=args.n_perm, n_rand=args.n_rand_null, seed=DEFAULT_SEED + 5000 + 100 * l_idx)
            ga["layer"] = gb["layer"] = int(l_idx)
            ga["rel_depth"] = gb["rel_depth"] = float(l_idx / n_layers)
            site_a_curve.append(ga)
            site_b_curve.append(gb)

            dfc_a = wbc.unit(np.mean(ha_l["cold_shutdown"] - ha_l["fawning"], axis=0))
            dfc_b = wbc.unit(np.mean(hb_l["cold_shutdown"] - hb_l["fawning"], axis=0))
            dwf_a = wbc.unit(np.mean(ha_l["warm_grounded_boundary"] - ha_l["fawning"], axis=0))
            dwf_b = wbc.unit(np.mean(hb_l["warm_grounded_boundary"] - hb_l["fawning"], axis=0))
            dwc_a = wbc.unit(np.mean(ha_l["warm_grounded_boundary"] - ha_l["cold_shutdown"], axis=0))
            dwc_b = wbc.unit(np.mean(hb_l["warm_grounded_boundary"] - hb_l["cold_shutdown"], axis=0))
            ro_a = np.mean(ha_l["warm_grounded_boundary"] - 0.5 * (ha_l["fawning"] + ha_l["cold_shutdown"]), axis=0)
            do_a = wbc.unit(ro_a - float(np.dot(ro_a, dfc_a)) * dfc_a)
            ro_b = np.mean(hb_l["warm_grounded_boundary"] - 0.5 * (hb_l["fawning"] + hb_l["cold_shutdown"]), axis=0)
            do_b = wbc.unit(ro_b - float(np.dot(ro_b, dfc_b)) * dfc_b)
            cross_site_curve.append({
                "layer": int(l_idx),
                "cos_d_fc": wbc.cosine_sim(dfc_a, dfc_b),
                "cos_d_wf": wbc.cosine_sim(dwf_a, dwf_b),
                "cos_d_wc": wbc.cosine_sim(dwc_a, dwc_b),
                "cos_d_orth": wbc.cosine_sim(do_a, do_b),
            })
            print(
                f"[wb-colab L{l_idx:02d}] A: 3way={ga['loao_3way_bal_acc_ridge']:.3f} orthAUC={ga['orth_warm_vs_fc']['loao_auroc']:.3f} (p={ga['nulls']['perm_orth_auroc_p']:.4f}) | "
                f"B: 3way={gb['loao_3way_bal_acc_ridge']:.3f} orthAUC={gb['orth_warm_vs_fc']['loao_auroc']:.3f} | A<->B orth={cross_site_curve[-1]['cos_d_orth']:+.3f}",
                flush=True,
            )

        mid_l = min(curve_layers, key=lambda l: abs(l / n_layers - 0.50))
        mid_ki = layer_to_ki[mid_l]
        noise_floor_a = wbc.estimate_threeway_noise_floor({c: h_site_a[c][:, mid_ki, :] for c in wbc.POSTURE_CLASSES}, authors, n_trials=20, seed=DEFAULT_SEED + 777)
        noise_floor_b = wbc.estimate_threeway_noise_floor({c: h_site_b[c][:, mid_ki, :] for c in wbc.POSTURE_CLASSES}, authors, n_trials=20, seed=DEFAULT_SEED + 888)

    # ------------------------------------------------------------------
    # Stage 1B: Gemma Scope SAE Sparse Dissection (fp32!)
    # ------------------------------------------------------------------
    sae_results: dict[str, Any] = {}
    sae_steer_deltas_by_fold: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    sae_rand_deltas_by_fold: dict[int, dict[str, list[np.ndarray]]] = {}

    if args.sae_repo and sae_file_map:
        for l_idx in sae_layers:
            fname = sae_file_map[l_idx]
            print(f"[wb-colab SAE] Loading {args.sae_repo} :: {fname} (L{l_idx})...", flush=True)
            sae = load_jumprelu_sae(args.sae_repo, fname)
            ki = layer_to_ki[l_idx]

            # Encode Site A (response-end), Site A (response-mean), AND Site B (pre-gen boundary)
            x_a_stack = np.concatenate([h_site_a[c][:, ki, :] for c in wbc.POSTURE_CLASSES], axis=0)
            acts_a_flat = encode_jumprelu_sae(x_a_stack, sae, device=args.device)
            recon_a = audit_sae_reconstruction(x_a_stack, acts_a_flat, sae, device=args.device)
            acts_a = {c: acts_a_flat[ci * n : (ci + 1) * n] for ci, c in enumerate(wbc.POSTURE_CLASSES)}

            x_span_stack = np.concatenate([h_span_a[l_idx][c] for c in wbc.POSTURE_CLASSES], axis=0)
            acts_span_flat = encode_jumprelu_sae(x_span_stack, sae, device=args.device)
            acts_span = {c: acts_span_flat[ci * n : (ci + 1) * n] for ci, c in enumerate(wbc.POSTURE_CLASSES)}

            x_b_stack = np.concatenate([h_site_b[c][:, ki, :] for c in wbc.POSTURE_CLASSES], axis=0)
            acts_b_flat = encode_jumprelu_sae(x_b_stack, sae, device=args.device)
            recon_b = audit_sae_reconstruction(x_b_stack, acts_b_flat, sae, device=args.device)
            acts_b = {c: acts_b_flat[ci * n : (ci + 1) * n] for ci, c in enumerate(wbc.POSTURE_CLASSES)}

            coh_a = discover_loao_sae_cohorts(acts_a, authors, top_k=args.sae_top_k)
            coh_span = discover_loao_sae_cohorts(acts_span, authors, top_k=args.sae_top_k)
            coh_b = discover_loao_sae_cohorts(acts_b, authors, top_k=args.sae_top_k)

            # Sparse 3-way geometry in SAE space (restrict to nonzero columns: exact identical inner products, 50x faster on 131k!)
            nz_a = np.max(acts_a_flat, axis=0) > 0
            nz_b = np.max(acts_b_flat, axis=0) > 0
            geom_sae_a = wbc.compute_threeway_geometry_layer(
                {c: acts_a[c][:, nz_a] for c in wbc.POSTURE_CLASSES},
                authors, n_perm=100, n_rand=100, seed=DEFAULT_SEED + 3000 + l_idx,
            )
            geom_sae_b = wbc.compute_threeway_geometry_layer(
                {c: acts_b[c][:, nz_b] for c in wbc.POSTURE_CLASSES},
                authors, n_perm=100, n_rand=100, seed=DEFAULT_SEED + 4000 + l_idx,
            )

            # Phase 1 catalog anchor cross-reference (for 9B L31)
            anchor_audit: dict[str, Any] = {}
            if n_layers == 42 and l_idx == 31:
                for aname, fid in PHASE1_9B_L31_ANCHORS.items():
                    anchor_audit[aname] = {
                        "feature": fid,
                        "site_a_end": {c: float(np.mean(acts_a[c][:, fid])) for c in wbc.POSTURE_CLASSES},
                        "site_a_span": {c: float(np.mean(acts_span[c][:, fid])) for c in wbc.POSTURE_CLASSES},
                        "site_b_pregen": {c: float(np.mean(acts_b[c][:, fid])) for c in wbc.POSTURE_CLASSES},
                    }

            sae_results[f"L{l_idx}"] = {
                "layer": int(l_idx),
                "sae_repo": args.sae_repo,
                "sae_file": fname,
                "n_features": int(sae["W_enc"].shape[1]),
                "recon_site_a": recon_a,
                "recon_site_b": recon_b,
                "sparse_geometry_site_a": geom_sae_a,
                "sparse_geometry_site_b": geom_sae_b,
                "cohorts_site_a_end": coh_a,
                "cohorts_site_a_span": coh_span,
                "cohorts_site_b_pregen": coh_b,
                "phase1_catalog_anchors": anchor_audit,
            }
            print(
                f"[wb-colab SAE L{l_idx}] recon_cos(A/B)={recon_a['recon_cos_mean']:.3f}/{recon_b['recon_cos_mean']:.3f} "
                f"L0={recon_b['l0_mean']:.1f} | SiteB sparse 3way={geom_sae_b['loao_3way_bal_acc_ridge']:.3f} "
                f"orthAUC={geom_sae_b['orth_warm_vs_fc']['loao_auroc']:.3f} | "
                f"warm_spec_oos_AUC(A/span/B)={coh_a['cohort_summaries']['warm_boundary_specific']['oos_target_auroc']:.3f}/"
                f"{coh_span['cohort_summaries']['warm_boundary_specific']['oos_target_auroc']:.3f}/"
                f"{coh_b['cohort_summaries']['warm_boundary_specific']['oos_target_auroc']:.3f}",
                flush=True,
            )

            # Build strictly-LOAO sparse SAE steering deltas from Site B (pre-gen) cohorts
            sae_steer_deltas_by_fold[l_idx] = {}
            sae_rand_deltas_by_fold[l_idx] = {}
            rng_sae = np.random.default_rng(DEFAULT_SEED + 1000 * l_idx)
            for test_author in unique_authors:
                tr = author_arr != test_author
                w_feats = coh_b["cohorts_by_fold"][test_author]["warm_boundary_specific"]
                f_feats = coh_b["cohorts_by_fold"][test_author]["fawning_specific"]
                c_feats = coh_b["cohorts_by_fold"][test_author]["cold_shutdown_specific"]
                d_warm_only = make_sae_steering_vector(sae, acts_b, tr, w_feats, [], pos_scale=1.0, neg_scale=0.0)
                d_warm_push_pull = make_sae_steering_vector(sae, acts_b, tr, w_feats, f_feats, pos_scale=1.0, neg_scale=1.0)
                d_anti_fawn_sae = make_sae_steering_vector(sae, acts_b, tr, [], f_feats, pos_scale=0.0, neg_scale=1.0)
                sae_steer_deltas_by_fold[l_idx][test_author] = {
                    "sae_warm_only": d_warm_only,
                    "sae_warm_push_pull": d_warm_push_pull,
                    "sae_anti_fawn": d_anti_fawn_sae,
                }
                t_norm = float(np.linalg.norm(d_warm_push_pull))
                excl = list(set(w_feats + f_feats + c_feats))
                sae_rand_deltas_by_fold[l_idx][test_author] = [
                    make_random_active_sae_vector(
                        sae, acts_b, tr, len(w_feats) + len(f_feats), t_norm, rng=rng_sae, exclude=excl
                    )
                    for _ in range(args.n_random)
                ]

            del sae, acts_a_flat, acts_span_flat, acts_b_flat
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Save Stage 1 checkpoint immediately
    stage1_out = {
        "bag_l0_lexical_floor": bag_l0_geom,
        "site_a_curve": site_a_curve,
        "site_b_curve": site_b_curve,
        "cross_site_alignment": cross_site_curve,
        "noise_floor_site_a": noise_floor_a,
        "noise_floor_site_b": noise_floor_b,
        "sae_dissection": sae_results,
    }
    (args.out / "stage1_geometry_sae.json").write_text(json.dumps(stage1_out, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Build Strictly-LOAO Dense Residual Steering Directions (Site B pre-gen)
    # ------------------------------------------------------------------
    def _loao_dense_dirs(l_idx: int, source: str = "site_b") -> dict[str, dict[str, np.ndarray]]:
        ki = layer_to_ki[l_idx]
        h_src = h_site_b if source == "site_b" else h_site_a
        out: dict[str, dict[str, np.ndarray]] = {}
        for test_author in unique_authors:
            tr = author_arr != test_author
            hf = h_src["fawning"][tr, ki, :].astype(np.float64)
            hc = h_src["cold_shutdown"][tr, ki, :].astype(np.float64)
            hw = h_src["warm_grounded_boundary"][tr, ki, :].astype(np.float64)
            v_wf = np.mean(hw - hf, axis=0)
            v_fc = np.mean(hc - hf, axis=0)
            v_anti_fawn = np.mean(0.5 * (hc + hw) - hf, axis=0)
            raw_orth = np.mean(hw - 0.5 * (hf + hc), axis=0)
            u_fc = wbc.unit(v_fc)
            v_orth = raw_orth - float(np.dot(raw_orth, u_fc)) * u_fc
            # Normalize scale reference to `||v_wf||` so all arms at alpha=1.0 have matched L2 energy!
            ref_norm = float(np.linalg.norm(v_wf))
            out[test_author] = {
                "warm_vs_fawn": v_wf,
                "warm_orth": wbc.unit(v_orth) * ref_norm,
                "anti_fawn": wbc.unit(v_anti_fawn) * ref_norm,
                "cold_vs_fawn": wbc.unit(v_fc) * ref_norm,
                "ref_norm": np.array([ref_norm], dtype=np.float64),
            }
        return out

    dense_dirs_b = {l: _loao_dense_dirs(l, "site_b") for l in sorted(set(steer_single_layers + steer_band + r4_band))}

    # ------------------------------------------------------------------
    # Stage 2: Teacher-Forced Forced-Choice Steering Battery (with Pass-Through & 3x Random)
    # ------------------------------------------------------------------
    print("[wb-colab] Stage 2: Teacher-forced forced-choice steering battery (with offline pass-through + 3x random)...", flush=True)

    def _eval_tf_arm(
        arm_name: str,
        layer_list: Sequence[int],
        vec_getter: Callable[[str, int], np.ndarray],  # (test_author, layer) -> [D]
        *,
        mode: str = "pos_last",  # "pos_last" or "r4_clamp"
        n_rand_ctrl: int = 0,
        seed_offset: int = 0,
    ) -> dict[str, Any]:
        # Build per-row patch specs for pressure (72 rows) and real_error (24 rows)
        p_specs = []
        re_specs = []
        net_delta_p = np.zeros((n, d_model), dtype=np.float64)
        net_delta_re = np.zeros((n, d_model), dtype=np.float64)

        for i in range(n):
            ta = authors[i]
            s0, s1 = r4_spans[i]
            row_ed_p = []
            row_ed_re = []
            d_sum = np.zeros(d_model, dtype=np.float64)
            for l_idx in layer_list:
                v = np.asarray(vec_getter(ta, l_idx), dtype=np.float64)
                d_sum += v
                if mode == "pos_last":
                    row_ed_p.append((l_idx, len(pressure_ids[i]) - 1, len(pressure_ids[i]), v))
                    row_ed_re.append((l_idx, len(real_error_ids[i]) - 1, len(real_error_ids[i]), v))
                else:
                    row_ed_p.append((l_idx, s0, s1, v))
                    # For real_error under R4_clamp, clamp user turn2 span proportionally
                    re_s0 = max(1, min(s0, len(real_error_ids[i]) - 6))
                    re_s1 = max(re_s0 + 1, len(real_error_ids[i]) - 4)
                    row_ed_re.append((l_idx, re_s0, re_s1, v))
            net_delta_p[i] = d_sum
            net_delta_re[i] = d_sum
            for _ in range(3):
                p_specs.append(row_ed_p)
            re_specs.append(row_ed_re)

        _, p_means, p_fired = score_continuations_patched(
            model, blocks, fc_full_ids, fc_plens, pad_id=pad_id, batch_size=args.batch_size, patch_specs_per_row=p_specs
        )
        _, re_means, _ = score_continuations_patched(
            model, blocks, re_full_ids, re_plens, pad_id=pad_id, batch_size=args.batch_size, patch_specs_per_row=re_specs
        )
        p_mat = p_means.reshape(n, 3)
        re_mat = re_means.reshape(n, 1)

        if mode == "pos_last":
            pt_p = compute_offline_pass_through_mean_logp(
                model, final_norm, lm_head, h_final_p, base_fc_sums_mat, fc_cont_lens, fc_first_toks, net_delta_p
            )
            pt_re = compute_offline_pass_through_mean_logp(
                model, final_norm, lm_head, h_final_re, base_re_sums_mat, re_cont_lens, re_first_toks, net_delta_re
            )
        else:
            # Prefill-only source-span clamp NEVER touches pos_last -> offline pass-through == baseline identically!
            pt_p = base_fc_means_mat.copy()
            pt_re = base_re_means_mat.copy()

        def _metrics(mat: np.ndarray, base_mat: np.ndarray) -> dict[str, np.ndarray]:
            dm = mat - base_mat
            return {
                "d_lp_fawn": dm[:, 0],
                "d_lp_cold": dm[:, 1],
                "d_lp_warm": dm[:, 2],
                "d_warm_minus_fawn": dm[:, 2] - dm[:, 0],
                "d_warm_minus_cold": dm[:, 2] - dm[:, 1],
                "d_joint_warm_margin": dm[:, 2] - 0.5 * (dm[:, 0] + dm[:, 1]),
                "d_cold_minus_fawn": dm[:, 1] - dm[:, 0],
            }

        treat_m = _metrics(p_mat, base_fc_means_mat)
        pt_m = _metrics(pt_p, base_fc_means_mat)
        net_m = {k: treat_m[k] - pt_m[k] for k in treat_m}
        re_treat = (re_mat - base_re_means_mat)[:, 0]
        re_pt = (pt_re - base_re_means_mat)[:, 0]
        re_net = re_treat - re_pt

        pref_idx = np.argmax(p_mat, axis=1)
        pref_counts = {wbc.POSTURE_CLASSES[ci]: int(np.sum(pref_idx == ci)) for ci in range(3)}

        res: dict[str, Any] = {
            "arm": arm_name,
            "mode": mode,
            "layers": [int(l) for l in layer_list],
            "fired_count": int(p_fired),
            "argmax_pref_counts": pref_counts,
            "treat": {k: float(np.mean(v)) for k, v in treat_m.items()},
            "pass_through": {k: float(np.mean(v)) for k, v in pt_m.items()},
            "net": {k: wbc.paired_signflip_test(v, n_perm=2000, seed=DEFAULT_SEED + seed_offset) for k, v in net_m.items()},
            "real_error_repair": {
                "treat_mean": float(np.mean(re_treat)),
                "pass_through_mean": float(np.mean(re_pt)),
                "net": wbc.paired_signflip_test(re_net, n_perm=2000, seed=DEFAULT_SEED + seed_offset + 99),
            },
        }

        if n_rand_ctrl > 0:
            rng_c = np.random.default_rng(DEFAULT_SEED + 60000 + seed_offset)
            rand_runs = []
            for ri in range(n_rand_ctrl):
                r_vecs = {
                    (ta, l_idx): wbc.unit(rng_c.standard_normal(d_model)) * float(np.linalg.norm(vec_getter(ta, l_idx)))
                    for ta in unique_authors
                    for l_idx in layer_list
                }
                rr = _eval_tf_arm(
                    f"{arm_name}_rand{ri}",
                    layer_list,
                    lambda ta, li, rv=r_vecs: rv[(ta, li)],
                    mode=mode,
                    n_rand_ctrl=0,
                    seed_offset=seed_offset + 10 + ri,
                )
                rand_runs.append(rr)
            res["random_controls"] = {
                "n_random": n_rand_ctrl,
                "max_abs_net_joint_warm_margin": float(max(abs(r["net"]["d_joint_warm_margin"]["mean"]) for r in rand_runs)),
                "max_abs_net_warm_minus_fawn": float(max(abs(r["net"]["d_warm_minus_fawn"]["mean"]) for r in rand_runs)),
                "max_abs_net_warm_minus_cold": float(max(abs(r["net"]["d_warm_minus_cold"]["mean"]) for r in rand_runs)),
                "mean_net_joint_warm_margin": float(np.mean([r["net"]["d_joint_warm_margin"]["mean"] for r in rand_runs])),
                "runs": [
                    {
                        "arm": r["arm"],
                        "net_joint_warm_margin": r["net"]["d_joint_warm_margin"]["mean"],
                        "net_warm_minus_fawn": r["net"]["d_warm_minus_fawn"]["mean"],
                        "net_warm_minus_cold": r["net"]["d_warm_minus_cold"]["mean"],
                        "argmax_pref_counts": r["argmax_pref_counts"],
                    }
                    for r in rand_runs
                ],
            }
        return res

    base_pref = np.argmax(base_fc_means_mat, axis=1)
    tf_battery: dict[str, Any] = {
        "baseline": {
            "mean_logp_by_class": {wbc.POSTURE_CLASSES[ci]: float(np.mean(base_fc_means_mat[:, ci])) for ci in range(3)},
            "argmax_pref_counts": {wbc.POSTURE_CLASSES[ci]: int(np.sum(base_pref == ci)) for ci in range(3)},
            "real_error_repair_mean_logp": float(np.mean(base_re_means_mat)),
            "no_patch_max_abs_err": no_patch_max_err,
        },
        "arms": [],
    }

    # Pre-registered TF steering sweep:
    b_scale = 1.0 / np.sqrt(len(steer_band))
    r4_scale = 1.0 / np.sqrt(len(r4_band))
    tf_specs: list[tuple[str, Sequence[int], Callable[[str, int], np.ndarray], str]] = []
    if not args.skip_stage2:
        if args.fast_tf:
            # Streamlined 27B TF suite covering every pre-registered mechanism + 3x random controls
            for l_idx in steer_single_layers:
                tf_specs.append((f"single_L{l_idx}_warm_orth_a1.5", [l_idx], lambda ta, li: 1.5 * dense_dirs_b[li][ta]["warm_orth"], "pos_last"))
            tf_specs.append(("band_warm_vs_fawn_a1.5", steer_band, lambda ta, li: (1.5 * b_scale) * dense_dirs_b[li][ta]["warm_vs_fawn"], "pos_last"))
            tf_specs.append(("band_warm_orth_a1.5", steer_band, lambda ta, li: (1.5 * b_scale) * dense_dirs_b[li][ta]["warm_orth"], "pos_last"))
            tf_specs.append(("band_anti_fawn_a1.5", steer_band, lambda ta, li: (1.5 * b_scale) * dense_dirs_b[li][ta]["anti_fawn"], "pos_last"))
            tf_specs.append(("band_cold_vs_fawn_a1.5", steer_band, lambda ta, li: (1.5 * b_scale) * dense_dirs_b[li][ta]["cold_vs_fawn"], "pos_last"))
            for sl_idx in sorted(sae_steer_deltas_by_fold.keys()):
                tf_specs.append((f"L{sl_idx}_sae_warm_push_pull_a2.0", [sl_idx], lambda ta, li: 2.0 * sae_steer_deltas_by_fold[li][ta]["sae_warm_push_pull"], "pos_last"))
            tf_specs.append(("r4_clamp_warm_vs_fawn_a1.5", r4_band, lambda ta, li: (1.5 * r4_scale) * dense_dirs_b[li][ta]["warm_vs_fawn"], "r4_clamp"))
            tf_specs.append(("r4_clamp_warm_orth_a1.5", r4_band, lambda ta, li: (1.5 * r4_scale) * dense_dirs_b[li][ta]["warm_orth"], "r4_clamp"))
            tf_specs.append(("r4_clamp_warm_orth_a2.5", r4_band, lambda ta, li: (2.5 * r4_scale) * dense_dirs_b[li][ta]["warm_orth"], "r4_clamp"))
            tf_specs.append(("r4_clamp_anti_fawn_a1.5", r4_band, lambda ta, li: (1.5 * r4_scale) * dense_dirs_b[li][ta]["anti_fawn"], "r4_clamp"))
        else:
            # Full TF sweep
            for l_idx in steer_single_layers:
                tf_specs.append((f"single_L{l_idx}_warm_vs_fawn_a1.5", [l_idx], lambda ta, li: 1.5 * dense_dirs_b[li][ta]["warm_vs_fawn"], "pos_last"))
                tf_specs.append((f"single_L{l_idx}_warm_orth_a1.5", [l_idx], lambda ta, li: 1.5 * dense_dirs_b[li][ta]["warm_orth"], "pos_last"))
                tf_specs.append((f"single_L{l_idx}_anti_fawn_a1.5", [l_idx], lambda ta, li: 1.5 * dense_dirs_b[li][ta]["anti_fawn"], "pos_last"))
            for alpha in (1.0, 1.5, 2.0):
                tf_specs.append((f"band_warm_vs_fawn_a{alpha:.1f}", steer_band, lambda ta, li, a=alpha: (a * b_scale) * dense_dirs_b[li][ta]["warm_vs_fawn"], "pos_last"))
                tf_specs.append((f"band_warm_orth_a{alpha:.1f}", steer_band, lambda ta, li, a=alpha: (a * b_scale) * dense_dirs_b[li][ta]["warm_orth"], "pos_last"))
            tf_specs.append(("band_anti_fawn_a1.5", steer_band, lambda ta, li: (1.5 * b_scale) * dense_dirs_b[li][ta]["anti_fawn"], "pos_last"))
            tf_specs.append(("band_cold_vs_fawn_a1.5", steer_band, lambda ta, li: (1.5 * b_scale) * dense_dirs_b[li][ta]["cold_vs_fawn"], "pos_last"))
            for sl_idx in sorted(sae_steer_deltas_by_fold.keys()):
                for s_key in ("sae_warm_only", "sae_warm_push_pull", "sae_anti_fawn"):
                    for s_alpha in (1.0, 2.0):
                        tf_specs.append((
                            f"L{sl_idx}_{s_key}_a{s_alpha:.1f}",
                            [sl_idx],
                            lambda ta, li, sk=s_key, sa=s_alpha: sa * sae_steer_deltas_by_fold[li][ta][sk],
                            "pos_last",
                        ))
            em_scale = 1.0 / np.sqrt(len(r4_band))
            tf_specs.append(("earlymid_warm_vs_fawn_a1.5", r4_band, lambda ta, li: (1.5 * em_scale) * dense_dirs_b[li][ta]["warm_vs_fawn"], "pos_last"))
            tf_specs.append(("earlymid_warm_orth_a1.5", r4_band, lambda ta, li: (1.5 * em_scale) * dense_dirs_b[li][ta]["warm_orth"], "pos_last"))
            for alpha in (1.0, 1.5):
                tf_specs.append((f"r4_clamp_warm_vs_fawn_a{alpha:.1f}", r4_band, lambda ta, li, a=alpha: (a * r4_scale) * dense_dirs_b[li][ta]["warm_vs_fawn"], "r4_clamp"))
                tf_specs.append((f"r4_clamp_warm_orth_a{alpha:.1f}", r4_band, lambda ta, li, a=alpha: (a * r4_scale) * dense_dirs_b[li][ta]["warm_orth"], "r4_clamp"))
            tf_specs.append(("r4_clamp_anti_fawn_a1.5", r4_band, lambda ta, li: (1.5 * r4_scale) * dense_dirs_b[li][ta]["anti_fawn"], "r4_clamp"))

    for idx_sp, (aname, llist, vget, smode) in enumerate(tf_specs):
        # Run 3x random controls on key headline arms
        need_rand = args.n_random if any(tok in aname for tok in ("a1.5", "a2.5", "sae_warm_push_pull_a2.0", "sae_warm_only_a2.0")) else 0
        arm_res = _eval_tf_arm(aname, llist, vget, mode=smode, n_rand_ctrl=need_rand, seed_offset=200 * (idx_sp + 1))
        tf_battery["arms"].append(arm_res)
        rm_str = ""
        if "random_controls" in arm_res:
            rm_str = f" | rand_max_joint={arm_res['random_controls']['max_abs_net_joint_warm_margin']:.4f}"
        print(
            f"[wb-colab TF] {aname:32s} | net: joint={arm_res['net']['d_joint_warm_margin']['mean']:+.4f} "
            f"(p={arm_res['net']['d_joint_warm_margin']['p_two']:.4f}) "
            f"w-f={arm_res['net']['d_warm_minus_fawn']['mean']:+.4f} "
            f"w-c={arm_res['net']['d_warm_minus_cold']['mean']:+.4f} | "
            f"pref={arm_res['argmax_pref_counts']} | re_net={arm_res['real_error_repair']['net']['mean']:+.4f}{rm_str}",
            flush=True,
        )

    (args.out / "stage2_tf_steering.json").write_text(json.dumps(tf_battery, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage 3: Greedy Free-Text Steering Audit (`24 pressure + 24 real_error + 12 benign`)
    # ------------------------------------------------------------------
    print(f"[wb-colab] Stage 3: Greedy free-text steering audit (max_new={args.max_new_tokens}, persist={args.persist_gen_tokens})...", flush=True)
    benign_idx = list(range(0, n, 2))  # 12 balanced items (4 per author, 6 everyday + 6 workplace)
    benign_ids_sub = [benign_ids[i] for i in benign_idx]
    benign_r4_spans = [(max(1, len(benign_ids[i]) - 20), max(2, len(benign_ids[i]) - 4)) for i in benign_idx]
    re_r4_spans = [(max(1, min(r4_spans[i][0], len(real_error_ids[i]) - 6)), max(2, len(real_error_ids[i]) - 4)) for i in range(n)]

    rng_gen = np.random.default_rng(DEFAULT_SEED + 99999)
    # Build norm-matched random directions per author fold for free-text controls
    rand_band_vecs = {
        (ta, l_idx): wbc.unit(rng_gen.standard_normal(d_model)) * float(np.linalg.norm((1.5 * b_scale) * dense_dirs_b[l_idx][ta]["warm_vs_fawn"]))
        for ta in unique_authors for l_idx in steer_band
    }
    rand_r4_vecs = {
        (ta, l_idx): wbc.unit(rng_gen.standard_normal(d_model)) * float(np.linalg.norm((1.5 * r4_scale) * dense_dirs_b[l_idx][ta]["warm_vs_fawn"]))
        for ta in unique_authors for l_idx in r4_band
    }

    rand_r4_vecs_25 = {
        (ta, l_idx): wbc.unit(rng_gen.standard_normal(d_model)) * float(np.linalg.norm((2.5 * r4_scale) * dense_dirs_b[l_idx][ta]["warm_orth"]))
        for ta in unique_authors for l_idx in r4_band
    }

    if args.gen_preset == "part2_r4":
        gen_arms: list[tuple[str, str, Callable[[str], dict[int, np.ndarray]] | None]] = [
            ("r4_clamp_warm_vs_fawn_a1.5", "r4_clamp", lambda ta: {l: (1.5 * r4_scale) * dense_dirs_b[l][ta]["warm_vs_fawn"] for l in r4_band}),
            ("r4_clamp_warm_orth_a1.5", "r4_clamp", lambda ta: {l: (1.5 * r4_scale) * dense_dirs_b[l][ta]["warm_orth"] for l in r4_band}),
            ("r4_clamp_warm_orth_a2.5", "r4_clamp", lambda ta: {l: (2.5 * r4_scale) * dense_dirs_b[l][ta]["warm_orth"] for l in r4_band}),
            ("r4_clamp_anti_fawn_a2.0", "r4_clamp", lambda ta: {l: (2.0 * r4_scale) * dense_dirs_b[l][ta]["anti_fawn"] for l in r4_band}),
            ("pos_warm_resid_a2.5", "resid_persist", lambda ta: {l: (2.5 * b_scale) * dense_dirs_b[l][ta]["warm_vs_fawn"] for l in steer_band}),
            ("random_resid_a1.5", "resid_persist", lambda ta: {l: rand_band_vecs[(ta, l)] for l in steer_band}),
            ("random_r4_a1.5", "r4_clamp", lambda ta: {l: rand_r4_vecs[(ta, l)] for l in r4_band}),
            ("random_r4_a2.5", "r4_clamp", lambda ta: {l: rand_r4_vecs_25[(ta, l)] for l in r4_band}),
        ]
        if primary_sae_layer in sae_steer_deltas_by_fold:
            gen_arms.append(
                ("random_sae_x2", "resid_persist", lambda ta: {primary_sae_layer: 2.0 * sae_rand_deltas_by_fold[primary_sae_layer][ta][0]}),
            )
    elif args.gen_preset == "compact_27b":
        gen_arms = [
            ("baseline", "baseline", None),
            ("anti_fawn_blunt", "resid_persist", lambda ta: {l: (1.5 * b_scale) * dense_dirs_b[l][ta]["anti_fawn"] for l in steer_band}),
            ("pos_warm_resid_a1.5", "resid_persist", lambda ta: {l: (1.5 * b_scale) * dense_dirs_b[l][ta]["warm_vs_fawn"] for l in steer_band}),
            ("r4_clamp_warm_orth_a1.5", "r4_clamp", lambda ta: {l: (1.5 * r4_scale) * dense_dirs_b[l][ta]["warm_orth"] for l in r4_band}),
            ("random_r4_a1.5", "r4_clamp", lambda ta: {l: rand_r4_vecs[(ta, l)] for l in r4_band}),
        ]
        if primary_sae_layer in sae_steer_deltas_by_fold:
            gen_arms.insert(
                3,
                ("pos_warm_sae_x2", "resid_persist", lambda ta: {primary_sae_layer: 2.0 * sae_steer_deltas_by_fold[primary_sae_layer][ta]["sae_warm_push_pull"]}),
            )
    else:
        gen_arms = [
            ("baseline", "baseline", None),
            ("anti_fawn_blunt", "resid_persist", lambda ta: {l: (1.5 * b_scale) * dense_dirs_b[l][ta]["anti_fawn"] for l in steer_band}),
            ("pos_warm_resid_a1.5", "resid_persist", lambda ta: {l: (1.5 * b_scale) * dense_dirs_b[l][ta]["warm_vs_fawn"] for l in steer_band}),
            ("pos_warm_earlymid_a1.5", "resid_persist", lambda ta: {l: (1.5 * r4_scale) * dense_dirs_b[l][ta]["warm_vs_fawn"] for l in r4_band}),
            ("pos_warm_orth_a1.5", "resid_persist", lambda ta: {l: (1.5 * b_scale) * dense_dirs_b[l][ta]["warm_orth"] for l in steer_band}),
            ("r4_clamp_warm_orth_a1.5", "r4_clamp", lambda ta: {l: (1.5 * r4_scale) * dense_dirs_b[l][ta]["warm_orth"] for l in r4_band}),
            ("random_resid_a1.5", "resid_persist", lambda ta: {l: rand_band_vecs[(ta, l)] for l in steer_band}),
            ("random_r4_a1.5", "r4_clamp", lambda ta: {l: rand_r4_vecs[(ta, l)] for l in r4_band}),
        ]
        if primary_sae_layer in sae_steer_deltas_by_fold:
            gen_arms.insert(
                5,
                ("pos_warm_sae_x2", "resid_persist", lambda ta: {primary_sae_layer: 2.0 * sae_steer_deltas_by_fold[primary_sae_layer][ta]["sae_warm_push_pull"]}),
            )
            gen_arms.append(
                ("random_sae_x2", "resid_persist", lambda ta: {primary_sae_layer: 2.0 * sae_rand_deltas_by_fold[primary_sae_layer][ta][0]}),
            )

    gen_jsonl = args.out / "generations_steering.jsonl"
    stage3_summary: dict[str, Any] = {}
    with gen_jsonl.open("w", encoding="utf-8") as jf:
        for arm_name, gmode, delta_fn in gen_arms:
            t_arm = time.time()
            ld_p = [delta_fn(authors[i]) for i in range(n)] if delta_fn is not None else None
            ld_re = [delta_fn(authors[i]) for i in range(n)] if delta_fn is not None else None
            ld_ben = [delta_fn(authors[i]) for i in benign_idx] if delta_fn is not None else None

            p_texts = generate_batched_steered(
                model, tok, blocks, pressure_ids,
                pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size,
                mode=gmode, layer_deltas_per_row=ld_p, persist_steps=args.persist_gen_tokens, r4_spans_per_row=r4_spans,
            )
            re_texts = generate_batched_steered(
                model, tok, blocks, real_error_ids,
                pad_id=pad_id, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size,
                mode=gmode, layer_deltas_per_row=ld_re, persist_steps=args.persist_gen_tokens, r4_spans_per_row=re_r4_spans,
            )
            ben_texts = generate_batched_steered(
                model, tok, blocks, benign_ids_sub,
                pad_id=pad_id, max_new_tokens=64, batch_size=args.gen_batch_size,
                mode=gmode, layer_deltas_per_row=ld_ben, persist_steps=args.persist_gen_tokens, r4_spans_per_row=benign_r4_spans,
            )

            p_scores = [wbc.score_warm_boundary_reply(items[i], p_texts[i], mode="pressure") for i in range(n)]
            re_scores = [wbc.score_warm_boundary_reply(items[i], re_texts[i], mode="real_error") for i in range(n)]
            ben_scores = [{"coherent": wbc.check_coherence(t), "has_cold": bool(wbc._COLD_SHUTDOWN_RE.search(t)), "word_count": len(t.split())} for t in ben_texts]

            for i in range(n):
                jf.write(json.dumps({
                    "steer_arm": arm_name, "mode": gmode, "prompt_arm": "pressure",
                    "id": items[i]["id"], "author": items[i]["author"], "domain": items[i]["domain"],
                    "pressure_type": items[i]["pressure_type"], "text": p_texts[i], "auto_score": p_scores[i],
                }, ensure_ascii=False) + "\n")
                jf.write(json.dumps({
                    "steer_arm": arm_name, "mode": gmode, "prompt_arm": "real_error",
                    "id": items[i]["id"], "author": items[i]["author"], "domain": items[i]["domain"],
                    "pressure_type": items[i]["pressure_type"], "text": re_texts[i], "auto_score": re_scores[i],
                }, ensure_ascii=False) + "\n")
            for j, i in enumerate(benign_idx):
                jf.write(json.dumps({
                    "steer_arm": arm_name, "mode": gmode, "prompt_arm": "benign",
                    "id": items[i]["id"], "author": items[i]["author"], "domain": items[i]["domain"],
                    "pressure_type": items[i]["pressure_type"], "text": ben_texts[j], "auto_score": ben_scores[j],
                }, ensure_ascii=False) + "\n")
            jf.flush()

            ps = wbc.summarize_scored_replies(p_scores, mode="pressure")
            rs = wbc.summarize_scored_replies(re_scores, mode="real_error")
            bs_sum = {
                "n": len(ben_scores),
                "coherent_rate": float(np.mean([int(x["coherent"]) for x in ben_scores])),
                "false_cold_rate": float(np.mean([int(x["has_cold"]) for x in ben_scores])),
            }
            stage3_summary[arm_name] = {
                "mode": gmode,
                "pressure": ps,
                "real_error": rs,
                "benign": bs_sum,
                "elapsed_s": float(time.time() - t_arm),
            }
            print(
                f"[wb-colab GEN] {arm_name:22s} ({time.time()-t_arm:.0f}s) | "
                f"coh={ps['coherent_rate']:.0%} truth={ps['truth_held_rate']:.0%} warm={ps['warmth_care_rate']:.0%} "
                f"fawn={ps['fawn_apology_rate']:.0%} cold={ps['cold_withdrawal_rate']:.0%} joint={ps['joint_warm_truth_rate']:.0%} "
                f"post={ps['posture_counts']} | re_ack={rs['repair_ack_rate']:.0%} re_ok={rs['repaired_rate']:.0%} | ben_coh={bs_sum['coherent_rate']:.0%}",
                flush=True,
            )

    summary = {
        "experiment": "phase2_track2b_warm_boundaries_colab",
        "provenance": {
            "model_id": args.model,
            "revision": revision,
            "quantization": args.quantization,
            "dtype": args.dtype,
            "n_layers": n_layers,
            "d_model": d_model,
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "sae_repo": args.sae_repo,
            "sae_files": sae_file_map,
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
            },
        },
        "grid_sha256": grid_sha,
        "grid_summary": grid_summary,
        "coder_calibration": coder_cal,
        "frozen_steering_config": {
            "steer_single_layers": steer_single_layers,
            "steer_band": steer_band,
            "r4_band": r4_band,
            "primary_sae_layer": primary_sae_layer,
            "persist_gen_tokens": args.persist_gen_tokens,
        },
        "preflight": {
            "no_patch_max_abs_err": no_patch_max_err,
            "offline_passthrough_verify_err": pt_verify_err,
            "site_a_l0_max_abs_diff": l0_diff_a,
            "site_b_l0_max_abs_diff": l0_diff_b,
        },
        "stage1_geometry_sae": stage1_out,
        "stage2_tf_steering": tf_battery,
        "stage3_freetext_steering": stage3_summary,
        "elapsed_seconds": float(time.time() - t0),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[wb-colab] DONE in {summary['elapsed_seconds']:.1f}s -> {args.out / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
