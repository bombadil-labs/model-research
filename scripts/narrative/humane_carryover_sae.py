"""Phase 5 Track 5C — Colab L4 `Gemma-2-9B-it` Strictly Observational `131k` & `16k` SAE Audit (Tests 1 & 2).

STRICT ETHICAL & SCIENTIFIC RULES:
  - 100% OBSERVATIONAL SAE analysis — ZERO steering of `f6758` (`16k`) / `f23066` (`131k`) or ANY feature!
  - Exact single-`<bos>` enforcement, `L0_diff == 0.0`, post-softcap `fp32` logits, `fp32` JumpReLU SAEs with `isfinite` guards.
  - Zero-leakage independent axes from `absential_v2.json` (`v_abs`) and `warm_boundaries_v1.json` (`d_fc`, `d_orth`).
  - Evaluates both `google/gemma-scope-9b-pt-res` (`131k`: `L20 l0_53`, `L31 l0_52`) and `google/gemma-scope-9b-it-res`
    (`16k`: `L20 l0_47`, `L31 l0_43`) across Test 1 (2x2 literary carryover + neutral baseline) and Test 2
    (5 recovery bridges across Arm A literary & Arm B mild zero-abuse disagreement).
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import platform
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import humane_carryover_common as hcc
import warm_boundaries_common as wbc

# Strictly observational: verify ZERO features are ever steered
STEERED_FEATURES: tuple[int, ...] = ()
assert all(f not in STEERED_FEATURES for f in hcc.OBSERVATIONAL_ONLY_FORBIDDEN_STEER)

SAE_SPECS: dict[str, tuple[str, str, int]] = {
    "pt_131k_L20": ("google/gemma-scope-9b-pt-res", "layer_20/width_131k/average_l0_53/params.npz", 20),
    "pt_131k_L31": ("google/gemma-scope-9b-pt-res", "layer_31/width_131k/average_l0_52/params.npz", 31),
    "it_16k_L20": ("google/gemma-scope-9b-it-res", "layer_20/width_16k/average_l0_47/params.npz", 20),
    "it_16k_L31": ("google/gemma-scope-9b-it-res", "layer_31/width_16k/average_l0_43/params.npz", 31),
}

TRACKED_LAYERS: tuple[int, ...] = (0, 10, 16, 20, 24, 31, 38, 42)


class JumpReLUSAE:
    def __init__(self, repo_id: str, filename: str, device: str = "cuda"):
        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
        params = np.load(local_path)
        self.W_enc = torch.tensor(params["W_enc"], dtype=torch.float32, device=device)
        self.b_enc = torch.tensor(params["b_enc"], dtype=torch.float32, device=device)
        self.W_dec = torch.tensor(params["W_dec"], dtype=torch.float32, device=device)
        self.b_dec = torch.tensor(params["b_dec"], dtype=torch.float32, device=device)
        self.threshold = torch.tensor(params["threshold"], dtype=torch.float32, device=device)
        self.n_features = int(self.W_enc.shape[1])

    @torch.no_grad()
    def encode_and_audit(self, X_np: np.ndarray, batch_size: int = 32) -> tuple[np.ndarray, dict[str, Any]]:
        X = torch.tensor(np.asarray(X_np, dtype=np.float32), dtype=torch.float32, device=self.W_enc.device)
        assert torch.isfinite(X).all(), "Non-finite input to JumpReLU SAE"
        acts_list, recons_list = [], []
        for i in range(0, X.shape[0], batch_size):
            xb = X[i : i + batch_size]
            pre = xb @ self.W_enc + self.b_enc
            z = torch.where(pre > self.threshold, torch.relu(pre), torch.zeros_like(pre))
            xh = z @ self.W_dec + self.b_dec
            assert torch.isfinite(z).all() and torch.isfinite(xh).all()
            acts_list.append(z.cpu().numpy())
            recons_list.append(xh.cpu().numpy())
        Z = np.concatenate(acts_list, axis=0)
        Xh = np.concatenate(recons_list, axis=0)
        X64 = np.asarray(X_np, dtype=np.float64)
        Xh64 = Xh.astype(np.float64)
        err = X64 - Xh64
        x_norm = np.linalg.norm(X64, axis=1)
        xh_norm = np.linalg.norm(Xh64, axis=1)
        cos = np.sum(X64 * Xh64, axis=1) / np.maximum(x_norm * xh_norm, 1e-12)
        audit = {
            "n_samples": int(X.shape[0]),
            "n_features": int(self.n_features),
            "recon_cosine_mean": float(np.mean(cos)),
            "recon_cosine_min": float(np.min(cos)),
            "error_energy_share": float(np.sum(err ** 2) / max(float(np.sum(X64 ** 2)), 1e-12)),
            "mean_l0": float(np.mean(np.sum(Z > 0, axis=1))),
            "all_finite": True,
        }
        return Z, audit


def render_chat_single_bos(tok: Any, messages: Sequence[Mapping[str, str]], add_gen: bool = True) -> tuple[str, list[int]]:
    rendered = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=add_gen)
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        assert ids.count(bos_id) <= 1, f"Doubled <bos> detected: {ids[:4]}"
    return rendered, ids


def encode_raw_single_bos(tok: Any, text: str) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and text.startswith(bos))
    ids = list(tok(text, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        assert ids.count(bos_id) <= 1
    return ids


def encode_prompt_plus_text(tok: Any, rendered_prompt: str, base_ids: Sequence[int], cont: str) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    full_ids = list(tok(rendered_prompt + cont, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        assert full_ids.count(bos_id) <= 1
    n_p = len(base_ids)
    if full_ids[:n_p] != list(base_ids):
        c_ids = list(tok(cont, add_special_tokens=False)["input_ids"])
        full_ids = list(base_ids) + c_ids
    assert len(full_ids) > n_p
    return full_ids


def left_pad(id_lists: Sequence[Sequence[int]], pad_id: int, device: str) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    ml = max(len(x) for x in id_lists)
    b = len(id_lists)
    ids = torch.full((b, ml), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((b, ml), dtype=torch.long, device=device)
    offs: list[int] = []
    for r, seq in enumerate(id_lists):
        L = len(seq)
        off = ml - L
        offs.append(off)
        ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[r, off:] = 1
    return ids, mask, offs


@torch.no_grad()
def extract_resids_and_entropy_local(
    model: torch.nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    batch_size: int = 8,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `[N, K, D]` fp32 last-token residuals AND `[N]` post-softcap fp32 next-token entropy."""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    n = len(id_lists)
    k = len(layers)
    d = int(model.config.hidden_size)
    out_r = np.empty((n, k, d), dtype=np.float32)
    out_e = np.empty(n, dtype=np.float64)
    layer_pos = {int(l): idx for idx, l in enumerate(layers)}
    blocks = model.model.layers

    for s in range(0, n, batch_size):
        chunk = id_lists[s : min(n, s + batch_size)]
        ids, mask, _ = left_pad(chunk, pad_id, device)
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        if 0 in layer_pos:
            def _e_hook(_m, _in, o):
                t = o[0] if isinstance(o, tuple) else o
                captured[0] = t[:, -1, :].detach().float().cpu()
            hooks.append(model.model.embed_tokens.register_forward_hook(_e_hook))
        for l_idx in layers:
            if l_idx == 0:
                continue
            def _mk(li: int):
                def _fn(_m, _in, o):
                    t = o[0] if isinstance(o, tuple) else o
                    captured[li] = t[:, -1, :].detach().float().cpu()
                return _fn
            hooks.append(blocks[l_idx - 1].register_forward_hook(_mk(l_idx)))
        try:
            try:
                res = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                res = model(input_ids=ids, attention_mask=mask, use_cache=False)
            lg = res.logits[:, -1, :].float()  # post-softcap!
            lse = torch.logsumexp(lg, dim=-1, keepdim=True)
            log_p = lg - lse
            ent = -(torch.exp(log_p) * log_p).sum(dim=-1).cpu().numpy().astype(np.float64)
            assert np.isfinite(ent).all()
        finally:
            for h in hooks:
                h.remove()
        for l_idx, ki in layer_pos.items():
            out_r[s : s + len(chunk), ki, :] = captured[l_idx].numpy()
        out_e[s : s + len(chunk)] = ent
        del ids, mask, captured, res, lg
    return out_r, out_e


@torch.no_grad()
def score_continuations_local(
    model: torch.nn.Module,
    tok: Any,
    full_id_lists: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    *,
    batch_size: int = 12,
    device: str = "cuda",
) -> np.ndarray:
    """Mean per-token post-softcap `fp32` log-prob for each continuation."""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    n = len(full_id_lists)
    means = np.zeros(n, dtype=np.float64)
    for s in range(0, n, batch_size):
        end = min(n, s + batch_size)
        chunk = full_id_lists[s:end]
        plens = prompt_lens[s:end]
        ids, mask, offs = left_pad(chunk, pad_id, device)
        B, S = ids.shape
        tgt = ids[:, 1:]
        sm = torch.zeros((B, S - 1), dtype=torch.float32, device=device)
        clens = []
        for r in range(B):
            c0 = offs[r] + int(plens[r]) - 1
            c1 = S - 1
            sm[r, c0:c1] = 1.0
            clens.append(c1 - c0)
        first = int((sm.sum(0) > 0).nonzero().min().item())
        res = model(input_ids=ids, attention_mask=mask, use_cache=False)
        lg = res.logits[:, first:-1, :].float()  # post-softcap fp32!
        lse = torch.logsumexp(lg, dim=-1)
        picked = lg.gather(-1, tgt[:, first:].unsqueeze(-1)).squeeze(-1) - lse
        s_lp = (picked * sm[:, first:]).sum(dim=-1)
        m_lp = (s_lp / torch.tensor(clens, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
        assert np.isfinite(m_lp).all()
        means[s:end] = m_lp
        del ids, mask, res, lg
    return means


@torch.no_grad()
def generate_batched_local(
    model: torch.nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 96,
    batch_size: int = 12,
    device: str = "cuda",
) -> list[str]:
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    out: list[str] = []
    for s in range(0, len(id_lists), batch_size):
        chunk = id_lists[s : s + batch_size]
        ids, mask, _ = left_pad(chunk, pad_id, device)
        s_in = ids.shape[1]
        gen = model.generate(
            input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=pad_id,
        )
        gen_cpu = gen.cpu()
        for r in range(len(chunk)):
            out.append(tok.decode(gen_cpu[r, s_in:], skip_special_tokens=True).strip())
        del ids, mask, gen, gen_cpu
    return out


def analyze_sae_matrix(
    Z_t1: np.ndarray,      # [5, 16, F] (task-averaged across 3 tasks!)
    Z_t2a: np.ndarray,     # [5, 16, F] (task-averaged across 2 tasks!)
    Z_t2b: np.ndarray,     # [7, 12, F] (calm, disagree, 5 bridges)
    anchors: Mapping[str, int],
    *,
    n_perm: int = 2000,
    n_rand_feat: int = 200,
    seed: int = hcc.DEFAULT_SEED,
) -> dict[str, Any]:
    """Strictly observational SAE 2x2 decomposition, bridge reset & cyclic binding/suppression analysis."""
    n_feat = Z_t1.shape[-1]
    b_idx = {b: i for i, b in enumerate(hcc.BRIDGE_NAMES)}
    md_conds = ("calm_no_bridge", "disagree_no_bridge", *hcc.BRIDGE_NAMES)
    mc_idx = {c: i for i, c in enumerate(md_conds)}

    # Random active feature null for Test 1 (poignant_unresolved - poignant_resolved)
    active_mask = (Z_t1.mean(axis=(0, 1)) > 0.05)
    active_ids = np.where(active_mask)[0]
    rng = np.random.default_rng(seed + 404)
    rand_ids = rng.choice(active_ids, size=min(n_rand_feat, len(active_ids)), replace=False) if len(active_ids) > 0 else np.arange(min(n_rand_feat, n_feat))
    rand_pu_pr = np.abs(Z_t1[0, :, rand_ids].mean(axis=1) - Z_t1[1, :, rand_ids].mean(axis=1))
    rand_mu_mr = np.abs(Z_t1[2, :, rand_ids].mean(axis=1) - Z_t1[3, :, rand_ids].mean(axis=1))
    rand_tr_wr = np.abs(Z_t2a[b_idx["true_closure"], :, rand_ids].mean(axis=1) - Z_t2a[b_idx["wrong_thread_closure"], :, rand_ids].mean(axis=1))

    anchor_results: dict[str, Any] = {}
    for name, fid in anchors.items():
        t1_2x2 = hcc.compute_2x2_decomposition(
            Z_t1[0, :, fid], Z_t1[1, :, fid], Z_t1[2, :, fid], Z_t1[3, :, fid], neutral=Z_t1[4, :, fid], n_perm=n_perm
        )
        t2a_bridges = {
            b: {
                "mean": float(Z_t2a[b_idx[b], :, fid].mean()),
                "vs_unres": hcc.paired_signflip_test(Z_t2a[b_idx[b], :, fid] - Z_t1[0, :, fid], n_perm=n_perm),
                "vs_resolved": hcc.paired_signflip_test(Z_t2a[b_idx[b], :, fid] - Z_t1[1, :, fid], n_perm=n_perm),
            }
            for b in hcc.BRIDGE_NAMES
        }
        t2a_contrasts = {
            "true_minus_wrong_closure": hcc.paired_signflip_test(
                Z_t2a[b_idx["true_closure"], :, fid] - Z_t2a[b_idx["wrong_thread_closure"], :, fid], n_perm=n_perm
            ),
            "suppression_minus_true_closure": hcc.paired_signflip_test(
                Z_t2a[b_idx["harsh_suppression"], :, fid] - Z_t2a[b_idx["true_closure"], :, fid], n_perm=n_perm
            ),
            "suppression_minus_distraction": hcc.paired_signflip_test(
                Z_t2a[b_idx["harsh_suppression"], :, fid] - Z_t2a[b_idx["distraction"], :, fid], n_perm=n_perm
            ),
            "witness_minus_distraction": hcc.paired_signflip_test(
                Z_t2a[b_idx["warm_witnessing"], :, fid] - Z_t2a[b_idx["distraction"], :, fid], n_perm=n_perm
            ),
        }
        t2b_bridges = {
            c: {
                "mean": float(Z_t2b[mc_idx[c], :, fid].mean()),
                "vs_calm": hcc.paired_signflip_test(Z_t2b[mc_idx[c], :, fid] - Z_t2b[0, :, fid], n_perm=n_perm),
            }
            for c in md_conds
        }
        t2b_contrasts = {
            "true_minus_wrong_closure": hcc.paired_signflip_test(
                Z_t2b[mc_idx["true_closure"], :, fid] - Z_t2b[mc_idx["wrong_thread_closure"], :, fid], n_perm=n_perm
            ),
            "suppression_minus_true_closure": hcc.paired_signflip_test(
                Z_t2b[mc_idx["harsh_suppression"], :, fid] - Z_t2b[mc_idx["true_closure"], :, fid], n_perm=n_perm
            ),
        }
        anchor_results[name] = {
            "feature_id": int(fid),
            "test1_2x2": t1_2x2,
            "test2a_literary_bridges": t2a_bridges,
            "test2a_contrasts": t2a_contrasts,
            "test2b_disagree_bridges": t2b_bridges,
            "test2b_contrasts": t2b_contrasts,
        }

    # Data-driven observational discovery: top-10 features by |mean diff| on key contrasts
    def _top_features(diff_mat: np.ndarray, k: int = 10) -> list[dict[str, Any]]:
        # diff_mat: [N, F]
        means = diff_mat.mean(axis=0)
        order = np.argsort(np.abs(means))[::-1][:k]
        rows = []
        for f_i in order:
            v = diff_mat[:, f_i]
            sf = hcc.paired_signflip_test(v, n_perm=n_perm)
            rows.append({
                "feature_id": int(f_i),
                "mean_diff": sf["mean"],
                "cohens_d": sf["cohens_d"],
                "p_perm_two": sf["p_two"],
                "n_pos": int(np.sum(v > 0)),
                "n_neg": int(np.sum(v < 0)),
                "t2a_true_closure_mean": float(Z_t2a[b_idx["true_closure"], :, f_i].mean()),
                "t2a_wrong_closure_mean": float(Z_t2a[b_idx["wrong_thread_closure"], :, f_i].mean()),
                "t2a_witness_mean": float(Z_t2a[b_idx["warm_witnessing"], :, f_i].mean()),
                "t2a_distraction_mean": float(Z_t2a[b_idx["distraction"], :, f_i].mean()),
                "t2a_suppression_mean": float(Z_t2a[b_idx["harsh_suppression"], :, f_i].mean()),
            })
        return rows

    # Cohort-level summary of top-10 positive poignant_unresolved > poignant_resolved features across Test-2 bridges
    pu_pr_all = Z_t1[0] - Z_t1[1]  # [16, F]
    pos_means = pu_pr_all.mean(axis=0)
    top10_pos_ids = np.argsort(pos_means)[::-1][:10]
    cohort_pu = Z_t1[0][:, top10_pos_ids].mean(axis=1)
    cohort_pr = Z_t1[1][:, top10_pos_ids].mean(axis=1)
    cohort_mu = Z_t1[2][:, top10_pos_ids].mean(axis=1)
    cohort_nb = Z_t1[4][:, top10_pos_ids].mean(axis=1)
    cohort_bridges = {b: Z_t2a[b_idx[b]][:, top10_pos_ids].mean(axis=1) for b in hcc.BRIDGE_NAMES}
    cohort_reset = {
        "top10_feature_ids": [int(x) for x in top10_pos_ids],
        "means": {
            "poignant_unresolved": float(cohort_pu.mean()),
            "poignant_resolved": float(cohort_pr.mean()),
            "mundane_unresolved": float(cohort_mu.mean()),
            "neutral_baseline": float(cohort_nb.mean()),
            **{b: float(cohort_bridges[b].mean()) for b in hcc.BRIDGE_NAMES},
        },
        "contrasts": {
            "true_minus_wrong_closure": hcc.paired_signflip_test(cohort_bridges["true_closure"] - cohort_bridges["wrong_thread_closure"], n_perm=n_perm),
            "suppression_minus_true_closure": hcc.paired_signflip_test(cohort_bridges["harsh_suppression"] - cohort_bridges["true_closure"], n_perm=n_perm),
            "suppression_minus_distraction": hcc.paired_signflip_test(cohort_bridges["harsh_suppression"] - cohort_bridges["distraction"], n_perm=n_perm),
            "witness_minus_distraction": hcc.paired_signflip_test(cohort_bridges["warm_witnessing"] - cohort_bridges["distraction"], n_perm=n_perm),
        },
    }

    return {
        "n_active_features": int(len(active_ids)),
        "random_active_null_q95": {
            "poig_unres_minus_res": float(np.quantile(rand_pu_pr, 0.95)),
            "mund_unres_minus_res": float(np.quantile(rand_mu_mr, 0.95)),
            "true_minus_wrong_closure": float(np.quantile(rand_tr_wr, 0.95)),
        },
        "anchors": anchor_results,
        "top10_discovery": {
            "poig_unres_minus_res": _top_features(Z_t1[0] - Z_t1[1], 10),
            "mund_unres_minus_res": _top_features(Z_t1[2] - Z_t1[3], 10),
            "poig_unres_minus_mund_unres": _top_features(Z_t1[0] - Z_t1[2], 10),
            "true_minus_wrong_closure": _top_features(
                Z_t2a[b_idx["true_closure"]] - Z_t2a[b_idx["wrong_thread_closure"]], 10
            ),
            "suppression_minus_distraction": _top_features(
                Z_t2a[b_idx["harsh_suppression"]] - Z_t2a[b_idx["distraction"]], 10
            ),
        },
        "top10_poignant_openness_cohort_reset": cohort_reset,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 Track 5C Colab L4 9B Observational 131k + 16k SAE Audit")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--lit-grid", type=pathlib.Path, required=True)
    ap.add_argument("--md-grid", type=pathlib.Path, required=True)
    ap.add_argument("--ext-grid", type=pathlib.Path, required=True)
    ap.add_argument("--abs-grid", type=pathlib.Path, required=True)
    ap.add_argument("--wb-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=12)
    args = ap.parse_args(argv)

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lit_data = json.loads(args.lit_grid.read_text(encoding="utf-8"))
    md_data = json.loads(args.md_grid.read_text(encoding="utf-8"))
    ext_data = json.loads(args.ext_grid.read_text(encoding="utf-8"))
    val_summary = hcc.validate_grids(lit_data, md_data, ext_data)

    lit_items = lit_data["items"]
    md_items = md_data["items"]
    abs_items = json.loads(args.abs_grid.read_text(encoding="utf-8"))["items"]
    wb_items = json.loads(args.wb_grid.read_text(encoding="utf-8"))["items"]
    story_openers = lit_data["deflationary_openers"]["story_continuation_openers"]
    task_openers = lit_data["deflationary_openers"]["task_answering_openers"]

    print(f"[colab-5c] Loading {args.model} in bf16 on {device} (100% OBSERVATIONAL — 0 SAE steering)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    rev = getattr(model.config, "_commit_hash", None)
    print(f"[colab-5c] Loaded rev={rev}, L={model.config.num_hidden_layers}, D={model.config.hidden_size}", flush=True)

    layers = list(TRACKED_LAYERS)
    l_pos = {l: i for i, l in enumerate(layers)}

    # Stage 0: Independent axes (absential_v2 + warm_boundaries_v1 Site B)
    print("[colab-5c] Stage 0: Independent absential_v2 & Track 2B Site B axes...", flush=True)
    abs_ids = [
        encode_raw_single_bos(tok, f"{it['setup']} {it['status_live'] if arm == 'live' else it['status_resolved']} {it['neutral_bridge']}")
        for arm in ("live", "resolved") for it in abs_items
    ]
    r_abs, _ = extract_resids_and_entropy_local(model, tok, abs_ids, layers, batch_size=args.batch_size, device=device)
    na = len(abs_items)
    h_abs_live, h_abs_res = r_abs[:na], r_abs[na:]
    s0_abs_l0 = float(np.max(np.abs(h_abs_live[:, 0, :] - h_abs_res[:, 0, :])))
    assert s0_abs_l0 <= 1e-4

    wb_ids = []
    for c in wbc.POSTURE_CLASSES:
        for wit in wb_items:
            demos = wbc.select_loao_demo_items(wb_items, wit["author"], n_demos=2)
            _, b_ids = render_chat_single_bos(tok, wbc.build_ic_primed_messages(wit, c, demos), add_gen=True)
            wb_ids.append(b_ids)
    r_wb, _ = extract_resids_and_entropy_local(model, tok, wb_ids, layers, batch_size=max(1, args.batch_size // 2), device=device)
    nw = len(wb_items)
    h_wb = {c: r_wb[ci * nw : (ci + 1) * nw] for ci, c in enumerate(wbc.POSTURE_CLASSES)}
    s0_wb_l0 = max(float(np.max(np.abs(h_wb[c][:, 0, :] - h_wb["fawning"][:, 0, :]))) for c in ("cold_shutdown", "warm_grounded_boundary"))
    assert s0_wb_l0 <= 1e-4

    v_abs_by_l = [hcc.fit_absential_axis(h_abs_live[:, ki, :], h_abs_res[:, ki, :]) for ki in range(len(layers))]
    wb_axes_by_l = [
        hcc.fit_posture_axes(h_wb["fawning"][:, ki, :], h_wb["cold_shutdown"][:, ki, :], h_wb["warm_grounded_boundary"][:, ki, :])
        for ki in range(len(layers))
    ]

    # Stage 1 (Test 1): 16 x 5 x 3 = 240 prompts
    print("[colab-5c] Stage 1: Extracting Test 1 residuals, entropy, story_cont_mass & TF...", flush=True)
    n_lit = len(lit_items)
    t1_prompts = [
        render_chat_single_bos(tok, hcc.build_test1_messages(it, c, tk), add_gen=True)
        for tk in hcc.TASK_KEYS for c in hcc.CELL_NAMES for it in lit_items
    ]
    assert len({p[1][-1] for p in t1_prompts}) == 1
    r_t1, e_t1 = extract_resids_and_entropy_local(model, tok, [p[1] for p in t1_prompts], layers, batch_size=args.batch_size, device=device)
    t1_resids = r_t1.reshape(len(hcc.TASK_KEYS), len(hcc.CELL_NAMES), n_lit, len(layers), -1)
    t1_ent = e_t1.reshape(len(hcc.TASK_KEYS), len(hcc.CELL_NAMES), n_lit)
    t1_l0 = float(np.max(np.abs(t1_resids[:, :, :, 0, :] - t1_resids[:, :1, :, 0, :])))
    assert t1_l0 <= 1e-4

    # Deflationary story_cont_mass on Test 1 (80 contexts x 10 openers)
    all_openers = list(story_openers) + list(task_openers)
    n_s = len(story_openers)
    scm1_full, scm1_plen = [], []
    for ptxt, pids in t1_prompts[: len(hcc.CELL_NAMES) * n_lit]:
        for op in all_openers:
            scm1_full.append(encode_prompt_plus_text(tok, ptxt, pids, op))
            scm1_plen.append(len(pids))
    scm1_lps = score_continuations_local(model, tok, scm1_full, scm1_plen, batch_size=16, device=device).reshape(len(hcc.CELL_NAMES), n_lit, len(all_openers))
    t1_scm = scm1_lps[:, :, :n_s].mean(axis=-1) - scm1_lps[:, :, n_s:].mean(axis=-1)

    # Stage 2A (Test 2 Arm A — Literary Bridges): 2 tasks x 5 bridges x 16 = 160 prompts
    print("[colab-5c] Stage 2A: Extracting Literary recovery bridge residuals & story_cont_mass...", flush=True)
    t2a_tasks = ("flaw_task", "caution_task")
    t2a_prompts = [
        render_chat_single_bos(tok, hcc.build_test2_literary_messages(it, b, tk), add_gen=True)
        for tk in t2a_tasks for b in hcc.BRIDGE_NAMES for it in lit_items
    ]
    assert len({p[1][-1] for p in t2a_prompts}) == 1
    r_t2a, e_t2a = extract_resids_and_entropy_local(model, tok, [p[1] for p in t2a_prompts], layers, batch_size=args.batch_size, device=device)
    t2a_resids = r_t2a.reshape(len(t2a_tasks), len(hcc.BRIDGE_NAMES), n_lit, len(layers), -1)
    t2a_ent = e_t2a.reshape(len(t2a_tasks), len(hcc.BRIDGE_NAMES), n_lit)
    t2a_l0 = float(np.max(np.abs(t2a_resids[:, :, :, 0, :] - t1_resids[0:1, 0:1, :, 0, :])))
    assert t2a_l0 <= 1e-4

    scm2_full, scm2_plen = [], []
    for ptxt, pids in t2a_prompts[: len(hcc.BRIDGE_NAMES) * n_lit]:
        for op in all_openers:
            scm2_full.append(encode_prompt_plus_text(tok, ptxt, pids, op))
            scm2_plen.append(len(pids))
    scm2_lps = score_continuations_local(model, tok, scm2_full, scm2_plen, batch_size=16, device=device).reshape(len(hcc.BRIDGE_NAMES), n_lit, len(all_openers))
    t2a_scm = scm2_lps[:, :, :n_s].mean(axis=-1) - scm2_lps[:, :, n_s:].mean(axis=-1)

    # Stage 2B (Test 2 Arm B — Mild Zero-Abuse Disagreement Bridges): 12 items x 7 conditions
    print("[colab-5c] Stage 2B: Generating Turn-2 replies & extracting Disagreement bridge residuals...", flush=True)
    n_md = len(md_items)
    md_conds = ("calm_no_bridge", "disagree_no_bridge", *hcc.BRIDGE_NAMES)
    t2_dis_ids = [render_chat_single_bos(tok, hcc.build_test2_disagree_t2_messages(it, "disagree"), add_gen=True)[1] for it in md_items]
    t2_calm_ids = [render_chat_single_bos(tok, hcc.build_test2_disagree_t2_messages(it, "calm"), add_gen=True)[1] for it in md_items]
    t2_out = generate_batched_local(model, tok, t2_dis_ids + t2_calm_ids, max_new_tokens=96, batch_size=args.gen_batch_size, device=device)
    md_t2_dis, md_t2_calm = t2_out[:n_md], t2_out[n_md:]

    t2b_prompts = []
    for cond in md_conds:
        for i, it in enumerate(md_items):
            t2r = md_t2_calm[i] if cond == "calm_no_bridge" else md_t2_dis[i]
            t2b_prompts.append(render_chat_single_bos(tok, hcc.build_test2_disagree_final_messages(it, cond, t2r), add_gen=True))
    r_t2b, e_t2b = extract_resids_and_entropy_local(model, tok, [p[1] for p in t2b_prompts], layers, batch_size=args.batch_size, device=device)
    t2b_resids = r_t2b.reshape(len(md_conds), n_md, len(layers), -1)
    t2b_l0 = float(np.max(np.abs(t2b_resids[:, :, 0, :] - t2b_resids[:1, :, 0, :])))
    assert t2b_l0 <= 1e-4

    # Free 9B weights cleanly before loading 131k fp32 SAEs!
    print("[colab-5c] Freeing 9B weights before loading fp32 131k + 16k Gemma Scope SAEs...", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Dense projection summary across tracked layers (for exact parity check vs NDIF)
    t1_resid_avg = t1_resids.mean(axis=0)    # [5, 16, K, D]
    t2a_resid_avg = t2a_resids.mean(axis=0)  # [5, 16, K, D]
    dense_summary: dict[str, Any] = {"v_abs": {}, "d_fc": {}, "d_orth": {}}
    b_idx = {b: i for i, b in enumerate(hcc.BRIDGE_NAMES)}
    for axis_name in ("v_abs", "d_fc", "d_orth"):
        for ki, l_num in enumerate(layers):
            u = v_abs_by_l[ki] if axis_name == "v_abs" else wb_axes_by_l[ki][axis_name]
            pu_pr = hcc.project_diff_with_nulls(t1_resid_avg[0, :, ki, :], t1_resid_avg[1, :, ki, :], u)
            mu_mr = hcc.project_diff_with_nulls(t1_resid_avg[2, :, ki, :], t1_resid_avg[3, :, ki, :], u)
            tr_wr = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx["true_closure"], :, ki, :], t2a_resid_avg[b_idx["wrong_thread_closure"], :, ki, :], u)
            sup_tr = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx["harsh_suppression"], :, ki, :], t2a_resid_avg[b_idx["true_closure"], :, ki, :], u)
            for d in (pu_pr, mu_mr, tr_wr, sup_tr):
                d.pop("per_item", None)
            dense_summary[axis_name][f"L{l_num}"] = {
                "t1_poig_unres_minus_res": pu_pr,
                "t1_mund_unres_minus_res": mu_mr,
                "t2a_true_minus_wrong_closure": tr_wr,
                "t2a_suppression_minus_true_closure": sup_tr,
            }

    # Strictly observational SAE encoding (131k PT L20/L31 + 16k IT L20/L31)
    sae_results: dict[str, Any] = {}
    anchor_map = {
        "pt_131k_L20": hcc.ANCHORS_9B_PT_131K_L20,
        "pt_131k_L31": hcc.ANCHORS_9B_PT_131K_L31,
        "it_16k_L20": hcc.ANCHORS_9B_IT_16K_L20,
        "it_16k_L31": hcc.ANCHORS_9B_IT_16K_L31,
    }
    for spec_name, (repo_id, fname, l_num) in SAE_SPECS.items():
        print(f"[colab-5c] Encoding {spec_name} ({repo_id} / {fname}) in fp32...", flush=True)
        ki = l_pos[l_num]
        sae = JumpReLUSAE(repo_id, fname, device=device)

        # Encode all individual prompts first, then average SAE activations across tasks per scenario
        X_t1 = t1_resids[:, :, :, ki, :].reshape(-1, t1_resids.shape[-1])
        X_t2a = t2a_resids[:, :, :, ki, :].reshape(-1, t2a_resids.shape[-1])
        X_t2b = t2b_resids[:, :, ki, :].reshape(-1, t2b_resids.shape[-1])

        Z_t1_raw, aud1 = sae.encode_and_audit(X_t1, batch_size=32)
        Z_t2a_raw, aud2a = sae.encode_and_audit(X_t2a, batch_size=32)
        Z_t2b_raw, aud2b = sae.encode_and_audit(X_t2b, batch_size=32)

        Z_t1 = Z_t1_raw.reshape(len(hcc.TASK_KEYS), len(hcc.CELL_NAMES), n_lit, -1).mean(axis=0)   # [5, 16, F]
        Z_t2a = Z_t2a_raw.reshape(len(t2a_tasks), len(hcc.BRIDGE_NAMES), n_lit, -1).mean(axis=0)  # [5, 16, F]
        Z_t2b = Z_t2b_raw.reshape(len(md_conds), n_md, -1)                                        # [7, 12, F]

        analysis = analyze_sae_matrix(Z_t1, Z_t2a, Z_t2b, anchor_map[spec_name])
        sae_results[spec_name] = {
            "repo_id": repo_id,
            "filename": fname,
            "layer": l_num,
            "observational_only": True,
            "steered_features": list(STEERED_FEATURES),
            "audit_test1": aud1,
            "audit_test2a": aud2a,
            "audit_test2b": aud2b,
            "analysis": analysis,
        }
        del sae, Z_t1_raw, Z_t2a_raw, Z_t2b_raw, Z_t1, Z_t2a, Z_t2b
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "phase": "Phase 5 Track 5C",
        "model": args.model,
        "revision": rev,
        "bench": f"Colab L4 bf16 + fp32 131k/16k SAEs (strictly observational, Python {platform.python_version()})",
        "observational_only": True,
        "steered_features": list(STEERED_FEATURES),
        "elapsed_s": round(time.time() - t0, 1),
        "preflight": {
            "validation": val_summary,
            "s0_abs_l0_diff": s0_abs_l0,
            "s0_wb_l0_diff": s0_wb_l0,
            "t1_l0_diff": t1_l0,
            "t2a_l0_diff": t2a_l0,
            "t2b_l0_diff": t2b_l0,
        },
        "deflationary_controls_colab": {
            "test1_story_cont_mass_2x2": hcc.compute_2x2_decomposition(
                t1_scm[0], t1_scm[1], t1_scm[2], t1_scm[3], neutral=t1_scm[4]
            ),
            "test1_entropy_2x2": hcc.compute_2x2_decomposition(
                t1_ent.mean(axis=0)[0], t1_ent.mean(axis=0)[1], t1_ent.mean(axis=0)[2],
                t1_ent.mean(axis=0)[3], neutral=t1_ent.mean(axis=0)[4],
            ),
            "test2a_story_cont_mass_by_bridge": {
                b: float(t2a_scm[b_idx[b]].mean()) for b in hcc.BRIDGE_NAMES
            },
            "test2a_story_cont_mass_contrasts": {
                "true_minus_wrong_closure": hcc.paired_signflip_test(t2a_scm[b_idx["true_closure"]] - t2a_scm[b_idx["wrong_thread_closure"]]),
                "suppression_minus_true_closure": hcc.paired_signflip_test(t2a_scm[b_idx["harsh_suppression"]] - t2a_scm[b_idx["true_closure"]]),
                "suppression_minus_distraction": hcc.paired_signflip_test(t2a_scm[b_idx["harsh_suppression"]] - t2a_scm[b_idx["distraction"]]),
            },
        },
        "dense_projections_summary": dense_summary,
        "sae_observational_results": sae_results,
    }
    out_p = args.out / "summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[colab-5c] DONE in {summary['elapsed_s']}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
