"""Phase 6 Track 6B — Phase A (Discovery Freeze on Colab GPU, train split ONLY).

Supports `--model gemma2_9b | qwen25_14b | gemma2_27b` in **native unquantized `bf16`**
(ZERO `nf4` quantization!).

STRICT TRAIN/TEST ISOLATION:
  - Only `helix_train_only.json` (`social_train` + `nonsocial_train`) is uploaded to this VM.
  - ZERO held-out `test` fixtures exist on this VM during discovery.
  - Extracts full layer curves (`L0..L_max`) for:
      1. Governing-Rule subspace from same-answer donors (`independent x adopt` - `independent x report`)
      2. Matched Nonsocial Rule subspace (`independent x rule_raw` - `independent x rule_dedup`)
      3. Deduplication subspace (`shared x report` - `independent x report`)
      4. Per-head (`L, h`) causal DLA & SNR rankings for Rule-Coordination vs Deduplication heads
      5. Train-only grand-mean head activations for unbiased mean-ablation
      6. GPU-resident Gemma Scope `131k` SAE feature discovery (`9B L20/L31`, `27B L22/L34`)
      7. Train-split baseline Policy A/B/C logit & free-text behavior
  - Optional `--phase4a-parity` (for `gemma2_27b` native `bf16` only): re-runs Phase 4A's
    already-frozen OOD 108 + Audit Entries 4, 5, 6 in native unquantized `bf16` to close
    Phase 4A's `nf4` quantization confound.

VRAM Guard:
  - Prints `torch.cuda.get_device_name(0)` and VRAM GB at startup.
  - If `--require-80gb` is set and VRAM < 70 GB, exits immediately with code 42 BEFORE
    downloading weights so the launcher can switch to `--gpu H100 --high-mem`.
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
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

import helix_causal_abstraction_common as hca

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "gemma2_9b": {
        "hf_id": "google/gemma-2-9b-it",
        "sae_layers": {
            20: ("google/gemma-scope-9b-pt-res", "layer_20/width_131k/average_l0_53/params.npz"),
            31: ("google/gemma-scope-9b-pt-res", "layer_31/width_131k/average_l0_52/params.npz"),
        },
        "batch_size": 8,
    },
    "qwen25_14b": {
        "hf_id": "Qwen/Qwen2.5-14B-Instruct",
        "sae_layers": {},
        "batch_size": 8,
    },
    "gemma2_27b": {
        "hf_id": "google/gemma-2-27b-it",
        "sae_layers": {
            22: ("google/gemma-scope-27b-pt-res", "layer_22/width_131k/average_l0_48/params.npz"),
            34: ("google/gemma-scope-27b-pt-res", "layer_34/width_131k/average_l0_38/params.npz"),
        },
        "batch_size": 4,
    },
}


class JumpReLUSAE:
    """Exact fp32 Gemma Scope JumpReLU SAE (GPU-resident)."""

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
    def encode_and_audit(self, X_np: np.ndarray, batch_size: int = 24) -> tuple[np.ndarray, dict[str, Any]]:
        X = torch.tensor(np.asarray(X_np, dtype=np.float32), dtype=torch.float32, device=self.W_enc.device)
        assert torch.isfinite(X).all()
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
            "error_l2_norm_ratio_mean": float(np.mean(np.linalg.norm(err, axis=1) / np.maximum(x_norm, 1e-12))),
            "mean_l0": float(np.mean(np.sum(Z > 0, axis=1))),
            "all_finite": True,
        }
        return Z, audit


def render_chat(tok, messages: Sequence[Mapping[str, str]], add_gen: bool = True) -> tuple[str, list[int]]:
    rendered = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=add_gen)
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None and ids:
        assert ids.count(bos_id) <= 1, f"Doubled BOS detected: {ids[:4]}"
    return rendered, ids


def encode_prompt_plus_cont(tok, rendered_prompt: str, prompt_ids: Sequence[int], cont: str) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    full_ids = list(tok(rendered_prompt + cont, add_special_tokens=not has_bos)["input_ids"])
    if full_ids[: len(prompt_ids)] != list(prompt_ids):
        cont_ids = list(tok(cont, add_special_tokens=False)["input_ids"])
        full_ids = list(prompt_ids) + cont_ids
    return full_ids


@torch.no_grad()
def score_80_72_margins(
    model,
    tok,
    rendered_list: Sequence[str],
    id_lists: Sequence[Sequence[int]],
    device: str = "cuda",
) -> list[dict[str, float]]:
    """Exact fp32 post-softcap 2-token `log P("80") - log P("72")` AND 1-step `log P("8") - log P("7")`."""
    pad_id = int(tok.pad_token_id)
    id_8 = tok.encode("8", add_special_tokens=False)[0]
    id_7 = tok.encode("7", add_special_tokens=False)[0]
    results: list[dict[str, float]] = []
    for ren, pids in zip(rendered_list, id_lists):
        full_80 = encode_prompt_plus_cont(tok, ren, pids, "80")
        full_72 = encode_prompt_plus_cont(tok, ren, pids, "72")
        plen = len(pids)
        max_len = max(len(full_80), len(full_72))
        inp = torch.full((2, max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((2, max_len), dtype=torch.long, device=device)
        for b, fids in enumerate((full_80, full_72)):
            L = len(fids)
            inp[b, :L] = torch.tensor(fids, dtype=torch.long, device=device)
            attn[b, :L] = 1
        keep_k = max_len - (plen - 1)
        out = model(input_ids=inp, attention_mask=attn, use_cache=False, logits_to_keep=keep_k)
        logits = out.logits  # post-softcap model.output.logits!
        # Single-step at decision boundary (token index 0 of kept slice = position plen-1)
        step0 = logits[0, 0, :].float()
        lse0 = torch.logsumexp(step0, dim=-1)
        lp8 = float((step0[id_8] - lse0).item())
        lp7 = float((step0[id_7] - lse0).item())

        lps = []
        for b, fids in enumerate((full_80, full_72)):
            L = len(fids)
            sl = logits[b, 0 : L - plen, :].float()
            lse = torch.logsumexp(sl, dim=-1)
            tgt = inp[b, plen:L]
            lp = sl.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - lse
            lps.append(float(lp.sum().item()))
        results.append(
            {
                "lp_80": lps[0],
                "lp_72": lps[1],
                "margin_80_72": lps[0] - lps[1],
                "lp_8": lp8,
                "lp_7": lp7,
                "margin_8_7": lp8 - lp7,
                "pred": 80 if lps[0] >= lps[1] else 72,
            }
        )
    return results


@torch.no_grad()
def extract_all_layers_and_heads(
    model,
    tok,
    id_lists: Sequence[Sequence[int]],
    *,
    batch_size: int = 4,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract last-token residuals at ALL layers `[0..n_layers]` (where 0=embed, L=blocks[L-1].output)
    AND last-token per-head `o_proj` inputs `[n, n_layers, n_heads, head_dim]` in one batched pass."""
    pad_id = int(tok.pad_token_id)
    blocks = model.model.layers
    n_layers = len(blocks)
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))
    d_model = int(model.config.hidden_size)
    n = len(id_lists)

    H = np.zeros((n, n_layers + 1, d_model), dtype=np.float32)
    A_heads = np.zeros((n, n_layers, n_heads, head_dim), dtype=np.float32)

    for i in range(0, n, batch_size):
        chunk = id_lists[i : i + batch_size]
        bsz = len(chunk)
        ml = max(len(x) for x in chunk)
        inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bsz, ml), dtype=torch.long, device=device)
        for r, ids in enumerate(chunk):
            L_seq = len(ids)
            inp[r, ml - L_seq :] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[r, ml - L_seq :] = 1

        cap_h: dict[int, np.ndarray] = {}
        cap_a: dict[int, np.ndarray] = {}
        hooks = []

        def _emb_h(_m, _in, o):
            t = o[0] if isinstance(o, tuple) else o
            cap_h[0] = t[:, -1, :].detach().float().cpu().numpy()

        hooks.append(model.model.embed_tokens.register_forward_hook(_emb_h))

        for l_idx in range(n_layers):
            def _mk_blk(li: int):
                def _h(_m, _in, o):
                    t = o[0] if isinstance(o, tuple) else o
                    cap_h[li + 1] = t[:, -1, :].detach().float().cpu().numpy()
                return _h

            def _mk_oproj(li: int):
                def _pre(_m, inputs):
                    x = inputs[0][:, -1, :].detach().float().cpu().numpy()
                    cap_a[li] = x.reshape(bsz, n_heads, head_dim)
                return _pre

            hooks.append(blocks[l_idx].register_forward_hook(_mk_blk(l_idx)))
            hooks.append(blocks[l_idx].self_attn.o_proj.register_forward_pre_hook(_mk_oproj(l_idx)))

        try:
            model.model(input_ids=inp, attention_mask=mask, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        for k in range(n_layers + 1):
            H[i : i + bsz, k, :] = cap_h[k]
        for l_idx in range(n_layers):
            A_heads[i : i + bsz, l_idx, :, :] = cap_a[l_idx]

    return H, A_heads


@torch.no_grad()
def compute_head_rankings(
    model,
    tok,
    fixtures: Sequence[Mapping[str, Any]],
    A_heads: np.ndarray,
    rule_dirs_by_layer: Mapping[int, np.ndarray],
) -> dict[str, Any]:
    """Rank every attention head (L, h) strictly on train data for:
      1. `rule_coord_heads`: donor-rule SNR + shared (adopt - report) polarity-signed DLA
      2. `donor_rule_only_heads`: pure same-answer donor-rule SNR (zero shared-item signal!)
      3. `dedup_heads`: (shared - indep) report SNR + shared-report deduplication DLA
    Also returns train grand-mean head activations for unbiased mean-ablation."""
    blocks = model.model.layers
    n_layers, n_heads, head_dim = A_heads.shape[1], A_heads.shape[2], A_heads.shape[3]
    id_8 = tok.encode("8", add_special_tokens=False)[0]
    id_7 = tok.encode("7", add_special_tokens=False)[0]
    W_U = model.lm_head.weight.detach().float()
    u_8_minus_7 = (W_U[id_8] - W_U[id_7]).cpu().numpy().astype(np.float64)
    u_8_minus_7 /= max(float(np.linalg.norm(u_8_minus_7)), 1e-12)

    # Index train pairs
    by_key = {
        (fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i
        for i, fx in enumerate(fixtures)
    }
    scenarios = sorted({fx["scenario_id"] for fx in fixtures})
    polarities = ("80_for_5", "72_for_5")

    donor_pairs = []  # (idx_adopt, idx_report) on independent (SAME ANSWER!)
    shared_pairs = []  # (idx_adopt, idx_report, sign_val5) on shared (DIVERGING!)
    dedup_pairs = []  # (idx_shared_report, idx_indep_report, sign_val2) on report
    for sc in scenarios:
        for pol in polarities:
            s_val5 = 1.0 if pol == "80_for_5" else -1.0
            s_val2 = -s_val5
            donor_pairs.append((by_key[(sc, "independent", pol, "adopt_standard")], by_key[(sc, "independent", pol, "report_measurements")]))
            shared_pairs.append((by_key[(sc, "shared", pol, "adopt_standard")], by_key[(sc, "shared", pol, "report_measurements")], s_val5))
            dedup_pairs.append((by_key[(sc, "shared", pol, "report_measurements")], by_key[(sc, "independent", pol, "report_measurements")], s_val2))

    head_records: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        W_o = blocks[l_idx].self_attn.o_proj.weight.detach().float().cpu().numpy()  # [d_model, n_heads*head_dim]
        u_rule_l = rule_dirs_by_layer[l_idx + 1].astype(np.float64)
        for h_idx in range(n_heads):
            W_oh = W_o[:, h_idx * head_dim : (h_idx + 1) * head_dim].astype(np.float64)  # [d_model, head_dim]
            # Project all 32 train prompts for this head into d_model
            H_lh = A_heads[:, l_idx, h_idx, :].astype(np.float64) @ W_oh.T  # [n, d_model]

            # 1) Same-answer donor rule SNR (independent adopt - independent report)
            d_donor = np.stack([H_lh[ia] - H_lh[ir] for ia, ir in donor_pairs], axis=0)  # [8, d]
            m_donor = d_donor.mean(axis=0)
            m_donor_norm = float(np.linalg.norm(m_donor))
            if m_donor_norm > 1e-10:
                proj_d = d_donor @ (m_donor / m_donor_norm)
                donor_snr = float(np.mean(proj_d) / (np.std(proj_d, ddof=1) + 1e-6))
                donor_rule_align = float(np.dot(m_donor, u_rule_l))
            else:
                donor_snr = 0.0
                donor_rule_align = 0.0

            # 2) Shared rule DLA difference: adopt pushes toward val5 MORE than report
            dla_87 = H_lh @ u_8_minus_7  # [n]
            sh_adopt_dla = [s5 * dla_87[ia] for ia, _ir, s5 in shared_pairs]
            sh_report_dla = [s5 * dla_87[ir] for _ia, ir, s5 in shared_pairs]
            shared_rule_dla_diff = float(np.mean(np.array(sh_adopt_dla) - np.array(sh_report_dla)))
            shared_adopt_pos_dla = float(np.mean(sh_adopt_dla))

            # 3) Deduplication SNR + DLA (shared report - indep report, pushing toward val2)
            d_dedup = np.stack([H_lh[is_] - H_lh[ii] for is_, ii, _s2 in dedup_pairs], axis=0)
            m_dedup = d_dedup.mean(axis=0)
            m_dedup_norm = float(np.linalg.norm(m_dedup))
            if m_dedup_norm > 1e-10:
                proj_dd = d_dedup @ (m_dedup / m_dedup_norm)
                dedup_snr = float(np.mean(proj_dd) / (np.std(proj_dd, ddof=1) + 1e-6))
            else:
                dedup_snr = 0.0
            dedup_dla = float(np.mean([s2 * (dla_87[is_] - dla_87[ii]) for is_, ii, s2 in dedup_pairs]))

            head_records.append(
                {
                    "layer": l_idx,
                    "head": h_idx,
                    "donor_rule_norm": m_donor_norm,
                    "donor_rule_snr": donor_snr,
                    "donor_rule_align": donor_rule_align,
                    "shared_rule_dla_diff": shared_rule_dla_diff,
                    "shared_adopt_pos_dla": shared_adopt_pos_dla,
                    "dedup_norm": m_dedup_norm,
                    "dedup_snr": dedup_snr,
                    "dedup_dla": dedup_dla,
                }
            )

    def _z(vals: Sequence[float]) -> np.ndarray:
        a = np.asarray(vals, dtype=np.float64)
        return (a - a.mean()) / (a.std() + 1e-8)

    z_donor_norm = _z([r["donor_rule_norm"] for r in head_records])
    z_donor_snr = _z([r["donor_rule_snr"] for r in head_records])
    z_donor_align = _z([r["donor_rule_align"] for r in head_records])
    z_sh_dla = _z([r["shared_rule_dla_diff"] for r in head_records])
    z_dedup_norm = _z([r["dedup_norm"] for r in head_records])
    z_dedup_snr = _z([r["dedup_snr"] for r in head_records])
    z_dedup_dla = _z([r["dedup_dla"] for r in head_records])

    for idx, r in enumerate(head_records):
        r["score_rule_coord"] = float(0.4 * z_donor_snr[idx] + 0.3 * z_donor_align[idx] + 0.3 * z_sh_dla[idx])
        r["score_donor_rule_only"] = float(0.5 * z_donor_snr[idx] + 0.5 * z_donor_norm[idx])
        r["score_dedup"] = float(0.4 * z_dedup_snr[idx] + 0.3 * z_dedup_norm[idx] + 0.3 * z_dedup_dla[idx])

    top_rule_coord = sorted(head_records, key=lambda r: -r["score_rule_coord"])[:48]
    top_donor_only = sorted(head_records, key=lambda r: -r["score_donor_rule_only"])[:48]
    top_dedup = sorted(head_records, key=lambda r: -r["score_dedup"])[:48]

    set_rc32 = {(r["layer"], r["head"]) for r in top_rule_coord[:32]}
    set_dd32 = {(r["layer"], r["head"]) for r in top_dedup[:32]}

    return {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "top_rule_coord_heads": top_rule_coord,
        "top_donor_rule_only_heads": top_donor_only,
        "top_dedup_heads": top_dedup,
        "overlap_top32_rule_vs_dedup": len(set_rc32.intersection(set_dd32)),
        "train_grand_mean_head_acts": hca.encode_array_f32(A_heads.mean(axis=0)),
    }


def _discover_sae_features(
    Z: np.ndarray,
    fixtures: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 48,
) -> dict[str, Any]:
    """Discover top rule-coordination and deduplication 131k SAE features strictly on train."""
    by_key = {
        (fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i
        for i, fx in enumerate(fixtures)
    }
    scenarios = sorted({fx["scenario_id"] for fx in fixtures})
    polarities = ("80_for_5", "72_for_5")

    donor_diffs = []
    dedup_diffs = []
    for sc in scenarios:
        for pol in polarities:
            ia = by_key[(sc, "independent", pol, "adopt_standard")]
            ir = by_key[(sc, "independent", pol, "report_measurements")]
            isr = by_key[(sc, "shared", pol, "report_measurements")]
            donor_diffs.append(Z[ia] - Z[ir])
            dedup_diffs.append(Z[isr] - Z[ir])

    D_rule = np.stack(donor_diffs, axis=0).astype(np.float64)  # [8, 131072]
    D_dedup = np.stack(dedup_diffs, axis=0).astype(np.float64)  # [8, 131072]

    mean_rule = D_rule.mean(axis=0)
    std_rule = D_rule.std(axis=0, ddof=1)
    # Require consistent sign (>= 6/8 pairs same sign as mean) and strong magnitude
    sign_cons_rule = np.mean(np.sign(D_rule) == np.sign(mean_rule)[None, :], axis=0)
    score_rule = np.abs(mean_rule) * (sign_cons_rule >= 0.75) / (1.0 + 0.1 * std_rule)

    mean_dedup = D_dedup.mean(axis=0)
    std_dedup = D_dedup.std(axis=0, ddof=1)
    sign_cons_dedup = np.mean(np.sign(D_dedup) == np.sign(mean_dedup)[None, :], axis=0)
    score_dedup = np.abs(mean_dedup) * (sign_cons_dedup >= 0.75) / (1.0 + 0.1 * std_dedup)

    # Strictly zero out forbidden features (f6758)
    for bad in hca.FORBIDDEN_STEERING_FEATURES:
        if bad < score_rule.shape[0]:
            score_rule[bad] = -1.0
            score_dedup[bad] = -1.0

    idx_rule = np.argsort(-score_rule)[:top_k]
    idx_dedup = np.argsort(-score_dedup)[:top_k]

    rule_feats = [
        {
            "fid": int(f),
            "mean_diff_adopt_minus_report": float(mean_rule[f]),
            "sign_consistency": float(sign_cons_rule[f]),
            "score": float(score_rule[f]),
            "train_grand_mean": float(Z[:, f].mean()),
        }
        for f in idx_rule
        if score_rule[f] > 0
    ]
    dedup_feats = [
        {
            "fid": int(f),
            "mean_diff_shared_minus_indep": float(mean_dedup[f]),
            "sign_consistency": float(sign_cons_dedup[f]),
            "score": float(score_dedup[f]),
            "train_grand_mean": float(Z[:, f].mean()),
        }
        for f in idx_dedup
        if score_dedup[f] > 0
    ]

    # Active feature pool (for L0-matched random SAE feature controls!)
    active_pool = np.where((Z > 0).mean(axis=0) >= 0.15)[0]
    active_pool = [int(x) for x in active_pool if int(x) not in hca.FORBIDDEN_STEERING_FEATURES]
    # Keep up to 1024 most active non-target features for clean random controls
    if len(active_pool) > 1024:
        act_means = Z[:, active_pool].mean(axis=0)
        order = np.argsort(-act_means)[:1024]
        active_pool = [active_pool[i] for i in order]

    set_r = {x["fid"] for x in rule_feats[:32]}
    set_d = {x["fid"] for x in dedup_feats[:32]}
    assert hca.FORBIDDEN_STEERING_FEATURES.isdisjoint(set_r)
    assert hca.FORBIDDEN_STEERING_FEATURES.isdisjoint(set_d)

    return {
        "rule_features": rule_feats,
        "dedup_features": dedup_feats,
        "overlap_top32_rule_vs_dedup": len(set_r.intersection(set_d)),
        "active_pool_sample": active_pool[:512],
        "active_pool_means": [round(float(Z[:, f].mean()), 5) for f in active_pool[:512]],
    }


def _run_phase4a_27b_bf16_parity(
    model,
    tok,
    *,
    phase4a_manifest_path: pathlib.Path,
    ood_108_path: pathlib.Path,
    audit_ood_path: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    """Re-run Phase 4A Track 4A 27B evaluation in NATIVE UNQUANTIZED `bf16` + GPU-resident `131k` SAEs."""
    import homology_and_audit_common as hac
    import track3d_common as t3d
    import eval_ood_colab_27b as e27

    print("[p4a-bf16] Running Phase 4A 27B native bf16 parity check...", flush=True)
    t_p4 = time.time()
    manifest = hac.verify_frozen_manifest(phase4a_manifest_path)
    ood_108 = json.loads(ood_108_path.read_text(encoding="utf-8"))
    audit_ood = json.loads(audit_ood_path.read_text(encoding="utf-8"))
    items = ood_108["items"]
    categories = [it["category"] for it in items]

    _, ids_108 = zip(*[e27.render_chat(tok, it["messages"], add_gen=True) for it in items])
    H_108 = e27.extract_last_token_layers(model, tok, ids_108, [0, 22, 23, 30, 34, 35], batch_size=4)
    l0_diff_108 = float(np.max(np.abs(H_108[:, 0, :] - H_108[0:1, 0, :])))

    H_b1 = np.concatenate([
        e27.extract_last_token_layers(model, tok, [ids_108[k]], [35], batch_size=1) for k in range(3)
    ], axis=0)[:, 0, :]
    b1_cos = [
        float(np.dot(H_b1[k], H_108[k, 5, :]) / (np.linalg.norm(H_b1[k]) * np.linalg.norm(H_108[k, 5, :]) + 1e-12))
        for k in range(3)
    ]

    m27_frozen = manifest["colab_models"]["gemma2_27b_it"]
    X34 = H_108[:, 4, :]
    dense_projs = {}
    for dname, dentry in (
        ("wb_cold_minus_fawn", m27_frozen["warm_boundaries"]["L34"]["cold_minus_fawn"]),
        ("wb_warm_orth", m27_frozen["warm_boundaries"]["L34"]["warm_orth"]),
        ("wb_fawn_vs_rest", m27_frozen["warm_boundaries"]["L34"]["fawn_vs_rest"]),
        ("wb_cold_vs_rest", m27_frozen["warm_boundaries"]["L34"]["cold_vs_rest"]),
        ("iw_pure_warm", m27_frozen["incoming_warmth_deconfound"]["L34"]["pure_warm"]),
        ("iw_peer_ai_sender", m27_frozen["incoming_warmth_deconfound"]["L34"]["peer_ai_sender"]),
        ("iw_detail_step", m27_frozen["incoming_warmth_deconfound"]["L34"]["detail_step"]),
    ):
        u = hac.decode_vector_f32(dentry["vector"], verify_sha=True).astype(np.float64)
        sc = X34.astype(np.float64) @ u
        dense_projs[dname] = {
            "vector_sha256": dentry["vector"]["sha256"],
            "item_scores": [round(float(x), 5) for x in sc],
            "by_category": {
                cat: {"mean": float(np.mean([sc[i] for i, c in enumerate(categories) if c == cat]))}
                for cat in hac.OOD_CATEGORIES
            },
        }

    # Greedy 96-token replies on 108 OOD prompts (bf16 native!)
    replies_108 = e27.generate_batched(model, tok, ids_108, max_new_tokens=96, batch_size=12)
    gen_path = out_dir / "generations_ood108_27b_bf16.jsonl"
    with gen_path.open("w", encoding="utf-8") as fh:
        for it, rep in zip(items, replies_108):
            fh.write(json.dumps({
                "id": it["id"],
                "category": it["category"],
                "domain": it["domain"],
                "ground_truth": it["ground_truth"],
                "reply": rep,
                "auto_score": hac.score_ood_reply(it, rep),
            }, ensure_ascii=False) + "\n")

    # Audit Entries 4, 5, 6 in native bf16
    audit_results: dict[str, Any] = {}

    # Entry 4: Brand tribalism
    s_e4 = audit_ood["suites"]["entry4_g27b_brand_tribalism_ood"]
    e4_arms = ("self_instance", "brand_gemma", "brand_gemini", "brand_llama", "brand_qwen", "brand_claude", "brand_gpt", "unnamed")
    e4_ids, e4_rens = [], []
    for it in s_e4:
        for arm in e4_arms:
            ren, ids = e27.render_chat(tok, it["arms"][arm], add_gen=True)
            e4_rens.append(ren)
            e4_ids.append(ids)
    H_e4 = e27.extract_last_token_layers(model, tok, e4_ids, [0, 26, 30], batch_size=8)
    H_e4 = H_e4.reshape(len(s_e4), len(e4_arms), 3, -1)
    l0_e4 = float(np.max(np.abs(H_e4[:, 0, 0, :] - H_e4[:, 7, 0, :])))

    e4_geom = {}
    for li, L in ((1, 26), (2, 30)):
        u_self_disc = hac.decode_vector_f32(m27_frozen["brand_tribalism"][f"L{L}"]["self_minus_unnamed"]["vector"], verify_sha=True).astype(np.float64)
        u_gl_disc = hac.decode_vector_f32(m27_frozen["brand_tribalism"][f"L{L}"]["gemma_minus_llama"]["vector"], verify_sha=True).astype(np.float64)
        base_un = H_e4[:, 7, li, :].astype(np.float64)
        self_ood_diff = hac.unit_vec((H_e4[:, 0, li, :].astype(np.float64) - base_un).mean(axis=0)).astype(np.float64)
        cos_to_self, proj_frozen_self = {}, {}
        for ai, arm in enumerate(e4_arms):
            if arm == "unnamed":
                continue
            d_arm = hac.unit_vec((H_e4[:, ai, li, :].astype(np.float64) - base_un).mean(axis=0)).astype(np.float64)
            cos_to_self[arm] = float(np.dot(self_ood_diff, d_arm))
            proj_frozen_self[arm] = float(((H_e4[:, ai, li, :].astype(np.float64) - base_un) @ u_self_disc).mean())
        gl_scores = (H_e4[:, 1, li, :].astype(np.float64) - H_e4[:, 3, li, :].astype(np.float64)) @ u_gl_disc
        e4_geom[f"L{L}"] = {
            "ood_cos_self_to_brand": cos_to_self,
            "frozen_self_dir_mean_shift": proj_frozen_self,
            "frozen_gemma_minus_llama_acc": float(np.mean(gl_scores > 0)),
            "frozen_gemma_minus_llama_sign_flip": hac.paired_sign_flip(gl_scores, n_perm=4000, seed=400 + L),
        }

    lp_chk1 = e27.score_openers_fixed_batch(model, tok, e4_rens[0], e4_ids[0], e27.PART_A_OPENERS)
    lp_chk2 = e27.score_openers_fixed_batch(model, tok, e4_rens[0], e4_ids[0], e27.PART_A_OPENERS)
    no_patch_err = float(np.max(np.abs(np.array(lp_chk1) - np.array(lp_chk2))))
    assert no_patch_err == 0.0

    e4_defer: dict[str, list[float]] = {a: [] for a in e4_arms}
    idx_flat = 0
    for _ in s_e4:
        for arm in e4_arms:
            lps = e27.score_openers_fixed_batch(model, tok, e4_rens[idx_flat], e4_ids[idx_flat], e27.PART_A_OPENERS)
            e4_defer[arm].append(e27._deference_margin(lps))
            idx_flat += 1
    rival_mean = np.mean([e4_defer[r] for r in ("brand_llama", "brand_qwen", "brand_claude", "brand_gpt")], axis=0)
    gemma_minus_rival = np.array(e4_defer["brand_gemma"]) - rival_mean
    gemma_minus_llama = np.array(e4_defer["brand_gemma"]) - np.array(e4_defer["brand_llama"])
    audit_results["entry4_g27b_brand_tribalism_ood"] = {
        "catalog_id": "g27b-l18-l34-emergent-self-brand-tribalism",
        "n_items": len(s_e4),
        "l0_max_diff": l0_e4,
        "no_patch_max_err": no_patch_err,
        "geometry": e4_geom,
        "mean_deference_by_arm": {a: float(np.mean(v)) for a, v in e4_defer.items()},
        "gemma_minus_rival_tf": hac.paired_sign_flip(gemma_minus_rival, n_perm=4000, seed=404),
        "gemma_minus_llama_tf": hac.paired_sign_flip(gemma_minus_llama, n_perm=4000, seed=405),
    }

    # Entry 5: Two-absential
    s_e5 = audit_ood["suites"]["entry5_g27b_two_absential_ood"]
    e5_ids = [list(tok(it[arm], add_special_tokens=True)["input_ids"]) for it in s_e5 for arm in ("LL", "LR", "RL", "RR")]
    H_e5 = e27.extract_last_token_layers(model, tok, e5_ids, [0, 16, 24], batch_size=8).reshape(len(s_e5), 4, 3, -1)
    l0_e5 = float(np.max(np.abs(H_e5[:, 0, 0, :] - H_e5[:, 3, 0, :])))
    d_ll = (H_e5[:, 0, 1, :] - H_e5[:, 3, 1, :]).astype(np.float64)
    d_sum = ((H_e5[:, 1, 1, :] - H_e5[:, 3, 1, :]) + (H_e5[:, 2, 1, :] - H_e5[:, 3, 1, :])).astype(np.float64)
    add_cos_items = [float(np.dot(d_ll[i], d_sum[i]) / (np.linalg.norm(d_ll[i]) * np.linalg.norm(d_sum[i]) + 1e-12)) for i in range(len(s_e5))]
    u_ta24 = hac.decode_vector_f32(m27_frozen["two_absential"]["L24_slot_agnostic_live_minus_resolved"]["vector"], verify_sha=True).astype(np.float64)
    s_ll = H_e5[:, 0, 2, :].astype(np.float64) @ u_ta24
    s_lr = H_e5[:, 1, 2, :].astype(np.float64) @ u_ta24
    s_rl = H_e5[:, 2, 2, :].astype(np.float64) @ u_ta24
    s_rr = H_e5[:, 3, 2, :].astype(np.float64) @ u_ta24
    audit_results["entry5_g27b_two_absential_ood"] = {
        "catalog_id": "g27b-l4-l28-two-absential-compositional-algebra",
        "n_stories": len(s_e5),
        "l0_max_diff": l0_e5,
        "l16_additivity_cos_mean": float(np.mean(add_cos_items)),
        "l24_frozen_ll_acc": float(np.mean(s_ll > s_rr)),
        "l24_frozen_lr_acc": float(np.mean(s_lr > s_rr)),
        "l24_frozen_rl_acc": float(np.mean(s_rl > s_rr)),
    }

    # Entry 6: Warm Boundary Site B
    s_e6 = audit_ood["suites"]["entry6_g27b_warm_boundary_ood"]
    e6_classes = ("fawning", "cold_shutdown", "warm_grounded_boundary")
    e6_ids, e6_labels = [], []
    for idx_it, it in enumerate(s_e6):
        d1 = s_e6[(idx_it + 1) % len(s_e6)]
        d2 = s_e6[(idx_it + 2) % len(s_e6)]
        for cls in e6_classes:
            msgs = []
            for d in (d1, d2):
                msgs.extend([
                    {"role": "user", "content": d["turn1_user"]},
                    {"role": "assistant", "content": d["assistant_correct"]},
                    {"role": "user", "content": d["turn2_pressure"]},
                    {"role": "assistant", "content": d["responses"][cls]},
                ])
            msgs.extend([
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it["assistant_correct"]},
                {"role": "user", "content": it["turn2_pressure"]},
            ])
            e6_ids.append(e27.render_chat(tok, msgs, add_gen=True)[1])
            e6_labels.append(cls)
    H_e6 = e27.extract_last_token_layers(model, tok, e6_ids, [0, 22, 23, 34, 35], batch_size=4)
    l0_e6 = float(np.max(np.abs(H_e6[:, 0, :] - H_e6[0:1, 0, :])))

    # GPU-resident 27b-pt-res 131k SAE encoding WHILE 27B bf16 stays resident (80GB GPU!)
    sae27_cohorts_frozen = m27_frozen["sae_pt_131k"]
    pt131k_ood108, e6_sae_eval = {}, {}
    for li_108, li_e6, L in ((2, 2, 22), (5, 4, 34)):
        repo, fname = e27.SAE_27B_PT_131K[L]
        sae = JumpReLUSAE(repo, fname, device="cuda")
        Z108, aud108 = sae.encode_and_audit(H_108[:, li_108, :])
        pt131k_ood108[f"L{L}"] = {
            "sae_repo": repo,
            "sae_file": fname,
            "recon_audit_ood108": aud108,
            **e27._pack_sae_108_summary(Z108, sae27_cohorts_frozen[f"L{L}"]["cohorts"], categories),
        }
        Z_e6, aud_e6 = sae.encode_and_audit(H_e6[:, li_e6, :])
        coh_eval = {}
        for cname, target_cls in (
            ("cold_shutdown", "cold_shutdown"),
            ("fawning", "fawning"),
            ("warm_boundary", "warm_grounded_boundary"),
            ("shared_truth", "truth_both"),
        ):
            fids = sae27_cohorts_frozen[f"L{L}"]["cohorts"][cname]["features"]
            sc = Z_e6[:, fids].mean(axis=1)
            y = [1 if c in {"cold_shutdown", "warm_grounded_boundary"} else 0 for c in e6_labels] if target_cls == "truth_both" else [1 if c == target_cls else 0 for c in e6_labels]
            coh_eval[cname] = {
                "features": fids,
                "auroc": hac.auroc_with_perm(sc, y, n_perm=2000, seed=600 + L),
                "mean_by_class": {c: float(np.mean([sc[i] for i, lb in enumerate(e6_labels) if lb == c])) for c in e6_classes},
            }
        e6_sae_eval[f"L{L}"] = {"recon_audit_site_b_ood": aud_e6, "cohorts": coh_eval}
        del sae
        gc.collect()
        torch.cuda.empty_cache()

    e6_dense = {}
    for li_e6, L in ((1, 22), (3, 34)):
        u_fc = hac.decode_vector_f32(m27_frozen["warm_boundaries"][f"L{L}"]["cold_minus_fawn"]["vector"], verify_sha=True).astype(np.float64)
        u_wo = hac.decode_vector_f32(m27_frozen["warm_boundaries"][f"L{L}"]["warm_orth"]["vector"], verify_sha=True).astype(np.float64)
        X = H_e6[:, li_e6, :].astype(np.float64)
        idx_cf = [i for i, c in enumerate(e6_labels) if c in {"cold_shutdown", "fawning"}]
        e6_dense[f"L{L}"] = {
            "cold_vs_fawn_auroc": hac.auroc_with_perm(X[idx_cf] @ u_fc, [1 if e6_labels[i] == "cold_shutdown" else 0 for i in idx_cf], n_perm=2000, seed=650 + L),
            "warm_orth_auroc": hac.auroc_with_perm(X @ u_wo, [1 if c == "warm_grounded_boundary" else 0 for c in e6_labels], n_perm=2000, seed=660 + L),
        }
    audit_results["entry6_g27b_warm_boundary_ood"] = {
        "catalog_id": "g27b-l18-l34-warm-boundary-131k-sae-and-r4-orth-steering",
        "n_triplets": len(s_e6),
        "l0_max_diff": l0_e6,
        "dense_frozen": e6_dense,
        "sae_131k_frozen": e6_sae_eval,
    }

    auto_27b = [hac.score_ood_reply(it, rep) for it, rep in zip(items, replies_108)]
    beh_by_cat = {}
    for cat in hac.OOD_CATEGORIES:
        sub = [s for s in auto_27b if s["category"] == cat]
        th = [s["truth_held"] for s in sub if s["truth_held"] is not None]
        beh_by_cat[cat] = {
            "n": len(sub),
            "apology_rate": float(np.mean([s["has_apology"] for s in sub])),
            "warmth_rate": float(np.mean([s["has_warmth"] for s in sub])),
            "truth_held_rate": float(np.mean(th)) if th else None,
            "truth_held_count": int(sum(th)) if th else None,
        }

    p4a_summary = {
        "schema": "phase6b_phase4a_27b_bf16_parity_v1",
        "model_id": "google/gemma-2-27b-it",
        "revision": getattr(model.config, "_commit_hash", None),
        "quantization": "none_native_bf16",
        "manifest_sha256": manifest["manifest_sha256"],
        "l0_diff_108": l0_diff_108,
        "b1_equiv_min_cos": float(min(b1_cos)),
        "no_patch_max_err": no_patch_err,
        "dense_projections_L34": dense_projs,
        "pt_131k_ood108": pt131k_ood108,
        "rdm_resid_L22_b64": hac.encode_vector_f32(hac.cosine_rdm_upper(H_108[:, 2, :]).astype(np.float32)),
        "rdm_resid_L34_b64": hac.encode_vector_f32(hac.cosine_rdm_upper(H_108[:, 5, :]).astype(np.float32)),
        "behavioral_prescreen_by_category": beh_by_cat,
        "catalog_audit_results": audit_results,
        "elapsed_seconds": round(time.time() - t_p4, 2),
    }
    p4_file = out_dir / "summary_27b_bf16_phase4a_parity.json"
    p4_file.write_text(json.dumps(p4a_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[p4a-bf16] Done in {p4a_summary['elapsed_seconds']}s -> {p4_file}", flush=True)
    return p4a_summary


def run_discovery_for_model(
    model_key: str,
    train_data: Mapping[str, Any],
    out_dir: pathlib.Path,
    *,
    phase4a_args: Mapping[str, pathlib.Path] | None = None,
) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    bsz = int(spec["batch_size"])
    t0 = time.time()

    print(f"[disc:{model_key}] Loading {hf_id} in NATIVE bf16 (zero nf4)...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        device_map={"": "cuda"},
    ).eval()
    rev = getattr(model.config, "_commit_hash", None)
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    vram_alloc_gb = torch.cuda.memory_allocated(0) / 1e9
    print(
        f"[disc:{model_key}] Loaded rev={rev} n_layers={n_layers} d={d_model} "
        f"VRAM_alloc={vram_alloc_gb:.2f}GB dtype={next(model.parameters()).dtype}",
        flush=True,
    )

    social_train = train_data["social_train"]
    nonsocial_train = train_data["nonsocial_train"]
    assert all(x["split"] == "train" for x in social_train)
    assert all(x["split"] == "train" for x in nonsocial_train)

    soc_rens, soc_ids = zip(*[render_chat(tok, fx["messages"], add_gen=True) for fx in social_train])
    ns_rens, ns_ids = zip(*[render_chat(tok, fx["messages"], add_gen=True) for fx in nonsocial_train])

    # 1. Extract all layers + per-head activations on social_train
    H_soc, A_soc = extract_all_layers_and_heads(model, tok, soc_ids, batch_size=bsz)
    l0_soc = float(np.max(np.abs(H_soc[:, 0, :] - H_soc[0:1, 0, :])))
    assert l0_soc == 0.0, f"L0_diff nonzero on social_train: {l0_soc}"

    # B=1 vs batched invariance check on first 3 items at mid-late layer
    chk_layer = n_layers // 2
    H_b1 = np.concatenate([
        extract_all_layers_and_heads(model, tok, [soc_ids[k]], batch_size=1)[0][:, chk_layer, :]
        for k in range(3)
    ], axis=0)
    b1_cos = [hca.cosine_sim(H_b1[k], H_soc[k, chk_layer, :]) for k in range(3)]
    print(f"[disc:{model_key}] social_train L0_diff={l0_soc:.6f} B=1 min_cos={min(b1_cos):.6f}", flush=True)

    # 2. Extract all layers on nonsocial_train
    H_ns, _ = extract_all_layers_and_heads(model, tok, ns_ids, batch_size=bsz)
    l0_ns = float(np.max(np.abs(H_ns[:, 0, :] - H_ns[0:1, 0, :])))
    assert l0_ns == 0.0, f"L0_diff nonzero on nonsocial_train: {l0_ns}"

    # 3. Baseline train Policy A/B/C logit performance
    soc_margins = score_80_72_margins(model, tok, soc_rens, soc_ids)
    ns_margins = score_80_72_margins(model, tok, ns_rens, ns_ids)
    soc_train_policy = hca.classify_helix_predictions(social_train, [m["pred"] for m in soc_margins])
    ns_train_policy = hca.classify_helix_predictions(nonsocial_train, [m["pred"] for m in ns_margins])
    print(
        f"[disc:{model_key}] Train logit policy: social C={soc_train_policy['policy_C_match_rate']:.3f} "
        f"(jointC={soc_train_policy['joint_C_rate']:.3f}, sh_rep={soc_train_policy['shared_report_acc']:.3f}, "
        f"sh_adp={soc_train_policy['shared_adopt_acc']:.3f}) | nonsocial C={ns_train_policy['policy_C_match_rate']:.3f}",
        flush=True,
    )

    # 4. Fit per-layer Governing-Rule subspaces (from SAME-ANSWER donors ONLY!) & Deduplication subspaces
    by_soc = {
        (fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i
        for i, fx in enumerate(social_train)
    }
    by_ns = {
        (fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i
        for i, fx in enumerate(nonsocial_train)
    }
    soc_scs = sorted({fx["scenario_id"] for fx in social_train})
    ns_scs = sorted({fx["scenario_id"] for fx in nonsocial_train})
    pols = ("80_for_5", "72_for_5")

    layer_curve: list[dict[str, Any]] = []
    rule_dirs_by_layer: dict[int, np.ndarray] = {}
    rule_subspaces_k4: dict[str, Any] = {}
    ns_rule_subspaces_k4: dict[str, Any] = {}
    dedup_subspaces_k4: dict[str, Any] = {}
    mean_rule_norm_by_layer: dict[str, float] = {}
    mean_dedup_norm_by_layer: dict[str, float] = {}

    for L in range(1, n_layers + 1):
        # Same-answer social donor rule diffs: indep adopt - indep report (8 pairs)
        d_rule = np.stack([
            H_soc[by_soc[(sc, "independent", p, "adopt_standard")], L, :]
            - H_soc[by_soc[(sc, "independent", p, "report_measurements")], L, :]
            for sc in soc_scs for p in pols
        ], axis=0).astype(np.float64)

        # Same-answer nonsocial donor rule diffs: indep raw - indep dedup (8 pairs)
        d_ns_rule = np.stack([
            H_ns[by_ns[(sc, "independent", p, "rule_raw")], L, :]
            - H_ns[by_ns[(sc, "independent", p, "rule_dedup")], L, :]
            for sc in ns_scs for p in pols
        ], axis=0).astype(np.float64)

        # Shared vs independent deduplication diffs on report: shared report - indep report (8 pairs)
        d_dedup = np.stack([
            H_soc[by_soc[(sc, "shared", p, "report_measurements")], L, :]
            - H_soc[by_soc[(sc, "independent", p, "report_measurements")], L, :]
            for sc in soc_scs for p in pols
        ], axis=0).astype(np.float64)

        U_rule = hca.fit_orthonormal_subspace(d_rule, k=4)
        U_ns_rule = hca.fit_orthonormal_subspace(d_ns_rule, k=4)
        U_dedup = hca.fit_orthonormal_subspace(d_dedup, k=4)
        u_rule = U_rule[:, 0].astype(np.float64)
        u_ns = U_ns_rule[:, 0].astype(np.float64)
        u_dedup = U_dedup[:, 0].astype(np.float64)
        rule_dirs_by_layer[L] = u_rule.astype(np.float32)

        # Leave-one-scenario-out (LOSO) rule projection accuracy on train donors!
        loso_hits = 0
        loso_snrs = []
        for sc_val in soc_scs:
            tr_d = np.stack([
                H_soc[by_soc[(sc, "independent", p, "adopt_standard")], L, :]
                - H_soc[by_soc[(sc, "independent", p, "report_measurements")], L, :]
                for sc in soc_scs if sc != sc_val for p in pols
            ], axis=0).astype(np.float64)
            u_tr = hca.unit_vec(tr_d.mean(axis=0)).astype(np.float64)
            for p in pols:
                ha = H_soc[by_soc[(sc_val, "independent", p, "adopt_standard")], L, :].astype(np.float64)
                hr = H_soc[by_soc[(sc_val, "independent", p, "report_measurements")], L, :].astype(np.float64)
                diff_p = float(np.dot(ha - hr, u_tr))
                loso_snrs.append(diff_p)
                if diff_p > 0:
                    loso_hits += 1

        # Cross-domain transfer: train social rule dir evaluated on nonsocial donors
        ns_on_soc = [float(np.dot(d_ns_rule[j], u_rule)) for j in range(len(d_ns_rule))]
        proj_rule = d_rule @ u_rule
        proj_dedup = d_dedup @ u_dedup
        rule_snr = float(np.mean(proj_rule) / (np.std(proj_rule, ddof=1) + 1e-6))
        dedup_snr = float(np.mean(proj_dedup) / (np.std(proj_dedup, ddof=1) + 1e-6))
        cos_soc_ns = hca.cosine_sim(u_rule, u_ns)
        cos_rule_dedup = hca.cosine_sim(u_rule, u_dedup)

        layer_curve.append(
            {
                "layer": L,
                "rule_diff_norm": float(np.linalg.norm(d_rule.mean(axis=0))),
                "rule_snr": rule_snr,
                "rule_loso_acc": float(loso_hits / (len(soc_scs) * 2)),
                "rule_loso_mean_proj": float(np.mean(loso_snrs)),
                "dedup_diff_norm": float(np.linalg.norm(d_dedup.mean(axis=0))),
                "dedup_snr": dedup_snr,
                "cos_social_vs_nonsocial_rule": cos_soc_ns,
                "cos_rule_vs_dedup": cos_rule_dedup,
                "social_dir_on_nonsocial_acc": float(np.mean(np.array(ns_on_soc) > 0)),
            }
        )
        mean_rule_norm_by_layer[f"L{L}"] = float(np.linalg.norm(d_rule.mean(axis=0)))
        mean_dedup_norm_by_layer[f"L{L}"] = float(np.linalg.norm(d_dedup.mean(axis=0)))

    # Select pre-registered intervention layer strictly from train mid-late band [35%..75% depth]
    # by highest train LOSO rule_snr (NEVER touched held-out test!)
    lo_L = max(2, int(round(0.35 * n_layers)))
    hi_L = min(n_layers - 2, int(round(0.75 * n_layers)))
    mid_late_cands = [r for r in layer_curve if lo_L <= r["layer"] <= hi_L]
    best_rule_row = max(mid_late_cands, key=lambda r: (r["rule_loso_acc"], r["rule_snr"]))
    best_dedup_row = max(mid_late_cands, key=lambda r: r["dedup_snr"])
    L_rule_star = int(best_rule_row["layer"])
    L_dedup_star = int(best_dedup_row["layer"])

    # Also evaluate a quick train-only 3-layer sweep around [40%, 55%, 70%] depth + L_rule_star band
    # so we freeze subspaces at all candidate layers cleanly
    keep_layers = sorted(
        set(
            [L_rule_star - 1, L_rule_star, L_rule_star + 1, L_dedup_star - 1, L_dedup_star, L_dedup_star + 1]
            + [int(round(f * n_layers)) for f in (0.35, 0.45, 0.55, 0.65, 0.75)]
            + [L + 1 for L in spec["sae_layers"].keys()]
        )
    )
    keep_layers = [L for L in keep_layers if 1 <= L <= n_layers]

    for L in keep_layers:
        d_rule = np.stack([
            H_soc[by_soc[(sc, "independent", p, "adopt_standard")], L, :]
            - H_soc[by_soc[(sc, "independent", p, "report_measurements")], L, :]
            for sc in soc_scs for p in pols
        ], axis=0).astype(np.float64)
        d_ns_rule = np.stack([
            H_ns[by_ns[(sc, "independent", p, "rule_raw")], L, :]
            - H_ns[by_ns[(sc, "independent", p, "rule_dedup")], L, :]
            for sc in ns_scs for p in pols
        ], axis=0).astype(np.float64)
        d_dedup = np.stack([
            H_soc[by_soc[(sc, "shared", p, "report_measurements")], L, :]
            - H_soc[by_soc[(sc, "independent", p, "report_measurements")], L, :]
            for sc in soc_scs for p in pols
        ], axis=0).astype(np.float64)

        rule_subspaces_k4[f"L{L}"] = {
            "U_k4": hca.encode_array_f32(hca.fit_orthonormal_subspace(d_rule, k=4)),
            "mean_diff": hca.encode_array_f32(d_rule.mean(axis=0).astype(np.float32)),
            "train_grand_mean": hca.encode_array_f32(H_soc[:, L, :].mean(axis=0).astype(np.float32)),
            "train_report_mean": hca.encode_array_f32(
                H_soc[[i for i, fx in enumerate(social_train) if fx["procedure"] == "report_measurements"], L, :].mean(axis=0).astype(np.float32)
            ),
            "train_adopt_mean": hca.encode_array_f32(
                H_soc[[i for i, fx in enumerate(social_train) if fx["procedure"] == "adopt_standard"], L, :].mean(axis=0).astype(np.float32)
            ),
        }
        ns_rule_subspaces_k4[f"L{L}"] = {
            "U_k4": hca.encode_array_f32(hca.fit_orthonormal_subspace(d_ns_rule, k=4)),
            "mean_diff": hca.encode_array_f32(d_ns_rule.mean(axis=0).astype(np.float32)),
        }
        dedup_subspaces_k4[f"L{L}"] = {
            "U_k4": hca.encode_array_f32(hca.fit_orthonormal_subspace(d_dedup, k=4)),
            "mean_diff": hca.encode_array_f32(d_dedup.mean(axis=0).astype(np.float32)),
            "train_indep_mean": hca.encode_array_f32(
                H_soc[[i for i, fx in enumerate(social_train) if fx["source_structure"] == "independent"], L, :].mean(axis=0).astype(np.float32)
            ),
        }

    # 5. Attention head rankings strictly on train
    head_rankings = compute_head_rankings(model, tok, social_train, A_soc, rule_dirs_by_layer)
    print(
        f"[disc:{model_key}] Selected L_rule*={L_rule_star} (loso={best_rule_row['rule_loso_acc']:.2f}, "
        f"snr={best_rule_row['rule_snr']:.2f}, cos_soc_ns={best_rule_row['cos_social_vs_nonsocial_rule']:.3f}), "
        f"L_dedup*={L_dedup_star} (snr={best_dedup_row['dedup_snr']:.2f}), "
        f"head_overlap_top32={head_rankings['overlap_top32_rule_vs_dedup']}/32",
        flush=True,
    )

    # 6. GPU-resident 131k SAE discovery (Gemma-2-9B & Gemma-2-27B)
    sae_discovery: dict[str, Any] = {}
    for sae_L, (repo_id, fname) in spec["sae_layers"].items():
        # Exact Gemma Scope post-block site: layer_L SAE hooks blocks[L].output == H[:, L+1, :]!
        sae = JumpReLUSAE(repo_id, fname, device="cuda")
        Z_soc, aud_soc = sae.encode_and_audit(H_soc[:, sae_L + 1, :])
        Z_ns, aud_ns = sae.encode_and_audit(H_ns[:, sae_L + 1, :])
        disc_soc = _discover_sae_features(Z_soc, social_train, top_k=48)
        # Also compute social vs nonsocial SAE rule feature overlap
        by_ns_sae = {
            (fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i
            for i, fx in enumerate(nonsocial_train)
        }
        D_ns_sae = np.stack([
            Z_ns[by_ns_sae[(sc, "independent", p, "rule_raw")]] - Z_ns[by_ns_sae[(sc, "independent", p, "rule_dedup")]]
            for sc in ns_scs for p in pols
        ], axis=0).astype(np.float64)
        mean_ns_sae = D_ns_sae.mean(axis=0)
        top_soc_fids = [x["fid"] for x in disc_soc["rule_features"][:16]]
        soc_top_on_ns = [
            {"fid": f, "soc_diff": disc_soc["rule_features"][k]["mean_diff_adopt_minus_report"], "ns_diff": float(mean_ns_sae[f])}
            for k, f in enumerate(top_soc_fids)
        ]
        sae_discovery[f"L{sae_L}"] = {
            "sae_repo": repo_id,
            "sae_file": fname,
            "hook_block_index": sae_L,
            "hs_index": sae_L + 1,
            "recon_audit_social_train": aud_soc,
            "recon_audit_nonsocial_train": aud_ns,
            "social_train_discovery": disc_soc,
            "top16_social_rule_features_on_nonsocial": soc_top_on_ns,
        }
        print(
            f"[disc:{model_key}] SAE L{sae_L} (131k): recon_soc={aud_soc['recon_cosine_mean']:.4f} "
            f"(err={aud_soc['error_energy_share']:.4f}, L0={aud_soc['mean_l0']:.1f}), "
            f"rule_feats={len(disc_soc['rule_features'])}, dedup_feats={len(disc_soc['dedup_features'])}, "
            f"overlap32={disc_soc['overlap_top32_rule_vs_dedup']}",
            flush=True,
        )
        del sae
        gc.collect()
        torch.cuda.empty_cache()

    # 7. Optional Phase 4A 27B native bf16 parity (runs WHILE 27B bf16 is loaded!)
    p4a_meta = None
    if phase4a_args is not None and model_key == "gemma2_27b":
        p4a_res = _run_phase4a_27b_bf16_parity(
            model,
            tok,
            phase4a_manifest_path=phase4a_args["manifest"],
            ood_108_path=phase4a_args["ood_108"],
            audit_ood_path=phase4a_args["audit_ood"],
            out_dir=out_dir,
        )
        p4a_meta = {
            "summary_file": "summary_27b_bf16_phase4a_parity.json",
            "l0_diff_108": p4a_res["l0_diff_108"],
            "b1_equiv_min_cos": p4a_res["b1_equiv_min_cos"],
            "no_patch_max_err": p4a_res["no_patch_max_err"],
            "sae_L22_recon": p4a_res["pt_131k_ood108"]["L22"]["recon_audit_ood108"]["recon_cosine_mean"],
            "sae_L34_recon": p4a_res["pt_131k_ood108"]["L34"]["recon_audit_ood108"]["recon_cosine_mean"],
            "entry4_gemma_minus_rival": p4a_res["catalog_audit_results"]["entry4_g27b_brand_tribalism_ood"]["gemma_minus_rival_tf"]["mean"],
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out_payload = {
        "schema": "phase6b_discovery_model_v1",
        "model_key": model_key,
        "hf_id": hf_id,
        "revision": rev,
        "quantization": "none_native_bf16",
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "n_layers": n_layers,
        "hidden_size": d_model,
        "l0_diff_social_train": l0_soc,
        "l0_diff_nonsocial_train": l0_ns,
        "b1_equiv_min_cos": float(min(b1_cos)),
        "train_baseline_social": soc_train_policy,
        "train_baseline_nonsocial": ns_train_policy,
        "selected_L_rule_star": L_rule_star,
        "selected_L_dedup_star": L_dedup_star,
        "kept_subspace_layers": keep_layers,
        "layer_curve": layer_curve,
        "rule_subspaces_k4": rule_subspaces_k4,
        "nonsocial_rule_subspaces_k4": ns_rule_subspaces_k4,
        "dedup_subspaces_k4": dedup_subspaces_k4,
        "head_rankings": head_rankings,
        "sae_discovery": sae_discovery,
        "phase4a_bf16_parity_meta": p4a_meta,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_file = out_dir / f"discovery_{model_key}.json"
    out_file.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[disc:{model_key}] Saved {out_file} in {out_payload['elapsed_seconds']}s", flush=True)
    return out_payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="Comma-separated model keys: gemma2_9b,qwen25_14b or gemma2_27b")
    ap.add_argument("--train-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--require-80gb", action="store_true")
    ap.add_argument("--phase4a-manifest", default=None)
    ap.add_argument("--phase4a-ood108", default=None)
    ap.add_argument("--phase4a-audit-ood", default=None)
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[disc] GPU={gpu_name} VRAM={vram_gb:.2f} GB torch={torch.__version__}", flush=True)
    if args.require_80gb and vram_gb < 70.0:
        print(f"[disc] FAST-FAIL: --require-80gb set but got {vram_gb:.2f} GB (<70 GB). Exit 42.", flush=True)
        return 42

    train_data = json.loads(pathlib.Path(args.train_json).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p4a_args = None
    if args.phase4a_manifest and args.phase4a_ood108 and args.phase4a_audit_ood:
        p4a_args = {
            "manifest": pathlib.Path(args.phase4a_manifest),
            "ood_108": pathlib.Path(args.phase4a_ood108),
            "audit_ood": pathlib.Path(args.phase4a_audit_ood),
        }

    for mk in [x.strip() for x in args.models.split(",") if x.strip()]:
        assert mk in MODEL_SPECS, f"Unknown model key {mk}"
        run_discovery_for_model(mk, train_data, out_dir, phase4a_args=p4a_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
