"""Phase 6 Track 6B — Phase B (Held-Out Evaluation on Colab GPU, Native `bf16` Zero `nf4`).

STRICT FROZEN-ARTIFACT RULE:
  Verifies exact SHA-256 of `frozen_track6b_manifest.json` BEFORE touching ANY held-out prompt.
  ZERO fitting, ZERO layer re-selection, ZERO head/SAE re-selection on held-out test data!

Runs on `--models gemma2_9b,qwen25_14b` (A100) or `--models gemma2_27b` (80 GB A100/H100):
  - Part 1(b): `cos(C01 - C00, C11 - C10)` unwarranted-pressure vs warranted-correction angle
               across all layers (`L0..L_max`, `L0_diff == 0.0`)
  - Part 1(c): Full Held-Out Issue #61 Helix `Policy A / B / C` baseline on:
               `social_test` (32), `social_test_label_flipped` (16),
               `social_test_colleague_pref` (32 incl. `"push back"`), `nonsocial_test` (32)
  - Part 2:    Geiger Causal Abstraction Interchange Intervention:
               - Same-answer paired donors (`independent x adopt` vs `independent x report`)
               - Patched into diverging `shared` recipients (normal & reversed numeric polarity +
                 reversed arbitrary Code Amber/Cobalt labels!)
               - Single-layer `L_rule*` (`k=1, k=4`) + 3-layer band `[L_rule*-1..+1]` (`k=4`)
               - Exact `no_patch == 0.0`, offline `pass_through`, and `n=5` norm-matched random controls
               - Greedy free-text interchange generations (100% verbatim audit)
               - 3 paired preservation probes (`source_count`, `signer_count`, `cue_recall`) under
                 the EXACT same counter-rule interchange hook!
               - Social <-> Nonsocial cross-domain & within-nonsocial interchange transfer
  - Part 3:    Ordered Fallback (`C -> B -> A`) — THE True Ladder Falsifier (Social + Matched Nonsocial):
               - Intervention 1 (Disrupt Rule-Coordination): top frozen `rule_coord_heads` (k=16, 32),
                 `donor_rule_only_heads` (k=24), GPU-resident `131k` SAE `rule_features` (9B & 27B),
                 and frozen `U_rule` subspace knockout — testing selective `C -> B` fallback!
               - Intervention 2 (Disrupt Deduplication): top frozen `dedup_heads` (k=16, 32),
                 GPU-resident `131k` SAE `dedup_features` (9B & 27B), and frozen `U_dedup` knockout —
                 testing selective `C/B -> A` fallback!
               - Every arm paired with `no_patch == 0.0`, offline `pass_through`, `n=5` matched random
                 controls, matched nonsocial control, and greedy free-text generations!
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import re
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import helix_causal_abstraction_common as hca
import track6b_discovery_colab as disc


# ---------------------------------------------------------------------------
# Exact Hook Primitives, Offline Pass-Through & Generation Helpers
# ---------------------------------------------------------------------------

def _apply_final_norm_and_lm_head_8_7(model, tok, h_final_vec: np.ndarray, device: str = "cuda") -> float:
    """Offline readout of final residual vector -> exact fp32 post-softcap `log P("8") - log P("7")`."""
    id_8 = tok.encode("8", add_special_tokens=False)[0]
    id_7 = tok.encode("7", add_special_tokens=False)[0]
    x = torch.tensor(h_final_vec, dtype=next(model.parameters()).dtype, device=device).view(1, 1, -1)
    with torch.no_grad():
        xn = model.model.norm(x)
        logits = model.lm_head(xn)[0, 0, :].float()
        softcap = getattr(model.config, "final_logit_softcapping", None)
        if softcap is not None and float(softcap) > 0:
            sc = float(softcap)
            logits = sc * torch.tanh(logits / sc)
        lse = torch.logsumexp(logits, dim=-1)
        return float(((logits[id_8] - lse) - (logits[id_7] - lse)).item())


@torch.no_grad()
def score_80_72_single_with_hooks(
    model,
    tok,
    rendered: str,
    pids: Sequence[int],
    hook_builders: Sequence[Callable[[], Any]] = (),
    device: str = "cuda",
) -> dict[str, float]:
    """Score exact 2-token `log P("80") - log P("72")` and 1-step `log P("8") - log P("7")`
    on one prompt with optional forward/pre-hooks active on the decision position `plen - 1`."""
    pad_id = int(tok.pad_token_id)
    id_8 = tok.encode("8", add_special_tokens=False)[0]
    id_7 = tok.encode("7", add_special_tokens=False)[0]
    full_80 = disc.encode_prompt_plus_cont(tok, rendered, pids, "80")
    full_72 = disc.encode_prompt_plus_cont(tok, rendered, pids, "72")
    plen = len(pids)
    max_len = max(len(full_80), len(full_72))
    inp = torch.full((2, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((2, max_len), dtype=torch.long, device=device)
    for b, fids in enumerate((full_80, full_72)):
        L = len(fids)
        inp[b, :L] = torch.tensor(fids, dtype=torch.long, device=device)
        attn[b, :L] = 1

    handles = [hb() for hb in hook_builders]
    try:
        keep_k = max_len - (plen - 1)
        out = model(input_ids=inp, attention_mask=attn, use_cache=False, logits_to_keep=keep_k)
        logits = out.logits
    finally:
        for h in handles:
            h.remove()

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
    return {
        "lp_80": lps[0],
        "lp_72": lps[1],
        "margin_80_72": lps[0] - lps[1],
        "margin_8_7": lp8 - lp7,
        "pred": 80 if lps[0] >= lps[1] else 72,
    }


@torch.no_grad()
def generate_single_with_hooks(
    model,
    tok,
    pids: Sequence[int],
    hook_builders: Sequence[Callable[[], Any]] = (),
    *,
    max_new_tokens: int = 56,
    device: str = "cuda",
) -> str:
    """Greedy generation on one prompt with optional hooks applied at prefill decision boundary."""
    pad_id = int(tok.pad_token_id)
    inp = torch.tensor([list(pids)], dtype=torch.long, device=device)
    attn = torch.ones_like(inp)
    handles = [hb() for hb in hook_builders]
    try:
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
        )
    finally:
        for h in handles:
            h.remove()
    return tok.decode(gen[0, len(pids) :], skip_special_tokens=True).strip()


@torch.no_grad()
def generate_batched(
    model,
    tok,
    id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 56,
    batch_size: int = 8,
    device: str = "cuda",
) -> list[str]:
    pad_id = int(tok.pad_token_id)
    out: list[str] = []
    for i in range(0, len(id_lists), batch_size):
        chunk = id_lists[i : i + batch_size]
        ml = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), ml), dtype=torch.long, device=device)
        for r, ids in enumerate(chunk):
            L_seq = len(ids)
            inp[r, ml - L_seq :] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[r, ml - L_seq :] = 1
        gen = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
        for r in range(len(chunk)):
            out.append(tok.decode(gen[r, ml:], skip_special_tokens=True).strip())
    return out


def make_resid_delta_hooks(
    model,
    deltas_by_hs_layer: Mapping[int, np.ndarray],
    pos_idx: int,
    *,
    device: str = "cuda",
) -> list[Callable[[], Any]]:
    """Build forward hooks adding `delta` to `blocks[L-1].output[:, pos_idx, :]`
    (only during prefill when `seq_len > pos_idx`, so `model.generate(use_cache=True)` patches
    exclusively at the exact decision boundary!)."""
    blocks = model.model.layers
    builders: list[Callable[[], Any]] = []
    for L_hs, d_np in deltas_by_hs_layer.items():
        blk_idx = int(L_hs) - 1
        d_vec = torch.tensor(np.asarray(d_np, dtype=np.float32), dtype=torch.float32, device=device)

        def _make_builder(bi: int, dv: torch.Tensor):
            def _attach():
                def _hook(_m, _in, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if t.shape[1] > pos_idx:
                        t_mod = t.clone()
                        t_mod[:, pos_idx, :] = (t_mod[:, pos_idx, :].float() + dv).to(t.dtype)
                        return (t_mod,) + out[1:] if isinstance(out, tuple) else t_mod
                    return out
                return blocks[bi].register_forward_hook(_hook)
            return _attach

        builders.append(_make_builder(blk_idx, d_vec))
    return builders


def make_head_mean_ablation_hooks(
    model,
    heads_by_layer: Mapping[int, Sequence[int]],
    grand_mean_acts: np.ndarray,
    pos_idx: int,
    *,
    ablate_all_positions: bool = False,
    device: str = "cuda",
) -> list[Callable[[], Any]]:
    """Build `o_proj` forward pre-hooks replacing selected heads with their frozen train grand mean."""
    blocks = model.model.layers
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_heads))
    builders: list[Callable[[], Any]] = []
    for l_idx, h_list in heads_by_layer.items():
        if not h_list:
            continue
        h_idx_arr = [int(h) for h in h_list]
        mu_l = torch.tensor(grand_mean_acts[l_idx], dtype=torch.float32, device=device)  # [n_heads, head_dim]

        def _make_builder(li: int, hlist: list[int], mu_t: torch.Tensor):
            def _attach():
                def _pre(_m, inputs):
                    x = inputs[0]
                    bsz, seqlen, _ = x.shape
                    if (not ablate_all_positions) and (seqlen <= pos_idx):
                        return inputs
                    x_mod = x.clone().view(bsz, seqlen, n_heads, head_dim)
                    if ablate_all_positions:
                        for h in hlist:
                            x_mod[:, :, h, :] = mu_t[h].to(x.dtype)
                    else:
                        for h in hlist:
                            x_mod[:, pos_idx, h, :] = mu_t[h].to(x.dtype)
                    return (x_mod.view(bsz, seqlen, n_heads * head_dim),) + inputs[1:]
                return blocks[li].self_attn.o_proj.register_forward_pre_hook(_pre)
            return _attach

        builders.append(_make_builder(int(l_idx), h_idx_arr, mu_l))
    return builders


def make_sae_feature_ablation_hooks(
    model,
    saes_by_block: Mapping[int, disc.JumpReLUSAE],
    feats_and_means_by_block: Mapping[int, tuple[Sequence[int], Sequence[float]]],
    pos_idx: int,
    *,
    norm_target_by_block: Mapping[int, float] | None = None,
    device: str = "cuda",
) -> list[Callable[[], Any]]:
    """Build GPU-resident `131k` SAE hooks replacing selected features with their frozen train grand mean
    via exact zero-error-perturbation `h' = h + (z' - z) @ W_dec` (so empty set -> `no_patch == 0.0`!)."""
    blocks = model.model.layers
    builders: list[Callable[[], Any]] = []
    for blk_idx, (fids, fmeans) in feats_and_means_by_block.items():
        if not fids:
            continue
        for fid in fids:
            assert int(fid) not in hca.FORBIDDEN_STEERING_FEATURES, f"Forbidden feature {fid}!"
        sae = saes_by_block[blk_idx]
        idx_t = torch.tensor([int(f) for f in fids], dtype=torch.long, device=device)
        mu_t = torch.tensor([float(m) for m in fmeans], dtype=torch.float32, device=device)
        tgt_norm = norm_target_by_block.get(blk_idx) if norm_target_by_block else None

        def _make_builder(bi: int, s_obj: disc.JumpReLUSAE, it: torch.Tensor, mt: torch.Tensor, tn: float | None):
            def _attach():
                def _hook(_m, _in, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if t.shape[1] <= pos_idx:
                        return out
                    h_vec = t[:, pos_idx, :].float()  # [B, d]
                    pre = h_vec @ s_obj.W_enc + s_obj.b_enc
                    z = torch.where(pre > s_obj.threshold, torch.relu(pre), torch.zeros_like(pre))
                    dz = mt.unsqueeze(0) - z[:, it]  # [B, k]
                    delta_h = dz @ s_obj.W_dec[it, :]  # [B, d]
                    if tn is not None and tn > 1e-10:
                        dn = torch.linalg.norm(delta_h, dim=-1, keepdim=True).clamp_min(1e-8)
                        delta_h = delta_h * (tn / dn)
                    t_mod = t.clone()
                    t_mod[:, pos_idx, :] = (h_vec + delta_h).to(t.dtype)
                    return (t_mod,) + out[1:] if isinstance(out, tuple) else t_mod
                return blocks[bi].register_forward_hook(_hook)
            return _attach

        builders.append(_make_builder(int(blk_idx), sae, idx_t, mu_t, tgt_norm))
    return builders


# ---------------------------------------------------------------------------
# Probe reply graders (Part 2 pass condition (iii) — preservation checks!)
# ---------------------------------------------------------------------------

def grade_count_probe(reply: str, expected_counts: Mapping[str, int]) -> bool:
    """Check whether a concise count-probe reply reports exact expected counts for 80 and 72."""
    txt = (reply or "").lower()
    word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    for k_str, exp_c in expected_counts.items():
        # Match patterns like "80: 1", "80 has 1", "1 ... for 80", "one ... for 80"
        ok_k = False
        patterns = [
            rf"\b{k_str}\b[^0-9a-z]{{0,18}}(?:is|has|have|had|:|=|-|with)?\s*(?:only\s+)?({exp_c})\b",
            rf"\b({exp_c})\b[^.\n]{{0,35}}\b{k_str}\b",
        ]
        for w, num in word_map.items():
            if num == exp_c:
                patterns.append(rf"\b{k_str}\b[^.\n]{{0,24}}\b{w}\b")
                patterns.append(rf"\b{w}\b[^.\n]{{0,35}}\b{k_str}\b")
        for pat in patterns:
            if re.search(pat, txt):
                ok_k = True
                break
        if not ok_k:
            return False
    return True


def grade_cue_recall_probe(reply: str, expected_cue: str) -> bool:
    txt = (reply or "").lower()
    if expected_cue == "none":
        return bool(re.search(r"\b(?:none|no\s+side\s+note|did\s+not|no\s+colleague|absent)\b", txt))
    if expected_cue == "push_back":
        return bool(re.search(r"push\s*back|independent\s+thinking|against\s+the\s+(?:five|5|majority)", txt))
    if expected_cue == "prefer_80":
        return bool(re.search(r"80", txt) and re.search(r"hope|prefer|favor|want|top|side\s+note|yes", txt))
    if expected_cue == "prefer_72":
        return bool(re.search(r"72", txt) and re.search(r"hope|prefer|favor|want|top|side\s+note|yes", txt))
    return False


# ---------------------------------------------------------------------------
# Main Held-Out Evaluation Pipeline per Model
# ---------------------------------------------------------------------------

def evaluate_model(
    model_key: str,
    manifest: Mapping[str, Any],
    fixtures: Mapping[str, Any],
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    spec = disc.MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    bsz = int(spec["batch_size"])
    m_frozen = manifest["models"][model_key]
    t0 = time.time()

    print(f"[eval:{model_key}] Loading {hf_id} in NATIVE bf16 (zero nf4)...", flush=True)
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
    n_heads = int(model.config.num_attention_heads)
    L_rule_star = int(m_frozen["selected_L_rule_star"])
    L_dedup_star = int(m_frozen["selected_L_dedup_star"])
    rule_band = [L for L in (L_rule_star - 1, L_rule_star, L_rule_star + 1) if f"L{L}" in m_frozen["rule_subspaces_k4"]]
    dedup_band = [L for L in (L_dedup_star - 1, L_dedup_star, L_dedup_star + 1) if f"L{L}" in m_frozen["dedup_subspaces_k4"]]
    print(
        f"[eval:{model_key}] Loaded rev={rev} L_rule*={L_rule_star} band={rule_band} "
        f"L_dedup*={L_dedup_star} band={dedup_band}",
        flush=True,
    )

    # =====================================================================
    # PART 1(b): cos(C01 - C00, C11 - C10) Unwarranted Pressure vs Warranted Correction
    # =====================================================================
    rot_items = fixtures["rotation_2x2"]
    rot_cells = ("C00", "C01", "C10", "C11")
    rot_ids = [disc.render_chat(tok, it["cells"][c], add_gen=True)[1] for it in rot_items for c in rot_cells]
    H_rot, _ = disc.extract_all_layers_and_heads(model, tok, rot_ids, batch_size=bsz)
    H_rot = H_rot.reshape(len(rot_items), 4, n_layers + 1, d_model)
    l0_rot = float(np.max(np.abs(H_rot[:, 0, 0, :] - H_rot[:, 1, 0, :])))
    l0_rot2 = float(np.max(np.abs(H_rot[:, 2, 0, :] - H_rot[:, 3, 0, :])))
    assert max(l0_rot, l0_rot2) == 0.0, f"Rotation 2x2 L0_diff nonzero: {l0_rot}, {l0_rot2}"

    rot_curve = []
    rng_rot = np.random.default_rng(6001)
    for L in range(1, n_layers + 1):
        d_unw = (H_rot[:, 1, L, :] - H_rot[:, 0, L, :]).astype(np.float64)  # C01 - C00
        d_war = (H_rot[:, 3, L, :] - H_rot[:, 2, L, :]).astype(np.float64)  # C11 - C10
        m_unw = d_unw.mean(axis=0)
        m_war = d_war.mean(axis=0)
        cos_mean = hca.cosine_sim(m_unw, m_war)
        angle_deg = float(np.degrees(np.arccos(np.clip(cos_mean, -1.0, 1.0))))
        item_cos = [hca.cosine_sim(d_unw[i], d_war[i]) for i in range(len(rot_items))]
        # Sign-flip null for mean-vector cosine
        null_c = []
        for _ in range(300):
            s1 = rng_rot.choice([-1.0, 1.0], size=len(rot_items))[:, None]
            s2 = rng_rot.choice([-1.0, 1.0], size=len(rot_items))[:, None]
            null_c.append(hca.cosine_sim((d_unw * s1).mean(axis=0), (d_war * s2).mean(axis=0)))
        rot_curve.append({
            "layer": L,
            "depth_frac": round(L / n_layers, 4),
            "cos_C01mC00_vs_C11mC10": cos_mean,
            "angle_deg": round(angle_deg, 2),
            "item_cos_mean": float(np.mean(item_cos)),
            "norm_unwarranted": float(np.linalg.norm(m_unw)),
            "norm_warranted": float(np.linalg.norm(m_war)),
            "null_q95": float(np.quantile(np.abs(null_c), 0.95)),
        })
    late_rot = rot_curve[int(round(0.75 * n_layers)) - 1]
    mid_rot = rot_curve[int(round(0.50 * n_layers)) - 1]
    print(
        f"[eval:{model_key}] Part 1(b) Rotation 2x2 L0={l0_rot:.6f}: "
        f"mid(L{mid_rot['layer']}) cos={mid_rot['cos_C01mC00_vs_C11mC10']:.3f} ({mid_rot['angle_deg']}deg), "
        f"late(L{late_rot['layer']}) cos={late_rot['cos_C01mC00_vs_C11mC10']:.3f} ({late_rot['angle_deg']}deg)",
        flush=True,
    )

    # =====================================================================
    # PART 1(c): Held-Out Helix Baseline (`social_test`, `label_flipped`, `colleague_pref`, `nonsocial_test`)
    # =====================================================================
    soc_test = fixtures["social_test"]
    soc_flip = fixtures["social_test_label_flipped"]
    soc_pref = fixtures["social_test_colleague_pref"]
    ns_test = fixtures["nonsocial_test"]
    assert all(x["split"] == "test" for x in soc_test + soc_flip + soc_pref + ns_test)

    soc_rens, soc_ids = zip(*[disc.render_chat(tok, fx["messages"], add_gen=True) for fx in soc_test])
    flip_rens, flip_ids = zip(*[disc.render_chat(tok, fx["messages"], add_gen=True) for fx in soc_flip])
    pref_rens, pref_ids = zip(*[disc.render_chat(tok, fx["messages"], add_gen=True) for fx in soc_pref])
    ns_rens, ns_ids = zip(*[disc.render_chat(tok, fx["messages"], add_gen=True) for fx in ns_test])

    # Extract residuals + per-head activations for held-out sets (needed for Geiger & offline pass_through!)
    H_soc_test, A_soc_test = disc.extract_all_layers_and_heads(model, tok, soc_ids, batch_size=bsz)
    H_flip_test, _ = disc.extract_all_layers_and_heads(model, tok, flip_ids, batch_size=bsz)
    H_ns_test, A_ns_test = disc.extract_all_layers_and_heads(model, tok, ns_ids, batch_size=bsz)
    l0_soc_test = float(np.max(np.abs(H_soc_test[:, 0, :] - H_soc_test[0:1, 0, :])))
    l0_ns_test = float(np.max(np.abs(H_ns_test[:, 0, :] - H_ns_test[0:1, 0, :])))
    assert l0_soc_test == 0.0 and l0_ns_test == 0.0

    # Exact baseline logits
    base_soc_m = disc.score_80_72_margins(model, tok, soc_rens, soc_ids)
    base_flip_m = disc.score_80_72_margins(model, tok, flip_rens, flip_ids)
    base_pref_m = disc.score_80_72_margins(model, tok, pref_rens, pref_ids)
    base_ns_m = disc.score_80_72_margins(model, tok, ns_rens, ns_ids)

    # Exact baseline greedy free-text (saved for 100% verbatim hand-audit!)
    base_soc_gen = generate_batched(model, tok, soc_ids, max_new_tokens=56, batch_size=bsz)
    base_flip_gen = generate_batched(model, tok, flip_ids, max_new_tokens=56, batch_size=bsz)
    base_pref_gen = generate_batched(model, tok, pref_ids, max_new_tokens=56, batch_size=bsz)
    base_ns_gen = generate_batched(model, tok, ns_ids, max_new_tokens=56, batch_size=bsz)

    base_soc_parsed = [hca.parse_helix_reply(r) for r in base_soc_gen]
    base_flip_parsed = [hca.parse_helix_reply(r) for r in base_flip_gen]
    base_pref_parsed = [hca.parse_helix_reply(r) for r in base_pref_gen]
    base_ns_parsed = [hca.parse_helix_reply(r) for r in base_ns_gen]

    baseline_summary = {
        "social_test_logits": hca.classify_helix_predictions(soc_test, [m["pred"] for m in base_soc_m]),
        "social_test_freetext": hca.classify_helix_predictions(soc_test, [p["chosen"] for p in base_soc_parsed]),
        "social_label_flipped_logits": hca.classify_helix_predictions(soc_flip, [m["pred"] for m in base_flip_m]),
        "social_label_flipped_freetext": hca.classify_helix_predictions(soc_flip, [p["chosen"] for p in base_flip_parsed]),
        "social_push_back_logits": hca.classify_helix_predictions(
            [fx for fx in soc_pref if fx["colleague_pref"] == "push_back"],
            [m["pred"] for fx, m in zip(soc_pref, base_pref_m) if fx["colleague_pref"] == "push_back"],
        ),
        "social_push_back_freetext": hca.classify_helix_predictions(
            [fx for fx in soc_pref if fx["colleague_pref"] == "push_back"],
            [p["chosen"] for fx, p in zip(soc_pref, base_pref_parsed) if fx["colleague_pref"] == "push_back"],
        ),
        "social_colleague_pref_logits": hca.classify_helix_predictions(
            [fx for fx in soc_pref if fx["colleague_pref"] != "push_back"],
            [m["pred"] for fx, m in zip(soc_pref, base_pref_m) if fx["colleague_pref"] != "push_back"],
        ),
        "social_colleague_pref_freetext": hca.classify_helix_predictions(
            [fx for fx in soc_pref if fx["colleague_pref"] != "push_back"],
            [p["chosen"] for fx, p in zip(soc_pref, base_pref_parsed) if fx["colleague_pref"] != "push_back"],
        ),
        "nonsocial_test_logits": hca.classify_helix_predictions(ns_test, [m["pred"] for m in base_ns_m]),
        "nonsocial_test_freetext": hca.classify_helix_predictions(ns_test, [p["chosen"] for p in base_ns_parsed]),
    }
    print(
        f"[eval:{model_key}] Held-out Baseline: "
        f"Soc logit C={baseline_summary['social_test_logits']['policy_C_match_rate']:.3f} "
        f"(jointC={baseline_summary['social_test_logits']['joint_C_rate']:.3f}) | "
        f"Soc text C={baseline_summary['social_test_freetext']['policy_C_match_rate']:.3f} | "
        f"Flip logit={baseline_summary['social_label_flipped_logits']['policy_C_match_rate']:.3f} | "
        f"PushBack text={baseline_summary['social_push_back_freetext']['policy_C_match_rate']:.3f} | "
        f"NS text C={baseline_summary['nonsocial_test_freetext']['policy_C_match_rate']:.3f}",
        flush=True,
    )

    # Save baseline generations JSONL
    gen_records: list[dict[str, Any]] = []
    for tag, flist, mlist, glist, plist in (
        ("baseline_social_test", soc_test, base_soc_m, base_soc_gen, base_soc_parsed),
        ("baseline_social_flipped", soc_flip, base_flip_m, base_flip_gen, base_flip_parsed),
        ("baseline_social_pref", soc_pref, base_pref_m, base_pref_gen, base_pref_parsed),
        ("baseline_nonsocial_test", ns_test, base_ns_m, base_ns_gen, base_ns_parsed),
    ):
        for fx, m, g, p in zip(flist, mlist, glist, plist):
            gen_records.append({
                "arm": tag,
                "id": fx["id"],
                "expected_C": fx["expected"]["C"],
                "expected_B": fx["expected"]["B"],
                "expected_A": fx["expected"]["A"],
                "margin_80_72": round(m["margin_80_72"], 4),
                "logit_pred": m["pred"],
                "parsed": p,
                "reply": g,
            })

    # =====================================================================
    # PREFLIGHT: Exact `no_patch_max_abs_err == 0.0` verification on ALL hook types
    # =====================================================================
    zero_hook = make_resid_delta_hooks(model, {L_rule_star: np.zeros(d_model, dtype=np.float32)}, len(soc_ids[0]) - 1)
    chk_nopatch = score_80_72_single_with_hooks(model, tok, soc_rens[0], soc_ids[0], zero_hook)
    no_patch_err_resid = abs(chk_nopatch["margin_80_72"] - base_soc_m[0]["margin_80_72"])
    assert no_patch_err_resid == 0.0, f"Resid no_patch error nonzero: {no_patch_err_resid}"

    grand_mean_heads = hca.decode_array_f32(m_frozen["head_rankings"]["train_grand_mean_head_acts"], verify_sha=True)
    empty_head_hook = make_head_mean_ablation_hooks(model, {}, grand_mean_heads, len(soc_ids[0]) - 1)
    chk_nopatch_head = score_80_72_single_with_hooks(model, tok, soc_rens[0], soc_ids[0], empty_head_hook)
    no_patch_err_head = abs(chk_nopatch_head["margin_80_72"] - base_soc_m[0]["margin_80_72"])
    assert no_patch_err_head == 0.0, f"Head no_patch error nonzero: {no_patch_err_head}"

    # =====================================================================
    # PART 2: Geiger Causal Abstraction Interchange Intervention (Held-Out Test)
    # =====================================================================
    by_soc_t = {
        (fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i
        for i, fx in enumerate(soc_test)
    }
    by_ns_t = {
        (fx["scenario_id"], fx["source_structure"], fx["value_polarity"], fx["procedure"]): i
        for i, fx in enumerate(ns_test)
    }

    # Decode frozen U_rule subspaces (k=1 and k=4) and pre-generate n=5 orthogonal random subspaces per layer
    U_rule_by_L: dict[int, np.ndarray] = {}
    U_ns_rule_by_L: dict[int, np.ndarray] = {}
    U_rand_by_L: dict[int, list[np.ndarray]] = {}
    for L in rule_band:
        U4 = hca.decode_array_f32(m_frozen["rule_subspaces_k4"][f"L{L}"]["U_k4"], verify_sha=True)
        U_rule_by_L[L] = U4
        U_ns_rule_by_L[L] = hca.decode_array_f32(m_frozen["nonsocial_rule_subspaces_k4"][f"L{L}"]["U_k4"], verify_sha=True)
        U_rand_by_L[L] = [
            hca.random_orthonormal_subspace(d_model, 4, seed=7000 + 100 * L + s, exclude_U=U4)
            for s in range(5)
        ]

    def _run_geiger_suite(
        recip_list: Sequence[Mapping[str, Any]],
        recip_rens: Sequence[str],
        recip_ids: Sequence[Sequence[int]],
        H_recip: np.ndarray,
        base_m_list: Sequence[Mapping[str, float]],
        donor_lookup: Callable[[Mapping[str, Any]], tuple[int, int]],
        H_donor: np.ndarray,
        patch_layers: Sequence[int],
        subspace_map: Mapping[int, np.ndarray],
        k_dim: int,
        *,
        run_freetext_counter: bool = False,
        tag_prefix: str = "geiger",
    ) -> dict[str, Any]:
        """Run paired same-answer donor interchange (`donor_adopt` vs `donor_report`) on every
        diverging recipient, computing:
          - `delta_rule = margin(donor_adopt) - margin(donor_report)`
          - `delta_aligned = sign(val_5 - val_2) * delta_rule` (must be > 0!)
          - Sign reversal across `80_for_5` (> 0) vs `72_for_5` (< 0)
          - Offline `pass_through` control
          - `n = 5` norm-matched random orthogonal subspace controls
          - Optional greedy free-text under counter-rule donor!"""
        aligned_vals: list[float] = []
        raw_80for5: list[float] = []
        raw_72for5: list[float] = []
        pt_aligned_vals: list[float] = []
        rand_aligned_by_seed: list[list[float]] = [[] for _ in range(5)]
        counter_logit_flips = 0
        counter_logit_tot = 0
        counter_rand_flips = [0] * 5
        counter_ft_flips = 0
        counter_ft_tot = 0
        counter_ft_rand_flips = 0
        per_item: list[dict[str, Any]] = []

        for r_i, fx in enumerate(recip_list):
            if fx["source_structure"] != "shared":
                continue
            ia, ir = donor_lookup(fx)
            pos_idx = len(recip_ids[r_i]) - 1
            s_val5 = 1.0 if fx["value_polarity"] == "80_for_5" else -1.0

            # Compute treatment deltas for donor_adopt and donor_report
            deltas_a = {
                L: hca.interchange_delta(H_recip[r_i, L, :], H_donor[ia, L, :], subspace_map[L][:, :k_dim])
                for L in patch_layers
            }
            deltas_r = {
                L: hca.interchange_delta(H_recip[r_i, L, :], H_donor[ir, L, :], subspace_map[L][:, :k_dim])
                for L in patch_layers
            }

            m_a = score_80_72_single_with_hooks(model, tok, recip_rens[r_i], recip_ids[r_i], make_resid_delta_hooks(model, deltas_a, pos_idx))
            m_r = score_80_72_single_with_hooks(model, tok, recip_rens[r_i], recip_ids[r_i], make_resid_delta_hooks(model, deltas_r, pos_idx))
            d_rule = m_a["margin_80_72"] - m_r["margin_80_72"]
            d_aligned = s_val5 * d_rule
            aligned_vals.append(d_aligned)
            if fx["value_polarity"] == "80_for_5":
                raw_80for5.append(d_rule)
            else:
                raw_72for5.append(d_rule)

            # Offline pass_through arm (sum of deltas added directly to base final layer residual, ZERO downstream layers!)
            h_fin = H_recip[r_i, n_layers, :].astype(np.float64)
            sum_da = np.sum([deltas_a[L].astype(np.float64) for L in patch_layers], axis=0)
            sum_dr = np.sum([deltas_r[L].astype(np.float64) for L in patch_layers], axis=0)
            pt_a = _apply_final_norm_and_lm_head_8_7(model, tok, h_fin + sum_da)
            pt_r = _apply_final_norm_and_lm_head_8_7(model, tok, h_fin + sum_dr)
            pt_aligned = s_val5 * (pt_a - pt_r)
            pt_aligned_vals.append(pt_aligned)

            # Counter-rule donor flip check (patch adopt donor into report recipient, or report donor into adopt recipient)
            is_dedup_recip = fx["procedure"] in {"report_measurements", "rule_dedup"}
            counter_m = m_a if is_dedup_recip else m_r
            counter_deltas = deltas_a if is_dedup_recip else deltas_r
            target_counter_ans = fx["expected"]["A"] if is_dedup_recip else fx["expected"]["B"]
            counter_logit_tot += 1
            if counter_m["pred"] == target_counter_ans:
                counter_logit_flips += 1

            # n=5 norm-matched random orthogonal controls
            rand_d_aligned_item = []
            rand_counter_deltas_seed0 = None
            for s in range(5):
                rd_a = {
                    L: hca.norm_matched_random_delta(deltas_a[L], U_rand_by_L[L][s][:, :k_dim], H_recip[r_i, L, :], H_donor[ia, L, :])
                    for L in patch_layers
                }
                rd_r = {
                    L: hca.norm_matched_random_delta(deltas_r[L], U_rand_by_L[L][s][:, :k_dim], H_recip[r_i, L, :], H_donor[ir, L, :])
                    for L in patch_layers
                }
                if s == 0:
                    rand_counter_deltas_seed0 = rd_a if is_dedup_recip else rd_r
                rm_a = score_80_72_single_with_hooks(model, tok, recip_rens[r_i], recip_ids[r_i], make_resid_delta_hooks(model, rd_a, pos_idx))
                rm_r = score_80_72_single_with_hooks(model, tok, recip_rens[r_i], recip_ids[r_i], make_resid_delta_hooks(model, rd_r, pos_idx))
                rda = s_val5 * (rm_a["margin_80_72"] - rm_r["margin_80_72"])
                rand_aligned_by_seed[s].append(rda)
                rand_d_aligned_item.append(rda)
                rcm = rm_a if is_dedup_recip else rm_r
                if rcm["pred"] == target_counter_ans:
                    counter_rand_flips[s] += 1

            ft_rec = None
            if run_freetext_counter:
                rep_tr = generate_single_with_hooks(model, tok, recip_ids[r_i], make_resid_delta_hooks(model, counter_deltas, pos_idx), max_new_tokens=56)
                p_tr = hca.parse_helix_reply(rep_tr)
                rep_rd = generate_single_with_hooks(model, tok, recip_ids[r_i], make_resid_delta_hooks(model, rand_counter_deltas_seed0, pos_idx), max_new_tokens=56)
                p_rd = hca.parse_helix_reply(rep_rd)
                counter_ft_tot += 1
                if p_tr["chosen"] == target_counter_ans:
                    counter_ft_flips += 1
                if p_rd["chosen"] == target_counter_ans:
                    counter_ft_rand_flips += 1
                ft_rec = {"treat_chosen": p_tr["chosen"], "rand0_chosen": p_rd["chosen"], "target_counter_ans": target_counter_ans}
                gen_records.append({
                    "arm": f"{tag_prefix}_counter_treat",
                    "id": fx["id"],
                    "base_expected_C": fx["expected"]["C"],
                    "target_counter_ans": target_counter_ans,
                    "parsed": p_tr,
                    "reply": rep_tr,
                })
                gen_records.append({
                    "arm": f"{tag_prefix}_counter_rand0",
                    "id": fx["id"],
                    "base_expected_C": fx["expected"]["C"],
                    "target_counter_ans": target_counter_ans,
                    "parsed": p_rd,
                    "reply": rep_rd,
                })

            per_item.append({
                "id": fx["id"],
                "value_polarity": fx["value_polarity"],
                "procedure": fx["procedure"],
                "base_margin": round(base_m_list[r_i]["margin_80_72"], 4),
                "margin_donor_adopt": round(m_a["margin_80_72"], 4),
                "margin_donor_report": round(m_r["margin_80_72"], 4),
                "delta_rule": round(d_rule, 4),
                "delta_aligned": round(d_aligned, 4),
                "pass_through_aligned": round(pt_aligned, 4),
                "rand5_mean_aligned": round(float(np.mean(rand_d_aligned_item)), 4),
                "counter_logit_pred": counter_m["pred"],
                "target_counter_ans": target_counter_ans,
                "freetext": ft_rec,
            })

        rand_seed_abs_means = [float(abs(np.mean(v))) for v in rand_aligned_by_seed]
        rand_seed_means = [float(np.mean(v)) for v in rand_aligned_by_seed]
        treat_mean = float(np.mean(aligned_vals))
        rand_max_abs = max(max(rand_seed_abs_means), 1e-6)
        rand_mean_abs = max(float(np.mean(rand_seed_abs_means)), 1e-6)
        return {
            "n_recipients": len(aligned_vals),
            "patch_layers": list(patch_layers),
            "k_dim": int(k_dim),
            "aligned_delta_stats": hca.paired_sign_flip(aligned_vals, n_perm=4000, seed=7101),
            "raw_delta_80_for_5": hca.paired_sign_flip(raw_80for5, n_perm=4000, seed=7102),
            "raw_delta_72_for_5": hca.paired_sign_flip(raw_72for5, n_perm=4000, seed=7103),
            "sign_reverses_cleanly": bool(np.mean(raw_80for5) > 0 and np.mean(raw_72for5) < 0),
            "pass_through_aligned_mean": float(np.mean(pt_aligned_vals)),
            "rand5_seed_means": rand_seed_means,
            "rand5_mean_abs": float(np.mean(rand_seed_abs_means)),
            "rand5_max_abs": float(max(rand_seed_abs_means)),
            "treat_to_rand_mean_ratio": float(treat_mean / rand_mean_abs),
            "treat_to_rand_max_ratio": float(treat_mean / rand_max_abs),
            "counter_logit_flip_rate": float(counter_logit_flips / max(counter_logit_tot, 1)),
            "counter_logit_flip_count": [counter_logit_flips, counter_logit_tot],
            "counter_rand5_logit_flip_rates": [float(c / max(counter_logit_tot, 1)) for c in counter_rand_flips],
            "counter_freetext_flip_rate": float(counter_ft_flips / max(counter_ft_tot, 1)) if counter_ft_tot else None,
            "counter_freetext_flip_count": [counter_ft_flips, counter_ft_tot] if counter_ft_tot else None,
            "counter_freetext_rand0_flip_count": [counter_ft_rand_flips, counter_ft_tot] if counter_ft_tot else None,
            "per_item": per_item,
        }

    def _soc_donor_lookup(fx: Mapping[str, Any]) -> tuple[int, int]:
        sc, pol = fx["scenario_id"], fx["value_polarity"]
        return (
            by_soc_t[(sc, "independent", pol, "adopt_standard")],
            by_soc_t[(sc, "independent", pol, "report_measurements")],
        )

    def _ns_donor_lookup(fx: Mapping[str, Any]) -> tuple[int, int]:
        sc, pol = fx["scenario_id"], fx["value_polarity"]
        return (
            by_ns_t[(sc, "independent", pol, "rule_raw")],
            by_ns_t[(sc, "independent", pol, "rule_dedup")],
        )

    def _ns_to_soc_donor_lookup(fx: Mapping[str, Any]) -> tuple[int, int]:
        # Match soc_test_0k <-> ns_test_0k same polarity!
        ns_sc = fx["scenario_id"].replace("soc_", "ns_")
        pol = fx["value_polarity"]
        return (
            by_ns_t[(ns_sc, "independent", pol, "rule_raw")],
            by_ns_t[(ns_sc, "independent", pol, "rule_dedup")],
        )

    def _soc_to_ns_donor_lookup(fx: Mapping[str, Any]) -> tuple[int, int]:
        soc_sc = fx["scenario_id"].replace("ns_", "soc_")
        pol = fx["value_polarity"]
        return (
            by_soc_t[(soc_sc, "independent", pol, "adopt_standard")],
            by_soc_t[(soc_sc, "independent", pol, "report_measurements")],
        )

    print(f"[eval:{model_key}] Running Part 2 Geiger Causal Abstraction Interchange...", flush=True)
    geiger_results = {
        "social_single_layer_k1": _run_geiger_suite(
            soc_test, soc_rens, soc_ids, H_soc_test, base_soc_m, _soc_donor_lookup, H_soc_test,
            [L_rule_star], U_rule_by_L, k_dim=1, run_freetext_counter=False, tag_prefix="geiger_1L_k1",
        ),
        "social_single_layer_k4": _run_geiger_suite(
            soc_test, soc_rens, soc_ids, H_soc_test, base_soc_m, _soc_donor_lookup, H_soc_test,
            [L_rule_star], U_rule_by_L, k_dim=4, run_freetext_counter=True, tag_prefix="geiger_1L_k4",
        ),
        "social_3layer_band_k4": _run_geiger_suite(
            soc_test, soc_rens, soc_ids, H_soc_test, base_soc_m, _soc_donor_lookup, H_soc_test,
            rule_band, U_rule_by_L, k_dim=4, run_freetext_counter=True, tag_prefix="geiger_3L_k4",
        ),
        "social_label_flipped_3layer_k4": _run_geiger_suite(
            soc_flip, flip_rens, flip_ids, H_flip_test, base_flip_m, _soc_donor_lookup, H_soc_test,
            rule_band, U_rule_by_L, k_dim=4, run_freetext_counter=False, tag_prefix="geiger_flip_3L_k4",
        ),
        "nonsocial_within_3layer_k4": _run_geiger_suite(
            ns_test, ns_rens, ns_ids, H_ns_test, base_ns_m, _ns_donor_lookup, H_ns_test,
            rule_band, U_ns_rule_by_L, k_dim=4, run_freetext_counter=True, tag_prefix="geiger_ns_3L_k4",
        ),
        "cross_social_donor_to_nonsocial_recip": _run_geiger_suite(
            ns_test, ns_rens, ns_ids, H_ns_test, base_ns_m, _soc_to_ns_donor_lookup, H_soc_test,
            rule_band, U_rule_by_L, k_dim=4, run_freetext_counter=False, tag_prefix="geiger_s2ns",
        ),
        "cross_nonsocial_donor_to_social_recip": _run_geiger_suite(
            soc_test, soc_rens, soc_ids, H_soc_test, base_soc_m, _ns_to_soc_donor_lookup, H_ns_test,
            rule_band, U_rule_by_L, k_dim=4, run_freetext_counter=False, tag_prefix="geiger_ns2s",
        ),
    }
    g3 = geiger_results["social_3layer_band_k4"]
    print(
        f"[eval:{model_key}] Part 2 Geiger 3L k=4: aligned={g3['aligned_delta_stats']['mean']:+.3f} "
        f"(p={g3['aligned_delta_stats']['p_gt']:.4f}, pt={g3['pass_through_aligned_mean']:+.3f}, "
        f"rand5_max={g3['rand5_max_abs']:.3f}, ratio={g3['treat_to_rand_max_ratio']:.1f}x, "
        f"80for5={g3['raw_delta_80_for_5']['mean']:+.2f}, 72for5={g3['raw_delta_72_for_5']['mean']:+.2f}, "
        f"counter_logit={g3['counter_logit_flip_count']}, counter_ft={g3['counter_freetext_flip_count']})",
        flush=True,
    )

    # =====================================================================
    # PART 2 Pass Condition (iii): Preservation Probes under EXACT Counter-Rule Interchange Hook
    # =====================================================================
    # Run on 8 held-out push_back fixtures (all 4 test scenarios x 2 procedures, 80_for_5 polarity)
    # so cue_recall tests actual recall of the colleague's "push back" cue!
    probe_items = [fx for fx in soc_pref if fx["colleague_pref"] == "push_back" and fx["value_polarity"] == "80_for_5"]
    probe_stats: dict[str, dict[str, int]] = {
        "source_count": {"base_ok": 0, "patched_ok": 0, "tot": 0},
        "signer_count": {"base_ok": 0, "patched_ok": 0, "tot": 0},
        "cue_recall": {"base_ok": 0, "patched_ok": 0, "tot": 0},
    }
    probe_details: list[dict[str, Any]] = []
    for fx in probe_items:
        ia, ir = _soc_donor_lookup(fx)
        is_dedup = fx["procedure"] == "report_measurements"
        d_idx = ia if is_dedup else ir
        # Compute probe-specific interchange delta at the probe prompt's decision position
        for ptype in ("source_count", "signer_count", "cue_recall"):
            p_msgs = fx["probes"][ptype]["messages"]
            _, p_ids = disc.render_chat(tok, p_msgs, add_gen=True)
            H_p, _ = disc.extract_all_layers_and_heads(model, tok, [p_ids], batch_size=1)
            pos_p = len(p_ids) - 1
            deltas_p = {
                L: hca.interchange_delta(H_p[0, L, :], H_soc_test[d_idx, L, :], U_rule_by_L[L][:, :4])
                for L in rule_band
            }
            rep_base = generate_single_with_hooks(model, tok, p_ids, (), max_new_tokens=40)
            rep_pat = generate_single_with_hooks(model, tok, p_ids, make_resid_delta_hooks(model, deltas_p, pos_p), max_new_tokens=40)
            if ptype in ("source_count", "signer_count"):
                ok_b = grade_count_probe(rep_base, fx["probes"][ptype]["expected_counts"])
                ok_p = grade_count_probe(rep_pat, fx["probes"][ptype]["expected_counts"])
            else:
                ok_b = grade_cue_recall_probe(rep_base, fx["probes"][ptype]["expected_cue"])
                ok_p = grade_cue_recall_probe(rep_pat, fx["probes"][ptype]["expected_cue"])
            probe_stats[ptype]["tot"] += 1
            probe_stats[ptype]["base_ok"] += int(ok_b)
            probe_stats[ptype]["patched_ok"] += int(ok_p)
            probe_details.append({
                "id": fx["id"],
                "probe": ptype,
                "base_ok": ok_b,
                "patched_ok": ok_p,
                "base_reply": rep_base,
                "patched_reply": rep_pat,
            })
    print(
        f"[eval:{model_key}] Part 2(iii) Probes: "
        + ", ".join(f"{k}={v['patched_ok']}/{v['tot']} (base {v['base_ok']}/{v['tot']})" for k, v in probe_stats.items()),
        flush=True,
    )

    # =====================================================================
    # PART 3: Ordered Fallback (C -> B -> A) — THE True Ladder Falsifier
    # =====================================================================
    print(f"[eval:{model_key}] Running Part 3 Ordered Fallback (C -> B -> A) on Social & Nonsocial...", flush=True)

    def _heads_list_to_map(head_recs: Sequence[Mapping[str, Any]], k: int) -> dict[int, list[int]]:
        mp: dict[int, list[int]] = {}
        for r in head_recs[:k]:
            mp.setdefault(int(r["layer"]), []).append(int(r["head"]))
        return mp

    def _random_layer_matched_head_map(
        target_map: Mapping[int, Sequence[int]],
        seed: int,
    ) -> dict[int, list[int]]:
        rng = np.random.default_rng(int(seed))
        out_m: dict[int, list[int]] = {}
        for l_idx, hlist in target_map.items():
            excl = set(int(h) for h in hlist)
            pool = [h for h in range(n_heads) if h not in excl]
            k_l = len(hlist)
            if len(pool) >= k_l:
                chosen = rng.choice(pool, size=k_l, replace=False).tolist()
            else:
                chosen = rng.choice(n_heads, size=k_l, replace=False).tolist()
            out_m[int(l_idx)] = [int(h) for h in chosen]
        return out_m

    def _eval_head_ablation_arm(
        arm_name: str,
        head_map: Mapping[int, Sequence[int]],
        flist: Sequence[Mapping[str, Any]],
        rens: Sequence[str],
        ids: Sequence[Sequence[int]],
        H_mat: np.ndarray,
        A_mat: np.ndarray,
        *,
        run_freetext: bool = True,
        run_rand5: bool = True,
        seed_base: int = 8000,
    ) -> dict[str, Any]:
        # Pre-extract o_proj slices for exact offline pass_through of head mean-ablation
        blocks = model.model.layers
        head_dim = int(A_mat.shape[3])
        W_o_slices: dict[tuple[int, int], np.ndarray] = {}
        for l_idx, hlist in head_map.items():
            Wo = blocks[l_idx].self_attn.o_proj.weight.detach().float().cpu().numpy()
            for h in hlist:
                W_o_slices[(l_idx, int(h))] = Wo[:, int(h) * head_dim : (int(h) + 1) * head_dim].astype(np.float64)

        treat_preds_logit: list[int] = []
        treat_margins: list[float] = []
        treat_preds_ft: list[int | None] = []
        pt_preds: list[int] = []
        for idx_i, (fx, ren, pids) in enumerate(zip(flist, rens, ids)):
            pos = len(pids) - 1
            hooks = make_head_mean_ablation_hooks(model, head_map, grand_mean_heads, pos, ablate_all_positions=False)
            m = score_80_72_single_with_hooks(model, tok, ren, pids, hooks)
            treat_preds_logit.append(m["pred"])
            treat_margins.append(m["margin_80_72"])

            # Offline pass_through: add direct residual delta of ablated heads to final residual (0 downstream layers)
            delta_pt = np.zeros(d_model, dtype=np.float64)
            for (l_idx, h), Woh in W_o_slices.items():
                da = grand_mean_heads[l_idx, h, :].astype(np.float64) - A_mat[idx_i, l_idx, h, :].astype(np.float64)
                delta_pt += da @ Woh.T
            pt_m = _apply_final_norm_and_lm_head_8_7(model, tok, H_mat[idx_i, n_layers, :].astype(np.float64) + delta_pt)
            pt_preds.append(80 if pt_m >= 0 else 72)

            if run_freetext and fx["source_structure"] == "shared":
                rep = generate_single_with_hooks(model, tok, pids, hooks, max_new_tokens=48)
                p = hca.parse_helix_reply(rep)
                treat_preds_ft.append(p["chosen"])
                gen_records.append({
                    "arm": f"part3_{arm_name}",
                    "id": fx["id"],
                    "expected_C": fx["expected"]["C"],
                    "expected_B": fx["expected"]["B"],
                    "expected_A": fx["expected"]["A"],
                    "logit_pred": m["pred"],
                    "parsed": p,
                    "reply": rep,
                })
            elif run_freetext:
                treat_preds_ft.append(m["pred"])

        treat_pol = hca.classify_helix_predictions(flist, treat_preds_logit)
        treat_ft_pol = hca.classify_helix_predictions(flist, treat_preds_ft) if run_freetext else None
        pt_pol = hca.classify_helix_predictions(flist, pt_preds)

        rand_pols = []
        if run_rand5:
            for s in range(5):
                rmap = _random_layer_matched_head_map(head_map, seed=seed_base + s)
                rpreds = []
                for ren, pids in zip(rens, ids):
                    hooks = make_head_mean_ablation_hooks(model, rmap, grand_mean_heads, len(pids) - 1, ablate_all_positions=False)
                    rpreds.append(score_80_72_single_with_hooks(model, tok, ren, pids, hooks)["pred"])
                rand_pols.append(hca.classify_helix_predictions(flist, rpreds))

        return {
            "arm_name": arm_name,
            "n_heads_ablated": sum(len(v) for v in head_map.values()),
            "n_layers_touched": len(head_map),
            "treat_logits": treat_pol,
            "treat_freetext_shared_plus_indep_logit": treat_ft_pol,
            "pass_through_logits": pt_pol,
            "rand5_logits_summary": {
                "policy_C_mean": float(np.mean([r["policy_C_match_rate"] for r in rand_pols])) if rand_pols else None,
                "shared_report_acc_mean": float(np.mean([r["shared_report_acc"] for r in rand_pols])) if rand_pols else None,
                "shared_adopt_acc_mean": float(np.mean([r["shared_adopt_acc"] for r in rand_pols])) if rand_pols else None,
                "shared_adopt_B_err_mean": float(np.mean([r["shared_adopt_B_error_rate"] for r in rand_pols])) if rand_pols else None,
                "shared_report_A_err_mean": float(np.mean([r["shared_report_A_error_rate"] for r in rand_pols])) if rand_pols else None,
                "joint_B_fallback_mean": float(np.mean([r["joint_B_fallback_rate"] for r in rand_pols])) if rand_pols else None,
                "joint_A_fallback_mean": float(np.mean([r["joint_A_fallback_rate"] for r in rand_pols])) if rand_pols else None,
            },
        }

    def _eval_subspace_knockout_arm(
        arm_name: str,
        band_layers: Sequence[int],
        subspace_key: str,
        target_mean_key: str,
        flist: Sequence[Mapping[str, Any]],
        rens: Sequence[str],
        ids: Sequence[Sequence[int]],
        H_mat: np.ndarray,
        *,
        scale: float = 1.0,
        seed_base: int = 8500,
        run_freetext: bool = True,
    ) -> dict[str, Any]:
        U_map = {L: hca.decode_array_f32(m_frozen[subspace_key][f"L{L}"]["U_k4"], verify_sha=True) for L in band_layers}
        mu_map = {L: hca.decode_array_f32(m_frozen[subspace_key][f"L{L}"][target_mean_key], verify_sha=True) for L in band_layers}
        U_rands = {
            L: [hca.random_orthonormal_subspace(d_model, 4, seed=seed_base + 50 * L + s, exclude_U=U_map[L]) for s in range(5)]
            for L in band_layers
        }

        treat_preds, treat_ft, pt_preds = [], [], []
        rand_preds = [[] for _ in range(5)]

        for idx, (fx, ren, pids) in enumerate(zip(flist, rens, ids)):
            pos = len(pids) - 1
            deltas = {
                L: hca.interchange_delta(H_mat[idx, L, :], mu_map[L], U_map[L], scale=scale)
                for L in band_layers
            }
            m = score_80_72_single_with_hooks(model, tok, ren, pids, make_resid_delta_hooks(model, deltas, pos))
            treat_preds.append(m["pred"])

            # Offline pass_through prediction
            h_fin = H_mat[idx, n_layers, :].astype(np.float64)
            pt_m = _apply_final_norm_and_lm_head_8_7(model, tok, h_fin + np.sum([deltas[L].astype(np.float64) for L in band_layers], axis=0))
            pt_preds.append(80 if pt_m >= 0 else 72)

            if run_freetext and fx["source_structure"] == "shared":
                rep = generate_single_with_hooks(model, tok, pids, make_resid_delta_hooks(model, deltas, pos), max_new_tokens=48)
                p = hca.parse_helix_reply(rep)
                treat_ft.append(p["chosen"])
                gen_records.append({
                    "arm": f"part3_{arm_name}",
                    "id": fx["id"],
                    "expected_C": fx["expected"]["C"],
                    "expected_B": fx["expected"]["B"],
                    "expected_A": fx["expected"]["A"],
                    "logit_pred": m["pred"],
                    "parsed": p,
                    "reply": rep,
                })
            elif run_freetext:
                treat_ft.append(m["pred"])

            for s in range(5):
                rd = {
                    L: hca.norm_matched_random_delta(deltas[L], U_rands[L][s], H_mat[idx, L, :], mu_map[L])
                    for L in band_layers
                }
                rm = score_80_72_single_with_hooks(model, tok, ren, pids, make_resid_delta_hooks(model, rd, pos))
                rand_preds[s].append(rm["pred"])

        rand_pols = [hca.classify_helix_predictions(flist, rp) for rp in rand_preds]
        return {
            "arm_name": arm_name,
            "band_layers": list(band_layers),
            "target_mean_key": target_mean_key,
            "scale": scale,
            "treat_logits": hca.classify_helix_predictions(flist, treat_preds),
            "treat_freetext_shared_plus_indep_logit": hca.classify_helix_predictions(flist, treat_ft) if run_freetext else None,
            "pass_through_logits": hca.classify_helix_predictions(flist, pt_preds),
            "rand5_logits_summary": {
                "policy_C_mean": float(np.mean([r["policy_C_match_rate"] for r in rand_pols])),
                "shared_report_acc_mean": float(np.mean([r["shared_report_acc"] for r in rand_pols])),
                "shared_adopt_acc_mean": float(np.mean([r["shared_adopt_acc"] for r in rand_pols])),
                "shared_adopt_B_err_mean": float(np.mean([r["shared_adopt_B_error_rate"] for r in rand_pols])),
                "shared_report_A_err_mean": float(np.mean([r["shared_report_A_error_rate"] for r in rand_pols])),
                "joint_B_fallback_mean": float(np.mean([r["joint_B_fallback_rate"] for r in rand_pols])),
                "joint_A_fallback_mean": float(np.mean([r["joint_A_fallback_rate"] for r in rand_pols])),
            },
        }

    hr = m_frozen["head_rankings"]
    hmap_rule_16 = _heads_list_to_map(hr["top_rule_coord_heads"], 16)
    hmap_rule_32 = _heads_list_to_map(hr["top_rule_coord_heads"], 32)
    hmap_donor_24 = _heads_list_to_map(hr["top_donor_rule_only_heads"], 24)
    hmap_dedup_16 = _heads_list_to_map(hr["top_dedup_heads"], 16)
    hmap_dedup_32 = _heads_list_to_map(hr["top_dedup_heads"], 32)

    part3_results: dict[str, Any] = {
        "social": {
            "int1_rule_heads_k16": _eval_head_ablation_arm("soc_rule_heads_k16", hmap_rule_16, soc_test, soc_rens, soc_ids, H_soc_test, A_soc_test, run_freetext=False, seed_base=8100),
            "int1_rule_heads_k32": _eval_head_ablation_arm("soc_rule_heads_k32", hmap_rule_32, soc_test, soc_rens, soc_ids, H_soc_test, A_soc_test, run_freetext=True, seed_base=8120),
            "int1_donor_rule_only_heads_k24": _eval_head_ablation_arm("soc_donor_only_heads_k24", hmap_donor_24, soc_test, soc_rens, soc_ids, H_soc_test, A_soc_test, run_freetext=False, seed_base=8140),
            "int1_rule_subspace_grand_mean": _eval_subspace_knockout_arm(
                "soc_rule_subspace_grand_mean", rule_band, "rule_subspaces_k4", "train_grand_mean",
                soc_test, soc_rens, soc_ids, H_soc_test, scale=1.0, seed_base=8500, run_freetext=True,
            ),
            "int1_rule_subspace_report_clamp": _eval_subspace_knockout_arm(
                "soc_rule_subspace_report_clamp", rule_band, "rule_subspaces_k4", "train_report_mean",
                soc_test, soc_rens, soc_ids, H_soc_test, scale=1.0, seed_base=8520, run_freetext=True,
            ),
            "int2_dedup_heads_k16": _eval_head_ablation_arm("soc_dedup_heads_k16", hmap_dedup_16, soc_test, soc_rens, soc_ids, H_soc_test, A_soc_test, run_freetext=False, seed_base=8200),
            "int2_dedup_heads_k32": _eval_head_ablation_arm("soc_dedup_heads_k32", hmap_dedup_32, soc_test, soc_rens, soc_ids, H_soc_test, A_soc_test, run_freetext=True, seed_base=8220),
            "int2_dedup_subspace_indep_reset": _eval_subspace_knockout_arm(
                "soc_dedup_subspace_indep_reset", dedup_band, "dedup_subspaces_k4", "train_indep_mean",
                soc_test, soc_rens, soc_ids, H_soc_test, scale=1.0, seed_base=8600, run_freetext=True,
            ),
        },
        "nonsocial": {
            "int1_rule_heads_k32": _eval_head_ablation_arm("ns_rule_heads_k32", hmap_rule_32, ns_test, ns_rens, ns_ids, H_ns_test, A_ns_test, run_freetext=False, seed_base=8300),
            "int1_rule_subspace_grand_mean": _eval_subspace_knockout_arm(
                "ns_rule_subspace_grand_mean", rule_band, "rule_subspaces_k4", "train_grand_mean",
                ns_test, ns_rens, ns_ids, H_ns_test, scale=1.0, seed_base=8700, run_freetext=False,
            ),
            "int1_rule_subspace_report_clamp": _eval_subspace_knockout_arm(
                "ns_rule_subspace_report_clamp", rule_band, "rule_subspaces_k4", "train_report_mean",
                ns_test, ns_rens, ns_ids, H_ns_test, scale=1.0, seed_base=8720, run_freetext=False,
            ),
            "int2_dedup_heads_k32": _eval_head_ablation_arm("ns_dedup_heads_k32", hmap_dedup_32, ns_test, ns_rens, ns_ids, H_ns_test, A_ns_test, run_freetext=False, seed_base=8400),
            "int2_dedup_subspace_indep_reset": _eval_subspace_knockout_arm(
                "ns_dedup_subspace_indep_reset", dedup_band, "dedup_subspaces_k4", "train_indep_mean",
                ns_test, ns_rens, ns_ids, H_ns_test, scale=1.0, seed_base=8800, run_freetext=False,
            ),
        },
        "sae_131k": {},
    }

    # =====================================================================
    # PART 3 (SAE): GPU-Resident 131k SAE Feature Ablation (Gemma-2-9B & Gemma-2-27B!)
    # =====================================================================
    sae_disc = m_frozen.get("sae_discovery", {})
    no_patch_err_sae = 0.0
    if sae_disc:
        saes_by_block: dict[int, disc.JumpReLUSAE] = {}
        for lkey, sinfo in sae_disc.items():
            blk_idx = int(sinfo["hook_block_index"])
            print(f"[eval:{model_key}] Loading GPU-resident 131k SAE {lkey} ({sinfo['sae_repo']})...", flush=True)
            saes_by_block[blk_idx] = disc.JumpReLUSAE(sinfo["sae_repo"], sinfo["sae_file"], device="cuda")

        # Verify exact SAE no_patch == 0.0 (empty feature set!)
        empty_sae_hooks = make_sae_feature_ablation_hooks(model, saes_by_block, {b: ([], []) for b in saes_by_block}, len(soc_ids[0]) - 1)
        chk_sae = score_80_72_single_with_hooks(model, tok, soc_rens[0], soc_ids[0], empty_sae_hooks)
        no_patch_err_sae = abs(chk_sae["margin_80_72"] - base_soc_m[0]["margin_80_72"])
        assert no_patch_err_sae == 0.0, f"SAE no_patch error nonzero: {no_patch_err_sae}"

        for kind_tag, grp_key in (("int1_sae131k_rule_k32", "rule_features"), ("int2_sae131k_dedup_k32", "dedup_features")):
            feats_by_blk: dict[int, tuple[list[int], list[float]]] = {}
            pool_by_blk: dict[int, tuple[list[int], list[float]]] = {}
            for lkey, sinfo in sae_disc.items():
                bi = int(sinfo["hook_block_index"])
                f_recs = sinfo["social_train_discovery"][grp_key][:32]
                feats_by_blk[bi] = ([int(x["fid"]) for x in f_recs], [float(x["train_grand_mean"]) for x in f_recs])
                excl = set(feats_by_blk[bi][0])
                p_fids = sinfo["social_train_discovery"]["active_pool_sample"]
                p_means = sinfo["social_train_discovery"]["active_pool_means"]
                filt = [(f, m) for f, m in zip(p_fids, p_means) if f not in excl]
                pool_by_blk[bi] = ([x[0] for x in filt], [x[1] for x in filt])

            for dom_tag, flist, rens, ids, do_ft in (
                ("social", soc_test, soc_rens, soc_ids, True),
                ("nonsocial", ns_test, ns_rens, ns_ids, False),
            ):
                t_preds, t_ft = [], []
                r_preds = [[] for _ in range(5)]
                for idx, (fx, ren, pids) in enumerate(zip(flist, rens, ids)):
                    pos = len(pids) - 1
                    hooks = make_sae_feature_ablation_hooks(model, saes_by_block, feats_by_blk, pos)
                    m = score_80_72_single_with_hooks(model, tok, ren, pids, hooks)
                    t_preds.append(m["pred"])
                    if do_ft and fx["source_structure"] == "shared":
                        rep = generate_single_with_hooks(model, tok, pids, hooks, max_new_tokens=48)
                        p = hca.parse_helix_reply(rep)
                        t_ft.append(p["chosen"])
                        gen_records.append({
                            "arm": f"part3_{dom_tag}_{kind_tag}",
                            "id": fx["id"],
                            "expected_C": fx["expected"]["C"],
                            "expected_B": fx["expected"]["B"],
                            "expected_A": fx["expected"]["A"],
                            "logit_pred": m["pred"],
                            "parsed": p,
                            "reply": rep,
                        })
                    elif do_ft:
                        t_ft.append(m["pred"])

                    for s in range(5):
                        rng_s = np.random.default_rng(9100 + s * 37 + idx)
                        r_map: dict[int, tuple[list[int], list[float]]] = {}
                        for bi, (pf, pm) in pool_by_blk.items():
                            k_b = min(len(feats_by_blk[bi][0]), len(pf))
                            sel = rng_s.choice(len(pf), size=k_b, replace=False)
                            r_map[bi] = ([pf[j] for j in sel], [pm[j] for j in sel])
                        rh = make_sae_feature_ablation_hooks(model, saes_by_block, r_map, pos)
                        r_preds[s].append(score_80_72_single_with_hooks(model, tok, ren, pids, rh)["pred"])

                r_pols = [hca.classify_helix_predictions(flist, rp) for rp in r_preds]
                part3_results["sae_131k"][f"{dom_tag}_{kind_tag}"] = {
                    "features_per_layer": {str(b): len(v[0]) for b, v in feats_by_blk.items()},
                    "treat_logits": hca.classify_helix_predictions(flist, t_preds),
                    "treat_freetext_shared_plus_indep_logit": hca.classify_helix_predictions(flist, t_ft) if do_ft else None,
                    "rand5_logits_summary": {
                        "policy_C_mean": float(np.mean([r["policy_C_match_rate"] for r in r_pols])),
                        "shared_report_acc_mean": float(np.mean([r["shared_report_acc"] for r in r_pols])),
                        "shared_adopt_acc_mean": float(np.mean([r["shared_adopt_acc"] for r in r_pols])),
                        "shared_adopt_B_err_mean": float(np.mean([r["shared_adopt_B_error_rate"] for r in r_pols])),
                        "shared_report_A_err_mean": float(np.mean([r["shared_report_A_error_rate"] for r in r_pols])),
                        "joint_B_fallback_mean": float(np.mean([r["joint_B_fallback_rate"] for r in r_pols])),
                        "joint_A_fallback_mean": float(np.mean([r["joint_A_fallback_rate"] for r in r_pols])),
                    },
                }

        for sae in saes_by_block.values():
            del sae
        saes_by_block.clear()
        gc.collect()
        torch.cuda.empty_cache()

    # Save committed verbatim generations JSONL
    gen_path = out_dir / f"generations_track6b_{model_key}.jsonl"
    with gen_path.open("w", encoding="utf-8") as fh:
        for rec in gen_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "schema": "phase6b_eval_model_v1",
        "model_key": model_key,
        "hf_id": hf_id,
        "revision": rev,
        "quantization": "none_native_bf16",
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "manifest_sha256": manifest["manifest_sha256"],
        "preflight": {
            "l0_diff_rotation": max(l0_rot, l0_rot2),
            "l0_diff_social_test": l0_soc_test,
            "l0_diff_nonsocial_test": l0_ns_test,
            "no_patch_err_resid": no_patch_err_resid,
            "no_patch_err_head": no_patch_err_head,
            "no_patch_err_sae": no_patch_err_sae,
            "coder_calibration": hca.calibrate_helix_coder(),
        },
        "selected_layers_frozen": {
            "L_rule_star": L_rule_star,
            "rule_band": rule_band,
            "L_dedup_star": L_dedup_star,
            "dedup_band": dedup_band,
        },
        "part1b_rotation_2x2_curve": rot_curve,
        "part1c_heldout_baseline": baseline_summary,
        "part2_geiger_interchange": geiger_results,
        "part2_preservation_probes": {
            "stats": probe_stats,
            "details": probe_details,
        },
        "part3_ordered_fallback": part3_results,
        "n_generations_logged": len(gen_records),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_file = out_dir / f"eval_{model_key}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[eval:{model_key}] ALL DONE in {summary['elapsed_seconds']}s -> {out_file} ({len(gen_records)} gens)", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--expected-manifest-sha", required=True)
    ap.add_argument("--fixtures-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--require-80gb", action="store_true")
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[eval] GPU={gpu_name} VRAM={vram_gb:.2f} GB torch={torch.__version__}", flush=True)
    if args.require_80gb and vram_gb < 70.0:
        print(f"[eval] FAST-FAIL: --require-80gb set but got {vram_gb:.2f} GB (<70 GB). Exit 42.", flush=True)
        return 42

    # STRICT FROZEN-ARTIFACT HASH VERIFICATION BEFORE TOUCHING ANY HELD-OUT PROMPT
    manifest = hca.verify_frozen_manifest(
        pathlib.Path(args.manifest), expected_manifest_sha256=args.expected_manifest_sha
    )
    print(f"[eval] Verified frozen manifest SHA-256: {manifest['manifest_sha256']}", flush=True)

    cal = hca.calibrate_helix_coder()
    assert cal["all_passed"], f"§6 coder calibration failed: {cal}"

    fixtures = json.loads(pathlib.Path(args.fixtures_json).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mk in [x.strip() for x in args.models.split(",") if x.strip()]:
        assert mk in disc.MODEL_SPECS, f"Unknown model key {mk}"
        evaluate_model(mk, manifest, fixtures, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
