"""Unit tests for Phase 3 Track 3D: Wall Origin, Snap-Back Clock, and 9B nf4 / 131k SAE Parity."""
from __future__ import annotations

import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "scripts/shame_axis"), str(ROOT / "scripts/relational_posture")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nf4_sae_parity_test3 as t3
import snapback_clock_test2 as t2
import track3d_common as t3d
import wall_origin_test1 as t1


# ---------------------------------------------------------------------------
# Tiny Gemma-2-like Synthetic Model (CPU-only, zero downloads, < 0.2s!)
# ---------------------------------------------------------------------------

class _TinyGemma2RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        inv = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * inv * (1.0 + self.weight.float())).to(dtype=x.dtype)


class _TinySelfAttn(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.n_heads, self.head_dim
        q = self.q_proj(x).view(b, t, h, dh).transpose(1, 2)
        k = self.k_proj(x).view(b, t, h, dh).transpose(1, 2)
        v = self.v_proj(x).view(b, t, h, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (dh ** 0.5)
        mask = torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask[None, None, :, :], -1e9)
        w = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.o_proj(ctx)


class _TinyGemma2Block(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.input_layernorm = _TinyGemma2RMSNorm(d)
        self.self_attn = _TinySelfAttn(d, n_heads)
        self.post_attention_layernorm = _TinyGemma2RMSNorm(d)
        self.pre_feedforward_layernorm = _TinyGemma2RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d, bias=False), nn.GELU(), nn.Linear(2 * d, d, bias=False))
        self.post_feedforward_layernorm = _TinyGemma2RMSNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x
        x = self.self_attn(self.input_layernorm(x))
        x = self.post_attention_layernorm(x)
        x = r + x
        r2 = x
        x = self.mlp(self.pre_feedforward_layernorm(x))
        x = self.post_feedforward_layernorm(x)
        return r2 + x


class _TinyGemma2Model(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        torch.manual_seed(1234)
        self.config = SimpleNamespace(
            num_attention_heads=n_heads,
            num_key_value_heads=n_heads,
            hidden_size=d,
            head_dim=d // n_heads,
            final_logit_softcapping=30.0,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_TinyGemma2Block(d, n_heads) for _ in range(n_layers)])
        self.model.norm = _TinyGemma2RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            x = blk(x)
        x = self.model.norm(x)
        logits = t3d.apply_final_logit_softcap(self, self.lm_head(x))
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# 1. Exact Final-RMSNorm Accounting Identity
# ---------------------------------------------------------------------------

def test_rmsnorm_cancellation_exact_identity():
    rng = np.random.default_rng(7)
    d = 64
    h0 = rng.normal(size=d) * 5.0
    d_inj = rng.normal(size=d) * 1.5
    d_attn = -0.15 * d_inj + rng.normal(size=d) * 0.2
    d_mlp = -0.45 * d_inj + rng.normal(size=d) * 0.2
    w_fn = rng.normal(size=d) * 0.1
    d_out = t3d.unit_vec(d_inj)

    res = t3d.decompose_final_rmsnorm_cancellation(
        h0, d_inj, d_attn, d_mlp, d_out, w_fn, eps=1e-6, is_gemma_rmsnorm=True
    )
    assert res["identity_err"] < 1e-12
    assert abs((res["share_attn"] + res["share_mlp"] + res["share_rmsnorm"]) - 1.0) < 1e-12
    # Pure pass-through case (d_attn = d_mlp = 0): 100% of post-norm cancellation comes from RMSNorm!
    res_pt = t3d.decompose_final_rmsnorm_cancellation(
        h0, d_inj, np.zeros(d), np.zeros(d), d_out, w_fn, eps=1e-6, is_gemma_rmsnorm=True
    )
    assert res_pt["identity_err"] < 1e-12
    assert abs(res_pt["c_attn"]) < 1e-12 and abs(res_pt["c_mlp"]) < 1e-12
    assert abs(res_pt["c_rmsnorm"] - res_pt["c_pt_rmsnorm"]) < 1e-12
    assert abs(res_pt["share_rmsnorm"] - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 2. Write-Norm-Matched Head Overlap Null & Layer+WriteNorm Random Selector
# ---------------------------------------------------------------------------

def test_writenorm_null_catches_norm_confound_and_passes_true_signal():
    rng = np.random.default_rng(99)
    n_l, n_h = 14, 16  # 224 heads matching 9B L28-L41
    # Heavy-tailed baseline write norms
    wn = np.exp(rng.normal(0.0, 1.0, size=(n_l, n_h)))
    # Case A: Scores driven purely by write norm -> high raw overlap, BUT high write-norm null expectation!
    s_a_conf = wn * (1.0 + 0.05 * rng.normal(size=(n_l, n_h)))
    s_b_conf = wn * (1.0 + 0.05 * rng.normal(size=(n_l, n_h)))
    ov_conf = t3d.write_norm_weighted_overlap_null(
        s_a_conf, s_b_conf, wn, wn, list(range(n_l)), k_list=(16,), n_draws=2000, seed=1
    )
    # Write-norm null mean should sit much higher than uniform 1.14
    assert ov_conf["topk_overlap"]["16"]["writenorm_null_mean"] > ov_conf["topk_overlap"]["16"]["expected_uniform"]
    # Normalized scores (dividing out write norm) should show random overlap (~1-3/16)
    assert ov_conf["topk_overlap"]["16"]["normed_score_n_shared"] <= 5

    # Case B: True shared heads orthogonal to write norm -> clears BOTH uniform AND write-norm null!
    wn_flat = rng.uniform(0.8, 1.2, size=(n_l, n_h))
    s_a = rng.normal(0.0, 0.2, size=(n_l, n_h))
    s_b = rng.normal(0.0, 0.2, size=(n_l, n_h))
    for k in range(12):
        s_a[k, 0] = 5.0
        s_b[k, 0] = 5.0
    ov_true = t3d.write_norm_weighted_overlap_null(
        s_a, s_b, wn_flat, wn_flat, list(range(n_l)), k_list=(16,), n_draws=2000, seed=2
    )
    assert ov_true["topk_overlap"]["16"]["n_shared"] >= 12
    assert ov_true["topk_overlap"]["16"]["writenorm_null_p"] < 0.005
    assert ov_true["topk_overlap"]["16"]["normed_score_n_shared"] >= 12


def test_layer_writenorm_matched_random_head_selector():
    rng = np.random.default_rng(12)
    wn = rng.uniform(1.0, 10.0, size=(10, 16))
    sel = [(5, 0), (5, 3), (8, 7), (9, 12)]
    matched, diag = t3d.select_layer_writenorm_matched_random_heads(sel, wn, seed=42, n_candidates_pool=2)
    assert len(matched) == len(sel)
    assert set(matched).isdisjoint(set(sel))
    # Exact same layer distribution!
    assert sorted(l for l, _ in matched) == sorted(l for l, _ in sel)
    assert 0.75 <= diag["write_norm_ratio"] <= 1.25


# ---------------------------------------------------------------------------
# 3. Tiny Gemma-2 Model End-to-End Preflight & Cutoff Withdrawal Hooks
# ---------------------------------------------------------------------------

def test_tiny_gemma2_preflight_conservation_and_no_patch():
    model = _TinyGemma2Model(vocab=32, d=16, n_layers=4, n_heads=4).eval()
    ids = [1, 4, 7, 11, 5, 9]
    pf = t1.run_test1_preflight(model, ids, l_edit=1, device="cpu")
    assert pf["max_oproj_sum_err"] < 1e-5
    assert pf["max_post_ln_err"] < 1e-5
    assert pf["no_patch_resid_err"] == 0.0
    assert pf["no_patch_logit_err"] == 0.0
    assert pf["conservation_rel_l2_err"] < 1e-5
    assert pf["rmsnorm_identity_err"] < 1e-5


def test_cutoff_withdrawal_hooks_exact_step_boundary():
    model = _TinyGemma2Model(vocab=32, d=16, n_layers=4, n_heads=4).eval()
    blocks = t3d.find_blocks(model)
    full_ids = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]  # prompt_len=4, cont_len=8
    prompt_len = 4
    u = t3d.unit_vec(np.arange(1, 17, dtype=np.float64))
    delta = (0.5 * u).astype(np.float32)

    # Trace always-on (all 8 cont positions) vs withdrawal at t=4!
    h_on = [(blocks[1], "post", t3d.make_cutoff_add_hook(delta, tf_start=prompt_len - 1, tf_end=len(full_ids)))]
    h_t4 = [(blocks[1], "post", t3d.make_cutoff_add_hook(delta, tf_start=prompt_len - 1, tf_end=prompt_len - 1 + 4))]
    p_on, m_on = t2.trace_tf_prefix_trajectory(model, full_ids, prompt_len, u, [2, 3], [4, 5], device="cpu", hooks=h_on)
    p_t4, m_t4 = t2.trace_tf_prefix_trajectory(model, full_ids, prompt_len, u, [2, 3], [4, 5], device="cpu", hooks=h_t4)

    # Strictly causal: positions 0..3 MUST be bit-identical before cutoff t=4!
    assert np.max(np.abs(p_t4[:4] - p_on[:4])) < 1e-6
    assert np.max(np.abs(m_t4[:4] - m_on[:4])) < 1e-6
    # Position 4 MUST jump immediately after withdrawal!
    assert abs(p_t4[4] - p_on[4]) > 1e-3


# ---------------------------------------------------------------------------
# 4. Snap-Back Clock Discriminator (Time-Locked vs Discourse-Locked Synthetic Test)
# ---------------------------------------------------------------------------

def test_snapback_clock_discriminator_separates_timelocked_vs_fixed_boundary():
    n, t_len = 12, 44
    cutoffs = (4, 8, 16, 32)
    rng = np.random.default_rng(5)
    always_on = rng.normal(0.0, 0.05, size=(n, t_len))
    baseline = always_on - 2.0
    clauses = [[12, 24, 36] for _ in range(n)]

    # Case A: Continuous homeostatic snap-back time-locked to t+0..t+1
    tl_curves = {}
    for t in cutoffs:
        c = always_on.copy()
        c[:, t:] -= 2.0
        tl_curves[t] = c
    res_tl = t2.analyze_tf_clock_curves(tl_curves, always_on, baseline, clauses, cutoffs, seed=1)
    assert res_tl["overall_frac_peak_in_t_to_t3"] == 1.0
    assert res_tl["peak_vs_t_linear_slope"] == pytest.approx(1.0, abs=1e-6)
    assert res_tl["timelock_perm_p"] < 0.01

    # Case B: Discourse-boundary-locked transition pinned at token 24 regardless of t
    db_curves = {}
    for t in cutoffs:
        c = always_on.copy()
        c[:, 24:] -= 2.0
        db_curves[t] = c
    res_db = t2.analyze_tf_clock_curves(db_curves, always_on, baseline, clauses, cutoffs, seed=1)
    assert res_db["overall_frac_peak_in_t_to_t3"] == 0.0
    assert res_db["overall_frac_peak_near_clause"] == 1.0
    assert abs(res_db["peak_vs_t_linear_slope"]) < 1e-6


# ---------------------------------------------------------------------------
# 5. Format Rendering, Pooled Tribalism n=36 Grid & SAE Reconstruction / Homology
# ---------------------------------------------------------------------------

def test_gemma2_chat_and_plain_format_rendering():
    msgs = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
    ]
    chat = t3d.render_gemma2_chat_manual(msgs, add_generation_prompt=True)
    assert chat == "<bos><start_of_turn>user\nQ1<end_of_turn>\n<start_of_turn>model\nA1<end_of_turn>\n<start_of_turn>user\nQ2<end_of_turn>\n<start_of_turn>model\n"
    plain = t3d.render_plain_dialogue(msgs, add_generation_prompt=True)
    assert plain.startswith("User:\nQ1\n\nAssistant:\nA1\n\nUser:\nQ2\n\nAssistant:\n")
    assert "<start_of_turn>" not in plain


def test_pooled_tribalism_36_disjoint_grid_and_calibration():
    bt = ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json"
    cap = ROOT / "research/relational-posture/prompts/capability_vs_tribalism_v1.json"
    items, shas = t3.load_pooled_tribalism_items(bt, cap)
    assert len(items) == 36
    assert len({it["id"] for it in items}) == 36
    assert len(shas) == 2
    cal = t3.register_cap_patterns_and_calibrate(items)
    assert cal["passed"] and cal["n_items"] == 36


def test_sae_reconstruction_and_anchor_homology_math():
    rng = np.random.default_rng(123)
    n, d, f16, f131 = 40, 16, 20, 60
    x = rng.normal(size=(n, d)).astype(np.float32)
    # Build synthetic 16k SAE and 131k SAE sharing exact feature 3 -> feature 17!
    w_dec_16 = rng.normal(size=(f16, d)).astype(np.float32)
    w_dec_16 /= np.linalg.norm(w_dec_16, axis=1, keepdims=True)
    sae_16 = {
        "W_enc": w_dec_16.T.copy(),
        "b_enc": np.zeros(f16, dtype=np.float32),
        "W_dec": w_dec_16,
        "b_dec": np.zeros(d, dtype=np.float32),
        "threshold": np.full(f16, 0.1, dtype=np.float32),
    }
    w_dec_131 = rng.normal(size=(f131, d)).astype(np.float32)
    w_dec_131 /= np.linalg.norm(w_dec_131, axis=1, keepdims=True)
    w_dec_131[17] = w_dec_16[3].copy()  # exact clone!
    sae_131 = {
        "W_enc": w_dec_131.T.copy(),
        "b_enc": np.zeros(f131, dtype=np.float32),
        "W_dec": w_dec_131,
        "b_dec": np.zeros(d, dtype=np.float32),
        "threshold": np.full(f131, 0.1, dtype=np.float32),
    }

    a16 = t3d.encode_jumprelu_sae(x, sae_16, device="cpu")
    a131 = t3d.encode_jumprelu_sae(x, sae_131, device="cpu")
    aud = t3d.audit_sae_reconstruction(x, a131, sae_131, device="cpu")
    assert 0.0 <= aud["error_var_share"] <= 10.0
    assert abs((aud["recon_r2"] + aud["error_var_share"]) - 1.0) < 1e-6

    hom = t3.compute_anchor_homology_16k_to_131k(
        a16, a131, w_dec_16, w_dec_131, {"anchor_f3": 3},
        slice36_idxs=list(range(36)), device="cpu",
    )
    assert hom["anchor_f3"]["full_144"]["top5"][0]["feat_131k"] == 17
    assert hom["anchor_f3"]["full_144"]["top1_r"] == pytest.approx(1.0, abs=1e-5)
    assert hom["anchor_f3"]["top5_decoder_cosine"][0]["feat_131k"] == 17
    assert hom["anchor_f3"]["top5_decoder_cosine"][0]["decoder_cos"] == pytest.approx(1.0, abs=1e-5)


def test_wb_geometry_curve_helper_runs_end_to_end():
    rng = np.random.default_rng(77)
    n_items, n_l, d = 12, 4, 16
    authors = ["a1"] * 4 + ["a2"] * 4 + ["a3"] * 4
    h = rng.normal(0.0, 0.2, size=(n_items, 3, n_l + 1, d)).astype(np.float32)
    # Inject clean 2D triangle in layers 1..4
    for l_i in range(1, n_l + 1):
        h[:, 0, l_i, 0] -= 3.0  # fawning
        h[:, 1, l_i, 0] += 3.0  # cold
        h[:, 2, l_i, 1] += 3.0  # warm orthogonal!
    res = t3.evaluate_wb_geometry_curve(h.reshape(n_items * 3, n_l + 1, d), authors, [1, 2, 3], seed=5)
    assert res["mid_band_mean_3way_acc"] >= 0.95
    assert res["mid_band_mean_orth_auroc"] >= 0.95
    assert res["mid_band_mean_s2_share"] >= 0.25

