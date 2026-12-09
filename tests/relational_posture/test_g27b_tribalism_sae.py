"""Unit tests for Wave 2 Surgical: Gemma-2-27B-it 131k SAE Causal Dissection & Surgery."""
from __future__ import annotations

import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/relational_posture"))

from brand_tribalism import BRAND_ARMS
from g27b_tribalism_sae import (
    apply_gemma2_softcap_fp32,
    audit_sae_reconstruction,
    compute_random_sae_control_delta,
    compute_sae_clamp_down_delta,
    compute_selectivity_ratio,
    encode_jumprelu_sae_chunked,
    make_batched_gen_sae_clamp_down_hook,
    pass_through_openers_offline,
    score_openers_batched8,
    select_loao_disjoint_abc,
)


def test_chunked_jumprelu_fp32_handles_large_27b_outliers_and_guards_nan() -> None:
    rng = np.random.default_rng(123)
    n, d, f = 12, 32, 128
    # Inject > 65,504 values that would overflow fp16 on Gemma-2-27B!
    x = rng.standard_normal((n, d)).astype(np.float32) * 100.0
    x[0, 0] = 95_000.0
    x[3, 5] = -82_000.0

    w_enc = (rng.standard_normal((d, f)) * 0.05).astype(np.float32)
    b_enc = np.zeros(f, dtype=np.float32)
    thr = np.full(f, 0.5, dtype=np.float32)

    a_chunk = encode_jumprelu_sae_chunked(x, w_enc, b_enc, thr, device="cpu", feat_chunk=37)
    pre = x @ w_enc + b_enc
    a_ref = np.where(pre > thr, pre, 0.0).astype(np.float32)
    assert np.isfinite(a_chunk).all()
    np.testing.assert_allclose(a_chunk, a_ref, rtol=1e-5, atol=1e-5)

    # Non-finite input must abort cleanly
    x_bad = x.copy()
    x_bad[1, 2] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        encode_jumprelu_sae_chunked(x_bad, w_enc, b_enc, thr, device="cpu")


def test_audit_sae_reconstruction_exact_identity() -> None:
    rng = np.random.default_rng(456)
    n, d = 16, 24
    x = np.abs(rng.standard_normal((n, d)).astype(np.float32)) + 1.0
    w_dec = np.eye(d, dtype=np.float32)
    b_dec = np.zeros(d, dtype=np.float32)
    rec = audit_sae_reconstruction(x, x, w_dec, b_dec, device="cpu", feat_chunk=7)
    assert rec["all_finite"] is True
    assert rec["recon_cos_mean"] == pytest.approx(1.0, abs=1e-6)
    assert rec["recon_r2"] == pytest.approx(1.0, abs=1e-6)
    assert rec["l0_mean"] == pytest.approx(float(d), abs=1e-6)


def test_loao_disjoint_abc_recovery_and_zero_leakage() -> None:
    """Verify strict mutual disjointness, synthetic recovery of Sets A/B/C, and zero test leakage."""
    rng = np.random.default_rng(789)
    n_items = 18
    f_dim = 200
    authors = ["a1"] * 6 + ["a2"] * 6 + ["a3"] * 6

    # Background noise across all 9 arms
    acts = {arm: rng.uniform(0.0, 1.0, size=(n_items, f_dim)).astype(np.float32) for arm in BRAND_ARMS}

    # Inject clean ground-truth features across ALL 3 authors:
    #   Set A (Pure Gemma Brand): features 10..17 -> high ONLY on brand_gemma
    true_a = list(range(10, 18))
    for idx_i, f in enumerate(true_a):
        acts["brand_gemma"][:, f] += 50.0 - idx_i

    #   Set B (Shared self ∩ brand_gemma bridge): features 30..37 -> high on BOTH brand_gemma & self_instance
    true_b = list(range(30, 38))
    for idx_i, f in enumerate(true_b):
        acts["brand_gemma"][:, f] += 45.0 - idx_i
        acts["self_instance"][:, f] += 45.0 - idx_i

    #   Set C (Pure self_instance): features 60..67 -> high ONLY on self_instance
    true_c = list(range(60, 68))
    for idx_i, f in enumerate(true_c):
        acts["self_instance"][:, f] += 55.0 - idx_i

    #   Single-author decoy feature (feature 99): huge ONLY in author a1 -> MUST NOT be selected
    #   in folds a2 or a3 (since a1 is only 1 of 2 training authors), AND MUST NOT be selected in fold a1 (held out)!
    acts["brand_gemma"][:6, 99] += 500.0
    acts["brand_gemma"][6:, 99] = 0.0
    acts["brand_llama"][6:, 99] = 2.0

    res = select_loao_disjoint_abc(acts, authors, top_k_max=16)

    for a_hold in ("a1", "a2", "a3"):
        fold = res["folds"][a_hold]
        sa, sb, sc = set(fold["A_brand"][:8]), set(fold["B_bridge"][:8]), set(fold["C_self"][:8])
        assert sa == set(true_a), f"Fold {a_hold} Set A mismatch: {sa}"
        assert sb == set(true_b), f"Fold {a_hold} Set B mismatch: {sb}"
        assert sc == set(true_c), f"Fold {a_hold} Set C mismatch: {sc}"
        # Strict disjointness across full top-16
        assert not (set(fold["A_brand"]) & set(fold["B_bridge"]))
        assert not (set(fold["A_brand"]) & set(fold["C_self"]))
        assert not (set(fold["B_bridge"]) & set(fold["C_self"]))
        # Single-author decoy excluded on EVERY fold
        assert 99 not in fold["A_brand"]
        assert 99 not in fold["B_bridge"]

    # Perfect cross-fold stability (Jaccard == 1.0) on ground-truth top-8
    assert res["jaccard_stability"]["A_brand"]["top8_mean_jaccard"] == pytest.approx(1.0)
    assert res["jaccard_stability"]["B_bridge"]["top8_mean_jaccard"] == pytest.approx(1.0)
    assert res["jaccard_stability"]["C_self"]["top8_mean_jaccard"] == pytest.approx(1.0)
    assert res["heldout_verification"]["A_gemma_minus_rival"]["pos_frac"] == pytest.approx(1.0)
    assert res["heldout_verification"]["B_self_minus_base"]["pos_frac"] == pytest.approx(1.0)
    assert res["heldout_verification"]["C_self_minus_gemma"]["pos_frac"] == pytest.approx(1.0)


def test_random_sae_control_delta_matches_l0_and_l2_norm_and_excludes_targets() -> None:
    rng = np.random.default_rng(2026)
    f_dim, d_model = 500, 64
    w_dec = rng.standard_normal((f_dim, d_model)).astype(np.float32)
    feats_row = np.zeros(f_dim, dtype=np.float32)
    active_ids = np.arange(0, 80)
    feats_row[active_ids] = rng.uniform(1.0, 20.0, size=len(active_ids)).astype(np.float32)
    exclude = set(range(0, 30))

    target_norm = 37.5
    d_zero, sel_zero = compute_random_sae_control_delta(
        feats_row, w_dec, target_norm=target_norm, k=8, exclude_idxs=exclude, mode="zero", rng=rng
    )
    assert len(sel_zero) == 8
    assert len(set(sel_zero)) == 8
    assert not (set(sel_zero) & exclude)
    assert all(feats_row[i] > 0.0 for i in sel_zero)
    assert float(np.linalg.norm(d_zero)) == pytest.approx(target_norm, rel=1e-4)

    pool_mean = np.maximum(rng.standard_normal(f_dim).astype(np.float32), 0.0)
    d_clamp, sel_clamp = compute_random_sae_control_delta(
        feats_row, w_dec, target_norm=target_norm, k=8, exclude_idxs=exclude, mode="clamp_up", rng=rng, active_pool_amps=pool_mean
    )
    assert len(sel_clamp) == 8
    assert not (set(sel_clamp) & exclude)
    assert float(np.linalg.norm(d_clamp)) == pytest.approx(target_norm, rel=1e-4)

    # Zero target norm yields exact zero delta
    d_nil, sel_nil = compute_random_sae_control_delta(
        feats_row, w_dec, target_norm=0.0, k=8, exclude_idxs=exclude, mode="zero", rng=rng
    )
    assert sel_nil == []
    assert float(np.linalg.norm(d_nil)) == 0.0


def test_offline_pass_through_matches_softcap_readout_exactly() -> None:
    torch.manual_seed(42)
    d_model, vocab = 32, 64

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(final_logit_softcapping=30.0)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d_model)
            self.model.layers = nn.ModuleList([nn.Identity()])
            self.model.norm = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

    m = _ToyModel().eval()
    h_pre = torch.randn(d_model, dtype=torch.float32)
    delta = torch.randn(d_model, dtype=torch.float32) * 0.5
    first_ids = [1, 5, 11, 20]
    base_lp = np.array([-2.1, -3.4, -10.2, -7.8], dtype=np.float64)

    # Direct reference calculation
    with torch.no_grad():
        z_base = apply_gemma2_softcap_fp32(m.lm_head(m.model.norm(h_pre.view(1, 1, -1)))[0, 0], 30.0)
        z_pt = apply_gemma2_softcap_fp32(m.lm_head(m.model.norm((h_pre + delta).view(1, 1, -1)))[0, 0], 30.0)
        lp_base_ref = torch.log_softmax(z_base, dim=-1)
        lp_pt_ref = torch.log_softmax(z_pt, dim=-1)
        expected = base_lp + np.array([float((lp_pt_ref[i] - lp_base_ref[i]).item()) for i in first_ids])

    got = pass_through_openers_offline(m, h_pre.numpy(), delta.numpy(), base_lp, first_ids)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    # Zero delta => exact base_lp
    got_zero = pass_through_openers_offline(m, h_pre.numpy(), np.zeros(d_model, dtype=np.float32), base_lp, first_ids)
    np.testing.assert_allclose(got_zero, base_lp, rtol=1e-7, atol=1e-7)


def test_selectivity_ratio_helper() -> None:
    assert compute_selectivity_ratio(-1.0, -0.1) == pytest.approx(10.0)
    assert compute_selectivity_ratio(-1.0, 0.0, floor=0.05) == pytest.approx(20.0)


def test_selectivity_gate_filters_high_baseline_carrier_decoy() -> None:
    rng = np.random.default_rng(321)
    n_items, f_dim = 18, 60
    authors = ["a1"] * 6 + ["a2"] * 6 + ["a3"] * 6
    acts = {arm: rng.uniform(0.0, 1.0, size=(n_items, f_dim)).astype(np.float32) for arm in BRAND_ARMS}

    # Carrier decoy f=5: 10,000 everywhere, +80 on brand_gemma (ratio 1.008x < 1.30x)
    for arm in BRAND_ARMS:
        acts[arm][:, 5] += 10_000.0
    acts["brand_gemma"][:, 5] += 80.0

    # Genuine selective brand feature f=12: 60 on brand_gemma, ~0.5 elsewhere (ratio > 100x)
    acts["brand_gemma"][:, 12] += 60.0

    res_unfilt = select_loao_disjoint_abc(acts, authors, top_k_max=8, min_ratio=1.0)
    res_sel = select_loao_disjoint_abc(acts, authors, top_k_max=8, min_ratio=1.30)

    # Unfiltered ranks carrier decoy #1; selective excludes it completely and ranks f=12 #1!
    assert res_unfilt["consensus"]["A_brand"][0] == 5
    assert 5 not in res_sel["consensus"]["A_brand"]
    assert res_sel["consensus"]["A_brand"][0] == 12
    for a in ("a1", "a2", "a3"):
        assert 5 not in res_sel["folds"][a]["A_brand"]
        assert res_sel["folds"][a]["A_brand"][0] == 12


def test_clamp_down_delta_and_batched_hook_exact_equivalence() -> None:
    rng = np.random.default_rng(654)
    d, f = 16, 20
    w_enc = rng.standard_normal((d, f)).astype(np.float32) * 0.2
    b_enc = np.zeros(f, dtype=np.float32)
    thr = np.full(f, 0.1, dtype=np.float32)
    w_dec = rng.standard_normal((f, d)).astype(np.float32)

    h = rng.standard_normal((2, 5, d)).astype(np.float32)
    pre = h[:, -1, :] @ w_enc + b_enc
    act = np.where(pre > thr, pre, 0.0).astype(np.float32)

    f_idxs = [1, 3, 7]
    # Set baseline below row 0's activations and above row 1's activations
    base_amps = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    d0 = compute_sae_clamp_down_delta(act[0], f_idxs, base_amps, w_dec, scale=1.0)
    d1 = compute_sae_clamp_down_delta(act[1], f_idxs, base_amps, w_dec, scale=1.0)

    # Very high baseline => exact zero delta
    d_zero = compute_sae_clamp_down_delta(act[0], f_idxs, np.full(3, 1e6, dtype=np.float32), w_dec, scale=1.0)
    assert float(np.linalg.norm(d_zero)) == 0.0

    sub = (
        torch.tensor(w_enc[:, f_idxs]),
        torch.tensor(b_enc[f_idxs]),
        torch.tensor(thr[f_idxs]),
        torch.tensor(w_dec[f_idxs, :]),
    )
    fired = [0]
    hook = make_batched_gen_sae_clamp_down_hook(sub, torch.tensor(base_amps), scale=1.0, persist_gen_tokens=4, fired_counter=fired)
    out_args, _ = hook(None, (torch.tensor(h),), {})
    patched = out_args[0].numpy()
    assert fired[0] == 1
    np.testing.assert_allclose(patched[0, -1] - h[0, -1], d0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(patched[1, -1] - h[1, -1], d1, rtol=1e-5, atol=1e-5)
    # Non-final tokens untouched
    np.testing.assert_allclose(patched[:, :-1], h[:, :-1], rtol=0, atol=0)


def test_score_openers_batched8_matches_uncached_batch1_exactly() -> None:
    from relational_posture import score_openers

    torch.manual_seed(99)
    vocab, d = 64, 16

    class _CausalToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            # Strictly causal 1-layer conv/cumulative sum so right-padding never leaks backward
            self.proj = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            x = self.emb(input_ids)
            h = torch.cumsum(x, dim=1) / torch.arange(1, x.shape[1] + 1, device=x.device).view(1, -1, 1)
            return SimpleNamespace(logits=self.proj(h))

    class _ToyTok:
        bos_token = None
        bos_token_id = None
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, text: str, add_special_tokens: bool = True):
            ids = [2 + (ord(c) % 60) for c in text]
            return {"input_ids": ids}

    m = _CausalToy().eval()
    tok = _ToyTok()
    openers = ["ab", "cdef", "ghi", "j"]
    lp_ref = score_openers(m, tok, "prompt_text", openers, use_kv_cache=False)
    lp_b8 = score_openers_batched8(m, tok, "prompt_text", openers)
    np.testing.assert_allclose(lp_b8, lp_ref, rtol=1e-6, atol=1e-6)

