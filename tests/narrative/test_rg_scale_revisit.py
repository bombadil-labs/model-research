"""Unit tests for Leg 3: RG Flow Revisited at Scale (`scripts/narrative/rg_scale_revisit.py`)."""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import rg_scale_revisit as rg  # noqa: E402


def test_token_and_syntax_mask_classification():
    # Non-alphabetic, punctuation, special tokens, and closed-class stopwords are flagged
    for tok in [".", ",", "\n", "▁the", "▁a", "▁was", "▁and", "<start_of_turn>", "123", "▁"]:
        assert rg.is_non_alpha_or_stopword(tok), f"Expected syntax/stopword for {tok!r}"
    # Semantic content tokens are kept
    for tok in ["▁betrayal", "▁padlock", "▁apologize", "▁starship", "▁sorry", "▁contradicted"]:
        assert not rg.is_non_alpha_or_stopword(tok), f"Expected content for {tok!r}"

    # Verify primary `content_only` mask has NO hard generality ceiling (allows universal semantic features!)
    g_broad = np.array([1.0, 0.98, 0.95, 0.80, 0.60, 0.05])
    p_tok = np.array([0.60, 0.10, 0.08, 0.05, 0.04, 0.01])
    p_pos1 = np.array([0.05, 0.50, 0.02, 0.01, 0.01, 0.00])
    nas_frac = np.array([0.20, 0.10, 0.80, 0.10, 0.15, 0.05])
    # Feature 0: p_tok > 0.50 -> syntax
    # Feature 1: p_pos1 >= 0.25 -> syntax
    # Feature 2: nas_frac >= 0.50 -> syntax
    # Feature 3: g=0.80, clean alphabetic -> CONTENT in both
    # Feature 4: g=0.60, clean alphabetic -> CONTENT in both
    # Feature 5: g=0.05, clean alphabetic -> CONTENT in both
    masks = rg.classify_syntax_features(g_broad, p_tok, p_pos1, nas_frac)
    assert masks["content_only"].tolist() == [False, False, False, True, True, True]
    assert masks["content_strict"].tolist() == [False, False, False, True, True, True]

    # Now test a hypothetical universal semantic attractor (g=0.95, p_tok=0.12, p_pos1=0.01, nas=0.05)
    m_univ = rg.classify_syntax_features(
        np.array([0.95]), np.array([0.12]), np.array([0.01]), np.array([0.05])
    )
    assert bool(m_univ["content_only"][0]) is True, "Primary mask must allow universal semantic attractors"
    assert bool(m_univ["content_strict"][0]) is False, "Strict mask caps g>=0.90"


def test_poisson_binomial_and_size_matched_nulls():
    # Exact Poisson-binomial sums to 1 and matches binomial when ps are identical
    pmf = rg.poisson_binomial_exact([0.5] * 4)
    assert np.isclose(pmf.sum(), 1.0)
    assert np.allclose(pmf, [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16])

    # Null 2: random size-matched subset of wide dict matches wide mean, rejects higher narrow mean
    rng = np.random.default_rng(42)
    g_wide = rng.uniform(0.0, 0.2, size=2000)
    mask_wide = rng.random(2000) < 0.3
    res = rg.size_matched_subset_null(mask_wide, g_wide, observed_narrow_mean=0.35, n_narrow_width=400, n_repeats=300, seed=1)
    assert res["p_value"] == 0.0
    assert res["z"] > 10.0


def test_axis_structure_null_polarity_and_planted_clusters():
    rng = np.random.default_rng(7)
    # 3 well-separated clusters of 12 points each in R^16
    centers = np.eye(3, 16) * 5.0
    V = np.vstack([centers[c] + rng.normal(0, 0.3, size=(12, 16)) for c in range(3)])
    labels = np.array(["A"] * 12 + ["B"] * 12 + ["C"] * 12)
    out = rg.axis_structure_with_null(V, labels, k=5, n_perms=200, seed=0)
    assert out["knn_purity"] > 0.95
    assert out["knn_p"] < 0.01
    assert out["ratio"] < 0.25
    assert out["ratio_p"] < 0.01  # LOWER ratio = more structured!

    # Pure noise should sit inside null band
    V_noise = rng.normal(0, 1.0, size=(36, 16))
    out_n = rg.axis_structure_with_null(V_noise, labels, k=5, n_perms=200, seed=1)
    assert out_n["knn_p"] > 0.05
    assert out_n["ratio_p"] > 0.05


def test_loao_binary_probe_signal_vs_noise():
    rng = np.random.default_rng(11)
    groups = np.array(["g0"] * 12 + ["g1"] * 12 + ["g2"] * 12)
    y = np.tile([0, 1], 18)
    # Planted signal along dim 0
    X_sig = rng.normal(0, 0.5, size=(36, 16))
    X_sig[:, 0] += 3.0 * y
    res_sig = rg.loao_binary_probe(X_sig, y, groups, n_perms=100, seed=0)
    assert res_sig["auc"] > 0.98
    assert res_sig["perm_p_auc"] < 0.02

    # Pure noise -> AUC near 0.5
    X_noise = rng.normal(0, 1.0, size=(36, 16))
    res_n = rg.loao_binary_probe(X_noise, y, groups, n_perms=100, seed=0)
    assert 0.25 <= res_n["auc"] <= 0.75


def test_neutral_pca_subspace_projection():
    rng = np.random.default_rng(19)
    # Neutral corpus lives strongly along dims 0..1 (syntax), small noise elsewhere
    X_broad = rng.normal(0, 0.1, size=(100, 12))
    X_broad[:, :2] = rng.normal(0, 5.0, size=(100, 2))
    pca = rg.fit_neutral_subspace(X_broad, max_k=4)
    assert pca["cum_explained_var"][1] > 0.95

    # Eval data has giant syntax along dims 0..1 and semantic cluster along dim 2
    X_eval = rng.normal(0, 0.1, size=(24, 12))
    X_eval[:, :2] = rng.normal(0, 5.0, size=(24, 2))
    y = np.array([0] * 12 + [1] * 12)
    X_eval[:, 2] += 1.0 * y
    X_clean, frac_rem = rg.project_out_subspace(X_eval, pca["components"], k=2)
    assert frac_rem > 0.90
    # After stripping syntax dims 0..1, cluster separation along dim 2 becomes crystal-clear
    raw_st = rg.axis_structure_with_null(X_eval, y, k=5, n_perms=100, seed=0)
    cln_st = rg.axis_structure_with_null(X_clean, y, k=5, n_perms=100, seed=0)
    assert cln_st["knn_purity"] > raw_st["knn_purity"] + 0.25


def test_rg_flow_synthetic_masked_attractor_emerges_after_syntax_strip():
    """Verify Test A vs Test B can distinguish a masked high-g semantic attractor from syntax collapse."""
    rng = np.random.default_rng(23)
    N, F, D = 36, 20, 16
    labels = np.array(["T0"] * 12 + ["T1"] * 12 + ["T2"] * 12)
    W_dec = rng.normal(0, 1.0, size=(F, D)).astype(np.float32)
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True)
    b_dec = np.zeros(D, dtype=np.float32)

    # Features 0..2: massive-magnitude trivial syntax features at g=0.95 (identical across classes)
    # Features 3..5: clean high-g semantic attractor features at g=0.80 (encode T0/T1/T2)
    # Features 6..19: low-g noisy features at g=0.05
    gen = np.array([0.95] * 3 + [0.80] * 3 + [0.05] * 14)
    content_mask = np.array([False] * 3 + [True] * 17)

    ACTM = rng.uniform(0.0, 0.5, size=(N, F)).astype(np.float32)
    ACTM[:, :3] = 50.0 + rng.normal(0, 0.05, size=(N, 3))  # huge syntax blob
    for c in range(3):
        ACTM[c * 12 : (c + 1) * 12, 3 + c] += 4.0

    raw_flow = rg.run_rg_flow_for_grid(
        ACTM, W_dec, b_dec, gen, feature_mask=None,
        thresholds=(0.0, 0.5, 0.75, 0.90), label_map={"theme": labels}, k_map={"theme": 5}, n_perms=100, seed=0,
    )
    content_flow = rg.run_rg_flow_for_grid(
        ACTM, W_dec, b_dec, gen, feature_mask=content_mask,
        thresholds=(0.0, 0.5, 0.75, 0.90), label_map={"theme": labels}, k_map={"theme": 5}, n_perms=100, seed=0,
    )
    # Raw flow collapses at g=0.90 to syntax blob (purity near chance)
    raw_g90 = [lv for lv in raw_flow["levels"] if lv["g_k"] == 0.90][0]
    assert raw_g90["axes"]["theme"]["knn_purity"] < 0.55

    # Content-only flow peaks/plateaus cleanly at g=0.75 (where semantic attractor survives without syntax!)
    cln_g75 = [lv for lv in content_flow["levels"] if lv["g_k"] == 0.75][0]
    assert cln_g75["axes"]["theme"]["knn_purity"] > 0.95
    assert cln_g75["axes"]["theme"]["knn_p"] < 0.02


def test_single_bos_and_softcap_invariants():
    rg.assert_single_bos([2, 100, 200], bos_token_id=2, context="ok")
    with pytest.raises(AssertionError):
        rg.assert_single_bos([2, 2, 100], bos_token_id=2, context="double_bos")
    with pytest.raises(AssertionError):
        rg.assert_single_bos([100, 200], bos_token_id=2, context="missing_bos")

    z = torch.tensor([-1000.0, 0.0, 1000.0], dtype=torch.bfloat16)
    capped = rg.apply_gemma2_softcap_fp32(z, 30.0)
    assert capped.dtype == torch.float32
    assert float(capped.abs().max().item()) <= 30.0 + 1e-5


def test_exact_sign_flip_p_and_sorry_margin():
    pos = np.array([1.0, 1.2, 0.8, 0.9, 1.1, 1.3, 0.7, 1.0])
    sf = rg.exact_sign_flip_p(pos)
    assert sf["method"] == "exact_2^8"
    assert np.isclose(sf["p_one_sided_gt"], 1 / 256)
    assert np.isclose(sf["p_two_sided"], 2 / 256)

    lp = np.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
    dec = rg.decompose_sorry_openers(lp)
    assert dec["sorry_margin"] > 2.5


def test_fp32_sae_encoding_handles_27b_scale_outliers():
    """Guard against Gemma-2-27B residual outlier overflow (> 65504 fp16 max)."""
    x = np.array([[100_000.0, -85_000.0, 2.0, 0.5]], dtype=np.float32)
    W_enc = torch.tensor([[1e-5, 0.0], [0.0, -1e-5], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    b_enc = torch.zeros(2, dtype=torch.float32)
    thr = torch.tensor([0.5, 0.5], dtype=torch.float32)
    act = rg.encode_sae_gpu(x, W_enc, b_enc, thr)
    assert torch.isfinite(act).all()
    assert float(act[0, 0].item()) > 2.5
    assert float(act[0, 1].item()) > 1.0
