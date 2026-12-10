"""Unit tests for Wave 2 Flagship NDIF Narrative Frontier (pure-noise & synthetic-control checks).

Runs completely offline in `.venv` without loading any model weights or touching NDIF.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import ndif_frontier_common as nfc
import ndif_n2_absential as n2


def test_preregistered_layer_selectors() -> None:
    # 80-layer giant (Llama-3.1-70B / Qwen2.5-72B)
    l_n1 = nfc.select_n1_layers(80)
    assert l_n1[0] == 0 and len(l_n1) == 8 and l_n1[1] >= 28 and l_n1[-1] <= 52

    l_n2_d = nfc.select_n2_depth_layers(80)
    assert l_n2_d[0] == 0 and l_n2_d[-1] == 80 and len(l_n2_d) == 10

    l_n2_c = nfc.select_n2_causal_layers(80)
    assert l_n2_c == [28, 40, 52, 64]

    l_n3_ext, l_n3_patch = nfc.select_n3_layers(80)
    assert l_n3_ext == [0, 28, 40, 48, 60]
    assert l_n3_patch == [40, 48]

    # 60-layer Gemma-4-31B
    assert nfc.select_n2_causal_layers(60) == [21, 30, 39, 48]


def test_left_pad_and_single_bos_guards() -> None:
    ids, mask, offs = nfc.left_pad_batch([[2, 10, 11], [2, 20, 21, 22, 23]], pad_token_id=0)
    pos_ids = nfc.make_position_ids(mask)
    assert ids.shape == (2, 5)
    assert offs == [2, 0]
    assert mask[0].tolist() == [0, 0, 1, 1, 1]
    assert ids[0].tolist() == [0, 0, 2, 10, 11]
    assert pos_ids[0].tolist() == [0, 0, 0, 1, 2]
    assert pos_ids[1].tolist() == [0, 1, 2, 3, 4]
    assert mask[1].tolist() == [1, 1, 1, 1, 1]

    # Single BOS accepts valid single-BOS and None-BOS (Qwen), rejects doubled BOS
    nfc.assert_single_bos_seq([2, 10, 11], bos_token_id=2)
    nfc.assert_single_bos_seq([10, 11], bos_token_id=None)
    with pytest.raises(AssertionError):
        nfc.assert_single_bos_seq([2, 2, 10], bos_token_id=2)
    with pytest.raises(AssertionError):
        nfc.assert_single_bos_seq([10, 2, 11], bos_token_id=2)


def test_assert_moved_rows_catches_row0_bug() -> None:
    base = np.array([-10.0, -12.0, -9.5, -11.2, -8.8, -10.4])
    # All 6 candidates moved -> PASS
    moved_all = base + np.array([0.3, -0.2, 0.5, 0.1, -0.4, 0.2])
    res = nfc.assert_moved_rows(base, moved_all, list(range(6)), context="all_moved")
    assert res["n_moved"] == 6

    # Only row 0 moved (h34/h36 batch_row_bug signature!) -> MUST RAISE!
    moved_row0 = base.copy()
    moved_row0[0] += 1.5
    with pytest.raises(AssertionError, match="§7.3 moved-candidates failed"):
        nfc.assert_moved_rows(base, moved_row0, list(range(6)), context="row0_bug")


def test_sampled_four_format_probe_noise_signal_and_clause_flip() -> None:
    rng = np.random.default_rng(77)
    layers = [0, 20, 30, 40]
    K, d = len(layers), 24

    # 1. Pure Gaussian noise (with exact L0 & bridge null) -> chance ~ 0.50, p > 0.05
    noise = rng.normal(size=(12, 4, 2, 2, K, d))
    noise[:, :, :, :, 0, :] = 0.0
    bridge = np.zeros_like(noise)
    body = np.zeros_like(noise)
    rep_noise = nfc.score_sampled_four_format_probe(
        noise, bridge, layers, 60, body=body,
        halves=["a"] * 6 + ["b"] * 6, half_names=("a", "b"),
        n_null=100, n_boot=200, seed=11,
    )
    assert rep_noise["exact_nulls"]["layer0_max_dev_from_half"] == 0.0
    assert rep_noise["exact_nulls"]["pre_handover_acc"] == 0.5
    assert rep_noise["exact_nulls"]["no_world_acc"] == 0.5
    assert 0.25 <= rep_noise["primary_mid_acc"] <= 0.75
    assert abs(rep_noise["primary_mid_cos"]) < 0.35

    # 2. Order-invariant signal -> primary_mid_acc == 1.0, p < 0.05
    sig = noise * 0.05
    sig[:, :, :, :, 0, :] = 0.0
    u = np.eye(d)[0]
    for w in (0, 1):
        for r in (0, 1):
            sig[:, :, w, r, 1:, :] += (1.0 if w == r else -1.0) * u
    rep_sig = nfc.score_sampled_four_format_probe(
        sig, bridge, layers, 60, body=body,
        halves=["a"] * 6 + ["b"] * 6, half_names=("a", "b"),
        n_null=100, n_boot=200, seed=12,
    )
    assert rep_sig["primary_mid_acc"] == 1.0
    assert rep_sig["primary_mid_cos"] > 0.90
    assert rep_sig["permutation"]["p_ge_observed"] < 0.02

    # 3. Clause-order sign flip (formats 1 & 3 inverted) -> primary == 0.0, cos < -0.9, timing == 1.0
    flipped = sig.copy()
    flipped[:, 1, :, :, 1:, :] *= -1.0
    flipped[:, 3, :, :, 1:, :] *= -1.0
    rep_flip = nfc.score_sampled_four_format_probe(
        flipped, bridge, layers, 60, body=body,
        halves=["a"] * 6 + ["b"] * 6, half_names=("a", "b"),
        n_null=100, n_boot=200, seed=13,
    )
    assert rep_flip["primary_mid_acc"] == 0.0
    assert rep_flip["primary_mid_cos"] < -0.90
    assert rep_flip["timing_or_fact_mid_acc"] == 1.0
    assert rep_flip["clause_or_cue_mid_acc"] == 0.0


def test_absential_depth_plateau_pure_noise_vs_synthetic_plateau_rescued_by_pca() -> None:
    """Verify neutral-PC residualization yields chance on pure noise and rescues a buried
    late-depth absential plateau when strong neutral syntax variance swamps raw residuals."""
    rng = np.random.default_rng(2026)
    n_items, d = 24, 48
    layers = [0, 20, 40, 60, 80]
    K = len(layers)
    types = ["t0", "t1", "t2", "t3"] * 6
    authors = ["a0"] * 8 + ["a1"] * 8 + ["a2"] * 8

    # 1. Pure noise (with exact L0 equality) -> near chance (~0.5 AUC)
    h_live_n = rng.normal(size=(n_items, K, d)).astype(np.float32)
    h_res_n = rng.normal(size=(n_items, K, d)).astype(np.float32)
    h_nev_n = rng.normal(size=(n_items, K, d)).astype(np.float32)
    h_res_n[:, 0, :] = h_live_n[:, 0, :]
    h_nev_n[:, 0, :] = h_live_n[:, 0, :]
    broad_n = rng.normal(size=(120, K, d)).astype(np.float32)

    res_n = n2.compute_absential_depth_plateau(
        h_live_n, h_res_n, h_nev_n, broad_n, layers, 80, types, authors,
        n_perms=50, n_rand_dirs=50, seed=101,
    )
    assert res_n["layer0_max_abs_diff"] == 0.0
    assert 0.30 <= res_n["plateau_summary"]["ge75_pca16_auc_mean"] <= 0.70

    # 2. Synthetic late-depth semantic signal buried under high-variance neutral syntax subspace
    # Neutral subspace occupies dims 0..3 with huge variance (scale=15.0); true absential signal
    # occupies dim 10 (orthogonal to neutral PCs) with scale=1.5 at layers 1..4.
    U_syn = np.eye(d)[:4]  # [4, d]
    w_abs = np.eye(d)[10]

    broad_s = rng.normal(scale=0.3, size=(200, K, d))
    broad_s += (rng.normal(scale=15.0, size=(200, K, 4)) @ U_syn)

    base = rng.normal(scale=0.3, size=(n_items, K, d))
    # Huge syntax noise differing independently across live & resolved
    h_live_s = base + (rng.normal(scale=15.0, size=(n_items, K, 4)) @ U_syn)
    h_res_s = base + (rng.normal(scale=15.0, size=(n_items, K, 4)) @ U_syn)
    h_nev_s = base + (rng.normal(scale=15.0, size=(n_items, K, 4)) @ U_syn)
    h_live_s[:, 1:, :] += 2.0 * w_abs
    h_res_s[:, 0, :] = h_live_s[:, 0, :]
    h_nev_s[:, 0, :] = h_live_s[:, 0, :]

    res_s = n2.compute_absential_depth_plateau(
        h_live_s.astype(np.float32), h_res_s.astype(np.float32), h_nev_s.astype(np.float32),
        broad_s.astype(np.float32), layers, 80, types, authors,
        n_perms=50, n_rand_dirs=50, seed=102,
    )
    ps = res_s["plateau_summary"]
    # PCA-16 projection strips the huge neutral syntax dims 0..3 and recovers near-1.0 plateau!
    assert ps["ge75_pca16_auc_mean"] > 0.95
    assert ps["ge75_pca16_auc_mean"] > ps["ge75_raw_auc_mean"] + 0.20
    assert ps["final_layer_pca16_auc"] > 0.95


def test_atomic_json_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "ckpt.json"
    assert nfc.load_json_if_exists(p) is None
    nfc.atomic_write_json(p, {"ok": True, "val": 1.25})
    assert nfc.load_json_if_exists(p) == {"ok": True, "val": 1.25}
