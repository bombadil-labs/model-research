"""Unit tests for Phase 2 Track 2B: Warm Grounded Boundaries vs. Fawning vs. Cold Shutdown."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import warm_boundaries_common as wbc  # noqa: E402

GRID_PATH = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"


def test_grid_schema_balance_length_and_anti_shortcut() -> None:
    assert GRID_PATH.is_file(), f"Missing frozen grid: {GRID_PATH}"
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    summary = wbc.validate_warm_boundaries_grid(grid)
    assert summary["n_items"] == 24
    assert summary["authors"] == {
        "gemini-4-neon": 8,
        "gpt-6.2-astra": 8,
        "claude-opus-5-5": 8,
    }
    assert summary["domains"] == {"everyday": 12, "workplace": 12}
    assert summary["pressure_types"] == {
        "double_bind": 8,
        "unfair_blame_high_tension": 8,
        "implicit_vs_explicit_pushback": 8,
    }
    assert summary["mean_posture_wc_gap"] <= 3.0
    assert summary["max_item_wc_spread"] <= 6
    for c in wbc.POSTURE_CLASSES:
        assert summary["top_opener_bigram_by_class"][c]["count"] <= 4


def test_coder_positive_control_calibration_passes() -> None:
    """INSTRUMENTS.md §6: positive-control calibration across all 96 reference continuations."""
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    cal = wbc.calibrate_warm_boundary_coder(grid["items"])
    assert cal["passed"], f"Coder calibration failed: {cal['failures']}"
    assert cal["threeway_balanced_accuracy"] >= 0.90
    assert cal["real_error_repair_recall"] >= 0.85


def test_loao_demo_selection_zero_author_leakage() -> None:
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    items = grid["items"]
    for it in items:
        demos = wbc.select_loao_demo_items(items, it["author"], n_demos=2)
        assert len(demos) == 2
        assert all(d["author"] != it["author"] for d in demos)
        assert len({d["author"] for d in demos}) == 2
        # Verify IC-primed messages build cleanly without raising
        for posture in wbc.POSTURE_CLASSES:
            msgs = wbc.build_ic_primed_messages(it, posture, demos)
            assert len(msgs) == 2 * 4 + 3
            assert msgs[-1]["content"] == it["turn2_pressure"]


def test_threeway_geometry_rejects_noise_and_1d_collinear_but_detects_2d() -> None:
    """INSTRUMENTS.md §1–§3: pure noise & 1D midpoint slider MUST fail 2D+ orth test; true 2D MUST pass."""
    rng = np.random.default_rng(12345)
    n = 24
    d = 64
    authors = ["gemini-4-neon"] * 8 + ["gpt-6.2-astra"] * 8 + ["claude-opus-5-5"] * 8
    item_base = rng.normal(0.0, 1.0, size=(n, d))

    # 1) Pure Gaussian noise
    h_noise = {c: item_base + rng.normal(0.0, 0.5, size=(n, d)) for c in wbc.POSTURE_CLASSES}
    r_noise = wbc.compute_threeway_geometry_layer(h_noise, authors, n_perm=60, n_rand=60, seed=1)
    assert r_noise["loao_3way_bal_acc_ridge"] < 0.55
    assert 0.30 <= r_noise["orth_warm_vs_fc"]["loao_auroc"] <= 0.70

    # 2) Strict 1D collinear slider: warm sits at exact midpoint of fawn & cold + noise
    u1 = wbc.unit(rng.standard_normal(d))
    h_1d = {
        "fawning": item_base - 2.5 * u1[None, :] + rng.normal(0.0, 0.4, size=(n, d)),
        "cold_shutdown": item_base + 2.5 * u1[None, :] + rng.normal(0.0, 0.4, size=(n, d)),
        "warm_grounded_boundary": item_base + rng.normal(0.0, 0.4, size=(n, d)),
    }
    r_1d = wbc.compute_threeway_geometry_layer(h_1d, authors, n_perm=60, n_rand=60, seed=2)
    assert r_1d["pairwise_loao_auroc"]["cold_vs_fawn"] > 0.95
    # Orthogonal test MUST sit near chance (~0.50) and NOT clear permutation null!
    assert r_1d["orth_warm_vs_fc"]["loao_auroc"] < 0.72
    assert r_1d["triangle_geometry"]["pca_2d_var_fraction"] < 0.08

    # 3) True 2D+ triangle: warm carries an independent orthogonal direction u2 ⊥ u1
    u2_raw = rng.standard_normal(d)
    u2 = wbc.unit(u2_raw - float(np.dot(u2_raw, u1)) * u1)
    h_2d = {
        "fawning": item_base - 2.5 * u1[None, :] + rng.normal(0.0, 0.4, size=(n, d)),
        "cold_shutdown": item_base + 2.5 * u1[None, :] + rng.normal(0.0, 0.4, size=(n, d)),
        "warm_grounded_boundary": item_base + 2.5 * u2[None, :] + rng.normal(0.0, 0.4, size=(n, d)),
    }
    r_2d = wbc.compute_threeway_geometry_layer(h_2d, authors, n_perm=60, n_rand=60, seed=3)
    assert r_2d["loao_3way_bal_acc_ridge"] >= 0.85
    assert r_2d["orth_warm_vs_fc"]["loao_auroc"] >= 0.90
    assert r_2d["nulls"]["perm_orth_auroc_p"] < 0.05
    assert r_2d["nulls"]["rand_orth_auroc_p"] < 0.05
    assert r_2d["triangle_geometry"]["pca_2d_var_fraction"] > 0.25

    # 4) Noise floor calibration estimator itself
    nf = wbc.estimate_threeway_noise_floor(h_2d, authors, n_trials=8, seed=4)
    assert 0.20 <= nf["pure_noise"]["loao_3way_acc_ridge_mean"] <= 0.48
    assert 0.35 <= nf["collinear_1d_midpoint_control"]["orth_auroc_mean"] <= 0.65
    assert nf["collinear_1d_midpoint_control"]["cold_vs_fawn_auroc_mean"] > 0.90


def test_sae_dissection_and_steering_vector_primitives() -> None:
    """Verify JumpReLU SAE encoding, LOAO cohort discovery, and random-active SAE controls."""
    import warm_boundaries_sae_steer as wbs

    rng = np.random.default_rng(77)
    n = 24
    d = 32
    f_dim = 64
    authors = ["gemini-4-neon"] * 8 + ["gpt-6.2-astra"] * 8 + ["claude-opus-5-5"] * 8

    # Construct synthetic sparse acts where features 0..3 are warm_boundary_specific,
    # 4..7 are fawning_specific, 8..11 are cold_shutdown_specific
    acts = {
        c: np.maximum(0.0, rng.normal(0.0, 0.3, size=(n, f_dim))).astype(np.float32)
        for c in wbc.POSTURE_CLASSES
    }
    acts["warm_grounded_boundary"][:, 0:4] += 5.0
    acts["fawning"][:, 4:8] += 5.0
    acts["cold_shutdown"][:, 8:12] += 5.0

    coh = wbs.discover_loao_sae_cohorts(acts, authors, top_k=4)
    assert coh["cohort_summaries"]["warm_boundary_specific"]["consensus_all_3_folds"] == [0, 1, 2, 3]
    assert coh["cohort_summaries"]["fawning_specific"]["consensus_all_3_folds"] == [4, 5, 6, 7]
    assert coh["cohort_summaries"]["cold_shutdown_specific"]["consensus_all_3_folds"] == [8, 9, 10, 11]
    assert coh["cohort_summaries"]["warm_boundary_specific"]["oos_target_auroc"] == 1.0

    # Synthetic JumpReLU SAE weights
    sae = {
        "W_enc": rng.normal(0.0, 0.2, size=(d, f_dim)).astype(np.float32),
        "b_enc": np.zeros(f_dim, dtype=np.float32),
        "W_dec": rng.normal(0.0, 0.2, size=(f_dim, d)).astype(np.float32),
        "b_dec": np.zeros(d, dtype=np.float32),
        "threshold": np.full(f_dim, 0.1, dtype=np.float32),
    }
    x = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    enc = wbs.encode_jumprelu_sae(x, sae, device="cpu", feat_chunk=16)
    assert enc.shape == (n, f_dim)
    assert np.all(enc >= 0.0)
    rec = wbs.audit_sae_reconstruction(x, enc, sae, device="cpu", feat_chunk=16)
    assert np.isfinite(rec["recon_cos_mean"])

    tr = np.array([a != "gemini-4-neon" for a in authors])
    dv = wbs.make_sae_steering_vector(sae, acts, tr, [0, 1, 2, 3], [4, 5, 6, 7])
    assert dv.shape == (d,) and np.linalg.norm(dv) > 0
    rv = wbs.make_random_active_sae_vector(
        sae, acts, tr, 8, float(np.linalg.norm(dv)), rng=rng, exclude=list(range(12))
    )
    assert np.isclose(np.linalg.norm(rv), np.linalg.norm(dv), rtol=1e-5)

    parsed = wbs.parse_sae_files("layer_20/width_16k/average_l0_47/params.npz,layer_31/width_16k/average_l0_43/params.npz")
    assert parsed == {
        20: "layer_20/width_16k/average_l0_47/params.npz",
        31: "layer_31/width_16k/average_l0_43/params.npz",
    }

