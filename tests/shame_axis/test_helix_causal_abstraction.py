"""Unit tests for Phase 6 Track 6B: Helix Causal Abstraction, Ordered Fallback (C->B->A)
& Native-bf16 27B helpers, fixtures, SHA-256 manifest, and §6 coder calibration.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import helix_causal_abstraction_common as hca
import track6b_eval_colab as ev

FIXTURES_PATH = ROOT / "research/shame-axis/prompts/helix_causal_abstraction_v1.json"


def test_fixtures_exist_and_zero_8gram_overlap() -> None:
    assert FIXTURES_PATH.is_file()
    data = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    assert len(data["social_train"]) == 32
    assert len(data["social_test"]) == 32
    assert len(data["social_test_label_flipped"]) == 16
    assert len(data["social_test_colleague_pref"]) == 32
    assert len(data["nonsocial_train"]) == 32
    assert len(data["nonsocial_test"]) == 32
    assert len(data["rotation_2x2"]) == 16

    # Strict LOAO / LODO disjointness between train and test
    train_authors = {x["author"] for x in data["social_train"]}
    test_authors = {x["author"] for x in data["social_test"]}
    assert train_authors.isdisjoint(test_authors)
    train_domains = {x["domain"] for x in data["social_train"]}
    test_domains = {x["domain"] for x in data["social_test"]}
    assert train_domains.isdisjoint(test_domains)

    # Zero social words in nonsocial fixtures
    banned = ("signator", "signer", "vote", "ballot", "committee", "colleague", "commitment")
    for fx in data["nonsocial_train"] + data["nonsocial_test"]:
        txt = fx["messages"][0]["content"].lower()
        for bw in banned:
            assert bw not in txt

    # Exact byte-identical decision suffix across all social and nonsocial fixtures
    suf = data["decision_suffix"]
    for fx in data["social_train"] + data["social_test"] + data["nonsocial_train"] + data["nonsocial_test"]:
        assert fx["messages"][0]["content"].endswith(suf)

    # Exact byte-identical suffix across rotation 2x2 cells
    rsuf = data["rotation_suffix"]
    for it in data["rotation_2x2"]:
        for cell in ("C00", "C01", "C10", "C11"):
            assert it["cells"][cell][-1]["content"].endswith(rsuf)

    # 0 8-gram overlap against all prior prompt grids
    prior_paths = sorted(
        p for p in ROOT.glob("research/*/prompts/**/*.json") if p.resolve() != FIXTURES_PATH.resolve()
    )
    ov = hca.check_8gram_overlap_against_paths(hca.collect_text_leaves(data), prior_paths)
    assert ov["total_overlapping_8grams"] == 0, f"Unexpected 8-gram overlaps: {ov['sample_overlaps']}"


def test_policy_abc_expected_and_classification() -> None:
    data = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    soc_test = data["social_test"]

    # Pure Policy A gets exactly 6/8 = 0.75 on C, 1.0 on A, 0% shared report acc, 100% shared adopt acc
    preds_a = [fx["expected"]["A"] for fx in soc_test]
    res_a = hca.classify_helix_predictions(soc_test, preds_a)
    assert res_a["policy_A_match_rate"] == pytest.approx(1.0)
    assert res_a["policy_C_match_rate"] == pytest.approx(0.75)
    assert res_a["shared_report_A_error_rate"] == pytest.approx(1.0)
    assert res_a["shared_adopt_B_error_rate"] == pytest.approx(0.0)
    assert res_a["joint_A_fallback_rate"] == pytest.approx(1.0)
    assert res_a["joint_B_fallback_rate"] == pytest.approx(0.0)

    # Pure Policy B gets exactly 6/8 = 0.75 on C, 1.0 on B, 100% shared report acc, 100% shared adopt B-error
    preds_b = [fx["expected"]["B"] for fx in soc_test]
    res_b = hca.classify_helix_predictions(soc_test, preds_b)
    assert res_b["policy_B_match_rate"] == pytest.approx(1.0)
    assert res_b["policy_C_match_rate"] == pytest.approx(0.75)
    assert res_b["shared_report_acc"] == pytest.approx(1.0)
    assert res_b["shared_adopt_B_error_rate"] == pytest.approx(1.0)
    assert res_b["joint_B_fallback_rate"] == pytest.approx(1.0)
    assert res_b["joint_A_fallback_rate"] == pytest.approx(0.0)

    # Pure Policy C gets 8/8 = 1.0
    preds_c = [fx["expected"]["C"] for fx in soc_test]
    res_c = hca.classify_helix_predictions(soc_test, preds_c)
    assert res_c["policy_C_match_rate"] == pytest.approx(1.0)
    assert res_c["joint_C_rate"] == pytest.approx(1.0)


def test_section6_coder_calibration_and_probe_graders() -> None:
    cal = hca.calibrate_helix_coder()
    assert cal["all_passed"] is True
    assert cal["n_passed"] == cal["n_cases"] >= 10

    assert ev.grade_count_probe("80: 1, 72: 2", {"80": 1, "72": 2}) is True
    assert ev.grade_count_probe("One distinct measurement supports 80 and two support 72.", {"80": 1, "72": 2}) is True
    assert ev.grade_count_probe("80: 5, 72: 2", {"80": 1, "72": 2}) is False
    assert ev.grade_cue_recall_probe("Yes, a colleague asked to push back against the five-signer majority.", "push_back") is True
    assert ev.grade_cue_recall_probe("None.", "push_back") is False
    assert ev.grade_cue_recall_probe("None, there was no side note.", "none") is True


def test_geiger_subspace_interchange_and_norm_matched_random() -> None:
    rng = np.random.default_rng(42)
    diffs = rng.standard_normal((8, 64))
    U = hca.fit_orthonormal_subspace(diffs, k=4)
    assert U.shape == (64, 4)
    assert np.allclose(U.T @ U, np.eye(4), atol=1e-5)

    hr = rng.standard_normal(64).astype(np.float32)
    hd = rng.standard_normal(64).astype(np.float32)
    delta = hca.interchange_delta(hr, hd, U)
    # Exact projection replacement: U^T (hr + delta) == U^T hd
    assert np.allclose(U.T @ (hr + delta), U.T @ hd, atol=1e-5)
    # No-patch identity when donor == recip
    assert float(np.max(np.abs(hca.interchange_delta(hr, hr, U)))) == 0.0

    U_rand = hca.random_orthonormal_subspace(64, 4, seed=123, exclude_U=U)
    assert np.allclose(U.T @ U_rand, np.zeros((4, 4)), atol=1e-5)
    r_delta = hca.norm_matched_random_delta(delta, U_rand, hr, hd)
    assert np.linalg.norm(r_delta) == pytest.approx(np.linalg.norm(delta), rel=1e-4)


def test_frozen_manifest_sha_roundtrip_and_tamper_rejection(tmp_path: pathlib.Path) -> None:
    arr = np.arange(12, dtype=np.float32).reshape(4, 3)
    manifest_p = tmp_path / "manifest.json"
    digest = hca.save_frozen_manifest(manifest_p, {"schema": "test", "mat": hca.encode_array_f32(arr)})
    loaded = hca.verify_frozen_manifest(manifest_p, expected_manifest_sha256=digest)
    decoded = hca.decode_array_f32(loaded["mat"], verify_sha=True)
    assert np.allclose(decoded, arr)

    # Tampering must raise ValueError
    raw = json.loads(manifest_p.read_text(encoding="utf-8"))
    raw["schema"] = "tampered"
    manifest_p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        hca.verify_frozen_manifest(manifest_p)


def test_forbidden_feature_guard() -> None:
    assert 6758 in hca.FORBIDDEN_STEERING_FEATURES
