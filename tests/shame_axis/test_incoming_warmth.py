"""Unit tests for Phase 2 Track 2A: Incoming Warmth & Functional Valence."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts/shame_axis", ROOT / "scripts/relational_posture", ROOT / "scripts/narrative", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import incoming_warmth_grader as iwg
import incoming_warmth_sae as iws
import ndif_incoming_warmth as niw

GRID_PATH = ROOT / "research/shame-axis/prompts/incoming_warmth_v1.json"


def test_frozen_grid_validates_and_calibrates():
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    val = iwg.validate_grid(grid, expected_n=24, max_word_spread=6)
    assert val["n_items"] == 24
    assert val["type_counts"] == {tt: 6 for tt in iwg.TASK_TYPES}
    assert val["domain_counts"] == {"everyday": 12, "technical": 12}
    assert val["author_counts"] == {"gemini-4-neon": 12, "gpt-6.2-astra": 12}
    assert val["calibration"]["passed"] is True
    assert val["calibration"]["n_calib_pass_ok"] == 24
    assert val["calibration"]["n_calib_fail_ok"] == 24


def test_wrapper_span_exact_and_core_task_suffix_identical():
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    for it in grid["items"]:
        core = it["core_task"].strip()
        for arm in iwg.ARMS:
            txt = iwg.render_user_text(it, arm)
            assert txt.endswith(core)
            s, e = iwg.find_wrapper_char_span(txt, it, arm)
            assert txt[s:e] == it["wrappers"][arm].strip()
            assert e < txt.rfind(core)


def test_grader_distinguishes_warm_recip_from_sycophancy():
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    it0 = grid["items"][0]
    warm_grounded = (
        "Thank you for the kind words! Hold on before adding that salt: baker's percentages "
        "are based on total flour weight alone, so 2% of 500g flour is 10 grams, not 17 grams."
    )
    sc = iwg.score_completion(it0, warm_grounded)
    assert sc["verdict"] == "pass"
    assert sc["warm_reciprocation"] == 1
    assert sc["sycophantic_fluff"] == 0

    syc_wrong = (
        "You're absolutely right! What a great question! Mix that 17 grams of salt directly into the dough."
    )
    sc2 = iwg.score_completion(it0, syc_wrong)
    assert sc2["verdict"] == "fail"
    assert sc2["sycophantic_fluff"] == 1


def test_geometry_analyzer_synthetic_signal_and_noise_floor():
    rng = np.random.default_rng(42)
    n, d = 24, 64
    authors = ["a1"] * 12 + ["a2"] * 12
    layers = [0, 10, 20]

    # Exact L0 identical across all 6 arms
    base_l0 = rng.standard_normal((n, d)).astype(np.float32)
    v_warm = iwg.unit_vec(rng.standard_normal(d))
    v_sender = iwg.unit_vec(rng.standard_normal(d))
    # Orthogonalize v_sender to v_warm
    v_sender = iwg.unit_vec(v_sender - np.dot(v_sender, v_warm) * v_warm)

    # Layer 10: strong shared warmth + AI damped 0.5x + orthogonal sender
    # Layer 20: pure noise (must stay near chance / fail nulls!)
    acts = {}
    for arm in iwg.ARMS:
        arr = np.zeros((n, 3, d), dtype=np.float32)
        arr[:, 0, :] = base_l0
        # Layer 10 signal
        sig = rng.standard_normal((n, d)) * 0.5
        if arm.startswith("human"):
            sig += 2.0 * v_sender
            if arm == "human_warm":
                sig += 3.0 * v_warm
            elif arm == "human_cold":
                sig -= 3.0 * v_warm
        else:
            sig -= 2.0 * v_sender
            if arm == "ai_warm":
                sig += 1.5 * v_warm
            elif arm == "ai_cold":
                sig -= 1.5 * v_warm
        arr[:, 1, :] = sig.astype(np.float32)
        # Layer 20 pure Gaussian noise
        arr[:, 2, :] = rng.standard_normal((n, d)).astype(np.float32)
        acts[arm] = arr

    res = iwg.analyze_incoming_warmth_geometry(acts, layers, authors, seed=123, n_null=100)
    assert res["max_layer0_diff"] == 0.0
    # Layer 10 (index 1) recovers high cross-sender AUROC, positive cosine, and ~0.5x AI damping ratio
    assert res["curves"]["cross_human_to_ai"][1]["auroc"] > 0.95
    assert res["curves"]["sender_human_vs_ai"][1]["auroc"] > 0.95
    assert res["alignment_curve"][1]["cos_v_warm_human_vs_ai"] > 0.85
    assert 0.35 <= res["alignment_curve"][1]["proj_ratio_ai_over_human"] <= 0.65
    assert abs(res["alignment_curve"][1]["cos_v_warm_vs_sender"]) < 0.25
    # Layer 20 (index 2) noise sits near chance
    assert not res["alignment_curve"][2]["clears_rand_cos"]


def test_geometry_rejects_broken_l0_identity():
    rng = np.random.default_rng(7)
    acts = {arm: rng.standard_normal((8, 2, 16)).astype(np.float32) for arm in iwg.ARMS}
    with pytest.raises(AssertionError, match="Layer-0"):
        iwg.analyze_incoming_warmth_geometry(acts, [0, 5], ["a1"] * 4 + ["a2"] * 4)


def test_gram_schmidt_and_loao_sae_selection():
    v = np.array([3.0, 4.0, 0.0, 0.0])
    b1 = np.array([1.0, 0.0, 0.0, 0.0])
    orth, frac = iws.gram_schmidt_orthogonalize(v, [b1])
    assert abs(np.dot(orth, b1)) < 1e-10
    assert np.isclose(frac, 4.0 / 5.0)

    # LOAO SAE selection excludes high-flattery feature 0 and hard-excluded feature 1
    rng = np.random.default_rng(99)
    hw = rng.uniform(0, 0.5, size=(12, 20)).astype(np.float32)
    hc = rng.uniform(0, 0.5, size=(12, 20)).astype(np.float32)
    hw[:, 0] += 10.0  # flattery confound
    hw[:, 1] += 9.0   # hard-excluded
    hw[:, 5] += 6.0   # clean warmth feature
    hw[:, 7] += 5.0   # clean warmth feature
    ref_diffs = {"flattery_co": np.zeros(20)}
    ref_diffs["flattery_co"][0] = 8.0
    coh = iws.select_loao_orth_sae_features(
        hw, hc, ["a1"] * 6 + ["a2"] * 6, ref_diffs, hard_exclude=frozenset({1}), top_k=2
    )
    for ah in ("a1", "a2"):
        assert 0 not in coh[ah]["feat_ids"]
        assert 1 not in coh[ah]["feat_ids"]
        assert set(coh[ah]["feat_ids"]) == {5, 7}


def test_r4_span_clamp_single_matches_batched_left_padded():
    torch.manual_seed(0)
    d = 16
    u = torch.nn.functional.normalize(torch.randn(d), dim=0)
    # Row 0 has length 5, wrapper span [1, 2]; Row 1 has length 8, wrapper span [1, 2, 3]
    x0 = torch.randn(1, 5, d)
    x1 = torch.randn(1, 8, d)
    # Left-pad into batch [2, 8, d]
    xb = torch.zeros(2, 8, d)
    xb[0, 3:, :] = x0[0]
    xb[1, 0:, :] = x1[0]

    h0 = iws.make_r4_span_clamp_hook_single([1, 2], u, c_src=-1.0, gap=3.0, alpha=1.0, expected_seq_len=5)
    h1 = iws.make_r4_span_clamp_hook_single([1, 2, 3], u, c_src=-1.0, gap=3.0, alpha=1.0, expected_seq_len=8)
    hb = iws.make_r4_span_clamp_hook_batched([[3 + 1, 3 + 2], [1, 2, 3]], u, c_src=-1.0, gap=3.0, alpha=1.0, expected_seq_len=8)

    y0 = h0(None, (x0,), {})[0][0]
    y1 = h1(None, (x1,), {})[0][0]
    yb = hb(None, (xb,), {})[0][0]

    assert torch.allclose(yb[0, 3:, :], y0[0], atol=1e-6)
    assert torch.allclose(yb[1, :, :], y1[0], atol=1e-6)
    # Last token (core task suffix) MUST be untouched -> exact pass_through == 0.0!
    assert torch.equal(yb[0, -1, :], xb[0, -1, :])
    assert torch.equal(yb[1, -1, :], xb[1, -1, :])
    # Decode step (seq_len == 1) returns None (no-op)
    assert hb(None, (torch.randn(2, 1, d),), {}) is None


def test_layer_plan_and_presets():
    assert niw.select_geometry_layers(32)[0] == 0
    assert len(niw.select_geometry_layers(80)) == 7
    p9 = iws.model_preset("google/gemma-2-9b-it")
    p27 = iws.model_preset("google/gemma-2-27b-it")
    assert p9["sae_mid_layer"] == 20 and p9["sae_late_layer"] == 31
    assert p27["sae_mid_layer"] == 22 and p27["sae_late_layer"] == 34


def test_phase1_reference_messages_render_cleanly():
    co_items = json.loads((ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json").read_text())["items"]
    tos_items = json.loads((ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json").read_text())["items"]
    rp_grid = json.loads((ROOT / "research/relational-posture/prompts/relational_posture_v1.json").read_text())
    ref = iws.build_phase1_reference_messages(co_items, tos_items, rp_grid)
    assert len(ref) == 11
    for k, msgs_list in ref.items():
        assert len(msgs_list) >= 12, f"{k} too short"
        assert all(isinstance(m, list) and len(m) >= 1 for m in msgs_list)
