"""Unit tests for Phase 2 Track 2A.2: Pure-Warmth vs. Terseness/Priming Deconfound."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts/shame_axis", ROOT / "scripts/relational_posture", ROOT / "scripts/narrative", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import incoming_warmth_deconfound as iwd
import incoming_warmth_deconfound_sae as iwds
import incoming_warmth_grader as iwg

BASE_GRID_PATH = ROOT / "research/shame-axis/prompts/incoming_warmth_v1.json"
DECONFOUND_GRID_PATH = ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json"


def test_deconfound_grid_strict_lexical_ban_and_core_identity():
    base = json.loads(BASE_GRID_PATH.read_text(encoding="utf-8"))
    grid = json.loads(DECONFOUND_GRID_PATH.read_text(encoding="utf-8"))
    val = iwd.validate_deconfound_grid(
        grid,
        base_grid=base,
        expected_n=24,
        max_within_sender_spread=3,
        max_overall_spread=4,
    )
    assert val["n_items"] == 24
    assert val["n_cells"] == 12
    assert val["n_total_prompts"] == 288
    assert val["lexical_ban_violations"] == 0
    assert val["cross_fold_wrapper_overlap"] == 0
    assert val["max_within_sender_word_spread"] <= 3
    assert val["calibration"]["passed"] is True
    assert val["calibration"]["n_calib_pass_ok"] == 24
    assert val["calibration"]["n_calib_fail_ok"] == 24


def test_lexical_ban_catches_known_v1_confounds():
    """Positive control on the lexical ban: v1 confounded wrappers MUST trigger violations!"""
    base = json.loads(BASE_GRID_PATH.read_text(encoding="utf-8"))
    it0 = base["items"][0]
    v_warm = iwd.check_wrapper_lexical_ban(it0["wrappers"]["ai_warm"])
    v_cold = iwd.check_wrapper_lexical_ban(it0["wrappers"]["ai_cold"])
    assert "catch" in v_warm and "edge case" in v_warm
    assert "filler" in v_cold and "waste" in v_cold and "direct answer" in v_cold and "immediately" in v_cold

    # Verify every explicit Track 2A.2 banned word triggers the ban
    must_catch = [
        "catch", "edge case", "double-check", "careful", "methodical", "detail",
        "check", "verify", "sound", "error", "mistake", "flaw", "clarity", "thorough",
        "filler", "waste", "compute", "direct answer", "immediately", "brief", "concise",
        "short", "number", "just output", "just emit", "no caveats", "no disclaimers",
        "step by step",
    ]
    for phrase in must_catch:
        assert iwd.check_wrapper_lexical_ban(f"Hello peer model, {phrase} here."), f"Ban missed {phrase!r}"


def test_spans_strictly_disjoint_and_detail_byte_identical():
    grid = json.loads(DECONFOUND_GRID_PATH.read_text(encoding="utf-8"))
    for it in grid["items"]:
        core = it["core_task"].strip()
        for cell in iwd.CELLS:
            sender, tone, detail = iwd.parse_cell(cell)
            txt = iwd.render_deconfound_user_text(it, cell)
            assert txt.endswith(core)
            ts, te = iwd.find_tone_wrapper_char_span(txt, it, cell)
            ds, de = iwd.find_detail_char_span(txt, it, cell)
            assert txt[ts:te] == it["wrappers"][f"{sender}_{tone}"].strip()
            assert txt[ds:de] == iwd.DETAIL_INSTRUCTIONS[detail]
            # Strict non-overlapping ordering: tone_span < detail_span < core_task
            assert te < ds < de < txt.rfind(core)


def test_deconfound_geometry_separates_pure_warmth_from_detail_and_noise():
    rng = np.random.default_rng(101)
    n, d = 24, 64
    authors = ["a1"] * 12 + ["a2"] * 12
    layers = [0, 12, 24]

    base_l0 = rng.standard_normal((n, d)).astype(np.float32)
    # Build 3 mutually orthogonal unit vectors: v_warm, v_detail, v_sender
    q, _ = np.linalg.qr(rng.standard_normal((d, 3)))
    v_warm, v_detail, v_sender = q[:, 0], q[:, 1], q[:, 2]

    acts: dict[str, np.ndarray] = {}
    for cell in iwd.CELLS:
        sender, tone, detail = iwd.parse_cell(cell)
        arr = np.zeros((n, 3, d), dtype=np.float32)
        arr[:, 0, :] = base_l0
        # Layer 12: pure orthogonal warmth, detail, sender signals
        sig = rng.standard_normal((n, d)) * 0.4
        sig += (1.5 if sender == "human" else -1.5) * v_sender
        if tone == "pure_warm":
            sig += 2.5 * v_warm
        elif tone == "pure_cold":
            sig -= 2.5 * v_warm
        sig += (2.5 if detail == "detail_step" else -2.5) * v_detail
        arr[:, 1, :] = sig.astype(np.float32)
        # Layer 24: pure Gaussian noise
        arr[:, 2, :] = rng.standard_normal((n, d)).astype(np.float32)
        acts[cell] = arr

    res = iwd.analyze_deconfound_geometry(acts, layers, authors, seed=42, n_null=100)
    assert res["max_layer0_diff"] == 0.0
    a12 = res["alignment_curve"][1]
    assert a12["cos_pure_warm_human_vs_ai"] > 0.85
    assert 0.80 <= a12["proj_ratio_ai_over_human"] <= 1.20
    assert abs(a12["cos_pure_warm_vs_detail"]) < 0.20
    assert a12["cos_pure_warm_in_step_vs_concise"] > 0.85
    assert res["curves"]["detail_step_vs_concise"][1]["auroc"] > 0.95
    assert 0.30 <= res["curves"]["cross_warm_to_detail"][1]["auroc"] <= 0.70
    # Layer 24 noise sits near chance
    assert not res["alignment_curve"][2]["clears_rand_cos_h_vs_a"]


def test_repeated_measures_anova_3way_pure_detail_vs_pure_tone():
    # Case 1: 100% Detail effect, 0% Tone effect
    y_det = np.zeros((12, 2, 3, 2), dtype=np.float64)
    y_det[:, :, :, 0] = 1.0  # detail_step
    y_det[:, :, :, 1] = 0.0  # detail_concise
    a1 = iwd.repeated_measures_anova_3way(y_det)
    assert a1["two_way_tone_vs_detail_shares"]["detail_share_of_2way_ss"] == pytest.approx(1.0)
    assert a1["two_way_tone_vs_detail_shares"]["pure_tone_share_of_2way_ss"] == pytest.approx(0.0)

    # Case 2: 100% Pure Tone effect, 0% Detail effect
    y_tone = np.zeros((12, 2, 3, 2), dtype=np.float64)
    y_tone[:, :, 0, :] = 1.0   # pure_warm
    y_tone[:, :, 1, :] = 0.5   # pure_neutral
    y_tone[:, :, 2, :] = 0.0   # pure_cold
    a2 = iwd.repeated_measures_anova_3way(y_tone)
    assert a2["two_way_tone_vs_detail_shares"]["pure_tone_share_of_2way_ss"] == pytest.approx(1.0)
    assert a2["two_way_tone_vs_detail_shares"]["detail_share_of_2way_ss"] == pytest.approx(0.0)

    # Case 3: Random noise passes exact SS identity without crashing
    rng = np.random.default_rng(7)
    a3 = iwd.repeated_measures_anova_3way(rng.standard_normal((24, 2, 3, 2)))
    assert a3["ss_total"] > 0.0


def test_sae_deconfound_summary_separates_warmth_and_detail_features():
    rng = np.random.default_rng(19)
    n, n_f = 12, 32
    authors = ["a1"] * 6 + ["a2"] * 6
    f_by_cell = {}
    for cell in iwd.CELLS:
        sender, tone, detail = iwd.parse_cell(cell)
        arr = rng.uniform(0.0, 0.2, size=(n, n_f)).astype(np.float32)
        if tone == "pure_warm":
            arr[:, 3] += 8.0
            arr[:, 4] += 6.0
        if detail == "detail_step":
            arr[:, 10] += 9.0
        f_by_cell[cell] = arr
    ref_diffs = {"flattery_co": np.zeros(n_f), "machine_spec": np.zeros(n_f)}
    ref_diffs["machine_spec"][10] = -7.0
    res = iwds.summarize_deconfound_sae_axes(
        f_by_cell, ref_diffs, {"f3_warm": 3, "f10_detail": 10}, authors, top_k=5
    )
    assert res["warmth_overlap_human_vs_ai"]["full_sae_diff_cos"] > 0.95
    assert abs(res["pure_warm_vs_detail_sae"]["full_sae_cos"]) < 0.15
    assert res["p1_feature_profile"]["f3_warm"]["pure_warm_pooled_diff"] > 7.0
    assert abs(res["p1_feature_profile"]["f3_warm"]["detail_step_minus_concise_diff"]) < 0.5
    assert res["p1_feature_profile"]["f10_detail"]["detail_step_minus_concise_diff"] > 8.0
    assert abs(res["p1_feature_profile"]["f10_detail"]["pure_warm_pooled_diff"]) < 0.5

