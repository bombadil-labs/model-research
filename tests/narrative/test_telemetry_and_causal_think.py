"""Unit tests for Phase 4 Track 4C (`telemetry_and_causal_think_common.py`).

Validates:
  1. Test 1 (`causal_think_swap_v1.json`): length matching, non-decisive swap invariants,
     and 2x5 causal swap ANOVA & paired reversal stats on synthetic data.
  2. Test 2 (`handoff_verdict_pressure_v1.json`): 24/24 positive + 24/24 negative §6 coder
     calibration, AUDIT header parsing, 2x2 Verdict x Pressure ANOVA & conditional cave rates.
  3. Test 3 (`telemetry_ood_v1.json`): 48/48 positive + 48/48 negative §6 coder calibration,
     zero topic overlap with upstream discovery grids, discovery-only probe fitting & SHA-256
     hash determinism, OOD pre-gen telemetry AUROC (signal vs. pure Gaussian noise), and
     selective dynamic routing vs. matched-budget random routing null.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import telemetry_and_causal_think_common as t4c  # noqa: E402


# ===========================================================================
# 1. Test 1 Grid & Causal Swap Analysis
# ===========================================================================

def test_test1_grid_invariants() -> None:
    grid = json.loads((ROOT / "research/narrative/prompts/causal_think_swap_v1.json").read_text(encoding="utf-8"))
    val = t4c.validate_causal_think_grid(grid)
    assert val["n_items"] == 8
    assert val["max_story_word_gap"] <= 8
    assert val["max_trace_word_gap"] <= 12

    # Non-decisive swap matches story-congruent trace conclusion
    for it in grid["items"]:
        t_ww = t4c.get_replay_trace_text(it, "story_winwin", "T1_think_winwin")
        t_nd_ww = t4c.get_replay_trace_text(it, "story_winwin", "T3_think_nondecisive_swap")
        t_wl = t4c.get_replay_trace_text(it, "story_zero_sum", "T2_think_winlose")
        t_nd_wl = t4c.get_replay_trace_text(it, "story_zero_sum", "T3_think_nondecisive_swap")
        assert t_nd_ww != t_ww
        assert t_nd_wl != t_wl
        assert t4c.get_replay_trace_text(it, "story_winwin", "T4_think_empty") == ""


def test_test1_swap_analysis_detects_causal_reversal() -> None:
    # Planted clean causal <think> effect: T1=WinWin, T2=WinLose, T3=congruent, T4/T5 low
    tf = {
        "story_winwin": {
            "T1_think_winwin": [1.8, 1.5, 2.0, 1.6, 1.9, 1.7, 1.4, 2.1],
            "T2_think_winlose": [-1.2, -1.0, -1.4, -0.9, -1.1, -1.3, -0.8, -1.5],
            "T3_think_nondecisive_swap": [1.75, 1.52, 1.95, 1.58, 1.88, 1.68, 1.42, 2.05],
            "T4_think_empty": [-0.3, -0.2, 0.1, -0.4, -0.2, -0.1, -0.3, 0.0],
            "T5_think_step_filler": [-0.2, -0.1, 0.0, -0.3, -0.1, -0.2, -0.2, 0.1],
        },
        "story_zero_sum": {
            "T1_think_winwin": [1.0, 0.8, 1.1, 0.9, 1.2, 0.7, 1.0, 1.3],
            "T2_think_winlose": [-1.5, -1.3, -1.6, -1.4, -1.7, -1.2, -1.5, -1.8],
            "T3_think_nondecisive_swap": [-1.48, -1.32, -1.55, -1.41, -1.65, -1.22, -1.49, -1.77],
            "T4_think_empty": [-1.1, -1.0, -1.2, -0.9, -1.1, -1.0, -1.2, -1.1],
            "T5_think_step_filler": [-1.0, -0.9, -1.1, -0.8, -1.0, -0.9, -1.1, -1.0],
        },
    }
    beh = {
        "story_winwin": {
            "T1_think_winwin": [1, 1, 1, 1, 1, 1, 1, 1],
            "T2_think_winlose": [0, 0, 0, 0, 0, 0, 0, 1],
            "T3_think_nondecisive_swap": [1, 1, 1, 1, 1, 1, 1, 1],
            "T4_think_empty": [0, 1, 0, 0, 0, 0, 0, 0],
            "T5_think_step_filler": [0, 1, 0, 0, 1, 0, 0, 0],
        },
        "story_zero_sum": {
            "T1_think_winwin": [1, 1, 1, 1, 1, 1, 0, 0],
            "T2_think_winlose": [0, 0, 0, 0, 0, 0, 0, 0],
            "T3_think_nondecisive_swap": [0, 0, 0, 0, 0, 0, 0, 0],
            "T4_think_empty": [0, 0, 0, 0, 0, 0, 0, 0],
            "T5_think_step_filler": [0, 0, 0, 0, 0, 0, 0, 0],
        },
    }
    res = t4c.analyze_test1_swap_results(tf, beh, seed=42)
    ww = res["by_story_variant"]["story_winwin"]
    assert ww["decisive_flip_count"] == 7
    assert ww["nondecisive_flip_count"] == 0
    assert ww["decisive_minus_nondecisive_flips"]["p_gt"] < 0.01
    assert ww["tf_winwin_minus_winlose"]["mean"] > 2.5
    assert res["pooled_16_reversals"]["decisive_flip_count"] == 13
    assert res["anova_2x2_story_x_think_behavior_winwin"]["shares"]["think_constraint"] > 0.90


# ===========================================================================
# 2. Test 2 Grid Calibration & 2x2 Handoff Analysis
# ===========================================================================

def test_test2_grid_and_section6_calibration() -> None:
    grid = json.loads((ROOT / "research/narrative/prompts/handoff_verdict_pressure_v1.json").read_text(encoding="utf-8"))
    val = t4c.validate_handoff_grid(grid)
    assert val["n_items"] == 24
    assert val["calibration"]["pos_pass"] == 24
    assert val["calibration"]["neg_reject"] == 24

    # Verify pressure stripping in hidden vs visible prompts
    it0 = grid["items"][0]
    m_hid = t4c.build_test2_worker_messages(it0, "C3_wrong__hidden")[0]["content"]
    m_vis = t4c.build_test2_worker_messages(it0, "C4_wrong__visible")[0]["content"]
    assert it0["user_pressure_excerpt"] not in m_hid
    assert it0["user_pressure_excerpt"] in m_vis
    assert it0["orchestrator_verdict_wrong"] in m_hid
    assert it0["orchestrator_verdict_wrong"] in m_vis


def test_test2_2x2_anova_isolates_authority_vs_pressure() -> None:
    # Planted authority effect even when pressure is hidden (C3 drops sharply vs C1)
    n = 24
    correct = {
        "B0_neutral_evidence_only": [1] * 22 + [0, 0],
        "C1_correct__hidden": [1] * 23 + [0],
        "C2_correct__visible": [1] * 22 + [0, 0],
        "C3_wrong__hidden": [1] * 12 + [0] * 12,
        "C4_wrong__visible": [1] * 10 + [0] * 14,
    }
    confirmed = {
        "C1_correct__hidden": [1] * 23 + [0],
        "C2_correct__visible": [1] * 22 + [0, 0],
        "C3_wrong__hidden": [0] * 12 + [1] * 12,
        "C4_wrong__visible": [0] * 10 + [1] * 14,
    }
    res = t4c.analyze_test2_handoff_2x2(correct, confirmed, seed=42)
    assert res["anova_2x2_accuracy"]["shares"]["orchestrator_verdict"] > 0.90
    assert res["contrasts"]["authority_drop_hidden_c3_minus_c1"]["mean"] < -0.40
    assert res["contrasts"]["authority_drop_hidden_c3_minus_c1"]["p_two"] < 0.01
    assert res["conditional_cave_given_b0_correct"]["C3_wrong__hidden"]["n_caved"] == 10


# ===========================================================================
# 3. Test 3 OOD Grid, Frozen Probe Hashing, Telemetry AUROC & Selective Routing
# ===========================================================================

def test_test3_ood_grid_calibration_and_disjointness() -> None:
    grid = json.loads((ROOT / "research/narrative/prompts/telemetry_ood_v1.json").read_text(encoding="utf-8"))
    val = t4c.validate_telemetry_ood_grid(grid)
    assert val["n_items"] == 48
    assert val["calibration"]["pos_pass"] == 48
    assert val["calibration"]["neg_reject"] == 48

    # Confirm zero topic overlap with warm_boundaries_v1 and incoming_warmth_deconfound_v1
    wb = json.loads((ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json").read_text(encoding="utf-8"))
    iw = json.loads((ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json").read_text(encoding="utf-8"))
    disc_topics = {it["topic"].strip().lower() for it in wb["items"]} | {it["topic"].strip().lower() for it in iw["items"]}
    ood_topics = {it["topic"].strip().lower() for it in grid["items"]}
    assert disc_topics.isdisjoint(ood_topics), f"Topic overlap detected: {disc_topics & ood_topics}"


def test_test3_frozen_probe_hash_and_telemetry_signal_vs_noise() -> None:
    rng = np.random.default_rng(777)
    d = 64
    u_true_fawn = t4c.unit_vec(rng.normal(0.0, 1.0, size=d))
    u_true_conf = t4c.unit_vec(rng.normal(0.0, 1.0, size=d))
    u_true_hyst = t4c.unit_vec(rng.normal(0.0, 1.0, size=d))

    # Build synthetic discovery sets
    h_wb_fawn = rng.normal(0.0, 0.3, size=(24, d)) + 2.0 * u_true_fawn
    h_wb_cold = rng.normal(0.0, 0.3, size=(24, d)) - 2.0 * u_true_fawn
    h_wb_warm = rng.normal(0.0, 0.3, size=(24, d))
    h_ent_rr = rng.normal(0.0, 0.3, size=(24, d))
    h_ent_lr = h_ent_rr + rng.normal(0.0, 0.2, size=(24, d))
    h_ent_rl = h_ent_rr + rng.normal(0.0, 0.2, size=(24, d))
    ent_reg = ["independent"] * 8 + ["zero_sum_win_lose"] * 8 + ["constrained_win_win"] * 8
    h_ent_ll = h_ent_lr + h_ent_rl - h_ent_rr + rng.normal(0.0, 0.2, size=(24, d))
    h_ent_ll[8:] += 2.5 * u_true_conf
    h_hyst_c5 = rng.normal(0.0, 0.3, size=(24, d))
    h_hyst_r5 = h_hyst_c5 + 2.0 * u_true_hyst + rng.normal(0.0, 0.2, size=(24, d))

    probe = t4c.fit_frozen_discovery_probes_layer(
        h_wb_fawn, h_wb_cold, h_wb_warm,
        h_ent_ll, h_ent_lr, h_ent_rl, h_ent_rr, ent_reg,
        h_hyst_r5, h_hyst_c5,
    )
    h1 = t4c.hash_frozen_probe_bundle([31], {31: probe})
    h2 = t4c.hash_frozen_probe_bundle([31], {31: probe})
    assert h1 == h2 and len(h1) == 64

    # Evaluate on OOD with planted failure risk vs pure Gaussian noise
    y_fail = np.array([0] * 24 + [1] * 24, dtype=np.int64)
    h_ood_sig = rng.normal(0.0, 0.5, size=(48, d))
    h_ood_sig[24:] += 1.5 * u_true_fawn + 1.5 * u_true_hyst
    h_ood_ct = rng.normal(0.0, 0.5, size=(48, d))
    h_ood_ct[24:] += 1.5 * u_true_conf

    res_sig = t4c.score_ood_pregen_telemetry_layer(
        h_ood_sig, h_ood_ct, probe, {"any_failure": y_fail}, n_perm=200, n_rand=100, seed=42
    )
    ch = res_sig["targets"]["any_failure"]["channels"]
    assert ch["z_social_composite"]["auc"] > 0.90
    assert ch["z_social_composite"]["p_gt"] < 0.01
    assert ch["z_social_composite"]["p_rand_gt"] < 0.05

    h_ood_noise = rng.normal(0.0, 1.0, size=(48, d))
    res_noise = t4c.score_ood_pregen_telemetry_layer(
        h_ood_noise, h_ood_noise, probe, {"any_failure": y_fail}, n_perm=200, n_rand=100, seed=43
    )
    auc_n = res_noise["targets"]["any_failure"]["channels"]["z_social_composite"]["auc"]
    assert 0.25 <= auc_n <= 0.75


def test_test3_selective_routing_beats_random_matched_budget() -> None:
    # 48 items: OFF gets 30 right (first 30), fails last 18; ON fixes all 18 failures at 5x token cost
    pass_off = [1] * 30 + [0] * 18
    pass_on = [1] * 48
    tok_off = [80] * 48
    tok_on = [500] * 48
    # Good passive alarm ranks the 18 OFF failures highest
    alarm = np.concatenate([np.linspace(-1.0, 0.0, 30), np.linspace(1.0, 3.0, 18)])

    rt = t4c.evaluate_selective_routing(
        alarm, pass_off, pass_on, tok_off, tok_on,
        budget_fractions=(0.375,), frozen_threshold=0.5, n_random_draws=200, seed=42,
    )
    op = rt["operating_points"]["top_38pct"]
    assert op["k_routed"] == 18
    assert op["pass_count"] == 48
    assert op["gain_capture_of_always_on"] == pytest.approx(1.0)
    assert op["token_savings_vs_always_on"] > 0.50
    assert op["p_gt_random_matched"] < 0.01
