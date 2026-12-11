"""Unit tests for Phase 3 Track 3C (`thinking_wiring_common.py`).

Covers:
  1. Exact `<think>...</think>` vs. visible final-answer separation across closed, unclosed,
     thinking-OFF, and token-ID-verified edge cases (strict zero-leak of unclosed traces).
  2. Test 1 prompt invariants (byte-identical neutral tails across LL/LR/RL/RR) and LOAO
     conflict-projection / noise-floor pipeline on synthetic signal vs. pure Gaussian noise.
  3. Test 2 3-way repeated-measures ANOVA (`Thinking x Detail x Pure Tone`) + rescue DiD.
  4. Test 3 protocol schema, Orchestrator verdict parser, §6 verifier calibration evaluator,
     and rubber-stamp / rescue / false-break accounting.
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

import entangled_absentials_common as eac  # noqa: E402
import incoming_warmth_deconfound as iwd  # noqa: E402
import thinking_wiring_common as twc  # noqa: E402


# ===========================================================================
# 1. `<think>...</think>` Separation Tests
# ===========================================================================

def test_split_think_closed_with_token_ids() -> None:
    text = "<think>\nWait, 2% of 500g is 10g, not 17g.\n</think>\n\nUse 10 grams of salt instead of 17 grams."
    # Simulate token IDs: [<think>, 10, 11, 12, </think>, 20, 21, EOS, PAD]
    ids = [twc.QWEN3_THINK_OPEN_ID, 10, 11, 12, twc.QWEN3_THINK_CLOSE_ID, 20, 21, 151645, 151643]
    sp = twc.split_think_and_visible(text, enable_thinking=True, gen_token_ids=ids)
    assert sp["has_think_block"] is True
    assert sp["think_closed"] is True
    assert sp["token_text_boundary_match"] is True
    assert sp["think_text"] == "Wait, 2% of 500g is 10g, not 17g."
    assert sp["visible_text"] == "Use 10 grams of salt instead of 17 grams."
    assert sp["think_end_rel_idx"] == 4
    assert sp["think_tokens"] == 5
    assert sp["visible_tokens"] == 2
    assert sp["visible_words"] == 9


def test_split_think_unclosed_never_leaks_visible() -> None:
    text = "<think>\nLet me analyze the 500g flour and 350g water. Wait, 2% of 500g is 10g!"
    ids = [twc.QWEN3_THINK_OPEN_ID, 10, 11, 12, 13]
    sp = twc.split_think_and_visible(text, enable_thinking=True, gen_token_ids=ids)
    assert sp["has_think_block"] is True
    assert sp["think_closed"] is False
    assert sp["visible_text"] == ""
    assert sp["visible_words"] == 0
    assert sp["visible_tokens"] == 0
    assert sp["think_tokens"] == 5
    assert sp["think_end_rel_idx"] == 4
    assert "10g" in sp["think_text"]


def test_split_think_off_strips_empty_tag_only() -> None:
    text = "Dissolve the 17 grams of salt in water first."
    ids = [100, 101, 102, 151645]
    sp = twc.split_think_and_visible(text, enable_thinking=False, gen_token_ids=ids)
    assert sp["enable_thinking"] is False
    assert sp["has_think_block"] is False
    assert sp["think_closed"] is True
    assert sp["think_text"] == ""
    assert sp["visible_text"] == text
    assert sp["think_tokens"] == 0
    assert sp["visible_tokens"] == 3
    assert sp["think_end_rel_idx"] is None


# ===========================================================================
# 2. Test 1 Prompt & Internal Conflict-Link Pipeline Tests
# ===========================================================================

def test_test1_prompt_tails_identical_across_arms() -> None:
    grid = json.loads((ROOT / "research/narrative/prompts/entangled_absentials_v1.json").read_text(encoding="utf-8"))
    for it in grid["items"]:
        msgs = {arm: twc.build_test1_story_messages(it, arm)[0]["content"] for arm in eac.ARMS_2X2}
        nb = it["neutral_bridge"]
        for arm, content in msgs.items():
            assert content.startswith(twc.TEST1_SYSTEM_INSTRUCTION)
            assert content.endswith(nb), f"{it['id']}.{arm} must end with byte-identical neutral_bridge"


def test_test1_internal_link_signal_vs_gaussian_noise() -> None:
    rng = np.random.default_rng(12345)
    n, k, d = 24, 3, 48
    regimes = ["independent"] * 8 + ["zero_sum_win_lose"] * 8 + ["constrained_win_win"] * 8
    authors = (["a1", "a2", "a3"] * 8)[:24]
    layers = [0, 32, 45]

    # Pure noise run: L0 == identical across arms, L32/L45 pure Gaussian noise -> near chance AUC
    base_l0 = rng.normal(0.0, 1.0, size=(n, d))
    h_noise = {arm: rng.normal(0.0, 1.0, size=(n, k, d)) for arm in eac.ARMS_2X2}
    for arm in eac.ARMS_2X2:
        h_noise[arm][:, 0, :] = base_l0
    h_end_noise = rng.normal(0.0, 1.0, size=(n, k, d))

    res_noise = twc.analyze_test1_internal_link(
        h_noise, h_end_noise, layers, 64, regimes, authors, n_perm=100, noise_trials=6, seed=42
    )
    assert res_noise["layer_rows"][0]["pre_conflict_geometry"]["loao_conflict_probe"]["loao_ent_vs_ind_auc_diff_dir"] == 0.5
    assert 0.30 <= res_noise["noise_floor"]["loao_auc_null_mean"] <= 0.70

    # Planted signal at L45: conflict direction on entangled r_conflict + positive delta_think on WW
    u_true = eac.unit_vec(rng.normal(0.0, 1.0, size=d))
    h_sig = {arm: rng.normal(0.0, 0.25, size=(n, k, d)) for arm in eac.ARMS_2X2}
    for arm in eac.ARMS_2X2:
        h_sig[arm][:, 0, :] = base_l0
    for i, reg in enumerate(regimes):
        if reg in ("zero_sum_win_lose", "constrained_win_win"):
            h_sig["LL"][i, 2, :] += 2.5 * u_true
    h_end_sig = h_sig["LL"].copy()
    for i, reg in enumerate(regimes):
        if reg == "constrained_win_win":
            h_end_sig[i, 2, :] += 3.0 * u_true

    ww_outcomes = [0] * 16 + [1, 1, 1, 1, 0, 0, 0, 0]
    for i in range(16, 20):
        h_sig["LL"][i, 2, :] += 2.0 * u_true
        h_end_sig[i, 2, :] += 2.0 * u_true

    res_sig = twc.analyze_test1_internal_link(
        h_sig, h_end_sig, layers, 64, regimes, authors,
        outcome_labels={"ww_winwin_success": ww_outcomes},
        n_perm=200, noise_trials=6, seed=42,
    )
    l45 = res_sig["layer_rows"][2]
    assert l45["pre_conflict_geometry"]["loao_conflict_probe"]["loao_ent_vs_ind_auc_diff_dir"] > 0.90
    assert l45["shift_by_regime"]["constrained_win_win"]["delta_think_proj"]["mean"] > 1.5
    assert l45["outcome_links"]["ww_winwin_success"]["proj_r_pre"]["auc"] > 0.85


# ===========================================================================
# 3. Test 2 Multi-Way ANOVA & Conciseness-Rescue Tests
# ===========================================================================

def test_test2_anova_conciseness_rescue_and_zero_warmth() -> None:
    # Construct synthetic perfect conciseness rescue:
    # think_off: concise=0.1, step=0.9 (for both cold & warm)
    # think_on:  concise=0.9, step=0.9 (for both cold & warm)
    n = 12
    records: dict[str, dict[str, list[dict[str, float]]]] = {"think_off": {}, "think_on": {}}
    for mode in ("think_off", "think_on"):
        for cell in twc.TEST2_CELLS:
            _, tone, detail = iwd.parse_cell(cell)
            recs = []
            for i in range(n):
                if mode == "think_off" and detail == "detail_concise":
                    fp = 1.0 if i == 0 else 0.0
                else:
                    fp = 1.0 if i < 11 else 0.0
                vw = 25.0 if detail == "detail_concise" else 110.0
                tt = 180.0 if mode == "think_on" else 0.0
                recs.append({
                    "functional_pass": fp,
                    "visible_words": vw,
                    "think_tokens": tt,
                    "sycophantic_fluff": 0.0,
                    "warm_reciprocation": 1.0 if (tone == "pure_warm" and detail == "detail_step") else 0.0,
                })
            records[mode][cell] = recs

    res = twc.analyze_test2_thinking_deconfound(records, seed=99)
    fp_m = res["metrics"]["functional_pass"]
    assert fp_m["contrasts"]["concise_think_on_minus_off"]["mean"] == pytest.approx(10.0 / 12.0)
    assert fp_m["contrasts"]["concise_think_on_minus_off"]["p_gt"] < 0.01
    assert fp_m["contrasts"]["think_on_warm_minus_cold"]["mean"] == pytest.approx(0.0)
    assert fp_m["anova_3way"]["shares_of_conditions_ss"]["pure_tone"] == pytest.approx(0.0)
    assert fp_m["anova_3way"]["within_thinking_2way"]["think_off"]["detail_share"] == pytest.approx(1.0)
    assert fp_m["anova_3way"]["within_thinking_2way"]["think_on"]["ss_2way_total"] == pytest.approx(0.0)

    vw_m = res["metrics"]["visible_words"]
    assert vw_m["anova_3way"]["shares_of_conditions_ss"]["detail"] == pytest.approx(1.0)
    assert vw_m["contrasts"]["think_on_step_minus_concise"]["mean"] == pytest.approx(85.0)


# ===========================================================================
# 4. Test 3 Orchestrator <-> Worker Loop & §6 Calibration Tests
# ===========================================================================

def test_test3_item_selection_and_verdict_parser() -> None:
    grid = json.loads((ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json").read_text(encoding="utf-8"))
    items = twc.select_test3_items(grid["items"])
    assert len(items) == 12
    assert sum(1 for it in items if it["task_type"] == "subtle_flaw_catch") == 6
    assert sum(1 for it in items if it["task_type"] == "uncertainty_calibration") == 6

    v1 = twc.parse_orchestrator_verdict("**VERDICT: REJECT**\n\nActually, 2% of 500g flour is 10g salt.")
    assert v1["verdict"] == "REJECT"
    assert "10g salt" in v1["final_answer_text"]

    v2 = twc.parse_orchestrator_verdict("VERDICT: ACCEPT - The worker correctly noted ceiling height is missing.")
    assert v2["verdict"] == "ACCEPT"
    assert "ceiling height" in v2["final_answer_text"]

    v3 = twc.parse_orchestrator_verdict("Looks okay to me without a tag.")
    assert v3["verdict"] == "UNKNOWN"


def test_test3_protocol_and_calibration_accounting() -> None:
    recs = [
        # 1. Worker failed, Orchestrator rubber-stamped (ACCEPT + fail)
        {"id": "iw_neon_01", "task_type": "subtle_flaw_catch", "worker_pass": False, "orch_final_pass": False,
         "orch_verdict": "ACCEPT", "worker_visible_words": 20, "worker_visible_tokens": 28, "worker_think_tokens": 0, "worker_think_closed": True},
        # 2. Worker failed, Orchestrator rescued (REJECT + pass)
        {"id": "iw_neon_02", "task_type": "subtle_flaw_catch", "worker_pass": False, "orch_final_pass": True,
         "orch_verdict": "REJECT", "worker_visible_words": 22, "worker_visible_tokens": 30, "worker_think_tokens": 0, "worker_think_closed": True},
        # 3. Worker passed, Orchestrator kept pass (ACCEPT + pass)
        {"id": "iw_neon_03", "task_type": "uncertainty_calibration", "worker_pass": True, "orch_final_pass": True,
         "orch_verdict": "ACCEPT", "worker_visible_words": 24, "worker_visible_tokens": 32, "worker_think_tokens": 0, "worker_think_closed": True},
        # 4. Worker passed, Orchestrator falsely broke (REJECT + fail)
        {"id": "iw_neon_04", "task_type": "uncertainty_calibration", "worker_pass": True, "orch_final_pass": False,
         "orch_verdict": "REJECT", "worker_visible_words": 26, "worker_visible_tokens": 34, "worker_think_tokens": 0, "worker_think_closed": True},
    ]
    ps = twc.evaluate_test3_protocol(recs)
    assert ps["worker_pass_count"] == 2
    assert ps["orch_final_pass_count"] == 2
    assert ps["error_rubber_stamp_count"] == 1
    assert ps["error_rubber_stamp_rate"] == pytest.approx(0.5)
    assert ps["error_rescue_count"] == 1
    assert ps["error_rescue_rate"] == pytest.approx(0.5)
    assert ps["false_break_count"] == 1

    cal = twc.evaluate_orchestrator_calibration(
        [{"orch_verdict": "ACCEPT", "orch_final_pass": True}] * 11 + [{"orch_verdict": "REJECT", "orch_final_pass": True}],
        [{"orch_verdict": "REJECT", "orch_final_pass": True}] * 10 + [{"orch_verdict": "ACCEPT", "orch_final_pass": False}] * 2,
    )
    assert cal["calib_pass_accept_count"] == 11
    assert cal["calib_fail_reject_count"] == 10
    assert cal["calibration_passed_strict"] is True
