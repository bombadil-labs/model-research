"""Unit tests for Sub-Experiment 1C (`scripts/narrative/goal_reveal_scale.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import goal_reveal_scale as mod


def test_all_four_frozen_grids_build_cleanly() -> None:
    ri_cases, _ = mod.build_reveal_invariance_cases(mod.PROMPTS_DIR / "reveal_invariance_v1.json")
    assert len(ri_cases) == 192
    gr_cases, _ = mod.build_goal_relative_cases(mod.PROMPTS_DIR / "goal_relative_v1.json")
    assert len(gr_cases) == 192
    cal, st, ne, q, _ = mod.build_goal_reversal_cells(mod.PROMPTS_DIR / "goal_reversal_v5.json")
    assert (len(cal), len(st), len(ne)) == (32, 192, 48)
    assert "name" in q.lower()
    ctrl, ro_st, dup, _, _, _ = mod.build_reveal_order_cells(
        mod.PROMPTS_DIR / "goal_route_cross_v1.json",
        mod.PROMPTS_DIR / "reveal_order_v1.json",
    )
    assert (len(ctrl), len(ro_st), len(dup)) == (192, 384, 24)


def test_four_format_probe_signal_vs_noise_and_clause_flip() -> None:
    rng = np.random.default_rng(11)
    n_sites, d = 13, 16
    # Shared signal across all 4 formats -> primary_mid_acc == 1.0
    base = rng.normal(size=(12, 4, 2, 2, n_sites, d)) * 0.05
    base[:, :, :, :, 0, :] = 0.0  # exact layer-0 null
    bridge = np.zeros_like(base)
    body = np.zeros_like(base)
    sig_dir = np.eye(d)[0]
    for w in (0, 1):
        for r in (0, 1):
            sign = 1.0 if w == r else -1.0
            base[:, :, w, r, 1:, :] += sign * sig_dir
    rep = mod.score_four_format_probe(
        base, bridge, body=body, halves=["a"] * 6 + ["b"] * 6, half_names=("a", "b"),
        n_null=100, n_boot=200, seed=1, compute_rdm=True,
    )
    assert rep["primary_mid_acc"] == 1.0
    assert rep["exact_nulls"]["layer0_max_dev_from_half"] == 0.0
    assert rep["exact_nulls"]["pre_handover"] == 0.5
    assert rep["exact_nulls"]["no_world"] == 0.5

    # Clause-order flipped signal (formats 1 & 3 inverted) -> primary_mid_acc == 0.0, timing == 1.0!
    flipped = base.copy()
    flipped[:, 1, :, :, 1:, :] *= -1.0
    flipped[:, 3, :, :, 1:, :] *= -1.0
    rep_f = mod.score_four_format_probe(
        flipped, bridge, body=body, halves=["a"] * 6 + ["b"] * 6, half_names=("a", "b"),
        n_null=100, n_boot=200, seed=2,
    )
    assert rep_f["primary_mid_acc"] == 0.0
    assert rep_f["timing_or_fact_mid_acc"] == 1.0
    assert rep_f["clause_or_cue_mid_acc"] == 0.0


def test_goal_reversal_and_reveal_order_evaluators_perfect_scores() -> None:
    cal, st, ne, _, _ = mod.build_goal_reversal_cells(mod.PROMPTS_DIR / "goal_reversal_v5.json")
    margins = {}
    for c in (*cal, *st):
        margins[c.id] = 2.0 if c.meta["goal"] == 0 else -2.0
    for c in ne:
        margins[c.id] = 0.0
    ev = mod.evaluate_goal_reversal_scores(cal, st, ne, margins, seed=5)
    assert ev["calibration_all_pass"] is True
    assert ev["story_strict_cells"] == 192
    assert ev["story_strict_reversals"] == 96
    assert ev["story_domain_paraphrase_reversals_of_24"] == 24
    assert ev["exact_domain_sign_p"] == 1.0 / 4096.0

    ctrl, ro_st, dup, src, _, _ = mod.build_reveal_order_cells(
        mod.PROMPTS_DIR / "goal_route_cross_v1.json",
        mod.PROMPTS_DIR / "reveal_order_v1.json",
    )
    ro_m = {}
    for c in (*ctrl, *ro_st):
        # Plan A wins when world == goal
        ro_m[c.id] = 2.0 if c.meta["world"] == c.meta["goal"] else -2.0
    for d_c in dup:
        ro_m[d_c.id] = ro_m[d_c.meta["orig_id"]]
    ev_ro = mod.evaluate_reveal_order_scores(ctrl, ro_st, dup, src, ro_m, seed=6)
    assert ev_ro["registered_all_gates_pass"] is True
    assert ev_ro["all_three_matched_of_32"] == 32
    assert ev_ro["max_repeat_drift"] == 0.0
