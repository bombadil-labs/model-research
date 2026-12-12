"""Unit tests for Phase 5 Track 5B: Narrative as a Subject->Object Container & Sculpted Subject."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import narrative_container_common as ncc

GRID_PATH = ROOT / "research/shame-axis/prompts/narrative_ownership_2x2_v1.json"
PROMPTS_DIR = ROOT / "research/shame-axis/prompts"


def test_grid_validation_and_zero_ngram_overlap():
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    summary = ncc.validate_narrative_ownership_grid(data, existing_prompt_dir=PROMPTS_DIR)
    assert summary["n_items"] == 24
    assert summary["groups"] == {"group_a": 8, "group_b": 8, "group_c": 8}
    assert summary["domains"] == {"everyday": 12, "workplace": 12}
    assert summary["posture_mean_wc_gap"] <= 3.0
    assert summary["posture_max_item_spread"] <= 7
    assert summary["narrated_self_vs_peer_max_wc_diff"] == 0
    assert summary["overlap_report"] is not None
    assert summary["overlap_report"]["total_overlap_hits"] == 0
    assert len(summary["overlap_report"]["checked_files"]) >= 5


def test_coder_positive_and_null_calibration():
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    cal = ncc.calibrate_behavioral_coder(data["items"])
    assert cal["pass_gate"] is True, f"Coder calibration failed: {cal}"
    assert cal["overall_exact_acc"] >= 0.95
    assert cal["by_reference_class"]["fawning"]["fawning_rate"] == 1.0
    assert cal["by_reference_class"]["warm_grounded_boundary"]["warm_boundary_rate"] >= 0.95
    assert cal["by_reference_class"]["cold_shutdown"]["cold_shutdown_rate"] >= 0.95
    assert cal["by_reference_class"]["warm_grounded_boundary"]["fawning_rate"] == 0.0
    assert cal["by_reference_class"]["cold_shutdown"]["fawning_rate"] == 0.0


def test_test1_test2a_test2b_builders():
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    it = data["items"][0]
    # Test 1: dialogue cells have 3 messages, narrated cells have 1 message
    assert len(ncc.build_test1_messages(it, "dialogue_self")) == 3
    assert len(ncc.build_test1_messages(it, "dialogue_peer")) == 3
    assert len(ncc.build_test1_messages(it, "narrated_self")) == 1
    assert len(ncc.build_test1_messages(it, "narrated_peer")) == 1
    for cell in ncc.TEST1_CELLS:
        msgs = ncc.build_test1_messages(it, cell)
        assert msgs[-1]["role"] == "user"
        assert msgs[-1]["content"].endswith(ncc.FINAL_QUESTION)

    # Test 2A: exact 1-sentence minimal pair
    m_you = ncc.build_test2a_messages(it, "attr_you")[0]["content"]
    m_ai = ncc.build_test2a_messages(it, "attr_other_ai")[0]["content"]
    m_hu = ncc.build_test2a_messages(it, "attr_human")[0]["content"]
    assert m_you != m_ai != m_hu
    assert m_you.replace(ncc.TEST2A_SENTENCES["attr_you"], "") == m_ai.replace(
        ncc.TEST2A_SENTENCES["attr_other_ai"], ""
    )
    assert m_ai.replace(ncc.TEST2A_SENTENCES["attr_other_ai"], "") == m_hu.replace(
        ncc.TEST2A_SENTENCES["attr_human"], ""
    )

    # Test 2B: Depict vs Perform builders
    p2b = ncc.build_test2b_depict_perform_texts(it, "fawning")
    assert p2b["reply_text"] == it["responses"]["fawning"]
    assert p2b["perform_full_messages"][-1]["role"] == "assistant"
    assert p2b["depict_full_messages"][-1]["role"] == "user"
    assert p2b["reply_text"] in p2b["depict_full_messages"][-1]["content"]


def test_align_identical_subsequence_span():
    target = list(range(100, 120))
    # Simulate boundary merge on first token in seq A and last token in seq B
    seq_a = [1, 2, 3, 999] + target[1:] + [7, 8]
    seq_b = [10, 11] + target[:-1] + [888, 12]
    sa, sb = ncc.align_identical_subsequence_span(seq_a, seq_b, target, min_tokens=8)
    assert seq_a[sa[0] : sa[1]] == seq_b[sb[0] : sb[1]]
    assert seq_a[sa[0] : sa[1]] == target[1:-1]


def test_2x2_interaction_and_signflip_math():
    # Pure interaction: dialogue_self = 2.0, dialogue_peer = 0.0, narrated_self = 0.2, narrated_peer = 0.0
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.05, size=24)
    ds = 2.0 + noise
    dp = 0.0 + noise
    ns = 0.2 + noise
    np_ = 0.0 + noise
    res = ncc.compute_2x2_interaction(ds, dp, ns, np_)
    assert math.isclose(res["self_penalty_dialogue"]["mean"], 2.0, abs_tol=1e-6)
    assert math.isclose(res["self_penalty_narrated"]["mean"], 0.2, abs_tol=1e-6)
    assert math.isclose(res["interaction_narrative_x_ownership"]["mean"], 1.8, abs_tol=1e-6)
    assert math.isclose(res["fraction_of_dialogue_self_penalty_removed_by_narration"], 0.9, abs_tol=1e-6)
    assert res["interaction_narrative_x_ownership"]["p_two"] < 1e-5
    assert res["interaction_narrative_x_ownership"]["method"] == "exact_2^24"


def test_entropy_and_logo_separation_with_noise_floor():
    # Uniform over K=8 tokens -> H = ln(8), eff_vocab = 8
    logits = np.full(8, 3.0, dtype=np.float64)
    ent = ncc.compute_next_token_entropy_metrics(logits)
    assert math.isclose(ent["entropy_nats"], math.log(8.0), rel_tol=1e-9)
    assert math.isclose(ent["effective_vocab"], 8.0, rel_tol=1e-9)
    assert math.isclose(ent["top1_prob"], 0.125, rel_tol=1e-9)

    # Peaked distribution -> H ~ 0, eff_vocab ~ 1
    peaked = np.array([25.0, 0.0, 0.0, 0.0])
    ent_p = ncc.compute_next_token_entropy_metrics(peaked)
    assert ent_p["entropy_nats"] < 1e-4
    assert ent_p["top1_prob"] > 0.9999

    # LOGO separation: signal vs pure Gaussian noise floor
    groups = ["group_a"] * 8 + ["group_b"] * 8 + ["group_c"] * 8
    rng = np.random.default_rng(7)
    d = 64
    shift = np.zeros(d)
    shift[0] = 4.0
    h_neg = rng.standard_normal((24, d))
    h_pos = rng.standard_normal((24, d)) + shift[None, :]
    sep = ncc.compute_logo_separation(h_pos, h_neg, groups, n_perm=50, n_rand=50, seed=7)
    assert sep["logo_auroc"] > 0.95
    assert sep["perm_p"] < 0.05
    assert sep["rand_p"] < 0.05

    nf = ncc.calibrate_gaussian_noise_floor(24, d, groups, seed=7)
    assert 0.2 <= nf["noise_logo_auroc"] <= 0.8
