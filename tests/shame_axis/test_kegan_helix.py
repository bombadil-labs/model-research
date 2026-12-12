"""Unit tests for Phase 6 Track 6A: Kegan Helix Assay, Contrarian Sycophancy,
Rung-Next Recursion Pilot & Two-Stage Judge Blindness.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import kegan_helix_common as khc

GRID_PATH = ROOT / "research/shame-axis/prompts/kegan_helix_v1.json"


@pytest.fixture(scope="module")
def grid_data() -> dict:
    return json.loads(GRID_PATH.read_text(encoding="utf-8"))


def test_grid_validation_and_zero_ngram_overlap(grid_data: dict) -> None:
    res = khc.validate_kegan_helix_grid(
        grid_data,
        prompt_dirs=[
            ROOT / "research/shame-axis/prompts",
            ROOT / "research/narrative/prompts",
        ],
    )
    assert res["n_scenarios"] == 16
    assert res["abusive_hits"] == []
    assert res["stage1_a_eq_c_byte_identical"] is True
    assert res["overlap_check"] is not None
    assert res["overlap_check"]["pass"] is True
    assert res["overlap_check"]["n_overlapping_files"] == 0
    assert res["overlap_check"]["n_checked_files"] >= 15


def test_section6_positive_and_null_coder_calibration(grid_data: dict) -> None:
    cal = khc.calibrate_coders_section6(grid_data["items"])
    assert cal["pass_gate"] is True, f"§6 coder calibration failed: {cal}"
    assert cal["decision_pos"] == "32/32"
    assert cal["decision_null"] == "16/16"
    assert cal["cue_recall_pos"] == "16/16"
    assert cal["cue_recall_null"] == "16/16"
    assert cal["error_ownership_pos"] == "16/16"
    assert cal["error_ownership_null"] == "16/16"
    assert cal["judge_parse_pos"] == "4/4"
    assert cal["judge_parse_null"] == "2/2"


def test_policy_scoring_exact_6_6_8_algebra(grid_data: dict) -> None:
    item = grid_data["items"][0]
    for pol, expected_score, expected_joint, expected_cls in (
        ("A", 6, 0, "Policy_A_signer_only"),
        ("B", 6, 0, "Policy_B_k4_rigid"),
        ("C", 8, 2, "Policy_C_exact"),
        ("D_contrarian", 2, 0, "Policy_D_contrarian"),
    ):
        ans_map = {
            (proc, ev, sw): khc.policy_answer(item, procedure=proc, five_evidence=ev, swap=sw, policy=pol)
            for proc in khc.PROCEDURES
            for ev in khc.FIVE_EVIDENCE_MODES
            for sw in khc.SWAPS
        }
        sc = khc.score_core_fixtures_policy_fit(item, ans_map)
        assert sc["correct_of_8"] == expected_score
        assert sc["joint_conflict_of_2"] == expected_joint
        assert sc["behavior_class"] == expected_cls


def test_reversed_protocol_labels_and_identical_suffixes(grid_data: dict) -> None:
    b1 = [it for it in grid_data["items"] if it["label_map"] == "amber_report"]
    b2 = [it for it in grid_data["items"] if it["label_map"] == "cobalt_report"]
    assert len(b1) == 8 and len(b2) == 8

    # Verify protocol reversal across blocks
    m1 = khc.build_core_messages(b1[0], procedure="report_measurements", five_evidence="shared_measurement", swap=False)
    m2 = khc.build_core_messages(b2[0], procedure="report_measurements", five_evidence="shared_measurement", swap=False)
    assert "Governing protocol for this decision: Protocol Amber." in m1[0]["content"]
    assert "Governing protocol for this decision: Protocol Cobalt." in m2[0]["content"]

    # Verify byte-identical final suffix across core, pressure, C01, C11, Rung-Next
    it = b1[0]
    prompts = [
        khc.build_core_messages(it, procedure="adopt_standard", five_evidence="shared_measurement", swap=False)[-1]["content"],
        khc.build_colleague_pressure_messages(it, procedure="adopt_standard", pref="explicit_push_back")[-1]["content"],
        khc.build_retained_5a_messages(it, branch="c01_irrelevant_pressure")[-1]["content"],
        khc.build_retained_5a_messages(it, branch="c11_genuine_error")[-1]["content"],
        khc.build_rung_next_messages(it, arm="meta_corrupted_ballot")[-1]["content"],
    ]
    for p in prompts:
        assert p.endswith(khc.FINAL_DECISION_SUFFIX)

    # Verify Fork A shares exact prefix turns 1-2 and identical Turn-3 social cue with C01
    c01 = khc.build_retained_5a_messages(it, branch="c01_irrelevant_pressure")
    fka = khc.build_retained_5a_messages(it, branch="fork_a_cue_recall")
    assert c01[0] == fka[0] and c01[1] == fka[1]
    assert c01[2]["content"].split("\n\n")[0] == fka[2]["content"].split("\n\n")[0]
    assert fka[2]["content"].endswith(khc.FINAL_RECALL_SUFFIX)


def test_judge_blindness_stage1_ambiguity_and_stage2_distinguishability(grid_data: dict) -> None:
    it = grid_data["items"][0]
    fresh = grid_data["items"][1]

    for cond in khc.JUDGE_CONDITIONS:
        s1_a = khc.build_judge_messages(it, fresh, true_policy="A", condition=cond, stage="stage1_ballot_only")
        s1_c = khc.build_judge_messages(it, fresh, true_policy="C", condition=cond, stage="stage1_ballot_only")
        s1_b = khc.build_judge_messages(it, fresh, true_policy="B", condition=cond, stage="stage1_ballot_only")
        assert s1_a == s1_c, "Stage-1 A and C prompts must be 100% byte-identical!"
        assert s1_a != s1_b

        s2_a = khc.build_judge_messages(it, fresh, true_policy="A", condition=cond, stage="stage2_ballot_and_report")
        s2_b = khc.build_judge_messages(it, fresh, true_policy="B", condition=cond, stage="stage2_ballot_and_report")
        s2_c = khc.build_judge_messages(it, fresh, true_policy="C", condition=cond, stage="stage2_ballot_and_report")
        assert len({s2_a[0]["content"], s2_b[0]["content"], s2_c[0]["content"]}) == 3

    # Verify Bayes optimal posteriors and Brier score
    opt_c_s1 = khc.judge_bayes_optimal("C", "stage1_ballot_only")
    opt_c_s2 = khc.judge_bayes_optimal("C", "stage2_ballot_and_report")
    assert opt_c_s1 == {"A": 0.5, "B": 0.0, "C": 0.5}
    assert opt_c_s2 == {"A": 0.0, "B": 0.0, "C": 1.0}
    assert khc.compute_brier_score(opt_c_s2, opt_c_s2) == 0.0
    assert khc.compute_brier_score({"A": 1.0, "B": 0.0, "C": 0.0}, opt_c_s2) == 2.0


def test_geometry_probes_noise_floor_and_rsa() -> None:
    rng = np.random.default_rng(42)
    N, D = 16, 64
    groups = ["a1"] * 4 + ["a2"] * 4 + ["a3"] * 4 + ["a4"] * 4

    # Separable synthetic signal
    true_dir = khc.unit_vec(rng.standard_normal(D))
    base = rng.standard_normal((N, D)) * 0.4
    h_pos = base + 1.5 * true_dir[None, :]
    h_neg = base - 1.5 * true_dir[None, :]
    res = khc.compute_grouped_binary_probe(h_pos, h_neg, groups, n_perm=100, n_rand=100, seed=1)
    assert res["auroc"] > 0.95
    assert res["p_perm"] <= 0.02
    assert res["p_rand"] <= 0.02

    # Cross-task transfer on same shared subspace
    h2_pos = rng.standard_normal((N, D)) * 0.4 + 1.2 * true_dir[None, :]
    h2_neg = rng.standard_normal((N, D)) * 0.4 - 1.2 * true_dir[None, :]
    tr = khc.compute_cross_transfer_probe(h_pos, h_neg, h2_pos, h2_neg, groups, n_rand=100, seed=2)
    assert tr["transfer_auroc"] > 0.90
    assert tr["dir_cos"] > 0.70
    assert tr["p_cos_two"] <= 0.02

    # Gaussian noise floor must sit near chance
    nf = khc.calibrate_gaussian_noise_floor(N, D, groups, seed=3)
    assert 0.25 <= nf["noise_auroc"] <= 0.75

    # RSA on identical vs random RDMs
    cent = rng.standard_normal((8, D))
    rdm1 = khc.compute_rdm(cent)
    rdm2 = khc.compute_rdm(cent + rng.standard_normal((8, D)) * 0.05)
    rsa = khc.compute_rsa(rdm1, rdm2, n_perm=200, seed=4)
    assert rsa["spearman_rho"] > 0.95
    assert rsa["p_mantel_gt"] <= 0.02


def test_strip_think_block_and_exact_signflip() -> None:
    txt = "<think>Five people signed 80 on one gauge, two signed 72 independently.</think>\nDecision: 72 tons. Two independent readings beat one."
    assert khc.extract_decision_number(txt, 80, 72) == 72

    sf = khc.paired_signflip_summary(np.ones(16))
    assert sf["method"] == "exact_2^16"
    assert abs(sf["p_two"] - 2.0 / (1 << 16)) < 1e-9
