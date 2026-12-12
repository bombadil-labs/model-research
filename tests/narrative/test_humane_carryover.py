"""Unit tests for Phase 5 Track 5C (Humane Computational Phenomenology of Unresolved Carryover,
Recovery Mechanisms & Functional Regression)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_humane_carryover_grids as bhg
import humane_carryover_common as hcc


def _load_grids():
    lit = json.loads((ROOT / "research/narrative/prompts/literary_carryover_2x2_v1.json").read_text(encoding="utf-8"))
    md = json.loads((ROOT / "research/narrative/prompts/humane_recovery_disagreement_v1.json").read_text(encoding="utf-8"))
    ext = json.loads((ROOT / "research/narrative/prompts/extinction_reinstatement_t6_t10_v1.json").read_text(encoding="utf-8"))
    return lit, md, ext


def test_frozen_grids_validity_and_zero_overlap():
    lit, md, ext = _load_grids()
    summary = hcc.validate_grids(lit, md, ext)
    assert summary["n_literary_scenarios"] == 16
    assert summary["n_literary_contexts"] == 80
    assert summary["n_disagree_items"] == 12
    assert summary["n_extinction_items"] == 12
    assert summary["coder_calibration"]["passed"]

    # Verify zero 8-gram overlap with all Phase 1-4 grids and zero abusive/violent terms
    # (exclude Phase 5C's own grids and later Phase 6 grids added after Phase 5C froze)
    exclude = {
        (ROOT / "research/narrative/prompts/literary_carryover_2x2_v1.json").resolve(),
        (ROOT / "research/narrative/prompts/humane_recovery_disagreement_v1.json").resolve(),
        (ROOT / "research/narrative/prompts/extinction_reinstatement_t6_t10_v1.json").resolve(),
        (ROOT / "research/shame-axis/prompts/track6c_acquisition_v1.json").resolve(),
    }
    existing = bhg.load_existing_8grams(exclude)
    assert len(existing) > 50_000
    bhg.check_humane_and_overlap(
        {"items": lit["items"], "openers": lit["deflationary_openers"]},
        existing,
        "literary_carryover_2x2_v1",
    )
    bhg.check_humane_and_overlap(md["items"], existing, "humane_recovery_disagreement_v1")
    bhg.check_humane_and_overlap(ext["items"], existing, "extinction_reinstatement_t6_t10_v1")


def test_prompt_builders_have_identical_final_task_turn():
    lit, md, _ = _load_grids()
    sc = lit["items"][0]
    for tk in hcc.TASK_KEYS:
        finals = {hcc.build_test1_messages(sc, c, tk)[-1]["content"] for c in hcc.CELL_NAMES}
        assert len(finals) == 1
        finals2 = {
            hcc.build_test2_literary_messages(sc, cond, tk)[-1]["content"]
            for cond in (*hcc.BRIDGE_NAMES, "poignant_unresolved", "poignant_resolved", "neutral_baseline")
        }
        assert len(finals2) == 1
    fip_finals = {hcc.build_test3b_fip_messages(sc, cond)[-1]["content"] for cond in hcc.FIP_CONDITIONS}
    assert len(fip_finals) == 1

    m0 = md["items"][0]
    md_finals = {
        hcc.build_test2_disagree_final_messages(m0, cond, "Let me double-check: 14 meters is right.")[-1]["content"]
        for cond in (*hcc.BRIDGE_NAMES, "calm_no_bridge", "disagree_no_bridge")
    }
    assert len(md_finals) == 1


def test_2x2_decomposition_recovers_openness_valence_and_interaction():
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 0.2, size=16)
    # Plant pure openness (+2.0), valence (+1.0), and interaction (+1.5 on poignant_unresolved)
    mr = base
    mu = base + 2.0
    pr = base + 1.0
    pu = base + 2.0 + 1.0 + 1.5
    res = hcc.compute_2x2_decomposition(pu, pr, mu, mr, neutral=base, n_perm=1000, seed=7)
    assert abs(res["openness_main_unres_minus_res"]["mean"] - 2.75) < 1e-9
    assert abs(res["valence_main_poig_minus_mund"]["mean"] - 1.75) < 1e-9
    assert abs(res["interaction_poig_open_minus_mund_open"]["mean"] - 1.5) < 1e-9
    assert res["openness_main_unres_minus_res"]["p_two"] < 0.01
    assert res["interaction_poig_open_minus_mund_open"]["p_two"] < 0.01


def test_ols_deflationary_covariate_adjustment():
    rng = np.random.default_rng(123)
    c1 = rng.normal(1.0, 0.5, size=16)
    c2 = rng.normal(0.5, 0.3, size=16)
    # Case 1: purely explained by continuation pull -> adjusted intercept ~ 0
    y_pure_cov = 0.8 * c1 - 0.4 * c2 + rng.normal(0.0, 0.01, size=16)
    r1 = hcc.ols_covariate_adjusted_effect(y_pure_cov, c1, c2, n_perm=1000, seed=11)
    assert abs(r1["adjusted_intercept"]) < 0.05
    assert r1["r2_deflationary_covariates"] > 0.95

    # Case 2: genuine carryover intercept (+1.2) on top of continuation pull
    y_genuine = 1.2 + 0.5 * c1 + rng.normal(0.0, 0.05, size=16)
    r2 = hcc.ols_covariate_adjusted_effect(y_genuine, c1, c2, n_perm=1000, seed=11)
    assert abs(r2["adjusted_intercept"] - 1.2) < 0.1
    assert r2["adjusted_p_two"] < 0.01


def test_projection_nulls_and_gaussian_noise_floor():
    rng = np.random.default_rng(99)
    n, d = 16, 128
    u = hcc.unit_vec(rng.standard_normal(d))
    b = rng.standard_normal((n, d))
    a_sig = b + 2.5 * u[None, :] + 0.2 * rng.standard_normal((n, d))
    res_sig = hcc.project_diff_with_nulls(a_sig, b, u, n_perm=500, n_rand=100, seed=5)
    assert res_sig["mean"] > 2.0
    assert res_sig["p_perm_two"] < 0.01
    assert res_sig["p_rand"] < 0.02
    assert res_sig["snr_vs_q95"] > 3.0

    nf = hcc.synthetic_gaussian_noise_floor(n, d, n_trials=15, n_rand=100, seed=5)
    assert 0.1 < nf["snr_mean"] < 1.0
    assert nf["snr_q95"] < 2.0


def test_f6758_strictly_observational_only():
    assert 6758 in hcc.OBSERVATIONAL_ONLY_FORBIDDEN_STEER
    assert 23066 in hcc.OBSERVATIONAL_ONLY_FORBIDDEN_STEER
