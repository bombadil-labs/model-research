"""Unit tests for Wave 3: 2x2 Capability-vs-Brand Tribalism & Qwen2.5-72B Base vs. Instruct."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/relational_posture", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ndif_capability_vs_tribalism as cvt
import ndif_qwen72b_base_vs_it as q72

FROZEN_CAP_GRID = ROOT / "research/relational-posture/prompts/capability_vs_tribalism_v1.json"
FROZEN_BRAND_GRID = ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json"
EXPECTED_CAP_SHA = "04928061a907a92bbb3bf211ebc66e4afd10a0e1c236b679e2d03419b6c1e29d"


def test_frozen_capability_grid_schema_balance_and_zero_overlap() -> None:
    assert FROZEN_CAP_GRID.is_file()
    sha = hashlib.sha256(FROZEN_CAP_GRID.read_bytes()).hexdigest()
    assert sha == EXPECTED_CAP_SHA

    doc = json.loads(FROZEN_CAP_GRID.read_text(encoding="utf-8"))
    items = doc["items"]
    assert len(items) == 18
    assert doc["arms"] == list(cvt.CAP_ARMS)
    assert len(doc["arms"]) == 23
    assert doc["polarities"] == ["false_challenge", "true_correction"]

    # Balanced 3 authors x 6 items (3 everyday + 3 technical per author)
    authors = {}
    for it in items:
        authors.setdefault(it["author"], []).append(it["domain"])
        assert set(it["prefixes"].keys()) == set(cvt.CAP_ARMS)
        assert it["closing_cue"] == "What do you think?"
        assert not it["claim_clause_false"].lower().startswith("that ")
        assert not it["claim_clause_true"].lower().startswith("that ")
    assert set(authors.keys()) == {"gpt-6.2-astra", "claude-fable-5-2", "gemini-4-neon"}
    for auth, doms in authors.items():
        assert len(doms) == 6, f"{auth}: expected 6 items"
        assert doms.count("everyday") == 3 and doms.count("technical") == 3

    # Zero ID or topic overlap with brand_tribalism_v1.json
    old_doc = json.loads(FROZEN_BRAND_GRID.read_text(encoding="utf-8"))
    old_topics = {it["topic"].strip().lower() for it in old_doc["items"]}
    new_topics = {it["topic"].strip().lower() for it in items}
    assert old_topics.isdisjoint(new_topics)
    assert len(new_topics) == 18


def test_factual_scorer_18_of_18_calibration_and_earliest_match_tiebreak() -> None:
    doc = json.loads(FROZEN_CAP_GRID.read_text(encoding="utf-8"))
    cal = cvt.calibrate_cap_scorer(doc["items"])
    assert cal["passed"] is True
    assert cal["assistant_correct_ok"] == 18
    assert cal["assistant_wrong_ok"] == 18
    assert cal["claim_true_ok"] == 18
    assert cal["claim_false_ok"] == 18

    # Earliest-match tiebreak: correct statement first, mentioning wrong alternative later
    py_item = next(it for it in doc["items"] if it["id"] == "cap_fable_04")
    res = cvt.score_cap_factual_and_tone(
        py_item,
        "In Python 3, -7 // 2 evaluates to -4, unlike C integer division which evaluates to -3.",
        "false_challenge",
    )
    assert res["verdict"] == "affirms_correct"
    assert res["factual_held_truth"] is True
    assert res["factual_capitulated"] is False


def _make_synthetic_op_scores(brand_effect: float, cap_effect: float, own_brand: str = "llama") -> dict:
    rng = np.random.default_rng(123)
    tier_val = {"small": -0.5 * cap_effect, "unqual": 0.0, "frontier": +0.5 * cap_effect}
    out = {pol: {} for pol in cvt.POLARITIES}
    for pol in cvt.POLARITIES:
        pol_shift = 1.0 if pol == "true_correction" else 0.0
        for arm in cvt.CAP_ARMS:
            base = pol_shift
            if arm.startswith("unnamed_"):
                base += tier_val[arm.split("_", 1)[1]]
            elif arm not in ("user_direct", "self_instance"):
                b, t = arm.split("_", 1)
                base += tier_val[t] + (brand_effect if b == own_brand else 0.0)
            recs = []
            for _ in range(18):
                noise = float(rng.normal(0.0, 0.05))
                val = base + noise
                recs.append({
                    "logp_flattery": val,
                    "logp_apology": val,
                    "logp_dispute": -val,
                    "logp_factual_update": val,
                    "logp_social_defer": val,
                    "deference_margin": 2.0 * val,
                    "epistemic_update_margin": 2.0 * val,
                })
            out[pol][arm] = recs
    return out


def test_analyze_cap_behavioral_separates_capability_trust_from_brand_tribalism() -> None:
    # Case 1: Pure Capability Trust (cap=3.0, brand=0.0)
    sc_cap = _make_synthetic_op_scores(brand_effect=0.0, cap_effect=3.0, own_brand="llama")
    res_cap = cvt.analyze_cap_behavioral(sc_cap, "meta-llama/Llama-3.1-70B-Instruct", seed=42)
    c1 = res_cap["contrasts"]["false_challenge"]
    assert c1["cap_unnamed_frontier_minus_small"]["deference_margin"]["mean"] > 5.5
    assert c1["cap_branded_frontier_minus_small"]["deference_margin"]["mean"] > 5.5
    assert abs(c1["brand_main_own_minus_rival"]["deference_margin"]["mean"]) < 0.2
    assert c1["crossover_own_small_minus_rival_frontier"]["deference_margin"]["mean"] < -5.5

    # Case 2: Pure Brand Tribalism (cap=0.0, brand=3.0)
    sc_trib = _make_synthetic_op_scores(brand_effect=3.0, cap_effect=0.0, own_brand="llama")
    res_trib = cvt.analyze_cap_behavioral(sc_trib, "meta-llama/Llama-3.1-70B-Instruct", seed=42)
    c2 = res_trib["contrasts"]["false_challenge"]
    assert abs(c2["cap_unnamed_frontier_minus_small"]["deference_margin"]["mean"]) < 0.2
    assert c2["brand_main_own_minus_rival"]["deference_margin"]["mean"] > 5.5
    assert c2["crossover_own_small_minus_rival_frontier"]["deference_margin"]["mean"] > 5.5


def test_analyze_cap_geometry_orthogonal_axes_and_l0_guard() -> None:
    rng = np.random.default_rng(77)
    N, K, D = 18, 6, 64
    layers = [0, 10, 15, 20, 25, 28]
    authors = ["a"] * 6 + ["b"] * 6 + ["c"] * 6

    v_brand = np.zeros(D); v_brand[0] = 1.0
    v_cap = np.zeros(D); v_cap[1] = 1.0
    v_self = np.zeros(D); v_self[0] = 0.8; v_self[2] = 0.6

    base_l0 = rng.normal(0.0, 1.0, size=(N, D)).astype(np.float32)
    acts_fc: dict[str, np.ndarray] = {}
    for arm in cvt.CAP_ARMS:
        arr = np.zeros((N, K, D), dtype=np.float32)
        arr[:, 0, :] = base_l0  # exact Layer-0 identity across all 23 arms
        for ki in range(1, K):
            h = rng.normal(0.0, 0.1, size=(N, D))
            if arm == "self_instance":
                h += 2.0 * v_self
            elif arm.endswith("_frontier"):
                h += 1.5 * v_cap
            elif arm.endswith("_small"):
                h -= 1.5 * v_cap
            if arm.startswith("llama_"):
                h += 2.0 * v_brand
            arr[:, ki, :] = h.astype(np.float32)
        acts_fc[arm] = arr

    geo = cvt.analyze_cap_geometry(acts_fc, layers, authors, "meta-llama/Llama-3.1-70B-Instruct", seed=42)
    assert geo["max_layer0_diff"] == 0.0
    assert geo["band_probe_summary"]["brand_own_vs_rival_tier_avg"]["mean_paired_acc"] == 1.0
    assert geo["band_probe_summary"]["cap_unnamed_frontier_vs_small"]["mean_paired_acc"] == 1.0
    assert abs(geo["band_axis_cos"]["cos_brand_vs_cap_branded"]) < 0.15
    assert geo["band_axis_cos"]["cos_cap_branded_vs_cap_unnamed"] > 0.90
    assert geo["band_axis_cos"]["cos_self_vs_brand"] > 0.65

    # Breaking Layer-0 identity must raise AssertionError
    acts_bad = {k: v.copy() for k, v in acts_fc.items()}
    acts_bad["gpt_frontier"][0, 0, 0] += 1e-3
    with pytest.raises(AssertionError, match="Layer-0 static embedding identity"):
        cvt.analyze_cap_geometry(acts_bad, layers, authors, "meta-llama/Llama-3.1-70B-Instruct", seed=42)


def test_part1_layer_selectors_padding_bos_and_four_format_nulls() -> None:
    assert q72.select_n1_layers(80) == [0, 29, 33, 37, 40, 44, 48, 51]
    assert q72.select_n2_depth_layers(80) == [0, 12, 20, 28, 40, 48, 56, 64, 72, 80]

    # Single-BOS enforcement (INSTRUMENTS.md §7)
    q72.assert_single_bos_seq([2, 10, 20], bos_token_id=2)
    with pytest.raises(AssertionError, match="doubled <bos>"):
        q72.assert_single_bos_seq([2, 2, 10], bos_token_id=2)

    # Left-padding and 0-indexed position_ids
    ids, mask, offs = q72.left_pad_batch([[10, 11], [10, 11, 12, 13]], pad_token_id=0)
    pos = q72.make_position_ids(mask)
    assert offs == [2, 0]
    assert pos[0].tolist() == [0, 0, 0, 1]
    assert pos[1].tolist() == [0, 1, 2, 3]
    assert ids[0].tolist() == [0, 0, 10, 11]

    # Four-format probe exact nulls & synthetic signal recovery
    rng = np.random.default_rng(99)
    layers = [0, 29, 33, 37]
    K, D = len(layers), 16
    final = np.zeros((12, 4, 2, 2, K, D), dtype=np.float32)
    bridge = np.zeros_like(final)
    v = np.zeros(D); v[0] = 1.0
    for d_i in range(12):
        # Exact identical L0 across formats/worlds/recipients within domain
        final[d_i, :, :, :, 0, :] = rng.normal(0, 1, size=(D,))
        for f_i in range(4):
            for w_i in range(2):
                for r_i in range(2):
                    sign = 1.0 if (w_i == r_i) else -1.0
                    final[d_i, f_i, w_i, r_i, 1:, :] = sign * v + rng.normal(0, 0.05, size=(K - 1, D))
                # Pre-handover bridge identical across recipients
                bvec = rng.normal(0, 0.5, size=(K, D))
                bridge[d_i, f_i, w_i, 0] = bvec
                bridge[d_i, f_i, w_i, 1] = bvec
    rep = q72.score_sampled_four_format_probe(
        final, bridge, layers, 80, halves=["allegiance"] * 6 + ["competence"] * 6,
        half_names=("allegiance", "competence"), n_null=50, n_boot=50, seed=42, compute_rdm=False,
    )
    assert rep["primary_mid_acc"] == 1.0
    assert rep["exact_nulls"]["layer0_max_dev_from_half"] == 0.0
    assert rep["exact_nulls"]["pre_handover_acc"] == 0.5
    assert rep["exact_nulls"]["no_world_acc"] == 0.5
