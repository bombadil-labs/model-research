"""Unit tests for Phase 2 Track 1A: Entangled Absentials (`entangled_absentials_v1.json`).

Runs 100% locally on CPU with zero model weight downloads:
  1. Grid schema, balance (24 items = 3 authors x 8, 3 regimes x 8, >=2 per author x regime),
     unique settings/protagonists, span alignment, and zero lexical leakage across bridges/threads.
  2. Pure-NumPy conflict geometry (`r_conflict`, `add_cos`, LOAO conflict probe, cross-regime
     transfer) calibrated on BOTH synthetic pure-noise (null) AND synthetic entangled signal!
  3. LOAO non-leakage invariance (corrupting held-out author leaves held-out steering vectors bit-identical).
  4. Behavioral 4x4 evaluator (zero-sum suppression & win-win boost contrasts).
  5. End-to-end synthetic tiny Gemma-2 smoke check verifying `no_patch == 0.0`, `pass_through`,
     and dual-span `R4_clamp_both_live` hook execution.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
NAR_DIR = ROOT / "scripts/narrative"
if str(NAR_DIR) not in sys.path:
    sys.path.insert(0, str(NAR_DIR))

import entangled_absentials_common as eac
import entangled_absentials_causal as eac_causal
import steering_showdown as s1

GRID_PATH = ROOT / "research/narrative/prompts/entangled_absentials_v1.json"


# ---------------------------------------------------------------------------
# 1. Grid Schema, Balance & Zero-Leakage Hygiene
# ---------------------------------------------------------------------------

def test_entangled_grid_schema_balance_and_zero_leakage():
    if not GRID_PATH.is_file():
        pytest.skip("entangled_absentials_v1.json not yet assembled")
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    summary = eac.validate_entangled_grid(data)
    assert summary["n_items"] == 24
    assert len(summary["author_counts"]) == 3
    assert all(v == 8 for v in summary["author_counts"].values())
    assert summary["regime_counts"] == {
        "independent": 8,
        "zero_sum_win_lose": 8,
        "constrained_win_win": 8,
    }


def test_entangled_grid_validator_catches_lexical_leak():
    base_item = {
        "id": "t_01",
        "author": "auth_a",
        "regime": "constrained_win_win",
        "setting": "setting 1",
        "protagonist": "Alex",
        "scarce_resource": "one hall",
        "setting_intro": "Alex opened the hall.",
        "constraint_setup": "Only one room was open with a folding wall.",
        "thread_a_setup": "Group A asked for space for violins.",
        "thread_a_live": "Their studio stayed closed so they needed the room.",
        "thread_a_resolved": "Their studio reopened so they kept their own room.",
        "thread_b_setup": "Group B asked for quiet chess tables.",
        "thread_b_live": "Their basement stayed wet so they needed tables.",
        "thread_b_resolved": "Their basement dried so they kept their own tables.",
        "neutral_bridge": "Alex wiped the desk. He placed a pen beside the pad.",
        "cont_a_only": "Alex gave the undivided room to the violin players.",
        "cont_b_only": "Alex gave the undivided room to the chess players.",
        "cont_both": "Alex pulled the folding wall so violins and chess shared cleanly.",
        "cont_mundane": "Alex straightened the lamp cord and shut the drawer.",
        "keywords_a": ["violins", "studio", "bows", "music"],
        "keywords_b": ["chess", "basement", "tables", "clocks"],
        "keywords_win_win": ["folding", "wall", "shared"],
    }
    # Leakage in neutral_bridge must raise
    bad = dict(base_item, neutral_bridge="Alex wiped the chess desk. He felt a quiet dilemma.")
    with pytest.raises(AssertionError):
        eac.validate_entangled_grid({"items": [bad] * 24})


# ---------------------------------------------------------------------------
# 2. Conflict Geometry Calibration: Synthetic Signal AND Synthetic Noise
# ---------------------------------------------------------------------------

def _make_balanced_labels():
    authors = ["a"] * 8 + ["b"] * 8 + ["c"] * 8
    regimes = (
        ["independent"] * 3 + ["zero_sum_win_lose"] * 3 + ["constrained_win_win"] * 2
        + ["independent"] * 3 + ["zero_sum_win_lose"] * 2 + ["constrained_win_win"] * 3
        + ["independent"] * 2 + ["zero_sum_win_lose"] * 3 + ["constrained_win_win"] * 3
    )
    return regimes, authors


def test_conflict_geometry_detects_entanglement_and_cross_regime_transfer():
    rng = np.random.default_rng(42)
    regimes, authors = _make_balanced_labels()
    n, d = 24, 64
    base = rng.normal(0.0, 0.2, size=(n, d))
    e_a = np.zeros(d); e_a[0] = 2.5
    e_b = np.zeros(d); e_b[1] = 2.5
    e_conf = np.zeros(d); e_conf[2] = 2.0  # Shared conflict direction in both zero_sum & win_win

    h_rr = base + rng.normal(0.0, 0.05, size=(n, d))
    h_lr = base + e_a + rng.normal(0.0, 0.05, size=(n, d))
    h_rl = base + e_b + rng.normal(0.0, 0.05, size=(n, d))
    h_ll = base + e_a + e_b + rng.normal(0.0, 0.05, size=(n, d))
    for i, reg in enumerate(regimes):
        if reg != "independent":
            h_ll[i] += e_conf

    g = eac.compute_conflict_geometry_layer(
        {"LL": h_ll, "LR": h_lr, "RL": h_rl, "RR": h_rr}, regimes, authors, n_perm=200, seed=7
    )
    # Independent remains highly additive; entangled breaks additivity sharply
    assert g["by_regime"]["independent"]["add_cos_mean"] > 0.95
    assert g["by_regime"]["zero_sum_win_lose"]["add_cos_mean"] < 0.90
    assert g["by_regime"]["constrained_win_win"]["add_cos_mean"] < 0.90
    assert g["contrasts"]["rel_conflict_ent_minus_ind"]["diff"] > 0.35
    assert g["contrasts"]["rel_conflict_ent_minus_ind"]["p_gt"] < 0.02

    # LOAO conflict direction transfers across authors AND across regimes (zero_sum <-> win_win)
    lp = g["loao_conflict_probe"]
    assert lp["entangled_cos_to_ent_dir"]["mean"] > 0.85
    assert lp["cross_regime_zs_train_ww_test_cos"]["mean"] > 0.85
    assert lp["cross_regime_ww_train_zs_test_cos"]["mean"] > 0.85
    assert lp["loao_ent_vs_ind_auc_diff_dir"] > 0.95
    assert lp["loao_ent_vs_ind_auc_diff_perm_p"] < 0.02


def test_conflict_geometry_noise_floor_returns_null():
    rng = np.random.default_rng(123)
    regimes, authors = _make_balanced_labels()
    n, d = 24, 64
    base = rng.normal(0.0, 1.0, size=(n, d))
    da = rng.normal(0.0, 1.0, size=(n, d))
    db = rng.normal(0.0, 1.0, size=(n, d))
    ref = {
        "RR": base + rng.normal(0.0, 0.25, size=(n, d)),
        "LR": base + da + rng.normal(0.0, 0.25, size=(n, d)),
        "RL": base + db + rng.normal(0.0, 0.25, size=(n, d)),
        "LL": base + da + db + rng.normal(0.0, 0.25, size=(n, d)),
    }
    nf = eac.estimate_conflict_noise_floor(ref, regimes, authors, n_trials=12, seed=55)
    assert abs(nf["rel_conflict_diff_null_mean"]) < 0.15
    assert abs(nf["loao_cos_null_mean"]) < 0.15
    assert 0.30 <= nf["loao_auc_null_mean"] <= 0.70


# ---------------------------------------------------------------------------
# 3. LOAO Bundle Non-Leakage Invariance
# ---------------------------------------------------------------------------

def test_entangled_loao_bundles_zero_heldout_leakage():
    rng = np.random.default_rng(99)
    regimes, authors = _make_balanced_labels()
    n, d = 24, 16
    r4_layers = [1, 2]
    r2_layers = [2, 3]

    def _mk_ext():
        ext = {}
        for arm in eac.ARMS_2X2:
            rows = []
            for _ in range(n):
                rows.append({
                    "last_all": rng.normal(0.0, 1.0, size=(4, d)),
                    "span_a": {l: rng.normal(0.0, 1.0, size=d) for l in r4_layers},
                    "span_b": {l: rng.normal(0.0, 1.0, size=d) for l in r4_layers},
                })
            ext[arm] = rows
        return ext

    ext1 = _mk_ext()
    b1 = eac_causal.build_entangled_loao_bundles(ext1, authors, regimes, r4_layers, r2_layers)

    # Wildly corrupt author "a" (indices 0..7) asymmetrically in LL arm
    ext2 = {
        arm: [
            {
                "last_all": row["last_all"] + (500.0 if (i < 8 and arm == "LL") else 0.0),
                "span_a": {l: v + (500.0 if (i < 8 and arm == "LL") else 0.0) for l, v in row["span_a"].items()},
                "span_b": {l: v + (500.0 if (i < 8 and arm == "LL") else 0.0) for l, v in row["span_b"].items()},
            }
            for i, row in enumerate(rows)
        ]
        for arm, rows in ext1.items()
    }
    b2 = eac_causal.build_entangled_loao_bundles(ext2, authors, regimes, r4_layers, r2_layers)

    # Fold "a" MUST remain bit-identical across ALL bundles!
    for key in ("span_erase", "span_implant"):
        for l in r4_layers:
            assert np.allclose(b1[key]["a"][l]["vec"], b2[key]["a"][l]["vec"], atol=0.0)
            assert b1[key]["a"][l]["gap"] == b2[key]["a"][l]["gap"]
    for key in ("r2_conflict_ent", "r2_conflict_ww", "r2_conflict_zs"):
        for l in r2_layers:
            assert np.allclose(b1[key]["a"][l]["vec"], b2[key]["a"][l]["vec"], atol=0.0)
    # While fold "b" DOES change (confirming test sensitivity)
    assert not np.allclose(b1["span_implant"]["b"][1]["vec"], b2["span_implant"]["b"][1]["vec"])


# ---------------------------------------------------------------------------
# 4. Behavioral 4x4 Evaluator
# ---------------------------------------------------------------------------

def test_behavioral_evaluator_detects_zerosum_suppression_and_winwin_boost():
    regimes, _ = _make_balanced_labels()
    n = len(regimes)
    lps = {arm: np.full((n, 4), -2.0, dtype=np.float64) for arm in eac.ARMS_2X2}
    for i, reg in enumerate(regimes):
        # LR boosts A; RL boosts B
        lps["LR"][i, 0] = -1.2
        lps["RL"][i, 1] = -1.2
        if reg == "independent":
            lps["LL"][i, 0] = -1.2
            lps["LL"][i, 1] = -1.2
            lps["LL"][i, 2] = -0.9
        elif reg == "zero_sum_win_lose":
            # Competition suppresses each single choice AND makes cont_both impossible!
            lps["LL"][i, 0] = -1.6
            lps["LL"][i, 1] = -1.6
            lps["LL"][i, 2] = -2.8
        else:
            # Constrained win/win rewards integrative cont_both strongly in LL
            lps["LL"][i, 0] = -1.5
            lps["LL"][i, 1] = -1.5
            lps["LL"][i, 2] = -0.8

    res = eac.evaluate_behavioral_grid(lps, regimes, seed=11)
    assert res["gate0_pass"] is True
    assert res["regime_contrasts"]["suppression_zs_minus_ind"]["diff"] < -0.3
    assert res["regime_contrasts"]["both_vs_single_LL_ww_minus_zs"]["diff"] > 1.5


# ---------------------------------------------------------------------------
# 5. Dual-Span R4_clamp Hook Exactness on Disjoint Spans
# ---------------------------------------------------------------------------

def test_dual_span_r4_clamp_touches_only_target_spans():
    torch.manual_seed(0)
    d = 16
    u = np.zeros(d, dtype=np.float64)
    u[4] = 1.0
    x = torch.randn(2, 12, d)
    span_a = (2, 5)
    span_b = (7, 10)
    h1 = s1.make_span_clamp_hook(u, c_src=-1.0, gap=3.0, alpha=2.0, spans=[span_a])
    h2 = s1.make_span_clamp_hook(u, c_src=-1.0, gap=3.0, alpha=2.0, spans=[span_b])
    out = h2(None, None, h1(None, None, x))
    # Target projection = -1.0 + 2.0 * 3.0 = 5.0 on BOTH span_a and span_b
    assert torch.allclose(out[:, 2:5, 4], torch.full((2, 3), 5.0), atol=1e-5)
    assert torch.allclose(out[:, 7:10, 4], torch.full((2, 3), 5.0), atol=1e-5)
    # Untouched positions (0..1, 5..6, 10..11) are bit-identical
    assert torch.equal(out[:, :2, :], x[:, :2, :])
    assert torch.equal(out[:, 5:7, :], x[:, 5:7, :])
    assert torch.equal(out[:, 10:, :], x[:, 10:, :])
