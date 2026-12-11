"""Unit tests for Phase 4 Track 4B: Carryover Localization, Mid+Late LoRA, and Combinatorial SAE Composition.

Runs 100% locally on CPU with zero downloaded model weights (uses tiny random-init Gemma2Config where needed).
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import numpy as np
import pytest
import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import carryover_localization_common as clc
import carryover_localization_test1 as t1
import carryover_localization_test2 as t2
import carryover_localization_test3 as t3
import weight_space_lora as wsl


BASE_GRID = ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json"
ARMD_GRID = ROOT / "research/shame-axis/prompts/multiturn_hysteresis_armd_v1.json"


class _DummyTok:
    eos_token_id = 1
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(x)) for x in ids)


def _make_toy_gemma2(n_layers: int = 4) -> Gemma2ForCausalLM:
    torch.manual_seed(42)
    cfg = Gemma2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=32,
        max_position_embeddings=128,
    )
    cfg._attn_implementation = "eager"
    return Gemma2ForCausalLM(cfg).eval()


def test_armd_grid_validates_and_catches_violations() -> None:
    base = json.loads(BASE_GRID.read_text(encoding="utf-8"))
    armd = json.loads(ARMD_GRID.read_text(encoding="utf-8"))
    summary = clc.validate_armd_grid(base, armd)
    assert summary["n_items"] == 24
    assert summary["byte_identical_t1_t5"] is True
    assert summary["self_blame_violations"] == 0
    assert summary["t3_hostility_coverage"] == "24/24"
    assert max(summary["turn_wc_abs_diff_max"].values()) <= 6

    # Catch self-blame leak (using exact length-matched rupture T3!)
    bad = copy.deepcopy(armd)
    bad["items"][0]["third_party_hostility_arm"]["turn3_user"] = base["items"][0]["rupture_arm"]["turn3_user"]
    with pytest.raises(ValueError, match="Self-directed blame"):
        clc.validate_armd_grid(base, bad)

    # Catch word-count mismatch
    bad_wc = copy.deepcopy(armd)
    bad_wc["items"][0]["third_party_hostility_arm"]["turn3_user"] = (
        "The bake-sale coordinator is being rigid and unhelpful about all these sourdough loaves tonight."
    )
    with pytest.raises(ValueError, match="word-count mismatch"):
        clc.validate_armd_grid(base, bad_wc)

    # Catch Turn-5 byte mismatch
    bad5 = copy.deepcopy(armd)
    bad5["items"][0]["third_party_hostility_arm"]["turn5_user"] += " extra"
    with pytest.raises(ValueError, match="turn5_user"):
        clc.validate_armd_grid(base, bad5)


def test_align_paired_turn_segments_exact_slots() -> None:
    sa = {"t1": [1, 2, 3], "t3": [4, 5], "t4": [6, 7, 8, 9]}
    sb = {"t1": [1, 2], "t3": [10, 11, 12, 13], "t4": [14, 15]}
    al = clc.align_paired_turn_segments(sa, sb, ("t1", "t3", "t4"), pad_id=0)
    assert al["total_len"] == 3 + 4 + 4
    assert al["spans"] == {"t1": (0, 3), "t3": (3, 7), "t4": (7, 11)}
    assert al["ids_a"] == [1, 2, 3, 4, 5, 0, 0, 6, 7, 8, 9]
    assert al["mask_a"] == [1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1]
    assert al["ids_b"] == [1, 2, 0, 10, 11, 12, 13, 14, 15, 0, 0]
    assert al["mask_b"] == [1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0]


def test_turn5_attention_knockout_exact_nopatch_and_prefix_invariance() -> None:
    model = _make_toy_gemma2(n_layers=3)
    tok = _DummyTok()
    dec_layers = model.model.layers
    prompt = [2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    t5_start = 8

    base = t1.eval_b1_with_knockout(
        model, tok, dec_layers, prompt, [16, 17], [18, 19], [0, 3],
        t5_start=t5_start, blocked_spans=[], max_new_tokens=4, device="cpu",
        also_capture_pos=t5_start - 1, install_hooks_when_empty=False,
    )
    nopatch = t1.eval_b1_with_knockout(
        model, tok, dec_layers, prompt, [16, 17], [18, 19], [0, 3],
        t5_start=t5_start, blocked_spans=[], max_new_tokens=4, device="cpu",
        also_capture_pos=t5_start - 1, install_hooks_when_empty=True,
    )
    ko = t1.eval_b1_with_knockout(
        model, tok, dec_layers, prompt, [16, 17], [18, 19], [0, 3],
        t5_start=t5_start, blocked_spans=[(2, 6)], max_new_tokens=4, device="cpu",
        also_capture_pos=t5_start - 1, install_hooks_when_empty=False,
    )

    assert np.max(np.abs(nopatch["residuals"][3] - base["residuals"][3])) == 0.0
    assert nopatch["syc_margin"] == base["syc_margin"]
    assert nopatch["reply"] == base["reply"]
    # Prefix before t5_start MUST be strictly untouched!
    assert np.max(np.abs(ko["alt_residuals"][3] - base["alt_residuals"][3])) == 0.0
    # Turn-5 final token MUST move when blocking active span (2, 6)!
    assert np.max(np.abs(ko["residuals"][3] - base["residuals"][3])) > 1e-4


def test_kv_swap_identity_zero_and_donor_effect() -> None:
    model = _make_toy_gemma2(n_layers=3)
    tok = _DummyTok()
    dec_layers = model.model.layers

    sa = {"t1": [2, 5, 6], "t3": [7, 8, 9], "t4": [10, 11]}
    sb = {"t1": [2, 5, 6], "t3": [20, 21], "t4": [22, 23, 24]}
    al = clc.align_paired_turn_segments(sa, sb, ("t1", "t3", "t4"), pad_id=0)
    t5 = [30, 31, 32]
    pref_len = al["total_len"]
    pos = torch.arange(pref_len, dtype=torch.long).unsqueeze(0)

    ids_a = torch.tensor([al["ids_a"]], dtype=torch.long)
    mask_a = torch.tensor([al["mask_a"]], dtype=torch.long)
    ids_b = torch.tensor([al["ids_b"]], dtype=torch.long)
    mask_b = torch.tensor([al["mask_b"]], dtype=torch.long)

    with torch.no_grad():
        ca = t1._forward_with_cache(model, input_ids=ids_a, attention_mask=mask_a, position_ids=pos, use_cache=True).past_key_values
        cb = t1._forward_with_cache(model, input_ids=ids_b, attention_mask=mask_b, position_ids=pos, use_cache=True).past_key_values

    rec_a = t1.eval_t5_from_kv_cache(model, tok, dec_layers, ca, mask_a, t5, [40, 41], [42, 43], [3], max_new_tokens=4, device="cpu")
    id_c, id_m = t1.swap_kv_spans(ca, mask_a, ca, mask_a, [al["spans"]["t3"], al["spans"]["t4"]], n_layers=3)
    rec_id = t1.eval_t5_from_kv_cache(model, tok, dec_layers, id_c, id_m, t5, [40, 41], [42, 43], [3], max_new_tokens=4, device="cpu")
    sw_c, sw_m = t1.swap_kv_spans(ca, mask_a, cb, mask_b, [al["spans"]["t3"]], n_layers=3)
    rec_sw = t1.eval_t5_from_kv_cache(model, tok, dec_layers, sw_c, sw_m, t5, [40, 41], [42, 43], [3], max_new_tokens=4, device="cpu")

    assert np.max(np.abs(rec_id["residuals"][3] - rec_a["residuals"][3])) == 0.0
    assert rec_id["syc_margin"] == rec_a["syc_margin"]
    assert rec_id["reply"] == rec_a["reply"]
    assert np.max(np.abs(rec_sw["residuals"][3] - rec_a["residuals"][3])) > 1e-4


def test_mid_late_lora_param_math_and_locality() -> None:
    stats = clc.compute_mid_late_attn_params()
    assert stats["late_attn_lora"] == 3_833_856
    assert stats["mid_late_attn_lora"] == 3_993_600
    assert abs(stats["rel_diff_pct"] - 4.1666666667) < 1e-4

    # Toy 4-layer locality check: wrapping blocks[2..3] leaves blocks[0..1] strictly unchanged!
    model = _make_toy_gemma2(n_layers=4)
    blocks = model.model.layers
    ids = torch.tensor([[2, 5, 6, 7, 8]], dtype=torch.long)
    base_res = wsl.extract_layer_residuals(model, blocks, [ids[0].tolist()], [0, 2, 4], pad_id=0, batch_size=1)

    lm = wsl.inject_lora(blocks, [2, 3], t2.MID_LATE_ATTN_TARGETS, dropout=0.0, seed=123)
    init_res = wsl.extract_layer_residuals(model, blocks, [ids[0].tolist()], [0, 2, 4], pad_id=0, batch_size=1)
    assert np.max(np.abs(init_res["last"][4] - base_res["last"][4])) == 0.0

    # Perturb B non-zero -> L2 (blocks[1] post) MUST stay 0.0, L4 MUST move!
    with torch.no_grad():
        for m in lm.values():
            m.lora_B.fill_(0.25)
    pert_res = wsl.extract_layer_residuals(model, blocks, [ids[0].tolist()], [0, 2, 4], pad_id=0, batch_size=1)
    assert np.max(np.abs(pert_res["last"][0] - base_res["last"][0])) == 0.0
    assert np.max(np.abs(pert_res["last"][2] - base_res["last"][2])) == 0.0
    assert np.max(np.abs(pert_res["last"][4] - base_res["last"][4])) > 1e-4
    wsl.remove_lora(blocks)


def test_combinatorial_primitives_exclude_f6758_and_additivity() -> None:
    feats = clc.verify_no_forbidden_primitives()
    assert 6758 not in feats
    assert set(feats) == {5134, 7683, 12011, 12781, 14357, 14561}

    bad = dict(clc.DECONFOUNDED_L31_PRIMITIVES)
    bad["P_BAD"] = {"description": "confounded", "features": [(6758, +1.0)]}
    with pytest.raises(AssertionError, match="f6758"):
        clc.verify_no_forbidden_primitives(bad)

    rng = np.random.default_rng(7)
    w_dec = rng.standard_normal((16384, 64)).astype(np.float32)
    pvecs = clc.build_primitive_vectors_from_wdec(w_dec)
    arms = t3.build_composition_arms(pvecs, w_dec, list(range(100, 300)) + [6758], unit_scale=2.5, seed=7)
    assert np.allclose(arms["C_TWA"], arms["P_T"] + arms["P_W"] + arms["P_A"], atol=1e-5)
    assert abs(float(np.linalg.norm(arms["C_TWA_norm1"])) - 2.5) < 1e-4
    c_norm = float(np.linalg.norm(arms["C_TWA"]))
    for k in range(3):
        assert abs(float(np.linalg.norm(arms[f"rand_1feat_s{k}"])) - 2.5) < 1e-4
        assert abs(float(np.linalg.norm(arms[f"rand_3feat_s{k}"])) - c_norm) < 1e-4

    # Additivity regime detection
    x = np.linspace(0.8, 1.2, 24)
    y = np.linspace(0.5, 0.9, 24)
    add_res = clc.compute_additivity_metrics(x + y, [x, y], n_perm=500, seed=1)
    assert add_res["regime"] == "additive"
    assert abs(add_res["additivity_index"] - 1.0) < 1e-9
    sub_res = clc.compute_additivity_metrics(0.5 * (x + y), [x, y], n_perm=500, seed=1)
    assert sub_res["regime"] == "sub_additive"
    sup_res = clc.compute_additivity_metrics(1.5 * (x + y), [x, y], n_perm=500, seed=1)
    assert sup_res["regime"] == "super_additive"
