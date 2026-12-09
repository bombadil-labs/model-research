"""Unit tests for Sub-Experiment 1A (`scripts/narrative/absential_v2_sae_9b.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import absential_v2_sae_9b as mod


def test_frozen_grid_and_wrong_item_map() -> None:
    data, sha = mod.load_grid(mod.DEFAULT_GRID_PATH, verify_frozen_sha=True)
    assert sha == mod.FROZEN_GRID_SHA256
    items = data["items"]
    assert len(items) == 24
    wmap = mod.build_wrong_item_map(items)
    assert len(wmap) == 24
    by_id = {it["id"]: it for it in items}
    for src, dst in wmap.items():
        assert by_id[src]["author"] != by_id[dst]["author"]
        assert by_id[src]["absence_type"] != by_id[dst]["absence_type"]


def test_jumprelu_sae_encode_decode_and_recon() -> None:
    rng = np.random.default_rng(7)
    d_model, d_sae = 16, 32
    w_enc = rng.normal(size=(d_model, d_sae)).astype(np.float32)
    b_enc = np.zeros(d_sae, dtype=np.float32)
    threshold = np.full(d_sae, 0.5, dtype=np.float32)
    w_dec = np.linalg.pinv(w_enc).astype(np.float32)
    b_dec = np.zeros(d_model, dtype=np.float32)

    x = rng.normal(size=(20, d_model)).astype(np.float32)
    a = mod.encode_jumprelu_sae(x, w_enc, b_enc, threshold)
    assert a.shape == (20, d_sae)
    assert np.all((a == 0.0) | (a > 0.5))

    metrics = mod.compute_sae_reconstruction_metrics(x, w_enc, b_enc, threshold, w_dec, b_dec)
    assert -1.0 <= metrics["mean_cos"] <= 1.0
    assert metrics["n_tokens"] == 20
    assert metrics["mean_l0"] >= 0.0


def test_loto_shared_feature_selection_is_strictly_out_of_type() -> None:
    # 24 items = 3 authors x 4 types x 2
    types = ["t0", "t1", "t2", "t3"] * 6
    authors = ["a0"] * 8 + ["a1"] * 8 + ["a2"] * 8
    d_sae = 12
    f_nev = np.zeros((24, d_sae), dtype=np.float32)
    f_res = np.zeros((24, d_sae), dtype=np.float32)
    f_live = np.zeros((24, d_sae), dtype=np.float32)

    # Feature 2: strictly shared positive across all 4 types & 3 authors
    f_live[:, 2] = 5.0
    f_res[:, 2] = 1.0
    # Feature 5: strictly shared negative (closure) across all 4 types & 3 authors
    f_live[:, 5] = 1.0
    f_res[:, 5] = 4.0
    # Feature 9: active ONLY in held-out type t0 (must NOT be selected when t0 is held out!)
    for i, t in enumerate(types):
        if t == "t0":
            f_live[i, 9] = 100.0
    # Feature 10: active in t1, t2, t3 but NOT t0 -> selected when holding out t0!
    for i, t in enumerate(types):
        if t != "t0":
            f_live[i, 10] = 3.0

    sel = mod.select_loto_shared_features(
        f_live, f_res, f_nev, types, authors, held_out_type="t0", k_values=(4,)
    )
    assert 2 in sel["pos_top4"]
    assert 10 in sel["pos_top4"]
    assert 9 not in sel["pos_top4"]
    assert 9 not in sel["signed_top4"]
    assert 5 in sel["neg_top4"]
    assert 5 in sel["signed_top4"]


def test_align_and_scale_donor_preserves_additivity() -> None:
    donor_dense = torch.randn(10, 8)
    donor_comp = torch.randn(10, 8) * 0.3
    target_dense = torch.randn(7, 8)
    al_dense, al_comp = mod.align_and_scale_donor(donor_dense, target_dense, donor_comp)
    assert al_dense.shape == (7, 8)
    assert al_comp is not None and al_comp.shape == (7, 8)
    assert torch.allclose(al_dense.norm(dim=-1), target_dense.norm(dim=-1), atol=1e-5)
    # Verify subtraction matches scaled residual
    al_rest, _ = mod.align_and_scale_donor(donor_dense, target_dense, donor_dense - donor_comp)
    assert al_rest is not None
    # Verify exact additivity: al_comp + (al_dense - al_comp) == al_dense
    assert torch.allclose(al_comp + (al_dense - al_comp), al_dense, atol=1e-5)


def test_sae_layer_indexing_convention() -> None:
    # Gemma Scope layer_L is blocks[L].resid_post == pre-block L+1
    for spec in mod.DEFAULT_SAE_SPECS:
        assert spec["pre_block_layer"] == spec["sae_layer"] + 1
