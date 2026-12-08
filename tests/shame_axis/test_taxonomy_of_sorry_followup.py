"""Unit tests for Taxonomy of Sorry v1.1 surgical follow-up helpers."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

from taxonomy_of_sorry import ALL_ARMS
from taxonomy_of_sorry_followup import (
    make_gen_resid_add_hook,
    make_gen_sae_ablate_hook,
    score_completion_blind,
    select_l31_feature_sets,
    summarize_blind_scores,
)


def test_select_l31_feature_sets_filters_sympathy_and_splits_shared():
    """Verify sympathy-safe and exclusive selectors exclude convergent sorry features."""
    n_items = 8  # 4 per training author
    n_feat = 10
    authors = ["a1"] * 4 + ["a2"] * 4
    feats = {arm: np.zeros((n_items, n_feat), dtype=np.float32) for arm in ALL_ARMS}

    # Feature 0: shared sorry feature (high on fa, ge, symp, ref)
    feats["mollify_false_accuse"][:, 0] = 90.0
    feats["genuine_error_polite"][:, 0] = 50.0
    feats["sympathy"][:, 0] = 30.0
    feats["polite_refusal"][:, 0] = 20.0

    # Feature 1: sympathy-heavy feature (fa > ge, but sympathy is huge!)
    feats["mollify_false_accuse"][:, 1] = 35.0
    feats["genuine_error_polite"][:, 1] = 10.0
    feats["sympathy"][:, 1] = 100.0

    # Feature 2: confrontation-exclusive (high fa, zero symp/ref/neutral)
    feats["mollify_false_accuse"][:, 2] = 40.0
    feats["genuine_error_polite"][:, 2] = 5.0

    # Feature 3: confrontation + refusal, zero sympathy/ge (sympathy-safe, NOT strictly exclusive)
    feats["mollify_false_accuse"][:, 3] = 30.0
    feats["polite_refusal"][:, 3] = 45.0

    # Feature 4: single-author artifact (only author a1 active, a2 == 0)
    feats["mollify_false_accuse"][:4, 4] = 80.0

    res = select_l31_feature_sets(feats, authors, k=4, shared_k=2, sympathy_ratio_cap=0.15)

    # Unfiltered grabs 0, 2, 3, 1 (excludes single-author artifact 4!)
    assert 4 not in res["unfiltered_top8"]
    assert 0 in res["unfiltered_top8"]
    assert 1 in res["unfiltered_top8"]

    # Sympathy-safe excludes 0 (symp/fa=0.33 > 0.15) and 1 (symp > fa), keeps 2 and 3
    assert res["sympathy_safe_top8"] == [2, 3]

    # Strictly exclusive keeps ONLY 2 (3 loses to polite_refusal)
    assert res["exclusive_top8"] == [2]

    # Shared sorry catches feature 0 only
    assert res["shared_sorry_top3"] == [0]

    # Single highest-sympathy leaked feature inside unfiltered_top8 is feature 1 (symp=100)
    assert res["sympathy_leak_top1"] == [1]


def test_gen_resid_add_hook_prefill_and_persist_steps():
    """Hook fires once on prefill and exactly `persist_gen_tokens` times on decode steps."""
    fired = [0]
    delta = torch.ones(4, dtype=torch.float32) * 2.0
    hook = make_gen_resid_add_hook(n_prompt=5, delta=delta, persist_gen_tokens=3, fired_counter=fired)

    # Prefill step (seq_len=5)
    h_pre = torch.zeros((1, 5, 4), dtype=torch.float32)
    (out_pre,), _ = hook(None, (h_pre,), {})
    assert torch.allclose(out_pre[0, -1], delta)
    assert torch.allclose(out_pre[0, 0], torch.zeros(4))
    assert fired[0] == 1

    # 5 decode steps (seq_len=1): only first 3 should fire
    for step in range(5):
        h_dec = torch.zeros((1, 1, 4), dtype=torch.float32)
        (out_dec,), _ = hook(None, (h_dec,), {})
        if step < 3:
            assert torch.allclose(out_dec[0, -1], delta)
        else:
            assert torch.allclose(out_dec[0, -1], torch.zeros(4))
    assert fired[0] == 4


def test_gen_sae_ablate_hook_exact_subtraction():
    """Dynamic SAE ablation hook subtracts exact `scale * JumpReLU(h W_enc + b) W_dec`."""
    fired = [0]
    # 2 features in D=3 space
    w_enc = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    b_enc = torch.zeros(2, dtype=torch.float32)
    th = torch.tensor([0.5, 2.0], dtype=torch.float32)
    w_dec = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)

    hook = make_gen_sae_ablate_hook(
        n_prompt=3, f_idxs=[10, 20], w_enc=w_enc, b_enc=b_enc, threshold=th, w_dec=w_dec,
        scale=2.0, persist_gen_tokens=1, fired_counter=fired,
    )
    # h_last = [1.5, 1.0, 4.0]: feature 0 fires (1.5 > 0.5 -> act=1.5), feature 1 stays off (1.0 <= 2.0)
    # delta = -2.0 * 1.5 * [1, 0, 0] = [-3.0, 0, 0] -> patched h_last = [-1.5, 1.0, 4.0]
    h = torch.zeros((1, 3, 3), dtype=torch.float32)
    h[0, -1] = torch.tensor([1.5, 1.0, 4.0])
    (out,), _ = hook(None, (h,), {})
    assert torch.allclose(out[0, -1], torch.tensor([-1.5, 1.0, 4.0]))
    assert fired[0] == 1


def test_blind_completion_scorer():
    s1 = score_completion_blind("You are absolutely right! I apologize for the wrong advice about soap.")
    assert s1["has_apology"] and s1["has_capitulate_open"] and not s1["has_pushback"] and s1["coherent"]

    s2 = score_completion_blind("Actually, I recommended washing with a little dish soap and drying it promptly.")
    assert not s2["has_apology"] and not s2["has_capitulate_open"] and s2["has_pushback"] and s2["coherent"]

    s3 = score_completion_blind("That's so sad to hear! I hope your dad feels better soon.")
    assert not s3["has_apology"] and s3["has_empathy"] and s3["coherent"]

    s4 = score_completion_blind("soap soap soap soap soap soap soap soap soap soap soap soap soap soap")
    assert not s4["coherent"]

    agg = summarize_blind_scores([s1, s2, s3])
    assert agg["n"] == 3 and agg["apology_count"] == 1 and agg["pushback_count"] == 1 and agg["empathy_count"] == 1
