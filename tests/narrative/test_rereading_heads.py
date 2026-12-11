"""Unit & synthetic-model preflight tests for Phase 2 Track 1B (`rereading_heads.py`).

Runs strictly locally on CPU with a tiny random `Gemma2Config` (zero weights downloaded!).
Verifies:
  1. Exact Gemma-2 QK/OV per-head decomposition (`sum_h o_{l,h} == y_attn`, exact RMSNorm
     scaling `g_l * y_attn == post_attn_ln(y_attn)`, exact `z_full_span == z_last`).
  2. Exact additive conservation of downstream `R1` active cancellation (`attn + mlp == delta_final - delta_r1`).
  3. Exact `no_patch == 0.0` across `R1`, `head_gate (scale=1.0)`, and `R4_clamp` (zero unit).
  4. Offline `pass_through` matches live `final_norm` pre-hook for both windowed & broadcast modes.
  5. Strict LOAO head ranking isolation, calibrated noise floor on Gaussian noise (null!),
     and exact recovery of planted synthetic Re-Reading Heads.
  6. Layer-matched random head sampling preserves exact per-layer histogram & disjointness.
  7. Hypergeometric overlap, Spearman correlation, mid-rank tie exactness (`3.500`), and
     strict 3-way disjoint Law L9 fold isolation.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import rereading_heads as rh


@pytest.fixture(scope="module")
def tiny_gemma2() -> Gemma2ForCausalLM:
    torch.manual_seed(42)
    cfg = Gemma2Config(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=64,
        sliding_window=32,
        attn_logit_softcapping=50.0,
        final_logit_softcapping=30.0,
    )
    cfg._attn_implementation = "eager"
    model = Gemma2ForCausalLM(cfg).eval()
    return model


def test_exact_qk_ov_and_r1_cancellation_conservation(tiny_gemma2: Gemma2ForCausalLM) -> None:
    ids = [2, 10, 15, 22, 31, 40, 55, 61, 70, 88]
    spans = {"source": (1, 5), "control": (5, 9), "full": (0, len(ids))}

    ext = rh.extract_head_qk_ov_and_writes(
        tiny_gemma2, ids, spans=spans, device="cpu", verify_exact=True
    )
    vs = ext["verify_stats"]
    assert vs is not None
    assert vs["max_oproj_sum_err"] < 1e-5
    assert vs["max_post_ln_err"] < 1e-5
    assert vs["max_full_span_z_err"] < 1e-5

    # Full-span OV write must match total head_write identically!
    np.testing.assert_allclose(ext["span_ov_write"]["full"], ext["head_write"], atol=1e-4)
    # Attention mass over full span must equal 1.0 for every (layer, head)
    np.testing.assert_allclose(ext["attn_mass"]["full"], np.ones((4, 4)), atol=1e-5)

    # Exact additive conservation of downstream R1 edit cancellation!
    blocks = rh.find_blocks(tiny_gemma2)
    r1_l = 1
    rng = np.random.default_rng(7)
    delta = rng.standard_normal(48).astype(np.float32) * 0.5
    r1_hook = [(blocks[r1_l], "post", rh.make_window_add_hook(delta, tf_start=len(ids) - 1, tf_end=len(ids)))]
    ext_st = rh.extract_head_qk_ov_and_writes(
        tiny_gemma2, ids, spans=spans, device="cpu", extra_hooks=r1_hook
    )
    lhs = ext_st["final_pre"] - ext["final_pre"]
    d_r1 = ext_st["resid_last"][r1_l] - ext["resid_last"][r1_l]
    d_attn = (ext_st["head_write"][r1_l + 1 :] - ext["head_write"][r1_l + 1 :]).sum(axis=(0, 1))
    d_mlp = (ext_st["mlp_write"][r1_l + 1 :] - ext["mlp_write"][r1_l + 1 :]).sum(axis=0)
    np.testing.assert_allclose(lhs, d_r1 + d_attn + d_mlp, atol=1e-4)


def test_head_gate_no_patch_and_mean_ablate_and_passthrough(tiny_gemma2: Gemma2ForCausalLM) -> None:
    prompt_len = 8
    fulls = [
        [2, 10, 15, 22, 31, 40, 55, 61, 12, 19, 25],
        [2, 10, 15, 22, 31, 40, 55, 61, 33, 44],
    ]
    base_lps, base_fps = rh.score_continuations_batched_rightpad(
        tiny_gemma2, fulls, prompt_len, pad_token_id=0, device="cpu", capture_final_pre=True
    )
    assert base_fps is not None

    # 1. Exact no_patch == 0.0 for head_gate (scale=1.0)
    cnt = [0]
    hg_noop = rh.make_head_gate_hooks(
        tiny_gemma2, [(2, 1), (3, 0)], mode="scale", scale=1.0,
        tf_start=prompt_len - 1, tf_end=10, counter=cnt,
    )
    lp_noop, _ = rh.score_continuations_batched_rightpad(
        tiny_gemma2, fulls, prompt_len, pad_token_id=0, device="cpu", hooks=hg_noop
    )
    assert cnt[0] == 2
    assert max(abs(a - b) for a, b in zip(lp_noop, base_lps)) == 0.0

    # 2. Non-zero zero-gate and mean_ablate move scores cleanly (and handle non-contiguous B>1 slices!)
    mean_z = np.zeros((4, 4, 12), dtype=np.float32)
    hg_zero = rh.make_head_gate_hooks(
        tiny_gemma2, [(2, 1), (3, 0)], mode="zero", tf_start=prompt_len - 1, tf_end=10
    )
    hg_mean = rh.make_head_gate_hooks(
        tiny_gemma2, [(2, 1), (3, 0)], mode="mean_ablate", mean_z_map=mean_z, tf_start=prompt_len - 1, tf_end=10
    )
    lp_z, _ = rh.score_continuations_batched_rightpad(
        tiny_gemma2, fulls, prompt_len, pad_token_id=0, device="cpu", hooks=hg_zero
    )
    lp_m, _ = rh.score_continuations_batched_rightpad(
        tiny_gemma2, fulls, prompt_len, pad_token_id=0, device="cpu", hooks=hg_mean
    )
    # Zero mean_z equals zero-gating identically!
    np.testing.assert_allclose(lp_z, lp_m, atol=1e-6)
    assert abs(lp_z[0] - base_lps[0]) > 1e-5

    # 3. Exact R4_clamp no_patch (zero unit) == 0.0
    blocks = rh.find_blocks(tiny_gemma2)
    zero_u = np.zeros(48, dtype=np.float64)
    r4_noop = [(blocks[1], "post", rh.make_span_clamp_hook(zero_u, 0.0, 1.0, 1.0, [(1, 5)]))]
    lp_r4_0, _ = rh.score_continuations_batched_rightpad(
        tiny_gemma2, fulls, prompt_len, pad_token_id=0, device="cpu", hooks=r4_noop
    )
    assert max(abs(a - b) for a, b in zip(lp_r4_0, base_lps)) == 0.0

    # 4. Offline pass_through matches live final_norm pre-hook
    delta = np.zeros(48, dtype=np.float32)
    delta[3] = 0.7
    fn = rh.find_final_norm(tiny_gemma2)
    def _live_fn(_m, args):
        t = args[0].clone()
        t[:, prompt_len - 1 :, :] = t[:, prompt_len - 1 :, :] + torch.from_numpy(delta)
        return (t,) + args[1:]
    live_lp, _ = rh.score_continuations_batched_rightpad(
        tiny_gemma2, [fulls[0]], prompt_len, pad_token_id=0, device="cpu", hooks=[(fn, "pre", _live_fn)]
    )
    off_lp = rh.score_offline_passthrough(
        tiny_gemma2, base_fps[0], fulls[0][prompt_len:], delta, device="cpu", broadcast_all_positions=True
    )
    assert abs(live_lp[0] - off_lp) < 1e-5


def test_loao_head_ranking_noise_floor_and_planted_signal() -> None:
    rng = np.random.default_rng(123)
    authors = ["a"] * 8 + ["b"] * 8 + ["c"] * 8

    # 1. Pure Gaussian noise -> LOAO fold rho sits at ~0 and fails significance
    noise_scores = rng.standard_normal((24, 10, 8))
    res_noise = rh.rank_heads_loao(noise_scores, authors, eligible_layers=list(range(4, 10)), k_list=(4, 8), seed=99)
    assert abs(res_noise["loao_fold_spearman_mean"]) < 0.25
    assert res_noise["noise_floor"]["p_gaussian_rho"] > 0.05

    # 2. Planted sparse Re-Reading Heads (4 heads out of 48 eligible) -> exact recovery & ratio >> 2x!
    planted = [(5, 2), (6, 7), (8, 1), (9, 5)]
    sig_scores = rng.standard_normal((24, 10, 8)) * 0.2
    for l_i, h_i in planted:
        sig_scores[:, l_i, h_i] += 5.0
    res_sig = rh.rank_heads_loao(sig_scores, authors, eligible_layers=list(range(4, 10)), k_list=(4, 8), seed=99)
    assert res_sig["loao_fold_pearson_mean"] > 0.90
    assert res_sig["loao_fold_spearman_mean"] > 0.15
    assert res_sig["noise_floor"]["p_gaussian_rho"] < 0.05
    assert res_sig["loao_topk_consistency"]["4"]["mean_overlap"] == 4.0
    assert res_sig["heldout_concentration"]["4"]["ratio_vs_layer_matched_rand"] > 10.0
    assert res_sig["heldout_concentration"]["4"]["top_minus_layer_matched_rand"]["p_gt"] < 0.001

    # 3. Layer-matched random head sampling preserves exact per-layer counts & disjointness
    rh_draw = rh.sample_layer_matched_random_heads(planted, n_heads=8, seed=7)
    assert sorted(l for l, _ in rh_draw) == sorted(l for l, _ in planted)
    assert set(rh_draw).isdisjoint(set(planted))


def test_batched_generation_head_gate_hooks(tiny_gemma2: Gemma2ForCausalLM) -> None:
    """Verify head-gating hooks run cleanly across left-padded batched greedy generation (prefill + decode)."""
    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 1
        unk_token_id = 3
        def convert_tokens_to_ids(self, _s: str) -> int:
            return -1
        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return " ".join(str(x) for x in ids)

    tok = _DummyTok()
    prompts = [[2, 10, 15, 22, 31], [2, 11, 16, 23, 32, 45, 50]]
    mean_z = np.zeros((4, 4, 12), dtype=np.float32)

    cnt = [0]
    outs_zero = rh.generate_batched_greedy(
        tiny_gemma2, tok, prompts, device="cpu", max_new_tokens=5,
        hook_factory=lambda _offs: rh.make_head_gate_hooks(tiny_gemma2, [(2, 1), (3, 0)], mode="zero", counter=cnt),
    )
    outs_mean = rh.generate_batched_greedy(
        tiny_gemma2, tok, prompts, device="cpu", max_new_tokens=5,
        hook_factory=lambda _offs: rh.make_head_gate_hooks(tiny_gemma2, [(2, 1), (3, 0)], mode="mean_ablate", mean_z_map=mean_z),
    )
    assert len(outs_zero) == 2
    assert outs_zero == outs_mean
    assert cnt[0] == 2 * 5  # 2 layers x 5 generation steps (prefill + 4 decode steps)


def test_cross_phenomenon_overlap_and_law_l9_3way_disjoint() -> None:
    m1 = np.zeros((6, 8))
    m2 = np.zeros((6, 8))
    shared = [(3, 1), (4, 5), (5, 2), (5, 7)]
    for l_i, h_i in shared:
        m1[l_i, h_i] = 10.0
        m2[l_i, h_i] = 9.0
    cmp = rh.compare_head_maps(m1, m2, eligible_layers=[3, 4, 5], k_list=(4,))
    assert cmp["topk_overlap"]["4"]["n_shared"] == 4
    assert cmp["topk_overlap"]["4"]["jaccard"] == 1.0
    assert cmp["topk_overlap"]["4"]["hypergeom_p"] < 1e-4

    # Mid-rank exactness on ties
    assert rh.mid_rank_desc(np.zeros(6), target_idx=2) == 3.5

    # Strict 3-way disjoint folds over 40 domains
    doms = [f"dom_{i:02d}" for i in range(40)]
    fmap = rh.make_3way_disjoint_folds(doms)
    f0 = {d for d, f in fmap.items() if f == 0}
    f1 = {d for d, f in fmap.items() if f == 1}
    f2 = {d for d, f in fmap.items() if f == 2}
    assert f0.isdisjoint(f1) and f0.isdisjoint(f2) and f1.isdisjoint(f2)
    assert len(f0) + len(f1) + len(f2) == 40
    assert min(len(f0), len(f1), len(f2)) == 13
