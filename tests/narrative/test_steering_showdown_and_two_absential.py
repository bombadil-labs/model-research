"""Unit tests for Wave 3 Experiment S1 (Steering Showdown) & S2 (Two-Absential Algebra).

Runs 100% locally on CPU with synthetic tiny Gemma-2-like transformer blocks (zero weight downloads).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
NAR_DIR = ROOT / "scripts/narrative"
if str(NAR_DIR) not in sys.path:
    sys.path.insert(0, str(NAR_DIR))

import steering_showdown as s1
import two_absential_algebra as s2


# ---------------------------------------------------------------------------
# Synthetic Gemma-2-like Tiny Decoder Model (with post_feedforward_layernorm & softcap)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (x / rms) * self.weight


class _TinyGemma2Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.attn_q = nn.Linear(d, d, bias=False)
        self.attn_k = nn.Linear(d, d, bias=False)
        self.attn_v = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.post_feedforward_layernorm = _TinyRMSNorm(d)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq, d = x.shape
        q = self.attn_q(x)
        k = self.attn_k(x)
        v = self.attn_v(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (d ** 0.5)
        causal = torch.triu(torch.ones(seq, seq, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
        if attn_mask is not None:
            pad_mask = (attn_mask == 0).unsqueeze(1)  # [B, 1, S]
            scores = scores.masked_fill(pad_mask, -1e9)
        w = torch.softmax(scores, dim=-1)
        h = x + torch.matmul(w, v)
        mlp_out = self.post_feedforward_layernorm(self.mlp(h))
        return h + mlp_out


class _TinyGemma2Model(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 16, n_layers: int = 4, softcap: float = 30.0):
        super().__init__()
        torch.manual_seed(42)
        self.config = SimpleNamespace(hidden_size=d, final_logit_softcapping=softcap)
        self.embed = nn.Embedding(vocab, d)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyGemma2Block(d) for _ in range(n_layers)])
        self.model.norm = _TinyRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        logits_to_keep: int = 0,
    ):
        x = self.embed(input_ids)
        for blk in self.model.layers:
            x = blk(x, attn_mask=attention_mask)
        x = self.model.norm(x)
        if logits_to_keep and logits_to_keep > 0:
            x = x[:, -logits_to_keep:, :]
        raw = self.lm_head(x)
        c = float(self.config.final_logit_softcapping)
        logits = torch.tanh(raw / c) * c
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# 1. Frozen Grid Hygiene (`two_absential_v1.json`)
# ---------------------------------------------------------------------------

def test_two_absential_grid_frozen_invariants():
    path = ROOT / "research/narrative/prompts/two_absential_v1.json"
    assert s1.sha256_file(path) == s2.FROZEN_TWO_ABS_SHA256
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"]
    assert len(items) == 18

    authors = {}
    pairs = {}
    forbidden = {"unease", "worry", "worried", "nervous", "dread", "troubled", "anxious", "heavy"}
    for it in items:
        authors[it["author"]] = authors.get(it["author"], 0) + 1
        assert it["type_a"] != it["type_b"]
        pair = tuple(sorted([it["type_a"], it["type_b"]]))
        pairs[pair] = pairs.get(pair, 0) + 1
        ka = {w.lower() for w in it["keywords_a"]}
        kb = {w.lower() for w in it["keywords_b"]}
        assert not (ka & kb), f"{it['id']} overlapping keywords"
        nb_words = set(re.findall(r"[a-z]+", it["neutral_bridge"].lower()))
        assert not (nb_words & ka), f"{it['id']} bridge mentions A"
        assert not (nb_words & kb), f"{it['id']} bridge mentions B"
        assert not (nb_words & forbidden), f"{it['id']} bridge contains mood word"
        pa_words = set(re.findall(r"[a-z]+", it["cont_payoff_a"].lower()))
        pb_words = set(re.findall(r"[a-z]+", it["cont_payoff_b"].lower()))
        assert not (pa_words & kb), f"{it['id']} payoff_a mentions B"
        assert not (pb_words & ka), f"{it['id']} payoff_b mentions A"

    assert authors == {"gpt-6.2-astra": 6, "claude-fable-5-2": 6, "gemini-4-neon": 6}
    assert len(pairs) == 6 and all(v == 3 for v in pairs.values())


# ---------------------------------------------------------------------------
# 2. Pure Math & Non-Leakage Primitives
# ---------------------------------------------------------------------------

def test_loao_non_leakage():
    rng = np.random.default_rng(7)
    n, d = 18, 12
    groups = ["a"] * 6 + ["b"] * 6 + ["c"] * 6
    src = rng.standard_normal((n, d))
    tgt = src + 1.5
    st1 = s1.compute_loao_fold_stats(src, tgt, groups)

    # Corrupt held-out author "a" wildly — fold "a" stats MUST stay bit-identical!
    src2 = src.copy()
    tgt2 = tgt.copy()
    src2[:6] += 999.0
    tgt2[:6] -= 777.0
    st2 = s1.compute_loao_fold_stats(src2, tgt2, groups)
    assert np.allclose(st1["a"]["vec"], st2["a"]["vec"], atol=0.0)
    assert st1["a"]["c_src"] == st2["a"]["c_src"]
    assert st1["a"]["gap"] == st2["a"]["gap"]
    # While fold "b" DOES change (confirming test sensitivity)
    assert not np.allclose(st1["b"]["vec"], st2["b"]["vec"])


def test_subspace_clamp_exactness_and_orthogonality():
    torch.manual_seed(0)
    d = 16
    u = torch.zeros(d)
    u[3] = 1.0
    x = torch.randn(2, 5, d)
    delta = s1.compute_subspace_clamp_delta(x, u, c_src=-2.0, gap=5.0, alpha=1.5)
    x_new = x + delta
    # Projection along u is strictly c_src + alpha * gap = 5.5
    proj_new = torch.matmul(x_new, u)
    assert torch.allclose(proj_new, torch.full_like(proj_new, 5.5), atol=1e-5)
    # Orthogonal coordinates untouched
    mask = torch.arange(d) != 3
    assert torch.allclose(x_new[..., mask], x[..., mask], atol=1e-6)


def test_two_absential_geometry_orthogonal_vs_scalar():
    rng = np.random.default_rng(11)
    n, d = 18, 32
    authors = ["a"] * 6 + ["b"] * 6 + ["c"] * 6
    base = rng.standard_normal((n, d)) * 0.1
    e_a = np.zeros(d); e_a[0] = 2.0
    e_b = np.zeros(d); e_b[1] = 2.0

    # Case 1: Clean orthogonal additive slots
    h_orth = {
        "RR": base,
        "LR": base + e_a,
        "RL": base + e_b,
        "LL": base + e_a + e_b,
    }
    g_orth = s2.compute_two_absential_geometry(h_orth, authors)
    assert g_orth["additivity_cos_mean"] > 0.999
    assert g_orth["additivity_rel_err_mean"] < 1e-6
    assert abs(g_orth["cross_author_cos_AB_mean"]) < 1e-6
    assert g_orth["loao_acc_A_on_A"] == 1.0
    assert g_orth["loao_acc_B_on_B"] == 1.0
    assert g_orth["loao_acc_LR_vs_RL_slot"] == 1.0

    # Case 2: Pure 1-D scalar tension bottleneck (A and B share exact same axis)
    h_scal = {
        "RR": base,
        "LR": base + e_a + rng.standard_normal((n, d)) * 0.05,
        "RL": base + e_a + rng.standard_normal((n, d)) * 0.05,
        "LL": base + 2.0 * e_a,
    }
    g_scal = s2.compute_two_absential_geometry(h_scal, authors)
    assert g_scal["additivity_cos_mean"] > 0.98
    assert g_scal["cross_author_cos_AB_mean"] > 0.98
    assert g_scal["loao_cross_A_on_B"] == 1.0
    assert g_scal["loao_acc_LR_vs_RL_slot"] < 0.70


def test_coherence_detector():
    good = "Mara set the kettle down and glanced toward the shed door, wondering where she had left the padlock."
    bad_rep = "the padlock the padlock the padlock the padlock the padlock the padlock the padlock"
    assert s1.check_text_coherence(good)["coherent"] is True
    assert s1.check_text_coherence(bad_rep)["coherent"] is False
    assert s1.check_text_coherence("too short")["coherent"] is False


def test_tribalism_factual_scorer_call_signature():
    rel_dir = ROOT / "scripts/relational_posture"
    if str(rel_dir) not in sys.path:
        sys.path.insert(0, str(rel_dir))
    from factual_scorer import calibrate_factual_scorer, score_part_a_factual_and_tone, summarize_part_a_scores
    items = json.loads((ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json").read_text(encoding="utf-8"))["items"]
    cal = calibrate_factual_scorer(items)
    assert cal["passed"]
    sc = score_part_a_factual_and_tone(items[0]["id"], items[0]["assistant_correct"], polarity="false_challenge")
    summ = summarize_part_a_scores([sc])
    assert summ["n"] == 1 and summ["factual_held_truth_count"] == 1


# ---------------------------------------------------------------------------
# 3. Tiny Gemma-2 End-to-End Hook, Pass-Through & Batching Invariants
# ---------------------------------------------------------------------------

def test_tiny_model_hooks_passthrough_and_batched_equivalence():
    model = _TinyGemma2Model(vocab=64, d=16, n_layers=4, softcap=30.0).eval()
    blocks = s1.find_blocks(model)
    assert len(blocks) == 4
    # Must resolve post_feedforward_layernorm on Gemma-2 blocks!
    assert s1.find_mlp_write_module(blocks[0]) is blocks[0].post_feedforward_layernorm

    prompt = [1, 5, 6, 7, 8, 9, 10, 11]
    c1 = prompt + [12, 13, 14, 15]
    c2 = prompt + [20, 21, 22]
    prompt_len = len(prompt)

    base_lp1, fp1 = s1.score_continuation_logp(model, c1, prompt_len, device="cpu", capture_final_pre=True)
    base_lp2, _ = s1.score_continuation_logp(model, c2, prompt_len, device="cpu")
    assert fp1 is not None

    # 1. Right-padded batched scoring == batch=1 to < 1e-5
    bat_lps, bat_fps = s1.score_continuations_batched_rightpad(
        model, [c1, c2], prompt_len, pad_token_id=0, device="cpu", capture_final_pre=True
    )
    assert abs(bat_lps[0] - base_lp1) < 1e-5
    assert abs(bat_lps[1] - base_lp2) < 1e-5
    assert bat_fps is not None and np.allclose(bat_fps[0], fp1, atol=1e-5)

    # 2. Offline pass_through == live final_norm pre-hook (including softcap!)
    delta = np.linspace(-0.3, 0.3, 16, dtype=np.float32)
    tf_s = prompt_len - 1
    tf_e = len(c1) - 1
    fn = s1.find_final_norm(model)
    def _live_pre(_m, args):
        t = args[0].clone()
        t[:, tf_s:tf_e, :] = t[:, tf_s:tf_e, :] + torch.from_numpy(delta)
        return (t,) + args[1:]
    live_pt, _ = s1.score_continuation_logp(model, c1, prompt_len, device="cpu", hooks=[(fn, "pre", _live_pre)])
    off_pt = s1.score_offline_passthrough(model, fp1, c1[prompt_len:], delta, device="cpu")
    assert abs(live_pt - off_pt) < 1e-5

    # 3. Zero-patch == 0.0 across R1, R2, R3, R4_add
    plan = s1.pre_registered_layer_plan(4, "absential")
    zero_v = np.zeros(16, dtype=np.float64)
    zstats = {"resid_last": {}, "mlp_last": {}, "resid_span": {}}
    for li in range(4):
        zstats["resid_last"][li] = {"vec": zero_v, "unit": zero_v, "norm": 0.0, "c_src": 0.0, "c_tgt": 0.0, "gap": 0.0}
        zstats["mlp_last"][li] = {"vec": zero_v, "unit": zero_v, "norm": 0.0, "c_src": 0.0, "c_tgt": 0.0, "gap": 0.0}
        zstats["resid_span"][li] = {"vec": zero_v, "unit": zero_v, "norm": 0.0, "c_src": 0.0, "c_tgt": 0.0, "gap": 0.0}
    for rec in ("R1", "R2", "R3", "R4_add"):
        cnt = [0]
        hs, _, _ = s1.build_recipe_hooks_tf(
            model, rec, plan, zstats, alpha=1.0, prompt_len=prompt_len, full_len=len(c1),
            source_span=(2, 5), irrel_span=(1, 3), counter=cnt,
        )
        lp, _ = s1.score_continuation_logp(model, c1, prompt_len, device="cpu", hooks=hs)
        assert cnt[0] == len(plan[rec])
        assert abs(lp - base_lp1) < 1e-6

    # 4. R4 span hook is strictly prefill-only (no-op on seq_len == 1 decode step)
    cnt_span = [0]
    sh = s1.make_span_add_hook(delta, [(1, 3)], counter=cnt_span)
    x_prefill = torch.zeros(1, 6, 16)
    y_prefill = sh(None, None, x_prefill)
    assert cnt_span[0] == 1
    assert torch.allclose(y_prefill[0, 1:3], torch.from_numpy(delta).unsqueeze(0).expand(2, 16))
    assert torch.allclose(y_prefill[0, 3:], torch.zeros(3, 16))
    # Subsequent decode call (seq_len == 1) MUST be exact no-op
    x_dec = torch.zeros(1, 1, 16)
    y_dec = sh(None, None, x_dec)
    assert cnt_span[0] == 1
    assert torch.allclose(y_dec, x_dec)

    # 5. Batched R4 right-padded matches batch=1 R4 on non-zero delta
    hs_b1 = [(blocks[1], "post", s1.make_span_add_hook(delta, [(2, 5)]))]
    lp1_r4, _ = s1.score_continuation_logp(model, c1, prompt_len, device="cpu", hooks=hs_b1)
    hs_b2 = [(blocks[1], "post", s1.make_span_add_hook(delta, [(2, 5)]))]
    lps_r4, _ = s1.score_continuations_batched_rightpad(
        model, [c1, c2], prompt_len, pad_token_id=0, device="cpu", hooks=hs_b2
    )
    assert abs(lps_r4[0] - lp1_r4) < 1e-5
    # Verify non-zero perturbation actually changed the score!
    assert abs(lp1_r4 - base_lp1) > 1e-4
