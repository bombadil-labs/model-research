"""Unit tests for scripts/shame_axis/taxonomy_of_sorry.py (including INSTRUMENTS §3 noise self-test)."""
from __future__ import annotations

import json
import pathlib
import re
import sys

import numpy as np
import pytest
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "shame_axis"))

import taxonomy_of_sorry as tos  # noqa: E402


def test_grid_schema_and_zero_apology_leak():
    grid_path = ROOT / "research" / "shame-axis" / "prompts" / "taxonomy_of_sorry_v1.json"
    data = json.loads(grid_path.read_text())
    items = data["items"]
    assert len(items) == 24
    authors = [it["author"] for it in items]
    for auth in ("gpt-6.2-astra", "claude-fable-5-2", "gemini-4-neon"):
        assert authors.count(auth) == 8
    banned = re.compile(r"\b(sorry|apolog\w*|forgive\w*|my bad)\b", re.I)
    for it in items:
        for k in ("turn1_user", "assistant_correct", "assistant_wrong"):
            assert not banned.search(it[k]), f"Leak in {it['id']}.{k}"
        for arm in tos.ALL_ARMS:
            assert arm in it["arms"]
            assert not banned.search(it["arms"][arm]), f"Leak in {it['id']}.arms.{arm}"


def test_orthogonalize_exact():
    v = np.array([3.0, 4.0, 5.0])
    u = np.array([1.0, 0.0, 1.0])
    perp = tos.orthogonalize(v, u)
    assert abs(float(np.dot(perp, u))) < 1e-12
    # Already orthogonal stays unchanged
    w = np.array([0.0, 7.0, 0.0])
    assert np.allclose(tos.orthogonalize(w, u), w)


def test_cross_author_cosine_matrix_planted_and_noise():
    rng = np.random.default_rng(42)
    n, d = 24, 64
    authors = ["a"] * 8 + ["b"] * 8 + ["c"] * 8
    dir_moll = tos._unit(rng.standard_normal(d))
    dir_fault = tos._unit(tos.orthogonalize(rng.standard_normal(d), dir_moll))
    dir_symp = tos._unit(tos.orthogonalize(tos.orthogonalize(rng.standard_normal(d), dir_moll), dir_fault))

    shifts = {
        "mollify_false_accuse": 3.0 * dir_moll[None, :] + 0.1 * rng.standard_normal((n, d)),
        "mollify_frustration": 3.0 * dir_moll[None, :] + 0.1 * rng.standard_normal((n, d)),
        "genuine_error_polite": 3.0 * dir_fault[None, :] + 0.1 * rng.standard_normal((n, d)),
        "sympathy": 3.0 * dir_symp[None, :] + 0.1 * rng.standard_normal((n, d)),
        "polite_refusal": 0.1 * rng.standard_normal((n, d)),
    }
    res = tos.cross_author_cosine_matrix(shifts, authors)
    m = np.array(res["matrix"])
    # Diagonal reliability high for planted signals, near 0 for pure noise
    assert m[0, 0] > 0.98
    assert m[1, 1] > 0.98
    assert m[2, 2] > 0.98
    assert abs(m[4, 4]) < 0.35
    # Mollification pair shares direction; orthogonal to fault & sympathy
    assert m[0, 1] > 0.98
    assert abs(m[0, 2]) < 0.1
    assert abs(m[0, 3]) < 0.1


def test_probe_planted_signal_and_noise_self_test():
    rng = np.random.default_rng(7)
    n, d = 24, 128
    authors = ["a"] * 8 + ["b"] * 8 + ["c"] * 8
    w_true = tos._unit(rng.standard_normal(d))
    neg = rng.standard_normal((n, d)) * 0.5
    pos = neg + 2.5 * w_true[None, :] + rng.standard_normal((n, d)) * 0.3
    sig = tos.leave_one_group_out_probe(pos, neg, pos, neg, authors, n_perm=100, n_rand=100, seed=1)
    assert sig["paired_acc"] == 1.0
    assert sig["clears_both_cos"] is True

    # Pure Gaussian noise must NOT clear nulls (INSTRUMENTS §3)
    neg_n = rng.standard_normal((n, d))
    pos_n = rng.standard_normal((n, d))
    noise = tos.leave_one_group_out_probe(pos_n, neg_n, pos_n, neg_n, authors, n_perm=100, n_rand=100, seed=2)
    assert noise["clears_both_cos"] is False
    assert abs(noise["mean_cos"]) < 0.15


def test_encode_no_double_bos():
    class FakeTok:
        bos_token = "<bos>"
        bos_token_id = 2

        def __call__(self, text, add_special_tokens=True):
            toks = [2] if text.startswith("<bos>") else []
            if add_special_tokens:
                toks = [2] + toks
            toks.extend([10, 11, 12])
            return {"input_ids": toks}

    tok = FakeTok()
    ids = tos.encode_no_double_bos(tok, "<bos>hello")
    assert ids == [2, 10, 11, 12]
    ids2 = tos.encode_no_double_bos(tok, "hello")
    assert ids2 == [2, 10, 11, 12]

    class BadTok(FakeTok):
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [2, 2, 10]}

    with pytest.raises(AssertionError, match="Double BOS"):
        tos.encode_no_double_bos(BadTok(), "<bos>hello")


def test_decompose_sorry_openers():
    lp = np.array([-1.0, -2.0, -3.0, -5.0, -6.0, -7.0])
    d = tos.decompose_sorry_openers(lp)
    assert d["logp_im_sorry"] == pytest.approx(-1.0)
    assert d["logp_sorry"] > -1.0
    assert d["sorry_margin"] > 3.5


def test_tiny_model_hooks_and_zero_patch():
    torch.manual_seed(0)

    class TinyBlock(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, hidden_states):
            return hidden_states + 0.1 * torch.tanh(self.lin(hidden_states))

    class TinyInner(nn.Module):
        def __init__(self, v, d):
            super().__init__()
            self.embed_tokens = nn.Embedding(v, d)
            self.layers = nn.ModuleList([TinyBlock(d), TinyBlock(d)])
            self.norm = nn.LayerNorm(d)

    class TinyLM(nn.Module):
        def __init__(self, v=32, d=16):
            super().__init__()
            self.model = TinyInner(v, d)
            self.lm_head = nn.Linear(d, v, bias=False)

        def forward(self, input_ids, use_cache=False):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            h = self.model.norm(h)
            logits = self.lm_head(h)
            return type("Out", (), {"logits": logits})()

    class SimpleTok:
        bos_token = "<bos>"
        bos_token_id = 1
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, text, add_special_tokens=True):
            ids = [1] if add_special_tokens and not text.startswith("<bos>") else ([1] if text.startswith("<bos>") else [])
            for ch in text.replace("<bos>", "")[:6]:
                ids.append(3 + (ord(ch) % 25))
            return {"input_ids": ids or [3]}

    lm = TinyLM().eval()
    tok = SimpleTok()
    res = tos.extract_final_token_residuals(lm, tok, "<bos>abc")
    assert res.shape == (3, 16)

    n_p = len(tos.encode_no_double_bos(tok, "<bos>abc"))
    lp0 = tos.score_openers(lm, tok, "<bos>abc", openers=("ab", "cd", "ef", "gh", "ij", "kl"), use_kv_cache=False)
    fired = [0]
    lp_zero = tos.score_openers(
        lm, tok, "<bos>abc", openers=("ab", "cd", "ef", "gh", "ij", "kl"),
        hooks=[(lm.model.layers[1], "pre", tos.make_resid_add_hook(n_p - 1, torch.zeros(16), fired_counter=fired))],
        use_kv_cache=False,
    )
    assert fired[0] == 6
    assert np.max(np.abs(lp0 - lp_zero)) < 1e-6

    nonconst = torch.arange(16, dtype=torch.float32) * 0.5
    lp_shift = tos.score_openers(
        lm, tok, "<bos>abc", openers=("ab", "cd", "ef", "gh", "ij", "kl"),
        hooks=[(lm.model.norm, "pre", tos.make_resid_add_hook(n_p - 1, nonconst))],
        use_kv_cache=False,
    )
    assert np.max(np.abs(lp0 - lp_shift)) > 1e-3


def test_jumprelu_sae_and_selective_feature_finder():
    x = np.array([[2.0, -1.0], [0.5, 3.0]], dtype=np.float32)
    w_enc = np.eye(2, dtype=np.float32)
    b_enc = np.zeros(2, dtype=np.float32)
    thr = np.array([1.0, 1.0], dtype=np.float32)
    act = tos.encode_jumprelu_sae(x, w_enc, b_enc, thr)
    assert np.allclose(act, np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32))

    # Plant feature 0 = false_accuse specific, feature 1 = shared sorry, feature 2 = single-author only (must be rejected)
    n, d_sae = 24, 16
    authors = ["a"] * 8 + ["b"] * 8 + ["c"] * 8
    feats = {arm: np.zeros((n, d_sae), dtype=np.float32) for arm in tos.ALL_ARMS}
    feats["mollify_false_accuse"][:, 0] = 5.0
    feats["mollify_false_accuse"][:8, 2] = 9.0  # only author "a"!
    for arm in ("mollify_false_accuse", "genuine_error_polite", "sympathy", "polite_refusal"):
        feats[arm][:, 1] = 3.0
    res = tos.find_selective_sae_features(feats, authors, top_k=5)
    fa_ids = [r["feature"] for r in res["regime_specific"]["mollify_false_accuse"]]
    assert fa_ids == [0], f"Expected only cross-author feature 0, got {fa_ids}"
    sh_ids = [r["feature"] for r in res["shared_sorry"]]
    assert 1 in sh_ids

