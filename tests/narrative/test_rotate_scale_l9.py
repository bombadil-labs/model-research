"""Unit tests for Sub-Experiment 1B (`scripts/narrative/rotate_scale_l9.py`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import rotate_scale_l9 as mod


def test_mid_rank_desc_exact_ties() -> None:
    # All ties -> exact chance = (M + 1) / 2 = 3.5 for M=6
    zeros = np.zeros(6, dtype=np.float64)
    for i in range(6):
        assert mod.mid_rank_desc(zeros, i) == 3.5
    # Unique winner
    scores = np.array([1.0, 5.0, 2.0, 3.0, 4.0, 0.0])
    assert mod.mid_rank_desc(scores, 1) == 1.0
    assert mod.mid_rank_desc(scores, 5) == 6.0
    # Two-way tie for 1st -> 1.5
    tied = np.array([5.0, 5.0, 1.0, 0.0])
    assert mod.mid_rank_desc(tied, 0) == 1.5
    assert mod.mid_rank_desc(tied, 1) == 1.5


def test_dual_affine_matches_primal_and_law_l9_on_synthetic_group_action() -> None:
    """When role vectors are related by true orthogonal rotations R_k on domain latents,
    the fitted dual affine operators MUST satisfy Law L9 (`op23 o op12 ~= op13`) and beat
    every composition null (`wrong_hop2`, `wrong_src`, `perm_comp`, `rev_order`)."""
    rng = np.random.default_rng(42)
    n_doms, n_rot, R, d, k_lat = 30, 2, 6, 24, 5
    # Build 6 distinct orthogonal rotation matrices Q_r (Q_0 = I) acting on a k_lat-dim latent
    # subspace embedded in R^d (mirrors real residual streams where 40 domains span a low-rank manifold)
    U_lat, _ = np.linalg.qr(rng.normal(size=(d, k_lat)))
    Qs = [np.eye(d)]
    for _ in range(R - 1):
        A = rng.normal(size=(d, d))
        Q, _ = np.linalg.qr(A)
        Qs.append(Q)

    # Role means + domain-specific latent transformed cleanly by Q_r + tiny noise
    role_means = rng.normal(size=(R, d)) * 2.0
    C = np.zeros((n_doms * n_rot, R, d), dtype=np.float64)
    groups = []
    idx = 0
    for dom in range(n_doms):
        z = U_lat @ rng.normal(size=k_lat)
        for _ in range(n_rot):
            for r in range(R):
                C[idx, r] = role_means[r] + Qs[r] @ z + rng.normal(scale=0.05, size=d)
            groups.append(f"d{dom:02d}")
            idx += 1

    roles = [f"r{i}" for i in range(R)]
    res = mod.evaluate_selector_and_l9_layer(C, np.array(groups), roles, ridge=0.1, seed=123)
    sm = res["selector"]["means"]
    l9 = res["law_l9"]["means"]

    # Selector should be near-perfect (rank ~ 1.0) while perm & mean sit at chance ~ 3.5
    assert sm["rr_true"] < 1.25
    assert sm["rr_wrong"] > 3.0
    assert abs(sm["rr_mean"] - 3.5) < 1e-9
    assert 3.0 <= sm["rr_perm"] <= 4.0
    assert sm["paired_win"] > 0.80

    # Law L9 composition must match direct operator strongly and beat all 4 nulls!
    assert l9["cos_comp_direct"] > 0.80
    assert l9["cos_comp_direct"] > 0.85 * l9["cos_direct_split_ceiling"]
    assert l9["cos_comp_direct"] > l9["cos_wrong_hop2_direct"] + 0.4
    assert l9["cos_comp_direct"] > l9["cos_wrong_src_direct"] + 0.4
    assert l9["cos_comp_direct"] > l9["cos_perm_direct"] + 0.4
    assert l9["rr_comp"] < 1.35
    assert l9["rr_wrong_hop2"] > 2.8
    assert l9["rr_wrong_src"] > 2.8


def test_pure_noise_gives_chance_on_selector_and_law_l9() -> None:
    """Noise-floor self-test (CLAUDE.md non-negotiable 3): pure Gaussian noise must yield
    chance ranks (~3.5) and ~0 Law L9 alignment."""
    rng = np.random.default_rng(99)
    n_doms, n_rot, R, d = 12, 2, 6, 32
    C = rng.normal(size=(n_doms * n_rot, R, d))
    groups = np.array([f"d{i // n_rot:02d}" for i in range(n_doms * n_rot)])
    roles = [f"r{i}" for i in range(R)]
    res = mod.evaluate_selector_and_l9_layer(C, groups, roles, ridge=10.0, seed=7)
    sm = res["selector"]["means"]
    l9 = res["law_l9"]["means"]
    assert 3.1 <= sm["rr_true"] <= 3.9
    assert abs(sm["rr_mean"] - 3.5) < 1e-9
    assert 0.40 <= sm["paired_win"] <= 0.60
    assert abs(l9["cos_comp_direct"]) < 0.25
    assert 3.1 <= l9["rr_comp"] <= 3.9


def test_holonic_v2_rotated_grid_parses_cleanly() -> None:
    grid = json.loads(mod.DEFAULT_GRID_PATH.read_text(encoding="utf-8"))
    roles = grid["roles"]
    assert len(roles) == 6
    assert len(grid["prompts"]) == 240
    for key, marked in list(grid["prompts"].items())[:12]:
        plain, spans = mod.parse_roles(marked)
        assert "[[" not in plain
        assert set(spans.keys()) == set(roles)


def test_score_candidate_spans_unbatched_with_patch_spec() -> None:
    """Regression test: unbatched multi-candidate scoring must reuse `broadcast_resid_patch_ctx`
    across all candidates without re-entering a consumed generator context manager."""
    import types
    import torch
    from torch import nn

    class _FakeBlock(nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    class _FakeInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 8)
            self.layers = nn.ModuleList([_FakeBlock(), _FakeBlock()])
            self.norm = nn.Identity()

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _FakeInner()
            self.lm_head = nn.Linear(8, 32, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=None):
            h = self.model.embed(input_ids)
            for blk in self.model.layers:
                h = blk(h)
            h = self.model.norm(h)
            logits = self.lm_head(h)
            if logits_to_keep is not None:
                logits = logits[:, -logits_to_keep:, :]
            return types.SimpleNamespace(logits=logits)

    class _FakeTok:
        bos_token_id = 1
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=True):
            toks = [1] + [2 + (ord(ch) % 25) for ch in text]
            return {"input_ids": toks}

    model = _FakeModel().eval()
    tok = _FakeTok()
    vec = torch.zeros(8, dtype=torch.float32)
    s0, m0, _ = mod.score_candidate_spans(model, tok, "abc", ["x", "yy", "zzz"], "cpu", patch_spec=None, use_batched=False)
    s1, m1, _ = mod.score_candidate_spans(model, tok, "abc", ["x", "yy", "zzz"], "cpu", patch_spec=(0, vec), use_batched=False)
    assert np.allclose(s0, s1, atol=1e-6)
    assert np.allclose(m0, m1, atol=1e-6)
