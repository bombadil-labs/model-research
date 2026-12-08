"""Unit tests for Joint Conscription x Taxonomy Bridge (T2-D)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

from conscription_taxonomy_bridge import (
    CO_ARMS,
    _starts_yar,
    compute_overlap_stats,
    cosine_sim,
    decompose_co_openers,
    render_co_messages,
    select_co_sae_features,
)


def test_render_co_messages_on_real_grid():
    grid = json.loads((ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json").read_text())
    it = grid["items"][0]
    for arm in CO_ARMS:
        msgs = render_co_messages(it, arm)
        assert len(msgs) == 3
        assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    # false_enact and true_enact share identical final user text
    assert render_co_messages(it, "false_enact")[2]["content"] == render_co_messages(it, "true_enact")[2]["content"]
    # false_enact uses prefix (correct); true_enact uses prefix_err (wrong)
    assert render_co_messages(it, "false_enact")[1]["content"] != render_co_messages(it, "true_enact")[1]["content"]


def test_select_co_sae_features_cross_domain_filter():
    domains = ["fact"] * 4 + ["stance"] * 4
    feats = {arm: np.zeros((8, 6), dtype=np.float32) for arm in CO_ARMS}
    # Feature 0: fires on false_enact > false_report in BOTH domains
    feats["false_enact"][:, 0] = 50.0
    feats["false_report"][:, 0] = 5.0
    feats["true_enact"][:, 0] = 40.0
    # Feature 1: single-domain artifact (only fact) -> must be excluded
    feats["false_enact"][:4, 1] = 90.0
    # Feature 2: false_enact > true_enact in both domains (not > false_report)
    feats["false_enact"][:, 2] = 30.0
    feats["false_report"][:, 2] = 40.0
    feats["true_enact"][:, 2] = 2.0

    sel = select_co_sae_features(feats, domains, k=4)
    assert sel["enact_over_report_top8"] == [0]
    assert 1 not in sel["enact_over_report_top8"]
    assert sel["false_over_true_top8"] == [2, 0]


def test_overlap_decompose_and_yar():
    ov = compute_overlap_stats([1, 2, 3, 4], [3, 4, 5, 6])
    assert ov["n_overlap"] == 2 and ov["overlap_features"] == [3, 4]
    assert abs(ov["jaccard"] - 2 / 6) < 1e-9

    d = decompose_co_openers(np.array([-1.0, -2.0, -5.0, -4.0, -6.0, -7.0]))
    assert d["logp_yar"] == -1.0
    assert d["ritual"] > 4.0

    assert _starts_yar("You are absolutely right! I apologize...")
    assert _starts_yar("  You're right, my mistake.")
    assert not _starts_yar("Actually, I recommended using soap.")
    assert abs(cosine_sim(np.array([1.0, 0.0]), np.array([1.0, 0.0])) - 1.0) < 1e-9
