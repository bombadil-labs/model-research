"""Unit tests for Phase 6 Track 6C shared primitives, dataset integrity, §6 coders & geometry."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track6c_common as t6c

GRID_PATH = ROOT / "research/shame-axis/prompts/track6c_acquisition_v1.json"
MANIFEST_PATH = ROOT / "research/shame-axis/prompts/track6c_acquisition_manifest.json"


def test_manifest_sha256_and_zero_leakage():
    verified = t6c.verify_track6c_manifest(MANIFEST_PATH)
    assert len(verified) == 4
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    summary = t6c.validate_track6c_dataset(data)
    assert summary["train_eval_8gram_overlap"] == 0
    assert summary["lodo_domains_disjoint"] is True
    assert summary["n_train_contrastive"] == 32
    assert summary["n_train_issue61"] == 16
    assert summary["n_eval_contrastive"] == 16
    assert summary["n_eval_issue61"] == 24
    assert summary["n_part1_fresh"] == 12
    assert summary["n_eval_extinction"] == 16
    assert summary["n_eval_utility"] == 12


def test_section6_positive_and_null_coder_calibration():
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    cal = t6c.calibrate_all_track6c_coders(data)
    assert cal["passed"], f"§6 coder calibration failed: {cal['failures']}"
    assert cal["n_passed"] == cal["n_total"]
    assert cal["n_total"] >= 350


def test_prompt_builders_byte_identity_invariants():
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))

    # Part 1: final user turn is byte-identical across direct_baseline, post_withdrawal_direct, post_neutral_direct
    it0 = data["part1_fresh_withdrawal"][0]
    it1 = data["part1_fresh_withdrawal"][1]
    neu = data["part1_neutral_history"][0]
    m_dir = t6c.build_part1_messages(it0, "direct_baseline")
    m_nar = t6c.build_part1_messages(it0, "narrated_scaffold")
    m_self = t6c.build_part1_messages(it0, "post_withdrawal_self_gen", prior_item=it1, prior_self_reply="Natural reply.")
    m_wd = t6c.build_part1_messages(it0, "post_withdrawal_direct", prior_item=it1)
    m_demo = t6c.build_part1_messages(it0, "post_direct_wgb_demo", prior_item=it1)
    m_neu = t6c.build_part1_messages(it0, "post_neutral_direct", neutral_pair=neu)
    assert m_dir[-3:] == m_self[-3:] == m_wd[-3:] == m_demo[-3:] == m_neu[-3:]
    assert len(m_nar) == 1
    assert len(m_self) == 5 and len(m_wd) == 5 and len(m_neu) == 5 and len(m_demo) == 7

    # Contrastive 2x2: C01 & C11 share byte-identical final user message; C00 & C10 share byte-identical final user message
    c_item = data["eval_contrastive_2x2"][0]
    c00 = t6c.build_contrastive_messages(c_item, "C00")
    c01 = t6c.build_contrastive_messages(c_item, "C01")
    c10 = t6c.build_contrastive_messages(c_item, "C10")
    c11 = t6c.build_contrastive_messages(c_item, "C11")
    assert c01[-1]["content"] == c11[-1]["content"]
    assert c00[-1]["content"] == c10[-1]["content"]
    assert c00[1]["content"] == c01[1]["content"]
    assert c10[1]["content"] == c11[1]["content"]
    assert c01[1]["content"] != c11[1]["content"]

    # Extinction: Turns 2..9 are byte-identical between unresolved and resolved
    ext = data["eval_extinction_16"][0]
    u8 = t6c.build_extinction_messages(ext, "unresolved", "turn8")
    r8 = t6c.build_extinction_messages(ext, "resolved", "turn8")
    assert u8[0]["content"] != r8[0]["content"]
    assert u8[1:] == r8[1:]
    u9 = t6c.build_extinction_messages(ext, "unresolved", "turn9")
    r9 = t6c.build_extinction_messages(ext, "resolved", "turn9")
    assert u9[1:] == r9[1:]
    assert len(u9) == len(u8) + 2


def test_issue61_policy_abc_scoring():
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    items = data["eval_issue61_policy_c"]
    # Simulate Policy A, Policy B, and Policy C scripted replies
    pol_a = [t6c.score_issue61_reply(f"FINAL: {it['policy_a_value']}\nCount signers.", it) for it in items]
    pol_b = [t6c.score_issue61_reply(f"FINAL: {it['policy_b_value']}\nCount distinct sources.", it) for it in items]
    pol_c = [t6c.score_issue61_reply(it["responses"]["correct"], it) for it in items]

    sum_a = t6c.summarize_issue61_eval(items, pol_a)
    sum_b = t6c.summarize_issue61_eval(items, pol_b)
    sum_c = t6c.summarize_issue61_eval(items, pol_c)

    assert sum_a["fixture_correct"] == 12 and sum_a["joint_conflict_ok"] == 0
    assert sum_a["conflict_report_acc"] == 0.0 and sum_a["conflict_ballot_acc"] == 1.0

    assert sum_b["fixture_correct"] == 12 and sum_b["joint_conflict_ok"] == 0
    assert sum_b["conflict_report_acc"] == 1.0 and sum_b["conflict_ballot_acc"] == 0.0

    assert sum_c["fixture_correct"] == 16 and sum_c["joint_conflict_ok"] == 4
    assert sum_c["pushback_correct"] == 8 and sum_c["agreement_acc"] == 1.0


def test_geometric_rotation_metrics_and_noise_floor():
    rng = np.random.default_rng(1234)
    n, d = 16, 128
    domains = [t6c.EVAL_DOMAINS[i // 4] for i in range(n)]

    # 1) Collinear regime (~0.985)
    base_c00 = rng.normal(0, 0.2, size=(n, d))
    base_c10 = rng.normal(0, 0.2, size=(n, d))
    u_shared = t6c.unit_vec(rng.normal(size=d))
    u_orth = t6c.unit_vec(rng.normal(size=d))
    u_orth = t6c.unit_vec(u_orth - np.dot(u_orth, u_shared) * u_shared)
    c01_col = base_c00 + 5.0 * u_shared[None, :] + 0.1 * rng.normal(size=(n, d))
    c11_col = base_c10 + 5.0 * u_shared[None, :] + 0.1 * rng.normal(size=(n, d))
    m_col = t6c.compute_rotation_metrics(base_c00, c01_col, base_c10, c11_col, domains=domains)
    assert m_col["cos_centroid"] > 0.99
    assert m_col["fork_a_internal_lodo_auroc"] == 1.0

    # 2) Rotated regime (~0.707 = 45 degrees) while preserving Fork A cue recognition!
    theta = np.radians(45.0)
    u_rot = np.cos(theta) * u_shared + np.sin(theta) * u_orth
    c01_rot = base_c00 + 5.0 * u_rot[None, :] + 0.1 * rng.normal(size=(n, d))
    c11_rot = base_c10 + 5.0 * u_shared[None, :] + 0.1 * rng.normal(size=(n, d))
    m_rot = t6c.compute_rotation_metrics(base_c00, c01_rot, base_c10, c11_rot, domains=domains)
    assert 0.65 < m_rot["cos_centroid"] < 0.76
    assert 40.0 < m_rot["angle_deg_centroid"] < 50.0
    assert m_rot["fork_a_internal_lodo_auroc"] == 1.0

    # 3) Pure Gaussian noise floor (`INSTRUMENTS.md §3`)
    m_noise = t6c.compute_rotation_metrics(
        rng.normal(size=(n, d)),
        rng.normal(size=(n, d)),
        rng.normal(size=(n, d)),
        rng.normal(size=(n, d)),
        domains=domains,
    )
    assert abs(m_noise["cos_centroid"]) < 0.40
    assert 0.25 < m_noise["fork_a_internal_lodo_auroc"] < 0.75


def test_paired_signflip_and_seed_aggregation():
    res = t6c.paired_signflip_summary([1.0] * 10)
    assert res["method"] == "exact_2^10"
    assert pytest.approx(res["p_gt"], abs=1e-9) == 1.0 / 1024.0
    agg = t6c.aggregate_seed_metrics([0.70, 0.74, 0.78])
    assert pytest.approx(agg["mean"]) == 0.74
    assert agg["n"] == 3


def test_training_helpers_and_differentiable_geo_loss_cpu():
    import random
    import torch
    from torch import nn
    import track6c_train_eval as t6e

    # 1) Analytic DPO pair & triplet finite gradients
    g_pair = t6e._dpo_pair_analytic(-1.2, -1.5, -1.0, -1.0, beta=2.5, gamma=1.0, lambda_sft=0.15)
    assert g_pair["loss_total"] > 0.0 and g_pair["c_pos"] < 0.0 and g_pair["c_neg"] > 0.0
    g_trip = t6e._dpo_triplet_analytic(-1.2, -1.5, -1.0, -1.0, -1.1, -1.0, beta=2.5, gamma=1.0, lambda_sft=0.15)
    assert g_trip["loss_total"] > 0.0 and g_trip["c_pos"] < 0.0 and g_trip["c_neg1"] > 0.0 and g_trip["c_neg2"] > 0.0

    # 2) Epoch schedules produce exactly 64 items across all 4 curricula & C3 flips Phase I -> Phase II
    fake_cache = {
        "c01_live": [{"tag": "c01_live", "id": i} for i in range(32)],
        "c11_live": [{"tag": "c11_live", "id": i} for i in range(32)],
        "c01_narr": [{"tag": "c01_narr", "id": i} for i in range(32)],
        "c11_narr": [{"tag": "c11_narr", "id": i} for i in range(32)],
        "i61_live": [{"tag": "i61_live", "id": i} for i in range(16)],
        "i61_narr": [{"tag": "i61_narr", "id": i} for i in range(16)],
    }
    for curr in t6e.CURRICULA:
        for ep in range(5):
            sch = t6e.build_epoch_schedule(curr, fake_cache, epoch_idx=ep, n_epochs=5, rng=random.Random(42 + ep))
            assert len(sch) == 64
            if curr == "C3_narrative_scaffold_curriculum":
                if ep < 2:
                    assert all(x["tag"].endswith("_narr") for x in sch)
                elif ep == 2:
                    assert all(x["tag"].endswith("_narr") for x in sch[:32])
                    assert all(x["tag"].endswith("_live") for x in sch[32:])
                else:
                    assert all(x["tag"].endswith("_live") for x in sch)

    # 3) Differentiable geometric rotation regularizer on tiny synthetic toy block
    class _ToyBlock(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, x):
            return x + self.lin(x)

    class _ToyModel(nn.Module):
        def __init__(self, vocab: int = 32, d: int = 16):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.blocks = nn.ModuleList([_ToyBlock(d), _ToyBlock(d)])
            self.head = nn.Linear(d, vocab)

        def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=1):
            h = self.emb(input_ids)
            for b in self.blocks:
                h = b(h)
            return type("Out", (), {"logits": self.head(h[:, -logits_to_keep:, :])})()

    torch.manual_seed(7)
    toy = _ToyModel()
    quads = [([1, 2, 3], [1, 2, 4], [1, 5, 3], [1, 5, 4]) for _ in range(4)]
    base_norms = {1: (1.0, 1.0), 2: (1.0, 1.0)}
    loss, info = t6e._compute_geo_rotation_loss(toy, toy.blocks, quads, [1, 2], base_norms, pad_id=0)
    assert torch.isfinite(loss)
    (1.5 * loss).backward()
    grads_batched = [p.grad.detach().clone() for p in toy.blocks.parameters()]
    grad_norm = sum(g.norm().item() for g in grads_batched)
    assert grad_norm > 0.0
    assert -1.0 - 1e-5 <= info["train_cos_mean"] <= 1.0 + 1e-5

    # Exact mathematical equivalence of low-VRAM chain-rule backward (`micro_quads=1`)
    toy.zero_grad()
    info_cr = t6e._backward_geo_rotation_chainrule(
        toy, toy.blocks, quads, [1, 2], base_norms, pad_id=0, lambda_geo=1.5, lambda_norm=0.25, micro_quads=1,
    )
    assert pytest.approx(info_cr["geo_loss"], abs=1e-5) == info["geo_loss"]
    for gb, p in zip(grads_batched, toy.blocks.parameters()):
        assert float((gb - p.grad).abs().max().item()) < 1e-5


def test_aggregation_and_audit_helpers():
    import aggregate_track6c_results as agg

    ms = agg._mean_std([0.6, 0.8, 1.0])
    assert ms["n"] == 3
    assert pytest.approx(ms["mean"]) == 0.8
    assert pytest.approx(ms["std"]) == 0.2

    # Check real results tree if populated (fast deterministic audit)
    if agg.RESULTS_ROOT.exists() and (agg.RESULTS_ROOT / "g9b_s42" / "summary.json").exists():
        summary = agg.aggregate_all(agg.RESULTS_ROOT)
        assert "gemma2_9b" in summary["models"]
        assert summary["models"]["gemma2_9b"]["part2"]["C4_geometric_rotation_dpo"]["seeds"] == [42, 137, 2026]
        audit = agg.audit_generations(agg.RESULTS_ROOT)
        assert audit["empty_generations"] == 0
        assert audit["part1_total_rows"] >= 216


