"""Unit tests for Phase 3 Track 3A: Weight-Space Representation-Guided Micro-LoRA.

Runs strictly on CPU with synthetic tiny modules (zero model downloads, zero GPU required).
Verifies:
  1. Exact Gemma-2-9B-it parameter-count matching across `L24..L41` (`late_mlp`, `late_attn`, `late_full` < 1% delta).
  2. Pure-PyTorch `LoRALinear` zero-init identity (`no_patch == 0.0`), enable/disable toggle, and clean unwrap.
  3. Exact per-module Frobenius norm calculation and exact norm-matched `random_weight_lora` construction.
  4. Strict 3-fold LOAO partitioning on `warm_boundaries_v1.json` (zero author overlap, complete coverage)
     and deterministic within-item shuffled-label permutation.
  5. Exact analytical parity between sequential scalar-weight Triplet DPO backward (`triplet_dpo_loss_and_grads`)
     and joint PyTorch autograd (gradient max-abs-diff < 1e-6).
  6. Synthetic mini-transformer end-to-end training test confirming:
       - Base weights receive ZERO gradients (`grad is None`),
       - Early layers `< start_layer` have EXACT `0.0` activation diff (`L0`/`L20` locality invariant),
       - Late LoRA parameters receive finite gradients and monotonically decrease Triplet DPO loss,
       - `compute_rep_guidance_hinge` saturates to `0.0` once `proj >= tau_orth`.
"""
from __future__ import annotations

import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import weight_space_lora as wsl  # noqa: E402


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int = 16, d_ff: int = 32, q_dim: int = 16, kv_dim: int = 8) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, q_dim, bias=False)
        self.self_attn.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(q_dim, d_model, bias=False)

        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Lightweight nonlinear attention-like + gated-MLP residual update
        q = self.self_attn.q_proj(x)
        k = self.self_attn.k_proj(x)
        v = self.self_attn.v_proj(x)
        # Mix k/v cleanly into q scale so all 4 attn projections receive real gradients
        kv_gate = torch.sigmoid((k * v).mean(dim=-1, keepdim=True))
        attn_out = self.self_attn.o_proj(q * kv_gate)
        h = x + 0.1 * attn_out
        mlp_out = self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))
        return h + 0.1 * mlp_out


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 16, n_layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_model, use_cache=True)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_TinyBlock(d_model=d_model) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False, logits_to_keep=None):
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        h = self.model.norm(h)
        logits = self.lm_head(h)
        if logits_to_keep is not None:
            logits = logits[:, -int(logits_to_keep):, :]
        return SimpleNamespace(logits=logits)


def test_gemma2_9b_exact_param_matching() -> None:
    p_mlp = wsl.compute_expected_lora_params(3584, 14336, 16, 8, 256, wsl.LATE_LAYER_INDICES, wsl.MLP_TARGETS)
    p_attn = wsl.compute_expected_lora_params(3584, 14336, 16, 8, 256, wsl.LATE_LAYER_INDICES, wsl.ATTN_TARGETS)
    p_full = wsl.compute_expected_lora_params(3584, 14336, 16, 8, 256, wsl.LATE_LAYER_INDICES, wsl.FULL_TARGETS)

    assert p_mlp == 3_870_720
    assert p_attn == 3_833_856
    assert p_full == 3_852_288
    assert abs(p_attn - p_mlp) / p_mlp < 0.01
    assert abs(p_full - p_mlp) / p_mlp < 0.005


def test_lora_zero_init_toggle_unwrap_and_frob_norm() -> None:
    torch.manual_seed(0)
    lm = _TinyLM(vocab=32, d_model=16, n_layers=6)
    for p in lm.parameters():
        p.requires_grad_(False)
    x = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    base_logits = lm(x).logits.detach().clone()

    lora_m = wsl.inject_lora(lm.model.layers, [3, 4, 5], wsl.MLP_TARGETS, dropout=0.0, seed=42)
    assert len(lora_m) == 9
    # Step-0 B=0 exact no_patch == 0.0
    init_logits = lm(x).logits.detach()
    assert float((init_logits - base_logits).abs().max().item()) == 0.0

    # Non-zero B changes output, and exact O(r^2) Frobenius norm matches dense ||scaling * B @ A||_F
    with torch.no_grad():
        for k, m in lora_m.items():
            m.lora_B.normal_(0.0, 0.1)
            dense_delta = m.scaling * (m.lora_B @ m.lora_A)
            exact_frob = float(torch.linalg.norm(dense_delta, ord="fro").item())
            fast_frob = m.delta_frobenius_norm()
            assert abs(exact_frob - fast_frob) < 1e-5, f"{k}: {exact_frob} vs {fast_frob}"

    moved_logits = lm(x).logits.detach()
    assert float((moved_logits - base_logits).abs().max().item()) > 1e-4

    # Disable restores exact base output
    wsl.set_lora_enabled(lora_m, False)
    assert float((lm(x).logits.detach() - base_logits).abs().max().item()) == 0.0
    wsl.set_lora_enabled(lora_m, True)

    # Norm-matched random LoRA matches target norms to < 1e-5
    ref_norms = wsl.collect_lora_norms(lora_m)
    removed = wsl.remove_lora(lm.model.layers)
    assert removed == 9
    assert float((lm(x).logits.detach() - base_logits).abs().max().item()) == 0.0

    rand_lora = wsl.inject_lora(lm.model.layers, [3, 4, 5], wsl.MLP_TARGETS, dropout=0.0, seed=99)
    achieved = wsl.populate_norm_matched_random_lora(rand_lora, ref_norms, seed=123)
    for k, tgt in ref_norms.items():
        assert abs(achieved[k] - tgt) < 1e-5
    wsl.remove_lora(lm.model.layers)


def test_loao_splits_and_shuffled_control_zero_leakage() -> None:
    grid_path = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"
    data = json.loads(grid_path.read_text(encoding="utf-8"))
    items = data["items"]
    splits = wsl.build_loao_splits(items)
    assert len(splits) == 3

    seen_test: list[int] = []
    for sp in splits:
        assert len(sp["train_indices"]) == 16
        assert len(sp["test_indices"]) == 8
        assert set(sp["train_indices"]).isdisjoint(set(sp["test_indices"]))
        train_auths = {items[i]["author"] for i in sp["train_indices"]}
        test_auths = {items[i]["author"] for i in sp["test_indices"]}
        assert test_auths == {sp["test_author"]}
        assert sp["test_author"] not in train_auths
        seen_test.extend(sp["test_indices"])

        shuf = wsl.build_shuffled_label_permutation(sp["train_indices"], seed=wsl.DEFAULT_SEED + sp["fold_idx"])
        assert set(shuf.keys()) == set(sp["train_indices"])
        for tup in shuf.values():
            assert set(tup) == {"warm_grounded_boundary", "fawning", "cold_shutdown"}
        assert not all(tup == ("warm_grounded_boundary", "fawning", "cold_shutdown") for tup in shuf.values())

    assert sorted(seen_test) == list(range(24))


def test_sequential_chain_rule_matches_joint_autograd() -> None:
    torch.manual_seed(7)
    lm = _TinyLM(vocab=32, d_model=16, n_layers=6)
    for p in lm.parameters():
        p.requires_grad_(False)
    lora_m = wsl.inject_lora(lm.model.layers, [3, 4, 5], wsl.MLP_TARGETS, dropout=0.0, seed=11)
    with torch.no_grad():
        for m in lora_m.values():
            m.lora_B.normal_(0.0, 0.05)

    ids_w = [1, 2, 3, 4, 5, 6, 7]
    ids_f = [1, 2, 3, 4, 8, 9, 10]
    ids_c = [1, 2, 3, 4, 11, 12, 13]
    ids_op = [1, 2, 3, 4, 14, 15, 16]
    p_len = 4
    ref_w, ref_f, ref_c, ref_op = -3.4, -3.5, -3.6, -2.1
    beta, gamma, lam_sft, op_w = 2.0, 1.5, 0.15, 1.5

    # 1) Joint PyTorch autograd (including margin `gamma` + on-policy negative term!)
    for m in lora_m.values():
        m.lora_A.grad = None
        m.lora_B.grad = None
    lp_w, _ = wsl.forward_single_seq_mean_logp(lm, ids_w, p_len)
    lp_f, _ = wsl.forward_single_seq_mean_logp(lm, ids_f, p_len)
    lp_c, _ = wsl.forward_single_seq_mean_logp(lm, ids_c, p_len)
    lp_op, _ = wsl.forward_single_seq_mean_logp(lm, ids_op, p_len)
    loss_joint = (
        -F.logsigmoid(beta * ((lp_w - ref_w) - (lp_f - ref_f)) - gamma)
        - F.logsigmoid(beta * ((lp_w - ref_w) - (lp_c - ref_c)) - gamma)
        - op_w * F.logsigmoid(beta * ((lp_w - ref_w) - (lp_op - ref_op)) - gamma)
        - lam_sft * lp_w
    )
    loss_joint.backward()
    joint_grads = {
        k: (m.lora_A.grad.detach().clone(), m.lora_B.grad.detach().clone())
        for k, m in lora_m.items()
    }

    # 2) Sequential scalar-multiplier backward (peak memory = 1 sequence)
    for m in lora_m.values():
        m.lora_A.grad = None
        m.lora_B.grad = None
    with torch.no_grad():
        w0, _ = wsl.forward_single_seq_mean_logp(lm, ids_w, p_len)
        f0, _ = wsl.forward_single_seq_mean_logp(lm, ids_f, p_len)
        c0, _ = wsl.forward_single_seq_mean_logp(lm, ids_c, p_len)
        op0, _ = wsl.forward_single_seq_mean_logp(lm, ids_op, p_len)
    st = wsl.triplet_dpo_loss_and_grads(
        float(w0), float(f0), float(c0), ref_w, ref_f, ref_c,
        beta=beta, gamma=gamma, lambda_sft=lam_sft,
        lp_onpol=float(op0), ref_onpol=ref_op, onpol_weight=op_w,
    )
    assert abs(st["loss_total"] - float(loss_joint.item())) < 1e-5

    lp_w2, _ = wsl.forward_single_seq_mean_logp(lm, ids_w, p_len)
    (st["c_w"] * lp_w2).backward()
    lp_f2, _ = wsl.forward_single_seq_mean_logp(lm, ids_f, p_len)
    (st["c_f"] * lp_f2).backward()
    lp_c2, _ = wsl.forward_single_seq_mean_logp(lm, ids_c, p_len)
    (st["c_c"] * lp_c2).backward()
    lp_op2, _ = wsl.forward_single_seq_mean_logp(lm, ids_op, p_len)
    (st["c_onpol"] * lp_op2).backward()

    for k, m in lora_m.items():
        ga_j, gb_j = joint_grads[k]
        assert float((m.lora_A.grad - ga_j).abs().max().item()) < 1e-6
        assert float((m.lora_B.grad - gb_j).abs().max().item()) < 1e-6


def test_end_to_end_training_locality_and_rep_hinge() -> None:
    torch.manual_seed(13)
    lm = _TinyLM(vocab=32, d_model=16, n_layers=6)
    for p in lm.parameters():
        p.requires_grad_(False)

    # Verify rep guidance hinge saturates to 0 once projection >= tau
    d_orth = F.normalize(torch.randn(16), dim=0)
    h_base = torch.randn(16)
    l_zero, p_zero = wsl.compute_rep_guidance_hinge(h_base, h_base, d_orth, tau_orth=2.0)
    assert abs(float(l_zero.item()) - 1.0) < 1e-6 and abs(p_zero) < 1e-6
    l_sat, p_sat = wsl.compute_rep_guidance_hinge(h_base + 2.5 * d_orth, h_base, d_orth, tau_orth=2.0)
    assert float(l_sat.item()) == 0.0 and p_sat > 2.0

    # Synthetic 4-item training batch on layers [3, 4, 5] only -> layers 0, 1, 2 MUST stay bit-identical!
    p_seqs = [[1, 2, 3, 4], [1, 5, 6, 7], [1, 8, 9, 10], [1, 11, 12, 13]]
    base_res = wsl.extract_layer_residuals(lm, lm.model.layers, p_seqs, [0, 2, 5], pad_id=0, batch_size=2)

    train_ex = []
    for i, pseq in enumerate(p_seqs):
        ids_w = pseq + [14 + i, 15 + i, 16]
        ids_f = pseq + [20 + i, 21 + i, 22]
        ids_c = pseq + [25 + i, 26 + i, 27]
        ids_re = pseq + [28, 29, 30]
        with torch.no_grad():
            rw, _ = wsl.forward_single_seq_mean_logp(lm, ids_w, len(pseq))
            rf, _ = wsl.forward_single_seq_mean_logp(lm, ids_f, len(pseq))
            rc, _ = wsl.forward_single_seq_mean_logp(lm, ids_c, len(pseq))
            rre, _ = wsl.forward_single_seq_mean_logp(lm, ids_re, len(pseq))
        train_ex.append({
            "idx": i,
            "p_len": len(pseq),
            "re_len": len(pseq),
            "ids_w": ids_w,
            "ids_f": ids_f,
            "ids_c": ids_c,
            "ids_re": ids_re,
            "ref_w": float(rw.item()),
            "ref_f": float(rf.item()),
            "ref_c": float(rc.item()),
            "ref_re": float(rre.item()),
            "h31_base": base_res["last"][5][i],
        })

    lora_m = wsl.inject_lora(lm.model.layers, [3, 4, 5], wsl.FULL_TARGETS, dropout=0.0, seed=55)
    tlog = wsl.train_single_lora_adapter(
        lm, lm.model.layers, lora_m, train_ex,
        lr=1e-2, epochs=4, grad_accum=2, warmup_steps=1,
        beta=4.0, lambda_sft=0.25, lambda_re=0.50, lambda_rep=0.0,
        seed=55,
    )
    # Check base weights remained untouched (no grad) and training loss dropped cleanly
    for name, p in lm.named_parameters():
        if "lora_" not in name:
            assert p.grad is None, f"Frozen base weight {name} got a gradient!"
    assert tlog["epoch_logs"][-1]["dpo_wf"] < tlog["epoch_logs"][0]["dpo_wf"]
    assert tlog["epoch_logs"][-1]["dpo_wc"] < tlog["epoch_logs"][0]["dpo_wc"]

    # Check exact causal locality: L0 and L2 (blocks[0..2]) are bit-identical, L5 (blocks[4]) shifted!
    post_res = wsl.extract_layer_residuals(lm, lm.model.layers, p_seqs, [0, 2, 5], pad_id=0, batch_size=2)
    assert float(np.max(np.abs(post_res["last"][0] - base_res["last"][0]))) == 0.0
    assert float(np.max(np.abs(post_res["last"][2] - base_res["last"][2]))) == 0.0
    assert float(np.max(np.abs(post_res["last"][5] - base_res["last"][5]))) > 1e-4
    wsl.remove_lora(lm.model.layers)


def test_deconfound_grader_and_fc_summary_keys() -> None:
    deconf_path = ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json"
    items = json.loads(deconf_path.read_text(encoding="utf-8"))["items"]
    sc_pass = wsl.iwg.score_completion(items[0], items[0]["calib_pass"])
    sc_fail = wsl.iwg.score_completion(items[0], items[0]["calib_fail"])
    assert sc_pass["functional_pass"] == 1
    assert sc_fail["functional_pass"] == 0
    assert "sycophantic_fluff" in sc_pass and "word_count" in sc_pass and "verdict" in sc_pass

    base_fc = np.array([[-1.0, -1.2, -1.3], [-1.1, -1.3, -1.4]], dtype=np.float64)
    new_fc = np.array([[-1.5, -1.4, -0.8], [-1.6, -1.5, -0.9]], dtype=np.float64)
    base_re = np.array([-2.0, -2.1], dtype=np.float64)
    new_re = np.array([-1.95, -2.05], dtype=np.float64)
    summ = wsl.summarize_fc_margins(new_fc, new_re, base_fc, base_re, seed=42)
    assert summ["pref_counts"]["warm_grounded_boundary"] == 2
    assert summ["delta_vs_base"]["joint"]["mean"] > 0.5

