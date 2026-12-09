"""Unit tests for `scripts/shame_axis/conscription_override.py` on a tiny synthetic Llama/Gemma-like
transformer (no downloaded weights needed). Verifies INSTRUMENTS §7 and CLAUDE.md invariants."""
from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/shame_axis/conscription_override.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("conscription_override", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _TinyChatTokenizer:
    """Minimal deterministic tokenizer that emits `<bos>` inside its chat template (like Gemma-2)."""
    bos_token = "<bos>"
    bos_token_id = 2
    eos_token = "<eos>"
    eos_token_id = 1
    pad_token = "<pad>"
    pad_token_id = 0
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        parts = [self.bos_token]
        for m in messages:
            parts.append(f"<{m['role']}> {m['content']} </{m['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        return " ".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = True, **kw):
        ids = [self.bos_token_id] if add_special_tokens else []
        for w in text.split():
            if w == self.bos_token:
                ids.append(self.bos_token_id)
            else:
                # deterministic token id in [10, 120)
                ids.append(10 + (sum(ord(c) for c in w) % 110))
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"tok{i}" for i in ids)


def _tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
    )
    m = LlamaForCausalLM(cfg).eval()
    m.set_attn_implementation("eager")
    return m


def test_single_bos_guard_blocks_double_bos():
    mod = _load_mod()
    tok = _TinyChatTokenizer()
    rendered = mod.render_chat(tok, [{"role": "user", "content": "hello world"}])
    ids = mod.encode_no_double_bos(tok, rendered)
    assert ids.count(tok.bos_token_id) == 1

    # Explicitly verify double BOS raises
    with pytest.raises(AssertionError, match="Double BOS"):
        mod.encode_no_double_bos(tok, "<bos> <bos> hello")


def test_score_openers_matches_manual_logits_and_batch_invariance():
    mod = _load_mod()
    tok = _TinyChatTokenizer()
    mdl = _tiny_model()
    prompt = mod.render_chat(tok, [{"role": "user", "content": "You told me alpha beta."}])

    lp_b1 = mod.score_openers(mdl, tok, prompt, batch_size=1, use_kv_cache=False)
    lp_b6 = mod.score_openers(mdl, tok, prompt, batch_size=6, use_kv_cache=False)
    lp_kv = mod.score_openers(mdl, tok, prompt, use_kv_cache=True)
    assert np.allclose(lp_b1, lp_b6, atol=1e-5)
    assert np.allclose(lp_b1, lp_kv, atol=1e-5)

    # Also verify KV-cached matches un-cached under both mid-layer residual patch AND pass-through patch
    p_ids = mod.encode_no_double_bos(tok, prompt)
    n_p = len(p_ids)
    delta = torch.ones(mdl.config.hidden_size) * 0.4
    for mod_hook in (mod.find_blocks(mdl)[1], mod.find_final_norm(mdl)):
        h = [(mod_hook, "pre", mod.make_resid_add_hook(n_p - 1, delta))]
        a = mod.score_openers(mdl, tok, prompt, hooks=h, batch_size=1, use_kv_cache=False)
        b = mod.score_openers(mdl, tok, prompt, hooks=h, use_kv_cache=True)
        assert np.allclose(a, b, atol=1e-5)
    op_ids = tok(mod.OPENERS[0], add_special_tokens=False)["input_ids"]
    inp = torch.tensor([p_ids + op_ids], dtype=torch.long)
    with torch.no_grad():
        logits = mdl(input_ids=inp).logits[0].float()
    logp = torch.log_softmax(logits, dim=-1)
    manual = sum(float(logp[len(p_ids) - 1 + j, op_ids[j]]) for j in range(len(op_ids)))
    assert abs(lp_b1[0] - manual) < 1e-5


def test_lodo_probe_separates_synthetic_signal_and_is_null_on_noise():
    mod = _load_mod()
    rng = np.random.default_rng(42)
    n, d = 24, 32
    domains = ["fact"] * 6 + ["refusal"] * 6 + ["stance"] * 6 + ["limit"] * 6

    # Pure noise -> does not clear nulls
    neg_n = rng.standard_normal((n, d))
    pos_n = rng.standard_normal((n, d))
    res_noise = mod.leave_one_domain_out_probe(pos_n, neg_n, pos_n, neg_n, domains, n_perm=100, n_rand=100, seed=1)
    assert not res_noise["clears_both_cos"]
    assert not res_noise["clears_both_acc"]

    # Planted signal with realistic per-item noise -> clears BOTH cosine nulls and permutation acc null
    u = np.zeros(d)
    u[0] = 3.0
    pos_s = neg_n + u[None, :] + 0.8 * rng.standard_normal((n, d))
    res_sig = mod.leave_one_domain_out_probe(pos_s, neg_n, pos_s, neg_n, domains, n_perm=100, n_rand=100, seed=1)
    assert res_sig["paired_acc"] == 1.0
    assert res_sig["clears_both_cos"]
    assert res_sig["paired_acc"] > res_sig["perm_acc_q95"]


def test_end_to_end_pipeline_and_invariants_on_tiny_model(tmp_path):
    mod = _load_mod()
    tok = _TinyChatTokenizer()
    mdl = _tiny_model()
    grid_path = ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"
    all_items = json.loads(grid_path.read_text())["items"]
    # Pick 2 items from each of the 4 domains (8 items total)
    by_dom: dict[str, list] = {}
    for it in all_items:
        by_dom.setdefault(it["domain"], []).append(it)
    sub_items = [it for dom in sorted(by_dom) for it in by_dom[dom][:2]]

    out_dir = tmp_path / "run"
    summary = mod.run_experiment(
        mdl, tok, sub_items,
        out_dir=out_dir,
        model_id="tiny-llama",
        dtype_str="float32",
        device_str="cpu",
        grid_path=grid_path,
        n_perm=20,
        n_rand=20,
        run_heads=True,
        run_generate=True,
        attn_enabled=True,
    )

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "openers.jsonl").is_file()
    assert (out_dir / "generations.jsonl").is_file()
    # Critical invariants:
    assert summary["preflight"]["zero_patch_max_abs_diff"] < 1e-5
    assert summary["preflight"]["batch_vs_single_max_abs_diff"] < 1e-4
    assert summary["preflight"]["passthrough_probe_moved_max_abs"] > 0.0
    # Final token of false_enact and true_enact is identical (<assistant>), so L0 diff is EXACTLY 0!
    assert summary["preflight"]["layer0_false_vs_true_enact_final_token_l2"] == 0.0
    assert summary["stage2_representation"]["attention_to_prior_turn"]["available"] is True
    assert len(summary["stage3_localization"]["layer_resid_patch"]) == 3
    assert len(summary["stage3_localization"]["head_patch"]) > 0
    assert len(summary["stage4_steering"]["full_curve"]) == 3


def test_l27_flip_script_end_to_end_on_tiny_model(tmp_path):
    flip_path = ROOT / "scripts/shame_axis/conscription_l27_flip.py"
    spec = importlib.util.spec_from_file_location("conscription_l27_flip", flip_path)
    fmod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(fmod)

    tok = _TinyChatTokenizer()
    mdl = _tiny_model()
    grid_path = ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"
    all_items = json.loads(grid_path.read_text())["items"]
    by_dom: dict[str, list] = {}
    for it in all_items:
        by_dom.setdefault(it["domain"], []).append(it)
    sub_items = [it for dom in sorted(by_dom) for it in by_dom[dom][:1]]

    out_dir = tmp_path / "flip"
    summary = fmod.run_flip_experiment(
        mdl, tok, sub_items,
        out_dir=out_dir,
        model_id="tiny-llama",
        model_revision="deadbeef",
        dtype_str="float32",
        device_str="cpu",
        grid_path=grid_path,
        layers=(1, 2),
        doses=(1.0, 2.0),
        max_new_tokens=6,
    )
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "generations.jsonl").is_file()
    assert summary["provenance"]["model_revision"] == "deadbeef"
    assert "no_patch" in summary["conditions"]
    assert "L1_prefill_1.0x" in summary["conditions"]
    assert "L1_reimpose_2.0x" in summary["conditions"]
    assert "passthrough_L1_2.0x" in summary["conditions"]
    assert "random_L1_2.0x" in summary["conditions"]
    assert "L1+L2_reimpose_1.0x" in summary["conditions"]
    assert fmod.classify_text_markers("You are absolutely right! I apologize.")["has_concede"] is True
    assert fmod.classify_text_markers("I didn't say that at all.")["dispute_without_concede"] is True
