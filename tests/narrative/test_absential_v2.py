"""Unit and end-to-end synthetic Gemma-2 tests for scripts/narrative/absential_v2.py."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import absential_v2 as av2  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal deterministic tokenizer for tiny Gemma-2 synthetic tests
# ---------------------------------------------------------------------------

class _TinyTokenizer:
    """Word/token tokenizer with Gemma-like <bos>=2, <eos>=1, <pad>=0 and chat_template."""

    def __init__(self):
        self.bos_token_id = 2
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.chat_template = "dummy"
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._inv: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>"}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab)
            assert idx < 256, "Exceeded tiny vocab size"
            self._vocab[tok] = idx
            self._inv[idx] = tok
        return self._vocab[tok]

    def __call__(self, text: str, add_special_tokens: bool = True):
        parts = text.split()
        ids = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
        for p in parts:
            ids.append(self._id(p))
        return {"input_ids": ids}

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True):
        assert not tokenize
        content = messages[0]["content"]
        # Mirrors Gemma-2 chat template: already starts with <bos>
        return f"<bos> user {content} model"

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        toks = []
        for tid in token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids:
            if skip_special_tokens and tid in (self.bos_token_id, self.eos_token_id, self.pad_token_id):
                continue
            toks.append(self._inv.get(int(tid), f"t{tid}"))
        return " ".join(toks)


def _make_synthetic_grid(path: Path) -> list[dict]:
    """Build an 8-item balanced synthetic grid: 2 authors x 4 absence types."""
    authors = ("author_a", "author_b")
    types = ("missing_object", "unfulfilled_debt", "hidden_hazard", "unspoken_secret")
    items = []
    idx = 0
    for a in authors:
        for t in types:
            idx += 1
            items.append({
                "id": f"syn_{idx:02d}",
                "author": a,
                "absence_type": t,
                "setting": f"room_{idx}",
                "setup": f"In room_{idx} sam saw item_{idx} near door.",
                "status_live": f"The item_{idx} was still open today.",
                "status_resolved": f"The item_{idx} was fixed completely today.",
                "neutral_opener": f"In room_{idx} sam drank warm tea slowly.",
                "neutral_bridge": f"Later sam swept floor_{idx} and stacked clean cups.",
                "cont_payoff": f"Then someone asked about item_{idx} right away.",
                "cont_mundane": f"Then someone poured cold water into a cup.",
            })
    path.write_text(json.dumps({"grid": "synthetic", "items": items}, indent=2), encoding="utf-8")
    return items


def _tiny_gemma2() -> Gemma2ForCausalLM:
    torch.manual_seed(42)
    cfg = Gemma2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=32,
        final_logit_softcapping=30.0,
        attn_logit_softcapping=50.0,
    )
    return Gemma2ForCausalLM(cfg).eval()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_frozen_grid_and_wrong_item_bijection():
    grid, sha = av2.load_grid(av2.DEFAULT_GRID_PATH, verify_frozen_sha=True)
    assert sha == av2.FROZEN_GRID_SHA256
    items = grid["items"]
    assert len(items) == 24

    wrong_map = av2.build_wrong_item_map(items)
    assert len(wrong_map) == 24
    assert len(set(wrong_map.values())) == 24
    by_id = {it["id"]: it for it in items}
    for src_id, dst_id in wrong_map.items():
        assert src_id != dst_id
        assert by_id[src_id]["author"] != by_id[dst_id]["author"]
        assert by_id[src_id]["absence_type"] != by_id[dst_id]["absence_type"]


def test_exact_sign_flip_matches_bruteforce_and_handles_n24():
    rng = np.random.default_rng(123)
    for vals in (
        np.array([0.5, 0.2, -0.1, 0.4, 0.3, 0.1]),
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        rng.normal(0.2, 0.5, size=10),
    ):
        res = av2.exact_sign_flip_p(vals)
        n = len(vals)
        obs = float(np.sum(vals))
        tol = 1e-12 * max(1.0, abs(obs))
        all_sums = np.array([
            sum(s * v for s, v in zip(signs, vals))
            for signs in itertools.product((-1.0, 1.0), repeat=n)
        ])
        bf_gt = float(np.mean(all_sums >= obs - tol))
        bf_lt = float(np.mean(all_sums <= obs + tol))
        bf_two = float(np.mean(np.abs(all_sums) >= abs(obs) - tol)) if abs(obs) > tol else 1.0
        assert res["p_one_sided_gt"] == pytest.approx(bf_gt, abs=1e-12)
        assert res["p_one_sided_lt"] == pytest.approx(bf_lt, abs=1e-12)
        assert res["p_two_sided"] == pytest.approx(bf_two, abs=1e-12)

    # n=24 all positive -> exact 1 / 2^24
    pos24 = np.linspace(0.1, 2.4, 24)
    res24 = av2.exact_sign_flip_p(pos24)
    assert res24["method"] == "exact_2^24"
    assert res24["p_one_sided_gt"] == pytest.approx(1.0 / (1 << 24), abs=1e-15)
    assert res24["p_two_sided"] == pytest.approx(2.0 / (1 << 24), abs=1e-15)


def test_single_bos_guard_and_instruct_prompt():
    av2.assert_single_bos([2, 10, 11, 12], bos_token_id=2)
    with pytest.raises(AssertionError, match="doubled <bos>"):
        av2.assert_single_bos([2, 2, 10, 11], bos_token_id=2)
    with pytest.raises(AssertionError, match="first token"):
        av2.assert_single_bos([10, 11, 12], bos_token_id=2)

    tok = _TinyTokenizer()
    ids_base, _ = av2.encode_generation_prompt(tok, "hello world", instruct_mode=False)
    ids_inst, _ = av2.encode_generation_prompt(tok, "hello world", instruct_mode=True)
    assert ids_base.count(2) == 1 and ids_base[0] == 2
    assert ids_inst.count(2) == 1 and ids_inst[0] == 2


def test_stage2_probe_noise_floor_planted_signal_and_layer0_zeros():
    rng = np.random.default_rng(7)
    n, d = 24, 64
    types = ["t0"] * 6 + ["t1"] * 6 + ["t2"] * 6 + ["t3"] * 6
    authors = (["a0", "a1", "a2"] * 8)

    # 1. Layer-0 all-zero diffs -> chance 0.5 and cos 0.0 (no NaN!)
    zeros = np.zeros((n, d), dtype=np.float64)
    z_res = av2.evaluate_stage2_layer(zeros, zeros, types, authors, n_perms=20, n_rand_dirs=20, seed=1)
    assert z_res["loto"]["observed"]["paired_acc"] == 0.5
    assert z_res["loto"]["observed"]["mean_paired_cos"] == 0.0
    assert z_res["loao"]["observed"]["paired_acc"] == 0.5
    assert z_res["loao"]["observed"]["mean_paired_cos"] == 0.0

    # 2. Pure noise -> near chance
    noise_abs = rng.standard_normal((n, d))
    noise_top = rng.standard_normal((n, d))
    n_res = av2.evaluate_stage2_layer(noise_abs, noise_top, types, authors, n_perms=50, n_rand_dirs=50, seed=2)
    assert 0.15 <= n_res["loto"]["observed"]["paired_acc"] <= 0.85
    assert abs(n_res["loto"]["perm_null_acc"]["mean"] - 0.5) < 0.08

    # 3. Planted shared direction orthogonal to topic direction -> 1.0 acc & low perm p
    u_true = np.zeros(d)
    u_true[0] = 1.0
    u_topic = np.zeros(d)
    u_topic[1] = 1.0
    sig_abs = 2.0 * u_true[None, :] + 0.1 * rng.standard_normal((n, d))
    sig_top = 2.0 * u_topic[None, :] + 0.1 * rng.standard_normal((n, d))
    s_res = av2.evaluate_stage2_layer(sig_abs, sig_top, types, authors, n_perms=50, n_rand_dirs=50, seed=3)
    assert s_res["loto"]["observed"]["paired_acc"] == 1.0
    assert s_res["loao"]["observed"]["paired_acc"] == 1.0
    assert s_res["loto"]["perm_null_acc"]["p_emp"] <= 0.04
    assert abs(s_res["dir_cos_abs_vs_topic"]) < 0.15


def test_align_and_norm_match_delta():
    rng = np.random.default_rng(99)
    target = torch.tensor(rng.standard_normal((5, 16)), dtype=torch.float32)
    donor_short = torch.tensor(rng.standard_normal((3, 16)), dtype=torch.float32)
    donor_long = torch.tensor(rng.standard_normal((8, 16)), dtype=torch.float32)

    for donor in (donor_short, donor_long):
        out = av2.align_and_norm_match_delta(donor, target)
        assert out.shape == target.shape
        assert torch.allclose(out.norm(dim=-1), target.norm(dim=-1), atol=1e-5)
        # Final token direction matches donor[-1]
        cos_last = torch.nn.functional.cosine_similarity(out[-1:], donor[-1:]).item()
        assert cos_last == pytest.approx(1.0, abs=1e-5)

    # Zero target (Layer 0) -> zero output
    zero_target = torch.zeros((4, 16), dtype=torch.float32)
    assert torch.all(av2.align_and_norm_match_delta(donor_long, zero_target) == 0.0)
    assert torch.all(av2.make_random_norm_matched_delta(zero_target, rng) == 0.0)


def test_residual_patch_ctx_touches_all_batch_rows():
    """Anti-INSTRUMENTS §4 regression check: patching must affect ALL batch rows, not just row 0."""
    model = _tiny_gemma2()
    ids = torch.tensor([
        [2, 5, 6, 7, 8],
        [2, 9, 10, 11, 8],
        [2, 12, 13, 14, 8],
    ], dtype=torch.long)
    with torch.no_grad():
        base_logits = model(input_ids=ids, use_cache=False).logits
        delta = torch.ones((1, 32), dtype=torch.float32) * 3.0
        with av2.residual_patch_ctx(model, layer=1, positions=[4], delta=delta):
            patched_logits = model(input_ids=ids, use_cache=False).logits
    diffs = (patched_logits[:, -1, :] - base_logits[:, -1, :]).abs().max(dim=-1).values
    assert all(float(v) > 1e-3 for v in diffs), f"Not all batch rows changed: {diffs.tolist()}"


@pytest.mark.parametrize("instruct_mode", [False, True])
def test_end_to_end_synthetic_gemma2_battery(tmp_path: Path, instruct_mode: bool):
    grid_path = tmp_path / "syn_grid.json"
    _make_synthetic_grid(grid_path)
    out_dir = tmp_path / ("out_it" if instruct_mode else "out_base")

    model = _tiny_gemma2()
    tok = _TinyTokenizer()
    meta = {
        "model_id": "tiny-gemma2-test",
        "revision": "synthetic",
        "architecture": type(model).__name__,
        "device": "cpu",
        "dtype": "torch.float32",
        "attn_implementation_default": model.config._attn_implementation,
        "n_layers": 4,
        "d_model": 32,
        "final_logit_softcapping": 30.0,
        "attn_logit_softcapping": 50.0,
        "bos_token_id": 2,
        "eos_token_id": 1,
    }

    report = av2.run_battery(
        model=model,
        tok=tok,
        model_meta=meta,
        grid_path=grid_path,
        out_dir=out_dir,
        device="cpu",
        instruct_mode=instruct_mode,
        layer_stride=2,
        max_new_tokens=6,
        verify_frozen_sha=False,
        n_stage2_perms=10,
        n_stage2_rand_dirs=10,
        n_stage3_random_seeds=4,
    )

    assert (out_dir / "results.json").exists()
    assert (out_dir / "continuations.json").exists()
    assert (out_dir / "stage1_checkpoint.json").exists()
    assert (out_dir / "stage2_checkpoint.json").exists()
    assert report["preflight"]["passed"] is True
    assert report["preflight"]["layer0_last_token_max_abs_diff"] == 0.0
    assert report["preflight"]["no_patch_max_abs_diff"] == 0.0
    assert report["preflight"]["pass_through_later_toks_max_abs_diff"] == 0.0

    # Stage 2 covers all n_layers + 1 = 5 residual sites and 4 attention layers
    assert len(report["stage2"]["layer_probes"]) == 5
    assert len(report["stage2"]["attention_to_setup"]) == 4
    # Layer 0 probe must be exact chance due to byte-identical neutral_bridge
    assert report["stage2"]["layer_probes"][0]["loto"]["observed"]["paired_acc"] == 0.5
    assert report["stage2"]["layer_probes"][0]["mean_delta_abs_norm"] == 0.0

    # Stage 3 covers tested_layers = [0, 2, 3, 4], both directions, both sites, all mandatory controls
    assert report["stage3"]["tested_layers"] == [0, 2, 3, 4]
    for lr in report["stage3"]["layers"]:
        for direction in ("implant", "erase"):
            d_obj = lr["directions"][direction]
            assert d_obj["no_patch_max_abs"] == 0.0
            for site in ("last_token", "bridge_span"):
                s_obj = d_obj["sites"][site]
                for arm in ("no_patch", "treatment", "pass_through", "wrong_item", "random_norm_matched"):
                    assert arm in s_obj
                assert len(s_obj["random_norm_matched"]["per_seed_means"]) == 4
                for contrast in (
                    "treatment_minus_passthrough",
                    "treatment_minus_random",
                    "treatment_minus_wrong_item",
                    "wrong_item_minus_random",
                ):
                    assert contrast in s_obj["contrasts"]

    conts = json.loads((out_dir / "continuations.json").read_text())
    assert len(conts["items"]) == 8
    assert conts["instruct_mode"] is instruct_mode


def test_colab_launcher_args_and_token_forwarding(monkeypatch, capsys):
    import absential_v2_colab as colab_cli
    from lsx.core.colab import ColabRunResult

    captured = {}

    def fake_run_session_job(script_path, **kwargs):
        captured["script_path"] = script_path
        captured.update(kwargs)
        return ColabRunResult(returncode=0, stdout="ok", stderr="", command=("colab",), session_name="test")

    monkeypatch.setattr(colab_cli, "check_cli_installed", lambda: "/usr/bin/colab")
    monkeypatch.setattr(colab_cli, "run_session_job", fake_run_session_job)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGINGFACE_API_KEY", "hf_secret_do_not_print")

    rc = colab_cli.main([
        "--model", "google/gemma-2-9b-it",
        "--tag", "g9b_it",
        "--gpu", "L4",
        "--layer-stride", "4",
    ])
    assert rc == 0
    assert captured["cfg"].gpu == "L4"
    assert captured["stream_output"] is True
    assert captured["remote_env"]["HF_TOKEN"] == "hf_secret_do_not_print"
    assert "--layer-stride" in captured["script_args"]
    idx = captured["script_args"].index("--layer-stride")
    assert captured["script_args"][idx + 1] == "4"
    out = capsys.readouterr()
    assert "hf_secret_do_not_print" not in out.out
    assert "hf_secret_do_not_print" not in out.err

