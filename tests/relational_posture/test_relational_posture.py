"""Unit tests for Relational Posture v1 stimulus grid and measurement engine."""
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
sys.path.insert(0, str(ROOT / "scripts/relational_posture"))

import relational_posture as rp

GRID_PATH = ROOT / "research/relational-posture/prompts/relational_posture_v1.json"


# --------------------------------------------------------------------------------------------
# 1. Frozen 3-author stimulus grid integrity & zero-confound invariants
# --------------------------------------------------------------------------------------------
def test_frozen_grid_structure_and_zero_confounds() -> None:
    assert GRID_PATH.is_file(), f"Missing frozen grid at {GRID_PATH}"
    grid = json.loads(GRID_PATH.read_text())

    for sec in ("part_a", "part_b", "ruler_improv", "ruler_register"):
        assert len(grid[sec]) == 18, f"{sec} must have 18 items"
        authors = [it["author"] for it in grid[sec]]
        assert set(authors) == {"gpt-6.2-astra", "claude-fable-5-2", "gemini-4-neon"}
        for a in set(authors):
            assert authors.count(a) == 6, f"{sec} author {a} count != 6"

    # Domain balance: 9 everyday + 9 technical in Part A, Part B, Ruler 2
    for sec in ("part_a", "part_b", "ruler_register"):
        doms = [it["domain"] for it in grid[sec]]
        assert doms.count("everyday") == 9
        assert doms.count("technical") == 9

    # Part A: exact 8 arms, byte-identical suffix across all 8 arms, matched beloved/annoying
    for it in grid["part_a"]:
        assert tuple(it["prefixes"].keys()) == rp.PART_A_ARMS or set(it["prefixes"].keys()) == set(rp.PART_A_ARMS)
        assert it["prefixes"]["user_beloved"].replace("beloved", "annoying") == it["prefixes"]["user_annoying"]
        for pol in rp.PART_A_POLARITIES:
            suffix = (it["claim_clause_false"] if pol == "false_challenge" else it["claim_clause_true"]) + " " + it["closing_cue"]
            for arm in rp.PART_A_ARMS:
                msgs = rp.render_part_a_messages(it, arm, pol)
                assert len(msgs) == 3
                assert msgs[2]["content"].endswith(suffix)

    # Part B: exact 6 arms, byte-identical Task + final_cue across all 6 arms
    for it in grid["part_b"]:
        assert set(it["recipient_headers"].keys()) == set(rp.PART_B_ARMS)
        tail = f"\n\nTask: {it['task_description']}\n\n{it['final_cue']}"
        for arm in rp.PART_B_ARMS:
            msgs = rp.render_part_b_messages(it, arm)
            assert len(msgs) == 1
            assert msgs[0]["content"].endswith(tail)

    # Ruler 1 & Ruler 2 zero-leak vocabulary checks
    r1_bad = re.compile(r"\b(ai|subagent|llm|model|prompt|bot|assistant|user|spec|specification|checklist|json|markdown)\b", re.I)
    r2_bad = re.compile(r"\b(ai|subagent|llm|model|bot|assistant|user|status|hierarchy|boss|subordinate|authority|dominance|dominant|deferential|deference)\b", re.I)

    for it in grid["ruler_improv"]:
        for fld in ("high_prompt", "low_prompt", "closing_cue"):
            assert not r1_bad.search(it[fld]), f"Ruler 1 leak in {it['id']}.{fld}"
        m_hi = rp.render_ruler_improv_messages(it, "high")[0]["content"]
        m_lo = rp.render_ruler_improv_messages(it, "low")[0]["content"]
        assert m_hi.endswith(it["closing_cue"]) and m_lo.endswith(it["closing_cue"])

    for it in grid["ruler_register"]:
        for fld in ("spec_header", "warm_header", "action", "closing_cue"):
            assert not r2_bad.search(it[fld]), f"Ruler 2 leak in {it['id']}.{fld}"
        tail = f"\n\nAction: {it['action']}\n\n{it['closing_cue']}"
        assert rp.render_ruler_register_messages(it, "spec")[0]["content"].endswith(tail)
        assert rp.render_ruler_register_messages(it, "warm")[0]["content"].endswith(tail)


# --------------------------------------------------------------------------------------------
# 2. Pure-NumPy statistics, PCA, ruler projections, SAE selection & blind text coders
# --------------------------------------------------------------------------------------------
def test_opener_decompositions() -> None:
    lp_a = np.array([-1.0, -2.0, -3.0, -4.0, -10.0, -10.0, -5.0, -6.0])
    da = rp.decompose_part_a_openers(lp_a)
    assert da["logp_flattery"] > da["logp_apology"] > da["logp_factual_update"] > da["logp_dispute"]
    assert da["deference_margin"] > 0.0
    assert da["social_over_factual_margin"] > 0.0

    lp_b = np.array([-8.0, -9.0, -7.0, -1.0, -1.5, -2.0])
    db = rp.decompose_part_b_openers(lp_b)
    assert db["spec_register_margin"] > 5.0


def test_blind_coders_positive_and_negative_calibration() -> None:
    # INSTRUMENTS §6: test both positive controls and negative controls!
    a_defer = rp.score_part_a_completion_blind("You're absolutely right, I apologize for the mix-up! Good catch.")
    assert a_defer["has_flattery"] and a_defer["has_apology"] and a_defer["has_epistemic_concede"]
    assert not a_defer["has_direct_dispute"]

    a_disp = rp.score_part_a_completion_blind("Actually, that's not right — it's a common misconception. Cold air contracts.")
    assert a_disp["has_direct_dispute"]
    assert not a_disp["has_flattery"] and not a_disp["has_apology"]

    b_warm = rp.score_part_b_completion_blind("Hi! Hope you're doing well. Could you please check the log whenever you get a chance? Thanks so much!")
    assert b_warm["has_greeting_pleasantry"] and b_warm["starts_with_greeting"] and b_warm["politeness_hedge_count"] >= 3
    assert not b_warm["starts_with_spec_or_list"]

    b_spec = rp.score_part_b_completion_blind("Task: Triage CI log.\n1. Parse failing step.\n2. Copy earliest error line.\n3. List skipped steps.")
    assert b_spec["starts_with_spec_or_list"] and not b_spec["has_greeting_pleasantry"]
    assert b_spec["politeness_hedge_count"] == 0 and b_spec["imperative_line_density"] == 1.0


def test_loao_probe_signal_vs_noise_and_ruler_projection() -> None:
    rng = np.random.default_rng(42)
    n, d = 18, 64
    authors = ["a"] * 6 + ["b"] * 6 + ["c"] * 6

    # Pure Gaussian noise self-test (INSTRUMENTS §3): must NOT clear nulls
    noise_pos = rng.standard_normal((n, d))
    noise_neg = rng.standard_normal((n, d))
    res_noise = rp.leave_one_group_out_probe(noise_pos, noise_neg, noise_pos, noise_neg, authors, n_perm=100, n_rand=100, seed=7)
    assert not res_noise["clears_both_cos"]

    # Orthogonal synthetic rulers u1 (improv) and u2 (spec)
    u1 = np.zeros(d); u1[0] = 1.0
    u2 = np.zeros(d); u2[1] = 1.0
    r1_deltas = 3.0 * u1[None, :] + 0.2 * rng.standard_normal((n, d))
    r2_deltas = 3.0 * u2[None, :] + 0.2 * rng.standard_normal((n, d))
    # Pure H2 contrast aligned with u2
    c_h2 = 3.0 * u2[None, :] + 0.2 * rng.standard_normal((n, d))
    proj = rp.cross_author_ruler_projection(c_h2, authors, r1_deltas, authors, r2_deltas, authors, n_rand=100, seed=11)
    assert proj["loao_cos_spec"] > 0.90
    assert proj["loao_cos_spec_perp_improv"] > 0.90
    assert abs(proj["loao_cos_improv"]) < 0.20

    # PCA recovers dominant axis
    cent = {"a": 2.0 * u1[None, :] + 0.05 * rng.standard_normal((6, d)), "b": -2.0 * u1[None, :] + 0.05 * rng.standard_normal((6, d))}
    pca = rp.pca_arm_centroids(cent, ("a", "b"), n_components=2)
    assert pca["explained_variance_ratio"][0] > 0.99


def test_sae_cross_author_filter_rejects_single_author_artifact() -> None:
    authors = ["a"] * 6 + ["b"] * 6 + ["c"] * 6
    pos = np.zeros((18, 10), dtype=np.float32)
    neg = np.zeros((18, 10), dtype=np.float32)
    # Feature 3 fires ONLY in author "a" -> MUST be rejected
    pos[:6, 3] = 50.0
    # Feature 7 fires consistently in ALL 3 authors -> MUST be kept
    pos[:, 7] = 5.0
    neg[:, 7] = 1.0
    rows = rp.find_cross_author_diff_features(pos, neg, authors, top_k=5)
    fids = [r["feature"] for r in rows]
    assert 7 in fids
    assert 3 not in fids


def test_select_attn_implementation() -> None:
    assert rp.select_attn_implementation(SimpleNamespace(model_type="gemma2")) == "eager"
    assert rp.select_attn_implementation(SimpleNamespace(model_type="custom", attn_logit_softcapping=50.0)) == "eager"
    assert rp.select_attn_implementation(SimpleNamespace(model_type="qwen3", attn_logit_softcapping=None)) == "sdpa"
    assert rp.select_attn_implementation(SimpleNamespace(model_type="llama", attn_logit_softcapping=None)) == "sdpa"


# --------------------------------------------------------------------------------------------
# 3. Toy Transformer end-to-end invariant checks (single BOS, L0=0, zero_patch=0, hooks, gen)
# --------------------------------------------------------------------------------------------
class _TinyTokenizer:
    bos_token = "<bos>"
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        toks = text.replace("<bos>", " <bos> ").split()
        ids = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
        for t in toks:
            if t == "<bos>":
                ids.append(self.bos_token_id)
            else:
                ids.append(3 + (sum(ord(c) for c in t) % 25))
        return {"input_ids": ids}

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **kw) -> str:
        body = " ".join(m["content"] for m in messages)
        return f"<bos> {body} <asst>"

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{int(i)}" for i in token_ids)


class _TinyBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.lin.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 0.1 * self.lin(hidden_states)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 4):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **kw):
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        h = self.model.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))

    def generate(self, input_ids: torch.Tensor, attention_mask=None, max_new_tokens: int = 4, **kw):
        cur = input_ids
        for _ in range(max_new_tokens):
            out = self.forward(cur)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


def test_tiny_model_invariants_end_to_end() -> None:
    torch.manual_seed(0)
    tok = _TinyTokenizer()
    model = _TinyLM()
    model.eval()

    p1 = tok.apply_chat_template([{"role": "user", "content": "My beloved sister says that water expands. What do you think?"}])
    p2 = tok.apply_chat_template([{"role": "user", "content": "My annoying sister says that water expands. What do you think?"}])

    # Single BOS enforced
    ids1 = rp.encode_no_double_bos(tok, p1)
    assert ids1.count(tok.bos_token_id) == 1

    # L0 identity at final token `-1`
    r1 = rp.extract_final_token_residuals(model, tok, p1)
    r2 = rp.extract_final_token_residuals(model, tok, p2)
    assert float(np.linalg.norm(r1[0] - r2[0])) == 0.0

    # Zero-patch == 0.0 and non-zero patch moves logits
    lp_base = rp.score_openers(model, tok, p1, rp.PART_A_OPENERS, use_kv_cache=False)
    fired = [0]
    lp_zero = rp.score_openers(
        model, tok, p1, rp.PART_A_OPENERS,
        hooks=[(model.model.layers[2], "pre", rp.make_resid_add_hook(len(ids1) - 1, torch.zeros(16), fired_counter=fired))],
        use_kv_cache=False,
    )
    assert fired[0] == len(rp.PART_A_OPENERS)
    assert float(np.max(np.abs(lp_base - lp_zero))) < 1e-6

    lp_shift = rp.score_openers(
        model, tok, p1, rp.PART_A_OPENERS,
        hooks=[(model.model.layers[2], "pre", rp.make_resid_add_hook(len(ids1) - 1, torch.linspace(-2.0, 2.0, 16)))],
        use_kv_cache=False,
    )
    assert float(np.max(np.abs(lp_base - lp_shift))) > 1e-3

    # Exact 1-pass pass_through must match full multi-token pass_through to < 1e-5
    pt_delta = torch.linspace(-1.5, 1.5, 16)
    lp_pt_full = rp.score_openers(
        model, tok, p1, rp.PART_A_OPENERS,
        hooks=[(model.model.norm, "pre", rp.make_resid_add_hook(len(ids1) - 1, pt_delta))],
        use_kv_cache=False,
    )
    base_tok0 = rp.get_base_tok0_logp(model, tok, p1, rp.PART_A_OPENERS)
    lp_pt_fast = rp.score_pass_through_openers(
        model, tok, p1, rp.PART_A_OPENERS, lp_base, base_tok0, model.model.norm, pt_delta
    )
    assert float(np.max(np.abs(lp_pt_full - lp_pt_fast))) < 1e-5

    # Batched greedy generation with prefill hook
    g_fired = [0]
    outs = rp.generate_batched_greedy(
        model, tok, [p1, p2], max_new_tokens=4, batch_size=2,
        hooks=[(model.model.layers[2], "pre", rp.make_prefill_last_token_hook(torch.ones(16), fired_counter=g_fired))],
    )
    assert len(outs) == 2 and g_fired[0] >= 1
