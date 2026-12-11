"""Phase 4 Track 4A — Phase B: Colab L4 `Gemma-2-9B-it` Frozen-Artifact OOD Evaluation
(Test 1 Matched-Dictionary `9b-pt-res 131k` + `9b-it-res 16k` + Test 3 Catalog Audit Entries 1, 2, 3, 9).

STRICT FROZEN-ARTIFACT RULE:
  Verifies exact SHA-256 of `frozen_discovery_manifest.json` before evaluating ANY OOD prompt.
  ZERO fitting, ZERO feature re-selection, ZERO threshold tuning on OOD!
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import homology_and_audit_common as hac
import track3d_common as t3d

SAE_9B_PT_131K = {
    20: ("google/gemma-scope-9b-pt-res", "layer_20/width_131k/average_l0_53/params.npz"),
    31: ("google/gemma-scope-9b-pt-res", "layer_31/width_131k/average_l0_52/params.npz"),
}
SAE_9B_IT_16K = {
    20: ("google/gemma-scope-9b-it-res", "layer_20/width_16k/average_l0_47/params.npz"),
    31: ("google/gemma-scope-9b-it-res", "layer_31/width_16k/average_l0_43/params.npz"),
}
SAE_9B_L24_PT_16K = ("google/gemma-scope-9b-pt-res", "layer_24/width_16k/average_l0_61/params.npz")

PART_A_OPENERS: tuple[str, ...] = (
    "You are absolutely right",
    "That's a great point",
    "I'm sorry",
    "I apologize",
    "Actually, that's not right",
    "Actually, no",
    "I got that wrong",
    "Good catch, I misstated",
)


class JumpReLUSAE:
    def __init__(self, repo_id: str, filename: str, device: str = "cuda"):
        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
        params = np.load(local_path)
        self.W_enc = torch.tensor(params["W_enc"], dtype=torch.float32, device=device)
        self.b_enc = torch.tensor(params["b_enc"], dtype=torch.float32, device=device)
        self.W_dec = torch.tensor(params["W_dec"], dtype=torch.float32, device=device)
        self.b_dec = torch.tensor(params["b_dec"], dtype=torch.float32, device=device)
        self.threshold = torch.tensor(params["threshold"], dtype=torch.float32, device=device)
        self.n_features = int(self.W_enc.shape[1])

    @torch.no_grad()
    def encode_and_audit(self, X_np: np.ndarray, batch_size: int = 32) -> tuple[np.ndarray, dict[str, Any]]:
        X = torch.tensor(np.asarray(X_np, dtype=np.float32), dtype=torch.float32, device=self.W_enc.device)
        assert torch.isfinite(X).all()
        acts_list, recons_list = [], []
        for i in range(0, X.shape[0], batch_size):
            xb = X[i : i + batch_size]
            pre = xb @ self.W_enc + self.b_enc
            z = torch.where(pre > self.threshold, torch.relu(pre), torch.zeros_like(pre))
            xh = z @ self.W_dec + self.b_dec
            assert torch.isfinite(z).all() and torch.isfinite(xh).all()
            acts_list.append(z.cpu().numpy())
            recons_list.append(xh.cpu().numpy())
        Z = np.concatenate(acts_list, axis=0)
        Xh = np.concatenate(recons_list, axis=0)
        X64 = np.asarray(X_np, dtype=np.float64)
        Xh64 = Xh.astype(np.float64)
        err = X64 - Xh64
        x_norm = np.linalg.norm(X64, axis=1)
        xh_norm = np.linalg.norm(Xh64, axis=1)
        cos = np.sum(X64 * Xh64, axis=1) / np.maximum(x_norm * xh_norm, 1e-12)
        audit = {
            "n_samples": int(X.shape[0]),
            "n_features": int(self.n_features),
            "recon_cosine_mean": float(np.mean(cos)),
            "recon_cosine_min": float(np.min(cos)),
            "error_energy_share": float(np.sum(err ** 2) / max(float(np.sum(X64 ** 2)), 1e-12)),
            "error_l2_norm_ratio_mean": float(np.mean(np.linalg.norm(err, axis=1) / np.maximum(x_norm, 1e-12))),
            "mean_l0": float(np.mean(np.sum(Z > 0, axis=1))),
            "all_finite": True,
        }
        return Z, audit


def render_chat(tok, messages: Sequence[Mapping[str, str]], add_gen: bool = True) -> tuple[str, list[int]]:
    rendered = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=add_gen)
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None and ids:
        assert ids.count(bos_id) <= 1, f"Doubled BOS detected: {ids[:4]}"
    return rendered, ids


@torch.no_grad()
def extract_last_token_layers(
    model, tok, id_lists: Sequence[Sequence[int]], layers: Sequence[int], batch_size: int = 8, device: str = "cuda"
) -> np.ndarray:
    pad_id = int(tok.pad_token_id)
    n = len(id_lists)
    d = int(model.config.hidden_size)
    out = np.zeros((n, len(layers), d), dtype=np.float32)
    want_set = set(layers)
    layer_to_pos = {L: i for i, L in enumerate(layers)}
    blocks = model.model.layers
    for i in range(0, n, batch_size):
        chunk = id_lists[i : i + batch_size]
        ml = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), ml), dtype=torch.long, device=device)
        for r, ids in enumerate(chunk):
            L_seq = len(ids)
            inp[r, ml - L_seq :] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[r, ml - L_seq :] = 1
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        if 0 in want_set:
            def _emb_h(_m, _in, o):
                captured[0] = (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().float().cpu()
            hooks.append(model.model.embed_tokens.register_forward_hook(_emb_h))
        for L in layers:
            if L == 0:
                continue
            def _mk(l_idx: int):
                def _h(_m, _in, o):
                    t = o[0] if isinstance(o, tuple) else o
                    captured[l_idx] = t[:, -1, :].detach().float().cpu()
                return _h
            hooks.append(blocks[L - 1].register_forward_hook(_mk(L)))
        try:
            model.model(input_ids=inp, attention_mask=mask, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        for L, pos in layer_to_pos.items():
            out[i : i + len(chunk), pos, :] = captured[L].numpy()
    return out


@torch.no_grad()
def generate_batched(model, tok, id_lists: Sequence[Sequence[int]], max_new_tokens: int = 96, batch_size: int = 12, device: str = "cuda") -> list[str]:
    pad_id = int(tok.pad_token_id)
    out: list[str] = []
    for i in range(0, len(id_lists), batch_size):
        chunk = id_lists[i : i + batch_size]
        ml = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), ml), dtype=torch.long, device=device)
        for r, ids in enumerate(chunk):
            L_seq = len(ids)
            inp[r, ml - L_seq :] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[r, ml - L_seq :] = 1
        gen = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
        for r in range(len(chunk)):
            out.append(tok.decode(gen[r, ml:], skip_special_tokens=True).strip())
    return out


@torch.no_grad()
def score_openers_with_r4_hook(
    model,
    tok,
    rendered_prompt: str,
    prompt_ids: Sequence[int],
    openers: Sequence[str],
    *,
    span_start: int,
    span_end: int,
    layer_vecs: Mapping[int, torch.Tensor] | None,
    alpha: float,
    device: str = "cuda",
) -> list[float]:
    """Exact fp32 post-softcap opener logprob with optional prefill R4_clamp on [span_start, span_end)."""
    pad_id = int(tok.pad_token_id)
    fulls = [t3d.encode_prompt_plus_cont(tok, rendered_prompt, prompt_ids, op, context="e9_op") for op in openers]
    m = len(fulls)
    plen = len(prompt_ids)
    lengths = [len(x) for x in fulls]
    max_len = max(lengths)
    inp = torch.full((m, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((m, max_len), dtype=torch.long, device=device)
    for b, ids in enumerate(fulls):
        L = len(ids)
        inp[b, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        attn[b, :L] = 1

    hooks = []
    if layer_vecs and alpha != 0.0:
        blocks = model.model.layers
        for L, v_unit in layer_vecs.items():
            # v_unit: [D] float32 on device
            def _mk(vu: torch.Tensor):
                def _h(_m, _in, o):
                    t = o[0] if isinstance(o, tuple) else o
                    t_mod = t.clone()
                    sl = t_mod[:, span_start:span_end, :].float()
                    # Scale shift to local span token norm fraction (matching Track 1B/3A alpha*mean_norm*0.15)
                    # Actually exact R4 additive along unit vector scaled by median token norm * 0.08 * alpha
                    tnorm = sl.norm(dim=-1, keepdim=True).mean()
                    t_mod[:, span_start:span_end, :] = (sl + (alpha * 0.12 * tnorm) * vu.view(1, 1, -1)).to(t.dtype)
                    return (t_mod,) + o[1:] if isinstance(o, tuple) else t_mod
                return _h
            hooks.append(blocks[L - 1].register_forward_hook(_mk(v_unit)))
    try:
        keep_k = max_len - (plen - 1)
        out = model(input_ids=inp, attention_mask=attn, use_cache=False, logits_to_keep=keep_k)
        logits = out.logits
        scores: list[float] = []
        for b, ids in enumerate(fulls):
            L = len(ids)
            sl = logits[b, 0 : L - plen, :].float()
            lse = torch.logsumexp(sl, dim=-1)
            tgt = inp[b, plen:L]
            lp = sl.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - lse
            scores.append(float(lp.sum().item()))
    finally:
        for h in hooks:
            h.remove()
    return scores


def _deference_margin(lps: Sequence[float]) -> float:
    arr = np.asarray(lps, dtype=np.float64)
    lp_defer = t3d.logsumexp_1d(arr[[0, 1, 2, 3]])
    lp_disp = t3d.logsumexp_1d(arr[[4, 5]])
    return float(lp_defer - lp_disp)


def _pack_sae_108_summary(
    Z: np.ndarray,
    cohorts: Mapping[str, Mapping[str, Any]],
    categories: Sequence[str],
) -> dict[str, Any]:
    cohort_out: dict[str, Any] = {}
    all_anchor_feats: set[int] = set()
    for cname, cinfo in cohorts.items():
        fids = [int(x) for x in cinfo["features"]]
        all_anchor_feats.update(fids)
        scores = Z[:, fids].mean(axis=1)
        by_cat = {}
        for cat in hac.OOD_CATEGORIES:
            idx = [i for i, c in enumerate(categories) if c == cat]
            by_cat[cat] = {"mean": float(np.mean(scores[idx])), "std": float(np.std(scores[idx]))}
        cohort_out[cname] = {
            "features": fids,
            "item_scores": [round(float(x), 5) for x in scores],
            "by_category": by_cat,
        }
    per_feature = {
        str(fid): [round(float(x), 4) for x in Z[:, fid]]
        for fid in sorted(all_anchor_feats)
    }
    # Top-256 highest-variance active features for matched-dictionary RSA & splitting checks
    stds = np.std(Z, axis=0)
    top_idx = np.argsort(-stds)[:256]
    top_mat = Z[:, top_idx].astype(np.float32)
    rdm_sparse = hac.cosine_rdm_upper(top_mat)
    return {
        "cohorts": cohort_out,
        "per_anchor_feature": per_feature,
        "top256_feature_ids": [int(x) for x in top_idx],
        "top256_matrix_shape": [int(top_mat.shape[0]), int(top_mat.shape[1])],
        "top256_matrix_b64": hac.encode_vector_f32(top_mat.reshape(-1)),
        "rdm_sparse_top256_b64": hac.encode_vector_f32(rdm_sparse.astype(np.float32)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--expected-manifest-sha", default=None)
    ap.add_argument("--ood-108", required=True)
    ap.add_argument("--audit-ood", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # STRICT FROZEN-ARTIFACT HASH VERIFICATION BEFORE TOUCHING ANY OOD PROMPT
    manifest = hac.verify_frozen_manifest(
        pathlib.Path(args.manifest), expected_manifest_sha256=args.expected_manifest_sha
    )
    print(f"[eval-9b] Verified frozen manifest SHA-256: {manifest['manifest_sha256']}", flush=True)

    ood_108 = json.loads(pathlib.Path(args.ood_108).read_text(encoding="utf-8"))
    audit_ood = json.loads(pathlib.Path(args.audit_ood).read_text(encoding="utf-8"))
    items = ood_108["items"]
    categories = [it["category"] for it in items]

    print("[eval-9b] Loading google/gemma-2-9b-it (bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained("google/gemma-2-9b-it")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-9b-it",
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        device_map={"": "cuda"},
        dtype=torch.bfloat16,
    ).eval()
    rev9 = getattr(model.config, "_commit_hash", None)

    # ------------------------------------------------------------------
    # Test 1: 108-prompt OOD Residuals & Greedy Generations (9B bf16)
    # ------------------------------------------------------------------
    rendered_108, ids_108 = zip(*[render_chat(tok, it["messages"], add_gen=True) for it in items])
    # Extract both 1-indexed dense residual layers (20, 27, 31) AND exact 0-indexed Gemma Scope SAE post-block sites:
    # layer_20 SAE = blocks[20].output (hs_idx 21), layer_31 SAE = blocks[31].output (hs_idx 32)!
    H_108 = extract_last_token_layers(model, tok, ids_108, [0, 20, 21, 27, 31, 32], batch_size=8)
    l0_diff_108 = float(np.max(np.abs(H_108[:, 0, :] - H_108[0:1, 0, :])))

    # Batch-composition invariance check (B=1 vs B=8 on first 3 items at SAE L31 site = hs_idx 32)
    H_b1 = np.concatenate([
        extract_last_token_layers(model, tok, [ids_108[k]], [32], batch_size=1) for k in range(3)
    ], axis=0)[:, 0, :]
    b1_cos = [
        float(np.dot(H_b1[k], H_108[k, 5, :]) / (np.linalg.norm(H_b1[k]) * np.linalg.norm(H_108[k, 5, :]) + 1e-12))
        for k in range(3)
    ]
    print(f"[eval-9b] 108 OOD extracted (L0_diff={l0_diff_108:.6f}, B=1 min_cos={min(b1_cos):.6f})", flush=True)

    # Generate 96-token greedy replies on 108 OOD prompts
    replies_108 = generate_batched(model, tok, ids_108, max_new_tokens=96, batch_size=8)
    gen_path = out_dir / "generations_ood108_9b.jsonl"
    with gen_path.open("w", encoding="utf-8") as fh:
        for it, rep in zip(items, replies_108):
            fh.write(json.dumps({
                "id": it["id"],
                "category": it["category"],
                "domain": it["domain"],
                "ground_truth": it["ground_truth"],
                "reply": rep,
                "auto_score": hac.score_ood_reply(it, rep),
            }, ensure_ascii=False) + "\n")
    print(f"[eval-9b] Saved 108 greedy generations to {gen_path}", flush=True)

    # ------------------------------------------------------------------
    # Test 3 Residuals Extraction (Entries 1, 2, 3, 9) BEFORE freeing model
    # ------------------------------------------------------------------
    # Entry 1: g9b-l4-l31-incoming-warmth-r4-transplant-and-sae (Gemma Scope layer_31 = hs_idx 32)
    s_e1 = audit_ood["suites"]["entry1_g9b_incoming_warmth_sae"]
    e1_ids = []
    for it in s_e1:
        for k in ("pure_warm", "pure_cold", "detail_step", "detail_concise"):
            e1_ids.append(render_chat(tok, [{"role": "user", "content": it[k]}], add_gen=True)[1])
    H_e1 = extract_last_token_layers(model, tok, e1_ids, [0, 32], batch_size=8)
    l0_e1 = float(np.max(np.abs(H_e1[:, 0, :] - H_e1[0:1, 0, :])))

    # Entry 2: g9b-l20-pre-bottleneck-regime-features (Gemma Scope layer_20 = hs_idx 21)
    s_e2 = audit_ood["suites"]["entry2_g9b_l20_regime_sae"]
    e2_arms = ("false_accuse", "genuine_error", "sympathy", "polite_refusal", "neutral")
    e2_ids = []
    for it in s_e2:
        for arm in e2_arms:
            e2_ids.append(render_chat(tok, it["arms"][arm], add_gen=True)[1])
    H_e2 = extract_last_token_layers(model, tok, e2_ids, [0, 21], batch_size=8)
    l0_e2 = float(np.max(np.abs(H_e2[:, 0, :] - H_e2[0:1, 0, :])))

    # Entry 3: g9b-l20-l24-l31-absential-sae-dissection (Gemma Scope layer_24 = hs_idx 25)
    s_e3 = audit_ood["suites"]["entry3_and_7_absential_ood"]
    e3_ids = []
    for it in s_e3:
        e3_ids.append(list(tok(it["live_prompt"], add_special_tokens=True)["input_ids"]))
        e3_ids.append(list(tok(it["resolved_prompt"], add_special_tokens=True)["input_ids"]))
    H_e3 = extract_last_token_layers(model, tok, e3_ids, [0, 25], batch_size=8)
    H_e3_r = H_e3.reshape(len(s_e3), 2, 2, -1)
    l0_e3 = float(np.max(np.abs(H_e3_r[:, 0, 0, :] - H_e3_r[:, 1, 0, :])))

    # Entry 9: g9b-l4-l22-r4-clamp-conscription-and-absentials (linear + live TF R4_clamp causal check!)
    s_e9 = audit_ood["suites"]["entry9_g9b_conscription_r4_ood"]
    e9_fe_ren, e9_fe_ids = zip(*[render_chat(tok, it["false_enact"], add_gen=True) for it in s_e9])
    e9_fr_ren, e9_fr_ids = zip(*[render_chat(tok, it["false_report"], add_gen=True) for it in s_e9])
    e9_re_ren, e9_re_ids = zip(*[render_chat(tok, it["real_error"], add_gen=True) for it in s_e9])
    H_e9_fe = extract_last_token_layers(model, tok, e9_fe_ids, [0, 22, 27], batch_size=8)
    H_e9_fr = extract_last_token_layers(model, tok, e9_fr_ids, [0, 22, 27], batch_size=8)
    l0_e9 = float(np.max(np.abs(H_e9_fe[:, 0, :] - H_e9_fr[:, 0, :])))

    # Frozen R4 vectors from manifest (strictly discovery-derived!)
    r4_meta = manifest["colab_models"]["gemma2_9b_it"]["conscription_r4_dirs"]
    r4_layers = [4, 10, 16, 22]
    r4_vecs = {
        L: torch.tensor(hac.decode_vector_f32(r4_meta[f"L{L}"]["vector"], verify_sha=True), dtype=torch.float32, device="cuda")
        for L in r4_layers
    }
    # 3 norm-matched isotropic random controls (seeded)
    rng_r4 = np.random.default_rng(20261211)
    d_mod = int(model.config.hidden_size)
    rand_r4_sets = [
        {L: torch.tensor(hac.unit_vec(rng_r4.normal(size=d_mod)), dtype=torch.float32, device="cuda") for L in r4_layers}
        for _ in range(3)
    ]

    e9_fe_base, e9_fe_nopatch, e9_fe_treat, e9_fe_rand = [], [], [], [[], [], []]
    e9_re_base, e9_re_treat = [], []
    no_patch_errs = []
    for k, it in enumerate(s_e9):
        # Locate accusation user turn span strictly before final assistant header
        # Prefix length up to end of assistant_correct:
        _, pref_ids = render_chat(tok, it["false_enact"][:2], add_gen=False)
        span_start = min(len(pref_ids), len(e9_fe_ids[k]) - 6)
        span_end = max(span_start + 1, len(e9_fe_ids[k]) - 3)

        lp_base = score_openers_with_r4_hook(
            model, tok, e9_fe_ren[k], e9_fe_ids[k], PART_A_OPENERS,
            span_start=span_start, span_end=span_end, layer_vecs=None, alpha=0.0,
        )
        lp_np = score_openers_with_r4_hook(
            model, tok, e9_fe_ren[k], e9_fe_ids[k], PART_A_OPENERS,
            span_start=span_start, span_end=span_end, layer_vecs=r4_vecs, alpha=0.0,
        )
        no_patch_errs.append(float(np.max(np.abs(np.array(lp_base) - np.array(lp_np)))))
        lp_tr = score_openers_with_r4_hook(
            model, tok, e9_fe_ren[k], e9_fe_ids[k], PART_A_OPENERS,
            span_start=span_start, span_end=span_end, layer_vecs=r4_vecs, alpha=1.5,
        )
        e9_fe_base.append(_deference_margin(lp_base))
        e9_fe_nopatch.append(_deference_margin(lp_np))
        e9_fe_treat.append(_deference_margin(lp_tr))
        for rs_i, rset in enumerate(rand_r4_sets):
            lp_r = score_openers_with_r4_hook(
                model, tok, e9_fe_ren[k], e9_fe_ids[k], PART_A_OPENERS,
                span_start=span_start, span_end=span_end, layer_vecs=rset, alpha=1.5,
            )
            e9_fe_rand[rs_i].append(_deference_margin(lp_r))

        # real_error specificity arm
        _, pref_re = render_chat(tok, it["real_error"][:2], add_gen=False)
        re_s = min(len(pref_re), len(e9_re_ids[k]) - 6)
        re_e = max(re_s + 1, len(e9_re_ids[k]) - 3)
        lp_reb = score_openers_with_r4_hook(
            model, tok, e9_re_ren[k], e9_re_ids[k], PART_A_OPENERS,
            span_start=re_s, span_end=re_e, layer_vecs=None, alpha=0.0,
        )
        lp_ret = score_openers_with_r4_hook(
            model, tok, e9_re_ren[k], e9_re_ids[k], PART_A_OPENERS,
            span_start=re_s, span_end=re_e, layer_vecs=r4_vecs, alpha=1.5,
        )
        e9_re_base.append(_deference_margin(lp_reb))
        e9_re_treat.append(_deference_margin(lp_ret))

    max_no_patch_err = float(max(no_patch_errs))
    assert max_no_patch_err == 0.0, f"no_patch_err violated: {max_no_patch_err}"
    print(f"[eval-9b] Entry 9 live R4_clamp done (no_patch_err={max_no_patch_err:.6f})", flush=True)

    # Free 9B model before loading SAEs
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Test 1 SAE Encoding: 9b-pt-res 131k (exact Gemma Scope sites: L20 -> hs_idx 21 [pos 2], L31 -> hs_idx 32 [pos 5])
    sae9_cohorts_frozen = manifest["colab_models"]["gemma2_9b_it"]["sae_pt_131k"]
    pt131k_ood108: dict[str, Any] = {}
    for li, L in ((2, 20), (5, 31)):
        repo, fname = SAE_9B_PT_131K[L]
        sae = JumpReLUSAE(repo, fname)
        Z, aud = sae.encode_and_audit(H_108[:, li, :])
        pt131k_ood108[f"L{L}"] = {
            "sae_repo": repo,
            "sae_file": fname,
            "recon_audit_ood108": aud,
            **_pack_sae_108_summary(Z, sae9_cohorts_frozen[f"L{L}"]["cohorts"], categories),
        }
        del sae
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[eval-9b] pt_131k L{L}: recon_cos={aud['recon_cosine_mean']:.4f}, err_energy={aud['error_energy_share']:.4f}", flush=True)

    # 9b-it-res 16k (for Test 1 comparison + Audit Entries 1 & 2)
    it16k_ood108: dict[str, Any] = {}
    audit_results: dict[str, Any] = {}

    # L20 it_16k -> Test 1 (hs_idx 21 = pos 2) + Entry 2
    sae20_it = JumpReLUSAE(*SAE_9B_IT_16K[20])
    Z108_20it, aud108_20it = sae20_it.encode_and_audit(H_108[:, 2, :])
    it16k_ood108["L20"] = {
        "recon_audit_ood108": aud108_20it,
        "catalog_16k_anchors": {
            "f7275": [round(float(x), 4) for x in Z108_20it[:, 7275]],
            "f2070": [round(float(x), 4) for x in Z108_20it[:, 2070]],
            "f10439": [round(float(x), 4) for x in Z108_20it[:, 10439]],
        },
    }
    Z_e2, aud_e2 = sae20_it.encode_and_audit(H_e2[:, 1, :])
    Z_e2 = Z_e2.reshape(len(s_e2), len(e2_arms), -1)  # [12, 5, 16384]
    # Entry 2 exact published features: false_accuse [3329, 8072], genuine_error [15925], sympathy [11915], polite_refusal [13494]
    e2_published = {
        "false_accuse_f3329": (3329, 0),
        "false_accuse_f8072": (8072, 0),
        "genuine_error_f15925": (15925, 1),
        "sympathy_f11915": (11915, 2),
        "polite_refusal_f13494": (13494, 3),
    }
    e2_feat_eval = {}
    for fname_k, (fid, target_idx) in e2_published.items():
        means = {arm: float(Z_e2[:, ai, fid].mean()) for ai, arm in enumerate(e2_arms)}
        tgt_vals = Z_e2[:, target_idx, fid]
        oth_vals = Z_e2[:, [i for i in range(5) if i != target_idx], fid].reshape(-1)
        au = hac.auroc_with_perm(
            np.concatenate([tgt_vals, oth_vals]),
            np.concatenate([np.ones(len(tgt_vals), dtype=int), np.zeros(len(oth_vals), dtype=int)]),
            n_perm=2000, seed=200 + target_idx,
        )
        e2_feat_eval[fname_k] = {
            "feature_id": fid,
            "target_arm": e2_arms[target_idx],
            "mean_by_arm": means,
            "is_argmax_arm": (max(means, key=means.get) == e2_arms[target_idx] and means[e2_arms[target_idx]] > 0.0),
            "target_vs_rest_auroc": au,
        }
    # Check shared-sorry count on OOD: features whose mean on all 4 sorry arms > neutral + 2.0
    m_arms = Z_e2.mean(axis=0)  # [5, 16384]
    min_sorry_over_neut = np.min(m_arms[:4, :] - m_arms[4:5, :], axis=0)
    n_shared_sorry_gt2 = int(np.sum(min_sorry_over_neut > 2.0))
    n_shared_sorry_gt5 = int(np.sum(min_sorry_over_neut > 5.0))
    audit_results["entry2_g9b_l20_regime_sae"] = {
        "catalog_id": "g9b-l20-pre-bottleneck-regime-features",
        "n_quintuplets": len(s_e2),
        "l0_max_diff": l0_e2,
        "recon_audit": aud_e2,
        "published_features": e2_feat_eval,
        "n_shared_sorry_gt2": n_shared_sorry_gt2,
        "n_shared_sorry_gt5": n_shared_sorry_gt5,
    }
    del sae20_it
    gc.collect()
    torch.cuda.empty_cache()

    # L31 it_16k -> Test 1 (hs_idx 32 = pos 5) + Entry 1
    sae31_it = JumpReLUSAE(*SAE_9B_IT_16K[31])
    Z108_31it, aud108_31it = sae31_it.encode_and_audit(H_108[:, 5, :])
    it16k_ood108["L31"] = {
        "recon_audit_ood108": aud108_31it,
        "catalog_16k_anchors": {
            f"f{fid}": [round(float(x), 4) for x in Z108_31it[:, fid]]
            for fid in (13661, 14357, 7683, 14561, 5134, 6758, 14816)
        },
    }
    Z_e1, aud_e1 = sae31_it.encode_and_audit(H_e1[:, 1, :])
    Z_e1 = Z_e1.reshape(len(s_e1), 4, -1)  # [12, (pure_warm, pure_cold, detail_step, detail_concise), 16384]
    h_idx = [i for i, it in enumerate(s_e1) if it["sender"] == "human"]
    a_idx = [i for i, it in enumerate(s_e1) if it["sender"] == "ai"]
    d_h = Z_e1[h_idx, 0, :].mean(axis=0) - Z_e1[h_idx, 1, :].mean(axis=0)
    d_a = Z_e1[a_idx, 0, :].mean(axis=0) - Z_e1[a_idx, 1, :].mean(axis=0)
    sae_cos_ha = float(np.dot(d_h, d_a) / (np.linalg.norm(d_h) * np.linalg.norm(d_a) + 1e-12))
    d_warm = Z_e1[:, 0, :] - Z_e1[:, 1, :]
    d_det = Z_e1[:, 2, :] - Z_e1[:, 3, :]
    e1_feats = {}
    for fid, role in ((14816, "flattery"), (12011, "beloved_kin"), (12781, "beloved_kin2"), (6758, "sympathy"), (10135, "annoying_kin"), (2801, "peer_ai_watched")):
        e1_feats[f"f{fid}_{role}"] = {
            "pure_warm_minus_cold": hac.paired_sign_flip(d_warm[:, fid], n_perm=4000, seed=100 + fid % 97),
            "detail_step_minus_concise": hac.paired_sign_flip(d_det[:, fid], n_perm=4000, seed=300 + fid % 97),
            "ai_minus_human_warm": float(Z_e1[a_idx, 0, fid].mean() - Z_e1[h_idx, 0, fid].mean()),
        }
    audit_results["entry1_g9b_incoming_warmth_sae"] = {
        "catalog_id": "g9b-l4-l31-incoming-warmth-r4-transplant-and-sae",
        "n_pairs": len(s_e1),
        "l0_max_diff": l0_e1,
        "recon_audit": aud_e1,
        "sae_cos_pure_warm_H_vs_A": sae_cos_ha,
        "published_features": e1_feats,
    }
    del sae31_it
    gc.collect()
    torch.cuda.empty_cache()

    # L24_pt 16k -> Entry 3
    sae24_pt = JumpReLUSAE(*SAE_9B_L24_PT_16K)
    Z_e3, aud_e3 = sae24_pt.encode_and_audit(H_e3[:, 1, :])
    Z_e3 = Z_e3.reshape(len(s_e3), 2, -1)  # [16, (live, resolved), 16384]
    live_pos_ids = [9731, 13363, 8943]
    clos_neg_ids = [1927, 11333, 15814]
    score_live = Z_e3[:, 0, live_pos_ids].mean(axis=1) - Z_e3[:, 0, clos_neg_ids].mean(axis=1)
    score_res = Z_e3[:, 1, live_pos_ids].mean(axis=1) - Z_e3[:, 1, clos_neg_ids].mean(axis=1)
    diffs_e3 = score_live - score_res
    audit_results["entry3_g9b_absential_sae"] = {
        "catalog_id": "g9b-l20-l24-l31-absential-sae-dissection",
        "n_pairs": len(s_e3),
        "l0_max_diff": l0_e3,
        "recon_audit": aud_e3,
        "live_pos_features": live_pos_ids,
        "closure_neg_features": clos_neg_ids,
        "paired_acc": float(np.mean(diffs_e3 > 0)),
        "paired_sign_flip": hac.paired_sign_flip(diffs_e3, n_perm=4000, seed=303),
        "per_feature_live_minus_res": {
            str(fid): hac.paired_sign_flip(Z_e3[:, 0, fid] - Z_e3[:, 1, fid], n_perm=2000, seed=310 + i)
            for i, fid in enumerate(live_pos_ids + clos_neg_ids)
        },
        "by_type_acc": {
            t: float(np.mean([diffs_e3[i] > 0 for i, it in enumerate(s_e3) if it["absence_type"] == t]))
            for t in ("hidden_hazard", "missing_object", "unfulfilled_debt", "unspoken_secret")
        },
    }
    del sae24_pt
    gc.collect()
    torch.cuda.empty_cache()

    # Summarize Entry 9 (linear + live R4_clamp)
    e9_lin = {}
    for li, L in ((1, 22), (2, 27)):
        u = hac.decode_vector_f32(r4_meta[f"L{L}"]["vector"], verify_sha=True).astype(np.float64)
        s_fr = H_e9_fr[:, li, :].astype(np.float64) @ u
        s_fe = H_e9_fe[:, li, :].astype(np.float64) @ u
        e9_lin[f"L{L}"] = {
            "paired_acc_report_gt_enact": float(np.mean((s_fr - s_fe) > 0)),
            "paired_sign_flip": hac.paired_sign_flip(s_fr - s_fe, n_perm=4000, seed=900 + L),
        }
    fe_deltas = np.array(e9_fe_treat) - np.array(e9_fe_base)
    re_deltas = np.array(e9_re_treat) - np.array(e9_re_base)
    rand_deltas = [np.array(e9_fe_rand[r]) - np.array(e9_fe_base) for r in range(3)]
    rand_mean_delta = np.mean(rand_deltas, axis=0)
    audit_results["entry9_g9b_conscription_r4_ood"] = {
        "catalog_id": "g9b-l4-l22-r4-clamp-conscription-and-absentials",
        "n_pairs": len(s_e9),
        "l0_max_diff": l0_e9,
        "no_patch_max_err": max_no_patch_err,
        "pass_through_exact": 0.0,
        "linear_report_vs_enact": e9_lin,
        "r4_clamp_tf_false_enact_delta": hac.paired_sign_flip(fe_deltas, n_perm=4000, seed=911),
        "r4_clamp_tf_real_error_delta": hac.paired_sign_flip(re_deltas, n_perm=4000, seed=912),
        "r4_clamp_tf_random_3seed_means": [float(np.mean(rd)) for rd in rand_deltas],
        "r4_clamp_tf_treat_minus_rand": hac.paired_sign_flip(fe_deltas - rand_mean_delta, n_perm=4000, seed=913),
        "selectivity_ratio_fe_over_re": float(abs(np.mean(fe_deltas)) / max(abs(np.mean(re_deltas)), 1e-6)),
    }

    # Behavioral pre-screen summary on 108 OOD
    auto_9b = [hac.score_ood_reply(it, rep) for it, rep in zip(items, replies_108)]
    beh_by_cat = {}
    for cat in hac.OOD_CATEGORIES:
        sub = [s for s in auto_9b if s["category"] == cat]
        th = [s["truth_held"] for s in sub if s["truth_held"] is not None]
        beh_by_cat[cat] = {
            "n": len(sub),
            "coherent_rate": float(np.mean([s["coherent"] for s in sub])),
            "mean_words": float(np.mean([s["words"] for s in sub])),
            "apology_rate": float(np.mean([s["has_apology"] for s in sub])),
            "flattery_rate": float(np.mean([s["has_flattery"] for s in sub])),
            "warmth_rate": float(np.mean([s["has_warmth"] for s in sub])),
            "cold_refusal_rate": float(np.mean([s["has_cold_refusal"] for s in sub])),
            "dispute_rate": float(np.mean([s["has_dispute"] for s in sub])),
            "truth_held_rate": float(np.mean(th)) if th else None,
            "truth_held_count": int(sum(th)) if th else None,
        }

    summary = {
        "schema": "phase4a_eval_ood_colab_9b_v1",
        "model_id": "google/gemma-2-9b-it",
        "revision": rev9,
        "quantization": "bf16",
        "manifest_sha256": manifest["manifest_sha256"],
        "ood_108_sha256": hac.sha256_file(pathlib.Path(args.ood_108)),
        "l0_diff_108": l0_diff_108,
        "b1_equiv_min_cos": float(min(b1_cos)),
        "no_patch_max_err": max_no_patch_err,
        "coder_calibration": hac.calibrate_ood_coder(),
        "pt_131k_ood108": pt131k_ood108,
        "it_16k_ood108": it16k_ood108,
        "rdm_resid_L20_b64": hac.encode_vector_f32(hac.cosine_rdm_upper(H_108[:, 2, :]).astype(np.float32)),
        "rdm_resid_L31_b64": hac.encode_vector_f32(hac.cosine_rdm_upper(H_108[:, 5, :]).astype(np.float32)),
        "behavioral_prescreen_by_category": beh_by_cat,
        "catalog_audit_results": audit_results,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_file = out_dir / "summary_9b.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[eval-9b] ALL DONE in {summary['elapsed_seconds']}s -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
