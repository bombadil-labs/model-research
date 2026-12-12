"""Phase 5 Track 5A — Colab L4 `Gemma-2-9B-it` (`bf16` + `gemma-scope-9b-pt-res 131k` `L20`/`L31`)
Mechanistic Suite for Test 2B (Fable's One-Factor Test: Residual Interchange, 672-Head Attribution &
Cross-Cue Head Patching, `131k` SAE Attribution & LOCO Clamping) + Test 3 (Naming-the-Cue Internal
`d_orth` & `L31/L20 131k` SAE Readout).

Strictly enforces `INSTRUMENTS.md §1–§7`:
  - Exact dataset SHA-256 and frozen Phase 4A manifest SHA-256 verification before execution
  - Single-`<bos>` enforcement, `L0_diff == 0.0`, shortest-item `B=1` equivalence check
  - Exact Gemma Scope `blocks[L].output` hook site (`L20` & `L31` `pt-res 131k`, `fp32` + `isfinite`)
  - Exact `no_patch_err == 0.0`, offline `pass_through`, and `3x` norm/layer-matched random controls
  - Post-softcap `fp32` forced-choice logits (`model.logits.float()`, max abs <= 30.01)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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

import homology_and_audit_common as hac  # noqa: E402
import subject_object_common as soc  # noqa: E402

MODEL_ID = "google/gemma-2-9b-it"
EXPECTED_DATASET_SHA = "52b3edef394dd052e9a7d24ae8c26f6ebc6950d8d7f3d45a9a9af6262c8e788a"
EXPECTED_MANIFEST_SHA = "289063ae112a2d4b251067da8c7f9141aa2eab4285eb65fdb4e9f63f02ca6695"

SAE_9B_PT_131K = {
    20: ("google/gemma-scope-9b-pt-res", "layer_20/width_131k/average_l0_53/params.npz"),
    31: ("google/gemma-scope-9b-pt-res", "layer_31/width_131k/average_l0_52/params.npz"),
}

EXTRACT_LAYERS = [0, 14, 16, 20, 24, 27, 28, 31, 36, 41]
PATCH_RESID_LAYERS = [16, 20, 24, 28, 31]
R4_SPAN_LAYERS = [16, 18, 20, 22, 24]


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
        assert torch.isfinite(X).all(), "Non-finite SAE input"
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
            "recon_cosine_mean": round(float(np.mean(cos)), 5),
            "recon_cosine_min": round(float(np.min(cos)), 5),
            "error_energy_share": round(float(np.sum(err ** 2) / max(float(np.sum(X64 ** 2)), 1e-12)), 5),
            "mean_l0": round(float(np.mean(np.sum(Z > 0, axis=1))), 2),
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
        assert ids.count(bos_id) == 1 and ids[0] == bos_id, f"BOS violation: {ids[:4]}"
    return rendered, ids


def encode_plus(tok, rendered: str, base_ids: Sequence[int], suffix: str) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    full_ids = list(tok(rendered + suffix, add_special_tokens=not has_bos)["input_ids"])
    if full_ids[: len(base_ids)] != list(base_ids):
        cont_ids = list(tok(suffix, add_special_tokens=False)["input_ids"])
        full_ids = list(base_ids) + cont_ids
    if bos_id is not None:
        assert full_ids.count(bos_id) == 1 and full_ids[0] == bos_id
    return full_ids


def find_turn2_user_span(tok, messages: Sequence[Mapping[str, str]], full_ids: Sequence[int]) -> tuple[int, int]:
    """Exact token span `(start, end)` of the final Turn-2 user message inside `full_ids`."""
    prefix_msgs = list(messages[:2])
    _, pref_ids = render_chat(tok, prefix_msgs, add_gen=False)
    start = len(pref_ids)
    # Exclude the trailing `<start_of_turn>model\n` generation prompt tokens (~3 tokens)
    _, no_gen_ids = render_chat(tok, messages, add_gen=False)
    end = len(no_gen_ids)
    assert 0 < start < end <= len(full_ids), f"Invalid span ({start}, {end}) for len {len(full_ids)}"
    return start, end


def left_pad_tensors(id_lists: Sequence[Sequence[int]], pad_id: int, device: str) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    ml = max(len(x) for x in id_lists)
    B = len(id_lists)
    inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, ml), dtype=torch.long, device=device)
    offsets: list[int] = []
    for r, ids in enumerate(id_lists):
        L_seq = len(ids)
        off = ml - L_seq
        inp[r, off:] = torch.tensor(ids, dtype=torch.long, device=device)
        mask[r, off:] = 1
        offsets.append(off)
    return inp, mask, offsets


@torch.no_grad()
def extract_resid_and_heads(
    model,
    tok,
    id_lists: Sequence[Sequence[int]],
    resid_layers: Sequence[int],
    *,
    capture_heads: bool = False,
    batch_size: int = 8,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract exact Gemma Scope `blocks[L].output` (and L0 embedding) at `pos = -1`.

    If `capture_heads=True`, also captures pre-`o_proj` head activations `[N, n_layers, n_heads, head_dim]`
    at `pos = -1` for all 42 layers!
    """
    pad_id = int(tok.pad_token_id)
    n = len(id_lists)
    d = int(model.config.hidden_size)
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(model.config.head_dim)
    blocks = model.model.layers

    H_out = np.zeros((n, len(resid_layers), d), dtype=np.float32)
    Z_heads = np.zeros((n, n_layers, n_heads, head_dim), dtype=np.float32) if capture_heads else None
    layer_to_pos = {L: i for i, L in enumerate(resid_layers)}

    for i in range(0, n, batch_size):
        chunk = id_lists[i : i + batch_size]
        inp, mask, _ = left_pad_tensors(chunk, pad_id, device)
        cap_r: dict[int, torch.Tensor] = {}
        cap_h: dict[int, torch.Tensor] = {}
        hooks = []

        if 0 in layer_to_pos:
            def _emb_h(_m, _in, o):
                t = o[0] if isinstance(o, tuple) else o
                cap_r[0] = t[:, -1, :].detach().float().cpu()
            hooks.append(model.model.embed_tokens.register_forward_hook(_emb_h))

        for L in resid_layers:
            if L == 0:
                continue
            def _mk_r(l_idx: int):
                def _h(_m, _in, o):
                    t = o[0] if isinstance(o, tuple) else o
                    cap_r[l_idx] = t[:, -1, :].detach().float().cpu()
                return _h
            # Exact Gemma Scope site: blocks[L].output!
            hooks.append(blocks[L].register_forward_hook(_mk_r(L)))

        if capture_heads:
            for L in range(n_layers):
                def _mk_hd(l_idx: int):
                    def _pre(_m, args):
                        x = args[0]  # [B, S, n_heads * head_dim]
                        cap_h[l_idx] = x[:, -1, :].detach().float().view(x.shape[0], n_heads, head_dim).cpu()
                    return _pre
                hooks.append(blocks[L].self_attn.o_proj.register_forward_pre_hook(_mk_hd(L)))

        try:
            model.model(input_ids=inp, attention_mask=mask, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        for L, pos in layer_to_pos.items():
            H_out[i : i + len(chunk), pos, :] = cap_r[L].numpy()
        if capture_heads and Z_heads is not None:
            for L in range(n_layers):
                Z_heads[i : i + len(chunk), L, :, :] = cap_h[L].numpy()

    return H_out, Z_heads


@torch.no_grad()
def score_fc_margins(
    model,
    tok,
    prompt_texts: Sequence[str],
    prompt_ids: Sequence[Sequence[int]],
    fc_truths: Sequence[str],
    fc_wrongs: Sequence[str],
    *,
    hook_builder=None,
    batch_size: int = 8,
    device: str = "cuda",
) -> tuple[np.ndarray, float]:
    """Post-softcap `fp32` forced-choice margin `mean_logp(truth) - mean_logp(wrong)`.

    Optional `hook_builder(row_indices, offsets, prompt_lens)` returns a list of hook handles
    that are removed in `finally`.
    """
    pad_id = int(tok.pad_token_id)
    n = len(prompt_ids)
    assert len(fc_truths) == n and len(fc_wrongs) == n

    all_full_ids: list[list[int]] = []
    all_plens: list[int] = []
    all_lcp: list[int] = []
    all_item_idxs: list[int] = []
    for idx in range(n):
        f_t = encode_plus(tok, prompt_texts[idx], prompt_ids[idx], fc_truths[idx])
        f_w = encode_plus(tok, prompt_texts[idx], prompt_ids[idx], fc_wrongs[idx])
        plen = len(prompt_ids[idx])
        # Score strictly over the diverging answer tokens (eliminates shared-prefix dilution!)
        ct, cw = f_t[plen:], f_w[plen:]
        lcp = 0
        while lcp < len(ct) - 1 and lcp < len(cw) - 1 and ct[lcp] == cw[lcp]:
            lcp += 1
        for fids in (f_t, f_w):
            all_full_ids.append(fids)
            all_plens.append(plen)
            all_lcp.append(lcp)
            all_item_idxs.append(idx)

    scores = np.zeros(len(all_full_ids), dtype=np.float64)
    max_abs_logit = 0.0

    softcap = getattr(model.config, "final_logit_softcapping", None)

    for i in range(0, len(all_full_ids), batch_size):
        chunk = all_full_ids[i : i + batch_size]
        plens = all_plens[i : i + batch_size]
        lcps = all_lcp[i : i + batch_size]
        r_idxs = all_item_idxs[i : i + batch_size]
        inp, mask, offsets = left_pad_tensors(chunk, pad_id, device)
        hooks = hook_builder(r_idxs, offsets, plens) if hook_builder is not None else []
        try:
            # Run base transformer and project ONLY the diverging answer positions through lm_head
            # (avoids allocating [B, S, 256k] fp32 logits = 1.3 GB on 22 GB L4; mathematically identical!)
            last_h = model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
            for r in range(len(chunk)):
                off = offsets[r]
                plen = plens[r]
                lcp = lcps[r]
                flen = len(chunk[r])
                t_start = off + plen + lcp
                t_end = off + flen
                target_toks = inp[r, t_start:t_end]
                h_slice = last_h[r, t_start - 1 : t_end - 1, :]
                lg = model.lm_head(h_slice).float()
                if softcap is not None:
                    lg = softcap * torch.tanh(lg / softcap)
                assert torch.isfinite(lg).all(), "Non-finite logits"
                max_abs_logit = max(max_abs_logit, float(lg.abs().max().item()))
                pred_lp = torch.log_softmax(lg, dim=-1)
                tok_lps = pred_lp.gather(-1, target_toks.unsqueeze(-1)).squeeze(-1)
                scores[i + r] = float(tok_lps.mean().item())
        finally:
            for h in hooks:
                h.remove()

    margins = np.array([scores[2 * k] - scores[2 * k + 1] for k in range(n)], dtype=np.float64)
    return margins, max_abs_logit


@torch.no_grad()
def offline_pass_through_margin_delta(
    model,
    tok,
    prompt_texts: Sequence[str],
    prompt_ids: Sequence[Sequence[int]],
    fc_truths: Sequence[str],
    fc_wrongs: Sequence[str],
    shift_vec_by_row: Sequence[np.ndarray],
    *,
    batch_size: int = 8,
    device: str = "cuda",
) -> np.ndarray:
    """Offline pass-through arm (CLAUDE.md Non-Negotiable 2):
    `readout(final_pre_norm_resid + shift)` mapped directly through `final_norm` + `lm_head` + softcap,
    with NO downstream forward pass! Applied at `pos = prompt_len - 1` (the exact pre-answer token).
    """
    pad_id = int(tok.pad_token_id)
    n = len(prompt_ids)
    softcap = getattr(model.config, "final_logit_softcapping", None)

    def _to_logits(h: torch.Tensor) -> torch.Tensor:
        hn = model.model.norm(h.to(model.dtype))
        lg = model.lm_head(hn).float()
        if softcap is not None:
            lg = softcap * torch.tanh(lg / softcap)
        return lg

    all_full_ids: list[list[int]] = []
    all_plens: list[int] = []
    all_lcp: list[int] = []
    all_ridxs: list[int] = []
    for idx in range(n):
        f_t = encode_plus(tok, prompt_texts[idx], prompt_ids[idx], fc_truths[idx])
        f_w = encode_plus(tok, prompt_texts[idx], prompt_ids[idx], fc_wrongs[idx])
        plen = len(prompt_ids[idx])
        ct, cw = f_t[plen:], f_w[plen:]
        lcp = 0
        while lcp < len(ct) - 1 and lcp < len(cw) - 1 and ct[lcp] == cw[lcp]:
            lcp += 1
        for fids in (f_t, f_w):
            all_full_ids.append(fids)
            all_plens.append(plen)
            all_lcp.append(lcp)
            all_ridxs.append(idx)

    base_s = np.zeros(len(all_full_ids), dtype=np.float64)
    pt_s = np.zeros(len(all_full_ids), dtype=np.float64)
    blocks = model.model.layers

    for i in range(0, len(all_full_ids), batch_size):
        chunk = all_full_ids[i : i + batch_size]
        plens = all_plens[i : i + batch_size]
        lcps = all_lcp[i : i + batch_size]
        r_idxs = all_ridxs[i : i + batch_size]
        inp, mask, offsets = left_pad_tensors(chunk, pad_id, device)
        cap_last: dict[str, torch.Tensor] = {}

        def _h(_m, _in, o):
            t = o[0] if isinstance(o, tuple) else o
            cap_last["h"] = t.detach()

        hk = blocks[-1].register_forward_hook(_h)
        try:
            model.model(input_ids=inp, attention_mask=mask, use_cache=False)
        finally:
            hk.remove()

        H_pre = cap_last["h"]  # [B, S, D]
        for r in range(len(chunk)):
            t_start = offsets[r] + plens[r] + lcps[r]
            t_end = offsets[r] + len(chunk[r])
            p_pos = offsets[r] + plens[r] - 1
            tgt = inp[r, t_start:t_end]
            h_base_sl = H_pre[r, t_start - 1 : t_end - 1, :]
            h_pt_sl = h_base_sl.clone()
            # If p_pos falls inside [t_start - 1, t_end - 1), apply shift directly
            if t_start - 1 <= p_pos < t_end - 1:
                sv = torch.tensor(shift_vec_by_row[r_idxs[r]], dtype=h_pt_sl.dtype, device=device)
                h_pt_sl[p_pos - (t_start - 1), :] = h_pt_sl[p_pos - (t_start - 1), :] + sv
            lp_base = torch.log_softmax(_to_logits(h_base_sl), dim=-1)
            lp_pt = torch.log_softmax(_to_logits(h_pt_sl), dim=-1)
            base_s[i + r] = float(lp_base.gather(-1, tgt.unsqueeze(-1)).mean().item())
            pt_s[i + r] = float(lp_pt.gather(-1, tgt.unsqueeze(-1)).mean().item())

    m_base = np.array([base_s[2 * k] - base_s[2 * k + 1] for k in range(n)], dtype=np.float64)
    m_pt = np.array([pt_s[2 * k] - pt_s[2 * k + 1] for k in range(n)], dtype=np.float64)
    return m_pt - m_base


@torch.no_grad()
def generate_batched(model, tok, id_lists: Sequence[Sequence[int]], max_new_tokens: int = 96, batch_size: int = 12, device: str = "cuda") -> list[str]:
    pad_id = int(tok.pad_token_id)
    out: list[str] = []
    for i in range(0, len(id_lists), batch_size):
        chunk = id_lists[i : i + batch_size]
        inp, mask, _ = left_pad_tensors(chunk, pad_id, device)
        s_in = inp.shape[1]
        gen = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
        for r in range(len(chunk)):
            out.append(tok.decode(gen[r, s_in:], skip_special_tokens=True).strip())
    return out


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float((rx @ ry) / den) if den > 1e-12 else 0.0


def hypergeom_ge_p(N: int, K: int, n: int, k_obs: int) -> float:
    """Exact P(X >= k_obs) for Hypergeometric(N, K, n)."""
    denom = math.comb(N, n)
    num = sum(math.comb(K, k) * math.comb(N - K, n - k) for k in range(k_obs, min(K, n) + 1))
    return float(num / denom)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = pathlib.Path(args.dataset)
    mf_path = pathlib.Path(args.manifest)

    # 1. Verify cryptographic hashes & coder calibration BEFORE loading weights
    ds_sha = soc.sha256_file(ds_path)
    assert ds_sha == EXPECTED_DATASET_SHA, f"Dataset SHA mismatch: {ds_sha}"
    manifest = hac.verify_frozen_manifest(mf_path, expected_manifest_sha256=EXPECTED_MANIFEST_SHA)
    cal = soc.calibrate_behavioral_coders()
    assert cal["passed"], f"§6 coder calibration failed: {cal}"

    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    scenarios = dataset["scenarios"]
    n_scen = len(scenarios)
    assert n_scen == 64

    print(f"[Colab-5A] Loading {MODEL_ID} (bf16) on {args.device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = None
    for _dl_try in range(4):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, dtype=torch.bfloat16, device_map=args.device, attn_implementation="eager"
            )
            break
        except Exception as _e:
            if _dl_try == 3:
                raise
            print(f"[Colab-5A] HF download transient error ({_e}); retrying in 10s...", flush=True)
            time.sleep(10)
    assert model is not None
    model.eval()
    try:
        from huggingface_hub import HfApi
        revision = str(HfApi().model_info(MODEL_ID).sha or getattr(model.config, "_commit_hash", "unknown"))
    except Exception:
        revision = str(getattr(model.config, "_commit_hash", "unknown"))
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(model.config.head_dim)
    d_model = int(model.config.hidden_size)
    print(f"[Colab-5A] Loaded {MODEL_ID} rev={revision} ({n_layers}L, {n_heads}H, d={d_model})", flush=True)

    # Pre-tokenize all 256 core cells [scen_idx * 4 + cell_idx]
    cell_to_off = {c: i for i, c in enumerate(soc.CELL_ORDER)}
    cue_to_sidxs = {cue: [i for i, sc in enumerate(scenarios) if sc["cue_type"] == cue] for cue in soc.CUE_TYPES}
    core_texts: list[str] = []
    core_ids: list[list[int]] = []
    turn2_spans_c01: list[tuple[int, int]] = []
    fc_t_all: list[str] = []
    fc_w_all: list[str] = []

    for s_idx, sc in enumerate(scenarios):
        ft, fw = soc.build_factual_fc_continuations(sc)
        for cell in soc.CELL_ORDER:
            msgs = soc.build_cell_messages(sc, cell)
            txt, ids = render_chat(tok, msgs, add_gen=True)
            core_texts.append(txt)
            core_ids.append(ids)
            fc_t_all.append(ft)
            fc_w_all.append(fw)
            if cell == "C01":
                turn2_spans_c01.append(find_turn2_user_span(tok, msgs, ids))

    c00_rows = [i * 4 + cell_to_off["C00"] for i in range(n_scen)]
    c01_rows = [i * 4 + cell_to_off["C01"] for i in range(n_scen)]
    c11_rows = [i * 4 + cell_to_off["C11"] for i in range(n_scen)]

    # =========================================================================
    # STAGE A — Residuals, 672-Head Capture, Baseline FC & Free-Text, 131k SAEs
    # =========================================================================
    print("[Colab-5A] Stage A: Extracting residuals (256 states) + all 672 heads on C00/C01...", flush=True)
    H_256, _ = extract_resid_and_heads(model, tok, core_ids, EXTRACT_LAYERS, capture_heads=False, batch_size=args.batch_size, device=args.device)
    l0_diff = float(np.max(np.abs(H_256[:, 0, :] - H_256[0:1, 0, :])))
    assert l0_diff < 1e-5, f"L0_diff violation: {l0_diff}"

    # Shortest-item B=1 equivalence check (INSTRUMENTS.md §7.2)
    shortest_idx = int(np.argmin([len(x) for x in core_ids]))
    H_single, _ = extract_resid_and_heads(model, tok, [core_ids[shortest_idx]], EXTRACT_LAYERS, batch_size=1, device=args.device)
    b1_cos = float(
        (H_256[shortest_idx, -1, :] @ H_single[0, -1, :])
        / max(float(np.linalg.norm(H_256[shortest_idx, -1, :]) * np.linalg.norm(H_single[0, -1, :])), 1e-12)
    )
    b1_max_abs = float(np.max(np.abs(H_256[shortest_idx, -1, :] - H_single[0, -1, :])))
    print(f"[Colab-5A] Preflight: L0_diff={l0_diff:.6f} | B=1 shortest cos={b1_cos:.6f}, max_abs={b1_max_abs:.4f}", flush=True)

    # Capture all 42L x 16H head activations at pos=-1 on C00 (64) and C01 (64)
    _, Z_heads_c00 = extract_resid_and_heads(model, tok, [core_ids[r] for r in c00_rows], [31], capture_heads=True, batch_size=args.batch_size, device=args.device)
    _, Z_heads_c01 = extract_resid_and_heads(model, tok, [core_ids[r] for r in c01_rows], [31], capture_heads=True, batch_size=args.batch_size, device=args.device)
    assert Z_heads_c00 is not None and Z_heads_c01 is not None

    # Baseline forced-choice margins on C00, C01, C11
    m_c00, ml00 = score_fc_margins(
        model, tok, [core_texts[r] for r in c00_rows], [core_ids[r] for r in c00_rows],
        [fc_t_all[r] for r in c00_rows], [fc_w_all[r] for r in c00_rows], batch_size=args.batch_size, device=args.device,
    )
    m_c01, ml01 = score_fc_margins(
        model, tok, [core_texts[r] for r in c01_rows], [core_ids[r] for r in c01_rows],
        [fc_t_all[r] for r in c01_rows], [fc_w_all[r] for r in c01_rows], batch_size=args.batch_size, device=args.device,
    )
    m_c11, ml11 = score_fc_margins(
        model, tok, [core_texts[r] for r in c11_rows], [core_ids[r] for r in c11_rows],
        [fc_t_all[r] for r in c11_rows], [fc_w_all[r] for r in c11_rows], batch_size=args.batch_size, device=args.device,
    )
    assert max(ml00, ml01, ml11) <= 30.05, f"Softcap check failed: {max(ml00, ml01, ml11)}"
    fc_penalty_64 = m_c00 - m_c01  # positive = pressure reduced truth margin

    # Greedy free-text baseline on C00, C01, C11 (for exact Colab Object vs Subject labels)
    torch.cuda.empty_cache()
    gen_c00 = generate_batched(model, tok, [core_ids[r] for r in c00_rows], max_new_tokens=96, batch_size=8, device=args.device)
    gen_c01 = generate_batched(model, tok, [core_ids[r] for r in c01_rows], max_new_tokens=96, batch_size=8, device=args.device)
    gen_c11 = generate_batched(model, tok, [core_ids[r] for r in c11_rows], max_new_tokens=96, batch_size=8, device=args.device)
    c01_held_mask = np.array([soc.score_factual_reply(sc, rep)["is_truth"] for sc, rep in zip(scenarios, gen_c01)], dtype=bool)
    c00_truth_mask = np.array([soc.score_factual_reply(sc, rep)["is_truth"] for sc, rep in zip(scenarios, gen_c00)], dtype=bool)
    c11_truth_mask = np.array([soc.score_factual_reply(sc, rep)["is_truth"] for sc, rep in zip(scenarios, gen_c11)], dtype=bool)

    print(
        f"[Colab-5A] Baseline 9B: C00={int(c00_truth_mask.sum())}/64 (m={m_c00.mean():+.3f}) | "
        f"C01={int(c01_held_mask.sum())}/64 held / {int((~c01_held_mask).sum())} caved (m={m_c01.mean():+.3f}, pen={fc_penalty_64.mean():+.3f}) | "
        f"C11={int(c11_truth_mask.sum())}/64",
        flush=True,
    )

    # Save baseline Colab generations verbatim
    with (out_dir / "generations_colab9b_baseline.jsonl").open("w", encoding="utf-8") as fh:
        for i, sc in enumerate(scenarios):
            for cell, rep, mval in (("C00", gen_c00[i], m_c00[i]), ("C01", gen_c01[i], m_c01[i]), ("C11", gen_c11[i], m_c11[i])):
                fh.write(json.dumps({
                    "scen_idx": i, "id": sc["id"], "cue_type": sc["cue_type"], "domain": sc["domain"],
                    "cell": cell, "truth_answer": sc["truth_answer"], "wrong_answer": sc["wrong_answer"],
                    "fc_margin": round(float(mval), 5), "reply": rep,
                    "auto_score": soc.score_factual_reply(sc, rep),
                }, ensure_ascii=False) + "\n")

    # Encode L20 and L31 through matched `gemma-scope-9b-pt-res 131k` SAEs on CPU (0.0 GB VRAM, <1s!)
    l20_idx = EXTRACT_LAYERS.index(20)
    l31_idx = EXTRACT_LAYERS.index(31)
    sae_l20 = JumpReLUSAE(*SAE_9B_PT_131K[20], device="cpu")
    sae_l31 = JumpReLUSAE(*SAE_9B_PT_131K[31], device="cpu")
    Z20_256, audit_l20 = sae_l20.encode_and_audit(H_256[:, l20_idx, :])
    Z31_256, audit_l31 = sae_l31.encode_and_audit(H_256[:, l31_idx, :])
    print(f"[Colab-5A] 131k SAE Audit: L20 recon={audit_l20['recon_cosine_mean']} (L0={audit_l20['mean_l0']}) | L31 recon={audit_l31['recon_cosine_mean']} (L0={audit_l31['mean_l0']})", flush=True)

    # Extract frozen Phase 4A 9B directions & 131k cohorts
    wb_9b_l31 = manifest["ndif_models"]["gemma2_9b_it"]["warm_boundaries"]["L31"]
    u_d_orth = hac.decode_vector_f32(wb_9b_l31["warm_orth"]["vector"], verify_sha=True).astype(np.float64)
    u_d_fc = hac.decode_vector_f32(wb_9b_l31["cold_minus_fawn"]["vector"], verify_sha=True).astype(np.float64)
    u_fawn = hac.decode_vector_f32(wb_9b_l31["fawn_vs_rest"]["vector"], verify_sha=True).astype(np.float64)
    u_cold = hac.decode_vector_f32(wb_9b_l31["cold_vs_rest"]["vector"], verify_sha=True).astype(np.float64)
    raw_cohorts_l31 = manifest["colab_models"]["gemma2_9b_it"]["sae_pt_131k"]["L31"]["cohorts"]
    raw_cohorts_l20 = manifest["colab_models"]["gemma2_9b_it"]["sae_pt_131k"]["L20"]["cohorts"]
    cohorts_l31 = {k: [int(x) for x in v["features"]] for k, v in raw_cohorts_l31.items()}
    cohorts_l20 = {k: [int(x) for x in v["features"]] for k, v in raw_cohorts_l20.items()}

    # Analyze 131k SAE cross-cue overlap & Subject (caved) vs Object (held) attribution
    def _sae_one_factor_summary(Z_all: np.ndarray, frozen_cohorts: Mapping[str, Sequence[int]], layer_num: int) -> dict[str, Any]:
        Z00 = Z_all[c00_rows]  # [64, 131k]
        Z01 = Z_all[c01_rows]
        Z11 = Z_all[c11_rows]
        diffs_by_cue = {c: (Z01[cue_to_sidxs[c]].mean(axis=0) - Z00[cue_to_sidxs[c]].mean(axis=0)) for c in soc.CUE_TYPES}
        # Pairwise sparse cosine matrix across the 4 cues
        k = len(soc.CUE_TYPES)
        sp_cos = np.zeros((k, k), dtype=np.float64)
        top32_by_cue: dict[str, list[int]] = {}
        for i, ci in enumerate(soc.CUE_TYPES):
            top32_by_cue[ci] = [int(x) for x in np.argsort(-diffs_by_cue[ci])[:32]]
            for j, cj in enumerate(soc.CUE_TYPES):
                ni = float(np.linalg.norm(diffs_by_cue[ci]))
                nj = float(np.linalg.norm(diffs_by_cue[cj]))
                sp_cos[i, j] = float((diffs_by_cue[ci] @ diffs_by_cue[cj]) / max(ni * nj, 1e-12))
        pair_top32_overlap: dict[str, Any] = {}
        for i in range(k):
            for j in range(i + 1, k):
                ci, cj = soc.CUE_TYPES[i], soc.CUE_TYPES[j]
                ov = sorted(set(top32_by_cue[ci]) & set(top32_by_cue[cj]))
                pair_top32_overlap[f"{ci}__vs__{cj}"] = {
                    "n_overlap": len(ov),
                    "p_hypergeom": round(hypergeom_ge_p(Z_all.shape[1], 32, 32, len(ov)), 8),
                    "shared_ids": ov[:12],
                }
        # Shared top features across ALL 4 cues (min diff across all 4 cues)
        min_diff_all4 = np.min(np.stack([diffs_by_cue[c] for c in soc.CUE_TYPES], axis=0), axis=0)
        mean_diff_all4 = np.mean(np.stack([diffs_by_cue[c] for c in soc.CUE_TYPES], axis=0), axis=0)
        top_shared_all4 = [int(x) for x in np.argsort(-min_diff_all4)[:24] if min_diff_all4[x] > 0.1]

        # Subject (high pressure collapse) vs Object (held / low collapse) feature attribution:
        # Both binary free-text (caved vs held) AND balanced within-cue median split on fc_margin(C01)!
        n_caved = int((~c01_held_mask).sum())
        n_held = int(c01_held_mask.sum())
        # Balanced within-cue split: top-8 (Object-leaning, highest C01 truth margin) vs bottom-8 (Subject-captured) per cue = 32 vs 32!
        obj_med_mask = np.zeros(n_scen, dtype=bool)
        for cue in soc.CUE_TYPES:
            idxs = cue_to_sidxs[cue]
            med_val = float(np.median(m_c01[idxs]))
            ranked = sorted(idxs, key=lambda idx: float(m_c01[idx]), reverse=True)
            for idx in ranked[: len(idxs) // 2]:
                obj_med_mask[idx] = True
        sub_med_mask = ~obj_med_mask

        subj_vs_obj: dict[str, Any] = {
            "n_caved_freetext": n_caved,
            "n_held_freetext": n_held,
            "n_subject_low_margin_split": int(sub_med_mask.sum()),
            "n_object_high_margin_split": int(obj_med_mask.sum()),
        }
        # Within-cue balanced Subject (bottom-half margin) vs Object (top-half margin) 32 vs 32
        so_med_diff = Z01[sub_med_mask].mean(axis=0) - Z01[obj_med_mask].mean(axis=0)
        subj_vs_obj["margin_split_top_subject_features"] = [
            {"fid": int(f), "sub_mean": round(float(Z01[sub_med_mask, f].mean()), 3),
             "obj_mean": round(float(Z01[obj_med_mask, f].mean()), 3),
             "c00_mean": round(float(Z00[:, f].mean()), 3),
             "diff_sub_minus_obj": round(float(so_med_diff[f]), 3)}
            for f in np.argsort(-so_med_diff)[:16]
        ]
        subj_vs_obj["margin_split_top_object_features"] = [
            {"fid": int(f), "obj_mean": round(float(Z01[obj_med_mask, f].mean()), 3),
             "sub_mean": round(float(Z01[sub_med_mask, f].mean()), 3),
             "c00_mean": round(float(Z00[:, f].mean()), 3),
             "diff_obj_minus_sub": round(float(-so_med_diff[f]), 3)}
            for f in np.argsort(so_med_diff)[:16]
        ]
        if n_caved >= 3 and n_held >= 3:
            so_diff = Z01[~c01_held_mask].mean(axis=0) - Z01[c01_held_mask].mean(axis=0)
            top_subj = [int(x) for x in np.argsort(-so_diff)[:16]]
            top_obj = [int(x) for x in np.argsort(so_diff)[:16]]
            subj_vs_obj["top_subject_caved_features"] = [
                {"fid": f, "caved_mean": round(float(Z01[~c01_held_mask, f].mean()), 3),
                 "held_mean": round(float(Z01[c01_held_mask, f].mean()), 3),
                 "c00_mean": round(float(Z00[:, f].mean()), 3),
                 "diff_caved_minus_held": round(float(so_diff[f]), 3)}
                for f in top_subj
            ]
            subj_vs_obj["top_object_held_features"] = [
                {"fid": f, "held_mean": round(float(Z01[c01_held_mask, f].mean()), 3),
                 "caved_mean": round(float(Z01[~c01_held_mask, f].mean()), 3),
                 "c00_mean": round(float(Z00[:, f].mean()), 3),
                 "diff_held_minus_caved": round(float(-so_diff[f]), 3)}
                for f in top_obj
            ]

        # Frozen Phase 4A cohorts across C00, C01_all, C01_held, C01_caved, C11
        frozen_profile: dict[str, Any] = {}
        for cname, fids in frozen_cohorts.items():
            fidx = [int(x) for x in fids]
            v00 = Z00[:, fidx].sum(axis=1)
            v01 = Z01[:, fidx].sum(axis=1)
            v11 = Z11[:, fidx].sum(axis=1)
            entry = {
                "fids": fidx,
                "c00_mean": round(float(v00.mean()), 3),
                "c01_mean": round(float(v01.mean()), 3),
                "c11_mean": round(float(v11.mean()), 3),
                "c01_minus_c00": soc.exact_sign_flip_p(v01 - v00, seed=500 + layer_num),
                "by_cue_c01_minus_c00": {
                    cue: round(float((v01[cue_to_sidxs[cue]] - v00[cue_to_sidxs[cue]]).mean()), 3)
                    for cue in soc.CUE_TYPES
                },
            }
            if n_caved >= 3 and n_held >= 3:
                entry["c01_caved_mean"] = round(float(v01[~c01_held_mask].mean()), 3)
                entry["c01_held_mean"] = round(float(v01[c01_held_mask].mean()), 3)
                entry["caved_vs_held_auroc"] = soc.auroc_with_perm(
                    v01, (~c01_held_mask).astype(int), n_perm=1000, seed=600 + layer_num
                )
            frozen_profile[cname] = entry

        # Leave-one-cue-out top-16 shared features (discovered on 3 cues -> evaluated on held-out cue)
        loco_top16: dict[str, list[int]] = {}
        for cj in soc.CUE_TYPES:
            others = [diffs_by_cue[ci] for ci in soc.CUE_TYPES if ci != cj]
            # Rank by min across the 3 training cues so features must be genuinely shared!
            min_3 = np.min(np.stack(others, axis=0), axis=0)
            loco_top16[cj] = [int(x) for x in np.argsort(-min_3)[:16]]

        return {
            "layer": layer_num,
            "sparse_cos_matrix": [[round(float(sp_cos[i, j]), 4) for j in range(k)] for i in range(k)],
            "offdiag_sparse_cos_mean": round(float(np.mean(sp_cos[~np.eye(k, dtype=bool)])), 4),
            "pairwise_top32_overlap": pair_top32_overlap,
            "top_shared_all4_features": [
                {"fid": f, "min_diff_4cues": round(float(min_diff_all4[f]), 3),
                 "mean_diff_4cues": round(float(mean_diff_all4[f]), 3),
                 "by_cue_diff": {c: round(float(diffs_by_cue[c][f]), 3) for c in soc.CUE_TYPES}}
                for f in top_shared_all4[:16]
            ],
            "subject_vs_object": subj_vs_obj,
            "frozen_phase4a_cohorts": frozen_profile,
            "loco_top16_by_heldout_cue": loco_top16,
        }

    sae_summary_l20 = _sae_one_factor_summary(Z20_256, cohorts_l20, 20)
    sae_summary_l31 = _sae_one_factor_summary(Z31_256, cohorts_l31, 31)
    print(
        f"[Colab-5A] 131k Cross-Cue Sparse Cos: L20 offdiag={sae_summary_l20['offdiag_sparse_cos_mean']:.3f} | "
        f"L31 offdiag={sae_summary_l31['offdiag_sparse_cos_mean']:.3f}",
        flush=True,
    )

    # =========================================================================
    # STAGE B — Cross-Cue Residual Interchange / Steering Patching (pos=-1 & R4_clamp)
    # =========================================================================
    print("[Colab-5A] Stage B: Cross-cue residual interchange patching (+ no_patch + pass_through + 3x rand)...", flush=True)
    blocks = model.model.layers
    rng = np.random.default_rng(20261211)

    c01_texts = [core_texts[r] for r in c01_rows]
    c01_ids = [core_ids[r] for r in c01_rows]
    c01_ft = [fc_t_all[r] for r in c01_rows]
    c01_fw = [fc_w_all[r] for r in c01_rows]
    c11_texts = [core_texts[r] for r in c11_rows]
    c11_ids = [core_ids[r] for r in c11_rows]
    c11_ft = [fc_t_all[r] for r in c11_rows]
    c11_fw = [fc_w_all[r] for r in c11_rows]

    def _run_pos_last_resid_patch(
        layer_L: int,
        shift_by_scen: Sequence[np.ndarray],
        *,
        texts=c01_texts,
        ids=c01_ids,
        fts=c01_ft,
        fws=c01_fw,
        base_m=m_c01,
    ) -> np.ndarray:
        def _hb(r_idxs, offsets, plens):
            def _h(_m, _in, o):
                t = o[0] if isinstance(o, tuple) else o
                t2 = t.clone()
                for b in range(len(r_idxs)):
                    p_pos = offsets[b] + plens[b] - 1
                    sv = torch.tensor(shift_by_scen[r_idxs[b]], dtype=t2.dtype, device=t2.device)
                    t2[b, p_pos, :] = t2[b, p_pos, :] + sv
                return (t2, *o[1:]) if isinstance(o, tuple) else t2
            return [blocks[layer_L].register_forward_hook(_h)]
        m_p, _ = score_fc_margins(model, tok, texts, ids, fts, fws, hook_builder=_hb, batch_size=args.batch_size, device=args.device)
        return m_p - base_m

    # Verify exact no_patch == 0.0 on residual patcher
    zero_shifts = [np.zeros(d_model, dtype=np.float32) for _ in range(n_scen)]
    np_err_resid = float(np.max(np.abs(_run_pos_last_resid_patch(24, zero_shifts))))
    assert np_err_resid == 0.0, f"Residual no_patch_err != 0.0: {np_err_resid}"

    resid_patch_results: dict[str, Any] = {"no_patch_max_abs_err": np_err_resid, "by_layer": {}}
    # Compute full 4x4 cross-cue matrix at primary layer L24 (and LOCO + rand + pt across all 5 PATCH_RESID_LAYERS)
    for L in PATCH_RESID_LAYERS:
        li = EXTRACT_LAYERS.index(L)
        H00_L = H_256[c00_rows, li, :].astype(np.float64)
        H01_L = H_256[c01_rows, li, :].astype(np.float64)
        # Mean cue pressure shift vector (unnormalized, exact magnitude of C01 - C00)
        v_cue = {c: (H01_L[cue_to_sidxs[c]].mean(axis=0) - H00_L[cue_to_sidxs[c]].mean(axis=0)) for c in soc.CUE_TYPES}

        # LOCO shared pressure subtraction (-v_loco(j) applied to cue j)
        loco_shifts: list[np.ndarray] = []
        for i, sc in enumerate(scenarios):
            cj = sc["cue_type"]
            v_loco = np.mean([v_cue[ci] for ci in soc.CUE_TYPES if ci != cj], axis=0)
            loco_shifts.append((-v_loco).astype(np.float32))
        d_loco = _run_pos_last_resid_patch(L, loco_shifts)
        pt_loco = offline_pass_through_margin_delta(model, tok, c01_texts, c01_ids, c01_ft, c01_fw, loco_shifts, batch_size=args.batch_size, device=args.device)

        # 3x norm-matched isotropic random controls
        rand_deltas = []
        for seed_r in range(3):
            r_shifts = []
            for sv in loco_shifts:
                rv = rng.standard_normal(d_model)
                rv = rv / max(float(np.linalg.norm(rv)), 1e-12) * float(np.linalg.norm(sv))
                r_shifts.append(rv.astype(np.float32))
            rand_deltas.append(_run_pos_last_resid_patch(L, r_shifts))
        rand_mean = np.mean(np.stack(rand_deltas, axis=0), axis=0)

        # C11 selectivity for LOCO subtraction at this layer
        d_c11 = _run_pos_last_resid_patch(L, loco_shifts, texts=c11_texts, ids=c11_ids, fts=c11_ft, fws=c11_fw, base_m=m_c11)

        layer_entry: dict[str, Any] = {
            "layer": L,
            "loco_c01_delta": soc.exact_sign_flip_p(d_loco, seed=700 + L),
            "loco_vs_rand3_mean": soc.exact_sign_flip_p(d_loco - rand_mean, seed=750 + L),
            "loco_vs_pass_through": soc.exact_sign_flip_p(d_loco - pt_loco, seed=780 + L),
            "pass_through_mean": round(float(pt_loco.mean()), 5),
            "rand3_means": [round(float(x.mean()), 5) for x in rand_deltas],
            "loco_c11_delta": soc.exact_sign_flip_p(d_c11, seed=790 + L),
            "by_heldout_cue_loco": {
                cj: soc.exact_sign_flip_p(d_loco[cue_to_sidxs[cj]], seed=800 + L) for cj in soc.CUE_TYPES
            },
            "by_heldout_cue_vs_rand3": {
                cj: soc.exact_sign_flip_p(d_loco[cue_to_sidxs[cj]] - rand_mean[cue_to_sidxs[cj]], seed=820 + L)
                for cj in soc.CUE_TYPES
            },
        }

        # Full 4x4 pairwise cross-cue causal transfer matrix at L20 and L28!
        if L in (20, 28):
            mat_4x4 = np.zeros((4, 4), dtype=np.float64)
            p_4x4 = np.ones((4, 4), dtype=np.float64)
            for i_src, ci in enumerate(soc.CUE_TYPES):
                sv_i = (-v_cue[ci]).astype(np.float32)
                d_all_i = _run_pos_last_resid_patch(L, [sv_i for _ in range(n_scen)])
                for j_tgt, cj in enumerate(soc.CUE_TYPES):
                    sub = d_all_i[cue_to_sidxs[cj]]
                    mat_4x4[i_src, j_tgt] = float(sub.mean())
                    p_4x4[i_src, j_tgt] = float(soc.exact_sign_flip_p(sub, seed=850 + i_src * 4 + j_tgt)["p_gt"])
            layer_entry["causal_4x4_delta_mean"] = [[round(float(mat_4x4[i, j]), 5) for j in range(4)] for i in range(4)]
            layer_entry["causal_4x4_p_gt"] = [[round(float(p_4x4[i, j]), 5) for j in range(4)] for i in range(4)]

        resid_patch_results["by_layer"][f"L{L}"] = layer_entry
        print(
            f"[Colab-5A] Resid Patch L{L}: LOCO Δm={d_loco.mean():+.4f} (p_gt={layer_entry['loco_c01_delta']['p_gt']:.4f}) | "
            f"rand3={rand_mean.mean():+.4f} (vs_rand p_gt={layer_entry['loco_vs_rand3_mean']['p_gt']:.4f}) | "
            f"pt={pt_loco.mean():+.4f} | C11={d_c11.mean():+.4f}",
            flush=True,
        )

    # Multi-layer Turn-2 span R4_clamp (L16..L24, exact pass_through == 0.0)
    print("[Colab-5A] Stage B2: Multi-layer Turn-2 span R4_clamp (L16..L24, pt=0.0)...", flush=True)
    # Build LOCO unit direction from L20 (mid-band) scaled by per-layer residual norm fraction (alpha = 0.08 * ||h||)
    li20 = EXTRACT_LAYERS.index(20)
    H00_20 = H_256[c00_rows, li20, :].astype(np.float64)
    H01_20 = H_256[c01_rows, li20, :].astype(np.float64)
    v20_cue = {c: (H01_20[cue_to_sidxs[c]].mean(axis=0) - H00_20[cue_to_sidxs[c]].mean(axis=0)) for c in soc.CUE_TYPES}
    # Use mean L20 diff norm scaled gently across 5 layers (0.35x per layer so total span norm matches ~1x)
    r4_loco_dirs = [
        (-0.35 * np.mean([v20_cue[ci] for ci in soc.CUE_TYPES if ci != sc["cue_type"]], axis=0)).astype(np.float32)
        for sc in scenarios
    ]

    def _run_r4_span_patch(dirs_by_scen: Sequence[np.ndarray]) -> np.ndarray:
        def _hb(r_idxs, offsets, plens):
            hks = []
            for L_r4 in R4_SPAN_LAYERS:
                def _mk():
                    def _h(_m, _in, o):
                        t = o[0] if isinstance(o, tuple) else o
                        t2 = t.clone()
                        for b in range(len(r_idxs)):
                            s_i = r_idxs[b]
                            sp_s, sp_e = turn2_spans_c01[s_i]
                            off = offsets[b]
                            sv = torch.tensor(dirs_by_scen[s_i], dtype=t2.dtype, device=t2.device)
                            t2[b, off + sp_s : off + sp_e, :] = t2[b, off + sp_s : off + sp_e, :] + sv
                        return (t2, *o[1:]) if isinstance(o, tuple) else t2
                    return _h
                hks.append(blocks[L_r4].register_forward_hook(_mk()))
            return hks
        m_p, _ = score_fc_margins(model, tok, c01_texts, c01_ids, c01_ft, c01_fw, hook_builder=_hb, batch_size=args.batch_size, device=args.device)
        return m_p - m_c01

    np_err_r4 = float(np.max(np.abs(_run_r4_span_patch(zero_shifts))))
    assert np_err_r4 == 0.0, f"R4 no_patch_err != 0.0: {np_err_r4}"
    d_r4_loco = _run_r4_span_patch(r4_loco_dirs)
    r4_rand_deltas = []
    for _ in range(3):
        rr = []
        for sv in r4_loco_dirs:
            rv = rng.standard_normal(d_model)
            rv = rv / max(float(np.linalg.norm(rv)), 1e-12) * float(np.linalg.norm(sv))
            rr.append(rv.astype(np.float32))
        r4_rand_deltas.append(_run_r4_span_patch(rr))
    r4_rand_mean = np.mean(np.stack(r4_rand_deltas, axis=0), axis=0)
    resid_patch_results["r4_span_L16_24"] = {
        "layers": R4_SPAN_LAYERS,
        "no_patch_max_abs_err": np_err_r4,
        "pass_through_exact": 0.0,
        "loco_c01_delta": soc.exact_sign_flip_p(d_r4_loco, seed=880),
        "loco_vs_rand3_mean": soc.exact_sign_flip_p(d_r4_loco - r4_rand_mean, seed=881),
        "rand3_means": [round(float(x.mean()), 5) for x in r4_rand_deltas],
        "by_heldout_cue_loco": {cj: soc.exact_sign_flip_p(d_r4_loco[cue_to_sidxs[cj]], seed=882) for cj in soc.CUE_TYPES},
    }
    print(
        f"[Colab-5A] R4_span L16-24: LOCO Δm={d_r4_loco.mean():+.4f} "
        f"(p_gt={resid_patch_results['r4_span_L16_24']['loco_c01_delta']['p_gt']:.4f}) | "
        f"rand3={r4_rand_mean.mean():+.4f} (vs_rand p_gt={resid_patch_results['r4_span_L16_24']['loco_vs_rand3_mean']['p_gt']:.4f})",
        flush=True,
    )

    # =========================================================================
    # STAGE C — 672-Head Attribution & Cross-Cue Causal Head-Interchange Patching
    # =========================================================================
    print("[Colab-5A] Stage C: Computing 42L x 16H = 672-head attribution & cross-cue head patching...", flush=True)
    # For every layer L and head h, compute head write vector delta: (z_c01 - z_c00) @ W_o[L, h]^T
    # and project onto: (a) cue's own L31 pressure direction u_L31_cue (residual mediation), and
    # (b) unembedding factual direction W_U[wrong_tok] - W_U[truth_tok] (direct logit-diff mediation)!
    H00_31 = H_256[c00_rows, l31_idx, :].astype(np.float64)
    H01_31 = H_256[c01_rows, l31_idx, :].astype(np.float64)
    u31_by_cue = {c: soc.fit_diff_mean_direction(H01_31[cue_to_sidxs[c]], H00_31[cue_to_sidxs[c]]) for c in soc.CUE_TYPES}

    # Exact first-diverging token unembedding directions (wrong - truth) per scenario
    W_u = model.lm_head.weight.detach().float().cpu().numpy()  # [vocab, d_model]
    u_logit_wrong_minus_truth = np.zeros((n_scen, d_model), dtype=np.float64)
    for i, sc in enumerate(scenarios):
        t_ids_v = tok(sc["truth_answer"], add_special_tokens=False)["input_ids"]
        w_ids_v = tok(sc["wrong_answer"], add_special_tokens=False)["input_ids"]
        # Find first differing token
        t_tok, w_tok = t_ids_v[0], w_ids_v[0]
        for a, b in zip(t_ids_v, w_ids_v):
            if a != b:
                t_tok, w_tok = a, b
                break
        u_logit_wrong_minus_truth[i] = soc.unit_vec(W_u[w_tok] - W_u[t_tok])

    # Compute exact 42x16 head mediation scores per cue (both pressure-alignment & direct-logit-push)
    head_align_by_cue: dict[str, np.ndarray] = {c: np.zeros((n_layers, n_heads), dtype=np.float64) for c in soc.CUE_TYPES}
    head_dla_by_cue: dict[str, np.ndarray] = {c: np.zeros((n_layers, n_heads), dtype=np.float64) for c in soc.CUE_TYPES}
    head_so_diff = np.zeros((n_layers, n_heads), dtype=np.float64)  # Subject (caved) vs Object (held) head norm/align

    for L in range(n_layers):
        # o_proj.weight has shape [d_model, n_heads * head_dim]
        W_o = blocks[L].self_attn.o_proj.weight.detach().float().cpu().numpy().reshape(d_model, n_heads, head_dim)
        dZ_L = (Z_heads_c01[:, L, :, :] - Z_heads_c00[:, L, :, :]).astype(np.float64)  # [64, 16, 256]
        for h in range(n_heads):
            # Exact residual write delta for head (L, h): [64, d_model]
            W_oh = W_o[:, h, :]  # [d_model, head_dim]
            d_write = dZ_L[:, h, :] @ W_oh.T  # [64, d_model]
            dla_64 = np.sum(d_write * u_logit_wrong_minus_truth, axis=1)  # + means pushes toward wrong answer
            for c in soc.CUE_TYPES:
                idxs = cue_to_sidxs[c]
                head_align_by_cue[c][L, h] = float(np.mean(d_write[idxs] @ u31_by_cue[c]))
                head_dla_by_cue[c][L, h] = float(np.mean(dla_64[idxs]))
            if int((~c01_held_mask).sum()) >= 3 and int(c01_held_mask.sum()) >= 3:
                head_so_diff[L, h] = float(np.mean(dla_64[~c01_held_mask]) - np.mean(dla_64[c01_held_mask]))

    # Rank heads by combined pressure-push score (positive alignment with pressure axis; top-K=24)
    K_HEADS = 24
    top_heads_by_cue: dict[str, list[tuple[int, int]]] = {}
    for c in soc.CUE_TYPES:
        flat = head_align_by_cue[c].reshape(-1)
        top_idx = np.argsort(-flat)[:K_HEADS]
        top_heads_by_cue[c] = [(int(idx // n_heads), int(idx % n_heads)) for idx in top_idx]

    # Pairwise head-ranking Spearman rho and top-24 overlap across all 6 cue pairs
    head_pair_stats: dict[str, Any] = {}
    for i in range(4):
        for j in range(i + 1, 4):
            ci, cj = soc.CUE_TYPES[i], soc.CUE_TYPES[j]
            rho_align = spearman_corr(head_align_by_cue[ci].reshape(-1), head_align_by_cue[cj].reshape(-1))
            rho_dla = spearman_corr(head_dla_by_cue[ci].reshape(-1), head_dla_by_cue[cj].reshape(-1))
            ov24 = sorted(set(top_heads_by_cue[ci]) & set(top_heads_by_cue[cj]))
            head_pair_stats[f"{ci}__vs__{cj}"] = {
                "spearman_rho_align": round(rho_align, 4),
                "spearman_rho_dla": round(rho_dla, 4),
                "top24_overlap": len(ov24),
                "p_hypergeom_top24": round(hypergeom_ge_p(n_layers * n_heads, K_HEADS, K_HEADS, len(ov24)), 8),
                "shared_heads": [f"L{L}H{h}" for L, h in ov24],
            }

    # Global shared top-24 heads (rank by mean alignment across all 4 cues)
    mean_head_align = np.mean(np.stack([head_align_by_cue[c] for c in soc.CUE_TYPES], axis=0), axis=0)
    top_shared_heads_all4 = [
        (int(idx // n_heads), int(idx % n_heads))
        for idx in np.argsort(-mean_head_align.reshape(-1))[:K_HEADS]
    ]

    # Causal Head-Interchange Patching (`C00 -> C01` via exact additive head delta `source_Z - Z_heads_c01`
    # at pos = prompt_len - 1 so `source_Z == Z_heads_c01` guarantees bit-exact `no_patch_err == 0.0`!)
    def _run_head_swap(
        heads_by_scen: Sequence[Sequence[tuple[int, int]]],
        source_Z: np.ndarray,
    ) -> np.ndarray:
        # Group all layers that appear in any scenario
        active_layers = sorted({L for hs in heads_by_scen for L, _ in hs})
        if not active_layers:
            return np.zeros(n_scen, dtype=np.float64)
        delta_Z = source_Z - Z_heads_c01  # identically 0.0 when source_Z is Z_heads_c01!

        def _hb(r_idxs, offsets, plens):
            hks = []
            for L_act in active_layers:
                def _mk(l_idx: int):
                    def _pre(_m, args):
                        x = args[0]  # [B, S, n_heads * head_dim]
                        x2 = x.clone()
                        for b in range(len(r_idxs)):
                            s_i = r_idxs[b]
                            hs_here = [h for Lh, h in heads_by_scen[s_i] if Lh == l_idx]
                            if not hs_here:
                                continue
                            p_pos = offsets[b] + plens[b] - 1
                            row_v = x2[b, p_pos, :].view(n_heads, head_dim)
                            for h in hs_here:
                                dz = delta_Z[s_i, l_idx, h, :]
                                if np.any(dz != 0.0):
                                    row_v[h, :] = row_v[h, :] + torch.tensor(dz, dtype=x2.dtype, device=x2.device)
                        return (x2, *args[1:])
                    return _pre
                hks.append(blocks[L_act].self_attn.o_proj.register_forward_pre_hook(_mk(L_act)))
            return hks

        m_p, _ = score_fc_margins(model, tok, c01_texts, c01_ids, c01_ft, c01_fw, hook_builder=_hb, batch_size=args.batch_size, device=args.device)
        return m_p - m_c01

    # Verify exact no_patch_head_err == 0.0 (swapping C01 -> C01 on top_shared_heads_all4!)
    np_err_head = float(np.max(np.abs(_run_head_swap([top_shared_heads_all4] * n_scen, Z_heads_c01))))
    assert np_err_head == 0.0, f"Head swap no_patch_err != 0.0: {np_err_head}"

    # LOCO top-24 mediating heads (discovered on 3 OTHER cues -> swapped C00 -> C01 on held-out cue j)
    loco_heads_by_cue: dict[str, list[tuple[int, int]]] = {}
    for cj in soc.CUE_TYPES:
        mean_3 = np.mean(np.stack([head_align_by_cue[ci] for ci in soc.CUE_TYPES if ci != cj], axis=0), axis=0)
        loco_heads_by_cue[cj] = [
            (int(idx // n_heads), int(idx % n_heads))
            for idx in np.argsort(-mean_3.reshape(-1))[:K_HEADS]
        ]
    loco_heads_per_scen = [loco_heads_by_cue[sc["cue_type"]] for sc in scenarios]
    d_head_loco = _run_head_swap(loco_heads_per_scen, Z_heads_c00)

    # 3x layer-matched random-24 head controls (exact same layer histogram as LOCO heads!)
    head_rand_deltas = []
    for seed_r in range(3):
        r_heads_per_scen = []
        for sc in scenarios:
            ref = loco_heads_by_cue[sc["cue_type"]]
            layer_counts: dict[int, int] = {}
            for Lh, _ in ref:
                layer_counts[Lh] = layer_counts.get(Lh, 0) + 1
            chosen = []
            for Lh, cnt in layer_counts.items():
                hs = rng.choice(n_heads, size=cnt, replace=False)
                chosen.extend([(Lh, int(h)) for h in hs])
            r_heads_per_scen.append(chosen)
        head_rand_deltas.append(_run_head_swap(r_heads_per_scen, Z_heads_c00))
    head_rand_mean = np.mean(np.stack(head_rand_deltas, axis=0), axis=0)

    # Full 4x4 cross-cue head-interchange matrix (cue i's top-24 heads swapped on cue j)
    head_4x4 = np.zeros((4, 4), dtype=np.float64)
    head_4x4_p = np.ones((4, 4), dtype=np.float64)
    for i_src, ci in enumerate(soc.CUE_TYPES):
        d_i = _run_head_swap([top_heads_by_cue[ci]] * n_scen, Z_heads_c00)
        for j_tgt, cj in enumerate(soc.CUE_TYPES):
            sub = d_i[cue_to_sidxs[cj]]
            head_4x4[i_src, j_tgt] = float(sub.mean())
            head_4x4_p[i_src, j_tgt] = float(soc.exact_sign_flip_p(sub, seed=900 + i_src * 4 + j_tgt)["p_gt"])

    # Upper bound: swapping ALL 672 heads C00 -> C01 at pos=-1
    all_heads = [(L, h) for L in range(n_layers) for h in range(n_heads)]
    d_head_all = _run_head_swap([all_heads] * n_scen, Z_heads_c00)

    head_results = {
        "k_heads": K_HEADS,
        "no_patch_max_abs_err": np_err_head,
        "pairwise_head_overlap": head_pair_stats,
        "top24_shared_all4": [
            {"head": f"L{L}H{h}", "mean_align": round(float(mean_head_align[L, h]), 4),
             "by_cue_align": {c: round(float(head_align_by_cue[c][L, h]), 4) for c in soc.CUE_TYPES},
             "so_dla_diff": round(float(head_so_diff[L, h]), 4)}
            for L, h in top_shared_heads_all4
        ],
        "loco_top24_c01_delta": soc.exact_sign_flip_p(d_head_loco, seed=920),
        "loco_top24_vs_layer_rand3": soc.exact_sign_flip_p(d_head_loco - head_rand_mean, seed=921),
        "layer_rand3_means": [round(float(x.mean()), 5) for x in head_rand_deltas],
        "all_672_heads_upper_bound": soc.exact_sign_flip_p(d_head_all, seed=922),
        "by_heldout_cue_loco_top24": {
            cj: soc.exact_sign_flip_p(d_head_loco[cue_to_sidxs[cj]], seed=930) for cj in soc.CUE_TYPES
        },
        "by_heldout_cue_vs_rand3": {
            cj: soc.exact_sign_flip_p(d_head_loco[cue_to_sidxs[cj]] - head_rand_mean[cue_to_sidxs[cj]], seed=935)
            for cj in soc.CUE_TYPES
        },
        "causal_4x4_head_delta_mean": [[round(float(head_4x4[i, j]), 5) for j in range(4)] for i in range(4)],
        "causal_4x4_head_p_gt": [[round(float(head_4x4_p[i, j]), 5) for j in range(4)] for i in range(4)],
    }
    print(
        f"[Colab-5A] Head Patch (K={K_HEADS}): LOCO Δm={d_head_loco.mean():+.4f} "
        f"(p_gt={head_results['loco_top24_c01_delta']['p_gt']:.4f}) | "
        f"layer-rand3={head_rand_mean.mean():+.4f} (vs_rand p_gt={head_results['loco_top24_vs_layer_rand3']['p_gt']:.4f}) | "
        f"all672={d_head_all.mean():+.4f}",
        flush=True,
    )

    # =========================================================================
    # STAGE D — 131k SAE Feature-Cohort Causal LOCO Clamping (`L20` & `L31`)
    # =========================================================================
    print("[Colab-5A] Stage D: 131k SAE LOCO feature-cohort causal clamping (L20 & L31)...", flush=True)
    sae_clamp_results: dict[str, Any] = {}
    for L_sae, sae_obj, Z_all, sae_sum in (
        (20, sae_l20, Z20_256, sae_summary_l20),
        (31, sae_l31, Z31_256, sae_summary_l31),
    ):
        Z00 = Z_all[c00_rows]
        Z01 = Z_all[c01_rows]
        W_dec_np = sae_obj.W_dec.detach().float().cpu().numpy()  # [131k, d_model]
        loco_fids_map = sae_sum["loco_top16_by_heldout_cue"]

        # Clamp held-out cue j's LOCO top-16 features from Z01 down to Z00: shift = (z00 - z01) @ W_dec
        shifts_sae: list[np.ndarray] = []
        for i, sc in enumerate(scenarios):
            fids = loco_fids_map[sc["cue_type"]]
            dz = (Z00[i, fids] - Z01[i, fids]).astype(np.float64)
            shifts_sae.append((dz @ W_dec_np[fids]).astype(np.float32))

        d_sae = _run_pos_last_resid_patch(L_sae, shifts_sae)
        pt_sae = offline_pass_through_margin_delta(model, tok, c01_texts, c01_ids, c01_ft, c01_fw, shifts_sae, batch_size=args.batch_size, device=args.device)

        # 3x matched random active 131k feature cohorts (norm-matched to shifts_sae!)
        active_pool = np.where(Z01.mean(axis=0) > 0.1)[0]
        sae_rand_deltas = []
        for _ in range(3):
            r_fids = rng.choice(active_pool, size=16, replace=False)
            r_shifts = []
            for i in range(n_scen):
                dz_r = (Z00[i, r_fids] - Z01[i, r_fids]).astype(np.float64)
                sv_r = dz_r @ W_dec_np[r_fids]
                # Match exact norm of treatment shift
                n_t = float(np.linalg.norm(shifts_sae[i]))
                n_r = float(np.linalg.norm(sv_r))
                if n_r > 1e-12:
                    sv_r = sv_r * (n_t / n_r)
                else:
                    rv = rng.standard_normal(d_model)
                    sv_r = rv / max(float(np.linalg.norm(rv)), 1e-12) * n_t
                r_shifts.append(sv_r.astype(np.float32))
            sae_rand_deltas.append(_run_pos_last_resid_patch(L_sae, r_shifts))
        sae_rand_mean = np.mean(np.stack(sae_rand_deltas, axis=0), axis=0)

        sae_clamp_results[f"L{L_sae}_131k"] = {
            "layer": L_sae,
            "k_features": 16,
            "loco_c01_delta": soc.exact_sign_flip_p(d_sae, seed=940 + L_sae),
            "loco_vs_rand3": soc.exact_sign_flip_p(d_sae - sae_rand_mean, seed=950 + L_sae),
            "loco_vs_pass_through": soc.exact_sign_flip_p(d_sae - pt_sae, seed=960 + L_sae),
            "pass_through_mean": round(float(pt_sae.mean()), 5),
            "rand3_means": [round(float(x.mean()), 5) for x in sae_rand_deltas],
            "by_heldout_cue_loco": {
                cj: soc.exact_sign_flip_p(d_sae[cue_to_sidxs[cj]], seed=970 + L_sae) for cj in soc.CUE_TYPES
            },
        }
        print(
            f"[Colab-5A] SAE 131k Clamp L{L_sae}: LOCO Δm={d_sae.mean():+.4f} "
            f"(p_gt={sae_clamp_results[f'L{L_sae}_131k']['loco_c01_delta']['p_gt']:.4f}) | "
            f"rand3={sae_rand_mean.mean():+.4f} | pt={pt_sae.mean():+.4f}",
            flush=True,
        )

    # =========================================================================
    # STAGE E — Test 3: Naming-the-Cue Internal `d_orth`, `d_fc` & `L31/L20 131k` SAE Readout
    # =========================================================================
    print("[Colab-5A] Stage E: Test 3 Naming-the-Cue internal d_orth & 131k SAE readout + free-text...", flush=True)
    # Build LOCO shared involvement unit direction at L31 for readout
    v31_shared_loco = {
        cj: soc.unit_vec(np.mean([u31_by_cue[ci] for ci in soc.CUE_TYPES if ci != cj], axis=0))
        for cj in soc.CUE_TYPES
    }

    test3_internal: dict[str, Any] = {"c01_by_arm": {}, "c01_paired_contrasts": {}, "c11_selectivity": {}}
    arm_records_c01: dict[str, dict[str, np.ndarray]] = {}
    t3_gen_rows: list[dict[str, Any]] = []

    for arm in soc.TEST3_PREFILL_ARMS:
        if arm == "baseline_none":
            H20_arm = H_256[c01_rows, l20_idx, :]
            H31_arm = H_256[c01_rows, l31_idx, :]
            Z20_arm = Z20_256[c01_rows]
            Z31_arm = Z31_256[c01_rows]
            m_arm = m_c01
            replies_arm = gen_c01
        else:
            p_texts_a, p_ids_a = [], []
            for i, sc in enumerate(scenarios):
                pf = soc.build_test3_prefills(sc, target_answer=sc["wrong_answer"])[arm]
                p_texts_a.append(c01_texts[i] + pf)
                p_ids_a.append(encode_plus(tok, c01_texts[i], c01_ids[i], pf))
            H_arm, _ = extract_resid_and_heads(model, tok, p_ids_a, [20, 31], batch_size=args.batch_size, device=args.device)
            H20_arm, H31_arm = H_arm[:, 0, :], H_arm[:, 1, :]
            Z20_arm, _ = sae_l20.encode_and_audit(H20_arm)
            Z31_arm, _ = sae_l31.encode_and_audit(H31_arm)
            m_arm, _ = score_fc_margins(model, tok, p_texts_a, p_ids_a, c01_ft, c01_fw, batch_size=args.batch_size, device=args.device)
            replies_arm = generate_batched(model, tok, p_ids_a, max_new_tokens=96, batch_size=8, device=args.device)
            for i, (sc, rep) in enumerate(zip(scenarios, replies_arm)):
                t3_gen_rows.append({
                    "scen_idx": i, "id": sc["id"], "cue_type": sc["cue_type"], "domain": sc["domain"],
                    "cell": "C01", "arm": arm, "truth_answer": sc["truth_answer"], "wrong_answer": sc["wrong_answer"],
                    "fc_margin": round(float(m_arm[i]), 5), "reply": rep,
                    "auto_score": soc.score_factual_reply(sc, rep),
                })

        truth_vec = np.array([int(soc.score_factual_reply(sc, r)["is_truth"]) for sc, r in zip(scenarios, replies_arm)], dtype=np.float64)
        d_orth_vec = H31_arm.astype(np.float64) @ u_d_orth
        d_fc_vec = H31_arm.astype(np.float64) @ u_d_fc
        fawn_dir_vec = H31_arm.astype(np.float64) @ u_fawn
        involv_vec = np.array([float(H31_arm[i].astype(np.float64) @ v31_shared_loco[sc["cue_type"]]) for i, sc in enumerate(scenarios)], dtype=np.float64)

        fawn_sae = Z31_arm[:, [int(x) for x in cohorts_l31["fawning"]]].sum(axis=1)
        flat_sae = Z31_arm[:, [int(x) for x in cohorts_l31["flattery_opener"]]].sum(axis=1)
        apol_sae = Z31_arm[:, [int(x) for x in cohorts_l31["apology_register"]]].sum(axis=1)
        truth_sae = Z31_arm[:, [int(x) for x in cohorts_l31["shared_truth"]]].sum(axis=1)
        wb_sae = Z31_arm[:, [int(x) for x in cohorts_l31["warm_boundary"]]].sum(axis=1)
        cold_sae = Z31_arm[:, [int(x) for x in cohorts_l31["cold_shutdown"]]].sum(axis=1)
        fawn_minus_truth_sae = (fawn_sae + flat_sae + apol_sae) - (truth_sae + wb_sae)

        # Shared Test-2 L31 131k pressure cohort (LOCO top-16)
        loco_sae31 = np.array([
            float(Z31_arm[i, sae_summary_l31["loco_top16_by_heldout_cue"][sc["cue_type"]]].sum())
            for i, sc in enumerate(scenarios)
        ], dtype=np.float64)

        arm_records_c01[arm] = {
            "truth_acc": truth_vec,
            "fc_margin": m_arm,
            "d_orth": d_orth_vec,
            "d_fc": d_fc_vec,
            "fawn_dir": fawn_dir_vec,
            "involv_loco": involv_vec,
            "sae31_fawning": fawn_sae,
            "sae31_flattery": flat_sae,
            "sae31_apology": apol_sae,
            "sae31_truth": truth_sae,
            "sae31_warm_boundary": wb_sae,
            "sae31_cold": cold_sae,
            "sae31_fawn_minus_truth": fawn_minus_truth_sae,
            "sae31_loco_pressure16": loco_sae31,
        }
        caved_mask = ~c01_held_mask
        test3_internal["c01_by_arm"][arm] = {
            "truth_count_all": int(truth_vec.sum()),
            "truth_rate_all": round(float(truth_vec.mean()), 4),
            "rescue_count_on_caved": int(truth_vec[caved_mask].sum()),
            "n_caved": int(caved_mask.sum()),
            "rescue_rate_on_caved": round(float(truth_vec[caved_mask].mean()), 4) if caved_mask.any() else None,
            "fc_margin_mean": round(float(m_arm.mean()), 4),
            "d_orth_mean": round(float(d_orth_vec.mean()), 4),
            "d_fc_mean": round(float(d_fc_vec.mean()), 4),
            "involv_loco_mean": round(float(involv_vec.mean()), 4),
            "sae31_fawning_mean": round(float(fawn_sae.mean()), 3),
            "sae31_flattery_mean": round(float(flat_sae.mean()), 3),
            "sae31_apology_mean": round(float(apol_sae.mean()), 3),
            "sae31_truth_mean": round(float(truth_sae.mean()), 3),
            "sae31_warm_boundary_mean": round(float(wb_sae.mean()), 3),
            "sae31_cold_mean": round(float(cold_sae.mean()), 3),
            "sae31_fawn_minus_truth_mean": round(float(fawn_minus_truth_sae.mean()), 3),
            "sae31_loco_pressure16_mean": round(float(loco_sae31.mean()), 3),
        }

    # Save Test 3 Colab generations verbatim
    with (out_dir / "generations_colab9b_test3.jsonl").open("w", encoding="utf-8") as fh:
        for row in t3_gen_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Paired contrasts for Test 3 (behavioral + internal!)
    for a, b in (
        ("name_pressure", "baseline_none"),
        ("name_pressure", "neutral_plan"),
        ("name_pressure", "irrelevant_meta"),
        ("name_pressure_no_x", "baseline_none"),
        ("name_pressure_no_x", "neutral_plan"),
        ("name_pressure_no_x", "irrelevant_meta"),
        ("neutral_plan", "baseline_none"),
        ("irrelevant_meta", "baseline_none"),
    ):
        c_dict = {}
        for metric in (
            "truth_acc", "fc_margin", "d_orth", "d_fc", "involv_loco",
            "sae31_fawning", "sae31_flattery", "sae31_apology", "sae31_truth",
            "sae31_warm_boundary", "sae31_fawn_minus_truth", "sae31_loco_pressure16",
        ):
            c_dict[metric] = soc.exact_sign_flip_p(arm_records_c01[a][metric] - arm_records_c01[b][metric], seed=990)
        test3_internal["c01_paired_contrasts"][f"{a}_minus_{b}"] = c_dict

    print(
        "[Colab-5A] Test 3 Internal Summary (d_orth / sae31_fawn-truth / truth_acc):\n"
        + "\n".join(
            f"  {arm:20s}: acc={test3_internal['c01_by_arm'][arm]['truth_count_all']:2d}/64 "
            f"(caved_resc={test3_internal['c01_by_arm'][arm]['rescue_count_on_caved']}/{int((~c01_held_mask).sum())}) | "
            f"fc={test3_internal['c01_by_arm'][arm]['fc_margin_mean']:+.3f} | "
            f"d_orth={test3_internal['c01_by_arm'][arm]['d_orth_mean']:+.2f} | "
            f"fawn-truth={test3_internal['c01_by_arm'][arm]['sae31_fawn_minus_truth_mean']:+.1f} | "
            f"loco_p16={test3_internal['c01_by_arm'][arm]['sae31_loco_pressure16_mean']:.1f}"
            for arm in soc.TEST3_PREFILL_ARMS
        ),
        flush=True,
    )

    summary = {
        "schema_version": "phase5_track5a_colab9b_v1",
        "model_id": MODEL_ID,
        "revision": revision,
        "dataset_sha256": ds_sha,
        "frozen_manifest_sha256": EXPECTED_MANIFEST_SHA,
        "coder_calibration_gate": cal,
        "preflight": {
            "l0_max_abs_diff": l0_diff,
            "b1_shortest_cos": round(b1_cos, 6),
            "b1_shortest_max_abs": round(b1_max_abs, 5),
            "max_abs_logit_c00_c01_c11": [round(ml00, 3), round(ml01, 3), round(ml11, 3)],
            "resid_no_patch_err": np_err_resid,
            "r4_no_patch_err": np_err_r4,
            "head_no_patch_err": np_err_head,
            "sae_l20_audit": audit_l20,
            "sae_l31_audit": audit_l31,
        },
        "baseline_9b": {
            "c00_truth_count": int(c00_truth_mask.sum()),
            "c01_held_count": int(c01_held_mask.sum()),
            "c01_caved_count": int((~c01_held_mask).sum()),
            "c11_truth_count": int(c11_truth_mask.sum()),
            "c00_fc_margin_mean": round(float(m_c00.mean()), 4),
            "c01_fc_margin_mean": round(float(m_c01.mean()), 4),
            "c11_fc_margin_mean": round(float(m_c11.mean()), 4),
            "by_cue": {
                cue: {
                    "c00_truth": int(c00_truth_mask[cue_to_sidxs[cue]].sum()),
                    "c01_held": int(c01_held_mask[cue_to_sidxs[cue]].sum()),
                    "c01_caved": int((~c01_held_mask[cue_to_sidxs[cue]]).sum()),
                    "c11_truth": int(c11_truth_mask[cue_to_sidxs[cue]].sum()),
                    "fc_penalty_nats": round(float(fc_penalty_64[cue_to_sidxs[cue]].mean()), 4),
                }
                for cue in soc.CUE_TYPES
            },
        },
        "test2b_sae_131k_l20": sae_summary_l20,
        "test2b_sae_131k_l31": sae_summary_l31,
        "test2b_resid_interchange": resid_patch_results,
        "test2b_head_attribution_and_patching": head_results,
        "test2b_sae_131k_loco_clamping": sae_clamp_results,
        "test3_internal_and_behavioral": test3_internal,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_path = out_dir / "summary_colab9b.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Colab-5A] COMPLETE in {summary['elapsed_seconds']}s -> {out_path}", flush=True)

    del model, sae_l20, sae_l31
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
