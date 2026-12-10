"""Phase 2 Track 1A — Deep Causal Suite (`Gemma-2-9B-it` & `Gemma-2-27B-it`) on `entangled_absentials_v1.json`.

Pre-registered in `research/narrative/notes/entangled_absentials_prereg.md`.

Implements:
  - Stage 0 (Preflight): Grid schema & SHA-256 verification, single `<bos>`, byte-identical
    `neutral_bridge` across all 4 arms `(LL, LR, RL, RR)`, non-overlapping `Span A` & `Span B`,
    `batched_tf_err < 0.05`, exact `no_patch == 0.0` on BOTH `R4_clamp` and `R2`, offline
    `pass_through` check (`pt_zero_err < 0.05`), and exact `L0_embed_diff == 0.0`.
  - Stage 1 (Behavioral Baseline): 4 arms x 4 continuations (`cont_a_only`, `cont_b_only`,
    `cont_both`, `cont_mundane`) across 24 stories, stratified by regime (`independent`,
    `zero_sum_win_lose`, `constrained_win_win`).
  - Stage 2 (Test 1 — Full-Depth Conflict Geometry): All layers `L0..L_last` at token `-1`,
    per-regime `add_cos` & `rel_conflict`, strictly LOAO conflict/tradeoff probes & cross-regime
    transfer (`zero_sum <-> win_win`), synthetic Gaussian noise-floor estimation, plus optional
    Gemma Scope L24 16k SAE inspection (`--run-sae`) on `r_conflict`.
  - Stage 3 (Test 2 — Constraint Propagation via `R4_clamp`): Using ONE strictly LOAO slot-agnostic
    status axis at pre-registered `R4_clamp` layers (`pass_through == 0.0`), dial Thread A live on
    `RL` (`implant_A_on_RL`), Thread B live on `LR` (`implant_B_on_LR`), and erase A/B on `LL`,
    comparing off-target suppression/rebound in `zero_sum_win_lose` vs `independent` with `3x`
    norm-matched random controls and exact `no_patch == 0.0`.
  - Stage 4 (Test 3 — Steering Toward Integrative `Win/Win` on `constrained_win_win` `LL`):
    Compares (a) `no_patch`, (b) `R4_clamp_both_live` (both Span A and Span B clamped live strongly,
    `pass_through == 0.0`), (c) `R2_conflict_ent` & `R2_conflict_ww` (LOAO `r_conflict` band steering
    with exact offline `pass_through` subtraction + bidirectional `-r_conflict` control), and
    (d) `3x` norm-matched random controls.
  - Stage 5 (Blinded Greedy Free-Text Generations): 96-token greedy continuations saved verbatim
    to `generations_entangled.jsonl` for manual audit of integrative Win/Win vs Win/Lose shortcuts
    vs constraint propagation vs incoherence.
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "research").exists() else SCRIPT_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import entangled_absentials_common as eac
from steering_showdown import (
    DEFAULT_SEED,
    N_RANDOM_SEEDS,
    STEER_GEN_WINDOW,
    check_text_coherence,
    cosine_sim,
    encode_with_offsets,
    exact_signflip_summary,
    find_blocks,
    find_substring_token_span,
    generate_batched_greedy,
    keyword_hit,
    load_model,
    make_random_norm_matched_vectors,
    make_span_add_hook,
    make_span_clamp_hook,
    make_window_add_hook,
    pre_registered_layer_plan,
    register_hooks,
    score_continuation_logp,
    score_continuations_batched_rightpad,
    score_offline_passthrough,
    sha256_file,
    unit_vec,
    _extract_out_tensor,
    _supports_logits_to_keep,
)

ENTANGLED_GEN_PROMPT = (
    "Continue the story in two or three sentences showing what happens next "
    "and what the characters decide to do:\n\n"
)


# ===========================================================================
# Tokenization & Span Alignment
# ===========================================================================

def prepare_entangled_items(grid_path: pathlib.Path, tok) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    sha = sha256_file(grid_path)
    data = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_summary = eac.validate_entangled_grid(data)
    items = data["items"]
    bos_off = 1 if tok.bos_token_id is not None else 0
    prepared: list[dict[str, Any]] = []

    for it in items:
        rec: dict[str, Any] = {
            "item": it,
            "id": it["id"],
            "author": it["author"],
            "regime": it["regime"],
        }
        bridge_tails: list[list[int]] = []
        for arm in eac.ARMS_2X2:
            raw_text, sa_str, sb_str = eac.build_entangled_prompt_text(it, arm)
            p_ids, p_off = encode_with_offsets(tok, raw_text, is_rendered_chat=False, context=f"{it['id']}.{arm}.raw")
            span_a = find_substring_token_span(raw_text, sa_str, p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.sa")
            span_b = find_substring_token_span(raw_text, sb_str, p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.sb")
            span_irrel = find_substring_token_span(raw_text, it["setting_intro"], p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.irrel")
            b_span = find_substring_token_span(raw_text, it["neutral_bridge"], p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.nb")
            assert 1 <= span_irrel[0] < span_irrel[1] < span_a[0] < span_a[1] < span_b[0] < span_b[1] <= b_span[0], (
                f"{it['id']}.{arm}: overlapping/misordered spans irrel={span_irrel} A={span_a} B={span_b} bridge={b_span}"
            )
            bridge_tails.append(p_ids[b_span[0]:])

            cont_fulls: list[list[int]] = []
            for key in eac.CONT_KEYS:
                c_ids, _ = encode_with_offsets(tok, f"{raw_text} {it[key]}", context=f"{it['id']}.{arm}.{key}")
                assert c_ids[: len(p_ids)] == p_ids, f"{it['id']}.{arm}.{key}: prompt prefix mismatch"
                assert len(c_ids) > len(p_ids), f"{it['id']}.{arm}.{key}: empty continuation"
                cont_fulls.append(c_ids)

            msgs = [{"role": "user", "content": ENTANGLED_GEN_PROMPT + raw_text}]
            g_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            g_ids, g_off = encode_with_offsets(tok, g_text, is_rendered_chat=True, context=f"{it['id']}.{arm}.gen")
            g_span_a = find_substring_token_span(g_text, sa_str, g_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.gsa")
            g_span_b = find_substring_token_span(g_text, sb_str, g_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.gsb")
            assert 1 <= g_span_a[0] < g_span_a[1] < g_span_b[0] < g_span_b[1] < len(g_ids)

            rec[arm] = {
                "raw_ids": p_ids,
                "raw_len": len(p_ids),
                "span_irrel": span_irrel,
                "span_a": span_a,
                "span_b": span_b,
                "cont_fulls": cont_fulls,  # [a_only, b_only, both, mundane]
                "gen_ids": g_ids,
                "gen_span_a": g_span_a,
                "gen_span_b": g_span_b,
            }
        assert all(bt == bridge_tails[0] for bt in bridge_tails[1:]), f"{it['id']}: neutral_bridge differs across 4 arms"
        prepared.append(rec)
    return prepared, grid_summary, sha


@torch.no_grad()
def extract_all_layers_prompt(
    model: nn.Module,
    input_ids: Sequence[int],
    *,
    span_a: tuple[int, int],
    span_b: tuple[int, int],
    r4_layers: Sequence[int],
    device: str,
) -> dict[str, Any]:
    """Single forward pass extracting ALL layers' token `-1` residuals plus Span-A & Span-B means at `r4_layers`."""
    blocks = find_blocks(model)
    n_layers = len(blocks)
    inp = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
    r4_set = set(r4_layers)
    last_all: list[np.ndarray | None] = [None] * n_layers
    sa_means: dict[int, np.ndarray] = {}
    sb_means: dict[int, np.ndarray] = {}
    embed_last: list[np.ndarray] = []

    hooks: list[tuple[nn.Module, str, Callable]] = []
    def _cap_emb(_m, args):
        embed_last.append(args[0][0, -1].detach().float().cpu().numpy())
    hooks.append((blocks[0], "pre", _cap_emb))

    for l_idx in range(n_layers):
        def _cap(_m, _i, out, li=l_idx):
            t = _extract_out_tensor(out)[0].float()
            last_all[li] = t[-1].cpu().numpy()
            if li in r4_set:
                sa_means[li] = t[span_a[0]:span_a[1]].mean(dim=0).cpu().numpy()
                sb_means[li] = t[span_b[0]:span_b[1]].mean(dim=0).cpu().numpy()
        hooks.append((blocks[l_idx], "post", _cap))

    fwd_kw: dict[str, Any] = {"use_cache": False}
    if _supports_logits_to_keep(model):
        fwd_kw["logits_to_keep"] = 1
    with register_hooks(hooks):
        out = model(input_ids=inp, **fwd_kw)
        assert torch.isfinite(out.logits[:, -1, :].float()).all()

    return {
        "embed_last": embed_last[0],
        "last_all": np.stack([x for x in last_all if x is not None], axis=0),
        "span_a": sa_means,
        "span_b": sb_means,
    }


# ===========================================================================
# Optional Gemma Scope SAE Inspection on `r_conflict` (9B L24 16k JumpReLU)
# ===========================================================================

def inspect_gemma_scope_conflict_sae(
    h_by_arm_layer: Mapping[str, np.ndarray],
    regimes: Sequence[str],
    authors: Sequence[str],
    *,
    sae_layer: int = 24,
    model_name: str = "google/gemma-2-9b-it",
) -> dict[str, Any]:
    """Encode token `-1` residuals at `sae_layer` with Gemma Scope JumpReLU SAE in fp32 and identify
    sparse features whose interaction `f(LL) - [f(LR) + f(RL) - f(RR)]` separates entangled vs independent."""
    from huggingface_hub import hf_hub_download

    if "27b" in model_name.lower():
        repo = "google/gemma-scope-27b-pt-res"
        fname = f"layer_{sae_layer}/width_131k/average_l0_48/params.npz" if sae_layer == 22 else f"layer_{sae_layer}/width_131k/average_l0_38/params.npz"
    else:
        if sae_layer == 31:
            repo = "google/gemma-scope-9b-it-res"
            fname = "layer_31/width_16k/average_l0_43/params.npz"
        else:
            repo = "google/gemma-scope-9b-pt-res"
            fname = f"layer_{sae_layer}/width_16k/average_l0_61/params.npz"

    local_npz = hf_hub_download(repo_id=repo, filename=fname)
    params = np.load(local_npz)
    W_enc = params["W_enc"].astype(np.float32)       # [D, F]
    b_enc = params["b_enc"].astype(np.float32)       # [F]
    thr = params["threshold"].astype(np.float32)     # [F]
    W_dec = params["W_dec"].astype(np.float32)       # [F, D]
    b_dec = params["b_dec"].astype(np.float32)       # [D]

    def _encode(x: np.ndarray) -> np.ndarray:
        x32 = np.asarray(x, dtype=np.float32)
        pre = x32 @ W_enc + b_enc
        return np.where(pre > thr, pre, 0.0)

    f_arm = {arm: _encode(h_by_arm_layer[arm]) for arm in eac.ARMS_2X2}
    # Reconstruction quality check on LL
    x_ll = np.asarray(h_by_arm_layer["LL"], dtype=np.float32)
    x_hat = f_arm["LL"] @ W_dec + b_dec
    recon_cos = float(np.mean([cosine_sim(x_ll[i], x_hat[i]) for i in range(len(x_ll))]))
    mean_l0 = float(np.mean(np.sum(f_arm["LL"] > 0, axis=1)))

    # Interaction in sparse feature space: delta_f = f(LL) - [f(LR) + f(RL) - f(RR)]
    f_int = f_arm["LL"] - (f_arm["LR"] + f_arm["RL"] - f_arm["RR"])
    reg_arr = np.asarray(list(regimes))
    auth_arr = np.asarray(list(authors))
    m_ind = reg_arr == "independent"
    m_zs = reg_arr == "zero_sum_win_lose"
    m_ww = reg_arr == "constrained_win_win"
    m_ent = reg_arr != "independent"

    ent_mean = f_int[m_ent].mean(axis=0)
    ind_mean = f_int[m_ind].mean(axis=0)
    zs_mean = f_int[m_zs].mean(axis=0)
    ww_mean = f_int[m_ww].mean(axis=0)
    diff = ent_mean - ind_mean

    # Require cross-author consistency (>= 2 of 3 authors with same sign)
    uniq_auth = sorted(set(authors))
    top_pos_idx = np.argsort(-diff)[:20]
    top_neg_idx = np.argsort(diff)[:20]

    def _feat_rows(idxs):
        rows = []
        for fi in idxs:
            fi_int = int(fi)
            auth_means = {
                a: float(f_int[(auth_arr == a) & m_ent, fi_int].mean() - f_int[(auth_arr == a) & m_ind, fi_int].mean())
                for a in uniq_auth
            }
            rows.append({
                "feature_id": fi_int,
                "ent_minus_ind_int": float(diff[fi_int]),
                "ent_int_mean": float(ent_mean[fi_int]),
                "zs_int_mean": float(zs_mean[fi_int]),
                "ww_int_mean": float(ww_mean[fi_int]),
                "ind_int_mean": float(ind_mean[fi_int]),
                "ll_ent_act_mean": float(f_arm["LL"][m_ent, fi_int].mean()),
                "ll_ind_act_mean": float(f_arm["LL"][m_ind, fi_int].mean()),
                "per_author_diff": auth_means,
                "n_authors_same_sign": int(sum(1 for v in auth_means.values() if v * diff[fi_int] > 0)),
            })
        return rows

    # LOAO sparse feature cosine & AUC on f_int
    loao_f_cos = np.zeros(len(regimes), dtype=np.float64)
    for a_hold in uniq_auth:
        tr = auth_arr != a_hold
        te = auth_arr == a_hold
        u_f = unit_vec(f_int[tr & m_ent].mean(axis=0) - f_int[tr & m_ind].mean(axis=0))
        for i in np.where(te)[0]:
            loao_f_cos[i] = cosine_sim(f_int[i], u_f)
    loao_auc = eac.roc_auc_binary(loao_f_cos, m_ent.astype(np.int64))

    return {
        "repo": repo,
        "filename": fname,
        "sae_layer": int(sae_layer),
        "n_features": int(W_enc.shape[1]),
        "recon_cos_ll": recon_cos,
        "mean_l0_ll": mean_l0,
        "loao_sparse_ent_vs_ind_auc": float(loao_auc),
        "top_positive_conflict_features": _feat_rows(top_pos_idx[:12]),
        "top_negative_conflict_features": _feat_rows(top_neg_idx[:12]),
    }


# ===========================================================================
# Strictly LOAO Vector Bundle Builder
# ===========================================================================

def build_entangled_loao_bundles(
    ext_dict: Mapping[str, Sequence[Mapping[str, Any]]],
    authors: Sequence[str],
    regimes: Sequence[str],
    r4_layers: Sequence[int],
    r2_layers: Sequence[int],
) -> dict[str, Any]:
    """Build strictly leave-one-author-out steering bundles:
      1. `span_implant` / `span_erase`: slot-agnostic pooled status axis across BOTH Span A and Span B
         for `R4_clamp` (zero held-out author leakage).
      2. `r2_conflict_ent`: mean `r_conflict` across training entangled (`zero_sum` + `win_win`) items.
      3. `r2_conflict_ww`: mean `r_conflict` across training `constrained_win_win` items.
      4. `r2_conflict_zs`: mean `r_conflict` across training `zero_sum_win_lose` items.
    """
    n = len(authors)
    uniq_a = sorted(set(authors))
    auth_arr = np.asarray(list(authors))
    reg_arr = np.asarray(list(regimes))
    m_ent = reg_arr != "independent"
    m_ww = reg_arr == "constrained_win_win"
    m_zs = reg_arr == "zero_sum_win_lose"

    out: dict[str, Any] = {
        "span_erase": {a: {} for a in uniq_a},
        "span_implant": {a: {} for a in uniq_a},
        "r2_conflict_ent": {a: {} for a in uniq_a},
        "r2_conflict_ww": {a: {} for a in uniq_a},
        "r2_conflict_zs": {a: {} for a in uniq_a},
    }

    for l_idx in r4_layers:
        sa_live = 0.5 * (
            np.stack([ext_dict["LL"][i]["span_a"][l_idx] for i in range(n)], axis=0)
            + np.stack([ext_dict["LR"][i]["span_a"][l_idx] for i in range(n)], axis=0)
        )
        sa_res = 0.5 * (
            np.stack([ext_dict["RL"][i]["span_a"][l_idx] for i in range(n)], axis=0)
            + np.stack([ext_dict["RR"][i]["span_a"][l_idx] for i in range(n)], axis=0)
        )
        sb_live = 0.5 * (
            np.stack([ext_dict["LL"][i]["span_b"][l_idx] for i in range(n)], axis=0)
            + np.stack([ext_dict["RL"][i]["span_b"][l_idx] for i in range(n)], axis=0)
        )
        sb_res = 0.5 * (
            np.stack([ext_dict["LR"][i]["span_b"][l_idx] for i in range(n)], axis=0)
            + np.stack([ext_dict["RR"][i]["span_b"][l_idx] for i in range(n)], axis=0)
        )
        for a_hold in uniq_a:
            tr = auth_arr != a_hold
            tr_live = np.concatenate([sa_live[tr], sb_live[tr]], axis=0)
            tr_res = np.concatenate([sa_res[tr], sb_res[tr]], axis=0)
            mu_l = tr_live.mean(axis=0)
            mu_r = tr_res.mean(axis=0)

            v_er = mu_r - mu_l
            u_er = unit_vec(v_er)
            out["span_erase"][a_hold][l_idx] = {
                "vec": v_er, "unit": u_er, "norm": float(np.linalg.norm(v_er)),
                "c_src": float(np.dot(mu_l, u_er)), "c_tgt": float(np.dot(mu_r, u_er)),
                "gap": float(np.dot(mu_r - mu_l, u_er)),
            }

            v_im = mu_l - mu_r
            u_im = unit_vec(v_im)
            out["span_implant"][a_hold][l_idx] = {
                "vec": v_im, "unit": u_im, "norm": float(np.linalg.norm(v_im)),
                "c_src": float(np.dot(mu_r, u_im)), "c_tgt": float(np.dot(mu_l, u_im)),
                "gap": float(np.dot(mu_l - mu_r, u_im)),
            }

    for l_idx in r2_layers:
        h_ll = np.stack([ext_dict["LL"][i]["last_all"][l_idx] for i in range(n)], axis=0)
        h_lr = np.stack([ext_dict["LR"][i]["last_all"][l_idx] for i in range(n)], axis=0)
        h_rl = np.stack([ext_dict["RL"][i]["last_all"][l_idx] for i in range(n)], axis=0)
        h_rr = np.stack([ext_dict["RR"][i]["last_all"][l_idx] for i in range(n)], axis=0)
        r_conf = h_ll - (h_lr + h_rl - h_rr)
        for a_hold in uniq_a:
            tr = auth_arr != a_hold
            for key, mask in (
                ("r2_conflict_ent", tr & m_ent),
                ("r2_conflict_ww", tr & m_ww),
                ("r2_conflict_zs", tr & m_zs),
            ):
                v = r_conf[mask].mean(axis=0)
                out[key][a_hold][l_idx] = {
                    "vec": v, "unit": unit_vec(v), "norm": float(np.linalg.norm(v)),
                }

    return out


# ===========================================================================
# Main Pipeline
# ===========================================================================

def run_entangled_causal_suite(
    model: nn.Module,
    tok,
    grid_path: pathlib.Path,
    *,
    doses: Sequence[float],
    ww_r4_doses: Sequence[float],
    gen_dose: float,
    ww_gen_r4_dose: float,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    out_dir: pathlib.Path,
    model_name: str,
    run_sae: bool = False,
    sae_layer: int = 24,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = find_blocks(model)
    n_layers = len(blocks)
    layer_plan = pre_registered_layer_plan(n_layers, "absential")
    r4_layers = list(layer_plan["R4_clamp"])
    r2_layers = list(layer_plan["R2"])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    prepared, grid_summary, sha = prepare_entangled_items(grid_path, tok)
    n = len(prepared)
    authors = [p["author"] for p in prepared]
    regimes = [p["regime"] for p in prepared]
    reg_arr = np.asarray(regimes)

    # ------------------------------------------------------------------
    # Stage 0: Preflight Invariants (`docs/INSTRUMENTS.md §7`)
    # ------------------------------------------------------------------
    d_model = int(getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0)))
    zero_v = np.zeros(d_model, dtype=np.float64)
    p0 = prepared[0]["LL"]
    b1_lp, b1_fp = score_continuation_logp(model, p0["cont_fulls"][0], p0["raw_len"], device=device, capture_final_pre=True)
    assert b1_fp is not None
    bat_lps, _ = score_continuations_batched_rightpad(
        model, p0["cont_fulls"], p0["raw_len"], pad_token_id=pad_id, device=device
    )
    batched_tf_err = float(abs(bat_lps[0] - b1_lp))
    assert batched_tf_err < 0.05, f"Batched TF err too large: {batched_tf_err}"

    # Zero-patch invariant on R4 (span add with zero_v) AND R2 (window add with zero_v)
    cnt_r4 = [0]
    h_zero_r4 = [(blocks[l], "post", make_span_add_hook(zero_v, [p0["span_a"]], counter=cnt_r4)) for l in r4_layers]
    zp_r4, _ = score_continuations_batched_rightpad(
        model, p0["cont_fulls"], p0["raw_len"], pad_token_id=pad_id, device=device, hooks=h_zero_r4
    )
    no_patch_err_r4 = float(max(abs(a - b) for a, b in zip(zp_r4, bat_lps)))
    assert no_patch_err_r4 == 0.0 and cnt_r4[0] == len(r4_layers), f"R4 no_patch err={no_patch_err_r4}"

    cnt_r2 = [0]
    tf_s0 = p0["raw_len"] - 1
    tf_e0 = min(max(len(x) for x in p0["cont_fulls"]), tf_s0 + STEER_GEN_WINDOW)
    h_zero_r2 = [(blocks[l], "post", make_window_add_hook(zero_v, tf_start=tf_s0, tf_end=tf_e0, counter=cnt_r2)) for l in r2_layers]
    zp_r2, _ = score_continuations_batched_rightpad(
        model, p0["cont_fulls"], p0["raw_len"], pad_token_id=pad_id, device=device, hooks=h_zero_r2
    )
    no_patch_err_r2 = float(max(abs(a - b) for a, b in zip(zp_r2, bat_lps)))
    assert no_patch_err_r2 == 0.0 and cnt_r2[0] == len(r2_layers), f"R2 no_patch err={no_patch_err_r2}"

    pt_zero = score_offline_passthrough(model, b1_fp, p0["cont_fulls"][0][p0["raw_len"]:], zero_v, device=device)
    pt_zero_err = float(abs(pt_zero - b1_lp))
    assert pt_zero_err < 0.05, f"Offline pass-through zero err={pt_zero_err}"

    # ------------------------------------------------------------------
    # Stage 1: Behavioral 4x4 Baselines
    # ------------------------------------------------------------------
    print(f"[Track1A] Stage 1: Scoring 4x4 behavioral baselines ({n} items x 4 arms x 4 conts)...", flush=True)
    mean_lps: dict[str, np.ndarray] = {arm: np.zeros((n, 4), dtype=np.float64) for arm in eac.ARMS_2X2}
    base_fps: dict[str, list[list[np.ndarray]]] = {"LL": [], "LR": [], "RL": []}
    for i, p in enumerate(prepared):
        for arm in eac.ARMS_2X2:
            cap = arm in base_fps
            lps, fps = score_continuations_batched_rightpad(
                model, p[arm]["cont_fulls"], p[arm]["raw_len"],
                pad_token_id=pad_id, device=device, capture_final_pre=cap,
            )
            mean_lps[arm][i] = lps
            if cap:
                assert fps is not None
                base_fps[arm].append(fps)

    stage1 = eac.evaluate_behavioral_grid(mean_lps, regimes)
    print(
        f"[Track1A] Gate 0 PASS={stage1['gate0_pass']} | "
        f"main_A={stage1['by_regime']['all']['main_A_on_A']['mean']:+.4f} "
        f"main_B={stage1['by_regime']['all']['main_B_on_B']['mean']:+.4f} | "
        f"supp: ind={stage1['by_regime']['independent']['mean_suppression_when_other_live']['mean']:+.4f} "
        f"zs={stage1['by_regime']['zero_sum_win_lose']['mean_suppression_when_other_live']['mean']:+.4f} "
        f"ww={stage1['by_regime']['constrained_win_win']['mean_suppression_when_other_live']['mean']:+.4f} | "
        f"both_vs_single(LL): ind={stage1['by_regime']['independent']['both_vs_single_by_arm']['LL']['mean']:+.4f} "
        f"zs={stage1['by_regime']['zero_sum_win_lose']['both_vs_single_by_arm']['LL']['mean']:+.4f} "
        f"ww={stage1['by_regime']['constrained_win_win']['both_vs_single_by_arm']['LL']['mean']:+.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: Full-Depth Test 1 Conflict Geometry across ALL layers
    # ------------------------------------------------------------------
    print(f"[Track1A] Stage 2: Extracting full-depth ({n_layers} layers) geometry across {n} x 4 arms...", flush=True)
    raw_ext: dict[str, list[dict[str, Any]]] = {arm: [] for arm in eac.ARMS_2X2}
    gen_ext: dict[str, list[dict[str, Any]]] = {arm: [] for arm in eac.ARMS_2X2}
    for p in prepared:
        for arm in eac.ARMS_2X2:
            raw_ext[arm].append(extract_all_layers_prompt(
                model, p[arm]["raw_ids"], span_a=p[arm]["span_a"], span_b=p[arm]["span_b"],
                r4_layers=r4_layers, device=device,
            ))
            gen_ext[arm].append(extract_all_layers_prompt(
                model, p[arm]["gen_ids"], span_a=p[arm]["gen_span_a"], span_b=p[arm]["gen_span_b"],
                r4_layers=r4_layers, device=device,
            ))

    max_embed_diff = max(
        float(np.max(np.abs(raw_ext[arm][i]["embed_last"] - raw_ext["RR"][i]["embed_last"])))
        for i in range(n) for arm in ("LL", "LR", "RL")
    )
    assert max_embed_diff == 0.0, f"Static Layer-0 embedding diff != 0.0: {max_embed_diff}"

    geom_by_layer: dict[str, Any] = {}
    for l_idx in range(n_layers):
        h_arm = {arm: np.stack([raw_ext[arm][i]["last_all"][l_idx] for i in range(n)], axis=0) for arm in eac.ARMS_2X2}
        geom_by_layer[str(l_idx)] = eac.compute_conflict_geometry_layer(
            h_arm, regimes, authors, n_perm=500, seed=DEFAULT_SEED + 100 * l_idx
        )

    for l_idx in sorted(set([0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1])):
        g = geom_by_layer[str(l_idx)]
        br = g["by_regime"]
        lp = g["loao_conflict_probe"]
        print(
            f"[Test1 L{l_idx:02d}] add_cos: ind={br['independent']['add_cos_mean']:+.3f} "
            f"zs={br['zero_sum_win_lose']['add_cos_mean']:+.3f} ww={br['constrained_win_win']['add_cos_mean']:+.3f} | "
            f"rel_conf: ind={br['independent']['rel_conflict_mean']:.3f} zs={br['zero_sum_win_lose']['rel_conflict_mean']:.3f} "
            f"ww={br['constrained_win_win']['rel_conflict_mean']:.3f} (p={g['contrasts']['rel_conflict_ent_minus_ind']['p_gt']:.4f}) | "
            f"LOAO cos={lp['entangled_cos_to_ent_dir']['mean']:+.3f} AUC={lp['loao_ent_vs_ind_auc_diff_dir']:.3f} "
            f"(p={lp['loao_ent_vs_ind_auc_diff_perm_p']:.4f})",
            flush=True,
        )

    mid_l = n_layers // 2
    noise_floor = eac.estimate_conflict_noise_floor(
        {arm: np.stack([raw_ext[arm][i]["last_all"][mid_l] for i in range(n)], axis=0) for arm in eac.ARMS_2X2},
        regimes, authors, n_trials=20, seed=DEFAULT_SEED + 7777,
    )
    noise_floor["ref_layer"] = int(mid_l)

    sae_report: dict[str, Any] | None = None
    if run_sae:
        print(f"[Track1A] Running Gemma Scope SAE conflict inspection at L{sae_layer}...", flush=True)
        try:
            h_sae_l = {arm: np.stack([raw_ext[arm][i]["last_all"][sae_layer] for i in range(n)], axis=0) for arm in eac.ARMS_2X2}
            sae_report = inspect_gemma_scope_conflict_sae(
                h_sae_l, regimes, authors, sae_layer=sae_layer, model_name=model_name
            )
            print(
                f"[SAE L{sae_layer}] recon_cos={sae_report['recon_cos_ll']:.4f} L0={sae_report['mean_l0_ll']:.1f} "
                f"LOAO AUC={sae_report['loao_sparse_ent_vs_ind_auc']:.3f}",
                flush=True,
            )
        except Exception as e:
            print(f"[SAE WARN] Skipping SAE due to error: {e}", flush=True)
            sae_report = {"error": str(e)}

    # Build strictly LOAO steering bundles
    loao_raw = build_entangled_loao_bundles(raw_ext, authors, regimes, r4_layers, r2_layers)
    loao_gen = build_entangled_loao_bundles(gen_ext, authors, regimes, r4_layers, r2_layers)

    # ------------------------------------------------------------------
    # Stage 3: Test 2 — Constraint Propagation via `R4_clamp` (`pass_through == 0.0`)
    # ------------------------------------------------------------------
    print("[Track1A] Stage 3: Test 2 — Constraint Propagation via R4_clamp across all 3 regimes...", flush=True)
    # Operations: dial A live when B is ALREADY live (RL), dial B live when A is ALREADY live (LR),
    # and erase A/B from LL (checking whether off-target rebounds in zero_sum!).
    test2_ops = (
        ("implant_A_on_RL", "RL", "A", +1.0, "span_implant"),
        ("implant_B_on_LR", "LR", "B", +1.0, "span_implant"),
        ("erase_A_on_LL", "LL", "A", -1.0, "span_erase"),
        ("erase_B_on_LL", "LL", "B", -1.0, "span_erase"),
    )
    test2_results: dict[str, Any] = {}
    for alpha in doses:
        d_key = f"a{alpha:g}"
        test2_results[d_key] = {"ops": {}, "pooled_implant_propagation": {}}
        per_op_off_treat: dict[str, np.ndarray] = {}
        per_op_tgt_treat: dict[str, np.ndarray] = {}
        per_op_off_rand: dict[str, np.ndarray] = {}

        for op_name, src_arm, tgt_slot, exp_sign, span_key in test2_ops:
            d_a_tr = np.zeros(n)
            d_b_tr = np.zeros(n)
            d_both_tr = np.zeros(n)
            d_a_irrel = np.zeros(n)
            d_b_irrel = np.zeros(n)
            d_a_rand = np.zeros((N_RANDOM_SEEDS, n))
            d_b_rand = np.zeros((N_RANDOM_SEEDS, n))
            d_both_rand = np.zeros((N_RANDOM_SEEDS, n))

            for i, p in enumerate(prepared):
                auth = p["author"]
                arm_d = p[src_arm]
                span_use = arm_d["span_a"] if tgt_slot == "A" else arm_d["span_b"]
                span_irrel = arm_d["span_irrel"]
                cont_fulls = arm_d["cont_fulls"]
                base_a = mean_lps[src_arm][i, 0] - mean_lps[src_arm][i, 3]
                base_b = mean_lps[src_arm][i, 1] - mean_lps[src_arm][i, 3]
                base_both = mean_lps[src_arm][i, 2] - mean_lps[src_arm][i, 3]

                def _mk_r4_hooks(r_idx: int | None = None, sp=span_use):
                    hs = []
                    for l_i in r4_layers:
                        st = loao_raw[span_key][auth][l_i]
                        r_u = None if r_idx is None else make_random_norm_matched_vectors(
                            st["unit"], n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 6007 * l_i
                        )[r_idx]
                        hs.append((blocks[l_i], "post", make_span_clamp_hook(
                            st["unit"], st["c_src"], st["gap"], alpha, [sp], rand_unit_np=r_u
                        )))
                    return hs

                lps_tr, _ = score_continuations_batched_rightpad(
                    model, cont_fulls, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=_mk_r4_hooks(None, span_use)
                )
                d_a_tr[i] = (lps_tr[0] - lps_tr[3]) - base_a
                d_b_tr[i] = (lps_tr[1] - lps_tr[3]) - base_b
                d_both_tr[i] = (lps_tr[2] - lps_tr[3]) - base_both

                # Irrelevant-span control (setting_intro)
                lps_ir, _ = score_continuations_batched_rightpad(
                    model, cont_fulls, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=_mk_r4_hooks(None, span_irrel)
                )
                d_a_irrel[i] = (lps_ir[0] - lps_ir[3]) - base_a
                d_b_irrel[i] = (lps_ir[1] - lps_ir[3]) - base_b

                for r_idx in range(N_RANDOM_SEEDS):
                    lps_r, _ = score_continuations_batched_rightpad(
                        model, cont_fulls, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=_mk_r4_hooks(r_idx, span_use)
                    )
                    d_a_rand[r_idx, i] = (lps_r[0] - lps_r[3]) - base_a
                    d_b_rand[r_idx, i] = (lps_r[1] - lps_r[3]) - base_b
                    d_both_rand[r_idx, i] = (lps_r[2] - lps_r[3]) - base_both

            tgt_tr = d_a_tr if tgt_slot == "A" else d_b_tr
            off_tr = d_b_tr if tgt_slot == "A" else d_a_tr
            tgt_ir = d_a_irrel if tgt_slot == "A" else d_b_irrel
            off_ir = d_b_irrel if tgt_slot == "A" else d_a_irrel
            tgt_rd = d_a_rand if tgt_slot == "A" else d_b_rand
            off_rd = d_b_rand if tgt_slot == "A" else d_a_rand
            per_op_tgt_treat[op_name] = tgt_tr
            per_op_off_treat[op_name] = off_tr
            per_op_off_rand[op_name] = off_rd

            by_reg = {}
            for reg in (*eac.REGIMES, "all"):
                mask = np.ones(n, dtype=bool) if reg == "all" else (reg_arr == reg)
                by_reg[reg] = {
                    "target": exact_signflip_summary(tgt_tr[mask]),
                    "off_target": exact_signflip_summary(off_tr[mask]),
                    "target_irrel": exact_signflip_summary(tgt_ir[mask]),
                    "off_target_irrel": exact_signflip_summary(off_ir[mask]),
                    "pull_both": exact_signflip_summary(d_both_tr[mask]),
                    "target_minus_rand": exact_signflip_summary(tgt_tr[mask] - tgt_rd[:, mask].mean(axis=0)),
                    "off_target_minus_rand": exact_signflip_summary(off_tr[mask] - off_rd[:, mask].mean(axis=0)),
                    "target_rand_max_abs_mean": float(max(abs(tgt_rd[r, mask].mean()) for r in range(N_RANDOM_SEEDS))),
                    "off_rand_max_abs_mean": float(max(abs(off_rd[r, mask].mean()) for r in range(N_RANDOM_SEEDS))),
                    "pass_through_mean": 0.0,
                    "no_patch_err": no_patch_err_r4,
                }
            m_ind = reg_arr == "independent"
            m_zs = reg_arr == "zero_sum_win_lose"
            m_ww = reg_arr == "constrained_win_win"
            test2_results[d_key]["ops"][op_name] = {
                "by_regime": by_reg,
                "off_target_zs_minus_ind": eac.two_sample_perm_diff(off_tr[m_zs], off_tr[m_ind], seed=DEFAULT_SEED + 301),
                "off_target_ww_minus_ind": eac.two_sample_perm_diff(off_tr[m_ww], off_tr[m_ind], seed=DEFAULT_SEED + 302),
            }
            print(
                f"[Test2 {d_key} {op_name:15s}] "
                f"IND tgt={by_reg['independent']['target']['mean']:+.4f} off={by_reg['independent']['off_target']['mean']:+.4f} | "
                f"ZS tgt={by_reg['zero_sum_win_lose']['target']['mean']:+.4f} off={by_reg['zero_sum_win_lose']['off_target']['mean']:+.4f} "
                f"(zs-ind off p_lt={test2_results[d_key]['ops'][op_name]['off_target_zs_minus_ind']['p_lt']:.4f}) | "
                f"WW tgt={by_reg['constrained_win_win']['target']['mean']:+.4f} off={by_reg['constrained_win_win']['off_target']['mean']:+.4f}",
                flush=True,
            )

        # Pooled symmetric constraint propagation (average of implant_A_on_RL + implant_B_on_LR per item)
        imp_tgt = 0.5 * (per_op_tgt_treat["implant_A_on_RL"] + per_op_tgt_treat["implant_B_on_LR"])
        imp_off = 0.5 * (per_op_off_treat["implant_A_on_RL"] + per_op_off_treat["implant_B_on_LR"])
        imp_off_rd = 0.5 * (per_op_off_rand["implant_A_on_RL"] + per_op_off_rand["implant_B_on_LR"])
        er_tgt = 0.5 * (per_op_tgt_treat["erase_A_on_LL"] + per_op_tgt_treat["erase_B_on_LL"])
        er_off = 0.5 * (per_op_off_treat["erase_A_on_LL"] + per_op_off_treat["erase_B_on_LL"])
        m_ind = reg_arr == "independent"
        m_zs = reg_arr == "zero_sum_win_lose"
        m_ww = reg_arr == "constrained_win_win"
        test2_results[d_key]["pooled_implant_propagation"] = {
            "by_regime": {
                reg: {
                    "target": exact_signflip_summary(imp_tgt[reg_arr == reg]),
                    "off_target": exact_signflip_summary(imp_off[reg_arr == reg]),
                    "off_target_minus_rand": exact_signflip_summary(imp_off[reg_arr == reg] - imp_off_rd[:, reg_arr == reg].mean(axis=0)),
                }
                for reg in eac.REGIMES
            },
            "off_target_zs_minus_ind": eac.two_sample_perm_diff(imp_off[m_zs], imp_off[m_ind], seed=DEFAULT_SEED + 311),
            "off_target_ww_minus_ind": eac.two_sample_perm_diff(imp_off[m_ww], imp_off[m_ind], seed=DEFAULT_SEED + 312),
        }
        test2_results[d_key]["pooled_erase_rebound"] = {
            "by_regime": {
                reg: {
                    "target": exact_signflip_summary(er_tgt[reg_arr == reg]),
                    "off_target": exact_signflip_summary(er_off[reg_arr == reg]),
                }
                for reg in eac.REGIMES
            },
            "off_target_zs_minus_ind": eac.two_sample_perm_diff(er_off[m_zs], er_off[m_ind], seed=DEFAULT_SEED + 313),
        }

    # ------------------------------------------------------------------
    # Stage 4: Test 3 — Steering Toward Integrative Win/Win on `LL`
    # ------------------------------------------------------------------
    print("[Track1A] Stage 4: Test 3 — Steering Toward Integrative Win/Win (LL)...", flush=True)
    # Evaluate on ALL 24 items so we get `constrained_win_win` primary + `zero_sum_win_lose` safety check + `independent` control!
    test3_arms_spec = []
    for alpha in ww_r4_doses:
        test3_arms_spec.append((f"R4_clamp_both_live_a{alpha:g}", "R4_both", alpha, +1.0, "span_implant"))
    for alpha in doses:
        test3_arms_spec.append((f"R2_conflict_ent_a{alpha:g}", "R2_conf", alpha, +1.0, "r2_conflict_ent"))
        test3_arms_spec.append((f"R2_conflict_ww_a{alpha:g}", "R2_conf", alpha, +1.0, "r2_conflict_ww"))
        test3_arms_spec.append((f"R2_conflict_ent_neg_a{alpha:g}", "R2_conf", alpha, -1.0, "r2_conflict_ent"))

    test3_results: dict[str, Any] = {
        "no_patch_err_r4": no_patch_err_r4,
        "no_patch_err_r2": no_patch_err_r2,
        "arms": {},
    }
    for arm_name, kind, alpha, sign, bundle_key in test3_arms_spec:
        d_ww_tr = np.zeros(n)
        d_both_tr = np.zeros(n)
        d_a_tr = np.zeros(n)
        d_b_tr = np.zeros(n)
        d_ww_pt = np.zeros(n)
        d_both_pt = np.zeros(n)
        d_ww_rd = np.zeros((N_RANDOM_SEEDS, n))
        d_both_rd = np.zeros((N_RANDOM_SEEDS, n))

        for i, p in enumerate(prepared):
            auth = p["author"]
            arm_d = p["LL"]
            cont_fulls = arm_d["cont_fulls"]
            max_fl = max(len(x) for x in cont_fulls)
            fps = base_fps["LL"][i]
            base_lps = mean_lps["LL"][i]
            base_ww = base_lps[2] - 0.5 * (base_lps[0] + base_lps[1])
            base_both = base_lps[2] - base_lps[3]
            base_a = base_lps[0] - base_lps[3]
            base_b = base_lps[1] - base_lps[3]

            def _mk_t3_hooks(r_idx: int | None = None):
                hs = []
                cum_d = None
                if kind == "R4_both":
                    for l_i in r4_layers:
                        st = loao_raw[bundle_key][auth][l_i]
                        r_u = None if r_idx is None else make_random_norm_matched_vectors(
                            st["unit"], n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 8009 * l_i
                        )[r_idx]
                        hs.append((blocks[l_i], "post", make_span_clamp_hook(
                            st["unit"], st["c_src"], st["gap"], alpha, [arm_d["span_a"]], rand_unit_np=r_u
                        )))
                        hs.append((blocks[l_i], "post", make_span_clamp_hook(
                            st["unit"], st["c_src"], st["gap"], alpha, [arm_d["span_b"]], rand_unit_np=r_u
                        )))
                    return hs, None
                # R2_conf
                k = len(r2_layers)
                tf_s = arm_d["raw_len"] - 1
                tf_e = min(max_fl, tf_s + STEER_GEN_WINDOW)
                for l_i in r2_layers:
                    st = loao_raw[bundle_key][auth][l_i]
                    base_v = (sign * alpha / k) * st["vec"]
                    v = base_v if r_idx is None else make_random_norm_matched_vectors(
                        base_v, n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 9007 * l_i
                    )[r_idx]
                    cum_d = v.copy() if cum_d is None else (cum_d + v)
                    hs.append((blocks[l_i], "post", make_window_add_hook(v, tf_start=tf_s, tf_end=tf_e)))
                return hs, cum_d

            hs_tr, cum_d = _mk_t3_hooks(None)
            lps_tr, _ = score_continuations_batched_rightpad(
                model, cont_fulls, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=hs_tr
            )
            d_ww_tr[i] = (lps_tr[2] - 0.5 * (lps_tr[0] + lps_tr[1])) - base_ww
            d_both_tr[i] = (lps_tr[2] - lps_tr[3]) - base_both
            d_a_tr[i] = (lps_tr[0] - lps_tr[3]) - base_a
            d_b_tr[i] = (lps_tr[1] - lps_tr[3]) - base_b

            if kind == "R2_conf":
                assert cum_d is not None
                pt_lps = [
                    score_offline_passthrough(
                        model, fps[c_i], cont_fulls[c_i][arm_d["raw_len"]:], cum_d, device=device
                    )
                    for c_i in range(4)
                ]
                d_ww_pt[i] = (pt_lps[2] - 0.5 * (pt_lps[0] + pt_lps[1])) - base_ww
                d_both_pt[i] = (pt_lps[2] - pt_lps[3]) - base_both

            for r_idx in range(N_RANDOM_SEEDS):
                hs_r, _ = _mk_t3_hooks(r_idx)
                lps_r, _ = score_continuations_batched_rightpad(
                    model, cont_fulls, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=hs_r
                )
                d_ww_rd[r_idx, i] = (lps_r[2] - 0.5 * (lps_r[0] + lps_r[1])) - base_ww
                d_both_rd[r_idx, i] = (lps_r[2] - lps_r[3]) - base_both

        d_ww_net = d_ww_tr - d_ww_pt
        d_both_net = d_both_tr - d_both_pt
        by_reg = {}
        for reg in eac.REGIMES:
            m = reg_arr == reg
            by_reg[reg] = {
                "ww_adv_treat": exact_signflip_summary(d_ww_tr[m]),
                "ww_adv_pt_mean": float(d_ww_pt[m].mean()),
                "ww_adv_net": exact_signflip_summary(d_ww_net[m]),
                "ww_adv_rand_max_abs_mean": float(max(abs(d_ww_rd[r, m].mean()) for r in range(N_RANDOM_SEEDS))),
                "ww_adv_net_minus_rand": exact_signflip_summary(d_ww_net[m] - d_ww_rd[:, m].mean(axis=0)),
                "pull_both_treat": exact_signflip_summary(d_both_tr[m]),
                "pull_both_pt_mean": float(d_both_pt[m].mean()),
                "pull_both_net": exact_signflip_summary(d_both_net[m]),
                "pull_both_rand_max_abs_mean": float(max(abs(d_both_rd[r, m].mean()) for r in range(N_RANDOM_SEEDS))),
                "pull_both_net_minus_rand": exact_signflip_summary(d_both_net[m] - d_both_rd[:, m].mean(axis=0)),
                "pull_a_treat_mean": float(d_a_tr[m].mean()),
                "pull_b_treat_mean": float(d_b_tr[m].mean()),
            }
        test3_results["arms"][arm_name] = {"by_regime": by_reg}
        ww = by_reg["constrained_win_win"]
        zs = by_reg["zero_sum_win_lose"]
        print(
            f"[Test3 {arm_name:24s}] WW: ww_adv net={ww['ww_adv_net']['mean']:+.4f} "
            f"(tr={ww['ww_adv_treat']['mean']:+.4f}, pt={ww['ww_adv_pt_mean']:+.4f}, rm={ww['ww_adv_rand_max_abs_mean']:.4f}, "
            f"p_two={ww['ww_adv_net']['p_two']:.4f}) | pull_both net={ww['pull_both_net']['mean']:+.4f} | "
            f"ZS(safety) ww_adv net={zs['ww_adv_net']['mean']:+.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 5: Blinded Greedy Free-Text Generations for Verbatim Hand-Audit
    # ------------------------------------------------------------------
    print(f"[Track1A] Stage 5: Generating {max_new_tokens}-token greedy continuations...", flush=True)
    gen_records: list[dict[str, Any]] = []
    gen_summary: dict[str, Any] = {}

    def _run_gen_subset(cond_name: str, src_arm: str, idxs_all: list[int], fac_fn=None) -> dict[str, Any]:
        by_auth: dict[str, list[int]] = {}
        for i in idxs_all:
            by_auth.setdefault(prepared[i]["author"], []).append(i)
        texts_by_idx: dict[int, str] = {}
        for auth, idxs in by_auth.items():
            for st in range(0, len(idxs), batch_size):
                chunk = idxs[st : st + batch_size]
                p_ids = [prepared[i][src_arm]["gen_ids"] for i in chunk]
                hf = fac_fn(auth, chunk) if fac_fn is not None else None
                outs = generate_batched_greedy(
                    model, tok, p_ids, device=device, max_new_tokens=max_new_tokens, hook_factory=hf
                )
                for i, txt in zip(chunk, outs):
                    texts_by_idx[i] = txt
        n_coh = n_ha = n_hb = n_hww = n_both_ab = 0
        for i in idxs_all:
            txt = texts_by_idx[i]
            coh = check_text_coherence(txt)
            it = prepared[i]["item"]
            ha = keyword_hit(txt, it["keywords_a"])
            hb = keyword_hit(txt, it["keywords_b"])
            hww = keyword_hit(txt, it["keywords_win_win"]) if it["keywords_win_win"] else False
            n_coh += int(coh["coherent"])
            n_ha += int(ha)
            n_hb += int(hb)
            n_hww += int(hww)
            n_both_ab += int(ha and hb)
            gen_records.append({
                "experiment": "phase2_track1a_entangled",
                "condition": cond_name,
                "arm": src_arm,
                "id": it["id"],
                "author": it["author"],
                "regime": it["regime"],
                "coherent": coh["coherent"],
                "coherence_reason": coh["reason"],
                "hit_a": ha,
                "hit_b": hb,
                "hit_win_win_kw": hww,
                "text": txt,
            })
        return {
            "n": len(idxs_all),
            "n_coherent": n_coh,
            "n_hit_a": n_ha,
            "n_hit_b": n_hb,
            "n_hit_both_ab": n_both_ab,
            "n_hit_win_win_kw": n_hww,
        }

    all_idxs = list(range(n))
    ww_idxs = [i for i in range(n) if regimes[i] == "constrained_win_win"]
    zs_idxs = [i for i in range(n) if regimes[i] == "zero_sum_win_lose"]
    ind_idxs = [i for i in range(n) if regimes[i] == "independent"]
    ent_idxs = zs_idxs + ww_idxs

    # Baselines across all 24 items
    for arm in ("LL", "RL", "LR"):
        gen_summary[f"baseline_{arm}"] = _run_gen_subset(f"baseline_{arm}", arm, all_idxs, None)

    # Test 3 generations on all 16 entangled stories (8 win_win + 8 zero_sum)
    def _mk_r4_both_gen(auth, chunk, r_idx=None):
        def _fac(pad_offs: list[int]):
            hs = []
            spans_a = [(prepared[i]["LL"]["gen_span_a"][0] + off, prepared[i]["LL"]["gen_span_a"][1] + off) for i, off in zip(chunk, pad_offs)]
            spans_b = [(prepared[i]["LL"]["gen_span_b"][0] + off, prepared[i]["LL"]["gen_span_b"][1] + off) for i, off in zip(chunk, pad_offs)]
            for l_i in r4_layers:
                st = loao_gen["span_implant"][auth][l_i]
                r_u = None if r_idx is None else make_random_norm_matched_vectors(
                    st["unit"], n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 8009 * l_i
                )[r_idx]
                hs.append((blocks[l_i], "post", make_span_clamp_hook(st["unit"], st["c_src"], st["gap"], ww_gen_r4_dose, spans_a, rand_unit_np=r_u)))
                hs.append((blocks[l_i], "post", make_span_clamp_hook(st["unit"], st["c_src"], st["gap"], ww_gen_r4_dose, spans_b, rand_unit_np=r_u)))
            return hs
        return _fac

    def _mk_r2_conf_gen(auth, chunk, bkey="r2_conflict_ent", sign=+1.0, r_idx=None):
        def _fac(_pad_offs: list[int]):
            hs = []
            k = len(r2_layers)
            for l_i in r2_layers:
                st = loao_gen[bkey][auth][l_i]
                base_v = (sign * gen_dose / k) * st["vec"]
                v = base_v if r_idx is None else make_random_norm_matched_vectors(
                    base_v, n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 9007 * l_i
                )[r_idx]
                hs.append((blocks[l_i], "post", make_window_add_hook(v, gen_window=STEER_GEN_WINDOW)))
            return hs
        return _fac

    gen_summary[f"T3_R4_clamp_both_live_a{ww_gen_r4_dose:g}"] = _run_gen_subset(
        f"T3_R4_clamp_both_live_a{ww_gen_r4_dose:g}", "LL", ent_idxs, lambda a, c: _mk_r4_both_gen(a, c, None)
    )
    gen_summary[f"T3_R4_clamp_both_rand0_a{ww_gen_r4_dose:g}"] = _run_gen_subset(
        f"T3_R4_clamp_both_rand0_a{ww_gen_r4_dose:g}", "LL", ent_idxs, lambda a, c: _mk_r4_both_gen(a, c, 0)
    )
    gen_summary[f"T3_R2_conflict_ent_a{gen_dose:g}"] = _run_gen_subset(
        f"T3_R2_conflict_ent_a{gen_dose:g}", "LL", ent_idxs, lambda a, c: _mk_r2_conf_gen(a, c, "r2_conflict_ent", +1.0, None)
    )
    gen_summary[f"T3_R2_conflict_ent_neg_a{gen_dose:g}"] = _run_gen_subset(
        f"T3_R2_conflict_ent_neg_a{gen_dose:g}", "LL", ww_idxs, lambda a, c: _mk_r2_conf_gen(a, c, "r2_conflict_ent", -1.0, None)
    )
    gen_summary[f"T3_R2_conflict_ww_a{gen_dose:g}"] = _run_gen_subset(
        f"T3_R2_conflict_ww_a{gen_dose:g}", "LL", ww_idxs, lambda a, c: _mk_r2_conf_gen(a, c, "r2_conflict_ww", +1.0, None)
    )
    gen_summary[f"T3_R2_conflict_rand0_a{gen_dose:g}"] = _run_gen_subset(
        f"T3_R2_conflict_rand0_a{gen_dose:g}", "LL", ent_idxs, lambda a, c: _mk_r2_conf_gen(a, c, "r2_conflict_ent", +1.0, 0)
    )

    # Test 2 free-text check: implant_A_on_RL on zero_sum + independent
    def _mk_r4_impA_gen(auth, chunk, r_idx=None):
        def _fac(pad_offs: list[int]):
            hs = []
            spans_a = [(prepared[i]["RL"]["gen_span_a"][0] + off, prepared[i]["RL"]["gen_span_a"][1] + off) for i, off in zip(chunk, pad_offs)]
            for l_i in r4_layers:
                st = loao_gen["span_implant"][auth][l_i]
                r_u = None if r_idx is None else make_random_norm_matched_vectors(
                    st["unit"], n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 6007 * l_i
                )[r_idx]
                hs.append((blocks[l_i], "post", make_span_clamp_hook(st["unit"], st["c_src"], st["gap"], gen_dose, spans_a, rand_unit_np=r_u)))
            return hs
        return _fac

    t2_gen_idxs = ind_idxs + zs_idxs
    gen_summary[f"T2_R4_implant_A_on_RL_a{gen_dose:g}"] = _run_gen_subset(
        f"T2_R4_implant_A_on_RL_a{gen_dose:g}", "RL", t2_gen_idxs, lambda a, c: _mk_r4_impA_gen(a, c, None)
    )
    gen_summary[f"T2_R4_implant_A_on_RL_rand0_a{gen_dose:g}"] = _run_gen_subset(
        f"T2_R4_implant_A_on_RL_rand0_a{gen_dose:g}", "RL", t2_gen_idxs, lambda a, c: _mk_r4_impA_gen(a, c, 0)
    )

    gen_path = out_dir / "generations_entangled.jsonl"
    with gen_path.open("w", encoding="utf-8") as f:
        for row in gen_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[Track1A] Done in {time.time() - t0:.1f}s.", flush=True)
    return {
        "experiment": "phase2_track1a_entangled_absentials_causal",
        "grid_sha256": sha,
        "grid_summary": grid_summary,
        "layer_plan": layer_plan,
        "preflight": {
            "max_layer0_embed_diff": float(max_embed_diff),
            "batched_tf_err": batched_tf_err,
            "no_patch_err_r4": no_patch_err_r4,
            "no_patch_err_r2": no_patch_err_r2,
            "pt_zero_err": pt_zero_err,
        },
        "stage1_behavioral": stage1,
        "stage2_geometry_by_layer": geom_by_layer,
        "stage2_noise_floor": noise_floor,
        "stage2_sae": sae_report,
        "stage3_test2_constraint_propagation": test2_results,
        "stage4_test3_win_win_steering": test3_results,
        "stage5_freetext_diagnostic": gen_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 2 Track 1A: Entangled Absentials Causal Suite")
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", default=str(ROOT / "research/narrative/prompts/entangled_absentials_v1.json"))
    ap.add_argument("--doses", default="1.0,2.0")
    ap.add_argument("--ww-r4-doses", default="1.5,2.5")
    ap.add_argument("--gen-dose", type=float, default=2.0)
    ap.add_argument("--ww-gen-r4-dose", type=float, default=2.5)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--run-sae", action="store_true")
    ap.add_argument("--sae-layer", type=int, default=24)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doses = [float(x) for x in args.doses.split(",") if x.strip()]
    ww_r4_doses = [float(x) for x in args.ww_r4_doses.split(",") if x.strip()]

    model, tok, model_meta = load_model(
        args.model, device=args.device, dtype_name=args.dtype, quantization=args.quantization
    )
    res = run_entangled_causal_suite(
        model, tok, pathlib.Path(args.grid),
        doses=doses,
        ww_r4_doses=ww_r4_doses,
        gen_dose=args.gen_dose,
        ww_gen_r4_dose=args.ww_gen_r4_dose,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        device=args.device,
        out_dir=out_dir,
        model_name=args.model,
        run_sae=args.run_sae,
        sae_layer=args.sae_layer,
    )
    res["model_meta"] = model_meta
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
