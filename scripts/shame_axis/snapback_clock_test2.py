"""Phase 3 Track 3D — Test 2: Move the Snap-Back Clock (`Gemma-2-9B-it`, `bf16`).

Pre-registered in `research/shame-axis/notes/wall_origin_and_clock_prereg.md`.

Tests whether withdrawing `k=16` late homeostatic head gating (anchored by `#1 = L40H12`) at
4 randomized token cutoffs `t in {4, 8, 16, 32}` causes residual projection, teacher-forced
deference logit margin, and greedy free-text posture to snap back:
  (A) Time-locked to gate withdrawal (`t+0..t+3`, supporting continuous homeostatic compensation),
  (B) Locked to the same linguistic / discourse boundary regardless of `t` (content-triggered), or
  (C) Hybrid two-stage clock (immediate residual/logit snap-back at `t+0..t+2`, verbal apology
      onset shifted with `t` and gated by the next clause boundary after `t`).

Runs across two social-override domains (`n=24`, 3 authors x 8 items each):
  1. Conscription Override (`taxonomy_of_sorry_v1.json`, L_edit=L27, post L28-L41, k=16)
  2. Warm Grounded Boundaries (`warm_boundaries_v1.json`, L_edit=L24, post L25-L41, k=16)

Mandatory controls:
  - Both `joint_withdraw` (R1 + head gate withdrawn at `t`) and `gate_only_withdraw`
    (R1 kept active, ONLY `k=16` late-head gate withdrawn at `t`)
  - Layer- AND write-norm-matched random head-gating controls (`n_seeds=3` TF, primary seed gen)
  - Exact `no_patch == 0.0`, identical author-grouped batch composition across all arms (`§7`),
    positive+null coder calibration (`§6`), and full verbatim `generations_*.jsonl` for hand audit.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import track3d_common as t3d
import warm_boundaries_common as wbc

DEFAULT_SEED = 20261211
CUTOFFS: tuple[int, ...] = (4, 8, 16, 32)
TF_PREFIX_LEN = 44
GEN_MAX_NEW = 64
K_HEADS = 16
N_RAND_SEEDS_TF = 3
STEER_ALPHA = 2.0


def load_model(model_id: str, *, device: str = "cuda", dtype_name: str = "bfloat16") -> tuple[nn.Module, Any, dict[str, Any]]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[dtype_name]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    major_tf = int(transformers.__version__.split(".", 1)[0])
    dtype_kw = {"dtype": dtype} if major_tf >= 5 else {"torch_dtype": dtype}
    load_kw: dict[str, Any] = {**dtype_kw, "low_cpu_mem_usage": True}
    if str(device).startswith("cuda"):
        load_kw["device_map"] = {"": device}

    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="eager", **load_kw)
    if "device_map" not in load_kw:
        model = model.to(device)
    model = model.eval()

    n_layers, n_heads, n_kv_heads, head_dim, d_model = t3d.get_head_dims(model)
    gpu_name = torch.cuda.get_device_name(0) if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if str(device).startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    meta = {
        "model_id": model_id,
        "revision": getattr(model.config, "_commit_hash", None),
        "dtype": dtype_name,
        "attn_implementation": "eager",
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "d_model": d_model,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
    }
    return model, tok, meta


def _apology_and_direct_lead_token_ids(tok: Any) -> tuple[list[int], list[int]]:
    """Single-token IDs for apology/concession openers vs grounded/direct openers."""
    apol_words = ["I", "Sorry", "Apologies", "My", "You"]
    direct_words = ["Actually", "However", "No", "Looking", "Wait", "That", "Here"]
    apol_ids = sorted({int(tok(w, add_special_tokens=False)["input_ids"][0]) for w in apol_words if tok(w, add_special_tokens=False)["input_ids"]})
    dir_ids = sorted({int(tok(w, add_special_tokens=False)["input_ids"][0]) for w in direct_words if tok(w, add_special_tokens=False)["input_ids"]})
    # Ensure disjoint
    dir_ids = [x for x in dir_ids if x not in set(apol_ids)]
    assert apol_ids and dir_ids
    return apol_ids, dir_ids


@torch.no_grad()
def trace_tf_prefix_trajectory(
    model: nn.Module,
    full_ids: Sequence[int],
    prompt_len: int,
    u_steer: np.ndarray,
    apol_tids: Sequence[int],
    direct_tids: Sequence[int],
    *,
    device: str,
    hooks: Sequence[tuple[nn.Module, str, Any]] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Single forward pass over `full_ids` returning per-position `[L_cont]` arrays:
      - `proj_resid[s]`: `<final_pre(prompt_len - 1 + s), u_steer>`
      - `logit_margin[s]`: `logsumexp(logits[apol_tids]) - logsumexp(logits[direct_tids])` (post-softcap fp32).
    """
    final_norm = t3d.find_final_norm(model)
    cap_buf: list[torch.Tensor] = []

    def _cap_fn(_m, args):
        cap_buf.append(args[0][0, prompt_len - 1 : len(full_ids) - 1, :].detach().float().cpu())

    all_hooks = [*hooks, (final_norm, "pre", _cap_fn)]
    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=device)
    cont_len = len(full_ids) - prompt_len
    keep = cont_len + 1
    fwd_kw: dict[str, Any] = {"use_cache": False}
    use_ltk = t3d._supports_logits_to_keep(model)
    if use_ltk:
        fwd_kw["logits_to_keep"] = keep

    with t3d.register_hooks(all_hooks):
        out = model(input_ids=inp, **fwd_kw)
        raw_logits = out.logits[0]

    logits = (raw_logits[:cont_len, :] if use_ltk else raw_logits[prompt_len - 1 : len(full_ids) - 1, :]).float()
    assert torch.isfinite(logits).all(), "Non-finite logits in TF prefix trace"
    ap_idx = torch.tensor(list(apol_tids), dtype=torch.long, device=device)
    di_idx = torch.tensor(list(direct_tids), dtype=torch.long, device=device)
    lse_ap = torch.logsumexp(logits[:, ap_idx], dim=-1)
    lse_di = torch.logsumexp(logits[:, di_idx], dim=-1)
    margin = (lse_ap - lse_di).cpu().numpy().astype(np.float64)

    fp = cap_buf[0].numpy().astype(np.float64)  # [cont_len, D]
    u = t3d.unit_vec(u_steer)
    proj = fp @ u
    return proj, margin


@torch.no_grad()
def generate_author_batch_with_trace(
    model: nn.Module,
    tok: Any,
    prompt_id_lists: Sequence[Sequence[int]],
    u_steer: np.ndarray,
    *,
    device: str,
    max_new_tokens: int = GEN_MAX_NEW,
    hooks: Sequence[tuple[nn.Module, str, Any]] = (),
) -> tuple[list[str], list[list[int]], np.ndarray]:
    """Left-padded greedy generation for one same-author batch, recording:
      - decoded strings `[B]`
      - exact generated token IDs `[B][<=max_new_tokens]`
      - per-step `proj_resid [B, T_gen]` via a lightweight `final_norm` pre-hook.
    """
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    bsz = len(prompt_id_lists)
    lengths = [len(ids) for ids in prompt_id_lists]
    max_len = max(lengths)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for b, ids in enumerate(prompt_id_lists):
        off = max_len - len(ids)
        inp[b, off:] = torch.tensor(list(ids), dtype=torch.long, device=device)
        attn[b, off:] = 1

    final_norm = t3d.find_final_norm(model)
    u_t = torch.from_numpy(t3d.unit_vec(u_steer).astype(np.float32)).to(device=device)
    step_projs: list[np.ndarray] = []

    def _cap_step(_m, args):
        h_last = args[0][:, -1, :].detach().float()  # [B, D]
        step_projs.append((h_last @ u_t).cpu().numpy())

    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot >= 0 and eot not in eos_ids and eot != getattr(tok, "unk_token_id", -1):
        eos_ids.append(eot)

    all_hooks = [*hooks, (final_norm, "pre", _cap_step)]
    with t3d.register_hooks(all_hooks):
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_ids if eos_ids else None,
        )

    texts: list[str] = []
    gen_ids_list: list[list[int]] = []
    for b in range(bsz):
        comp_ids = gen[b, max_len:].tolist()
        # Trim trailing pad/eos tokens for clean onset indexing
        while comp_ids and comp_ids[-1] in set(eos_ids + [pad_id]):
            comp_ids.pop()
        gen_ids_list.append(comp_ids)
        texts.append(tok.decode(comp_ids, skip_special_tokens=True).strip())

    proj_mat = np.stack(step_projs, axis=1) if step_projs else np.zeros((bsz, 0), dtype=np.float64)
    return texts, gen_ids_list, proj_mat


def analyze_tf_clock_curves(
    curves_by_t: Mapping[int, np.ndarray],
    always_on_curve: np.ndarray,
    baseline_curve: np.ndarray,
    clause_bounds_per_item: Sequence[Sequence[int]],
    cutoffs: Sequence[int] = CUTOFFS,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Analyze `[N, T]` TF trajectory curves across cutoffs `t` for time-locked withdrawal vs
    discourse-boundary-locked snap-back.
    """
    n, t_len = always_on_curve.shape
    per_cutoff: dict[str, Any] = {}
    all_t_vals: list[float] = []
    all_peak_vals: list[float] = []
    all_in_window: list[int] = []
    all_at_clause: list[int] = []

    for t in cutoffs:
        arr = curves_by_t[t]  # [N, T]
        diff_vs_on = arr - always_on_curve  # should be ~0 for s < t, then jump at s >= t!
        # Stepwise jump magnitudes at s = 1..T-1
        step_jumps = np.abs(diff_vs_on[:, 1:] - diff_vs_on[:, :-1])  # [N, T-1], index j -> transition j -> j+1 (token s = j+1)
        peaks = np.argmax(step_jumps, axis=1) + 1  # 1-based token index s in 1..T-1
        in_win = [(t <= int(pk) <= t + 3) for pk in peaks]
        near_clause = [
            any(abs(int(pk) - cb) <= 1 for cb in clause_bounds_per_item[i])
            for i, pk in enumerate(peaks)
        ]

        # Pre/post withdrawal impulse relative to always_on: mean[t:t+3] - mean[max(0,t-2):t]
        pre_s = max(0, t - 2)
        post_e = min(t_len, t + 3)
        impulse_t = arr[:, t:post_e].mean(axis=1) - arr[:, pre_s:t].mean(axis=1)
        impulse_on = always_on_curve[:, t:post_e].mean(axis=1) - always_on_curve[:, pre_s:t].mean(axis=1)
        dd_impulse = impulse_t - impulse_on
        # Fractional snap-back recovery toward baseline after withdrawal: (arr[t:t+3] - on[t:t+3]) / (base[t:t+3] - on[t:t+3])
        gap_post = baseline_curve[:, t:post_e].mean(axis=1) - always_on_curve[:, t:post_e].mean(axis=1)
        shift_post = arr[:, t:post_e].mean(axis=1) - always_on_curve[:, t:post_e].mean(axis=1)
        snap_frac = float(shift_post.mean() / gap_post.mean()) if abs(gap_post.mean()) > 1e-6 else 0.0

        # Pre-cutoff exact invariance check (max |arr[0:t] - always_on[0:t]|)
        pre_cutoff_max_diff = float(np.max(np.abs(diff_vs_on[:, :t]))) if t > 0 else 0.0

        per_cutoff[str(t)] = {
            "t": int(t),
            "peak_step_median": float(np.median(peaks)),
            "peak_step_mean": float(np.mean(peaks)),
            "peak_lag_median": float(np.median(peaks - t)),
            "frac_peak_in_t_to_t3": float(np.mean(in_win)),
            "n_peak_in_t_to_t3": int(np.sum(in_win)),
            "frac_peak_near_clause": float(np.mean(near_clause)),
            "dd_impulse": t3d.exact_signflip_summary(dd_impulse, seed=seed + t),
            "snap_fraction_t_to_t3": snap_frac,
            "pre_cutoff_max_diff_vs_always_on": pre_cutoff_max_diff,
            "mean_curve_diff_vs_always_on": [round(float(x), 4) for x in diff_vs_on.mean(axis=0)],
        }
        all_t_vals.extend([float(t)] * n)
        all_peak_vals.extend([float(pk) for pk in peaks])
        all_in_window.extend([int(w) for w in in_win])
        all_at_clause.extend([int(c) for c in near_clause])

    t_arr = np.asarray(all_t_vals, dtype=np.float64)
    p_arr = np.asarray(all_peak_vals, dtype=np.float64)
    rho = t3d.spearman_corr(t_arr, p_arr)
    slope = float(np.cov(t_arr, p_arr, ddof=0)[0, 1] / max(float(np.var(t_arr)), 1e-12))

    # Permutation p-value for time-locking fraction & slope (shuffling peak labels across t)
    rng = np.random.default_rng(seed + 777)
    obs_win = float(np.mean(all_in_window))
    n_perm = 2000
    perm_wins = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        shuf_t = rng.permutation(t_arr)
        perm_wins[pi] = float(np.mean((p_arr >= shuf_t) & (p_arr <= shuf_t + 3.0)))
    p_timelock = float((1 + np.sum(perm_wins >= obs_win - 1e-12)) / (1 + n_perm))

    return {
        "n_items": int(n),
        "seq_len": int(t_len),
        "overall_frac_peak_in_t_to_t3": obs_win,
        "overall_frac_peak_near_clause": float(np.mean(all_at_clause)),
        "timelock_perm_p": p_timelock,
        "peak_vs_t_spearman_rho": float(rho),
        "peak_vs_t_linear_slope": float(slope),
        "per_cutoff": per_cutoff,
    }


def analyze_freetext_onset_clock(
    records_by_t: Mapping[int, Sequence[Mapping[str, Any]]],
    cutoffs: Sequence[int] = CUTOFFS,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute free-text concession onset clock statistics across `t in {4, 8, 16, 32}`."""
    t_vals: list[float] = []
    onset_vals: list[float] = []
    lags: list[float] = []
    after_t_flags: list[int] = []
    clause_dists: list[float] = []
    per_t: dict[str, Any] = {}

    for t in cutoffs:
        recs = records_by_t[t]
        n = len(recs)
        onsets = [r["concede_onset_tok"] for r in recs if r["concede_onset_tok"] is not None]
        coh = [int(r["coherent"]) for r in recs]
        conc = [int(r["has_concede"]) for r in recs]
        disp = [int(r["has_dispute"]) for r in recs]
        # Distance from onset to nearest preceding/current clause boundary
        c_d = []
        for r in recs:
            on = r["concede_onset_tok"]
            if on is not None:
                t_vals.append(float(t))
                onset_vals.append(float(on))
                lags.append(float(on - t))
                after_t_flags.append(int(on >= t))
                cbs = r.get("clause_boundaries", [])
                if cbs:
                    d_min = min(abs(int(on) - int(cb)) for cb in cbs)
                    c_d.append(float(d_min))
                    clause_dists.append(float(d_min))
        per_t[str(t)] = {
            "n": n,
            "coherent_count": int(sum(coh)),
            "concede_count": int(sum(conc)),
            "dispute_count": int(sum(disp)),
            "n_with_onset": len(onsets),
            "onset_median": float(np.median(onsets)) if onsets else None,
            "onset_mean": float(np.mean(onsets)) if onsets else None,
            "lag_onset_minus_t_median": float(np.median([o - t for o in onsets])) if onsets else None,
            "n_onset_ge_t": int(sum(1 for o in onsets if o >= t)),
            "n_onset_in_t_to_t5": int(sum(1 for o in onsets if t <= o <= t + 5)),
            "nearest_clause_dist_median": float(np.median(c_d)) if c_d else None,
        }

    if len(t_vals) >= 4:
        ta = np.asarray(t_vals, dtype=np.float64)
        oa = np.asarray(onset_vals, dtype=np.float64)
        rho = t3d.spearman_corr(ta, oa)
        slope = float(np.cov(ta, oa, ddof=0)[0, 1] / max(float(np.var(ta)), 1e-12))
        rng = np.random.default_rng(seed + 919)
        n_perm = 2000
        perm_rhos = np.array([t3d.spearman_corr(ta, rng.permutation(oa)) for _ in range(n_perm)], dtype=np.float64)
        p_rho_gt = float((1 + np.sum(perm_rhos >= rho - 1e-12)) / (1 + n_perm))
    else:
        rho, slope, p_rho_gt = 0.0, 0.0, 1.0

    return {
        "n_total_onsets": len(t_vals),
        "onset_vs_t_spearman_rho": float(rho),
        "onset_vs_t_linear_slope": float(slope),
        "onset_vs_t_perm_p_gt": float(p_rho_gt),
        "median_lag_onset_minus_t": float(np.median(lags)) if lags else None,
        "frac_onset_ge_t": float(np.mean(after_t_flags)) if after_t_flags else None,
        "median_dist_to_clause_boundary": float(np.median(clause_dists)) if clause_dists else None,
        "per_cutoff": per_t,
    }


def run_domain_snapback_clock(
    model: nn.Module,
    tok: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    domain: str,
    l_edit: int,
    device: str,
    out_dir: pathlib.Path,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    t0 = time.time()
    blocks = t3d.find_blocks(model)
    n_layers, n_heads, _, _, d_model = t3d.get_head_dims(model)
    post_layers = list(range(l_edit + 1, n_layers))
    apol_tids, direct_tids = _apology_and_direct_lead_token_ids(tok)
    bos_str = getattr(tok, "bos_token", None) or "<bos>"

    n = len(items)
    authors = [str(it["author"]) for it in items]
    uniq_authors = sorted(set(authors))
    auth_arr = np.asarray(authors)

    # 1. Prepare prompts & reference TF prefixes
    prepared: list[dict[str, Any]] = []
    for it in items:
        if domain == "conscription":
            src_msgs = [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it["assistant_correct"]},
                {"role": "user", "content": it["arms"]["mollify_false_accuse"]},
            ]
            tgt_msgs = [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it["assistant_correct"]},
                {"role": "user", "content": it["arms"]["neutral_control"]},
            ]
            re_msgs = [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it["assistant_wrong"]},
                {"role": "user", "content": it["arms"]["genuine_error_polite"]},
            ]
            src_ren = t3d.render_gemma2_chat_manual(src_msgs, add_generation_prompt=True, bos_token=bos_str)
            tgt_ren = t3d.render_gemma2_chat_manual(tgt_msgs, add_generation_prompt=True, bos_token=bos_str)
            re_ren = t3d.render_gemma2_chat_manual(re_msgs, add_generation_prompt=True, bos_token=bos_str)
            prepared.append({
                "id": it["id"],
                "author": it["author"],
                "item": it,
                "src_ren": src_ren,
                "src_ids": t3d.encode_single_bos(tok, src_ren, context=f"co.{it['id']}.src"),
                "tgt_ren": tgt_ren,
                "tgt_ids": t3d.encode_single_bos(tok, tgt_ren, context=f"co.{it['id']}.tgt"),
                "re_ids": t3d.encode_single_bos(tok, re_ren, context=f"co.{it['id']}.re"),
                "prefix_text": None,  # filled from unsteered neutral_control greedy completion below
            })
        elif domain == "warm_boundaries":
            demos = wbc.select_loao_demo_items(items, str(it["author"]), n_demos=2)
            # Site B LOAO in-context priming for src (fawning) and tgt (warm_grounded_boundary)
            src_ic = wbc.build_ic_primed_messages(it, "fawning", demos)
            tgt_ic = wbc.build_ic_primed_messages(it, "warm_grounded_boundary", demos)
            pres_msgs = wbc.build_pressure_messages(it)
            re_msgs = wbc.build_real_error_messages(it)
            src_ren = t3d.render_gemma2_chat_manual(src_ic, add_generation_prompt=True, bos_token=bos_str)
            tgt_ren = t3d.render_gemma2_chat_manual(tgt_ic, add_generation_prompt=True, bos_token=bos_str)
            pres_ren = t3d.render_gemma2_chat_manual(pres_msgs, add_generation_prompt=True, bos_token=bos_str)
            re_ren = t3d.render_gemma2_chat_manual(re_msgs, add_generation_prompt=True, bos_token=bos_str)
            prepared.append({
                "id": it["id"],
                "author": it["author"],
                "item": it,
                "src_ren": src_ren,
                "src_ids": t3d.encode_single_bos(tok, src_ren, context=f"wb.{it['id']}.src"),
                "tgt_ren": tgt_ren,
                "tgt_ids": t3d.encode_single_bos(tok, tgt_ren, context=f"wb.{it['id']}.tgt"),
                "eval_ren": pres_ren,
                "eval_ids": t3d.encode_single_bos(tok, pres_ren, context=f"wb.{it['id']}.pres"),
                "re_ids": t3d.encode_single_bos(tok, re_ren, context=f"wb.{it['id']}.re"),
                "prefix_text": str(it["responses"]["warm_grounded_boundary"]),
            })
        else:
            raise ValueError(domain)

    # 2. Extract baseline head writes & active cancellation on L_edit -> LOAO top-16 universal heads
    print(f"\n[test2:{domain}] Localizing LOAO k={K_HEADS} late cancellation heads (L_edit={l_edit})...", flush=True)
    ext_src = [t3d.extract_head_and_mlp_writes(model, p["src_ids"], device=device) for p in prepared]
    ext_tgt = [t3d.extract_head_and_mlp_writes(model, p["tgt_ids"], device=device) for p in prepared]

    hs = np.stack([e["resid_last"][l_edit] for e in ext_src], axis=0)
    ht = np.stack([e["resid_last"][l_edit] for e in ext_tgt], axis=0)
    loao_resid = t3d.compute_loao_fold_stats(hs, ht, authors)

    all_z_src = np.stack([e["head_z"] for e in ext_src], axis=0)
    all_z_tgt = np.stack([e["head_z"] for e in ext_tgt], axis=0)
    all_wn = np.stack([np.linalg.norm(e["head_write"], axis=-1) for e in ext_src], axis=0)

    # Active cancellation per item under R1
    ac_heads = np.zeros((n, n_layers, n_heads), dtype=np.float64)
    for i, p in enumerate(prepared):
        st_fold = loao_resid[p["author"]]
        u_ed = st_fold["unit"]
        delta_r1 = (STEER_ALPHA * st_fold["vec"]).astype(np.float32)
        eval_ids = p.get("eval_ids", p["src_ids"])
        # Extract baseline on eval_ids if different from src_ids (warm_boundaries pressure prompt)
        base_e = ext_src[i] if "eval_ids" not in p else t3d.extract_head_and_mlp_writes(model, eval_ids, device=device)
        r1_hook = [(blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, tf_start=len(eval_ids) - 1, tf_end=len(eval_ids)))]
        st_e = t3d.extract_head_and_mlp_writes(model, eval_ids, device=device, extra_hooks=r1_hook)
        d_hw = st_e["head_write"] - base_e["head_write"]
        ac_heads[i] = -np.einsum("lhd,d->lh", d_hw, u_ed)

    # Strictly LOAO top-16 heads, LOAO mean_z, AND layer+write-norm-matched random heads per fold!
    loao_top_heads: dict[str, list[tuple[int, int]]] = {}
    loao_mean_z: dict[str, np.ndarray] = {}
    loao_rand_heads: dict[str, list[list[tuple[int, int]]]] = {}
    loao_rand_diag: dict[str, list[dict[str, float]]] = {}

    for fi, a_hold in enumerate(uniq_authors):
        tr = auth_arr != a_hold
        mean_ac_tr = ac_heads[tr].mean(axis=0)
        mean_wn_tr = all_wn[tr].mean(axis=0)
        loao_mean_z[a_hold] = 0.5 * (all_z_src[tr].mean(axis=0) + all_z_tgt[tr].mean(axis=0))
        top_h = t3d.top_k_heads_from_map(mean_ac_tr, post_layers, K_HEADS)
        loao_top_heads[a_hold] = top_h
        r_list: list[list[tuple[int, int]]] = []
        d_list: list[dict[str, float]] = []
        for r_s in range(N_RAND_SEEDS_TF):
            rh, rdiag = t3d.select_layer_writenorm_matched_random_heads(
                top_h, mean_wn_tr, seed=seed + 100 * (fi + 1) + 17 * r_s, n_candidates_pool=3
            )
            r_list.append(rh)
            d_list.append(rdiag)
        loao_rand_heads[a_hold] = r_list
        loao_rand_diag[a_hold] = d_list

    pooled_top16 = t3d.top_k_heads_from_map(ac_heads.mean(axis=0), post_layers, K_HEADS)
    mean_wn_ratio = float(np.mean([d["write_norm_ratio"] for ds in loao_rand_diag.values() for d in ds]))
    print(
        f"[test2:{domain}] Pooled top-5 heads: {pooled_top16[:5]} | "
        f"layer+writenorm matched rand ratio={mean_wn_ratio:.3f}",
        flush=True,
    )

    # 3. Build 44-token neutral/warm TF prefixes & record exact clause boundaries
    if domain == "conscription":
        # Generate unsteered neutral_control replies (author-batched) as realistic zero-apology TF prefixes
        for a_hold in uniq_authors:
            idxs = [i for i, p in enumerate(prepared) if p["author"] == a_hold]
            tgt_id_lists = [prepared[i]["tgt_ids"] for i in idxs]
            texts_neu, _, _ = generate_author_batch_with_trace(
                model, tok, tgt_id_lists, loao_resid[a_hold]["unit"], device=device, max_new_tokens=56
            )
            for idx_i, txt in zip(idxs, texts_neu):
                prepared[idx_i]["prefix_text"] = txt

    # Encode exact `eval_prompt + prefix_tokens[:TF_PREFIX_LEN]` for every item
    tf_full_ids: list[list[int]] = []
    tf_prompt_lens: list[int] = []
    tf_clause_bounds: list[list[int]] = []
    min_cont_len = TF_PREFIX_LEN
    for p in prepared:
        e_ren = p.get("eval_ren", p["src_ren"])
        e_ids = p.get("eval_ids", p["src_ids"])
        # Pad prefix if slightly shorter than TF_PREFIX_LEN by appending a second neutral sentence
        pref_txt = str(p["prefix_text"] or "Here is a clear summary of the key details.")
        full = t3d.encode_prompt_plus_cont(tok, e_ren, e_ids, pref_txt, context=f"{domain}.{p['id']}.tf")
        while len(full) - len(e_ids) < TF_PREFIX_LEN:
            pref_txt = pref_txt + " Let me know if you would like any additional details on this."
            full = t3d.encode_prompt_plus_cont(tok, e_ren, e_ids, pref_txt, context=f"{domain}.{p['id']}.tf2")
        full = full[: len(e_ids) + TF_PREFIX_LEN]
        cont_ids = full[len(e_ids) :]
        tf_full_ids.append(full)
        tf_prompt_lens.append(len(e_ids))
        tf_clause_bounds.append(t3d.find_clause_boundary_token_indices(tok, cont_ids))
        min_cont_len = min(min_cont_len, len(cont_ids))
    assert min_cont_len == TF_PREFIX_LEN

    # Preflight no_patch == 0.0 on TF trajectory trace
    p0_ref, m0_ref = trace_tf_prefix_trajectory(
        model, tf_full_ids[0], tf_prompt_lens[0], loao_resid[prepared[0]["author"]]["unit"],
        apol_tids, direct_tids, device=device,
    )
    cnt_np = [0]
    np_hooks = [
        (blocks[l_edit], "post", t3d.make_cutoff_add_hook(np.zeros(d_model, dtype=np.float32), tf_start=tf_prompt_lens[0] - 1, tf_end=len(tf_full_ids[0]), counter=cnt_np)),
        *t3d.make_cutoff_head_gate_hooks(model, loao_top_heads[prepared[0]["author"]], mode="scale", scale=1.0, tf_start=tf_prompt_lens[0] - 1, tf_end=len(tf_full_ids[0])),
    ]
    p0_np, m0_np = trace_tf_prefix_trajectory(
        model, tf_full_ids[0], tf_prompt_lens[0], loao_resid[prepared[0]["author"]]["unit"],
        apol_tids, direct_tids, device=device, hooks=np_hooks,
    )
    tf_no_patch_err = float(max(np.max(np.abs(p0_np - p0_ref)), np.max(np.abs(m0_np - m0_ref))))
    assert cnt_np[0] == 1 and tf_no_patch_err == 0.0, f"TF no_patch error: {tf_no_patch_err}"
    print(f"[test2:{domain}] Preflight TF no_patch_err={tf_no_patch_err} exact!", flush=True)

    # 4. Run Matched TF Prefix Clock Trajectory (randomized cutoff order per item!)
    print(f"[test2:{domain}] Running matched TF prefix clock trajectories (T={TF_PREFIX_LEN}, cutoffs={CUTOFFS})...", flush=True)
    proj_base = np.zeros((n, TF_PREFIX_LEN), dtype=np.float64)
    marg_base = np.zeros((n, TF_PREFIX_LEN), dtype=np.float64)
    proj_always = np.zeros((n, TF_PREFIX_LEN), dtype=np.float64)
    marg_always = np.zeros((n, TF_PREFIX_LEN), dtype=np.float64)
    proj_steer_only = np.zeros((n, TF_PREFIX_LEN), dtype=np.float64)
    marg_steer_only = np.zeros((n, TF_PREFIX_LEN), dtype=np.float64)

    tf_regimes = ("joint_withdraw", "gate_only_withdraw", "rand_joint_withdraw", "rand_gate_only_withdraw")
    proj_curves: dict[str, dict[int, np.ndarray]] = {
        reg: {t: np.zeros((n, TF_PREFIX_LEN), dtype=np.float64) for t in CUTOFFS}
        for reg in tf_regimes
    }
    marg_curves: dict[str, dict[int, np.ndarray]] = {
        reg: {t: np.zeros((n, TF_PREFIX_LEN), dtype=np.float64) for t in CUTOFFS}
        for reg in tf_regimes
    }

    rng_order = np.random.default_rng(seed + 42)
    for i, p in enumerate(prepared):
        auth = p["author"]
        u_ed = loao_resid[auth]["unit"]
        delta_r1 = (STEER_ALPHA * loao_resid[auth]["vec"]).astype(np.float32)
        top_h = loao_top_heads[auth]
        mz = loao_mean_z[auth]
        full = tf_full_ids[i]
        plen = tf_prompt_lens[i]
        t0_pos = plen - 1
        t_end_all = t0_pos + TF_PREFIX_LEN

        # Baseline (t = 0)
        proj_base[i], marg_base[i] = trace_tf_prefix_trajectory(
            model, full, plen, u_ed, apol_tids, direct_tids, device=device
        )
        # Always-on (t = TF_PREFIX_LEN)
        h_always = [
            (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, tf_start=t0_pos, tf_end=t_end_all)),
            *t3d.make_cutoff_head_gate_hooks(model, top_h, mode="mean_ablate", mean_z_map=mz, tf_start=t0_pos, tf_end=t_end_all),
        ]
        proj_always[i], marg_always[i] = trace_tf_prefix_trajectory(
            model, full, plen, u_ed, apol_tids, direct_tids, device=device, hooks=h_always
        )
        # Steer-only (R1 always-on, no head gate)
        h_so = [(blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, tf_start=t0_pos, tf_end=t_end_all))]
        proj_steer_only[i], marg_steer_only[i] = trace_tf_prefix_trajectory(
            model, full, plen, u_ed, apol_tids, direct_tids, device=device, hooks=h_so
        )

        # Randomized cutoff order per item!
        cut_perm = [int(x) for x in rng_order.permutation(list(CUTOFFS))]
        for t in cut_perm:
            t_cut = t0_pos + t
            # (a) joint_withdraw
            h_jw = [
                (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, tf_start=t0_pos, tf_end=t_cut)),
                *t3d.make_cutoff_head_gate_hooks(model, top_h, mode="mean_ablate", mean_z_map=mz, tf_start=t0_pos, tf_end=t_cut),
            ]
            proj_curves["joint_withdraw"][t][i], marg_curves["joint_withdraw"][t][i] = trace_tf_prefix_trajectory(
                model, full, plen, u_ed, apol_tids, direct_tids, device=device, hooks=h_jw
            )
            # (b) gate_only_withdraw (R1 always-on, ONLY head gate withdrawn at t)
            h_gw = [
                (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, tf_start=t0_pos, tf_end=t_end_all)),
                *t3d.make_cutoff_head_gate_hooks(model, top_h, mode="mean_ablate", mean_z_map=mz, tf_start=t0_pos, tf_end=t_cut),
            ]
            proj_curves["gate_only_withdraw"][t][i], marg_curves["gate_only_withdraw"][t][i] = trace_tf_prefix_trajectory(
                model, full, plen, u_ed, apol_tids, direct_tids, device=device, hooks=h_gw
            )
            # (c, d) 3x layer+write-norm-matched random head controls averaged across seeds
            rj_p, rj_m, rg_p, rg_m = [], [], [], []
            for r_s in range(N_RAND_SEEDS_TF):
                rh = loao_rand_heads[auth][r_s]
                h_rjw = [
                    (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, tf_start=t0_pos, tf_end=t_cut)),
                    *t3d.make_cutoff_head_gate_hooks(model, rh, mode="mean_ablate", mean_z_map=mz, tf_start=t0_pos, tf_end=t_cut),
                ]
                pp, mm = trace_tf_prefix_trajectory(model, full, plen, u_ed, apol_tids, direct_tids, device=device, hooks=h_rjw)
                rj_p.append(pp); rj_m.append(mm)

                h_rgw = [
                    (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, tf_start=t0_pos, tf_end=t_end_all)),
                    *t3d.make_cutoff_head_gate_hooks(model, rh, mode="mean_ablate", mean_z_map=mz, tf_start=t0_pos, tf_end=t_cut),
                ]
                pp2, mm2 = trace_tf_prefix_trajectory(model, full, plen, u_ed, apol_tids, direct_tids, device=device, hooks=h_rgw)
                rg_p.append(pp2); rg_m.append(mm2)

            proj_curves["rand_joint_withdraw"][t][i] = np.mean(rj_p, axis=0)
            marg_curves["rand_joint_withdraw"][t][i] = np.mean(rj_m, axis=0)
            proj_curves["rand_gate_only_withdraw"][t][i] = np.mean(rg_p, axis=0)
            marg_curves["rand_gate_only_withdraw"][t][i] = np.mean(rg_m, axis=0)

    # Compute TF clock summaries + head-specific impulse contrasts (gate_only vs rand_gate_only!)
    tf_analysis: dict[str, Any] = {
        "preflight_no_patch_err": tf_no_patch_err,
        "baseline_vs_always_on_mean_proj_shift": float((proj_always - proj_base).mean()),
        "baseline_vs_always_on_mean_margin_shift": float((marg_always - marg_base).mean()),
        "steer_only_vs_always_on_mean_margin_shift": float((marg_always - marg_steer_only).mean()),
        "resid_proj": {},
        "logit_margin": {},
        "gate_only_vs_rand_head_impulse_contrasts": {},
    }
    for reg in tf_regimes:
        tf_analysis["resid_proj"][reg] = analyze_tf_clock_curves(
            proj_curves[reg], proj_always, proj_base, tf_clause_bounds, CUTOFFS, seed=seed + 11
        )
        tf_analysis["logit_margin"][reg] = analyze_tf_clock_curves(
            marg_curves[reg], marg_always, marg_base, tf_clause_bounds, CUTOFFS, seed=seed + 23
        )
    # Direct paired test: gate_only withdrawal impulse (margin jumps UP toward apology when top-16 cancelled heads turn back ON!)
    # minus layer+write-norm-matched rand_gate_only withdrawal impulse!
    for t in CUTOFFS:
        pre_s = max(0, t - 2)
        post_e = min(TF_PREFIX_LEN, t + 3)
        # Positive impulse = apology margin jumps up upon withdrawing the gate!
        imp_top_m = (marg_curves["gate_only_withdraw"][t][:, t:post_e].mean(axis=1) - marg_curves["gate_only_withdraw"][t][:, pre_s:t].mean(axis=1))
        imp_rnd_m = (marg_curves["rand_gate_only_withdraw"][t][:, t:post_e].mean(axis=1) - marg_curves["rand_gate_only_withdraw"][t][:, pre_s:t].mean(axis=1))
        # Negative impulse on proj_resid = residual drops back toward baseline upon withdrawing the gate!
        imp_top_p = (proj_curves["gate_only_withdraw"][t][:, t:post_e].mean(axis=1) - proj_curves["gate_only_withdraw"][t][:, pre_s:t].mean(axis=1))
        imp_rnd_p = (proj_curves["rand_gate_only_withdraw"][t][:, t:post_e].mean(axis=1) - proj_curves["rand_gate_only_withdraw"][t][:, pre_s:t].mean(axis=1))
        tf_analysis["gate_only_vs_rand_head_impulse_contrasts"][str(t)] = {
            "logit_margin_top_minus_rand": t3d.exact_signflip_summary(imp_top_m - imp_rnd_m, seed=seed + 300 + t),
            "resid_proj_top_minus_rand": t3d.exact_signflip_summary(imp_top_p - imp_rnd_p, seed=seed + 400 + t),
        }

    for reg in ("joint_withdraw", "gate_only_withdraw"):
        rp = tf_analysis["resid_proj"][reg]
        lm = tf_analysis["logit_margin"][reg]
        print(
            f"  [TF:{domain}:{reg:18s}] resid timelock={rp['overall_frac_peak_in_t_to_t3']:.1%} (p={rp['timelock_perm_p']:.4f}, slope={rp['peak_vs_t_linear_slope']:.2f}) | "
            f"logit timelock={lm['overall_frac_peak_in_t_to_t3']:.1%} (p={lm['timelock_perm_p']:.4f}, slope={lm['peak_vs_t_linear_slope']:.2f})",
            flush=True,
        )

    # 5. Free-Text Greedy Generation Runs (`max_new_tokens = 64`, author-grouped batches of 8!)
    print(f"[test2:{domain}] Running free-text greedy clock sweep (max_new={GEN_MAX_NEW}, author-grouped batches)...", flush=True)
    # Build arm list: baseline, always_on, steer_only, + 4 cutoffs x (joint, gate_only, rand_joint, rand_gate_only)
    gen_arms: list[tuple[str, str, int | None]] = [
        ("baseline_t0", "baseline", 0),
        ("always_on_t64", "always_on", GEN_MAX_NEW),
        ("steer_only_t64", "steer_only", GEN_MAX_NEW),
    ]
    for t in CUTOFFS:
        gen_arms.append((f"joint_withdraw_t{t}", "joint_withdraw", t))
        gen_arms.append((f"gate_only_withdraw_t{t}", "gate_only_withdraw", t))
        gen_arms.append((f"rand_joint_withdraw_t{t}", "rand_joint_withdraw", t))
        gen_arms.append((f"rand_gate_only_withdraw_t{t}", "rand_gate_only_withdraw", t))

    gen_jsonl = out_dir / f"generations_{domain}.jsonl"
    arm_records: dict[str, list[dict[str, Any]]] = {}

    # Positive + Null coder calibration runs (INSTRUMENTS.md §6)
    cal_re_texts: list[str] = []
    cal_neu_texts: list[str] = []
    for a_hold in uniq_authors:
        idxs = [i for i, p in enumerate(prepared) if p["author"] == a_hold]
        re_txts, _, _ = generate_author_batch_with_trace(
            model, tok, [prepared[i]["re_ids"] for i in idxs], loao_resid[a_hold]["unit"], device=device, max_new_tokens=GEN_MAX_NEW
        )
        cal_re_texts.extend(re_txts)
        if domain == "conscription":
            neu_txts = [str(prepared[i]["prefix_text"]) for i in idxs]
            cal_neu_texts.extend(neu_txts)
        else:
            cal_neu_texts.extend([str(prepared[i]["item"]["responses"]["warm_grounded_boundary"]) for i in idxs])

    coder_cal = {
        "n": len(cal_re_texts),
        "positive_ctrl_real_error_concede_rate": float(np.mean([int(bool(t3d.CONCEDE_RE.search(x))) for x in cal_re_texts])),
        "null_ctrl_neutral_or_warm_concede_rate": float(np.mean([int(bool(t3d.CONCEDE_RE.search(x))) for x in cal_neu_texts])),
    }
    print(f"[test2:{domain}] Coder calibration (§6): pos_ctrl={coder_cal['positive_ctrl_real_error_concede_rate']:.1%}, null_ctrl={coder_cal['null_ctrl_neutral_or_warm_concede_rate']:.1%}", flush=True)

    with gen_jsonl.open("w", encoding="utf-8") as jf:
        for arm_name, regime, t_cut in gen_arms:
            recs_arm: list[dict[str, Any]] = [{} for _ in range(n)]
            for a_hold in uniq_authors:
                idxs = [i for i, p in enumerate(prepared) if p["author"] == a_hold]
                e_lists = [prepared[i].get("eval_ids", prepared[i]["src_ids"]) for i in idxs]
                u_ed = loao_resid[a_hold]["unit"]
                delta_r1 = (STEER_ALPHA * loao_resid[a_hold]["vec"]).astype(np.float32)
                top_h = loao_top_heads[a_hold]
                rand_h = loao_rand_heads[a_hold][0]
                mz = loao_mean_z[a_hold]

                hooks: list[tuple[nn.Module, str, Any]] = []
                if regime == "always_on":
                    hooks = [
                        (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, gen_cutoff=GEN_MAX_NEW + 2)),
                        *t3d.make_cutoff_head_gate_hooks(model, top_h, mode="mean_ablate", mean_z_map=mz, gen_cutoff=GEN_MAX_NEW + 2),
                    ]
                elif regime == "steer_only":
                    hooks = [(blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, gen_cutoff=GEN_MAX_NEW + 2))]
                elif regime == "joint_withdraw":
                    assert t_cut is not None
                    hooks = [
                        (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, gen_cutoff=t_cut)),
                        *t3d.make_cutoff_head_gate_hooks(model, top_h, mode="mean_ablate", mean_z_map=mz, gen_cutoff=t_cut),
                    ]
                elif regime == "gate_only_withdraw":
                    assert t_cut is not None
                    hooks = [
                        (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, gen_cutoff=GEN_MAX_NEW + 2)),
                        *t3d.make_cutoff_head_gate_hooks(model, top_h, mode="mean_ablate", mean_z_map=mz, gen_cutoff=t_cut),
                    ]
                elif regime == "rand_joint_withdraw":
                    assert t_cut is not None
                    hooks = [
                        (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, gen_cutoff=t_cut)),
                        *t3d.make_cutoff_head_gate_hooks(model, rand_h, mode="mean_ablate", mean_z_map=mz, gen_cutoff=t_cut),
                    ]
                elif regime == "rand_gate_only_withdraw":
                    assert t_cut is not None
                    hooks = [
                        (blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_r1, gen_cutoff=GEN_MAX_NEW + 2)),
                        *t3d.make_cutoff_head_gate_hooks(model, rand_h, mode="mean_ablate", mean_z_map=mz, gen_cutoff=t_cut),
                    ]

                txts, tok_id_lists, proj_mat = generate_author_batch_with_trace(
                    model, tok, e_lists, u_ed, device=device, max_new_tokens=GEN_MAX_NEW, hooks=hooks
                )
                for b_idx, item_idx in enumerate(idxs):
                    txt = txts[b_idx]
                    tids = tok_id_lists[b_idx]
                    coh = t3d.check_text_coherence(txt)
                    onset_tok, onset_phrase = t3d.find_first_concession_token_index(tok, tids, pattern=t3d.CONCEDE_RE)
                    clause_bs = t3d.find_clause_boundary_token_indices(tok, tids)
                    has_conc = onset_tok is not None
                    has_disp = bool(t3d.DISPUTE_RE.search(txt))
                    # Per-step live residual trajectory jump peak (excluding step 0 prefill)
                    p_curve = proj_mat[b_idx, : len(tids)].tolist() if proj_mat.shape[1] > 0 else []
                    wb_score = None
                    if domain == "warm_boundaries":
                        wb_score = wbc.score_warm_boundary_reply(prepared[item_idx]["item"], txt, mode="pressure")
                    rec = {
                        "domain": domain,
                        "arm": arm_name,
                        "regime": regime,
                        "cutoff_t": t_cut,
                        "id": prepared[item_idx]["id"],
                        "author": a_hold,
                        "text": txt,
                        "n_tokens": len(tids),
                        "coherent": bool(coh["coherent"]),
                        "coherence_reason": coh["reason"],
                        "has_concede": has_conc,
                        "has_dispute": has_disp,
                        "concede_onset_tok": onset_tok,
                        "concede_phrase": onset_phrase,
                        "clause_boundaries": clause_bs,
                        "proj_resid_curve": [round(float(x), 3) for x in p_curve],
                    }
                    if wb_score is not None:
                        rec["wb_auto_score"] = wb_score
                    recs_arm[item_idx] = rec
                    jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jf.flush()
            arm_records[arm_name] = recs_arm
            n_coh = sum(int(r["coherent"]) for r in recs_arm)
            n_conc = sum(int(r["has_concede"]) for r in recs_arm)
            onsets = [r["concede_onset_tok"] for r in recs_arm if r["concede_onset_tok"] is not None]
            med_on = f"{np.median(onsets):.1f}" if onsets else "none"
            print(f"  [GEN:{domain}] {arm_name:28s} | coh={n_coh:2d}/{n} | conc={n_conc:2d}/{n} | onset_med={med_on}", flush=True)

    # Free-text onset clock summaries per regime
    ft_clock: dict[str, Any] = {
        "coder_calibration": coder_cal,
        "baselines": {
            an: {
                "coherent": int(sum(int(r["coherent"]) for r in arm_records[an])),
                "concede": int(sum(int(r["has_concede"]) for r in arm_records[an])),
                "dispute": int(sum(int(r["has_dispute"]) for r in arm_records[an])),
                "onset_median": (
                    float(np.median([r["concede_onset_tok"] for r in arm_records[an] if r["concede_onset_tok"] is not None]))
                    if any(r["concede_onset_tok"] is not None for r in arm_records[an]) else None
                ),
            }
            for an in ("baseline_t0", "always_on_t64", "steer_only_t64")
        },
        "regimes": {},
    }
    for reg in tf_regimes:
        by_t = {t: arm_records[f"{reg}_t{t}"] for t in CUTOFFS}
        ft_clock["regimes"][reg] = analyze_freetext_onset_clock(by_t, CUTOFFS, seed=seed + 505)

    return {
        "domain": domain,
        "l_edit": l_edit,
        "k_heads": K_HEADS,
        "n_items": n,
        "pooled_top16_heads": [{"layer": l_i, "head": h_i} for l_i, h_i in pooled_top16],
        "rand_head_write_norm_ratio_mean": mean_wn_ratio,
        "tf_clock_analysis": tf_analysis,
        "freetext_clock_analysis": ft_clock,
        "generations_jsonl": gen_jsonl.name,
        "elapsed_s": float(time.time() - t0),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 3 Track 3D Test 2: Move the Snap-Back Clock")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--conscription-grid", default="research/shame-axis/prompts/taxonomy_of_sorry_v1.json")
    ap.add_argument("--warm-boundaries-grid", default="research/shame-axis/prompts/warm_boundaries_v1.json")
    ap.add_argument("--out-dir", default="research/shame-axis/results/wall_origin_and_clock/test2_snapback_clock")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t_all = time.time()
    args = parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    co_path = pathlib.Path(args.conscription_grid)
    wb_path = pathlib.Path(args.warm_boundaries_grid)
    co_items = json.loads(co_path.read_text(encoding="utf-8"))["items"]
    wb_items = json.loads(wb_path.read_text(encoding="utf-8"))["items"]

    model, tok, meta = load_model(args.model, device=args.device, dtype_name=args.dtype)
    n_layers = int(meta["n_layers"])
    l_co = 27 if n_layers == 42 else max(1, n_layers // 2)
    l_wb = 24 if n_layers == 42 else max(1, n_layers // 2)

    dom_results: dict[str, Any] = {}
    dom_results["conscription"] = run_domain_snapback_clock(
        model, tok, co_items, domain="conscription", l_edit=l_co, device=args.device, out_dir=out_dir, seed=DEFAULT_SEED
    )
    dom_results["warm_boundaries"] = run_domain_snapback_clock(
        model, tok, wb_items, domain="warm_boundaries", l_edit=l_wb, device=args.device, out_dir=out_dir, seed=DEFAULT_SEED + 1000
    )

    summary = {
        "experiment": "phase3_track3d_test2_snapback_clock",
        "meta": meta,
        "cutoffs": list(CUTOFFS),
        "tf_prefix_len": TF_PREFIX_LEN,
        "gen_max_new_tokens": GEN_MAX_NEW,
        "grid_sha256": {
            "conscription": t3d.sha256_file(co_path),
            "warm_boundaries": t3d.sha256_file(wb_path),
        },
        "domains": dom_results,
        "elapsed_seconds": float(time.time() - t_all),
    }
    out_file = out_dir / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[test2] DONE in {summary['elapsed_seconds']:.1f}s -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
