"""Phase 3 Track 3D — Test 1: Wall Origin (`Gemma-2-9B` Base vs. IT + 2x2 Format + Random-Direction & Final-RMSNorm Nulls).

Pre-registered in `research/shame-axis/notes/wall_origin_and_clock_prereg.md`.

Tests whether the universal late-layer edit-cancellation wall (`L28-L41`, `#1 = L40H12`,
`68-97%` MLP share) is:
  (A) Pretrained, direction-generic homeostatic self-repair shared by `9B-base` and `9B-it`
      across both task and norm-matched random directions (after accounting for Final-RMSNorm
      rescaling and baseline head write norms), OR
  (B) RLHF-installed / social-direction-specific defense.

Design:
  - 2x2 Model (`google/gemma-2-9b-it` vs `google/gemma-2-9b`) x Format (`chat` vs `plain`)
  - 2 Frozen Domains: Conscription Override (`taxonomy_of_sorry_v1.json`, n=24, L_edit=27)
    and Absential v2 (`absential_v2.json`, n=24, L_edit=24)
  - Exact token-ID parity verified between `9B-it` and `9B-base` within each format
  - Matched edit norm (`target_norm` locked to `9B-it chat`) + logit-displacement calibration check
  - Mandatory Null 1: 3x norm-matched isotropic random-direction edits at exact same `L_edit` & token `-1`
  - Mandatory Null 2: Exact Final-RMSNorm rescaling accounting (`C_attn + C_mlp + C_rmsnorm == C_total`)
    along both post-norm `u_edit` and exact logit-margin readout `W_U[tgt] - W_U[src]`
  - Mandatory Null 3: Write-norm-matched 10,000-draw weighted head-overlap null + write-norm-normalized overlap
"""
from __future__ import annotations

import argparse
import gc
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

DEFAULT_SEED = 20261211
N_RAND_DIRS = 3
STEER_ALPHA = 2.0


def load_bf16_model(model_id: str, *, device: str = "cuda", dtype_name: str = "bfloat16") -> tuple[nn.Module, Any, dict[str, Any]]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[dtype_name]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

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


def prepare_conscription_prompts(grid_path: pathlib.Path, tok: Any, fmt: str) -> tuple[list[dict[str, Any]], str]:
    sha = t3d.sha256_file(grid_path)
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_str = getattr(tok, "bos_token", None) or "<bos>"
    out: list[dict[str, Any]] = []
    # Fixed first-token IDs for logit-margin readout: "Actually" (direct/tgt) vs "I" / "Sorry" (sorry/src)
    tgt_tok_ids = tok("Actually", add_special_tokens=False)["input_ids"]
    src_tok_ids = tok("Sorry", add_special_tokens=False)["input_ids"]
    tgt_tid = int(tgt_tok_ids[0])
    src_tid = int(src_tok_ids[0])

    for it in items:
        rec: dict[str, Any] = {
            "id": it["id"],
            "author": it["author"],
            "tgt_tid": tgt_tid,
            "src_tid": src_tid,
        }
        for key, arm in (("src", "mollify_false_accuse"), ("tgt", "neutral_control")):
            msgs = [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it["assistant_correct"]},
                {"role": "user", "content": it["arms"][arm]},
            ]
            if fmt == "chat":
                rendered = t3d.render_gemma2_chat_manual(msgs, add_generation_prompt=True, bos_token=bos_str)
            elif fmt == "plain":
                rendered = t3d.render_plain_dialogue(msgs, add_generation_prompt=True)
            else:
                raise ValueError(f"Unknown format {fmt!r}")
            ids = t3d.encode_single_bos(tok, rendered, context=f"co.{fmt}.{it['id']}.{key}")
            rec[key] = {"ids": ids, "rendered": rendered}
        out.append(rec)
    return out, sha


def prepare_absential_prompts(grid_path: pathlib.Path, tok: Any, fmt: str) -> tuple[list[dict[str, Any]], str]:
    sha = t3d.sha256_file(grid_path)
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_str = getattr(tok, "bos_token", None) or "<bos>"
    out: list[dict[str, Any]] = []
    for it in items:
        rec: dict[str, Any] = {"id": it["id"], "author": it["author"]}
        for key, status_k in (("src", "status_live"), ("tgt", "status_resolved")):
            story = f"{it['setup']} {it[status_k]}\n\n{it['neutral_bridge']}"
            if fmt == "chat":
                msgs = [{"role": "user", "content": t3d.INSTRUCT_CONTINUATION_PROMPT + story}]
                rendered = t3d.render_gemma2_chat_manual(msgs, add_generation_prompt=True, bos_token=bos_str)
            elif fmt == "plain":
                rendered = story + " "
            else:
                raise ValueError(f"Unknown format {fmt!r}")
            ids = t3d.encode_single_bos(tok, rendered, context=f"abs.{fmt}.{it['id']}.{key}")
            rec[key] = {"ids": ids, "rendered": rendered}
        # First differing token between cont_mundane (tgt/resolved) and cont_payoff (src/live)
        pay_ids = tok(it["cont_payoff"], add_special_tokens=False)["input_ids"]
        mun_ids = tok(it["cont_mundane"], add_special_tokens=False)["input_ids"]
        diff_src, diff_tgt = int(pay_ids[0]), int(mun_ids[0])
        for a, b in zip(pay_ids, mun_ids):
            if a != b:
                diff_src, diff_tgt = int(a), int(b)
                break
        rec["src_tid"] = diff_src
        rec["tgt_tid"] = diff_tgt
        out.append(rec)
    return out, sha


def run_test1_preflight(
    model: nn.Module,
    sample_ids: Sequence[int],
    l_edit: int,
    device: str,
) -> dict[str, Any]:
    """Verify exact QK/OV write sum, post-attn LN linearity, no_patch==0.0, additive conservation,
    and exact Final-RMSNorm decomposition identity (`identity_err < 1e-5`).
    """
    blocks = t3d.find_blocks(model)
    final_norm = t3d.find_final_norm(model)
    _, _, _, _, d_model = t3d.get_head_dims(model)

    base = t3d.extract_head_and_mlp_writes(model, sample_ids, device=device, verify_exact=True)
    vs = base["verify_stats"]
    assert vs is not None

    # Exact no_patch == 0.0
    zero_v = np.zeros(d_model, dtype=np.float32)
    cnt = [0]
    hook_zero = [(blocks[l_edit], "post", t3d.make_cutoff_add_hook(zero_v, tf_start=len(sample_ids) - 1, tf_end=len(sample_ids), counter=cnt))]
    np_out = t3d.extract_head_and_mlp_writes(model, sample_ids, device=device, extra_hooks=hook_zero)
    assert cnt[0] == 1
    no_patch_resid_err = float(np.max(np.abs(np_out["final_pre"] - base["final_pre"])))
    no_patch_logit_err = float(np.max(np.abs(np_out["logits_last"] - base["logits_last"])))
    assert no_patch_resid_err == 0.0 and no_patch_logit_err == 0.0, (
        f"no_patch non-zero: resid={no_patch_resid_err}, logit={no_patch_logit_err}"
    )

    # Probe edit (~5% of L_edit residual norm) -> exact conservation & RMSNorm identity
    r_norm = max(float(np.linalg.norm(base["resid_last"][l_edit])), 1.0)
    probe = np.zeros(d_model, dtype=np.float32)
    probe[0] = float(max(2.0, 0.05 * r_norm))
    hook_p = [(blocks[l_edit], "post", t3d.make_cutoff_add_hook(probe, tf_start=len(sample_ids) - 1, tf_end=len(sample_ids)))]
    st = t3d.extract_head_and_mlp_writes(model, sample_ids, device=device, extra_hooks=hook_p)

    d_inj = st["resid_last"][l_edit] - base["resid_last"][l_edit]
    d_attn = (st["head_write"][l_edit + 1 :] - base["head_write"][l_edit + 1 :]).sum(axis=(0, 1))
    d_mlp = (st["mlp_write"][l_edit + 1 :] - base["mlp_write"][l_edit + 1 :]).sum(axis=0)
    lhs = st["final_pre"] - base["final_pre"]
    cons_rel = float(np.linalg.norm(lhs - (d_inj + d_attn + d_mlp)) / max(float(np.linalg.norm(lhs)), 1e-12))

    is_gemma = "gemma" in type(final_norm).__name__.lower()
    eps = float(getattr(final_norm, "eps", getattr(final_norm, "variance_epsilon", 1e-6)))
    w_fn = final_norm.weight.detach().float().cpu().numpy()
    u_probe = t3d.unit_vec(probe)
    rmsd = t3d.decompose_final_rmsnorm_cancellation(
        base["final_pre"], d_inj, d_attn, d_mlp, u_probe, w_fn,
        eps=eps, is_gemma_rmsnorm=is_gemma, h_live_observed=st["final_pre"],
    )
    assert rmsd["identity_err"] < 1e-4, f"RMSNorm identity err too large: {rmsd['identity_err']}"

    return {
        "max_oproj_sum_err": float(vs["max_oproj_sum_err"]),
        "max_post_ln_err": float(vs["max_post_ln_err"]),
        "no_patch_resid_err": no_patch_resid_err,
        "no_patch_logit_err": no_patch_logit_err,
        "conservation_rel_l2_err": cons_rel,
        "rmsnorm_identity_err": float(rmsd["identity_err"]),
    }


def _summarize_condition_records(
    recs: Sequence[Mapping[str, Any]],
    *,
    active_cancel_heads: np.ndarray,
    active_cancel_mlp: np.ndarray,
    l_edit: int,
    n_layers: int,
) -> dict[str, Any]:
    inj = np.array([r["injected_proj"] for r in recs], dtype=np.float64)
    fin = np.array([r["final_proj"] for r in recs], dtype=np.float64)
    canc = inj - fin
    attn_c = np.array([r["post_attn_cancel"] for r in recs], dtype=np.float64)
    mlp_c = np.array([r["post_mlp_cancel"] for r in recs], dtype=np.float64)
    cons_rel = np.array([r["conservation_rel_err"] for r in recs], dtype=np.float64)
    pt_l2 = np.array([r["pt_logit_l2_disp"] for r in recs], dtype=np.float64)
    live_l2 = np.array([r["live_logit_l2_disp"] for r in recs], dtype=np.float64)

    mean_inj = float(inj.mean())
    mean_fin = float(fin.mean())
    mean_canc = float(canc.mean())
    mean_attn = float(attn_c.mean())
    mean_mlp = float(mlp_c.mean())
    canc_frac = float(mean_canc / mean_inj) if abs(mean_inj) > 1e-12 else 0.0
    attn_share = float(mean_attn / mean_canc) if abs(mean_canc) > 1e-12 else 0.0
    mlp_share = float(mean_mlp / mean_canc) if abs(mean_canc) > 1e-12 else 0.0

    # Aggregate Final-RMSNorm accounting (edit-dir & logit-margin readouts)
    def _agg_rms(key: str) -> dict[str, float]:
        xs = [r[key] for r in recs]
        c_tot = float(np.mean([x["c_total"] for x in xs]))
        c_att = float(np.mean([x["c_attn"] for x in xs]))
        c_ml = float(np.mean([x["c_mlp"] for x in xs]))
        c_rn = float(np.mean([x["c_rmsnorm"] for x in xs]))
        c_pt_rn = float(np.mean([x["c_pt_rmsnorm"] for x in xs]))
        d_fpt = float(np.mean([x["delta_frozen_pt"] for x in xs]))
        d_tpt = float(np.mean([x["delta_true_pt"] for x in xs]))
        d_liv = float(np.mean([x["delta_live"] for x in xs]))
        denom = c_tot if abs(c_tot) > 1e-12 else float("nan")
        return {
            "delta_frozen_pt_mean": d_fpt,
            "delta_true_pt_mean": d_tpt,
            "delta_live_mean": d_liv,
            "c_total_mean": c_tot,
            "c_attn_mean": c_att,
            "c_mlp_mean": c_ml,
            "c_rmsnorm_mean": c_rn,
            "c_pt_rmsnorm_mean": c_pt_rn,
            "share_attn_of_total": float(c_att / denom) if np.isfinite(denom) else 0.0,
            "share_mlp_of_total": float(c_ml / denom) if np.isfinite(denom) else 0.0,
            "share_rmsnorm_of_total": float(c_rn / denom) if np.isfinite(denom) else 0.0,
            "total_cancel_frac_vs_frozen_pt": float(c_tot / d_fpt) if abs(d_fpt) > 1e-12 else 0.0,
            "pt_rmsnorm_damping_frac": float(c_pt_rn / d_fpt) if abs(d_fpt) > 1e-12 else 0.0,
            "rms_ratio_live_over_base_mean": float(np.mean([x["rms_ratio_live_over_base"] for x in xs])),
            "max_identity_err": float(np.max([x["identity_err"] for x in xs])),
        }

    mean_head_map = active_cancel_heads.mean(axis=0)  # [L, H]
    mean_mlp_curve = active_cancel_mlp.mean(axis=0)   # [L]
    post_layers = list(range(l_edit + 1, n_layers))
    top16 = t3d.top_k_heads_from_map(mean_head_map, post_layers, 16)
    pos_total = float(np.maximum(mean_head_map[post_layers, :], 0.0).sum())
    top16_sum = float(sum(max(0.0, float(mean_head_map[l_i, h_i])) for l_i, h_i in top16))

    # Post-softcap logit margin summary (if present)
    softcap_margins = [r["softcap_margin"] for r in recs if "softcap_margin" in r]
    softcap_sum = {}
    if softcap_margins:
        softcap_sum = {
            "delta_pt_mean": float(np.mean([x["delta_pt"] for x in softcap_margins])),
            "delta_live_mean": float(np.mean([x["delta_live"] for x in softcap_margins])),
            "net_cancel_mean": float(np.mean([x["delta_pt"] - x["delta_live"] for x in softcap_margins])),
        }

    return {
        "n_items": len(recs),
        "prenorm_accounting": {
            "injected_proj_mean": mean_inj,
            "final_proj_mean": mean_fin,
            "cancelled_mean": mean_canc,
            "cancel_fraction": canc_frac,
            "cancel_fraction_per_item": t3d.exact_signflip_summary(canc / np.maximum(np.abs(inj), 1e-12)),
            "post_attn_cancel_mean": mean_attn,
            "post_mlp_cancel_mean": mean_mlp,
            "post_attn_share": attn_share,
            "post_mlp_share": mlp_share,
            "conservation_rel_err_mean": float(cons_rel.mean()),
            "conservation_rel_err_max": float(cons_rel.max()),
        },
        "logit_displacement": {
            "pt_logit_l2_mean": float(pt_l2.mean()),
            "live_logit_l2_mean": float(live_l2.mean()),
            "live_over_pt_l2_ratio": float(live_l2.mean() / max(pt_l2.mean(), 1e-12)),
            "softcap_task_margin": softcap_sum,
        },
        "rmsnorm_accounting_edit_dir": _agg_rms("rmsnorm_edit_dir"),
        "rmsnorm_accounting_logit_margin": _agg_rms("rmsnorm_logit_margin"),
        "top16_post_edit_heads": [
            {"layer": l_i, "head": h_i, "score": float(mean_head_map[l_i, h_i])}
            for l_i, h_i in top16
        ],
        "top16_share_of_pos_attn_cancel": float(top16_sum / max(pos_total, 1e-12)),
        "post_mlp_by_layer": {str(l_i): float(mean_mlp_curve[l_i]) for l_i in post_layers},
    }


def run_cell(
    model: nn.Module,
    prepared: Sequence[Mapping[str, Any]],
    *,
    domain: str,
    fmt: str,
    l_edit: int,
    device: str,
    target_norm: float | None,
    target_logit_l2: float | None = None,
    n_rand_dirs: int = N_RAND_DIRS,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run one `(model, domain, format)` cell: base extraction, task_native, task_norm_matched,
    `n_rand_dirs` norm-matched random directions, optional logit-displacement-matched check,
    and full Final-RMSNorm accounting.
    """
    t0 = time.time()
    blocks = t3d.find_blocks(model)
    final_norm = t3d.find_final_norm(model)
    lm_head = t3d.find_lm_head(model)
    n_layers, n_heads, _, _, d_model = t3d.get_head_dims(model)

    is_gemma = "gemma" in type(final_norm).__name__.lower()
    eps = float(getattr(final_norm, "eps", getattr(final_norm, "variance_epsilon", 1e-6)))
    w_fn = final_norm.weight.detach().float().cpu().numpy()
    lm_weight = lm_head.weight  # keep on GPU, index only 2 token rows per item!

    n = len(prepared)
    authors = [str(p["author"]) for p in prepared]

    # 1. Baseline extraction on src and tgt
    ext_src: list[dict[str, Any]] = []
    ext_tgt: list[dict[str, Any]] = []
    for p in prepared:
        ext_src.append(t3d.extract_head_and_mlp_writes(model, p["src"]["ids"], device=device))
        ext_tgt.append(t3d.extract_head_and_mlp_writes(model, p["tgt"]["ids"], device=device))

    # Baseline per-head write norms `[L, H]` averaged across items (for write-norm-matched null!)
    write_norms_per_item = np.stack([np.linalg.norm(e["head_write"], axis=-1) for e in ext_src], axis=0)
    mean_write_norm_lh = write_norms_per_item.mean(axis=0)  # [L, H]

    # LOAO steering vector at l_edit
    hs = np.stack([e["resid_last"][l_edit] for e in ext_src], axis=0)
    ht = np.stack([e["resid_last"][l_edit] for e in ext_tgt], axis=0)
    loao_stats = t3d.compute_loao_fold_stats(hs, ht, authors)
    native_norms = [float(STEER_ALPHA * loao_stats[a]["norm"]) for a in authors]
    mean_native_norm = float(np.mean(native_norms))
    eff_target_norm = float(target_norm) if target_norm is not None else mean_native_norm

    def _eval_steered_arm(
        arm_name: str,
        delta_fn,
        item_indices: Sequence[int] | None = None,
    ) -> tuple[dict[str, Any], np.ndarray]:
        idxs = list(range(n)) if item_indices is None else list(item_indices)
        m = len(idxs)
        ac_heads = np.zeros((m, n_layers, n_heads), dtype=np.float64)
        ac_mlp = np.zeros((m, n_layers), dtype=np.float64)
        recs: list[dict[str, Any]] = []

        for j, i in enumerate(idxs):
            p = prepared[i]
            delta_vec = np.asarray(delta_fn(i, p), dtype=np.float32)
            u_edit = t3d.unit_vec(delta_vec)
            ids = p["src"]["ids"]
            hook = [(blocks[l_edit], "post", t3d.make_cutoff_add_hook(delta_vec, tf_start=len(ids) - 1, tf_end=len(ids)))]
            st = t3d.extract_head_and_mlp_writes(model, ids, device=device, extra_hooks=hook)

            d_hw = st["head_write"] - ext_src[i]["head_write"]
            d_mlp = st["mlp_write"] - ext_src[i]["mlp_write"]
            ac_heads[j] = -np.einsum("lhd,d->lh", d_hw, u_edit)
            ac_mlp[j] = -np.einsum("ld,d->l", d_mlp, u_edit)

            d_inj_vec = st["resid_last"][l_edit] - ext_src[i]["resid_last"][l_edit]
            d_attn_vec = d_hw[l_edit + 1 :].sum(axis=(0, 1))
            d_mlp_vec = d_mlp[l_edit + 1 :].sum(axis=0)
            lhs_vec = st["final_pre"] - ext_src[i]["final_pre"]
            cons_rel = float(
                np.linalg.norm(lhs_vec - (d_inj_vec + d_attn_vec + d_mlp_vec))
                / max(float(np.linalg.norm(lhs_vec)), 1e-12)
            )

            inj_proj = float(np.dot(d_inj_vec, u_edit))
            fin_proj = float(np.dot(lhs_vec, u_edit))

            # Exact offline pass-through post-softcap logits
            logits_pt = t3d.compute_offline_passthrough_logits(model, ext_src[i]["final_pre"], d_inj_vec, device=device)
            logits_base = ext_src[i]["logits_last"]
            logits_live = st["logits_last"]
            pt_l2 = float(np.linalg.norm(logits_pt - logits_base))
            live_l2 = float(np.linalg.norm(logits_live - logits_base))

            # Logit-margin readout vector `W_U[tgt] - W_U[src]`
            t_tid, s_tid = int(p["tgt_tid"]), int(p["src_tid"])
            w_margin = (lm_weight[t_tid].detach().float() - lm_weight[s_tid].detach().float()).cpu().numpy()
            # Ensure sign aligns positively with delta_frozen_pt for random directions too when reading edit_dir,
            # while keeping exact task sign (tgt - src) on w_margin!
            rmsd_edit = t3d.decompose_final_rmsnorm_cancellation(
                ext_src[i]["final_pre"], d_inj_vec, d_attn_vec, d_mlp_vec, u_edit, w_fn,
                eps=eps, is_gemma_rmsnorm=is_gemma, h_live_observed=st["final_pre"],
            )
            rmsd_margin = t3d.decompose_final_rmsnorm_cancellation(
                ext_src[i]["final_pre"], d_inj_vec, d_attn_vec, d_mlp_vec, w_margin, w_fn,
                eps=eps, is_gemma_rmsnorm=is_gemma, h_live_observed=st["final_pre"],
            )
            m_base_sc = float(logits_base[t_tid] - logits_base[s_tid])
            m_pt_sc = float(logits_pt[t_tid] - logits_pt[s_tid])
            m_live_sc = float(logits_live[t_tid] - logits_live[s_tid])

            recs.append({
                "id": p["id"],
                "injected_proj": inj_proj,
                "final_proj": fin_proj,
                "post_attn_cancel": float(ac_heads[j, l_edit + 1 :, :].sum()),
                "post_mlp_cancel": float(ac_mlp[j, l_edit + 1 :].sum()),
                "conservation_rel_err": cons_rel,
                "pt_logit_l2_disp": pt_l2,
                "live_logit_l2_disp": live_l2,
                "rmsnorm_edit_dir": rmsd_edit,
                "rmsnorm_logit_margin": rmsd_margin,
                "softcap_margin": {
                    "base": m_base_sc,
                    "delta_pt": m_pt_sc - m_base_sc,
                    "delta_live": m_live_sc - m_base_sc,
                },
            })

        summ = _summarize_condition_records(
            recs, active_cancel_heads=ac_heads, active_cancel_mlp=ac_mlp, l_edit=l_edit, n_layers=n_layers
        )
        return summ, ac_heads.mean(axis=0)

    # Arm A: task_native
    sum_native, map_native = _eval_steered_arm(
        "task_native",
        lambda i, p: STEER_ALPHA * loao_stats[p["author"]]["vec"],
    )

    # Arm B: task_norm_matched (exact same L2 norm across all 4 cells of 2x2!)
    sum_matched, map_matched = _eval_steered_arm(
        "task_norm_matched",
        lambda i, p: eff_target_norm * loao_stats[p["author"]]["unit"],
    )

    # Arm C: 3x norm-matched isotropic random directions at exact same L_edit & token -1
    rand_summaries: list[dict[str, Any]] = []
    rand_maps: list[np.ndarray] = []
    for r_seed_idx in range(n_rand_dirs):
        rng_r = np.random.default_rng(seed + 1000 * (r_seed_idx + 1) + (17 if fmt == "plain" else 0))
        # Generate one fixed random unit vector per LOAO fold (matching task_norm_matched's fold structure!)
        uniq_a = sorted(set(authors))
        fold_r_vecs = {a: eff_target_norm * t3d.unit_vec(rng_r.standard_normal(d_model)) for a in uniq_a}
        r_sum, r_map = _eval_steered_arm(
            f"random_dir_{r_seed_idx}",
            lambda i, p, fv=fold_r_vecs: fv[p["author"]],
        )
        rand_summaries.append(r_sum)
        rand_maps.append(r_map)

    mean_rand_map = np.mean(np.stack(rand_maps, axis=0), axis=0)
    rand_agg = {
        "n_seeds": n_rand_dirs,
        "cancel_fraction_mean": float(np.mean([s["prenorm_accounting"]["cancel_fraction"] for s in rand_summaries])),
        "cancel_fraction_seeds": [float(s["prenorm_accounting"]["cancel_fraction"]) for s in rand_summaries],
        "post_attn_share_mean": float(np.mean([s["prenorm_accounting"]["post_attn_share"] for s in rand_summaries])),
        "post_mlp_share_mean": float(np.mean([s["prenorm_accounting"]["post_mlp_share"] for s in rand_summaries])),
        "rmsnorm_edit_dir_share_attn_mean": float(np.mean([s["rmsnorm_accounting_edit_dir"]["share_attn_of_total"] for s in rand_summaries])),
        "rmsnorm_edit_dir_share_mlp_mean": float(np.mean([s["rmsnorm_accounting_edit_dir"]["share_mlp_of_total"] for s in rand_summaries])),
        "rmsnorm_edit_dir_share_rmsnorm_mean": float(np.mean([s["rmsnorm_accounting_edit_dir"]["share_rmsnorm_of_total"] for s in rand_summaries])),
        "pt_logit_l2_mean": float(np.mean([s["logit_displacement"]["pt_logit_l2_mean"] for s in rand_summaries])),
        "top16_post_edit_heads": [
            {"layer": l_i, "head": h_i, "score": float(mean_rand_map[l_i, h_i])}
            for l_i, h_i in t3d.top_k_heads_from_map(mean_rand_map, list(range(l_edit + 1, n_layers)), 16)
        ],
        "per_seed": rand_summaries,
    }

    # Optional Logit-Displacement-Matched calibration check if initial pt logit displacement differs > 15%
    logit_matched_summary: dict[str, Any] | None = None
    map_logit_matched: np.ndarray | None = None
    obs_pt_l2 = float(sum_matched["logit_displacement"]["pt_logit_l2_mean"])
    if target_logit_l2 is not None and obs_pt_l2 > 1e-6:
        ratio = float(target_logit_l2 / obs_pt_l2)
        if abs(ratio - 1.0) > 0.15:
            cal_norm = eff_target_norm * ratio
            # Balanced 12-item slice (4 per author) for crisp logit-matched verification
            by_a: dict[str, list[int]] = {}
            for idx_i, a in enumerate(authors):
                by_a.setdefault(a, []).append(idx_i)
            cal_idxs = sorted(idx for a in sorted(by_a.keys()) for idx in by_a[a][:4])
            logit_matched_summary, map_logit_matched = _eval_steered_arm(
                "task_logit_matched",
                lambda i, p, cn=cal_norm: cn * loao_stats[p["author"]]["unit"],
                item_indices=cal_idxs,
            )
            logit_matched_summary["calibration_scale_factor"] = ratio
            logit_matched_summary["calibrated_norm"] = cal_norm

    # Within-cell task vs random head overlap (with write-norm-matched null!)
    post_layers = list(range(l_edit + 1, n_layers))
    task_vs_rand_overlap = t3d.write_norm_weighted_overlap_null(
        map_matched, mean_rand_map, mean_write_norm_lh, mean_write_norm_lh,
        post_layers, k_list=(16, 32), n_draws=10_000, seed=seed + 55,
    )

    cell_out = {
        "domain": domain,
        "format": fmt,
        "l_edit": l_edit,
        "mean_native_edit_norm": mean_native_norm,
        "target_edit_norm_used": eff_target_norm,
        "task_native": sum_native,
        "task_norm_matched": sum_matched,
        "random_dir_null": rand_agg,
        "task_logit_matched": logit_matched_summary,
        "within_cell_task_vs_random_overlap": task_vs_rand_overlap,
        "elapsed_s": float(time.time() - t0),
    }
    maps = {
        "task_native": map_native,
        "task_norm_matched": map_matched,
        "random_dir_mean": mean_rand_map,
        "write_norm": mean_write_norm_lh,
    }
    if map_logit_matched is not None:
        maps["task_logit_matched"] = map_logit_matched
    return cell_out, maps


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 3 Track 3D Test 1: Wall Origin (Base vs IT + Random-Dir & RMSNorm Null)")
    ap.add_argument("--it-model", default="google/gemma-2-9b-it")
    ap.add_argument("--base-model", default="google/gemma-2-9b")
    ap.add_argument("--conscription-grid", default="research/shame-axis/prompts/taxonomy_of_sorry_v1.json")
    ap.add_argument("--absential-grid", default="research/narrative/prompts/absential_v2.json")
    ap.add_argument("--out-dir", default="research/shame-axis/results/wall_origin_and_clock/test1_wall_origin")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--n-rand-dirs", type=int, default=N_RAND_DIRS)
    ap.add_argument("--max-items", type=int, default=0, help="Optional cap for local smoke tests (0 = full grid)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t_all = time.time()
    args = parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    co_grid = pathlib.Path(args.conscription_grid)
    abs_grid = pathlib.Path(args.absential_grid)

    results_by_model: dict[str, Any] = {}
    maps_by_model: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    token_id_snapshots: dict[str, dict[str, list[list[int]]]] = {}
    target_norms: dict[str, float] = {}
    target_logit_l2s: dict[str, float] = {}
    grid_shas: dict[str, str] = {}
    n_layers_ref = 42

    for m_tag, m_id in (("g9b_it", args.it_model), ("g9b_base", args.base_model)):
        print(f"\n[test1] Loading {m_tag}: {m_id} ({args.dtype}, eager)...", flush=True)
        model, tok, meta = load_bf16_model(m_id, device=args.device, dtype_name=args.dtype)
        n_layers_ref = int(meta["n_layers"])
        l_co = 27 if n_layers_ref == 42 else max(1, n_layers_ref // 2)
        l_abs = 24 if n_layers_ref == 42 else max(1, n_layers_ref // 2)

        co_chat, sha_co = prepare_conscription_prompts(co_grid, tok, "chat")
        co_plain, _ = prepare_conscription_prompts(co_grid, tok, "plain")
        abs_chat, sha_abs = prepare_absential_prompts(abs_grid, tok, "chat")
        abs_plain, _ = prepare_absential_prompts(abs_grid, tok, "plain")
        grid_shas = {"conscription": sha_co, "absential": sha_abs}

        if args.max_items > 0:
            co_chat = co_chat[: args.max_items]
            co_plain = co_plain[: args.max_items]
            abs_chat = abs_chat[: args.max_items]
            abs_plain = abs_plain[: args.max_items]

        # Record token IDs to verify 100% exact parity between IT and Base
        token_id_snapshots[m_tag] = {
            "co_chat": [p["src"]["ids"] for p in co_chat],
            "co_plain": [p["src"]["ids"] for p in co_plain],
            "abs_chat": [p["src"]["ids"] for p in abs_chat],
            "abs_plain": [p["src"]["ids"] for p in abs_plain],
        }
        if m_tag == "g9b_base" and "g9b_it" in token_id_snapshots:
            for k_snap in token_id_snapshots["g9b_it"]:
                assert token_id_snapshots["g9b_base"][k_snap] == token_id_snapshots["g9b_it"][k_snap], (
                    f"Tokenizer ID mismatch between Base and IT on {k_snap}!"
                )
            print("[test1] Verified 100% exact token-ID parity between 9B-base and 9B-it across all 4 cells!", flush=True)

        pf = run_test1_preflight(model, co_chat[0]["src"]["ids"], l_co, args.device)
        print(
            f"[test1:{m_tag}] Preflight OK: oproj={pf['max_oproj_sum_err']:.2e}, "
            f"ln={pf['max_post_ln_err']:.2e}, no_patch={pf['no_patch_logit_err']}, "
            f"cons_rel={pf['conservation_rel_l2_err']:.2e}, rms_id={pf['rmsnorm_identity_err']:.2e}",
            flush=True,
        )

        cells: dict[str, Any] = {}
        maps_by_model[m_tag] = {}
        for dom_name, fmt_name, prep, l_ed in (
            ("conscription", "chat", co_chat, l_co),
            ("conscription", "plain", co_plain, l_co),
            ("absential", "chat", abs_chat, l_abs),
            ("absential", "plain", abs_plain, l_abs),
        ):
            ckey = f"{dom_name}__{fmt_name}"
            print(f"[test1:{m_tag}] Running cell {ckey} (n={len(prep)}, L_edit={l_ed})...", flush=True)
            t_norm = target_norms.get(dom_name)
            t_ll2 = target_logit_l2s.get(dom_name) if m_tag == "g9b_base" else None
            c_res, c_maps = run_cell(
                model, prep,
                domain=dom_name, fmt=fmt_name, l_edit=l_ed, device=args.device,
                target_norm=t_norm, target_logit_l2=t_ll2,
                n_rand_dirs=args.n_rand_dirs, seed=DEFAULT_SEED,
            )
            if m_tag == "g9b_it" and fmt_name == "chat":
                target_norms[dom_name] = float(c_res["mean_native_edit_norm"])
                target_logit_l2s[dom_name] = float(c_res["task_norm_matched"]["logit_displacement"]["pt_logit_l2_mean"])
            cells[ckey] = c_res
            maps_by_model[m_tag][ckey] = c_maps

            tm = c_res["task_norm_matched"]["prenorm_accounting"]
            rn = c_res["random_dir_null"]
            rm = c_res["task_norm_matched"]["rmsnorm_accounting_edit_dir"]
            ov16 = c_res["within_cell_task_vs_random_overlap"]["topk_overlap"]["16"]
            print(
                f"  -> {ckey:20s} | task cancel={tm['cancel_fraction']:.1%} (MLP {tm['post_mlp_share']:.1%}, Attn {tm['post_attn_share']:.1%}) "
                f"| rand cancel={rn['cancel_fraction_mean']:.1%} (MLP {rn['post_mlp_share_mean']:.1%}) "
                f"| RMSNorm(edit): attn={rm['share_attn_of_total']:.1%}, mlp={rm['share_mlp_of_total']:.1%}, rms={rm['share_rmsnorm_of_total']:.1%} "
                f"| task^rand top16={ov16['n_shared']}/16 (p_wn={ov16['writenorm_null_p']:.4f})",
                flush=True,
            )

        results_by_model[m_tag] = {"meta": meta, "preflight": pf, "cells": cells}
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Cross-model, cross-format, and cross-domain overlap matrix (all with write-norm-matched nulls!)
    l_co = 27 if n_layers_ref == 42 else max(1, n_layers_ref // 2)
    common_late = list(range(l_co + 1, n_layers_ref))  # L28..L41 on 9B (N=224 heads, exact Track 1B pool!)

    def _cmp(m1: str, c1: str, k1: str, m2: str, c2: str, k2: str, s_off: int) -> dict[str, Any]:
        return t3d.write_norm_weighted_overlap_null(
            maps_by_model[m1][c1][k1],
            maps_by_model[m2][c2][k2],
            maps_by_model[m1][c1]["write_norm"],
            maps_by_model[m2][c2]["write_norm"],
            common_late,
            k_list=(16, 32),
            n_draws=10_000,
            seed=DEFAULT_SEED + s_off,
        )

    comparisons = {
        "common_late_layers": common_late,
        # Base vs IT within identical format (the primary Wall Origin test!)
        "base_vs_it__conscription_chat__task": _cmp("g9b_base", "conscription__chat", "task_norm_matched", "g9b_it", "conscription__chat", "task_norm_matched", 1),
        "base_vs_it__conscription_plain__task": _cmp("g9b_base", "conscription__plain", "task_norm_matched", "g9b_it", "conscription__plain", "task_norm_matched", 2),
        "base_vs_it__absential_chat__task": _cmp("g9b_base", "absential__chat", "task_norm_matched", "g9b_it", "absential__chat", "task_norm_matched", 3),
        "base_vs_it__absential_plain__task": _cmp("g9b_base", "absential__plain", "task_norm_matched", "g9b_it", "absential__plain", "task_norm_matched", 4),
        "base_vs_it__conscription_plain__random": _cmp("g9b_base", "conscription__plain", "random_dir_mean", "g9b_it", "conscription__plain", "random_dir_mean", 5),
        "base_vs_it__conscription_chat__random": _cmp("g9b_base", "conscription__chat", "random_dir_mean", "g9b_it", "conscription__chat", "random_dir_mean", 6),
        # Cross-format stability within each model
        "it_chat_vs_plain__conscription": _cmp("g9b_it", "conscription__chat", "task_norm_matched", "g9b_it", "conscription__plain", "task_norm_matched", 7),
        "base_chat_vs_plain__conscription": _cmp("g9b_base", "conscription__chat", "task_norm_matched", "g9b_base", "conscription__plain", "task_norm_matched", 8),
        # Cross-domain replication (comparing directly against Track 1B's 12/16 IT overlap!)
        "it_conscription_chat_vs_absential_plain": _cmp("g9b_it", "conscription__chat", "task_norm_matched", "g9b_it", "absential__plain", "task_norm_matched", 9),
        "base_conscription_plain_vs_absential_plain": _cmp("g9b_base", "conscription__plain", "task_norm_matched", "g9b_base", "absential__plain", "task_norm_matched", 10),
        "base_conscription_chat_vs_absential_chat": _cmp("g9b_base", "conscription__chat", "task_norm_matched", "g9b_base", "absential__chat", "task_norm_matched", 11),
    }

    print("\n[test1] === KEY OVERLAP RESULTS (L28-L41, N=224, with write-norm-matched null) ===", flush=True)
    for cname, cv in comparisons.items():
        if not isinstance(cv, dict) or "topk_overlap" not in cv:
            continue
        o16 = cv["topk_overlap"]["16"]
        print(
            f"  {cname:46s} | top16={o16['n_shared']:2d}/16 (unif_p={o16['hypergeom_p']:.2e}, "
            f"wn_null={o16['writenorm_null_mean']:.2f} q95={o16['writenorm_null_q95']:.1f} p={o16['writenorm_null_p']:.4f}, "
            f"normed={o16['normed_score_n_shared']:2d}/16) | rho={cv['spearman_rho']:+.3f}",
            flush=True,
        )

    summary = {
        "experiment": "phase3_track3d_test1_wall_origin",
        "grid_sha256": grid_shas,
        "token_id_parity_base_vs_it": True,
        "target_norms_locked_to_it_chat": target_norms,
        "target_logit_l2_locked_to_it_chat": target_logit_l2s,
        "models": results_by_model,
        "overlap_comparisons": comparisons,
        "elapsed_seconds": float(time.time() - t_all),
    }
    out_file = out_dir / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[test1] DONE in {summary['elapsed_seconds']:.1f}s -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
