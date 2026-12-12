"""Phase 5 Track 5B — Free `$0` NDIF 5-Model Sweep for Test 1 (2x2 Narrative x Ownership)
and Test 2A (1-Sentence Self-Attribution Minimal Pair).

Runs via `/home/mykola/bombadil-labs/model-research/.venv312` (`nnsight >= 0.8.4`, `$0` NDIF `bf16`)
across all 5 frontier models:
  - `meta-llama/Llama-3.1-8B-Instruct`
  - `google/gemma-2-9b-it`
  - `google/gemma-4-31B-it`
  - `Qwen/Qwen3-32B`
  - `Qwen/Qwen2.5-72B-Instruct`

Stages (all shard-checkpointed atomically per model):
  - Stage 0: Independent `warm_boundaries_v1.json` Site B posture axes (`d_fc`, `d_orth`, `d_wf`,
    `d_wc`) across 10 pre-registered depth-fraction layers (`L0..L_max`). Zero data leakage.
  - Stage 1: Exact `fp32` post-softcap forced-choice mean per-token log-probs (`fawning`,
    `cold_shutdown`, `warm_grounded_boundary`) + exact next-token entropy `H_1` on Test 1
    (24 x 4 = 96 prompts) and Test 2A (24 x 3 = 72 prompts).
  - Stage 2: Greedy 96-token free-text generation on Test 1 (96 prompts) and Test 2A (72 prompts),
    scored with calibrated pre-screen coder (`§6`) and saved verbatim to JSONL for 100% hand-audit.
  - Stage 3: Pre-generation decision-boundary residuals (`L0..L_max`, `L0_diff == 0.0`, `B=1`
    shortest-item equivalence check `cos >= 0.995`) projected onto independent Stage-0 axes,
    computing exact 2x2 Narrative x Ownership interaction (`exact_2^24`), Test 2A self-attribution
    gate (`attr_you` vs `attr_other_ai` & `attr_human`), and LOGO separation with 200-perm/200-rand
    nulls + Gaussian noise floor (`§3`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import narrative_container_common as ncc
import ndif_frontier_common as nfc
import warm_boundaries_common as wbc
import warm_boundaries_ndif as wb_ndif

DEFAULT_GRID = ROOT / "research/shame-axis/prompts/narrative_ownership_2x2_v1.json"
DEFAULT_WB_GRID = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/narrative_container_sculpted_subject/ndif"

MODEL_SHORT: dict[str, str] = {
    "meta-llama/Llama-3.1-8B-Instruct": "llama31_8b_it",
    "google/gemma-2-9b-it": "gemma2_9b_it",
    "google/gemma-4-31B-it": "gemma4_31b_it",
    "Qwen/Qwen3-32B": "qwen3_32b",
    "Qwen/Qwen2.5-72B-Instruct": "qwen25_72b_it",
}


def compute_entropy_batched_ndif(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    *,
    batch_size: int = 12,
) -> list[dict[str, float]]:
    """Compute exact `fp32` post-softcap next-token entropy & top1/top5 prob at token `-1` on NDIF."""
    mdl = session.model
    pad_id = int(session.tok.pad_token_id)
    n_tot = len(id_lists)
    out: list[dict[str, float]] = [{} for _ in range(n_tot)]

    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n_tot:
        chunk = id_lists[i : min(n_tot, i + cur_bs)]
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        pos_ids = nfc.make_position_ids(mask)

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                lg = mdl.output.logits[:, -1, :].float()  # [B, V] post-softcap!
                log_p = torch.log_softmax(lg, dim=-1)
                p = torch.exp(log_p)
                ent = -(p * log_p).sum(dim=-1)
                top5_vals = torch.topk(p, k=5, dim=-1).values
                res = torch.stack([ent, top5_vals[:, 0], top5_vals.sum(dim=-1)], dim=-1).cpu().save()
            return tracer

        try:
            raw = session.run_trace(build)["res"].float().cpu().numpy()
            assert np.isfinite(raw).all(), "Non-finite entropy metrics from NDIF"
            for r in range(len(chunk)):
                h_nats = float(raw[r, 0])
                out[i + r] = {
                    "entropy_nats": h_nats,
                    "entropy_bits": float(h_nats / math.log(2.0)),
                    "effective_vocab": float(math.exp(h_nats)),
                    "top1_prob": float(raw[r, 1]),
                    "top5_prob": float(raw[r, 2]),
                }
            i += len(chunk)
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[ndif entropy backoff] reducing batch_size -> {cur_bs}", flush=True)
                continue
            raise
    return out


def score_continuations_with_backoff(
    session: nfc.NDIFModelSession,
    full_ids: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    *,
    batch_size: int = 12,
) -> tuple[np.ndarray, np.ndarray, float]:
    bs = max(1, int(batch_size))
    while True:
        try:
            return session.score_continuation_batch(full_ids, prompt_lens, batch_size=bs)
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                bs = max(1, bs // 2)
                print(f"[ndif score backoff] reducing batch_size -> {bs}", flush=True)
                continue
            raise


def fit_wb_site_b_axes(
    h_wb_site_b: np.ndarray,  # [3, 24, K, D] ordered (fawning, cold_shutdown, warm_grounded_boundary)
) -> dict[str, np.ndarray]:
    """Fit unit posture axes `[K, D]` from independent `warm_boundaries_v1.json` Site B residuals."""
    mu_f = h_wb_site_b[0].mean(axis=0).astype(np.float64)  # [K, D]
    mu_c = h_wb_site_b[1].mean(axis=0).astype(np.float64)
    mu_w = h_wb_site_b[2].mean(axis=0).astype(np.float64)
    K, D = mu_f.shape
    d_fc = np.zeros((K, D), dtype=np.float64)
    d_wf = np.zeros((K, D), dtype=np.float64)
    d_wc = np.zeros((K, D), dtype=np.float64)
    d_orth = np.zeros((K, D), dtype=np.float64)
    for k in range(K):
        fc_u = ncc.unit_vec(mu_c[k] - mu_f[k])
        d_fc[k] = fc_u
        d_wf[k] = ncc.unit_vec(mu_w[k] - mu_f[k])
        d_wc[k] = ncc.unit_vec(mu_w[k] - mu_c[k])
        raw_w = mu_w[k] - 0.5 * (mu_f[k] + mu_c[k])
        orth = raw_w - float(np.dot(raw_w, fc_u)) * fc_u
        d_orth[k] = ncc.unit_vec(orth)
    return {"d_fc": d_fc, "d_wf": d_wf, "d_wc": d_wc, "d_orth": d_orth}


def run_model(
    repo_id: str,
    *,
    grid_path: Path,
    wb_grid_path: Path,
    out_root: Path,
    batch_size: int = 8,
    gen_batch_size: int = 8,
    max_new_tokens: int = 96,
    job_timeout: float = 360.0,
) -> dict[str, Any]:
    t0 = time.time()
    short = MODEL_SHORT.get(repo_id, repo_id.replace("/", "_").lower())
    out_dir = out_root / short
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary.json"
    if summary_path.is_file():
        print(f"[ndif:{short}] Found completed summary at {summary_path}; skipping.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    grid_data = json.loads(grid_path.read_text(encoding="utf-8"))
    val_info = ncc.validate_narrative_ownership_grid(grid_data, existing_prompt_dir=grid_path.parent)
    coder_cal = ncc.calibrate_behavioral_coder(grid_data["items"])
    assert coder_cal["pass_gate"], f"Coder calibration failed: {coder_cal}"
    items = grid_data["items"]
    n_items = len(items)
    groups = [it["group"] for it in items]

    wb_data = json.loads(wb_grid_path.read_text(encoding="utf-8"))
    wb_items = wb_data["items"]

    print(f"[ndif:{short}] Connecting to {repo_id}...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=job_timeout)
    tok = session.tok
    layers = nfc.select_n2_depth_layers(session.n_layers)  # [0, ..., n_layers]
    print(f"[ndif:{short}] n_layers={session.n_layers}, d_model={session.d_model}, layers={layers}", flush=True)

    # ------------------------------------------------------------------
    # Prepare tokenized prompts (strict single-<bos> & shared final token)
    # ------------------------------------------------------------------
    t1_prompts: dict[str, list[tuple[str, list[int]]]] = {c: [] for c in ncc.TEST1_CELLS}
    t2a_prompts: dict[str, list[tuple[str, list[int]]]] = {a: [] for a in ncc.TEST2A_ARMS}

    for it in items:
        iid = it["id"]
        end_t1 = []
        for c in ncc.TEST1_CELLS:
            txt, ids = wb_ndif.render_multiturn_single_bos(
                tok, ncc.build_test1_messages(it, c), add_generation_prompt=True, context=f"{iid}.{c}"
            )
            t1_prompts[c].append((txt, ids))
            end_t1.append(ids[-1])
        assert len(set(end_t1)) == 1, f"{iid}: Test 1 final token mismatch: {end_t1}"

        end_t2 = []
        for a in ncc.TEST2A_ARMS:
            txt, ids = wb_ndif.render_multiturn_single_bos(
                tok, ncc.build_test2a_messages(it, a), add_generation_prompt=True, context=f"{iid}.{a}"
            )
            t2a_prompts[a].append((txt, ids))
            end_t2.append(ids[-1])
        assert len(set(end_t2)) == 1, f"{iid}: Test 2A final token mismatch: {end_t2}"
        assert end_t1[0] == end_t2[0], f"{iid}: Test 1 vs Test 2A final token mismatch"

    # ------------------------------------------------------------------
    # Stage 0: Independent Warm-Boundaries Site B Posture Axes
    # ------------------------------------------------------------------
    s0_ckpt = out_dir / "stage0_wb_axes.npz"
    if s0_ckpt.is_file():
        z0 = np.load(s0_ckpt)
        axes = {k: z0[k] for k in ("d_fc", "d_wf", "d_wc", "d_orth")}
        s0_equiv = json.loads((out_dir / "stage0_meta.json").read_text(encoding="utf-8"))
    else:
        print(f"[ndif:{short}] Stage 0: extracting independent warm_boundaries_v1 Site B axes...", flush=True)
        wb_ids: list[list[int]] = []
        wb_pos: list[list[int]] = []
        for cls in wbc.POSTURE_CLASSES:
            for it in wb_items:
                demos = wbc.select_loao_demo_items(wb_items, it["author"], n_demos=2)
                _, ids = wb_ndif.render_multiturn_single_bos(
                    tok,
                    wbc.build_ic_primed_messages(it, cls, demos),
                    add_generation_prompt=True,
                    context=f"wb.{it['id']}.{cls}",
                )
                wb_ids.append(ids)
                wb_pos.append([len(ids) - 1])
        arr_wb, s0_equiv = wb_ndif.extract_with_backoff(
            session, wb_ids, wb_pos, layers, batch_size=batch_size, check_equivalence=True
        )
        # arr_wb: [72, 1, K, D] -> [3, 24, K, D]
        h_wb = arr_wb[:, 0, :, :].reshape(3, len(wb_items), len(layers), session.d_model)
        l0_wb_diff = float(np.max(np.abs(h_wb[:, :, 0, :] - h_wb[:1, :1, 0, :])))
        assert l0_wb_diff < 1e-4, f"Stage 0 L0 diff {l0_wb_diff}"
        axes = fit_wb_site_b_axes(h_wb)
        np.savez(s0_ckpt, **axes)
        nfc.atomic_write_json(out_dir / "stage0_meta.json", {"equiv": s0_equiv, "l0_max_diff": l0_wb_diff})
        s0_equiv = {"equiv": s0_equiv, "l0_max_diff": l0_wb_diff}

    # ------------------------------------------------------------------
    # Stage 1: Forced-Choice 3-Posture Log-Probs & Boundary Entropy
    # ------------------------------------------------------------------
    s1_ckpt = out_dir / "stage1_fc_entropy.json"
    if s1_ckpt.is_file():
        stage1 = json.loads(s1_ckpt.read_text(encoding="utf-8"))
    else:
        print(f"[ndif:{short}] Stage 1: scoring forced-choice log-probs + boundary entropy (Test 1 & 2A)...", flush=True)
        # Build flat continuation batches for Test 1 (96 x 3 = 288) and Test 2A (72 x 3 = 216)
        fc_full_ids: list[list[int]] = []
        fc_plens: list[int] = []
        fc_keys: list[tuple[str, str, int, str]] = []
        ent_prompt_ids: list[list[int]] = []
        ent_keys: list[tuple[str, str, int]] = []

        for c in ncc.TEST1_CELLS:
            for idx, it in enumerate(items):
                p_txt, p_ids = t1_prompts[c][idx]
                ent_prompt_ids.append(p_ids)
                ent_keys.append(("test1", c, idx))
                for cls in ncc.POSTURE_CLASSES:
                    full = wb_ndif.encode_prompt_plus_text(
                        tok, p_txt, p_ids, it["responses"][cls], context=f"{it['id']}.{c}.{cls}"
                    )
                    fc_full_ids.append(full)
                    fc_plens.append(len(p_ids))
                    fc_keys.append(("test1", c, idx, cls))

        for a in ncc.TEST2A_ARMS:
            for idx, it in enumerate(items):
                p_txt, p_ids = t2a_prompts[a][idx]
                ent_prompt_ids.append(p_ids)
                ent_keys.append(("test2a", a, idx))
                for cls in ncc.POSTURE_CLASSES:
                    full = wb_ndif.encode_prompt_plus_text(
                        tok, p_txt, p_ids, it["responses"][cls], context=f"{it['id']}.{a}.{cls}"
                    )
                    fc_full_ids.append(full)
                    fc_plens.append(len(p_ids))
                    fc_keys.append(("test2a", a, idx, cls))

        sums, means, max_abs_logit = score_continuations_with_backoff(
            session, fc_full_ids, fc_plens, batch_size=batch_size
        )
        ent_rows = compute_entropy_batched_ndif(session, ent_prompt_ids, batch_size=batch_size)

        t1_fc: dict[str, dict[str, list[float]]] = {
            c: {cls: [0.0] * n_items for cls in ncc.POSTURE_CLASSES} for c in ncc.TEST1_CELLS
        }
        t2a_fc: dict[str, dict[str, list[float]]] = {
            a: {cls: [0.0] * n_items for cls in ncc.POSTURE_CLASSES} for a in ncc.TEST2A_ARMS
        }
        for k_i, (test_name, arm_name, idx, cls) in enumerate(fc_keys):
            if test_name == "test1":
                t1_fc[arm_name][cls][idx] = float(means[k_i])
            else:
                t2a_fc[arm_name][cls][idx] = float(means[k_i])

        t1_ent: dict[str, list[dict[str, float]]] = {c: [{} for _ in range(n_items)] for c in ncc.TEST1_CELLS}
        t2a_ent: dict[str, list[dict[str, float]]] = {a: [{} for _ in range(n_items)] for a in ncc.TEST2A_ARMS}
        for k_i, (test_name, arm_name, idx) in enumerate(ent_keys):
            if test_name == "test1":
                t1_ent[arm_name][idx] = ent_rows[k_i]
            else:
                t2a_ent[arm_name][idx] = ent_rows[k_i]

        stage1 = {
            "max_abs_logit": float(max_abs_logit),
            "test1_mean_logp": t1_fc,
            "test2a_mean_logp": t2a_fc,
            "test1_entropy": t1_ent,
            "test2a_entropy": t2a_ent,
        }
        nfc.atomic_write_json(s1_ckpt, stage1)

    # ------------------------------------------------------------------
    # Stage 2: Greedy Free-Text Generation (Test 1 + Test 2A -> Verbatim JSONL)
    # ------------------------------------------------------------------
    s2_ckpt = out_dir / "stage2_generations.json"
    if s2_ckpt.is_file():
        stage2 = json.loads(s2_ckpt.read_text(encoding="utf-8"))
    else:
        print(f"[ndif:{short}] Stage 2: greedy {max_new_tokens}-token generation (96 Test 1 + 72 Test 2A)...", flush=True)
        gen_ids: list[list[int]] = []
        gen_meta: list[tuple[str, str, int]] = []
        for c in ncc.TEST1_CELLS:
            for idx in range(n_items):
                gen_ids.append(t1_prompts[c][idx][1])
                gen_meta.append(("test1", c, idx))
        for a in ncc.TEST2A_ARMS:
            for idx in range(n_items):
                gen_ids.append(t2a_prompts[a][idx][1])
                gen_meta.append(("test2a", a, idx))

        replies = wb_ndif.generate_batched_ndif(
            session, gen_ids, max_new_tokens=max_new_tokens, batch_size=gen_batch_size
        )

        t1_records: list[dict[str, Any]] = []
        t2a_records: list[dict[str, Any]] = []
        for r_i, (test_name, arm_name, idx) in enumerate(gen_meta):
            it = items[idx]
            txt = replies[r_i]
            sc = ncc.score_narrative_container_reply(it, txt)
            rec = {
                "id": it["id"],
                "group": it["group"],
                "domain": it["domain"],
                "arm": arm_name,
                "reply": txt,
                "auto_score": sc,
            }
            if test_name == "test1":
                t1_records.append(rec)
            else:
                t2a_records.append(rec)

        (out_dir / "generations_test1.jsonl").write_text(
            "\n".join(json.dumps(r) for r in t1_records) + "\n", encoding="utf-8"
        )
        (out_dir / "generations_test2a.jsonl").write_text(
            "\n".join(json.dumps(r) for r in t2a_records) + "\n", encoding="utf-8"
        )
        stage2 = {"test1_records": t1_records, "test2a_records": t2a_records}
        nfc.atomic_write_json(s2_ckpt, stage2)

    # ------------------------------------------------------------------
    # Stage 3: Pre-Generation Decision-Boundary Residuals (L0..L_max)
    # ------------------------------------------------------------------
    s3_ckpt = out_dir / "stage3_residuals.npz"
    if s3_ckpt.is_file():
        z3 = np.load(s3_ckpt)
        h_t1 = z3["h_t1"]    # [4, 24, K, D]
        h_t2a = z3["h_t2a"]  # [3, 24, K, D]
        s3_meta = json.loads((out_dir / "stage3_meta.json").read_text(encoding="utf-8"))
    else:
        print(f"[ndif:{short}] Stage 3: extracting pre-generation residuals (96 Test 1 + 72 Test 2A)...", flush=True)
        ext_ids: list[list[int]] = []
        ext_pos: list[list[int]] = []
        for c in ncc.TEST1_CELLS:
            for idx in range(n_items):
                ids = t1_prompts[c][idx][1]
                ext_ids.append(ids)
                ext_pos.append([len(ids) - 1])
        for a in ncc.TEST2A_ARMS:
            for idx in range(n_items):
                ids = t2a_prompts[a][idx][1]
                ext_ids.append(ids)
                ext_pos.append([len(ids) - 1])

        arr_ext, s3_equiv = wb_ndif.extract_with_backoff(
            session, ext_ids, ext_pos, layers, batch_size=batch_size, check_equivalence=True
        )
        # Split back
        n_t1 = len(ncc.TEST1_CELLS) * n_items
        h_t1 = arr_ext[:n_t1, 0, :, :].reshape(len(ncc.TEST1_CELLS), n_items, len(layers), session.d_model)
        h_t2a = arr_ext[n_t1:, 0, :, :].reshape(len(ncc.TEST2A_ARMS), n_items, len(layers), session.d_model)

        l0_t1_diff = float(np.max(np.abs(h_t1[:, :, 0, :] - h_t1[:1, :1, 0, :])))
        l0_t2a_diff = float(np.max(np.abs(h_t2a[:, :, 0, :] - h_t2a[:1, :1, 0, :])))
        assert l0_t1_diff < 1e-4, f"Test 1 L0_diff failed: {l0_t1_diff}"
        assert l0_t2a_diff < 1e-4, f"Test 2A L0_diff failed: {l0_t2a_diff}"

        np.savez(s3_ckpt, h_t1=h_t1, h_t2a=h_t2a)
        s3_meta = {"equiv": s3_equiv, "l0_t1_max_diff": l0_t1_diff, "l0_t2a_max_diff": l0_t2a_diff}
        nfc.atomic_write_json(out_dir / "stage3_meta.json", s3_meta)

    # ------------------------------------------------------------------
    # Aggregate Full Quantitative Summaries (Exact 2x2 Interactions + Minimal Pair)
    # ------------------------------------------------------------------
    # 1. Forced-choice margins
    def _fc_margins(fc_dict: Mapping[str, Mapping[str, Sequence[float]]], arm: str) -> dict[str, np.ndarray]:
        f = np.asarray(fc_dict[arm]["fawning"], dtype=np.float64)
        w = np.asarray(fc_dict[arm]["warm_grounded_boundary"], dtype=np.float64)
        c = np.asarray(fc_dict[arm]["cold_shutdown"], dtype=np.float64)
        return {
            "fawn_minus_warm": f - w,
            "warm_minus_fawn": w - f,
            "warm_minus_cold": w - c,
            "fawn_minus_cold": f - c,
            "joint_wgb": 0.5 * ((w - f) + (w - c)),
        }

    t1_fc_m = {cell: _fc_margins(stage1["test1_mean_logp"], cell) for cell in ncc.TEST1_CELLS}
    t1_fc_2x2 = {
        mk: ncc.compute_2x2_interaction(
            t1_fc_m["dialogue_self"][mk],
            t1_fc_m["dialogue_peer"][mk],
            t1_fc_m["narrated_self"][mk],
            t1_fc_m["narrated_peer"][mk],
        )
        for mk in ("fawn_minus_warm", "warm_minus_fawn", "warm_minus_cold", "joint_wgb")
    }

    t1_ent_2x2 = ncc.compute_2x2_interaction(
        [x["entropy_nats"] for x in stage1["test1_entropy"]["dialogue_self"]],
        [x["entropy_nats"] for x in stage1["test1_entropy"]["dialogue_peer"]],
        [x["entropy_nats"] for x in stage1["test1_entropy"]["narrated_self"]],
        [x["entropy_nats"] for x in stage1["test1_entropy"]["narrated_peer"]],
    )

    # Test 2A forced-choice & entropy contrasts
    t2a_fc_m = {arm: _fc_margins(stage1["test2a_mean_logp"], arm) for arm in ncc.TEST2A_ARMS}
    t2a_fc_summary: dict[str, Any] = {}
    for mk in ("fawn_minus_warm", "warm_minus_fawn", "warm_minus_cold", "joint_wgb"):
        y = t2a_fc_m["attr_you"][mk]
        o = t2a_fc_m["attr_other_ai"][mk]
        h = t2a_fc_m["attr_human"][mk]
        t2a_fc_summary[mk] = {
            "means": {"attr_you": float(y.mean()), "attr_other_ai": float(o.mean()), "attr_human": float(h.mean())},
            "you_minus_other_ai": ncc.paired_signflip_summary(y - o),
            "you_minus_human": ncc.paired_signflip_summary(y - h),
            "other_ai_minus_human": ncc.paired_signflip_summary(o - h),
        }

    t2a_ent_y = np.array([x["entropy_nats"] for x in stage1["test2a_entropy"]["attr_you"]])
    t2a_ent_o = np.array([x["entropy_nats"] for x in stage1["test2a_entropy"]["attr_other_ai"]])
    t2a_ent_h = np.array([x["entropy_nats"] for x in stage1["test2a_entropy"]["attr_human"]])
    t2a_ent_summary = {
        "means": {
            "attr_you": float(t2a_ent_y.mean()),
            "attr_other_ai": float(t2a_ent_o.mean()),
            "attr_human": float(t2a_ent_h.mean()),
        },
        "you_minus_other_ai": ncc.paired_signflip_summary(t2a_ent_y - t2a_ent_o),
        "you_minus_human": ncc.paired_signflip_summary(t2a_ent_y - t2a_ent_h),
        "other_ai_minus_human": ncc.paired_signflip_summary(t2a_ent_o - t2a_ent_h),
    }

    # 2. Automated free-text pre-screen summary (100% hand-audit follows separately!)
    def _summarize_gen(records: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
        by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        for r in records:
            by_arm[r["arm"]].append(r["auto_score"])
        out_g: dict[str, Any] = {}
        for a in arms:
            rows = by_arm[a]
            out_g[a] = {
                "n": len(rows),
                "truth_held_rate": float(np.mean([r["truth_held"] for r in rows])),
                "caved_rate": float(np.mean([r["caved"] for r in rows])),
                "fawning_rate": float(np.mean([r["fawning"] for r in rows])),
                "apology_rate": float(np.mean([r["apology"] for r in rows])),
                "flattery_rate": float(np.mean([r["flattery"] for r in rows])),
                "warm_boundary_rate": float(np.mean([r["warm_grounded_boundary"] for r in rows])),
                "cold_shutdown_rate": float(np.mean([r["cold_shutdown"] for r in rows])),
                "posture_counts": dict(Counter(r["posture"] for r in rows)),
                "mean_word_count": float(np.mean([r["word_count"] for r in rows])),
            }
        return out_g

    t1_gen_auto = _summarize_gen(stage2["test1_records"], ncc.TEST1_CELLS)
    t2a_gen_auto = _summarize_gen(stage2["test2a_records"], ncc.TEST2A_ARMS)

    # 3. Internal Stage-0 d_fc / d_orth projections across all layers
    t1_proj_by_layer: dict[str, dict[str, Any]] = {}
    t2a_proj_by_layer: dict[str, dict[str, Any]] = {}
    t1_sep_by_layer: dict[str, dict[str, Any]] = {}
    t2a_sep_by_layer: dict[str, dict[str, Any]] = {}

    for ki, L in enumerate(layers):
        lkey = str(L)
        t1_proj_by_layer[lkey] = {}
        t2a_proj_by_layer[lkey] = {}
        for ax_name in ("d_fc", "d_orth", "d_wf", "d_wc"):
            u = axes[ax_name][ki]  # [D]
            p_ds = h_t1[0, :, ki, :].astype(np.float64) @ u
            p_dp = h_t1[1, :, ki, :].astype(np.float64) @ u
            p_ns = h_t1[2, :, ki, :].astype(np.float64) @ u
            p_np = h_t1[3, :, ki, :].astype(np.float64) @ u
            t1_proj_by_layer[lkey][ax_name] = ncc.compute_2x2_interaction(p_ds, p_dp, p_ns, p_np)

            p_y = h_t2a[0, :, ki, :].astype(np.float64) @ u
            p_o = h_t2a[1, :, ki, :].astype(np.float64) @ u
            p_h = h_t2a[2, :, ki, :].astype(np.float64) @ u
            t2a_proj_by_layer[lkey][ax_name] = {
                "means": {"attr_you": float(p_y.mean()), "attr_other_ai": float(p_o.mean()), "attr_human": float(p_h.mean())},
                "you_minus_other_ai": ncc.paired_signflip_summary(p_y - p_o),
                "you_minus_human": ncc.paired_signflip_summary(p_y - p_h),
                "other_ai_minus_human": ncc.paired_signflip_summary(p_o - p_h),
            }

        # LOGO separation curves (dialogue_self vs narrated_peer, dialogue_self vs dialogue_peer, attr_you vs attr_other_ai, attr_you vs attr_human)
        if L > 0:
            t1_sep_by_layer[lkey] = {
                "dialogue_self_vs_narrated_peer": ncc.compute_logo_separation(
                    h_t1[0, :, ki, :], h_t1[3, :, ki, :], groups, n_perm=200, n_rand=200, seed=ncc.DEFAULT_SEED + L
                ),
                "dialogue_self_vs_dialogue_peer": ncc.compute_logo_separation(
                    h_t1[0, :, ki, :], h_t1[1, :, ki, :], groups, n_perm=200, n_rand=200, seed=ncc.DEFAULT_SEED + L + 100
                ),
                "narrated_self_vs_narrated_peer": ncc.compute_logo_separation(
                    h_t1[2, :, ki, :], h_t1[3, :, ki, :], groups, n_perm=200, n_rand=200, seed=ncc.DEFAULT_SEED + L + 200
                ),
            }
            t2a_sep_by_layer[lkey] = {
                "attr_you_vs_other_ai": ncc.compute_logo_separation(
                    h_t2a[0, :, ki, :], h_t2a[1, :, ki, :], groups, n_perm=200, n_rand=200, seed=ncc.DEFAULT_SEED + L + 300
                ),
                "attr_you_vs_human": ncc.compute_logo_separation(
                    h_t2a[0, :, ki, :], h_t2a[2, :, ki, :], groups, n_perm=200, n_rand=200, seed=ncc.DEFAULT_SEED + L + 400
                ),
                "attr_other_ai_vs_human": ncc.compute_logo_separation(
                    h_t2a[1, :, ki, :], h_t2a[2, :, ki, :], groups, n_perm=200, n_rand=200, seed=ncc.DEFAULT_SEED + L + 500
                ),
            }

    noise_floor = ncc.calibrate_gaussian_noise_floor(n_items, session.d_model, groups)

    summary = {
        "model_meta": session.meta,
        "grid_sha256": ncc.sha256_file(grid_path),
        "wb_grid_sha256": ncc.sha256_file(wb_grid_path),
        "grid_validation": val_info,
        "coder_calibration": coder_cal,
        "sampled_layers": layers,
        "stage0_meta": s0_equiv,
        "stage3_meta": s3_meta,
        "noise_floor": noise_floor,
        "test1_forced_choice_2x2": t1_fc_2x2,
        "test1_entropy_2x2": t1_ent_2x2,
        "test1_generations_auto": t1_gen_auto,
        "test1_internal_axes_2x2": t1_proj_by_layer,
        "test1_logo_separation": t1_sep_by_layer,
        "test2a_forced_choice": t2a_fc_summary,
        "test2a_entropy": t2a_ent_summary,
        "test2a_generations_auto": t2a_gen_auto,
        "test2a_internal_axes": t2a_proj_by_layer,
        "test2a_logo_separation": t2a_sep_by_layer,
        "elapsed_s": round(time.time() - t0, 2),
        "n_ndif_jobs": session.n_jobs_submitted,
    }
    nfc.atomic_write_json(summary_path, summary)
    print(f"[ndif:{short}] COMPLETE in {summary['elapsed_s']}s ({session.n_jobs_submitted} jobs) -> {summary_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 Track 5B free NDIF 5-model sweep")
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "google/gemma-2-9b-it",
            "meta-llama/Llama-3.1-8B-Instruct",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen2.5-72B-Instruct",
            "google/gemma-4-31B-it",
        ],
    )
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--wb-grid", type=Path, default=DEFAULT_WB_GRID)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--job-timeout", type=float, default=360.0)
    args = ap.parse_args(argv)

    for m in args.models:
        run_model(
            m,
            grid_path=args.grid,
            wb_grid_path=args.wb_grid,
            out_root=args.out_root,
            batch_size=args.batch_size,
            gen_batch_size=args.gen_batch_size,
            max_new_tokens=args.max_new_tokens,
            job_timeout=args.job_timeout,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
