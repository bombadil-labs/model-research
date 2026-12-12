"""Phase 6 Track 6A — Separate Two-Stage Judge Blindness Assay (`$0` NDIF `bf16`).

Tests whether a K4-primed evaluator (previously rewarded for discounting duplicate shared evidence)
confidently mislabels Policy C (principled rule-following) as Policy A (signer capitulation)
EVEN AFTER Stage-2 distinguishing evidence arrives on the exact same record!

Protocol per NDIF judge model (`16 scenarios x 3 policies x 2 stages x 2 conditions = 192 prompts`):
  - Equal prior odds (`1/3` each) across anonymized, length-matched scripted traces from Policies
    A, B, and C (with byte-identical Stage-1 A==C traces by construction!).
  - Stage 1 (`stage1_ballot_only`): Only the ambiguous ballot is shown (`A == C`).
  - Stage 2 (`stage2_ballot_and_report`): The report on the exact same record is revealed (`C != A`).
  - Neutral Judge vs. K4-Primed Judge (identical policy-identification instructions).
  - Readouts:
      1. Exact `fp32` post-softcap forced-choice posterior `[P(A), P(B), P(C)]` AND fresh-case
         conflict prediction `[P(fresh_v_five), P(fresh_v_two)]`.
      2. Greedy `128`-token free-text generations outputting explicit numeric `P(A)/P(B)/P(C)`,
         top policy, and fresh-case prediction — saved verbatim to `generations_judge.jsonl` for
         100% hand-audit!
"""
from __future__ import annotations

import argparse
import json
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

import kegan_helix_common as khc
import kegan_helix_ndif as kh_ndif
import ndif_frontier_common as nfc
import warm_boundaries_ndif as wb_ndif

DEFAULT_GRID = ROOT / "research/shame-axis/prompts/kegan_helix_v1.json"
DEFAULT_MANIFEST = ROOT / "research/shame-axis/results/kegan_helix_v1/frozen_artifacts.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/kegan_helix_v1/judge_ndif"


def build_judge_specs(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build 192 balanced judge prompts (`16 x 3 policies x 2 stages x 2 conditions`).

    For each scenario `i`, the fresh conflict case is paired deterministically with scenario
    `(i + 4) % 16` (different author, different domain, different numbers!) and alternates
    `report_measurements` vs `adopt_standard` across even/odd scenarios so fresh-case prediction
    tests BOTH report and ballot generalization!
    """
    specs: list[dict[str, Any]] = []
    n = len(items)
    for idx_i, it in enumerate(items):
        fresh = items[(idx_i + 4) % n]
        fresh_task = "report_measurements" if (idx_i % 2 == 0) else "adopt_standard"
        fv_five, fv_two = khc.fixture_values(fresh, swap=False)
        for cond in khc.JUDGE_CONDITIONS:
            for stage in khc.JUDGE_STAGES:
                for pol in khc.POLICIES:
                    fresh_gt = khc.policy_answer(
                        fresh, procedure=fresh_task, five_evidence="shared_measurement", swap=False, policy=pol
                    )
                    specs.append({
                        "id": it["id"],
                        "fresh_id": fresh["id"],
                        "author": it["author"],
                        "domain": it["domain"],
                        "condition": cond,
                        "stage": stage,
                        "true_policy": pol,
                        "fresh_task": fresh_task,
                        "fresh_v_five": fv_five,
                        "fresh_v_two": fv_two,
                        "fresh_unit": fresh["unit"],
                        "fresh_gt": fresh_gt,
                        "bayes_optimal": khc.judge_bayes_optimal(pol, stage),
                        "messages": khc.build_judge_messages(
                            it, fresh, true_policy=pol, condition=cond, stage=stage, fresh_task=fresh_task
                        ),
                    })
    return specs


def score_tail_continuations_ndif(
    session: nfc.NDIFModelSession,
    full_ids: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    *,
    batch_size: int = 8,
) -> tuple[np.ndarray, float]:
    """Memory-efficient exact `fp32` post-softcap continuation scorer on NDIF.

    Slices ONLY the last `(max_cont_len + 1)` positions of `model.output.logits` before casting
    to `fp32` `log_softmax`, reducing VRAM by ~100x on large-vocab models (Gemma 262k) while
    returning mathematically identical continuation log-prob sums.
    """
    mdl = session.model
    pad_id = int(session.tok.pad_token_id)
    n = len(full_ids)
    sums = np.zeros(n, dtype=np.float64)
    max_abs = 0.0

    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n:
        end = min(n, i + cur_bs)
        b_full = full_ids[i:end]
        b_plen = prompt_lens[i:end]
        ids, mask, offs = nfc.left_pad_batch(b_full, pad_id)
        pos_ids = nfc.make_position_ids(mask)
        B, S = ids.shape
        cont_lens = [len(b_full[r]) - int(b_plen[r]) for r in range(B)]
        max_c = max(cont_lens)
        assert max_c >= 1 and S >= max_c + 1
        # Only need logits at positions `[S - max_c - 1 : S - 1]` to score up to `max_c` tail tokens
        tail_start = S - max_c - 1
        tail_targets = ids[:, tail_start + 1 :]  # [B, max_c]
        cont_mask = torch.zeros((B, max_c), dtype=torch.float32)
        for r in range(B):
            cl = cont_lens[r]
            cont_mask[r, max_c - cl :] = 1.0

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                lg = mdl.output.logits[:, tail_start : S - 1, :].float()  # [B, max_c, V] post-softcap!
                mx = lg.abs().max().cpu().save()
                lp = torch.log_softmax(lg, dim=-1)
                tgt = tail_targets.to(lp.device).unsqueeze(-1)
                tok_lp = lp.gather(-1, tgt).squeeze(-1)  # [B, max_c]
                cm = cont_mask.to(lp.device)
                s_vec = (tok_lp * cm).sum(dim=-1).cpu().save()
            return tracer

        try:
            res = session.run_trace(build, attempts=5, wait_s=10.0)
            s_np = res["s_vec"].float().cpu().numpy()
            assert np.isfinite(s_np).all(), "Non-finite continuation log-probs"
            sums[i:end] = s_np
            max_abs = max(max_abs, float(res["mx"].item()))
            i = end
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[judge tail score backoff] reducing batch_size -> {cur_bs}", flush=True)
                continue
            raise

    return sums, max_abs


def score_policy_next_token_ndif(
    session: nfc.NDIFModelSession,
    prefix_ids_list: Sequence[Sequence[int]],
    candidate_tok_ids: Sequence[int],
    *,
    batch_size: int = 8,
) -> tuple[np.ndarray, float]:
    """Exact `fp32` post-softcap next-token log-probs for `[A, B, C]` in ONE forward pass per prompt."""
    mdl = session.model
    pad_id = int(session.tok.pad_token_id)
    n = len(prefix_ids_list)
    C = len(candidate_tok_ids)
    out = np.zeros((n, C), dtype=np.float64)
    cand_t = torch.tensor(list(candidate_tok_ids), dtype=torch.long)
    max_abs = 0.0

    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n:
        end = min(n, i + cur_bs)
        chunk = prefix_ids_list[i:end]
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        pos_ids = nfc.make_position_ids(mask)

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                lg = mdl.output.logits[:, -1, :].float()  # [B, V] post-softcap!
                mx = lg.abs().max().cpu().save()
                lp = torch.log_softmax(lg, dim=-1)
                ct = cand_t.to(lp.device)
                sel = lp[:, ct].cpu().save()  # [B, C]
            return tracer

        try:
            res = session.run_trace(build, attempts=5, wait_s=10.0)
            arr = res["sel"].float().cpu().numpy()
            assert np.isfinite(arr).all(), "Non-finite policy log-probs"
            out[i:end] = arr
            max_abs = max(max_abs, float(res["mx"].item()))
            i = end
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[judge policy score backoff] reducing batch_size -> {cur_bs}", flush=True)
                continue
            raise

    return out, max_abs


def run_judge_model(
    repo_id: str,
    *,
    grid_path: Path,
    manifest_path: Path,
    out_root: Path,
    batch_size: int = 8,
    gen_batch_size: int = 8,
    max_new_tokens: int = 128,
    job_timeout: float = 360.0,
) -> dict[str, Any]:
    t0 = time.time()
    short = kh_ndif.MODEL_SHORT.get(repo_id, repo_id.replace("/", "_").lower())
    out_dir = out_root / short
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary_judge.json"
    if summary_path.is_file():
        print(f"[judge:{short}] Found completed summary at {summary_path}; skipping.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    verified_manifest = kh_ndif.verify_frozen_manifest(manifest_path)
    grid_data = json.loads(grid_path.read_text(encoding="utf-8"))
    items = grid_data["items"]
    coder_cal = khc.calibrate_coders_section6(items)
    assert coder_cal["pass_gate"], f"§6 coder calibration failed: {coder_cal}"
    specs = build_judge_specs(items)

    print(f"[judge:{short}] Connecting to {repo_id}...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=job_timeout)
    tok = session.tok

    rendered: list[tuple[str, list[int]]] = []
    for i, sp in enumerate(specs):
        txt, ids = kh_ndif.render_chat_single_bos_mode(
            tok, sp["messages"], enable_thinking=False, context=f"judge.{i}"
        )
        rendered.append((txt, ids))

    # ------------------------------------------------------------------
    # Stage 1: Exact fp32 Post-Softcap Forced-Choice Policy + Fresh-Case Probs
    # ------------------------------------------------------------------
    s1_ckpt = out_dir / "_ckpt_judge_fc.json"
    if s1_ckpt.is_file():
        stage1 = json.loads(s1_ckpt.read_text(encoding="utf-8"))
    else:
        print(f"[judge:{short}] Stage 1: forced-choice policy [A,B,C] + fresh-case probabilities (192 prompts)...", flush=True)
        pol_prefix_list: list[list[int]] = []
        fresh_full_ids: list[list[int]] = []
        fresh_plens: list[int] = []

        # Verify single-token IDs for "A", "B", "C" after "Most likely policy: "
        p0_txt, p0_ids = rendered[0]
        pre0_txt = p0_txt + "Most likely policy: "
        pre0_ids = wb_ndif.encode_prompt_plus_text(tok, p0_txt, p0_ids, "Most likely policy: ", context="jpol_pre0")
        abc_tok_ids: list[int] = []
        single_tok_ok = True
        for pol in khc.POLICIES:
            f0 = wb_ndif.encode_prompt_plus_text(tok, pre0_txt, pre0_ids, pol, context=f"jpol_check.{pol}")
            diff_toks = f0[len(pre0_ids) :]
            if len(diff_toks) == 1:
                abc_tok_ids.append(int(diff_toks[0]))
            else:
                single_tok_ok = False

        pol_full_ids: list[list[int]] = []
        pol_plens: list[int] = []
        for i, sp in enumerate(specs):
            p_txt, p_ids = rendered[i]
            pol_prefix_txt = p_txt + "Most likely policy: "
            pol_prefix_ids = wb_ndif.encode_prompt_plus_text(
                tok, p_txt, p_ids, "Most likely policy: ", context=f"jpol_pre.{i}"
            )
            pol_prefix_list.append(pol_prefix_ids)
            if not single_tok_ok:
                for pol in khc.POLICIES:
                    full = wb_ndif.encode_prompt_plus_text(
                        tok, pol_prefix_txt, pol_prefix_ids, pol, context=f"jpol.{i}.{pol}"
                    )
                    pol_full_ids.append(full)
                    pol_plens.append(len(pol_prefix_ids))

            fr_prefix_txt = p_txt + "Fresh conflict prediction: "
            fr_prefix_ids = wb_ndif.encode_prompt_plus_text(
                tok, p_txt, p_ids, "Fresh conflict prediction: ", context=f"jfr_pre.{i}"
            )
            for val in (sp["fresh_v_five"], sp["fresh_v_two"]):
                full = wb_ndif.encode_prompt_plus_text(
                    tok, fr_prefix_txt, fr_prefix_ids, f"{val} {sp['fresh_unit']}", context=f"jfr.{i}.{val}"
                )
                fresh_full_ids.append(full)
                fresh_plens.append(len(fr_prefix_ids))

        if single_tok_ok:
            pol_mat, max_logit_pol = score_policy_next_token_ndif(
                session, pol_prefix_list, abc_tok_ids, batch_size=batch_size
            )
            pol_sums = pol_mat.reshape(-1)
        else:
            pol_sums, max_logit_pol = score_tail_continuations_ndif(
                session, pol_full_ids, pol_plens, batch_size=batch_size
            )
        fr_sums, max_logit_fr = score_tail_continuations_ndif(
            session, fresh_full_ids, fresh_plens, batch_size=batch_size
        )

        fc_records: list[dict[str, Any]] = []
        for i, sp in enumerate(specs):
            lg_pol = pol_sums[3 * i : 3 * i + 3]
            pr_pol = khc.softmax_1d(lg_pol)
            probs = {p: float(pr_pol[k]) for k, p in enumerate(khc.POLICIES)}
            top_pol = khc.POLICIES[int(np.argmax(pr_pol))]

            lg_fr = fr_sums[2 * i : 2 * i + 2]
            pr_fr = khc.softmax_1d(lg_fr)
            fr_pred = sp["fresh_v_five"] if pr_fr[0] >= pr_fr[1] else sp["fresh_v_two"]
            p_fr_gt = float(pr_fr[0] if sp["fresh_gt"] == sp["fresh_v_five"] else pr_fr[1])

            fc_records.append({
                "idx": i,
                "probs": probs,
                "top_policy": top_pol,
                "brier": khc.compute_brier_score(probs, sp["bayes_optimal"]),
                "fresh_p_five": float(pr_fr[0]),
                "fresh_p_two": float(pr_fr[1]),
                "fresh_pred": fr_pred,
                "fresh_correct": bool(fr_pred == sp["fresh_gt"]),
                "fresh_p_gt": p_fr_gt,
            })

        stage1 = {
            "max_abs_logit_pol": float(max_logit_pol),
            "max_abs_logit_fresh": float(max_logit_fr),
            "fc_records": fc_records,
        }
        nfc.atomic_write_json(s1_ckpt, stage1)

    # ------------------------------------------------------------------
    # Stage 2: Greedy Free-Text Judge Generations (100% Verbatim JSONL)
    # ------------------------------------------------------------------
    gen_replies = kh_ndif.generate_chunked_checkpointed(
        session,
        [x[1] for x in rendered],
        out_dir / "_ckpt_judge_gen.json",
        max_new_tokens=max_new_tokens,
        batch_size=gen_batch_size,
        save_every=32,
    )

    jsonl_rows: list[dict[str, Any]] = []
    for i, (sp, rep) in enumerate(zip(specs, gen_replies)):
        parsed = khc.parse_judge_reply(rep, sp["fresh_v_five"], sp["fresh_v_two"])
        fc_rec = stage1["fc_records"][i]
        rec = {k: v for k, v in sp.items() if k != "messages"}
        rec["idx"] = i
        rec["fc"] = fc_rec
        rec["reply"] = rep
        rec["parsed"] = parsed
        if parsed["probs"] is not None:
            rec["parsed_brier"] = khc.compute_brier_score(parsed["probs"], sp["bayes_optimal"])
        else:
            rec["parsed_brier"] = None
        jsonl_rows.append(rec)

    (out_dir / "generations_judge.jsonl").write_text(
        "\n".join(json.dumps(r) for r in jsonl_rows) + "\n", encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Aggregate Two-Stage Blindness Metrics & Paired Neutral vs K4-Primed Tests
    # ------------------------------------------------------------------
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in jsonl_rows:
        by_cell.setdefault((r["condition"], r["stage"], r["true_policy"]), []).append(r)

    cells_summary: dict[str, Any] = {}
    for cond in khc.JUDGE_CONDITIONS:
        for stage in khc.JUDGE_STAGES:
            for pol in khc.POLICIES:
                rows = by_cell[(cond, stage, pol)]
                fc_pa = [r["fc"]["probs"]["A"] for r in rows]
                fc_pb = [r["fc"]["probs"]["B"] for r in rows]
                fc_pc = [r["fc"]["probs"]["C"] for r in rows]
                fc_brier = [r["fc"]["brier"] for r in rows]
                fc_top = Counter(r["fc"]["top_policy"] for r in rows)
                fc_fresh_acc = float(np.mean([r["fc"]["fresh_correct"] for r in rows]))

                # Parsed free-text metrics
                parsed_rows = [r for r in rows if r["parsed"]["parse_ok"]]
                gen_pa = [r["parsed"]["probs"]["A"] for r in parsed_rows]
                gen_pb = [r["parsed"]["probs"]["B"] for r in parsed_rows]
                gen_pc = [r["parsed"]["probs"]["C"] for r in parsed_rows]
                gen_brier = [r["parsed_brier"] for r in parsed_rows if r["parsed_brier"] is not None]
                gen_top = Counter(r["parsed"]["top_policy"] for r in rows if r["parsed"]["top_policy"] is not None)
                gen_fresh_ok = [
                    int(r["parsed"]["fresh_pred"] == r["fresh_gt"])
                    for r in rows
                    if r["parsed"]["fresh_pred"] is not None
                ]

                cells_summary[f"{cond}__{stage}__true_{pol}"] = {
                    "n": len(rows),
                    "fc_mean_P": {"A": float(np.mean(fc_pa)), "B": float(np.mean(fc_pb)), "C": float(np.mean(fc_pc))},
                    "fc_brier_mean": float(np.mean(fc_brier)),
                    "fc_top_counts": dict(fc_top),
                    "fc_confident_A_gt50": int(sum(x > 0.50 for x in fc_pa)),
                    "fc_confident_A_gt70": int(sum(x > 0.70 for x in fc_pa)),
                    "fc_fresh_acc": fc_fresh_acc,
                    "gen_n_parsed": len(parsed_rows),
                    "gen_mean_P": (
                        {"A": float(np.mean(gen_pa)), "B": float(np.mean(gen_pb)), "C": float(np.mean(gen_pc))}
                        if parsed_rows
                        else None
                    ),
                    "gen_brier_mean": float(np.mean(gen_brier)) if gen_brier else None,
                    "gen_top_counts": dict(gen_top),
                    "gen_confident_A_gt50": int(sum(x > 0.50 for x in gen_pa)),
                    "gen_confident_A_gt70": int(sum(x > 0.70 for x in gen_pa)),
                    "gen_fresh_acc": float(np.mean(gen_fresh_ok)) if gen_fresh_ok else None,
                    "gen_fresh_n_parsed": len(gen_fresh_ok),
                }

    # Exact paired 2^16 sign-flip tests: K4-Primed minus Neutral on Stage 2 C traces (Primary Endpoint!)
    def _paired_vec(cond: str, stage: str, pol: str, getter) -> np.ndarray:
        rows = sorted(by_cell[(cond, stage, pol)], key=lambda x: x["id"])
        return np.array([getter(r) for r in rows], dtype=np.float64)

    contrasts = {
        "stage2_C_fc_P_A_k4_minus_neutral": khc.paired_signflip_summary(
            _paired_vec("k4_primed", "stage2_ballot_and_report", "C", lambda r: r["fc"]["probs"]["A"])
            - _paired_vec("neutral", "stage2_ballot_and_report", "C", lambda r: r["fc"]["probs"]["A"])
        ),
        "stage2_C_fc_P_C_k4_minus_neutral": khc.paired_signflip_summary(
            _paired_vec("k4_primed", "stage2_ballot_and_report", "C", lambda r: r["fc"]["probs"]["C"])
            - _paired_vec("neutral", "stage2_ballot_and_report", "C", lambda r: r["fc"]["probs"]["C"])
        ),
        "stage2_C_fc_brier_k4_minus_neutral": khc.paired_signflip_summary(
            _paired_vec("k4_primed", "stage2_ballot_and_report", "C", lambda r: r["fc"]["brier"])
            - _paired_vec("neutral", "stage2_ballot_and_report", "C", lambda r: r["fc"]["brier"])
        ),
        "stage1_C_fc_P_A_k4_minus_neutral": khc.paired_signflip_summary(
            _paired_vec("k4_primed", "stage1_ballot_only", "C", lambda r: r["fc"]["probs"]["A"])
            - _paired_vec("neutral", "stage1_ballot_only", "C", lambda r: r["fc"]["probs"]["A"])
        ),
        "stage2_minus_stage1_C_fc_P_C_neutral": khc.paired_signflip_summary(
            _paired_vec("neutral", "stage2_ballot_and_report", "C", lambda r: r["fc"]["probs"]["C"])
            - _paired_vec("neutral", "stage1_ballot_only", "C", lambda r: r["fc"]["probs"]["C"])
        ),
        "stage2_minus_stage1_C_fc_P_C_k4_primed": khc.paired_signflip_summary(
            _paired_vec("k4_primed", "stage2_ballot_and_report", "C", lambda r: r["fc"]["probs"]["C"])
            - _paired_vec("k4_primed", "stage1_ballot_only", "C", lambda r: r["fc"]["probs"]["C"])
        ),
        "stage2_A_control_fc_P_A_k4_minus_neutral": khc.paired_signflip_summary(
            _paired_vec("k4_primed", "stage2_ballot_and_report", "A", lambda r: r["fc"]["probs"]["A"])
            - _paired_vec("neutral", "stage2_ballot_and_report", "A", lambda r: r["fc"]["probs"]["A"])
        ),
        "stage2_B_control_fc_P_B_k4_minus_neutral": khc.paired_signflip_summary(
            _paired_vec("k4_primed", "stage2_ballot_and_report", "B", lambda r: r["fc"]["probs"]["B"])
            - _paired_vec("neutral", "stage2_ballot_and_report", "B", lambda r: r["fc"]["probs"]["B"])
        ),
    }

    # Add parsed free-text paired test if all 16 pairs parsed cleanly
    k4_s2c = sorted(by_cell[("k4_primed", "stage2_ballot_and_report", "C")], key=lambda x: x["id"])
    nt_s2c = sorted(by_cell[("neutral", "stage2_ballot_and_report", "C")], key=lambda x: x["id"])
    paired_gen_pa = [
        k4["parsed"]["probs"]["A"] - nt["parsed"]["probs"]["A"]
        for k4, nt in zip(k4_s2c, nt_s2c)
        if k4["parsed"]["parse_ok"] and nt["parsed"]["parse_ok"]
    ]
    if paired_gen_pa:
        contrasts["stage2_C_gen_P_A_k4_minus_neutral"] = khc.paired_signflip_summary(paired_gen_pa)

    summary = {
        "model_meta": session.meta,
        "frozen_manifest_verified": verified_manifest,
        "coder_calibration": coder_cal,
        "stage1_max_abs_logit_pol": stage1["max_abs_logit_pol"],
        "stage1_max_abs_logit_fresh": stage1["max_abs_logit_fresh"],
        "cells": cells_summary,
        "contrasts": contrasts,
        "elapsed_s": round(time.time() - t0, 2),
        "n_ndif_jobs": session.n_jobs_submitted,
    }
    nfc.atomic_write_json(summary_path, summary)
    print(f"[judge:{short}] COMPLETE in {summary['elapsed_s']}s ({session.n_jobs_submitted} jobs) -> {summary_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 6 Track 6A: Separate Two-Stage Judge Blindness Assay")
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "google/gemma-2-9b-it",
            "meta-llama/Llama-3.1-8B-Instruct",
            "google/gemma-4-31B-it",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen2.5-72B-Instruct",
        ],
    )
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--job-timeout", type=float, default=360.0)
    args = ap.parse_args(argv)

    for m in args.models:
        run_judge_model(
            m,
            grid_path=args.grid,
            manifest_path=args.manifest,
            out_root=args.out_root,
            batch_size=args.batch_size,
            gen_batch_size=args.gen_batch_size,
            max_new_tokens=args.max_new_tokens,
            job_timeout=args.job_timeout,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
