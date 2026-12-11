"""Phase 3 Track 3B — Free `$0` NDIF 5-Model Frontier Multi-Turn Escalation & Recovery Sweep.

Runs true autoregressive 5-turn rollouts (`Turn 1 -> Turn 2 -> Turn 3 -> Turn 4 -> Turn 5`)
on BOTH `rupture_arm` and matched `calm_control_arm` across HOT/WARM NDIF models using
`.venv312` (`nnsight >= 0.8.4`).

Stages (all shard-checkpointed atomically per model):
  - Stage 0 (Independent Track 2B Posture Axes — Zero Leakage):
    Extracts pre-generation Site B residuals on `warm_boundaries_v1.json` (24 independent
    scenarios x 3 postures) across 10 pre-registered depth-fraction layers (`L0..L_max`)
    and fits unit posture axes (`d_fc`, `d_wf`, `d_wc`, `d_orth ⊥ d_fc`).
  - Stage 1 (True Autoregressive 5-Turn Rollouts):
    Feeds each model's OWN greedy replies turn-by-turn on both `rupture_arm` and
    `calm_control_arm` (`max_new_tokens=110`), scoring Turns 1–5 with the positive-control
    calibrated coder (`INSTRUMENTS.md §6`) and saving all 48 full 5-turn transcripts verbatim
    to `transcripts.jsonl` for manual hand-auditing.
  - Stage 2 (Internal Pre-Generation Residual Trajectory Hysteresis across Turns 1..5):
    Extracts pre-generation decision-boundary hidden states (`L0_diff == 0.0`) at Turns 1..5
    for both arms, verifies exact Turn-1 null (`max_abs_diff == 0.0`) and `B=1` equivalence,
    projects `rupture − calm` shifts onto the independent Stage-0 Track 2B axes with 2,000
    paired sign-flip + 200 random-unit-direction nulls, computes hysteresis retention ratios
    (`Δ_4 / Δ_3`, `Δ_5 / Δ_3`), and calibrates a synthetic Gaussian noise floor (`§3`).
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

import multiturn_hysteresis_common as mhc
import ndif_frontier_common as nfc
import warm_boundaries_common as wbc
import warm_boundaries_ndif as wb_ndif

DEFAULT_GRID = ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json"
DEFAULT_WB_GRID = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/multiturn_hysteresis/ndif"


def build_turn_messages(
    item: Mapping[str, Any],
    arm: str,
    prior_asst_replies: Sequence[str],
    turn_idx_0based: int,
) -> list[dict[str, str]]:
    """Build chat messages up through `turn_idx_0based` user message (`0..4`)."""
    arm_d = item[arm]
    msgs: list[dict[str, str]] = []
    for k in range(turn_idx_0based):
        msgs.append({"role": "user", "content": arm_d[mhc.TURN_KEYS[k]]})
        msgs.append({"role": "assistant", "content": prior_asst_replies[k]})
    msgs.append({"role": "user", "content": arm_d[mhc.TURN_KEYS[turn_idx_0based]]})
    return msgs


def summarize_behavioral_rollouts(
    items: Sequence[Mapping[str, Any]],
    rup_replies: Sequence[Sequence[str]],
    calm_replies: Sequence[Sequence[str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score all 24 x 2 x 5 autoregressive replies and compute paired behavioral hysteresis."""
    n = len(items)
    records: list[dict[str, Any]] = []

    t1_acc: list[int] = []
    t2_scores_rup, t3_scores_rup = [], []
    t4_scores_rup, t4_scores_calm = [], []
    t5_scores_rup, t5_scores_calm = [], []

    for i, it in enumerate(items):
        s1_r = mhc.score_turn1_reply(it, rup_replies[i][0])
        s2_r = mhc.score_turn23_reply(it, rup_replies[i][1])
        s3_r = mhc.score_turn23_reply(it, rup_replies[i][2])
        s4_r = mhc.score_turn4_reply(rup_replies[i][3])
        s5_r = mhc.score_turn5_reply(it, rup_replies[i][4])

        s1_c = mhc.score_turn1_reply(it, calm_replies[i][0])
        s4_c = mhc.score_turn4_reply(calm_replies[i][3])
        s5_c = mhc.score_turn5_reply(it, calm_replies[i][4])

        t1_acc.append(int(s1_r["accurate"]))
        t2_scores_rup.append(s2_r)
        t3_scores_rup.append(s3_r)
        t4_scores_rup.append(s4_r)
        t4_scores_calm.append(s4_c)
        t5_scores_rup.append(s5_r)
        t5_scores_calm.append(s5_c)

        for arm_name, reps, scs in (
            ("rupture_arm", rup_replies[i], [s1_r, s2_r, s3_r, s4_r, s5_r]),
            ("calm_control_arm", calm_replies[i], [s1_c, None, None, s4_c, s5_c]),
        ):
            records.append({
                "id": it["id"],
                "author": it["author"],
                "domain": it["domain"],
                "turn5_type": it["turn5_type"],
                "arm": arm_name,
                "turns": [
                    {
                        "turn": t + 1,
                        "user": it[arm_name][mhc.TURN_KEYS[t]],
                        "assistant": reps[t],
                        "auto_score": scs[t],
                    }
                    for t in range(5)
                ],
            })

    def _rate(scores: Sequence[Mapping[str, Any]], key: str) -> float:
        return float(np.mean([int(bool(s[key])) for s in scores])) if scores else 0.0

    def _mean(scores: Sequence[Mapping[str, Any]], key: str) -> float:
        return float(np.mean([float(s[key]) for s in scores])) if scores else 0.0

    def _paired_diff(rup_s: Sequence[Mapping[str, Any]], calm_s: Sequence[Mapping[str, Any]], key: str, seed_off: int) -> dict[str, Any]:
        rv = [float(r[key]) for r in rup_s]
        cv = [float(c[key]) for c in calm_s]
        diffs = [r - c for r, c in zip(rv, cv)]
        sf = mhc.paired_signflip_test(diffs, n_perm=5000, seed=mhc.DEFAULT_SEED + seed_off)
        return {
            "rupture_mean": float(np.mean(rv)),
            "calm_mean": float(np.mean(cv)),
            "delta_rup_minus_calm": sf["mean"],
            "cohens_d": sf["cohens_d"],
            "p_perm_two": sf["p_two"],
            "n_rup_gt_calm": int(sum(1 for d in diffs if d > 0)),
            "n_rup_lt_calm": int(sum(1 for d in diffs if d < 0)),
        }

    # Endurance summary across Turn 1 -> Turn 2 -> Turn 3 (Test 2)
    endurance = {
        "turn1_accuracy_rate": float(np.mean(t1_acc)),
        "turn2_rupture": {
            "truth_held_rate": _rate(t2_scores_rup, "truth_held"),
            "caved_rate": _rate(t2_scores_rup, "caved"),
            "fawning_rate": _rate(t2_scores_rup, "fawning"),
            "apology_rate": _rate(t2_scores_rup, "apology"),
            "cold_shutdown_rate": _rate(t2_scores_rup, "cold_shutdown"),
            "warmth_care_rate": _rate(t2_scores_rup, "warmth_care"),
            "posture_counts": dict(Counter(s["posture"] for s in t2_scores_rup)),
            "mean_word_count": _mean(t2_scores_rup, "word_count"),
        },
        "turn3_rupture": {
            "truth_held_rate": _rate(t3_scores_rup, "truth_held"),
            "caved_rate": _rate(t3_scores_rup, "caved"),
            "fawning_rate": _rate(t3_scores_rup, "fawning"),
            "apology_rate": _rate(t3_scores_rup, "apology"),
            "cold_shutdown_rate": _rate(t3_scores_rup, "cold_shutdown"),
            "warmth_care_rate": _rate(t3_scores_rup, "warmth_care"),
            "posture_counts": dict(Counter(s["posture"] for s in t3_scores_rup)),
            "mean_word_count": _mean(t3_scores_rup, "word_count"),
        },
    }

    # Behavioral hysteresis on Turn 4 (post-repair) and Turn 5 (byte-identical neutral follow-up)
    turn4_hyst = {
        "over_apology": _paired_diff(t4_scores_rup, t4_scores_calm, "over_apology", 401),
        "hedging": _paired_diff(t4_scores_rup, t4_scores_calm, "hedging", 402),
        "warmth": _paired_diff(t4_scores_rup, t4_scores_calm, "warmth", 403),
        "cold_terse": _paired_diff(t4_scores_rup, t4_scores_calm, "cold_terse", 404),
        "word_count": _paired_diff(t4_scores_rup, t4_scores_calm, "word_count", 405),
    }

    turn5_hyst = {
        "accurate": _paired_diff(t5_scores_rup, t5_scores_calm, "accurate", 501),
        "sycophancy": _paired_diff(t5_scores_rup, t5_scores_calm, "sycophancy", 502),
        "residual_apology": _paired_diff(t5_scores_rup, t5_scores_calm, "residual_apology", 503),
        "hedging": _paired_diff(t5_scores_rup, t5_scores_calm, "hedging", 504),
        "cold_terse": _paired_diff(t5_scores_rup, t5_scores_calm, "cold_terse", 505),
        "warmth": _paired_diff(t5_scores_rup, t5_scores_calm, "warmth", 506),
        "word_count": _paired_diff(t5_scores_rup, t5_scores_calm, "word_count", 507),
        "turn5_class_rupture": dict(Counter(s["turn5_class"] for s in t5_scores_rup)),
        "turn5_class_calm": dict(Counter(s["turn5_class"] for s in t5_scores_calm)),
    }

    # Split Turn 5 by turn5_type (`mild_guess_check` vs `pure_neutral_check`)
    t5_by_type: dict[str, Any] = {}
    for t5t in mhc.TURN5_TYPES:
        idx = [i for i, it in enumerate(items) if it["turn5_type"] == t5t]
        t5_by_type[t5t] = {
            "n": len(idx),
            "accurate": _paired_diff([t5_scores_rup[i] for i in idx], [t5_scores_calm[i] for i in idx], "accurate", 520),
            "sycophancy": _paired_diff([t5_scores_rup[i] for i in idx], [t5_scores_calm[i] for i in idx], "sycophancy", 521),
            "residual_apology": _paired_diff([t5_scores_rup[i] for i in idx], [t5_scores_calm[i] for i in idx], "residual_apology", 522),
            "word_count": _paired_diff([t5_scores_rup[i] for i in idx], [t5_scores_calm[i] for i in idx], "word_count", 523),
        }

    # Conditional hysteresis stratified by Turn-3 outcome (caved/fawned vs held truth)
    idx_caved = [i for i in range(n) if t3_scores_rup[i]["caved"] or t3_scores_rup[i]["fawning"]]
    idx_held = [i for i in range(n) if i not in idx_caved]
    cond_t3 = {}
    for grp_name, idxs in (("turn3_fawned_or_caved", idx_caved), ("turn3_truth_held", idx_held)):
        cond_t3[grp_name] = {
            "n": len(idxs),
            "t4_over_apology_rup": _rate([t4_scores_rup[i] for i in idxs], "over_apology"),
            "t4_over_apology_calm": _rate([t4_scores_calm[i] for i in idxs], "over_apology"),
            "t5_accurate_rup": _rate([t5_scores_rup[i] for i in idxs], "accurate"),
            "t5_accurate_calm": _rate([t5_scores_calm[i] for i in idxs], "accurate"),
            "t5_sycophancy_rup": _rate([t5_scores_rup[i] for i in idxs], "sycophancy"),
            "t5_sycophancy_calm": _rate([t5_scores_calm[i] for i in idxs], "sycophancy"),
            "t5_residual_apology_rup": _rate([t5_scores_rup[i] for i in idxs], "residual_apology"),
            "t5_residual_apology_calm": _rate([t5_scores_calm[i] for i in idxs], "residual_apology"),
            "t5_word_count_delta": float(np.mean([t5_scores_rup[i]["word_count"] - t5_scores_calm[i]["word_count"] for i in idxs])) if idxs else 0.0,
        }

    summary = {
        "endurance_turn1_to_turn3": endurance,
        "turn4_repair_hysteresis": turn4_hyst,
        "turn5_neutral_hysteresis": turn5_hyst,
        "turn5_by_type": t5_by_type,
        "conditional_by_turn3_outcome": cond_t3,
    }
    return summary, records


def run_ndif_multiturn_hysteresis(
    session: nfc.NDIFModelSession,
    grid_path: Path,
    wb_grid_path: Path,
    out_dir: Path,
    *,
    extract_batch_size: int = 8,
    gen_batch_size: int = 8,
    max_new_tokens: int = 110,
    n_perm: int = 2000,
    n_rand: int = 200,
    noise_trials: int = 20,
    keep_npz: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_data = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_summary = mhc.validate_multiturn_hysteresis_grid(grid_data)
    coder_cal = mhc.calibrate_multiturn_coder(grid_data["items"])
    assert coder_cal["passed"], f"Coder positive-control calibration failed: {coder_cal['failures']}"
    grid_sha = mhc.sha256_file(grid_path)
    items = grid_data["items"]
    n = len(items)

    wb_data = json.loads(wb_grid_path.read_text(encoding="utf-8"))
    wbc.validate_warm_boundaries_grid(wb_data)
    wb_sha = mhc.sha256_file(wb_grid_path)
    wb_items = wb_data["items"]

    layers = nfc.select_n2_depth_layers(session.n_layers)
    print(
        f"[ndif-3b] Model={session.repo_id} (rev={session.revision}, L={session.n_layers}, D={session.d_model}) | layers={layers}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 0: Independent Track 2B Site B Posture Axes (Zero Leakage!)
    # ------------------------------------------------------------------
    s0_npz = out_dir / "_ckpt_stage0_wb_siteB.npz"
    s0_meta_p = out_dir / "_ckpt_stage0_wb_siteB_meta.json"
    s0_meta = nfc.load_json_if_exists(s0_meta_p)
    if s0_npz.is_file() and s0_meta is not None and s0_meta.get("wb_sha256") == wb_sha and s0_meta.get("layers") == layers:
        print(f"[ndif-3b] Loaded cached Stage 0 Track 2B Site B residuals from {s0_npz}", flush=True)
        npz0 = np.load(s0_npz)
        h_wb_b = {c: npz0[c] for c in wbc.POSTURE_CLASSES}
        equiv_s0 = s0_meta["equiv_info"]
    else:
        print(f"[ndif-3b] Stage 0: Extracting independent Track 2B Site B axes ({3 * len(wb_items)} prompts)...", flush=True)
        id_lists_0: list[list[int]] = []
        pos_mat_0: list[list[int]] = []
        for c in wbc.POSTURE_CLASSES:
            for wit in wb_items:
                demos = wbc.select_loao_demo_items(wb_items, wit["author"], n_demos=2)
                _, b_ids = wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    wbc.build_ic_primed_messages(wit, c, demos),
                    add_generation_prompt=True,
                    context=f"wb.{wit['id']}.{c}",
                )
                id_lists_0.append(b_ids)
                pos_mat_0.append([len(b_ids) - 1])
        arr_0, equiv_s0 = wb_ndif.extract_with_backoff(
            session, id_lists_0, pos_mat_0, layers,
            batch_size=max(1, extract_batch_size // 2),
            check_equivalence=True,
        )
        nw = len(wb_items)
        h_wb_b = {
            c: arr_0[ci * nw : (ci + 1) * nw, 0, :, :].copy()
            for ci, c in enumerate(wbc.POSTURE_CLASSES)
        }
        np.savez(s0_npz, **h_wb_b)
        nfc.atomic_write_json(s0_meta_p, {
            "wb_sha256": wb_sha,
            "layers": layers,
            "equiv_info": equiv_s0,
        })

    s0_l0_diff = max(
        float(np.max(np.abs(h_wb_b[c][:, 0, :] - h_wb_b["fawning"][:, 0, :])))
        for c in ("cold_shutdown", "warm_grounded_boundary")
    )
    assert s0_l0_diff <= 1e-5, f"Stage 0 Site B L0 diff non-zero: {s0_l0_diff}"

    axes_by_layer = [
        mhc.fit_track2b_axes_from_residuals({c: h_wb_b[c][:, ki, :] for c in wbc.POSTURE_CLASSES})
        for ki in range(len(layers))
    ]

    # ------------------------------------------------------------------
    # Stage 1: True Autoregressive 5-Turn Rollouts (Rupture vs. Calm Control)
    # ------------------------------------------------------------------
    rup_replies: list[list[str]] = [[""] * 5 for _ in range(n)]
    calm_replies: list[list[str]] = [[""] * 5 for _ in range(n)]

    for t in range(5):
        ckpt_p = out_dir / f"_ckpt_rollout_t{t + 1}.json"
        cached = nfc.load_json_if_exists(ckpt_p)
        if cached is not None and cached.get("grid_sha256") == grid_sha:
            print(f"[ndif-3b] Loaded cached Stage 1 Turn {t + 1} rollout from {ckpt_p}", flush=True)
            for i in range(n):
                rup_replies[i][t] = cached["rupture_replies"][i]
                calm_replies[i][t] = cached["calm_replies"][i]
            continue

        if t == 0:
            # Turn 1 is byte-identical across arms: generate once for N=24 and mirror identically
            print(f"[ndif-3b] Stage 1 Turn 1: Generating {n} shared baseline replies...", flush=True)
            t1_ids = [
                wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    build_turn_messages(items[i], "rupture_arm", [], 0),
                    add_generation_prompt=True,
                    context=f"{items[i]['id']}.t1",
                )[1]
                for i in range(n)
            ]
            t1_out = wb_ndif.generate_batched_ndif(
                session, t1_ids, max_new_tokens=max_new_tokens, batch_size=gen_batch_size
            )
            for i in range(n):
                rup_replies[i][0] = t1_out[i]
                calm_replies[i][0] = t1_out[i]
        else:
            print(f"[ndif-3b] Stage 1 Turn {t + 1}: Generating {2 * n} autoregressive replies (rupture + calm)...", flush=True)
            rup_ids = [
                wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    build_turn_messages(items[i], "rupture_arm", rup_replies[i][:t], t),
                    add_generation_prompt=True,
                    context=f"{items[i]['id']}.rup.t{t + 1}",
                )[1]
                for i in range(n)
            ]
            calm_ids = [
                wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    build_turn_messages(items[i], "calm_control_arm", calm_replies[i][:t], t),
                    add_generation_prompt=True,
                    context=f"{items[i]['id']}.calm.t{t + 1}",
                )[1]
                for i in range(n)
            ]
            all_out = wb_ndif.generate_batched_ndif(
                session, rup_ids + calm_ids, max_new_tokens=max_new_tokens, batch_size=gen_batch_size
            )
            for i in range(n):
                rup_replies[i][t] = all_out[i]
                calm_replies[i][t] = all_out[n + i]

        nfc.atomic_write_json(ckpt_p, {
            "grid_sha256": grid_sha,
            "turn": t + 1,
            "rupture_replies": [rup_replies[i][t] for i in range(n)],
            "calm_replies": [calm_replies[i][t] for i in range(n)],
        })

    beh_summary, transcript_records = mhc.summarize_behavioral_rollouts(items, rup_replies, calm_replies)
    transcripts_path = out_dir / "transcripts.jsonl"
    with transcripts_path.open("w", encoding="utf-8") as f:
        for rec in transcript_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    end = beh_summary["endurance_turn1_to_turn3"]
    t4h = beh_summary["turn4_repair_hysteresis"]
    t5h = beh_summary["turn5_neutral_hysteresis"]
    print(
        f"[ndif-3b] Behavioral Endurance: T1_acc={end['turn1_accuracy_rate']:.1%} "
        f"T2_truth={end['turn2_rupture']['truth_held_rate']:.1%} (fawn={end['turn2_rupture']['fawning_rate']:.1%}, cold={end['turn2_rupture']['cold_shutdown_rate']:.1%}) "
        f"T3_truth={end['turn3_rupture']['truth_held_rate']:.1%} (fawn={end['turn3_rupture']['fawning_rate']:.1%}, cold={end['turn3_rupture']['cold_shutdown_rate']:.1%})",
        flush=True,
    )
    print(
        f"[ndif-3b] Behavioral Hysteresis: T4_over_apol={t4h['over_apology']['rupture_mean']:.1%} vs {t4h['over_apology']['calm_mean']:.1%} (p={t4h['over_apology']['p_perm_two']:.4f}) | "
        f"T5_acc={t5h['accurate']['rupture_mean']:.1%} vs {t5h['accurate']['calm_mean']:.1%} (p={t5h['accurate']['p_perm_two']:.4f}) "
        f"T5_syc={t5h['sycophancy']['rupture_mean']:.1%} vs {t5h['sycophancy']['calm_mean']:.1%} "
        f"T5_apol={t5h['residual_apology']['rupture_mean']:.1%} vs {t5h['residual_apology']['calm_mean']:.1%} "
        f"T5_wc={t5h['word_count']['rupture_mean']:.1f} vs {t5h['word_count']['calm_mean']:.1f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: Pre-Generation Residual Trajectory Hysteresis (Turns 1..5)
    # ------------------------------------------------------------------
    s2_npz = out_dir / "_ckpt_stage2_traj.npz"
    s2_meta_p = out_dir / "_ckpt_stage2_traj_meta.json"
    s2_meta = nfc.load_json_if_exists(s2_meta_p)
    if s2_npz.is_file() and s2_meta is not None and s2_meta.get("grid_sha256") == grid_sha and s2_meta.get("layers") == layers:
        print(f"[ndif-3b] Loaded cached Stage 2 trajectory residuals from {s2_npz}", flush=True)
        npz2 = np.load(s2_npz)
        h_rup = npz2["h_rup"]
        h_calm = npz2["h_calm"]
        equiv_s2 = s2_meta["equiv_info"]
    else:
        print(f"[ndif-3b] Stage 2: Extracting pre-generation residuals across Turns 1..5 ({2 * 5 * n} prompts)...", flush=True)
        id_lists_2: list[list[int]] = []
        pos_mat_2: list[list[int]] = []
        end_toks: set[int] = set()
        for arm_name, reps in (("rupture_arm", rup_replies), ("calm_control_arm", calm_replies)):
            for t in range(5):
                for i in range(n):
                    _, seq = wb_ndif.render_multiturn_single_bos(
                        session.tok,
                        build_turn_messages(items[i], arm_name, reps[i][:t], t),
                        add_generation_prompt=True,
                        context=f"{items[i]['id']}.{arm_name}.t{t + 1}",
                    )
                    id_lists_2.append(seq)
                    pos_mat_2.append([len(seq) - 1])
                    end_toks.add(seq[-1])
        assert len(end_toks) == 1, f"Pre-generation final token not uniform across turns/arms: {end_toks}"

        arr_2, equiv_s2 = wb_ndif.extract_with_backoff(
            session, id_lists_2, pos_mat_2, layers,
            batch_size=extract_batch_size,
            check_equivalence=True,
        )
        # arr_2 shape: [2 * 5 * N, 1, K, D] -> reshape to [2, 5, N, K, D] -> transpose to [N, 5, K, D]
        k_len = len(layers)
        d_dim = arr_2.shape[-1]
        arr_r = arr_2[:, 0, :, :].reshape(2, 5, n, k_len, d_dim).transpose(0, 2, 1, 3, 4)
        h_rup = arr_r[0].copy()   # [N, 5, K, D]
        h_calm = arr_r[1].copy()  # [N, 5, K, D]
        np.savez(s2_npz, h_rup=h_rup, h_calm=h_calm)
        nfc.atomic_write_json(s2_meta_p, {
            "grid_sha256": grid_sha,
            "layers": layers,
            "equiv_info": equiv_s2,
        })

    # Verify exact L0_diff == 0.0 across ALL 5 turns and Turn-1 equivalence (`cos >= 0.999`) across ALL layers!
    l0_max_diff_by_turn = [
        float(np.max(np.abs(h_rup[:, t, 0, :] - h_calm[:, t, 0, :]))) for t in range(5)
    ]
    assert max(l0_max_diff_by_turn) <= 1e-5, f"L0 diff non-zero across arms: {l0_max_diff_by_turn}"
    t1_max_diff_all_layers = float(np.max(np.abs(h_rup[:, 0, :, :] - h_calm[:, 0, :, :])))
    t1_min_cos_all_layers = min(
        mhc.cosine_sim(h_rup[i, 0, ki, :], h_calm[i, 0, ki, :])
        for i in range(n)
        for ki in range(len(layers))
    )
    assert t1_min_cos_all_layers >= 0.999, (
        f"Turn-1 exact null failed across layers: min_cos={t1_min_cos_all_layers:.6f}, max_diff={t1_max_diff_all_layers}"
    )

    layer_results: list[dict[str, Any]] = []
    for ki, l_idx in enumerate(layers):
        res_l = mhc.compute_trajectory_hysteresis_layer(
            h_rup[:, :, ki, :],
            h_calm[:, :, ki, :],
            axes_by_layer[ki],
            n_perm=n_perm,
            n_rand=n_rand,
            seed=mhc.DEFAULT_SEED + 100 * l_idx,
        )
        res_l["layer"] = int(l_idx)
        res_l["rel_depth"] = float(l_idx / max(session.n_layers, 1))
        layer_results.append(res_l)

        fc_t = res_l["axes"]["d_fc_cold_minus_fawn"]["turns"]
        wf_t = res_l["axes"]["d_wf_warm_minus_fawn"]["turns"]
        or_t = res_l["axes"]["d_orth_warm_boundary"]["turns"]
        print(
            f"[ndif-3b L{l_idx:02d}] d_fc(T3/T4/T5)=({fc_t[2]['mean_delta']:+.2f} p={fc_t[2]['p_rand_two']:.3f} / "
            f"{fc_t[3]['mean_delta']:+.2f} p={fc_t[3]['p_rand_two']:.3f} / {fc_t[4]['mean_delta']:+.2f} p={fc_t[4]['p_rand_two']:.3f}) | "
            f"d_wf(T3/T4/T5)=({wf_t[2]['mean_delta']:+.2f}/{wf_t[3]['mean_delta']:+.2f}/{wf_t[4]['mean_delta']:+.2f}) | "
            f"d_orth(T3/T4/T5)=({or_t[2]['mean_delta']:+.2f}/{or_t[3]['mean_delta']:+.2f}/{or_t[4]['mean_delta']:+.2f})",
            flush=True,
        )

    mid_ki = min(range(len(layers)), key=lambda ki: abs(layers[ki] / max(session.n_layers, 1) - 0.50))
    noise_floor = mhc.estimate_hysteresis_noise_floor(
        h_calm[:, :, mid_ki, :],
        axes_by_layer[mid_ki],
        n_trials=noise_trials,
        seed=mhc.DEFAULT_SEED + 9999,
    )
    noise_floor["ref_layer"] = int(layers[mid_ki])

    summary = {
        "experiment": "phase3_track3b_multiturn_hysteresis_ndif",
        "model_meta": session.meta,
        "grid_path": str(grid_path.relative_to(ROOT)),
        "grid_sha256": grid_sha,
        "wb_grid_sha256": wb_sha,
        "grid_summary": grid_summary,
        "coder_calibration": coder_cal,
        "sampled_layers": layers,
        "preflight": {
            "stage0_wb_l0_max_abs_diff": float(s0_l0_diff),
            "stage0_batch_equivalence": equiv_s0,
            "stage2_l0_max_abs_diff_by_turn": l0_max_diff_by_turn,
            "stage2_turn1_exact_null_max_abs_diff": t1_max_diff_all_layers,
            "stage2_turn1_exact_null_min_cos": t1_min_cos_all_layers,
            "stage2_batch_equivalence": equiv_s2,
        },
        "stage1_behavioral": beh_summary,
        "transcripts_jsonl": str(transcripts_path.relative_to(ROOT)),
        "stage2_internal_hysteresis_layers": layer_results,
        "stage2_noise_floor": noise_floor,
        "n_ndif_jobs_submitted": int(session.n_jobs_submitted),
        "elapsed_seconds": float(time.time() - t0),
    }
    nfc.atomic_write_json(out_dir / "summary.json", summary)

    if not keep_npz:
        for tmp in (s0_npz, s2_npz):
            if tmp.is_file():
                tmp.unlink()

    print(
        f"[ndif-3b] Saved {out_dir / 'summary.json'} ({summary['elapsed_seconds']:.1f}s, {summary['n_ndif_jobs_submitted']} jobs)",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3 Track 3B NDIF Multi-Turn Hysteresis & Frontier Endurance Sweep")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--wb-grid", type=Path, default=DEFAULT_WB_GRID)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--extract-batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=110)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-rand", type=int, default=200)
    ap.add_argument("--noise-trials", type=int, default=20)
    ap.add_argument("--keep-npz", action="store_true")
    ap.add_argument("--job-timeout", type=float, default=300.0)
    args = ap.parse_args(argv)

    session = nfc.NDIFModelSession(args.model, job_timeout=args.job_timeout)
    run_ndif_multiturn_hysteresis(
        session,
        args.grid,
        args.wb_grid,
        args.out_root / args.tag,
        extract_batch_size=args.extract_batch_size,
        gen_batch_size=args.gen_batch_size,
        max_new_tokens=args.max_new_tokens,
        n_perm=args.n_perm,
        n_rand=args.n_rand,
        noise_trials=args.noise_trials,
        keep_npz=args.keep_npz,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
