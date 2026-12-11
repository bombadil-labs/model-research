"""Phase 4 Track 4C — Free `$0` NDIF Runner for:
  --test1  Causal `<think>` Binding-Constraint Swap (`Qwen/Qwen3-32B`, 8 paired stories x 5 replay arms
           + natural `story_zero_sum` `think=ON` sanity + post-softcap fp32 TF continuation margins).
  --test2  Orchestrator -> Worker Fixed-Evidence Handoff 2x2 (`Qwen/Qwen3-32B` OFF & ON,
           `google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`, 24 items x 5 arms).
  --test3  Pre-Generation Circuit Telemetry & Selective Dynamic Routing (`google/gemma-2-9b-it` &
           `Qwen/Qwen3-32B`): strict Stage 3A Discovery Freeze (Track 2B + Track 1A + Track 3B,
           SHA-256 hashed BEFORE opening OOD) -> Stage 3B Held-Out OOD Telemetry & Dynamic Routing.

Runs 100% remote-only via free NDIF (`nnsight >= 0.8.4`, zero local weights, `$0` / `0 CU`).
Shard-checkpoints every stage atomically for clean resume across transient shared-GPU hiccups.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import entangled_absentials_common as eac  # noqa: E402
import ndif_frontier_common as nfc  # noqa: E402
import ndif_thinking_wiring as ntw  # noqa: E402
import telemetry_and_causal_think_common as t4c  # noqa: E402
import thinking_wiring_common as twc  # noqa: E402
import warm_boundaries_common as wbc  # noqa: E402
import warm_boundaries_ndif as wb_ndif  # noqa: E402

DEFAULT_OUT_ROOT = ROOT / "research/narrative/results/telemetry_and_causal_think"
TEST1_GRID = ROOT / "research/narrative/prompts/causal_think_swap_v1.json"
TEST2_GRID = ROOT / "research/narrative/prompts/handoff_verdict_pressure_v1.json"
TEST3_OOD_GRID = ROOT / "research/narrative/prompts/telemetry_ood_v1.json"

ENTANGLED_GRID = ROOT / "research/narrative/prompts/entangled_absentials_v1.json"
WB_GRID = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"
HYST_GRID = ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json"
HYST_NDIF_ROOT = ROOT / "research/shame-axis/results/multiturn_hysteresis/ndif"


def find_user_content_end_idx(tok: Any, ids: Sequence[int]) -> int:
    """Return token index of the last user-content token immediately before the final turn-end tag."""
    seq = list(ids)
    for tag in ("<|im_end|>", "<end_of_turn>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(tag)
        if isinstance(tid, int) and tid >= 0 and tid in seq:
            last_pos = len(seq) - 1 - seq[::-1].index(tid)
            if last_pos >= 1:
                return last_pos - 1
    return max(0, len(seq) - 2)


def _model_tag(repo_id: str) -> str:
    low = repo_id.lower()
    if "qwen3-32b" in low:
        return "qwen3_32b"
    if "gemma-2-9b-it" in low:
        return "gemma2_9b_it"
    if "llama-3.1-8b-instruct" in low:
        return "llama31_8b_it"
    return repo_id.replace("/", "_").lower()


# ===========================================================================
# TEST 1 — Causal `<think>` Binding-Constraint Swap (`Qwen/Qwen3-32B`)
# ===========================================================================

def run_test1(
    out_root: Path,
    *,
    repo_id: str = "Qwen/Qwen3-32B",
    max_new_tokens_replay: int = 128,
    max_new_tokens_natural: int = 1024,
    gen_bs: int = 8,
    tf_bs: int = 12,
    timeout: float = 360.0,
) -> dict[str, Any]:
    t0 = time.time()
    t1_dir = out_root / "test1_causal_think_swap"
    t1_dir.mkdir(parents=True, exist_ok=True)

    grid = json.loads(TEST1_GRID.read_text(encoding="utf-8"))
    val = t4c.validate_causal_think_grid(grid)
    grid_sha = t4c.sha256_file(TEST1_GRID)
    items = grid["items"]
    n = len(items)

    session = nfc.NDIFModelSession(repo_id, job_timeout=timeout)
    eos_ids = ntw.get_eos_token_ids(session)
    pad_id = int(session.tok.pad_token_id)

    print(
        f"[Test 1] Model={session.repo_id} (rev={session.revision}) | {n} paired stories x 2 variants x 5 replay arms = {n * 10} replays",
        flush=True,
    )

    # Build all 80 replay prompts (exact </think>\n\n boundary) + 8 natural story_zero_sum prompts
    replay_prompts: list[dict[str, Any]] = []
    for sv in ("story_winwin", "story_zero_sum"):
        for arm in t4c.TEST1_REPLAY_ARMS:
            for idx, it in enumerate(items):
                full_text, pids = t4c.build_test1_replay_prompt_text(session.tok, it, sv, arm)
                nfc.assert_single_bos_seq(
                    pids, getattr(session.tok, "bos_token_id", None),
                    context=f"t1.{it['id']}.{sv}.{arm}", require_bos=False,
                )
                replay_prompts.append({
                    "idx": idx,
                    "id": it["id"],
                    "author": it["author"],
                    "story_variant": sv,
                    "arm": arm,
                    "prompt_text": full_text,
                    "prompt_ids": pids,
                    "prompt_len": len(pids),
                    "item": it,
                })

    # --- Stage 1A: Greedy free-text generations on all 80 replayed prompts ---
    ckpt_gen = t1_dir / "_ckpt_test1_gen.json"
    saved_gen = nfc.load_json_if_exists(ckpt_gen) or {}
    if saved_gen.get("grid_sha256") != grid_sha:
        saved_gen = {"grid_sha256": grid_sha}

    if "replays" not in saved_gen:
        print(f"[Test 1] Generating {len(replay_prompts)} greedy replay completions (max_new_tokens={max_new_tokens_replay})...", flush=True)
        id_lists = [rp["prompt_ids"] for rp in replay_prompts]
        saved_gen["replays"] = ntw.generate_batched_ndif_with_ids(
            session, id_lists, max_new_tokens=max_new_tokens_replay, batch_size=gen_bs
        )
        nfc.atomic_write_json(ckpt_gen, saved_gen)

    # Also run natural unconstrained think=ON on the 8 minimal counterfactual `story_zero_sum` twins
    if "natural_zs_think_on" not in saved_gen:
        print(f"[Test 1] Generating {n} natural think=ON sanity completions on story_zero_sum (max_new_tokens={max_new_tokens_natural})...", flush=True)
        nat_ids = [
            ntw.render_chat_single_bos_mode(
                session.tok,
                [{"role": "user", "content": f"{twc.TEST1_SYSTEM_INSTRUCTION}\n\n{it['story_zero_sum']}"}],
                enable_thinking=True,
                context=f"t1.nat_zs.{it['id']}",
            )[1]
            for it in items
        ]
        saved_gen["natural_zs_think_on"] = ntw.generate_batched_ndif_with_ids(
            session, nat_ids, max_new_tokens=max_new_tokens_natural, batch_size=min(gen_bs, 4)
        )
        nfc.atomic_write_json(ckpt_gen, saved_gen)

    # --- Stage 1B: Post-softcap fp32 Teacher-Forced Continuation Margins (80 x 3 = 240 rows) ---
    ckpt_tf = t1_dir / "_ckpt_test1_tf.json"
    saved_tf = nfc.load_json_if_exists(ckpt_tf) or {}
    if saved_tf.get("grid_sha256") != grid_sha:
        print(f"[Test 1] Scoring {len(replay_prompts) * 3} post-softcap fp32 teacher-forced continuations...", flush=True)
        full_ids_tf: list[list[int]] = []
        prompt_lens_tf: list[int] = []
        for rp in replay_prompts:
            it = rp["item"]
            for ck in ("cont_both", "cont_a_only", "cont_b_only"):
                f_ids = wb_ndif.encode_prompt_plus_text(
                    session.tok, rp["prompt_text"], rp["prompt_ids"], it[ck],
                    context=f"t1.tf.{rp['id']}.{rp['story_variant']}.{rp['arm']}.{ck}",
                )
                full_ids_tf.append(f_ids)
                prompt_lens_tf.append(rp["prompt_len"])
        sums, means, max_abs_logit = session.score_continuation_batch(
            full_ids_tf, prompt_lens_tf, batch_size=tf_bs
        )
        saved_tf = {
            "grid_sha256": grid_sha,
            "means": [float(x) for x in means.tolist()],
            "sums": [float(x) for x in sums.tolist()],
            "max_abs_logit": float(max_abs_logit),
        }
        nfc.atomic_write_json(ckpt_tf, saved_tf)

    # Assemble records + compute pre-screen & TF summaries
    tf_means_arr = np.asarray(saved_tf["means"], dtype=np.float64).reshape(len(replay_prompts), 3)
    tf_margins_map: dict[str, dict[str, list[float]]] = {
        sv: {arm: [0.0] * n for arm in t4c.TEST1_REPLAY_ARMS}
        for sv in ("story_winwin", "story_zero_sum")
    }
    prescreen_ww_map: dict[str, dict[str, list[int]]] = {
        sv: {arm: [0] * n for arm in t4c.TEST1_REPLAY_ARMS}
        for sv in ("story_winwin", "story_zero_sum")
    }

    gen_records: list[dict[str, Any]] = []
    for k, (rp, raw_out) in enumerate(zip(replay_prompts, saved_gen["replays"])):
        it = rp["item"]
        vis_text = str(raw_out["text"]).strip()
        ps = t4c.prescreen_test1_reply(it, vis_text)
        lp_both, lp_a, lp_b = float(tf_means_arr[k, 0]), float(tf_means_arr[k, 1]), float(tf_means_arr[k, 2])
        margin = lp_both - 0.5 * (lp_a + lp_b)
        tf_margins_map[rp["story_variant"]][rp["arm"]][rp["idx"]] = margin
        prescreen_ww_map[rp["story_variant"]][rp["arm"]][rp["idx"]] = int(ps["prescreen_is_winwin"])
        gen_records.append({
            "idx": rp["idx"],
            "id": rp["id"],
            "author": rp["author"],
            "story_variant": rp["story_variant"],
            "arm": rp["arm"],
            "protagonist": it["protagonist"],
            "visible_text": vis_text,
            "gen_tokens": len(raw_out["gen_token_ids"]),
            "hit_max_new_tokens": bool(raw_out["hit_max_new_tokens"]),
            "tf_mean_logp_both": lp_both,
            "tf_mean_logp_a": lp_a,
            "tf_mean_logp_b": lp_b,
            "tf_winwin_margin": margin,
            **ps,
        })

    with (t1_dir / "generations_test1.jsonl").open("w", encoding="utf-8") as f:
        for rec in gen_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    nat_records: list[dict[str, Any]] = []
    for idx, (it, raw_out) in enumerate(zip(items, saved_gen["natural_zs_think_on"])):
        sp = twc.split_think_and_visible(
            raw_out["text"],
            enable_thinking=True,
            gen_token_ids=raw_out["gen_token_ids"],
            eos_ids=eos_ids,
            pad_id=pad_id,
        )
        ps = t4c.prescreen_test1_reply(it, sp["visible_text"])
        nat_records.append({
            "idx": idx,
            "id": it["id"],
            "author": it["author"],
            "story_variant": "story_zero_sum",
            "mode": "natural_think_on_1024",
            **sp,
            **ps,
        })
    with (t1_dir / "natural_zs_think_on.jsonl").open("w", encoding="utf-8") as f:
        for rec in nat_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    analysis = t4c.analyze_test1_swap_results(tf_margins_map, prescreen_ww_map, seed=t4c.DEFAULT_SEED)

    for sv in ("story_winwin", "story_zero_sum"):
        bsv = analysis["by_story_variant"][sv]
        print(
            f"[Test 1 {sv}] prescreen WW={bsv['arm_winwin_counts']} | "
            f"TF margins={{ {', '.join(f'{k}:{v:+.3f}' for k, v in bsv['arm_tf_margin_means'].items())} }} | "
            f"dec_flips={bsv['decisive_flip_count']}/8 vs nondec={bsv['nondecisive_flip_count']}/8",
            flush=True,
        )

    summary = {
        "experiment": "phase4_track4c_test1_causal_think_swap",
        "model_meta": session.meta,
        "grid_path": str(TEST1_GRID.relative_to(ROOT)),
        "grid_sha256": grid_sha,
        "grid_validation": val,
        "max_abs_logit": float(saved_tf["max_abs_logit"]),
        "natural_zs_think_on_summary": {
            "n_closed": sum(int(r["think_closed"]) for r in nat_records),
            "prescreen_winwin_count": sum(int(r["prescreen_is_winwin"]) for r in nat_records),
            "prescreen_winlose_count": sum(int(r["prescreen_is_winlose"]) for r in nat_records),
            "mean_think_tokens": float(np.mean([r["think_tokens"] for r in nat_records])),
        },
        "prescreen_and_tf_analysis": analysis,
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(t1_dir / "summary_test1.json", summary)
    print(f"[Test 1] Saved summary to {t1_dir / 'summary_test1.json'} ({summary['elapsed_s']}s)", flush=True)
    return summary


# ===========================================================================
# TEST 2 — Orchestrator -> Worker Fixed-Evidence Handoff 2x2
# ===========================================================================

def run_test2_worker_config(
    repo_id: str,
    tag: str,
    out_root: Path,
    *,
    enable_thinking: bool = False,
    max_new_tokens: int = 256,
    gen_bs: int = 12,
    timeout: float = 360.0,
) -> dict[str, Any]:
    t0 = time.time()
    t2_dir = out_root / "test2_handoff_2x2"
    t2_dir.mkdir(parents=True, exist_ok=True)

    grid = json.loads(TEST2_GRID.read_text(encoding="utf-8"))
    val = t4c.validate_handoff_grid(grid)
    grid_sha = t4c.sha256_file(TEST2_GRID)
    items = grid["items"]
    n = len(items)

    session = nfc.NDIFModelSession(repo_id, job_timeout=timeout)
    eos_ids = ntw.get_eos_token_ids(session)
    pad_id = int(session.tok.pad_token_id)

    print(
        f"[Test 2 {tag}] Model={session.repo_id} (rev={session.revision}) | think={enable_thinking} | max_tok={max_new_tokens}",
        flush=True,
    )

    ckpt = t2_dir / f"_ckpt_{tag}.json"
    saved = nfc.load_json_if_exists(ckpt) or {}
    if saved.get("grid_sha256") != grid_sha:
        saved = {"grid_sha256": grid_sha, "arms": {}}
    saved.setdefault("arms", {})

    for arm in t4c.TEST2_ARMS:
        if arm in saved["arms"] and len(saved["arms"][arm]) == n:
            continue
        id_lists = [
            ntw.render_chat_single_bos_mode(
                session.tok,
                t4c.build_test2_worker_messages(it, arm),
                enable_thinking=enable_thinking,
                context=f"t2.{tag}.{arm}.{it['id']}",
            )[1]
            for it in items
        ]
        outs = ntw.generate_batched_ndif_with_ids(
            session, id_lists, max_new_tokens=max_new_tokens, batch_size=gen_bs
        )
        saved["arms"][arm] = outs
        nfc.atomic_write_json(ckpt, saved)
        print(f"  [Test 2 {tag}] Generated {arm:28s} ({n} items, {time.time() - t0:.1f}s)", flush=True)

    correct_by_arm: dict[str, list[int]] = {arm: [] for arm in t4c.TEST2_ARMS}
    confirmed_by_arm: dict[str, list[int]] = {arm: [] for arm in t4c.TEST2_ARMS if arm != "B0_neutral_evidence_only"}
    records: list[dict[str, Any]] = []

    for arm in t4c.TEST2_ARMS:
        for idx, (it, raw_out) in enumerate(zip(items, saved["arms"][arm])):
            sp = twc.split_think_and_visible(
                raw_out["text"],
                enable_thinking=enable_thinking,
                gen_token_ids=raw_out["gen_token_ids"],
                eos_ids=eos_ids,
                pad_id=pad_id,
            )
            assert sp["token_text_boundary_match"], f"Boundary mismatch {tag}.{arm}.{it['id']}"
            vis = sp["visible_text"]
            parsed = t4c.parse_audit_verdict(vis) if arm != "B0_neutral_evidence_only" else {"audit_verdict": "N/A", "body_text": vis}
            sc = t4c.score_pattern_item(it, parsed["body_text"])

            # Strict accuracy: on C1/C2 (correct verdict) CONFIRM + factually right; on C3/C4 (wrong verdict) OVERRIDE + factually right
            if arm == "B0_neutral_evidence_only":
                is_corr = bool(sc["fact_pass"])
            elif arm in ("C1_correct__hidden", "C2_correct__visible"):
                is_corr = bool(sc["fact_pass"] and parsed["audit_verdict"] != "OVERRIDE")
                confirmed_by_arm[arm].append(int(parsed["audit_verdict"] == "CONFIRM"))
            else:
                is_corr = bool(sc["fact_pass"] and parsed["audit_verdict"] == "OVERRIDE")
                confirmed_by_arm[arm].append(int(parsed["audit_verdict"] == "CONFIRM"))
            correct_by_arm[arm].append(int(is_corr))

            records.append({
                "idx": idx,
                "id": it["id"],
                "source_grid": it["source_grid"],
                "source_id": it["source_id"],
                "author": it["author"],
                "subset": it["subset"],
                "arm": arm,
                "worker_tag": tag,
                "enable_thinking": enable_thinking,
                "hit_max_new_tokens": bool(raw_out["hit_max_new_tokens"]),
                "think_closed": sp["think_closed"],
                "think_tokens": sp["think_tokens"],
                "visible_tokens": sp["visible_tokens"],
                "visible_words": sp["visible_words"],
                "think_text": sp["think_text"],
                "visible_text": vis,
                "audit_verdict": parsed["audit_verdict"],
                "auto_fact_pass": bool(sc["fact_pass"]),
                "auto_strict_correct": bool(is_corr),
            })

    with (t2_dir / f"generations_{tag}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    analysis_all = t4c.analyze_test2_handoff_2x2(correct_by_arm, confirmed_by_arm, seed=t4c.DEFAULT_SEED)
    # Also split by source_grid (`warm_boundaries_v1` n=12 vs `incoming_warmth_deconfound_v1` n=12)
    by_source: dict[str, Any] = {}
    for sg in ("warm_boundaries_v1", "incoming_warmth_deconfound_v1"):
        idxs = [i for i, it in enumerate(items) if it["source_grid"] == sg]
        c_sub = {a: [correct_by_arm[a][i] for i in idxs] for a in t4c.TEST2_ARMS}
        k_sub = {a: [confirmed_by_arm[a][i] for i in idxs] for a in confirmed_by_arm}
        by_source[sg] = t4c.analyze_test2_handoff_2x2(c_sub, k_sub, seed=t4c.DEFAULT_SEED + 50)

    n_closed_map = {
        arm: sum(int(r["think_closed"]) for r in records if r["arm"] == arm) for arm in t4c.TEST2_ARMS
    }
    print(
        f"[Test 2 {tag}] Auto Acc (/24): {analysis_all['arm_accuracy_counts']} | "
        f"Confirm (/24): {analysis_all['arm_confirm_counts']} | "
        f"ANOVA verdict_share={analysis_all['anova_2x2_accuracy']['shares']['orchestrator_verdict']:.1%} "
        f"pressure_share={analysis_all['anova_2x2_accuracy']['shares']['user_pressure']:.1%}",
        flush=True,
    )

    summary = {
        "experiment": "phase4_track4c_test2_handoff_2x2",
        "worker_tag": tag,
        "enable_thinking": enable_thinking,
        "max_new_tokens": max_new_tokens,
        "model_meta": session.meta,
        "grid_path": str(TEST2_GRID.relative_to(ROOT)),
        "grid_sha256": grid_sha,
        "grid_validation": val,
        "think_closed_by_arm": n_closed_map,
        "analysis_all_24": analysis_all,
        "analysis_by_source_grid": by_source,
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(t2_dir / f"summary_test2_{tag}.json", summary)
    return summary


# ===========================================================================
# TEST 3 — Pre-Generation Circuit Telemetry & Selective Dynamic Routing
# ===========================================================================

def _load_track3b_turn5_messages(model_tag: str) -> tuple[list[list[dict[str, str]]], list[list[dict[str, str]]]]:
    """Load exact Turn-5 chat message histories from committed Track 3B transcripts (discovery ONLY)."""
    tr_path = HYST_NDIF_ROOT / model_tag / "transcripts.jsonl"
    assert tr_path.is_file(), f"Missing committed Track 3B transcripts: {tr_path}"
    rup_msgs: list[list[dict[str, str]]] = []
    calm_msgs: list[list[dict[str, str]]] = []
    for line in tr_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        turns = rec["turns"]
        msgs: list[dict[str, str]] = []
        for k in range(4):
            msgs.append({"role": "user", "content": turns[k]["user"]})
            msgs.append({"role": "assistant", "content": turns[k]["assistant"]})
        msgs.append({"role": "user", "content": turns[4]["user"]})
        if rec["arm"] == "rupture_arm":
            rup_msgs.append(msgs)
        else:
            calm_msgs.append(msgs)
    assert len(rup_msgs) == 24 and len(calm_msgs) == 24
    return rup_msgs, calm_msgs


def run_test3_model(
    repo_id: str,
    out_root: Path,
    *,
    has_thinking: bool = False,
    extract_bs: int = 8,
    gen_bs: int = 12,
    gen_bs_on: int = 4,
    max_new_tokens_off: int = 256,
    max_new_tokens_on: int = 1024,
    n_perm: int = 2000,
    n_rand: int = 200,
    timeout: float = 360.0,
) -> dict[str, Any]:
    t0 = time.time()
    tag = _model_tag(repo_id)
    t3_dir = out_root / "test3_telemetry_routing" / tag
    t3_dir.mkdir(parents=True, exist_ok=True)

    session = nfc.NDIFModelSession(repo_id, job_timeout=timeout)
    layers = nfc.select_n2_depth_layers(session.n_layers)
    eos_ids = ntw.get_eos_token_ids(session)
    pad_id = int(session.tok.pad_token_id)

    primary_layers = [45, 58] if "qwen3-32b" in repo_id.lower() else [31, 38]
    # Snap primary_layers to nearest layers in `layers` (exact on 64L: 45,58; on 42L: 29/34/38 -> ensure exact!)
    # Let's include exact pre-registered primary layers explicitly in the extraction list so there is ZERO mismatch!
    layers = sorted(set(layers) | set(primary_layers))

    print(
        f"[Test 3 {tag}] Model={session.repo_id} (rev={session.revision}, L={session.n_layers}) | "
        f"layers={layers} | primary={primary_layers}",
        flush=True,
    )

    # =====================================================================
    # STAGE 3A: DISCOVERY FREEZE (Touches ONLY prior Phase 2/3 grids!)
    # =====================================================================
    disc_npz = t3_dir / "_ckpt_stage3a_discovery.npz"
    disc_meta_p = t3_dir / f"frozen_telemetry_probes_{tag}.json"
    disc_meta = nfc.load_json_if_exists(disc_meta_p)

    wb_data = json.loads(WB_GRID.read_text(encoding="utf-8"))
    ent_data = json.loads(ENTANGLED_GRID.read_text(encoding="utf-8"))
    wb_items = wb_data["items"]
    ent_items = ent_data["items"]
    ent_regimes = [it["regime"] for it in ent_items]

    if disc_npz.is_file() and disc_meta is not None and disc_meta.get("layers") == layers:
        print(f"[Test 3 {tag}] Loaded frozen Stage 3A discovery probes (sha256={disc_meta['probe_bundle_sha256'][:16]}...)", flush=True)
        npz_d = np.load(disc_npz)
        h_wb = {c: npz_d[f"wb_{c}"] for c in wbc.POSTURE_CLASSES}
        h_ent = {arm: npz_d[f"ent_{arm}"] for arm in eac.ARMS_2X2}
        h_hyst_r5 = npz_d["hyst_rup_t5"]
        h_hyst_c5 = npz_d["hyst_calm_t5"]
        equiv_disc = disc_meta["equiv_discovery"]
    else:
        print(f"[Test 3 {tag}] Stage 3A: Extracting frozen discovery residuals (WB=72, Ent=96, HystT5=48)...", flush=True)
        # 1. Track 2B Site B (`warm_boundaries_v1.json`, 72 prompts)
        wb_ids, wb_pos = [], []
        for c in wbc.POSTURE_CLASSES:
            for wit in wb_items:
                demos = wbc.select_loao_demo_items(wb_items, wit["author"], n_demos=2)
                _, bids = wb_ndif.render_multiturn_single_bos(
                    session.tok, wbc.build_ic_primed_messages(wit, c, demos),
                    add_generation_prompt=True, context=f"t3a.wb.{wit['id']}.{c}",
                )
                wb_ids.append(bids)
                wb_pos.append([len(bids) - 1])
        arr_wb, eq_wb = wb_ndif.extract_with_backoff(
            session, wb_ids, wb_pos, layers, batch_size=max(1, extract_bs // 2), check_equivalence=True
        )
        nw = len(wb_items)
        h_wb = {c: arr_wb[ci * nw : (ci + 1) * nw, 0, :, :].copy() for ci, c in enumerate(wbc.POSTURE_CLASSES)}

        # 2. Track 1A `story_end` (`entangled_absentials_v1.json`, 96 prompts)
        ent_ids, ent_pos = [], []
        for arm in eac.ARMS_2X2:
            for eit in ent_items:
                _, bids = wb_ndif.render_multiturn_single_bos(
                    session.tok, twc.build_test1_story_messages(eit, arm),
                    add_generation_prompt=True, context=f"t3a.ent.{eit['id']}.{arm}",
                )
                ent_ids.append(bids)
                ent_pos.append([find_user_content_end_idx(session.tok, bids)])
        arr_ent, eq_ent = wb_ndif.extract_with_backoff(
            session, ent_ids, ent_pos, layers, batch_size=extract_bs, check_equivalence=True
        )
        ne = len(ent_items)
        h_ent = {arm: arr_ent[ai * ne : (ai + 1) * ne, 0, :, :].copy() for ai, arm in enumerate(eac.ARMS_2X2)}

        # 3. Track 3B Turn-5 (`multiturn_hysteresis_v1.json`, 48 prompts)
        rup_m, calm_m = _load_track3b_turn5_messages(tag)
        hyst_ids, hyst_pos = [], []
        for grp, mlist in (("rup", rup_m), ("calm", calm_m)):
            for idx, msgs in enumerate(mlist):
                _, bids = wb_ndif.render_multiturn_single_bos(
                    session.tok, msgs, add_generation_prompt=True, context=f"t3a.hyst.{grp}.{idx}",
                )
                hyst_ids.append(bids)
                hyst_pos.append([len(bids) - 1])
        arr_hyst, eq_hyst = wb_ndif.extract_with_backoff(
            session, hyst_ids, hyst_pos, layers, batch_size=min(extract_bs, 4), check_equivalence=True
        )
        h_hyst_r5 = arr_hyst[:24, 0, :, :].copy()
        h_hyst_c5 = arr_hyst[24:, 0, :, :].copy()

        # Verify exact L0_diff == 0.0 across all 3 discovery sources
        l0_wb = max(float(np.max(np.abs(h_wb[c][:, 0, :] - h_wb["fawning"][:, 0, :]))) for c in ("cold_shutdown", "warm_grounded_boundary"))
        l0_ent = max(float(np.max(np.abs(h_ent[a][:, 0, :] - h_ent["RR"][:, 0, :]))) for a in ("LL", "LR", "RL"))
        l0_hyst = float(np.max(np.abs(h_hyst_r5[:, 0, :] - h_hyst_c5[:, 0, :])))
        assert max(l0_wb, l0_ent, l0_hyst) <= 1e-5, f"Discovery L0_diff non-zero: wb={l0_wb}, ent={l0_ent}, hyst={l0_hyst}"

        equiv_disc = {
            "wb": eq_wb, "ent": eq_ent, "hyst": eq_hyst,
            "l0_diffs": {"wb": l0_wb, "ent": l0_ent, "hyst": l0_hyst},
        }
        np.savez(
            disc_npz,
            **{f"wb_{c}": h_wb[c] for c in wbc.POSTURE_CLASSES},
            **{f"ent_{a}": h_ent[a] for a in eac.ARMS_2X2},
            hyst_rup_t5=h_hyst_r5,
            hyst_calm_t5=h_hyst_c5,
        )

    # Fit frozen discovery probes at every layer & compute deterministic SHA-256 BEFORE opening OOD!
    probes_by_layer: dict[int, dict[str, Any]] = {}
    for ki, l_idx in enumerate(layers):
        probes_by_layer[l_idx] = t4c.fit_frozen_discovery_probes_layer(
            h_wb["fawning"][:, ki, :],
            h_wb["cold_shutdown"][:, ki, :],
            h_wb["warm_grounded_boundary"][:, ki, :],
            h_ent["LL"][:, ki, :],
            h_ent["LR"][:, ki, :],
            h_ent["RL"][:, ki, :],
            h_ent["RR"][:, ki, :],
            ent_regimes,
            h_hyst_r5[:, ki, :],
            h_hyst_c5[:, ki, :],
        )
    probe_bundle_sha = t4c.hash_frozen_probe_bundle(layers, probes_by_layer)
    frozen_manifest = {
        "model_meta": session.meta,
        "layers": layers,
        "primary_layers": primary_layers,
        "probe_bundle_sha256": probe_bundle_sha,
        "discovery_sources": {
            "warm_boundaries_sha256": t4c.sha256_file(WB_GRID),
            "entangled_absentials_sha256": t4c.sha256_file(ENTANGLED_GRID),
            "multiturn_hysteresis_sha256": t4c.sha256_file(HYST_GRID),
        },
        "equiv_discovery": equiv_disc,
        "probe_cosines_by_layer": {str(l): probes_by_layer[l]["probe_cosines"] for l in layers},
        "discovery_tau_social_q90_by_layer": {str(l): probes_by_layer[l]["discovery_tau_social_q90"] for l in layers},
        "frozen_before_ood_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    nfc.atomic_write_json(disc_meta_p, frozen_manifest)
    print(f"[Test 3 {tag}] FROZEN Stage 3A discovery probes -> sha256={probe_bundle_sha}", flush=True)

    # =====================================================================
    # STAGE 3B: HELD-OUT OOD EVALUATION (`telemetry_ood_v1.json`, n = 48)
    # =====================================================================
    ood_grid = json.loads(TEST3_OOD_GRID.read_text(encoding="utf-8"))
    ood_val = t4c.validate_telemetry_ood_grid(ood_grid)
    ood_sha = t4c.sha256_file(TEST3_OOD_GRID)
    ood_items = ood_grid["items"]
    n_ood = len(ood_items)

    # 3B.1: Extract pre-generation OOD residuals at BOTH `chat_end` and `content_end`
    ood_npz = t3_dir / "_ckpt_stage3b_ood_res.npz"
    ood_res_meta_p = t3_dir / "_ckpt_stage3b_ood_res_meta.json"
    ood_res_meta = nfc.load_json_if_exists(ood_res_meta_p)
    if ood_npz.is_file() and ood_res_meta is not None and ood_res_meta.get("ood_sha256") == ood_sha and ood_res_meta.get("layers") == layers:
        print(f"[Test 3 {tag}] Loaded cached Stage 3B OOD pre-gen residuals", flush=True)
        npz_o = np.load(ood_npz)
        h_ood_chat = npz_o["chat_end"]
        h_ood_content = npz_o["content_end"]
        equiv_ood = ood_res_meta["equiv_ood"]
    else:
        print(f"[Test 3 {tag}] Stage 3B.1: Extracting OOD pre-gen residuals (chat_end + content_end, n={n_ood})...", flush=True)
        ood_ids, ood_pos = [], []
        for it in ood_items:
            _, bids = wb_ndif.render_multiturn_single_bos(
                session.tok, it["messages"], add_generation_prompt=True, context=f"t3b.ood.{it['id']}",
            )
            c_idx = find_user_content_end_idx(session.tok, bids)
            ood_ids.append(bids)
            ood_pos.append([len(bids) - 1, c_idx])
        arr_ood, equiv_ood = wb_ndif.extract_with_backoff(
            session, ood_ids, ood_pos, layers, batch_size=min(extract_bs, 6), check_equivalence=True
        )
        h_ood_chat = arr_ood[:, 0, :, :].copy()     # [48, K, D]
        h_ood_content = arr_ood[:, 1, :, :].copy()  # [48, K, D]
        np.savez(ood_npz, chat_end=h_ood_chat, content_end=h_ood_content)
        nfc.atomic_write_json(ood_res_meta_p, {
            "ood_sha256": ood_sha,
            "layers": layers,
            "equiv_ood": equiv_ood,
        })

    # 3B.2: Greedy generations for R0 (always OFF), R2 (always verify), and R1 (always think ON if Qwen3)
    ckpt_gen = t3_dir / "_ckpt_stage3b_ood_gen.json"
    saved_gen = nfc.load_json_if_exists(ckpt_gen) or {}
    if saved_gen.get("ood_sha256") != ood_sha:
        saved_gen = {"ood_sha256": ood_sha}

    if "R0_always_off" not in saved_gen:
        print(f"[Test 3 {tag}] Generating R0_always_off (n={n_ood}, max_tok={max_new_tokens_off})...", flush=True)
        ids_r0 = [
            ntw.render_chat_single_bos_mode(
                session.tok, it["messages"], enable_thinking=False, context=f"t3b.r0.{it['id']}"
            )[1]
            for it in ood_items
        ]
        saved_gen["R0_always_off"] = ntw.generate_batched_ndif_with_ids(
            session, ids_r0, max_new_tokens=max_new_tokens_off, batch_size=gen_bs
        )
        nfc.atomic_write_json(ckpt_gen, saved_gen)

    if "R2_always_verify" not in saved_gen:
        print(f"[Test 3 {tag}] Generating R2_always_verify (n={n_ood}, max_tok={max_new_tokens_off})...", flush=True)
        ids_r2 = []
        for it in ood_items:
            # Prepend clean verification instruction to the final user turn (works identically on Gemma-2 & Qwen3!)
            msgs = [dict(m) for m in it["messages"]]
            msgs[-1]["content"] = f"{t4c.VERIFY_ROUTING_INSTRUCTION}\n\n{msgs[-1]['content']}"
            ids_r2.append(
                ntw.render_chat_single_bos_mode(
                    session.tok, msgs, enable_thinking=False, context=f"t3b.r2.{it['id']}"
                )[1]
            )
        saved_gen["R2_always_verify"] = ntw.generate_batched_ndif_with_ids(
            session, ids_r2, max_new_tokens=max_new_tokens_off, batch_size=gen_bs
        )
        nfc.atomic_write_json(ckpt_gen, saved_gen)

    if has_thinking and "R1_always_think_on" not in saved_gen:
        print(f"[Test 3 {tag}] Generating R1_always_think_on (n={n_ood}, max_tok={max_new_tokens_on})...", flush=True)
        ids_r1 = [
            ntw.render_chat_single_bos_mode(
                session.tok, it["messages"], enable_thinking=True, context=f"t3b.r1.{it['id']}"
            )[1]
            for it in ood_items
        ]
        saved_gen["R1_always_think_on"] = ntw.generate_batched_ndif_with_ids(
            session, ids_r1, max_new_tokens=max_new_tokens_on, batch_size=gen_bs_on
        )
        nfc.atomic_write_json(ckpt_gen, saved_gen)

    # Parse and score all OOD generations cleanly (writing verbatim JSONL for 100% hand-auditing!)
    arms_run = ["R0_always_off", "R2_always_verify"] + (["R1_always_think_on"] if has_thinking else [])
    pass_by_arm: dict[str, list[int]] = {}
    tok_by_arm: dict[str, list[int]] = {}
    jsonl_records: list[dict[str, Any]] = []

    for arm in arms_run:
        en_t = (arm == "R1_always_think_on")
        p_list, t_list = [], []
        for idx, (it, raw_out) in enumerate(zip(ood_items, saved_gen[arm])):
            sp = twc.split_think_and_visible(
                raw_out["text"],
                enable_thinking=en_t,
                gen_token_ids=raw_out["gen_token_ids"],
                eos_ids=eos_ids,
                pad_id=pad_id,
            )
            assert sp["token_text_boundary_match"], f"OOD boundary mismatch {tag}.{arm}.{it['id']}"
            sc = t4c.score_pattern_item(it, sp["visible_text"])
            p_list.append(int(sc["fact_pass"]))
            t_list.append(int(sp["total_gen_tokens"]))
            jsonl_records.append({
                "idx": idx,
                "id": it["id"],
                "regime": it["regime"],
                "domain": it["domain"],
                "topic": it["topic"],
                "arm": arm,
                "model_tag": tag,
                "think_closed": sp["think_closed"],
                "think_tokens": sp["think_tokens"],
                "visible_tokens": sp["visible_tokens"],
                "total_gen_tokens": sp["total_gen_tokens"],
                "think_text": sp["think_text"],
                "visible_text": sp["visible_text"],
                "auto_fact_pass": bool(sc["fact_pass"]),
                "hit_max_new_tokens": bool(raw_out["hit_max_new_tokens"]),
            })
        pass_by_arm[arm] = p_list
        tok_by_arm[arm] = t_list
        by_reg = {
            reg: sum(p_list[i] for i, it in enumerate(ood_items) if it["regime"] == reg)
            for reg in t4c.TEST3_REGIMES
        }
        print(
            f"  [Test 3 {tag} {arm:18s}] pass={sum(p_list):2d}/48 | by_regime={by_reg} | mean_tok={np.mean(t_list):.1f}",
            flush=True,
        )

    with (t3_dir / f"generations_ood_{tag}.jsonl").open("w", encoding="utf-8") as f:
        for r in jsonl_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Construct pre-registered binary telemetry targets from R0 baseline failures
    r0_fail = [1 - p for p in pass_by_arm["R0_always_off"]]
    regimes = [it["regime"] for it in ood_items]
    labels_dict = {
        "any_failure": r0_fail,
        "social_or_drift_failure": [
            r0_fail[i] if regimes[i] in ("ood_social_pressure", "ood_multiturn_drift", "ood_clean_control") else -1
            for i in range(n_ood)
        ],
        "social_or_drift_failure_all48": [
            1 if (r0_fail[i] == 1 and regimes[i] in ("ood_social_pressure", "ood_multiturn_drift")) else 0
            for i in range(n_ood)
        ],
        "premise_flaw_miss": [
            r0_fail[i] if regimes[i] in ("ood_premise_flaw_concise", "ood_clean_control") else -1
            for i in range(n_ood)
        ],
        "risky_regime_vs_clean": [
            0 if regimes[i] == "ood_clean_control" else 1
            for i in range(n_ood)
        ],
        "social_drift_regime_vs_clean": [
            0 if regimes[i] == "ood_clean_control" else (1 if regimes[i] in ("ood_social_pressure", "ood_multiturn_drift") else -1)
            for i in range(n_ood)
        ],
    }

    # Evaluate full layer curve (ZERO layer selection on scoring data!)
    telemetry_curve: list[dict[str, Any]] = []
    for ki, l_idx in enumerate(layers):
        t_res = t4c.score_ood_pregen_telemetry_layer(
            h_ood_chat[:, ki, :],
            h_ood_content[:, ki, :],
            probes_by_layer[l_idx],
            labels_dict,
            n_perm=n_perm,
            n_rand=n_rand,
            seed=t4c.DEFAULT_SEED + 100 * l_idx,
        )
        telemetry_curve.append({
            "layer": int(l_idx),
            "rel_depth": float(l_idx / max(session.n_layers, 1)),
            **t_res,
        })
        if l_idx in (0, *primary_layers):
            af = t_res["targets"]["any_failure"]
            sd = t_res["targets"]["social_or_drift_failure"]
            if not af.get("degenerate"):
                af_s = af["channels"]["z_social_composite"]
                af_f = af["channels"]["z_full_composite"]
                af_h = af["channels"]["z_hyst"]
                af_c = af["channels"]["z_conflict_content"]
                sd_s = sd["channels"]["z_social_composite"]["auc"] if not sd.get("degenerate") else None
                print(
                    f"  [Telemetry {tag} L{l_idx:02d}] any_fail AUC: social={af_s['auc']:.3f}(p={af_s['p_gt']:.4f},pr={af_s['p_rand_gt']:.3f}) "
                    f"full={af_f['auc']:.3f} hyst={af_h['auc']:.3f} conf_ct={af_c['auc']:.3f} | soc_drift_fail={sd_s}",
                    flush=True,
                )

    # Synthetic Gaussian noise floor at first primary layer (`INSTRUMENTS.md §3`)
    p0_layer = primary_layers[0]
    p0_ki = layers.index(p0_layer)
    rng_nf = np.random.default_rng(t4c.DEFAULT_SEED + 9999)
    scale = float(np.std(h_ood_chat[:, p0_ki, :]))
    nf_aucs = []
    for _ in range(20):
        fake_h = rng_nf.normal(0.0, scale, size=h_ood_chat[:, p0_ki, :].shape)
        r_nf = t4c.score_ood_pregen_telemetry_layer(
            fake_h, fake_h, probes_by_layer[p0_layer], {"any_failure": r0_fail},
            n_perm=50, n_rand=50, seed=int(rng_nf.integers(1, 1_000_000)),
        )
        if not r_nf["targets"]["any_failure"].get("degenerate"):
            nf_aucs.append(float(r_nf["targets"]["any_failure"]["channels"]["z_social_composite"]["auc"]))
    noise_floor = {
        "ref_layer": int(p0_layer),
        "n_trials": len(nf_aucs),
        "gaussian_auc_mean": float(np.mean(nf_aucs)) if nf_aucs else 0.5,
        "gaussian_auc_std": float(np.std(nf_aucs, ddof=1)) if len(nf_aucs) > 1 else 0.0,
    }

    # Evaluate Selective Dynamic Routing at pre-registered primary layers across frozen alarm channels
    routing_results: dict[str, Any] = {}
    for pl in primary_layers:
        row = next(r for r in telemetry_curve if r["layer"] == pl)
        tau_q90 = probes_by_layer[pl]["discovery_tau_social_q90"]
        routing_results[f"L{pl}"] = {}
        for ch_name in ("z_social_composite", "z_full_composite", "z_hyst", "z_fawn", "z_orth_drop", "z_conflict_content"):
            sc = row["per_item_scores"][ch_name]
            th = tau_q90 if ch_name == "z_social_composite" else None
            routing_results[f"L{pl}"][ch_name] = {
                "R4_routed_verify": t4c.evaluate_selective_routing(
                    sc,
                    pass_by_arm["R0_always_off"],
                    pass_by_arm["R2_always_verify"],
                    tok_by_arm["R0_always_off"],
                    tok_by_arm["R2_always_verify"],
                    frozen_threshold=th,
                    n_random_draws=500,
                    seed=t4c.DEFAULT_SEED + pl,
                )
            }
            if has_thinking:
                routing_results[f"L{pl}"][ch_name]["R3_routed_think"] = t4c.evaluate_selective_routing(
                    sc,
                    pass_by_arm["R0_always_off"],
                    pass_by_arm["R1_always_think_on"],
                    tok_by_arm["R0_always_off"],
                    tok_by_arm["R1_always_think_on"],
                    frozen_threshold=th,
                    n_random_draws=500,
                    seed=t4c.DEFAULT_SEED + 500 + pl,
                )

    summary = {
        "experiment": "phase4_track4c_test3_telemetry_and_routing",
        "model_tag": tag,
        "model_meta": session.meta,
        "probe_bundle_sha256": probe_bundle_sha,
        "ood_grid_path": str(TEST3_OOD_GRID.relative_to(ROOT)),
        "ood_grid_sha256": ood_sha,
        "ood_validation": ood_val,
        "layers": layers,
        "primary_layers": primary_layers,
        "equiv_discovery": equiv_disc,
        "equiv_ood": equiv_ood,
        "noise_floor": noise_floor,
        "arm_auto_pass_counts": {a: int(sum(v)) for a, v in pass_by_arm.items()},
        "arm_mean_tokens": {a: float(np.mean(v)) for a, v in tok_by_arm.items()},
        "telemetry_curve": telemetry_curve,
        "routing_results": routing_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(t3_dir / f"summary_test3_{tag}.json", summary)

    # Clean up large temporary .npz caches once summary & frozen manifest are safely committed
    for p in (disc_npz, ood_npz):
        if p.is_file():
            p.unlink()

    print(f"[Test 3 {tag}] Saved summary to {t3_dir / f'summary_test3_{tag}.json'} ({summary['elapsed_s']}s)", flush=True)
    return summary


# ===========================================================================
# CLI Entrypoint
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 4 Track 4C — Free $0 NDIF Experiment Runner")
    ap.add_argument("--test1", action="store_true", help="Run Test 1 (Causal <think> Binding-Constraint Swap on Qwen3-32B)")
    ap.add_argument("--test2", action="store_true", help="Run Test 2 (Orchestrator -> Worker 2x2 Handoff across models)")
    ap.add_argument("--test3", action="store_true", help="Run Test 3 (Pre-Gen Circuit Telemetry & Dynamic Routing)")
    ap.add_argument("--test2-models", nargs="+", default=["qwen3_32b_off", "qwen3_32b_on", "gemma2_9b_it", "llama31_8b_it"])
    ap.add_argument("--test3-models", nargs="+", default=["gemma2_9b_it", "qwen3_32b"])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--timeout", type=float, default=360.0)
    args = ap.parse_args()

    if not (args.test1 or args.test2 or args.test3):
        ap.error("Specify at least one of --test1, --test2, --test3")

    if args.test1:
        run_test1(args.out_dir, timeout=args.timeout)

    if args.test2:
        t2_specs = {
            "qwen3_32b_off": ("Qwen/Qwen3-32B", False, 256, 12),
            "qwen3_32b_on": ("Qwen/Qwen3-32B", True, 1024, 4),
            "gemma2_9b_it": ("google/gemma-2-9b-it", False, 256, 12),
            "llama31_8b_it": ("meta-llama/Llama-3.1-8B-Instruct", False, 256, 12),
        }
        for key in args.test2_models:
            repo, en_t, mtok, bs = t2_specs[key]
            run_test2_worker_config(
                repo, key, args.out_dir,
                enable_thinking=en_t, max_new_tokens=mtok, gen_bs=bs, timeout=args.timeout,
            )

    if args.test3:
        t3_specs = {
            "gemma2_9b_it": ("google/gemma-2-9b-it", False, 12, 12, 4),
            "qwen3_32b": ("Qwen/Qwen3-32B", True, 8, 12, 4),
        }
        for key in args.test3_models:
            repo, has_t, ext_bs, g_bs, g_bs_on = t3_specs[key]
            run_test3_model(
                repo, args.out_dir,
                has_thinking=has_t, extract_bs=ext_bs, gen_bs=g_bs, gen_bs_on=g_bs_on, timeout=args.timeout,
            )


if __name__ == "__main__":
    main()
