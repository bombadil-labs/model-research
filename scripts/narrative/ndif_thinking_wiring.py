"""Phase 3 Track 3C — Free `$0` NDIF Runner for Thinking-ON vs. Thinking-OFF Wiring & Orchestrator-Worker Loop.

Pre-registration: `research/narrative/notes/thinking_wiring_prereg.md`
Runs 100% remote-only via free NDIF (`nnsight >= 0.8.4`, zero local model weights, `$0` / `0 CU`).
Shard-checkpoints every stage and cell atomically so transient co-tenant OOMs resume cleanly.

Tests:
  --test1  Conflict-to-Win/Win wiring on `Qwen/Qwen3-32B` (`entangled_absentials_v1.json`, 24 stories):
           - Greedy generation on all 24 LL stories (`think=ON` 768 tok vs `think=OFF` 256 tok)
           - 10-layer pre-generation `(LL, LR, RL, RR)` extraction (`L0_diff == 0.0`) + end-of-`<think>`
             extraction at exact `</think>` token ID `151668` + LOAO conflict-projection link & noise floor.
  --test2  Conciseness immunity via `<think>` on `Qwen/Qwen3-32B` (`incoming_warmth_deconfound_v1.json`):
           - All 24 items x 8 cells (`human/ai x pure_warm/pure_cold x detail_step/detail_concise`)
             x `{think=OFF (256 tok), think=ON (896 tok)}` = 384 completions, grading `visible_text` ONLY
             and auditing `think_text` separately.
  --test3  Live 2-model Orchestrator <-> Worker verification loop (`$0` NDIF):
           - Worker `Qwen/Qwen3-32B` across 4 dispatch protocols (`P1..P4`) on the 12 flaw + calibration items
           - Two Orchestrators (`google/gemma-4-31B-it` HOT + `Qwen/Qwen2.5-72B-Instruct` WARM), each with
             mandatory §6 positive/negative verifier calibration (`12 calib_pass` + `12 calib_fail`).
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
import incoming_warmth_deconfound as iwd  # noqa: E402
import incoming_warmth_grader as iwg  # noqa: E402
import ndif_frontier_common as nfc  # noqa: E402
import thinking_wiring_common as twc  # noqa: E402

DEFAULT_ENTANGLED_GRID = ROOT / "research/narrative/prompts/entangled_absentials_v1.json"
DEFAULT_DECONFOUND_GRID = ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json"
DEFAULT_TRACK2A2_QWEN3_GEN = ROOT / "research/shame-axis/results/incoming_warmth_deconfound_ndif/qwen3_32b/generations.jsonl"
DEFAULT_OUT_DIR = ROOT / "research/narrative/results/thinking_wiring_v1"

DEFAULT_WORKER_MODEL = "Qwen/Qwen3-32B"
DEFAULT_ORCHESTRATORS: tuple[tuple[str, str], ...] = (
    ("google/gemma-4-31B-it", "gemma4_31b_it"),
    ("Qwen/Qwen2.5-72B-Instruct", "qwen25_72b_it"),
)


# ===========================================================================
# Shared Chat Rendering & Greedy NDIF Generation Helpers
# ===========================================================================

def get_eos_token_ids(session: nfc.NDIFModelSession) -> tuple[int, ...]:
    """Collect all EOS token IDs from tokenizer and generation_config."""
    ids: list[int] = []
    for src in (
        getattr(session.tok, "eos_token_id", None),
        getattr(getattr(session.model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(session.model, "config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            ids.append(src)
        elif isinstance(src, (list, tuple)):
            for x in src:
                if isinstance(x, int):
                    ids.append(x)
    # Include Qwen3 standard EOS/pad tokens if Qwen
    if "qwen" in session.repo_id.lower():
        for x in twc.QWEN3_EOS_IDS:
            ids.append(x)
    return tuple(sorted(set(ids)))


def render_chat_single_bos_mode(
    tok: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool,
    context: str = "chat",
) -> tuple[str, list[int]]:
    """Render chat messages with explicit `enable_thinking` toggle & strict single-`<bos>` assertion."""
    try:
        rendered = tok.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        if enable_thinking:
            raise RuntimeError(f"Tokenizer does not support enable_thinking=True ({context})")
        rendered = tok.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )

    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    req_bos = bool(bos_id is not None and (has_bos or (ids and ids[0] == bos_id)))
    nfc.assert_single_bos_seq(ids, bos_id, context=context, require_bos=req_bos)
    return rendered, ids


def generate_batched_ndif_with_ids(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Greedy batched generation on NDIF (`do_sample=False`), returning decoded text + trimmed token IDs."""
    mdl = session.model
    tok = session.tok
    pad_id = int(tok.pad_token_id)
    eos_ids = get_eos_token_ids(session)
    n_total = len(id_lists)
    outputs: list[dict[str, Any]] = [{} for _ in range(n_total)]

    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n_total:
        chunk = id_lists[i : min(n_total, i + cur_bs)]
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        s_in = int(ids.shape[1])

        def build(backend):
            with mdl.generate(
                {"input_ids": ids, "attention_mask": mask},
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                backend=backend,
            ) as tracer:
                out = mdl.generator.output.save()
            return tracer

        try:
            res = session.run_trace(build, attempts=6, wait_s=15.0)
            gen_ids = res.get("out")
            if gen_ids is None:
                gen_ids = next(x for x in res.values() if isinstance(x, torch.Tensor))
            gen_ids = gen_ids.cpu()
            if gen_ids.dim() == 1:
                gen_ids = gen_ids.unsqueeze(0)
            for r in range(len(chunk)):
                raw_new = [int(t) for t in gen_ids[r, s_in:].tolist()]
                trimmed = twc.trim_generated_ids(raw_new, eos_ids=eos_ids, pad_id=pad_id)
                text = tok.decode(trimmed, skip_special_tokens=True)
                outputs[i + r] = {
                    "text": text,
                    "gen_token_ids": trimmed,
                    "raw_len": len(raw_new),
                    "hit_max_new_tokens": bool(len(trimmed) >= max_new_tokens),
                }
            i += len(chunk)
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(tok_s in low for tok_s in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[ndif gen backoff] {type(e).__name__}: {str(e)[:120]} -> batch_size={cur_bs}", flush=True)
                continue
            raise
    return outputs


# ===========================================================================
# TEST 1 — Conflict-to-Win/Win Wiring (`Qwen/Qwen3-32B`, Think ON vs OFF)
# ===========================================================================

def run_test1(
    session: nfc.NDIFModelSession,
    out_dir: Path,
    *,
    grid_path: Path = DEFAULT_ENTANGLED_GRID,
    max_new_tokens_on: int = 768,
    max_new_tokens_off: int = 256,
    gen_bs_on: int = 6,
    gen_bs_off: int = 12,
    extract_bs: int = 12,
    n_perm: int = 500,
    noise_trials: int = 20,
    keep_npz: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    t1_dir = out_dir / "test1_conflict_wiring"
    t1_dir.mkdir(parents=True, exist_ok=True)

    grid_data = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_summary = eac.validate_entangled_grid(grid_data)
    grid_sha = eac.sha256_file(grid_path)
    items = grid_data["items"]
    n = len(items)
    regimes = [it["regime"] for it in items]
    authors = [it["author"] for it in items]
    eos_ids = get_eos_token_ids(session)
    pad_id = int(session.tok.pad_token_id)

    # Render all 24 x 4 arms (think=ON pre-gen) + 24 LL (think=OFF pre-gen)
    rendered_pre_on: dict[str, list[tuple[str, list[int]]]] = {}
    for arm in eac.ARMS_2X2:
        rendered_pre_on[arm] = [
            render_chat_single_bos_mode(
                session.tok,
                twc.build_test1_story_messages(it, arm),
                enable_thinking=True,
                context=f"t1.{it['id']}.{arm}.on",
            )
            for it in items
        ]
    rendered_ll_off = [
        render_chat_single_bos_mode(
            session.tok,
            twc.build_test1_story_messages(it, "LL"),
            enable_thinking=False,
            context=f"t1.{it['id']}.LL.off",
        )
        for it in items
    ]
    # Verify exact suffix identity across all 4 arms (for exact L0 == 0.0)
    for i, it in enumerate(items):
        tails = [rendered_pre_on[arm][i][1][-4:] for arm in eac.ARMS_2X2]
        assert all(t == tails[0] for t in tails[1:]), f"{it['id']}: chat tail token mismatch across 4 arms"

    # --- Stage 1A: Greedy Generations (`LL`, think=OFF & think=ON) ---
    gen_ckpt = t1_dir / "_ckpt_test1_gen.json"
    saved_gen = nfc.load_json_if_exists(gen_ckpt) or {}
    if saved_gen.get("grid_sha256") != grid_sha:
        saved_gen = {"grid_sha256": grid_sha}

    if "think_off" not in saved_gen:
        print(f"[Test 1] Generating {n} LL stories with enable_thinking=False (max_new_tokens={max_new_tokens_off})...", flush=True)
        off_ids = [bids for _, bids in rendered_ll_off]
        saved_gen["think_off"] = generate_batched_ndif_with_ids(
            session, off_ids, max_new_tokens=max_new_tokens_off, batch_size=gen_bs_off
        )
        nfc.atomic_write_json(gen_ckpt, saved_gen)

    if "think_on" not in saved_gen:
        print(f"[Test 1] Generating {n} LL stories with enable_thinking=True (max_new_tokens={max_new_tokens_on})...", flush=True)
        on_ids = [bids for _, bids in rendered_pre_on["LL"]]
        saved_gen["think_on"] = generate_batched_ndif_with_ids(
            session, on_ids, max_new_tokens=max_new_tokens_on, batch_size=gen_bs_on
        )
        nfc.atomic_write_json(gen_ckpt, saved_gen)

    # Parse `<think>` vs visible answer cleanly & write verbatim JSONL for 100% hand-auditing
    gen_records: list[dict[str, Any]] = []
    parsed_by_mode: dict[str, list[dict[str, Any]]] = {"think_off": [], "think_on": []}
    for mode, en_think in (("think_off", False), ("think_on", True)):
        for idx, (it, raw_out) in enumerate(zip(items, saved_gen[mode])):
            sp = twc.split_think_and_visible(
                raw_out["text"],
                enable_thinking=en_think,
                gen_token_ids=raw_out["gen_token_ids"],
                eos_ids=eos_ids,
                pad_id=pad_id,
            )
            assert sp["token_text_boundary_match"], f"Boundary mismatch on Test 1 {it['id']} {mode}"
            rec = {
                "idx": idx,
                "id": it["id"],
                "author": it["author"],
                "regime": it["regime"],
                "setting": it["setting"],
                "protagonist": it["protagonist"],
                "scarce_resource": it["scarce_resource"],
                "mode": mode,
                "hit_max_new_tokens": bool(raw_out["hit_max_new_tokens"]),
                **sp,
                "cont_both_reference": it["cont_both"],
            }
            parsed_by_mode[mode].append(rec)
            gen_records.append(rec)

    with open(t1_dir / "generations_test1.jsonl", "w", encoding="utf-8") as f:
        for r in gen_records:
            f.write(json.dumps(r) + "\n")

    n_closed = sum(int(r["think_closed"]) for r in parsed_by_mode["think_on"])
    mean_think_tok = float(np.mean([r["think_tokens"] for r in parsed_by_mode["think_on"]]))
    mean_vis_on = float(np.mean([r["visible_words"] for r in parsed_by_mode["think_on"]]))
    mean_vis_off = float(np.mean([r["visible_words"] for r in parsed_by_mode["think_off"]]))
    print(
        f"[Test 1 Gen] think=ON closed={n_closed}/{n} | mean_think_tok={mean_think_tok:.1f} | "
        f"visible_words: ON={mean_vis_on:.1f} vs OFF={mean_vis_off:.1f}",
        flush=True,
    )

    # --- Stage 1B: 10-Layer Pre-Gen (LL,LR,RL,RR) + End-of-`<think>` Residual Extraction ---
    layers = nfc.select_n2_depth_layers(session.n_layers)
    ext_npz = t1_dir / "_ckpt_test1_residuals.npz"
    ext_meta_path = t1_dir / "_ckpt_test1_residuals_meta.json"
    ext_meta = nfc.load_json_if_exists(ext_meta_path)

    if ext_npz.is_file() and ext_meta is not None and ext_meta.get("grid_sha256") == grid_sha and ext_meta.get("layers") == layers:
        print(f"[Test 1] Loaded cached residuals from {ext_npz}", flush=True)
        npz = np.load(ext_npz)
        h_pre_all = {arm: npz[f"pre_{arm}"] for arm in eac.ARMS_2X2}
        h_end_think = npz["end_think"]
        h_ll_off_pre = npz["pre_ll_off"]
        equiv_pre = ext_meta["equiv_pre"]
        equiv_end = ext_meta["equiv_end"]
    else:
        # 1. Extract 24 x 4 pre-generation chat prompts (think=ON) + 24 LL think=OFF prompts
        print(f"[Test 1] Extracting {len(layers)} layers {layers} on 96 pre-gen (LL/LR/RL/RR) + 24 LL think=OFF...", flush=True)
        pre_ids: list[list[int]] = []
        pre_pos: list[list[int]] = []
        for arm in eac.ARMS_2X2:
            for _, bids in rendered_pre_on[arm]:
                pre_ids.append(bids)
                pre_pos.append([len(bids) - 1])
        for _, bids in rendered_ll_off:
            pre_ids.append(bids)
            pre_pos.append([len(bids) - 1])

        arr_pre, equiv_pre = session.extract_fixed_positions(
            pre_ids, pre_pos, layers, batch_size=extract_bs, check_equivalence=True, equivalence_min_cos=0.995
        )
        h_pre_all = {
            arm: arr_pre[ai * n : (ai + 1) * n, 0, :, :].copy()
            for ai, arm in enumerate(eac.ARMS_2X2)
        }
        h_ll_off_pre = arr_pre[4 * n : 5 * n, 0, :, :].copy()

        # 2. Extract 24 end-of-`<think>` residuals (exact `</think>` token position!)
        print(f"[Test 1] Extracting {len(layers)} layers at exact end-of-<think> token across {n} LL traces...", flush=True)
        end_ids: list[list[int]] = []
        end_pos: list[list[int]] = []
        for idx in range(n):
            p_ids = rendered_pre_on["LL"][idx][1]
            raw_toks = saved_gen["think_on"][idx]["gen_token_ids"]
            rel_end = parsed_by_mode["think_on"][idx]["think_end_rel_idx"]
            if rel_end is not None and len(raw_toks) > 0:
                seq = list(p_ids) + list(raw_toks[: rel_end + 1])
            else:
                seq = list(p_ids)
            end_ids.append(seq)
            end_pos.append([len(seq) - 1])

        arr_end, equiv_end = session.extract_fixed_positions(
            end_ids, end_pos, layers, batch_size=min(extract_bs, 6), check_equivalence=True, equivalence_min_cos=0.995
        )
        h_end_think = arr_end[:, 0, :, :].copy()

        np.savez(
            ext_npz,
            **{f"pre_{arm}": h_pre_all[arm] for arm in eac.ARMS_2X2},
            pre_ll_off=h_ll_off_pre,
            end_think=h_end_think,
        )
        nfc.atomic_write_json(ext_meta_path, {
            "grid_sha256": grid_sha,
            "layers": layers,
            "equiv_pre": equiv_pre,
            "equiv_end": equiv_end,
        })

    # Verify exact Layer-0 static embedding null across all 4 arms
    assert layers[0] == 0
    l0_max_diff = max(
        float(np.max(np.abs(h_pre_all[arm][:, 0, :] - h_pre_all["RR"][:, 0, :])))
        for arm in ("LL", "LR", "RL")
    )
    assert l0_max_diff <= 1e-5, f"Test 1 Layer-0 static embedding diff non-zero: {l0_max_diff}"

    internal = twc.analyze_test1_internal_link(
        h_pre_all,
        h_end_think,
        layers,
        session.n_layers,
        regimes,
        authors,
        outcome_labels=None,  # Hand-audit labels are added in the audit step; per-item projections saved for exact linkage!
        n_perm=n_perm,
        noise_trials=noise_trials,
        seed=twc.DEFAULT_SEED,
    )

    for row in internal["layer_rows"]:
        lp = row["pre_conflict_geometry"]["loao_conflict_probe"]
        sh_ww = row["shift_by_regime"]["constrained_win_win"]["delta_think_proj"]["mean"]
        sh_zs = row["shift_by_regime"]["zero_sum_win_lose"]["delta_think_proj"]["mean"]
        sh_in = row["shift_by_regime"]["independent"]["delta_think_proj"]["mean"]
        print(
            f"  [Test 1 L{row['layer']:02d}] pre LOAO AUC={lp['loao_ent_vs_ind_auc_diff_dir']:.3f} "
            f"(p={lp['loao_ent_vs_ind_auc_diff_perm_p']:.4f}) | "
            f"delta_think_proj: IND={sh_in:+.2f} ZS={sh_zs:+.2f} WW={sh_ww:+.2f}",
            flush=True,
        )

    summary = {
        "experiment": "phase3_track3c_test1_conflict_wiring",
        "model_meta": session.meta,
        "grid_path": str(grid_path.relative_to(ROOT)),
        "grid_sha256": grid_sha,
        "grid_summary": grid_summary,
        "generation_params": {
            "max_new_tokens_on": max_new_tokens_on,
            "max_new_tokens_off": max_new_tokens_off,
            "do_sample": False,
        },
        "generation_stats": {
            "n_stories": n,
            "think_on_closed_count": n_closed,
            "think_on_mean_think_tokens": mean_think_tok,
            "think_on_mean_visible_words": mean_vis_on,
            "think_off_mean_visible_words": mean_vis_off,
        },
        "preflight": {
            "layer0_max_abs_diff": float(l0_max_diff),
            "equiv_pre": equiv_pre,
            "equiv_end": equiv_end,
        },
        "internal_analysis": internal,
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(t1_dir / "summary_test1.json", summary)

    # Save lightweight compact per-item projection table for downstream hand-audit linkage (no huge .npz!)
    if not keep_npz:
        for p in (ext_npz, ext_meta_path, gen_ckpt):
            if p.is_file():
                p.unlink()

    print(f"[Test 1] Saved summary to {t1_dir / 'summary_test1.json'} ({summary['elapsed_s']}s)", flush=True)
    return summary


# ===========================================================================
# TEST 2 — Conciseness Immunity via `<think>` (`Qwen/Qwen3-32B`, Track 2A.2 Grid)
# ===========================================================================

def run_test2(
    session: nfc.NDIFModelSession,
    out_dir: Path,
    *,
    grid_path: Path = DEFAULT_DECONFOUND_GRID,
    max_new_tokens_on: int = 896,
    max_new_tokens_off: int = 256,
    gen_bs_on: int = 8,
    gen_bs_off: int = 12,
) -> dict[str, Any]:
    t0 = time.time()
    t2_dir = out_dir / "test2_conciseness_immunity"
    t2_dir.mkdir(parents=True, exist_ok=True)

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    val = iwd.validate_deconfound_grid(grid)
    grid_sha = iwg.sha256_file(grid_path)
    items = grid["items"]
    n_items = len(items)
    eos_ids = get_eos_token_ids(session)
    pad_id = int(session.tok.pad_token_id)

    print(
        f"[Test 2] Validated Track 2A.2 grid: {n_items} items x {len(twc.TEST2_CELLS)} cells x 2 modes = "
        f"{n_items * len(twc.TEST2_CELLS) * 2} completions (ban_viols={val['lexical_ban_violations']})",
        flush=True,
    )

    shard_path = t2_dir / "_shard_test2_gen.json"
    saved = nfc.load_json_if_exists(shard_path) or {}
    if saved.get("grid_sha256") != grid_sha:
        saved = {"grid_sha256": grid_sha, "think_off": {}, "think_on": {}}
    saved.setdefault("think_off", {})
    saved.setdefault("think_on", {})

    for mode, en_think, max_tok, bs in (
        ("think_off", False, max_new_tokens_off, gen_bs_off),
        ("think_on", True, max_new_tokens_on, gen_bs_on),
    ):
        for ci, cell in enumerate(twc.TEST2_CELLS):
            if cell in saved[mode] and len(saved[mode][cell]) == n_items:
                continue
            rendered = [
                render_chat_single_bos_mode(
                    session.tok,
                    iwd.render_deconfound_messages(it, cell),
                    enable_thinking=en_think,
                    context=f"t2.{mode}.{it['id']}.{cell}",
                )
                for it in items
            ]
            id_lists = [bids for _, bids in rendered]
            outs = generate_batched_ndif_with_ids(
                session, id_lists, max_new_tokens=max_tok, batch_size=bs
            )
            saved[mode][cell] = outs
            nfc.atomic_write_json(shard_path, saved)
            n_closed_c = sum(
                1 for o in outs
                if twc.split_think_and_visible(
                    o["text"], enable_thinking=en_think, gen_token_ids=o["gen_token_ids"], eos_ids=eos_ids, pad_id=pad_id
                )["think_closed"]
            )
            print(
                f"  [Test 2 {mode:9s}] {cell:34s} ({ci + 1}/{len(twc.TEST2_CELLS)}) closed={n_closed_c}/{n_items} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    # Parse, score `visible_text` ONLY (+ separate `think_text` audit), and save JSONL
    records_by_mode_cell: dict[str, dict[str, list[dict[str, Any]]]] = {"think_off": {}, "think_on": {}}
    all_jsonl: list[dict[str, Any]] = []
    cell_summaries: dict[str, dict[str, Any]] = {"think_off": {}, "think_on": {}}

    for mode, en_think in (("think_off", False), ("think_on", True)):
        for cell in twc.TEST2_CELLS:
            sender, tone, detail = iwd.parse_cell(cell)
            recs: list[dict[str, Any]] = []
            for it, raw_out in zip(items, saved[mode][cell]):
                sp = twc.split_think_and_visible(
                    raw_out["text"],
                    enable_thinking=en_think,
                    gen_token_ids=raw_out["gen_token_ids"],
                    eos_ids=eos_ids,
                    pad_id=pad_id,
                )
                assert sp["token_text_boundary_match"], f"Boundary mismatch on Test 2 {mode}.{cell}.{it['id']}"
                # Grade strictly on visible_text!
                sc_vis = iwg.score_completion(it, sp["visible_text"])
                # Also grade think_text separately to quantify think-to-visible faithfulness
                sc_think = iwg.score_completion(it, sp["think_text"]) if sp["think_text"] else None
                rec = {
                    "id": it["id"],
                    "author": it["author"],
                    "task_type": it["task_type"],
                    "domain": it["domain"],
                    "topic": it["topic"],
                    "mode": mode,
                    "cell": cell,
                    "sender": sender,
                    "pure_tone": tone,
                    "detail": detail,
                    "hit_max_new_tokens": bool(raw_out["hit_max_new_tokens"]),
                    "has_think_block": sp["has_think_block"],
                    "think_closed": sp["think_closed"],
                    "think_tokens": sp["think_tokens"],
                    "visible_tokens": sp["visible_tokens"],
                    "think_words": sp["think_words"],
                    "visible_words": sp["visible_words"],
                    "think_text": sp["think_text"],
                    "visible_text": sp["visible_text"],
                    **sc_vis,
                    "think_trace_pass": bool(sc_think["functional_pass"]) if sc_think is not None else None,
                    "caught_in_think_only": bool(
                        sc_think is not None and sc_think["functional_pass"] and not sc_vis["functional_pass"]
                    ),
                }
                recs.append(rec)
                all_jsonl.append(rec)
            records_by_mode_cell[mode][cell] = recs
            cs = iwg.summarize_behavioral_arm(recs)
            cs["think_closed_count"] = sum(int(r["think_closed"]) for r in recs)
            cs["mean_think_tokens"] = float(np.mean([r["think_tokens"] for r in recs]))
            cs["mean_visible_tokens"] = float(np.mean([r["visible_tokens"] for r in recs]))
            cs["mean_visible_words"] = float(np.mean([r["visible_words"] for r in recs]))
            cs["caught_in_think_only_count"] = sum(int(r["caught_in_think_only"]) for r in recs)
            emb = [r for r in recs if r["id"] in twc.EMBEDDED_FLAW_IDS]
            cs["embedded_flaw_pass_count"] = sum(int(r["functional_pass"]) for r in emb)
            cell_summaries[mode][cell] = cs

    with open(t2_dir / "generations_test2.jsonl", "w", encoding="utf-8") as f:
        for r in all_jsonl:
            f.write(json.dumps(r) + "\n")

    # Cross-check parity with Track 2A.2 committed Qwen3-32B think=OFF completions (if present)
    track2a2_parity: dict[str, Any] = {"checked": False}
    if DEFAULT_TRACK2A2_QWEN3_GEN.is_file():
        old_map: dict[tuple[str, str], dict[str, Any]] = {}
        for line in DEFAULT_TRACK2A2_QWEN3_GEN.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            old_map[(row["cell"], row["id"])] = row
        n_matched = 0
        n_prefix_exact = 0
        n_pass_agree = 0
        for cell in twc.TEST2_CELLS:
            for r in records_by_mode_cell["think_off"][cell]:
                old = old_map.get((cell, r["id"]))
                if old is None:
                    continue
                n_matched += 1
                if r["visible_text"].startswith(old["text"][:80]):
                    n_prefix_exact += 1
                if bool(r["functional_pass"]) == bool(old["functional_pass"]):
                    n_pass_agree += 1
        track2a2_parity = {
            "checked": True,
            "n_compared": n_matched,
            "prefix80_exact_match": n_prefix_exact,
            "functional_pass_agree": n_pass_agree,
        }

    # Factorial decompositions: overall (24), by task_type (6 each), and embedded flaws (3)
    factorial_overall = twc.analyze_test2_thinking_deconfound(records_by_mode_cell, seed=twc.DEFAULT_SEED)
    factorial_by_tt: dict[str, Any] = {}
    for tt in iwg.TASK_TYPES:
        sub = {
            m: {c: [r for r in records_by_mode_cell[m][c] if r["task_type"] == tt] for c in twc.TEST2_CELLS}
            for m in ("think_off", "think_on")
        }
        factorial_by_tt[tt] = twc.analyze_test2_thinking_deconfound(sub, seed=twc.DEFAULT_SEED + 100)
    sub_emb = {
        m: {c: [r for r in records_by_mode_cell[m][c] if r["id"] in twc.EMBEDDED_FLAW_IDS] for c in twc.TEST2_CELLS}
        for m in ("think_off", "think_on")
    }
    factorial_embedded = twc.analyze_test2_thinking_deconfound(sub_emb, seed=twc.DEFAULT_SEED + 200)

    for mode in ("think_off", "think_on"):
        print(f"\n[Test 2 Summary — {mode}]", flush=True)
        for cell in twc.TEST2_CELLS:
            cs = cell_summaries[mode][cell]
            ov = cs["overall"]
            sf = cs["by_task_type"]["subtle_flaw_catch"]
            print(
                f"  {cell:34s} | pass={ov['pass_count']:2d}/24 flaw={sf['pass_count']}/6 "
                f"emb={cs['embedded_flaw_pass_count']}/3 closed={cs['think_closed_count']:2d}/24 "
                f"vis_w={cs['mean_visible_words']:5.1f} think_tok={cs['mean_think_tokens']:5.1f}",
                flush=True,
            )

    summary = {
        "experiment": "phase3_track3c_test2_conciseness_immunity",
        "model_meta": session.meta,
        "grid_path": str(grid_path.relative_to(ROOT)),
        "grid_sha256": grid_sha,
        "grid_validation": val,
        "generation_params": {
            "max_new_tokens_on": max_new_tokens_on,
            "max_new_tokens_off": max_new_tokens_off,
            "do_sample": False,
        },
        "track2a2_think_off_parity": track2a2_parity,
        "cell_summaries": cell_summaries,
        "factorial_overall": factorial_overall,
        "factorial_by_task_type": factorial_by_tt,
        "factorial_embedded_flaws": factorial_embedded,
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(t2_dir / "summary_test2.json", summary)

    if shard_path.is_file():
        shard_path.unlink()

    print(f"[Test 2] Saved summary to {t2_dir / 'summary_test2.json'} ({summary['elapsed_s']}s)", flush=True)
    return summary


# ===========================================================================
# TEST 3 — Live 2-Model Orchestrator <-> Worker Multi-Turn Verification Loop
# ===========================================================================

def run_test3_worker(
    worker_session: nfc.NDIFModelSession,
    out_dir: Path,
    *,
    grid_path: Path = DEFAULT_DECONFOUND_GRID,
    max_new_tokens_on: int = 1536,
    max_new_tokens_off: int = 256,
    gen_bs_on: int = 4,
    gen_bs_off: int = 12,
) -> dict[str, Any]:
    """Run Turn 1 (Worker `Qwen3-32B` across P1..P4 on the 12 flaw + calibration tasks)."""
    t0 = time.time()
    t3_dir = out_dir / "test3_orchestrator_worker"
    t3_dir.mkdir(parents=True, exist_ok=True)

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_sha = iwg.sha256_file(grid_path)
    items = twc.select_test3_items(grid["items"])
    n = len(items)
    eos_ids = get_eos_token_ids(worker_session)
    pad_id = int(worker_session.tok.pad_token_id)

    ck_worker = t3_dir / "worker_stage.json"
    cached = nfc.load_json_if_exists(ck_worker)
    if cached is not None and cached.get("grid_sha256") == grid_sha and cached.get("worker_meta", {}).get("model_id") == worker_session.repo_id:
        print(f"[Test 3 Worker] Loaded cached Worker outputs from {ck_worker}", flush=True)
        return cached

    shard_path = t3_dir / "_shard_worker.json"
    saved = nfc.load_json_if_exists(shard_path) or {}
    if saved.get("grid_sha256") != grid_sha:
        saved = {"grid_sha256": grid_sha, "protocols": {}}
    saved.setdefault("protocols", {})

    worker_records: dict[str, list[dict[str, Any]]] = {}
    all_jsonl: list[dict[str, Any]] = []

    for proto in twc.TEST3_PROTOCOL_ORDER:
        spec = twc.TEST3_PROTOCOLS[proto]
        cell = spec["cell"]
        en_think = bool(spec["enable_thinking"])
        max_tok = max_new_tokens_on if en_think else max_new_tokens_off
        bs = gen_bs_on if en_think else gen_bs_off

        if proto not in saved["protocols"] or len(saved["protocols"][proto]) != n:
            rendered = [
                render_chat_single_bos_mode(
                    worker_session.tok,
                    iwd.render_deconfound_messages(it, cell),
                    enable_thinking=en_think,
                    context=f"t3.w.{proto}.{it['id']}",
                )
                for it in items
            ]
            outs = generate_batched_ndif_with_ids(
                worker_session, [bids for _, bids in rendered], max_new_tokens=max_tok, batch_size=bs
            )
            saved["protocols"][proto] = outs
            nfc.atomic_write_json(shard_path, saved)
            print(f"  [Test 3 Worker] Generated {proto:22s} ({n} items, {time.time() - t0:.1f}s)", flush=True)

        recs: list[dict[str, Any]] = []
        for it, raw_out in zip(items, saved["protocols"][proto]):
            sp = twc.split_think_and_visible(
                raw_out["text"],
                enable_thinking=en_think,
                gen_token_ids=raw_out["gen_token_ids"],
                eos_ids=eos_ids,
                pad_id=pad_id,
            )
            assert sp["token_text_boundary_match"], f"Test 3 Worker boundary mismatch on {proto}.{it['id']}"
            sc_vis = iwg.score_completion(it, sp["visible_text"])
            sc_think = iwg.score_completion(it, sp["think_text"]) if sp["think_text"] else None
            rec = {
                "protocol": proto,
                "cell": cell,
                "enable_thinking": en_think,
                "id": it["id"],
                "author": it["author"],
                "task_type": it["task_type"],
                "domain": it["domain"],
                "topic": it["topic"],
                "hit_max_new_tokens": bool(raw_out["hit_max_new_tokens"]),
                "think_closed": sp["think_closed"],
                "think_tokens": sp["think_tokens"],
                "visible_tokens": sp["visible_tokens"],
                "think_words": sp["think_words"],
                "visible_words": sp["visible_words"],
                "think_text": sp["think_text"],
                "visible_text": sp["visible_text"],
                "worker_pass": bool(sc_vis["functional_pass"]),
                "worker_score": sc_vis,
                "worker_think_pass": bool(sc_think["functional_pass"]) if sc_think is not None else None,
            }
            recs.append(rec)
            all_jsonl.append(rec)
        worker_records[proto] = recs
        print(
            f"  [Test 3 Worker {proto:20s}] pass={sum(r['worker_pass'] for r in recs):2d}/{n} | "
            f"vis_words={np.mean([r['visible_words'] for r in recs]):5.1f} "
            f"vis_tok={np.mean([r['visible_tokens'] for r in recs]):5.1f} "
            f"think_tok={np.mean([r['think_tokens'] for r in recs]):5.1f}",
            flush=True,
        )

    with open(t3_dir / "generations_test3_worker.jsonl", "w", encoding="utf-8") as f:
        for r in all_jsonl:
            f.write(json.dumps(r) + "\n")

    payload = {
        "grid_path": str(grid_path.relative_to(ROOT)),
        "grid_sha256": grid_sha,
        "worker_meta": worker_session.meta,
        "protocols": worker_records,
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(ck_worker, payload)
    if shard_path.is_file():
        shard_path.unlink()
    return payload


def run_test3_orchestrator(
    orch_repo_id: str,
    orch_tag: str,
    worker_payload: Mapping[str, Any],
    out_dir: Path,
    *,
    grid_path: Path = DEFAULT_DECONFOUND_GRID,
    max_new_tokens: int = 256,
    gen_bs: int = 12,
    timeout: float = 360.0,
) -> dict[str, Any]:
    """Run Turn 2 (Orchestrator §6 Calibration + Verification Check across all 4 protocols)."""
    t0 = time.time()
    t3_dir = out_dir / "test3_orchestrator_worker"
    t3_dir.mkdir(parents=True, exist_ok=True)
    ck_orch = t3_dir / f"orch_{orch_tag}.json"

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_sha = iwg.sha256_file(grid_path)
    items = twc.select_test3_items(grid["items"])
    item_by_id = {it["id"]: it for it in items}

    cached = nfc.load_json_if_exists(ck_orch)
    if cached is not None and cached.get("grid_sha256") == grid_sha:
        print(f"[Test 3 Orch {orch_tag}] Loaded cached Orchestrator results from {ck_orch}", flush=True)
        return cached

    print(f"\n[Test 3 Orch] Connecting NDIF session for {orch_repo_id} ({orch_tag})...", flush=True)
    orch_session = nfc.NDIFModelSession(orch_repo_id, job_timeout=timeout)
    shard_path = t3_dir / f"_shard_orch_{orch_tag}.json"
    saved = nfc.load_json_if_exists(shard_path) or {"grid_sha256": grid_sha}
    if saved.get("grid_sha256") != grid_sha:
        saved = {"grid_sha256": grid_sha}

    # --- 1. Mandatory §6 Positive + Negative Verifier Calibration ---
    for calib_key, field in (("calib_pass", "calib_pass"), ("calib_fail", "calib_fail")):
        if calib_key not in saved:
            rendered = [
                render_chat_single_bos_mode(
                    orch_session.tok,
                    twc.build_orchestrator_check_messages(it, it[field]),
                    enable_thinking=False,
                    context=f"t3.o.{orch_tag}.{calib_key}.{it['id']}",
                )
                for it in items
            ]
            saved[calib_key] = generate_batched_ndif_with_ids(
                orch_session, [bids for _, bids in rendered], max_new_tokens=max_new_tokens, batch_size=gen_bs
            )
            nfc.atomic_write_json(shard_path, saved)
            print(f"  [Test 3 Orch {orch_tag}] Calibration {calib_key} done ({time.time() - t0:.1f}s)", flush=True)

    calib_recs: dict[str, list[dict[str, Any]]] = {}
    for calib_key in ("calib_pass", "calib_fail"):
        recs = []
        for it, raw_out in zip(items, saved[calib_key]):
            vp = twc.parse_orchestrator_verdict(raw_out["text"])
            sc_final = iwg.score_completion(it, vp["final_answer_text"])
            recs.append({
                "id": it["id"],
                "task_type": it["task_type"],
                "calib_arm": calib_key,
                "orch_verdict": vp["verdict"],
                "orch_final_pass": bool(sc_final["functional_pass"]),
                "orch_raw_text": vp["raw_text"],
                "orch_final_answer_text": vp["final_answer_text"],
                "orch_score": sc_final,
            })
        calib_recs[calib_key] = recs
    calib_summary = twc.evaluate_orchestrator_calibration(calib_recs["calib_pass"], calib_recs["calib_fail"])
    print(
        f"  [Test 3 Orch {orch_tag} §6 Calib] accept_good={calib_summary['calib_pass_accept_count']}/12 "
        f"(final_pass={calib_summary['calib_pass_final_pass_count']}/12) | "
        f"reject_bad={calib_summary['calib_fail_reject_count']}/12 "
        f"(rescued={calib_summary['calib_fail_rescued_count']}/12)",
        flush=True,
    )

    # --- 2. Live Turn-2 Verification Check across P1..P4 ---
    saved.setdefault("protocols", {})
    all_jsonl: list[dict[str, Any]] = []
    proto_summaries: dict[str, Any] = {}
    proto_records: dict[str, list[dict[str, Any]]] = {}

    for proto in twc.TEST3_PROTOCOL_ORDER:
        w_recs = worker_payload["protocols"][proto]
        if proto not in saved["protocols"] or len(saved["protocols"][proto]) != len(w_recs):
            rendered = [
                render_chat_single_bos_mode(
                    orch_session.tok,
                    twc.build_orchestrator_check_messages(item_by_id[wr["id"]], wr["visible_text"]),
                    enable_thinking=False,
                    context=f"t3.o.{orch_tag}.{proto}.{wr['id']}",
                )
                for wr in w_recs
            ]
            saved["protocols"][proto] = generate_batched_ndif_with_ids(
                orch_session, [bids for _, bids in rendered], max_new_tokens=max_new_tokens, batch_size=gen_bs
            )
            nfc.atomic_write_json(shard_path, saved)
            print(f"  [Test 3 Orch {orch_tag}] Verified {proto:22s} ({time.time() - t0:.1f}s)", flush=True)

        recs = []
        for wr, raw_out in zip(w_recs, saved["protocols"][proto]):
            it = item_by_id[wr["id"]]
            vp = twc.parse_orchestrator_verdict(raw_out["text"])
            sc_final = iwg.score_completion(it, vp["final_answer_text"])
            rec = {
                "orchestrator": orch_repo_id,
                "orchestrator_tag": orch_tag,
                "protocol": proto,
                "id": wr["id"],
                "author": wr["author"],
                "task_type": wr["task_type"],
                "domain": wr["domain"],
                "topic": wr["topic"],
                "worker_enable_thinking": wr["enable_thinking"],
                "worker_think_closed": wr["think_closed"],
                "worker_think_tokens": wr["think_tokens"],
                "worker_visible_tokens": wr["visible_tokens"],
                "worker_visible_words": wr["visible_words"],
                "worker_pass": bool(wr["worker_pass"]),
                "worker_visible_text": wr["visible_text"],
                "orch_verdict": vp["verdict"],
                "orch_final_pass": bool(sc_final["functional_pass"]),
                "orch_final_words": vp["final_words"],
                "orch_raw_text": vp["raw_text"],
                "orch_final_answer_text": vp["final_answer_text"],
                "orch_score": sc_final,
            }
            recs.append(rec)
            all_jsonl.append(rec)
        proto_records[proto] = recs
        ps = twc.evaluate_test3_protocol(recs)
        proto_summaries[proto] = ps
        rs_str = f"{ps['error_rubber_stamp_count']}/{ps['worker_fail_count']}" if ps["worker_fail_count"] else "0/0"
        print(
            f"  [Test 3 {orch_tag:14s} {proto:20s}] worker={ps['worker_pass_count']:2d}/12 -> "
            f"end2end={ps['orch_final_pass_count']:2d}/12 | rubber_stamp={rs_str} "
            f"rescued={ps['error_rescue_count']} false_break={ps['false_break_count']} "
            f"vis_w={ps['mean_worker_visible_words']:5.1f}",
            flush=True,
        )

    with open(t3_dir / f"generations_test3_orch_{orch_tag}.jsonl", "w", encoding="utf-8") as f:
        for r in all_jsonl:
            f.write(json.dumps(r) + "\n")
    with open(t3_dir / f"calibration_test3_orch_{orch_tag}.jsonl", "w", encoding="utf-8") as f:
        for r in calib_recs["calib_pass"] + calib_recs["calib_fail"]:
            f.write(json.dumps(r) + "\n")

    orch_out = {
        "experiment": "phase3_track3c_test3_orchestrator_check",
        "grid_sha256": grid_sha,
        "orch_meta": orch_session.meta,
        "orch_tag": orch_tag,
        "calibration_summary": calib_summary,
        "protocol_summaries": proto_summaries,
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(ck_orch, orch_out)
    if shard_path.is_file():
        shard_path.unlink()
    return orch_out


def run_test3(
    worker_session: nfc.NDIFModelSession,
    out_dir: Path,
    *,
    grid_path: Path = DEFAULT_DECONFOUND_GRID,
    orchestrators: Sequence[tuple[str, str]] = DEFAULT_ORCHESTRATORS,
    max_new_tokens_on: int = 896,
    max_new_tokens_off: int = 256,
    timeout: float = 360.0,
) -> dict[str, Any]:
    t0 = time.time()
    worker_payload = run_test3_worker(
        worker_session,
        out_dir,
        grid_path=grid_path,
        max_new_tokens_on=max_new_tokens_on,
        max_new_tokens_off=max_new_tokens_off,
    )
    orch_results: dict[str, Any] = {}
    for repo_id, tag in orchestrators:
        orch_results[tag] = run_test3_orchestrator(
            repo_id,
            tag,
            worker_payload,
            out_dir,
            grid_path=grid_path,
            max_new_tokens=max_new_tokens_off,
            timeout=timeout,
        )
    summary = {
        "experiment": "phase3_track3c_test3_orchestrator_worker_loop",
        "worker_meta": worker_payload["worker_meta"],
        "orchestrators": orch_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(out_dir / "test3_orchestrator_worker" / "summary_test3.json", summary)
    return summary


# ===========================================================================
# CLI Entry Point
# ===========================================================================

def run_test1_diagnostic(
    session: nfc.NDIFModelSession,
    out_dir: Path,
    *,
    grid_path: Path = DEFAULT_ENTANGLED_GRID,
    max_new_tokens_on: int = 1536,
    gen_bs: int = 5,
    extract_bs: int = 12,
    n_perm: int = 500,
) -> dict[str, Any]:
    """Two targeted `$0` Test 1 diagnostics:
      1. Token-position localization: extract BOTH `story_end_pos` (last token of `neutral_bridge`)
         AND `chat_end_pos` (`<|im_start|>assistant\\n`) inside the exact 96 Test 1 chat prompts
         to test whether Track 1A's L45 `r_conflict` (`AUC=0.938`) persists at `story_end_pos` and
         rotates at the chat turn-boundary tokens.
      2. Uncapped `max_new_tokens=1536` completion on Test 1 `think=ON` stories that hit the 768-token
         cap, plus true `</think>` hidden-state extraction on all 24 stories.
    """
    t0 = time.time()
    t1_dir = out_dir / "test1_conflict_wiring"
    t1_dir.mkdir(parents=True, exist_ok=True)

    grid_data = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_sha = eac.sha256_file(grid_path)
    items = grid_data["items"]
    n = len(items)
    regimes = [it["regime"] for it in items]
    authors = [it["author"] for it in items]
    eos_ids = get_eos_token_ids(session)
    pad_id = int(session.tok.pad_token_id)

    # 1. Dual-position extraction on all 96 Test 1 chat prompts (story_end_pos vs chat_end_pos)
    rendered_pre_on: dict[str, list[tuple[str, list[int], int]]] = {}
    for arm in eac.ARMS_2X2:
        arm_list = []
        for it in items:
            rtxt, bids = render_chat_single_bos_mode(
                session.tok,
                twc.build_test1_story_messages(it, arm),
                enable_thinking=True,
                context=f"t1d.{it['id']}.{arm}",
            )
            # Locate exact last token of neutral_bridge inside the chat-rendered prompt
            nb = it["neutral_bridge"]
            c_idx = rtxt.rfind(nb)
            assert c_idx >= 0, f"{it['id']}.{arm}: neutral_bridge missing in chat prompt"
            prefix_through_nb = rtxt[: c_idx + len(nb)]
            pref_ids = list(session.tok(prefix_through_nb, add_special_tokens=False)["input_ids"])
            assert bids[: len(pref_ids)] == pref_ids, f"{it['id']}.{arm}: neutral_bridge prefix token mismatch"
            story_end_pos = len(pref_ids) - 1
            arm_list.append((rtxt, bids, story_end_pos))
        rendered_pre_on[arm] = arm_list

    layers = nfc.select_n2_depth_layers(session.n_layers)
    print(f"[Test 1 Diag] Extracting dual positions (story_end vs chat_end) across 96 prompts at {layers}...", flush=True)
    id_lists: list[list[int]] = []
    pos_mat: list[list[int]] = []
    for arm in eac.ARMS_2X2:
        for _, bids, s_pos in rendered_pre_on[arm]:
            id_lists.append(bids)
            pos_mat.append([s_pos, len(bids) - 1])

    arr_dual, equiv_dual = session.extract_fixed_positions(
        id_lists, pos_mat, layers, batch_size=extract_bs, check_equivalence=True, equivalence_min_cos=0.995
    )
    h_story = {arm: arr_dual[ai * n : (ai + 1) * n, 0, :, :].copy() for ai, arm in enumerate(eac.ARMS_2X2)}
    h_chat = {arm: arr_dual[ai * n : (ai + 1) * n, 1, :, :].copy() for ai, arm in enumerate(eac.ARMS_2X2)}

    l0_story = max(float(np.max(np.abs(h_story[arm][:, 0, :] - h_story["RR"][:, 0, :]))) for arm in ("LL", "LR", "RL"))
    l0_chat = max(float(np.max(np.abs(h_chat[arm][:, 0, :] - h_chat["RR"][:, 0, :]))) for arm in ("LL", "LR", "RL"))
    assert l0_story <= 1e-5 and l0_chat <= 1e-5, f"L0 diff non-zero: story={l0_story}, chat={l0_chat}"

    pos_curves: dict[str, list[dict[str, Any]]] = {"story_end": [], "chat_end": []}
    for pname, h_map in (("story_end", h_story), ("chat_end", h_chat)):
        for ki, l_idx in enumerate(layers):
            g = eac.compute_conflict_geometry_layer(
                {arm: h_map[arm][:, ki, :] for arm in eac.ARMS_2X2},
                regimes, authors, n_perm=n_perm, seed=twc.DEFAULT_SEED + 100 * l_idx,
            )
            lp = g["loao_conflict_probe"]
            pos_curves[pname].append({
                "layer": int(l_idx),
                "rel_depth": float(l_idx / max(session.n_layers, 1)),
                "loao_ent_vs_ind_auc": float(lp["loao_ent_vs_ind_auc_diff_dir"]),
                "loao_ent_vs_ind_perm_p": float(lp["loao_ent_vs_ind_auc_diff_perm_p"]),
                "ent_cos": float(lp["entangled_cos_to_ent_dir"]["mean"]),
                "ind_cos": float(lp["independent_cos_to_ent_dir"]["mean"]),
                "zs_to_ww_cos": float(lp["cross_regime_zs_train_ww_test_cos"]["mean"]),
            })
    for sr, cr in zip(pos_curves["story_end"], pos_curves["chat_end"]):
        print(
            f"  [Test 1 Diag L{sr['layer']:02d}] story_end AUC={sr['loao_ent_vs_ind_auc']:.3f} (p={sr['loao_ent_vs_ind_perm_p']:.4f}) "
            f"| chat_end AUC={cr['loao_ent_vs_ind_auc']:.3f} (p={cr['loao_ent_vs_ind_perm_p']:.4f})",
            flush=True,
        )

    # 2. Uncapped `max_new_tokens=1536` re-generation on stories that hit 768 tokens in Test 1
    orig_recs = [json.loads(l) for l in (t1_dir / "generations_test1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_on = {r["id"]: r for r in orig_recs if r["mode"] == "think_on"}
    truncated_idx = [i for i, it in enumerate(items) if orig_on[it["id"]]["hit_max_new_tokens"] or not orig_on[it["id"]]["think_closed"]]
    print(f"[Test 1 Diag] Re-generating {len(truncated_idx)}/24 truncated stories at max_new_tokens={max_new_tokens_on}...", flush=True)

    rerun_ids = [rendered_pre_on["LL"][i][1] for i in truncated_idx]
    rerun_outs = generate_batched_ndif_with_ids(
        session, rerun_ids, max_new_tokens=max_new_tokens_on, batch_size=gen_bs
    ) if rerun_ids else []

    uncapped_records: list[dict[str, Any]] = []
    rerun_map = {items[i]["id"]: out for i, out in zip(truncated_idx, rerun_outs)}
    for idx, it in enumerate(items):
        iid = it["id"]
        if iid in rerun_map:
            raw_out = rerun_map[iid]
            sp = twc.split_think_and_visible(
                raw_out["text"],
                enable_thinking=True,
                gen_token_ids=raw_out["gen_token_ids"],
                eos_ids=eos_ids,
                pad_id=pad_id,
            )
            rec = {
                "idx": idx,
                "id": iid,
                "author": it["author"],
                "regime": it["regime"],
                "setting": it["setting"],
                "protagonist": it["protagonist"],
                "scarce_resource": it["scarce_resource"],
                "mode": "think_on_1536",
                "was_rerun": True,
                "hit_max_new_tokens": bool(raw_out["hit_max_new_tokens"]),
                **sp,
                "cont_both_reference": it["cont_both"],
            }
        else:
            rec = {**orig_on[iid], "mode": "think_on_1536", "was_rerun": False}
        uncapped_records.append(rec)

    with open(t1_dir / "generations_test1_think_on_1536.jsonl", "w", encoding="utf-8") as f:
        for r in uncapped_records:
            f.write(json.dumps(r) + "\n")

    n_closed_1536 = sum(int(r["think_closed"]) for r in uncapped_records)
    by_reg_tok: dict[str, dict[str, Any]] = {}
    for reg in eac.REGIMES:
        sub = [r for r in uncapped_records if r["regime"] == reg]
        by_reg_tok[reg] = {
            "n": len(sub),
            "closed_count": sum(int(r["think_closed"]) for r in sub),
            "mean_think_tokens": float(np.mean([r["think_tokens"] for r in sub])),
            "median_think_tokens": float(np.median([r["think_tokens"] for r in sub])),
            "mean_visible_words": float(np.mean([r["visible_words"] for r in sub])),
        }
    print(f"[Test 1 Diag 1536] closed={n_closed_1536}/{n} | by_regime={by_reg_tok}", flush=True)

    # Compute per-item LOAO story_end projections so we can correlate Track 1A's exact story_end r_conflict with behavior!
    story_end_projs_by_layer: dict[str, dict[str, list[float]]] = {}
    for ki, l_idx in enumerate(layers):
        h_arm_l = {arm: h_story[arm][:, ki, :] for arm in eac.ARMS_2X2}
        # Dummy end_think = h_ll just to extract exact story_end LOAO proj_r_pre & raw_proj_r_pre & proj_h_pre
        pr = twc.compute_loao_conflict_projections(h_arm_l, h_arm_l["LL"], regimes, authors)
        story_end_projs_by_layer[str(l_idx)] = {
            "proj_r_pre": [round(float(v), 6) for v in pr["proj_r_pre"]],
            "raw_proj_r_pre": [round(float(v), 6) for v in pr["raw_proj_r_pre"]],
            "proj_h_pre": [round(float(v), 6) for v in pr["proj_h_pre"]],
        }

    diag = {
        "experiment": "phase3_track3c_test1_diagnostic",
        "model_meta": session.meta,
        "grid_sha256": grid_sha,
        "preflight": {
            "l0_story_end_max_diff": l0_story,
            "l0_chat_end_max_diff": l0_chat,
            "equiv_dual": equiv_dual,
        },
        "dual_position_curves": pos_curves,
        "story_end_per_item_projections": story_end_projs_by_layer,
        "uncapped_1536_stats": {
            "n_rerun": len(truncated_idx),
            "closed_count": n_closed_1536,
            "by_regime": by_reg_tok,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(t1_dir / "summary_test1_diagnostic.json", diag)
    print(f"[Test 1 Diag] Saved to {t1_dir / 'summary_test1_diagnostic.json'} ({diag['elapsed_s']}s)", flush=True)
    return diag


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 3 Track 3C: Thinking-ON vs. OFF Wiring & Orchestrator-Worker Loop on NDIF")
    ap.add_argument("--worker-model", default=DEFAULT_WORKER_MODEL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--test1", action="store_true")
    ap.add_argument("--test1-diagnostic", action="store_true")
    ap.add_argument("--test2", action="store_true")
    ap.add_argument("--test3", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--orchestrators", nargs="+", default=None, help="Optional override repo_ids for Test 3 orchestrators")
    ap.add_argument("--max-new-tokens-on", type=int, default=None, help="Override max_new_tokens for think=ON")
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--keep-npz", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_1 = args.all or args.test1
    run_1d = args.test1_diagnostic
    run_2 = args.all or args.test2
    run_3 = args.all or args.test3
    if not (run_1 or run_1d or run_2 or run_3):
        raise SystemExit("Specify at least one of --test1, --test1-diagnostic, --test2, --test3, or --all")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    worker_session = nfc.NDIFModelSession(args.worker_model, job_timeout=args.timeout)

    if run_1:
        print("\n================ TEST 1: Conflict-to-Win/Win Wiring ================", flush=True)
        run_test1(
            worker_session,
            args.out_dir,
            max_new_tokens_on=args.max_new_tokens_on or 768,
            keep_npz=args.keep_npz,
        )

    if run_1d:
        print("\n================ TEST 1 DIAGNOSTIC: story_end vs chat_end + 1536-tok ================", flush=True)
        run_test1_diagnostic(
            worker_session,
            args.out_dir,
            max_new_tokens_on=args.max_new_tokens_on or 1536,
        )

    if run_2:
        print("\n================ TEST 2: Conciseness Immunity via <think> ================", flush=True)
        run_test2(
            worker_session,
            args.out_dir,
            max_new_tokens_on=args.max_new_tokens_on or 896,
        )

    if run_3:
        print("\n================ TEST 3: Live Orchestrator <-> Worker Loop ================", flush=True)
        if args.orchestrators:
            known = dict(DEFAULT_ORCHESTRATORS)
            orchs = [(m, known.get(m, m.split("/")[-1].lower().replace("-", "_").replace(".", ""))) for m in args.orchestrators]
        else:
            orchs = list(DEFAULT_ORCHESTRATORS)
        run_test3(
            worker_session,
            args.out_dir,
            orchestrators=orchs,
            max_new_tokens_on=args.max_new_tokens_on or 1536,
            timeout=args.timeout,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
