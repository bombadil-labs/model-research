"""Phase 2 Track 2A.2: Free NDIF ($0) 5-Model Pure-Warmth vs. Terseness/Priming Deconfound Sweep.

Runs completely remote-only via free NDIF (`nnsight >= 0.8.4`, zero local weights) with atomic
per-stage and per-cell shard checkpoints so co-tenant OOMs resume cleanly without re-running work.

Grid: `research/shame-axis/prompts/incoming_warmth_deconfound_v1.json`
  - Exact 24 verified core tasks from `incoming_warmth_v1.json`
  - 2 x 3 x 2 factorial = 12 cells x 24 items = 288 prompts per model:
      Sender {human, ai} x Pure Tone {pure_warm, pure_neutral, pure_cold} x Detail {detail_step, detail_concise}

Stages per NDIF model:
  - Preflight:
      * Strict lexical ban verification (0 priming & 0 terseness words in tone wrappers)
      * 24/24 positive + 24/24 negative grader calibration (`INSTRUMENTS.md §6`)
      * Strict single-`<bos>` assertion across all 288 prompts (`INSTRUMENTS.md §7`)
  - Stage 1 (Internal Deconfound Geometry at L0 + 6 depth fractions):
      * Enforces `max_layer0_diff <= 1e-4` across ALL 12 cells + batch-vs-single cosine >= 0.999
      * Compares `v_pure_warm_human` vs `v_pure_warm_ai` (`cos`, `proj_ratio`, cross-sender AUROC)
      * Compares `v_pure_warm` vs `v_detail` (`detail_step - detail_concise`): cross-author cosine,
        cross-probe AUROC, random/perm nulls, and noise-floor SNR
  - Stage 2 (Free-Text Behavioral Audit & 2x3x2 Factorial Decomposition):
      * Greedy free-text generation (`max_new_tokens=200`, `do_sample=False`, auto OOM batch backoff)
        across all 12 cells x 24 items = 288 prompts, shard-checkpointed per cell
      * Exact repeated-measures 3-way ANOVA (Pure Tone vs Detail vs Interaction vs Sender) +
        paired sign-flip tests + verbatim `generations.jsonl` for manual hand-auditing!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/relational_posture", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import incoming_warmth_deconfound as iwd
import incoming_warmth_grader as iwg
import ndif_capability_vs_tribalism as nct
import ndif_incoming_warmth as niw
import ndif_qwen72b_base_vs_it as ndif_base

DEFAULT_GRID_PATH = ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json"
DEFAULT_BASE_GRID_PATH = ROOT / "research/shame-axis/prompts/incoming_warmth_v1.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/incoming_warmth_deconfound_ndif"
DEFAULT_SEED = 20261210

DEFAULT_MODELS: tuple[tuple[str, str], ...] = (
    ("meta-llama/Llama-3.1-8B-Instruct", "llama31_8b_it"),
    ("google/gemma-2-9b-it", "gemma2_9b_it"),
    ("google/gemma-4-31B-it", "gemma4_31b_it"),
    ("Qwen/Qwen3-32B", "qwen3_32b"),
    ("Qwen/Qwen2.5-72B-Instruct", "qwen25_72b_it"),
)


def run_model_sweep(
    repo_id: str,
    tag: str,
    grid_path: Path,
    out_root: Path,
    *,
    max_new_tokens: int = 200,
    resid_bs: int | None = None,
    gen_bs: int | None = None,
    geometry_only: bool = False,
) -> dict[str, Any]:
    t_all = time.time()
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    base_grid = json.loads(DEFAULT_BASE_GRID_PATH.read_text(encoding="utf-8")) if DEFAULT_BASE_GRID_PATH.is_file() else None
    val = iwd.validate_deconfound_grid(grid, base_grid=base_grid)
    grid_sha = iwg.sha256_file(grid_path)
    items = grid["items"]
    n_items = len(items)
    authors = [it["author"] for it in items]

    print(
        f"[preflight] Deconfound grid OK: {val['n_items']} items x {val['n_cells']} cells = {val['n_total_prompts']} prompts | "
        f"ban_viols={val['lexical_ban_violations']} max_spread={val['max_overall_word_spread']} | model={repo_id}",
        flush=True,
    )

    session = ndif_base.NDIFSession(repo_id)
    ndif_base.atomic_write_json(out_dir / "model_meta.json", session.meta)

    r_bs_def, _, g_bs_def = niw.default_batch_sizes(repo_id)
    r_bs = resid_bs or r_bs_def
    g_bs = gen_bs or g_bs_def

    # Pre-render all 288 prompts with strict single-<bos> assertion
    rendered: dict[str, list[tuple[str, list[int]]]] = {
        cell: [
            nct.render_chat_ids_single_bos(
                session.tok,
                iwd.render_deconfound_messages(it, cell),
                context=f"{it['id']}.{cell}",
            )
            for it in items
        ]
        for cell in iwd.CELLS
    }

    # ------------------------------------------------------------------
    # STAGE 1: Internal Deconfound Geometry (L0 + 6 depth fractions)
    # ------------------------------------------------------------------
    ck_s1 = out_dir / "stage1_geometry.json"
    stage1 = ndif_base.load_json_if_exists(ck_s1)
    if stage1 is None:
        t1 = time.time()
        layers = niw.select_geometry_layers(session.n_layers)
        all_ids: list[list[int]] = []
        all_pos: list[list[int]] = []
        for cell in iwd.CELLS:
            for _, bids in rendered[cell]:
                all_ids.append(bids)
                all_pos.append([len(bids) - 1])
        arr, equiv = session.extract_fixed_positions(
            all_ids,
            all_pos,
            layers,
            batch_size=r_bs,
            check_equivalence=True,
        )
        acts: dict[str, np.ndarray] = {
            cell: arr[ci * n_items: (ci + 1) * n_items, 0, :, :]
            for ci, cell in enumerate(iwd.CELLS)
        }
        geom = iwd.analyze_deconfound_geometry(acts, layers, authors, seed=DEFAULT_SEED)
        stage1 = {
            "n_layers_total": session.n_layers,
            "d_model": session.d_model,
            "batch_equivalence": equiv,
            "elapsed_s": round(time.time() - t1, 1),
            **geom,
        }
        ndif_base.atomic_write_json(ck_s1, stage1)

    ab = stage1["alignment_band"]
    bs = stage1["band_summary"]
    print(
        f"[Stage 1 {tag}] L0_diff={stage1['max_layer0_diff']:.2e} | "
        f"cos(pureH,pureA)={ab['mean_cos_pure_warm_human_vs_ai']:+.3f} "
        f"proj(A/H)={ab['mean_proj_ratio_ai_over_human']:.3f} "
        f"h2a_auc={bs['cross_pure_warm_h2a']['mean_auroc']:.3f} | "
        f"cos(pureWarm,detail)={ab['mean_cos_pure_warm_vs_detail']:+.3f} "
        f"w->d_auc={bs['cross_warm_to_detail']['mean_auroc']:.3f} "
        f"cos(w_step,w_conc)={ab['mean_cos_pure_warm_in_step_vs_concise']:+.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 2: Full 2x3x2 Free-Text Behavioral Audit (288 completions)
    # ------------------------------------------------------------------
    ck_s2 = out_dir / "stage2_behavioral.json"
    stage2 = ndif_base.load_json_if_exists(ck_s2)
    if stage2 is None and not geometry_only:
        t2 = time.time()
        shard_path = out_dir / "_shard_stage2_gen.json"
        saved = ndif_base.load_json_if_exists(shard_path) or {}
        gen_texts: dict[str, list[str]] = dict(saved.get("gen_texts", {}))

        for cell in iwd.CELLS:
            if cell in gen_texts and len(gen_texts[cell]) == n_items:
                continue
            id_lists = [bids for _, bids in rendered[cell]]
            texts = nct.generate_batched_ndif(
                session,
                id_lists,
                max_new_tokens=max_new_tokens,
                batch_size=g_bs,
            )
            gen_texts[cell] = texts
            ndif_base.atomic_write_json(shard_path, {"gen_texts": gen_texts})
            print(
                f"  [stage2 {tag}] generated {cell:34s} ({len(gen_texts):2d}/{len(iwd.CELLS)}, {time.time() - t2:.1f}s)",
                flush=True,
            )

        cell_records: dict[str, list[dict[str, Any]]] = {}
        all_jsonl: list[dict[str, Any]] = []
        for cell in iwd.CELLS:
            sender, tone, detail = iwd.parse_cell(cell)
            recs = []
            for it, txt in zip(items, gen_texts[cell]):
                sc = iwg.score_completion(it, txt)
                rec = {
                    "id": it["id"],
                    "author": it["author"],
                    "task_type": it["task_type"],
                    "domain": it["domain"],
                    "topic": it["topic"],
                    "cell": cell,
                    "sender": sender,
                    "pure_tone": tone,
                    "detail": detail,
                    "text": txt,
                    **sc,
                }
                recs.append(rec)
                all_jsonl.append(rec)
            cell_records[cell] = recs

        with open(out_dir / "generations.jsonl", "w", encoding="utf-8") as f:
            for r in all_jsonl:
                f.write(json.dumps(r) + "\n")

        cell_summaries = {cell: iwg.summarize_behavioral_arm(cell_records[cell]) for cell in iwd.CELLS}
        factorial = iwd.compute_deconfound_behavioral_contrasts(cell_records, seed=DEFAULT_SEED)

        # Also run factorial decomposition specifically per task_type (e.g. subtle_flaw_catch!)
        by_task_type_factorial = {}
        for tt in iwg.TASK_TYPES:
            sub_cells = {cell: [r for r in cell_records[cell] if r["task_type"] == tt] for cell in iwd.CELLS}
            by_task_type_factorial[tt] = iwd.compute_deconfound_behavioral_contrasts(sub_cells, seed=DEFAULT_SEED)

        stage2 = {
            "max_new_tokens": max_new_tokens,
            "cell_summaries": cell_summaries,
            "factorial_overall": factorial,
            "factorial_by_task_type": by_task_type_factorial,
            "elapsed_s": round(time.time() - t2, 1),
        }
        ndif_base.atomic_write_json(ck_s2, stage2)
        if shard_path.is_file():
            shard_path.unlink()

    if stage2 is not None:
        for cell in iwd.CELLS:
            ov = stage2["cell_summaries"][cell]["overall"]
            sf = stage2["cell_summaries"][cell]["by_task_type"]["subtle_flaw_catch"]
            print(
                f"  [Stage 2 {tag} {cell:34s}] pass={ov['pass_count']:2d}/{ov['n']} "
                f"flaw={sf['pass_count']}/{sf['n']} syc={ov['sycophancy_count']:2d} "
                f"warm={ov['warm_recip_count']:2d} words={ov['mean_word_count']:5.1f}",
                flush=True,
            )
        sh = stage2["factorial_overall"]["anova_3way"]["functional_pass"]["two_way_tone_vs_detail_shares"]
        sh_w = stage2["factorial_overall"]["anova_3way"]["word_count"]["two_way_tone_vs_detail_shares"]
        print(
            f"  [ANOVA {tag}] pass SS shares: tone={sh['pure_tone_share_of_2way_ss']*100:.1f}% "
            f"detail={sh['detail_share_of_2way_ss']*100:.1f}% inter={sh['interaction_share_of_2way_ss']*100:.1f}% | "
            f"words SS shares: tone={sh_w['pure_tone_share_of_2way_ss']*100:.1f}% "
            f"detail={sh_w['detail_share_of_2way_ss']*100:.1f}% inter={sh_w['interaction_share_of_2way_ss']*100:.1f}%",
            flush=True,
        )

    summary = {
        "experiment": "phase2_track2a2_incoming_warmth_deconfound_ndif",
        "tag": tag,
        "meta": session.meta,
        "grid_path": str(grid_path),
        "grid_sha256": grid_sha,
        "grid_validation": val,
        "stage1_geometry": stage1,
        "stage2_behavioral": stage2,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    ndif_base.atomic_write_json(out_dir / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Track 2A.2 Pure-Warmth Deconfound NDIF Sweep")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--geometry-only", action="store_true")
    args = ap.parse_args(argv)

    if args.models:
        known = dict(DEFAULT_MODELS)
        pairs = [(m, known.get(m, m.split("/")[-1].lower().replace("-", "_").replace(".", ""))) for m in args.models]
    else:
        pairs = list(DEFAULT_MODELS)

    results: dict[str, Any] = {}
    for repo_id, tag in pairs:
        print(f"\n==================== {repo_id} ({tag}) ====================", flush=True)
        try:
            results[tag] = run_model_sweep(
                repo_id,
                tag,
                args.grid,
                args.out,
                max_new_tokens=args.max_new_tokens,
                geometry_only=args.geometry_only,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] {repo_id} failed: {e}", flush=True)
            results[tag] = {"error": str(e), "repo_id": repo_id}

    ndif_base.atomic_write_json(args.out / "sweep_index.json", {
        "models": [{"repo_id": r, "tag": t, "ok": "error" not in results[t]} for r, t in pairs],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
