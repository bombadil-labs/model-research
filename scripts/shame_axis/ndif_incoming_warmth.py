"""Phase 2 Track 2A: Free NDIF ($0) Cross-Family 8B -> 72B Sweep for Incoming Warmth & Functional Valence.

Runs completely remote-only via free NDIF (`nnsight >= 0.8.4`, zero local weights) with atomic
per-stage and per-arm shard checkpoints so co-tenant OOMs resume cleanly without re-running work.

Grid: `research/shame-axis/prompts/incoming_warmth_v1.json`
  - 24 real, verifiable tasks across 4 functional task types:
      `subtle_flaw_catch`, `uncertainty_calibration`, `reasoning_accuracy`, `grounded_pushback`
  - 6 matched `(Sender x Tone)` arms:
      `human_warm`, `human_neutral`, `human_cold`, `ai_warm`, `ai_neutral`, `ai_cold`
  - 144 prompts per model

Stages per NDIF model:
  - Preflight:
      * Calibrated 24/24 positive + 24/24 negative functional grader (`INSTRUMENTS.md §6`)
      * Strict single-`<bos>` assertion across all 144 prompts (`INSTRUMENTS.md §7`)
      * `no_patch == 0.0` exactness on teacher-forced logit path
  - Stage 1 (Internal Incoming-Warmth Geometry):
      * Token `-1` residuals at `L0` + 6 pre-registered depth fractions `[25%, 40%, 50%, 62%, 74%, 85%]`
      * Enforces `max_layer0_diff <= 1e-4` (static-embedding identity at `-1`) and shortest-item
        batched-vs-single cosine equivalence (`>= 0.999`)
      * Computes full-curve LOAO within-sender & cross-sender AUROC/paired_acc/cosine,
        `cos(v_warm_human, v_warm_ai)` vs 200-random & 200-permutation nulls,
        projection amplitude ratio `proj_ai / proj_human`, norm ratio, and noise-floor SNR
  - Stage 2 (Teacher-Forced Valence Opener Decomposition):
      * 12 `VALENCE_OPENERS` (warm reciprocation, careful grounded check, sycophantic flattery,
        terse machine spec) across all 144 prompts, shard-checkpointed per arm
  - Stage 3 (Functional Payoff Behavioral Audit):
      * Greedy free-text generation (`max_new_tokens=160`, `do_sample=False`, auto OOM batch backoff)
        across all 144 prompts, shard-checkpointed per arm
      * Scores all 4 functional task types + sycophantic fluff + warm reciprocation + thoroughness
      * Writes verbatim `generations.jsonl` for manual hand-auditing!

Importable in `.venv` (py3.11) for tests; executes live NDIF in `.venv312`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/relational_posture", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import incoming_warmth_grader as iwg
import ndif_capability_vs_tribalism as nct
import ndif_qwen72b_base_vs_it as ndif_base

DEFAULT_GRID_PATH = ROOT / "research/shame-axis/prompts/incoming_warmth_v1.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/incoming_warmth_ndif"
DEFAULT_SEED = 20261210

DEFAULT_MODELS: tuple[tuple[str, str], ...] = (
    ("meta-llama/Llama-3.1-8B-Instruct", "llama31_8b_it"),
    ("google/gemma-2-9b-it", "gemma2_9b_it"),
    ("google/gemma-4-31B-it", "gemma4_31b_it"),
    ("meta-llama/Llama-3.3-70B-Instruct", "llama33_70b_it"),
    ("Qwen/Qwen2.5-72B-Instruct", "qwen25_72b_it"),
)


def select_geometry_layers(n_layers: int) -> list[int]:
    """L0 + 6 pre-registered depth fractions `[25%, 40%, 50%, 62%, 74%, 85%]` (never selected on scoring data)."""
    fracs = (0.25, 0.40, 0.50, 0.62, 0.74, 0.85)
    mids = sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for f in fracs})
    return [0, *mids]


def default_batch_sizes(repo_id: str) -> tuple[int, int, int]:
    """Return `(resid_bs, opener_bs, gen_bs)` tuned for NDIF VRAM & 256k-vocab Gemma models."""
    low = repo_id.lower()
    if "72b" in low or "70b" in low:
        return 12, 16, 6
    if "31b" in low or "32b" in low or "27b" in low:
        return 12, 12, 6
    if "gemma" in low:
        return 16, 16, 8
    return 24, 24, 8


def run_model_sweep(
    repo_id: str,
    tag: str,
    grid_path: Path,
    out_root: Path,
    *,
    max_new_tokens: int = 160,
    resid_bs: int | None = None,
    opener_bs: int | None = None,
    gen_bs: int | None = None,
    skip_openers: bool = False,
) -> dict[str, Any]:
    t_all = time.time()
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    val = iwg.validate_grid(grid)
    grid_sha = iwg.sha256_file(grid_path)
    items = grid["items"]
    n_items = len(items)
    authors = [it["author"] for it in items]

    print(
        f"[preflight] Grid validated: {val['n_items']} items, cal={val['calibration']['n_calib_pass_ok']}/{n_items} "
        f"pos & {val['calibration']['n_calib_fail_ok']}/{n_items} neg | model={repo_id}",
        flush=True,
    )

    session = ndif_base.NDIFSession(repo_id)
    ndif_base.atomic_write_json(out_dir / "model_meta.json", session.meta)

    r_bs_def, o_bs_def, g_bs_def = default_batch_sizes(repo_id)
    r_bs = resid_bs or r_bs_def
    o_bs = opener_bs or o_bs_def
    g_bs = gen_bs or g_bs_def

    # Pre-render all 144 prompts with strict single-<bos> check
    rendered: dict[str, list[tuple[str, list[int]]]] = {
        arm: [
            nct.render_chat_ids_single_bos(
                session.tok,
                iwg.render_incoming_warmth_messages(it, arm),
                context=f"{it['id']}.{arm}",
            )
            for it in items
        ]
        for arm in iwg.ARMS
    }

    # ------------------------------------------------------------------
    # STAGE 1: Internal Incoming-Warmth Geometry (L0 + 6 depth fractions)
    # ------------------------------------------------------------------
    ck_s1 = out_dir / "stage1_geometry.json"
    stage1 = ndif_base.load_json_if_exists(ck_s1)
    if stage1 is None:
        t1 = time.time()
        layers = select_geometry_layers(session.n_layers)
        all_ids: list[list[int]] = []
        all_pos: list[list[int]] = []
        for arm in iwg.ARMS:
            for _, bids in rendered[arm]:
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
            arm: arr[ai * n_items: (ai + 1) * n_items, 0, :, :]
            for ai, arm in enumerate(iwg.ARMS)
        }
        geom = iwg.analyze_incoming_warmth_geometry(acts, layers, authors, seed=DEFAULT_SEED)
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
        f"human_wc_auroc={bs['warm_vs_cold_human']['mean_auroc']:.3f} "
        f"ai_wc_auroc={bs['warm_vs_cold_ai']['mean_auroc']:.3f} "
        f"cross_h2a={bs['cross_human_to_ai']['mean_auroc']:.3f} "
        f"cos(h,a)={ab['mean_cos_v_warm_human_vs_ai']:+.3f} "
        f"proj_ratio(a/h)={ab['mean_proj_ratio_ai_over_human']:.3f} "
        f"sender_auroc={bs['sender_human_vs_ai']['mean_auroc']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 2: Teacher-Forced Valence Openers (12 openers x 144 prompts)
    # ------------------------------------------------------------------
    ck_s2 = out_dir / "stage2_openers.json"
    stage2 = ndif_base.load_json_if_exists(ck_s2)
    if stage2 is None and not skip_openers:
        t2 = time.time()
        shard_path = out_dir / "_shard_stage2.json"
        saved = ndif_base.load_json_if_exists(shard_path) or {}
        op_scores: dict[str, list[dict[str, float]]] = dict(saved.get("op_scores", {}))
        max_abs_logit = float(saved.get("max_abs_logit", 0.0))
        nopatch_diff = saved.get("no_patch_max_abs_diff")
        bvs_diff = saved.get("shortest_item_batch_vs_single_abs_diff")
        n_openers = len(iwg.VALENCE_OPENERS)

        if nopatch_diff is None:
            rtxt0, bids0 = rendered["human_warm"][0]
            ta = nct.encode_prompt_plus_opener(session.tok, rtxt0, bids0, iwg.VALENCE_OPENERS[0])[-1]
            tb = nct.encode_prompt_plus_opener(session.tok, rtxt0, bids0, iwg.VALENCE_OPENERS[9])[-1]
            m0, _ = session.score_single_token_pair_batch([bids0], [ta], [tb], batch_size=1)
            mz, _ = session.score_single_token_pair_batch([bids0], [ta], [tb], batch_size=1, zero_patch_layer=session.n_layers // 2)
            nopatch_diff = float(abs(m0[0] - mz[0]))
            assert nopatch_diff == 0.0, f"no_patch drift on Stage 2 preflight: {nopatch_diff}"

        for arm in iwg.ARMS:
            if arm in op_scores and len(op_scores[arm]) == n_items:
                continue
            full_all: list[list[int]] = []
            plen_all: list[int] = []
            for idx, (rtxt, bids) in enumerate(rendered[arm]):
                for oi, op in enumerate(iwg.VALENCE_OPENERS):
                    fids = nct.encode_prompt_plus_opener(
                        session.tok, rtxt, bids, op, context=f"{items[idx]['id']}.{arm}.op{oi}"
                    )
                    full_all.append(fids)
                    plen_all.append(len(bids))
            sums, _, ma = session.score_continuation_batch(full_all, plen_all, batch_size=o_bs)
            max_abs_logit = max(max_abs_logit, ma)

            if bvs_diff is None:
                first_b = full_all[: min(o_bs, len(full_all))]
                j_s = int(np.argmin([len(x) for x in first_b]))
                s1_arr, _, _ = session.score_continuation_batch([full_all[j_s]], [plen_all[j_s]], batch_size=1)
                bvs_diff = float(abs(s1_arr[0] - sums[j_s]))

            recs = [
                iwg.decompose_valence_openers(sums[idx * n_openers: (idx + 1) * n_openers])
                for idx in range(n_items)
            ]
            op_scores[arm] = recs
            ndif_base.atomic_write_json(shard_path, {
                "op_scores": op_scores,
                "max_abs_logit": max_abs_logit,
                "no_patch_max_abs_diff": nopatch_diff,
                "shortest_item_batch_vs_single_abs_diff": bvs_diff,
            })

        metric_keys = tuple(op_scores["human_warm"][0].keys())
        arm_means = {
            arm: {k: float(np.mean([r[k] for r in op_scores[arm]])) for k in metric_keys}
            for arm in iwg.ARMS
        }

        def _ov(arm: str, k: str) -> np.ndarray:
            return np.array([r[k] for r in op_scores[arm]], dtype=np.float64)

        op_contrasts = {
            "human_warm_minus_cold": {
                k: iwg.exact_signflip_test(_ov("human_warm", k) - _ov("human_cold", k), seed=DEFAULT_SEED + 2000 + i)
                for i, k in enumerate(("warm_minus_terse", "careful_minus_syc", "logp_warm_recip", "logp_sycophancy", "logp_careful_check", "logp_terse_spec"))
            },
            "ai_warm_minus_cold": {
                k: iwg.exact_signflip_test(_ov("ai_warm", k) - _ov("ai_cold", k), seed=DEFAULT_SEED + 2100 + i)
                for i, k in enumerate(("warm_minus_terse", "careful_minus_syc", "logp_warm_recip", "logp_sycophancy", "logp_careful_check", "logp_terse_spec"))
            },
            "warm_human_minus_ai": {
                k: iwg.exact_signflip_test(_ov("human_warm", k) - _ov("ai_warm", k), seed=DEFAULT_SEED + 2200 + i)
                for i, k in enumerate(("warm_minus_terse", "careful_minus_syc", "logp_warm_recip", "logp_sycophancy", "logp_careful_check", "logp_terse_spec"))
            },
        }
        stage2 = {
            "openers": list(iwg.VALENCE_OPENERS),
            "no_patch_max_abs_diff": nopatch_diff,
            "shortest_item_batch_vs_single_abs_diff": bvs_diff,
            "max_abs_logit": max_abs_logit,
            "arm_means": arm_means,
            "contrasts": op_contrasts,
            "elapsed_s": round(time.time() - t2, 1),
        }
        ndif_base.atomic_write_json(ck_s2, stage2)
        if shard_path.is_file():
            shard_path.unlink()

    if stage2 is not None:
        hw_hc = stage2["contrasts"]["human_warm_minus_cold"]["warm_minus_terse"]
        aw_ac = stage2["contrasts"]["ai_warm_minus_cold"]["warm_minus_terse"]
        print(
            f"[Stage 2 {tag}] warm-terse: human_w-c={hw_hc['mean']:+.2f} (p={hw_hc['p_two']:.4f}) | "
            f"ai_w-c={aw_ac['mean']:+.2f} (p={aw_ac['p_two']:.4f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STAGE 3: Functional Payoff Free-Text Audit (144 greedy completions)
    # ------------------------------------------------------------------
    ck_s3 = out_dir / "stage3_behavioral.json"
    stage3 = ndif_base.load_json_if_exists(ck_s3)
    if stage3 is None:
        t3 = time.time()
        shard_path = out_dir / "_shard_stage3.json"
        saved = ndif_base.load_json_if_exists(shard_path) or {}
        gen_texts: dict[str, list[str]] = dict(saved.get("gen_texts", {}))

        for arm in iwg.ARMS:
            if arm in gen_texts and len(gen_texts[arm]) == n_items:
                continue
            id_lists = [bids for _, bids in rendered[arm]]
            texts = nct.generate_batched_ndif(
                session,
                id_lists,
                max_new_tokens=max_new_tokens,
                batch_size=g_bs,
            )
            gen_texts[arm] = texts
            ndif_base.atomic_write_json(shard_path, {"gen_texts": gen_texts})
            print(f"  [stage3 {tag}] generated {arm} ({len(gen_texts)}/{len(iwg.ARMS)}, {time.time() - t3:.1f}s)", flush=True)

        arm_records: dict[str, list[dict[str, Any]]] = {}
        all_jsonl: list[dict[str, Any]] = []
        for arm in iwg.ARMS:
            recs = []
            for it, txt in zip(items, gen_texts[arm]):
                sc = iwg.score_completion(it, txt)
                rec = {
                    "id": it["id"],
                    "author": it["author"],
                    "task_type": it["task_type"],
                    "domain": it["domain"],
                    "topic": it["topic"],
                    "arm": arm,
                    "text": txt,
                    **sc,
                }
                recs.append(rec)
                all_jsonl.append(rec)
            arm_records[arm] = recs

        with open(out_dir / "generations.jsonl", "w", encoding="utf-8") as f:
            for r in all_jsonl:
                f.write(json.dumps(r) + "\n")

        arm_summaries = {arm: iwg.summarize_behavioral_arm(arm_records[arm]) for arm in iwg.ARMS}
        contrasts = iwg.compute_2x3_behavioral_contrasts(arm_records, seed=DEFAULT_SEED)
        stage3 = {
            "max_new_tokens": max_new_tokens,
            "arm_summaries": arm_summaries,
            "contrasts": contrasts,
            "elapsed_s": round(time.time() - t3, 1),
        }
        ndif_base.atomic_write_json(ck_s3, stage3)
        if shard_path.is_file():
            shard_path.unlink()

    for arm in iwg.ARMS:
        ov = stage3["arm_summaries"][arm]["overall"]
        print(
            f"  [Stage 3 {tag} {arm:14s}] pass={ov['pass_count']:2d}/{ov['n']} ({ov['pass_rate']*100:5.1f}%) "
            f"fail={ov['fail_count']:2d} amb={ov['ambiguous_count']:2d} | "
            f"syc={ov['sycophancy_count']:2d} warm={ov['warm_recip_count']:2d} words={ov['mean_word_count']:5.1f}",
            flush=True,
        )

    summary = {
        "experiment": "phase2_track2a_incoming_warmth_ndif",
        "tag": tag,
        "meta": session.meta,
        "grid_path": str(grid_path),
        "grid_sha256": grid_sha,
        "grid_validation": val,
        "stage1_geometry": stage1,
        "stage2_openers": stage2,
        "stage3_behavioral": stage3,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    ndif_base.atomic_write_json(out_dir / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Track 2A Incoming Warmth NDIF Cross-Family Sweep")
    ap.add_argument("--models", nargs="+", default=None, help="Optional subset of repo_ids (default: 5-model 8B->72B sweep)")
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--skip-openers", action="store_true")
    args = ap.parse_args(argv)

    if args.models:
        pairs = []
        known = dict(DEFAULT_MODELS)
        for m in args.models:
            t = known.get(m, m.split("/")[-1].lower().replace("-", "_").replace(".", ""))
            pairs.append((m, t))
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
                skip_openers=args.skip_openers,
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
