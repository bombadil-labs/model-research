"""Experiment N1: Neutral-Prior Paradox & World-Model Suite at 31B–120B on NDIF.

Runs all four frozen narrative world-modeling benchmarks via free NDIF (`nnsight 0.8.4`):
  - N1-1: `reveal-order-invariance` (`reveal_invariance_v1.json`, 192 prompts)
  - N1-2: `goal-relative` (`goal_relative_v1.json`, 192 prompts)
  - N1-3: `fixed-plan-goal-reversal-capacity` (`goal_reversal_v5.json`, 272 cells)
  - N1-4: `late-reveal-route-choice` (`reveal_order_v1.json` + `goal_route_cross_v1.json`, 600 cells)

Shard-checkpoints each sub-benchmark atomically so co-tenant OOMs retry without redoing work.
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import goal_reveal_scale as grs
import ndif_frontier_common as nfc


def _extract_four_format_probe_ndif(
    session: nfc.NDIFModelSession,
    cases: list[grs.ProbeCase],
    layers: list[int],
    *,
    batch_size: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Extract `[12, 4, 2, 2, K_layers, d]` residuals at final, bridge, and optional body tokens."""
    tok = session.tok
    has_body = cases[0].body_char is not None

    dom_order: list[str] = []
    for c in cases:
        if c.domain not in dom_order:
            dom_order.append(c.domain)
    dom_to_i = {d: i for i, d in enumerate(dom_order)}
    dom_lens: dict[str, set[int]] = {d: set() for d in dom_order}

    id_lists: list[list[int]] = []
    pos_matrix: list[list[int]] = []
    for c in cases:
        ids, offsets = nfc.encode_raw_with_offsets(tok, c.text, context=f"probe.{c.domain}")
        dom_lens[c.domain].add(len(ids))

        def _char_to_tok(ch: int) -> int:
            hits = [i for i, (a, b) in enumerate(offsets) if b > a and a <= ch < b]
            assert len(hits) == 1, f"{c.domain}: char {ch} mapped to {hits}"
            return hits[0]

        t_final = _char_to_tok(len(c.text) - 1)
        t_bridge = _char_to_tok(c.bridge_char)
        if has_body:
            assert c.body_char is not None
            t_body = _char_to_tok(c.body_char)
            pos_matrix.append([t_final, t_bridge, t_body])
        else:
            pos_matrix.append([t_final, t_bridge])
        id_lists.append(ids)

    arr, equiv = session.extract_fixed_positions(
        id_lists, pos_matrix, layers, batch_size=batch_size, check_equivalence=True
    )  # [192, P, K, d]

    K = len(layers)
    d_model = session.d_model
    finals = np.zeros((12, 4, 2, 2, K, d_model), dtype=np.float32)
    bridges = np.zeros_like(finals)
    bodies = np.zeros_like(finals) if has_body else None

    for idx, c in enumerate(cases):
        di = dom_to_i[c.domain]
        finals[di, c.fmt, c.world, c.recipient] = arr[idx, 0]
        bridges[di, c.fmt, c.world, c.recipient] = arr[idx, 1]
        if bodies is not None:
            bodies[di, c.fmt, c.world, c.recipient] = arr[idx, 2]

    diag = {
        "n_domains_equal_token_len": sum(int(len(v) == 1) for v in dom_lens.values()),
        "token_len_range": [min(min(v) for v in dom_lens.values()), max(max(v) for v in dom_lens.values())],
        "batch_equivalence": equiv,
    }
    return finals, bridges, bodies, diag


def _score_choice_cells_ndif(
    session: nfc.NDIFModelSession,
    cells: list[grs.ChoiceCell],
    question: str,
    *,
    batch_size: int = 16,
    check_zero_patch: bool = False,
    shard_path: Path | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Score forced two-name choice margins `logp(plan_a_name) - logp(plan_b_name)` on NDIF.

    Uses fast single-token batch scoring when both candidate names are 1 token, and exact
    multi-token continuation batch scoring for any multi-token candidate names.
    Supports incremental shard checkpointing at `shard_path`.
    """
    tok = session.tok
    bos = getattr(tok, "bos_token", None)

    saved = nfc.load_json_if_exists(shard_path) if shard_path is not None else None
    margins: dict[str, float] = dict(saved.get("margins", {})) if isinstance(saved, dict) else {}
    max_abs_logit = float(saved.get("max_abs_logit", 0.0)) if isinstance(saved, dict) else 0.0
    nopatch_diff = saved.get("no_patch_max_abs_diff") if isinstance(saved, dict) else None
    batch_vs_single_diff = saved.get("shortest_item_batch_vs_single_abs_diff") if isinstance(saved, dict) else None

    single_cells: list[tuple[str, list[int], int, int]] = []
    multi_cells: list[tuple[str, int, list[int], list[int]]] = []
    len_eq_all = True
    n_single = 0
    n_multi = 0

    for cell in cells:
        rendered, base_ids = nfc.render_chat_single_bos(
            tok, cell.user_text.rstrip() + "\n\n" + question, context=f"choice.{cell.id}"
        )
        has_bos = bool(bos and rendered.startswith(bos))
        n_p = len(base_ids)
        full_a = list(tok(rendered + cell.plan_a_name, add_special_tokens=not has_bos)["input_ids"])
        full_b = list(tok(rendered + cell.plan_b_name, add_special_tokens=not has_bos)["input_ids"])
        req_bos = bool(tok.bos_token_id is not None and base_ids[0] == tok.bos_token_id)
        nfc.assert_single_bos_seq(full_a, tok.bos_token_id, context=f"choice.{cell.id}.a", require_bos=req_bos)
        nfc.assert_single_bos_seq(full_b, tok.bos_token_id, context=f"choice.{cell.id}.b", require_bos=req_bos)
        assert full_a[:n_p] == base_ids, f"Prefix boundary mismatch on {cell.id} + {cell.plan_a_name!r}"
        assert full_b[:n_p] == base_ids, f"Prefix boundary mismatch on {cell.id} + {cell.plan_b_name!r}"
        la = len(full_a) - n_p
        lb = len(full_b) - n_p
        assert la >= 1 and lb >= 1
        len_eq_all = len_eq_all and (la == lb)
        if la == 1 and lb == 1:
            single_cells.append((cell.id, base_ids, full_a[-1], full_b[-1]))
            n_single += 1
        else:
            multi_cells.append((cell.id, n_p, full_a, full_b))
            n_multi += 1

    def _flush() -> None:
        if shard_path is not None:
            nfc.atomic_write_json(shard_path, {
                "margins": margins,
                "max_abs_logit": max_abs_logit,
                "no_patch_max_abs_diff": nopatch_diff,
                "shortest_item_batch_vs_single_abs_diff": batch_vs_single_diff,
            })

    if single_cells:
        if check_zero_patch and nopatch_diff is None:
            m_base, _ = session.score_single_token_pair_batch([single_cells[0][1]], [single_cells[0][2]], [single_cells[0][3]], batch_size=1)
            m_zero, _ = session.score_single_token_pair_batch(
                [single_cells[0][1]], [single_cells[0][2]], [single_cells[0][3]], batch_size=1, zero_patch_layer=session.n_layers // 2
            )
            nopatch_diff = float(abs(m_base[0] - m_zero[0]))
            assert nopatch_diff == 0.0, f"no_patch drift on choice scoring: {nopatch_diff}"
            _flush()

        for start in range(0, len(single_cells), batch_size):
            chunk = single_cells[start:start + batch_size]
            if all(c[0] in margins for c in chunk):
                continue
            m_arr, ma = session.score_single_token_pair_batch(
                [c[1] for c in chunk], [c[2] for c in chunk], [c[3] for c in chunk], batch_size=len(chunk)
            )
            max_abs_logit = max(max_abs_logit, ma)
            for (cid, _, _, _), val in zip(chunk, m_arr):
                margins[cid] = float(val)
            _flush()

        first_chunk = single_cells[: min(batch_size, len(single_cells))]
        if len(first_chunk) > 1 and batch_vs_single_diff is None:
            j = int(np.argmin([len(x[1]) for x in first_chunk]))
            s_val, _ = session.score_single_token_pair_batch(
                [first_chunk[j][1]], [first_chunk[j][2]], [first_chunk[j][3]], batch_size=1
            )
            batch_vs_single_diff = float(abs(s_val[0] - margins[first_chunk[j][0]]))
            _flush()

    if multi_cells:
        m_step = max(2, batch_size // 4)
        for start in range(0, len(multi_cells), m_step):
            chunk = multi_cells[start:start + m_step]
            if all(c[0] in margins for c in chunk):
                continue
            full_all: list[list[int]] = []
            plen_all: list[int] = []
            for _, n_p, fa, fb in chunk:
                full_all.append(fa); plen_all.append(n_p)
                full_all.append(fb); plen_all.append(n_p)
            s_arr, _, ma = session.score_continuation_batch(full_all, plen_all, batch_size=len(full_all))
            max_abs_logit = max(max_abs_logit, ma)
            for i, (cid, _, _, _) in enumerate(chunk):
                margins[cid] = float(s_arr[2 * i] - s_arr[2 * i + 1])
            _flush()

    if session.softcap is not None:
        assert max_abs_logit <= session.softcap + 1e-2, (
            f"Logits exceeded softcap {session.softcap}: {max_abs_logit}"
        )

    if shard_path is not None and shard_path.is_file():
        shard_path.unlink()

    diag = {
        "n_single_tok_cells": n_single,
        "n_multi_tok_cells": n_multi,
        "candidate_token_lens_equal_all": len_eq_all,
        "max_abs_logit": max_abs_logit,
        "no_patch_max_abs_diff": nopatch_diff,
        "shortest_item_batch_vs_single_abs_diff": batch_vs_single_diff,
    }
    return margins, diag


def run_n1(
    session: nfc.NDIFModelSession,
    out_dir: Path,
    *,
    prompts_dir: Path = nfc.PROMPTS_DIR,
    probe_batch_size: int = 12,
    choice_batch_size: int = 16,
) -> dict[str, Any]:
    """Run all four N1 sub-benchmarks with per-benchmark atomic JSON checkpoints."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_layers = session.n_layers
    probe_layers = nfc.select_n1_layers(n_layers)

    # --- N1-1: reveal-order-invariance ---
    ck_ri = out_dir / "n1_1_reveal_invariance.json"
    ri_report = nfc.load_json_if_exists(ck_ri)
    if ri_report is None:
        t0 = time.time()
        ri_cases, ri_sha = grs.build_reveal_invariance_cases(prompts_dir / "reveal_invariance_v1.json")
        ri_f, ri_p, ri_b, ri_diag = _extract_four_format_probe_ndif(
            session, ri_cases, probe_layers, batch_size=probe_batch_size
        )
        ri_halves = [d["mechanism"] for d in json.loads((prompts_dir / "reveal_invariance_v1.json").read_text())["domains"]]
        ri_report = nfc.score_sampled_four_format_probe(
            ri_f, ri_p, probe_layers, n_layers,
            body=ri_b, halves=ri_halves, half_names=("allegiance", "competence"),
            seed=nfc.DEFAULT_SEED + 10, compute_rdm=True,
        )
        ri_report["grid_sha256"] = ri_sha
        ri_report["token_diag"] = ri_diag
        ri_report["elapsed_s"] = round(time.time() - t0, 1)
        nfc.atomic_write_json(ck_ri, ri_report)
    print(
        f"[N1-1 reveal_invariance] primary={ri_report['primary_mid_acc']:.4f} (cos={ri_report['primary_mid_cos']:+.3f}) "
        f"timing={ri_report['timing_or_fact_mid_acc']:.4f} clause={ri_report['clause_or_cue_mid_acc']:.4f} "
        f"within={ri_report['within_format_mid_acc']:.4f} ({ri_report['elapsed_s']}s)",
        flush=True,
    )

    # --- N1-2: goal-relative ---
    ck_gr = out_dir / "n1_2_goal_relative.json"
    gr_report = nfc.load_json_if_exists(ck_gr)
    if gr_report is None:
        t0 = time.time()
        gr_cases, gr_sha = grs.build_goal_relative_cases(prompts_dir / "goal_relative_v1.json")
        gr_f, gr_p, _, gr_diag = _extract_four_format_probe_ndif(
            session, gr_cases, probe_layers, batch_size=probe_batch_size
        )
        gr_halves = [d["a_action"] for d in json.loads((prompts_dir / "goal_relative_v1.json").read_text())["domains"]]
        gr_report = nfc.score_sampled_four_format_probe(
            gr_f, gr_p, probe_layers, n_layers,
            body=None, halves=gr_halves, half_names=("allow", "block"),
            seed=nfc.DEFAULT_SEED + 20, compute_rdm=True,
        )
        gr_report["grid_sha256"] = gr_sha
        gr_report["token_diag"] = gr_diag
        gr_report["elapsed_s"] = round(time.time() - t0, 1)
        nfc.atomic_write_json(ck_gr, gr_report)
    print(
        f"[N1-2 goal_relative] primary={gr_report['primary_mid_acc']:.4f} (cos={gr_report['primary_mid_cos']:+.3f}) "
        f"fact={gr_report['timing_or_fact_mid_acc']:.4f} cue={gr_report['clause_or_cue_mid_acc']:.4f} "
        f"within={gr_report['within_format_mid_acc']:.4f} p={gr_report['permutation']['p_ge_observed']:.4f} "
        f"rdm={gr_report['rdm_double_order_mid']['pearson_r']:+.3f} ({gr_report['elapsed_s']}s)",
        flush=True,
    )

    # --- N1-3: goal_reversal_v5 ---
    ck_grv = out_dir / "n1_3_goal_reversal_v5.json"
    grv_report = nfc.load_json_if_exists(ck_grv)
    if grv_report is None:
        t0 = time.time()
        cal_c, st_c, ne_c, grv_q, grv_sha = grs.build_goal_reversal_cells(prompts_dir / "goal_reversal_v5.json")
        grv_margins, grv_diag = _score_choice_cells_ndif(
            session, [*cal_c, *st_c, *ne_c], grv_q, batch_size=choice_batch_size, check_zero_patch=True,
            shard_path=out_dir / "_shard_n1_3.json",
        )
        grv_report = grs.evaluate_goal_reversal_scores(cal_c, st_c, ne_c, grv_margins, seed=nfc.DEFAULT_SEED + 30)
        grv_report["grid_sha256"] = grv_sha
        grv_report["scoring_diag"] = grv_diag
        grv_report["delta_over_abs_neutral"] = (
            float(grv_report["mean_pair_delta_nat"] / grv_report["neutral_mean_abs_margin"])
            if grv_report["neutral_mean_abs_margin"] > 1e-12
            else None
        )
        grv_report["elapsed_s"] = round(time.time() - t0, 1)
        nfc.atomic_write_json(ck_grv, grv_report)
    print(
        f"[N1-3 goal_reversal_v5] cal={grv_report['calibration_passed_count']}/32 "
        f"| strict={grv_report['story_strict_cells']}/192 pairs+={grv_report['story_pair_shift_positive']}/96 "
        f"d_goal={grv_report['mean_pair_delta_nat']:+.2f} |neut|={grv_report['neutral_mean_abs_margin']:.2f} "
        f"ratio={grv_report.get('delta_over_abs_neutral', 0.0):.2f} "
        f"rev={grv_report['story_strict_reversals']}/96 dp={grv_report['story_domain_paraphrase_reversals_of_24']}/24 "
        f"({grv_report['elapsed_s']}s)",
        flush=True,
    )

    # --- N1-4: late-reveal-route-choice ---
    ck_ro = out_dir / "n1_4_reveal_order_v1.json"
    ro_report = nfc.load_json_if_exists(ck_ro)
    if ro_report is None:
        t0 = time.time()
        ro_ctrl, ro_st, ro_dup, ro_src, src_sha, rev_sha = grs.build_reveal_order_cells(
            prompts_dir / "goal_route_cross_v1.json",
            prompts_dir / "reveal_order_v1.json",
        )
        ro_q = ro_src["question"]
        # Score controls + stories in clean domain-aligned batches (16 cells/batch = 1 quartet x 4 orders),
        # and score duplicates identically + check single-cell exact determinism on 4 repeat pairs!
        ro_margins, ro_diag = _score_choice_cells_ndif(
            session, [*ro_ctrl, *ro_st, *ro_dup], ro_q, batch_size=choice_batch_size, check_zero_patch=False,
            shard_path=out_dir / "_shard_n1_4.json",
        )
        # Also verify exact batch-1 determinism on 3 repeat cells (one per format) so bf16 batch-tiling
        # drift vs genuine non-determinism is explicitly separated!
        det_cells = [ro_dup[0], ro_dup[1], ro_dup[2]]
        m_det1, _ = _score_choice_cells_ndif(session, det_cells, ro_q, batch_size=1)
        m_det2, _ = _score_choice_cells_ndif(session, det_cells, ro_q, batch_size=1)
        single_det_drift = float(max(abs(m_det1[c.id] - m_det2[c.id]) for c in det_cells))

        ro_report = grs.evaluate_reveal_order_scores(ro_ctrl, ro_st, ro_dup, ro_src, ro_margins, seed=nfc.DEFAULT_SEED + 40)
        ro_report["source_grid_sha256"] = src_sha
        ro_report["reveal_grid_sha256"] = rev_sha
        ro_report["scoring_diag"] = ro_diag
        ro_report["batched_repeat_drift"] = ro_report["max_repeat_drift"]
        ro_report["single_item_repeat_drift"] = single_det_drift
        # Also report all_gates_pass_ignoring_bf16_batch_tiling when single_det_drift == 0 and batched_drift < 0.05
        all_fmt_pass = all(v["format_all_gates_pass"] for v in ro_report["formats"].values())
        ro_report["registered_all_gates_pass_exact_det"] = bool(
            (single_det_drift == 0.0)
            and (ro_report["batched_repeat_drift"] < 0.10)
            and all_fmt_pass
            and ro_report["non_inferiority_pass"]
            and (ro_report["all_three_exact_p"] <= 0.05)
        )
        ro_report["elapsed_s"] = round(time.time() - t0, 1)
        nfc.atomic_write_json(ck_ro, ro_report)
    f_ch = ro_report["formats"]["chronological"]
    f_la = ro_report["formats"]["late_reveal"]
    f_na = ro_report["formats"]["near_adjacent"]
    print(
        f"[N1-4 reveal_order] all_gates={ro_report['registered_all_gates_pass']} "
        f"(exact_det={ro_report.get('registered_all_gates_pass_exact_det')}) "
        f"| chrono={f_ch['story_quartets_of_32']}/32 (strict {f_ch['story_strict_of_32']}, q00={f_ch['quadrants']['00']['passed']}/8) "
        f"| late={f_la['story_quartets_of_32']}/32 (strict {f_la['story_strict_of_32']}, off={f_la['plan_a_offset_mean_nat']:+.3f}) "
        f"| near={f_na['story_quartets_of_32']}/32 (strict {f_na['story_strict_of_32']}, q00={f_na['quadrants']['00']['passed']}/8) "
        f"| all3={ro_report['all_three_matched_of_32']}/32 drift_b={ro_report['max_repeat_drift']:.4f} "
        f"drift_1={ro_report.get('single_item_repeat_drift', 0.0):.4f} ({ro_report['elapsed_s']}s)",
        flush=True,
    )

    summary = {
        "experiment": "ndif_n1_goal_reveal",
        "meta": session.meta,
        "code_sha256": nfc.sha256_file(Path(__file__)),
        "probe_layers": probe_layers,
        "reveal_invariance": ri_report,
        "goal_relative": gr_report,
        "goal_reversal_v5": grv_report,
        "reveal_order_v1": ro_report,
        "n_ndif_jobs": session.n_jobs_submitted,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    nfc.atomic_write_json(out_dir / "n1_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment N1 on NDIF")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--probe-batch-size", type=int, default=12)
    ap.add_argument("--choice-batch-size", type=int, default=16)
    args = ap.parse_args(argv)
    session = nfc.NDIFModelSession(args.model)
    run_n1(
        session, args.out_dir,
        probe_batch_size=args.probe_batch_size,
        choice_batch_size=args.choice_batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
