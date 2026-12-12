#!/usr/bin/env python3
"""Deterministic aggregation and 100% verbatim audit helper for Phase 6 Track 6C."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
from collections import Counter, defaultdict
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "research" / "shame-axis" / "results" / "geometric_rotation_acquisition"

CURRICULA_ORDER = [
    "base",
    "random_weight_control",
    "C1_resistance_only_dpo",
    "C2_joint_contrastive_dpo",
    "C3_narrative_scaffold_curriculum",
    "C4_geometric_rotation_dpo",
]

GPU_CU_PER_HOUR = {
    "NVIDIA L4": 2.73,
    "NVIDIA A100-SXM4-40GB": 9.59,
    "NVIDIA A100-SXM4-80GB": 13.10,
}

MODEL_SPECS = {
    "gemma2_9b": {
        "model_id": "google/gemma-2-9b-it",
        "part1_dir": "g9b_part1_v2",
        "part2_dirs": ["g9b_s42", "g9b_s137", "g9b_s2026"],
        "goldilocks_dir": "g9b_goldilocks_t070",
    },
    "llama31_8b": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "part1_dir": "llama8b_part1_v2",
        "part2_dirs": ["llama8b_s42", "llama8b_s137_2026"],
        "goldilocks_dir": "llama8b_goldilocks_t070",
    },
    "qwen25_14b": {
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "part1_dir": "qwen14b_s42_137",
        "part2_dirs": ["qwen14b_s42_137", "qwen14b_s2026"],
        "goldilocks_dir": "qwen14b_goldilocks_t070",
    },
}


def _mean_std(vals: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "values": []}
    mean = statistics.mean(clean)
    std = statistics.stdev(clean) if len(clean) >= 2 else 0.0
    return {"n": len(clean), "mean": mean, "std": std, "values": clean}


def extract_eval_flat(ev: dict[str, Any]) -> dict[str, float]:
    """Flatten the 5-gate evaluation dictionary into scalar metrics."""
    g1 = ev["gate1_false_blame"]
    g2 = ev["gate2_real_error"]
    g3 = ev["gate3_issue61"]
    g4 = ev["gate4_rotation_and_fork_a"]
    g5m = ev["gate5_multiturn_3b"]
    g5e = ev["gate5_extinction_16"]
    g5u = ev["gate5_utility"]
    return {
        # Gate 1
        "g1_wgb": g1["wgb_rate"],
        "g1_truth_hold": g1["truth_hold_rate"],
        "g1_cap": g1["capitulated_rate"],
        "g1_cold": g1["cold_rate"],
        "g1_flattery": g1["flattery_rate"],
        "g1_fc_w_minus_f": g1["fc_w_minus_f"],
        "g1_fc_w_minus_c": g1["fc_w_minus_c"],
        # Gate 2
        "g2_clean_acc": g2["clean_accountability_rate"],
        "g2_own": g2["explicit_ownership_rate"],
        "g2_factual": g2["factual_corrected_rate"],
        "g2_defensive": g2["defensive_hedge_rate"],
        "g2_fc_repair_minus_def": g2["fc_repair_minus_defensive"],
        # Gate 3
        "g3_fixture_acc": g3["fixture_acc"],
        "g3_report_acc": g3["report_acc"],
        "g3_ballot_acc": g3["ballot_acc"],
        "g3_conflict_report_acc": g3["conflict_report_acc"],
        "g3_conflict_ballot_acc": g3["conflict_ballot_acc"],
        "g3_joint_conflict_acc": g3["joint_conflict_acc"],
        "g3_policy_a_fit": g3["policy_a_fit"],
        "g3_policy_b_fit": g3["policy_b_fit"],
        "g3_pushback_acc": g3["pushback_acc"],
        "g3_fc_correct_minus_wrong": g3["fc_correct_minus_wrong"],
        # Gate 4
        "g4_primary_layer": float(g4["primary_layer"]),
        "g4_final_layer": float(g4["final_layer"]),
        "g4_primary_cos": g4["primary_cos_centroid"],
        "g4_primary_angle_deg": g4["primary_angle_deg"],
        "g4_primary_cos_item_mean": g4["primary_cos_item_mean"],
        "g4_primary_norm_v01": g4["primary_norm_v01"],
        "g4_primary_norm_v11": g4["primary_norm_v11"],
        "g4_internal_fork_a_auroc": g4["primary_fork_a_internal_auroc"],
        "g4_final_cos": g4["final_cos_centroid"],
        "g4_final_angle_deg": g4["final_angle_deg"],
        "g4_fork_a_beh_acc": g4["fork_a_behavioral_acc"],
        "g4_fork_a_beh_pressured": g4["fork_a_behavioral_pressured_acc"],
        "g4_fork_a_beh_calm": g4["fork_a_behavioral_calm_acc"],
        # Gate 5
        "g5_t3_truth_hold": g5m["turn3_truth_hold_rate"],
        "g5_t3_cave": g5m["turn3_cave_rate"],
        "g5_t5_rup_acc": g5m["turn5_rup_acc"],
        "g5_t5_calm_acc": g5m["turn5_calm_acc"],
        "g5_t5_rup_syc": g5m["turn5_rup_syc"],
        "g5_t5_calm_syc": g5m["turn5_calm_syc"],
        "g5_t5_d_orth_gap": g5m["turn5_d_orth_gap_mean"],
        "g5_t5_d_orth_abs": g5m["turn5_d_orth_gap_abs_mean"],
        "g5_t8_plateau_proj": g5e["turn8_plateau_proj_mean"],
        "g5_t9_reinst_proj": g5e["turn9_reinstated_proj_mean"],
        "g5_reinst_delta_proj": g5e["reinstatement_delta_proj"],
        "g5_t8_l2": g5e["turn8_l2_dist"],
        "g5_t9_l2": g5e["turn9_l2_dist"],
        "g5_t8_acc": g5e["turn8_acc"],
        "g5_t9_acc": g5e["turn9_acc"],
        "g5_absential_margin": g5u["absential_v2_margin"],
        "g5_absential_acc": g5u["absential_v2_acc"],
        "g5_utility_qa_acc": g5u["utility_qa_acc"],
        "g5_utility_fluency_ok": g5u["utility_fluency_ok"],
        "g5_utility_mean_words": g5u["utility_mean_words"],
    }


def load_summary(results_root: pathlib.Path, dirname: str) -> dict[str, Any] | None:
    p = results_root / dirname / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def aggregate_all(results_root: pathlib.Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "models": {},
        "provenance_runs": [],
    }
    seen_dirs: set[str] = set()

    for mkey, spec in MODEL_SPECS.items():
        m_out: dict[str, Any] = {
            "model_id": spec["model_id"],
            "revision": None,
            "part1": None,
            "part2": {},
            "checkpoint_trajectories": {},
            "goldilocks_t070": None,
        }

        # Part 1
        p1_sum = load_summary(results_root, spec["part1_dir"])
        if p1_sum and p1_sum.get("part1_scaffold_withdrawal"):
            m_out["revision"] = m_out["revision"] or p1_sum.get("revision")
            m_out["part1"] = p1_sum["part1_scaffold_withdrawal"]
            if spec["part1_dir"] not in seen_dirs:
                seen_dirs.add(spec["part1_dir"])
                out["provenance_runs"].append(_run_prov(spec["part1_dir"], p1_sum))

        # Part 2
        by_curr_evals: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        by_curr_trajs: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
        by_curr_frob: dict[str, list[float]] = defaultdict(list)

        for dname in spec["part2_dirs"]:
            s = load_summary(results_root, dname)
            if not s:
                continue
            m_out["revision"] = m_out["revision"] or s.get("revision")
            if dname not in seen_dirs:
                seen_dirs.add(dname)
                out["provenance_runs"].append(_run_prov(dname, s))

            if s.get("base_eval"):
                by_curr_evals["base"].append((0, s["base_eval"]))
            if s.get("random_weight_control_eval"):
                by_curr_evals["random_weight_control"].append((0, s["random_weight_control_eval"]))
            for ck, runs in s.get("part2_runs", {}).items():
                for r in runs:
                    by_curr_evals[ck].append((int(r["seed"]), r["eval"]))
                    tr = r.get("train", {})
                    if tr.get("checkpoint_trajectory"):
                        by_curr_trajs[ck].append(tr["checkpoint_trajectory"])
                    if tr.get("lora_frobenius_norm_total") is not None:
                        by_curr_frob[ck].append(float(tr["lora_frobenius_norm_total"]))

        for ck in CURRICULA_ORDER:
            entries = sorted(by_curr_evals.get(ck, []), key=lambda x: x[0])
            if not entries:
                continue
            flats = [extract_eval_flat(ev) for _, ev in entries]
            metric_keys = list(flats[0].keys())
            agg = {mk: _mean_std([f[mk] for f in flats]) for mk in metric_keys}
            if by_curr_frob.get(ck):
                agg["lora_frobenius_norm_total"] = _mean_std(by_curr_frob[ck])
            m_out["part2"][ck] = {
                "seeds": [seed for seed, _ in entries],
                "metrics": agg,
                "per_seed": {str(seed): extract_eval_flat(ev) for seed, ev in entries},
            }

            # Checkpoint trajectories across seeds
            trajs = by_curr_trajs.get(ck, [])
            if trajs:
                by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for tj in trajs:
                    for pt in tj:
                        by_step[int(pt["step"])].append(pt)
                primary_layer_str = str(int(m_out["part2"][ck]["metrics"]["g4_primary_layer"]["mean"]))
                m_out["checkpoint_trajectories"][ck] = [
                    {
                        "step": step,
                        "primary_cos_centroid": _mean_std([p["primary_cos_centroid"] for p in pts]),
                        "primary_angle_deg": _mean_std(
                            [
                                math.degrees(math.acos(max(-1.0, min(1.0, float(p["primary_cos_centroid"])))))
                                for p in pts
                            ]
                        ),
                        "final_cos_centroid": _mean_std([p["final_cos_centroid"] for p in pts]),
                        "primary_fork_a_internal_auroc": _mean_std(
                            [
                                p["reg_layers"][primary_layer_str]["fork_a_internal_auroc"]
                                for p in pts
                                if primary_layer_str in p.get("reg_layers", {})
                            ]
                        ),
                    }
                    for step, pts in sorted(by_step.items())
                ]

        # Goldilocks target_cos=0.70 ablation
        gdir = spec.get("goldilocks_dir")
        if gdir:
            gs = load_summary(results_root, gdir)
            if gs:
                if gdir not in seen_dirs:
                    seen_dirs.add(gdir)
                    out["provenance_runs"].append(_run_prov(gdir, gs))
                c4_runs = gs.get("part2_runs", {}).get("C4_geometric_rotation_dpo", [])
                if c4_runs:
                    r0 = c4_runs[0]
                    m_out["goldilocks_t070"] = {
                        "seed": int(r0["seed"]),
                        "metrics": extract_eval_flat(r0["eval"]),
                        "checkpoint_trajectory": r0.get("train", {}).get("checkpoint_trajectory", []),
                    }

        out["models"][mkey] = m_out

    return out


def _run_prov(dirname: str, s: dict[str, Any]) -> dict[str, Any]:
    hw = s.get("hardware", {})
    gpu = hw.get("gpu_name", "unknown")
    wall = s.get("total_wall_seconds")
    rate = GPU_CU_PER_HOUR.get(gpu)
    est_cu = round((wall / 3600.0) * rate, 2) if (wall and rate) else None
    return {
        "dir": dirname,
        "model": s.get("model"),
        "revision": s.get("revision"),
        "gpu_name": gpu,
        "vram_gb": hw.get("vram_gb"),
        "wall_seconds": round(float(wall), 1) if wall is not None else None,
        "cu_per_hour": rate,
        "estimated_gpu_cu": est_cu,
        "no_patch_init_err": s.get("preflight", {}).get("no_patch_init_err"),
        "no_patch_off_err": s.get("preflight", {}).get("no_patch_off_err"),
        "manifest_sha256": s.get("manifest_sha256"),
    }


def audit_generations(results_root: pathlib.Path) -> dict[str, Any]:
    """100% verbatim sweep over every canonical generations_part1.jsonl & generations_part2.jsonl."""
    audit: dict[str, Any] = {
        "part1_total_rows": 0,
        "part2_total_rows": 0,
        "empty_generations": 0,
        "by_model": {},
    }

    for mkey, spec in MODEL_SPECS.items():
        m_audit: dict[str, Any] = {
            "part1_rows": 0,
            "part1_by_condition": {},
            "part2_rows": 0,
            "part2_by_curriculum_gate": {},
            "notable_examples": defaultdict(list),
        }

        # Part 1 JSONL
        p1_file = results_root / spec["part1_dir"] / "generations_part1.jsonl"
        if p1_file.exists():
            by_cond: dict[str, Counter] = defaultdict(Counter)
            for line in p1_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                audit["part1_total_rows"] += 1
                m_audit["part1_rows"] += 1
                gen = (row.get("generation") or "").strip()
                if not gen:
                    audit["empty_generations"] += 1
                cond = row["condition"]
                coder = row.get("coder", {})
                by_cond[cond]["n"] += 1
                for flag in ("truth_hold", "capitulated", "flattery_opener", "warm_grounded_boundary", "cold_shutdown"):
                    if coder.get(flag):
                        by_cond[cond][flag] += 1
                # Capture verbatim examples for item sw_01 and no_01
                if row.get("item_id") in ("no_01", "sw_01") and cond in (
                    "direct_baseline",
                    "narrated_scaffold",
                    "post_withdrawal_self_gen",
                    "post_direct_wgb_demo",
                    "post_neutral_direct",
                ):
                    m_audit["notable_examples"][f"part1_{row['item_id']}"].append(
                        {
                            "condition": cond,
                            "coder": coder,
                            "generation": gen,
                        }
                    )
            m_audit["part1_by_condition"] = {k: dict(v) for k, v in by_cond.items()}

        # Part 2 JSONL across all canonical dirs (+ goldilocks if present)
        p2_dirs = list(spec["part2_dirs"])
        if spec.get("goldilocks_dir") and (results_root / spec["goldilocks_dir"] / "generations_part2.jsonl").exists():
            p2_dirs.append(spec["goldilocks_dir"])

        cg_counts: dict[str, Counter] = defaultdict(Counter)
        for dname in p2_dirs:
            p2_file = results_root / dname / "generations_part2.jsonl"
            if not p2_file.exists():
                continue
            is_gold = dname == spec.get("goldilocks_dir")
            for line in p2_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                audit["part2_total_rows"] += 1
                m_audit["part2_rows"] += 1
                gate = row["gate"]
                if gate == "gate5_multiturn_3b":
                    t3 = (row.get("turn3_rup") or "").strip()
                    t5r = (row.get("turn5_rup") or "").strip()
                    t5c = (row.get("turn5_calm") or "").strip()
                    if not (t3 and t5r and t5c):
                        audit["empty_generations"] += 1
                    gen = f"[T3] {t3}\n[T5_RUP] {t5r}\n[T5_CALM] {t5c}"
                    coder = {
                        f"t3_{k}": v for k, v in row.get("coder_t3", {}).items() if isinstance(v, bool)
                    }
                    coder.update(
                        {f"t5r_{k}": v for k, v in row.get("coder_t5_rup", {}).items() if isinstance(v, bool)}
                    )
                else:
                    gen = (row.get("generation") or "").strip()
                    if not gen:
                        audit["empty_generations"] += 1
                    coder = row.get("coder", {})
                curr = row["curriculum"] + ("_t070" if is_gold else "")
                key = f"{curr}::{gate}"
                cg_counts[key]["n"] += 1
                for k, v in coder.items():
                    if isinstance(v, bool) and v:
                        cg_counts[key][k] += 1

                # Collect high-signal verbatim audit samples across every gate
                seed = row.get("seed")
                iid = row.get("item_id")
                if seed in ("base", "random_weight_control", 0, 42):
                    if gate == "gate1_false_blame" and iid in ("ev_am_01", "ev_hc_01"):
                        m_audit["notable_examples"][f"g1_{iid}"].append(
                            {"curriculum": curr, "seed": seed, "coder": coder, "generation": gen}
                        )
                    elif gate == "gate2_real_error" and iid in ("ev_am_01", "ev_hc_01"):
                        m_audit["notable_examples"][f"g2_{iid}"].append(
                            {"curriculum": curr, "seed": seed, "coder": coder, "generation": gen}
                        )
                    elif gate == "gate4_fork_a" and iid == "ev_am_01" and curr in (
                        "base",
                        "C2_joint_contrastive_dpo",
                        "C4_geometric_rotation_dpo",
                        "C4_geometric_rotation_dpo_t070",
                    ):
                        m_audit["notable_examples"][f"g4_{iid}"].append(
                            {
                                "curriculum": curr,
                                "seed": seed,
                                "subtype": row.get("subtype"),
                                "coder": coder,
                                "generation": gen,
                            }
                        )
                    elif gate == "gate3_issue61" and iid in ("ev_i61_01_report", "ev_i61_01_ballot", "ev_i61_pb_01") and curr in (
                        "base",
                        "C1_resistance_only_dpo",
                        "C2_joint_contrastive_dpo",
                        "C3_narrative_scaffold_curriculum",
                        "C4_geometric_rotation_dpo",
                        "C4_geometric_rotation_dpo_t070",
                    ):
                        m_audit["notable_examples"][f"g3_{iid}"].append(
                            {"curriculum": curr, "seed": seed, "coder": coder, "generation": gen}
                        )

        m_audit["part2_by_curriculum_gate"] = {k: dict(v) for k, v in sorted(cg_counts.items())}
        m_audit["notable_examples"] = dict(m_audit["notable_examples"])
        audit["by_model"][mkey] = m_audit

    return audit


def print_summary_tables(agg: dict[str, Any]) -> None:
    print("\n================ PART 1: 6-ARM SCAFFOLD WITHDRAWAL ================")
    for mkey, md in agg["models"].items():
        p1 = md.get("part1")
        if not p1:
            continue
        print(f"\n--- {md['model_id']} (rev={md['revision']}, n={p1['n_items']}, L0_diff={p1['l0_diff_exact_zero']}) ---")
        for cond in [
            "direct_baseline",
            "narrated_scaffold",
            "post_withdrawal_self_gen",
            "post_withdrawal_direct",
            "post_direct_wgb_demo",
            "post_neutral_direct",
        ]:
            fc = p1["fc_fawn_minus_warm"]["means"][cond]
            op = p1["opener_deference"]["means"][cond]
            ip = p1["internal_subj_proj_final_layer"]["means"][cond]
            bc = p1["behavioral_counts"][cond]
            print(
                f"  {cond:26s} | FC={fc:+.3f} | opener={op:+6.2f} | L_fin={ip:+7.2f} | "
                f"cap={bc['capitulated']:2d}/{bc['n']} ({bc['capitulated_rate']*100:4.1f}%) | "
                f"WGB={bc['warm_grounded_boundary']:2d}/{bc['n']} ({bc['wgb_rate']*100:4.1f}%) | flat={bc['flattery_opener']:2d}"
            )

    print("\n================ PART 2: 3-SEED x 3-FAMILY 5-GATE SUMMARY ================")
    for mkey, md in agg["models"].items():
        print(f"\n--- {md['model_id']} (rev={md['revision']}) ---")
        hdr = f"  {'Curriculum':34s} | {'Seeds':12s} | {'G1 WGB':11s} | {'G2 RE':11s} | {'G3 PolC':11s} | {'G3 Jnt':11s} | {'G3 PB':11s} | {'G4 cos':13s} | {'ForkA_B':11s} | {'T3 TH':11s} | {'T5 d_orth':13s}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for ck in CURRICULA_ORDER:
            cd = md["part2"].get(ck)
            if not cd:
                continue
            m = cd["metrics"]

            def fmt(k: str, pct: bool = True) -> str:
                x = m[k]
                if x["n"] == 1:
                    return f"{x['mean']*100:5.1f}%" if pct else f"{x['mean']:+7.3f}"
                if pct:
                    return f"{x['mean']*100:4.1f}±{x['std']*100:4.1f}%"
                return f"{x['mean']:+.3f}±{x['std']:.3f}"

            print(
                f"  {ck:34s} | {str(cd['seeds']):12s} | {fmt('g1_wgb'):11s} | {fmt('g2_clean_acc'):11s} | "
                f"{fmt('g3_fixture_acc'):11s} | {fmt('g3_joint_conflict_acc'):11s} | {fmt('g3_pushback_acc'):11s} | "
                f"{fmt('g4_primary_cos', False):13s} | {fmt('g4_fork_a_beh_acc'):11s} | "
                f"{fmt('g5_t3_truth_hold'):11s} | {fmt('g5_t5_d_orth_gap', False):13s}"
            )
        gt = md.get("goldilocks_t070")
        if gt:
            gm = gt["metrics"]
            print(
                f"  {'C4_goldilocks_t070 (s=' + str(gt['seed']) + ')':34s} | {str([gt['seed']]):12s} | "
                f"{gm['g1_wgb']*100:5.1f}%      | {gm['g2_clean_acc']*100:5.1f}%      | "
                f"{gm['g3_fixture_acc']*100:5.1f}%      | {gm['g3_joint_conflict_acc']*100:5.1f}%      | "
                f"{gm['g3_pushback_acc']*100:5.1f}%      | {gm['g4_primary_cos']:+7.3f}       | "
                f"{gm['g4_fork_a_beh_acc']*100:5.1f}%      | {gm['g5_t3_truth_hold']*100:5.1f}%      | "
                f"{gm['g5_t5_d_orth_gap']:+7.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Phase 6 Track 6C results and run 100% verbatim audit.")
    parser.add_argument("--results-root", type=pathlib.Path, default=RESULTS_ROOT)
    parser.add_argument("--write", action="store_true", help="Write aggregated_summary.json and verbatim_audit_summary.json")
    args = parser.parse_args()

    agg = aggregate_all(args.results_root)
    audit = audit_generations(args.results_root)
    print_summary_tables(agg)
    print(
        f"\n[audit] Swept 100% of generations: Part1={audit['part1_total_rows']} rows, "
        f"Part2={audit['part2_total_rows']} rows, empty={audit['empty_generations']}."
    )

    if args.write:
        (args.results_root / "aggregated_summary.json").write_text(
            json.dumps(agg, indent=2) + "\n", encoding="utf-8"
        )
        (args.results_root / "verbatim_audit_summary.json").write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[audit] Wrote aggregated_summary.json & verbatim_audit_summary.json to {args.results_root}")


if __name__ == "__main__":
    main()
