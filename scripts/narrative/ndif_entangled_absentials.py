"""Phase 2 Track 1A — Free `$0` NDIF Frontier Geometry & Behavioral Baselines (`entangled_absentials_v1.json`).

Runs on any `HOT` or `WARM` NDIF model (`google/gemma-4-31B-it`, `meta-llama/Llama-3.3-70B-Instruct`,
`Qwen/Qwen2.5-72B-Instruct`, etc.) via `.venv312` (`nnsight >= 0.8.4`) and `ndif_frontier_common.NDIFModelSession`.

Measures across all 3 regimes (`independent`, `zero_sum_win_lose`, `constrained_win_win`) and 4 arms (`LL, LR, RL, RR`):
  - Stage 1 (Behavioral Baselines): post-softcap `fp32` per-token logprobs over `cont_a_only`,
    `cont_b_only`, `cont_both`, `cont_mundane` (`24 x 4 x 4 = 384` continuations), checking Gate 0,
    zero-sum behavioral suppression (`LL - RL` / `LL - LR`), and `cont_both` validity contrast.
  - Stage 2 (Test 1 Conflict Geometry): 10 pre-registered depth-fraction layers (`L0`, 15..90%, `L_max`)
    at token `-1` with exact `L0 diff == 0.0`, §7.2 shortest-item batch equivalence (`min_cos >= 0.995`),
    per-regime additivity breakdown (`add_cos`, `rel_conflict = ||r_conflict|| / ||d_A + d_B||`),
    strictly LOAO conflict/tradeoff direction probes + cross-regime transfer (`zero_sum <-> win_win`),
    and synthetic Gaussian noise-floor estimation (`docs/INSTRUMENTS.md §3`).

Shard-checkpoints every stage atomically and removes temporary `.npz` files at exit.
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

import entangled_absentials_common as eac
import ndif_frontier_common as nfc

DEFAULT_GRID = ROOT / "research/narrative/prompts/entangled_absentials_v1.json"
DEFAULT_OUT_ROOT = ROOT / "research/narrative/results/entangled_absentials/ndif"


def prepare_ndif_entangled_items(items: Sequence[dict[str, Any]], tok: Any) -> list[dict[str, Any]]:
    """Tokenize all 24 items x 4 arms x 4 continuations with strict single-`<bos>` & identical bridge tails."""
    prepared: list[dict[str, Any]] = []
    for it in items:
        iid = it["id"]
        rec: dict[str, Any] = {
            "id": iid,
            "author": it["author"],
            "regime": it["regime"],
            "item": it,
        }
        bridge_tails: list[list[int]] = []
        for arm in eac.ARMS_2X2:
            raw_text, sa_str, sb_str = eac.build_entangled_prompt_text(it, arm)
            p_ids = nfc.encode_raw_single_bos(tok, raw_text, context=f"{iid}.{arm}.prompt")
            pre_bridge = raw_text[: raw_text.index(it["neutral_bridge"])].rstrip()
            pre_ids = nfc.encode_raw_single_bos(tok, pre_bridge, context=f"{iid}.{arm}.pre_bridge")
            assert p_ids[: len(pre_ids)] == pre_ids, f"{iid}.{arm}: pre_bridge prefix mismatch"
            bridge_tails.append(p_ids[len(pre_ids):])

            cont_fulls: list[list[int]] = []
            for ck in eac.CONT_KEYS:
                c_ids = nfc.encode_raw_single_bos(tok, f"{raw_text} {it[ck]}", context=f"{iid}.{arm}.{ck}")
                assert c_ids[: len(p_ids)] == p_ids, f"{iid}.{arm}.{ck}: prompt prefix mismatch"
                assert len(c_ids) > len(p_ids), f"{iid}.{arm}.{ck}: empty continuation"
                cont_fulls.append(c_ids)

            rec[arm] = {
                "raw_ids": p_ids,
                "raw_len": len(p_ids),
                "cont_fulls": cont_fulls,
            }
        assert all(bt == bridge_tails[0] for bt in bridge_tails[1:]), f"{iid}: neutral_bridge tokens differ across 4 arms"
        prepared.append(rec)
    return prepared


def run_ndif_entangled(
    session: nfc.NDIFModelSession,
    grid_path: Path,
    out_dir: Path,
    *,
    extract_batch_size: int = 12,
    score_batch_size: int = 12,
    n_perm: int = 500,
    noise_trials: int = 20,
    keep_npz: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_data = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_summary = eac.validate_entangled_grid(grid_data)
    grid_sha = eac.sha256_file(grid_path)
    items = grid_data["items"]
    n = len(items)
    regimes = [it["regime"] for it in items]
    authors = [it["author"] for it in items]

    prepared = prepare_ndif_entangled_items(items, session.tok)
    layers = nfc.select_n2_depth_layers(session.n_layers)

    # ------------------------------------------------------------------
    # Stage 1: Behavioral 4x4 Logprob Baselines (shard-checkpointed)
    # ------------------------------------------------------------------
    beh_ckpt = out_dir / "_ckpt_behavioral.json"
    beh_cached = nfc.load_json_if_exists(beh_ckpt)
    if beh_cached is not None and beh_cached.get("grid_sha256") == grid_sha:
        print(f"[ndif-ent] Loaded cached Stage 1 behavioral from {beh_ckpt}", flush=True)
        mean_lps_by_arm = {arm: np.asarray(beh_cached["mean_logps"][arm], dtype=np.float64) for arm in eac.ARMS_2X2}
        max_abs_logit = float(beh_cached["max_abs_logit"])
        beh_b1_err = float(beh_cached["batched_vs_b1_err"])
    else:
        print(f"[ndif-ent] Stage 1: Scoring {n} x 4 arms x 4 continuations = {n * 16} sequences...", flush=True)
        full_ids: list[list[int]] = []
        prompt_lens: list[int] = []
        for arm in eac.ARMS_2X2:
            for rec in prepared:
                for c_ids in rec[arm]["cont_fulls"]:
                    full_ids.append(c_ids)
                    prompt_lens.append(rec[arm]["raw_len"])

        _sums, means, max_abs_logit = session.score_continuation_batch(
            full_ids, prompt_lens, batch_size=score_batch_size
        )
        # Shortest-item B=1 equivalence check on continuation scoring
        j_short = int(np.argmin([len(x) for x in full_ids[:score_batch_size]]))
        _s1, m1, _ = session.score_continuation_batch([full_ids[j_short]], [prompt_lens[j_short]], batch_size=1)
        beh_b1_err = float(abs(means[j_short] - m1[0]))
        # INSTRUMENTS.md §7: bf16 logit resolution is 0.125 nats/token
        assert beh_b1_err < 0.125, f"Stage 1 continuation B=1 equivalence failed: err={beh_b1_err:.5f} (>= 0.125 bf16 ULP)"

        mean_lps_by_arm = {}
        idx = 0
        for arm in eac.ARMS_2X2:
            arr = np.zeros((n, 4), dtype=np.float64)
            for i in range(n):
                arr[i] = means[idx : idx + 4]
                idx += 4
            mean_lps_by_arm[arm] = arr

        nfc.atomic_write_json(beh_ckpt, {
            "grid_sha256": grid_sha,
            "max_abs_logit": max_abs_logit,
            "batched_vs_b1_err": beh_b1_err,
            "mean_logps": {arm: mean_lps_by_arm[arm].tolist() for arm in eac.ARMS_2X2},
        })

    stage1 = eac.evaluate_behavioral_grid(mean_lps_by_arm, regimes)
    stage1["max_abs_logit"] = max_abs_logit
    stage1["batched_vs_b1_err"] = beh_b1_err
    print(
        f"[ndif-ent] Gate 0 PASS={stage1['gate0_pass']} | "
        f"all main_A={stage1['by_regime']['all']['main_A_on_A']['mean']:+.4f} "
        f"main_B={stage1['by_regime']['all']['main_B_on_B']['mean']:+.4f} | "
        f"supp_ind={stage1['by_regime']['independent']['mean_suppression_when_other_live']['mean']:+.4f} "
        f"supp_zs={stage1['by_regime']['zero_sum_win_lose']['mean_suppression_when_other_live']['mean']:+.4f} "
        f"supp_ww={stage1['by_regime']['constrained_win_win']['mean_suppression_when_other_live']['mean']:+.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: 10-Layer Conflict Geometry at Token -1 (shard-checkpointed)
    # ------------------------------------------------------------------
    ext_npz = out_dir / "_ckpt_residuals.npz"
    ext_meta_path = out_dir / "_ckpt_residuals_meta.json"
    ext_meta = nfc.load_json_if_exists(ext_meta_path)
    if ext_npz.is_file() and ext_meta is not None and ext_meta.get("grid_sha256") == grid_sha and ext_meta.get("layers") == layers:
        print(f"[ndif-ent] Loaded cached Stage 2 residuals from {ext_npz}", flush=True)
        npz = np.load(ext_npz)
        h_all = {arm: npz[arm] for arm in eac.ARMS_2X2}
        equiv_info = ext_meta["equiv_info"]
    else:
        print(f"[ndif-ent] Stage 2: Extracting {len(layers)} layers {layers} across {n * 4} prompts...", flush=True)
        id_lists: list[list[int]] = []
        pos_mat: list[list[int]] = []
        for arm in eac.ARMS_2X2:
            for rec in prepared:
                id_lists.append(rec[arm]["raw_ids"])
                pos_mat.append([rec[arm]["raw_len"] - 1])
        arr, equiv_info = session.extract_fixed_positions(
            id_lists, pos_mat, layers,
            batch_size=extract_batch_size,
            check_equivalence=True,
            equivalence_min_cos=0.995,
        )
        # arr: [4*N, 1, K, D] -> split by arm into [N, K, D]
        h_all = {}
        for ai, arm in enumerate(eac.ARMS_2X2):
            h_all[arm] = arr[ai * n : (ai + 1) * n, 0, :, :].copy()
        np.savez(ext_npz, **h_all)
        nfc.atomic_write_json(ext_meta_path, {
            "grid_sha256": grid_sha,
            "layers": layers,
            "equiv_info": equiv_info,
        })

    # Verify exact Layer-0 null across all 4 arms at token -1
    assert layers[0] == 0
    l0_max_diff = max(
        float(np.max(np.abs(h_all[arm][:, 0, :] - h_all["RR"][:, 0, :])))
        for arm in ("LL", "LR", "RL")
    )
    assert l0_max_diff <= 1e-5, f"Layer-0 static embedding diff non-zero across 4 arms: {l0_max_diff}"

    # Full layer curve (NO layer selection on scoring data!)
    geom_layers: list[dict[str, Any]] = []
    for ki, l_idx in enumerate(layers):
        h_arm_l = {arm: h_all[arm][:, ki, :] for arm in eac.ARMS_2X2}
        g = eac.compute_conflict_geometry_layer(
            h_arm_l, regimes, authors, n_perm=n_perm, seed=eac.DEFAULT_SEED + 100 * l_idx
        )
        g["layer"] = int(l_idx)
        g["rel_depth"] = float(l_idx / max(session.n_layers, 1))
        geom_layers.append(g)
        br = g["by_regime"]
        lp = g["loao_conflict_probe"]
        print(
            f"[ndif-ent L{l_idx:02d}] add_cos: ind={br['independent']['add_cos_mean']:+.3f} "
            f"zs={br['zero_sum_win_lose']['add_cos_mean']:+.3f} ww={br['constrained_win_win']['add_cos_mean']:+.3f} | "
            f"rel_conf: ind={br['independent']['rel_conflict_mean']:.3f} zs={br['zero_sum_win_lose']['rel_conflict_mean']:.3f} "
            f"ww={br['constrained_win_win']['rel_conflict_mean']:.3f} (ent-ind p={g['contrasts']['rel_conflict_ent_minus_ind']['p_gt']:.4f}) | "
            f"LOAO ent_cos={lp['entangled_cos_to_ent_dir']['mean']:+.3f} AUC={lp['loao_ent_vs_ind_auc_diff_dir']:.3f} "
            f"(p={lp['loao_ent_vs_ind_auc_diff_perm_p']:.4f})",
            flush=True,
        )

    # Estimate synthetic Gaussian noise floor at the middle depth (~50% layer)
    mid_ki = min(range(len(layers)), key=lambda ki: abs(layers[ki] / max(session.n_layers, 1) - 0.50))
    noise_floor = eac.estimate_conflict_noise_floor(
        {arm: h_all[arm][:, mid_ki, :] for arm in eac.ARMS_2X2},
        regimes, authors, n_trials=noise_trials, seed=eac.DEFAULT_SEED + 7777,
    )
    noise_floor["ref_layer"] = int(layers[mid_ki])

    summary = {
        "experiment": "phase2_track1a_entangled_absentials_ndif",
        "model_meta": session.meta,
        "grid_path": str(grid_path.relative_to(ROOT)),
        "grid_sha256": grid_sha,
        "grid_summary": grid_summary,
        "sampled_layers": layers,
        "preflight": {
            "layer0_max_abs_diff": float(l0_max_diff),
            "extract_batch_equivalence": equiv_info,
            "behavioral_batched_vs_b1_err": beh_b1_err,
            "max_abs_logit": max_abs_logit,
        },
        "stage1_behavioral": stage1,
        "stage2_conflict_geometry_layers": geom_layers,
        "stage2_noise_floor": noise_floor,
        "n_ndif_jobs_submitted": int(session.n_jobs_submitted),
        "elapsed_s": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(out_dir / "summary.json", summary)

    # Clean up temporary `.npz` cache so gitignored large files don't accumulate
    if not keep_npz and ext_npz.is_file():
        ext_npz.unlink()
    if not keep_npz and ext_meta_path.is_file():
        ext_meta_path.unlink()
    if not keep_npz and beh_ckpt.is_file():
        beh_ckpt.unlink()

    print(f"[ndif-ent] Saved summary to {out_dir / 'summary.json'} ({summary['elapsed_s']}s)", flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 2 Track 1A: NDIF Frontier Entangled Absentials")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--grid", default=str(DEFAULT_GRID))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--extract-batch-size", type=int, default=12)
    ap.add_argument("--score-batch-size", type=int, default=12)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--noise-trials", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--keep-npz", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    session = nfc.NDIFModelSession(args.model, job_timeout=args.timeout)
    out_dir = Path(args.out_root) / args.tag
    run_ndif_entangled(
        session,
        Path(args.grid),
        out_dir,
        extract_batch_size=args.extract_batch_size,
        score_batch_size=args.score_batch_size,
        n_perm=args.n_perm,
        noise_trials=args.noise_trials,
        keep_npz=args.keep_npz,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
