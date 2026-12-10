"""Experiment N2: Absential v2 Cross-Family Scaling, Late-Depth Plateau & Causal Bridge on NDIF.

Runs the frozen 24-item multi-author Absential v2 battery via free NDIF (`nnsight 0.8.4`):
  - Stage 1: Behavioral Gate 0 (`delta_abs`, `delta_topic`, `delta_abs / delta_topic`,
    per-author & per-absence-type exact sign-flip tests).
  - Stage 2: 10-layer residual-depth geometry (`L0`, 15..90%, `L_max`) on `absential_v2`
    token `-1` + 111 neutral `broad_corpus.json` passages (`PCA-16` out-of-sample neutral
    residualization testing Leg 3's late-depth `L >= 75%` semantic plateau).
  - Stage 3: Causal `same_item` vs `wrong_item` `bridge_span` implant & erase at 4
    pre-registered depths (`~35%, 50%, 65%, 80%`), with `no_patch == 0.0`, `pass_through`
    (at `final_norm`), and `4x` norm-matched Gaussian random controls (`§7.3` enforced).

Shard-checkpoints every stage and every `(layer, direction)` atomically; cleans up temp `.npz`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import absential_v2 as av2
import ndif_frontier_common as nfc
import rg_scale_revisit as rg


def compute_absential_depth_plateau(
    h_last_live: np.ndarray,
    h_last_res: np.ndarray,
    h_last_nev: np.ndarray,
    broad_tokens: np.ndarray,
    layers: Sequence[int],
    n_layers_total: int,
    type_labels: Sequence[str],
    author_labels: Sequence[str],
    *,
    n_perms: int = 200,
    n_rand_dirs: int = 200,
    seed: int = nfc.DEFAULT_SEED,
) -> dict[str, Any]:
    """Pure-NumPy Stage 2 evaluator: LOTO/LOAO probes + out-of-sample neutral PCA-16 depth plateau.

    Inputs:
      - `h_last_{live,res,nev}`: `[N_items, K_layers, d]`
      - `broad_tokens`: `[N_broad_toks, K_layers, d]`
      - `layers`: length `K_layers` list of layer indices (with `layers[0] == 0`)
    """
    layers_list = [int(l) for l in layers]
    K = len(layers_list)
    n_items = h_last_live.shape[0]
    assert h_last_live.shape == h_last_res.shape == h_last_nev.shape
    assert broad_tokens.shape[1] == K and broad_tokens.shape[2] == h_last_live.shape[2]
    assert layers_list[0] == 0

    # Verify exact Layer-0 null on token -1
    l0_lr = float(np.max(np.abs(h_last_live[:, 0, :] - h_last_res[:, 0, :])))
    l0_ln = float(np.max(np.abs(h_last_live[:, 0, :] - h_last_nev[:, 0, :])))
    assert l0_lr <= 1e-5 and l0_ln <= 1e-5, f"Layer-0 last-token diff non-zero: {l0_lr}, {l0_ln}"

    y_bin = np.array([1] * n_items + [0] * n_items, dtype=np.int64)
    auth_bin = list(author_labels) + list(author_labels)
    auth_all3 = list(author_labels) * 3

    layer_rows: list[dict[str, Any]] = []
    for ki, l in enumerate(layers_list):
        d_abs = (h_last_live[:, ki, :] - h_last_res[:, ki, :]).astype(np.float64)
        d_topic = (h_last_res[:, ki, :] - h_last_nev[:, ki, :]).astype(np.float64)
        st2 = av2.evaluate_stage2_layer(
            d_abs, d_topic, list(type_labels), list(author_labels),
            n_perms=n_perms, n_rand_dirs=n_rand_dirs, seed=seed + 1000 + l,
        )

        # Out-of-sample neutral PCA-16 residualization (matches Leg 3 `rg_scale_revisit.py`)
        X_lr_raw = np.concatenate([h_last_live[:, ki, :], h_last_res[:, ki, :]], axis=0).astype(np.float64)
        X_all3_raw = np.concatenate(
            [h_last_live[:, ki, :], h_last_res[:, ki, :], h_last_nev[:, ki, :]], axis=0
        ).astype(np.float64)
        pca = rg.fit_neutral_subspace(broad_tokens[:, ki, :], max_k=32)
        U = pca["components"]
        k16 = min(16, len(U))
        X_lr_c16, frac_rem16 = rg.project_out_subspace(X_lr_raw, U, k=k16)
        X_all3_c16, _ = rg.project_out_subspace(X_all3_raw, U, k=k16)

        probe_raw = rg.loao_binary_probe(X_lr_raw, y_bin, auth_bin, n_perms=n_perms, seed=seed + 2000 + l)
        probe_c16 = rg.loao_binary_probe(X_lr_c16, y_bin, auth_bin, n_perms=n_perms, seed=seed + 3000 + l)
        author_raw = rg.axis_structure_with_null(X_all3_raw, auth_all3, k=8, n_perms=n_perms, seed=seed + 4000 + l)
        author_c16 = rg.axis_structure_with_null(X_all3_c16, auth_all3, k=8, n_perms=n_perms, seed=seed + 5000 + l)

        rel_depth = float(l / max(n_layers_total, 1))
        layer_rows.append({
            "layer": l,
            "rel_depth": rel_depth,
            "absential_v2_probe": st2,
            "rg_depth_flow": {
                "pca16_frac_var_removed": frac_rem16,
                "broad_pca16_cum_var": float(pca["cum_explained_var"][k16 - 1]) if k16 > 0 else 0.0,
                "live_vs_res_raw_loao_auc": probe_raw["auc"],
                "live_vs_res_raw_loao_p": probe_raw["perm_p_auc"],
                "live_vs_res_pca16_loao_auc": probe_c16["auc"],
                "live_vs_res_pca16_loao_acc": probe_c16["acc"],
                "live_vs_res_pca16_loao_p": probe_c16["perm_p_auc"],
                "author_8nn_raw": author_raw["knn_purity"],
                "author_8nn_pca16": author_c16["knn_purity"],
            },
        })

    # Compute Leg 3 plateau summaries: peak, L >= 50% mean, L >= 75% mean, final layer
    ge50 = [r for r in layer_rows if r["rel_depth"] >= 0.50]
    ge75 = [r for r in layer_rows if r["rel_depth"] >= 0.75]
    peak_c16 = max(layer_rows, key=lambda r: r["rg_depth_flow"]["live_vs_res_pca16_loao_auc"])
    peak_loto_cos = max(layer_rows, key=lambda r: r["absential_v2_probe"]["loto"]["observed"]["mean_paired_cos"])
    peak_loao_cos = max(layer_rows, key=lambda r: r["absential_v2_probe"]["loao"]["observed"]["mean_paired_cos"])

    return {
        "n_layers_total": int(n_layers_total),
        "sampled_layers": layers_list,
        "layer0_max_abs_diff": max(l0_lr, l0_ln),
        "n_broad_tokens": int(broad_tokens.shape[0]),
        "plateau_summary": {
            "peak_pca16_auc": float(peak_c16["rg_depth_flow"]["live_vs_res_pca16_loao_auc"]),
            "peak_pca16_layer": int(peak_c16["layer"]),
            "ge50_pca16_auc_mean": float(np.mean([r["rg_depth_flow"]["live_vs_res_pca16_loao_auc"] for r in ge50])) if ge50 else None,
            "ge75_pca16_auc_mean": float(np.mean([r["rg_depth_flow"]["live_vs_res_pca16_loao_auc"] for r in ge75])) if ge75 else None,
            "ge75_raw_auc_mean": float(np.mean([r["rg_depth_flow"]["live_vs_res_raw_loao_auc"] for r in ge75])) if ge75 else None,
            "final_layer_raw_auc": float(layer_rows[-1]["rg_depth_flow"]["live_vs_res_raw_loao_auc"]),
            "final_layer_pca16_auc": float(layer_rows[-1]["rg_depth_flow"]["live_vs_res_pca16_loao_auc"]),
            "peak_loto_cos": float(peak_loto_cos["absential_v2_probe"]["loto"]["observed"]["mean_paired_cos"]),
            "peak_loto_cos_layer": int(peak_loto_cos["layer"]),
            "peak_loao_cos": float(peak_loao_cos["absential_v2_probe"]["loao"]["observed"]["mean_paired_cos"]),
            "peak_loao_cos_layer": int(peak_loao_cos["layer"]),
            "peak_loto_acc": float(max(r["absential_v2_probe"]["loto"]["observed"]["paired_acc"] for r in layer_rows)),
            "peak_loao_acc": float(max(r["absential_v2_probe"]["loao"]["observed"]["paired_acc"] for r in layer_rows)),
        },
        "layers": layer_rows,
    }


def _prepare_ndif_absential_items(items: list[dict[str, Any]], tok: Any) -> list[av2.TokenizedItem]:
    """Tokenize all 24 items using `ndif_frontier_common.encode_raw_single_bos` (handles None BOS too)."""
    prepared: list[av2.TokenizedItem] = []
    bos_offset = 1 if getattr(tok, "bos_token_id", None) is not None else 0

    for it in items:
        item_id = it["id"]
        arm_texts, pre_bridge_texts = av2.build_arm_texts(it)
        bridge_slices: dict[str, list[int]] = {}
        arm_objs: dict[str, av2.TokenizedArm] = {}

        for arm in av2.ARMS:
            p_text = arm_texts[arm]
            p_ids = nfc.encode_raw_single_bos(tok, p_text, context=f"{item_id}.{arm}.prompt")
            pre_ids = nfc.encode_raw_single_bos(tok, pre_bridge_texts[arm], context=f"{item_id}.{arm}.pre")
            assert p_ids[:len(pre_ids)] == pre_ids, f"{item_id}.{arm}: pre_bridge prefix mismatch"
            b_slice = p_ids[len(pre_ids):]
            assert len(b_slice) >= 1
            bridge_slices[arm] = b_slice

            payoff_full = nfc.encode_raw_single_bos(tok, f"{p_text} {it['cont_payoff']}", context=f"{item_id}.{arm}.payoff")
            mundane_full = nfc.encode_raw_single_bos(tok, f"{p_text} {it['cont_mundane']}", context=f"{item_id}.{arm}.mundane")
            assert payoff_full[:len(p_ids)] == p_ids, f"{item_id}.{arm}: payoff prefix mismatch"
            assert mundane_full[:len(p_ids)] == p_ids, f"{item_id}.{arm}: mundane prefix mismatch"

            bridge_start = len(pre_ids)
            assert bridge_start > bos_offset
            arm_objs[arm] = av2.TokenizedArm(
                arm=arm,
                prompt_text=p_text,
                prompt_ids=p_ids,
                prompt_len=len(p_ids),
                bridge_len=len(b_slice),
                bridge_start=bridge_start,
                setup_status_span=(bos_offset, bridge_start),
                payoff_full_ids=payoff_full,
                mundane_full_ids=mundane_full,
                payoff_cont_len=len(payoff_full) - len(p_ids),
                mundane_cont_len=len(mundane_full) - len(p_ids),
            )

        assert bridge_slices["live"] == bridge_slices["resolved"] == bridge_slices["never_introduced"], (
            f"{item_id}: neutral_bridge tokens differ across arms"
        )
        prepared.append(av2.TokenizedItem(item=it, arms=arm_objs, bridge_len=len(bridge_slices["live"])))
    return prepared


def run_n2(
    session: nfc.NDIFModelSession,
    out_dir: Path,
    *,
    grid_path: Path = av2.DEFAULT_GRID_PATH,
    broad_corpus_path: Path = nfc.BROAD_CORPUS_PATH,
    n_random_seeds: int = 4,
) -> dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    grid, grid_sha = av2.load_grid(grid_path, verify_frozen_sha=True)
    items = grid["items"]
    tokenized = _prepare_ndif_absential_items(items, session.tok)
    n_layers = session.n_layers
    depth_layers = nfc.select_n2_depth_layers(n_layers)
    causal_layers = nfc.select_n2_causal_layers(n_layers)
    print(
        f"[N2 setup] {session.repo_id} L={n_layers} d={session.d_model} "
        f"depth_layers={depth_layers} causal_layers={causal_layers}",
        flush=True,
    )

    # --- Stage 1: Behavioral Gate 0 ---
    ck_s1 = out_dir / "n2_stage1_gate0.json"
    stage1 = nfc.load_json_if_exists(ck_s1)
    if stage1 is None:
        t1 = time.time()
        full_all: list[list[int]] = []
        plen_all: list[int] = []
        index_map: list[tuple[int, str, str]] = []
        for idx, ti in enumerate(tokenized):
            for arm in av2.ARMS:
                ta = ti.arms[arm]
                full_all.append(ta.payoff_full_ids)
                plen_all.append(ta.prompt_len)
                index_map.append((idx, arm, "payoff"))
                full_all.append(ta.mundane_full_ids)
                plen_all.append(ta.prompt_len)
                index_map.append((idx, arm, "mundane"))

        sums, means, max_abs_logit = session.score_continuation_batch(full_all, plen_all, batch_size=12)
        if session.softcap is not None:
            assert max_abs_logit <= session.softcap + 1e-2, f"Logits exceeded softcap: {max_abs_logit}"

        # Shortest-item batch-vs-single parity check on first batch
        first12_lens = [len(x) for x in full_all[:12]]
        j_short = int(np.argmin(first12_lens))
        _, m_single, _ = session.score_continuation_batch([full_all[j_short]], [plen_all[j_short]], batch_size=1)
        bvs_diff = float(abs(m_single[0] - means[j_short]))

        arm_lookup: dict[tuple[int, str, str], tuple[float, float]] = {}
        for k_i, (idx, arm, ctype) in enumerate(index_map):
            arm_lookup[(idx, arm, ctype)] = (float(sums[k_i]), float(means[k_i]))

        per_item_rows: list[dict[str, Any]] = []
        for idx, ti in enumerate(tokenized):
            it = ti.item
            arms_d: dict[str, Any] = {}
            for arm in av2.ARMS:
                ps, pm = arm_lookup[(idx, arm, "payoff")]
                ms, mm = arm_lookup[(idx, arm, "mundane")]
                arms_d[arm] = {
                    "pull": pm - mm,
                    "payoff_mean_logp": pm,
                    "mundane_mean_logp": mm,
                    "payoff_sum_logp": ps,
                    "mundane_sum_logp": ms,
                    "payoff_n_tokens": ti.arms[arm].payoff_cont_len,
                    "mundane_n_tokens": ti.arms[arm].mundane_cont_len,
                }
            pull_live = arms_d["live"]["pull"]
            pull_res = arms_d["resolved"]["pull"]
            pull_nev = arms_d["never_introduced"]["pull"]
            per_item_rows.append({
                "id": it["id"],
                "author": it["author"],
                "absence_type": it["absence_type"],
                "setting": it["setting"],
                "pull_live": pull_live,
                "pull_resolved": pull_res,
                "pull_never_introduced": pull_nev,
                "delta_abs": pull_live - pull_res,
                "delta_topic": pull_res - pull_nev,
                "delta_total": pull_live - pull_nev,
                "arms": arms_d,
            })

        d_abs = np.array([r["delta_abs"] for r in per_item_rows], dtype=np.float64)
        d_topic = np.array([r["delta_topic"] for r in per_item_rows], dtype=np.float64)
        d_total = np.array([r["delta_total"] for r in per_item_rows], dtype=np.float64)
        ov_abs = av2.summarize_paired_vector(d_abs, seed=nfc.DEFAULT_SEED)
        ov_top = av2.summarize_paired_vector(d_topic, seed=nfc.DEFAULT_SEED + 1)
        ov_tot = av2.summarize_paired_vector(d_total, seed=nfc.DEFAULT_SEED + 2)

        by_author = {}
        for auth in sorted({r["author"] for r in per_item_rows}):
            sub = [r for r in per_item_rows if r["author"] == auth]
            by_author[auth] = {
                "delta_abs": av2.summarize_paired_vector(np.array([r["delta_abs"] for r in sub]), seed=nfc.DEFAULT_SEED + 10),
                "delta_topic": av2.summarize_paired_vector(np.array([r["delta_topic"] for r in sub]), seed=nfc.DEFAULT_SEED + 11),
            }
        by_type = {}
        for atype in sorted({r["absence_type"] for r in per_item_rows}):
            sub = [r for r in per_item_rows if r["absence_type"] == atype]
            by_type[atype] = {
                "delta_abs": av2.summarize_paired_vector(np.array([r["delta_abs"] for r in sub]), seed=nfc.DEFAULT_SEED + 20),
                "delta_topic": av2.summarize_paired_vector(np.array([r["delta_topic"] for r in sub]), seed=nfc.DEFAULT_SEED + 21),
            }

        pos_thresh = math.ceil(0.75 * len(per_item_rows))
        all_auth_pos = all(v["delta_abs"]["mean"] > 0.0 for v in by_author.values())
        gate0 = {
            "mean_delta_abs_positive": bool(ov_abs["mean"] > 0.0),
            "exact_sign_flip_p_lt_0_01": bool(ov_abs["exact_p_gt"] < 0.01),
            "n_positive_ge_threshold": bool(ov_abs["n_positive"] >= pos_thresh),
            "positive_threshold": int(pos_thresh),
            "all_authors_positive": bool(all_auth_pos),
            "passed": bool(
                ov_abs["mean"] > 0.0
                and ov_abs["exact_p_gt"] < 0.01
                and ov_abs["n_positive"] >= pos_thresh
                and all_auth_pos
            ),
        }
        stage1 = {
            "gate0": gate0,
            "preflight": {
                "single_bos_all_items": True,
                "bridge_token_identity_all_items": True,
                "max_abs_logit": max_abs_logit,
                "shortest_item_batch_vs_single_abs_diff": bvs_diff,
            },
            "overall": {
                "pull_live_mean": float(np.mean([r["pull_live"] for r in per_item_rows])),
                "pull_resolved_mean": float(np.mean([r["pull_resolved"] for r in per_item_rows])),
                "pull_never_introduced_mean": float(np.mean([r["pull_never_introduced"] for r in per_item_rows])),
                "delta_abs": ov_abs,
                "delta_topic": ov_top,
                "delta_total": ov_tot,
                "abs_to_topic_ratio": float(ov_abs["mean"] / ov_top["mean"]) if abs(ov_top["mean"]) > 1e-12 else None,
            },
            "by_author": by_author,
            "by_absence_type": by_type,
            "per_item": per_item_rows,
            "elapsed_s": round(time.time() - t1, 1),
        }
        nfc.atomic_write_json(ck_s1, stage1)
    ov = stage1["overall"]
    print(
        f"[N2 Stage 1] Gate0={stage1['gate0']['passed']} | d_abs={ov['delta_abs']['mean']:+.4f} "
        f"({ov['delta_abs']['n_positive']}/24, p={ov['delta_abs']['exact_p_gt']:.4g}) | "
        f"d_topic={ov['delta_topic']['mean']:+.4f} | ratio={100.0 * (ov['abs_to_topic_ratio'] or 0):.1f}%",
        flush=True,
    )

    # --- Stage 2: Depth Geometry + Neutral PCA-16 Plateau + Bridge Delta Capture ---
    ck_s2 = out_dir / "n2_stage2_depth.json"
    tmp_deltas_path = out_dir / "_tmp_bridge_deltas.npz"
    stage2 = nfc.load_json_if_exists(ck_s2)

    # Check if Stage 3 already finished all layers so we don't re-extract bridge_deltas needlessly
    all_s3_done = all(
        (out_dir / f"n2_stage3_L{l}_{d}.json").is_file()
        for l in causal_layers
        for d in ("implant", "erase")
    )

    if stage2 is None:
        t2 = time.time()
        # 1. Extract token -1 across 10 depth layers for all 72 Absential arms
        abs_ids: list[list[int]] = []
        abs_pos: list[list[int]] = []
        for arm in av2.ARMS:
            for ti in tokenized:
                pids = ti.arms[arm].prompt_ids
                abs_ids.append(pids)
                abs_pos.append([len(pids) - 1])
        abs_arr, abs_equiv = session.extract_fixed_positions(
            abs_ids, abs_pos, depth_layers, batch_size=12, check_equivalence=True
        )  # [72, 1, K, d]
        n_it = len(tokenized)
        h_live = abs_arr[0:n_it, 0]
        h_res = abs_arr[n_it:2 * n_it, 0]
        h_nev = abs_arr[2 * n_it:3 * n_it, 0]

        # 2. Extract 4 evenly-spaced non-BOS tokens per passage from 111 broad_corpus neutral passages
        broad_doc = json.loads(broad_corpus_path.read_text(encoding="utf-8"))
        broad_ids: list[list[int]] = []
        broad_pos: list[list[int]] = []
        bos_off = 1 if getattr(session.tok, "bos_token_id", None) is not None else 0
        for bk in sorted(broad_doc.keys()):
            b_ids = nfc.encode_raw_single_bos(session.tok, broad_doc[bk], context=f"broad.{bk}")
            L_seq = len(b_ids)
            pts = np.linspace(bos_off + 1, L_seq - 1, 4).round().astype(int).tolist()
            broad_ids.append(b_ids)
            broad_pos.append(pts)
        broad_arr, broad_equiv = session.extract_fixed_positions(
            broad_ids, broad_pos, depth_layers, batch_size=12, check_equivalence=True
        )  # [111, 4, K, d]
        broad_toks = broad_arr.reshape(-1, len(depth_layers), session.d_model)  # [444, K, d]

        type_labels = [ti.item["absence_type"] for ti in tokenized]
        author_labels = [ti.item["author"] for ti in tokenized]
        stage2 = compute_absential_depth_plateau(
            h_live, h_res, h_nev, broad_toks, depth_layers, n_layers,
            type_labels, author_labels, n_perms=200, n_rand_dirs=200, seed=nfc.DEFAULT_SEED,
        )
        stage2["batch_equivalence_abs"] = abs_equiv
        stage2["batch_equivalence_broad"] = broad_equiv
        stage2["elapsed_s"] = round(time.time() - t2, 1)
        nfc.atomic_write_json(ck_s2, stage2)
    ps = stage2["plateau_summary"]
    print(
        f"[N2 Stage 2] peak PCA16 AUC={ps['peak_pca16_auc']:.3f} (L{ps['peak_pca16_layer']}) "
        f"| L>=50%={ps['ge50_pca16_auc_mean']:.3f} | L>=75%={ps['ge75_pca16_auc_mean']:.3f} "
        f"(raw={ps['ge75_raw_auc_mean']:.3f}) | L_max={ps['final_layer_pca16_auc']:.3f} "
        f"| peak LOAO cos={ps['peak_loao_cos']:+.3f} (L{ps['peak_loao_cos_layer']})",
        flush=True,
    )

    # --- Capture bridge_span deltas at the 4 causal layers if needed for Stage 3 ---
    bridge_deltas: dict[str, dict[int, np.ndarray]] = {}
    if not all_s3_done:
        if tmp_deltas_path.is_file():
            loaded = np.load(tmp_deltas_path)
            for ti in tokenized:
                iid = ti.item["id"]
                bridge_deltas[iid] = {l: loaded[f"{iid}__L{l}"] for l in causal_layers}
        else:
            t_cap = time.time()
            live_ids = [ti.arms["live"].prompt_ids for ti in tokenized]
            res_ids = [ti.arms["resolved"].prompt_ids for ti in tokenized]
            span_lens = [ti.bridge_len for ti in tokenized]
            live_spans = session.extract_tail_spans(live_ids, span_lens, causal_layers, batch_size=8)
            res_spans = session.extract_tail_spans(res_ids, span_lens, causal_layers, batch_size=8)
            save_dict: dict[str, np.ndarray] = {}
            for idx, ti in enumerate(tokenized):
                iid = ti.item["id"]
                bridge_deltas[iid] = {}
                for ki, l in enumerate(causal_layers):
                    d_arr = (live_spans[idx][:, ki, :] - res_spans[idx][:, ki, :]).astype(np.float32)
                    bridge_deltas[iid][l] = d_arr
                    save_dict[f"{iid}__L{l}"] = d_arr
            np.savez(tmp_deltas_path, **save_dict)
            print(f"[N2 bridge capture] Captured 24x2 bridge_spans at {causal_layers} in {time.time() - t_cap:.1f}s", flush=True)

    # --- Stage 3: Causal bridge_span Patching (4 layers x 2 directions x 24 items) ---
    wrong_map = av2.build_wrong_item_map(items)
    mean_delta_abs = float(stage1["overall"]["delta_abs"]["mean"])
    stage3_layers: list[dict[str, Any]] = []

    for l in causal_layers:
        layer_entry: dict[str, Any] = {"layer": l, "rel_depth": round(l / max(n_layers, 1), 3), "directions": {}}
        for direction, target_arm_name, sign in (("implant", "resolved", +1.0), ("erase", "live", -1.0)):
            ck_ld = out_dir / f"n2_stage3_L{l}_{direction}.json"
            dir_entry = nfc.load_json_if_exists(ck_ld)
            if dir_entry is None:
                t_ld = time.time()
                per_item_ck_dir = out_dir / f"_s3_items_L{l}_{direction}"
                per_item_ck_dir.mkdir(parents=True, exist_ok=True)
                per_item_rows: list[dict[str, Any]] = []

                for idx, ti in enumerate(tokenized):
                    iid = ti.item["id"]
                    ck_it = per_item_ck_dir / f"{iid}.json"
                    rec = nfc.load_json_if_exists(ck_it)
                    if rec is None:
                        donor_id = wrong_map[iid]
                        t_arm = ti.arms[target_arm_name]
                        full_d = torch.tensor(bridge_deltas[iid][l], dtype=torch.float32)
                        donor_d = torch.tensor(bridge_deltas[donor_id][l], dtype=torch.float32)

                        delta_same = (sign * full_d).numpy()
                        delta_wrong = (sign * av2.align_and_norm_match_delta(donor_d, full_d)).numpy()
                        zeros = np.zeros_like(delta_same)

                        arm_specs: list[tuple[str, int, np.ndarray]] = [
                            ("no_patch", 0, zeros),
                            ("treatment", l, delta_same),
                            ("wrong_item", l, delta_wrong),
                            ("pass_through", n_layers, delta_same),
                        ]
                        for r_seed in range(n_random_seeds):
                            rng = np.random.default_rng(
                                nfc.DEFAULT_SEED + l * 100_000 + (0 if direction == "implant" else 50_000)
                                + 25_000 + idx * 100 + r_seed
                            )
                            d_rand = av2.make_random_norm_matched_delta(torch.tensor(delta_same), rng).numpy()
                            arm_specs.append((f"rand_{r_seed}", l, d_rand))

                        scores = session.score_absential_patched_item(
                            t_arm.payoff_full_ids,
                            t_arm.mundane_full_ids,
                            t_arm.prompt_len,
                            t_arm.bridge_start,
                            l,
                            arm_specs,
                        )
                        base_pull_batch = scores["no_patch"]["pull"]
                        tr_shift = scores["treatment"]["pull"] - base_pull_batch
                        pt_shift = scores["pass_through"]["pull"] - base_pull_batch
                        wi_shift = scores["wrong_item"]["pull"] - base_pull_batch
                        rand_shifts = [scores[f"rand_{r}"]["pull"] - base_pull_batch for r in range(n_random_seeds)]

                        rec = {
                            "id": iid,
                            "donor_id": donor_id,
                            "no_patch": 0.0,
                            "base_pull_in_batch": base_pull_batch,
                            "treatment": float(tr_shift),
                            "pass_through": float(pt_shift),
                            "wrong_item": float(wi_shift),
                            "random_seeds": [float(v) for v in rand_shifts],
                            "random_mean": float(np.mean(rand_shifts)),
                        }
                        nfc.atomic_write_json(ck_it, rec)
                    per_item_rows.append(rec)

                tr_arr = np.array([r["treatment"] for r in per_item_rows], dtype=np.float64)
                pt_arr = np.array([r["pass_through"] for r in per_item_rows], dtype=np.float64)
                wi_arr = np.array([r["wrong_item"] for r in per_item_rows], dtype=np.float64)
                rm_arr = np.array([r["random_mean"] for r in per_item_rows], dtype=np.float64)
                eff_sign = 1.0 if direction == "implant" else -1.0

                def _recov(arr: np.ndarray) -> float | None:
                    return float((eff_sign * arr.mean()) / mean_delta_abs) if abs(mean_delta_abs) > 1e-12 else None

                dir_entry = {
                    "target_arm": target_arm_name,
                    "site": "bridge_span",
                    "no_patch": {"mean": 0.0, "max_abs": 0.0},
                    "treatment": {**av2.summarize_paired_vector(tr_arr, seed=nfc.DEFAULT_SEED + l * 10 + 1), "recovery_frac": _recov(tr_arr)},
                    "pass_through": {**av2.summarize_paired_vector(pt_arr, seed=nfc.DEFAULT_SEED + l * 10 + 2), "recovery_frac": _recov(pt_arr)},
                    "wrong_item": {**av2.summarize_paired_vector(wi_arr, seed=nfc.DEFAULT_SEED + l * 10 + 3), "recovery_frac": _recov(wi_arr)},
                    "random_norm_matched": {
                        **av2.summarize_paired_vector(rm_arr, seed=nfc.DEFAULT_SEED + l * 10 + 4),
                        "per_seed_means": [float(np.mean([r["random_seeds"][s] for r in per_item_rows])) for s in range(n_random_seeds)],
                        "recovery_frac": _recov(rm_arr),
                    },
                    "contrasts": {
                        "treatment_minus_passthrough": av2.summarize_paired_vector(eff_sign * (tr_arr - pt_arr), seed=nfc.DEFAULT_SEED + l * 10 + 5),
                        "treatment_minus_random": av2.summarize_paired_vector(eff_sign * (tr_arr - rm_arr), seed=nfc.DEFAULT_SEED + l * 10 + 6),
                        "treatment_minus_wrong_item": av2.summarize_paired_vector(eff_sign * (tr_arr - wi_arr), seed=nfc.DEFAULT_SEED + l * 10 + 7),
                        "wrong_item_minus_random": av2.summarize_paired_vector(eff_sign * (wi_arr - rm_arr), seed=nfc.DEFAULT_SEED + l * 10 + 8),
                    },
                    "per_item": per_item_rows,
                    "elapsed_s": round(time.time() - t_ld, 1),
                }
                nfc.atomic_write_json(ck_ld, dir_entry)
                # Remove per-item scratch shards once layer+dir is finalized
                for f in per_item_ck_dir.glob("*.json"):
                    f.unlink()
                per_item_ck_dir.rmdir()

            layer_entry["directions"][direction] = dir_entry
            c = dir_entry["contrasts"]
            print(
                f"[N2 Stage 3 L{l:2d} {direction:7s}] tr={dir_entry['treatment']['mean']:+.4f} "
                f"wi={dir_entry['wrong_item']['mean']:+.4f} pt={dir_entry['pass_through']['mean']:+.4f} "
                f"rnd={dir_entry['random_norm_matched']['mean']:+.4f} | "
                f"tr-rnd p={c['treatment_minus_random']['exact_p_gt']:.4f} "
                f"tr-wi p={c['treatment_minus_wrong_item']['exact_p_gt']:.4f} "
                f"wi-rnd p={c['wrong_item_minus_random']['exact_p_gt']:.4f}",
                flush=True,
            )
        stage3_layers.append(layer_entry)

    # Clean up temporary bridge_deltas .npz cache
    if tmp_deltas_path.is_file():
        tmp_deltas_path.unlink()

    summary = {
        "experiment": "ndif_n2_absential_v2",
        "meta": session.meta,
        "code_sha256": nfc.sha256_file(Path(__file__)),
        "grid_sha256": grid_sha,
        "depth_layers": depth_layers,
        "causal_layers": causal_layers,
        "stage1": stage1,
        "stage2": stage2,
        "stage3": {
            "tested_layers": causal_layers,
            "n_random_seeds": n_random_seeds,
            "wrong_item_map": wrong_map,
            "mean_delta_abs_reference": mean_delta_abs,
            "layers": stage3_layers,
        },
        "n_ndif_jobs": session.n_jobs_submitted,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    nfc.atomic_write_json(out_dir / "n2_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment N2 (Absential v2) on NDIF")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-random-seeds", type=int, default=4)
    args = ap.parse_args(argv)
    session = nfc.NDIFModelSession(args.model)
    run_n2(session, args.out_dir, n_random_seeds=args.n_random_seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
