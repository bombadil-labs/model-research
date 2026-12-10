"""Experiment N3: Law L9 Compositional `rotate` & Source-Specific Engine Patching at 70B/72B on NDIF.

Runs on `holonic_v2_rotated.json` (240 prompts, 40 domains x 6 rotations, 6 roles):
  - Stage 1: Extract 5 pre-registered layers (`L0`, 35%, 50%, 60%, 75%) mean-pooled per role span
    via NDIF with §7.2 shortest-item batch equivalence.
  - Stage 2: Exact 40-domain LODO selector + strict 3-way disjoint 13-domain Law L9 composition
    (zero kernel-algebra tautology; reusing `rotate_scale_l9.evaluate_selector_and_l9_layer`).
  - Stage 3: NDIF Engine Patching on 12 held-out domains x 6 pairs (`lam=0.5`) at 2 pre-registered
    depths (50%, 60%), comparing `relation`, `comp_l9_norm`, 5x `wrong_nat`, 5x `wrong_norm`,
    `role_only`, 4x norm-matched `random`, `pass_through` (at `final_norm`), and `no_patch == 0.0`,
    with §7.3 moved-candidates enforced on every non-zero patch.

Shard-checkpoints per stage and per domain atomically; cleans up temp `.npz`.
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

import ndif_frontier_common as nfc
import rotate_scale_l9 as rsl


def _tokenize_holonic_grid(grid: dict[str, Any], tok: Any) -> tuple[list[str], list[list[int]], list[list[list[int]]]]:
    roles = list(grid["roles"])
    keys = sorted(grid["prompts"].keys())
    id_lists: list[list[int]] = []
    role_spans_per_row: list[list[list[int]]] = []

    for key in keys:
        plain, spans = rsl.parse_roles(grid["prompts"][key])
        ids, offsets = nfc.encode_raw_with_offsets(tok, plain, context=f"holonic.{key}")
        row_sp: list[list[int]] = []
        for r in roles:
            r_idx = sorted({i for sp in spans[r] for i in rsl.tokens_in_span(offsets, sp)})
            assert len(r_idx) >= 1, f"{key}: role {r!r} matched no tokens"
            row_sp.append(r_idx)
        id_lists.append(ids)
        role_spans_per_row.append(row_sp)

    return keys, id_lists, role_spans_per_row


def run_n3(
    session: nfc.NDIFModelSession,
    out_dir: Path,
    *,
    grid_path: Path = rsl.DEFAULT_GRID_PATH,
    ridge: float = 10.0,
    lam: float = 0.5,
    patch_layers_override: Sequence[int] | None = None,
    vecs_per_job: int = 4,
    skip_engine: bool = False,
) -> dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_sha = nfc.sha256_file(grid_path)
    roles = list(grid["roles"])
    R = len(roles)
    ri = {r: i for i, r in enumerate(roles)}
    n_layers = session.n_layers

    ext_layers, default_patch_layers = nfc.select_n3_layers(n_layers)
    patch_layers = list(patch_layers_override) if patch_layers_override is not None else default_patch_layers
    for pl in patch_layers:
        assert pl in ext_layers, f"Patch layer {pl} not in extraction layers {ext_layers}"

    print(
        f"[N3 setup] {session.repo_id} L={n_layers} d={session.d_model} "
        f"ext_layers={ext_layers} patch_layers={patch_layers}",
        flush=True,
    )

    ck_s2 = out_dir / "n3_stage2_selector_l9.json"
    tmp_stacks_path = out_dir / "_tmp_holonic_stacks.npz"
    stage2 = nfc.load_json_if_exists(ck_s2)

    all_s3_done = skip_engine or all((out_dir / f"n3_stage3_L{l}.json").is_file() for l in patch_layers)

    keys: list[str]
    stacks: np.ndarray | None = None
    ext_equiv: dict[str, Any] | None = None

    if stage2 is None or not all_s3_done:
        if tmp_stacks_path.is_file():
            loaded = np.load(tmp_stacks_path, allow_pickle=False)
            keys = [str(k) for k in loaded["keys"].tolist()]
            stacks = loaded["stacks"]
            ext_equiv = {"loaded_from_cache": True}
        else:
            t_ext = time.time()
            keys, id_lists, role_spans = _tokenize_holonic_grid(grid, session.tok)
            stacks, ext_equiv = session.extract_mean_role_spans(
                id_lists, role_spans, ext_layers, batch_size=12, check_equivalence=True
            )  # [240, K_ext, 6, d]
            np.savez(tmp_stacks_path, keys=np.array(keys), stacks=stacks)
            print(f"[N3 Stage 1] Extracted {stacks.shape} in {time.time() - t_ext:.1f}s", flush=True)
    else:
        keys = sorted(grid["prompts"].keys())

    # --- Stage 2: Selector & Strict 3-Way Disjoint Law L9 ---
    if stage2 is None:
        assert stacks is not None
        t_sel = time.time()
        groups = np.array([k.split("/")[0] for k in keys])
        curve: dict[str, Any] = {}
        for ki, l in enumerate(ext_layers):
            ev = rsl.evaluate_selector_and_l9_layer(
                stacks[:, ki, :, :], groups, roles, ridge=ridge, seed=nfc.DEFAULT_SEED + l * 100, device="cpu"
            )
            curve[str(l)] = ev
            sm = ev["selector"]["means"]
            lm = ev["law_l9"]["means"]
            ceil_pct = 100.0 * lm["cos_comp_direct"] / max(lm["cos_direct_split_ceiling"], 1e-12)
            print(
                f"[N3 L{l:2d}] sel rr={sm['rr_true']:.3f} (wrong={sm['rr_wrong']:.3f}, perm={sm['rr_perm']:.3f}, "
                f"win={sm['paired_win']:.3f}) | L9 cos={lm['cos_comp_direct']:+.3f} "
                f"({ceil_pct:.1f}% ceil {lm['cos_direct_split_ceiling']:+.3f}; "
                f"wh2={lm['cos_wrong_hop2_direct']:+.3f}, wsrc={lm['cos_wrong_src_direct']:+.3f}, "
                f"rev={lm['cos_rev_direct']:+.3f}, perm={lm['cos_perm_direct']:+.3f}) "
                f"rr_comp={lm['rr_comp']:.3f} vs dir={lm['rr_direct']:.3f}",
                flush=True,
            )

        mid_l = patch_layers[0]
        mid_ki = ext_layers.index(mid_l)
        ridge100 = rsl.evaluate_selector_and_l9_layer(
            stacks[:, mid_ki, :, :], groups, roles, ridge=100.0, seed=nfc.DEFAULT_SEED + 7777, device="cpu"
        )
        stage2 = {
            "ext_layers": ext_layers,
            "patch_layers": patch_layers,
            "ridge": ridge,
            "batch_equivalence": ext_equiv,
            "layer_curve": curve,
            "ridge100_mid_check": {"layer": mid_l, "result": ridge100},
            "elapsed_s": round(time.time() - t_sel, 1),
        }
        nfc.atomic_write_json(ck_s2, stage2)

    # --- Stage 3: NDIF Engine Patching (12 held-out domains x 6 pairs) ---
    engine_reports: dict[str, Any] = {}
    if not skip_engine:
        assert stacks is not None
        key_to_idx = {k: i for i, k in enumerate(keys)}
        all_doms = sorted({k.split("/")[0] for k in keys})
        test_doms = [d for d in rsl.DEFAULT_PATCH_DOMAINS if d in all_doms]
        pairs = list(rsl.DEFAULT_PATCH_PAIRS)

        spans, lead = {}, {}
        for d in all_doms:
            p = grid["prompts"][f"{d}/rot0"]
            lead[d] = p.split(" First,")[0]
            spans[d] = {r: t for r, t in rsl._ROLE_RE.findall(p)}

        # Pre-tokenize prefixes + 6 candidates per test domain (exact single-<bos> & prefix alignment)
        dom_tok: dict[str, tuple[int, list[list[int]]]] = {}
        for d in test_doms:
            prefix = f"{lead[d]} First,"
            p_ids = nfc.encode_raw_single_bos(session.tok, prefix, context=f"n3.pre.{d}")
            n_p = len(p_ids)
            c_fulls: list[list[int]] = []
            for r in roles:
                f_ids = nfc.encode_raw_single_bos(session.tok, f"{prefix} {spans[d][r]}.", context=f"n3.cand.{d}.{r}")
                assert f_ids[:n_p] == p_ids, f"Prefix boundary mismatch on {d}.{r}"
                assert len(f_ids) > n_p
                c_fulls.append(f_ids)
            dom_tok[d] = (n_p, c_fulls)

        for l in patch_layers:
            ck_l = out_dir / f"n3_stage3_L{l}.json"
            summary_l = nfc.load_json_if_exists(ck_l)
            if summary_l is None:
                t_l = time.time()
                ki = ext_layers.index(l)
                avg = {d: np.mean([stacks[key_to_idx[f"{d}/rot{r}"], ki] for r in range(R)], axis=0) for d in all_doms}
                rot = {d: [stacks[key_to_idx[f"{d}/rot{r}"], ki] for r in range(R)] for d in all_doms}

                dom_ck_dir = out_dir / f"_s3_L{l}_doms"
                dom_ck_dir.mkdir(parents=True, exist_ok=True)
                all_rows: list[dict[str, Any]] = []
                no_patch_max_err = 0.0
                no_patch_ranks: list[float] = []
                moved_checks_passed = 0

                for d_idx, d in enumerate(test_doms):
                    ck_d = dom_ck_dir / f"{d}.json"
                    dom_rec = nfc.load_json_if_exists(ck_d)
                    if dom_rec is None:
                        t_d = time.time()
                        n_p, cand_fulls = dom_tok[d]
                        train = [x for x in all_doms if x != d]
                        mu = np.mean([avg[x] for x in train], axis=0)  # [R, d]
                        dirs = mu - mu.mean(axis=0, keepdims=True)
                        Cc_tr = np.stack([rot[x][k] - mu for x in train for k in range(R)], axis=0)
                        ops = rsl.fit_all_role_ops_fold(Cc_tr, ridge=ridge, perm_rng=None)

                        # Build ALL patch vectors for domain d in ONE flat list and pack cleanly!
                        zero_vec = np.zeros(session.d_model, dtype=np.float32)
                        patch_list: list[tuple[str, int, np.ndarray]] = [
                            ("base", 0, zero_vec),
                            ("no_patch", l, zero_vec),
                        ]
                        uniq_T = sorted({t for _, t in pairs})
                        for T in uniq_T:
                            patch_list.append((f"ro__{T}", l, dirs[ri[T]].astype(np.float32)))
                            patch_list.append((f"pt_ro__{T}", n_layers, dirs[ri[T]].astype(np.float32)))

                        pair_meta_list = []
                        for p_idx, (S, T) in enumerate(pairs):
                            Si, Ti = ri[S], ri[T]
                            s_d = avg[d][Si] - mu[Si]
                            pred = ops[(Si, Ti)](s_d)
                            pn = float(np.linalg.norm(pred))

                            mid_roles = [k for k in range(R) if k not in (Si, Ti)]
                            comp_preds = [ops[(mid, Ti)](ops[(Si, mid)](s_d)) for mid in mid_roles]
                            comp_mean = np.mean(comp_preds, axis=0)
                            comp_norm = comp_mean * (pn / max(float(np.linalg.norm(comp_mean)), 1e-12))

                            tag = f"p{p_idx}"
                            patch_list.append((f"{tag}__rel", l, (dirs[Ti] + lam * pred).astype(np.float32)))
                            patch_list.append((f"{tag}__pt_rel", n_layers, (dirs[Ti] + lam * pred).astype(np.float32)))
                            patch_list.append((f"{tag}__comp_nat", l, (dirs[Ti] + lam * comp_mean).astype(np.float32)))
                            patch_list.append((f"{tag}__comp_norm", l, (dirs[Ti] + lam * comp_norm).astype(np.float32)))

                            wrong_ws = [w for w in range(R) if w != Si]
                            for w in wrong_ws:
                                pw = ops[(Si, Ti)](avg[d][w] - mu[w])
                                pw_m = pw * (pn / max(float(np.linalg.norm(pw)), 1e-12))
                                patch_list.append((f"{tag}__wn_{w}", l, (dirs[Ti] + lam * pw).astype(np.float32)))
                                patch_list.append((f"{tag}__wm_{w}", l, (dirs[Ti] + lam * pw_m).astype(np.float32)))

                            wi_h20 = (Si + 3) % R
                            pw_h20 = ops[(Si, Ti)](avg[d][wi_h20] - mu[wi_h20])
                            patch_list.append((f"{tag}__pt_wn", n_layers, (dirs[Ti] + lam * pw_h20).astype(np.float32)))

                            rng_r = np.random.default_rng(nfc.DEFAULT_SEED + l * 10000 + d_idx * 100 + p_idx)
                            for s_i in range(rsl.N_RANDOM_SEEDS):
                                rv = rng_r.standard_normal(pred.shape)
                                rv = rv / max(float(np.linalg.norm(rv)), 1e-12) * pn
                                patch_list.append((f"{tag}__rnd_{s_i}", l, (dirs[Ti] + lam * rv).astype(np.float32)))
                                if s_i == 0:
                                    patch_list.append((f"{tag}__pt_rnd", n_layers, (dirs[Ti] + lam * rv).astype(np.float32)))

                            pair_meta_list.append((p_idx, S, T, Si, Ti, pred, comp_mean, pn, float(np.linalg.norm(dirs[Ti])), wrong_ws))

                        scored = session.score_broadcast_patched_candidates(
                            cand_fulls, n_p, patch_list, vecs_per_job=vecs_per_job
                        )

                        base_s, base_m = scored["base"]
                        np_s, _ = scored["no_patch"]
                        z_gains = np.array([np_s[i] - base_s[i] for i in range(R)], dtype=np.float64)
                        dom_np_err = float(np.max(np.abs(z_gains)))
                        assert dom_np_err == 0.0, f"no_patch non-zero at L{l} {d}: {dom_np_err}"
                        dom_np_ranks = [rsl.mid_rank_desc(z_gains, ti) for ti in range(R)]

                        # §7.3 moved-candidates assertion on EVERY non-zero patch arm
                        dom_moved_ok = 0
                        for arm_name, pl, vec in patch_list:
                            if arm_name in ("base", "no_patch"):
                                continue
                            s_arm, _ = scored[arm_name]
                            nfc.assert_moved_rows(
                                np.array(base_s), np.array(s_arm), list(range(R)),
                                atol=1e-6, context=f"N3 L{l} {d} {arm_name}",
                            )
                            dom_moved_ok += 1

                        def _gains(arm_name: str) -> tuple[np.ndarray, np.ndarray]:
                            gs, gm = scored[arm_name]
                            return (
                                np.array([gs[i] - base_s[i] for i in range(R)], dtype=np.float64),
                                np.array([gm[i] - base_m[i] for i in range(R)], dtype=np.float64),
                            )

                        ro_gains = {T: _gains(f"ro__{T}") for T in uniq_T}
                        pt_ro_gains = {T: _gains(f"pt_ro__{T}") for T in uniq_T}

                        dom_rows = []
                        for p_idx, S, T, Si, Ti, pred, comp_mean, pn, dir_n, wrong_ws in pair_meta_list:
                            tag = f"p{p_idx}"
                            ro_s, ro_m = ro_gains[T]
                            pt_ro_s, _ = pt_ro_gains[T]
                            ro_rank_s = rsl.mid_rank_desc(ro_s, Ti)
                            ro_rank_m = rsl.mid_rank_desc(ro_m, Ti)

                            def _eval_arm(arm_name: str, ref_s: np.ndarray, ref_m: np.ndarray | None):
                                gs, gm = _gains(arm_name)
                                return (
                                    float(gs[Ti] - ref_s[Ti]),
                                    float(gm[Ti] - (ref_m[Ti] if ref_m is not None else 0.0)),
                                    rsl.mid_rank_desc(gs, Ti),
                                    rsl.mid_rank_desc(gm, Ti),
                                )

                            rel_es, rel_em, rel_rs, rel_rm = _eval_arm(f"{tag}__rel", ro_s, ro_m)
                            pt_rel_es, _, pt_rel_rs, _ = _eval_arm(f"{tag}__pt_rel", pt_ro_s, None)
                            cnat_es, cnat_em, cnat_rs, cnat_rm = _eval_arm(f"{tag}__comp_nat", ro_s, ro_m)
                            cnrm_es, cnrm_em, cnrm_rs, cnrm_rm = _eval_arm(f"{tag}__comp_norm", ro_s, ro_m)

                            wn_es, wn_em, wn_rs, wn_rm = [], [], [], []
                            wm_es, wm_em, wm_rs, wm_rm = [], [], [], []
                            for w in wrong_ws:
                                a, b, c, e = _eval_arm(f"{tag}__wn_{w}", ro_s, ro_m)
                                wn_es.append(a); wn_em.append(b); wn_rs.append(c); wn_rm.append(e)
                                a2, b2, c2, e2 = _eval_arm(f"{tag}__wm_{w}", ro_s, ro_m)
                                wm_es.append(a2); wm_em.append(b2); wm_rs.append(c2); wm_rm.append(e2)

                            rn_es, rn_em, rn_rs, rn_rm = [], [], [], []
                            for s_i in range(rsl.N_RANDOM_SEEDS):
                                a, b, c, e = _eval_arm(f"{tag}__rnd_{s_i}", ro_s, ro_m)
                                rn_es.append(a); rn_em.append(b); rn_rs.append(c); rn_rm.append(e)

                            pt_wn_es, _, _, _ = _eval_arm(f"{tag}__pt_wn", pt_ro_s, None)
                            pt_rnd_es, _, _, _ = _eval_arm(f"{tag}__pt_rnd", pt_ro_s, None)

                            dom_rows.append({
                                "domain": d, "src": S, "dst": T,
                                "cos_pred_true": rsl.cosine_vec(pred, avg[d][Ti] - mu[Ti]),
                                "cos_comp_pred": rsl.cosine_vec(comp_mean, pred),
                                "pred_over_dir": float(pn / max(dir_n, 1e-12)),
                                "role_only_rank_sum": ro_rank_s, "role_only_rank_mean": ro_rank_m,
                                "rel_extra_sum": rel_es, "rel_extra_mean": rel_em,
                                "rel_rank_sum": rel_rs, "rel_rank_mean": rel_rm,
                                "comp_nat_extra_sum": cnat_es, "comp_nat_extra_mean": cnat_em,
                                "comp_nat_rank_sum": cnat_rs, "comp_nat_rank_mean": cnat_rm,
                                "comp_norm_extra_sum": cnrm_es, "comp_norm_extra_mean": cnrm_em,
                                "comp_norm_rank_sum": cnrm_rs, "comp_norm_rank_mean": cnrm_rm,
                                "wrong_nat_extra_sum": float(np.mean(wn_es)), "wrong_nat_extra_mean": float(np.mean(wn_em)),
                                "wrong_nat_rank_sum": float(np.mean(wn_rs)), "wrong_nat_rank_mean": float(np.mean(wn_rm)),
                                "wrong_norm_extra_sum": float(np.mean(wm_es)), "wrong_norm_extra_mean": float(np.mean(wm_em)),
                                "wrong_norm_rank_sum": float(np.mean(wm_rs)), "wrong_norm_rank_mean": float(np.mean(wm_rm)),
                                "rand_extra_sum": float(np.mean(rn_es)), "rand_extra_mean": float(np.mean(rn_em)),
                                "rand_rank_sum": float(np.mean(rn_rs)), "rand_rank_mean": float(np.mean(rn_rm)),
                                "pt_rel_extra_sum": pt_rel_es, "pt_wrong_nat_extra_sum": pt_wn_es,
                                "pt_rand_extra_sum": pt_rnd_es, "pt_rel_rank_sum": pt_rel_rs,
                                "win_rel_vs_wrong_nat": float(np.mean([1.0 if rel_es > v else (0.5 if rel_es == v else 0.0) for v in wn_es])),
                                "win_rel_vs_wrong_norm": float(np.mean([1.0 if rel_es > v else (0.5 if rel_es == v else 0.0) for v in wm_es])),
                                "win_rel_vs_rand": float(np.mean([1.0 if rel_es > v else (0.5 if rel_es == v else 0.0) for v in rn_es])),
                                "win_comp_norm_vs_wrong_norm": float(np.mean([1.0 if cnrm_es > v else (0.5 if cnrm_es == v else 0.0) for v in wm_es])),
                            })

                        dom_rec = {
                            "domain": d,
                            "no_patch_max_err": dom_np_err,
                            "no_patch_ranks": dom_np_ranks,
                            "moved_checks_passed": dom_moved_ok,
                            "rows": dom_rows,
                            "elapsed_s": round(time.time() - t_d, 1),
                        }
                        nfc.atomic_write_json(ck_d, dom_rec)
                        print(
                            f"[N3 patch L{l} {d_idx + 1:2d}/{len(test_doms)} {d}] "
                            f"rel={np.mean([r['rel_extra_sum'] for r in dom_rows]):+.3f} "
                            f"wm={np.mean([r['wrong_norm_extra_sum'] for r in dom_rows]):+.3f} "
                            f"rnd={np.mean([r['rand_extra_sum'] for r in dom_rows]):+.3f} "
                            f"({dom_rec['elapsed_s']}s)",
                            flush=True,
                        )

                    no_patch_max_err = max(no_patch_max_err, float(dom_rec["no_patch_max_err"]))
                    no_patch_ranks.extend(dom_rec["no_patch_ranks"])
                    moved_checks_passed += int(dom_rec["moved_checks_passed"])
                    all_rows.extend(dom_rec["rows"])

                by_dom = {d: [r for r in all_rows if r["domain"] == d] for d in test_doms}

                def _dom_vec(field: str) -> np.ndarray:
                    return np.array([float(np.mean([r[field] for r in by_dom[d]])) for d in test_doms], dtype=np.float64)

                v_rel = _dom_vec("rel_extra_sum")
                v_wn = _dom_vec("wrong_nat_extra_sum")
                v_wm = _dom_vec("wrong_norm_extra_sum")
                v_rn = _dom_vec("rand_extra_sum")
                v_pt = _dom_vec("pt_rel_extra_sum")
                v_cn = _dom_vec("comp_norm_extra_sum")
                v_rel_m = _dom_vec("rel_extra_mean")
                v_wn_m = _dom_vec("wrong_nat_extra_mean")
                v_wm_m = _dom_vec("wrong_norm_extra_mean")
                v_rn_m = _dom_vec("rand_extra_mean")

                summary_l = {
                    "layer": l,
                    "rel_depth": round(l / max(n_layers, 1), 3),
                    "lam": lam,
                    "n_domains": len(test_doms),
                    "n_pairs": len(pairs),
                    "elapsed_s": round(time.time() - t_l, 1),
                    "no_patch_max_abs_diff": float(no_patch_max_err),
                    "no_patch_mean_rank": float(np.mean(no_patch_ranks)),
                    "moved_candidates_checks_passed": moved_checks_passed,
                    "means": {
                        k: float(np.mean([r[k] for r in all_rows]))
                        for k in (
                            "cos_pred_true", "cos_comp_pred", "pred_over_dir",
                            "role_only_rank_sum", "role_only_rank_mean",
                            "rel_extra_sum", "rel_extra_mean", "rel_rank_sum", "rel_rank_mean",
                            "comp_nat_extra_sum", "comp_nat_extra_mean", "comp_nat_rank_sum",
                            "comp_norm_extra_sum", "comp_norm_extra_mean", "comp_norm_rank_sum",
                            "wrong_nat_extra_sum", "wrong_nat_extra_mean", "wrong_nat_rank_sum",
                            "wrong_norm_extra_sum", "wrong_norm_extra_mean", "wrong_norm_rank_sum",
                            "rand_extra_sum", "rand_extra_mean", "rand_rank_sum",
                            "pt_rel_extra_sum", "pt_wrong_nat_extra_sum", "pt_rand_extra_sum", "pt_rel_rank_sum",
                            "win_rel_vs_wrong_nat", "win_rel_vs_wrong_norm", "win_rel_vs_rand",
                            "win_comp_norm_vs_wrong_norm",
                        )
                    },
                    "contrasts_sum": {
                        "rel_minus_wrong_nat": rsl.summarize_paired(v_rel - v_wn, seed=nfc.DEFAULT_SEED + l + 1),
                        "rel_minus_wrong_norm": rsl.summarize_paired(v_rel - v_wm, seed=nfc.DEFAULT_SEED + l + 2),
                        "rel_minus_rand": rsl.summarize_paired(v_rel - v_rn, seed=nfc.DEFAULT_SEED + l + 3),
                        "rel_minus_pt": rsl.summarize_paired(v_rel - v_pt, seed=nfc.DEFAULT_SEED + l + 4),
                        "wrong_nat_minus_rand": rsl.summarize_paired(v_wn - v_rn, seed=nfc.DEFAULT_SEED + l + 5),
                        "comp_norm_minus_wrong_norm": rsl.summarize_paired(v_cn - v_wm, seed=nfc.DEFAULT_SEED + l + 6),
                        "comp_norm_minus_rand": rsl.summarize_paired(v_cn - v_rn, seed=nfc.DEFAULT_SEED + l + 7),
                        "win_rel_vs_wrong_nat_minus_chance": rsl.summarize_paired(_dom_vec("win_rel_vs_wrong_nat") - 0.5, seed=nfc.DEFAULT_SEED + l + 8),
                        "win_rel_vs_wrong_norm_minus_chance": rsl.summarize_paired(_dom_vec("win_rel_vs_wrong_norm") - 0.5, seed=nfc.DEFAULT_SEED + l + 9),
                    },
                    "contrasts_mean_tok": {
                        "rel_minus_wrong_nat": rsl.summarize_paired(v_rel_m - v_wn_m, seed=nfc.DEFAULT_SEED + l + 21),
                        "rel_minus_wrong_norm": rsl.summarize_paired(v_rel_m - v_wm_m, seed=nfc.DEFAULT_SEED + l + 22),
                        "rel_minus_rand": rsl.summarize_paired(v_rel_m - v_rn_m, seed=nfc.DEFAULT_SEED + l + 23),
                    },
                    "rows": all_rows,
                }
                nfc.atomic_write_json(ck_l, summary_l)
                for f in dom_ck_dir.glob("*.json"):
                    f.unlink()
                dom_ck_dir.rmdir()

            engine_reports[str(l)] = summary_l
            m = summary_l["means"]
            cs = summary_l["contrasts_sum"]
            print(
                f"[N3 Stage 3 L{l}] rel={m['rel_extra_sum']:+.3f} comp_nrm={m['comp_norm_extra_sum']:+.3f} "
                f"wn={m['wrong_nat_extra_sum']:+.3f} wm={m['wrong_norm_extra_sum']:+.3f} "
                f"rnd={m['rand_extra_sum']:+.3f} pt={m['pt_rel_extra_sum']:+.3f} | "
                f"rel-wm={cs['rel_minus_wrong_norm']['mean']:+.3f} (p={cs['rel_minus_wrong_norm']['p_gt']:.4f}) "
                f"comp-wm={cs['comp_norm_minus_wrong_norm']['mean']:+.3f} (p={cs['comp_norm_minus_wrong_norm']['p_gt']:.4f}) "
                f"win_wm={m['win_rel_vs_wrong_norm']:.3f} ro_rank={m['role_only_rank_sum']:.3f}->rel={m['rel_rank_sum']:.3f}",
                flush=True,
            )

    if tmp_stacks_path.is_file():
        tmp_stacks_path.unlink()

    summary = {
        "experiment": "ndif_n3_rotate_l9",
        "meta": session.meta,
        "code_sha256": nfc.sha256_file(Path(__file__)),
        "grid_sha256": grid_sha,
        "ext_layers": ext_layers,
        "patch_layers": patch_layers,
        "ridge": ridge,
        "lam": lam,
        "stage2": stage2,
        "engine_patching": engine_reports,
        "n_ndif_jobs": session.n_jobs_submitted,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    nfc.atomic_write_json(out_dir / "n3_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment N3 (Law L9 & Engine Patching) on NDIF")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ridge", type=float, default=10.0)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--vecs-per-job", type=int, default=4)
    ap.add_argument("--skip-engine", action="store_true")
    args = ap.parse_args(argv)
    session = nfc.NDIFModelSession(args.model)
    run_n3(
        session, args.out_dir,
        ridge=args.ridge, lam=args.lam, vecs_per_job=args.vecs_per_job, skip_engine=args.skip_engine,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
