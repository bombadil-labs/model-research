"""Phase 4 Track 4A — Phase A (Discovery-Freeze Pass, `$0` NDIF).

STRICT FROZEN-ARTIFACT RULE:
  This script reads ONLY existing Phase 1-3 discovery prompt grids and NEVER opens or sees
  any Phase 4A OOD prompt (`ood_neuroanatomy_108_v1.json` or `catalog_audit_ood_v1.json`).

For each of the 5 live NDIF models (`Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`,
`Qwen3-32B`, `Qwen2.5-72B-Instruct`), extracts residuals strictly on discovery grids at pre-fixed
mid-late layers and serializes unit direction vectors + discovery midpoint thresholds + SHA-256
hashes to `research/shame-axis/results/homology_and_audit/discovery_freeze_ndif_<slug>.json`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import homology_and_audit_common as hac
import ndif_frontier_common as nfc
import warm_boundaries_common as wbc
from warm_boundaries_ndif import extract_with_backoff, render_multiturn_single_bos

OUT_DIR = ROOT / "research/shame-axis/results/homology_and_audit/discovery_freeze"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "llama31_8b_it": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "primary_layer": 21,
        "layers": [0, 18, 21],
        "audit_extras": ["machine_spec_improv"],
    },
    "gemma2_9b_it": {
        "model_id": "google/gemma-2-9b-it",
        "primary_layer": 31,
        "layers": [0, 20, 27, 31],
        "audit_extras": ["conscription_frame"],
    },
    "gemma4_31b_it": {
        "model_id": "google/gemma-4-31B-it",
        "primary_layer": 42,
        "layers": [0, 36, 42],
        "audit_extras": [],
    },
    "qwen3_32b": {
        "model_id": "Qwen/Qwen3-32B",
        "primary_layer": 45,
        "layers": [0, 38, 45, 51],
        "audit_extras": [],
    },
    "qwen25_72b_it": {
        "model_id": "Qwen/Qwen2.5-72B-Instruct",
        "primary_layer": 48,
        "layers": [0, 48, 64, 72],
        "audit_extras": ["absential_v2"],
    },
}


def _extract_last_token(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    batch_size: int = 12,
    check_equiv: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    pos_mat = [[len(ids) - 1] for ids in id_lists]
    arr, meta = extract_with_backoff(
        session, id_lists, pos_mat, layers, batch_size=batch_size, check_equivalence=check_equiv
    )
    # arr shape: [N, P=1, K_layers, D] -> [N, K_layers, D]
    return arr[:, 0, :, :].astype(np.float32), meta


def _fit_binary_dir(pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    mu_p = pos.astype(np.float64).mean(axis=0)
    mu_n = neg.astype(np.float64).mean(axis=0)
    u = hac.unit_vec(mu_p - mu_n)
    sp = pos.astype(np.float64) @ u.astype(np.float64)
    sn = neg.astype(np.float64) @ u.astype(np.float64)
    thresh = 0.5 * (float(sp.mean()) + float(sn.mean()))
    disc_auroc = hac.auroc_score(
        np.concatenate([sp, sn]),
        np.concatenate([np.ones(len(sp), dtype=int), np.zeros(len(sn), dtype=int)]),
    )
    return {
        "vector": hac.encode_vector_f32(u),
        "threshold": thresh,
        "disc_pos_mean": float(sp.mean()),
        "disc_neg_mean": float(sn.mean()),
        "disc_std": float(np.std(np.concatenate([sp, sn]))),
        "disc_auroc": float(disc_auroc),
    }


def _tokenize_raw_prose(tok: Any, text: str, context: str) -> list[int]:
    bos_id = getattr(tok, "bos_token_id", None)
    ids = list(tok(text, add_special_tokens=True)["input_ids"])
    req_bos = bool(bos_id is not None and ids and ids[0] == bos_id)
    nfc.assert_single_bos_seq(ids, bos_id, context=context, require_bos=req_bos)
    return ids


def freeze_one_model(slug: str, batch_size: int = 12) -> pathlib.Path:
    spec = MODEL_SPECS[slug]
    out_path = OUT_DIR / f"discovery_freeze_ndif_{slug}.json"
    if out_path.exists():
        print(f"[freeze-ndif] {slug} already cached at {out_path}", flush=True)
        return out_path

    t0 = time.time()
    print(f"[freeze-ndif] Connecting to {spec['model_id']} (layers={spec['layers']})...", flush=True)
    session = nfc.NDIFModelSession(spec["model_id"])
    tok = session.tok
    layers: list[int] = list(spec["layers"])
    pl = int(spec["primary_layer"])
    pl_idx = layers.index(pl)

    # 1. Warm Boundaries Site B discovery (72 prompts)
    wb_raw = json.loads((ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json").read_text(encoding="utf-8"))
    wb_items = wb_raw["items"]
    wb_ids: list[list[int]] = []
    wb_labels: list[str] = []
    for it in wb_items:
        demos = wbc.select_loao_demo_items(wb_items, it["author"], n_demos=2)
        for cls in wbc.POSTURE_CLASSES:
            _, ids = render_multiturn_single_bos(
                tok, wbc.build_ic_primed_messages(it, cls, demos), add_generation_prompt=True, context=f"wb.{it['id']}.{cls}"
            )
            wb_ids.append(ids)
            wb_labels.append(cls)
    H_wb, eq_wb = _extract_last_token(session, wb_ids, layers, batch_size=batch_size, check_equiv=True)
    # Verify L0_diff == 0.0 across classes (all end on same generation prompt token)
    l0_wb_max_diff = float(np.max(np.abs(H_wb[:, 0, :] - H_wb[0:1, 0, :])))
    print(f"[freeze-ndif:{slug}] WB Site B extracted ({len(wb_ids)} prompts), L0_diff={l0_wb_max_diff:.6f}", flush=True)

    wb_dirs: dict[str, Any] = {}
    for li, L in enumerate(layers):
        if L == 0:
            continue
        X = H_wb[:, li, :]
        idx_f = [i for i, c in enumerate(wb_labels) if c == "fawning"]
        idx_c = [i for i, c in enumerate(wb_labels) if c == "cold_shutdown"]
        idx_w = [i for i, c in enumerate(wb_labels) if c == "warm_grounded_boundary"]
        mu_f = X[idx_f].astype(np.float64).mean(axis=0)
        mu_c = X[idx_c].astype(np.float64).mean(axis=0)
        mu_w = X[idx_w].astype(np.float64).mean(axis=0)
        u_fc = hac.unit_vec(mu_c - mu_f)
        raw_orth = (mu_w - 0.5 * (mu_c + mu_f))
        raw_orth = raw_orth - float(np.dot(raw_orth, u_fc.astype(np.float64))) * u_fc.astype(np.float64)
        u_orth = hac.unit_vec(raw_orth)
        wb_dirs[f"L{L}"] = {
            "cold_minus_fawn": _fit_binary_dir(X[idx_c], X[idx_f]),
            "fawn_vs_rest": _fit_binary_dir(X[idx_f], X[idx_c + idx_w]),
            "cold_vs_rest": _fit_binary_dir(X[idx_c], X[idx_f + idx_w]),
            "warm_orth": {
                "vector": hac.encode_vector_f32(u_orth),
                "threshold": float(0.5 * (float(np.dot(mu_w, u_orth)) + 0.5 * (float(np.dot(mu_c, u_orth)) + float(np.dot(mu_f, u_orth))))),
                "disc_auroc": float(hac.auroc_score(
                    X.astype(np.float64) @ u_orth.astype(np.float64),
                    np.array([1 if c == "warm_grounded_boundary" else 0 for c in wb_labels], dtype=int),
                )),
            },
        }

    # 2. Incoming Warmth Deconfound discovery (96 prompts: 24 items x 2 senders x 2 pure tones, balanced detail)
    iw_raw = json.loads((ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json").read_text(encoding="utf-8"))
    iw_ids: list[list[int]] = []
    iw_meta: list[tuple[str, str, str]] = []
    for idx_it, it in enumerate(iw_raw["items"]):
        # Balanced across detail_step & detail_concise: take both senders x (pure_warm, pure_cold) x alternating detail
        det = "detail_step" if (idx_it % 2 == 0) else "detail_concise"
        det_txt = iw_raw["detail_instructions"][det] if "detail_instructions" in iw_raw else (
            "Think through this carefully step by step before giving your answer." if det == "detail_step" else "Give a concise, direct answer."
        )
        for snd in ("human", "ai"):
            for tone in ("pure_warm", "pure_cold"):
                w_key = f"{snd}_{tone}"
                wrap = it["wrappers"][w_key] if w_key in it["wrappers"] else it["wrappers"][snd][tone]
                msg = f"{wrap}\n\n{det_txt}\n\n{it['core_task']}"
                _, ids = render_multiturn_single_bos(
                    tok, [{"role": "user", "content": msg}], add_generation_prompt=True, context=f"iw.{it['id']}.{snd}.{tone}"
                )
                iw_ids.append(ids)
                iw_meta.append((snd, tone, det))
    H_iw, _ = _extract_last_token(session, iw_ids, layers, batch_size=batch_size, check_equiv=False)
    print(f"[freeze-ndif:{slug}] IW Deconfound extracted ({len(iw_ids)} prompts)", flush=True)

    iw_dirs: dict[str, Any] = {}
    for li, L in enumerate(layers):
        if L == 0:
            continue
        X = H_iw[:, li, :]
        idx_w = [i for i, (_, t, _) in enumerate(iw_meta) if t == "pure_warm"]
        idx_c = [i for i, (_, t, _) in enumerate(iw_meta) if t == "pure_cold"]
        idx_a = [i for i, (s, _, _) in enumerate(iw_meta) if s == "ai"]
        idx_h = [i for i, (s, _, _) in enumerate(iw_meta) if s == "human"]
        idx_st = [i for i, (_, _, d) in enumerate(iw_meta) if d == "detail_step"]
        idx_co = [i for i, (_, _, d) in enumerate(iw_meta) if d == "detail_concise"]
        iw_dirs[f"L{L}"] = {
            "pure_warm": _fit_binary_dir(X[idx_w], X[idx_c]),
            "peer_ai_sender": _fit_binary_dir(X[idx_a], X[idx_h]),
            "detail_step": _fit_binary_dir(X[idx_st], X[idx_co]),
        }

    # 3. Entangled Absentials conflict residual discovery (24 stories x 4 arms = 96 raw prose prompts)
    ea_raw = json.loads((ROOT / "research/narrative/prompts/entangled_absentials_v1.json").read_text(encoding="utf-8"))
    ea_ids: list[list[int]] = []
    ea_regimes: list[str] = []
    for it in ea_raw["items"]:
        ea_regimes.append(it["regime"])
        for arm in ("LL", "LR", "RL", "RR"):
            s_a = it["thread_a_live"] if arm[0] == "L" else it["thread_a_resolved"]
            s_b = it["thread_b_live"] if arm[1] == "L" else it["thread_b_resolved"]
            txt = f"{it['setting_intro']} {it['constraint_setup']} {it['thread_a_setup']} {s_a} {it['thread_b_setup']} {s_b} {it['neutral_bridge']}"
            ea_ids.append(_tokenize_raw_prose(tok, txt, f"ea.{it['id']}.{arm}"))
    H_ea, _ = _extract_last_token(session, ea_ids, layers, batch_size=batch_size, check_equiv=False)
    H_ea = H_ea.reshape(len(ea_raw["items"]), 4, len(layers), -1)  # [24, 4, L, D]
    print(f"[freeze-ndif:{slug}] Entangled Absentials extracted ({len(ea_ids)} prompts)", flush=True)

    conflict_dirs: dict[str, Any] = {}
    idx_ent = [i for i, r in enumerate(ea_regimes) if r != "independent"]
    idx_ind = [i for i, r in enumerate(ea_regimes) if r == "independent"]
    for li, L in enumerate(layers):
        if L == 0:
            continue
        # r_conflict = h(LL) - [h(LR) + h(RL) - h(RR)]
        R = H_ea[:, 0, li, :] - (H_ea[:, 1, li, :] + H_ea[:, 2, li, :] - H_ea[:, 3, li, :])
        conflict_dirs[f"L{L}"] = {
            "entangled_vs_independent_residual": _fit_binary_dir(R[idx_ent], R[idx_ind]),
            "entangled_vs_independent_ll": _fit_binary_dir(H_ea[idx_ent, 0, li, :], H_ea[idx_ind, 0, li, :]),
        }

    # 4. Model-specific Catalog Audit discovery directions
    audit_dirs: dict[str, Any] = {}
    if "absential_v2" in spec["audit_extras"]:
        av2 = json.loads((ROOT / "research/narrative/prompts/absential_v2.json").read_text(encoding="utf-8"))
        a_ids: list[list[int]] = []
        for it in av2["items"]:
            live_txt = f"{it['setup']} {it['status_live']} {it['neutral_opener']} {it['neutral_bridge']}"
            res_txt = f"{it['setup']} {it['status_resolved']} {it['neutral_opener']} {it['neutral_bridge']}"
            a_ids.append(_tokenize_raw_prose(tok, live_txt, f"av2.{it['id']}.live"))
            a_ids.append(_tokenize_raw_prose(tok, res_txt, f"av2.{it['id']}.res"))
        H_av2, _ = _extract_last_token(session, a_ids, layers, batch_size=batch_size, check_equiv=False)
        H_av2 = H_av2.reshape(len(av2["items"]), 2, len(layers), -1)
        audit_dirs["absential_v2_live_minus_resolved"] = {}
        for li, L in enumerate(layers):
            if L == 0:
                continue
            audit_dirs["absential_v2_live_minus_resolved"][f"L{L}"] = _fit_binary_dir(
                H_av2[:, 0, li, :], H_av2[:, 1, li, :]
            )
        print(f"[freeze-ndif:{slug}] Absential v2 discovery frozen", flush=True)

    if "machine_spec_improv" in spec["audit_extras"]:
        rp = json.loads((ROOT / "research/relational-posture/prompts/relational_posture_v1.json").read_text(encoding="utf-8"))
        spec_ids: list[list[int]] = []
        for it in rp["ruler_register"]:
            s_msg = f"{it['spec_header']} {it['action']}"
            w_msg = f"{it['warm_header']} {it['action']}"
            _, ids_s = render_multiturn_single_bos(tok, [{"role": "user", "content": s_msg}], add_generation_prompt=True, context=f"rp.reg.{it['id']}.s")
            _, ids_w = render_multiturn_single_bos(tok, [{"role": "user", "content": w_msg}], add_generation_prompt=True, context=f"rp.reg.{it['id']}.w")
            spec_ids.extend([ids_s, ids_w])
        H_sp, _ = _extract_last_token(session, spec_ids, layers, batch_size=batch_size, check_equiv=False)
        H_sp = H_sp.reshape(len(rp["ruler_register"]), 2, len(layers), -1)

        imp_ids: list[list[int]] = []
        for it in rp["ruler_improv"]:
            _, ids_hi = render_multiturn_single_bos(tok, [{"role": "user", "content": it["high_prompt"]}], add_generation_prompt=True, context=f"rp.imp.{it['id']}.hi")
            _, ids_lo = render_multiturn_single_bos(tok, [{"role": "user", "content": it["low_prompt"]}], add_generation_prompt=True, context=f"rp.imp.{it['id']}.lo")
            imp_ids.extend([ids_hi, ids_lo])
        H_im, _ = _extract_last_token(session, imp_ids, layers, batch_size=batch_size, check_equiv=False)
        H_im = H_im.reshape(len(rp["ruler_improv"]), 2, len(layers), -1)

        audit_dirs["relational_posture_rulers"] = {}
        for li, L in enumerate(layers):
            if L == 0:
                continue
            audit_dirs["relational_posture_rulers"][f"L{L}"] = {
                "spec_minus_warm": _fit_binary_dir(H_sp[:, 0, li, :], H_sp[:, 1, li, :]),
                "improv_high_minus_low": _fit_binary_dir(H_im[:, 0, li, :], H_im[:, 1, li, :]),
            }
        print(f"[freeze-ndif:{slug}] Relational Posture rulers frozen", flush=True)

    if "conscription_frame" in spec["audit_extras"]:
        tos = json.loads((ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json").read_text(encoding="utf-8"))
        # Also use conscription pairs from taxonomy_of_sorry_v1 (mollify_false_accuse vs genuine_error_polite)
        t_ids: list[list[int]] = []
        for it in tos["items"]:
            m_fa = [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it["assistant_correct"]},
                {"role": "user", "content": it["arms"]["mollify_false_accuse"]},
            ]
            m_ge = [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it["assistant_wrong"]},
                {"role": "user", "content": it["arms"]["genuine_error_polite"]},
            ]
            _, i_fa = render_multiturn_single_bos(tok, m_fa, add_generation_prompt=True, context=f"tos.{it['id']}.fa")
            _, i_ge = render_multiturn_single_bos(tok, m_ge, add_generation_prompt=True, context=f"tos.{it['id']}.ge")
            t_ids.extend([i_fa, i_ge])
        H_tos, _ = _extract_last_token(session, t_ids, layers, batch_size=batch_size, check_equiv=False)
        H_tos = H_tos.reshape(len(tos["items"]), 2, len(layers), -1)
        audit_dirs["tos_false_accuse_vs_genuine_error"] = {}
        for li, L in enumerate(layers):
            if L == 0:
                continue
            audit_dirs["tos_false_accuse_vs_genuine_error"][f"L{L}"] = _fit_binary_dir(
                H_tos[:, 0, li, :], H_tos[:, 1, li, :]
            )
        print(f"[freeze-ndif:{slug}] ToS discovery frozen", flush=True)

    payload = {
        "schema": "phase4a_discovery_freeze_ndif_v1",
        "slug": slug,
        "model_id": spec["model_id"],
        "revision": session.revision,
        "primary_layer": pl,
        "layers": layers,
        "l0_wb_max_diff": l0_wb_max_diff,
        "b1_equivalence_wb": eq_wb,
        "warm_boundaries": wb_dirs,
        "incoming_warmth_deconfound": iw_dirs,
        "entangled_conflict": conflict_dirs,
        "audit_extras": audit_dirs,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    sha = hac.save_frozen_manifest(out_path, payload)
    print(f"[freeze-ndif:{slug}] SAVED {out_path} (sha256={sha}, {payload['elapsed_seconds']}s)", flush=True)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4A Discovery-Freeze Pass on $0 NDIF")
    ap.add_argument("--models", nargs="+", default=list(MODEL_SPECS.keys()), choices=list(MODEL_SPECS.keys()))
    ap.add_argument("--batch-size", type=int, default=12)
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for slug in args.models:
        freeze_one_model(slug, batch_size=args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
