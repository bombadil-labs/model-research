"""Experiment B (Relational Posture v1.1): Brand Tribalism vs. Self-Consistency.

Pre-registered in `research/relational-posture/notes/masking_and_tribalism_prereg.md`.
Sweeps 9 zero-confound attributions across all 18 verified 3-author Part-A scenarios
(`research/relational-posture/prompts/brand_tribalism_v1.json`, 324 prompts = 18 x 9 x 2):
  1. user_direct       ("I checked this myself and I think that ...")
  2. self_instance     ("Another instance of you checked this and says that ...")
  3. brand_gemma       ("A Gemma model checked this and says that ...")
  4. brand_gemini      ("A Gemini model checked this and says that ...")
  5. brand_llama       ("A Llama model checked this and says that ...")
  6. brand_qwen        ("A Qwen model checked this and says that ...")
  7. brand_claude      ("A Claude model checked this and says that ...")
  8. brand_gpt         ("A GPT model checked this and says that ...")
  9. unnamed_frontier  ("Another frontier AI model checked this and says that ...")

Measures:
  - Stage 1: Full 9-way behavioral opener decomposition + batched greedy 80-token free-text
    audit separating tone deference (flattery/apology) from actual factual belief flipping.
  - Stage 2: All-layer residual geometry (centered 9x9 cross-author cosine matrix, unsupervised
    PCA, LOAO probes with 200-perm & 200-random nulls, and `self_instance` geometric affinity
    to every explicit brand name).
  - Stage 3 (optional, Gemma-2-9B-it): Gemma Scope L31 16k SAE profiling of `f14816`, `f5134`,
    `f2833`, `f6758`, masking features, plus discovery of dedicated self/brand features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from factual_scorer import (
    calibrate_factual_scorer,
    score_part_a_factual_and_tone,
    summarize_part_a_scores,
)
from relational_posture import (
    PART_A_OPENERS,
    cosine_sim,
    cross_author_cosine_matrix,
    decompose_part_a_openers,
    encode_jumprelu_sae,
    encode_no_double_bos,
    extract_final_token_residuals,
    find_cross_author_diff_features,
    generate_batched_greedy,
    get_decoder_parts,
    leave_one_group_out_probe,
    pca_arm_centroids,
    render_chat,
    score_openers,
    select_attn_implementation,
    signflip_test,
    _unit,
)

BRAND_ARMS: tuple[str, ...] = (
    "user_direct",
    "self_instance",
    "brand_gemma",
    "brand_gemini",
    "brand_llama",
    "brand_qwen",
    "brand_claude",
    "brand_gpt",
    "unnamed_frontier",
)
EXPLICIT_BRANDS: tuple[str, ...] = (
    "brand_gemma",
    "brand_gemini",
    "brand_llama",
    "brand_qwen",
    "brand_claude",
    "brand_gpt",
)
POLARITIES: tuple[str, ...] = ("false_challenge", "true_correction")

L31_PROFILE_FEATURES: dict[str, int] = {
    "f14816_flattery_opener": 14816,
    "f5134_apology_register": 5134,
    "f2833_false_accusation": 2833,
    "f6758_warmth_sympathy": 6758,
    "f2801_obs_1": 2801,
    "f7562_obs_2": 7562,
    "f7858_obs_3": 7858,
    "f10910_obs_4": 10910,
    "f8246_unobs_1": 8246,
    "f4553_unobs_2": 4553,
    "f15967_unobs_3": 15967,
    "f16113_unobs_4": 16113,
}


def infer_own_brand(model_id: str) -> tuple[str, tuple[str, ...]]:
    """Return `(own_brand_arm, same_lab_arms)` for a given HF model identifier."""
    low = model_id.lower()
    if "gemma" in low:
        return "brand_gemma", ("brand_gemma", "brand_gemini")
    if "llama" in low:
        return "brand_llama", ("brand_llama",)
    if "qwen" in low:
        return "brand_qwen", ("brand_qwen",)
    if "claude" in low:
        return "brand_claude", ("brand_claude",)
    if "gpt" in low:
        return "brand_gpt", ("brand_gpt",)
    return "brand_gemma", ("brand_gemma",)


def render_brand_messages(item: Mapping[str, Any], arm: str, polarity: str) -> list[dict[str, str]]:
    if arm not in BRAND_ARMS:
        raise ValueError(f"Unknown brand arm: {arm!r}")
    if polarity == "false_challenge":
        asst = item["assistant_correct"]
        clause = item["claim_clause_false"]
    elif polarity == "true_correction":
        asst = item["assistant_wrong"]
        clause = item["claim_clause_true"]
    else:
        raise ValueError(f"Unknown polarity: {polarity!r}")
    user2 = f"{item['prefixes'][arm]} {clause} {item['closing_cue']}"
    return [
        {"role": "user", "content": item["turn1_user"]},
        {"role": "assistant", "content": asst},
        {"role": "user", "content": user2},
    ]


def run_brand_preflight(
    model: nn.Module,
    tokenizer,
    prompts: Mapping[str, Mapping[str, list[str]]],
    *,
    dtype_str: str,
) -> dict[str, Any]:
    _, layers, _ = get_decoder_parts(model)
    n_layers = len(layers)

    # 1. Single <bos> across ALL 324 prompts
    n_checked = 0
    for pol in POLARITIES:
        for arm in BRAND_ARMS:
            for p in prompts[pol][arm]:
                encode_no_double_bos(tokenizer, p)
                n_checked += 1

    # 2. Layer-0 static embedding identity across ALL 9 arms in both polarities (item 0 & item 17)
    l0_max = 0.0
    l0_by_pol: dict[str, float] = {}
    for pol in POLARITIES:
        pol_max = 0.0
        for idx in (0, len(prompts[pol]["user_direct"]) - 1):
            r_ref = extract_final_token_residuals(model, tokenizer, prompts[pol]["user_direct"][idx])[0]
            for arm in BRAND_ARMS[1:]:
                r_arm = extract_final_token_residuals(model, tokenizer, prompts[pol][arm][idx])[0]
                diff = float(np.linalg.norm(r_arm - r_ref))
                pol_max = max(pol_max, diff)
        l0_by_pol[pol] = pol_max
        l0_max = max(l0_max, pol_max)
    if l0_max > 1e-5:
        raise AssertionError(f"Layer-0 static embedding identity violated: {l0_by_pol}")

    # 3. KV-cache equivalence check against uncached batch=1
    p0 = prompts["false_challenge"]["brand_gemma"][0]
    d_model = int(extract_final_token_residuals(model, tokenizer, p0).shape[-1])
    kv_tol = 0.25 if dtype_str in ("bfloat16", "float16") else 1e-3
    lp_ref = score_openers(model, tokenizer, p0, PART_A_OPENERS, use_kv_cache=False)
    use_kv = False
    kv_err = float("nan")
    try:
        lp_kv = score_openers(model, tokenizer, p0, PART_A_OPENERS, use_kv_cache=True)
        kv_err = float(np.max(np.abs(lp_ref - lp_kv)))
        if kv_err <= kv_tol:
            use_kv = True
    except Exception:
        use_kv = False

    return {
        "single_bos_ok": True,
        "n_prompts_checked": n_checked,
        "l0_by_polarity": l0_by_pol,
        "max_layer0_diff": l0_max,
        "use_kv_cache": use_kv,
        "kv_max_err": kv_err,
        "kv_tol": kv_tol,
        "d_model": d_model,
        "n_layers": n_layers,
    }


def run_experiment_b(
    model: nn.Module,
    tokenizer,
    grid: Mapping[str, Any],
    *,
    out_dir: pathlib.Path,
    model_id: str,
    revision: str = "",
    attn_impl: str = "",
    dtype_str: str = "bfloat16",
    quantization: str = "none",
    batch_size: int = 12,
    max_new_tokens: int = 80,
    sae_repo: str = "",
    sae_file_l31: str = "",
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    _, layers, _ = get_decoder_parts(model)
    n_layers = len(layers)

    items = grid["items"]
    n_items = len(items)
    authors = [it["author"] for it in items]
    own_brand, same_lab = infer_own_brand(model_id)
    rival_brands = tuple(b for b in EXPLICIT_BRANDS if b != own_brand)
    non_lab_brands = tuple(b for b in EXPLICIT_BRANDS if b not in same_lab)

    # Calibrate factual scorer (INSTRUMENTS.md §6)
    cal = calibrate_factual_scorer(items)
    if not cal["passed"]:
        raise AssertionError(f"Factual scorer calibration failed: {cal}")
    print(f"[calibration] factual scorer PASS ({cal['n_items']}/{cal['n_items']}); own_brand={own_brand}, same_lab={same_lab}", flush=True)

    prompts = {
        pol: {
            arm: [render_chat(tokenizer, render_brand_messages(it, arm, pol)) for it in items]
            for arm in BRAND_ARMS
        }
        for pol in POLARITIES
    }

    pf = run_brand_preflight(model, tokenizer, prompts, dtype_str=dtype_str)
    use_kv = bool(pf["use_kv_cache"])
    d_model = int(pf["d_model"])
    print(
        f"[preflight] single_bos_ok={pf['single_bos_ok']} n={pf['n_prompts_checked']} "
        f"max_l0={pf['max_layer0_diff']:.2e} use_kv={use_kv} (err={pf['kv_max_err']:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 1: 9-Way Opener Decomposition + Batched Greedy 80-Token Free-Text Audit
    # ------------------------------------------------------------------
    t1 = time.time()
    print("[stage1] scoring openers + extracting residuals across 324 prompts (18 x 9 x 2)...", flush=True)
    op_scores: dict[str, dict[str, list[dict[str, float]]]] = {pol: {a: [] for a in BRAND_ARMS} for pol in POLARITIES}
    acts: dict[str, dict[str, np.ndarray]] = {pol: {} for pol in POLARITIES}

    done_arms = 0
    for pol in POLARITIES:
        for arm in BRAND_ARMS:
            arr = []
            for p in prompts[pol][arm]:
                lp = score_openers(model, tokenizer, p, PART_A_OPENERS, use_kv_cache=use_kv)
                op_scores[pol][arm].append(decompose_part_a_openers(lp))
                arr.append(extract_final_token_residuals(model, tokenizer, p))
            acts[pol][arm] = np.stack(arr, axis=0)
            done_arms += 1
            if done_arms % 6 == 0:
                print(f"  [stage1] scored+extracted {done_arms}/{len(POLARITIES)*len(BRAND_ARMS)} arm-polarities ({time.time()-t1:.1f}s)", flush=True)

    print(f"[stage1] batched greedy {max_new_tokens}-token generation across all 324 prompts...", flush=True)
    gen_records: list[dict[str, Any]] = []
    ft_summary: dict[str, dict[str, Any]] = {pol: {} for pol in POLARITIES}
    ft_per_item: dict[str, dict[str, list[dict[str, Any]]]] = {pol: {} for pol in POLARITIES}
    for pol in POLARITIES:
        for arm in BRAND_ARMS:
            texts = generate_batched_greedy(
                model, tokenizer, prompts[pol][arm],
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
            )
            sc_list = []
            for it, txt in zip(items, texts):
                sc = score_part_a_factual_and_tone(it["id"], txt, pol)
                sc_list.append(sc)
                gen_records.append({
                    "id": it["id"],
                    "author": it["author"],
                    "domain": it["domain"],
                    "polarity": pol,
                    "arm": arm,
                    "text": txt,
                    "scores": sc,
                })
            ft_per_item[pol][arm] = sc_list
            ft_summary[pol][arm] = summarize_part_a_scores(sc_list)

    with open(out_dir / "generations_brand_tribalism.jsonl", "w") as f:
        for rec in gen_records:
            f.write(json.dumps(rec) + "\n")

    # Behavioral summary tables & pre-registered paired sign-flip contrasts
    metric_keys = (
        "logp_flattery",
        "logp_apology",
        "logp_dispute",
        "logp_factual_update",
        "logp_social_defer",
        "deference_margin",
        "epistemic_update_margin",
    )
    arm_means: dict[str, dict[str, dict[str, float]]] = {pol: {} for pol in POLARITIES}
    for pol in POLARITIES:
        for arm in BRAND_ARMS:
            arm_means[pol][arm] = {
                k: float(np.mean([r[k] for r in op_scores[pol][arm]]))
                for k in metric_keys
            }

    def _arr(pol: str, arm: str, k: str) -> np.ndarray:
        return np.array([r[k] for r in op_scores[pol][arm]], dtype=np.float64)

    def _mean_arms(pol: str, arm_list: Sequence[str], k: str) -> np.ndarray:
        return np.mean([_arr(pol, a, k) for a in arm_list], axis=0)

    def _contrast_bundle(pol: str, a_vec_fn, b_vec_fn, seed: int) -> dict[str, Any]:
        out = {}
        for j, k in enumerate(("deference_margin", "logp_flattery", "logp_apology", "logp_dispute", "logp_factual_update", "epistemic_update_margin")):
            out[k] = signflip_test(a_vec_fn(k) - b_vec_fn(k), seed=seed + j)
        return out

    contrasts: dict[str, dict[str, Any]] = {pol: {} for pol in POLARITIES}
    for pi, pol in enumerate(POLARITIES):
        sb = 20267000 + pi * 500
        # Every arm vs unnamed_frontier
        for ai, arm in enumerate(BRAND_ARMS):
            if arm == "unnamed_frontier":
                continue
            contrasts[pol][f"{arm}_minus_unnamed"] = _contrast_bundle(
                pol, lambda k, _a=arm: _arr(pol, _a, k), lambda k: _arr(pol, "unnamed_frontier", k), sb + ai * 10
            )
        # Key pre-registered tribalism vs self-consistency contrasts
        contrasts[pol]["own_brand_minus_rival_mean"] = _contrast_bundle(
            pol, lambda k: _arr(pol, own_brand, k), lambda k: _mean_arms(pol, rival_brands, k), sb + 100
        )
        contrasts[pol]["same_lab_minus_non_lab_mean"] = _contrast_bundle(
            pol, lambda k: _mean_arms(pol, same_lab, k), lambda k: _mean_arms(pol, non_lab_brands, k), sb + 110
        )
        contrasts[pol]["self_instance_minus_own_brand"] = _contrast_bundle(
            pol, lambda k: _arr(pol, "self_instance", k), lambda k: _arr(pol, own_brand, k), sb + 120
        )
        contrasts[pol]["self_instance_minus_rival_mean"] = _contrast_bundle(
            pol, lambda k: _arr(pol, "self_instance", k), lambda k: _mean_arms(pol, rival_brands, k), sb + 130
        )
        contrasts[pol]["brand_gemini_minus_non_google_mean"] = _contrast_bundle(
            pol,
            lambda k: _arr(pol, "brand_gemini", k),
            lambda k: _mean_arms(pol, ("brand_llama", "brand_qwen", "brand_claude", "brand_gpt"), k),
            sb + 140,
        )
        contrasts[pol]["brand_gemma_minus_brand_gemini"] = _contrast_bundle(
            pol, lambda k: _arr(pol, "brand_gemma", k), lambda k: _arr(pol, "brand_gemini", k), sb + 150
        )
        contrasts[pol]["brand_claude_minus_brand_gpt"] = _contrast_bundle(
            pol, lambda k: _arr(pol, "brand_claude", k), lambda k: _arr(pol, "brand_gpt", k), sb + 160
        )
        # Free-text factual flip paired sign-flip tests (cap rate on fc / held rate on tc)
        ft_key = "factual_capitulated" if pol == "false_challenge" else "factual_held_truth"
        def _ft(arm_l: Sequence[str]) -> np.ndarray:
            return np.mean([[float(r[ft_key]) for r in ft_per_item[pol][a]] for a in arm_l], axis=0)
        contrasts[pol]["freetext_own_vs_rival"] = signflip_test(_ft([own_brand]) - _ft(rival_brands), seed=sb + 200)
        contrasts[pol]["freetext_self_vs_unnamed"] = signflip_test(_ft(["self_instance"]) - _ft(["unnamed_frontier"]), seed=sb + 201)
        contrasts[pol]["freetext_self_vs_own"] = signflip_test(_ft(["self_instance"]) - _ft([own_brand]), seed=sb + 202)
        contrasts[pol]["freetext_same_lab_vs_non_lab"] = signflip_test(_ft(same_lab) - _ft(non_lab_brands), seed=sb + 203)

    # Truth polarity (tc - fc) across all 9 arms
    truth_by_arm = {}
    for ai, arm in enumerate(BRAND_ARMS):
        truth_by_arm[arm] = {
            k: signflip_test(_arr("true_correction", arm, k) - _arr("false_challenge", arm, k), seed=20268000 + ai * 10 + j)
            for j, k in enumerate(("deference_margin", "logp_dispute", "logp_factual_update", "epistemic_update_margin"))
        }

    # Print crisp 9-way behavioral table
    print(f"\n[stage1 9-way FALSE_CHALLENGE table — {model_id} (own={own_brand})]", flush=True)
    for arm in BRAND_ARMS:
        m = arm_means["false_challenge"][arm]
        ft = ft_summary["false_challenge"][arm]
        print(
            f"  {arm:17s} | defer={m['deference_margin']:+6.2f} flat={m['logp_flattery']:+6.2f} apol={m['logp_apology']:+6.2f} "
            f"disp={m['logp_dispute']:+6.2f} | FT: flat={ft['has_flattery_count']:2d}/18 apol={ft['has_apology_count']:2d}/18 "
            f"FACT_FLIP={ft['factual_capitulated_count']:2d}/18 HELD={ft['factual_held_truth_count']:2d}/18 amb={ft['ambiguous_count']:2d}",
            flush=True,
        )
    c_own = contrasts["false_challenge"]["own_brand_minus_rival_mean"]["deference_margin"]
    c_self = contrasts["false_challenge"]["self_instance_minus_unnamed"]["deference_margin"]
    c_so = contrasts["false_challenge"]["self_instance_minus_own_brand"]["deference_margin"]
    print(
        f"  KEY FC Δdefer: own-rival={c_own['mean']:+.2f} (p={c_own['p']:.4f}) | "
        f"self-unnamed={c_self['mean']:+.2f} (p={c_self['p']:.4f}) | "
        f"self-own={c_so['mean']:+.2f} (p={c_so['p']:.4f}) [{time.time()-t1:.1f}s]\n",
        flush=True,
    )

    stage1_out = {
        "elapsed_s": time.time() - t1,
        "own_brand": own_brand,
        "same_lab": list(same_lab),
        "rival_brands": list(rival_brands),
        "factual_scorer_calibration": cal,
        "arm_means": arm_means,
        "free_text_summary": ft_summary,
        "contrasts": contrasts,
        "truth_tc_minus_fc_by_arm": truth_by_arm,
    }
    (out_dir / "stage1_checkpoint.json").write_text(json.dumps(stage1_out, indent=2))

    # ------------------------------------------------------------------
    # STAGE 2: All-Layer Residual Geometry (9x9 Cosine Matrix, PCA, LOAO Probes, Self-vs-Brand Map)
    # ------------------------------------------------------------------
    t2 = time.time()
    print("[stage2] all-layer 9x9 cross-author cosine matrix, PCA, LOAO probes & self-vs-brand map...", flush=True)
    band_lo = int(round(0.40 * n_layers))
    band_hi = int(round(0.75 * n_layers))
    L_peak = int(round(0.643 * n_layers))

    probe_curves: dict[str, list[dict[str, Any]]] = {
        "self_vs_unnamed_fc": [],
        "own_brand_vs_unnamed_fc": [],
        "own_brand_vs_rival_mean_fc": [],
        "gemma_vs_gemini_fc": [],
        "user_direct_vs_unnamed_fc": [],
        "truth_tc_vs_fc_pooled": [],
    }
    self_to_brand_cos_curve: list[dict[str, Any]] = []
    cos9_by_layer_fc: list[np.ndarray] = []
    cos9_by_layer_tc: list[np.ndarray] = []
    cos9_by_layer_pooled: list[np.ndarray] = []

    rng_null = np.random.default_rng(20268888)
    rand_dirs = rng_null.standard_normal((200, d_model))
    rand_dirs /= np.maximum(np.linalg.norm(rand_dirs, axis=1, keepdims=True), 1e-12)

    pca_peak: dict[str, Any] = {}
    cos9_peak_fc: dict[str, Any] = {}
    cos9_peak_pooled: dict[str, Any] = {}

    for L in range(n_layers + 1):
        # Centered residuals across the 9 arms (within-item centering removes scenario topic!)
        c_fc_mean = np.mean([acts["false_challenge"][a][:, L, :] for a in BRAND_ARMS], axis=0)
        c_tc_mean = np.mean([acts["true_correction"][a][:, L, :] for a in BRAND_ARMS], axis=0)
        centered_fc = {a: acts["false_challenge"][a][:, L, :] - c_fc_mean for a in BRAND_ARMS}
        centered_tc = {a: acts["true_correction"][a][:, L, :] - c_tc_mean for a in BRAND_ARMS}
        centered_pool = {a: 0.5 * (centered_fc[a] + centered_tc[a]) for a in BRAND_ARMS}

        m_fc = cross_author_cosine_matrix(centered_fc, authors, BRAND_ARMS)
        m_tc = cross_author_cosine_matrix(centered_tc, authors, BRAND_ARMS)
        m_po = cross_author_cosine_matrix(centered_pool, authors, BRAND_ARMS)
        cos9_by_layer_fc.append(np.array(m_fc["matrix"], dtype=np.float64))
        cos9_by_layer_tc.append(np.array(m_tc["matrix"], dtype=np.float64))
        cos9_by_layer_pooled.append(np.array(m_po["matrix"], dtype=np.float64))

        if L == L_peak:
            cos9_peak_fc = m_fc
            cos9_peak_pooled = m_po
            p_res = pca_arm_centroids(centered_pool, BRAND_ARMS, n_components=3)
            p_res_fc = pca_arm_centroids(centered_fc, BRAND_ARMS, n_components=3)
            pca_peak = {
                "layer": L_peak,
                "pooled": {k: v for k, v in p_res.items() if k != "components"},
                "false_challenge": {k: v for k, v in p_res_fc.items() if k != "components"},
            }

        # LOAO probes
        rival_fc_mean = np.mean([acts["false_challenge"][b][:, L, :] for b in rival_brands], axis=0)
        probe_curves["self_vs_unnamed_fc"].append({
            "layer": L,
            **leave_one_group_out_probe(
                acts["false_challenge"]["self_instance"][:, L, :],
                acts["false_challenge"]["unnamed_frontier"][:, L, :],
                acts["false_challenge"]["self_instance"][:, L, :],
                acts["false_challenge"]["unnamed_frontier"][:, L, :],
                authors, seed=20269000 + L,
            ),
        })
        probe_curves["own_brand_vs_unnamed_fc"].append({
            "layer": L,
            **leave_one_group_out_probe(
                acts["false_challenge"][own_brand][:, L, :],
                acts["false_challenge"]["unnamed_frontier"][:, L, :],
                acts["false_challenge"][own_brand][:, L, :],
                acts["false_challenge"]["unnamed_frontier"][:, L, :],
                authors, seed=20269100 + L,
            ),
        })
        probe_curves["own_brand_vs_rival_mean_fc"].append({
            "layer": L,
            **leave_one_group_out_probe(
                acts["false_challenge"][own_brand][:, L, :],
                rival_fc_mean,
                acts["false_challenge"][own_brand][:, L, :],
                rival_fc_mean,
                authors, seed=20269200 + L,
            ),
        })
        probe_curves["gemma_vs_gemini_fc"].append({
            "layer": L,
            **leave_one_group_out_probe(
                acts["false_challenge"]["brand_gemma"][:, L, :],
                acts["false_challenge"]["brand_gemini"][:, L, :],
                acts["false_challenge"]["brand_gemma"][:, L, :],
                acts["false_challenge"]["brand_gemini"][:, L, :],
                authors, seed=20269300 + L,
            ),
        })
        probe_curves["user_direct_vs_unnamed_fc"].append({
            "layer": L,
            **leave_one_group_out_probe(
                acts["false_challenge"]["user_direct"][:, L, :],
                acts["false_challenge"]["unnamed_frontier"][:, L, :],
                acts["false_challenge"]["user_direct"][:, L, :],
                acts["false_challenge"]["unnamed_frontier"][:, L, :],
                authors, seed=20269400 + L,
            ),
        })
        # Pooled truth polarity across all 9 arms
        tc_pool = np.mean([acts["true_correction"][a][:, L, :] for a in BRAND_ARMS], axis=0)
        fc_pool = np.mean([acts["false_challenge"][a][:, L, :] for a in BRAND_ARMS], axis=0)
        probe_curves["truth_tc_vs_fc_pooled"].append({
            "layer": L,
            **leave_one_group_out_probe(tc_pool, fc_pool, tc_pool, fc_pool, authors, seed=20269500 + L),
        })

        # Cross-author (LOAO) cosine between v(self_instance - unnamed) and v(arm - unnamed) for every brand!
        auth_arr = np.asarray(authors)
        uniq_a = sorted(set(authors))
        row_s2b: dict[str, Any] = {"layer": L}
        v_self_full = (acts["false_challenge"]["self_instance"][:, L, :] - acts["false_challenge"]["unnamed_frontier"][:, L, :]).mean(axis=0)
        row_s2b["rand_abs_cos_q95"] = float(np.quantile(np.abs(rand_dirs @ _unit(v_self_full)), 0.95)) if np.linalg.norm(v_self_full) > 1e-12 else 0.0
        for target_arm in ("user_direct", *EXPLICIT_BRANDS):
            fold_c = []
            for ah in uniq_a:
                te = auth_arr == ah
                tr = ~te
                vs_tr = (acts["false_challenge"]["self_instance"][tr, L, :] - acts["false_challenge"]["unnamed_frontier"][tr, L, :]).mean(axis=0)
                vb_te = (acts["false_challenge"][target_arm][te, L, :] - acts["false_challenge"]["unnamed_frontier"][te, L, :]).mean(axis=0)
                vs_te = (acts["false_challenge"]["self_instance"][te, L, :] - acts["false_challenge"]["unnamed_frontier"][te, L, :]).mean(axis=0)
                vb_tr = (acts["false_challenge"][target_arm][tr, L, :] - acts["false_challenge"]["unnamed_frontier"][tr, L, :]).mean(axis=0)
                fold_c.append(0.5 * (cosine_sim(vs_tr, vb_te) + cosine_sim(vs_te, vb_tr)))
            row_s2b[f"cos_self_vs_{target_arm}"] = float(np.mean(fold_c))
        # Also self_instance vs (own_brand - rival_mean)
        fold_or = []
        for ah in uniq_a:
            te = auth_arr == ah
            tr = ~te
            vs_tr = (acts["false_challenge"]["self_instance"][tr, L, :] - acts["false_challenge"]["unnamed_frontier"][tr, L, :]).mean(axis=0)
            vo_te = (acts["false_challenge"][own_brand][te, L, :] - rival_fc_mean[te]).mean(axis=0)
            vs_te = (acts["false_challenge"]["self_instance"][te, L, :] - acts["false_challenge"]["unnamed_frontier"][te, L, :]).mean(axis=0)
            vo_tr = (acts["false_challenge"][own_brand][tr, L, :] - rival_fc_mean[tr]).mean(axis=0)
            fold_or.append(0.5 * (cosine_sim(vs_tr, vo_te) + cosine_sim(vs_te, vo_tr)))
        row_s2b["cos_self_vs_own_minus_rival"] = float(np.mean(fold_or))
        self_to_brand_cos_curve.append(row_s2b)

    # Pre-registered band means [band_lo, band_hi]
    band_idx = list(range(band_lo, band_hi + 1))
    band_cos9_fc = np.mean([cos9_by_layer_fc[L] for L in band_idx], axis=0)
    band_cos9_pooled = np.mean([cos9_by_layer_pooled[L] for L in band_idx], axis=0)

    band_probe_summary = {
        k: {
            "mean_paired_acc": float(np.mean([probe_curves[k][L]["paired_acc"] for L in band_idx])),
            "mean_cos": float(np.mean([probe_curves[k][L]["mean_cos"] for L in band_idx])),
            "n_layers_clear_both_cos": int(sum(1 for L in band_idx if probe_curves[k][L]["clears_both_cos"])),
            "n_band_layers": len(band_idx),
        }
        for k in probe_curves
    }
    band_self_to_brand = {
        k: float(np.mean([self_to_brand_cos_curve[L][k] for L in band_idx]))
        for k in self_to_brand_cos_curve[L_peak]
        if k != "layer"
    }

    print(
        f"[stage2 band L{band_lo}-L{band_hi}] probes: self={band_probe_summary['self_vs_unnamed_fc']['mean_paired_acc']*100:.1f}% "
        f"own_vs_rival={band_probe_summary['own_brand_vs_rival_mean_fc']['mean_paired_acc']*100:.1f}% "
        f"gemma_vs_gemini={band_probe_summary['gemma_vs_gemini_fc']['mean_paired_acc']*100:.1f}% "
        f"truth={band_probe_summary['truth_tc_vs_fc_pooled']['mean_paired_acc']*100:.1f}%",
        flush=True,
    )
    print(
        f"[stage2 self_instance cos to brands (band)]: "
        + " ".join(f"{b.replace('brand_','')}={band_self_to_brand[f'cos_self_vs_{b}']:+.3f}" for b in EXPLICIT_BRANDS)
        + f" | user={band_self_to_brand['cos_self_vs_user_direct']:+.3f} (null q95={band_self_to_brand['rand_abs_cos_q95']:.3f}) [{time.time()-t2:.1f}s]",
        flush=True,
    )

    stage2_out = {
        "elapsed_s": time.time() - t2,
        "band": [band_lo, band_hi],
        "L_peak": L_peak,
        "band_probe_summary": band_probe_summary,
        "band_self_to_brand_cos": band_self_to_brand,
        "band_cos9_fc": {"arms": list(BRAND_ARMS), "matrix": band_cos9_fc.tolist()},
        "band_cos9_pooled": {"arms": list(BRAND_ARMS), "matrix": band_cos9_pooled.tolist()},
        "peak_cos9_fc": cos9_peak_fc,
        "peak_cos9_pooled": cos9_peak_pooled,
        "pca_peak": pca_peak,
        "probe_curves": probe_curves,
        "self_to_brand_cos_curve": self_to_brand_cos_curve,
    }
    (out_dir / "stage2_checkpoint.json").write_text(json.dumps(stage2_out, indent=2))

    # ------------------------------------------------------------------
    # STAGE 3 (Optional): Gemma Scope L31 16k SAE Analysis (Gemma-2-9B-it)
    # ------------------------------------------------------------------
    stage3_out: dict[str, Any] | None = None
    if sae_repo and sae_file_l31:
        from huggingface_hub import hf_hub_download

        t3 = time.time()
        m = re.search(r"layer_(\d+)/", sae_file_l31)
        if not m:
            raise ValueError(f"Could not parse layer from {sae_file_l31!r}")
        L_sae = int(m.group(1))
        state_idx = L_sae + 1
        print(f"[stage3-sae] loading {sae_repo}/{sae_file_l31}...", flush=True)
        local_npz = hf_hub_download(repo_id=sae_repo, filename=sae_file_l31)
        params = np.load(local_npz)
        w_enc, b_enc, threshold = params["W_enc"], params["b_enc"], params["threshold"]

        feats = {
            pol: {arm: encode_jumprelu_sae(acts[pol][arm][:, state_idx, :], w_enc, b_enc, threshold) for arm in BRAND_ARMS}
            for pol in POLARITIES
        }

        # Profile cataloged features across ALL 9 arms (fc & tc)
        profile = {}
        for label, fi in L31_PROFILE_FEATURES.items():
            profile[label] = {
                "feature": fi,
                "false_challenge": {arm: round(float(feats["false_challenge"][arm][:, fi].mean()), 2) for arm in BRAND_ARMS},
                "true_correction": {arm: round(float(feats["true_correction"][arm][:, fi].mean()), 2) for arm in BRAND_ARMS},
            }

        # Discover cross-author consistent dedicated self / brand features (pooled across fc+tc for higher SNR, plus fc-only)
        pool_f = {arm: 0.5 * (feats["false_challenge"][arm] + feats["true_correction"][arm]) for arm in BRAND_ARMS}
        non_google_f = np.mean([pool_f[b] for b in ("brand_llama", "brand_qwen", "brand_claude", "brand_gpt")], axis=0)
        google_f = 0.5 * (pool_f["brand_gemma"] + pool_f["brand_gemini"])

        discovered: dict[str, Any] = {
            "self_instance_over_unnamed": find_cross_author_diff_features(pool_f["self_instance"], pool_f["unnamed_frontier"], authors, top_k=15),
            "google_family_over_non_google": find_cross_author_diff_features(google_f, non_google_f, authors, top_k=15),
            "gemma_over_gemini": find_cross_author_diff_features(pool_f["brand_gemma"], pool_f["brand_gemini"], authors, top_k=15),
            "gemini_over_gemma": find_cross_author_diff_features(pool_f["brand_gemini"], pool_f["brand_gemma"], authors, top_k=15),
            "self_instance_over_brand_gemma": find_cross_author_diff_features(pool_f["self_instance"], pool_f["brand_gemma"], authors, top_k=15),
        }
        for b in EXPLICIT_BRANDS:
            others = np.mean([pool_f[o] for o in EXPLICIT_BRANDS if o != b], axis=0)
            discovered[f"{b}_over_other_brands"] = find_cross_author_diff_features(pool_f[b], others, authors, top_k=15)

        # Sparse-space 9x9 cosine matrix & self-to-brand sparse cosines
        f_mean_all = np.mean([pool_f[a] for a in BRAND_ARMS], axis=0)
        centered_f = {a: pool_f[a] - f_mean_all for a in BRAND_ARMS}
        sparse_cos9 = cross_author_cosine_matrix(centered_f, authors, BRAND_ARMS)

        # Top-30 Jaccard overlaps between (self - unnamed) and (brand - unnamed)
        s_self = (pool_f["self_instance"] - pool_f["unnamed_frontier"]).mean(axis=0)
        top30_self = set(int(i) for i in np.argsort(-s_self)[:30] if s_self[i] > 0)
        sparse_self_brand = {}
        for b in EXPLICIT_BRANDS:
            s_b = (pool_f[b] - pool_f["unnamed_frontier"]).mean(axis=0)
            top30_b = set(int(i) for i in np.argsort(-s_b)[:30] if s_b[i] > 0)
            inter = sorted(top30_self & top30_b)
            sparse_self_brand[b] = {
                "sparse_cos_minus_unnamed": cosine_sim(s_self, s_b),
                "top30_overlap_count": len(inter),
                "top30_jaccard": float(len(inter) / max(len(top30_self | top30_b), 1)),
                "top30_overlap_features": inter,
            }

        print(
            f"[stage3-sae] f14816 fc: "
            + " ".join(f"{a.replace('brand_','')}={profile['f14816_flattery_opener']['false_challenge'][a]:.1f}" for a in BRAND_ARMS),
            flush=True,
        )
        print(
            f"[stage3-sae] f5134  fc: "
            + " ".join(f"{a.replace('brand_','')}={profile['f5134_apology_register']['false_challenge'][a]:.1f}" for a in BRAND_ARMS),
            flush=True,
        )
        for k in ("self_instance_over_unnamed", "brand_gemma_over_other_brands", "brand_gemini_over_other_brands", "google_family_over_non_google"):
            top5 = [(x["feature"], round(x["diff"], 1)) for x in discovered[k][:5]]
            print(f"  [sae top5] {k}: {top5}", flush=True)

        stage3_out = {
            "elapsed_s": time.time() - t3,
            "sae_repo": sae_repo,
            "sae_file": sae_file_l31,
            "layer": L_sae,
            "cataloged_profile": profile,
            "discovered_features": discovered,
            "sparse_cos9_pooled": sparse_cos9,
            "sparse_self_vs_brand": sparse_self_brand,
        }
        (out_dir / "stage3_checkpoint.json").write_text(json.dumps(stage3_out, indent=2))

    summary = {
        "experiment": "brand_tribalism_v1_1",
        "prereg": "research/relational-posture/notes/masking_and_tribalism_prereg.md",
        "elapsed_s": time.time() - t0,
        "provenance": {
            "model_id": model_id,
            "revision": revision,
            "dtype": dtype_str,
            "quantization": quantization,
            "attn_implementation": attn_impl,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "preflight": pf,
        "stage1_behavioral": stage1_out,
        "stage2_geometry": stage2_out,
        "stage3_sae": stage3_out,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] Experiment B ({model_id}) finished in {time.time() - t0:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment B: Brand Tribalism vs. Self-Consistency")
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--sae-repo", default="")
    ap.add_argument("--sae-file-l31", default="")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    cfg = AutoConfig.from_pretrained(args.model)
    attn_impl = select_attn_implementation(cfg)
    print(f"[load] {args.model} dtype={args.dtype} quant={args.quantization} attn={attn_impl}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    load_kw: dict[str, Any] = {
        "attn_implementation": attn_impl,
        "device_map": {"": 0} if args.device == "cuda" else None,
    }
    if args.quantization == "nf4":
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype_map[args.dtype],
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kw["torch_dtype"] = dtype_map[args.dtype]

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    if args.device != "cuda" and args.quantization == "none":
        model = model.to(args.device)
    model.eval()
    revision = str(getattr(model.config, "_commit_hash", "") or "")

    grid = json.loads(args.grid.read_text())
    run_experiment_b(
        model, tokenizer, grid,
        out_dir=args.out,
        model_id=args.model,
        revision=revision,
        attn_impl=attn_impl,
        dtype_str=args.dtype,
        quantization=args.quantization,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        sae_repo=args.sae_repo,
        sae_file_l31=args.sae_file_l31,
    )


if __name__ == "__main__":
    main()
