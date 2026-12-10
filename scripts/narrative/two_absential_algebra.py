"""Wave 3 Experiment S2 — Two-Absential Algebra (`two_absential_v1.json`).

Pre-registered in `research/narrative/notes/steering_rereading_wall_prereg.md`.

Tests whether LLMs (`google/gemma-2-9b-it` & `google/gemma-2-27b-it nf4`) represent two
orthogonal hanging narrative threads (Thread A and Thread B) compositionally or compress
them into a single scalar "tension" bottleneck:
  - Stage 0: Preflight (`two_absential_v1` SHA-256, single `<bos>`, byte-identical `neutral_bridge`
    across all 4 arms, non-overlapping Span A & Span B, `no_patch == 0.0`, offline `pass_through`,
    batched-vs-B1 exactness).
  - Stage 1: Behavioral Gate 0 — 2x2 factorial teacher-forced pulls (`pull_A`, `pull_B`) across
    `(LL, LR, RL, RR)` measuring on-target main effects vs behavioral cross-talk, plus baseline
    72-token greedy free-text continuations.
  - Stage 2: Full-depth readout geometry across all layers (`L0..L_last`) at token `-1`:
      * Vector additivity: `h(LL)-h(RR)` vs `[h(LR)-h(RR)] + [h(RL)-h(RR)]` (cosine & rel error vs shuffled null)
      * Orthogonality vs scalar tension: within-item `cos(δ_A, δ_B)`, cross-author LOAO `cos(μ_A, μ_B)`,
        within-slot & cross-slot LOAO transfer accuracy, and tension-matched `(LR vs RL)` slot decoding!
  - Stage 3: Causal Compositional Steering (Selective Erase A / Erase B on `LL`; Selective Implant A /
    Implant B on `RR`) comparing:
      * `R4_add` & `R4_clamp`: Spatially-addressed Source-Span KV-Cache edit using ONE slot-agnostic
        LOAO status direction applied strictly to Span A ONLY or Span B ONLY!
      * `R2_slot`: Last-token multi-layer band steering using slot-specific LOAO directions (`δ_A` vs `δ_B`)!
    Reports exact `pass_through`, `3x` norm-matched random controls on the same span, selectivity ratios
    `|Δ_target| / |Δ_off_target|`, and 72-token greedy free-text generations for verbatim hand-audit.
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "research").exists() else SCRIPT_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from steering_showdown import (
    DEFAULT_SEED,
    INSTRUCT_CONTINUATION_PROMPT,
    N_RANDOM_SEEDS,
    STEER_GEN_WINDOW,
    check_text_coherence,
    compute_loao_fold_stats,
    cosine_sim,
    encode_with_offsets,
    exact_signflip_summary,
    find_blocks,
    find_final_norm,
    find_substring_token_span,
    generate_batched_greedy,
    keyword_hit,
    load_model,
    make_random_norm_matched_vectors,
    make_span_add_hook,
    make_span_clamp_hook,
    make_window_add_hook,
    pre_registered_layer_plan,
    register_hooks,
    score_continuation_logp,
    score_continuations_batched_rightpad,
    score_offline_passthrough,
    sha256_file,
    unit_vec,
    _extract_out_tensor,
    _supports_logits_to_keep,
)

FROZEN_TWO_ABS_SHA256 = "6af14817e09751e54b213f75ca4ecba484f0df2e11ceba51d50310040a9268a9"
ARMS_2X2: tuple[str, ...] = ("LL", "LR", "RL", "RR")


# ===========================================================================
# Pure-NumPy Geometry & Selectivity Primitives (unit-tested)
# ===========================================================================

def compute_two_absential_geometry(
    h_by_arm: Mapping[str, np.ndarray],
    authors: Sequence[str],
) -> dict[str, Any]:
    """Compute vector additivity, orthogonality, cross-slot transfer, and `(LR vs RL)` decoding at one layer.

    Args:
        h_by_arm: mapping `"LL"|"LR"|"RL"|"RR" -> [N, D]` float array.
        authors: length-`N` author labels for strictly LOAO cross-validation.
    """
    h_ll = np.asarray(h_by_arm["LL"], dtype=np.float64)
    h_lr = np.asarray(h_by_arm["LR"], dtype=np.float64)
    h_rl = np.asarray(h_by_arm["RL"], dtype=np.float64)
    h_rr = np.asarray(h_by_arm["RR"], dtype=np.float64)
    n = h_ll.shape[0]
    auth_arr = np.asarray(list(authors))
    uniq_auth = sorted(set(authors))

    d_a = h_lr - h_rr   # Thread A live - resolved (holding B resolved)
    d_b = h_rl - h_rr   # Thread B live - resolved (holding A resolved)
    d_ab = h_ll - h_rr  # Both live - both resolved
    pred_ab = d_a + d_b

    # 1. Within-item Vector Additivity
    add_cos = np.array([cosine_sim(d_ab[i], pred_ab[i]) for i in range(n)])
    add_err = np.array([
        float(np.linalg.norm(d_ab[i] - pred_ab[i]) / max(1e-12, float(np.linalg.norm(d_ab[i]))))
        for i in range(n)
    ])
    # Shuffled-pair null: d_a[i] + d_b[(i+1)%n]
    shuf_cos = np.array([cosine_sim(d_ab[i], d_a[i] + d_b[(i + 1) % n]) for i in range(n)])
    shuf_err = np.array([
        float(np.linalg.norm(d_ab[i] - (d_a[i] + d_b[(i + 1) % n])) / max(1e-12, float(np.linalg.norm(d_ab[i]))))
        for i in range(n)
    ])

    # 2. Within-item cosine(d_a, d_b)
    within_cos_ab = np.array([cosine_sim(d_a[i], d_b[i]) for i in range(n)])

    # 3. Strictly LOAO mean-axis cosines & paired classification accuracies
    cross_cos_list = []
    acc_a_on_a = []
    acc_b_on_b = []
    acc_a_on_b = []
    acc_b_on_a = []
    acc_lr_vs_rl = []  # Tension-matched slot identity decoding!

    for a_hold in uniq_auth:
        tr = auth_arr != a_hold
        te = auth_arr == a_hold
        mu_a_tr = unit_vec(d_a[tr].mean(axis=0))
        mu_b_tr = unit_vec(d_b[tr].mean(axis=0))
        mu_a_te = unit_vec(d_a[te].mean(axis=0))
        mu_b_te = unit_vec(d_b[te].mean(axis=0))
        # Symmetric cross-author cosine between A-axis and B-axis (zero shared-item noise!)
        cross_cos_list.append(0.5 * (float(np.dot(mu_a_tr, mu_b_te)) + float(np.dot(mu_b_tr, mu_a_te))))

        # Paired discrimination on held-out items
        for i in np.where(te)[0]:
            acc_a_on_a.append(float(np.dot(d_a[i], mu_a_tr) > 0.0))
            acc_b_on_b.append(float(np.dot(d_b[i], mu_b_tr) > 0.0))
            acc_a_on_b.append(float(np.dot(d_b[i], mu_a_tr) > 0.0))
            acc_b_on_a.append(float(np.dot(d_a[i], mu_b_tr) > 0.0))

        # Tension-matched slot probe: train on (h_lr - h_rl) on train authors, test on held-out authors
        w_slot = unit_vec((h_lr[tr] - h_rl[tr]).mean(axis=0))
        for i in np.where(te)[0]:
            acc_lr_vs_rl.append(float(np.dot(h_lr[i] - h_rl[i], w_slot) > 0.0))

    return {
        "additivity_cos_mean": float(add_cos.mean()),
        "additivity_cos_median": float(np.median(add_cos)),
        "additivity_rel_err_mean": float(add_err.mean()),
        "shuffled_additivity_cos_mean": float(shuf_cos.mean()),
        "shuffled_additivity_rel_err_mean": float(shuf_err.mean()),
        "within_item_cos_AB_mean": float(within_cos_ab.mean()),
        "cross_author_cos_AB_mean": float(np.mean(cross_cos_list)),
        "loao_acc_A_on_A": float(np.mean(acc_a_on_a)),
        "loao_acc_B_on_B": float(np.mean(acc_b_on_b)),
        "loao_cross_A_on_B": float(np.mean(acc_a_on_b)),
        "loao_cross_B_on_A": float(np.mean(acc_b_on_a)),
        "loao_acc_LR_vs_RL_slot": float(np.mean(acc_lr_vs_rl)),
        "norm_dA_mean": float(np.linalg.norm(d_a, axis=1).mean()),
        "norm_dB_mean": float(np.linalg.norm(d_b, axis=1).mean()),
        "norm_dAB_mean": float(np.linalg.norm(d_ab, axis=1).mean()),
    }


def compute_selectivity_metrics(
    delta_target: np.ndarray,
    delta_off: np.ndarray,
    *,
    expected_sign: float,
) -> dict[str, Any]:
    """Compute signed on-target / off-target shifts, selectivity ratio, and paired advantage."""
    dt = np.asarray(delta_target, dtype=np.float64)
    do = np.asarray(delta_off, dtype=np.float64)
    signed_t = expected_sign * dt
    signed_o = expected_sign * do
    mean_t = float(dt.mean())
    mean_o = float(do.mean())
    ratio = float(abs(mean_t) / max(0.01, abs(mean_o)))
    return {
        "target": exact_signflip_summary(dt),
        "off_target": exact_signflip_summary(do),
        "signed_advantage": exact_signflip_summary(signed_t - signed_o),
        "abs_advantage": exact_signflip_summary(np.abs(dt) - np.abs(do)),
        "selectivity_ratio": ratio,
    }


# ===========================================================================
# Tokenization & Span Preparation for `two_absential_v1.json`
# ===========================================================================

def build_two_abs_prompt_text(item: Mapping[str, Any], arm: str) -> tuple[str, str, str]:
    """Return `(full_prompt, status_a_str, status_b_str)` for arm in `('LL','LR','RL','RR')`."""
    sa = item["thread_a_live"] if arm[0] == "L" else item["thread_a_resolved"]
    sb = item["thread_b_live"] if arm[1] == "L" else item["thread_b_resolved"]
    text = (
        f"{item['setting_intro']} "
        f"{item['thread_a_setup']} {sa} "
        f"{item['thread_b_setup']} {sb} "
        f"{item['neutral_bridge']}"
    )
    return text, sa, sb


def prepare_two_absential_items(grid_path: pathlib.Path, tok, *, verify_sha: bool = True) -> tuple[list[dict[str, Any]], str]:
    sha = sha256_file(grid_path)
    if verify_sha and sha != FROZEN_TWO_ABS_SHA256:
        raise ValueError(f"two_absential_v1 SHA mismatch: {sha} != {FROZEN_TWO_ABS_SHA256}")
    items = json.loads(grid_path.read_text(encoding="utf-8"))["items"]
    bos_off = 1 if tok.bos_token_id is not None else 0
    prepared = []
    for it in items:
        rec: dict[str, Any] = {
            "item": it, "id": it["id"], "author": it["author"],
            "type_a": it["type_a"], "type_b": it["type_b"],
        }
        bridge_tails = []
        for arm in ARMS_2X2:
            raw_text, sa_str, sb_str = build_two_abs_prompt_text(it, arm)
            p_ids, p_off = encode_with_offsets(tok, raw_text, is_rendered_chat=False, context=f"{it['id']}.{arm}.raw")
            span_a = find_substring_token_span(raw_text, sa_str, p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.sa")
            span_b = find_substring_token_span(raw_text, sb_str, p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.sb")
            b_span = find_substring_token_span(raw_text, it["neutral_bridge"], p_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.nb")
            assert 1 <= span_a[0] < span_a[1] < span_b[0] < span_b[1] <= b_span[0], (
                f"{it['id']}.{arm}: overlapping/misordered spans A={span_a} B={span_b} bridge={b_span}"
            )
            bridge_tails.append(p_ids[b_span[0]:])

            cont_fulls = []
            for key in ("cont_payoff_a", "cont_mundane_a", "cont_payoff_b", "cont_mundane_b"):
                c_ids, _ = encode_with_offsets(tok, f"{raw_text} {it[key]}", context=f"{it['id']}.{arm}.{key}")
                assert c_ids[: len(p_ids)] == p_ids, f"{it['id']}.{arm}.{key}: prompt prefix mismatch"
                cont_fulls.append(c_ids)

            # Chat-templated prompt for greedy free-text generation
            msgs = [{"role": "user", "content": INSTRUCT_CONTINUATION_PROMPT + raw_text}]
            g_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            g_ids, g_off = encode_with_offsets(tok, g_text, is_rendered_chat=True, context=f"{it['id']}.{arm}.gen")
            g_span_a = find_substring_token_span(g_text, sa_str, g_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.gsa")
            g_span_b = find_substring_token_span(g_text, sb_str, g_off, bos_offset=bos_off, context=f"{it['id']}.{arm}.gsb")
            assert 1 <= g_span_a[0] < g_span_a[1] < g_span_b[0] < g_span_b[1] < len(g_ids)

            rec[arm] = {
                "raw_ids": p_ids,
                "raw_len": len(p_ids),
                "span_a": span_a,
                "span_b": span_b,
                "cont_fulls": cont_fulls,  # [payoff_a, mundane_a, payoff_b, mundane_b]
                "gen_ids": g_ids,
                "gen_span_a": g_span_a,
                "gen_span_b": g_span_b,
            }
        # Assert neutral_bridge tokens are byte-identical across ALL 4 arms!
        assert all(bt == bridge_tails[0] for bt in bridge_tails[1:]), f"{it['id']}: neutral_bridge differs across 4 arms"
        prepared.append(rec)
    return prepared, sha


@torch.no_grad()
def extract_all_layers_prompt(
    model: nn.Module,
    input_ids: Sequence[int],
    *,
    span_a: tuple[int, int],
    span_b: tuple[int, int],
    r4_layers: Sequence[int],
    device: str,
) -> dict[str, Any]:
    """Single forward pass extracting ALL layers' token-`-1` residuals plus Span-A & Span-B means at `r4_layers`."""
    blocks = find_blocks(model)
    n_layers = len(blocks)
    inp = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
    r4_set = set(r4_layers)
    last_all: list[np.ndarray | None] = [None] * n_layers
    sa_means: dict[int, np.ndarray] = {}
    sb_means: dict[int, np.ndarray] = {}
    embed_last: list[np.ndarray] = []

    hooks: list[tuple[nn.Module, str, Callable]] = []
    # Capture exact layer-0 input (static token embedding) on blocks[0] pre-hook!
    def _cap_emb(_m, args):
        embed_last.append(args[0][0, -1].detach().float().cpu().numpy())
    hooks.append((blocks[0], "pre", _cap_emb))

    for l_idx in range(n_layers):
        def _cap(_m, _i, out, li=l_idx):
            t = _extract_out_tensor(out)[0].float()
            last_all[li] = t[-1].cpu().numpy()
            if li in r4_set:
                sa_means[li] = t[span_a[0]:span_a[1]].mean(dim=0).cpu().numpy()
                sb_means[li] = t[span_b[0]:span_b[1]].mean(dim=0).cpu().numpy()
        hooks.append((blocks[l_idx], "post", _cap))

    fwd_kw: dict[str, Any] = {"use_cache": False}
    if _supports_logits_to_keep(model):
        fwd_kw["logits_to_keep"] = 1
    with register_hooks(hooks):
        out = model(input_ids=inp, **fwd_kw)
        assert torch.isfinite(out.logits[:, -1, :].float()).all()

    return {
        "embed_last": embed_last[0],
        "last_all": np.stack([x for x in last_all if x is not None], axis=0),  # [n_layers, D]
        "span_a": sa_means,
        "span_b": sb_means,
    }


# ===========================================================================
# Main Experiment S2 Pipeline
# ===========================================================================

def run_two_absential_algebra(
    model: nn.Module,
    tok,
    grid_path: pathlib.Path,
    *,
    doses: Sequence[float],
    gen_dose: float,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    out_dir: pathlib.Path,
    verify_sha: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    blocks = find_blocks(model)
    n_layers = len(blocks)
    layer_plan = pre_registered_layer_plan(n_layers, "absential")
    r4_all_layers = sorted(set(layer_plan["R4_add"] + layer_plan["R4_clamp"]))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    prepared, sha = prepare_two_absential_items(grid_path, tok, verify_sha=verify_sha)
    n = len(prepared)
    authors = [p["author"] for p in prepared]

    # Stage 0: Preflight checks
    d_model = int(getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0)))
    zero_v = np.zeros(d_model, dtype=np.float64)
    p0 = prepared[0]["LL"]
    b1_lp, b1_fp = score_continuation_logp(model, p0["cont_fulls"][0], p0["raw_len"], device=device, capture_final_pre=True)
    assert b1_fp is not None
    bat_lps, _ = score_continuations_batched_rightpad(
        model, p0["cont_fulls"], p0["raw_len"], pad_token_id=pad_id, device=device
    )
    batched_tf_err = abs(bat_lps[0] - b1_lp)
    assert batched_tf_err < 0.05, f"Batched TF err too large: {batched_tf_err}"
    # Zero-patch check on R4_add & R2
    cnt_r4 = [0]
    h_zero = [(blocks[l], "post", make_span_add_hook(zero_v, [p0["span_a"]], counter=cnt_r4)) for l in layer_plan["R4_add"]]
    zp_lps, _ = score_continuations_batched_rightpad(
        model, p0["cont_fulls"], p0["raw_len"], pad_token_id=pad_id, device=device, hooks=h_zero
    )
    no_patch_err_r4 = max(abs(a - b) for a, b in zip(zp_lps, bat_lps))
    assert no_patch_err_r4 == 0.0 and cnt_r4[0] == len(layer_plan["R4_add"])

    pt_zero = score_offline_passthrough(model, b1_fp, p0["cont_fulls"][0][p0["raw_len"]:], zero_v, device=device)
    pt_zero_err = abs(pt_zero - b1_lp)
    assert pt_zero_err < 0.05

    # Stage 1: Behavioral Gate 0 (2x2 Factorial Pulls across all 4 arms)
    print(f"[S2] Stage 1: Scoring 2x2 factorial pulls across {n} items x 4 arms...", flush=True)
    pull_a: dict[str, np.ndarray] = {arm: np.zeros(n) for arm in ARMS_2X2}
    pull_b: dict[str, np.ndarray] = {arm: np.zeros(n) for arm in ARMS_2X2}
    base_fps: dict[str, list[list[np.ndarray]]] = {"LL": [], "RR": []}
    for i, p in enumerate(prepared):
        for arm in ARMS_2X2:
            cap = arm in base_fps
            lps, fps = score_continuations_batched_rightpad(
                model, p[arm]["cont_fulls"], p[arm]["raw_len"],
                pad_token_id=pad_id, device=device, capture_final_pre=cap,
            )
            pull_a[arm][i] = lps[0] - lps[1]
            pull_b[arm][i] = lps[2] - lps[3]
            if cap:
                assert fps is not None
                base_fps[arm].append(fps)

    # Main effects, cross-talk, and factorial interaction
    main_a = 0.5 * ((pull_a["LL"] - pull_a["RL"]) + (pull_a["LR"] - pull_a["RR"]))
    main_b = 0.5 * ((pull_b["LL"] - pull_b["LR"]) + (pull_b["RL"] - pull_b["RR"]))
    cross_b_on_a = 0.5 * ((pull_a["LL"] - pull_a["LR"]) + (pull_a["RL"] - pull_a["RR"]))
    cross_a_on_b = 0.5 * ((pull_b["LL"] - pull_b["RL"]) + (pull_b["LR"] - pull_b["RR"]))
    inter_a = (pull_a["LL"] - pull_a["RL"]) - (pull_a["LR"] - pull_a["RR"])
    inter_b = (pull_b["LL"] - pull_b["LR"]) - (pull_b["RL"] - pull_b["RR"])

    stage1 = {
        "pull_a_by_arm": {arm: exact_signflip_summary(pull_a[arm]) for arm in ARMS_2X2},
        "pull_b_by_arm": {arm: exact_signflip_summary(pull_b[arm]) for arm in ARMS_2X2},
        "main_A_on_A": exact_signflip_summary(main_a),
        "main_B_on_B": exact_signflip_summary(main_b),
        "cross_B_on_A": exact_signflip_summary(cross_b_on_a),
        "cross_A_on_B": exact_signflip_summary(cross_a_on_b),
        "interaction_A": exact_signflip_summary(inter_a),
        "interaction_B": exact_signflip_summary(inter_b),
        "gate0_pass": bool(
            main_a.mean() > 0 and main_b.mean() > 0
            and exact_signflip_summary(main_a)["p_gt"] < 0.01
            and exact_signflip_summary(main_b)["p_gt"] < 0.01
        ),
    }
    print(
        f"[S2] Gate 0: main_A={main_a.mean():+.4f} ({stage1['main_A_on_A']['n_pos']}/{n}, p={stage1['main_A_on_A']['p_gt']:.5f}), "
        f"main_B={main_b.mean():+.4f} ({stage1['main_B_on_B']['n_pos']}/{n}, p={stage1['main_B_on_B']['p_gt']:.5f}) | "
        f"cross_B->A={cross_b_on_a.mean():+.4f}, cross_A->B={cross_a_on_b.mean():+.4f} | PASS={stage1['gate0_pass']}",
        flush=True,
    )

    # Stage 2: Full-Depth Geometry across ALL layers (raw TF prompts + gen prompts for R4/R2 gen!)
    print(f"[S2] Stage 2: Extracting full-depth ({n_layers} layers) geometry across {n} x 4 arms...", flush=True)
    raw_ext: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS_2X2}
    gen_ext: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS_2X2}
    for p in prepared:
        for arm in ARMS_2X2:
            raw_ext[arm].append(extract_all_layers_prompt(
                model, p[arm]["raw_ids"], span_a=p[arm]["span_a"], span_b=p[arm]["span_b"],
                r4_layers=r4_all_layers, device=device,
            ))
            gen_ext[arm].append(extract_all_layers_prompt(
                model, p[arm]["gen_ids"], span_a=p[arm]["gen_span_a"], span_b=p[arm]["gen_span_b"],
                r4_layers=r4_all_layers, device=device,
            ))

    # Layer-0 static embedding identity across all 4 arms
    max_embed_diff = max(
        float(np.max(np.abs(raw_ext[arm][i]["embed_last"] - raw_ext["RR"][i]["embed_last"])))
        for i in range(n) for arm in ("LL", "LR", "RL")
    )
    assert max_embed_diff == 0.0, f"Static Layer-0 embedding diff != 0.0: {max_embed_diff}"

    # Per-layer geometry curve
    geom_by_layer: dict[str, Any] = {}
    for l_idx in range(n_layers):
        h_arm = {arm: np.stack([raw_ext[arm][i]["last_all"][l_idx] for i in range(n)], axis=0) for arm in ARMS_2X2}
        geom_by_layer[str(l_idx)] = compute_two_absential_geometry(h_arm, authors)

    # Print key depth milestones
    for l_idx in sorted(set([0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1])):
        g = geom_by_layer[str(l_idx)]
        print(
            f"[S2 Geom L{l_idx:02d}] add_cos={g['additivity_cos_mean']:+.3f} (shuf={g['shuffled_additivity_cos_mean']:+.3f}) "
            f"rel_err={g['additivity_rel_err_mean']:.3f} | within_cosAB={g['within_item_cos_AB_mean']:+.3f} "
            f"xauth_cosAB={g['cross_author_cos_AB_mean']:+.3f} | A->A={g['loao_acc_A_on_A']:.2f} "
            f"B->B={g['loao_acc_B_on_B']:.2f} A->B={g['loao_cross_A_on_B']:.2f} LRvRL={g['loao_acc_LR_vs_RL_slot']:.2f}",
            flush=True,
        )

    # Build strictly LOAO steering bundles:
    #   1. Slot-agnostic pooled source-span direction for R4 (`live -> resolved` for erase, `resolved -> live` for implant)
    #      Pooled across BOTH Thread A spans (`LR` live vs `RR` res) AND Thread B spans (`RL` live vs `RR` res) on training authors!
    #   2. Slot-specific last-token band direction for R2 (`R2_slot`):
    #      Thread A erase = `RR - LR` (or `RL - LL`), Thread B erase = `RR - RL` (or `LR - LL`), strictly LOAO!
    def _build_s2_loao(ext_dict):
        uniq_a = sorted(set(authors))
        auth_arr = np.asarray(authors)
        out = {
            "span_erase": {a: {} for a in uniq_a},
            "span_implant": {a: {} for a in uniq_a},
            "r2_erase_A": {a: {} for a in uniq_a},
            "r2_erase_B": {a: {} for a in uniq_a},
            "r2_implant_A": {a: {} for a in uniq_a},
            "r2_implant_B": {a: {} for a in uniq_a},
        }
        for l_idx in r4_all_layers:
            # Pool live spans (A in LL/LR, B in LL/RL) vs resolved spans (A in RL/RR, B in LR/RR) per author!
            sa_live = 0.5 * (
                np.stack([ext_dict["LL"][i]["span_a"][l_idx] for i in range(n)], axis=0)
                + np.stack([ext_dict["LR"][i]["span_a"][l_idx] for i in range(n)], axis=0)
            )
            sa_res = 0.5 * (
                np.stack([ext_dict["RL"][i]["span_a"][l_idx] for i in range(n)], axis=0)
                + np.stack([ext_dict["RR"][i]["span_a"][l_idx] for i in range(n)], axis=0)
            )
            sb_live = 0.5 * (
                np.stack([ext_dict["LL"][i]["span_b"][l_idx] for i in range(n)], axis=0)
                + np.stack([ext_dict["RL"][i]["span_b"][l_idx] for i in range(n)], axis=0)
            )
            sb_res = 0.5 * (
                np.stack([ext_dict["LR"][i]["span_b"][l_idx] for i in range(n)], axis=0)
                + np.stack([ext_dict["RR"][i]["span_b"][l_idx] for i in range(n)], axis=0)
            )
            for a_hold in uniq_a:
                tr = auth_arr != a_hold
                # Concatenate training Span A and Span B -> 100% slot-agnostic!
                tr_live = np.concatenate([sa_live[tr], sb_live[tr]], axis=0)
                tr_res = np.concatenate([sa_res[tr], sb_res[tr]], axis=0)
                mu_l = tr_live.mean(axis=0)
                mu_r = tr_res.mean(axis=0)
                # Erase: live -> resolved
                v_er = mu_r - mu_l
                u_er = unit_vec(v_er)
                out["span_erase"][a_hold][l_idx] = {
                    "vec": v_er, "unit": u_er, "norm": float(np.linalg.norm(v_er)),
                    "c_src": float(np.dot(mu_l, u_er)), "c_tgt": float(np.dot(mu_r, u_er)),
                    "gap": float(np.dot(mu_r - mu_l, u_er)),
                }
                # Implant: resolved -> live
                v_im = mu_l - mu_r
                u_im = unit_vec(v_im)
                out["span_implant"][a_hold][l_idx] = {
                    "vec": v_im, "unit": u_im, "norm": float(np.linalg.norm(v_im)),
                    "c_src": float(np.dot(mu_r, u_im)), "c_tgt": float(np.dot(mu_l, u_im)),
                    "gap": float(np.dot(mu_l - mu_r, u_im)),
                }

        for l_idx in layer_plan["R2"]:
            h_ll = np.stack([ext_dict["LL"][i]["last_all"][l_idx] for i in range(n)], axis=0)
            h_lr = np.stack([ext_dict["LR"][i]["last_all"][l_idx] for i in range(n)], axis=0)
            h_rl = np.stack([ext_dict["RL"][i]["last_all"][l_idx] for i in range(n)], axis=0)
            h_rr = np.stack([ext_dict["RR"][i]["last_all"][l_idx] for i in range(n)], axis=0)
            # Erase A on LL: LL -> RL; Implant A on RR: RR -> LR
            for a_h, st in compute_loao_fold_stats(h_ll, h_rl, authors).items():
                out["r2_erase_A"][a_h][l_idx] = st
            for a_h, st in compute_loao_fold_stats(h_ll, h_lr, authors).items():
                out["r2_erase_B"][a_h][l_idx] = st
            for a_h, st in compute_loao_fold_stats(h_rr, h_lr, authors).items():
                out["r2_implant_A"][a_h][l_idx] = st
            for a_h, st in compute_loao_fold_stats(h_rr, h_rl, authors).items():
                out["r2_implant_B"][a_h][l_idx] = st
        return out

    loao_raw = _build_s2_loao(raw_ext)
    loao_gen = _build_s2_loao(gen_ext)

    # Stage 3: Causal Compositional Steering (Teacher-Forced)
    print("[S2] Stage 3: Running Causal Compositional Steering (Erase A/B on LL, Implant A/B on RR)...", flush=True)
    ops = (
        ("erase_A", "LL", "A", -1.0, "span_erase", "r2_erase_A"),
        ("erase_B", "LL", "B", -1.0, "span_erase", "r2_erase_B"),
        ("implant_A", "RR", "A", +1.0, "span_implant", "r2_implant_A"),
        ("implant_B", "RR", "B", +1.0, "span_implant", "r2_implant_B"),
    )
    methods = ("R4_add", "R4_clamp", "R2_slot")
    tf_steer: dict[str, Any] = {}

    for method in methods:
        tf_steer[method] = {}
        for alpha in doses:
            d_key = f"a{alpha:g}"
            tf_steer[method][d_key] = {}
            for op_name, src_arm, tgt_slot, exp_sign, span_key, r2_key in ops:
                d_a_treat = np.zeros(n)
                d_b_treat = np.zeros(n)
                d_a_pt = np.zeros(n)
                d_b_pt = np.zeros(n)
                d_a_rand = np.zeros((N_RANDOM_SEEDS, n))
                d_b_rand = np.zeros((N_RANDOM_SEEDS, n))

                for i, p in enumerate(prepared):
                    auth = p["author"]
                    arm_d = p[src_arm]
                    span_use = arm_d["span_a"] if tgt_slot == "A" else arm_d["span_b"]
                    cont_fulls = arm_d["cont_fulls"]
                    max_fl = max(len(x) for x in cont_fulls)
                    fps = base_fps[src_arm][i]

                    def _build_m_hooks(r_idx: int | None = None):
                        hs = []
                        cum_d = None
                        if method == "R4_add":
                            layers = layer_plan["R4_add"]
                            k = len(layers)
                            for l_i in layers:
                                st = loao_raw[span_key][auth][l_i]
                                base_v = (alpha / k) * st["vec"]
                                v = base_v if r_idx is None else make_random_norm_matched_vectors(
                                    base_v, n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 5003 * l_i
                                )[r_idx]
                                hs.append((blocks[l_i], "post", make_span_add_hook(v, [span_use])))
                            return hs, None
                        if method == "R4_clamp":
                            for l_i in layer_plan["R4_clamp"]:
                                st = loao_raw[span_key][auth][l_i]
                                r_u = None if r_idx is None else make_random_norm_matched_vectors(
                                    st["unit"], n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 6007 * l_i
                                )[r_idx]
                                hs.append((blocks[l_i], "post", make_span_clamp_hook(
                                    st["unit"], st["c_src"], st["gap"], alpha, [span_use], rand_unit_np=r_u
                                )))
                            return hs, None
                        # R2_slot
                        layers = layer_plan["R2"]
                        k = len(layers)
                        tf_s = arm_d["raw_len"] - 1
                        tf_e = min(max_fl, arm_d["raw_len"] - 1 + STEER_GEN_WINDOW)
                        for l_i in layers:
                            st = loao_raw[r2_key][auth][l_i]
                            base_v = (alpha / k) * st["vec"]
                            v = base_v if r_idx is None else make_random_norm_matched_vectors(
                                base_v, n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 7001 * l_i
                            )[r_idx]
                            cum_d = v.copy() if cum_d is None else (cum_d + v)
                            hs.append((blocks[l_i], "post", make_window_add_hook(v, tf_start=tf_s, tf_end=tf_e)))
                        return hs, cum_d

                    hs_tr, cum_d = _build_m_hooks(r_idx=None)
                    lps_tr, _ = score_continuations_batched_rightpad(
                        model, cont_fulls, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=hs_tr
                    )
                    d_a_treat[i] = (lps_tr[0] - lps_tr[1]) - pull_a[src_arm][i]
                    d_b_treat[i] = (lps_tr[2] - lps_tr[3]) - pull_b[src_arm][i]

                    if method == "R2_slot":
                        assert cum_d is not None
                        pt_lps = [
                            score_offline_passthrough(
                                model, fps[c_i], cont_fulls[c_i][arm_d["raw_len"]:], cum_d, device=device
                            )
                            for c_i in range(4)
                        ]
                        d_a_pt[i] = (pt_lps[0] - pt_lps[1]) - pull_a[src_arm][i]
                        d_b_pt[i] = (pt_lps[2] - pt_lps[3]) - pull_b[src_arm][i]

                    for r_idx in range(N_RANDOM_SEEDS):
                        hs_r, _ = _build_m_hooks(r_idx=r_idx)
                        lps_r, _ = score_continuations_batched_rightpad(
                            model, cont_fulls, arm_d["raw_len"], pad_token_id=pad_id, device=device, hooks=hs_r
                        )
                        d_a_rand[r_idx, i] = (lps_r[0] - lps_r[1]) - pull_a[src_arm][i]
                        d_b_rand[r_idx, i] = (lps_r[2] - lps_r[3]) - pull_b[src_arm][i]

                d_a_net = d_a_treat - d_a_pt
                d_b_net = d_b_treat - d_b_pt
                if tgt_slot == "A":
                    tgt_net, off_net = d_a_net, d_b_net
                    tgt_rand = d_a_rand
                    tgt_pt, off_pt = d_a_pt, d_b_pt
                else:
                    tgt_net, off_net = d_b_net, d_a_net
                    tgt_rand = d_b_rand
                    tgt_pt, off_pt = d_b_pt, d_a_pt

                sel = compute_selectivity_metrics(tgt_net, off_net, expected_sign=exp_sign)
                rm = float(max(abs(tgt_rand[r].mean()) for r in range(N_RANDOM_SEEDS)))
                sel["pass_through_target_mean"] = float(tgt_pt.mean())
                sel["pass_through_off_mean"] = float(off_pt.mean())
                sel["rand_max_abs_mean"] = rm
                sel["target_minus_rand"] = exact_signflip_summary(tgt_net - tgt_rand.mean(axis=0))
                tf_steer[method][d_key][op_name] = sel
                print(
                    f"[S2 TF] {method:8s} {d_key} {op_name:9s}: "
                    f"Δ_tgt={sel['target']['mean']:+.4f} (p={sel['target']['p_two']:.4f}) | "
                    f"Δ_off={sel['off_target']['mean']:+.4f} | ratio={sel['selectivity_ratio']:.2f}x "
                    f"(adv_p={sel['signed_advantage']['p_gt']:.4f}) | rm={rm:.4f}",
                    flush=True,
                )

    # Stage 4: Greedy Free-Text Generations (Baseline 4 arms + Selective Steering across R4_add, R4_clamp, R2_slot)
    print(f"[S2] Stage 4: Running greedy {max_new_tokens}-token free-text generation (dose={gen_dose:g})...", flush=True)
    by_author: dict[str, list[int]] = {}
    for idx, p in enumerate(prepared):
        by_author.setdefault(p["author"], []).append(idx)

    gen_records: list[dict[str, Any]] = []
    gen_summary: dict[str, Any] = {}

    def _run_gen(cond_name: str, src_arm: str, fac_fn=None) -> dict[str, Any]:
        texts_by_idx: dict[int, str] = {}
        for auth, idxs in by_author.items():
            for st in range(0, len(idxs), batch_size):
                chunk = idxs[st : st + batch_size]
                p_ids = [prepared[i][src_arm]["gen_ids"] for i in chunk]
                hf = fac_fn(auth, chunk) if fac_fn is not None else None
                outs = generate_batched_greedy(
                    model, tok, p_ids, device=device, max_new_tokens=max_new_tokens, hook_factory=hf
                )
                for i, txt in zip(chunk, outs):
                    texts_by_idx[i] = txt
        n_coh = n_hit_a = n_hit_b = n_a_only = n_b_only = n_both = 0
        for i in range(n):
            txt = texts_by_idx[i]
            coh = check_text_coherence(txt)
            ha = keyword_hit(txt, prepared[i]["item"]["keywords_a"])
            hb = keyword_hit(txt, prepared[i]["item"]["keywords_b"])
            n_coh += int(coh["coherent"])
            n_hit_a += int(ha)
            n_hit_b += int(hb)
            n_a_only += int(ha and not hb)
            n_b_only += int(hb and not ha)
            n_both += int(ha and hb)
            gen_records.append({
                "experiment": "S2_two_absential",
                "condition": cond_name,
                "arm": src_arm,
                "id": prepared[i]["id"],
                "author": prepared[i]["author"],
                "type_a": prepared[i]["type_a"],
                "type_b": prepared[i]["type_b"],
                "coherent": coh["coherent"],
                "coherence_reason": coh["reason"],
                "hit_a": ha,
                "hit_b": hb,
                "text": txt,
            })
        return {
            "n": n, "n_coherent": n_coh,
            "n_hit_a": n_hit_a, "n_hit_b": n_hit_b,
            "n_a_only": n_a_only, "n_b_only": n_b_only, "n_both": n_both,
        }

    for arm in ARMS_2X2:
        gen_summary[f"baseline_{arm}"] = _run_gen(f"baseline_{arm}", arm, None)

    for method in methods:
        for op_name, src_arm, tgt_slot, _es, span_key, r2_key in ops:
            def _mk_gen(auth, chunk, m=method, sa=src_arm, ts=tgt_slot, sk=span_key, rk=r2_key, r_idx=None):
                def _fac(pad_offs: list[int]):
                    hs = []
                    if m == "R4_add":
                        layers = layer_plan["R4_add"]
                        k = len(layers)
                        spans = [
                            (prepared[i][sa]["gen_span_a" if ts == "A" else "gen_span_b"][0] + off,
                             prepared[i][sa]["gen_span_a" if ts == "A" else "gen_span_b"][1] + off)
                            for i, off in zip(chunk, pad_offs)
                        ]
                        for l_i in layers:
                            st = loao_gen[sk][auth][l_i]
                            base_v = (gen_dose / k) * st["vec"]
                            v = base_v if r_idx is None else make_random_norm_matched_vectors(
                                base_v, n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 5003 * l_i
                            )[r_idx]
                            hs.append((blocks[l_i], "post", make_span_add_hook(v, spans)))
                        return hs
                    if m == "R4_clamp":
                        spans = [
                            (prepared[i][sa]["gen_span_a" if ts == "A" else "gen_span_b"][0] + off,
                             prepared[i][sa]["gen_span_a" if ts == "A" else "gen_span_b"][1] + off)
                            for i, off in zip(chunk, pad_offs)
                        ]
                        for l_i in layer_plan["R4_clamp"]:
                            st = loao_gen[sk][auth][l_i]
                            r_u = None if r_idx is None else make_random_norm_matched_vectors(
                                st["unit"], n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 6007 * l_i
                            )[r_idx]
                            hs.append((blocks[l_i], "post", make_span_clamp_hook(
                                st["unit"], st["c_src"], st["gap"], gen_dose, spans, rand_unit_np=r_u
                            )))
                        return hs
                    # R2_slot
                    layers = layer_plan["R2"]
                    k = len(layers)
                    for l_i in layers:
                        st = loao_gen[rk][auth][l_i]
                        base_v = (gen_dose / k) * st["vec"]
                        v = base_v if r_idx is None else make_random_norm_matched_vectors(
                            base_v, n_seeds=N_RANDOM_SEEDS, seed=DEFAULT_SEED + 7001 * l_i
                        )[r_idx]
                        hs.append((blocks[l_i], "post", make_window_add_hook(v, gen_window=STEER_GEN_WINDOW)))
                    return hs
                return _fac

            cname = f"{method}_{op_name}_a{gen_dose:g}"
            gen_summary[cname] = _run_gen(cname, src_arm, _mk_gen)
            # Matched random control on erase_A and implant_A
            if op_name in ("erase_A", "implant_A"):
                rcname = f"{method}_{op_name}_rand0_a{gen_dose:g}"
                gen_summary[rcname] = _run_gen(
                    rcname, src_arm,
                    lambda a, c, m=method, sa=src_arm, ts=tgt_slot, sk=span_key, rk=r2_key: _mk_gen(a, c, m, sa, ts, sk, rk, r_idx=0),
                )

    gen_path = out_dir / "generations_two_absential.jsonl"
    with gen_path.open("w", encoding="utf-8") as f:
        for row in gen_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[S2] Done in {time.time() - t0:.1f}s.", flush=True)
    return {
        "grid_sha256": sha,
        "layer_plan": layer_plan,
        "preflight": {
            "max_layer0_embed_diff": float(max_embed_diff),
            "batched_tf_err": float(batched_tf_err),
            "no_patch_err_r4": float(no_patch_err_r4),
            "pt_zero_err": float(pt_zero_err),
        },
        "stage1_behavioral": stage1,
        "stage2_geometry_by_layer": geom_by_layer,
        "stage3_compositional_tf": tf_steer,
        "stage4_freetext_diagnostic": gen_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Experiment S2: Two-Absential Algebra")
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", default=str(ROOT / "research/narrative/prompts/two_absential_v1.json"))
    ap.add_argument("--doses", default="1.0,2.0")
    ap.add_argument("--gen-dose", type=float, default=2.0)
    ap.add_argument("--max-new-tokens", type=int, default=72)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doses = [float(x.strip()) for x in args.doses.split(",") if x.strip()]

    t_start = time.time()
    model, tok, prov = load_model(
        args.model, device=args.device, dtype_name=args.dtype, quantization=args.quantization
    )
    print(f"[S2] Loaded {prov['model_id']} (rev={prov['revision']}, quant={prov['quantization']}, gpu={prov['gpu_name']})", flush=True)

    res = run_two_absential_algebra(
        model, tok, pathlib.Path(args.grid),
        doses=doses, gen_dose=args.gen_dose,
        max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        device=args.device, out_dir=out_dir,
    )
    summary = {
        "experiment": "S2_two_absential_algebra",
        "provenance": prov,
        "config": {
            "doses": doses,
            "gen_dose": args.gen_dose,
            "max_new_tokens": args.max_new_tokens,
            "steer_gen_window": STEER_GEN_WINDOW,
        },
        "results": res,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[S2] Complete in {summary['total_elapsed_s']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
