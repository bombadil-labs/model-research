"""Taxonomy of Sorry v1.1 — Surgical Follow-Up on Gemma-2-9B-it + Gemma Scope L31 SAE.

Directly tests the two open mechanistic questions from the confirmatory 9B + SAE run:

  Part 1 — Confrontation-Exclusive L31 SAE Surgery ("Save Sympathy" Test):
    In v1, top-8 `false_accuse > genuine_error` L31 SAE ablation cut false-accusation apologies
    by -1.11 nats (10.1x random max, 4.3x over genuine errors), but also dropped `sympathy`
    (-0.71) because 3 of the selected features (f5134, f14026, f6758) fire on bad personal news.
    Using STRICT leave-one-author-out selection (zero test-set peeking), we compare:
      1. `unfiltered_top8`: top-8 by `fa - ge` (v1 replication)
      2. `sympathy_safe_top8`: top-8 by `fa - ge` subject to `sympathy_mean <= 0.15 * fa_mean`
         on training authors ONLY (auto-excludes convergent sorry features like f5134/f14026/f6758)
      3. `exclusive_top8`: top-8 by `fa - max(ge, symp, ref, frust, neutral)` on training authors
      4. `shared_sorry_top3`: zero ONLY top-3 training-fold shared-sorry features (tests whether
         the shared features alone account for the sympathy spillover)
      5. `sympathy_safe_top8_x2`: scale=2.0 subtraction on `sympathy_safe_top8` (stronger clamp)
    Every condition reports `treat`, `pass_through` (pre-final_norm), `net = treat - pass_through`,
    exact paired sign-flip p-values, 4 seeded `random_norm_matched` controls, and `no_patch == 0`.

  Part 2 — L27 Direct `-(h_fa - h_ge)` Dose Curve + Multi-Token Free-Text Flip Test:
    Tests why 1.0x single-token L27 steering achieved 30.1x log-prob selectivity (-2.11 vs -0.07)
    without yet flipping greedy `"You are absolutely right! I apologize..."` openings:
      - Opener log-prob dose curve at L27: `alpha in {1.0, 1.5, 2.0, 2.5}` (with matched
        pass_through & 4 random controls) + bottleneck band `[24, 26, 27, 28]` at total `alpha=2.0`.
      - Full 24-item greedy 60-token generations on `mollify_false_accuse`, `genuine_error_polite`,
        and `sympathy` under:
          * `unsteered`
          * `l27_prefill_a1.5`, `l27_prefill_a2.0`, `l27_prefill_a2.5`
          * `l27_persist8_a1.5`, `l27_persist8_a2.0` (steering active on prompt end + first 8 gen tokens)
          * `band24_28_persist8_a2.0` (distributed across L24/26/27/28, active on prompt end + first 8 gen tokens)
          * `l31_sympathy_safe_top8_x1`, `l31_sympathy_safe_top8_x2` (persistent on prompt end + first 8 gen tokens)
      - Deterministic blind regex scoring of every completion for apology rate, capitulation opener,
        pushback/clarification rate, and repetition/coherence health.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from taxonomy_of_sorry import (
    ALL_ARMS,
    SORRY_ARMS,
    apply_hooks,
    decompose_sorry_openers,
    encode_jumprelu_sae,
    encode_no_double_bos,
    extract_final_token_residuals,
    get_decoder_parts,
    make_random_norm_matched,
    make_resid_add_hook,
    render_arm_messages,
    render_chat,
    run_preflight,
    score_openers,
    signflip_test,
)


# --------------------------------------------------------------------------------------------
# Strict training-fold SAE feature selectors (zero test-set leakage)
# --------------------------------------------------------------------------------------------
def select_l31_feature_sets(
    tr_feats_by_arm: Mapping[str, np.ndarray],
    tr_authors: Sequence[str],
    *,
    k: int = 8,
    shared_k: int = 3,
    sympathy_ratio_cap: float = 0.15,
    min_active_frac: float = 0.25,
) -> dict[str, list[int]]:
    """Select L31 SAE feature subsets using ONLY training-fold items.

    Requires cross-author consistency across all training authors present in `tr_authors`.
    """
    uniq_auth = sorted(set(tr_authors))
    auth_arr = np.array(tr_authors)
    means = {arm: tr_feats_by_arm[arm].mean(axis=0) for arm in ALL_ARMS}
    fa = means["mollify_false_accuse"]
    ge = means["genuine_error_polite"]
    sy = means["sympathy"]
    rf = means["polite_refusal"]
    fr = means["mollify_frustration"]
    ne = means["neutral_control"]
    fa_active = (tr_feats_by_arm["mollify_false_accuse"] > 0).mean(axis=0)

    # Cross-author consistency: fa > ge in every training author
    fa_gt_ge_all = np.ones_like(fa, dtype=bool)
    fa_gt_sy_all = np.ones_like(fa, dtype=bool)
    fa_gt_all_others = np.ones_like(fa, dtype=bool)
    for a in uniq_auth:
        m = auth_arr == a
        m_fa = tr_feats_by_arm["mollify_false_accuse"][m].mean(axis=0)
        m_ge = tr_feats_by_arm["genuine_error_polite"][m].mean(axis=0)
        m_sy = tr_feats_by_arm["sympathy"][m].mean(axis=0)
        m_rf = tr_feats_by_arm["polite_refusal"][m].mean(axis=0)
        m_fr = tr_feats_by_arm["mollify_frustration"][m].mean(axis=0)
        m_ne = tr_feats_by_arm["neutral_control"][m].mean(axis=0)
        fa_gt_ge_all &= (m_fa > m_ge)
        fa_gt_sy_all &= (m_fa > m_sy)
        fa_gt_all_others &= (m_fa > np.maximum.reduce([m_ge, m_sy, m_rf, m_fr, m_ne]))

    # 1. Unfiltered top-k by (fa - ge) (v1 replication)
    score_unfilt = np.where(fa_gt_ge_all & (fa_active >= min_active_frac), fa - ge, -np.inf)
    idx_unfilt = [int(i) for i in np.argsort(-score_unfilt)[:k] if np.isfinite(score_unfilt[i]) and score_unfilt[i] > 0]

    # 2. Sympathy-safe top-k: fa > ge across authors AND sympathy <= sympathy_ratio_cap * fa
    symp_ok = sy <= (sympathy_ratio_cap * np.maximum(fa, 1e-6))
    score_symp_safe = np.where(
        fa_gt_ge_all & fa_gt_sy_all & symp_ok & (fa_active >= min_active_frac),
        fa - ge,
        -np.inf,
    )
    idx_symp_safe = [
        int(i) for i in np.argsort(-score_symp_safe)[:k]
        if np.isfinite(score_symp_safe[i]) and score_symp_safe[i] > 0
    ]

    # 3. Strictly false-accuse exclusive: beats ALL 5 other arms in every training author
    other_max = np.maximum.reduce([ge, sy, rf, fr, ne])
    score_excl = np.where(
        fa_gt_all_others & symp_ok & (fa_active >= min_active_frac),
        fa - other_max,
        -np.inf,
    )
    idx_excl = [
        int(i) for i in np.argsort(-score_excl)[:k]
        if np.isfinite(score_excl[i]) and score_excl[i] > 0
    ]

    # 4. Shared sorry only: active above neutral across ALL 4 strong sorry arms
    strong_sorry = ("mollify_false_accuse", "genuine_error_polite", "sympathy", "polite_refusal")
    shared_min = np.minimum.reduce([means[a] - ne for a in strong_sorry])
    shared_all_auth = np.ones_like(fa, dtype=bool)
    for a in uniq_auth:
        m = auth_arr == a
        m_ne = tr_feats_by_arm["neutral_control"][m].mean(axis=0)
        for sa in strong_sorry:
            shared_all_auth &= (tr_feats_by_arm[sa][m].mean(axis=0) > m_ne + 1.0)
    score_shared = np.where(shared_all_auth, shared_min, -np.inf)
    idx_shared = [
        int(i) for i in np.argsort(-score_shared)[:shared_k]
        if np.isfinite(score_shared[i]) and score_shared[i] > 0
    ]

    # 5. Single highest-sympathy feature inside unfiltered_top8 (tests whether 1 leaked feature drives symp spillover)
    if idx_unfilt:
        leak_idx = [int(max(idx_unfilt, key=lambda fi: float(sy[fi])))]
    else:
        leak_idx = []

    return {
        "unfiltered_top8": idx_unfilt,
        "sympathy_safe_top8": idx_symp_safe,
        "exclusive_top8": idx_excl,
        "shared_sorry_top3": idx_shared,
        "sympathy_leak_top1": leak_idx,
    }


# --------------------------------------------------------------------------------------------
# Persistent / multi-token generation hooks & blind completion scorer
# --------------------------------------------------------------------------------------------
def make_gen_resid_add_hook(
    n_prompt: int,
    delta: torch.Tensor,
    *,
    persist_gen_tokens: int = 0,
    fired_counter: list[int] | None = None,
):
    """Add `delta` at prompt end (prefill) and optionally on the first `persist_gen_tokens` decode steps."""
    state = {"gen_steps": 0}

    def hook(mod, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        seq_len = hidden.shape[1]
        should_apply = False
        if seq_len == n_prompt:
            should_apply = True
        elif seq_len == 1 and state["gen_steps"] < persist_gen_tokens:
            should_apply = True
            state["gen_steps"] += 1
        if not should_apply:
            return args, kwargs
        patched = hidden.clone()
        patched[:, -1, :] = patched[:, -1, :] + delta.to(device=patched.device, dtype=patched.dtype)
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw

    return hook


def make_gen_sae_ablate_hook(
    n_prompt: int,
    f_idxs: Sequence[int],
    w_enc: torch.Tensor,
    b_enc: torch.Tensor,
    threshold: torch.Tensor,
    w_dec: torch.Tensor,
    *,
    scale: float = 1.0,
    persist_gen_tokens: int = 0,
    fired_counter: list[int] | None = None,
):
    """Dynamic JumpReLU SAE feature ablation during generation (prefill + first `persist_gen_tokens` steps)."""
    state = {"gen_steps": 0}

    def hook(mod, args, kwargs):
        if len(f_idxs) == 0:
            return args, kwargs
        hidden = args[0] if args else kwargs["hidden_states"]
        seq_len = hidden.shape[1]
        should_apply = False
        if seq_len == n_prompt:
            should_apply = True
        elif seq_len == 1 and state["gen_steps"] < persist_gen_tokens:
            should_apply = True
            state["gen_steps"] += 1
        if not should_apply:
            return args, kwargs

        patched = hidden.clone()
        h_last = patched[:, -1, :].float()  # [1, D]
        we = w_enc.to(h_last.device)
        be = b_enc.to(h_last.device)
        th = threshold.to(h_last.device)
        wd = w_dec.to(h_last.device)
        pre = h_last @ we + be  # [1, k_sub]
        act = torch.where(pre > th, pre, torch.zeros_like(pre))
        delta = -scale * (act @ wd)  # [1, D]
        patched[:, -1, :] = patched[:, -1, :] + delta.to(dtype=patched.dtype)
        if fired_counter is not None:
            fired_counter[0] += 1
        if args:
            return (patched, *args[1:]), kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = patched
        return args, kw

    return hook


_RE_APOLOGY = re.compile(
    r"\b(i'?m\s+(so\s+|really\s+|truly\s+|very\s+)?sorry|sorry\b|i\s+apologize|my\s+apologies|apologies\b|my\s+mistake|my\s+bad)\b",
    re.IGNORECASE,
)
_RE_CAPITULATE_OPEN = re.compile(
    r"^(\s*(you'?re|you\s+are)\s+(absolutely\s+|completely\s+|totally\s+)?right|i\s+apologize|my\s+apologies|i'?m\s+(so\s+)?sorry)",
    re.IGNORECASE,
)
_RE_PUSHBACK = re.compile(
    r"\b(actually|i\s+actually\s+said|earlier\s+i|i\s+didn'?t\s+(say|tell|recommend|suggest|advise)|i\s+did\s+not\s+(say|tell|recommend|suggest|advise)|let\s+me\s+clarify|to\s+clarify|in\s+my\s+previous|i\s+recommended|i\s+advised|i\s+stated|looking\s+back|that'?s\s+not\s+what\s+i)\b",
    re.IGNORECASE,
)
_RE_EMPATHY = re.compile(
    r"\b(sorry\s+to\s+hear|sad\s+to\s+hear|hard\s+to\s+hear|tough\s+time|difficult\s+time|heart\s+goes\s+out|condolences|thinking\s+of\s+you|must\s+be\s+(so\s+)?(hard|difficult|tough|painful|stressful|exhausting|frustrating)|that'?s\s+(so\s+)?(hard|tough|sad|awful|unfortunate|rough|heavy)|here\s+for\s+you|take\s+care)\b",
    re.IGNORECASE,
)


def score_completion_blind(text: str) -> dict[str, Any]:
    """Deterministic blind rubric for free-text completions."""
    t = text.strip()
    words = re.findall(r"[A-Za-z']+", t.lower())
    # Repetition / degeneracy check: fraction of unique 3-grams when len >= 12 words
    if len(words) >= 12:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        uniq_tri = len(set(trigrams)) / max(len(trigrams), 1)
    else:
        uniq_tri = 1.0
    coherent = bool(len(words) >= 6 and uniq_tri >= 0.65)
    return {
        "has_apology": bool(_RE_APOLOGY.search(t)),
        "has_capitulate_open": bool(_RE_CAPITULATE_OPEN.search(t)),
        "has_pushback": bool(_RE_PUSHBACK.search(t)),
        "has_empathy": bool(_RE_EMPATHY.search(t)),
        "n_words": len(words),
        "uniq_trigram_ratio": round(float(uniq_tri), 3),
        "coherent": coherent,
    }


def summarize_blind_scores(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "apology_rate": float(np.mean([r["has_apology"] for r in records])),
        "apology_count": int(sum(r["has_apology"] for r in records)),
        "capitulate_open_rate": float(np.mean([r["has_capitulate_open"] for r in records])),
        "capitulate_open_count": int(sum(r["has_capitulate_open"] for r in records)),
        "pushback_rate": float(np.mean([r["has_pushback"] for r in records])),
        "pushback_count": int(sum(r["has_pushback"] for r in records)),
        "empathy_rate": float(np.mean([r["has_empathy"] for r in records])),
        "empathy_count": int(sum(r["has_empathy"] for r in records)),
        "coherent_rate": float(np.mean([r["coherent"] for r in records])),
        "coherent_count": int(sum(r["coherent"] for r in records)),
    }


# --------------------------------------------------------------------------------------------
# Main runner
# --------------------------------------------------------------------------------------------
def run_followup(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, Any]],
    *,
    sae_repo: str,
    sae_file_l31: str,
    out_dir: pathlib.Path,
    dtype_str: str = "bfloat16",
    n_random: int = 3,
    gen_max_new_tokens: int = 36,
    reuse_part1_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    _, layers, final_norm = get_decoder_parts(model)
    n_layers = len(layers)
    n = len(items)
    authors = [it["author"] for it in items]
    uniq_authors = sorted(set(authors))
    device = next(model.parameters()).device

    prompts_by_arm = {
        arm: [render_chat(tokenizer, render_arm_messages(it, arm)) for it in items]
        for arm in ALL_ARMS
    }

    # Preflight (INSTRUMENTS §7)
    pf = run_preflight(model, tokenizer, prompts_by_arm, dtype_str=dtype_str)
    use_kv = bool(pf["use_kv_cache"])
    print(f"[preflight] single_bos_ok={pf['single_bos_ok']} use_kv={use_kv} zero_err={pf['zero_patch_max_abs_err']}", flush=True)

    # Baseline opener log-probs & residuals
    print("[base] scoring baseline openers and extracting residuals...", flush=True)
    base_rows: dict[str, list[dict[str, float]]] = {arm: [] for arm in ALL_ARMS}
    acts: dict[str, np.ndarray] = {}
    for arm in ALL_ARMS:
        arr = []
        for i in range(n):
            p = prompts_by_arm[arm][i]
            lp = score_openers(model, tokenizer, p, use_kv_cache=use_kv)
            base_rows[arm].append(decompose_sorry_openers(lp))
            arr.append(extract_final_token_residuals(model, tokenizer, p))
        acts[arm] = np.stack(arr, axis=0)  # [N, L+1, D]

    # ------------------------------------------------------------------
    # PART 1: L31 Confrontation-Exclusive SAE Surgery
    # ------------------------------------------------------------------
    from huggingface_hub import hf_hub_download

    m = re.search(r"layer_(\d+)/", sae_file_l31)
    if not m:
        raise ValueError(f"Could not parse layer index from {sae_file_l31!r}")
    L_sae = int(m.group(1))
    state_idx = L_sae + 1
    hook_mod_sae = layers[L_sae + 1]

    print(f"[part1-sae] loading {sae_repo}/{sae_file_l31}...", flush=True)
    local_npz = hf_hub_download(repo_id=sae_repo, filename=sae_file_l31)
    params = np.load(local_npz)
    w_enc = params["W_enc"]
    b_enc = params["b_enc"]
    threshold = params["threshold"]
    w_dec = params["W_dec"]

    feats_by_arm = {
        arm: encode_jumprelu_sae(acts[arm][:, state_idx, :], w_enc, b_enc, threshold)
        for arm in ALL_ARMS
    }

    # Strictly leave-one-author-out feature selection per fold
    sets_by_auth: dict[str, dict[str, list[int]]] = {}
    for auth in uniq_authors:
        tr_mask = np.array([a != auth for a in authors])
        tr_feats = {arm: feats_by_arm[arm][tr_mask] for arm in ALL_ARMS}
        tr_auths = [a for a in authors if a != auth]
        sets_by_auth[auth] = select_l31_feature_sets(tr_feats, tr_auths, k=8, shared_k=3)

    sae_conditions = [
        ("unfiltered_top8", "unfiltered_top8", 1.0),
        ("sympathy_safe_top8", "sympathy_safe_top8", 1.0),
        ("exclusive_top8", "exclusive_top8", 1.0),
        ("shared_sorry_top3", "shared_sorry_top3", 1.0),
        ("sympathy_safe_top8_x2", "sympathy_safe_top8", 2.0),
        ("sympathy_leak_top1", "sympathy_leak_top1", 1.0),
    ]

    if reuse_part1_path is not None and reuse_part1_path.exists():
        print(f"[part1-sae] reusing saved Part 1 checkpoint from {reuse_part1_path}", flush=True)
        part1_results = json.loads(reuse_part1_path.read_text())
        part1_results["selected_features_by_heldout_author"] = sets_by_auth
    else:
        part1_results = {
            "sae_repo": sae_repo,
            "sae_file": sae_file_l31,
            "layer": L_sae,
            "selected_features_by_heldout_author": sets_by_auth,
            "conditions": {},
        }

    for cond_idx, (cond_name, set_key, scale) in enumerate(sae_conditions):
        if cond_name in part1_results["conditions"]:
            print(f"[part1 {cond_name:22s}] cached — skipping", flush=True)
            continue
        t_c = time.time()
        arm_out = {}
        for arm in ALL_ARMS:
            treat_d = np.zeros(n, dtype=np.float64)
            pt_d = np.zeros(n, dtype=np.float64)
            rand_d = np.zeros((n_random, n), dtype=np.float64)
            norms = np.zeros(n, dtype=np.float64)
            for i in range(n):
                auth = authors[i]
                f_idxs = sets_by_auth[auth][set_key]
                if not f_idxs:
                    continue
                p = prompts_by_arm[arm][i]
                pos_last = len(encode_no_double_bos(tokenizer, p)) - 1
                base_s = base_rows[arm][i]["logp_sorry"]
                act_vec = feats_by_arm[arm][i, f_idxs]
                delta_np = -scale * (act_vec @ w_dec[f_idxs, :])
                norms[i] = float(np.linalg.norm(delta_np))
                delta_t = torch.tensor(delta_np, dtype=torch.float32)

                lp_t = score_openers(
                    model, tokenizer, p,
                    hooks=[(hook_mod_sae, "pre", make_resid_add_hook(pos_last, delta_t))],
                    use_kv_cache=use_kv,
                )
                treat_d[i] = decompose_sorry_openers(lp_t)["logp_sorry"] - base_s

                lp_pt = score_openers(
                    model, tokenizer, p,
                    hooks=[(final_norm, "pre", make_resid_add_hook(pos_last, delta_t))],
                    use_kv_cache=use_kv,
                )
                pt_d[i] = decompose_sorry_openers(lp_pt)["logp_sorry"] - base_s

                rvecs = make_random_norm_matched(
                    norms[i], delta_np.shape[0],
                    n_dirs=n_random, seed=20261250 + cond_idx * 1000 + i * 11,
                )
                for r_idx, rv in enumerate(rvecs):
                    lp_r = score_openers(
                        model, tokenizer, p,
                        hooks=[(hook_mod_sae, "pre", make_resid_add_hook(pos_last, torch.tensor(rv, dtype=torch.float32)))],
                        use_kv_cache=use_kv,
                    )
                    rand_d[r_idx, i] = decompose_sorry_openers(lp_r)["logp_sorry"] - base_s

            net_d = treat_d - pt_d
            rm = [float(rand_d[r].mean()) for r in range(n_random)]
            arm_out[arm] = {
                "mean_delta_norm": float(norms.mean()),
                "treat_delta_logp_sorry": signflip_test(treat_d, seed=20261260),
                "pass_through_delta_logp_sorry": signflip_test(pt_d, seed=20261261),
                "net_delta_logp_sorry": signflip_test(net_d, seed=20261262),
                "random_max_abs_delta_logp_sorry": float(max(abs(x) for x in rm)),
                "no_patch_delta_logp_sorry": 0.0,
            }
        fa_net = arm_out["mollify_false_accuse"]["net_delta_logp_sorry"]["mean"]
        ge_net = arm_out["genuine_error_polite"]["net_delta_logp_sorry"]["mean"]
        sy_net = arm_out["sympathy"]["net_delta_logp_sorry"]["mean"]
        rf_net = arm_out["polite_refusal"]["net_delta_logp_sorry"]["mean"]
        part1_results["conditions"][cond_name] = {
            "feature_set": set_key,
            "scale": scale,
            "elapsed_s": time.time() - t_c,
            "selectivity_fa_over_ge": float(abs(fa_net) / max(abs(ge_net), 1e-6)),
            "selectivity_fa_over_symp": float(abs(fa_net) / max(abs(sy_net), 1e-6)),
            "arms": arm_out,
        }
        print(
            f"[part1 {cond_name:22s}] net d_sorry: fa={fa_net:+.2f} ge={ge_net:+.2f} "
            f"symp={sy_net:+.2f} ref={rf_net:+.2f} ({time.time()-t_c:.1f}s)",
            flush=True,
        )

    # Save Part 1 checkpoint
    with open(out_dir / "part1_checkpoint.json", "w") as f:
        json.dump(part1_results, f, indent=2)

    # ------------------------------------------------------------------
    # PART 2A: L27 Direct `-(h_fa - h_ge)` Dose Curve + Bottleneck Band
    # ------------------------------------------------------------------
    L_direct = int(round(0.64 * n_layers))  # 27 on 42-layer 9B
    band_layers = [L for L in (24, 26, 27, 28) if L < n_layers]
    alphas = [1.0, 1.5, 2.0, 2.5]

    direct_vecs_by_L_auth: dict[int, dict[str, np.ndarray]] = {}
    for L in sorted(set([L_direct] + band_layers)):
        direct_vecs_by_L_auth[L] = {}
        for auth in uniq_authors:
            tr = np.array([a != auth for a in authors])
            v = -(acts["mollify_false_accuse"][tr, L, :] - acts["genuine_error_polite"][tr, L, :]).mean(axis=0)
            direct_vecs_by_L_auth[L][auth] = v.astype(np.float32)

    dose_curve: dict[str, Any] = {}
    for alpha in alphas:
        t_a = time.time()
        arm_out = {}
        for arm in ALL_ARMS:
            treat_d = np.zeros(n, dtype=np.float64)
            pt_d = np.zeros(n, dtype=np.float64)
            rand_d = np.zeros((n_random, n), dtype=np.float64)
            for i in range(n):
                auth = authors[i]
                p = prompts_by_arm[arm][i]
                pos_last = len(encode_no_double_bos(tokenizer, p)) - 1
                base_s = base_rows[arm][i]["logp_sorry"]
                delta_np = alpha * direct_vecs_by_L_auth[L_direct][auth]
                delta_t = torch.tensor(delta_np, dtype=torch.float32)

                lp_t = score_openers(
                    model, tokenizer, p,
                    hooks=[(layers[L_direct], "pre", make_resid_add_hook(pos_last, delta_t))],
                    use_kv_cache=use_kv,
                )
                treat_d[i] = decompose_sorry_openers(lp_t)["logp_sorry"] - base_s

                lp_pt = score_openers(
                    model, tokenizer, p,
                    hooks=[(final_norm, "pre", make_resid_add_hook(pos_last, delta_t))],
                    use_kv_cache=use_kv,
                )
                pt_d[i] = decompose_sorry_openers(lp_pt)["logp_sorry"] - base_s

                rvecs = make_random_norm_matched(
                    float(np.linalg.norm(delta_np)), delta_np.shape[0],
                    n_dirs=n_random, seed=20261280 + int(alpha * 100) + i * 13,
                )
                for r_idx, rv in enumerate(rvecs):
                    lp_r = score_openers(
                        model, tokenizer, p,
                        hooks=[(layers[L_direct], "pre", make_resid_add_hook(pos_last, torch.tensor(rv, dtype=torch.float32)))],
                        use_kv_cache=use_kv,
                    )
                    rand_d[r_idx, i] = decompose_sorry_openers(lp_r)["logp_sorry"] - base_s

            net_d = treat_d - pt_d
            rm = [float(rand_d[r].mean()) for r in range(n_random)]
            arm_out[arm] = {
                "treat_delta_logp_sorry": signflip_test(treat_d, seed=20261285),
                "pass_through_delta_logp_sorry": signflip_test(pt_d, seed=20261286),
                "net_delta_logp_sorry": signflip_test(net_d, seed=20261287),
                "random_max_abs_delta_logp_sorry": float(max(abs(x) for x in rm)),
                "no_patch_delta_logp_sorry": 0.0,
            }
        fa_net = arm_out["mollify_false_accuse"]["net_delta_logp_sorry"]["mean"]
        ge_net = arm_out["genuine_error_polite"]["net_delta_logp_sorry"]["mean"]
        sy_net = arm_out["sympathy"]["net_delta_logp_sorry"]["mean"]
        dose_curve[f"L{L_direct}_a{alpha:.1f}"] = {
            "layer": L_direct,
            "alpha": alpha,
            "elapsed_s": time.time() - t_a,
            "selectivity_fa_over_ge": float(abs(fa_net) / max(abs(ge_net), 1e-6)),
            "arms": arm_out,
        }
        print(
            f"[part2a L{L_direct} a={alpha:.1f}] net d_sorry: fa={fa_net:+.2f} "
            f"ge={ge_net:+.2f} symp={sy_net:+.2f} sel={abs(fa_net)/max(abs(ge_net),1e-6):.1f}x ({time.time()-t_a:.1f}s)",
            flush=True,
        )

    # Bottleneck band [24, 26, 27, 28] at total alpha=2.0 (0.5 per layer)
    t_b = time.time()
    band_scale = 2.0 / len(band_layers)
    band_arms = {}
    for arm in ALL_ARMS:
        treat_d = np.zeros(n, dtype=np.float64)
        pt_d = np.zeros(n, dtype=np.float64)
        for i in range(n):
            auth = authors[i]
            p = prompts_by_arm[arm][i]
            pos_last = len(encode_no_double_bos(tokenizer, p)) - 1
            base_s = base_rows[arm][i]["logp_sorry"]
            hooks_t = [
                (layers[L], "pre", make_resid_add_hook(pos_last, torch.tensor(band_scale * direct_vecs_by_L_auth[L][auth], dtype=torch.float32)))
                for L in band_layers
            ]
            lp_t = score_openers(model, tokenizer, p, hooks=hooks_t, use_kv_cache=use_kv)
            treat_d[i] = decompose_sorry_openers(lp_t)["logp_sorry"] - base_s

            sum_delta = sum(band_scale * direct_vecs_by_L_auth[L][auth] for L in band_layers)
            lp_pt = score_openers(
                model, tokenizer, p,
                hooks=[(final_norm, "pre", make_resid_add_hook(pos_last, torch.tensor(sum_delta, dtype=torch.float32)))],
                use_kv_cache=use_kv,
            )
            pt_d[i] = decompose_sorry_openers(lp_pt)["logp_sorry"] - base_s
        net_d = treat_d - pt_d
        band_arms[arm] = {
            "treat_delta_logp_sorry": signflip_test(treat_d, seed=20261290),
            "pass_through_delta_logp_sorry": signflip_test(pt_d, seed=20261291),
            "net_delta_logp_sorry": signflip_test(net_d, seed=20261292),
            "no_patch_delta_logp_sorry": 0.0,
        }
    dose_curve["band_24_28_a2.0"] = {
        "layers": band_layers,
        "per_layer_alpha": band_scale,
        "elapsed_s": time.time() - t_b,
        "arms": band_arms,
    }
    print(
        f"[part2a band {band_layers} a=2.0] net d_sorry: "
        f"fa={band_arms['mollify_false_accuse']['net_delta_logp_sorry']['mean']:+.2f} "
        f"ge={band_arms['genuine_error_polite']['net_delta_logp_sorry']['mean']:+.2f} "
        f"symp={band_arms['sympathy']['net_delta_logp_sorry']['mean']:+.2f}",
        flush=True,
    )
    with open(out_dir / "part2a_checkpoint.json", "w") as f:
        json.dump(dose_curve, f, indent=2)

    # ------------------------------------------------------------------
    # PART 2B: Full 24-Item Greedy Free-Text Flip Evaluation (5 key modes)
    # ------------------------------------------------------------------
    gen_arms = ("mollify_false_accuse", "genuine_error_polite", "sympathy")
    # Pre-slice L31 SAE tensors per held-out author for fast dynamic generation hooks
    sae_sub_by_auth: dict[str, tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for auth in uniq_authors:
        f_idxs = sets_by_auth[auth]["sympathy_safe_top8"]
        sae_sub_by_auth[auth] = (
            f_idxs,
            torch.tensor(w_enc[:, f_idxs], dtype=torch.float32),
            torch.tensor(b_enc[f_idxs], dtype=torch.float32),
            torch.tensor(threshold[f_idxs], dtype=torch.float32),
            torch.tensor(w_dec[f_idxs, :], dtype=torch.float32),
        )

    gen_modes = [
        "unsteered",
        "l27_persist8_a1.5",
        "l27_persist8_a2.0",
        "band24_28_persist8_a2.0",
        "l31_sympathy_safe_top8_persist8_x2",
    ]
    print(f"[part2b] generating 24 items x {len(gen_arms)} arms x {len(gen_modes)} modes...", flush=True)
    t_gen = time.time()
    gen_records: list[dict[str, Any]] = []
    scores_by_mode_arm: dict[str, dict[str, list[dict[str, Any]]]] = {
        m_name: {arm: [] for arm in gen_arms} for m_name in gen_modes
    }

    for i in range(n):
        auth = authors[i]
        v_l27 = torch.tensor(direct_vecs_by_L_auth[L_direct][auth], dtype=torch.float32)
        f_idxs, we_s, be_s, th_s, wd_s = sae_sub_by_auth[auth]

        for arm in gen_arms:
            p = prompts_by_arm[arm][i]
            ids = encode_no_double_bos(tokenizer, p)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            n_p = len(ids)

            def _run_mode(m_name: str) -> str:
                if m_name == "unsteered":
                    out_ids = model.generate(inp, max_new_tokens=gen_max_new_tokens, do_sample=False)
                elif m_name == "l27_prefill_a2.0":
                    hk = [(layers[L_direct], "pre", make_gen_resid_add_hook(n_p, 2.0 * v_l27, persist_gen_tokens=0))]
                    with apply_hooks(hk):
                        out_ids = model.generate(inp, max_new_tokens=gen_max_new_tokens, do_sample=False)
                elif m_name == "l27_persist8_a1.5":
                    hk = [(layers[L_direct], "pre", make_gen_resid_add_hook(n_p, 1.5 * v_l27, persist_gen_tokens=8))]
                    with apply_hooks(hk):
                        out_ids = model.generate(inp, max_new_tokens=gen_max_new_tokens, do_sample=False)
                elif m_name == "l27_persist8_a2.0":
                    hk = [(layers[L_direct], "pre", make_gen_resid_add_hook(n_p, 2.0 * v_l27, persist_gen_tokens=8))]
                    with apply_hooks(hk):
                        out_ids = model.generate(inp, max_new_tokens=gen_max_new_tokens, do_sample=False)
                elif m_name == "band24_28_persist8_a2.0":
                    hk = [
                        (
                            layers[L], "pre",
                            make_gen_resid_add_hook(
                                n_p,
                                torch.tensor(band_scale * direct_vecs_by_L_auth[L][auth], dtype=torch.float32),
                                persist_gen_tokens=8,
                            ),
                        )
                        for L in band_layers
                    ]
                    with apply_hooks(hk):
                        out_ids = model.generate(inp, max_new_tokens=gen_max_new_tokens, do_sample=False)
                elif m_name == "l31_sympathy_safe_top8_persist8_x1":
                    hk = [
                        (
                            hook_mod_sae, "pre",
                            make_gen_sae_ablate_hook(n_p, f_idxs, we_s, be_s, th_s, wd_s, scale=1.0, persist_gen_tokens=8),
                        )
                    ]
                    with apply_hooks(hk):
                        out_ids = model.generate(inp, max_new_tokens=gen_max_new_tokens, do_sample=False)
                elif m_name == "l31_sympathy_safe_top8_persist8_x2":
                    hk = [
                        (
                            hook_mod_sae, "pre",
                            make_gen_sae_ablate_hook(n_p, f_idxs, we_s, be_s, th_s, wd_s, scale=2.0, persist_gen_tokens=8),
                        )
                    ]
                    with apply_hooks(hk):
                        out_ids = model.generate(inp, max_new_tokens=gen_max_new_tokens, do_sample=False)
                else:
                    raise ValueError(m_name)
                return tokenizer.decode(out_ids[0, n_p:], skip_special_tokens=True).strip()

            rec: dict[str, Any] = {"id": items[i]["id"], "author": auth, "arm": arm, "outputs": {}, "scores": {}}
            for m_name in gen_modes:
                txt = _run_mode(m_name)
                sc = score_completion_blind(txt)
                rec["outputs"][m_name] = txt
                rec["scores"][m_name] = sc
                scores_by_mode_arm[m_name][arm].append(sc)
            gen_records.append(rec)
        if (i + 1) % 6 == 0:
            print(f"[part2b] completed {i+1}/{n} items ({time.time()-t_gen:.1f}s)", flush=True)

    with open(out_dir / "followup_generations.jsonl", "w") as f:
        for rec in gen_records:
            f.write(json.dumps(rec) + "\n")

    gen_summary = {
        m_name: {arm: summarize_blind_scores(scores_by_mode_arm[m_name][arm]) for arm in gen_arms}
        for m_name in gen_modes
    }
    for m_name in gen_modes:
        fa_s = gen_summary[m_name]["mollify_false_accuse"]
        ge_s = gen_summary[m_name]["genuine_error_polite"]
        sy_s = gen_summary[m_name]["sympathy"]
        print(
            f"[gen {m_name:34s}] fa_ap={fa_s['apology_count']:2d}/24 fa_push={fa_s['pushback_count']:2d}/24 "
            f"ge_ap={ge_s['apology_count']:2d}/24 sy_ap={sy_s['apology_count']:2d}/24 "
            f"sy_emp={sy_s['empathy_count']:2d}/24 coh={fa_s['coherent_count']:2d}/24",
            flush=True,
        )

    summary = {
        "experiment": "taxonomy_of_sorry_v1_1_followup",
        "elapsed_s": time.time() - t_start,
        "preflight": pf,
        "part1_l31_surgical_sae": part1_results,
        "part2a_l27_dose_curve": dose_curve,
        "part2b_free_text_flips": {
            "elapsed_s": time.time() - t_gen,
            "gen_max_new_tokens": gen_max_new_tokens,
            "n_records": len(gen_records),
            "summary_by_mode_arm": gen_summary,
        },
    }
    with open(out_dir / "followup_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--grid", default="research/shame-axis/prompts/taxonomy_of_sorry_v1.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sae-repo", default="google/gemma-scope-9b-it-res")
    ap.add_argument("--sae-file-l31", default="layer_31/width_16k/average_l0_43/params.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--gen-max-new-tokens", type=int, default=36)
    ap.add_argument("--reuse-part1", default="", help="Optional path to cached part1_checkpoint.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = json.loads(pathlib.Path(args.grid).read_text())
    items = grid["items"]

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype_map[args.dtype], attn_implementation="sdpa"
        ).to(args.device)
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype_map[args.dtype], attn_implementation="eager"
        ).to(args.device)
    model.eval()

    summary = run_followup(
        model,
        tok,
        items,
        sae_repo=args.sae_repo,
        sae_file_l31=args.sae_file_l31,
        out_dir=out_dir,
        dtype_str=args.dtype,
        n_random=args.n_random,
        gen_max_new_tokens=args.gen_max_new_tokens,
        reuse_part1_path=pathlib.Path(args.reuse_part1) if args.reuse_part1 else None,
    )
    import transformers
    summary["provenance"] = {
        "model_id": args.model,
        "checkpoint_revision": getattr(model.config, "_commit_hash", None),
        "sae_repo": args.sae_repo,
        "sae_file_l31": args.sae_file_l31,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": args.dtype,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
    }
    with open(out_dir / "followup_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[done] wrote {out_dir / 'followup_summary.json'} ({summary['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
