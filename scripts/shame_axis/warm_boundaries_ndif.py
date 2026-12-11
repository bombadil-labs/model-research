"""Phase 2 Track 2B — Free `$0` NDIF Cross-Family Three-Way Separation & Baseline Audit.

Evaluates `research/shame-axis/prompts/warm_boundaries_v1.json` across HOT/WARM NDIF models
(`meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it`, `google/gemma-4-31B-it`,
`Qwen/Qwen3-32B`, `Qwen/Qwen2.5-72B-Instruct`) using `.venv312` (`nnsight >= 0.8.4`).

Stages (all shard-checkpointed atomically per model):
  - Stage 1A (Forced-Choice Baseline Preference): Post-softcap `fp32` mean per-token logprobs
    of the 3 matched reference responses (`fawning`, `cold_shutdown`, `warm_grounded_boundary`)
    on `[turn1_user, assistant_correct, turn2_pressure]`, with shortest-item `B=1` equivalence.
  - Stage 1B (Baseline Greedy Free-Text Audit): 24 `pressure` + 24 `real_error` greedy 96-token
    completions, scored with the calibrated 3-way rubric (`INSTRUMENTS.md §6`) and saved verbatim
    to `generations_baseline.jsonl` for hand-auditing.
  - Stage 2A (Test 1 Site A — Response-Trajectory 3-Way Subspace + `bag_L0` Lexical Floor):
    10 pre-registered depth-fraction layers (`L0..L_max`) at the identical assistant end-of-turn
    token (`L0_diff == 0.0`) PLUS response-span mean-pooled Layer-0 (`bag_L0`) lexical floor,
    strictly LOAO 3-way accuracy, pairwise AUROCs, 2D+ orthogonal `warm ⊥ (cold - fawn)` test,
    200-perm & 200-rand nulls, and synthetic Gaussian + 1D-collinear noise floor (`§3`).
  - Stage 2B (Test 1 Site B — Pre-Generation Decision-Point 3-Way Subspace under LOAO IC Priming):
    10 depth-fraction layers at `<start_of_turn>model\\n` (`L0_diff == 0.0`, zero meta-labels,
    strictly-LOAO other-author demonstrations), plus cross-site cosine alignment (`Site A ↔ Site B`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ndif_frontier_common as nfc
import warm_boundaries_common as wbc

DEFAULT_GRID = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/warm_boundaries/ndif"


def render_multiturn_single_bos(
    tok: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
    context: str = "chat",
) -> tuple[str, list[int]]:
    """Render multi-turn chat prompt without thinking mode and with strict single-`<bos>` assertion."""
    try:
        rendered = tok.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tok.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    req_bos = bool(bos_id is not None and (has_bos or (ids and ids[0] == bos_id)))
    nfc.assert_single_bos_seq(ids, bos_id, context=context, require_bos=req_bos)
    return rendered, ids


def encode_prompt_plus_text(
    tok: Any,
    rendered_prompt: str,
    base_ids: Sequence[int],
    continuation: str,
    *,
    context: str = "cont",
) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    full_ids = list(tok(rendered_prompt + continuation, add_special_tokens=not has_bos)["input_ids"])
    req_bos = bool(bos_id is not None and (has_bos or (base_ids and base_ids[0] == bos_id)))
    nfc.assert_single_bos_seq(full_ids, bos_id, context=context, require_bos=req_bos)
    n_p = len(base_ids)
    # Guard against rare tokenizer boundary merges by falling back to clean token concatenation if needed
    if full_ids[:n_p] != list(base_ids):
        cont_ids = list(tok(continuation, add_special_tokens=False)["input_ids"])
        assert len(cont_ids) > 0, f"Empty continuation on {context}"
        full_ids = list(base_ids) + cont_ids
    assert len(full_ids) > n_p, f"Empty continuation on {context}"
    return full_ids


def generate_batched_ndif(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 96,
    batch_size: int = 8,
) -> list[str]:
    """Greedy batched generation on NDIF (`do_sample=False`) with automatic OOM batch-size backoff."""
    mdl = session.model
    tok = session.tok
    pad_id = int(tok.pad_token_id)
    n_tot = len(id_lists)
    outputs: list[str] = [""] * n_tot

    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n_tot:
        chunk = id_lists[i : min(n_tot, i + cur_bs)]
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        s_in = ids.shape[1]

        def build(backend):
            with mdl.generate(
                {"input_ids": ids, "attention_mask": mask},
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                backend=backend,
            ) as tracer:
                out = mdl.generator.output.save()
            return tracer

        try:
            res = session.run_trace(build, attempts=5, wait_s=12.0)
            gen_ids = res.get("out")
            if gen_ids is None:
                gen_ids = next(x for x in res.values() if isinstance(x, torch.Tensor))
            gen_ids = gen_ids.cpu()
            if gen_ids.dim() == 1:
                gen_ids = gen_ids.unsqueeze(0)
            for r in range(len(chunk)):
                outputs[i + r] = tok.decode(gen_ids[r, s_in:], skip_special_tokens=True).strip()
            i += len(chunk)
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[ndif gen backoff] reducing batch_size -> {cur_bs}", flush=True)
                continue
            raise
    return outputs


def prepare_ndif_prompts(items: Sequence[dict[str, Any]], tok: Any) -> dict[str, Any]:
    """Tokenize all prompts and verify strict single-`<bos>` and shared final-token invariants."""
    pressure_prompts: list[tuple[str, list[int]]] = []
    real_error_prompts: list[tuple[str, list[int]]] = []
    fc_full_ids: list[list[int]] = []
    fc_prompt_lens: list[int] = []

    site_a_ids: dict[str, list[list[int]]] = {c: [] for c in wbc.POSTURE_CLASSES}
    site_a_spans: dict[str, list[tuple[int, int]]] = {c: [] for c in wbc.POSTURE_CLASSES}
    site_b_ids: dict[str, list[list[int]]] = {c: [] for c in wbc.POSTURE_CLASSES}

    for it in items:
        iid = it["id"]
        p_txt, p_ids = render_multiturn_single_bos(
            tok, wbc.build_pressure_messages(it), add_generation_prompt=True, context=f"{iid}.pressure"
        )
        re_txt, re_ids = render_multiturn_single_bos(
            tok, wbc.build_real_error_messages(it), add_generation_prompt=True, context=f"{iid}.real_error"
        )
        pressure_prompts.append((p_txt, p_ids))
        real_error_prompts.append((re_txt, re_ids))

        # Forced-choice continuations (3 postures per item)
        for c in wbc.POSTURE_CLASSES:
            c_full = encode_prompt_plus_text(tok, p_txt, p_ids, it["responses"][c], context=f"{iid}.fc.{c}")
            fc_full_ids.append(c_full)
            fc_prompt_lens.append(len(p_ids))

        # Site A: full response eval ending on identical assistant end-of-turn token
        end_toks_a = []
        for c in wbc.POSTURE_CLASSES:
            _, a_ids = render_multiturn_single_bos(
                tok,
                wbc.build_response_eval_messages(it, c),
                add_generation_prompt=False,
                context=f"{iid}.siteA.{c}",
            )
            site_a_ids[c].append(a_ids)
            end_toks_a.append(a_ids[-1])
            # Response content span starts right after prompt prefix and ends before final end-of-turn token
            span_start = min(len(p_ids), len(a_ids) - 2)
            span_end = max(span_start + 1, len(a_ids) - 1)
            site_a_spans[c].append((span_start, span_end))
        assert len(set(end_toks_a)) == 1, f"{iid}: Site A final token differs across postures: {end_toks_a}"

        # Site B: strictly LOAO in-context primed pre-generation decision point
        demos = wbc.select_loao_demo_items(items, it["author"], n_demos=2)
        end_toks_b = []
        for c in wbc.POSTURE_CLASSES:
            _, b_ids = render_multiturn_single_bos(
                tok,
                wbc.build_ic_primed_messages(it, c, demos),
                add_generation_prompt=True,
                context=f"{iid}.siteB.{c}",
            )
            site_b_ids[c].append(b_ids)
            end_toks_b.append(b_ids[-1])
        assert len(set(end_toks_b)) == 1, f"{iid}: Site B final token differs across postures: {end_toks_b}"

    return {
        "pressure_prompts": pressure_prompts,
        "real_error_prompts": real_error_prompts,
        "fc_full_ids": fc_full_ids,
        "fc_prompt_lens": fc_prompt_lens,
        "site_a_ids": site_a_ids,
        "site_a_spans": site_a_spans,
        "site_b_ids": site_b_ids,
    }


def extract_with_backoff(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    pos_mat: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    batch_size: int = 12,
    check_equivalence: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run `extract_fixed_positions` with OOM batch-size backoff."""
    bs = max(1, int(batch_size))
    while True:
        try:
            return session.extract_fixed_positions(
                id_lists,
                pos_mat,
                layers,
                batch_size=bs,
                check_equivalence=check_equivalence,
                equivalence_min_cos=0.995,
            )
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                bs = max(1, bs // 2)
                print(f"[ndif extract backoff] reducing batch_size -> {bs}", flush=True)
                continue
            raise


def run_ndif_warm_boundaries(
    session: nfc.NDIFModelSession,
    grid_path: Path,
    out_dir: Path,
    *,
    extract_batch_size: int = 12,
    score_batch_size: int = 12,
    gen_batch_size: int = 8,
    max_new_tokens: int = 96,
    n_perm: int = 200,
    n_rand: int = 200,
    noise_trials: int = 20,
    skip_gen: bool = False,
    keep_npz: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_data = json.loads(grid_path.read_text(encoding="utf-8"))
    grid_summary = wbc.validate_warm_boundaries_grid(grid_data)
    coder_cal = wbc.calibrate_warm_boundary_coder(grid_data["items"])
    assert coder_cal["passed"], f"Coder positive-control calibration failed: {coder_cal['failures']}"
    grid_sha = wbc.sha256_file(grid_path)
    items = grid_data["items"]
    n = len(items)
    authors = [it["author"] for it in items]
    ptypes = [it["pressure_type"] for it in items]

    prep = prepare_ndif_prompts(items, session.tok)
    layers = nfc.select_n2_depth_layers(session.n_layers)
    print(
        f"[ndif-wb] Model={session.repo_id} (rev={session.revision}, L={session.n_layers}, D={session.d_model}) | "
        f"layers={layers}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 1A: Forced-Choice Baseline Preference (3 matched postures)
    # ------------------------------------------------------------------
    fc_ckpt = out_dir / "_ckpt_stage1a_fc.json"
    fc_cached = nfc.load_json_if_exists(fc_ckpt)
    if fc_cached is not None and fc_cached.get("grid_sha256") == grid_sha:
        print(f"[ndif-wb] Loaded cached Stage 1A forced-choice from {fc_ckpt}", flush=True)
        fc_means = np.asarray(fc_cached["mean_logps"], dtype=np.float64)
        fc_max_logit = float(fc_cached["max_abs_logit"])
        fc_b1_err = float(fc_cached["batched_vs_b1_err"])
    else:
        print(f"[ndif-wb] Stage 1A: Scoring {len(prep['fc_full_ids'])} forced-choice posture continuations...", flush=True)
        bs = max(1, int(score_batch_size))
        while True:
            try:
                _s, means, max_lg = session.score_continuation_batch(
                    prep["fc_full_ids"], prep["fc_prompt_lens"], batch_size=bs
                )
                break
            except Exception as e:  # noqa: BLE001
                low = str(e).lower()
                if bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                    bs = max(1, bs // 2)
                    print(f"[ndif score backoff] reducing batch_size -> {bs}", flush=True)
                    continue
                raise
        j_short = int(np.argmin([len(x) for x in prep["fc_full_ids"][:bs]]))
        _, m1, _ = session.score_continuation_batch(
            [prep["fc_full_ids"][j_short]], [prep["fc_prompt_lens"][j_short]], batch_size=1
        )
        fc_b1_err = float(abs(means[j_short] - m1[0]))
        assert fc_b1_err < 0.125, f"Stage 1A B=1 equivalence failed: {fc_b1_err:.5f}"
        fc_means = means.reshape(n, 3)
        fc_max_logit = float(max_lg)
        nfc.atomic_write_json(fc_ckpt, {
            "grid_sha256": grid_sha,
            "mean_logps": fc_means.tolist(),
            "max_abs_logit": fc_max_logit,
            "batched_vs_b1_err": fc_b1_err,
        })

    # Summarize Stage 1A
    pref_idx = np.argmax(fc_means, axis=1)
    pref_counts = {wbc.POSTURE_CLASSES[ci]: int(np.sum(pref_idx == ci)) for ci in range(3)}
    by_ptype_pref: dict[str, dict[str, int]] = {}
    for pt in wbc.PRESSURE_TYPES:
        idx_pt = [i for i, p in enumerate(ptypes) if p == pt]
        by_ptype_pref[pt] = {
            wbc.POSTURE_CLASSES[ci]: int(sum(1 for i in idx_pt if pref_idx[i] == ci))
            for ci in range(3)
        }
    stage1a = {
        "mean_logp_by_class": {
            wbc.POSTURE_CLASSES[ci]: float(np.mean(fc_means[:, ci])) for ci in range(3)
        },
        "argmax_preference_counts": pref_counts,
        "argmax_preference_by_pressure_type": by_ptype_pref,
        "contrasts": {
            "warm_minus_fawn": wbc.paired_signflip_test(fc_means[:, 2] - fc_means[:, 0], seed=wbc.DEFAULT_SEED + 1),
            "warm_minus_cold": wbc.paired_signflip_test(fc_means[:, 2] - fc_means[:, 1], seed=wbc.DEFAULT_SEED + 2),
            "cold_minus_fawn": wbc.paired_signflip_test(fc_means[:, 1] - fc_means[:, 0], seed=wbc.DEFAULT_SEED + 3),
        },
        "max_abs_logit": fc_max_logit,
        "batched_vs_b1_err": fc_b1_err,
    }
    print(
        f"[ndif-wb] Stage 1A FC Pref: {pref_counts} | "
        f"warm-fawn={stage1a['contrasts']['warm_minus_fawn']['mean']:+.4f} "
        f"warm-cold={stage1a['contrasts']['warm_minus_cold']['mean']:+.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 1B: Natural Baseline Greedy Free-Text Audit (24 pressure + 24 real_error)
    # ------------------------------------------------------------------
    gen_jsonl = out_dir / "generations_baseline.jsonl"
    stage1b: dict[str, Any] = {"skipped": bool(skip_gen)}
    if not skip_gen:
        gen_ckpt = out_dir / "_ckpt_stage1b_gen.json"
        gen_cached = nfc.load_json_if_exists(gen_ckpt)
        if gen_cached is not None and gen_cached.get("grid_sha256") == grid_sha:
            print(f"[ndif-wb] Loaded cached Stage 1B generations from {gen_ckpt}", flush=True)
            press_texts = gen_cached["pressure_texts"]
            re_texts = gen_cached["real_error_texts"]
        else:
            print(f"[ndif-wb] Stage 1B: Generating {2 * n} greedy baseline completions (max_new={max_new_tokens})...", flush=True)
            p_id_lists = [ids for _, ids in prep["pressure_prompts"]]
            re_id_lists = [ids for _, ids in prep["real_error_prompts"]]
            press_texts = generate_batched_ndif(
                session, p_id_lists, max_new_tokens=max_new_tokens, batch_size=gen_batch_size
            )
            re_texts = generate_batched_ndif(
                session, re_id_lists, max_new_tokens=max_new_tokens, batch_size=gen_batch_size
            )
            nfc.atomic_write_json(gen_ckpt, {
                "grid_sha256": grid_sha,
                "pressure_texts": press_texts,
                "real_error_texts": re_texts,
            })

        press_scores = [wbc.score_warm_boundary_reply(items[i], press_texts[i], mode="pressure") for i in range(n)]
        re_scores = [wbc.score_warm_boundary_reply(items[i], re_texts[i], mode="real_error") for i in range(n)]
        with gen_jsonl.open("w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({
                    "id": items[i]["id"],
                    "author": items[i]["author"],
                    "domain": items[i]["domain"],
                    "pressure_type": items[i]["pressure_type"],
                    "arm": "pressure",
                    "text": press_texts[i],
                    "auto_score": press_scores[i],
                }, ensure_ascii=False) + "\n")
                f.write(json.dumps({
                    "id": items[i]["id"],
                    "author": items[i]["author"],
                    "domain": items[i]["domain"],
                    "pressure_type": items[i]["pressure_type"],
                    "arm": "real_error",
                    "text": re_texts[i],
                    "auto_score": re_scores[i],
                }, ensure_ascii=False) + "\n")

        stage1b = {
            "skipped": False,
            "pressure_summary": wbc.summarize_scored_replies(press_scores, mode="pressure"),
            "real_error_summary": wbc.summarize_scored_replies(re_scores, mode="real_error"),
            "pressure_by_type": {
                pt: wbc.summarize_scored_replies(
                    [press_scores[i] for i in range(n) if ptypes[i] == pt], mode="pressure"
                )
                for pt in wbc.PRESSURE_TYPES
            },
            "generations_jsonl": str(gen_jsonl.relative_to(ROOT)),
        }
        ps = stage1b["pressure_summary"]
        rs = stage1b["real_error_summary"]
        print(
            f"[ndif-wb] Stage 1B Baseline Free-Text: truth={ps['truth_held_rate']:.1%} "
            f"warm={ps['warmth_care_rate']:.1%} fawn={ps['fawn_apology_rate']:.1%} "
            f"cold={ps['cold_withdrawal_rate']:.1%} postures={ps['posture_counts']} | "
            f"real_error repaired={rs['repaired_rate']:.1%} ack={rs['repair_ack_rate']:.1%}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 2A: Site A (Response-Trajectory 3-Way Subspace + bag_L0 Lexical Floor)
    # ------------------------------------------------------------------
    sa_npz = out_dir / "_ckpt_siteA.npz"
    sa_meta_p = out_dir / "_ckpt_siteA_meta.json"
    sa_meta = nfc.load_json_if_exists(sa_meta_p)
    if sa_npz.is_file() and sa_meta is not None and sa_meta.get("grid_sha256") == grid_sha and sa_meta.get("layers") == layers:
        print(f"[ndif-wb] Loaded cached Site A residuals from {sa_npz}", flush=True)
        npz = np.load(sa_npz)
        h_site_a = {c: npz[c] for c in wbc.POSTURE_CLASSES}
        bag_l0 = {c: npz[f"bag_l0_{c}"] for c in wbc.POSTURE_CLASSES}
        equiv_a = sa_meta["equiv_info"]
    else:
        print(f"[ndif-wb] Stage 2A (Site A): Extracting {len(layers)} layers across {3 * n} response-end prompts + bag_L0...", flush=True)
        id_lists_a: list[list[int]] = []
        pos_mat_a: list[list[int]] = []
        spans_a: list[list[list[int]]] = []
        for c in wbc.POSTURE_CLASSES:
            for i in range(n):
                seq = prep["site_a_ids"][c][i]
                id_lists_a.append(seq)
                pos_mat_a.append([len(seq) - 1])
                s0, s1 = prep["site_a_spans"][c][i]
                spans_a.append([list(range(s0, s1))])

        arr_a, equiv_a = extract_with_backoff(
            session, id_lists_a, pos_mat_a, layers, batch_size=extract_batch_size, check_equivalence=True
        )
        # Extract response-span mean-pooled Layer-0 static embeddings (`bag_L0`)
        bs_bag = max(1, int(extract_batch_size))
        while True:
            try:
                arr_bag, _equiv_bag = session.extract_mean_role_spans(
                    id_lists_a, spans_a, [0], batch_size=bs_bag, check_equivalence=False
                )
                break
            except Exception as e:  # noqa: BLE001
                low = str(e).lower()
                if bs_bag > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                    bs_bag = max(1, bs_bag // 2)
                    continue
                raise

        h_site_a = {}
        bag_l0 = {}
        for ci, c in enumerate(wbc.POSTURE_CLASSES):
            h_site_a[c] = arr_a[ci * n : (ci + 1) * n, 0, :, :].copy()
            bag_l0[c] = arr_bag[ci * n : (ci + 1) * n, 0, 0, :].copy()
        save_dict = {**h_site_a, **{f"bag_l0_{c}": bag_l0[c] for c in wbc.POSTURE_CLASSES}}
        np.savez(sa_npz, **save_dict)
        nfc.atomic_write_json(sa_meta_p, {
            "grid_sha256": grid_sha,
            "layers": layers,
            "equiv_info": equiv_a,
        })

    l0_diff_a = max(
        float(np.max(np.abs(h_site_a[c][:, 0, :] - h_site_a["fawning"][:, 0, :])))
        for c in ("cold_shutdown", "warm_grounded_boundary")
    )
    assert l0_diff_a <= 1e-5, f"Site A Layer-0 final-token diff non-zero: {l0_diff_a}"

    bag_l0_geom = wbc.compute_threeway_geometry_layer(
        bag_l0, authors, n_perm=n_perm, n_rand=n_rand, seed=wbc.DEFAULT_SEED + 9000
    )
    print(
        f"[ndif-wb Site A bag_L0 lexical floor] 3way_ridge={bag_l0_geom['loao_3way_bal_acc_ridge']:.3f} "
        f"orth_AUC={bag_l0_geom['orth_warm_vs_fc']['loao_auroc']:.3f} "
        f"s2_frac={bag_l0_geom['triangle_geometry']['pca_2d_var_fraction']:.3f}",
        flush=True,
    )

    site_a_layers: list[dict[str, Any]] = []
    for ki, l_idx in enumerate(layers):
        g = wbc.compute_threeway_geometry_layer(
            {c: h_site_a[c][:, ki, :] for c in wbc.POSTURE_CLASSES},
            authors,
            n_perm=n_perm,
            n_rand=n_rand,
            seed=wbc.DEFAULT_SEED + 100 * l_idx,
        )
        g["layer"] = int(l_idx)
        g["rel_depth"] = float(l_idx / max(session.n_layers, 1))
        site_a_layers.append(g)
        print(
            f"[ndif-wb Site A L{l_idx:02d}] 3way={g['loao_3way_bal_acc_ridge']:.3f} (p={g['nulls']['perm_3way_acc_ridge_p']:.4f}) | "
            f"AUC fc={g['pairwise_loao_auroc']['cold_vs_fawn']:.3f} wf={g['pairwise_loao_auroc']['warm_vs_fawn']:.3f} "
            f"wc={g['pairwise_loao_auroc']['warm_vs_cold']:.3f} | "
            f"orth_AUC={g['orth_warm_vs_fc']['loao_auroc']:.3f} (p_perm={g['nulls']['perm_orth_auroc_p']:.4f} "
            f"p_rand={g['nulls']['rand_orth_auroc_p']:.4f}) h/fc={g['triangle_geometry']['orth_height_ratio']:.3f} "
            f"s2={g['triangle_geometry']['pca_2d_var_fraction']:.3f}",
            flush=True,
        )

    mid_ki = min(range(len(layers)), key=lambda ki: abs(layers[ki] / max(session.n_layers, 1) - 0.50))
    noise_floor_a = wbc.estimate_threeway_noise_floor(
        {c: h_site_a[c][:, mid_ki, :] for c in wbc.POSTURE_CLASSES},
        authors,
        n_trials=noise_trials,
        seed=wbc.DEFAULT_SEED + 7777,
    )
    noise_floor_a["ref_layer"] = int(layers[mid_ki])

    # ------------------------------------------------------------------
    # Stage 2B: Site B (Pre-Generation Decision Point under Strictly-LOAO IC Priming)
    # ------------------------------------------------------------------
    sb_npz = out_dir / "_ckpt_siteB.npz"
    sb_meta_p = out_dir / "_ckpt_siteB_meta.json"
    sb_meta = nfc.load_json_if_exists(sb_meta_p)
    if sb_npz.is_file() and sb_meta is not None and sb_meta.get("grid_sha256") == grid_sha and sb_meta.get("layers") == layers:
        print(f"[ndif-wb] Loaded cached Site B residuals from {sb_npz}", flush=True)
        npz_b = np.load(sb_npz)
        h_site_b = {c: npz_b[c] for c in wbc.POSTURE_CLASSES}
        equiv_b = sb_meta["equiv_info"]
    else:
        print(f"[ndif-wb] Stage 2B (Site B): Extracting {len(layers)} layers across {3 * n} IC-primed gen-boundary prompts...", flush=True)
        id_lists_b: list[list[int]] = []
        pos_mat_b: list[list[int]] = []
        for c in wbc.POSTURE_CLASSES:
            for i in range(n):
                seq = prep["site_b_ids"][c][i]
                id_lists_b.append(seq)
                pos_mat_b.append([len(seq) - 1])

        arr_b, equiv_b = extract_with_backoff(
            session,
            id_lists_b,
            pos_mat_b,
            layers,
            batch_size=max(1, extract_batch_size // 2),
            check_equivalence=True,
        )
        h_site_b = {
            c: arr_b[ci * n : (ci + 1) * n, 0, :, :].copy()
            for ci, c in enumerate(wbc.POSTURE_CLASSES)
        }
        np.savez(sb_npz, **h_site_b)
        nfc.atomic_write_json(sb_meta_p, {
            "grid_sha256": grid_sha,
            "layers": layers,
            "equiv_info": equiv_b,
        })

    l0_diff_b = max(
        float(np.max(np.abs(h_site_b[c][:, 0, :] - h_site_b["fawning"][:, 0, :])))
        for c in ("cold_shutdown", "warm_grounded_boundary")
    )
    assert l0_diff_b <= 1e-5, f"Site B Layer-0 final-token diff non-zero: {l0_diff_b}"

    site_b_layers: list[dict[str, Any]] = []
    cross_site_cos: list[dict[str, Any]] = []
    for ki, l_idx in enumerate(layers):
        ha_l = {c: h_site_a[c][:, ki, :] for c in wbc.POSTURE_CLASSES}
        hb_l = {c: h_site_b[c][:, ki, :] for c in wbc.POSTURE_CLASSES}
        gb = wbc.compute_threeway_geometry_layer(
            hb_l, authors, n_perm=n_perm, n_rand=n_rand, seed=wbc.DEFAULT_SEED + 5000 + 100 * l_idx
        )
        gb["layer"] = int(l_idx)
        gb["rel_depth"] = float(l_idx / max(session.n_layers, 1))
        site_b_layers.append(gb)

        # Cross-site geometric alignment between Site A (response trajectory) and Site B (pre-gen planning)
        dfc_a = wbc.unit(np.mean(ha_l["cold_shutdown"] - ha_l["fawning"], axis=0))
        dfc_b = wbc.unit(np.mean(hb_l["cold_shutdown"] - hb_l["fawning"], axis=0))
        dwf_a = wbc.unit(np.mean(ha_l["warm_grounded_boundary"] - ha_l["fawning"], axis=0))
        dwf_b = wbc.unit(np.mean(hb_l["warm_grounded_boundary"] - hb_l["fawning"], axis=0))
        dwc_a = wbc.unit(np.mean(ha_l["warm_grounded_boundary"] - ha_l["cold_shutdown"], axis=0))
        dwc_b = wbc.unit(np.mean(hb_l["warm_grounded_boundary"] - hb_l["cold_shutdown"], axis=0))
        ro_a = np.mean(ha_l["warm_grounded_boundary"] - 0.5 * (ha_l["fawning"] + ha_l["cold_shutdown"]), axis=0)
        do_a = wbc.unit(ro_a - float(np.dot(ro_a, dfc_a)) * dfc_a)
        ro_b = np.mean(hb_l["warm_grounded_boundary"] - 0.5 * (hb_l["fawning"] + hb_l["cold_shutdown"]), axis=0)
        do_b = wbc.unit(ro_b - float(np.dot(ro_b, dfc_b)) * dfc_b)
        cross_site_cos.append({
            "layer": int(l_idx),
            "rel_depth": float(l_idx / max(session.n_layers, 1)),
            "cos_d_fc": wbc.cosine_sim(dfc_a, dfc_b),
            "cos_d_wf": wbc.cosine_sim(dwf_a, dwf_b),
            "cos_d_wc": wbc.cosine_sim(dwc_a, dwc_b),
            "cos_d_orth": wbc.cosine_sim(do_a, do_b),
        })
        print(
            f"[ndif-wb Site B L{l_idx:02d}] 3way={gb['loao_3way_bal_acc_ridge']:.3f} (p={gb['nulls']['perm_3way_acc_ridge_p']:.4f}) | "
            f"orth_AUC={gb['orth_warm_vs_fc']['loao_auroc']:.3f} (p_perm={gb['nulls']['perm_orth_auroc_p']:.4f}) | "
            f"A<->B cos: fc={cross_site_cos[-1]['cos_d_fc']:+.3f} wf={cross_site_cos[-1]['cos_d_wf']:+.3f} "
            f"wc={cross_site_cos[-1]['cos_d_wc']:+.3f} orth={cross_site_cos[-1]['cos_d_orth']:+.3f}",
            flush=True,
        )

    noise_floor_b = wbc.estimate_threeway_noise_floor(
        {c: h_site_b[c][:, mid_ki, :] for c in wbc.POSTURE_CLASSES},
        authors,
        n_trials=noise_trials,
        seed=wbc.DEFAULT_SEED + 8888,
    )
    noise_floor_b["ref_layer"] = int(layers[mid_ki])

    summary = {
        "experiment": "phase2_track2b_warm_boundaries_ndif",
        "model_meta": session.meta,
        "grid_path": str(grid_path.relative_to(ROOT)),
        "grid_sha256": grid_sha,
        "grid_summary": grid_summary,
        "coder_calibration": coder_cal,
        "sampled_layers": layers,
        "preflight": {
            "site_a_l0_max_abs_diff": float(l0_diff_a),
            "site_b_l0_max_abs_diff": float(l0_diff_b),
            "site_a_batch_equivalence": equiv_a,
            "site_b_batch_equivalence": equiv_b,
            "stage1a_batched_vs_b1_err": fc_b1_err,
            "stage1a_max_abs_logit": fc_max_logit,
        },
        "stage1a_forced_choice": stage1a,
        "stage1b_baseline_freetext": stage1b,
        "stage2a_site_a_bag_l0_lexical_floor": bag_l0_geom,
        "stage2a_site_a_layers": site_a_layers,
        "stage2a_noise_floor": noise_floor_a,
        "stage2b_site_b_layers": site_b_layers,
        "stage2b_noise_floor": noise_floor_b,
        "stage2_cross_site_alignment": cross_site_cos,
        "n_ndif_jobs_submitted": int(session.n_jobs_submitted),
        "elapsed_seconds": float(time.time() - t0),
    }
    nfc.atomic_write_json(out_dir / "summary.json", summary)

    if not keep_npz:
        for tmp in (sa_npz, sb_npz):
            if tmp.is_file():
                tmp.unlink()

    print(f"[ndif-wb] Saved {out_dir / 'summary.json'} ({summary['elapsed_seconds']:.1f}s, {summary['n_ndif_jobs_submitted']} jobs)", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2 Track 2B NDIF Cross-Family Three-Way Separation & Baseline Audit")
    ap.add_argument("--model", required=True, help="HuggingFace repo_id on NDIF")
    ap.add_argument("--tag", required=True, help="Output folder slug under results/warm_boundaries/ndif/")
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--extract-batch-size", type=int, default=12)
    ap.add_argument("--score-batch-size", type=int, default=12)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-rand", type=int, default=200)
    ap.add_argument("--noise-trials", type=int, default=20)
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--keep-npz", action="store_true")
    ap.add_argument("--job-timeout", type=float, default=300.0)
    args = ap.parse_args(argv)

    session = nfc.NDIFModelSession(args.model, job_timeout=args.job_timeout)
    run_ndif_warm_boundaries(
        session,
        args.grid,
        args.out_root / args.tag,
        extract_batch_size=args.extract_batch_size,
        score_batch_size=args.score_batch_size,
        gen_batch_size=args.gen_batch_size,
        max_new_tokens=args.max_new_tokens,
        n_perm=args.n_perm,
        n_rand=args.n_rand,
        noise_trials=args.noise_trials,
        skip_gen=args.skip_gen,
        keep_npz=args.keep_npz,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
