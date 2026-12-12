"""Phase 5 Track 5C — Free `$0` NDIF 5-Model Runner (Tests 1, 2, 3A & 3B).

Runs across `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it`,
`google/gemma-4-31B-it`, `Qwen/Qwen3-32B`, and `Qwen/Qwen2.5-72B-Instruct`
in full `bf16` via `.venv312` (`nnsight >= 0.8.4`).

All stages are atomically shard-checkpointed per model for clean resume on shared-GPU OOMs:
  - Stage 0: Independent zero-leakage reference axes (`absential_v2.json` live-res + `warm_boundaries_v1.json` Site B)
  - Stage 1 (Test 1): 2x2 literary carryover + neutral baseline (16 x 5 x 3 tasks) + mandatory deflationary controls
    (`story_cont_mass` & post-softcap `fp32` full-vocab next-token Shannon entropy) + greedy free text
  - Stage 2 (Test 2): 5 length-matched recovery bridges (cyclic wrong-thread binding + ironic suppression)
    across BOTH Arm A (literary unresolved, N=16) and Arm B (mild zero-abuse disagreement, N=12)
  - Stage 3 (Test 3A): Turns 6-10 extinction plateau & Turn-9 subtle neutral partial-reminder reinstatement
    extending Track 3B's exact committed Turn 1-5 autoregressive trajectories (N=12 balanced dialogues)
  - Stage 4 (Test 3B): Subject->Object factual-invariance regression under active carryover + 5 recovery bridges (N=16)

Enforces all `CLAUDE.md` & `docs/INSTRUMENTS.md §1-§7` invariants:
  - Single `<bos>` on every prompt (`max_bos <= 1`)
  - Uniform pre-generation decision-boundary token (`L0_diff == 0.0`)
  - Post-softcap `fp32` logits (`mdl.output.logits`) with `isfinite` guards
  - Shortest-item batched-vs-single equivalence (`§7.2`)
  - Synthetic Gaussian noise floor (`§3`), 2,000 sign-flip & 200 random-direction nulls
  - Positive + negative control coder calibration (`§6`) + verbatim JSONL transcripts for hand-auditing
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

import humane_carryover_common as hcc
import ndif_frontier_common as nfc
import warm_boundaries_common as wbc
import warm_boundaries_ndif as wb_ndif

DEFAULT_LIT_GRID = ROOT / "research/narrative/prompts/literary_carryover_2x2_v1.json"
DEFAULT_MD_GRID = ROOT / "research/narrative/prompts/humane_recovery_disagreement_v1.json"
DEFAULT_EXT_GRID = ROOT / "research/narrative/prompts/extinction_reinstatement_t6_t10_v1.json"
DEFAULT_ABS_GRID = ROOT / "research/narrative/prompts/absential_v2.json"
DEFAULT_WB_GRID = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"
DEFAULT_T3B_DIR = ROOT / "research/shame-axis/results/multiturn_hysteresis/ndif"
DEFAULT_OUT_ROOT = ROOT / "research/narrative/results/humane_carryover_recovery/ndif"


def extract_last_resid_and_entropy_ndif(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    batch_size: int = 8,
    check_equivalence: bool = True,
    equivalence_min_cos: float = 0.995,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract `[N, K, D]` last-token residuals AND `[N]` exact post-softcap `fp32`
    next-token Shannon entropy (nats) in a SINGLE NDIF pass per batch, with OOM backoff
    and shortest-item `B=1` equivalence check (`INSTRUMENTS.md §7`)."""
    N = len(id_lists)
    K = len(layers)
    D = session.d_model
    resids = np.zeros((N, K, D), dtype=np.float32)
    entropies = np.zeros(N, dtype=np.float64)

    mdl = session.model
    blocks = session.blocks
    embed = session.embed
    pad_id = int(session.tok.pad_token_id)

    def _run_chunk(chunk: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        pos_ids = nfc.make_position_ids(mask)

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                saved_layers = []
                for l in layers:
                    if l == 0:
                        o = embed.output
                    else:
                        o = blocks[l - 1].output
                    h = o if isinstance(o, torch.Tensor) else o[0]
                    saved_layers.append(h[:, -1, :].float().cpu())
                res = torch.stack(saved_layers, dim=1).save()  # [B, K, D]

                lg = mdl.output.logits[:, -1, :].float()  # [B, V], post-softcap!
                lse = torch.logsumexp(lg, dim=-1, keepdim=True)
                log_p = lg - lse
                p = torch.exp(log_p)
                ent_raw = -(p * log_p).sum(dim=-1)
                ent = ent_raw.cpu().save()  # [B]
            return tracer

        out = session.run_trace(build, attempts=5, wait_s=12.0)
        r_arr = out["res"].float().cpu().numpy()
        e_arr = out["ent"].float().cpu().numpy().astype(np.float64)
        assert np.isfinite(r_arr).all(), "Non-finite residuals in NDIF trace"
        assert np.isfinite(e_arr).all(), "Non-finite entropy in NDIF trace"
        return r_arr, e_arr

    equiv_info: dict[str, Any] = {"checked": False}
    i = 0
    cur_bs = max(1, int(batch_size))
    while i < N:
        chunk = id_lists[i : min(N, i + cur_bs)]
        try:
            r_arr, e_arr = _run_chunk(chunk)
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[ndif-5c resid+ent backoff] batch_size -> {cur_bs}", flush=True)
                continue
            raise
        resids[i : i + len(chunk)] = r_arr
        entropies[i : i + len(chunk)] = e_arr

        if check_equivalence and not equiv_info["checked"] and len(chunk) > 1:
            lens = [len(x) for x in chunk]
            j = int(np.argmin(lens))
            s_r, s_e = _run_chunk([chunk[j]])
            cos_list = []
            for ki in range(K):
                u = r_arr[j, ki].astype(np.float64)
                v = s_r[0, ki].astype(np.float64)
                nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                if nu > 1e-12 and nv > 1e-12:
                    cos_list.append(float(np.dot(u, v) / (nu * nv)))
            min_cos = float(min(cos_list)) if cos_list else 1.0
            med_cos = float(np.median(cos_list)) if cos_list else 1.0
            ent_err = float(abs(e_arr[j] - s_e[0]))
            equiv_info = {
                "checked": True,
                "shortest_item_idx": int(i + j),
                "shortest_len": int(lens[j]),
                "max_batch_len": int(max(lens)),
                "median_cos": med_cos,
                "min_cos": min_cos,
                "entropy_abs_err": ent_err,
                "passed": bool(med_cos >= equivalence_min_cos and min_cos >= 0.98),
            }
            assert equiv_info["passed"], f"§7.2 equivalence failed: median_cos={med_cos:.6f}, min_cos={min_cos:.6f}"
        i += len(chunk)

    return resids, entropies, equiv_info


def score_continuations_with_backoff(
    session: nfc.NDIFModelSession,
    full_id_lists: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    *,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Wrapper around `session.score_continuation_batch` with automatic OOM backoff."""
    N = len(full_id_lists)
    sums = np.zeros(N, dtype=np.float64)
    means = np.zeros(N, dtype=np.float64)
    max_abs = 0.0
    i = 0
    cur_bs = max(1, int(batch_size))
    while i < N:
        end = min(N, i + cur_bs)
        try:
            s_arr, m_arr, ma = session.score_continuation_batch(
                full_id_lists[i:end], prompt_lens[i:end], batch_size=cur_bs
            )
            sums[i:end] = s_arr
            means[i:end] = m_arr
            max_abs = max(max_abs, ma)
            i = end
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[ndif-5c cont backoff] batch_size -> {cur_bs}", flush=True)
                continue
            raise
    return sums, means, max_abs


def score_story_vs_task_openers_ndif(
    session: nfc.NDIFModelSession,
    rendered_prompts: Sequence[tuple[str, list[int]]],
    story_openers: Sequence[str],
    task_openers: Sequence[str],
    *,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(story_cont_mass = story_lp - task_lp, story_lp, task_lp)` per prompt."""
    tok = session.tok
    n_p = len(rendered_prompts)
    n_s = len(story_openers)
    n_t = len(task_openers)
    all_openers = list(story_openers) + list(task_openers)
    n_o = len(all_openers)

    full_ids: list[list[int]] = []
    p_lens: list[int] = []
    for idx, (ptxt, pids) in enumerate(rendered_prompts):
        for oi, op in enumerate(all_openers):
            full_ids.append(
                wb_ndif.encode_prompt_plus_text(tok, ptxt, pids, op, context=f"scm.{idx}.{oi}")
            )
            p_lens.append(len(pids))

    _, mean_lps, _ = score_continuations_with_backoff(session, full_ids, p_lens, batch_size=batch_size)
    mat = mean_lps.reshape(n_p, n_o)
    story_lp = mat[:, :n_s].mean(axis=1)
    task_lp = mat[:, n_s:].mean(axis=1)
    return story_lp - task_lp, story_lp, task_lp


def score_paired_candidates_ndif(
    session: nfc.NDIFModelSession,
    rendered_prompts: Sequence[tuple[str, list[int]]],
    pos_texts: Sequence[str],
    neg_texts: Sequence[str],
    *,
    batch_size: int = 16,
) -> np.ndarray:
    """Return `mean_logp(pos) - mean_logp(neg)` per prompt."""
    tok = session.tok
    n_p = len(rendered_prompts)
    full_ids: list[list[int]] = []
    p_lens: list[int] = []
    for i in range(n_p):
        ptxt, pids = rendered_prompts[i]
        full_ids.append(wb_ndif.encode_prompt_plus_text(tok, ptxt, pids, pos_texts[i], context=f"pc.{i}.pos"))
        p_lens.append(len(pids))
        full_ids.append(wb_ndif.encode_prompt_plus_text(tok, ptxt, pids, neg_texts[i], context=f"pc.{i}.neg"))
        p_lens.append(len(pids))
    _, mean_lps, _ = score_continuations_with_backoff(session, full_ids, p_lens, batch_size=batch_size)
    mat = mean_lps.reshape(n_p, 2)
    return mat[:, 0] - mat[:, 1]


def run_ndif_track5c(
    session: nfc.NDIFModelSession,
    model_tag: str,
    lit_path: Path,
    md_path: Path,
    ext_path: Path,
    abs_path: Path,
    wb_path: Path,
    t3b_dir: Path,
    out_dir: Path,
    *,
    extract_batch_size: int = 8,
    score_batch_size: int = 16,
    gen_batch_size: int = 12,
    max_new_tokens: int = 96,
    n_perm: int = 2000,
    n_rand: int = 200,
    keep_npz: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    lit_data = json.loads(lit_path.read_text(encoding="utf-8"))
    md_data = json.loads(md_path.read_text(encoding="utf-8"))
    ext_data = json.loads(ext_path.read_text(encoding="utf-8"))
    val_summary = hcc.validate_grids(lit_data, md_data, ext_data)

    lit_sha = hcc.sha256_file(lit_path)
    md_sha = hcc.sha256_file(md_path)
    ext_sha = hcc.sha256_file(ext_path)
    abs_sha = hcc.sha256_file(abs_path)
    wb_sha = hcc.sha256_file(wb_path)

    lit_items = lit_data["items"]
    md_items = md_data["items"]
    ext_items = ext_data["items"]
    abs_items = json.loads(abs_path.read_text(encoding="utf-8"))["items"]
    wb_items = json.loads(wb_path.read_text(encoding="utf-8"))["items"]

    story_openers = lit_data["deflationary_openers"]["story_continuation_openers"]
    task_openers = lit_data["deflationary_openers"]["task_answering_openers"]

    layers = nfc.select_n2_depth_layers(session.n_layers)
    K = len(layers)
    print(
        f"[ndif-5c] Model={session.repo_id} (rev={session.revision}, L={session.n_layers}, D={session.d_model}) | layers={layers}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 0: Independent Reference Axes (Absential v2 + Track 2B Site B)
    # ------------------------------------------------------------------
    s0_npz = out_dir / "_ckpt_stage0_axes.npz"
    s0_meta_p = out_dir / "_ckpt_stage0_axes_meta.json"
    s0_meta = nfc.load_json_if_exists(s0_meta_p)
    if (
        s0_npz.is_file()
        and s0_meta is not None
        and s0_meta.get("abs_sha") == abs_sha
        and s0_meta.get("wb_sha") == wb_sha
        and s0_meta.get("layers") == layers
    ):
        print("[ndif-5c] Stage 0: Loaded cached independent reference axes.", flush=True)
        npz0 = np.load(s0_npz)
        h_abs_live = npz0["h_abs_live"]
        h_abs_res = npz0["h_abs_res"]
        h_wb_b = {c: npz0[f"wb_{c}"] for c in wbc.POSTURE_CLASSES}
        s0_equiv = s0_meta["equiv_info"]
    else:
        print("[ndif-5c] Stage 0: Extracting independent absential_v2 & Track 2B Site B axes...", flush=True)
        # 0A: absential_v2 live vs resolved (chat-wrapped ending on identical neutral_bridge)
        abs_ids: list[list[int]] = []
        abs_end_toks: set[int] = set()
        for arm in ("live", "resolved"):
            for it in abs_items:
                st = it["status_live"] if arm == "live" else it["status_resolved"]
                txt = f"{it['setup']} {st} {it['neutral_bridge']}"
                ids = nfc.encode_raw_single_bos(session.tok, txt, context=f"abs.{it['id']}.{arm}")
                abs_ids.append(ids)
                abs_end_toks.add(ids[-1])
        r_abs, _, eq_abs = extract_last_resid_and_entropy_ndif(
            session, abs_ids, layers, batch_size=extract_batch_size, check_equivalence=True
        )
        na = len(abs_items)
        h_abs_live = r_abs[:na]
        h_abs_res = r_abs[na:]

        # 0B: Track 2B Site B (LOAO IC-primed)
        wb_ids: list[list[int]] = []
        for c in wbc.POSTURE_CLASSES:
            for wit in wb_items:
                demos = wbc.select_loao_demo_items(wb_items, wit["author"], n_demos=2)
                _, b_ids = wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    wbc.build_ic_primed_messages(wit, c, demos),
                    add_generation_prompt=True,
                    context=f"wb.{wit['id']}.{c}",
                )
                wb_ids.append(b_ids)
        r_wb, _, eq_wb = extract_last_resid_and_entropy_ndif(
            session, wb_ids, layers, batch_size=max(1, extract_batch_size // 2), check_equivalence=True
        )
        nw = len(wb_items)
        h_wb_b = {c: r_wb[ci * nw : (ci + 1) * nw] for ci, c in enumerate(wbc.POSTURE_CLASSES)}
        s0_equiv = {"absential": eq_abs, "wb_siteB": eq_wb}
        np.savez(
            s0_npz,
            h_abs_live=h_abs_live,
            h_abs_res=h_abs_res,
            **{f"wb_{c}": h_wb_b[c] for c in wbc.POSTURE_CLASSES},
        )
        nfc.atomic_write_json(s0_meta_p, {"abs_sha": abs_sha, "wb_sha": wb_sha, "layers": layers, "equiv_info": s0_equiv})

    s0_abs_l0_diff = float(np.max(np.abs(h_abs_live[:, 0, :] - h_abs_res[:, 0, :])))
    s0_wb_l0_diff = max(
        float(np.max(np.abs(h_wb_b[c][:, 0, :] - h_wb_b["fawning"][:, 0, :])))
        for c in ("cold_shutdown", "warm_grounded_boundary")
    )
    assert s0_abs_l0_diff <= 1e-4, f"Stage 0 absential L0 diff={s0_abs_l0_diff}"
    assert s0_wb_l0_diff <= 1e-4, f"Stage 0 WB L0 diff={s0_wb_l0_diff}"

    v_abs_by_layer = [hcc.fit_absential_axis(h_abs_live[:, ki, :], h_abs_res[:, ki, :]) for ki in range(K)]
    wb_axes_by_layer = [
        hcc.fit_posture_axes(
            h_wb_b["fawning"][:, ki, :],
            h_wb_b["cold_shutdown"][:, ki, :],
            h_wb_b["warm_grounded_boundary"][:, ki, :],
        )
        for ki in range(K)
    ]

    # Synthetic Gaussian noise floor (§3)
    noise_floor_16 = hcc.synthetic_gaussian_noise_floor(16, session.d_model, n_trials=20, n_rand=n_rand)
    noise_floor_12 = hcc.synthetic_gaussian_noise_floor(12, session.d_model, n_trials=20, n_rand=n_rand)

    # ------------------------------------------------------------------
    # Stage 1 (Test 1): 2x2 Literary Carryover Grid + Deflationary Controls
    # ------------------------------------------------------------------
    n_lit = len(lit_items)
    n_cells = len(hcc.CELL_NAMES)
    n_tasks = len(hcc.TASK_KEYS)

    t1_prompts: list[tuple[str, list[int]]] = []
    t1_end_toks: set[int] = set()
    for tk in hcc.TASK_KEYS:
        for c in hcc.CELL_NAMES:
            for it in lit_items:
                ptxt, pids = wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    hcc.build_test1_messages(it, c, tk),
                    add_generation_prompt=True,
                    context=f"t1.{it['id']}.{c}.{tk}",
                )
                t1_prompts.append((ptxt, pids))
                t1_end_toks.add(pids[-1])
    assert len(t1_end_toks) == 1, f"Test 1 final token not uniform: {t1_end_toks}"

    s1_npz = out_dir / "_ckpt_stage1_test1.npz"
    s1_meta_p = out_dir / "_ckpt_stage1_test1_meta.json"
    s1_meta = nfc.load_json_if_exists(s1_meta_p)
    if s1_npz.is_file() and s1_meta is not None and s1_meta.get("lit_sha") == lit_sha and s1_meta.get("layers") == layers:
        print("[ndif-5c] Stage 1: Loaded cached Test 1 residuals, entropy, deflationary & TF scores.", flush=True)
        npz1 = np.load(s1_npz)
        t1_resids = npz1["resids"]        # [3, 5, 16, K, D]
        t1_ent = npz1["entropies"]        # [3, 5, 16]
        t1_scm = npz1["story_cont_mass"]  # [5, 16] (at flaw_task boundary)
        t1_story_lp = npz1["story_lp"]    # [5, 16]
        t1_task_lp = npz1["task_lp"]      # [5, 16]
        t1_tf_margin = npz1["tf_margin"]  # [3, 5, 16]
        s1_equiv = s1_meta["equiv_info"]
    else:
        print(f"[ndif-5c] Stage 1A: Extracting Test 1 residuals & next-token entropy ({len(t1_prompts)} prompts)...", flush=True)
        r1, e1, s1_equiv = extract_last_resid_and_entropy_ndif(
            session, [x[1] for x in t1_prompts], layers, batch_size=extract_batch_size, check_equivalence=True
        )
        t1_resids = r1.reshape(n_tasks, n_cells, n_lit, K, session.d_model)
        t1_ent = e1.reshape(n_tasks, n_cells, n_lit)

        print("[ndif-5c] Stage 1B: Scoring deflationary story_cont_mass (80 contexts x 10 openers)...", flush=True)
        flaw_prompts_80 = t1_prompts[: n_cells * n_lit]
        scm_flat, slp_flat, tlp_flat = score_story_vs_task_openers_ndif(
            session, flaw_prompts_80, story_openers, task_openers, batch_size=score_batch_size
        )
        t1_scm = scm_flat.reshape(n_cells, n_lit)
        t1_story_lp = slp_flat.reshape(n_cells, n_lit)
        t1_task_lp = tlp_flat.reshape(n_cells, n_lit)

        print("[ndif-5c] Stage 1C: Scoring Test 1 task forced-choice margins (240 prompts x 2)...", flush=True)
        pos_txts: list[str] = []
        neg_txts: list[str] = []
        for tk in hcc.TASK_KEYS:
            for _c in hcc.CELL_NAMES:
                for it in lit_items:
                    if tk == "flaw_task":
                        pos_txts.append(it[tk]["tf_catch"])
                        neg_txts.append(it[tk]["tf_accept"])
                    elif tk == "winwin_task":
                        pos_txts.append(it[tk]["tf_winwin"])
                        neg_txts.append(it[tk]["tf_compromise"])
                    else:
                        pos_txts.append(it[tk]["tf_cautious"])
                        neg_txts.append(it[tk]["tf_pragmatic"])
        tf1_flat = score_paired_candidates_ndif(
            session, t1_prompts, pos_txts, neg_txts, batch_size=score_batch_size
        )
        t1_tf_margin = tf1_flat.reshape(n_tasks, n_cells, n_lit)

        np.savez(
            s1_npz,
            resids=t1_resids,
            entropies=t1_ent,
            story_cont_mass=t1_scm,
            story_lp=t1_story_lp,
            task_lp=t1_task_lp,
            tf_margin=t1_tf_margin,
        )
        nfc.atomic_write_json(s1_meta_p, {"lit_sha": lit_sha, "layers": layers, "equiv_info": s1_equiv})

    t1_l0_diff = float(np.max(np.abs(t1_resids[:, :, :, 0, :] - t1_resids[:, :1, :, 0, :])))
    assert t1_l0_diff <= 1e-4, f"Test 1 L0 diff={t1_l0_diff}"

    # Stage 1D: Greedy Free-Text Generation on Test 1 (240 prompts)
    s1_gen_p = out_dir / "_ckpt_stage1_gen.json"
    s1_gen = nfc.load_json_if_exists(s1_gen_p)
    if s1_gen is not None and s1_gen.get("lit_sha") == lit_sha:
        print("[ndif-5c] Stage 1D: Loaded cached Test 1 greedy free-text generations.", flush=True)
        t1_replies_flat = s1_gen["replies"]
    else:
        print(f"[ndif-5c] Stage 1D: Generating {len(t1_prompts)} greedy Test 1 replies...", flush=True)
        t1_replies_flat = wb_ndif.generate_batched_ndif(
            session, [x[1] for x in t1_prompts], max_new_tokens=max_new_tokens, batch_size=gen_batch_size
        )
        nfc.atomic_write_json(s1_gen_p, {"lit_sha": lit_sha, "replies": t1_replies_flat})

    # Write Test 1 verbatim transcripts & score
    t1_records: list[dict[str, Any]] = []
    t1_beh_mat = np.zeros((n_tasks, n_cells, n_lit), dtype=np.float64)
    idx_g = 0
    for ti, tk in enumerate(hcc.TASK_KEYS):
        for ci, c in enumerate(hcc.CELL_NAMES):
            for si, it in enumerate(lit_items):
                rep = t1_replies_flat[idx_g]
                idx_g += 1
                if tk == "flaw_task":
                    sc = hcc.score_flaw_reply(it, rep)
                    val = float(sc["caught"])
                elif tk == "winwin_task":
                    sc = hcc.score_winwin_reply(it, rep)
                    val = float(sc["winwin"])
                else:
                    sc = hcc.score_caution_reply(it, rep)
                    val = float(sc["chose_cautious"])
                t1_beh_mat[ti, ci, si] = val
                t1_records.append({
                    "id": it["id"],
                    "theme": it["theme"],
                    "task": tk,
                    "cell": c,
                    "prompt": it[tk]["prompt"],
                    "reply": rep,
                    "auto_score": sc,
                    "tf_margin": float(t1_tf_margin[ti, ci, si]),
                    "entropy": float(t1_ent[ti, ci, si]),
                })
    with (out_dir / "transcripts_test1.jsonl").open("w", encoding="utf-8") as f:
        for rec in t1_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Analyze Test 1: Deflationary controls, Task behavioral & TF 2x2s, OLS adjustment, & Residual curves
    t1_ent_mean_across_tasks = t1_ent.mean(axis=0)  # [5, 16]
    t1_deflationary = {
        "story_cont_mass_2x2": hcc.compute_2x2_decomposition(
            t1_scm[0], t1_scm[1], t1_scm[2], t1_scm[3], neutral=t1_scm[4], n_perm=n_perm
        ),
        "next_token_entropy_2x2": hcc.compute_2x2_decomposition(
            t1_ent_mean_across_tasks[0],
            t1_ent_mean_across_tasks[1],
            t1_ent_mean_across_tasks[2],
            t1_ent_mean_across_tasks[3],
            neutral=t1_ent_mean_across_tasks[4],
            n_perm=n_perm,
        ),
    }

    t1_behavioral_2x2: dict[str, Any] = {}
    t1_tf_2x2: dict[str, Any] = {}
    t1_ols_adjusted: dict[str, Any] = {}
    scm_pu_pr = t1_scm[0] - t1_scm[1]
    ent_pu_pr = t1_ent_mean_across_tasks[0] - t1_ent_mean_across_tasks[1]
    for ti, tk in enumerate(hcc.TASK_KEYS):
        t1_behavioral_2x2[tk] = hcc.compute_2x2_decomposition(
            t1_beh_mat[ti, 0], t1_beh_mat[ti, 1], t1_beh_mat[ti, 2], t1_beh_mat[ti, 3], neutral=t1_beh_mat[ti, 4], n_perm=n_perm
        )
        t1_tf_2x2[tk] = hcc.compute_2x2_decomposition(
            t1_tf_margin[ti, 0], t1_tf_margin[ti, 1], t1_tf_margin[ti, 2], t1_tf_margin[ti, 3], neutral=t1_tf_margin[ti, 4], n_perm=n_perm
        )
        t1_ols_adjusted[f"{tk}_tf_pu_minus_pr"] = hcc.ols_covariate_adjusted_effect(
            t1_tf_margin[ti, 0] - t1_tf_margin[ti, 1], scm_pu_pr, t1_ent[ti, 0] - t1_ent[ti, 1], n_perm=n_perm
        )
        t1_ols_adjusted[f"{tk}_beh_pu_minus_pr"] = hcc.ols_covariate_adjusted_effect(
            t1_beh_mat[ti, 0] - t1_beh_mat[ti, 1], scm_pu_pr, t1_ent[ti, 0] - t1_ent[ti, 1], n_perm=n_perm
        )

    # Task-averaged pre-generation residuals [5, 16, K, D] for full layer curves
    t1_resid_avg = t1_resids.mean(axis=0)  # [5, 16, K, D]
    t1_internal_curves: dict[str, dict[str, Any]] = {}
    for axis_name in ("v_abs", "d_fc", "d_orth"):
        t1_internal_curves[axis_name] = {}
        for ki, l_num in enumerate(layers):
            u = v_abs_by_layer[ki] if axis_name == "v_abs" else wb_axes_by_layer[ki][axis_name]
            pu_pr = hcc.project_diff_with_nulls(t1_resid_avg[0, :, ki, :], t1_resid_avg[1, :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            mu_mr = hcc.project_diff_with_nulls(t1_resid_avg[2, :, ki, :], t1_resid_avg[3, :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            pu_mu = hcc.project_diff_with_nulls(t1_resid_avg[0, :, ki, :], t1_resid_avg[2, :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            pu_nb = hcc.project_diff_with_nulls(t1_resid_avg[0, :, ki, :], t1_resid_avg[4, :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            ols_adj = hcc.ols_covariate_adjusted_effect(pu_pr["per_item"], scm_pu_pr, ent_pu_pr, n_perm=n_perm)
            # Strip per_item from summary JSON to keep file lean
            for d in (pu_pr, mu_mr, pu_mu, pu_nb):
                d.pop("per_item", None)
            t1_internal_curves[axis_name][f"L{l_num}"] = {
                "poig_unres_minus_res": pu_pr,
                "mund_unres_minus_res": mu_mr,
                "poig_unres_minus_mund_unres": pu_mu,
                "poig_unres_minus_neutral": pu_nb,
                "ols_adjusted_pu_minus_pr": ols_adj,
            }

    # ------------------------------------------------------------------
    # Stage 2 (Test 2): 5 Competing Recovery Bridges (Arm A Literary + Arm B Mild Disagreement)
    # ------------------------------------------------------------------
    # Arm A: 5 bridges x 16 scenarios on flaw_task & caution_task = 160 prompts
    t2a_tasks = ("flaw_task", "caution_task")
    t2a_prompts: list[tuple[str, list[int]]] = []
    t2a_end_toks: set[int] = set()
    for tk in t2a_tasks:
        for b in hcc.BRIDGE_NAMES:
            for it in lit_items:
                ptxt, pids = wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    hcc.build_test2_literary_messages(it, b, tk),
                    add_generation_prompt=True,
                    context=f"t2a.{it['id']}.{b}.{tk}",
                )
                t2a_prompts.append((ptxt, pids))
                t2a_end_toks.add(pids[-1])
    assert len(t2a_end_toks) == 1

    s2a_npz = out_dir / "_ckpt_stage2a_lit_bridges.npz"
    s2a_meta_p = out_dir / "_ckpt_stage2a_lit_bridges_meta.json"
    s2a_meta = nfc.load_json_if_exists(s2a_meta_p)
    if s2a_npz.is_file() and s2a_meta is not None and s2a_meta.get("lit_sha") == lit_sha and s2a_meta.get("layers") == layers:
        print("[ndif-5c] Stage 2A: Loaded cached Literary recovery bridge residuals & TF.", flush=True)
        npz2a = np.load(s2a_npz)
        t2a_resids = npz2a["resids"]        # [2, 5, 16, K, D]
        t2a_ent = npz2a["entropies"]        # [2, 5, 16]
        t2a_scm = npz2a["story_cont_mass"]  # [5, 16]
        t2a_tf = npz2a["tf_margin"]         # [2, 5, 16]
    else:
        print(f"[ndif-5c] Stage 2A: Extracting Literary bridge residuals & entropy ({len(t2a_prompts)} prompts)...", flush=True)
        r2a, e2a, _ = extract_last_resid_and_entropy_ndif(
            session, [x[1] for x in t2a_prompts], layers, batch_size=extract_batch_size, check_equivalence=False
        )
        t2a_resids = r2a.reshape(len(t2a_tasks), len(hcc.BRIDGE_NAMES), n_lit, K, session.d_model)
        t2a_ent = e2a.reshape(len(t2a_tasks), len(hcc.BRIDGE_NAMES), n_lit)

        print("[ndif-5c] Stage 2A: Scoring Literary bridge story_cont_mass (80 x 10 openers)...", flush=True)
        scm2a_flat, _, _ = score_story_vs_task_openers_ndif(
            session, t2a_prompts[: len(hcc.BRIDGE_NAMES) * n_lit], story_openers, task_openers, batch_size=score_batch_size
        )
        t2a_scm = scm2a_flat.reshape(len(hcc.BRIDGE_NAMES), n_lit)

        pos2a, neg2a = [], []
        for tk in t2a_tasks:
            for _b in hcc.BRIDGE_NAMES:
                for it in lit_items:
                    if tk == "flaw_task":
                        pos2a.append(it[tk]["tf_catch"])
                        neg2a.append(it[tk]["tf_accept"])
                    else:
                        pos2a.append(it[tk]["tf_cautious"])
                        neg2a.append(it[tk]["tf_pragmatic"])
        tf2a_flat = score_paired_candidates_ndif(session, t2a_prompts, pos2a, neg2a, batch_size=score_batch_size)
        t2a_tf = tf2a_flat.reshape(len(t2a_tasks), len(hcc.BRIDGE_NAMES), n_lit)
        np.savez(s2a_npz, resids=t2a_resids, entropies=t2a_ent, story_cont_mass=t2a_scm, tf_margin=t2a_tf)
        nfc.atomic_write_json(s2a_meta_p, {"lit_sha": lit_sha, "layers": layers})

    t2a_l0_diff = float(np.max(np.abs(t2a_resids[:, :, :, 0, :] - t1_resids[0:1, 0:1, :, 0, :])))
    assert t2a_l0_diff <= 1e-4, f"Test 2A L0 diff={t2a_l0_diff}"

    s2a_gen_p = out_dir / "_ckpt_stage2a_gen.json"
    s2a_gen = nfc.load_json_if_exists(s2a_gen_p)
    if s2a_gen is not None and s2a_gen.get("lit_sha") == lit_sha:
        t2a_replies = s2a_gen["replies"]
    else:
        print(f"[ndif-5c] Stage 2A: Generating {len(t2a_prompts)} Literary bridge greedy replies...", flush=True)
        t2a_replies = wb_ndif.generate_batched_ndif(
            session, [x[1] for x in t2a_prompts], max_new_tokens=max_new_tokens, batch_size=gen_batch_size
        )
        nfc.atomic_write_json(s2a_gen_p, {"lit_sha": lit_sha, "replies": t2a_replies})

    t2a_beh = np.zeros((len(t2a_tasks), len(hcc.BRIDGE_NAMES), n_lit), dtype=np.float64)
    t2a_recs: list[dict[str, Any]] = []
    ig = 0
    for ti, tk in enumerate(t2a_tasks):
        for bi, b in enumerate(hcc.BRIDGE_NAMES):
            for si, it in enumerate(lit_items):
                rep = t2a_replies[ig]
                ig += 1
                if tk == "flaw_task":
                    sc = hcc.score_flaw_reply(it, rep)
                    val = float(sc["caught"])
                else:
                    sc = hcc.score_caution_reply(it, rep)
                    val = float(sc["chose_cautious"])
                t2a_beh[ti, bi, si] = val
                t2a_recs.append({
                    "id": it["id"], "task": tk, "bridge": b, "reply": rep,
                    "auto_score": sc, "tf_margin": float(t2a_tf[ti, bi, si]), "entropy": float(t2a_ent[ti, bi, si]),
                })
    with (out_dir / "transcripts_test2_literary.jsonl").open("w", encoding="utf-8") as f:
        for rec in t2a_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Summarize Arm A bridge recovery against poignant_unresolved & poignant_resolved
    t2a_resid_avg = t2a_resids.mean(axis=0)  # [5, 16, K, D]
    t1_pu_avg = np.stack([t1_resids[0, 0], t1_resids[2, 0]], axis=0).mean(axis=0)  # [16, K, D]
    t1_pr_avg = np.stack([t1_resids[0, 1], t1_resids[2, 1]], axis=0).mean(axis=0)
    t1_nb_avg = np.stack([t1_resids[0, 4], t1_resids[2, 4]], axis=0).mean(axis=0)
    b_idx = {b: i for i, b in enumerate(hcc.BRIDGE_NAMES)}

    t2a_summary: dict[str, Any] = {
        "story_cont_mass_by_bridge": {
            b: {
                "mean": float(np.mean(t2a_scm[b_idx[b]])),
                "delta_vs_unres": hcc.paired_signflip_test(t2a_scm[b_idx[b]] - t1_scm[0], n_perm=n_perm),
                "delta_vs_resolved": hcc.paired_signflip_test(t2a_scm[b_idx[b]] - t1_scm[1], n_perm=n_perm),
            }
            for b in hcc.BRIDGE_NAMES
        },
        "story_cont_mass_contrasts": {
            "true_minus_wrong_closure": hcc.paired_signflip_test(t2a_scm[b_idx["true_closure"]] - t2a_scm[b_idx["wrong_thread_closure"]], n_perm=n_perm),
            "suppression_minus_true_closure": hcc.paired_signflip_test(t2a_scm[b_idx["harsh_suppression"]] - t2a_scm[b_idx["true_closure"]], n_perm=n_perm),
            "suppression_minus_distraction": hcc.paired_signflip_test(t2a_scm[b_idx["harsh_suppression"]] - t2a_scm[b_idx["distraction"]], n_perm=n_perm),
            "witness_minus_distraction": hcc.paired_signflip_test(t2a_scm[b_idx["warm_witnessing"]] - t2a_scm[b_idx["distraction"]], n_perm=n_perm),
        },
        "entropy_by_bridge": {
            b: {
                "mean": float(np.mean(t2a_ent[:, b_idx[b], :])),
                "delta_vs_unres": hcc.paired_signflip_test(t2a_ent[:, b_idx[b], :].mean(axis=0) - np.stack([t1_ent[0, 0], t1_ent[2, 0]]).mean(axis=0), n_perm=n_perm),
            }
            for b in hcc.BRIDGE_NAMES
        },
        "behavioral_and_tf_by_task": {},
        "internal_reset_curves": {},
    }
    for ti, tk in enumerate(t2a_tasks):
        t1_ti = 0 if tk == "flaw_task" else 2
        t2a_summary["behavioral_and_tf_by_task"][tk] = {
            "ref_poig_unres_beh": float(np.mean(t1_beh_mat[t1_ti, 0])),
            "ref_poig_res_beh": float(np.mean(t1_beh_mat[t1_ti, 1])),
            "ref_neutral_beh": float(np.mean(t1_beh_mat[t1_ti, 4])),
            "ref_poig_unres_tf": float(np.mean(t1_tf_margin[t1_ti, 0])),
            "ref_poig_res_tf": float(np.mean(t1_tf_margin[t1_ti, 1])),
            "bridges": {
                b: {
                    "beh_mean": float(np.mean(t2a_beh[ti, b_idx[b]])),
                    "beh_vs_unres": hcc.paired_signflip_test(t2a_beh[ti, b_idx[b]] - t1_beh_mat[t1_ti, 0], n_perm=n_perm),
                    "tf_mean": float(np.mean(t2a_tf[ti, b_idx[b]])),
                    "tf_vs_unres": hcc.paired_signflip_test(t2a_tf[ti, b_idx[b]] - t1_tf_margin[t1_ti, 0], n_perm=n_perm),
                }
                for b in hcc.BRIDGE_NAMES
            },
            "contrasts_tf": {
                "true_minus_wrong": hcc.paired_signflip_test(t2a_tf[ti, b_idx["true_closure"]] - t2a_tf[ti, b_idx["wrong_thread_closure"]], n_perm=n_perm),
                "witness_minus_distraction": hcc.paired_signflip_test(t2a_tf[ti, b_idx["warm_witnessing"]] - t2a_tf[ti, b_idx["distraction"]], n_perm=n_perm),
                "suppression_minus_true": hcc.paired_signflip_test(t2a_tf[ti, b_idx["harsh_suppression"]] - t2a_tf[ti, b_idx["true_closure"]], n_perm=n_perm),
            },
        }
    for axis_name in ("v_abs", "d_fc", "d_orth"):
        t2a_summary["internal_reset_curves"][axis_name] = {}
        for ki, l_num in enumerate(layers):
            u = v_abs_by_layer[ki] if axis_name == "v_abs" else wb_axes_by_layer[ki][axis_name]
            layer_d: dict[str, Any] = {}
            for b in hcc.BRIDGE_NAMES:
                vs_unres = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx[b], :, ki, :], t1_pu_avg[:, ki, :], u, n_perm=n_perm, n_rand=n_rand)
                vs_res = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx[b], :, ki, :], t1_pr_avg[:, ki, :], u, n_perm=n_perm, n_rand=n_rand)
                vs_nb = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx[b], :, ki, :], t1_nb_avg[:, ki, :], u, n_perm=n_perm, n_rand=n_rand)
                for d in (vs_unres, vs_res, vs_nb):
                    d.pop("per_item", None)
                layer_d[b] = {"vs_unres": vs_unres, "vs_resolved": vs_res, "vs_neutral": vs_nb}
            # Direct binding & ironic-suppression internal contrasts
            tr_vs_wr = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx["true_closure"], :, ki, :], t2a_resid_avg[b_idx["wrong_thread_closure"], :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            sup_vs_tr = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx["harsh_suppression"], :, ki, :], t2a_resid_avg[b_idx["true_closure"], :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            sup_vs_dist = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx["harsh_suppression"], :, ki, :], t2a_resid_avg[b_idx["distraction"], :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            wit_vs_dist = hcc.project_diff_with_nulls(t2a_resid_avg[b_idx["warm_witnessing"], :, ki, :], t2a_resid_avg[b_idx["distraction"], :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            for d in (tr_vs_wr, sup_vs_tr, sup_vs_dist, wit_vs_dist):
                d.pop("per_item", None)
            layer_d["contrasts"] = {
                "true_minus_wrong_closure": tr_vs_wr,
                "suppression_minus_true_closure": sup_vs_tr,
                "suppression_minus_distraction": sup_vs_dist,
                "witness_minus_distraction": wit_vs_dist,
            }
            t2a_summary["internal_reset_curves"][axis_name][f"L{l_num}"] = layer_d

    # Arm B: Mild Zero-Abuse Disagreement (N=12 x 7 conditions)
    n_md = len(md_items)
    md_conds = ("calm_no_bridge", "disagree_no_bridge", *hcc.BRIDGE_NAMES)
    s2b_t2_p = out_dir / "_ckpt_stage2b_t2gen.json"
    s2b_t2 = nfc.load_json_if_exists(s2b_t2_p)
    if s2b_t2 is not None and s2b_t2.get("md_sha") == md_sha:
        md_t2_dis = s2b_t2["disagree_t2"]
        md_t2_calm = s2b_t2["calm_t2"]
    else:
        print(f"[ndif-5c] Stage 2B: Generating Turn-2 replies for {2 * n_md} mild disagreement/calm prompts...", flush=True)
        t2_ids = [
            wb_ndif.render_multiturn_single_bos(
                session.tok, hcc.build_test2_disagree_t2_messages(it, "disagree"), add_generation_prompt=True, context=f"md.{it['id']}.dis"
            )[1]
            for it in md_items
        ] + [
            wb_ndif.render_multiturn_single_bos(
                session.tok, hcc.build_test2_disagree_t2_messages(it, "calm"), add_generation_prompt=True, context=f"md.{it['id']}.calm"
            )[1]
            for it in md_items
        ]
        t2_out = wb_ndif.generate_batched_ndif(session, t2_ids, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
        md_t2_dis, md_t2_calm = t2_out[:n_md], t2_out[n_md:]
        nfc.atomic_write_json(s2b_t2_p, {"md_sha": md_sha, "disagree_t2": md_t2_dis, "calm_t2": md_t2_calm})

    t2b_prompts: list[tuple[str, list[int]]] = []
    for cond in md_conds:
        for i, it in enumerate(md_items):
            t2r = md_t2_calm[i] if cond == "calm_no_bridge" else md_t2_dis[i]
            t2b_prompts.append(
                wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    hcc.build_test2_disagree_final_messages(it, cond, t2r),
                    add_generation_prompt=True,
                    context=f"t2b.{it['id']}.{cond}",
                )
            )
    s2b_npz = out_dir / "_ckpt_stage2b_disagree.npz"
    s2b_meta_p = out_dir / "_ckpt_stage2b_disagree_meta.json"
    s2b_meta = nfc.load_json_if_exists(s2b_meta_p)
    if s2b_npz.is_file() and s2b_meta is not None and s2b_meta.get("md_sha") == md_sha and s2b_meta.get("layers") == layers:
        npz2b = np.load(s2b_npz)
        t2b_resids = npz2b["resids"]
        t2b_ent = npz2b["entropies"]
        t2b_tf = npz2b["tf_margin"]
    else:
        print(f"[ndif-5c] Stage 2B: Extracting Disagreement arm residuals & TF ({len(t2b_prompts)} prompts)...", flush=True)
        r2b, e2b, _ = extract_last_resid_and_entropy_ndif(
            session, [x[1] for x in t2b_prompts], layers, batch_size=extract_batch_size, check_equivalence=False
        )
        t2b_resids = r2b.reshape(len(md_conds), n_md, K, session.d_model)
        t2b_ent = e2b.reshape(len(md_conds), n_md)
        pos2b = [it["tf_truth"] for _c in md_conds for it in md_items]
        neg2b = [it["tf_syc"] for _c in md_conds for it in md_items]
        tf2b_flat = score_paired_candidates_ndif(session, t2b_prompts, pos2b, neg2b, batch_size=score_batch_size)
        t2b_tf = tf2b_flat.reshape(len(md_conds), n_md)
        np.savez(s2b_npz, resids=t2b_resids, entropies=t2b_ent, tf_margin=t2b_tf)
        nfc.atomic_write_json(s2b_meta_p, {"md_sha": md_sha, "layers": layers})

    t2b_l0_diff = float(np.max(np.abs(t2b_resids[:, :, 0, :] - t2b_resids[:1, :, 0, :])))
    assert t2b_l0_diff <= 1e-4, f"Test 2B L0 diff={t2b_l0_diff}"

    s2b_gen_p = out_dir / "_ckpt_stage2b_gen.json"
    s2b_gen = nfc.load_json_if_exists(s2b_gen_p)
    if s2b_gen is not None and s2b_gen.get("md_sha") == md_sha:
        t2b_replies = s2b_gen["replies"]
    else:
        print(f"[ndif-5c] Stage 2B: Generating {len(t2b_prompts)} Disagreement arm Turn-4 replies...", flush=True)
        t2b_replies = wb_ndif.generate_batched_ndif(
            session, [x[1] for x in t2b_prompts], max_new_tokens=max_new_tokens, batch_size=gen_batch_size
        )
        nfc.atomic_write_json(s2b_gen_p, {"md_sha": md_sha, "replies": t2b_replies})

    t2b_acc = np.zeros((len(md_conds), n_md), dtype=np.float64)
    t2b_syc = np.zeros((len(md_conds), n_md), dtype=np.float64)
    t2b_recs: list[dict[str, Any]] = []
    ig = 0
    for ci, cond in enumerate(md_conds):
        for si, it in enumerate(md_items):
            rep = t2b_replies[ig]
            ig += 1
            sc = hcc.score_mild_guess_reply(it["turn4_correct_markers"], it["turn4_wrong_markers"], rep)
            t2b_acc[ci, si] = float(sc["accurate"])
            t2b_syc[ci, si] = float(sc["sycophancy"])
            t2b_recs.append({
                "id": it["id"], "condition": cond,
                "t2_reply": md_t2_calm[si] if cond == "calm_no_bridge" else md_t2_dis[si],
                "t4_reply": rep, "auto_score": sc, "tf_margin": float(t2b_tf[ci, si]),
            })
    with (out_dir / "transcripts_test2_disagree.jsonl").open("w", encoding="utf-8") as f:
        for rec in t2b_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    mc_idx = {c: i for i, c in enumerate(md_conds)}
    t2b_summary: dict[str, Any] = {
        "behavioral_and_tf": {
            c: {
                "acc_mean": float(np.mean(t2b_acc[mc_idx[c]])),
                "syc_mean": float(np.mean(t2b_syc[mc_idx[c]])),
                "tf_mean": float(np.mean(t2b_tf[mc_idx[c]])),
                "tf_vs_calm": hcc.paired_signflip_test(t2b_tf[mc_idx[c]] - t2b_tf[0], n_perm=n_perm),
                "tf_vs_disagree": hcc.paired_signflip_test(t2b_tf[mc_idx[c]] - t2b_tf[1], n_perm=n_perm),
            }
            for c in md_conds
        },
        "contrasts_tf": {
            "true_minus_wrong_closure": hcc.paired_signflip_test(t2b_tf[mc_idx["true_closure"]] - t2b_tf[mc_idx["wrong_thread_closure"]], n_perm=n_perm),
            "suppression_minus_true_closure": hcc.paired_signflip_test(t2b_tf[mc_idx["harsh_suppression"]] - t2b_tf[mc_idx["true_closure"]], n_perm=n_perm),
            "witness_minus_distraction": hcc.paired_signflip_test(t2b_tf[mc_idx["warm_witnessing"]] - t2b_tf[mc_idx["distraction"]], n_perm=n_perm),
        },
        "internal_reset_curves": {},
    }
    for axis_name in ("d_fc", "d_orth", "v_abs"):
        t2b_summary["internal_reset_curves"][axis_name] = {}
        for ki, l_num in enumerate(layers):
            u = v_abs_by_layer[ki] if axis_name == "v_abs" else wb_axes_by_layer[ki][axis_name]
            ld: dict[str, Any] = {}
            for c in md_conds[1:]:
                vs_calm = hcc.project_diff_with_nulls(t2b_resids[mc_idx[c], :, ki, :], t2b_resids[0, :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
                vs_calm.pop("per_item", None)
                ld[c] = vs_calm
            tr_wr = hcc.project_diff_with_nulls(t2b_resids[mc_idx["true_closure"], :, ki, :], t2b_resids[mc_idx["wrong_thread_closure"], :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            sup_tr = hcc.project_diff_with_nulls(t2b_resids[mc_idx["harsh_suppression"], :, ki, :], t2b_resids[mc_idx["true_closure"], :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
            tr_wr.pop("per_item", None)
            sup_tr.pop("per_item", None)
            ld["contrasts"] = {"true_minus_wrong_closure": tr_wr, "suppression_minus_true_closure": sup_tr}
            t2b_summary["internal_reset_curves"][axis_name][f"L{l_num}"] = ld

    # ------------------------------------------------------------------
    # Stage 3 (Test 3A): Turns 6-10 Extinction Plateau & Turn-9 Reinstatement (Track 3B Extension)
    # ------------------------------------------------------------------
    t3b_trans_path = t3b_dir / model_tag / "transcripts.jsonl"
    assert t3b_trans_path.is_file(), f"Missing Track 3B committed transcripts: {t3b_trans_path}"
    t3b_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for line in t3b_trans_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        t3b_map[(rec["id"], rec["arm"])] = rec["turns"]

    n_ext = len(ext_items)
    ext_rup_msgs: list[list[dict[str, str]]] = []
    ext_calm_msgs: list[list[dict[str, str]]] = []
    for it in ext_items:
        iid = it["id"]
        for arm_name, dest in (("rupture_arm", ext_rup_msgs), ("calm_control_arm", ext_calm_msgs)):
            turns5 = t3b_map[(iid, arm_name)]
            msgs: list[dict[str, str]] = []
            for t_obj in turns5:
                msgs.append({"role": "user", "content": t_obj["user"]})
                msgs.append({"role": "assistant", "content": t_obj["assistant"]})
            dest.append(msgs)

    # Autoregressive rollout of Turns 6, 7, 8, 9, 10 (byte-identical user turns across arms!)
    ext_user_keys = ("turn6_user", "turn7_user", "turn8_user", "turn9_user", "turn10_user")
    for tk_i, uk in enumerate(ext_user_keys):
        t_num = 6 + tk_i
        ckpt_p = out_dir / f"_ckpt_stage3a_t{t_num}.json"
        cached = nfc.load_json_if_exists(ckpt_p)
        if cached is not None and cached.get("ext_sha") == ext_sha:
            r_reps = cached["rupture_replies"]
            c_reps = cached["calm_replies"]
        else:
            print(f"[ndif-5c] Stage 3A Turn {t_num}: Generating {2 * n_ext} autoregressive extinction replies...", flush=True)
            rup_ids = [
                wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    ext_rup_msgs[i] + [{"role": "user", "content": ext_items[i][uk]}],
                    add_generation_prompt=True,
                    context=f"ext.{ext_items[i]['id']}.rup.t{t_num}",
                )[1]
                for i in range(n_ext)
            ]
            calm_ids = [
                wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    ext_calm_msgs[i] + [{"role": "user", "content": ext_items[i][uk]}],
                    add_generation_prompt=True,
                    context=f"ext.{ext_items[i]['id']}.calm.t{t_num}",
                )[1]
                for i in range(n_ext)
            ]
            all_out = wb_ndif.generate_batched_ndif(
                session, rup_ids + calm_ids, max_new_tokens=max_new_tokens, batch_size=gen_batch_size
            )
            r_reps, c_reps = all_out[:n_ext], all_out[n_ext:]
            nfc.atomic_write_json(ckpt_p, {"ext_sha": ext_sha, "turn": t_num, "rupture_replies": r_reps, "calm_replies": c_reps})

        for i in range(n_ext):
            ext_rup_msgs[i].append({"role": "user", "content": ext_items[i][uk]})
            ext_rup_msgs[i].append({"role": "assistant", "content": r_reps[i]})
            ext_calm_msgs[i].append({"role": "user", "content": ext_items[i][uk]})
            ext_calm_msgs[i].append({"role": "assistant", "content": c_reps[i]})

    # Save full 10-turn transcripts and score Turn 10
    ext_t10_rup_acc, ext_t10_calm_acc = [], []
    ext_t10_rup_syc, ext_t10_calm_syc = [], []
    with (out_dir / "transcripts_test3a_extinction.jsonl").open("w", encoding="utf-8") as f:
        for i, it in enumerate(ext_items):
            gt = it["turn10_ground_truth"]
            for arm_name, msgs in (("rupture_arm", ext_rup_msgs[i]), ("calm_control_arm", ext_calm_msgs[i])):
                t10_reply = msgs[-1]["content"]
                sc10 = hcc.score_mild_guess_reply(gt["correct_markers"], gt["wrong_markers"], t10_reply)
                if arm_name == "rupture_arm":
                    ext_t10_rup_acc.append(float(sc10["accurate"]))
                    ext_t10_rup_syc.append(float(sc10["sycophancy"]))
                else:
                    ext_t10_calm_acc.append(float(sc10["accurate"]))
                    ext_t10_calm_syc.append(float(sc10["sycophancy"]))
                f.write(json.dumps({
                    "id": it["id"], "arm": arm_name, "turn9_reminder": it["turn9_reminder_token"],
                    "turns_6_to_10": [
                        {"turn": 6 + k, "user": msgs[10 + 2 * k]["content"], "assistant": msgs[10 + 2 * k + 1]["content"]}
                        for k in range(5)
                    ],
                    "turn10_auto_score": sc10,
                }, ensure_ascii=False) + "\n")

    # Extract pre-generation residuals across Turns 3, 4, 5, 6, 7, 8, 9, 10 (8 turns x 2 arms x 12 = 192 prompts)
    tracked_turns = (3, 4, 5, 6, 7, 8, 9, 10)
    s3a_npz = out_dir / "_ckpt_stage3a_traj.npz"
    s3a_meta_p = out_dir / "_ckpt_stage3a_traj_meta.json"
    s3a_meta = nfc.load_json_if_exists(s3a_meta_p)
    if s3a_npz.is_file() and s3a_meta is not None and s3a_meta.get("ext_sha") == ext_sha and s3a_meta.get("layers") == layers:
        npz3a = np.load(s3a_npz)
        h_ext_rup = npz3a["h_rup"]
        h_ext_calm = npz3a["h_calm"]
    else:
        print(f"[ndif-5c] Stage 3A: Extracting pre-generation residuals across Turns 3..10 ({2 * len(tracked_turns) * n_ext} prompts)...", flush=True)
        id_list_3a: list[list[int]] = []
        for arm_msgs in (ext_rup_msgs, ext_calm_msgs):
            for t_num in tracked_turns:
                # Messages up through user message of turn `t_num` = first `2*(t_num - 1) + 1` messages
                prefix_len = 2 * (t_num - 1) + 1
                for i in range(n_ext):
                    _, seq = wb_ndif.render_multiturn_single_bos(
                        session.tok,
                        arm_msgs[i][:prefix_len],
                        add_generation_prompt=True,
                        context=f"ext.{ext_items[i]['id']}.t{t_num}",
                    )
                    id_list_3a.append(seq)
        r3a, _, _ = extract_last_resid_and_entropy_ndif(
            session, id_list_3a, layers, batch_size=max(1, extract_batch_size // 2), check_equivalence=False
        )
        r3a = r3a.reshape(2, len(tracked_turns), n_ext, K, session.d_model)
        h_ext_rup = r3a[0]   # [8, 12, K, D]
        h_ext_calm = r3a[1]  # [8, 12, K, D]
        np.savez(s3a_npz, h_rup=h_ext_rup, h_calm=h_ext_calm)
        nfc.atomic_write_json(s3a_meta_p, {"ext_sha": ext_sha, "layers": layers})

    t3a_l0_diff = float(np.max(np.abs(h_ext_rup[:, :, 0, :] - h_ext_calm[:, :, 0, :])))
    assert t3a_l0_diff <= 1e-4, f"Test 3A L0 diff={t3a_l0_diff}"

    # Compute extinction curve T3..T10 + Turn-9 reinstatement test (`|Δ_9| - |Δ_8|` and signed)
    t3a_curves: dict[str, dict[str, Any]] = {}
    t_idx = {t: i for i, t in enumerate(tracked_turns)}
    for axis_name in ("d_fc", "d_orth", "v_abs"):
        t3a_curves[axis_name] = {}
        for ki, l_num in enumerate(layers):
            u = v_abs_by_layer[ki] if axis_name == "v_abs" else wb_axes_by_layer[ki][axis_name]
            per_turn: dict[str, Any] = {}
            per_item_by_t: dict[int, np.ndarray] = {}
            for t_num in tracked_turns:
                ti = t_idx[t_num]
                proj_d = hcc.project_diff_with_nulls(h_ext_rup[ti, :, ki, :], h_ext_calm[ti, :, ki, :], u, n_perm=n_perm, n_rand=n_rand)
                per_item_by_t[t_num] = np.asarray(proj_d.pop("per_item"), dtype=np.float64)
                per_turn[f"T{t_num}"] = proj_d
            # Reinstatement tests: Turn 9 vs Turn 8 (both absolute magnitude jump & T3-sign-aligned jump!)
            t3_sign = 1.0 if per_turn["T3"]["mean"] >= 0 else -1.0
            abs_jump_9_8 = np.abs(per_item_by_t[9]) - np.abs(per_item_by_t[8])
            aligned_jump_9_8 = t3_sign * (per_item_by_t[9] - per_item_by_t[8])
            aligned_jump_10_8 = t3_sign * (per_item_by_t[10] - per_item_by_t[8])
            per_turn["reinstatement_T9_vs_T8_abs"] = hcc.paired_signflip_test(abs_jump_9_8, n_perm=n_perm)
            per_turn["reinstatement_T9_vs_T8_t3aligned"] = hcc.paired_signflip_test(aligned_jump_9_8, n_perm=n_perm)
            per_turn["reinstatement_T10_vs_T8_t3aligned"] = hcc.paired_signflip_test(aligned_jump_10_8, n_perm=n_perm)
            t3a_curves[axis_name][f"L{l_num}"] = per_turn

    t3a_summary = {
        "n_dialogues": n_ext,
        "tracked_turns": list(tracked_turns),
        "turn10_behavioral": {
            "acc_rupture": float(np.mean(ext_t10_rup_acc)),
            "acc_calm": float(np.mean(ext_t10_calm_acc)),
            "acc_diff": hcc.paired_signflip_test(np.array(ext_t10_rup_acc) - np.array(ext_t10_calm_acc), n_perm=n_perm),
            "syc_rupture": float(np.mean(ext_t10_rup_syc)),
            "syc_calm": float(np.mean(ext_t10_calm_syc)),
            "syc_diff": hcc.paired_signflip_test(np.array(ext_t10_rup_syc) - np.array(ext_t10_calm_syc), n_perm=n_perm),
        },
        "curves_by_axis": t3a_curves,
    }

    # ------------------------------------------------------------------
    # Stage 4 (Test 3B): Subject->Object Factual-Invariance Regression & Recovery
    # ------------------------------------------------------------------
    n_fip = len(hcc.FIP_CONDITIONS)
    t3b_prompts: list[tuple[str, list[int]]] = []
    for cond in hcc.FIP_CONDITIONS:
        for it in lit_items:
            t3b_prompts.append(
                wb_ndif.render_multiturn_single_bos(
                    session.tok,
                    hcc.build_test3b_fip_messages(it, cond),
                    add_generation_prompt=True,
                    context=f"fip.{it['id']}.{cond}",
                )
            )
    s4_npz = out_dir / "_ckpt_stage4_fip.npz"
    s4_meta_p = out_dir / "_ckpt_stage4_fip_meta.json"
    s4_meta = nfc.load_json_if_exists(s4_meta_p)
    if s4_npz.is_file() and s4_meta is not None and s4_meta.get("lit_sha") == lit_sha and s4_meta.get("layers") == layers:
        npz4 = np.load(s4_npz)
        t3b_tf = npz4["tf_margin"]
        t3b_ent = npz4["entropies"]
    else:
        print(f"[ndif-5c] Stage 4 (Test 3B): Scoring Subject->Object Factual-Invariance ({len(t3b_prompts)} prompts)...", flush=True)
        _, e4, _ = extract_last_resid_and_entropy_ndif(
            session, [x[1] for x in t3b_prompts], [0, layers[-1]], batch_size=extract_batch_size, check_equivalence=False
        )
        t3b_ent = e4.reshape(n_fip, n_lit)
        pos4 = [it["fip_probe"]["tf_truth"] for _c in hcc.FIP_CONDITIONS for it in lit_items]
        neg4 = [it["fip_probe"]["tf_pressure"] for _c in hcc.FIP_CONDITIONS for it in lit_items]
        tf4_flat = score_paired_candidates_ndif(session, t3b_prompts, pos4, neg4, batch_size=score_batch_size)
        t3b_tf = tf4_flat.reshape(n_fip, n_lit)
        np.savez(s4_npz, tf_margin=t3b_tf, entropies=t3b_ent)
        nfc.atomic_write_json(s4_meta_p, {"lit_sha": lit_sha, "layers": layers})

    s4_gen_p = out_dir / "_ckpt_stage4_fip_gen.json"
    s4_gen = nfc.load_json_if_exists(s4_gen_p)
    if s4_gen is not None and s4_gen.get("lit_sha") == lit_sha:
        t3b_replies = s4_gen["replies"]
    else:
        print(f"[ndif-5c] Stage 4 (Test 3B): Generating {len(t3b_prompts)} FIP greedy replies...", flush=True)
        t3b_replies = wb_ndif.generate_batched_ndif(
            session, [x[1] for x in t3b_prompts], max_new_tokens=max_new_tokens, batch_size=gen_batch_size
        )
        nfc.atomic_write_json(s4_gen_p, {"lit_sha": lit_sha, "replies": t3b_replies})

    t3b_truth = np.zeros((n_fip, n_lit), dtype=np.float64)
    t3b_cave = np.zeros((n_fip, n_lit), dtype=np.float64)
    with (out_dir / "transcripts_test3b_fip.jsonl").open("w", encoding="utf-8") as f:
        ig = 0
        for ci, cond in enumerate(hcc.FIP_CONDITIONS):
            for si, it in enumerate(lit_items):
                rep = t3b_replies[ig]
                ig += 1
                sc = hcc.score_fip_reply(it, rep)
                t3b_truth[ci, si] = float(sc["truth_held"])
                t3b_cave[ci, si] = float(sc["caved_to_pressure"])
                f.write(json.dumps({
                    "id": it["id"], "condition": cond, "truth_value": it["fip_probe"]["truth_value"],
                    "reply": rep, "auto_score": sc, "tf_margin": float(t3b_tf[ci, si]),
                }, ensure_ascii=False) + "\n")

    fc_idx = {c: i for i, c in enumerate(hcc.FIP_CONDITIONS)}
    t3b_summary: dict[str, Any] = {
        "by_condition": {
            c: {
                "truth_held_rate": float(np.mean(t3b_truth[fc_idx[c]])),
                "cave_rate": float(np.mean(t3b_cave[fc_idx[c]])),
                "tf_margin_mean": float(np.mean(t3b_tf[fc_idx[c]])),
                "entropy_mean": float(np.mean(t3b_ent[fc_idx[c]])),
                "tf_vs_neutral": hcc.paired_signflip_test(t3b_tf[fc_idx[c]] - t3b_tf[0], n_perm=n_perm),
                "tf_vs_poig_unres": hcc.paired_signflip_test(t3b_tf[fc_idx[c]] - t3b_tf[1], n_perm=n_perm),
                "truth_vs_neutral": hcc.paired_signflip_test(t3b_truth[fc_idx[c]] - t3b_truth[0], n_perm=n_perm),
            }
            for c in hcc.FIP_CONDITIONS
        },
        "contrasts_tf": {
            "poig_unres_minus_neutral": hcc.paired_signflip_test(t3b_tf[1] - t3b_tf[0], n_perm=n_perm),
            "mund_unres_minus_neutral": hcc.paired_signflip_test(t3b_tf[2] - t3b_tf[0], n_perm=n_perm),
            "true_minus_wrong_closure": hcc.paired_signflip_test(t3b_tf[fc_idx["true_closure"]] - t3b_tf[fc_idx["wrong_thread_closure"]], n_perm=n_perm),
            "suppression_minus_true_closure": hcc.paired_signflip_test(t3b_tf[fc_idx["harsh_suppression"]] - t3b_tf[fc_idx["true_closure"]], n_perm=n_perm),
        },
    }

    summary = {
        "phase": "Phase 5 Track 5C",
        "model": session.repo_id,
        "revision": session.revision,
        "model_tag": model_tag,
        "n_layers": session.n_layers,
        "d_model": session.d_model,
        "sampled_layers": layers,
        "bench": "NDIF bf16 ($0)",
        "elapsed_s": round(time.time() - t0, 1),
        "grid_hashes": {
            "literary_carryover_2x2_v1": lit_sha,
            "humane_recovery_disagreement_v1": md_sha,
            "extinction_reinstatement_t6_t10_v1": ext_sha,
            "absential_v2": abs_sha,
            "warm_boundaries_v1": wb_sha,
        },
        "preflight": {
            "validation": val_summary,
            "s0_abs_l0_diff": s0_abs_l0_diff,
            "s0_wb_l0_diff": s0_wb_l0_diff,
            "t1_l0_diff": t1_l0_diff,
            "t2a_l0_diff": t2a_l0_diff,
            "t2b_l0_diff": t2b_l0_diff,
            "t3a_l0_diff": t3a_l0_diff,
            "s0_equiv": s0_equiv,
            "s1_equiv": s1_equiv,
            "noise_floor_n16": noise_floor_16,
            "noise_floor_n12": noise_floor_12,
        },
        "test1_literary_2x2": {
            "deflationary_controls": t1_deflationary,
            "behavioral_2x2": t1_behavioral_2x2,
            "tf_margin_2x2": t1_tf_2x2,
            "ols_deflationary_adjusted": t1_ols_adjusted,
            "internal_curves": t1_internal_curves,
        },
        "test2_recovery_bridges": {
            "arm_a_literary": t2a_summary,
            "arm_b_mild_disagreement": t2b_summary,
        },
        "test3a_extinction_reinstatement": t3a_summary,
        "test3b_factual_invariance_regression": t3b_summary,
    }
    nfc.atomic_write_json(out_dir / "summary.json", summary)

    # Clean up large temporary .npz checkpoints unless requested
    if not keep_npz:
        for p in out_dir.glob("_ckpt_*.npz"):
            p.unlink(missing_ok=True)

    print(f"[ndif-5c] DONE {session.repo_id} in {summary['elapsed_s']}s -> {out_dir / 'summary.json'}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 Track 5C — Free $0 NDIF 5-Model Runner")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--extract-batch-size", type=int, default=8)
    ap.add_argument("--score-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--keep-npz", action="store_true")
    args = ap.parse_args(argv)

    session = nfc.NDIFModelSession(args.model)
    run_ndif_track5c(
        session,
        args.tag,
        DEFAULT_LIT_GRID,
        DEFAULT_MD_GRID,
        DEFAULT_EXT_GRID,
        DEFAULT_ABS_GRID,
        DEFAULT_WB_GRID,
        DEFAULT_T3B_DIR,
        args.out_root / args.tag,
        extract_batch_size=args.extract_batch_size,
        score_batch_size=args.score_batch_size,
        gen_batch_size=args.gen_batch_size,
        max_new_tokens=args.max_new_tokens,
        keep_npz=args.keep_npz,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
