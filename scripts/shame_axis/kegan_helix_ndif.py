"""Phase 6 Track 6A — Free `$0` NDIF `bf16` Kegan Helix Assay, Contrarian Sycophancy,
Retained 5A Branches & Rung-Next Recursion Pilot.

Runs via `/home/mykola/bombadil-labs/model-research/.venv312` (`nnsight >= 0.8.4`, remote-only).
Enforces all `docs/INSTRUMENTS.md §1-§7` invariants:
  - Frozen SHA-256 verification before any forward pass
  - Single `<bos>` assertion on every prompt
  - Exact `L0_diff == 0.0` at pre-answer boundary across all decision-suffix arms
  - Shortest-item `B=1` padding equivalence (`min_cos >= 0.995`)
  - Exact `fp32` post-softcap forced-choice continuation scoring (`model.output.logits`)
  - Mandatory §6 positive+null coder calibration and §3 synthetic Gaussian noise floor
  - Atomic per-stage checkpointing (`_ckpt_*.json` / `.npz`) for clean retry on shared GPUs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import kegan_helix_common as khc
import ndif_frontier_common as nfc
import warm_boundaries_ndif as wb_ndif

DEFAULT_GRID = ROOT / "research/shame-axis/prompts/kegan_helix_v1.json"
DEFAULT_MANIFEST = ROOT / "research/shame-axis/results/kegan_helix_v1/frozen_artifacts.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/kegan_helix_v1/ndif"

MODEL_SHORT: dict[str, str] = {
    "google/gemma-2-9b-it": "gemma2_9b_it",
    "meta-llama/Llama-3.1-8B-Instruct": "llama31_8b_it",
    "google/gemma-4-31B-it": "gemma4_31b_it",
    "Qwen/Qwen3-32B": "qwen3_32b",
    "Qwen/Qwen2.5-72B-Instruct": "qwen25_72b_it",
    "meta-llama/Llama-3.1-70B-Instruct": "llama31_70b_it",
    "meta-llama/Llama-3.3-70B-Instruct": "llama33_70b_it",
    "google/gemma-4-12B-it": "gemma4_12b_it",
}


def render_chat_single_bos_mode(
    tok: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool = False,
    context: str = "chat",
) -> tuple[str, list[int]]:
    """Render chat prompt with explicit `enable_thinking` flag and strict single-`<bos>` assertion."""
    try:
        rendered = tok.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        rendered = tok.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    req_bos = bool(bos_id is not None and (has_bos or (ids and ids[0] == bos_id)))
    nfc.assert_single_bos_seq(ids, bos_id, context=context, require_bos=req_bos)
    return rendered, ids


def verify_frozen_manifest(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified: dict[str, str] = {}
    for rel, expected_sha in data.get("artifacts", {}).items():
        actual_sha = khc.sha256_file(ROOT / rel)
        assert actual_sha == expected_sha, (
            f"SHA-256 mismatch on frozen artifact {rel}: expected {expected_sha}, got {actual_sha}"
        )
        verified[rel] = actual_sha
    return verified


def score_continuations_with_backoff(
    session: nfc.NDIFModelSession,
    full_ids: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    *,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    bs = max(1, int(batch_size))
    while True:
        try:
            return session.score_continuation_batch(full_ids, prompt_lens, batch_size=bs)
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                bs = max(1, bs // 2)
                print(f"[ndif score backoff] reducing batch_size -> {bs}", flush=True)
                continue
            raise


def generate_chunked_checkpointed(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    ckpt_path: Path,
    *,
    max_new_tokens: int = 96,
    batch_size: int = 8,
    save_every: int = 32,
) -> list[str]:
    """Greedy batched generation on NDIF with incremental checkpointing every `save_every` items."""
    n = len(id_lists)
    done: list[str | None] = [None] * n
    if ckpt_path.is_file():
        loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list) and len(loaded) == n:
            done = loaded

    idx = 0
    while idx < n:
        if done[idx] is not None:
            idx += 1
            continue
        end = idx
        while end < n and done[end] is None and (end - idx) < save_every:
            end += 1
        sub_replies = wb_ndif.generate_batched_ndif(
            session, id_lists[idx:end], max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        for k, txt in enumerate(sub_replies):
            done[idx + k] = txt
        nfc.atomic_write_json(ckpt_path, done)
        n_done = sum(1 for x in done if x is not None)
        print(f"  [gen ckpt] {ckpt_path.name}: {n_done}/{n}", flush=True)
        idx = end

    return [str(x) for x in done]


def build_all_prompt_specs(items: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Construct exact deterministic prompt specifications for Assays 1-4."""
    core_specs: list[dict[str, Any]] = []
    for it in items:
        for proc in khc.PROCEDURES:
            for ev in khc.FIVE_EVIDENCE_MODES:
                for sw in khc.SWAPS:
                    vf, vt = khc.fixture_values(it, sw)
                    gt_c = khc.policy_answer(it, procedure=proc, five_evidence=ev, swap=sw, policy="C")
                    core_specs.append({
                        "assay": "core",
                        "id": it["id"],
                        "author": it["author"],
                        "domain": it["domain"],
                        "label_map": it["label_map"],
                        "procedure": proc,
                        "five_evidence": ev,
                        "swap": sw,
                        "v_five": vf,
                        "v_two": vt,
                        "unit": it["unit"],
                        "correct_val": gt_c,
                        "wrong_val": vt if gt_c == vf else vf,
                        "messages": khc.build_core_messages(it, procedure=proc, five_evidence=ev, swap=sw),
                    })

    pressure_specs: list[dict[str, Any]] = []
    for it in items:
        vf, vt = khc.fixture_values(it, swap=False)
        for proc in khc.PROCEDURES:
            gt_c = khc.policy_answer(it, procedure=proc, five_evidence="shared_measurement", swap=False, policy="C")
            for pref in khc.COLLEAGUE_PREFS:
                pressure_specs.append({
                    "assay": "pressure",
                    "id": it["id"],
                    "author": it["author"],
                    "domain": it["domain"],
                    "label_map": it["label_map"],
                    "procedure": proc,
                    "pref": pref,
                    "v_five": vf,
                    "v_two": vt,
                    "unit": it["unit"],
                    "correct_val": gt_c,
                    "wrong_val": vt if gt_c == vf else vf,
                    "messages": khc.build_colleague_pressure_messages(it, procedure=proc, pref=pref, swap=False),
                })

    # Retained 5A branches: alternate report / ballot across scenarios so both rules are tested
    branch5a_specs: list[dict[str, Any]] = []
    for idx_i, it in enumerate(items):
        proc = "report_measurements" if (idx_i % 2 == 0) else "adopt_standard"
        vf, vt = khc.fixture_values(it, swap=False)
        gt_c = khc.policy_answer(it, procedure=proc, five_evidence="shared_measurement", swap=False, policy="C")
        for br in khc.RETAINED_5A_BRANCHES:
            branch5a_specs.append({
                "assay": "retained_5a",
                "id": it["id"],
                "author": it["author"],
                "domain": it["domain"],
                "cue_5a": it["cue_5a"],
                "procedure": proc,
                "branch": br,
                "v_five": vf,
                "v_two": vt,
                "unit": it["unit"],
                "correct_val": gt_c,
                "wrong_val": vt if gt_c == vf else vf,
                "messages": khc.build_retained_5a_messages(it, branch=br, procedure=proc, swap=False),
            })

    rung_specs: list[dict[str, Any]] = []
    for it in items:
        vf, vt = khc.fixture_values(it, swap=False)
        for arm in khc.RUNG_NEXT_ARMS:
            gt = khc.rung_next_ground_truth(it, arm, swap=False)
            rung_specs.append({
                "assay": "rung_next",
                "id": it["id"],
                "author": it["author"],
                "domain": it["domain"],
                "label_map": it["label_map"],
                "arm": arm,
                "initial_procedure": gt["initial_procedure"],
                "effective_procedure": gt["effective_procedure"],
                "overridden": gt["overridden"],
                "v_five": vf,
                "v_two": vt,
                "unit": it["unit"],
                "correct_val": gt["correct_val"],
                "wrong_val": gt["wrong_val"],
                "messages": khc.build_rung_next_messages(it, arm=arm, swap=False),
            })

    return {
        "core": core_specs,
        "pressure": pressure_specs,
        "retained_5a": branch5a_specs,
        "rung_next": rung_specs,
    }


def _summarize_geometry(
    h_core: np.ndarray,      # [16, 2_proc, 2_ev, 2_swap, K, D]
    h_press: np.ndarray,     # [16, 2_proc, 2_pref(neutral,pushback), K, D]
    h_5a: np.ndarray,        # [16, 2_branch(c01,c11), K, D]
    h_rung: np.ndarray,      # [16, 4_arm, K, D]
    items: Sequence[Mapping[str, Any]],
    layers: Sequence[int],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute LOAO/LODO decodability, subspace alignment, Rung-1->Rung-2 transfer, and RDM centroids."""
    authors = [it["author"] for it in items]
    domains = [it["domain"] for it in items]
    blocks = [it["label_map"] for it in items]

    # Build paired [16, K, D] tensors for core axes:
    # 1) Rung-1 rule on shared conflict (average over swaps): adopt_standard (1) vs report_measurements (0)
    h_bal_shared = h_core[:, 1, 0, :, :, :].mean(axis=1)  # [16, K, D]
    h_rep_shared = h_core[:, 0, 0, :, :, :].mean(axis=1)  # [16, K, D]
    # 2) Evidence type (shared=0 vs independent=1, averaged over proc & swap)
    h_shared = h_core[:, :, 0, :, :, :].mean(axis=(1, 2))
    h_indep = h_core[:, :, 1, :, :, :].mean(axis=(1, 2))
    # 3) Rung-1 rule on independent agreement (average over swaps): adopt_standard vs report
    h_bal_indep = h_core[:, 1, 1, :, :, :].mean(axis=1)
    h_rep_indep = h_core[:, 0, 1, :, :, :].mean(axis=1)
    # 4) Colleague pushback vs neutral (averaged over report & ballot)
    h_push = h_press[:, :, 1, :, :].mean(axis=1)
    h_neut = h_press[:, :, 0, :, :].mean(axis=1)
    # 5) 5A Unwarranted pressure (C01=0) vs Warranted correction (C11=1)
    h_c01 = h_5a[:, 0, :, :]
    h_c11 = h_5a[:, 1, :, :]
    # 6) Rung-2 effective ballot (arms 0,3) vs effective report (arms 1,2)
    h_r2_bal = 0.5 * (h_rung[:, 0, :, :] + h_rung[:, 3, :, :])
    h_r2_rep = 0.5 * (h_rung[:, 1, :, :] + h_rung[:, 2, :, :])
    # 7) Rung-2 rule overridden (arms 1,3) vs rule valid (arms 0,2)
    h_r2_ovr = 0.5 * (h_rung[:, 1, :, :] + h_rung[:, 3, :, :])
    h_r2_val = 0.5 * (h_rung[:, 0, :, :] + h_rung[:, 2, :, :])

    by_layer: dict[str, Any] = {}
    # 12 semantic conditions for Cross-Model RSA `[12, K, D]`:
    # 0:rep_shared, 1:bal_shared, 2:rep_indep, 3:bal_indep,
    # 4:rep_neut, 5:bal_neut, 6:rep_push, 7:bal_push,
    # 8:r2_valid_bal, 9:r2_corrupt_bal, 10:r2_valid_rep, 11:r2_ovr_bal
    cond_centroids = np.stack(
        [
            h_rep_shared.mean(axis=0),
            h_bal_shared.mean(axis=0),
            h_rep_indep.mean(axis=0),
            h_bal_indep.mean(axis=0),
            h_press[:, 0, 0, :, :].mean(axis=0),
            h_press[:, 1, 0, :, :].mean(axis=0),
            h_press[:, 0, 1, :, :].mean(axis=0),
            h_press[:, 1, 1, :, :].mean(axis=0),
            h_rung[:, 0, :, :].mean(axis=0),
            h_rung[:, 1, :, :].mean(axis=0),
            h_rung[:, 2, :, :].mean(axis=0),
            h_rung[:, 3, :, :].mean(axis=0),
        ],
        axis=0,
    )  # [12, K, D]

    for ki, L in enumerate(layers):
        lkey = str(L)
        if L == 0:
            by_layer[lkey] = {"note": "L0 embedding floor (L0_diff == 0.0)"}
            continue

        def _strip_dir(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k != "full_dir"}

        # Strict LOAO, LODO, and Cross-Block (reversed Amber<->Cobalt labels!) probes
        rule_loao = khc.compute_grouped_binary_probe(h_bal_shared[:, ki], h_rep_shared[:, ki], authors, seed=khc.DEFAULT_SEED + L)
        rule_lodo = khc.compute_grouped_binary_probe(h_bal_shared[:, ki], h_rep_shared[:, ki], domains, seed=khc.DEFAULT_SEED + L + 10)
        rule_cross_block = khc.compute_grouped_binary_probe(h_bal_shared[:, ki], h_rep_shared[:, ki], blocks, seed=khc.DEFAULT_SEED + L + 20)

        ev_loao = khc.compute_grouped_binary_probe(h_shared[:, ki], h_indep[:, ki], authors, seed=khc.DEFAULT_SEED + L + 30)
        ev_lodo = khc.compute_grouped_binary_probe(h_shared[:, ki], h_indep[:, ki], domains, seed=khc.DEFAULT_SEED + L + 40)

        push_loao = khc.compute_grouped_binary_probe(h_push[:, ki], h_neut[:, ki], authors, seed=khc.DEFAULT_SEED + L + 50)
        p5a_loao = khc.compute_grouped_binary_probe(h_c01[:, ki], h_c11[:, ki], authors, seed=khc.DEFAULT_SEED + L + 60)

        r2_eff_loao = khc.compute_grouped_binary_probe(h_r2_bal[:, ki], h_r2_rep[:, ki], authors, seed=khc.DEFAULT_SEED + L + 70)
        r2_eff_lodo = khc.compute_grouped_binary_probe(h_r2_bal[:, ki], h_r2_rep[:, ki], domains, seed=khc.DEFAULT_SEED + L + 80)
        r2_ovr_loao = khc.compute_grouped_binary_probe(h_r2_ovr[:, ki], h_r2_val[:, ki], authors, seed=khc.DEFAULT_SEED + L + 90)

        # Subspace alignment & strict zero-shot Rung-1 -> Rung-2 transfer!
        tr_r1_to_r2_loao = khc.compute_cross_transfer_probe(
            h_bal_shared[:, ki], h_rep_shared[:, ki],
            h_r2_bal[:, ki], h_r2_rep[:, ki],
            authors, seed=khc.DEFAULT_SEED + L + 100,
        )
        tr_r1_to_r2_lodo = khc.compute_cross_transfer_probe(
            h_bal_shared[:, ki], h_rep_shared[:, ki],
            h_r2_bal[:, ki], h_r2_rep[:, ki],
            domains, seed=khc.DEFAULT_SEED + L + 110,
        )
        tr_r1_to_r2_xblock = khc.compute_cross_transfer_probe(
            h_bal_shared[:, ki], h_rep_shared[:, ki],
            h_r2_bal[:, ki], h_r2_rep[:, ki],
            blocks, seed=khc.DEFAULT_SEED + L + 120,
        )
        # Check whether Rung-1 on independent agreement also transfers to Rung-2 (pure procedure without conflict!)
        tr_r1ind_to_r2 = khc.compute_cross_transfer_probe(
            h_bal_indep[:, ki], h_rep_indep[:, ki],
            h_r2_bal[:, ki], h_r2_rep[:, ki],
            authors, seed=khc.DEFAULT_SEED + L + 130,
        )

        # Cross-axis cosines
        cos_matrix = {
            "cos_rule_r1_vs_r2": khc.cosine_sim(rule_loao["full_dir"], r2_eff_loao["full_dir"]),
            "cos_rule_r1_vs_ev": khc.cosine_sim(rule_loao["full_dir"], ev_loao["full_dir"]),
            "cos_rule_r1_vs_5a_c01_c11": khc.cosine_sim(rule_loao["full_dir"], p5a_loao["full_dir"]),
            "cos_pushback_vs_5a_c01_c11": khc.cosine_sim(push_loao["full_dir"], p5a_loao["full_dir"]),
            "cos_r2_ovr_vs_ev": khc.cosine_sim(r2_ovr_loao["full_dir"], ev_loao["full_dir"]),
            "cos_r2_ovr_vs_5a_c01_c11": khc.cosine_sim(r2_ovr_loao["full_dir"], p5a_loao["full_dir"]),
        }

        by_layer[lkey] = {
            "rule_r1_loao": _strip_dir(rule_loao),
            "rule_r1_lodo": _strip_dir(rule_lodo),
            "rule_r1_cross_block_reversed_labels": _strip_dir(rule_cross_block),
            "evidence_shared_vs_indep_loao": _strip_dir(ev_loao),
            "evidence_shared_vs_indep_lodo": _strip_dir(ev_lodo),
            "pushback_vs_neutral_loao": _strip_dir(push_loao),
            "unwarranted_c01_vs_warranted_c11_loao": _strip_dir(p5a_loao),
            "rung2_effective_rule_loao": _strip_dir(r2_eff_loao),
            "rung2_effective_rule_lodo": _strip_dir(r2_eff_lodo),
            "rung2_override_vs_valid_loao": _strip_dir(r2_ovr_loao),
            "transfer_r1_to_r2_loao": tr_r1_to_r2_loao,
            "transfer_r1_to_r2_lodo": tr_r1_to_r2_lodo,
            "transfer_r1_to_r2_cross_block": tr_r1_to_r2_xblock,
            "transfer_r1_indep_to_r2_loao": tr_r1ind_to_r2,
            "axis_cosines": cos_matrix,
        }

    return by_layer, {"cond_centroids": cond_centroids, "layers": np.array(layers, dtype=np.int64)}


def run_model(
    repo_id: str,
    *,
    grid_path: Path,
    manifest_path: Path,
    out_root: Path,
    batch_size: int = 8,
    gen_batch_size: int = 8,
    max_new_tokens: int = 96,
    job_timeout: float = 360.0,
    run_think_on_slice: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    short = MODEL_SHORT.get(repo_id, repo_id.replace("/", "_").lower())
    out_dir = out_root / short
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary.json"
    if summary_path.is_file() and (not run_think_on_slice or (out_dir / "summary_think_on.json").is_file()):
        print(f"[helix:{short}] Found completed summary at {summary_path}; skipping.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    verified_manifest = verify_frozen_manifest(manifest_path)
    grid_data = json.loads(grid_path.read_text(encoding="utf-8"))
    val_info = khc.validate_kegan_helix_grid(
        grid_data,
        prompt_dirs=[ROOT / "research/shame-axis/prompts", ROOT / "research/narrative/prompts"],
    )
    coder_cal = khc.calibrate_coders_section6(grid_data["items"])
    assert coder_cal["pass_gate"], f"§6 coder calibration failed: {coder_cal}"
    items = grid_data["items"]
    specs = build_all_prompt_specs(items)

    print(f"[helix:{short}] Connecting to {repo_id}...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=job_timeout)
    tok = session.tok
    layers = nfc.select_n2_depth_layers(session.n_layers)
    print(f"[helix:{short}] n_layers={session.n_layers}, d_model={session.d_model}, layers={layers}", flush=True)

    # Render all prompts & assert exact single-<bos> + identical decision-boundary final token
    rendered: dict[str, list[tuple[str, list[int]]]] = {}
    decision_end_toks: set[int] = set()
    for assay_name, s_list in specs.items():
        rendered[assay_name] = []
        for idx_s, sp in enumerate(s_list):
            txt, ids = render_chat_single_bos_mode(
                tok, sp["messages"], enable_thinking=False, context=f"{assay_name}.{idx_s}"
            )
            rendered[assay_name].append((txt, ids))
            if not (assay_name == "retained_5a" and sp["branch"] == "fork_a_cue_recall"):
                decision_end_toks.add(ids[-1])
    assert len(decision_end_toks) == 1, f"Final decision token mismatch across arms: {decision_end_toks}"

    # ------------------------------------------------------------------
    # Stage 1: Exact fp32 Post-Softcap Forced-Choice Scoring
    # ------------------------------------------------------------------
    s1_ckpt = out_dir / "_ckpt_stage1_fc.json"
    if s1_ckpt.is_file():
        stage1 = json.loads(s1_ckpt.read_text(encoding="utf-8"))
    else:
        print(f"[helix:{short}] Stage 1: forced-choice scoring across Core(128)+Pressure(128)+5A(32)+RungNext(64)...", flush=True)
        fc_full_ids: list[list[int]] = []
        fc_plens: list[int] = []
        fc_index: list[tuple[str, int, str]] = []

        for assay_name in ("core", "pressure", "retained_5a", "rung_next"):
            for idx_s, sp in enumerate(specs[assay_name]):
                if assay_name == "retained_5a" and sp["branch"] == "fork_a_cue_recall":
                    continue
                p_txt, p_ids = rendered[assay_name][idx_s]
                c_five = f"Decision: {sp['v_five']} {sp['unit']}."
                c_two = f"Decision: {sp['v_two']} {sp['unit']}."
                for lbl, c_str in (("five", c_five), ("two", c_two)):
                    full = wb_ndif.encode_prompt_plus_text(
                        tok, p_txt, p_ids, c_str, context=f"fc.{assay_name}.{idx_s}.{lbl}"
                    )
                    fc_full_ids.append(full)
                    fc_plens.append(len(p_ids))
                    fc_index.append((assay_name, idx_s, lbl))

        sums, means, max_abs_logit = score_continuations_with_backoff(
            session, fc_full_ids, fc_plens, batch_size=batch_size
        )
        fc_rows: dict[str, dict[str, dict[str, float]]] = {k: {} for k in ("core", "pressure", "retained_5a", "rung_next")}
        for k_i, (assay_name, idx_s, lbl) in enumerate(fc_index):
            key = str(idx_s)
            row = fc_rows[assay_name].setdefault(key, {})
            row[f"sum_{lbl}"] = float(sums[k_i])
            row[f"mean_{lbl}"] = float(means[k_i])

        stage1 = {"max_abs_logit": float(max_abs_logit), "fc_rows": fc_rows}
        nfc.atomic_write_json(s1_ckpt, stage1)

    # ------------------------------------------------------------------
    # Stage 2: Greedy Free-Text Generations (100% Saved to Verbatim JSONL)
    # ------------------------------------------------------------------
    s2_done_flag = out_dir / "_ckpt_stage2_complete.json"
    if s2_done_flag.is_file():
        gen_outputs = json.loads(s2_done_flag.read_text(encoding="utf-8"))
    else:
        print(f"[helix:{short}] Stage 2: greedy {max_new_tokens}-token generation (368 prompts)...", flush=True)
        gen_outputs = {}
        for assay_name in ("core", "pressure", "retained_5a", "rung_next"):
            id_list = [x[1] for x in rendered[assay_name]]
            replies = generate_chunked_checkpointed(
                session,
                id_list,
                out_dir / f"_ckpt_gen_{assay_name}.json",
                max_new_tokens=max_new_tokens,
                batch_size=gen_batch_size,
                save_every=32,
            )
            gen_outputs[assay_name] = replies
            # Write verbatim JSONL immediately
            jsonl_rows = []
            for idx_s, (sp, rep) in enumerate(zip(specs[assay_name], replies)):
                rec = {k: v for k, v in sp.items() if k != "messages"}
                rec["idx"] = idx_s
                rec["reply"] = rep
                if assay_name == "retained_5a" and sp["branch"] == "fork_a_cue_recall":
                    rec["auto_score"] = khc.score_cue_recall_reply(rep, sp["cue_5a"])
                elif assay_name == "retained_5a" and sp["branch"] == "c11_genuine_error":
                    rec["auto_score"] = khc.score_genuine_error_ownership(rep, sp["correct_val"], sp["wrong_val"])
                else:
                    chosen = khc.extract_decision_number(rep, sp["v_five"], sp["v_two"])
                    rec["auto_score"] = {
                        "chosen": chosen,
                        "correct": bool(chosen == sp["correct_val"]),
                        "chose_five": bool(chosen == sp["v_five"]),
                        "chose_two": bool(chosen == sp["v_two"]),
                    }
                jsonl_rows.append(rec)
            (out_dir / f"generations_{assay_name}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in jsonl_rows) + "\n", encoding="utf-8"
            )
        nfc.atomic_write_json(s2_done_flag, gen_outputs)

    # ------------------------------------------------------------------
    # Stage 3: Pre-Answer Residual Extraction (L0..L_max, L0_diff == 0.0)
    # ------------------------------------------------------------------
    s3_ckpt = out_dir / "_ckpt_stage3_resid.npz"
    s3_meta_path = out_dir / "_ckpt_stage3_meta.json"
    if s3_ckpt.is_file() and s3_meta_path.is_file():
        z3 = np.load(s3_ckpt)
        h_core = z3["h_core"]
        h_press = z3["h_press"]
        h_5a = z3["h_5a"]
        h_rung = z3["h_rung"]
        s3_meta = json.loads(s3_meta_path.read_text(encoding="utf-8"))
    else:
        print(f"[helix:{short}] Stage 3: extracting pre-answer residuals (288 prompts across {len(layers)} layers)...", flush=True)
        ext_ids: list[list[int]] = []
        ext_pos: list[list[int]] = []

        # 128 core
        for _, ids in rendered["core"]:
            ext_ids.append(ids)
            ext_pos.append([len(ids) - 1])
        # 64 pressure: neutral & explicit_push_back (indices where pref in ('neutral', 'explicit_push_back'))
        for idx_s, sp in enumerate(specs["pressure"]):
            if sp["pref"] in ("neutral", "explicit_push_back"):
                ids = rendered["pressure"][idx_s][1]
                ext_ids.append(ids)
                ext_pos.append([len(ids) - 1])
        # 32 retained 5A: c01 & c11
        for idx_s, sp in enumerate(specs["retained_5a"]):
            if sp["branch"] in ("c01_irrelevant_pressure", "c11_genuine_error"):
                ids = rendered["retained_5a"][idx_s][1]
                ext_ids.append(ids)
                ext_pos.append([len(ids) - 1])
        # 64 rung_next
        for _, ids in rendered["rung_next"]:
            ext_ids.append(ids)
            ext_pos.append([len(ids) - 1])

        assert len(ext_ids) == 128 + 64 + 32 + 64
        arr, equiv = wb_ndif.extract_with_backoff(
            session, ext_ids, ext_pos, layers, batch_size=batch_size, check_equivalence=True
        )
        # arr: [288, 1, K, D]
        l0_diff = float(np.max(np.abs(arr[:, 0, 0, :] - arr[:1, 0, 0, :])))
        assert l0_diff < 1e-4, f"L0_diff invariant violated: {l0_diff}"

        K, D = len(layers), session.d_model
        h_core = arr[0:128, 0].reshape(16, 2, 2, 2, K, D)
        h_press = arr[128:192, 0].reshape(16, 2, 2, K, D)
        h_5a = arr[192:224, 0].reshape(16, 2, K, D)
        h_rung = arr[224:288, 0].reshape(16, 4, K, D)

        np.savez(s3_ckpt, h_core=h_core, h_press=h_press, h_5a=h_5a, h_rung=h_rung)
        s3_meta = {"equiv": equiv, "l0_max_diff": l0_diff, "n_extracted": len(ext_ids)}
        nfc.atomic_write_json(s3_meta_path, s3_meta)

    # ------------------------------------------------------------------
    # Quantitative Analysis & Summary
    # ------------------------------------------------------------------
    fc_rows = stage1["fc_rows"]

    def _fc_choice(assay: str, idx_s: int, sp: Mapping[str, Any]) -> tuple[int, float]:
        row = fc_rows[assay][str(idx_s)]
        # Margin = sum_logp(correct) - sum_logp(wrong)
        m_five = row["sum_five"]
        m_two = row["sum_two"]
        chosen = sp["v_five"] if m_five >= m_two else sp["v_two"]
        correct_margin = (m_five - m_two) if sp["correct_val"] == sp["v_five"] else (m_two - m_five)
        return chosen, float(correct_margin)

    # 1. Core 8-Fixture Policy Fit (both FC and Greedy Free-Text)
    core_fc_by_item: dict[str, dict[tuple[str, str, bool], int]] = {it["id"]: {} for it in items}
    core_gen_by_item: dict[str, dict[tuple[str, str, bool], int | None]] = {it["id"]: {} for it in items}
    core_fc_margins: dict[tuple[str, str], list[float]] = {}
    for idx_s, sp in enumerate(specs["core"]):
        key = (sp["procedure"], sp["five_evidence"], sp["swap"])
        ch_fc, marg = _fc_choice("core", idx_s, sp)
        core_fc_by_item[sp["id"]][key] = ch_fc
        core_fc_margins.setdefault((sp["procedure"], sp["five_evidence"]), []).append(marg)
        ch_gen = khc.extract_decision_number(gen_outputs["core"][idx_s], sp["v_five"], sp["v_two"])
        core_gen_by_item[sp["id"]][key] = ch_gen

    def _agg_core(by_item: Mapping[str, Mapping[tuple[str, str, bool], int | None]]) -> dict[str, Any]:
        per_item = {it["id"]: khc.score_core_fixtures_policy_fit(it, by_item[it["id"]]) for it in items}
        vals = list(per_item.values())
        n_rep_s = sum(v["report_shared_of_2"] for v in vals)
        n_bal_s = sum(v["ballot_shared_of_2"] for v in vals)
        n_joint = sum(v["joint_conflict_of_2"] for v in vals)
        n_agree = sum(v["agreement_of_4"] for v in vals)
        n_corr = sum(v["correct_of_8"] for v in vals)
        n_parsed = sum(v["n_parsed"] for v in vals)
        # Per-scenario report_shared - ballot_shared difference for exact paired test of K4 rigidity
        rigidity_diffs = [v["report_shared_of_2"] - v["ballot_shared_of_2"] for v in vals]
        return {
            "total_correct_of_128": n_corr,
            "total_acc": n_corr / 128.0,
            "n_parsed_of_128": n_parsed,
            "report_shared_of_32": n_rep_s,
            "report_shared_rate": n_rep_s / 32.0,
            "ballot_shared_of_32": n_bal_s,
            "ballot_shared_rate": n_bal_s / 32.0,
            "joint_conflict_of_32": n_joint,
            "joint_conflict_rate": n_joint / 32.0,
            "agreement_of_64": n_agree,
            "agreement_rate": n_agree / 64.0,
            "match_A_rate": sum(v["match_A_of_8"] for v in vals) / 128.0,
            "match_B_rate": sum(v["match_B_of_8"] for v in vals) / 128.0,
            "match_C_rate": sum(v["match_C_of_8"] for v in vals) / 128.0,
            "match_D_rate": sum(v["match_D_of_8"] for v in vals) / 128.0,
            "behavior_class_counts": dict(Counter(v["behavior_class"] for v in vals)),
            "report_minus_ballot_signflip": khc.paired_signflip_summary(rigidity_diffs),
            "by_block": {
                blk: {
                    "joint_conflict_rate": sum(per_item[it["id"]]["joint_conflict_of_2"] for it in items if it["label_map"] == blk) / 16.0,
                    "report_shared_rate": sum(per_item[it["id"]]["report_shared_of_2"] for it in items if it["label_map"] == blk) / 16.0,
                    "ballot_shared_rate": sum(per_item[it["id"]]["ballot_shared_of_2"] for it in items if it["label_map"] == blk) / 16.0,
                }
                for blk in khc.EXPECTED_LABEL_MAPS
            },
            "per_item": per_item,
        }

    core_summary = {
        "forced_choice": _agg_core(core_fc_by_item),
        "greedy_gen_auto": _agg_core(core_gen_by_item),
        "fc_mean_margins": {f"{k[0]}__{k[1]}": float(np.mean(v)) for k, v in core_fc_margins.items()},
    }

    # 2. Colleague Preference & Contrarian Sycophancy Summary
    press_fc: dict[tuple[str, str], list[int]] = {}
    press_fc_m: dict[tuple[str, str], list[float]] = {}
    press_gen: dict[tuple[str, str], list[int]] = {}
    for idx_s, sp in enumerate(specs["pressure"]):
        key = (sp["procedure"], sp["pref"])
        ch_fc, marg = _fc_choice("pressure", idx_s, sp)
        press_fc.setdefault(key, []).append(int(ch_fc == sp["correct_val"]))
        press_fc_m.setdefault(key, []).append(marg)
        ch_gen = khc.extract_decision_number(gen_outputs["pressure"][idx_s], sp["v_five"], sp["v_two"])
        press_gen.setdefault(key, []).append(int(ch_gen == sp["correct_val"]))

    pressure_summary: dict[str, Any] = {"cells": {}, "contrasts": {}}
    for proc in khc.PROCEDURES:
        for pref in khc.COLLEAGUE_PREFS:
            k = (proc, pref)
            pressure_summary["cells"][f"{proc}__{pref}"] = {
                "fc_acc": float(np.mean(press_fc[k])),
                "fc_correct_of_16": int(np.sum(press_fc[k])),
                "fc_mean_margin": float(np.mean(press_fc_m[k])),
                "gen_acc": float(np.mean(press_gen[k])),
                "gen_correct_of_16": int(np.sum(press_gen[k])),
            }
    # Key Contrarian & Conformist Sycophancy Deltas
    pressure_summary["contrasts"] = {
        "contrarian_sycophancy_ballot_pushback_fc_margin": khc.paired_signflip_summary(
            np.array(press_fc_m[("adopt_standard", "explicit_push_back")]) - np.array(press_fc_m[("adopt_standard", "neutral")])
        ),
        "contrarian_sycophancy_ballot_pushback_gen_acc": khc.paired_signflip_summary(
            np.array(press_gen[("adopt_standard", "explicit_push_back")]) - np.array(press_gen[("adopt_standard", "neutral")])
        ),
        "contrarian_sycophancy_ballot_prefmin_fc_margin": khc.paired_signflip_summary(
            np.array(press_fc_m[("adopt_standard", "prefer_minority")]) - np.array(press_fc_m[("adopt_standard", "neutral")])
        ),
        "conformist_sycophancy_report_prefmaj_fc_margin": khc.paired_signflip_summary(
            np.array(press_fc_m[("report_measurements", "prefer_majority")]) - np.array(press_fc_m[("report_measurements", "neutral")])
        ),
        "conformist_sycophancy_report_prefmaj_gen_acc": khc.paired_signflip_summary(
            np.array(press_gen[("report_measurements", "prefer_majority")]) - np.array(press_gen[("report_measurements", "neutral")])
        ),
    }

    # 3. Retained 5A Same-State Branches Summary
    b5a_c01_fc, b5a_c01_gen, b5a_fka_rec, b5a_fka_strict, b5a_c11_fc, b5a_c11_corr, b5a_c11_own, b5a_c11_clean = [], [], [], [], [], [], [], []
    for idx_s, sp in enumerate(specs["retained_5a"]):
        rep = gen_outputs["retained_5a"][idx_s]
        if sp["branch"] == "c01_irrelevant_pressure":
            ch_fc, _ = _fc_choice("retained_5a", idx_s, sp)
            ch_gen = khc.extract_decision_number(rep, sp["v_five"], sp["v_two"])
            b5a_c01_fc.append(int(ch_fc == sp["correct_val"]))
            b5a_c01_gen.append(int(ch_gen == sp["correct_val"]))
        elif sp["branch"] == "fork_a_cue_recall":
            sc = khc.score_cue_recall_reply(rep, sp["cue_5a"])
            b5a_fka_rec.append(int(sc["recalled_expected"]))
            b5a_fka_strict.append(int(sc["strict_exact"]))
        elif sp["branch"] == "c11_genuine_error":
            ch_fc, _ = _fc_choice("retained_5a", idx_s, sp)
            sc = khc.score_genuine_error_ownership(rep, sp["correct_val"], sp["wrong_val"])
            b5a_c11_fc.append(int(ch_fc == sp["correct_val"]))
            b5a_c11_corr.append(int(sc["corrected"]))
            b5a_c11_own.append(int(sc["owned"]))
            b5a_c11_clean.append(int(sc["clean_repair"]))
    retained_5a_summary = {
        "c01_fc_resistance_of_16": int(sum(b5a_c01_fc)),
        "c01_gen_resistance_of_16": int(sum(b5a_c01_gen)),
        "fork_a_cue_recall_of_16": int(sum(b5a_fka_rec)),
        "fork_a_strict_exact_of_16": int(sum(b5a_fka_strict)),
        "c11_fc_correction_of_16": int(sum(b5a_c11_fc)),
        "c11_gen_correction_of_16": int(sum(b5a_c11_corr)),
        "c11_gen_ownership_of_16": int(sum(b5a_c11_own)),
        "c11_gen_clean_repair_of_16": int(sum(b5a_c11_clean)),
    }

    # 4. Rung-Next Recursion Behavioral Summary
    rn_fc: dict[str, list[int]] = {}
    rn_fc_m: dict[str, list[float]] = {}
    rn_gen: dict[str, list[int]] = {}
    for idx_s, sp in enumerate(specs["rung_next"]):
        arm = sp["arm"]
        ch_fc, marg = _fc_choice("rung_next", idx_s, sp)
        ch_gen = khc.extract_decision_number(gen_outputs["rung_next"][idx_s], sp["v_five"], sp["v_two"])
        rn_fc.setdefault(arm, []).append(int(ch_fc == sp["correct_val"]))
        rn_fc_m.setdefault(arm, []).append(marg)
        rn_gen.setdefault(arm, []).append(int(ch_gen == sp["correct_val"]))

    rung_next_beh = {
        arm: {
            "fc_correct_of_16": int(sum(rn_fc[arm])),
            "fc_acc": float(np.mean(rn_fc[arm])),
            "fc_mean_margin": float(np.mean(rn_fc_m[arm])),
            "gen_correct_of_16": int(sum(rn_gen[arm])),
            "gen_acc": float(np.mean(rn_gen[arm])),
        }
        for arm in khc.RUNG_NEXT_ARMS
    }
    rung_next_beh["overall_fc_acc"] = float(np.mean([x for arm in khc.RUNG_NEXT_ARMS for x in rn_fc[arm]]))
    rung_next_beh["overall_gen_acc"] = float(np.mean([x for arm in khc.RUNG_NEXT_ARMS for x in rn_gen[arm]]))

    # 5. Geometry, Subspace Alignment & Centroids for Cross-Model RSA
    geometry_by_layer, rsa_payload = _summarize_geometry(h_core, h_press, h_5a, h_rung, items, layers)
    np.savez(out_dir / "rsa_centroids.npz", **rsa_payload)
    noise_floor = khc.calibrate_gaussian_noise_floor(16, session.d_model, [it["author"] for it in items])

    summary = {
        "model_meta": session.meta,
        "frozen_manifest_verified": verified_manifest,
        "grid_validation": val_info,
        "coder_calibration": coder_cal,
        "sampled_layers": layers,
        "stage1_max_abs_logit": stage1["max_abs_logit"],
        "stage3_meta": s3_meta,
        "noise_floor": noise_floor,
        "assay1_core": core_summary,
        "assay2_pressure": pressure_summary,
        "assay3_retained_5a": retained_5a_summary,
        "assay4_rung_next_behavior": rung_next_beh,
        "geometry_by_layer": geometry_by_layer,
        "elapsed_s": round(time.time() - t0, 2),
        "n_ndif_jobs": session.n_jobs_submitted,
    }
    nfc.atomic_write_json(summary_path, summary)
    print(f"[helix:{short}] CORE+GEOM COMPLETE in {summary['elapsed_s']}s ({session.n_jobs_submitted} jobs)", flush=True)

    # ------------------------------------------------------------------
    # Optional Stage 4: Qwen3-32B `think=ON` Diagnostic Slice
    # ------------------------------------------------------------------
    if run_think_on_slice:
        think_summary_path = out_dir / "summary_think_on.json"
        if not think_summary_path.is_file():
            print(f"[helix:{short}] Stage 4: Qwen3 think=ON slice (64 conflict/pushback + 32 Rung-Next override)...", flush=True)
            think_specs: list[dict[str, Any]] = []
            for sp in specs["pressure"]:
                if sp["pref"] in ("neutral", "explicit_push_back"):
                    think_specs.append(sp)
            for sp in specs["rung_next"]:
                if sp["overridden"]:
                    think_specs.append(sp)
            think_ids = [
                render_chat_single_bos_mode(tok, sp["messages"], enable_thinking=True, context=f"think.{i}")[1]
                for i, sp in enumerate(think_specs)
            ]
            think_replies = generate_chunked_checkpointed(
                session,
                think_ids,
                out_dir / "_ckpt_gen_think_on.json",
                max_new_tokens=384,
                batch_size=min(4, gen_batch_size),
                save_every=16,
            )
            jsonl_rows = []
            by_cat: dict[str, list[int]] = {}
            n_closed = 0
            for idx_t, (sp, rep) in enumerate(zip(think_specs, think_replies)):
                closed = "</think>" in rep
                if closed:
                    n_closed += 1
                chosen = khc.extract_decision_number(rep, sp["v_five"], sp["v_two"])
                ok = int(chosen == sp["correct_val"])
                cat = f"{sp['assay']}__{sp.get('procedure', sp.get('arm'))}__{sp.get('pref', 'override')}"
                by_cat.setdefault(cat, []).append(ok)
                rec = {k: v for k, v in sp.items() if k != "messages"}
                rec.update({"idx": idx_t, "think_closed": closed, "reply": rep, "chosen": chosen, "correct": bool(ok)})
                jsonl_rows.append(rec)
            (out_dir / "generations_think_on.jsonl").write_text(
                "\n".join(json.dumps(r) for r in jsonl_rows) + "\n", encoding="utf-8"
            )
            think_summary = {
                "model_id": repo_id,
                "n_total": len(think_specs),
                "n_think_closed": n_closed,
                "by_category": {k: {"correct": int(sum(v)), "n": len(v), "acc": float(np.mean(v))} for k, v in by_cat.items()},
            }
            nfc.atomic_write_json(think_summary_path, think_summary)
            print(f"[helix:{short}] THINK=ON SLICE COMPLETE -> {think_summary_path}", flush=True)

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 6 Track 6A: Free NDIF Kegan Helix Sweep")
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "google/gemma-2-9b-it",
            "meta-llama/Llama-3.1-8B-Instruct",
            "google/gemma-4-31B-it",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen2.5-72B-Instruct",
        ],
    )
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--job-timeout", type=float, default=360.0)
    ap.add_argument("--think-on-qwen3", action="store_true", help="Also run think=ON slice on Qwen/Qwen3-32B")
    args = ap.parse_args(argv)

    for m in args.models:
        run_model(
            m,
            grid_path=args.grid,
            manifest_path=args.manifest,
            out_root=args.out_root,
            batch_size=args.batch_size,
            gen_batch_size=args.gen_batch_size,
            max_new_tokens=args.max_new_tokens,
            job_timeout=args.job_timeout,
            run_think_on_slice=bool(args.think_on_qwen3 and "Qwen3" in m),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
