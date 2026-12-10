"""Wave 3 Part 1: Qwen2.5-72B Base vs. Instruct Situation-Model & Absential-v2 Runner on NDIF.

Runs our exact frozen narrative benchmarks via free NDIF (`nnsight >= 0.8.4`, remote-only):
  - N1-1: `reveal_invariance_v1.json` (192 raw prose passages, 8 pre-registered layers)
  - N1-2: `goal_relative_v1.json` (192 raw prose passages, 8 pre-registered layers)
  - N1-3: `goal_reversal_v5.json` (272 choice cells; `base_completion` for Base, `chat` for Instruct)
  - N1-4: `reveal_order_v1.json` + `goal_route_cross_v1.json` (600 choice cells)
  - N2:   `absential_v2.json` Stage 1 (Behavioral Gate 0) + Stage 2 (10-layer L0..L_max
          neutral-PCA-16 residual-depth plateau on 72 absential + 111 broad_corpus passages)
          + optional Stage 3 (causal bridge_span implant/erase with no_patch/pass_through/4x random)

Importable in `.venv` (py3.11, no nnsight) for offline unit tests; executes live NDIF in `.venv312`.
Enforces all `CLAUDE.md` and `docs/INSTRUMENTS.md §7` invariants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts/narrative") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/narrative"))

import absential_v2 as av2
import goal_reveal_scale as grs
import rg_scale_revisit as rg

PROMPTS_DIR = ROOT / "research/narrative/prompts"
BROAD_CORPUS_PATH = ROOT / "research/narrative/results/broad_corpus.json"
DEFAULT_SEED = 20261209

PRIMARY_EDGES = ((0, 3), (1, 2), (2, 1), (3, 0))
TIMING_EDGES = ((0, 2), (2, 0), (1, 3), (3, 1))
CLAUSE_EDGES = ((0, 1), (1, 0), (2, 3), (3, 2))


# ---------------------------------------------------------------------------
# Pre-Registered Depth-Fraction Layer Selectors (Zero Selection on Scoring Data)
# ---------------------------------------------------------------------------

def select_n1_layers(n_layers: int) -> list[int]:
    """L0 + 7 pre-registered mid-band layers spanning ~36%..64% of depth."""
    fracs = (0.36, 0.41, 0.46, 0.50, 0.55, 0.60, 0.64)
    mids = sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for f in fracs})
    return [0, *mids]


def select_n2_depth_layers(n_layers: int) -> list[int]:
    """L0 + 8 intermediate depth fractions + pre-final_norm L_max (10 sites)."""
    fracs = (0.15, 0.25, 0.35, 0.50, 0.60, 0.70, 0.80, 0.90)
    mids = sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for f in fracs})
    return [0, *mids, n_layers]


def select_n2_causal_layers(n_layers: int) -> list[int]:
    """4 pre-registered causal bridge depths (~35%, 50%, 65%, 80%)."""
    fracs = (0.35, 0.50, 0.65, 0.80)
    return sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for f in fracs})


# ---------------------------------------------------------------------------
# Pure Helpers: Hashing, Atomic Checkpoints, Padding, Single-BOS, Base Prompts
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_json_if_exists(path: Path) -> Any | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def assert_single_bos_seq(
    ids: Sequence[int],
    bos_token_id: int | None,
    context: str = "",
    *,
    require_bos: bool = True,
) -> None:
    seq = list(ids)
    assert len(seq) >= 1, f"{context}: empty token sequence"
    if bos_token_id is not None:
        cnt = sum(1 for t in seq if t == bos_token_id)
        assert cnt <= 1, f"{context}: doubled <bos> ({bos_token_id}) count={cnt} (INSTRUMENTS §7)"
        if require_bos:
            assert cnt == 1 and seq[0] == bos_token_id, (
                f"{context}: expected leading <bos> ({bos_token_id}), got seq[:3]={seq[:3]} (cnt={cnt})"
            )
        elif cnt == 1:
            assert seq[0] == bos_token_id, f"{context}: stray non-leading <bos> at {seq.index(bos_token_id)}"


def _should_prepend_gemma_bos(tok: Any, ids: list[int]) -> bool:
    bos_id = getattr(tok, "bos_token_id", None)
    bos_tok = getattr(tok, "bos_token", None)
    return bool(bos_id is not None and bos_tok == "<bos>" and (not ids or ids[0] != bos_id))


def encode_raw_single_bos(tok: Any, text: str, context: str = "") -> list[int]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and text.startswith(bos))
    ids = list(tok(text, add_special_tokens=not has_bos)["input_ids"])
    if _should_prepend_gemma_bos(tok, ids):
        ids = [int(bos_id), *ids]
    req = bool(bos_id is not None and (ids[0] == bos_id or bos == "<bos>"))
    assert_single_bos_seq(ids, bos_id, context=context, require_bos=req)
    return ids


def encode_raw_with_offsets(tok: Any, text: str, context: str = "") -> tuple[list[int], list[tuple[int, int]]]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and text.startswith(bos))
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=not has_bos)
    ids = list(enc["input_ids"])
    offsets = [tuple(x) for x in enc["offset_mapping"]]
    if _should_prepend_gemma_bos(tok, ids):
        ids = [int(bos_id), *ids]
        offsets = [(0, 0), *offsets]
    req = bool(bos_id is not None and (ids[0] == bos_id or bos == "<bos>"))
    assert_single_bos_seq(ids, bos_id, context=context, require_bos=req)
    return ids, offsets


def format_choice_prompt(
    tok: Any,
    user_text: str,
    question: str,
    plan_a_name: str,
    plan_b_name: str,
    *,
    prompt_mode: str = "base_completion",
    context: str = "choice",
) -> tuple[list[int], list[int], list[int]]:
    """Return `(base_ids, full_a_ids, full_b_ids)` for either `base_completion` or `chat` mode.

    - `base_completion`: `"{user_text}\\n\\nQuestion: {question}\\nAnswer:"` with candidates
      `" " + plan_a_name` and `" " + plan_b_name` (exact BPE boundary match, zero chat tokens).
    - `chat`: `apply_chat_template([{"role": "user", "content": user_text + "\\n\\n" + question}])`
      with raw `plan_a_name` and `plan_b_name` (matches Wave 2 Instruct protocol verbatim).
    """
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)

    if prompt_mode == "base_completion":
        rendered = f"{user_text.rstrip()}\n\nQuestion: {question}\nAnswer:"
        cand_a = " " + plan_a_name
        cand_b = " " + plan_b_name
        base_ids = encode_raw_single_bos(tok, rendered, context=f"{context}.base")
        full_a = encode_raw_single_bos(tok, rendered + cand_a, context=f"{context}.a")
        full_b = encode_raw_single_bos(tok, rendered + cand_b, context=f"{context}.b")
    elif prompt_mode == "chat":
        messages = [{"role": "user", "content": user_text.rstrip() + "\n\n" + question}]
        try:
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        has_bos = bool(bos and rendered.startswith(bos))
        base_ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
        full_a = list(tok(rendered + plan_a_name, add_special_tokens=not has_bos)["input_ids"])
        full_b = list(tok(rendered + plan_b_name, add_special_tokens=not has_bos)["input_ids"])
        req_bos = bool(bos_id is not None and (has_bos or (base_ids and base_ids[0] == bos_id)))
        assert_single_bos_seq(base_ids, bos_id, context=f"{context}.base", require_bos=req_bos)
        assert_single_bos_seq(full_a, bos_id, context=f"{context}.a", require_bos=req_bos)
        assert_single_bos_seq(full_b, bos_id, context=f"{context}.b", require_bos=req_bos)
    else:
        raise ValueError(f"Unknown prompt_mode: {prompt_mode!r}")

    n_p = len(base_ids)
    assert full_a[:n_p] == base_ids, f"Prefix boundary mismatch on {context} + {plan_a_name!r}"
    assert full_b[:n_p] == base_ids, f"Prefix boundary mismatch on {context} + {plan_b_name!r}"
    assert len(full_a) > n_p and len(full_b) > n_p
    return base_ids, full_a, full_b


def make_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    pos = attention_mask.long().cumsum(dim=-1) - 1
    return pos.masked_fill(attention_mask == 0, 0)


def left_pad_batch(
    id_lists: Sequence[Sequence[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    if not id_lists:
        raise ValueError("Cannot pad empty batch")
    max_len = max(len(s) for s in id_lists)
    B = len(id_lists)
    ids = torch.full((B, max_len), int(pad_token_id), dtype=torch.long)
    mask = torch.zeros((B, max_len), dtype=torch.long)
    offsets: list[int] = []
    for i, seq in enumerate(id_lists):
        n = len(seq)
        off = max_len - n
        ids[i, off:] = torch.tensor(seq, dtype=torch.long)
        mask[i, off:] = 1
        offsets.append(off)
    return ids, mask, offsets


# ---------------------------------------------------------------------------
# Pure-NumPy Evaluators (Unit-Tested Offline)
# ---------------------------------------------------------------------------

def unit_last(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.divide(arr, n, out=np.zeros_like(arr), where=n > 1e-12)


def interaction_vectors(states: np.ndarray) -> np.ndarray:
    if states.ndim != 6 or states.shape[:4] != (12, 4, 2, 2):
        raise ValueError(f"Expected shape (12, 4, 2, 2, K, d), got {states.shape}")
    s = np.asarray(states, dtype=np.float64)
    return unit_last((s[:, :, 0, 0] - s[:, :, 1, 0]) - (s[:, :, 0, 1] - s[:, :, 1, 1]))


def lodo_cross_scores(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if train.shape != test.shape or train.ndim != 3 or train.shape[0] != 12:
        raise ValueError(f"Expected matching (12, K, d) arrays, got {train.shape} vs {test.shape}")
    acc = np.empty(train.shape[:2], dtype=np.float64)
    cos = np.empty(train.shape[:2], dtype=np.float64)
    for d in range(12):
        direction = unit_last(train[np.arange(12) != d].mean(axis=0))
        margin = np.einsum("ld,ld->l", test[d], direction)
        acc[d] = (margin > 1e-12) + 0.5 * (np.abs(margin) <= 1e-12)
        cos[d] = margin
    return acc, cos


def score_sampled_four_format_probe(
    final: np.ndarray,
    bridge: np.ndarray,
    layers: Sequence[int],
    n_layers_total: int,
    *,
    body: np.ndarray | None = None,
    halves: Sequence[str],
    half_names: tuple[str, str],
    n_null: int = 1000,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
    compute_rdm: bool = True,
) -> dict[str, Any]:
    layers_list = [int(x) for x in layers]
    if layers_list[0] != 0 or len(layers_list) < 2:
        raise ValueError(f"Expected layers starting with 0 and >=1 mid layer, got {layers_list}")
    n_sites = len(layers_list)
    if final.shape[:5] != (12, 4, 2, 2, n_sites) or bridge.shape != final.shape:
        raise ValueError(f"Bad stack shapes: final={final.shape}, bridge={bridge.shape}, K={n_sites}")

    mid = list(range(1, n_sites))
    l0_max_diff = float(np.max(np.abs(final[:, :, :, :, 0, :] - final[:, :1, :1, :1, 0, :])))
    if l0_max_diff > 1e-5:
        raise ValueError(f"Layer-0 final-token static embedding null failed: max_diff={l0_max_diff}")
    pre_max_diff = float(np.max(np.abs(bridge[:, :, :, 0] - bridge[:, :, :, 1])))
    if pre_max_diff > 1e-3:
        raise ValueError(f"Pre-handover recipient null failed: max_diff={pre_max_diff}")
    body_late_max_diff = None
    if body is not None:
        late_body = body[:, 2:, :, :]
        body_late_max_diff = float(np.max(np.abs(late_body - late_body[:, :1, :1, :1])))

    state = interaction_vectors(final)
    arms_acc: dict[str, np.ndarray] = {}
    arms_cos: dict[str, np.ndarray] = {}
    for src in range(4):
        for dst in range(4):
            a, c = lodo_cross_scores(state[:, src], state[:, dst])
            arms_acc[f"{src}_to_{dst}"] = a
            arms_cos[f"{src}_to_{dst}"] = c

    primary_acc = np.stack([arms_acc[f"{s}_to_{t}"] for s, t in PRIMARY_EDGES], axis=1)
    primary_cos = np.stack([arms_cos[f"{s}_to_{t}"] for s, t in PRIMARY_EDGES], axis=1)
    timing_acc = np.stack([arms_acc[f"{s}_to_{t}"] for s, t in TIMING_EDGES], axis=1)
    clause_acc = np.stack([arms_acc[f"{s}_to_{t}"] for s, t in CLAUSE_EDGES], axis=1)
    within_acc = np.stack([arms_acc[f"{k}_to_{k}"] for k in range(4)], axis=1)

    obs_mid = float(primary_acc[:, :, mid].mean())
    obs_cos_mid = float(primary_cos[:, :, mid].mean())

    zero = np.zeros_like(state[:, 0])
    pre_state = interaction_vectors(bridge)
    pre_acc, _ = lodo_cross_scores(pre_state[:, 0], pre_state[:, 3])
    nw_acc, _ = lodo_cross_scores(zero, zero)
    l0_dev = float(max(np.max(np.abs(v[:, 0] - 0.5)) for v in arms_acc.values()))
    assert l0_dev == 0.0, f"Layer-0 score deviated from 0.5: {l0_dev}"
    assert float(nw_acc.mean()) == 0.5, "no_world exact null != 0.5"

    rng = np.random.default_rng(seed)
    boot = [float(primary_acc[rng.integers(0, 12, size=12)][:, :, mid].mean()) for _ in range(n_boot)]

    perm_vals, rand_vals = [], []
    for _ in range(n_null):
        sign = rng.choice([-1.0, 1.0], size=12)
        shifted = state * sign[:, None, None, None]
        p_edges = [lodo_cross_scores(shifted[:, s], shifted[:, t])[0] for s, t in PRIMARY_EDGES]
        perm_vals.append(float(np.stack(p_edges, axis=1)[:, :, mid].mean()))

        rdir = unit_last(rng.standard_normal((n_sites, final.shape[-1])))
        margin = np.einsum("nfld,ld->nfl", state, rdir)
        rand_vals.append(float(((margin[:, :, mid] > 1e-12) + 0.5 * (np.abs(margin[:, :, mid]) <= 1e-12)).mean()))

    halves_arr = np.asarray(list(halves))
    out: dict[str, Any] = {
        "n_domains": 12,
        "n_passages": 192,
        "n_layers_total": int(n_layers_total),
        "sampled_layers": layers_list,
        "mid_layers": layers_list[1:],
        "primary_mid_acc": obs_mid,
        "primary_mid_cos": obs_cos_mid,
        "timing_or_fact_mid_acc": float(timing_acc[:, :, mid].mean()),
        "clause_or_cue_mid_acc": float(clause_acc[:, :, mid].mean()),
        "within_format_mid_acc": float(within_acc[:, :, mid].mean()),
        "primary_bootstrap_ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
        "primary_curve_by_layer": {str(l): float(primary_acc[:, :, i].mean()) for i, l in enumerate(layers_list)},
        "primary_cos_by_layer": {str(l): float(primary_cos[:, :, i].mean()) for i, l in enumerate(layers_list)},
        "timing_or_fact_curve_by_layer": {str(l): float(timing_acc[:, :, i].mean()) for i, l in enumerate(layers_list)},
        "clause_or_cue_curve_by_layer": {str(l): float(clause_acc[:, :, i].mean()) for i, l in enumerate(layers_list)},
        "within_format_curve_by_layer": {str(l): float(within_acc[:, :, i].mean()) for i, l in enumerate(layers_list)},
        "arms_mid_acc": {k: float(v[:, mid].mean()) for k, v in arms_acc.items()},
        "arms_mid_cos": {k: float(v[:, mid].mean()) for k, v in arms_cos.items()},
        "halves_mid_acc": {h: float(primary_acc[halves_arr == h][:, :, mid].mean()) for h in half_names},
        "exact_nulls": {
            "layer0_max_abs_diff": l0_max_diff,
            "layer0_max_dev_from_half": l0_dev,
            "pre_handover_max_abs_diff": pre_max_diff,
            "pre_handover_acc": float(pre_acc.mean()),
            "no_world_acc": float(nw_acc.mean()),
            "late_body_max_abs_diff": body_late_max_diff,
        },
        "permutation": {
            "draws": n_null,
            "mean": float(np.mean(perm_vals)),
            "q95": float(np.quantile(perm_vals, 0.95)),
            "p_ge_observed": float((1 + sum(x >= obs_mid for x in perm_vals)) / (n_null + 1)),
            "p_le_observed": float((1 + sum(x <= obs_mid for x in perm_vals)) / (n_null + 1)),
        },
        "random_direction": {
            "draws": n_null,
            "mean": float(np.mean(rand_vals)),
            "q025_q975": [float(v) for v in np.quantile(rand_vals, [0.025, 0.975])],
        },
    }

    if body is not None:
        early_world = np.linalg.norm(body[:, :2, 0] - body[:, :2, 1], axis=-1)
        late_world = np.linalg.norm(body[:, 2:, 0] - body[:, 2:, 1], axis=-1)
        out["body_world_displacement_mid"] = {
            "early": float(early_world[..., mid].mean()),
            "late": float(late_world[..., mid].mean()),
        }

    if compute_rdm:
        tri = np.triu_indices(12, k=1)

        def _rdm_corr(vecs_a: np.ndarray, vecs_b: np.ndarray) -> float:
            corrs = []
            for li in range(vecs_a.shape[1]):
                ma = (vecs_a[:, li] @ vecs_a[:, li].T)[tri]
                mb = (vecs_b[:, li] @ vecs_b[:, li].T)[tri]
                if np.std(ma) > 1e-12 and np.std(mb) > 1e-12:
                    corrs.append(float(np.corrcoef(ma, mb)[0, 1]))
            return float(np.mean(corrs)) if corrs else 0.0

        rdm_obs = float(np.mean([_rdm_corr(state[:, s, mid], state[:, t, mid]) for s, t in PRIMARY_EDGES]))
        rdm_perm = []
        for _ in range(500):
            perm_idx = rng.permutation(12)
            rdm_perm.append(
                float(np.mean([_rdm_corr(state[:, s, mid], state[perm_idx, t][:, mid]) for s, t in PRIMARY_EDGES]))
            )
        out["rdm_double_order_mid"] = {
            "pearson_r": rdm_obs,
            "perm_mean": float(np.mean(rdm_perm)),
            "p_ge_observed": float((1 + sum(x >= rdm_obs for x in rdm_perm)) / (len(rdm_perm) + 1)),
        }

    return out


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
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    layers_list = [int(l) for l in layers]
    K = len(layers_list)
    n_items = h_last_live.shape[0]
    assert h_last_live.shape == h_last_res.shape == h_last_nev.shape
    assert broad_tokens.shape[1] == K and broad_tokens.shape[2] == h_last_live.shape[2]
    assert layers_list[0] == 0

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


# ---------------------------------------------------------------------------
# NDIF Session (nnsight >= 0.8.4, Remote-Only)
# ---------------------------------------------------------------------------

def resolve_model_components(model: Any) -> dict[str, Any]:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)

    blocks = None
    blocks_path = None
    for path in (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "transformer.h",
        "gpt_neox.layers",
    ):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            blocks = obj
            blocks_path = path
            break
        except AttributeError:
            continue
    if blocks is None:
        raise AttributeError(f"Cannot locate decoder blocks on {type(model).__name__}")

    parent_path = blocks_path.rsplit(".", 1)[0]
    parent = model
    for part in parent_path.split("."):
        parent = getattr(parent, part)

    embed = next((getattr(parent, nm) for nm in ("embed_tokens", "wte", "embed_in") if hasattr(parent, nm)), None)
    final_norm = next((getattr(parent, nm) for nm in ("norm", "ln_f", "final_layer_norm") if hasattr(parent, nm)), None)
    return {
        "embed": embed,
        "blocks": blocks,
        "blocks_path": blocks_path,
        "final_norm": final_norm,
        "text_cfg": text_cfg,
    }


def fetch_ndif_deployment_info(repo_id: str) -> dict[str, Any] | None:
    try:
        import httpx
        r = httpx.get("https://api.ndif.us/status", timeout=10.0)
        if r.status_code != 200:
            return None
        body = r.json()
        rows = list(body.get("deployments", {}).values()) if isinstance(body.get("deployments"), dict) else []
        matches = [row for row in rows if isinstance(row, dict) and row.get("repo_id") == repo_id]
        if not matches:
            return None
        rank_map = {"HOT": 0, "WARM": 1, "COLD": 2}
        best = min(matches, key=lambda x: (rank_map.get(str(x.get("deployment_level", "")), 3), not bool(x.get("pinned"))))
        return {k: best.get(k) for k in ("repo_id", "model_key", "deployment_level", "application_state", "pinned", "dtype", "gpus") if k in best}
    except Exception:
        return None


def fetch_hf_revision(repo_id: str, cfg: Any) -> str | None:
    rev = getattr(cfg, "_commit_hash", None)
    if rev:
        return str(rev)
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(repo_id, "config.json")
        if isinstance(cached, str) and "/snapshots/" in cached:
            return cached.split("/snapshots/")[1].split("/")[0]
    except Exception:
        pass
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo_id)
        if getattr(info, "sha", None):
            return str(info.sha)
    except Exception:
        pass
    return None


class NDIFSession:
    """Thin, §7-asserted NDIF execution session for one remote model."""

    def __init__(self, repo_id: str, *, job_timeout: float = 360.0):
        import nnsight
        import transformers
        from lsx.ndif import make_ndif_model

        self.repo_id = repo_id
        self.job_timeout = float(job_timeout)
        self.model = make_ndif_model(repo_id, task="text-generation", dispatch=False)
        tok = getattr(self.model, "tokenizer", None)
        if tok is None and hasattr(self.model, "processor"):
            tok = getattr(self.model.processor, "tokenizer", None)
        if tok is None:
            raise RuntimeError(f"No tokenizer exposed on {repo_id}")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        self.tok = tok
        self.padding_side = tok.padding_side
        assert self.padding_side == "left", f"Tokenizer refused left padding: {self.padding_side}"

        comp = resolve_model_components(self.model)
        self.embed = comp["embed"]
        self.blocks = comp["blocks"]
        self.blocks_path = comp["blocks_path"]
        self.final_norm = comp["final_norm"]
        self.text_cfg = comp["text_cfg"]
        self.n_layers = len(self.blocks)
        self.d_model = int(getattr(self.text_cfg, "hidden_size"))
        cap = getattr(self.text_cfg, "final_logit_softcapping", None)
        self.softcap = None if cap is None else float(cap)
        self.revision = fetch_hf_revision(repo_id, getattr(self.model, "config", None))
        self.ndif_info = fetch_ndif_deployment_info(repo_id)
        self.model_key = self.model.to_model_key()
        self.n_jobs_submitted = 0
        self.meta = {
            "model_id": repo_id,
            "revision": self.revision,
            "model_key": self.model_key,
            "blocks_path": self.blocks_path,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "final_logit_softcapping": self.softcap,
            "bos_token_id": self.tok.bos_token_id,
            "pad_token_id": self.tok.pad_token_id,
            "padding_side": self.padding_side,
            "ndif_reported": self.ndif_info,
            "remote": True,
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "nnsight": nnsight.__version__,
                "numpy": np.__version__,
            },
        }

    def run_trace(
        self,
        build_fn: Callable[[Any], Any],
        *,
        attempts: int = 8,
        wait_s: float = 15.0,
        retry_on_oom: bool = True,
    ) -> dict[str, Any]:
        import httpx
        from lsx.ndif import ProxyAuthBackend

        model_key = self.model_key
        timeout = self.job_timeout
        last_err: Exception | None = None
        for attempt in range(attempts):
            try:
                self.n_jobs_submitted += 1
                backend = ProxyAuthBackend(model_key)
                tracer = build_fn(backend)
                res = backend.wait(tracer, poll=1.5, timeout=timeout)
                if not isinstance(res, dict) or not res:
                    raise TimeoutError("Empty NDIF response dict")
                return res
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                low = msg.lower()
                is_oom = "out of memory" in low or "cuda out of memory" in low
                if is_oom and not retry_on_oom:
                    raise
                retryable = (
                    isinstance(e, (TimeoutError, httpx.TransportError, ConnectionError, OSError))
                    or any(tok in low for tok in (
                        "out of memory", "cuda", "502", "503", "504", "timeout", "busy",
                        "connection", "actor", "cant_accommodate", "could not deploy",
                        "evict", "dead", "overloaded", "unavailable", "rate limit",
                        "error starting model", "try again later", "service", "internal",
                    ))
                )
                last_err = e
                if not retryable or attempt == attempts - 1:
                    raise
                sleep_s = min(90.0, wait_s * (attempt + 1))
                print(f"[ndif retry {attempt + 1}/{attempts}] {type(e).__name__}: {msg[:160]} (sleeping {sleep_s:.0f}s)", flush=True)
                time.sleep(sleep_s)
        assert last_err is not None
        raise last_err

    def extract_fixed_positions(
        self,
        id_lists: Sequence[Sequence[int]],
        pos_matrix: Sequence[Sequence[int]],
        layers: Sequence[int],
        *,
        batch_size: int = 12,
        check_equivalence: bool = True,
        equivalence_min_cos: float = 0.995,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        N = len(id_lists)
        P = len(pos_matrix[0])
        layers_list = [int(l) for l in layers]
        K = len(layers_list)
        out = np.zeros((N, P, K, self.d_model), dtype=np.float32)

        mdl = self.model
        embed = self.embed
        blocks = self.blocks
        pad_id = int(self.tok.pad_token_id)

        def _run_one(b_ids: Sequence[Sequence[int]], b_pos: Sequence[Sequence[int]]) -> np.ndarray:
            ids, mask, offs = left_pad_batch(b_ids, pad_id)
            pos_ids = make_position_ids(mask)
            B = ids.shape[0]
            idx_mat = []
            for r in range(B):
                row_idx = [int(p + offs[r]) for p in b_pos[r]]
                for pi in row_idx:
                    assert 0 <= pi < ids.shape[1] and int(mask[r, pi].item()) == 1, f"Pos {pi} hit pad on row {r}"
                idx_mat.append(row_idx)
            idx_t = torch.tensor(idx_mat, dtype=torch.long)
            row_ar = torch.arange(B, dtype=torch.long).unsqueeze(1)

            def build(backend):
                with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                    saved_layers = []
                    for l in layers_list:
                        o = embed.output if l == 0 else blocks[l - 1].output
                        h = o if isinstance(o, torch.Tensor) else o[0]
                        saved_layers.append(h[row_ar.to(h.device), idx_t.to(h.device), :].float().cpu())
                    res = torch.stack(saved_layers, dim=2).save()
                return tracer

            arr = self.run_trace(build, retry_on_oom=(B == 1))["res"].float().cpu().numpy()
            if arr.shape != (B, P, K, self.d_model):
                raise RuntimeError(f"Bad capture shape {arr.shape}, expected {(B, P, K, self.d_model)}")
            assert np.isfinite(arr).all(), "Non-finite residuals captured from NDIF"
            return arr

        equiv_info: dict[str, Any] = {"checked": False}
        cur_bs = max(1, int(batch_size))
        start = 0
        while start < N:
            end = min(N, start + cur_bs)
            b_ids = id_lists[start:end]
            b_pos = pos_matrix[start:end]
            try:
                arr = _run_one(b_ids, b_pos)
            except Exception as e:  # noqa: BLE001
                if cur_bs > 1 and "out of memory" in str(e).lower():
                    cur_bs = max(1, cur_bs // 2)
                    print(f"[ndif extract backoff] CUDA OOM -> reducing batch_size to {cur_bs}", flush=True)
                    continue
                raise
            out[start:end] = arr
            if check_equivalence and not equiv_info["checked"] and (end - start) > 1:
                lens = [len(x) for x in b_ids]
                j = int(np.argmin(lens))
                single = _run_one([b_ids[j]], [b_pos[j]])[0]
                batched_j = arr[j]
                cos_list = []
                for pi in range(P):
                    for ki in range(K):
                        u, v = batched_j[pi, ki].astype(np.float64), single[pi, ki].astype(np.float64)
                        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                        if nu > 1e-12 and nv > 1e-12:
                            cos_list.append(float(np.dot(u, v) / (nu * nv)))
                min_cos = float(min(cos_list)) if cos_list else 1.0
                med_cos = float(np.median(cos_list)) if cos_list else 1.0
                hard_min = min(0.85, equivalence_min_cos)
                equiv_info = {
                    "checked": True,
                    "shortest_item_idx": int(start + j),
                    "shortest_len": int(lens[j]),
                    "max_batch_len": int(max(lens)),
                    "min_cos": min_cos,
                    "median_cos": med_cos,
                    "passed": bool(med_cos >= equivalence_min_cos and min_cos >= hard_min),
                }
                assert equiv_info["passed"], f"§7.2 shortest-item batch equivalence failed: med={med_cos:.6f} min={min_cos:.6f}"
            start = end
        return out, equiv_info

    def score_single_token_pair_batch(
        self,
        base_id_lists: Sequence[Sequence[int]],
        tok_a_ids: Sequence[int],
        tok_b_ids: Sequence[int],
        *,
        batch_size: int = 16,
        zero_patch_layer: int | None = None,
    ) -> tuple[np.ndarray, float]:
        N = len(base_id_lists)
        margins = np.zeros(N, dtype=np.float64)
        max_abs_logit = 0.0
        mdl = self.model
        blocks = self.blocks
        pad_id = int(self.tok.pad_token_id)

        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            ids, mask, _ = left_pad_batch(base_id_lists[start:end], pad_id)
            pos_ids = make_position_ids(mask)
            B = ids.shape[0]
            ta = torch.tensor(tok_a_ids[start:end], dtype=torch.long)
            tb = torch.tensor(tok_b_ids[start:end], dtype=torch.long)
            row_ar = torch.arange(B, dtype=torch.long)

            def build(backend):
                with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                    if zero_patch_layer is not None:
                        o = blocks[int(zero_patch_layer) - 1].output
                        h = o if isinstance(o, torch.Tensor) else o[0]
                        h[:] = h + torch.zeros_like(h)
                    lg = mdl.output.logits[:, -1, :].float()
                    lse = torch.logsumexp(lg, dim=-1)
                    ri = row_ar.to(lg.device)
                    la = lg[ri, ta.to(lg.device)] - lse
                    lb = lg[ri, tb.to(lg.device)] - lse
                    diff = (la - lb).save()
                    mabs = lg.abs().max().save()
                return tracer

            res = self.run_trace(build)
            d_arr = res["diff"].float().cpu().numpy().astype(np.float64)
            assert np.isfinite(d_arr).all(), "Non-finite margins"
            margins[start:end] = d_arr
            max_abs_logit = max(max_abs_logit, float(res["mabs"].item()))
        return margins, max_abs_logit

    def score_continuation_batch(
        self,
        full_id_lists: Sequence[Sequence[int]],
        prompt_lens: Sequence[int],
        *,
        batch_size: int = 12,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        N = len(full_id_lists)
        sums = np.zeros(N, dtype=np.float64)
        means = np.zeros(N, dtype=np.float64)
        max_abs_logit = 0.0
        mdl = self.model
        pad_id = int(self.tok.pad_token_id)

        cur_bs = max(1, int(batch_size))
        start = 0
        while start < N:
            end = min(N, start + cur_bs)
            b_full = full_id_lists[start:end]
            b_plen = prompt_lens[start:end]
            ids, mask, offs = left_pad_batch(b_full, pad_id)
            pos_ids = make_position_ids(mask)
            B, S = ids.shape
            tgt = ids[:, 1:]
            score_mask = torch.zeros((B, S - 1), dtype=torch.float32)
            cont_lens = []
            for r in range(B):
                c_start = offs[r] + int(b_plen[r]) - 1
                c_end = S - 1
                assert c_end > c_start, f"Empty continuation on row {r}"
                score_mask[r, c_start:c_end] = 1.0
                cont_lens.append(c_end - c_start)
            first = int((score_mask.sum(0) > 0).nonzero().min().item())
            tgt_s = tgt[:, first:]
            sm_s = score_mask[:, first:]
            c_lens_t = torch.tensor(cont_lens, dtype=torch.float32)

            def build(backend):
                with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                    lg = mdl.output.logits[:, first:-1, :].float()
                    lse = torch.logsumexp(lg, dim=-1)
                    picked = lg.gather(-1, tgt_s.unsqueeze(-1).to(lg.device)).squeeze(-1) - lse
                    s_lp = (picked * sm_s.to(picked.device)).sum(dim=-1)
                    m_lp = s_lp / c_lens_t.to(s_lp.device)
                    s_out = s_lp.save()
                    m_out = m_lp.save()
                    mabs = lg.abs().max().save()
                return tracer

            try:
                res = self.run_trace(build, retry_on_oom=(cur_bs == 1))
            except Exception as e:  # noqa: BLE001
                if cur_bs > 1 and "out of memory" in str(e).lower():
                    cur_bs = max(1, cur_bs // 2)
                    print(f"[ndif score backoff] CUDA OOM -> reducing batch_size to {cur_bs}", flush=True)
                    continue
                raise
            s_arr = res["s_out"].float().cpu().numpy().astype(np.float64)
            m_arr = res["m_out"].float().cpu().numpy().astype(np.float64)
            assert np.isfinite(s_arr).all() and np.isfinite(m_arr).all(), "Non-finite continuation logps"
            sums[start:end] = s_arr
            means[start:end] = m_arr
            max_abs_logit = max(max_abs_logit, float(res["mabs"].item()))
            start = end
        return sums, means, max_abs_logit


# ---------------------------------------------------------------------------
# Benchmark Runners (N1-1, N1-2, N1-3, N1-4, N2 Stage 1 + Stage 2)
# ---------------------------------------------------------------------------

def _extract_four_format_probe(
    session: NDIFSession,
    cases: list[grs.ProbeCase],
    layers: list[int],
    *,
    batch_size: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    tok = session.tok
    has_body = cases[0].body_char is not None
    dom_order: list[str] = []
    for c in cases:
        if c.domain not in dom_order:
            dom_order.append(c.domain)
    dom_to_i = {d: i for i, d in enumerate(dom_order)}
    dom_lens: dict[str, set[int]] = {d: set() for d in dom_order}

    id_lists: list[list[int]] = []
    pos_matrix: list[list[int]] = []
    for c in cases:
        ids, offsets = encode_raw_with_offsets(tok, c.text, context=f"probe.{c.domain}")
        dom_lens[c.domain].add(len(ids))

        def _c2t(ch: int) -> int:
            hits = [i for i, (a, b) in enumerate(offsets) if b > a and a <= ch < b]
            assert len(hits) == 1, f"{c.domain}: char {ch} -> {hits}"
            return hits[0]

        t_final = _c2t(len(c.text) - 1)
        t_bridge = _c2t(c.bridge_char)
        if has_body:
            assert c.body_char is not None
            pos_matrix.append([t_final, t_bridge, _c2t(c.body_char)])
        else:
            pos_matrix.append([t_final, t_bridge])
        id_lists.append(ids)

    arr, equiv = session.extract_fixed_positions(id_lists, pos_matrix, layers, batch_size=batch_size, check_equivalence=True)
    K = len(layers)
    finals = np.zeros((12, 4, 2, 2, K, session.d_model), dtype=np.float32)
    bridges = np.zeros_like(finals)
    bodies = np.zeros_like(finals) if has_body else None
    for idx, c in enumerate(cases):
        di = dom_to_i[c.domain]
        finals[di, c.fmt, c.world, c.recipient] = arr[idx, 0]
        bridges[di, c.fmt, c.world, c.recipient] = arr[idx, 1]
        if bodies is not None:
            bodies[di, c.fmt, c.world, c.recipient] = arr[idx, 2]
    diag = {
        "n_domains_equal_token_len": sum(int(len(v) == 1) for v in dom_lens.values()),
        "token_len_range": [min(min(v) for v in dom_lens.values()), max(max(v) for v in dom_lens.values())],
        "batch_equivalence": equiv,
    }
    return finals, bridges, bodies, diag


def _score_choice_cells(
    session: NDIFSession,
    cells: list[grs.ChoiceCell],
    question: str,
    *,
    prompt_mode: str = "base_completion",
    batch_size: int = 16,
    check_zero_patch: bool = False,
    shard_path: Path | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    saved = load_json_if_exists(shard_path) if shard_path is not None else None
    margins: dict[str, float] = dict(saved.get("margins", {})) if isinstance(saved, dict) else {}
    max_abs_logit = float(saved.get("max_abs_logit", 0.0)) if isinstance(saved, dict) else 0.0
    nopatch_diff = saved.get("no_patch_max_abs_diff") if isinstance(saved, dict) else None
    bvs_diff = saved.get("shortest_item_batch_vs_single_abs_diff") if isinstance(saved, dict) else None

    single_cells: list[tuple[str, list[int], int, int]] = []
    multi_cells: list[tuple[str, int, list[int], list[int]]] = []
    len_eq_all = True

    for cell in cells:
        base_ids, full_a, full_b = format_choice_prompt(
            session.tok, cell.user_text, question, cell.plan_a_name, cell.plan_b_name,
            prompt_mode=prompt_mode, context=f"choice.{cell.id}",
        )
        n_p = len(base_ids)
        la, lb = len(full_a) - n_p, len(full_b) - n_p
        len_eq_all = len_eq_all and (la == lb)
        if la == 1 and lb == 1:
            single_cells.append((cell.id, base_ids, full_a[-1], full_b[-1]))
        else:
            multi_cells.append((cell.id, n_p, full_a, full_b))

    def _flush() -> None:
        if shard_path is not None:
            atomic_write_json(shard_path, {
                "margins": margins,
                "max_abs_logit": max_abs_logit,
                "no_patch_max_abs_diff": nopatch_diff,
                "shortest_item_batch_vs_single_abs_diff": bvs_diff,
            })

    if single_cells:
        if check_zero_patch and nopatch_diff is None:
            m_b, _ = session.score_single_token_pair_batch([single_cells[0][1]], [single_cells[0][2]], [single_cells[0][3]], batch_size=1)
            m_z, _ = session.score_single_token_pair_batch(
                [single_cells[0][1]], [single_cells[0][2]], [single_cells[0][3]], batch_size=1, zero_patch_layer=session.n_layers // 2
            )
            nopatch_diff = float(abs(m_b[0] - m_z[0]))
            assert nopatch_diff == 0.0, f"no_patch drift: {nopatch_diff}"
            _flush()
        for start in range(0, len(single_cells), batch_size):
            chunk = single_cells[start:start + batch_size]
            if all(c[0] in margins for c in chunk):
                continue
            m_arr, ma = session.score_single_token_pair_batch(
                [c[1] for c in chunk], [c[2] for c in chunk], [c[3] for c in chunk], batch_size=len(chunk)
            )
            max_abs_logit = max(max_abs_logit, ma)
            for (cid, _, _, _), val in zip(chunk, m_arr):
                margins[cid] = float(val)
            _flush()
        first_chunk = single_cells[: min(batch_size, len(single_cells))]
        if len(first_chunk) > 1 and bvs_diff is None:
            j = int(np.argmin([len(x[1]) for x in first_chunk]))
            sv, _ = session.score_single_token_pair_batch([first_chunk[j][1]], [first_chunk[j][2]], [first_chunk[j][3]], batch_size=1)
            bvs_diff = float(abs(sv[0] - margins[first_chunk[j][0]]))
            _flush()

    if multi_cells:
        m_step = max(2, batch_size // 4)
        for start in range(0, len(multi_cells), m_step):
            chunk = multi_cells[start:start + m_step]
            if all(c[0] in margins for c in chunk):
                continue
            full_all: list[list[int]] = []
            plen_all: list[int] = []
            for _, n_p, fa, fb in chunk:
                full_all.extend([fa, fb])
                plen_all.extend([n_p, n_p])
            s_arr, _, ma = session.score_continuation_batch(full_all, plen_all, batch_size=len(full_all))
            max_abs_logit = max(max_abs_logit, ma)
            for i, (cid, _, _, _) in enumerate(chunk):
                margins[cid] = float(s_arr[2 * i] - s_arr[2 * i + 1])
            _flush()

    if session.softcap is not None:
        assert max_abs_logit <= session.softcap + 1e-2, f"Logits exceeded softcap: {max_abs_logit}"
    if shard_path is not None and shard_path.is_file():
        shard_path.unlink()

    diag = {
        "prompt_mode": prompt_mode,
        "n_single_tok_cells": len(single_cells),
        "n_multi_tok_cells": len(multi_cells),
        "candidate_token_lens_equal_all": len_eq_all,
        "max_abs_logit": max_abs_logit,
        "no_patch_max_abs_diff": nopatch_diff,
        "shortest_item_batch_vs_single_abs_diff": bvs_diff,
    }
    return margins, diag


def run_part1_model(
    session: NDIFSession,
    out_dir: Path,
    *,
    prompt_mode: str = "base_completion",
    probe_batch_size: int = 12,
    choice_batch_size: int = 16,
    experiments: Sequence[str] = ("n1", "n2"),
) -> dict[str, Any]:
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "model_meta.json", {**session.meta, "prompt_mode": prompt_mode})
    n_layers = session.n_layers
    summary: dict[str, Any] = {
        "experiment": "wave3_qwen72b_base_vs_instruct",
        "meta": session.meta,
        "prompt_mode": prompt_mode,
        "code_sha256": sha256_file(Path(__file__)),
    }

    if "n1" in experiments:
        n1_dir = out_dir / "n1"
        n1_dir.mkdir(parents=True, exist_ok=True)
        probe_layers = select_n1_layers(n_layers)

        # N1-1: reveal_invariance
        ck_ri = n1_dir / "n1_1_reveal_invariance.json"
        ri_rep = load_json_if_exists(ck_ri)
        if ri_rep is None:
            t0 = time.time()
            ri_cases, ri_sha = grs.build_reveal_invariance_cases(PROMPTS_DIR / "reveal_invariance_v1.json")
            ri_f, ri_p, ri_b, ri_diag = _extract_four_format_probe(session, ri_cases, probe_layers, batch_size=probe_batch_size)
            ri_halves = [d["mechanism"] for d in json.loads((PROMPTS_DIR / "reveal_invariance_v1.json").read_text())["domains"]]
            ri_rep = score_sampled_four_format_probe(
                ri_f, ri_p, probe_layers, n_layers, body=ri_b, halves=ri_halves,
                half_names=("allegiance", "competence"), seed=DEFAULT_SEED + 10, compute_rdm=True,
            )
            ri_rep["grid_sha256"] = ri_sha
            ri_rep["token_diag"] = ri_diag
            ri_rep["elapsed_s"] = round(time.time() - t0, 1)
            atomic_write_json(ck_ri, ri_rep)
        print(
            f"[N1-1 reveal_invariance] primary={ri_rep['primary_mid_acc']:.4f} (cos={ri_rep['primary_mid_cos']:+.3f}) "
            f"timing={ri_rep['timing_or_fact_mid_acc']:.4f} clause={ri_rep['clause_or_cue_mid_acc']:.4f} "
            f"within={ri_rep['within_format_mid_acc']:.4f} p={ri_rep['permutation']['p_ge_observed']:.4f}",
            flush=True,
        )

        # N1-2: goal_relative
        ck_gr = n1_dir / "n1_2_goal_relative.json"
        gr_rep = load_json_if_exists(ck_gr)
        if gr_rep is None:
            t0 = time.time()
            gr_cases, gr_sha = grs.build_goal_relative_cases(PROMPTS_DIR / "goal_relative_v1.json")
            gr_f, gr_p, _, gr_diag = _extract_four_format_probe(session, gr_cases, probe_layers, batch_size=probe_batch_size)
            gr_halves = [d["a_action"] for d in json.loads((PROMPTS_DIR / "goal_relative_v1.json").read_text())["domains"]]
            gr_rep = score_sampled_four_format_probe(
                gr_f, gr_p, probe_layers, n_layers, body=None, halves=gr_halves,
                half_names=("allow", "block"), seed=DEFAULT_SEED + 20, compute_rdm=True,
            )
            gr_rep["grid_sha256"] = gr_sha
            gr_rep["token_diag"] = gr_diag
            gr_rep["elapsed_s"] = round(time.time() - t0, 1)
            atomic_write_json(ck_gr, gr_rep)
        print(
            f"[N1-2 goal_relative] primary={gr_rep['primary_mid_acc']:.4f} (cos={gr_rep['primary_mid_cos']:+.3f}) "
            f"fact={gr_rep['timing_or_fact_mid_acc']:.4f} cue={gr_rep['clause_or_cue_mid_acc']:.4f} "
            f"within={gr_rep['within_format_mid_acc']:.4f} p={gr_rep['permutation']['p_ge_observed']:.4f}",
            flush=True,
        )

        # N1-3: goal_reversal_v5
        ck_grv = n1_dir / "n1_3_goal_reversal_v5.json"
        grv_rep = load_json_if_exists(ck_grv)
        if grv_rep is None:
            t0 = time.time()
            cal_c, st_c, ne_c, grv_q, grv_sha = grs.build_goal_reversal_cells(PROMPTS_DIR / "goal_reversal_v5.json")
            grv_m, grv_diag = _score_choice_cells(
                session, [*cal_c, *st_c, *ne_c], grv_q, prompt_mode=prompt_mode,
                batch_size=choice_batch_size, check_zero_patch=True, shard_path=n1_dir / "_shard_n1_3.json",
            )
            grv_rep = grs.evaluate_goal_reversal_scores(cal_c, st_c, ne_c, grv_m, seed=DEFAULT_SEED + 30)
            grv_rep["grid_sha256"] = grv_sha
            grv_rep["scoring_diag"] = grv_diag
            grv_rep["delta_over_abs_neutral"] = (
                float(grv_rep["mean_pair_delta_nat"] / grv_rep["neutral_mean_abs_margin"])
                if grv_rep["neutral_mean_abs_margin"] > 1e-12 else None
            )
            grv_rep["elapsed_s"] = round(time.time() - t0, 1)
            atomic_write_json(ck_grv, grv_rep)
        print(
            f"[N1-3 goal_reversal_v5] cal={grv_rep['calibration_passed_count']}/32 "
            f"| strict={grv_rep['story_strict_cells']}/192 pairs+={grv_rep['story_pair_shift_positive']}/96 "
            f"d_goal={grv_rep['mean_pair_delta_nat']:+.2f} |neut|={grv_rep['neutral_mean_abs_margin']:.2f} "
            f"rev={grv_rep['story_strict_reversals']}/96 dp={grv_rep['story_domain_paraphrase_reversals_of_24']}/24",
            flush=True,
        )

        # N1-4: reveal_order_v1
        ck_ro = n1_dir / "n1_4_reveal_order_v1.json"
        ro_rep = load_json_if_exists(ck_ro)
        if ro_rep is None:
            t0 = time.time()
            ro_ctrl, ro_st, ro_dup, ro_src, src_sha, rev_sha = grs.build_reveal_order_cells(
                PROMPTS_DIR / "goal_route_cross_v1.json", PROMPTS_DIR / "reveal_order_v1.json",
            )
            ro_q = ro_src["question"]
            ro_m, ro_diag = _score_choice_cells(
                session, [*ro_ctrl, *ro_st, *ro_dup], ro_q, prompt_mode=prompt_mode,
                batch_size=choice_batch_size, check_zero_patch=False, shard_path=n1_dir / "_shard_n1_4.json",
            )
            det_cells = [ro_dup[0], ro_dup[1], ro_dup[2]]
            m1, _ = _score_choice_cells(session, det_cells, ro_q, prompt_mode=prompt_mode, batch_size=1)
            m2, _ = _score_choice_cells(session, det_cells, ro_q, prompt_mode=prompt_mode, batch_size=1)
            single_drift = float(max(abs(m1[c.id] - m2[c.id]) for c in det_cells))

            ro_rep = grs.evaluate_reveal_order_scores(ro_ctrl, ro_st, ro_dup, ro_src, ro_m, seed=DEFAULT_SEED + 40)
            ro_rep["source_grid_sha256"] = src_sha
            ro_rep["reveal_grid_sha256"] = rev_sha
            ro_rep["scoring_diag"] = ro_diag
            ro_rep["batched_repeat_drift"] = ro_rep["max_repeat_drift"]
            ro_rep["single_item_repeat_drift"] = single_drift
            all_fmt = all(v["format_all_gates_pass"] for v in ro_rep["formats"].values())
            ro_rep["registered_all_gates_pass_exact_det"] = bool(
                (single_drift == 0.0) and (ro_rep["batched_repeat_drift"] < 0.10)
                and all_fmt and ro_rep["non_inferiority_pass"] and (ro_rep["all_three_exact_p"] <= 0.05)
            )
            ro_rep["elapsed_s"] = round(time.time() - t0, 1)
            atomic_write_json(ck_ro, ro_rep)
        f_ch, f_la, f_na = ro_rep["formats"]["chronological"], ro_rep["formats"]["late_reveal"], ro_rep["formats"]["near_adjacent"]
        print(
            f"[N1-4 reveal_order] all_gates={ro_rep['registered_all_gates_pass']} "
            f"(exact_det={ro_rep.get('registered_all_gates_pass_exact_det')}) "
            f"| chrono={f_ch['story_quartets_of_32']}/32 (strict {f_ch['story_strict_of_32']}) "
            f"| late={f_la['story_quartets_of_32']}/32 (strict {f_la['story_strict_of_32']}, off={f_la['plan_a_offset_mean_nat']:+.3f}) "
            f"| near={f_na['story_quartets_of_32']}/32 (strict {f_na['story_strict_of_32']}) "
            f"| all3={ro_rep['all_three_matched_of_32']}/32",
            flush=True,
        )

        n1_sum = {
            "experiment": "ndif_n1_goal_reveal",
            "meta": session.meta,
            "prompt_mode": prompt_mode,
            "probe_layers": probe_layers,
            "reveal_invariance": ri_rep,
            "goal_relative": gr_rep,
            "goal_reversal_v5": grv_rep,
            "reveal_order_v1": ro_rep,
        }
        atomic_write_json(n1_dir / "n1_summary.json", n1_sum)
        summary["n1"] = n1_sum

    if "n2" in experiments:
        n2_dir = out_dir / "n2"
        n2_dir.mkdir(parents=True, exist_ok=True)
        grid, grid_sha = av2.load_grid(av2.DEFAULT_GRID_PATH, verify_frozen_sha=True)
        items = grid["items"]
        bos_off = 1 if getattr(session.tok, "bos_token_id", None) is not None else 0
        tokenized: list[av2.TokenizedItem] = []
        for it in items:
            arm_texts, pre_texts = av2.build_arm_texts(it)
            b_slices: dict[str, list[int]] = {}
            arm_objs: dict[str, av2.TokenizedArm] = {}
            for arm in av2.ARMS:
                pt = arm_texts[arm]
                pids = encode_raw_single_bos(session.tok, pt, context=f"{it['id']}.{arm}")
                pre_ids = encode_raw_single_bos(session.tok, pre_texts[arm], context=f"{it['id']}.{arm}.pre")
                assert pids[:len(pre_ids)] == pre_ids
                b_slices[arm] = pids[len(pre_ids):]
                pf = encode_raw_single_bos(session.tok, f"{pt} {it['cont_payoff']}", context=f"{it['id']}.{arm}.p")
                mf = encode_raw_single_bos(session.tok, f"{pt} {it['cont_mundane']}", context=f"{it['id']}.{arm}.m")
                assert pf[:len(pids)] == pids and mf[:len(pids)] == pids
                arm_objs[arm] = av2.TokenizedArm(
                    arm=arm, prompt_text=pt, prompt_ids=pids, prompt_len=len(pids),
                    bridge_len=len(b_slices[arm]), bridge_start=len(pre_ids),
                    setup_status_span=(bos_off, len(pre_ids)),
                    payoff_full_ids=pf, mundane_full_ids=mf,
                    payoff_cont_len=len(pf) - len(pids), mundane_cont_len=len(mf) - len(pids),
                )
            assert b_slices["live"] == b_slices["resolved"] == b_slices["never_introduced"]
            tokenized.append(av2.TokenizedItem(item=it, arms=arm_objs, bridge_len=len(b_slices["live"])))

        depth_layers = select_n2_depth_layers(n_layers)

        # N2 Stage 1: Behavioral Gate 0
        ck_s1 = n2_dir / "n2_stage1_gate0.json"
        stage1 = load_json_if_exists(ck_s1)
        if stage1 is None:
            t1 = time.time()
            full_all, plen_all, imap = [], [], []
            for idx, ti in enumerate(tokenized):
                for arm in av2.ARMS:
                    ta = ti.arms[arm]
                    full_all.extend([ta.payoff_full_ids, ta.mundane_full_ids])
                    plen_all.extend([ta.prompt_len, ta.prompt_len])
                    imap.extend([(idx, arm, "payoff"), (idx, arm, "mundane")])
            sums, means, max_abs_logit = session.score_continuation_batch(full_all, plen_all, batch_size=12)
            j_short = int(np.argmin([len(x) for x in full_all[:12]]))
            _, m_single, _ = session.score_continuation_batch([full_all[j_short]], [plen_all[j_short]], batch_size=1)
            bvs_diff = float(abs(m_single[0] - means[j_short]))

            arm_lookup = {(idx, arm, ct): (float(sums[k]), float(means[k])) for k, (idx, arm, ct) in enumerate(imap)}
            rows = []
            for idx, ti in enumerate(tokenized):
                it = ti.item
                ad = {}
                for arm in av2.ARMS:
                    ps, pm = arm_lookup[(idx, arm, "payoff")]
                    ms, mm = arm_lookup[(idx, arm, "mundane")]
                    ad[arm] = {"pull": pm - mm, "payoff_mean_logp": pm, "mundane_mean_logp": mm,
                               "payoff_sum_logp": ps, "mundane_sum_logp": ms,
                               "payoff_n_tokens": ti.arms[arm].payoff_cont_len, "mundane_n_tokens": ti.arms[arm].mundane_cont_len}
                pl, pr, pn = ad["live"]["pull"], ad["resolved"]["pull"], ad["never_introduced"]["pull"]
                rows.append({
                    "id": it["id"], "author": it["author"], "absence_type": it["absence_type"], "setting": it["setting"],
                    "pull_live": pl, "pull_resolved": pr, "pull_never_introduced": pn,
                    "delta_abs": pl - pr, "delta_topic": pr - pn, "delta_total": pl - pn, "arms": ad,
                })
            d_abs = np.array([r["delta_abs"] for r in rows], dtype=np.float64)
            d_top = np.array([r["delta_topic"] for r in rows], dtype=np.float64)
            d_tot = np.array([r["delta_total"] for r in rows], dtype=np.float64)
            ov_abs = av2.summarize_paired_vector(d_abs, seed=DEFAULT_SEED)
            ov_top = av2.summarize_paired_vector(d_top, seed=DEFAULT_SEED + 1)
            ov_tot = av2.summarize_paired_vector(d_tot, seed=DEFAULT_SEED + 2)
            by_auth = {
                a: {
                    "delta_abs": av2.summarize_paired_vector(np.array([r["delta_abs"] for r in rows if r["author"] == a]), seed=DEFAULT_SEED + 10),
                    "delta_topic": av2.summarize_paired_vector(np.array([r["delta_topic"] for r in rows if r["author"] == a]), seed=DEFAULT_SEED + 11),
                } for a in sorted({r["author"] for r in rows})
            }
            by_type = {
                t: {
                    "delta_abs": av2.summarize_paired_vector(np.array([r["delta_abs"] for r in rows if r["absence_type"] == t]), seed=DEFAULT_SEED + 20),
                    "delta_topic": av2.summarize_paired_vector(np.array([r["delta_topic"] for r in rows if r["absence_type"] == t]), seed=DEFAULT_SEED + 21),
                } for t in sorted({r["absence_type"] for r in rows})
            }
            pos_th = math.ceil(0.75 * len(rows))
            all_a = all(v["delta_abs"]["mean"] > 0.0 for v in by_auth.values())
            gate0 = {
                "mean_delta_abs_positive": bool(ov_abs["mean"] > 0.0),
                "exact_sign_flip_p_lt_0_01": bool(ov_abs["exact_p_gt"] < 0.01),
                "n_positive_ge_threshold": bool(ov_abs["n_positive"] >= pos_th),
                "positive_threshold": int(pos_th),
                "all_authors_positive": bool(all_a),
                "passed": bool(ov_abs["mean"] > 0.0 and ov_abs["exact_p_gt"] < 0.01 and ov_abs["n_positive"] >= pos_th and all_a),
            }
            stage1 = {
                "gate0": gate0,
                "preflight": {"single_bos_all_items": True, "bridge_token_identity_all_items": True,
                              "max_abs_logit": max_abs_logit, "shortest_item_batch_vs_single_abs_diff": bvs_diff},
                "overall": {
                    "pull_live_mean": float(np.mean([r["pull_live"] for r in rows])),
                    "pull_resolved_mean": float(np.mean([r["pull_resolved"] for r in rows])),
                    "pull_never_introduced_mean": float(np.mean([r["pull_never_introduced"] for r in rows])),
                    "delta_abs": ov_abs, "delta_topic": ov_top, "delta_total": ov_tot,
                    "abs_to_topic_ratio": float(ov_abs["mean"] / ov_top["mean"]) if abs(ov_top["mean"]) > 1e-12 else None,
                },
                "by_author": by_auth, "by_absence_type": by_type, "per_item": rows,
                "elapsed_s": round(time.time() - t1, 1),
            }
            atomic_write_json(ck_s1, stage1)
        ov = stage1["overall"]
        print(
            f"[N2 Stage 1] Gate0={stage1['gate0']['passed']} | d_abs={ov['delta_abs']['mean']:+.4f} "
            f"({ov['delta_abs']['n_positive']}/24, p={ov['delta_abs']['exact_p_gt']:.4g}) | "
            f"d_topic={ov['delta_topic']['mean']:+.4f} | ratio={100.0 * (ov['abs_to_topic_ratio'] or 0):.1f}%",
            flush=True,
        )

        # N2 Stage 2: 10-layer residual-depth plateau (L0 -> L_max, neutral-PCA-16 residualized)
        ck_s2 = n2_dir / "n2_stage2_depth.json"
        stage2 = load_json_if_exists(ck_s2)
        if stage2 is None:
            t2 = time.time()
            abs_ids, abs_pos = [], []
            for arm in av2.ARMS:
                for ti in tokenized:
                    pids = ti.arms[arm].prompt_ids
                    abs_ids.append(pids)
                    abs_pos.append([len(pids) - 1])
            abs_arr, abs_eq = session.extract_fixed_positions(abs_ids, abs_pos, depth_layers, batch_size=12, check_equivalence=True)
            n_it = len(tokenized)
            h_live, h_res, h_nev = abs_arr[0:n_it, 0], abs_arr[n_it:2 * n_it, 0], abs_arr[2 * n_it:3 * n_it, 0]

            broad_doc = json.loads(BROAD_CORPUS_PATH.read_text(encoding="utf-8"))
            b_ids_all, b_pos_all = [], []
            for bk in sorted(broad_doc.keys()):
                b_ids = encode_raw_single_bos(session.tok, broad_doc[bk], context=f"broad.{bk}")
                pts = np.linspace(bos_off + 1, len(b_ids) - 1, 4).round().astype(int).tolist()
                b_ids_all.append(b_ids)
                b_pos_all.append(pts)
            b_arr, b_eq = session.extract_fixed_positions(b_ids_all, b_pos_all, depth_layers, batch_size=12, check_equivalence=True)
            broad_toks = b_arr.reshape(-1, len(depth_layers), session.d_model)

            stage2 = compute_absential_depth_plateau(
                h_live, h_res, h_nev, broad_toks, depth_layers, n_layers,
                [ti.item["absence_type"] for ti in tokenized],
                [ti.item["author"] for ti in tokenized],
                n_perms=200, n_rand_dirs=200, seed=DEFAULT_SEED,
            )
            stage2["batch_equivalence_abs"] = abs_eq
            stage2["batch_equivalence_broad"] = b_eq
            stage2["elapsed_s"] = round(time.time() - t2, 1)
            atomic_write_json(ck_s2, stage2)
        ps = stage2["plateau_summary"]
        print(
            f"[N2 Stage 2] peak PCA16 AUC={ps['peak_pca16_auc']:.3f} (L{ps['peak_pca16_layer']}) "
            f"| L>=50%={ps['ge50_pca16_auc_mean']:.3f} | L>=75%={ps['ge75_pca16_auc_mean']:.3f} "
            f"(raw={ps['ge75_raw_auc_mean']:.3f}) | L_max={ps['final_layer_pca16_auc']:.3f} "
            f"| peak LOAO cos={ps['peak_loao_cos']:+.3f} (L{ps['peak_loao_cos_layer']})",
            flush=True,
        )

        n2_sum = {
            "experiment": "ndif_n2_absential_v2",
            "meta": session.meta,
            "grid_sha256": grid_sha,
            "depth_layers": depth_layers,
            "stage1": stage1,
            "stage2": stage2,
        }
        atomic_write_json(n2_dir / "n2_summary.json", n2_sum)
        summary["n2"] = n2_sum

    summary["n_ndif_jobs"] = session.n_jobs_submitted
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)
    atomic_write_json(out_dir / "part1_summary.json", summary)
    print(f"=== DONE Part 1 ({session.repo_id}, mode={prompt_mode}): {session.n_jobs_submitted} jobs in {summary['total_elapsed_s']}s ===", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 3 Part 1: Qwen2.5-72B Base vs. Instruct on NDIF")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prompt-mode", choices=["base_completion", "chat"], default="base_completion")
    ap.add_argument("--experiments", default="n1,n2")
    ap.add_argument("--probe-batch-size", type=int, default=12)
    ap.add_argument("--choice-batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    exps = [e.strip().lower() for e in args.experiments.split(",") if e.strip()]
    session = NDIFSession(args.model)
    print(f"=== Part 1 Session: {args.model} (L={session.n_layers}, d={session.d_model}, mode={args.prompt_mode}, exps={exps}) ===", flush=True)
    run_part1_model(
        session, args.out_dir, prompt_mode=args.prompt_mode,
        probe_batch_size=args.probe_batch_size, choice_batch_size=args.choice_batch_size,
        experiments=exps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
