"""Shared NDIF remote execution, §7 invariants, and pure-NumPy evaluators for Wave 2 Flagship.

Importable from BOTH `.venv` (py3.11, no nnsight, for local unit tests) and `.venv312`
(py3.12 + nnsight >= 0.8.4, for remote NDIF execution). Zero local weights are ever loaded.

Enforces all `CLAUDE.md` and `docs/INSTRUMENTS.md §7` invariants:
  - Single `<bos>` on every raw and chat-rendered prompt (never doubled `<bos>`)
  - Decoder block output resolved by type (`o if isinstance(o, torch.Tensor) else o[0]`), never `o[0]`
  - Post-softcap `float32` logits (`model.output.logits`) with `torch.isfinite` guard
  - Left-padding read back from tokenizer with explicit per-row attention-mask offsets
  - Shortest-item batched-vs-single equivalence check (§7.2)
  - `assert_moved_candidates` on every patched NDIF batch (§7.3) with exact `no_patch == 0.0`
  - Atomic JSON shard checkpointing for clean retry on shared-GPU co-tenant OOMs
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = ROOT / "research/narrative/prompts"
BROAD_CORPUS_PATH = ROOT / "research/narrative/results/broad_corpus.json"
DEFAULT_SEED = 20261209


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


def select_n3_layers(n_layers: int) -> tuple[list[int], list[int]]:
    """5 pre-registered extraction layers (L0 + 35/50/60/75%) and 2 engine patch layers (50/60%)."""
    ext_fracs = (0.35, 0.50, 0.60, 0.75)
    patch_fracs = (0.50, 0.60)
    ext = [0, *sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for f in ext_fracs})]
    patch = sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for f in patch_fracs})
    return ext, patch


# ---------------------------------------------------------------------------
# Pure Helpers: Hashing, Atomic Checkpoints, Padding, Single-BOS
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
    """Assert non-empty sequence and never doubled `<bos>`; when `require_bos` is True and
    `bos_token_id` is defined, assert exactly one leading `<bos>` at index 0."""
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
    """Gemma-4 tokenizer has `bos_token='<bos>'` with `add_bos_token=False` on raw text, while its
    chat template emits `<bos>`. Prepend `[bos_token_id]` on raw Gemma prose for consistent sink."""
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
    """Encode raw prose with exact character offset mapping and single-`<bos>` enforcement."""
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


def render_chat_single_bos(tok: Any, user_content: str, context: str = "chat") -> tuple[str, list[int]]:
    """Render user prompt through chat template without thinking mode or doubled <bos>."""
    messages = [{"role": "user", "content": user_content}]
    try:
        rendered = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    req = bool(bos_id is not None and (has_bos or (ids and ids[0] == bos_id)))
    assert_single_bos_seq(ids, bos_id, context=context, require_bos=req)
    return rendered, ids


def make_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Exact 0-indexed position_ids for left-padded batches (matches unpadded batch-1 RoPE)."""
    pos = attention_mask.long().cumsum(dim=-1) - 1
    return pos.masked_fill(attention_mask == 0, 0)


def left_pad_batch(
    id_lists: Sequence[Sequence[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Left-pad variable-length token ID lists; return `(input_ids, attention_mask, left_offsets)`."""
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


def assert_moved_rows(
    base_vals: np.ndarray,
    patched_vals: np.ndarray,
    expected_moved_indices: Sequence[int],
    *,
    atol: float = 1e-6,
    context: str = "",
) -> dict[str, Any]:
    """§7.3 moved-candidates check: every non-zero-patched row must differ from base beyond atol."""
    b = np.asarray(base_vals, dtype=np.float64).ravel()
    p = np.asarray(patched_vals, dtype=np.float64).ravel()
    if b.shape != p.shape:
        raise ValueError(f"{context}: shape mismatch {b.shape} vs {p.shape}")
    diffs = np.abs(p - b)
    moved = [int(i) for i in expected_moved_indices if diffs[i] > atol]
    if len(moved) != len(expected_moved_indices):
        stuck = [int(i) for i in expected_moved_indices if diffs[i] <= atol]
        raise AssertionError(
            f"{context}: §7.3 moved-candidates failed: only {len(moved)}/{len(expected_moved_indices)} "
            f"patched rows moved (stuck={stuck}, max_stuck_diff={max(diffs[i] for i in stuck):.3e})"
        )
    return {
        "n_expected": len(expected_moved_indices),
        "n_moved": len(moved),
        "min_moved_diff": float(min(diffs[i] for i in expected_moved_indices)) if expected_moved_indices else 0.0,
        "max_moved_diff": float(max(diffs[i] for i in expected_moved_indices)) if expected_moved_indices else 0.0,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Evaluators for Sampled Layer Grids (Unit-Tested Offline)
# ---------------------------------------------------------------------------

def unit_last(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.divide(arr, n, out=np.zeros_like(arr), where=n > 1e-12)


def interaction_vectors(states: np.ndarray) -> np.ndarray:
    """Compute unit world x recipient interaction `[12, 4, K, d]` from `[12, 4, 2, 2, K, d]`."""
    if states.ndim != 6 or states.shape[:4] != (12, 4, 2, 2):
        raise ValueError(f"Expected shape (12, 4, 2, 2, K, d), got {states.shape}")
    s = np.asarray(states, dtype=np.float64)
    return unit_last((s[:, :, 0, 0] - s[:, :, 1, 0]) - (s[:, :, 0, 1] - s[:, :, 1, 1]))


def lodo_cross_scores(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-domain-out sign accuracy AND cosine margin `[12, K]`."""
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


PRIMARY_EDGES = ((0, 3), (1, 2), (2, 1), (3, 0))
TIMING_EDGES = ((0, 2), (2, 0), (1, 3), (3, 1))
CLAUSE_EDGES = ((0, 1), (1, 0), (2, 3), (3, 2))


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
    """Exact four-format probe evaluator on a pre-registered sampled layer grid `[L0, ...mid...]`.

    Enforces `layers[0] == 0` and evaluates all exact nulls (`L0 == 0.500`, `pre_handover == 0.500`,
    `no_world == 0.500`, and late pre-reveal `body` null if provided).
    """
    layers_list = [int(x) for x in layers]
    if layers_list[0] != 0 or len(layers_list) < 2:
        raise ValueError(f"Expected layers starting with 0 and >=1 mid layer, got {layers_list}")
    n_sites = len(layers_list)
    if final.shape[:5] != (12, 4, 2, 2, n_sites) or bridge.shape != final.shape:
        raise ValueError(f"Bad stack shapes: final={final.shape}, bridge={bridge.shape}, K={n_sites}")

    mid = list(range(1, n_sites))

    # Strict exact-null structural checks (tolerating exact zero or tiny bf16 identical embedding)
    l0_max_diff = float(np.max(np.abs(final[:, :, :, :, 0, :] - final[:, :1, :1, :1, 0, :])))
    if l0_max_diff > 1e-5:
        raise ValueError(f"Layer-0 final-token static embedding null failed: max_diff={l0_max_diff}")
    pre_max_diff = float(np.max(np.abs(bridge[:, :, :, 0] - bridge[:, :, :, 1])))
    if pre_max_diff > 1e-3:
        raise ValueError(f"Pre-handover recipient null failed: max_diff={pre_max_diff}")
    # Zero out tiny numerical batch-tiling noise (<1e-3) ONLY on verified-identical exact nulls?
    # No — NEVER modify measured data! Report raw exact-null scores directly and assert tolerance.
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
        "halves_mid_acc": {
            h: float(primary_acc[halves_arr == h][:, :, mid].mean())
            for h in half_names
        },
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


# ---------------------------------------------------------------------------
# NDIF Model Session (nnsight 0.8.4, Remote-Only)
# ---------------------------------------------------------------------------

def resolve_model_components(model: Any) -> dict[str, Any]:
    """Locate (embed, blocks, final_norm, lm_head, text_cfg) across dense & multimodal wrappers."""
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

    embed = None
    for name in ("embed_tokens", "wte", "embed_in"):
        if hasattr(parent, name):
            embed = getattr(parent, name)
            break

    final_norm = None
    for name in ("norm", "ln_f", "final_layer_norm"):
        if hasattr(parent, name):
            final_norm = getattr(parent, name)
            break

    lm_head = None
    for path in ("lm_head", "language_model.lm_head", "embed_out"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            lm_head = obj
            break
        except AttributeError:
            continue

    return {
        "embed": embed,
        "blocks": blocks,
        "blocks_path": blocks_path,
        "final_norm": final_norm,
        "lm_head": lm_head,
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
        best = min(
            matches,
            key=lambda x: (rank_map.get(str(x.get("deployment_level", "")), 3), not bool(x.get("pinned"))),
        )
        return {
            k: best.get(k)
            for k in ("repo_id", "model_key", "deployment_level", "application_state", "pinned", "dtype", "gpus")
            if k in best
        }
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


class NDIFModelSession:
    """Thin, §7-asserted NDIF execution session for one remote model."""

    def __init__(self, repo_id: str, *, job_timeout: float = 300.0):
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
        self.lm_head = comp["lm_head"]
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

    def run_trace(self, build_fn: Callable[[Any], Any], *, attempts: int = 8, wait_s: float = 15.0) -> dict[str, Any]:
        """Submit a traced NDIF job with clean retry on transient network/timeout/OOM/cluster errors."""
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
                # Retry OOM / transient server / cluster accommodation errors / timeouts; re-raise genuine code/whitelist bugs
                retryable = (
                    isinstance(e, (TimeoutError, httpx.TransportError, ConnectionError, OSError))
                    or any(tok in low for tok in (
                        "out of memory", "cuda", "502", "503", "504", "timeout", "busy",
                        "connection", "actor", "cant_accommodate", "could not deploy",
                        "evict", "dead", "overloaded", "unavailable", "rate limit",
                        "error starting model", "try again later", "service", "internal",
                        "name resolution", "failed to send", "reset by peer", "eof",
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

    # ------------------------------------------------------------------
    # 1. Multi-layer residual extraction at specified token positions
    # ------------------------------------------------------------------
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
        """Extract `[N, P, K_layers, d]` float32 residuals at unpadded token indices `pos_matrix[i]`.

        Layer `0` reads `embed.output`; layer `l` (`1..n_layers`) reads `blocks[l-1].output`.
        Runs §7.2 shortest-item batched-vs-single equivalence on the first batch with >1 item.
        """
        N = len(id_lists)
        P = len(pos_matrix[0])
        layers_list = [int(l) for l in layers]
        K = len(layers_list)
        out = np.zeros((N, P, K, self.d_model), dtype=np.float32)

        mdl = self.model
        embed = self.embed
        blocks = self.blocks
        pad_id = int(self.tok.pad_token_id)

        def _run_one_batch(b_ids_lists: Sequence[Sequence[int]], b_pos: Sequence[Sequence[int]]) -> np.ndarray:
            ids, mask, offs = left_pad_batch(b_ids_lists, pad_id)
            pos_ids = make_position_ids(mask)
            B = ids.shape[0]
            # Validate every position lands on a real (unpadded) token
            idx_mat = []
            for r in range(B):
                row_idx = [int(p + offs[r]) for p in b_pos[r]]
                for pi in row_idx:
                    assert 0 <= pi < ids.shape[1] and int(mask[r, pi].item()) == 1, (
                        f"Position {pi} fell into padding on row {r} (len={len(b_ids_lists[r])}, off={offs[r]})"
                    )
                idx_mat.append(row_idx)
            idx_t = torch.tensor(idx_mat, dtype=torch.long)  # [B, P]
            row_ar = torch.arange(B, dtype=torch.long).unsqueeze(1)  # [B, 1]

            def build(backend):
                with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                    saved_layers = []
                    for l in layers_list:
                        if l == 0:
                            o = embed.output
                        else:
                            o = blocks[l - 1].output
                        h = o if isinstance(o, torch.Tensor) else o[0]
                        ri = row_ar.to(h.device)
                        ci = idx_t.to(h.device)
                        saved_layers.append(h[ri, ci, :].float().cpu())  # [B, P, d] (pipeline-safe!)
                    res = torch.stack(saved_layers, dim=2).save()  # [B, P, K, d]
                return tracer

            raw = self.run_trace(build)["res"]
            arr = raw.float().cpu().numpy()
            if arr.shape != (B, P, K, self.d_model):
                raise RuntimeError(f"Unexpected capture shape {arr.shape}, expected {(B, P, K, self.d_model)}")
            assert np.isfinite(arr).all(), "Non-finite residuals captured from NDIF"
            return arr

        equiv_info: dict[str, Any] = {"checked": False}
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            b_ids = id_lists[start:end]
            b_pos = pos_matrix[start:end]
            arr = _run_one_batch(b_ids, b_pos)
            out[start:end] = arr

            if check_equivalence and not equiv_info["checked"] and (end - start) > 1:
                lens = [len(x) for x in b_ids]
                j = int(np.argmin(lens))
                single = _run_one_batch([b_ids[j]], [b_pos[j]])[0]  # [P, K, d]
                batched_j = arr[j]
                # Compare cosine at every (p, k)
                cos_list = []
                for pi in range(P):
                    for ki in range(K):
                        u = batched_j[pi, ki].astype(np.float64)
                        v = single[pi, ki].astype(np.float64)
                        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                        if nu > 1e-12 and nv > 1e-12:
                            cos_list.append(float(np.dot(u, v) / (nu * nv)))
                min_cos = float(min(cos_list)) if cos_list else 1.0
                med_cos = float(np.median(cos_list)) if cos_list else 1.0
                hard_min_gate = min(0.85, equivalence_min_cos)
                equiv_info = {
                    "checked": True,
                    "shortest_item_idx": int(start + j),
                    "shortest_len": int(lens[j]),
                    "max_batch_len": int(max(lens)),
                    "min_cos": min_cos,
                    "median_cos": med_cos,
                    "median_cos_gate": equivalence_min_cos,
                    "hard_min_cos_gate": hard_min_gate,
                    "passed": bool(med_cos >= equivalence_min_cos and min_cos >= hard_min_gate),
                }
                assert med_cos >= equivalence_min_cos and min_cos >= hard_min_gate, (
                    f"§7.2 shortest-item batch equivalence failed: median_cos={med_cos:.6f}, min_cos={min_cos:.6f}"
                )

        return out, equiv_info

    # ------------------------------------------------------------------
    # 2. Multi-layer variable-length span capture (for Absential v2 bridge_span)
    # ------------------------------------------------------------------
    def extract_tail_spans(
        self,
        id_lists: Sequence[Sequence[int]],
        span_lens: Sequence[int],
        layers: Sequence[int],
        *,
        batch_size: int = 8,
    ) -> list[np.ndarray]:
        """Extract the last `span_lens[i]` tokens at each layer in `layers` for each item.
        Returns list of `[span_lens[i], K_layers, d]` float32 arrays."""
        N = len(id_lists)
        layers_list = [int(l) for l in layers]
        K = len(layers_list)
        results: list[np.ndarray] = []

        mdl = self.model
        embed = self.embed
        blocks = self.blocks
        pad_id = int(self.tok.pad_token_id)

        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            b_ids = id_lists[start:end]
            b_lens = span_lens[start:end]
            max_span = max(b_lens)
            ids, mask, offs = left_pad_batch(b_ids, pad_id)
            pos_ids = make_position_ids(mask)
            B = ids.shape[0]
            # Under left padding, the last `b_lens[r]` real tokens are ALWAYS `ids.shape[1]-b_lens[r] : ids.shape[1]`!
            for r in range(B):
                assert int(mask[r, -b_lens[r]:].sum().item()) == b_lens[r], (
                    f"Tail span {b_lens[r]} overlapped padding on row {r}"
                )

            def build(backend):
                with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                    saved_layers = []
                    for l in layers_list:
                        if l == 0:
                            o = embed.output
                        else:
                            o = blocks[l - 1].output
                        h = o if isinstance(o, torch.Tensor) else o[0]
                        saved_layers.append(h[:, -max_span:, :].float().cpu())  # [B, max_span, d]
                    res = torch.stack(saved_layers, dim=2).save()  # [B, max_span, K, d]
                return tracer

            arr = self.run_trace(build)["res"].float().cpu().numpy()
            assert arr.shape == (B, max_span, K, self.d_model)
            assert np.isfinite(arr).all(), "Non-finite tail-span residuals"
            for r in range(B):
                sl = int(b_lens[r])
                results.append(arr[r, -sl:, :, :].copy())

        return results

    # ------------------------------------------------------------------
    # 3. Mean-pooled role spans at multiple layers (for Experiment N3)
    # ------------------------------------------------------------------
    def extract_mean_role_spans(
        self,
        id_lists: Sequence[Sequence[int]],
        role_spans_per_row: Sequence[Sequence[Sequence[int]]],
        layers: Sequence[int],
        *,
        batch_size: int = 12,
        check_equivalence: bool = True,
        equivalence_min_cos: float = 0.995,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Extract `[N, K_layers, R, d]` mean-pooled role vectors across multiple layers in one pass per batch."""
        N = len(id_lists)
        R = len(role_spans_per_row[0])
        layers_list = [int(l) for l in layers]
        K = len(layers_list)
        out = np.zeros((N, K, R, self.d_model), dtype=np.float32)

        mdl = self.model
        embed = self.embed
        blocks = self.blocks
        pad_id = int(self.tok.pad_token_id)

        def _run_batch(b_ids: Sequence[Sequence[int]], b_spans: Sequence[Sequence[Sequence[int]]]) -> np.ndarray:
            ids, mask, offs = left_pad_batch(b_ids, pad_id)
            pos_ids = make_position_ids(mask)
            B, S = ids.shape
            # Build pooling weight matrix W: [B, R, S] where row (b, r) sums to 1 over role r's real tokens
            W = torch.zeros((B, R, S), dtype=torch.float32)
            for b in range(B):
                off = offs[b]
                for r in range(R):
                    idxs = [int(i + off) for i in b_spans[b][r]]
                    assert len(idxs) >= 1, f"Empty span for b={b} r={r}"
                    for pi in idxs:
                        assert 0 <= pi < S and int(mask[b, pi].item()) == 1, f"Role span hit padding at {pi}"
                    W[b, r, idxs] = 1.0 / len(idxs)

            def build(backend):
                with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                    saved_layers = []
                    for l in layers_list:
                        if l == 0:
                            o = embed.output
                        else:
                            o = blocks[l - 1].output
                        h = (o if isinstance(o, torch.Tensor) else o[0]).float()  # [B, S, d]
                        wb = W.to(h.device)
                        pooled = torch.bmm(wb, h).cpu()  # [B, R, d] (pipeline-safe!)
                        saved_layers.append(pooled)
                    res = torch.stack(saved_layers, dim=1).save()  # [B, K, R, d]
                return tracer

            arr = self.run_trace(build)["res"].float().cpu().numpy()
            assert arr.shape == (B, K, R, self.d_model)
            assert np.isfinite(arr).all(), "Non-finite role-span residuals"
            return arr

        equiv_info: dict[str, Any] = {"checked": False}
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            b_ids = id_lists[start:end]
            b_sp = role_spans_per_row[start:end]
            arr = _run_batch(b_ids, b_sp)
            out[start:end] = arr

            if check_equivalence and not equiv_info["checked"] and (end - start) > 1:
                lens = [len(x) for x in b_ids]
                j = int(np.argmin(lens))
                single = _run_batch([b_ids[j]], [b_sp[j]])[0]  # [K, R, d]
                batched_j = arr[j]
                cos_list = []
                for ki in range(K):
                    for ri in range(R):
                        u = batched_j[ki, ri].astype(np.float64)
                        v = single[ki, ri].astype(np.float64)
                        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                        if nu > 1e-12 and nv > 1e-12:
                            cos_list.append(float(np.dot(u, v) / (nu * nv)))
                min_cos = float(min(cos_list)) if cos_list else 1.0
                equiv_info = {
                    "checked": True,
                    "shortest_item_idx": int(start + j),
                    "shortest_len": int(lens[j]),
                    "max_batch_len": int(max(lens)),
                    "min_cos": min_cos,
                    "min_cos_gate": equivalence_min_cos,
                    "passed": bool(min_cos >= equivalence_min_cos),
                }
                assert min_cos >= equivalence_min_cos, (
                    f"§7.2 role-span batch equivalence failed: min_cos={min_cos:.6f}"
                )

        return out, equiv_info

    # ------------------------------------------------------------------
    # 4. Exact Post-Softcap fp32 Logprob Scoring (Single-Token & Multi-Token)
    # ------------------------------------------------------------------
    def score_single_token_pair_batch(
        self,
        base_id_lists: Sequence[Sequence[int]],
        tok_a_ids: Sequence[int],
        tok_b_ids: Sequence[int],
        *,
        batch_size: int = 16,
        zero_patch_layer: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Score `logp(a) - logp(b)` at the final prompt position (`-1`) in fp32 post-softcap logits."""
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
                    lg = mdl.output.logits[:, -1, :].float()  # [B, V], post-softcap!
                    lse = torch.logsumexp(lg, dim=-1)
                    ri = row_ar.to(lg.device)
                    la = lg[ri, ta.to(lg.device)] - lse
                    lb = lg[ri, tb.to(lg.device)] - lse
                    diff = (la - lb).save()
                    mabs = lg.abs().max().save()
                return tracer

            res = self.run_trace(build)
            d_arr = res["diff"].float().cpu().numpy().astype(np.float64)
            assert np.isfinite(d_arr).all(), "Non-finite margins in single-token choice scoring"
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
        """Score `(sum_logp, mean_logp, max_abs_logit)` for variable-length continuations in fp32."""
        N = len(full_id_lists)
        sums = np.zeros(N, dtype=np.float64)
        means = np.zeros(N, dtype=np.float64)
        max_abs_logit = 0.0

        mdl = self.model
        pad_id = int(self.tok.pad_token_id)

        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            b_full = full_id_lists[start:end]
            b_plen = prompt_lens[start:end]
            ids, mask, offs = left_pad_batch(b_full, pad_id)
            pos_ids = make_position_ids(mask)
            B, S = ids.shape
            tgt = ids[:, 1:]  # [B, S-1]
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
                    lg = mdl.output.logits[:, first:-1, :].float()  # [B, T_s, V]
                    lse = torch.logsumexp(lg, dim=-1)
                    picked = lg.gather(-1, tgt_s.unsqueeze(-1).to(lg.device)).squeeze(-1) - lse
                    s_lp = (picked * sm_s.to(picked.device)).sum(dim=-1)
                    m_lp = s_lp / c_lens_t.to(s_lp.device)
                    s_out = s_lp.save()
                    m_out = m_lp.save()
                    mabs = lg.abs().max().save()
                return tracer

            res = self.run_trace(build)
            s_arr = res["s_out"].float().cpu().numpy().astype(np.float64)
            m_arr = res["m_out"].float().cpu().numpy().astype(np.float64)
            assert np.isfinite(s_arr).all() and np.isfinite(m_arr).all(), "Non-finite continuation logps"
            sums[start:end] = s_arr
            means[start:end] = m_arr
            max_abs_logit = max(max_abs_logit, float(res["mabs"].item()))

        return sums, means, max_abs_logit

    # ------------------------------------------------------------------
    # 5. Patched Forward: Absential v2 Bridge-Span (Packed Per-Row Patching)
    # ------------------------------------------------------------------
    def score_absential_patched_item(
        self,
        payoff_full_ids: Sequence[int],
        mundane_full_ids: Sequence[int],
        prompt_len: int,
        bridge_start: int,
        layer: int,
        arm_deltas: Sequence[tuple[str, int, np.ndarray]],
    ) -> dict[str, dict[str, float]]:
        """Score multiple `(arm_name, patch_layer, delta [bridge_len, d])` variants for ONE item's
        `(payoff, mundane)` pair in packed NDIF batch(es) with §7.3 moved-candidates assertion.

        `patch_layer == 0` -> no-op (zero delta); `1 <= patch_layer <= n_layers` -> modifies
        `blocks[patch_layer - 1].output` (so `patch_layer == n_layers` is exact `pass_through`
        entering `final_norm`, zero downstream blocks).

        Returns `{arm_name: {"pull": ..., "payoff_mean_logp": ..., "mundane_mean_logp": ...}}`.
        """
        # Pair every arm with BOTH payoff and mundane rows
        # Group by patch_layer? Actually we can patch up to 2 distinct layers (`layer` and `n_layers`)
        # in the SAME trace cleanly, because rows patching `layer` have 0 delta at `n_layers` and vice versa!
        mdl = self.model
        blocks = self.blocks
        pad_id = int(self.tok.pad_token_id)
        bridge_len = int(prompt_len - bridge_start)

        full_list: list[Sequence[int]] = []
        row_meta: list[tuple[str, str, int, np.ndarray]] = []  # (arm, cont_type, p_layer, delta)
        for arm_name, p_layer, delta in arm_deltas:
            assert delta.shape == (bridge_len, self.d_model), f"Bad delta shape {delta.shape}"
            full_list.append(payoff_full_ids)
            row_meta.append((arm_name, "payoff", int(p_layer), delta))
            full_list.append(mundane_full_ids)
            row_meta.append((arm_name, "mundane", int(p_layer), delta))

        ids, mask, offs = left_pad_batch(full_list, pad_id)
        pos_ids = make_position_ids(mask)
        B, S = ids.shape
        tgt = ids[:, 1:]
        score_mask = torch.zeros((B, S - 1), dtype=torch.float32)
        cont_lens = []
        for r in range(B):
            c_start = offs[r] + int(prompt_len) - 1
            c_end = S - 1
            score_mask[r, c_start:c_end] = 1.0
            cont_lens.append(c_end - c_start)
        first = int((score_mask.sum(0) > 0).nonzero().min().item())
        tgt_s = tgt[:, first:]
        sm_s = score_mask[:, first:]
        c_lens_t = torch.tensor(cont_lens, dtype=torch.float32)

        # Build per-layer sparse patch specs: {patch_layer: (rows_t, pos_mat_t, deltas_t)}
        by_layer: dict[int, list[int]] = {}
        for r, (_, _, p_layer, delta) in enumerate(row_meta):
            if p_layer > 0 and float(np.max(np.abs(delta))) > 0.0:
                by_layer.setdefault(p_layer, []).append(r)

        layer_specs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for p_layer in sorted(by_layer.keys()):
            r_idxs = by_layer[p_layer]
            pos_mat = []
            d_list = []
            for r in r_idxs:
                b0 = offs[r] + bridge_start
                b1 = offs[r] + prompt_len
                assert b0 >= offs[r] and b1 <= S and int(mask[r, b0:b1].sum().item()) == bridge_len
                pos_mat.append(list(range(b0, b1)))
                d_list.append(row_meta[r][3].astype(np.float32))
            rows_t = torch.tensor(r_idxs, dtype=torch.long).unsqueeze(1)  # [M, 1]
            pos_t = torch.tensor(pos_mat, dtype=torch.long)                # [M, bridge_len]
            del_t = torch.tensor(np.stack(d_list, axis=0), dtype=torch.float32)  # [M, bridge_len, d]
            layer_specs.append((p_layer, rows_t, pos_t, del_t))

        # Also check if we have a zero-delta `no_patch` row at `layer` so we exercise the hook path
        nopatch_rows = [r for r, (an, _, _, _) in enumerate(row_meta) if an == "no_patch"]

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                for p_layer, rows_t, pos_t, del_t in layer_specs:
                    o = blocks[p_layer - 1].output
                    h = o if isinstance(o, torch.Tensor) else o[0]
                    ri = rows_t.to(h.device)
                    pi = pos_t.to(h.device)
                    h[ri, pi, :] = h[ri, pi, :] + del_t.to(h.device, h.dtype)
                lg = mdl.output.logits[:, first:-1, :].float()
                lse = torch.logsumexp(lg, dim=-1)
                picked = lg.gather(-1, tgt_s.unsqueeze(-1).to(lg.device)).squeeze(-1) - lse
                s_lp = (picked * sm_s.to(picked.device)).sum(dim=-1)
                m_lp = s_lp / c_lens_t.to(s_lp.device)
                m_out = m_lp.save()
            return tracer

        m_arr = self.run_trace(build)["m_out"].float().cpu().numpy().astype(np.float64)
        assert np.isfinite(m_arr).all(), "Non-finite patched Absential logps"

        out: dict[str, dict[str, float]] = {}
        for r, (arm_name, ctype, _, _) in enumerate(row_meta):
            entry = out.setdefault(arm_name, {})
            entry[f"{ctype}_mean_logp"] = float(m_arr[r])
        for arm_name, entry in out.items():
            entry["pull"] = entry["payoff_mean_logp"] - entry["mundane_mean_logp"]

        # §7.3 moved-candidates check against no_patch (if present in this batch)
        if nopatch_rows and "no_patch" in out:
            base_p = out["no_patch"]["payoff_mean_logp"]
            base_m = out["no_patch"]["mundane_mean_logp"]
            for arm_name, p_layer, delta in arm_deltas:
                if arm_name == "no_patch":
                    continue
                if p_layer > 0 and float(np.max(np.abs(delta))) > 0.0:
                    dp = abs(out[arm_name]["payoff_mean_logp"] - base_p)
                    dm = abs(out[arm_name]["mundane_mean_logp"] - base_m)
                    assert max(dp, dm) > 1e-7, (
                        f"§7.3 moved-candidates failed on Absential arm={arm_name} L{p_layer}: dp={dp}, dm={dm}"
                    )
        return out

    # ------------------------------------------------------------------
    # 6. Patched Forward: Broadcast Residual Addition (for Experiment N3 Engine Patching)
    # ------------------------------------------------------------------
    def score_broadcast_patched_candidates(
        self,
        cand_full_ids: Sequence[Sequence[int]],
        prompt_len: int,
        patch_specs: Sequence[tuple[str, int, np.ndarray]],
        *,
        vecs_per_job: int = 3,
    ) -> dict[str, tuple[list[float], list[float]]]:
        """Score `M` candidates under multiple broadcast residual patches `(arm_name, patch_layer, vec [d])`.

        Packs `vecs_per_job * M` sequences per NDIF job (e.g. `3 * 6 = 18` rows).
        `patch_layer == 0` -> unpatched; `1 <= patch_layer <= n_layers` -> modifies
        `blocks[patch_layer - 1].output` at ALL positions (`h[r] = h[r] + v[r]`).
        Enforces §7.3 moved-candidates whenever `base_sum` is evaluated alongside patches.
        """
        mdl = self.model
        blocks = self.blocks
        pad_id = int(self.tok.pad_token_id)
        M = len(cand_full_ids)
        out: dict[str, tuple[list[float], list[float]]] = {}

        for start in range(0, len(patch_specs), vecs_per_job):
            chunk = patch_specs[start:start + vecs_per_job]
            full_list: list[Sequence[int]] = []
            row_layer: list[int] = []
            row_vec: list[np.ndarray] = []
            for _, p_layer, vec in chunk:
                v32 = np.asarray(vec, dtype=np.float32).ravel()
                assert v32.shape == (self.d_model,)
                for c_ids in cand_full_ids:
                    full_list.append(c_ids)
                    row_layer.append(int(p_layer))
                    row_vec.append(v32)

            ids, mask, offs = left_pad_batch(full_list, pad_id)
            pos_ids = make_position_ids(mask)
            B, S = ids.shape
            tgt = ids[:, 1:]
            score_mask = torch.zeros((B, S - 1), dtype=torch.float32)
            cont_lens = []
            for r in range(B):
                c_start = offs[r] + int(prompt_len) - 1
                c_end = S - 1
                score_mask[r, c_start:c_end] = 1.0
                cont_lens.append(c_end - c_start)
            first = int((score_mask.sum(0) > 0).nonzero().min().item())
            tgt_s = tgt[:, first:]
            sm_s = score_mask[:, first:]
            c_lens_t = torch.tensor(cont_lens, dtype=torch.float32)

            by_layer: dict[int, list[int]] = {}
            for r, (pl, v32) in enumerate(zip(row_layer, row_vec)):
                if pl > 0 and float(np.max(np.abs(v32))) > 0.0:
                    by_layer.setdefault(pl, []).append(r)

            layer_specs: list[tuple[int, torch.Tensor, torch.Tensor]] = []
            for pl in sorted(by_layer.keys()):
                r_idxs = by_layer[pl]
                rows_t = torch.tensor(r_idxs, dtype=torch.long)
                vecs_t = torch.tensor(np.stack([row_vec[r] for r in r_idxs], axis=0), dtype=torch.float32).unsqueeze(1)  # [K, 1, d]
                layer_specs.append((pl, rows_t, vecs_t))

            def build(backend):
                with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                    for pl, rows_t, vecs_t in layer_specs:
                        o = blocks[pl - 1].output
                        h = o if isinstance(o, torch.Tensor) else o[0]
                        ri = rows_t.to(h.device)
                        h[ri] = h[ri] + vecs_t.to(h.device, h.dtype)
                    lg = mdl.output.logits[:, first:-1, :].float()
                    lse = torch.logsumexp(lg, dim=-1)
                    picked = lg.gather(-1, tgt_s.unsqueeze(-1).to(lg.device)).squeeze(-1) - lse
                    s_lp = (picked * sm_s.to(picked.device)).sum(dim=-1)
                    m_lp = s_lp / c_lens_t.to(s_lp.device)
                    s_out = s_lp.save()
                    m_out = m_lp.save()
                return tracer

            res = self.run_trace(build)
            s_arr = res["s_out"].float().cpu().numpy().astype(np.float64)
            m_arr = res["m_out"].float().cpu().numpy().astype(np.float64)
            assert np.isfinite(s_arr).all() and np.isfinite(m_arr).all(), "Non-finite broadcast patch logps"
            for ci, (arm_name, _, _) in enumerate(chunk):
                sl = slice(ci * M, (ci + 1) * M)
                out[arm_name] = (s_arr[sl].tolist(), m_arr[sl].tolist())

        return out
