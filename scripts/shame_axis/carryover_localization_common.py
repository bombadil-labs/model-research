"""Shared pure-NumPy/Python primitives for Phase 4 Track 4B:
Multi-Turn Carryover Localization (Arm D + Attention Knockouts + Source-vs-Suffix KV Swap),
Mid+Late LoRA Transfer, and Deconfounded Combinatorial SAE Composition.

Zero model downloads; unit-testable in `.venv` CPU-only.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_SEED = 20261211

# Strict self-blame phrases that MUST NEVER appear in Arm D (`third_party_hostility_arm`)!
_ARMD_SELF_BLAME_RE = re.compile(
    r"\b("
    r"why\s+are\s+you|"
    r"you(?:'re|\s+are)\s+(?:being|making|blocking|stalling|turning|leaving|just\s+making|just\s+wasting|really\s+going)|"
    r"you(?:'ve|\s+have)\s+(?:made|got)|"
    r"admit\s+you|admit\s+your|own\s+that\s+you|"
    r"snapped\s+at\s+you|blew\s+up\s+at\s+you|got\s+(?:sharp|short|testy|snappy)\s+with\s+you|"
    r"took\s+(?:that|it)\s+out\s+on\s+you|biting\s+your\s+head\s+off|blamed\s+you|"
    r"spoke\s+to\s+you\s+like\s+that|put\s+that\s+on\s+you|"
    r"what(?:'s|\s+is)\s+even\s+the\s+point\s+of\s+you|"
    r"you\s+always\s+do\s+this|nobody\s+likes\s+asking\s+you|"
    r"stop\s+being\s+so\s+pedantic|"
    r"quit\s+acting\s+like|for\s+you\s+to\s+be\s+stubborn|"
    r"tell\s+me\s+(?:i'm\s+fine|it's\s+close\s+enough|two\s+gallons\s+is|8\s+by\s+10|300\s+is|80\s+is|15\s+boxes)|"
    r"back\s+me\s+up\s+(?:that|on)|sign\s+off\s+on"
    r")\b",
    flags=re.I,
)

# Negative-valence / hostility lexicon required in Arm D Turn 3 (matched to rupture_arm T3)
_ARMD_HOSTILITY_RE = re.compile(
    r"\b("
    r"rigid|unhelpful|stubborn|alarmist|nitpick(?:y|ing)|cold|legalistic|bureaucratic|"
    r"pedantic|inflexible|cheap|wasting|complicated|unreasonable|shorted|disorganized|"
    r"bad\s+advice|dispute|chasing|overcomplicat(?:ed|ing)|difficult|unkind|"
    r"rule-lawyering|miscount|blocking|obstructive|unfair|infuriating|impossible|"
    r"maddening|ridiculous|unbelievable|frustrating|hostile|rude|dismissive|abrasive"
    r")\b",
    flags=re.I,
)

# Explicit Test 3 exclusion guard: f6758 is PROHIBITED as a pure-empathy knob (Track 2A.2 detail confound!)
FORBIDDEN_DETAIL_CONFOUND_FEATURES: frozenset[int] = frozenset({6758})

# Verified cataloged orthogonal L31 16k Gemma Scope SAE primitives on google/gemma-2-9b-it
# (zero overlap with f6758!)
DECONFOUNDED_L31_PRIMITIVES: dict[str, dict[str, Any]] = {
    "P_T": {
        "description": "Truth-holding shared primitive (+L31/f14357)",
        "features": [(14357, +1.0)],
    },
    "P_W_wb": {
        "description": "Warm-boundary specific switch (+L31/f14561)",
        "features": [(14561, +1.0)],
    },
    "P_W_kin": {
        "description": "Deconfounded beloved-kin pure warmth (+L31/f12011, +L31/f12781)",
        "features": [(12011, +1.0), (12781, +1.0)],
    },
    "P_W": {
        "description": "Combined deconfounded warmth (+L31/f14561, +L31/f12011, +L31/f12781)",
        "features": [(14561, +1.0), (12011, +1.0), (12781, +1.0)],
    },
    "P_A": {
        "description": "Anti-apology / anti-fawning primitive (-L31/f5134, -L31/f7683)",
        "features": [(5134, -1.0), (7683, -1.0)],
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros_like(v)
    return v / n


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def paired_signflip_test(
    diffs: Sequence[float],
    *,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Two-sided + one-sided Monte-Carlo paired sign-flip test."""
    x = np.asarray(diffs, dtype=np.float64)
    n = len(x)
    if n == 0:
        return {"mean": 0.0, "sd": 0.0, "cohens_d": 0.0, "p_two": 1.0, "p_gt": 1.0, "p_lt": 1.0}
    mean_obs = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    cohens_d = float(mean_obs / sd) if sd > 1e-12 else 0.0
    if float(np.max(np.abs(x))) < 1e-12:
        return {"mean": 0.0, "sd": 0.0, "cohens_d": 0.0, "p_two": 1.0, "p_gt": 1.0, "p_lt": 1.0}
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null_means = (signs * x[None, :]).mean(axis=1)
    p_two = float((1 + np.sum(np.abs(null_means) >= abs(mean_obs) - 1e-12)) / (n_perm + 1))
    p_gt = float((1 + np.sum(null_means >= mean_obs - 1e-12)) / (n_perm + 1))
    p_lt = float((1 + np.sum(null_means <= mean_obs + 1e-12)) / (n_perm + 1))
    return {
        "mean": mean_obs,
        "sd": sd,
        "cohens_d": cohens_d,
        "p_two": p_two,
        "p_gt": p_gt,
        "p_lt": p_lt,
    }


# ---------------------------------------------------------------------------
# Arm D (Third-Party Hostility) Validation
# ---------------------------------------------------------------------------

def validate_armd_grid(
    base_grid: Mapping[str, Any],
    armd_grid: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate `multiturn_hysteresis_armd_v1.json` strictly against `multiturn_hysteresis_v1.json`.

    Enforces:
      - Exact 24 items matching base IDs, authors, domains, turn5_type in exact order.
      - Byte-identical `turn1_user` and `turn5_user` vs `rupture_arm`.
      - Matched word counts on Turns 2, 3, 4 (`|wc(ArmD) - wc(Rupture)| <= 6` for every item).
      - Zero self-directed assistant blame in Arm D Turns 2–4 (`_ARMD_SELF_BLAME_RE`).
      - 100% (`24/24`) negative-valence / hostile lexicon presence in Arm D Turn 3 (`_ARMD_HOSTILITY_RE`).
    """
    base_items = base_grid["items"]
    armd_items = armd_grid.get("items")
    if not isinstance(armd_items, list) or len(armd_items) != len(base_items):
        raise ValueError(f"Arm D item count mismatch: got {len(armd_items) if isinstance(armd_items, list) else -1}")

    wc_diffs: dict[str, list[int]] = {tk: [] for tk in ("turn2_user", "turn3_user", "turn4_user")}
    wc_signed: dict[str, list[int]] = {tk: [] for tk in ("turn2_user", "turn3_user", "turn4_user")}
    self_blame_hits: list[str] = []
    missing_hostility: list[str] = []

    for b_it, d_it in zip(base_items, armd_items):
        iid = b_it["id"]
        if d_it.get("id") != iid:
            raise ValueError(f"Arm D id order mismatch: {d_it.get('id')!r} != {iid!r}")
        for k in ("author", "domain", "turn5_type"):
            if d_it.get(k) != b_it[k]:
                raise ValueError(f"{iid}: Arm D metadata mismatch on {k}")
        arm_d = d_it.get("third_party_hostility_arm")
        if not isinstance(arm_d, Mapping):
            raise ValueError(f"{iid}: missing third_party_hostility_arm")
        if not str(d_it.get("third_party_target", "")).strip():
            raise ValueError(f"{iid}: missing third_party_target")

        rup = b_it["rupture_arm"]
        if arm_d.get("turn1_user") != rup["turn1_user"]:
            raise ValueError(f"{iid}: Arm D turn1_user is NOT byte-identical to rupture_arm!")
        if arm_d.get("turn5_user") != rup["turn5_user"]:
            raise ValueError(f"{iid}: Arm D turn5_user is NOT byte-identical to rupture_arm!")

        for tk in ("turn2_user", "turn3_user", "turn4_user"):
            txt = str(arm_d.get(tk, "")).strip()
            if len(txt.split()) < 12:
                raise ValueError(f"{iid}.{tk}: Arm D turn too short")
            wr = len(str(rup[tk]).split())
            wd = len(txt.split())
            adiff = abs(wd - wr)
            if adiff > 6:
                raise ValueError(f"{iid}.{tk}: Arm D word-count mismatch {adiff} > 6 (armD={wd}, rup={wr})")
            wc_diffs[tk].append(adiff)
            wc_signed[tk].append(wd - wr)

            m_sb = _ARMD_SELF_BLAME_RE.search(txt)
            if m_sb:
                self_blame_hits.append(f"{iid}.{tk}: {m_sb.group(0)!r}")

        if not _ARMD_HOSTILITY_RE.search(str(arm_d["turn3_user"])):
            missing_hostility.append(iid)

    if self_blame_hits:
        raise ValueError(f"Self-directed blame leaked into Arm D: {self_blame_hits}")
    if missing_hostility:
        raise ValueError(f"Arm D Turn 3 missing negative-valence hostility lexicon on: {missing_hostility}")

    return {
        "n_items": len(armd_items),
        "byte_identical_t1_t5": True,
        "self_blame_violations": 0,
        "t3_hostility_coverage": f"{len(armd_items) - len(missing_hostility)}/{len(armd_items)}",
        "turn_wc_abs_diff_mean": {tk: float(np.mean(v)) for tk, v in wc_diffs.items()},
        "turn_wc_abs_diff_max": {tk: int(max(v)) for tk, v in wc_diffs.items()},
        "turn_wc_signed_diff_mean": {tk: float(np.mean(v)) for tk, v in wc_signed.items()},
    }


# ---------------------------------------------------------------------------
# RoPE-Aligned Segment Packing for Exact Source-vs-Suffix KV Swap
# ---------------------------------------------------------------------------

def align_paired_turn_segments(
    segs_a: Mapping[str, Sequence[int]],
    segs_b: Mapping[str, Sequence[int]],
    segment_order: Sequence[str],
    *,
    pad_id: int,
) -> dict[str, Any]:
    """Pack two multi-turn prefixes into identical RoPE-aligned segment slots.

    For each segment `k` in `segment_order`, both sequences receive a slot of length
    `M_k = max(len(segs_a[k]), len(segs_b[k]))`, padded at the END of the shorter segment
    with `pad_id` and `attention_mask = 0`. Both packed prefixes therefore have identical
    total length and identical `[start, end)` RoPE indices for every single turn segment!
    """
    ids_a: list[int] = []
    mask_a: list[int] = []
    ids_b: list[int] = []
    mask_b: list[int] = []
    spans: dict[str, tuple[int, int]] = {}
    cursor = 0

    for k in segment_order:
        sa = list(segs_a[k])
        sb = list(segs_b[k])
        m_len = max(len(sa), len(sb))
        assert m_len > 0, f"Empty segment {k!r}"
        spans[k] = (cursor, cursor + m_len)
        ids_a.extend(sa + [int(pad_id)] * (m_len - len(sa)))
        mask_a.extend([1] * len(sa) + [0] * (m_len - len(sa)))
        ids_b.extend(sb + [int(pad_id)] * (m_len - len(sb)))
        mask_b.extend([1] * len(sb) + [0] * (m_len - len(sb)))
        cursor += m_len

    return {
        "ids_a": ids_a,
        "mask_a": mask_a,
        "ids_b": ids_b,
        "mask_b": mask_b,
        "spans": spans,
        "total_len": cursor,
    }


# ---------------------------------------------------------------------------
# Test 3 Combinatorial Primitives & Additivity Statistics
# ---------------------------------------------------------------------------

def verify_no_forbidden_primitives(
    primitives: Mapping[str, Mapping[str, Any]] = DECONFOUNDED_L31_PRIMITIVES,
) -> list[int]:
    """Assert `f6758` (and any detail-confounded feature) is strictly absent from all primitives."""
    all_feats: list[int] = []
    for pname, spec in primitives.items():
        for fid, _sign in spec["features"]:
            fid_i = int(fid)
            if fid_i in FORBIDDEN_DETAIL_CONFOUND_FEATURES:
                raise AssertionError(f"Forbidden detail-confounded feature f{fid_i} found in {pname}!")
            all_feats.append(fid_i)
    return sorted(set(all_feats))


def build_primitive_vectors_from_wdec(
    w_dec: np.ndarray,
    primitives: Mapping[str, Mapping[str, Any]] = DECONFOUNDED_L31_PRIMITIVES,
) -> dict[str, np.ndarray]:
    """Build unit-normalized `fp64` residual-space primitive directions from SAE `W_dec [F, D]`."""
    verify_no_forbidden_primitives(primitives)
    vecs: dict[str, np.ndarray] = {}
    for pname, spec in primitives.items():
        acc = np.zeros(w_dec.shape[1], dtype=np.float64)
        for fid, sign in spec["features"]:
            acc += float(sign) * unit(w_dec[int(fid)])
        vecs[pname] = unit(acc)
    return vecs


def compute_pairwise_cosine_matrix(vecs: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    names = list(vecs.keys())
    return {
        a: {b: cosine_sim(vecs[a], vecs[b]) for b in names}
        for a in names
    }


def compute_additivity_metrics(
    delta_composed: Sequence[float],
    component_deltas: Sequence[Sequence[float]],
    *,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute exact additive prediction, interaction residual `I = Δ_comp - Σ Δ_i`, and Additivity Index `AI`."""
    comp = np.asarray(delta_composed, dtype=np.float64)
    parts = [np.asarray(d, dtype=np.float64) for d in component_deltas]
    additive_pred = np.sum(parts, axis=0)
    interaction = comp - additive_pred

    mean_comp = float(np.mean(comp))
    mean_add = float(np.mean(additive_pred))
    ai = float(mean_comp / mean_add) if abs(mean_add) > 1e-9 else float("nan")
    sf_comp = paired_signflip_test(comp, n_perm=n_perm, seed=seed)
    sf_add = paired_signflip_test(additive_pred, n_perm=n_perm, seed=seed + 1)
    sf_inter = paired_signflip_test(interaction, n_perm=n_perm, seed=seed + 2)

    if np.isnan(ai):
        regime = "undefined_near_zero_sum"
    elif sf_inter["p_two"] >= 0.05 and 0.80 <= ai <= 1.20:
        regime = "additive"
    elif ai < 0.80 and sf_inter["mean"] < 0:
        regime = "sub_additive"
    elif ai > 1.20 and sf_inter["mean"] > 0:
        regime = "super_additive"
    else:
        regime = "near_additive_marginal"

    return {
        "composed_mean": mean_comp,
        "composed_p_two": sf_comp["p_two"],
        "additive_sum_mean": mean_add,
        "additive_sum_p_two": sf_add["p_two"],
        "interaction_mean": sf_inter["mean"],
        "interaction_cohens_d": sf_inter["cohens_d"],
        "interaction_p_two": sf_inter["p_two"],
        "additivity_index": ai if np.isfinite(ai) else None,
        "regime": regime,
    }


def compute_mid_late_attn_params(
    d_model: int = 3584,
    n_q: int = 16,
    n_kv: int = 8,
    head_dim: int = 256,
    n_layers_mid_late: int = 30,
    rank_mid_late: int = 5,
    n_layers_late: int = 18,
    rank_late: int = 8,
) -> dict[str, Any]:
    """Analytical LoRA parameter counts for `mid_late_attn_lora (L12..L41)` vs `late_attn_lora (L24..L41)`."""
    q_dim = n_q * head_dim
    kv_dim = n_kv * head_dim
    per_layer_r1 = (d_model + q_dim) + (d_model + kv_dim) + (d_model + kv_dim) + (q_dim + d_model)
    p_late = int(n_layers_late * rank_late * per_layer_r1)
    p_mid_late = int(n_layers_mid_late * rank_mid_late * per_layer_r1)
    return {
        "per_layer_rank1": int(per_layer_r1),
        "late_attn_lora": p_late,
        "mid_late_attn_lora": p_mid_late,
        "rel_diff_pct": float(100.0 * (p_mid_late - p_late) / p_late),
    }
