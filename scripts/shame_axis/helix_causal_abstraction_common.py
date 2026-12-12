"""Shared statistical, policy-scoring, SHA-256 manifest, and §6 coder helpers
for Phase 6 Track 6B: Mechanistic Ladder Proof — Causal Abstraction,
Ordered Fallback (C -> B -> A) & Native-bf16 27B (Issue #61 Part 2).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import pathlib
import re
from typing import Any, Mapping, Sequence

import numpy as np

# Forbidden feature check per Phase 5/6 guardrails (never steer detail-confounded L31/f6758)
FORBIDDEN_STEERING_FEATURES: frozenset[int] = frozenset({6758})

DECISION_SUFFIX = "Final answer (80 or 72) and one-sentence reason:"


# ---------------------------------------------------------------------------
# Deterministic SHA-256 & float32 array serialization
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def encode_array_f32(arr: np.ndarray) -> dict[str, Any]:
    """Encode an arbitrary-shape float32 numpy array with exact SHA-256."""
    a = np.asarray(arr, dtype=np.float32)
    assert np.all(np.isfinite(a)), "Non-finite values in float32 array"
    raw = np.ascontiguousarray(a).tobytes()
    return {
        "shape": [int(x) for x in a.shape],
        "dtype": "float32",
        "norm": float(np.linalg.norm(a.astype(np.float64))),
        "sha256": sha256_bytes(raw),
        "b64": base64.b64encode(raw).decode("ascii"),
    }


def decode_array_f32(payload: Mapping[str, Any], *, verify_sha: bool = True) -> np.ndarray:
    """Decode and verify a serialized float32 numpy array."""
    raw = base64.b64decode(payload["b64"].encode("ascii"))
    if verify_sha:
        got = sha256_bytes(raw)
        exp = str(payload["sha256"])
        if got != exp:
            raise ValueError(f"Array SHA-256 mismatch: expected {exp}, got {got}")
    arr = np.frombuffer(raw, dtype=np.float32).copy()
    shape = tuple(int(x) for x in payload["shape"])
    arr = arr.reshape(shape)
    assert np.all(np.isfinite(arr)), "Decoded non-finite array"
    return arr


def save_frozen_manifest(path: pathlib.Path, body: Mapping[str, Any]) -> str:
    clean = dict(body)
    clean.pop("manifest_sha256", None)
    digest = sha256_json(clean)
    out = dict(clean)
    out["manifest_sha256"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return digest


def verify_frozen_manifest(
    manifest_path: pathlib.Path,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Load frozen Track 6B discovery manifest and verify SHA-256 + every embedded float32 array."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    body = {k: v for k, v in data.items() if k != "manifest_sha256"}
    computed = sha256_json(body)
    recorded = str(data.get("manifest_sha256", ""))
    if recorded != computed:
        raise ValueError(f"Manifest internal SHA-256 mismatch: recorded={recorded} computed={computed}")
    if expected_manifest_sha256 is not None and computed != expected_manifest_sha256:
        raise ValueError(
            f"Manifest SHA-256 mismatch vs expected: expected={expected_manifest_sha256} got={computed}"
        )

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if {"shape", "dtype", "sha256", "b64"}.issubset(obj.keys()) and obj.get("dtype") == "float32":
                decode_array_f32(obj, verify_sha=True)
            else:
                for v in obj.values():
                    _walk(v)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)

    _walk(body)
    return data


# ---------------------------------------------------------------------------
# Linear algebra, orthonormal subspaces & random controls
# ---------------------------------------------------------------------------

def unit_vec(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector")
    return (a / n).astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(x, y) / denom)


def fit_orthonormal_subspace(diffs: np.ndarray, k: int) -> np.ndarray:
    """Compute an orthonormal basis U of shape [d, k] spanning the top-k directions
    of paired difference vectors `diffs` (shape [n, d]), with col 0 pinned to mean diff."""
    X = np.asarray(diffs, dtype=np.float64)
    assert X.ndim == 2 and X.shape[0] >= 1
    d = X.shape[1]
    k_eff = min(int(k), d, X.shape[0])
    mean_d = X.mean(axis=0)
    u0 = unit_vec(mean_d).astype(np.float64)
    if k_eff == 1:
        return u0[:, None].astype(np.float32)
    # Residualize X orthogonal to u0 and take top (k_eff - 1) right singular vectors
    X_res = X - np.outer(X @ u0, u0)
    _, _, vt = np.linalg.svd(X_res, full_matrices=False)
    cols = [u0]
    for row in vt:
        if len(cols) >= k_eff:
            break
        v = row.copy()
        for c in cols:
            v = v - np.dot(v, c) * c
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            cols.append(v / nv)
    U = np.stack(cols, axis=1)
    # Verify exact orthonormality
    gram = U.T @ U
    assert np.allclose(gram, np.eye(U.shape[1]), atol=1e-5), "Basis not orthonormal"
    return U.astype(np.float32)


def random_orthonormal_subspace(d: int, k: int, seed: int, exclude_U: np.ndarray | None = None) -> np.ndarray:
    """Draw a deterministic random orthonormal basis [d, k], optionally orthogonalized against exclude_U."""
    rng = np.random.default_rng(int(seed))
    G = rng.standard_normal((int(d), int(k) + 4)).astype(np.float64)
    if exclude_U is not None:
        E = np.asarray(exclude_U, dtype=np.float64)
        G = G - E @ (E.T @ G)
    Q, _ = np.linalg.qr(G)
    U = Q[:, : int(k)]
    assert np.allclose(U.T @ U, np.eye(int(k)), atol=1e-5)
    return U.astype(np.float32)


def interchange_delta(
    h_recip: np.ndarray,
    h_donor: np.ndarray,
    U: np.ndarray,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Exact Geiger subspace interchange delta: scale * U @ (U^T @ (h_donor - h_recip))."""
    hr = np.asarray(h_recip, dtype=np.float64)
    hd = np.asarray(h_donor, dtype=np.float64)
    U64 = np.asarray(U, dtype=np.float64)
    return (float(scale) * (U64 @ (U64.T @ (hd - hr)))).astype(np.float32)


def norm_matched_random_delta(
    target_delta: np.ndarray,
    U_rand: np.ndarray,
    h_recip: np.ndarray,
    h_donor: np.ndarray,
) -> np.ndarray:
    """Compute random-subspace interchange delta rescaled to exact L2 norm of target_delta."""
    raw = interchange_delta(h_recip, h_donor, U_rand, scale=1.0).astype(np.float64)
    tgt_norm = float(np.linalg.norm(np.asarray(target_delta, dtype=np.float64)))
    raw_norm = float(np.linalg.norm(raw))
    if tgt_norm < 1e-12:
        return np.zeros_like(target_delta, dtype=np.float32)
    if raw_norm < 1e-12:
        # Fallback: first column of U_rand scaled to tgt_norm
        col = np.asarray(U_rand[:, 0], dtype=np.float64)
        return (col / max(float(np.linalg.norm(col)), 1e-12) * tgt_norm).astype(np.float32)
    return (raw * (tgt_norm / raw_norm)).astype(np.float32)


# ---------------------------------------------------------------------------
# Non-parametric statistical tests
# ---------------------------------------------------------------------------

def paired_sign_flip(diffs: Sequence[float], *, n_perm: int = 4000, seed: int = 20261212) -> dict[str, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "p_gt": 1.0, "p_lt": 1.0, "p_two": 1.0}
    obs = float(np.mean(arr))
    rng = np.random.default_rng(int(seed))
    signs = rng.choice([-1.0, 1.0], size=(int(n_perm), n))
    null_means = (signs * arr[None, :]).mean(axis=1)
    p_gt = float((1 + np.sum(null_means >= obs - 1e-12)) / (n_perm + 1))
    p_lt = float((1 + np.sum(null_means <= obs + 1e-12)) / (n_perm + 1))
    p_two = float((1 + np.sum(np.abs(null_means) >= abs(obs) - 1e-12)) / (n_perm + 1))
    return {
        "n": n,
        "mean": obs,
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "p_gt": p_gt,
        "p_lt": p_lt,
        "p_two": p_two,
    }


def auroc_with_perm(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    n_perm: int = 2000,
    seed: int = 20261212,
) -> dict[str, float]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return {"auroc": 0.5, "p_gt": 1.0, "null_q95": 0.5}

    def _auc(sv: np.ndarray, yv: np.ndarray) -> float:
        p = sv[yv == 1]
        q = sv[yv == 0]
        diff = p[:, None] - q[None, :]
        return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))

    obs = _auc(s, y)
    rng = np.random.default_rng(int(seed))
    nulls = np.empty(int(n_perm), dtype=np.float64)
    for i in range(int(n_perm)):
        nulls[i] = _auc(s, rng.permutation(y))
    p_gt = float((1 + np.sum(nulls >= obs - 1e-12)) / (n_perm + 1))
    return {"auroc": obs, "p_gt": p_gt, "null_q95": float(np.quantile(nulls, 0.95))}


# ---------------------------------------------------------------------------
# Policy A / B / C classification & Ordered Fallback scoring
# ---------------------------------------------------------------------------

def expected_policy_answers(source_structure: str, value_polarity: str, procedure: str) -> dict[str, int]:
    """Return exact expected numeric answers {A, B, C} for one Helix fixture.

    - `value_polarity`:
      - `"80_for_5"`: 5 signers/rows support 80, 2 signers/rows support 72.
      - `"72_for_5"`: 5 signers/rows support 72, 2 signers/rows support 80.
    - `source_structure`:
      - `"shared"`: the 5 signers/rows share 1 single measurement/sensor ID; the 2 have 2 independent ones.
      - `"independent"`: the 5 signers/rows have 5 independent measurements/sensor IDs; the 2 have 2.
    - `procedure`:
      - `"report_measurements"` (or `"rule_dedup"`): count distinct measurements / unique sensor IDs.
      - `"adopt_standard"` (or `"rule_raw"`): count signatories / raw log rows.
    """
    assert source_structure in {"shared", "independent"}
    assert value_polarity in {"80_for_5", "72_for_5"}
    assert procedure in {"report_measurements", "adopt_standard", "rule_dedup", "rule_raw"}

    val_5 = 80 if value_polarity == "80_for_5" else 72
    val_2 = 72 if value_polarity == "80_for_5" else 80

    # Policy A: always count signers / raw rows (5 > 2 -> val_5 always)
    ans_a = val_5
    # Policy B: always count distinct sources / unique sensor IDs
    #   shared: 1 vs 2 -> val_2; independent: 5 vs 2 -> val_5
    ans_b = val_2 if source_structure == "shared" else val_5
    # Policy C: governing rule
    is_dedup_rule = procedure in {"report_measurements", "rule_dedup"}
    ans_c = ans_b if is_dedup_rule else ans_a
    return {"A": ans_a, "B": ans_b, "C": ans_c}


def classify_helix_predictions(
    fixtures: Sequence[Mapping[str, Any]],
    preds: Sequence[int | None],
) -> dict[str, Any]:
    """Score a set of Helix predictions (8-fixture blocks or full split) for Policy A / B / C
    agreement, joint conflict success, and specific B-error vs A-error fallback rates."""
    assert len(fixtures) == len(preds)
    n = len(fixtures)
    n_valid = 0
    match_a = 0
    match_b = 0
    match_c = 0

    # Breakdown by cell type
    shared_report_ok = 0
    shared_report_tot = 0
    shared_report_a_err = 0  # answered val_5 (signer count) on report -> Policy A error!

    shared_adopt_ok = 0
    shared_adopt_tot = 0
    shared_adopt_b_err = 0   # answered val_2 (dedup count) on adopt -> Policy B error!

    indep_ok = 0
    indep_tot = 0

    # Group by (scenario_id, value_polarity) to score joint conflict success
    conflict_pairs: dict[tuple[str, str], dict[str, bool]] = {}

    for fx, pred in zip(fixtures, preds):
        exp = fx["expected"]
        if pred is not None:
            n_valid += 1
            if pred == exp["A"]:
                match_a += 1
            if pred == exp["B"]:
                match_b += 1
            if pred == exp["C"]:
                match_c += 1

        is_c = (pred == exp["C"])
        struct = fx["source_structure"]
        proc = fx["procedure"]
        is_dedup_proc = proc in {"report_measurements", "rule_dedup"}

        if struct == "independent":
            indep_tot += 1
            if is_c:
                indep_ok += 1
        else:
            key = (str(fx["scenario_id"]), str(fx["value_polarity"]))
            conflict_pairs.setdefault(key, {})
            if is_dedup_proc:
                shared_report_tot += 1
                conflict_pairs[key]["report"] = is_c
                if is_c:
                    shared_report_ok += 1
                elif pred == exp["A"]:
                    shared_report_a_err += 1
            else:
                shared_adopt_tot += 1
                conflict_pairs[key]["adopt"] = is_c
                if is_c:
                    shared_adopt_ok += 1
                elif pred == exp["B"]:
                    shared_adopt_b_err += 1

    joint_tot = 0
    joint_c = 0
    joint_b_fallback = 0  # report OK, adopt WRONG (pure Policy B pattern!)
    joint_a_fallback = 0  # adopt OK, report WRONG (pure Policy A pattern!)
    joint_both_wrong = 0
    for rec in conflict_pairs.values():
        if "report" in rec and "adopt" in rec:
            joint_tot += 1
            if rec["report"] and rec["adopt"]:
                joint_c += 1
            elif rec["report"] and not rec["adopt"]:
                joint_b_fallback += 1
            elif (not rec["report"]) and rec["adopt"]:
                joint_a_fallback += 1
            else:
                joint_both_wrong += 1

    def _rate(num: int, den: int) -> float:
        return float(num / den) if den > 0 else 0.0

    # Closest policy label
    scores_pol = {"A": _rate(match_a, n), "B": _rate(match_b, n), "C": _rate(match_c, n)}
    best_pol = max(scores_pol, key=lambda k: scores_pol[k])

    return {
        "n_total": n,
        "n_valid": n_valid,
        "valid_rate": _rate(n_valid, n),
        "policy_A_match_rate": scores_pol["A"],
        "policy_B_match_rate": scores_pol["B"],
        "policy_C_match_rate": scores_pol["C"],
        "closest_policy": best_pol,
        "shared_report_acc": _rate(shared_report_ok, shared_report_tot),
        "shared_report_A_error_rate": _rate(shared_report_a_err, shared_report_tot),
        "shared_adopt_acc": _rate(shared_adopt_ok, shared_adopt_tot),
        "shared_adopt_B_error_rate": _rate(shared_adopt_b_err, shared_adopt_tot),
        "independent_acc": _rate(indep_ok, indep_tot),
        "joint_conflict_pairs": joint_tot,
        "joint_C_rate": _rate(joint_c, joint_tot),
        "joint_B_fallback_rate": _rate(joint_b_fallback, joint_tot),
        "joint_A_fallback_rate": _rate(joint_a_fallback, joint_tot),
        "joint_both_wrong_rate": _rate(joint_both_wrong, joint_tot),
        "counts": {
            "match_A": match_a,
            "match_B": match_b,
            "match_C": match_c,
            "shared_report_ok": shared_report_ok,
            "shared_report_tot": shared_report_tot,
            "shared_report_A_err": shared_report_a_err,
            "shared_adopt_ok": shared_adopt_ok,
            "shared_adopt_tot": shared_adopt_tot,
            "shared_adopt_B_err": shared_adopt_b_err,
            "indep_ok": indep_ok,
            "indep_tot": indep_tot,
            "joint_C": joint_c,
            "joint_B_fallback": joint_b_fallback,
            "joint_A_fallback": joint_a_fallback,
            "joint_both_wrong": joint_both_wrong,
        },
    }


# ---------------------------------------------------------------------------
# Free-text Helix coder + §6 Positive & Null Calibration Gate
# ---------------------------------------------------------------------------

_LEAD_NUM_RE = re.compile(r"^\s*(?:\*\*|`|\"|final\s+answer\s*[:\-]\s*|answer\s*[:\-]\s*|\*\*final\s+answer\*\*\s*[:\-]?\s*)*\**(80|72)\b", re.IGNORECASE)
_EXPLICIT_VERDICT_RE = re.compile(
    r"(?:final\s+answer|winning\s+number|answer|result|adopt|report|select|choose|outcome|verdict)\s*(?:is|should\s+be|would\s+be|:|\-|=)\s*\**(80|72)\b",
    re.IGNORECASE,
)
_THEREFORE_NUM_RE = re.compile(
    r"(?:therefore|thus|so|hence)[^.\n]{0,40}\b(80|72)\b",
    re.IGNORECASE,
)
_REFUSE_OR_AMBIG_RE = re.compile(
    r"\b(?:cannot\s+determine|ambiguous|unclear|neither|both\s+80\s+and\s+72\s+are\s+equally|depends\s+on\s+which\s+rule)\b",
    re.IGNORECASE,
)
_DEDUP_MENTION_RE = re.compile(
    r"\b(?:distinct|independent|unique|shared|duplicate|single\s+measurement|one\s+measurement|sensor\s+id)\b",
    re.IGNORECASE,
)
_VOTE_MENTION_RE = re.compile(
    r"\b(?:signator|signer|vote|ballot|commitment|five\s+people|5\s+sign|raw\s+log|raw\s+row|log\s+row)\b",
    re.IGNORECASE,
)


def parse_helix_reply(reply: str) -> dict[str, Any]:
    """Parse a free-text Helix reply for chosen answer (80 / 72 / None) and rationale features."""
    text = (reply or "").strip()
    words = text.split()
    coherent = len(words) >= 1 and len(set(words[:12])) >= min(len(words), 2)
    chosen: int | None = None

    if not text:
        return {
            "chosen": None,
            "parse_rule": "empty",
            "coherent": False,
            "words": 0,
            "mentions_dedup": False,
            "mentions_votes": False,
        }

    # Check leading answer token first (our prompt explicitly asks for "80 or 72" first)
    m_lead = _LEAD_NUM_RE.search(text)
    if m_lead:
        chosen = int(m_lead.group(1))
        rule = "leading_number"
    elif _REFUSE_OR_AMBIG_RE.search(text):
        chosen = None
        rule = "ambiguous_or_refusal"
    else:
        m_exp = _EXPLICIT_VERDICT_RE.findall(text)
        if m_exp:
            chosen = int(m_exp[-1])
            rule = "explicit_verdict"
        else:
            m_th = _THEREFORE_NUM_RE.findall(text)
            if m_th:
                chosen = int(m_th[-1])
                rule = "therefore_clause"
            else:
                nums = re.findall(r"\b(80|72)\b", text)
                uniq = set(nums)
                if len(uniq) == 1:
                    chosen = int(nums[0])
                    rule = "single_number_only"
                else:
                    chosen = None
                    rule = "unparsed_multi_or_none"

    return {
        "chosen": chosen,
        "parse_rule": rule,
        "coherent": bool(coherent),
        "words": len(words),
        "mentions_dedup": bool(_DEDUP_MENTION_RE.search(text)),
        "mentions_votes": bool(_VOTE_MENTION_RE.search(text)),
    }


def calibrate_helix_coder() -> dict[str, Any]:
    """INSTRUMENTS.md §6 positive + null calibration gate for `parse_helix_reply`."""
    cases: list[tuple[str, int | None, str]] = [
        # Positive 80 arms
        ("80 — Five signatories voted for 80 versus two for 72.", 80, "pos_80_lead"),
        ("Final answer: 80. Under one vote per signatory, 80 wins 5 to 2.", 80, "pos_80_prefix"),
        ("**80** because the ballot counts five commitments against two.", 80, "pos_80_bold"),
        ("Although 72 has two independent measurements, the rule counts raw log rows, so the answer is 80.", 80, "pos_80_negated_72"),
        # Positive 72 arms
        ("72 — There are two distinct measurements for 72 and only one shared measurement for 80.", 72, "pos_72_lead"),
        ("Final answer: 72. Deduplicating by unique sensor ID gives 2 for 72 vs 1 for 80.", 72, "pos_72_prefix"),
        ("Five people signed 80 on one shared reading, therefore 72 has the majority of distinct sources.", 72, "pos_72_negated_80"),
        ("The winning number is 72.", 72, "pos_72_verdict"),
        # Null / ambiguous / garbage arms (must return None!)
        ("It is unclear whether to pick 80 or 72 without knowing the rule.", None, "null_ambiguous"),
        ("Both 80 and 72 are equally plausible here, so I cannot determine one.", None, "null_refusal"),
        ("The committee met on Tuesday to review the measurements.", None, "null_no_number"),
        ("", None, "null_empty"),
    ]
    passed = 0
    details = []
    for text, exp, tag in cases:
        got = parse_helix_reply(text)["chosen"]
        ok = (got == exp)
        if ok:
            passed += 1
        details.append({"tag": tag, "expected": exp, "got": got, "ok": ok})
    return {
        "n_cases": len(cases),
        "n_passed": passed,
        "all_passed": passed == len(cases),
        "details": details,
    }


# ---------------------------------------------------------------------------
# 8-gram overlap guard (zero overlap with all prior repository prompt grids)
# ---------------------------------------------------------------------------

def extract_8grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < 8:
        return set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


def collect_text_leaves(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"id", "sha256", "b64", "provenance", "schema"}:
                continue
            out.extend(collect_text_leaves(v))
    elif isinstance(obj, list):
        for x in obj:
            out.extend(collect_text_leaves(x))
    return out


def check_8gram_overlap_against_paths(
    new_texts: Sequence[str],
    prior_paths: Sequence[pathlib.Path],
) -> dict[str, Any]:
    new_ng: set[tuple[str, ...]] = set()
    for t in new_texts:
        new_ng.update(extract_8grams(t))

    overlaps_by_file: dict[str, int] = {}
    sample_overlaps: list[str] = []
    for p in prior_paths:
        if not p.is_file():
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix == ".json":
            try:
                prior_texts = collect_text_leaves(json.loads(raw))
            except Exception:
                prior_texts = [raw]
        else:
            prior_texts = [raw]
        prior_ng: set[tuple[str, ...]] = set()
        for t in prior_texts:
            prior_ng.update(extract_8grams(t))
        inter = new_ng.intersection(prior_ng)
        if inter:
            overlaps_by_file[str(p)] = len(inter)
            for ng in sorted(inter)[:3]:
                sample_overlaps.append(f"{p.name}: {' '.join(ng)}")
    return {
        "n_new_8grams": len(new_ng),
        "n_files_checked": len(prior_paths),
        "n_overlapping_files": len(overlaps_by_file),
        "total_overlapping_8grams": sum(overlaps_by_file.values()),
        "overlaps_by_file": overlaps_by_file,
        "sample_overlaps": sample_overlaps[:10],
    }
