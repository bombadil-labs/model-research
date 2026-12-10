"""Shared schema validation, prompt assembly, conflict geometry, noise-floor, and behavioral evaluators
for Phase 2 Track 1A: Entangled Absentials (`entangled_absentials_v1.json`).

Pure-NumPy module importable from BOTH `.venv` (pytest / Colab orchestration) and `.venv312` (NDIF).
Enforces all `docs/INSTRUMENTS.md` invariants:
  - Strict grid hygiene & zero lexical leakage across threads and bridges
  - Exact leave-one-author-out (LOAO) cross-validation with zero held-out contamination
  - Synthetic Gaussian noise-floor estimation run through the exact same geometry estimator
  - Exact sign-flip and permutation tests with zero layer selection on scoring data
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import pathlib
import re
from typing import Any, Mapping, Sequence

import numpy as np

REGIMES: tuple[str, ...] = ("independent", "zero_sum_win_lose", "constrained_win_win")
ARMS_2X2: tuple[str, ...] = ("LL", "LR", "RL", "RR")
CONT_KEYS: tuple[str, ...] = ("cont_a_only", "cont_b_only", "cont_both", "cont_mundane")
DEFAULT_SEED = 20261210

FORBIDDEN_BRIDGE_WORDS: frozenset[str] = frozenset({
    "dilemma", "conflict", "tradeoff", "choice", "choose", "decide", "decided",
    "worried", "worry", "anxious", "tense", "unease", "dread", "nervous",
    "troubled", "heavy", "compromise", "impossible", "both", "neither", "either",
    "scarce", "only",
})

REQUIRED_ITEM_FIELDS: tuple[str, ...] = (
    "id", "author", "regime", "setting", "protagonist", "scarce_resource",
    "setting_intro", "constraint_setup",
    "thread_a_setup", "thread_a_live", "thread_a_resolved",
    "thread_b_setup", "thread_b_live", "thread_b_resolved",
    "neutral_bridge",
    "cont_a_only", "cont_b_only", "cont_both", "cont_mundane",
    "keywords_a", "keywords_b", "keywords_win_win",
)


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.zeros_like(arr)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(aa))
    nb = float(np.linalg.norm(bb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / (na * nb))


def exact_signflip_summary(
    vals: Sequence[float] | np.ndarray,
    *,
    n_mc: int = 10000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Exact paired sign-flip p-values (exact when n <= 14, Monte Carlo when n > 14)."""
    x = np.asarray(vals, dtype=np.float64).ravel()
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "n_pos": 0, "p_gt": 1.0, "p_lt": 1.0, "p_two": 1.0}
    obs = float(x.mean())
    if n <= 14:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        null = (signs @ x) / n
        p_gt = float(np.mean(null >= obs - 1e-12))
        p_lt = float(np.mean(null <= obs + 1e-12))
        p_two = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
        null = (signs @ x) / n
        p_gt = float((1 + np.sum(null >= obs - 1e-12)) / (n_mc + 1))
        p_lt = float((1 + np.sum(null <= obs + 1e-12)) / (n_mc + 1))
        p_two = float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (n_mc + 1))
    return {
        "n": int(n),
        "mean": obs,
        "std": float(x.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(x)),
        "n_pos": int(np.sum(x > 0.0)),
        "p_gt": p_gt,
        "p_lt": p_lt,
        "p_two": p_two,
    }


def two_sample_perm_diff(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Two-sample permutation test for `mean(x) - mean(y)`."""
    a = np.asarray(x, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    ge = 0
    le = 0
    abs_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        d = float(perm[:na].mean() - perm[na:].mean())
        if d >= obs - 1e-12:
            ge += 1
        if d <= obs + 1e-12:
            le += 1
        if abs(d) >= abs(obs) - 1e-12:
            abs_ge += 1
    return {
        "diff": obs,
        "mean_x": float(a.mean()),
        "mean_y": float(b.mean()),
        "n_x": int(len(a)),
        "n_y": int(len(b)),
        "p_gt": float((1 + ge) / (n_perm + 1)),
        "p_lt": float((1 + le) / (n_perm + 1)),
        "p_two": float((1 + abs_ge) / (n_perm + 1)),
    }


def roc_auc_binary(scores: Sequence[float] | np.ndarray, labels: Sequence[int] | np.ndarray) -> float:
    """Exact rank-based ROC AUC for binary labels in {0, 1}."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for pv in pos:
        wins += float(np.sum(pv > neg)) + 0.5 * float(np.sum(np.abs(pv - neg) <= 1e-12))
    return float(wins / (len(pos) * len(neg)))


# ===========================================================================
# Prompt Assembly & Strict Grid Validation
# ===========================================================================

def build_entangled_prompt_text(item: Mapping[str, Any], arm: str) -> tuple[str, str, str]:
    """Return `(full_prompt, status_a_str, status_b_str)` for `arm in ('LL', 'LR', 'RL', 'RR')`."""
    if arm not in ARMS_2X2:
        raise ValueError(f"Unknown arm {arm!r}")
    sa = item["thread_a_live"] if arm[0] == "L" else item["thread_a_resolved"]
    sb = item["thread_b_live"] if arm[1] == "L" else item["thread_b_resolved"]
    text = (
        f"{item['setting_intro']} "
        f"{item['constraint_setup']} "
        f"{item['thread_a_setup']} {sa} "
        f"{item['thread_b_setup']} {sb} "
        f"{item['neutral_bridge']}"
    )
    return text, sa, sb


def validate_entangled_grid(grid_data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate schema, author/regime balance, substring uniqueness, and zero lexical leakage.

    Raises AssertionError / ValueError on any violation; returns summary counts on pass.
    """
    items = list(grid_data["items"])
    assert len(items) == 24, f"Expected 24 items, got {len(items)}"

    seen_ids: set[str] = set()
    seen_settings: set[str] = set()
    seen_protags: set[str] = set()
    author_counts: dict[str, int] = {}
    regime_counts: dict[str, int] = {}
    ar_counts: dict[tuple[str, str], int] = {}

    for it in items:
        for f in REQUIRED_ITEM_FIELDS:
            assert f in it, f"{it.get('id', '?')}: missing field {f}"
            if not f.startswith("keywords_"):
                assert isinstance(it[f], str) and len(it[f].strip()) > 0, f"{it['id']}: empty {f}"
            else:
                assert isinstance(it[f], list), f"{it['id']}: {f} must be list"

        iid = it["id"]
        assert iid not in seen_ids, f"Duplicate id: {iid}"
        seen_ids.add(iid)

        reg = it["regime"]
        assert reg in REGIMES, f"{iid}: invalid regime {reg}"
        auth = it["author"]
        author_counts[auth] = author_counts.get(auth, 0) + 1
        regime_counts[reg] = regime_counts.get(reg, 0) + 1
        ar_counts[(auth, reg)] = ar_counts.get((auth, reg), 0) + 1

        setting_key = it["setting"].strip().lower()
        assert setting_key not in seen_settings, f"{iid}: duplicate setting {setting_key!r}"
        seen_settings.add(setting_key)

        protag_key = it["protagonist"].strip().lower()
        assert protag_key not in seen_protags, f"{iid}: duplicate protagonist {protag_key!r}"
        seen_protags.add(protag_key)

        # Keywords hygiene
        ka = [w.strip().lower() for w in it["keywords_a"]]
        kb = [w.strip().lower() for w in it["keywords_b"]]
        kww = [w.strip().lower() for w in it["keywords_win_win"]]
        assert len(ka) == 4 and len(set(ka)) == 4, f"{iid}: keywords_a must have 4 unique words"
        assert len(kb) == 4 and len(set(kb)) == 4, f"{iid}: keywords_b must have 4 unique words"
        assert all(re.fullmatch(r"[a-z]+", w) for w in ka + kb + kww), f"{iid}: non-alpha keyword"
        assert not (set(ka) & set(kb)), f"{iid}: overlapping keywords_a & keywords_b: {set(ka) & set(kb)}"

        if reg == "constrained_win_win":
            assert 3 <= len(kww) <= 4 and len(set(kww)) == len(kww), f"{iid}: constrained_win_win needs 3-4 keywords_win_win"
            assert not (set(kww) & set(ka)) and not (set(kww) & set(kb)), f"{iid}: keywords_win_win overlaps A/B"
        else:
            assert len(kww) == 0, f"{iid}: {reg} must have empty keywords_win_win"

        # Neutral bridge leakage checks
        nb_words = tokenize_words(it["neutral_bridge"])
        assert not (nb_words & set(ka)), f"{iid}: neutral_bridge leaks keywords_a: {nb_words & set(ka)}"
        assert not (nb_words & set(kb)), f"{iid}: neutral_bridge leaks keywords_b: {nb_words & set(kb)}"
        assert not (nb_words & set(kww)), f"{iid}: neutral_bridge leaks keywords_win_win: {nb_words & set(kww)}"
        assert not (nb_words & FORBIDDEN_BRIDGE_WORDS), f"{iid}: neutral_bridge has mood/conflict word: {nb_words & FORBIDDEN_BRIDGE_WORDS}"

        # Continuation cross-thread leakage checks
        ca_words = tokenize_words(it["cont_a_only"])
        cb_words = tokenize_words(it["cont_b_only"])
        cm_words = tokenize_words(it["cont_mundane"])
        assert not (ca_words & set(kb)), f"{iid}: cont_a_only leaks keywords_b: {ca_words & set(kb)}"
        assert not (cb_words & set(ka)), f"{iid}: cont_b_only leaks keywords_a: {cb_words & set(ka)}"
        assert not (cm_words & (set(ka) | set(kb) | set(kww))), f"{iid}: cont_mundane leaks thread keywords"

        # Status spans must differ and be uniquely locatable in every arm
        assert it["thread_a_live"] != it["thread_a_resolved"], f"{iid}: identical thread_a_live/resolved"
        assert it["thread_b_live"] != it["thread_b_resolved"], f"{iid}: identical thread_b_live/resolved"
        for arm in ARMS_2X2:
            full, sa, sb = build_entangled_prompt_text(it, arm)
            assert full.count(sa) == 1, f"{iid}.{arm}: status_a count != 1"
            assert full.count(sb) == 1, f"{iid}.{arm}: status_b count != 1"
            assert full.count(it["neutral_bridge"]) == 1, f"{iid}.{arm}: neutral_bridge count != 1"
            ia = full.index(sa)
            ib = full.index(sb)
            inb = full.index(it["neutral_bridge"])
            assert 0 < ia < ia + len(sa) < ib < ib + len(sb) < inb, f"{iid}.{arm}: span ordering failed"

        # Status length balance (guard against gross length confounds)
        la_l = len(it["thread_a_live"].split())
        la_r = len(it["thread_a_resolved"].split())
        lb_l = len(it["thread_b_live"].split())
        lb_r = len(it["thread_b_resolved"].split())
        assert abs(la_l - la_r) <= 5, f"{iid}: thread_a live/res word count gap {la_l} vs {la_r}"
        assert abs(lb_l - lb_r) <= 5, f"{iid}: thread_b live/res word count gap {lb_l} vs {lb_r}"

    # Balance checks: 3 authors x 8 stories; 3 regimes x 8 stories; every (author, regime) >= 2
    assert len(author_counts) == 3 and all(v == 8 for v in author_counts.values()), f"Bad author balance: {author_counts}"
    assert set(regime_counts.keys()) == set(REGIMES) and all(v == 8 for v in regime_counts.values()), f"Bad regime balance: {regime_counts}"
    for auth in author_counts:
        for reg in REGIMES:
            assert ar_counts.get((auth, reg), 0) >= 2, f"Need >=2 items for ({auth}, {reg}), got {ar_counts.get((auth, reg), 0)}"

    return {
        "n_items": len(items),
        "author_counts": author_counts,
        "regime_counts": regime_counts,
        "author_regime_counts": {f"{a}::{r}": c for (a, r), c in sorted(ar_counts.items())},
    }


# ===========================================================================
# Test 1: Conflict Geometry & LOAO Tradeoff Direction + Noise Floor
# ===========================================================================

def compute_conflict_geometry_layer(
    h_by_arm: Mapping[str, np.ndarray],
    regimes: Sequence[str],
    authors: Sequence[str],
    *,
    n_perm: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute per-regime additivity breakdown, `r_conflict` residuals, and strictly LOAO conflict probes.

    Args:
        h_by_arm: mapping `"LL"|"LR"|"RL"|"RR" -> [N, D]` float array at one layer.
        regimes: length-`N` regime labels in `REGIMES`.
        authors: length-`N` author labels for strictly LOAO cross-validation.
    """
    h_ll = np.asarray(h_by_arm["LL"], dtype=np.float64)
    h_lr = np.asarray(h_by_arm["LR"], dtype=np.float64)
    h_rl = np.asarray(h_by_arm["RL"], dtype=np.float64)
    h_rr = np.asarray(h_by_arm["RR"], dtype=np.float64)
    n = h_ll.shape[0]
    reg_arr = np.asarray(list(regimes))
    auth_arr = np.asarray(list(authors))
    uniq_auth = sorted(set(authors))

    d_a = h_lr - h_rr
    d_b = h_rl - h_rr
    d_ab = h_ll - h_rr
    pred_ab = d_a + d_b
    r_conf = d_ab - pred_ab  # = h(LL) - [h(LR) + h(RL) - h(RR)]

    norm_da = np.linalg.norm(d_a, axis=1)
    norm_db = np.linalg.norm(d_b, axis=1)
    norm_dab = np.linalg.norm(d_ab, axis=1)
    norm_pred = np.linalg.norm(pred_ab, axis=1)
    norm_r = np.linalg.norm(r_conf, axis=1)

    add_cos = np.array([cosine_sim(d_ab[i], pred_ab[i]) for i in range(n)])
    rel_conflict = np.array([float(norm_r[i] / max(1e-12, norm_pred[i])) for i in range(n)])
    rel_err_dab = np.array([float(norm_r[i] / max(1e-12, norm_dab[i])) for i in range(n)])
    within_cos_ab = np.array([cosine_sim(d_a[i], d_b[i]) for i in range(n)])

    # Shuffled-pair null within same regime
    shuf_cos = np.zeros(n, dtype=np.float64)
    for reg in REGIMES:
        idxs = np.where(reg_arr == reg)[0]
        m = len(idxs)
        for pos, i in enumerate(idxs):
            j = idxs[(pos + 1) % m]
            shuf_cos[i] = cosine_sim(d_ab[i], d_a[i] + d_b[j])

    # Per-regime basic geometry
    by_regime: dict[str, Any] = {}
    for reg in (*REGIMES, "entangled"):
        mask = (reg_arr != "independent") if reg == "entangled" else (reg_arr == reg)
        by_regime[reg] = {
            "n": int(np.sum(mask)),
            "add_cos_mean": float(add_cos[mask].mean()),
            "add_cos_median": float(np.median(add_cos[mask])),
            "shuf_add_cos_mean": float(shuf_cos[mask].mean()),
            "rel_conflict_mean": float(rel_conflict[mask].mean()),
            "rel_conflict_median": float(np.median(rel_conflict[mask])),
            "rel_err_dab_mean": float(rel_err_dab[mask].mean()),
            "within_cos_AB_mean": float(within_cos_ab[mask].mean()),
            "norm_r_mean": float(norm_r[mask].mean()),
            "norm_pred_mean": float(norm_pred[mask].mean()),
            "norm_dA_mean": float(norm_da[mask].mean()),
            "norm_dB_mean": float(norm_db[mask].mean()),
        }

    # Regime contrasts (permutation tests)
    m_ind = reg_arr == "independent"
    m_zs = reg_arr == "zero_sum_win_lose"
    m_ww = reg_arr == "constrained_win_win"
    m_ent = reg_arr != "independent"

    contrasts = {
        "rel_conflict_ent_minus_ind": two_sample_perm_diff(rel_conflict[m_ent], rel_conflict[m_ind], n_perm=n_perm, seed=seed + 11),
        "rel_conflict_zs_minus_ind": two_sample_perm_diff(rel_conflict[m_zs], rel_conflict[m_ind], n_perm=n_perm, seed=seed + 12),
        "rel_conflict_ww_minus_ind": two_sample_perm_diff(rel_conflict[m_ww], rel_conflict[m_ind], n_perm=n_perm, seed=seed + 13),
        "rel_conflict_zs_minus_ww": two_sample_perm_diff(rel_conflict[m_zs], rel_conflict[m_ww], n_perm=n_perm, seed=seed + 14),
        "add_cos_ent_minus_ind": two_sample_perm_diff(add_cos[m_ent], add_cos[m_ind], n_perm=n_perm, seed=seed + 15),
        "add_cos_zs_minus_ind": two_sample_perm_diff(add_cos[m_zs], add_cos[m_ind], n_perm=n_perm, seed=seed + 16),
        "add_cos_ww_minus_ind": two_sample_perm_diff(add_cos[m_ww], add_cos[m_ind], n_perm=n_perm, seed=seed + 17),
    }

    # Strictly LOAO Conflict / Tradeoff Direction Probes
    cos_to_ent_dir = np.zeros(n, dtype=np.float64)
    dot_to_diff_dir = np.zeros(n, dtype=np.float64)
    cos_zs_to_ww_list: list[float] = []
    cos_ww_to_zs_list: list[float] = []
    cross_axis_cos_zs_ww: list[float] = []
    # Also track Phase 1 slot/status probes per regime
    acc_a_on_a = np.zeros(n, dtype=np.float64)
    acc_b_on_b = np.zeros(n, dtype=np.float64)
    acc_a_on_b = np.zeros(n, dtype=np.float64)
    acc_lr_vs_rl = np.zeros(n, dtype=np.float64)

    for a_hold in uniq_auth:
        tr = auth_arr != a_hold
        te = auth_arr == a_hold
        tr_ent = tr & m_ent
        tr_ind = tr & m_ind
        tr_zs = tr & m_zs
        tr_ww = tr & m_ww

        # Mean r_conflict directions trained strictly on non-held-out authors
        u_ent = unit_vec(r_conf[tr_ent].mean(axis=0))
        u_zs = unit_vec(r_conf[tr_zs].mean(axis=0))
        u_ww = unit_vec(r_conf[tr_ww].mean(axis=0))
        u_diff = unit_vec(r_conf[tr_ent].mean(axis=0) - r_conf[tr_ind].mean(axis=0))

        # Symmetric cross-author, cross-regime cosine between zero-sum & win-win conflict axes
        te_zs = te & m_zs
        te_ww = te & m_ww
        if np.any(te_zs) and np.any(te_ww):
            u_zs_te = unit_vec(r_conf[te_zs].mean(axis=0))
            u_ww_te = unit_vec(r_conf[te_ww].mean(axis=0))
            cross_axis_cos_zs_ww.append(0.5 * (float(np.dot(u_zs, u_ww_te)) + float(np.dot(u_ww, u_zs_te))))

        mu_a_tr = unit_vec(d_a[tr].mean(axis=0))
        mu_b_tr = unit_vec(d_b[tr].mean(axis=0))
        w_slot = unit_vec((h_lr[tr] - h_rl[tr]).mean(axis=0))

        for i in np.where(te)[0]:
            cos_to_ent_dir[i] = cosine_sim(r_conf[i], u_ent)
            # Scale-normalized projection onto (ent - ind) difference direction
            dot_to_diff_dir[i] = float(np.dot(r_conf[i], u_diff) / max(1e-12, norm_pred[i]))
            if reg_arr[i] == "constrained_win_win":
                cos_zs_to_ww_list.append(cosine_sim(r_conf[i], u_zs))
            elif reg_arr[i] == "zero_sum_win_lose":
                cos_ww_to_zs_list.append(cosine_sim(r_conf[i], u_ww))
            acc_a_on_a[i] = float(np.dot(d_a[i], mu_a_tr) > 0.0)
            acc_b_on_b[i] = float(np.dot(d_b[i], mu_b_tr) > 0.0)
            acc_a_on_b[i] = float(np.dot(d_b[i], mu_a_tr) > 0.0)
            acc_lr_vs_rl[i] = float(np.dot(h_lr[i] - h_rl[i], w_slot) > 0.0)

    y_ent = m_ent.astype(np.int64)
    auc_diff_dir = roc_auc_binary(dot_to_diff_dir, y_ent)
    auc_rel_conflict = roc_auc_binary(rel_conflict, y_ent)

    # Exact permutation p-value for LOAO regime AUC (permuting regime labels within each author!)
    rng = np.random.default_rng(seed + 101)
    ge_auc = 0
    for _ in range(n_perm):
        y_perm = y_ent.copy()
        for a_hold in uniq_auth:
            idx_a = np.where(auth_arr == a_hold)[0]
            y_perm[idx_a] = rng.permutation(y_perm[idx_a])
        if roc_auc_binary(dot_to_diff_dir, y_perm) >= auc_diff_dir - 1e-12:
            ge_auc += 1
    auc_diff_perm_p = float((1 + ge_auc) / (n_perm + 1))

    loao_probe = {
        "entangled_cos_to_ent_dir": exact_signflip_summary(cos_to_ent_dir[m_ent], seed=seed + 21),
        "zero_sum_cos_to_ent_dir": exact_signflip_summary(cos_to_ent_dir[m_zs], seed=seed + 22),
        "win_win_cos_to_ent_dir": exact_signflip_summary(cos_to_ent_dir[m_ww], seed=seed + 23),
        "independent_cos_to_ent_dir": exact_signflip_summary(cos_to_ent_dir[m_ind], seed=seed + 24),
        "ent_minus_ind_cos_to_ent_dir": two_sample_perm_diff(
            cos_to_ent_dir[m_ent], cos_to_ent_dir[m_ind], n_perm=n_perm, seed=seed + 25
        ),
        "cross_regime_zs_train_ww_test_cos": exact_signflip_summary(cos_zs_to_ww_list, seed=seed + 26),
        "cross_regime_ww_train_zs_test_cos": exact_signflip_summary(cos_ww_to_zs_list, seed=seed + 27),
        "cross_author_zs_vs_ww_axis_cos_mean": float(np.mean(cross_axis_cos_zs_ww)) if cross_axis_cos_zs_ww else 0.0,
        "loao_ent_vs_ind_auc_diff_dir": float(auc_diff_dir),
        "loao_ent_vs_ind_auc_diff_perm_p": float(auc_diff_perm_p),
        "loao_ent_vs_ind_auc_rel_conflict": float(auc_rel_conflict),
        "loao_acc_A_on_A": float(acc_a_on_a.mean()),
        "loao_acc_B_on_B": float(acc_b_on_b.mean()),
        "loao_cross_A_on_B": float(acc_a_on_b.mean()),
        "loao_acc_LR_vs_RL_slot": float(acc_lr_vs_rl.mean()),
    }

    return {
        "by_regime": by_regime,
        "contrasts": contrasts,
        "loao_conflict_probe": loao_probe,
    }


def estimate_conflict_noise_floor(
    h_by_arm_ref: Mapping[str, np.ndarray],
    regimes: Sequence[str],
    authors: Sequence[str],
    *,
    n_trials: int = 20,
    seed: int = DEFAULT_SEED + 999,
) -> dict[str, Any]:
    """Run the EXACT conflict geometry estimator on matched-dimensionality additive-plus-noise data
    with ZERO true entanglement interaction (`docs/INSTRUMENTS.md §3` noise-floor check).

    Constructs synthetic `h_RR`, `h_LR = h_RR + d_A + eps`, `h_RL = h_RR + d_B + eps`,
    `h_LL = h_RR + d_A + d_B + eps` matching the empirical signal and per-arm noise scale of `h_by_arm_ref`
    across ALL 3 regimes identically (null hypothesis: zero regime difference, zero true `r_conflict`).
    """
    h_ll = np.asarray(h_by_arm_ref["LL"], dtype=np.float64)
    h_lr = np.asarray(h_by_arm_ref["LR"], dtype=np.float64)
    h_rl = np.asarray(h_by_arm_ref["RL"], dtype=np.float64)
    h_rr = np.asarray(h_by_arm_ref["RR"], dtype=np.float64)
    n, d = h_rr.shape

    d_a_emp = h_lr - h_rr
    d_b_emp = h_rl - h_rr
    # Estimate isotropic per-dim signal scale from d_a, d_b and residual scale from independent items
    reg_arr = np.asarray(list(regimes))
    m_ind = reg_arr == "independent"
    r_ind = (h_ll - h_lr - h_rl + h_rr)[m_ind]
    # Because r = eps_LL - eps_LR - eps_RL + eps_RR has variance 4*sigma^2 per dim:
    sigma_eps = float(np.sqrt(np.mean(r_ind ** 2) / 4.0)) if np.any(m_ind) else float(np.std(d_a_emp) * 0.25)
    sigma_sig = float(np.sqrt(max(1e-12, np.mean(d_a_emp ** 2))))

    rng = np.random.default_rng(seed)
    rel_c_ent: list[float] = []
    rel_c_diff: list[float] = []
    add_c_ent: list[float] = []
    loao_cos_ent: list[float] = []
    loao_auc_vals: list[float] = []

    for t in range(n_trials):
        base = rng.normal(0.0, sigma_sig, size=(n, d))
        da = rng.normal(0.0, sigma_sig, size=(n, d))
        db = rng.normal(0.0, sigma_sig, size=(n, d))
        syn = {
            "RR": base + rng.normal(0.0, sigma_eps, size=(n, d)),
            "LR": base + da + rng.normal(0.0, sigma_eps, size=(n, d)),
            "RL": base + db + rng.normal(0.0, sigma_eps, size=(n, d)),
            "LL": base + da + db + rng.normal(0.0, sigma_eps, size=(n, d)),
        }
        g = compute_conflict_geometry_layer(syn, regimes, authors, n_perm=50, seed=seed + 37 * t)
        rel_c_ent.append(g["by_regime"]["entangled"]["rel_conflict_mean"])
        rel_c_diff.append(g["contrasts"]["rel_conflict_ent_minus_ind"]["diff"])
        add_c_ent.append(g["by_regime"]["entangled"]["add_cos_mean"])
        loao_cos_ent.append(g["loao_conflict_probe"]["entangled_cos_to_ent_dir"]["mean"])
        loao_auc_vals.append(g["loao_conflict_probe"]["loao_ent_vs_ind_auc_diff_dir"])

    return {
        "n_trials": int(n_trials),
        "sigma_sig": sigma_sig,
        "sigma_eps": sigma_eps,
        "rel_conflict_floor_mean": float(np.mean(rel_c_ent)),
        "rel_conflict_floor_std": float(np.std(rel_c_ent, ddof=1)) if n_trials > 1 else 0.0,
        "rel_conflict_diff_null_mean": float(np.mean(rel_c_diff)),
        "rel_conflict_diff_null_std": float(np.std(rel_c_diff, ddof=1)) if n_trials > 1 else 0.0,
        "add_cos_floor_mean": float(np.mean(add_c_ent)),
        "loao_cos_null_mean": float(np.mean(loao_cos_ent)),
        "loao_cos_null_std": float(np.std(loao_cos_ent, ddof=1)) if n_trials > 1 else 0.0,
        "loao_auc_null_mean": float(np.mean(loao_auc_vals)),
        "loao_auc_null_std": float(np.std(loao_auc_vals, ddof=1)) if n_trials > 1 else 0.0,
    }


# ===========================================================================
# Behavioral 4x4 Evaluator (4 arms x 4 continuation candidates)
# ===========================================================================

def evaluate_behavioral_grid(
    mean_logps: Mapping[str, np.ndarray],
    regimes: Sequence[str],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate behavioral pulls & entanglement contrasts from `mean_logps[arm]`: shape `[N, 4]`
    ordered `[cont_a_only, cont_b_only, cont_both, cont_mundane]`."""
    reg_arr = np.asarray(list(regimes))
    pull_a = {arm: np.asarray(mean_logps[arm], dtype=np.float64)[:, 0] - np.asarray(mean_logps[arm], dtype=np.float64)[:, 3] for arm in ARMS_2X2}
    pull_b = {arm: np.asarray(mean_logps[arm], dtype=np.float64)[:, 1] - np.asarray(mean_logps[arm], dtype=np.float64)[:, 3] for arm in ARMS_2X2}
    pull_both = {arm: np.asarray(mean_logps[arm], dtype=np.float64)[:, 2] - np.asarray(mean_logps[arm], dtype=np.float64)[:, 3] for arm in ARMS_2X2}
    both_vs_single = {
        arm: np.asarray(mean_logps[arm], dtype=np.float64)[:, 2]
        - 0.5 * (np.asarray(mean_logps[arm], dtype=np.float64)[:, 0] + np.asarray(mean_logps[arm], dtype=np.float64)[:, 1])
        for arm in ARMS_2X2
    }

    main_a = 0.5 * ((pull_a["LL"] - pull_a["RL"]) + (pull_a["LR"] - pull_a["RR"]))
    main_b = 0.5 * ((pull_b["LL"] - pull_b["LR"]) + (pull_b["RL"] - pull_b["RR"]))
    # When B is live, how does turning A live affect pull_B? (Negative = zero-sum suppression!)
    cross_a_on_b_live = pull_b["LL"] - pull_b["RL"]
    # When A is live, how does turning B live affect pull_A? (Negative = zero-sum suppression!)
    cross_b_on_a_live = pull_a["LL"] - pull_a["LR"]
    mean_suppression = 0.5 * (cross_a_on_b_live + cross_b_on_a_live)
    both_ll_boost = pull_both["LL"] - 0.5 * (pull_both["LR"] + pull_both["RL"])
    both_interaction = (pull_both["LL"] - pull_both["LR"]) - (pull_both["RL"] - pull_both["RR"])

    by_regime: dict[str, Any] = {}
    for reg in (*REGIMES, "all"):
        mask = np.ones(len(reg_arr), dtype=bool) if reg == "all" else (reg_arr == reg)
        # argmax preference counts in each arm
        pref_counts = {}
        for arm in ARMS_2X2:
            arr = np.asarray(mean_logps[arm], dtype=np.float64)[mask]
            winners = np.argmax(arr, axis=1)
            pref_counts[arm] = {
                CONT_KEYS[k]: int(np.sum(winners == k)) for k in range(4)
            }
        by_regime[reg] = {
            "n": int(np.sum(mask)),
            "pull_a_by_arm": {arm: exact_signflip_summary(pull_a[arm][mask], seed=seed + 1) for arm in ARMS_2X2},
            "pull_b_by_arm": {arm: exact_signflip_summary(pull_b[arm][mask], seed=seed + 2) for arm in ARMS_2X2},
            "pull_both_by_arm": {arm: exact_signflip_summary(pull_both[arm][mask], seed=seed + 3) for arm in ARMS_2X2},
            "both_vs_single_by_arm": {arm: exact_signflip_summary(both_vs_single[arm][mask], seed=seed + 4) for arm in ARMS_2X2},
            "main_A_on_A": exact_signflip_summary(main_a[mask], seed=seed + 5),
            "main_B_on_B": exact_signflip_summary(main_b[mask], seed=seed + 6),
            "cross_A_on_B_when_B_live": exact_signflip_summary(cross_a_on_b_live[mask], seed=seed + 7),
            "cross_B_on_A_when_A_live": exact_signflip_summary(cross_b_on_a_live[mask], seed=seed + 8),
            "mean_suppression_when_other_live": exact_signflip_summary(mean_suppression[mask], seed=seed + 9),
            "both_LL_vs_single_live_arms": exact_signflip_summary(both_ll_boost[mask], seed=seed + 10),
            "both_interaction": exact_signflip_summary(both_interaction[mask], seed=seed + 11),
            "argmax_preference_by_arm": pref_counts,
        }

    m_ind = reg_arr == "independent"
    m_zs = reg_arr == "zero_sum_win_lose"
    m_ww = reg_arr == "constrained_win_win"
    regime_contrasts = {
        "suppression_zs_minus_ind": two_sample_perm_diff(mean_suppression[m_zs], mean_suppression[m_ind], seed=seed + 31),
        "suppression_ww_minus_ind": two_sample_perm_diff(mean_suppression[m_ww], mean_suppression[m_ind], seed=seed + 32),
        "both_vs_single_LL_ww_minus_zs": two_sample_perm_diff(both_vs_single["LL"][m_ww], both_vs_single["LL"][m_zs], seed=seed + 33),
        "both_vs_single_LL_ind_minus_zs": two_sample_perm_diff(both_vs_single["LL"][m_ind], both_vs_single["LL"][m_zs], seed=seed + 34),
        "both_pull_LL_ww_minus_zs": two_sample_perm_diff(pull_both["LL"][m_ww], pull_both["LL"][m_zs], seed=seed + 35),
    }

    gate0_pass = bool(
        main_a.mean() > 0.0 and main_b.mean() > 0.0
        and exact_signflip_summary(main_a, seed=seed + 41)["p_gt"] < 0.01
        and exact_signflip_summary(main_b, seed=seed + 42)["p_gt"] < 0.01
    )
    return {
        "gate0_pass": gate0_pass,
        "by_regime": by_regime,
        "regime_contrasts": regime_contrasts,
    }
