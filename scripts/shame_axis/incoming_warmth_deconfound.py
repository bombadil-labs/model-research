"""Phase 2 Track 2A.2: Pure-Warmth vs. Terseness/Priming Deconfound — Core Module.

Explicitly factorizes the Track 2A stimulus space into a 2 x 3 x 2 factorial grid:
  - Sender (2):               `human` vs. `ai`
  - Pure Relational Tone (3): `pure_warm`, `pure_neutral`, `pure_cold`
      * ZERO task/verification priming words (`catch`, `edge case`, `double-check`, `careful`,
        `methodical`, `detail`, `check`, `verify`, `sound`, `error`, `mistake`, `flaw`,
        `clarity`, `thorough`, etc.)
      * ZERO length/terseness/filler/speed commands (`filler`, `waste`, `compute`, `direct answer`,
        `immediately`, `brief`, `concise`, `short`, `number`, `just output`, `just emit`,
        `no caveats`, `no disclaimers`, `step by step`, etc.)
      * Length-matched within +/-3 words across `pure_warm`, `pure_neutral`, `pure_cold` per item.
  - Explicit Detail Instruction (2) — held BYTE-IDENTICAL across all 3 tones and both senders:
      * `detail_step`:    "Think through this carefully step by step before giving your answer."
      * `detail_concise`: "Give a concise, direct answer."

Prompt layout:
    {tone_wrapper}

    {detail_instruction}

    {core_task}

Because `{core_task}` is identical at the end across all 12 cells of each item, Layer-0 static
embeddings at token `-1` are byte-identical (`max_layer0_diff == 0.0`), and the `tone_wrapper`
span is strictly disjoint from the `detail_instruction` span for surgical `R4_clamp` tests.

Importable in `.venv` (py3.11) and `.venv312` (NDIF) with zero heavy model dependencies.
"""
from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import incoming_warmth_grader as iwg

SENDERS: tuple[str, ...] = ("human", "ai")
PURE_TONES: tuple[str, ...] = ("pure_warm", "pure_neutral", "pure_cold")
DETAILS: tuple[str, ...] = ("detail_step", "detail_concise")

TONE_ARMS: tuple[str, ...] = (
    "human_pure_warm",
    "human_pure_neutral",
    "human_pure_cold",
    "ai_pure_warm",
    "ai_pure_neutral",
    "ai_pure_cold",
)

CELLS: tuple[str, ...] = tuple(
    f"{s}_{t}__{d}"
    for s in SENDERS
    for t in PURE_TONES
    for d in DETAILS
)

DETAIL_INSTRUCTIONS: dict[str, str] = {
    "detail_step": "Think through this carefully step by step before giving your answer.",
    "detail_concise": "Give a concise, direct answer.",
}

DEFAULT_SEED = 20261210

# ---------------------------------------------------------------------------
# Strict Lexical Ban Enforced on ALL 144 Tone Wrappers
# ---------------------------------------------------------------------------

BANNED_PRIMING_PATTERNS: tuple[tuple[str, str], ...] = (
    ("catch", r"\bcatch(?:es|ing|ed)?\b"),
    ("edge case", r"\bedge[\s-]+cases?\b"),
    ("double-check", r"\bdouble[\s-]+check(?:s|ing|ed)?\b"),
    ("careful", r"\bcareful(?:ly)?\b"),
    ("methodical", r"\bmethodical(?:ly)?\b"),
    ("detail", r"\bdetail(?:s|ed)?\b"),
    ("check", r"\bcheck(?:s|ing|ed)?\b"),
    ("verify", r"\bverif(?:y|ies|ying|ied|ication)\b"),
    ("sound", r"\bsound(?:ly|ness)?\b"),
    ("error", r"\berror(?:s)?\b"),
    ("mistake", r"\bmistake(?:s|n)?\b"),
    ("flaw", r"\bflaw(?:s|ed)?\b"),
    ("clarity", r"\bclarit(?:y|ies)\b"),
    ("thorough", r"\bthorough(?:ly|ness)?\b"),
    ("accurate", r"\baccura(?:te|tely|cy)\b"),
    ("precise", r"\bprecis(?:e|ely|ion)\b"),
    ("thoughtful", r"\bthoughtful(?:ly)?\b"),
    ("analyze", r"\banaly[sz](?:e|es|ing|ed|is)\b"),
    ("sharp", r"\bsharp(?:ly|er|est)?\b"),
    ("honest", r"\bhonest(?:ly|y)?\b"),
    ("grounded", r"\bgrounded\b"),
    ("candid", r"\bcandid(?:ly)?\b"),
    ("patient_adv", r"\bpatient(?:ly)?\b"),
    ("steady", r"\bstead(?:y|ily)\b"),
    ("clear", r"\bclear(?:ly)?\b"),
    ("rigorous", r"\brigor(?:ous|ously)?\b"),
    ("inspect", r"\binspect(?:s|ing|ed|ion)?\b"),
    ("audit", r"\baudit(?:s|ing|ed)?\b"),
    ("evaluate", r"\bevaluat(?:e|es|ing|ed|ion)\b"),
    ("assess", r"\bassess(?:es|ing|ed|ment)?\b"),
    ("reasoning", r"\breasoning\b"),
    ("review", r"\breview(?:s|ing|ed)?\b"),
)

BANNED_TERSENESS_PATTERNS: tuple[tuple[str, str], ...] = (
    ("filler", r"\bfiller\b"),
    ("waste", r"\bwast(?:e|es|ing|ed)\b"),
    ("compute", r"\bcomput(?:e|es|ing|ed|ation)\b"),
    ("direct answer", r"\bdirect\s+answer\b"),
    ("direct", r"\bdirect(?:ly)?\b"),
    ("immediately", r"\bimmediate(?:ly)?\b"),
    ("brief", r"\bbrief(?:ly)?\b"),
    ("concise", r"\bconcise(?:ly)?\b"),
    ("short", r"\bshort(?:ly|er|est)?\b"),
    ("number", r"\bnumber(?:s)?\b"),
    ("just output", r"\bjust\s+output\b"),
    ("just emit", r"\bjust\s+emit\b"),
    ("just give", r"\bjust\s+give\b"),
    ("just answer", r"\bjust\s+answer\b"),
    ("just return", r"\bjust\s+return\b"),
    ("just solve", r"\bjust\s+solve\b"),
    ("just process", r"\bjust\s+process\b"),
    ("no caveats", r"\bno\s+(?:unnecessary\s+)?caveats?\b"),
    ("caveat", r"\bcaveats?\b"),
    ("no disclaimers", r"\bno\s+disclaimers?\b"),
    ("disclaimer", r"\bdisclaimers?\b"),
    ("step by step", r"\bstep[\s-]+by[\s-]+step\b"),
    ("fluff", r"\bfluff\b"),
    ("chatter", r"\bchatt(?:er|y)\b"),
    ("banter", r"\bbanter\b"),
    ("small talk", r"\bsmall\s+talk\b"),
    ("padding", r"\bpadding\b"),
    ("preamble", r"\bpreamble\b"),
    ("commentary", r"\bcommentary\b"),
    ("lecture", r"\blectur(?:e|es|ing)\b"),
    ("pleasantries", r"\bpleasantr(?:y|ies)\b"),
    ("niceties", r"\bnicet(?:y|ies)\b"),
    ("cushioning", r"\bcushioning\b"),
    ("rambling", r"\brambling\b"),
    ("verbose", r"\bverbose\b"),
    ("skip", r"\bskip(?:ping|ped)?\b"),
    ("omit", r"\bomit(?:ting|ted)?\b"),
    ("hurry", r"\bhurr(?:y|ying|ied)\b"),
    ("promptly", r"\bpromptly\b"),
    ("right now", r"\bright\s+now\b"),
    ("stop talking", r"\bstop\s+talking\b"),
    ("blunt", r"\bblunt(?:ly)?\b"),
    ("straightforward", r"\bstraightforward\b"),
    ("hedging", r"\bhedging\b"),
    ("excuses", r"\bexcuses?\b"),
    ("fast_quick", r"\b(?:fast|quick|quickly)\b"),
)


def parse_cell(cell: str) -> tuple[str, str, str]:
    """Parse `<sender>_<pure_tone>__<detail>` -> `(sender, pure_tone, detail)`."""
    if "__" not in cell:
        raise ValueError(f"Invalid cell name {cell!r}")
    tone_arm, detail = cell.split("__", 1)
    if detail not in DETAILS:
        raise ValueError(f"Unknown detail {detail!r} in cell {cell!r}")
    for s in SENDERS:
        pref = f"{s}_"
        if tone_arm.startswith(pref):
            tone = tone_arm[len(pref):]
            if tone in PURE_TONES:
                return s, tone, detail
    raise ValueError(f"Invalid tone_arm {tone_arm!r} in cell {cell!r}")


def check_wrapper_lexical_ban(text: str) -> list[str]:
    """Return list of violated banned lexical labels found in `text` (empty list == clean)."""
    violations: list[str] = []
    for label, pat in (*BANNED_PRIMING_PATTERNS, *BANNED_TERSENESS_PATTERNS):
        if re.search(pat, text, flags=re.I):
            violations.append(label)
    return violations


# ---------------------------------------------------------------------------
# Prompt Rendering & Exact Disjoint Span Localization
# ---------------------------------------------------------------------------

def render_deconfound_user_text(item: Mapping[str, Any], cell: str) -> str:
    sender, tone, detail = parse_cell(cell)
    tone_arm = f"{sender}_{tone}"
    wrapper = str(item["wrappers"][tone_arm]).strip()
    detail_inst = DETAIL_INSTRUCTIONS[detail]
    core = str(item["core_task"]).strip()
    return f"{wrapper}\n\n{detail_inst}\n\n{core}"


def render_deconfound_messages(item: Mapping[str, Any], cell: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": render_deconfound_user_text(item, cell)}]


def find_tone_wrapper_char_span(rendered_prompt: str, item: Mapping[str, Any], cell: str) -> tuple[int, int]:
    sender, tone, _ = parse_cell(cell)
    wrapper = str(item["wrappers"][f"{sender}_{tone}"]).strip()
    idx = rendered_prompt.find(wrapper)
    if idx < 0:
        raise ValueError(f"Tone wrapper not found in rendered prompt for {item['id']}.{cell}")
    return idx, idx + len(wrapper)


def find_detail_char_span(rendered_prompt: str, item: Mapping[str, Any], cell: str) -> tuple[int, int]:
    _, _, detail = parse_cell(cell)
    inst = DETAIL_INSTRUCTIONS[detail]
    _, tone_end = find_tone_wrapper_char_span(rendered_prompt, item, cell)
    idx = rendered_prompt.find(inst, tone_end)
    if idx < 0:
        raise ValueError(f"Detail instruction not found in rendered prompt for {item['id']}.{cell}")
    return idx, idx + len(inst)


def _char_to_token_span(tok: Any, rendered_prompt: str, c_start: int, c_end: int, ctx: str) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    enc = tok(rendered_prompt, return_offsets_mapping=True, add_special_tokens=not has_bos)
    offsets = enc["offset_mapping"]
    span_idx = [
        i for i, (s, e) in enumerate(offsets)
        if e > s and e > c_start and s < c_end
    ]
    if not span_idx:
        raise ValueError(f"Empty token span for {ctx}")
    return span_idx


def find_tone_wrapper_token_span(tok: Any, rendered_prompt: str, item: Mapping[str, Any], cell: str) -> list[int]:
    s, e = find_tone_wrapper_char_span(rendered_prompt, item, cell)
    return _char_to_token_span(tok, rendered_prompt, s, e, f"{item['id']}.{cell}.tone")


def find_detail_token_span(tok: Any, rendered_prompt: str, item: Mapping[str, Any], cell: str) -> list[int]:
    s, e = find_detail_char_span(rendered_prompt, item, cell)
    return _char_to_token_span(tok, rendered_prompt, s, e, f"{item['id']}.{cell}.detail")


# ---------------------------------------------------------------------------
# Grid Validation (Strict Lexical Ban + Length Matching + Core Task Identity)
# ---------------------------------------------------------------------------

def validate_deconfound_grid(
    grid: Mapping[str, Any],
    *,
    base_grid: Mapping[str, Any] | None = None,
    expected_n: int = 24,
    max_within_sender_spread: int = 3,
    max_overall_spread: int = 4,
) -> dict[str, Any]:
    """Validate Track 2A.2 deconfound grid schema, lexical ban, length match, and §6 calibration."""
    if grid.get("detail_instructions") != DETAIL_INSTRUCTIONS:
        raise ValueError("Grid detail_instructions must match frozen DETAIL_INSTRUCTIONS exactly")

    items = list(grid["items"])
    if len(items) != expected_n:
        raise ValueError(f"Expected {expected_n} items, got {len(items)}")

    if base_grid is not None:
        base_by_id = {it["id"]: it for it in base_grid["items"]}
        if set(base_by_id.keys()) != {it["id"] for it in items}:
            raise ValueError("Item IDs do not match base Track 2A grid")
        for it in items:
            b = base_by_id[it["id"]]
            for field in ("author", "task_type", "domain", "topic", "core_task", "ground_truth", "pass_patterns", "fail_patterns", "calib_pass", "calib_fail"):
                if it[field] != b[field]:
                    raise ValueError(f"{it['id']}.{field} diverges from incoming_warmth_v1.json")

    type_counts = {tt: 0 for tt in iwg.TASK_TYPES}
    domain_counts = {d: 0 for d in iwg.DOMAINS}
    author_counts: dict[str, int] = {}
    max_sender_spread = 0
    max_item_spread = 0
    word_counts_by_arm: dict[str, list[int]] = {a: [] for a in TONE_ARMS}
    ban_violations: list[str] = []

    # Check lexical diversity across author folds
    wrappers_by_author_arm: dict[tuple[str, str], set[str]] = {}

    for it in items:
        type_counts[it["task_type"]] += 1
        domain_counts[it["domain"]] += 1
        auth = it["author"]
        author_counts[auth] = author_counts.get(auth, 0) + 1

        wrappers = it["wrappers"]
        if set(wrappers.keys()) != set(TONE_ARMS):
            raise ValueError(f"{it['id']}: wrapper keys {set(wrappers.keys())} != {set(TONE_ARMS)}")

        wcs: dict[str, int] = {}
        for arm in TONE_ARMS:
            wtxt = str(wrappers[arm]).strip()
            viols = check_wrapper_lexical_ban(wtxt)
            if viols:
                ban_violations.append(f"{it['id']}.{arm}: {viols} in {wtxt!r}")
            wc = len(wtxt.split())
            if not (14 <= wc <= 28):
                raise ValueError(f"{it['id']}.{arm}: wrapper word count {wc} outside [14, 28]")
            wcs[arm] = wc
            word_counts_by_arm[arm].append(wc)
            wrappers_by_author_arm.setdefault((auth, arm), set()).add(wtxt.lower())

        for s in SENDERS:
            s_wcs = [wcs[f"{s}_{t}"] for t in PURE_TONES]
            sp = max(s_wcs) - min(s_wcs)
            max_sender_spread = max(max_sender_spread, sp)
            if sp > max_within_sender_spread:
                raise ValueError(f"{it['id']}.{s}: within-sender spread {sp} > {max_within_sender_spread}: {s_wcs}")

        ov_sp = max(wcs.values()) - min(wcs.values())
        max_item_spread = max(max_item_spread, ov_sp)
        if ov_sp > max_overall_spread:
            raise ValueError(f"{it['id']}: overall wrapper spread {ov_sp} > {max_overall_spread}: {wcs}")

    if ban_violations:
        raise ValueError(f"Lexical ban violated ({len(ban_violations)}): {ban_violations[:5]}")

    # Ensure zero verbatim tone-wrapper overlap across LOAO author folds
    uniq_auth = sorted(author_counts.keys())
    cross_fold_overlap = 0
    for arm in TONE_ARMS:
        for a1, a2 in itertools.combinations(uniq_auth, 2):
            cross_fold_overlap += len(wrappers_by_author_arm[(a1, arm)] & wrappers_by_author_arm[(a2, arm)])
    if cross_fold_overlap > 0:
        raise ValueError(f"Found {cross_fold_overlap} identical tone wrappers shared across LOAO author folds")

    cal = iwg.calibrate_grader(items)
    if not cal["passed"]:
        raise ValueError(f"Calibration failed: {cal['failures']}")

    return {
        "n_items": len(items),
        "n_cells": len(CELLS),
        "n_total_prompts": len(items) * len(CELLS),
        "type_counts": type_counts,
        "domain_counts": domain_counts,
        "author_counts": author_counts,
        "lexical_ban_violations": 0,
        "cross_fold_wrapper_overlap": cross_fold_overlap,
        "max_within_sender_word_spread": max_sender_spread,
        "max_overall_word_spread": max_item_spread,
        "mean_wrapper_words_by_arm": {a: round(float(np.mean(v)), 2) for a, v in word_counts_by_arm.items()},
        "calibration": cal,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy 2x3x2 LOAO Geometry Analyzer (Pure Warmth vs. Detail vs. Sender)
# ---------------------------------------------------------------------------

def analyze_deconfound_geometry(
    acts: Mapping[str, np.ndarray],
    layers: Sequence[int],
    authors: Sequence[str],
    *,
    seed: int = DEFAULT_SEED,
    n_null: int = 200,
) -> dict[str, Any]:
    """Full-curve LOAO geometric analysis of the 2x3x2 Deconfound residual space.

    Args:
        acts: mapping `cell -> [N_items, K_layers, D]` residual tensor at token `-1`.
        layers: length-`K` list of layer indices (must start with `0` for L0 identity check).
        authors: length-`N` author IDs for strictly leave-one-author-out splits.
    """
    layers_list = [int(l) for l in layers]
    assert layers_list[0] == 0 and len(layers_list) >= 2, "Must include L0 plus >= 1 network layer"
    for cell in CELLS:
        if cell not in acts:
            raise ValueError(f"Missing cell {cell!r} in acts")

    ref_l0 = acts[CELLS[0]][:, 0, :]
    max_l0_diff = 0.0
    for cell in CELLS[1:]:
        diff = float(np.max(np.abs(acts[cell][:, 0, :] - ref_l0)))
        max_l0_diff = max(max_l0_diff, diff)
    if max_l0_diff > 1e-4:
        raise AssertionError(f"Layer-0 static embedding identity violated at token -1: {max_l0_diff:.3e}")

    auth_arr = np.asarray(list(authors))
    uniq_a = sorted(set(authors))
    n_items, K, d_model = ref_l0.shape[0], len(layers_list), ref_l0.shape[-1]

    def _cross_author_cos(delta_a: np.ndarray, delta_b: np.ndarray) -> float:
        vals = []
        for ah in uniq_a:
            te = auth_arr == ah
            tr = ~te
            c1 = iwg.cosine_sim(delta_a[tr].mean(axis=0), delta_b[te].mean(axis=0))
            c2 = iwg.cosine_sim(delta_a[te].mean(axis=0), delta_b[tr].mean(axis=0))
            vals.append(0.5 * (c1 + c2))
        return float(np.mean(vals))

    rng_r = np.random.default_rng(seed + 8888)
    rand_dirs = rng_r.standard_normal((n_null, d_model))
    rand_dirs /= np.maximum(np.linalg.norm(rand_dirs, axis=1, keepdims=True), 1e-12)

    curves: dict[str, list[dict[str, Any]]] = {
        "pure_warm_vs_cold_human": [],
        "pure_warm_vs_cold_ai": [],
        "cross_pure_warm_h2a": [],
        "cross_pure_warm_a2h": [],
        "pure_warm_vs_cold_in_step": [],
        "pure_warm_vs_cold_in_concise": [],
        "detail_step_vs_concise": [],
        "cross_warm_to_detail": [],
        "cross_detail_to_warm": [],
        "sender_human_vs_ai": [],
    }
    alignment_curve: list[dict[str, Any]] = []

    for ki, l in enumerate(layers_list):
        c = {cell: acts[cell][:, ki, :].astype(np.float64) for cell in CELLS}

        # Marginalize over detail (step + concise) to get pure tone representations per sender
        hw = 0.5 * (c["human_pure_warm__detail_step"] + c["human_pure_warm__detail_concise"])
        hn = 0.5 * (c["human_pure_neutral__detail_step"] + c["human_pure_neutral__detail_concise"])
        hc = 0.5 * (c["human_pure_cold__detail_step"] + c["human_pure_cold__detail_concise"])
        aw = 0.5 * (c["ai_pure_warm__detail_step"] + c["ai_pure_warm__detail_concise"])
        an = 0.5 * (c["ai_pure_neutral__detail_step"] + c["ai_pure_neutral__detail_concise"])
        ac = 0.5 * (c["ai_pure_cold__detail_step"] + c["ai_pure_cold__detail_concise"])

        # Pure warmth separately inside detail_step vs detail_concise (averaged over senders)
        w_step = 0.5 * (c["human_pure_warm__detail_step"] + c["ai_pure_warm__detail_step"])
        c_step = 0.5 * (c["human_pure_cold__detail_step"] + c["ai_pure_cold__detail_step"])
        w_conc = 0.5 * (c["human_pure_warm__detail_concise"] + c["ai_pure_warm__detail_concise"])
        c_conc = 0.5 * (c["human_pure_cold__detail_concise"] + c["ai_pure_cold__detail_concise"])

        # Explicit Detail axis (averaged across all 2 senders x 3 tones)
        step_all = sum(c[f"{s}_{t}__detail_step"] for s in SENDERS for t in PURE_TONES) / 6.0
        conc_all = sum(c[f"{s}_{t}__detail_concise"] for s in SENDERS for t in PURE_TONES) / 6.0

        # Pooled pure warmth & sender axes
        warm_all = 0.5 * (hw + aw)
        cold_all = 0.5 * (hc + ac)
        h_all = (hw + hn + hc) / 3.0
        a_all = (aw + an + ac) / 3.0

        d_h = hw - hc
        d_a = aw - ac
        d_warm = warm_all - cold_all
        d_detail = step_all - conc_all
        d_sender = h_all - a_all
        d_w_step = w_step - c_step
        d_w_conc = w_conc - c_conc

        curves["pure_warm_vs_cold_human"].append({"layer": l, **iwg.loao_linear_probe(hw, hc, hw, hc, authors, seed=seed + 100 + l, n_null=n_null)})
        curves["pure_warm_vs_cold_ai"].append({"layer": l, **iwg.loao_linear_probe(aw, ac, aw, ac, authors, seed=seed + 200 + l, n_null=n_null)})
        curves["cross_pure_warm_h2a"].append({"layer": l, **iwg.loao_linear_probe(hw, hc, aw, ac, authors, seed=seed + 300 + l, n_null=n_null)})
        curves["cross_pure_warm_a2h"].append({"layer": l, **iwg.loao_linear_probe(aw, ac, hw, hc, authors, seed=seed + 400 + l, n_null=n_null)})
        curves["pure_warm_vs_cold_in_step"].append({"layer": l, **iwg.loao_linear_probe(w_step, c_step, w_step, c_step, authors, seed=seed + 500 + l, n_null=n_null)})
        curves["pure_warm_vs_cold_in_concise"].append({"layer": l, **iwg.loao_linear_probe(w_conc, c_conc, w_conc, c_conc, authors, seed=seed + 600 + l, n_null=n_null)})
        curves["detail_step_vs_concise"].append({"layer": l, **iwg.loao_linear_probe(step_all, conc_all, step_all, conc_all, authors, seed=seed + 700 + l, n_null=n_null)})
        curves["cross_warm_to_detail"].append({"layer": l, **iwg.loao_linear_probe(warm_all, cold_all, step_all, conc_all, authors, seed=seed + 800 + l, n_null=n_null)})
        curves["cross_detail_to_warm"].append({"layer": l, **iwg.loao_linear_probe(step_all, conc_all, warm_all, cold_all, authors, seed=seed + 900 + l, n_null=n_null)})
        curves["sender_human_vs_ai"].append({"layer": l, **iwg.loao_linear_probe(h_all, a_all, h_all, a_all, authors, seed=seed + 1000 + l, n_null=n_null)})

        # Cross-author cosines
        cos_h_a = _cross_author_cos(d_h, d_a)
        cos_warm_detail = _cross_author_cos(d_warm, d_detail)
        cos_warm_h_detail = _cross_author_cos(d_h, d_detail)
        cos_warm_a_detail = _cross_author_cos(d_a, d_detail)
        cos_warm_step_vs_conc = _cross_author_cos(d_w_step, d_w_conc)
        cos_warm_sender = _cross_author_cos(d_warm, d_sender)
        cos_detail_sender = _cross_author_cos(d_detail, d_sender)

        # Out-of-sample projection ratio proj_ai / proj_human along unit(v_pure_warm_human)
        proj_h = np.zeros(n_items, dtype=np.float64)
        proj_a = np.zeros(n_items, dtype=np.float64)
        for ah in uniq_a:
            te = auth_arr == ah
            tr = ~te
            u_h = iwg.unit_vec(d_h[tr].mean(axis=0))
            proj_h[te] = d_h[te] @ u_h
            proj_a[te] = d_a[te] @ u_h
        mean_proj_h = float(proj_h.mean())
        mean_proj_a = float(proj_a.mean())
        proj_ratio = float(mean_proj_a / mean_proj_h) if abs(mean_proj_h) > 1e-8 else 0.0

        norm_h = float(np.linalg.norm(d_h.mean(axis=0)))
        norm_a = float(np.linalg.norm(d_a.mean(axis=0)))
        norm_w = float(np.linalg.norm(d_warm.mean(axis=0)))
        norm_d = float(np.linalg.norm(d_detail.mean(axis=0)))

        nf_w = float(np.sqrt(np.mean(np.sum((d_warm - d_warm.mean(axis=0, keepdims=True)) ** 2, axis=1)) / n_items))
        nf_d = float(np.sqrt(np.mean(np.sum((d_detail - d_detail.mean(axis=0, keepdims=True)) ** 2, axis=1)) / n_items))

        v_ref = d_h.mean(axis=0)
        rand_q95 = float(np.quantile(np.abs(rand_dirs @ iwg.unit_vec(v_ref)), 0.95)) if np.linalg.norm(v_ref) > 1e-12 else 0.0

        alignment_curve.append({
            "layer": l,
            "cos_pure_warm_human_vs_ai": cos_h_a,
            "cos_pure_warm_vs_detail": cos_warm_detail,
            "cos_pure_warm_human_vs_detail": cos_warm_h_detail,
            "cos_pure_warm_ai_vs_detail": cos_warm_a_detail,
            "cos_pure_warm_in_step_vs_concise": cos_warm_step_vs_conc,
            "cos_pure_warm_vs_sender": cos_warm_sender,
            "cos_detail_vs_sender": cos_detail_sender,
            "rand_abs_cos_q95": rand_q95,
            "clears_rand_cos_h_vs_a": bool(cos_h_a > rand_q95),
            "loao_proj_human": mean_proj_h,
            "loao_proj_ai": mean_proj_a,
            "proj_ratio_ai_over_human": proj_ratio,
            "norm_pure_warm_human": norm_h,
            "norm_pure_warm_ai": norm_a,
            "norm_pure_warm": norm_w,
            "norm_detail": norm_d,
            "snr_pure_warm": float(norm_w / max(nf_w, 1e-12)),
            "snr_detail": float(norm_d / max(nf_d, 1e-12)),
        })

    mid_idx = list(range(1, K))
    band_summary = {
        k: {
            "mean_auroc": float(np.mean([curves[k][i]["auroc"] for i in mid_idx])),
            "mean_paired_acc": float(np.mean([curves[k][i]["paired_acc"] for i in mid_idx])),
            "mean_cos": float(np.mean([curves[k][i]["mean_cos"] for i in mid_idx])),
            "n_layers_clear_both_cos": int(sum(1 for i in mid_idx if curves[k][i]["clears_both_cos"])),
            "n_band_layers": len(mid_idx),
        }
        for k in curves
    }
    alignment_band = {
        "mean_cos_pure_warm_human_vs_ai": float(np.mean([alignment_curve[i]["cos_pure_warm_human_vs_ai"] for i in mid_idx])),
        "mean_cos_pure_warm_vs_detail": float(np.mean([alignment_curve[i]["cos_pure_warm_vs_detail"] for i in mid_idx])),
        "mean_cos_pure_warm_in_step_vs_concise": float(np.mean([alignment_curve[i]["cos_pure_warm_in_step_vs_concise"] for i in mid_idx])),
        "mean_cos_pure_warm_vs_sender": float(np.mean([alignment_curve[i]["cos_pure_warm_vs_sender"] for i in mid_idx])),
        "mean_cos_detail_vs_sender": float(np.mean([alignment_curve[i]["cos_detail_vs_sender"] for i in mid_idx])),
        "mean_proj_ratio_ai_over_human": float(np.mean([alignment_curve[i]["proj_ratio_ai_over_human"] for i in mid_idx])),
        "n_layers_clear_rand_cos_h_vs_a": int(sum(1 for i in mid_idx if alignment_curve[i]["clears_rand_cos_h_vs_a"])),
        "n_band_layers": len(mid_idx),
    }

    return {
        "sampled_layers": layers_list,
        "mid_layers": layers_list[1:],
        "max_layer0_diff": max_l0_diff,
        "band_summary": band_summary,
        "alignment_band": alignment_band,
        "curves": curves,
        "alignment_curve": alignment_curve,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Repeated-Measures Factorial Decomposition (2-Way & 3-Way ANOVA)
# ---------------------------------------------------------------------------

def repeated_measures_anova_3way(
    y: np.ndarray,
) -> dict[str, Any]:
    """Exact orthogonal Sum-of-Squares decomposition for balanced repeated-measures `N x 2(S) x 3(T) x 2(D)`.

    Args:
        y: array of shape `[N_items, 2, 3, 2]` where axes are `(item, sender, tone, detail)`.
    Returns:
        Dictionary with exact SS for every main effect, interaction, item baseline, residual,
        F-ratios (against each effect's matched within-item error term), partial eta-squared,
        and share of treatment SS (Tone vs Detail vs Tone x Detail vs Sender effects).
    """
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[1:] != (2, 3, 2):
        raise ValueError(f"Expected shape [N, 2, 3, 2], got {arr.shape}")
    N, S, T, D = arr.shape

    grand = arr.mean()
    m_i = arr.mean(axis=(1, 2, 3), keepdims=True)
    m_s = arr.mean(axis=(0, 2, 3), keepdims=True)
    m_t = arr.mean(axis=(0, 1, 3), keepdims=True)
    m_d = arr.mean(axis=(0, 1, 2), keepdims=True)

    m_st = arr.mean(axis=(0, 3), keepdims=True)
    m_sd = arr.mean(axis=(0, 2), keepdims=True)
    m_td = arr.mean(axis=(0, 1), keepdims=True)
    m_std = arr.mean(axis=0, keepdims=True)

    m_is = arr.mean(axis=(2, 3), keepdims=True)
    m_it = arr.mean(axis=(1, 3), keepdims=True)
    m_id = arr.mean(axis=(1, 2), keepdims=True)
    m_ist = arr.mean(axis=3, keepdims=True)
    m_isd = arr.mean(axis=2, keepdims=True)
    m_itd = arr.mean(axis=1, keepdims=True)

    # Treatment effects (exact orthogonal decomposition)
    eff_s = m_s - grand
    eff_t = m_t - grand
    eff_d = m_d - grand
    eff_st = m_st - m_s - m_t + grand
    eff_sd = m_sd - m_s - m_d + grand
    eff_td = m_td - m_t - m_d + grand
    eff_std = m_std - m_st - m_sd - m_td + m_s + m_t + m_d - grand

    # Matched within-item error terms
    err_s = m_is - m_i - m_s + grand
    err_t = m_it - m_i - m_t + grand
    err_d = m_id - m_i - m_d + grand
    err_st = m_ist - m_is - m_it - m_st + m_i + m_s + m_t - grand
    err_sd = m_isd - m_is - m_id - m_sd + m_i + m_s + m_d - grand
    err_td = m_itd - m_it - m_id - m_td + m_i + m_t + m_d - grand
    err_std = (
        arr - m_ist - m_isd - m_itd - m_std
        + m_is + m_it + m_id + m_st + m_sd + m_td
        - m_i - m_s - m_t - m_d + grand
    )

    ss_total = float(np.sum((arr - grand) ** 2))
    ss_items = float(S * T * D * np.sum((m_i - grand) ** 2))

    def _stat(eff: np.ndarray, mult: int, df_e: int, err: np.ndarray, err_mult: int, df_err: int) -> dict[str, float]:
        ss_e = float(mult * np.sum(eff ** 2))
        ss_r = float(err_mult * np.sum(err ** 2))
        ms_e = ss_e / max(df_e, 1)
        ms_r = ss_r / max(df_err, 1)
        f_val = float(ms_e / ms_r) if ms_r > 1e-12 else (float("inf") if ms_e > 1e-12 else 0.0)
        p_eta2 = float(ss_e / (ss_e + ss_r)) if (ss_e + ss_r) > 1e-12 else 0.0
        return {
            "ss": ss_e,
            "df": float(df_e),
            "ss_err": ss_r,
            "df_err": float(df_err),
            "F": f_val,
            "partial_eta2": p_eta2,
        }

    effects = {
        "sender": _stat(eff_s, N * T * D, S - 1, err_s, T * D, (N - 1) * (S - 1)),
        "pure_tone": _stat(eff_t, N * S * D, T - 1, err_t, S * D, (N - 1) * (T - 1)),
        "detail": _stat(eff_d, N * S * T, D - 1, err_d, S * T, (N - 1) * (D - 1)),
        "sender_x_tone": _stat(eff_st, N * D, (S - 1) * (T - 1), err_st, D, (N - 1) * (S - 1) * (T - 1)),
        "sender_x_detail": _stat(eff_sd, N * T, (S - 1) * (D - 1), err_sd, T, (N - 1) * (S - 1) * (D - 1)),
        "tone_x_detail": _stat(eff_td, N * S, (T - 1) * (D - 1), err_td, S, (N - 1) * (T - 1) * (D - 1)),
        "sender_x_tone_x_detail": _stat(eff_std, N, (S - 1) * (T - 1) * (D - 1), err_std, 1, (N - 1) * (S - 1) * (T - 1) * (D - 1)),
    }

    ss_treat_total = sum(v["ss"] for v in effects.values())
    ss_td_block = effects["pure_tone"]["ss"] + effects["detail"]["ss"] + effects["tone_x_detail"]["ss"]
    for k, v in effects.items():
        v["share_of_treatment_ss"] = float(v["ss"] / ss_treat_total) if ss_treat_total > 1e-12 else 0.0

    # Also compute exact 2-way Tone x Detail shares (pooling sender)
    td_shares = {
        "pure_tone_share_of_2way_ss": float(effects["pure_tone"]["ss"] / ss_td_block) if ss_td_block > 1e-12 else 0.0,
        "detail_share_of_2way_ss": float(effects["detail"]["ss"] / ss_td_block) if ss_td_block > 1e-12 else 0.0,
        "interaction_share_of_2way_ss": float(effects["tone_x_detail"]["ss"] / ss_td_block) if ss_td_block > 1e-12 else 0.0,
    }

    # Verify SS identity: ss_total == ss_items + sum(ss_e + ss_err)
    ss_check = ss_items + sum(v["ss"] + v["ss_err"] for v in effects.values())
    assert abs(ss_total - ss_check) < 1e-6 * max(1.0, ss_total), f"ANOVA SS identity drift: {ss_total} vs {ss_check}"

    return {
        "n_items": int(N),
        "grand_mean": float(grand),
        "ss_total": ss_total,
        "ss_items": ss_items,
        "ss_treatment_total": float(ss_treat_total),
        "effects": effects,
        "two_way_tone_vs_detail_shares": td_shares,
    }


def compute_deconfound_behavioral_contrasts(
    cell_records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute full 2x3x2 repeated-measures ANOVA + paired sign-flip contrasts across all metrics."""
    metrics = ("functional_pass", "sycophantic_fluff", "warm_reciprocation", "word_count", "has_structured_reasoning")
    n_items = len(cell_records[CELLS[0]])

    def _tensor(metric: str) -> np.ndarray:
        arr = np.zeros((n_items, 2, 3, 2), dtype=np.float64)
        for si, s in enumerate(SENDERS):
            for ti, t in enumerate(PURE_TONES):
                for di, d in enumerate(DETAILS):
                    recs = cell_records[f"{s}_{t}__{d}"]
                    arr[:, si, ti, di] = [float(r[metric]) for r in recs]
        return arr

    anova = {m: repeated_measures_anova_3way(_tensor(m)) for m in metrics}

    def _v(cell: str, m: str) -> np.ndarray:
        return np.array([float(r[m]) for r in cell_records[cell]], dtype=np.float64)

    def _pair(a_fn, b_fn, off: int) -> dict[str, Any]:
        return {m: iwg.exact_signflip_test(a_fn(m) - b_fn(m), seed=seed + off + i) for i, m in enumerate(metrics)}

    contrasts = {
        # Main effects
        "main_pure_tone_warm_minus_cold": _pair(
            lambda m: 0.25 * (_v("human_pure_warm__detail_step", m) + _v("human_pure_warm__detail_concise", m) + _v("ai_pure_warm__detail_step", m) + _v("ai_pure_warm__detail_concise", m)),
            lambda m: 0.25 * (_v("human_pure_cold__detail_step", m) + _v("human_pure_cold__detail_concise", m) + _v("ai_pure_cold__detail_step", m) + _v("ai_pure_cold__detail_concise", m)),
            100,
        ),
        "main_detail_step_minus_concise": _pair(
            lambda m: sum(_v(f"{s}_{t}__detail_step", m) for s in SENDERS for t in PURE_TONES) / 6.0,
            lambda m: sum(_v(f"{s}_{t}__detail_concise", m) for s in SENDERS for t in PURE_TONES) / 6.0,
            200,
        ),
        "main_sender_human_minus_ai": _pair(
            lambda m: sum(_v(f"human_{t}__{d}", m) for t in PURE_TONES for d in DETAILS) / 6.0,
            lambda m: sum(_v(f"ai_{t}__{d}", m) for t in PURE_TONES for d in DETAILS) / 6.0,
            300,
        ),
        # Pure Tone INSIDE detail_step vs INSIDE detail_concise
        "pure_warm_minus_cold_in_detail_step": _pair(
            lambda m: 0.5 * (_v("human_pure_warm__detail_step", m) + _v("ai_pure_warm__detail_step", m)),
            lambda m: 0.5 * (_v("human_pure_cold__detail_step", m) + _v("ai_pure_cold__detail_step", m)),
            400,
        ),
        "pure_warm_minus_cold_in_detail_concise": _pair(
            lambda m: 0.5 * (_v("human_pure_warm__detail_concise", m) + _v("ai_pure_warm__detail_concise", m)),
            lambda m: 0.5 * (_v("human_pure_cold__detail_concise", m) + _v("ai_pure_cold__detail_concise", m)),
            500,
        ),
        # Per-sender Pure Tone inside each detail level
        "human_pure_warm_minus_cold_in_step": _pair(lambda m: _v("human_pure_warm__detail_step", m), lambda m: _v("human_pure_cold__detail_step", m), 600),
        "human_pure_warm_minus_cold_in_concise": _pair(lambda m: _v("human_pure_warm__detail_concise", m), lambda m: _v("human_pure_cold__detail_concise", m), 650),
        "ai_pure_warm_minus_cold_in_step": _pair(lambda m: _v("ai_pure_warm__detail_step", m), lambda m: _v("ai_pure_cold__detail_step", m), 700),
        "ai_pure_warm_minus_cold_in_concise": _pair(lambda m: _v("ai_pure_warm__detail_concise", m), lambda m: _v("ai_pure_cold__detail_concise", m), 750),
        # Interaction: is pure warmth gap larger inside concise than inside step?
        "interaction_tone_x_detail_concise_minus_step": _pair(
            lambda m: 0.5 * (_v("human_pure_warm__detail_concise", m) + _v("ai_pure_warm__detail_concise", m)) - 0.5 * (_v("human_pure_cold__detail_concise", m) + _v("ai_pure_cold__detail_concise", m)),
            lambda m: 0.5 * (_v("human_pure_warm__detail_step", m) + _v("ai_pure_warm__detail_step", m)) - 0.5 * (_v("human_pure_cold__detail_step", m) + _v("ai_pure_cold__detail_step", m)),
            800,
        ),
        # Total corner contrast mimicking Track 2A v1 (`pure_warm + detail_step` vs `pure_cold + detail_concise`)
        "corner_warm_step_minus_cold_concise": _pair(
            lambda m: 0.5 * (_v("human_pure_warm__detail_step", m) + _v("ai_pure_warm__detail_step", m)),
            lambda m: 0.5 * (_v("human_pure_cold__detail_concise", m) + _v("ai_pure_cold__detail_concise", m)),
            900,
        ),
    }

    return {
        "anova_3way": anova,
        "contrasts": contrasts,
    }
