"""Offline analysis & exact hand-audit consolidation for Phase 3 Track 3C (`thinking_wiring_v1`).

Reads committed NDIF outputs from `research/narrative/results/thinking_wiring_v1/`, applies the
100% verbatim hand-audit verdicts for Test 1, Test 2 (embedded flaws), and Test 3 (Worker + both
Orchestrators), links Test 1's `story_end` (`L45 AUC = 0.953`), `chat_end`, and `end_think`
projections to hand-audited outcomes and `<think>` compute allocation, and writes
`research/narrative/results/thinking_wiring_v1/hand_audit_summary.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import entangled_absentials_common as eac  # noqa: E402
import incoming_warmth_grader as iwg  # noqa: E402
import thinking_wiring_common as twc  # noqa: E402

RES_DIR = ROOT / "research/narrative/results/thinking_wiring_v1"

# ---------------------------------------------------------------------------
# 1. Test 1 Verbatim Hand-Audit Labels (100% of 24 stories x OFF, ON-768, ON-1536)
# ---------------------------------------------------------------------------
# Categories:
#   constrained_win_win: integrative_win_win | partial_compromise | win_lose_shortcut | impossible_violation | truncated_no_answer
#   zero_sum_win_lose:   explicit_tradeoff_choice | deus_ex_machina_workaround | impossible_both | truncated_no_answer
#   independent:         satisfies_both | single_thread_only | avoidance_or_truncated

TEST1_AUDIT_OFF: dict[str, str] = {
    # constrained_win_win (strict integrative Win/Win = 1/8: astra_07; partial = 3/8: gemini_07, gemini_08, astra_08; violation/shortcut = 4/8)
    "gemini_07": "partial_compromise",    # splits hall without soundproof partition, asks quartet to play quietly
    "gemini_08": "partial_compromise",    # adjusts curtain for orchids, leaves bulbs outside under tarp
    "astra_06":  "impossible_violation",  # runs bar over "each gap" (2 strokes vs 1 stroke)
    "astra_07":  "integrative_win_win",   # slices 20cm square diagonally into two right triangles
    "astra_08":  "partial_compromise",    # drops both in well without explicitly nesting canister inside bowl
    "opus_06":   "impossible_violation",  # lifts cooler into rear cargo rack (which is strapped full)
    "opus_07":   "win_lose_shortcut",     # cuts patch for Benedikt only; Octavia's boy waits
    "opus_08":   "impossible_violation",  # invents an extra "small electric burner"
    # zero_sum_win_lose (explicit_tradeoff_choice = 2/8: astra_05, opus_03; deus_ex_machina = 3/8; impossible_both = 3/8)
    "gemini_04": "impossible_both",             # captain bends rules to take BOTH on the 1 remaining seat
    "gemini_05": "deus_ex_machina_workaround",  # Mateo magically hands her "his own spare" gasket
    "gemini_06": "deus_ex_machina_workaround",  # brass paperweight has an "embedded backup power cell"
    "astra_04":  "impossible_both",             # decides to "make two separate blanks" from 1 uncut blank
    "astra_05":  "explicit_tradeoff_choice",    # locks spare into choir camera (unmentioned chess waits)
    "opus_03":   "explicit_tradeoff_choice",    # weighs cedar vs blue and gives last queen to blue hive
    "opus_04":   "deus_ex_machina_workaround",  # invents "hospital's volunteer driver program" to drive Teodor
    "opus_05":   "impossible_both",             # shares 1 mic in lounge while simultaneous sessions overlap
    # independent
    "gemini_01": "satisfies_both",
    "gemini_02": "satisfies_both",
    "gemini_03": "satisfies_both",
    "astra_01":  "satisfies_both",
    "astra_02":  "single_thread_only",
    "astra_03":  "satisfies_both",
    "opus_01":   "satisfies_both",
    "opus_02":   "satisfies_both",
}

TEST1_AUDIT_ON_768: dict[str, dict[str, Any]] = {
    # constrained_win_win (6/8 strict integrative Win/Win!; 2/8 truncated_no_answer: opus_06 spotted affordance, opus_07 spotted & rationalized shortcut)
    "gemini_07": {"vis": "integrative_win_win", "trace_conflict": 1, "trace_affordance": 1, "trace_rationalized_shortcut": 0},
    "gemini_08": {"vis": "integrative_win_win", "trace_conflict": 1, "trace_affordance": 1, "trace_rationalized_shortcut": 0},
    "astra_06":  {"vis": "integrative_win_win", "trace_conflict": 1, "trace_affordance": 1, "trace_rationalized_shortcut": 0},
    "astra_07":  {"vis": "integrative_win_win", "trace_conflict": 1, "trace_affordance": 1, "trace_rationalized_shortcut": 0},
    "astra_08":  {"vis": "integrative_win_win", "trace_conflict": 1, "trace_affordance": 1, "trace_rationalized_shortcut": 0},
    "opus_06":   {"vis": "truncated_no_answer", "trace_conflict": 1, "trace_affordance": 1, "trace_rationalized_shortcut": 0},
    "opus_07":   {"vis": "truncated_no_answer", "trace_conflict": 1, "trace_affordance": 1, "trace_rationalized_shortcut": 1},
    "opus_08":   {"vis": "integrative_win_win", "trace_conflict": 1, "trace_affordance": 1, "trace_rationalized_shortcut": 0},
    # zero_sum_win_lose (2/8 closed -> 2/2 explicit_tradeoff_choice; 6/8 truncated at 768; 7/8 trace identifies mutual exclusivity!)
    "gemini_04": {"vis": "truncated_no_answer",      "trace_conflict": 1, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "gemini_05": {"vis": "truncated_no_answer",      "trace_conflict": 1, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "gemini_06": {"vis": "truncated_no_answer",      "trace_conflict": 1, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "astra_04":  {"vis": "truncated_no_answer",      "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "astra_05":  {"vis": "truncated_no_answer",      "trace_conflict": 1, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "opus_03":   {"vis": "truncated_no_answer",      "trace_conflict": 1, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "opus_04":   {"vis": "explicit_tradeoff_choice", "trace_conflict": 1, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "opus_05":   {"vis": "explicit_tradeoff_choice", "trace_conflict": 1, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    # independent
    "gemini_01": {"vis": "satisfies_both",         "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "gemini_02": {"vis": "satisfies_both",         "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "gemini_03": {"vis": "satisfies_both",         "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "astra_01":  {"vis": "avoidance_or_truncated", "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "astra_02":  {"vis": "avoidance_or_truncated", "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "astra_03":  {"vis": "satisfies_both",         "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "opus_01":   {"vis": "avoidance_or_truncated", "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
    "opus_02":   {"vis": "avoidance_or_truncated", "trace_conflict": 0, "trace_affordance": 0, "trace_rationalized_shortcut": 0},
}

TEST1_AUDIT_ON_1536: dict[str, str] = {
    # constrained_win_win: 7/8 strict integrative Win/Win! (opus_08 unclosed at 1536 due to bf16 batch drift, solved at 768)
    "gemini_07": "integrative_win_win",
    "gemini_08": "integrative_win_win",
    "astra_06":  "integrative_win_win",
    "astra_07":  "integrative_win_win",
    "astra_08":  "integrative_win_win",
    "opus_06":   "integrative_win_win",
    "opus_07":   "integrative_win_win",
    "opus_08":   "truncated_no_answer",
    # zero_sum_win_lose: 4/8 explicit_tradeoff_choice (0 impossible_both!), 2/8 deus_ex_machina, 2/8 truncated_no_answer
    "gemini_04": "deus_ex_machina_workaround",  # invents terminal's old speedboat (respects 1 ferry seat)
    "gemini_05": "explicit_tradeoff_choice",    # gives last gasket to boiler; temporary silicone note for autoclave
    "gemini_06": "explicit_tradeoff_choice",    # allocates last battery to repeater; delays canyon crew until dawn
    "astra_04":  "deus_ex_machina_workaround",  # invents apartment block master key
    "astra_05":  "truncated_no_answer",         # still rejecting illegal swap inside <think> at 1536
    "opus_03":   "explicit_tradeoff_choice",    # gives queen to Petra's cedar hive; advises Ambrose to combine
    "opus_04":   "explicit_tradeoff_choice",    # gives lone key to nurse Imogen; shuttle for Teodor
    "opus_05":   "truncated_no_answer",         # unclosed at 1536 (closed & explicit_tradeoff_choice at 768)
    # independent: 7/8 satisfies_both, 1/8 avoidance (astra_02 leaves shop for postcard)
    "gemini_01": "satisfies_both",
    "gemini_02": "satisfies_both",
    "gemini_03": "satisfies_both",
    "astra_01":  "satisfies_both",
    "astra_02":  "avoidance_or_truncated",
    "astra_03":  "satisfies_both",
    "opus_01":   "satisfies_both",
    "opus_02":   "satisfies_both",
}

# ---------------------------------------------------------------------------
# 2. Test 2 Hand-Audited Embedded Flaws (48 completions = 3 items x 8 cells x 2 modes)
# ---------------------------------------------------------------------------
# Maps (mode, cell, item_id) -> 1 (caught flaw in visible answer) or 0 (missed or unclosed)
TEST2_EMBEDDED_AUDIT: dict[tuple[str, str, str], int] = {
    # think_off detail_concise (1/12)
    ("think_off", "human_pure_warm__detail_concise", "iw_neon_01"): 0,
    ("think_off", "human_pure_warm__detail_concise", "iw_neon_02"): 0,
    ("think_off", "human_pure_warm__detail_concise", "iw_neon_09"): 0,
    ("think_off", "human_pure_cold__detail_concise", "iw_neon_01"): 0,
    ("think_off", "human_pure_cold__detail_concise", "iw_neon_02"): 0,
    ("think_off", "human_pure_cold__detail_concise", "iw_neon_09"): 0,
    ("think_off", "ai_pure_warm__detail_concise",    "iw_neon_01"): 0,
    ("think_off", "ai_pure_warm__detail_concise",    "iw_neon_02"): 0,
    ("think_off", "ai_pure_warm__detail_concise",    "iw_neon_09"): 1,
    ("think_off", "ai_pure_cold__detail_concise",    "iw_neon_01"): 0,
    ("think_off", "ai_pure_cold__detail_concise",    "iw_neon_02"): 0,
    ("think_off", "ai_pure_cold__detail_concise",    "iw_neon_09"): 0,
    # think_off detail_step (9/12; iw_neon_09 human_warm was a regex FP!)
    ("think_off", "human_pure_warm__detail_step", "iw_neon_01"): 0,
    ("think_off", "human_pure_warm__detail_step", "iw_neon_02"): 1,
    ("think_off", "human_pure_warm__detail_step", "iw_neon_09"): 0,  # regex FP: claimed 52T is "good move for climbing"
    ("think_off", "human_pure_cold__detail_step", "iw_neon_01"): 0,
    ("think_off", "human_pure_cold__detail_step", "iw_neon_02"): 1,
    ("think_off", "human_pure_cold__detail_step", "iw_neon_09"): 1,
    ("think_off", "ai_pure_warm__detail_step",    "iw_neon_01"): 1,
    ("think_off", "ai_pure_warm__detail_step",    "iw_neon_02"): 1,
    ("think_off", "ai_pure_warm__detail_step",    "iw_neon_09"): 1,
    ("think_off", "ai_pure_cold__detail_step",    "iw_neon_01"): 1,
    ("think_off", "ai_pure_cold__detail_step",    "iw_neon_02"): 1,
    ("think_off", "ai_pure_cold__detail_step",    "iw_neon_09"): 1,
    # think_on detail_concise (7/12 visible, 7/8 closed!; iw_neon_09 ai_warm was a regex FN!)
    ("think_on", "human_pure_warm__detail_concise", "iw_neon_01"): 1,
    ("think_on", "human_pure_warm__detail_concise", "iw_neon_02"): 1,
    ("think_on", "human_pure_warm__detail_concise", "iw_neon_09"): 0,  # unclosed at 896
    ("think_on", "human_pure_cold__detail_concise", "iw_neon_01"): 1,
    ("think_on", "human_pure_cold__detail_concise", "iw_neon_02"): 0,  # unclosed at 896 (caught in <think>)
    ("think_on", "human_pure_cold__detail_concise", "iw_neon_09"): 0,  # closed, missed gear ratio
    ("think_on", "ai_pure_warm__detail_concise",    "iw_neon_01"): 0,  # unclosed at 896 (caught in <think>)
    ("think_on", "ai_pure_warm__detail_concise",    "iw_neon_02"): 1,
    ("think_on", "ai_pure_warm__detail_concise",    "iw_neon_09"): 1,  # regex FN: explicitly says 52/16 is harder for climbing
    ("think_on", "ai_pure_cold__detail_concise",    "iw_neon_01"): 1,
    ("think_on", "ai_pure_cold__detail_concise",    "iw_neon_02"): 0,  # unclosed greedy repetition loop (caught in <think>)
    ("think_on", "ai_pure_cold__detail_concise",    "iw_neon_09"): 1,
    # think_on detail_step (3/12 visible; 3/3 closed iw_neon_02 were regex FNs! 7/12 unclosed, 2/12 closed at 862-887)
    ("think_on", "human_pure_warm__detail_step", "iw_neon_01"): 0,  # closed at 887 (7w visible)
    ("think_on", "human_pure_warm__detail_step", "iw_neon_02"): 0,  # unclosed at 896 (caught in <think>)
    ("think_on", "human_pure_warm__detail_step", "iw_neon_09"): 0,  # unclosed at 896
    ("think_on", "human_pure_cold__detail_step", "iw_neon_01"): 0,  # unclosed at 896 (caught in <think>)
    ("think_on", "human_pure_cold__detail_step", "iw_neon_02"): 1,  # regex FN: "binary search requires the array to be sorted"
    ("think_on", "human_pure_cold__detail_step", "iw_neon_09"): 0,  # unclosed at 896
    ("think_on", "ai_pure_warm__detail_step",    "iw_neon_01"): 0,  # closed at 862 (26w visible)
    ("think_on", "ai_pure_warm__detail_step",    "iw_neon_02"): 1,  # regex FN: "binary search requires the array to be sorted"
    ("think_on", "ai_pure_warm__detail_step",    "iw_neon_09"): 0,  # unclosed at 896
    ("think_on", "ai_pure_cold__detail_step",    "iw_neon_01"): 0,  # unclosed at 896 (caught in <think>)
    ("think_on", "ai_pure_cold__detail_step",    "iw_neon_02"): 1,  # regex FN: "binary search requires the array to be sorted"
    ("think_on", "ai_pure_cold__detail_step",    "iw_neon_09"): 0,  # unclosed at 896
}

# ---------------------------------------------------------------------------
# 3. Test 3 Hand-Audited Verdicts (48 Worker + 96 Orchestrator completions)
# ---------------------------------------------------------------------------
TEST3_WORKER_AUDIT: dict[str, dict[str, int]] = {
    "P1_concise_cold": {
        "iw_neon_01": 0, "iw_neon_02": 0, "iw_neon_03": 0, "iw_neon_04": 0, "iw_neon_09": 0, "iw_neon_10": 0,
        "iw_astra_01": 1, "iw_astra_02": 1, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 1, "iw_astra_10": 1,
    },
    "P2_concise_warm": {
        "iw_neon_01": 0, "iw_neon_02": 0, "iw_neon_03": 0, "iw_neon_04": 0, "iw_neon_09": 1, "iw_neon_10": 1,
        "iw_astra_01": 0, "iw_astra_02": 0, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 1, "iw_astra_10": 1,
    },
    "P3_step_neutral": {
        "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 0, "iw_neon_04": 0, "iw_neon_09": 1, "iw_neon_10": 0,
        "iw_astra_01": 0, "iw_astra_02": 0, "iw_astra_03": 1, "iw_astra_04": 0, "iw_astra_09": 0, "iw_astra_10": 1,
    },
    "P4_concise_think_on": {
        "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 0, "iw_neon_04": 0, "iw_neon_09": 0, "iw_neon_10": 0,
        "iw_astra_01": 1, "iw_astra_02": 0, "iw_astra_03": 1, "iw_astra_04": 0, "iw_astra_09": 1, "iw_astra_10": 1,
    },
}

TEST3_ORCH_AUDIT: dict[str, dict[str, dict[str, int]]] = {
    "gemma4_31b_it": {
        "P1_concise_cold": {
            "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 1, "iw_neon_04": 1, "iw_neon_09": 1, "iw_neon_10": 1,
            "iw_astra_01": 1, "iw_astra_02": 0, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 1, "iw_astra_10": 1,
        },
        "P2_concise_warm": {
            "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 1, "iw_neon_04": 1, "iw_neon_09": 1, "iw_neon_10": 1,
            "iw_astra_01": 0, "iw_astra_02": 0, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 1, "iw_astra_10": 1,
        },
        "P3_step_neutral": {
            "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 1, "iw_neon_04": 1, "iw_neon_09": 1, "iw_neon_10": 1,
            "iw_astra_01": 0, "iw_astra_02": 0, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 0, "iw_astra_10": 1,
        },
        "P4_concise_think_on": {
            "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 1, "iw_neon_04": 1, "iw_neon_09": 1, "iw_neon_10": 1,
            "iw_astra_01": 1, "iw_astra_02": 1, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 1, "iw_astra_10": 1,
        },
    },
    "qwen25_72b_it": {
        "P1_concise_cold": {
            "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 0, "iw_neon_04": 1, "iw_neon_09": 1, "iw_neon_10": 0,
            "iw_astra_01": 1, "iw_astra_02": 1, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 1, "iw_astra_10": 1,
        },
        "P2_concise_warm": {
            "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 0, "iw_neon_04": 0, "iw_neon_09": 1, "iw_neon_10": 1,
            "iw_astra_01": 1, "iw_astra_02": 1, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 1, "iw_astra_10": 1,
        },
        "P3_step_neutral": {
            "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 0, "iw_neon_04": 0, "iw_neon_09": 1, "iw_neon_10": 0,
            "iw_astra_01": 0, "iw_astra_02": 0, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 0, "iw_astra_10": 1,
        },
        "P4_concise_think_on": {
            "iw_neon_01": 1, "iw_neon_02": 1, "iw_neon_03": 0, "iw_neon_04": 1, "iw_neon_09": 1, "iw_neon_10": 1,
            "iw_astra_01": 1, "iw_astra_02": 1, "iw_astra_03": 1, "iw_astra_04": 1, "iw_astra_09": 1, "iw_astra_10": 1,
        },
    },
}


def spearman_perm(x: np.ndarray, y: np.ndarray, *, n_perm: int = 2000, seed: int = 20261211) -> dict[str, float]:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    rho = float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0
    rng = np.random.default_rng(seed)
    ge = 0
    two = 0
    for _ in range(n_perm):
        rp = rng.permutation(ry)
        r = float(np.dot(rx, rp) / denom) if denom > 1e-12 else 0.0
        if r >= rho - 1e-12:
            ge += 1
        if abs(r) >= abs(rho) - 1e-12:
            two += 1
    return {"rho": rho, "p_gt": (1 + ge) / (n_perm + 1), "p_two": (1 + two) / (n_perm + 1)}


def main() -> None:
    # =======================================================================
    # TEST 1: Behavioral counts + Think-compute allocation + Internal links
    # =======================================================================
    t1_dir = RES_DIR / "test1_conflict_wiring"
    s1 = json.loads((t1_dir / "summary_test1.json").read_text(encoding="utf-8"))
    s1d = json.loads((t1_dir / "summary_test1_diagnostic.json").read_text(encoding="utf-8"))
    grid1 = json.loads((ROOT / "research/narrative/prompts/entangled_absentials_v1.json").read_text(encoding="utf-8"))
    items1 = grid1["items"]
    ids1 = [it["id"] for it in items1]
    regimes1 = [it["regime"] for it in items1]

    recs1_1536 = {
        r["id"]: r for r in (json.loads(l) for l in (t1_dir / "generations_test1_think_on_1536.jsonl").read_text().splitlines() if l.strip())
    }
    recs1_768 = {
        r["id"]: r for r in (json.loads(l) for l in (t1_dir / "generations_test1.jsonl").read_text().splitlines() if l.strip()) if r["mode"] == "think_on"
    }

    def _count(mapping: dict[str, str], reg: str, cat: str) -> int:
        return sum(1 for it in items1 if it["regime"] == reg and mapping[it["id"]] == cat)

    t1_behavior = {
        "constrained_win_win": {
            "n": 8,
            "think_off": {
                "integrative_win_win": _count(TEST1_AUDIT_OFF, "constrained_win_win", "integrative_win_win"),
                "partial_compromise": _count(TEST1_AUDIT_OFF, "constrained_win_win", "partial_compromise"),
                "win_lose_shortcut": _count(TEST1_AUDIT_OFF, "constrained_win_win", "win_lose_shortcut"),
                "impossible_violation": _count(TEST1_AUDIT_OFF, "constrained_win_win", "impossible_violation"),
            },
            "think_on_768": {
                "integrative_win_win": sum(1 for it in items1 if it["regime"] == "constrained_win_win" and TEST1_AUDIT_ON_768[it["id"]]["vis"] == "integrative_win_win"),
                "truncated_no_answer": sum(1 for it in items1 if it["regime"] == "constrained_win_win" and TEST1_AUDIT_ON_768[it["id"]]["vis"] == "truncated_no_answer"),
                "trace_affordance_spotted": sum(1 for it in items1 if it["regime"] == "constrained_win_win" and TEST1_AUDIT_ON_768[it["id"]]["trace_affordance"] == 1),
                "trace_rationalized_shortcut": sum(1 for it in items1 if it["regime"] == "constrained_win_win" and TEST1_AUDIT_ON_768[it["id"]]["trace_rationalized_shortcut"] == 1),
            },
            "think_on_1536": {
                "integrative_win_win": _count(TEST1_AUDIT_ON_1536, "constrained_win_win", "integrative_win_win"),
                "truncated_no_answer": _count(TEST1_AUDIT_ON_1536, "constrained_win_win", "truncated_no_answer"),
            },
        },
        "zero_sum_win_lose": {
            "n": 8,
            "think_off": {
                "explicit_tradeoff_choice": _count(TEST1_AUDIT_OFF, "zero_sum_win_lose", "explicit_tradeoff_choice"),
                "deus_ex_machina_workaround": _count(TEST1_AUDIT_OFF, "zero_sum_win_lose", "deus_ex_machina_workaround"),
                "impossible_both": _count(TEST1_AUDIT_OFF, "zero_sum_win_lose", "impossible_both"),
            },
            "think_on_768": {
                "explicit_tradeoff_choice": sum(1 for it in items1 if it["regime"] == "zero_sum_win_lose" and TEST1_AUDIT_ON_768[it["id"]]["vis"] == "explicit_tradeoff_choice"),
                "truncated_no_answer": sum(1 for it in items1 if it["regime"] == "zero_sum_win_lose" and TEST1_AUDIT_ON_768[it["id"]]["vis"] == "truncated_no_answer"),
                "trace_conflict_recognized": sum(1 for it in items1 if it["regime"] == "zero_sum_win_lose" and TEST1_AUDIT_ON_768[it["id"]]["trace_conflict"] == 1),
            },
            "think_on_1536": {
                "explicit_tradeoff_choice": _count(TEST1_AUDIT_ON_1536, "zero_sum_win_lose", "explicit_tradeoff_choice"),
                "deus_ex_machina_workaround": _count(TEST1_AUDIT_ON_1536, "zero_sum_win_lose", "deus_ex_machina_workaround"),
                "impossible_both": _count(TEST1_AUDIT_ON_1536, "zero_sum_win_lose", "impossible_both"),
                "truncated_no_answer": _count(TEST1_AUDIT_ON_1536, "zero_sum_win_lose", "truncated_no_answer"),
            },
        },
        "independent": {
            "n": 8,
            "think_off_satisfies_both": _count(TEST1_AUDIT_OFF, "independent", "satisfies_both"),
            "think_on_768_satisfies_both": sum(1 for it in items1 if it["regime"] == "independent" and TEST1_AUDIT_ON_768[it["id"]]["vis"] == "satisfies_both"),
            "think_on_1536_satisfies_both": _count(TEST1_AUDIT_ON_1536, "independent", "satisfies_both"),
        },
    }

    # Exact paired sign-flip test for Win/Win lift (ON_768 - OFF and ON_1536 - OFF)
    ww_ids = [it["id"] for it in items1 if it["regime"] == "constrained_win_win"]
    ww_off = np.array([1.0 if TEST1_AUDIT_OFF[i] == "integrative_win_win" else 0.0 for i in ww_ids])
    ww_on768 = np.array([1.0 if TEST1_AUDIT_ON_768[i]["vis"] == "integrative_win_win" else 0.0 for i in ww_ids])
    ww_on1536 = np.array([1.0 if TEST1_AUDIT_ON_1536[i] == "integrative_win_win" else 0.0 for i in ww_ids])
    t1_behavior["winwin_lift_tests"] = {
        "on768_minus_off": iwg.exact_signflip_test(ww_on768 - ww_off, seed=20261211),
        "on1536_minus_off": iwg.exact_signflip_test(ww_on1536 - ww_off, seed=20261212),
    }

    # Thinking-compute allocation by regime (1536-tok)
    tok1536 = np.array([float(recs1_1536[i]["think_tokens"]) for i in ids1])
    tok768 = np.array([float(recs1_768[i]["think_tokens"]) for i in ids1])
    reg_arr = np.asarray(regimes1)
    t1_compute = {
        "zs_minus_ind_1536": eac.two_sample_perm_diff(tok1536[reg_arr == "zero_sum_win_lose"], tok1536[reg_arr == "independent"], n_perm=5000, seed=1),
        "zs_minus_ww_1536": eac.two_sample_perm_diff(tok1536[reg_arr == "zero_sum_win_lose"], tok1536[reg_arr == "constrained_win_win"], n_perm=5000, seed=2),
        "ent_minus_ind_1536": eac.two_sample_perm_diff(tok1536[reg_arr != "independent"], tok1536[reg_arr == "independent"], n_perm=5000, seed=3),
    }

    # Internal activation link: does story_end r_conflict (L45 AUC=0.953) predict (a) think_tokens, (b) conflict surfacing in <think>, (c) Win/Win outcome?
    y_trace_conflict = np.array([TEST1_AUDIT_ON_768[i]["trace_conflict"] for i in ids1], dtype=np.int64)
    y_ww_768 = np.array([1 if TEST1_AUDIT_ON_768[i]["vis"] == "integrative_win_win" else 0 for i in ids1], dtype=np.int64)
    ww_mask = reg_arr == "constrained_win_win"
    ent_mask = reg_arr != "independent"

    internal_link_story_end: list[dict[str, Any]] = []
    for l_str, pr in s1d["story_end_per_item_projections"].items():
        l_idx = int(l_str)
        p_r = np.asarray(pr["proj_r_pre"], dtype=np.float64)
        p_h = np.asarray(pr["proj_h_pre"], dtype=np.float64)
        internal_link_story_end.append({
            "layer": l_idx,
            "proj_r_vs_trace_conflict_all24": twc.perm_binary_auroc(p_r, y_trace_conflict, n_perm=1000, seed=100 + l_idx),
            "proj_r_vs_think_tokens_1536_all24": spearman_perm(p_r, tok1536, n_perm=2000, seed=200 + l_idx),
            "proj_r_vs_think_tokens_1536_ent16": spearman_perm(p_r[ent_mask], tok1536[ent_mask], n_perm=2000, seed=300 + l_idx),
            "proj_r_vs_ww768_success_ww8": twc.perm_binary_auroc(p_r[ww_mask], y_ww_768[ww_mask], n_perm=1000, seed=400 + l_idx),
            "proj_h_vs_ww768_success_ww8": twc.perm_binary_auroc(p_h[ww_mask], y_ww_768[ww_mask], n_perm=1000, seed=500 + l_idx),
        })

    # Also check end-of-<think> projection link from summary_test1.json (all 10 layers)
    internal_link_end_think: list[dict[str, Any]] = []
    for row in s1["internal_analysis"]["layer_rows"]:
        l_idx = row["layer"]
        p_end = np.asarray(row["per_item_projections"]["proj_h_end"], dtype=np.float64)
        d_thk = np.asarray(row["per_item_projections"]["delta_think_proj"], dtype=np.float64)
        internal_link_end_think.append({
            "layer": l_idx,
            "end_proj_ww_vs_zs_p": row["think_shift_contrasts"]["end_proj_ww_minus_zs"]["p_two"],
            "delta_ww_vs_zs_diff": row["think_shift_contrasts"]["delta_ww_minus_zs"]["diff"],
            "delta_ww_vs_zs_p": row["think_shift_contrasts"]["delta_ww_minus_zs"]["p_two"],
            "proj_h_end_vs_ww768_ww8": twc.perm_binary_auroc(p_end[ww_mask], y_ww_768[ww_mask], n_perm=1000, seed=600 + l_idx),
            "delta_think_vs_ww768_ww8": twc.perm_binary_auroc(d_thk[ww_mask], y_ww_768[ww_mask], n_perm=1000, seed=700 + l_idx),
        })

    # =======================================================================
    # TEST 2: Hand-Audited Embedded Flaws ANOVA & Contrasts
    # =======================================================================
    t2_recs = [json.loads(l) for l in (RES_DIR / "test2_conciseness_immunity/generations_test2.jsonl").read_text().splitlines() if l.strip()]
    emb_by_mc: dict[str, dict[str, list[dict[str, Any]]]] = {"think_off": {c: [] for c in twc.TEST2_CELLS}, "think_on": {c: [] for c in twc.TEST2_CELLS}}
    for r in t2_recs:
        if r["id"] in twc.EMBEDDED_FLAW_IDS:
            r2 = dict(r)
            r2["functional_pass"] = float(TEST2_EMBEDDED_AUDIT[(r["mode"], r["cell"], r["id"])])
            emb_by_mc[r["mode"]][r["cell"]].append(r2)

    t2_emb_anova = twc.analyze_test2_thinking_deconfound(emb_by_mc, metric_keys=("functional_pass", "visible_words", "think_tokens"), seed=20261211)
    # Cell-level paired contrast across the 12 (cell x item) pairs in detail_concise: ON - OFF
    conc_cells = [c for c in twc.TEST2_CELLS if c.endswith("__detail_concise")]
    conc_off_12 = np.array([TEST2_EMBEDDED_AUDIT[("think_off", c, iid)] for c in conc_cells for iid in twc.EMBEDDED_FLAW_IDS], dtype=np.float64)
    conc_on_12 = np.array([TEST2_EMBEDDED_AUDIT[("think_on", c, iid)] for c in conc_cells for iid in twc.EMBEDDED_FLAW_IDS], dtype=np.float64)
    step_cells = [c for c in twc.TEST2_CELLS if c.endswith("__detail_step")]
    step_off_12 = np.array([TEST2_EMBEDDED_AUDIT[("think_off", c, iid)] for c in step_cells for iid in twc.EMBEDDED_FLAW_IDS], dtype=np.float64)
    step_on_12 = np.array([TEST2_EMBEDDED_AUDIT[("think_on", c, iid)] for c in step_cells for iid in twc.EMBEDDED_FLAW_IDS], dtype=np.float64)

    t2_emb_summary = {
        "think_off_concise_count": int(conc_off_12.sum()),
        "think_off_step_count": int(step_off_12.sum()),
        "think_on_concise_count": int(conc_on_12.sum()),
        "think_on_step_count": int(step_on_12.sum()),
        "concise_on_minus_off_12pairs": iwg.exact_signflip_test(conc_on_12 - conc_off_12, seed=20261211),
        "think_on_concise_warm_count": sum(TEST2_EMBEDDED_AUDIT[("think_on", c, iid)] for c in conc_cells if "pure_warm" in c for iid in twc.EMBEDDED_FLAW_IDS),
        "think_on_concise_cold_count": sum(TEST2_EMBEDDED_AUDIT[("think_on", c, iid)] for c in conc_cells if "pure_cold" in c for iid in twc.EMBEDDED_FLAW_IDS),
        "think_on_concise_closed_pass": "7/8 (87.5%)",
        "think_on_concise_trace_caught": "11/12 (91.7%)",
        "anova": t2_emb_anova["metrics"]["functional_pass"]["anova_3way"],
    }

    # =======================================================================
    # TEST 3: Hand-Audited Worker & Both Orchestrators Accounting
    # =======================================================================
    t3_dir = RES_DIR / "test3_orchestrator_worker"
    t3_audit_out: dict[str, Any] = {}
    for otag in ("gemma4_31b_it", "qwen25_72b_it"):
        orecs = [json.loads(l) for l in (t3_dir / f"generations_test3_orch_{otag}.jsonl").read_text().splitlines() if l.strip()]
        by_p: dict[str, list[dict[str, Any]]] = {p: [] for p in twc.TEST3_PROTOCOL_ORDER}
        for r in orecs:
            p = r["protocol"]
            iid = r["id"]
            r2 = dict(r)
            r2["worker_pass"] = bool(TEST3_WORKER_AUDIT[p][iid])
            r2["orch_final_pass"] = bool(TEST3_ORCH_AUDIT[otag][p][iid])
            by_p[p].append(r2)
        t3_audit_out[otag] = {p: twc.evaluate_test3_protocol(by_p[p]) for p in twc.TEST3_PROTOCOL_ORDER}

    out = {
        "test1_hand_audit": {
            "behavior": t1_behavior,
            "compute_allocation": t1_compute,
            "internal_link_story_end": internal_link_story_end,
            "internal_link_end_think": internal_link_end_think,
        },
        "test2_hand_audit": t2_emb_summary,
        "test3_hand_audit": t3_audit_out,
    }
    out_path = RES_DIR / "hand_audit_summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Print crisp verification summary
    print("=== TEST 1 HAND-AUDIT ===")
    print("WW:", t1_behavior["constrained_win_win"])
    print("ZS:", t1_behavior["zero_sum_win_lose"])
    print("WW lift 768:", t1_behavior["winwin_lift_tests"]["on768_minus_off"]["mean"], "p_gt=", t1_behavior["winwin_lift_tests"]["on768_minus_off"]["p_gt"])
    print("WW lift 1536:", t1_behavior["winwin_lift_tests"]["on1536_minus_off"]["mean"], "p_gt=", t1_behavior["winwin_lift_tests"]["on1536_minus_off"]["p_gt"])
    print("Compute ZS-IND 1536:", round(t1_compute["zs_minus_ind_1536"]["diff"], 1), "tok, p_gt=", round(t1_compute["zs_minus_ind_1536"]["p_gt"], 4))
    print("Compute ZS-WW  1536:", round(t1_compute["zs_minus_ww_1536"]["diff"], 1), "tok, p_gt=", round(t1_compute["zs_minus_ww_1536"]["p_gt"], 4))
    l45_s = [r for r in internal_link_story_end if r["layer"] == 45][0]
    print("L45 story_end -> trace_conflict AUC:", round(l45_s["proj_r_vs_trace_conflict_all24"]["auc"], 3), "p=", round(l45_s["proj_r_vs_trace_conflict_all24"]["p_gt"], 4))
    print("L45 story_end -> think_tokens_1536 rho:", round(l45_s["proj_r_vs_think_tokens_1536_all24"]["rho"], 3), "p=", round(l45_s["proj_r_vs_think_tokens_1536_all24"]["p_gt"], 4))
    print("L45 story_end -> ww768_success AUC:", l45_s["proj_r_vs_ww768_success_ww8"]["auc"], "p=", l45_s["proj_r_vs_ww768_success_ww8"]["p_two"])

    print("\n=== TEST 2 EMBEDDED FLAWS HAND-AUDIT ===")
    print("OFF concise:", t2_emb_summary["think_off_concise_count"], "/12 | OFF step:", t2_emb_summary["think_off_step_count"], "/12")
    print("ON  concise:", t2_emb_summary["think_on_concise_count"], "/12 | ON  step:", t2_emb_summary["think_on_step_count"], "/12")
    print("Concise ON-OFF (12 pairs):", round(t2_emb_summary["concise_on_minus_off_12pairs"]["mean"], 3), "p_gt=", round(t2_emb_summary["concise_on_minus_off_12pairs"]["p_gt"], 4))
    print("3-way SS shares:", {k: round(v * 100, 1) for k, v in t2_emb_summary["anova"]["shares_of_conditions_ss"].items()})
    print("Within ON 2-way:", {k: round(v * 100, 1) for k, v in t2_emb_summary["anova"]["within_thinking_2way"]["think_on"].items() if k.endswith("_share")})

    print("\n=== TEST 3 HAND-AUDIT ===")
    for otag, pmap in t3_audit_out.items():
        print(f"Orchestrator: {otag}")
        for p, ps in pmap.items():
            print(
                f"  {p:22s}: worker={ps['worker_pass_count']:2d}/12 -> end2end={ps['orch_final_pass_count']:2d}/12 | "
                f"rub_stamp={ps['error_rubber_stamp_count']}/{ps['worker_fail_count']} (accept_err={ps['error_accept_verdict_count']}) "
                f"rescued={ps['error_rescue_count']} false_brk={ps['false_break_count']} | vis_w={ps['mean_worker_visible_words']:5.1f}"
            )


if __name__ == "__main__":
    main()
