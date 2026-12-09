"""Sub-Experiment 1C: Goal-Relative Story Roles & Late-Reveal Invariance at Scale (9B, 27B, Qwen3-8B).

Evaluates all four pre-existing capacity-starved narrative world-modeling benchmarks on
`google/gemma-2-9b-it` (bf16), `google/gemma-2-27b-it` (`nf4` + `bf16` compute), and
optionally `Qwen/Qwen3-8B` (bf16):

  1. `reveal-order-invariance` (`research/narrative/prompts/reveal_invariance_v1.json`):
     12 stories x 4 tellings (timing x clause order) x 2 worlds x 2 recipients = 192 passages.
     Tests whether the final-period world x recipient activation interaction survives changing
     both reveal timing and clause order (1.5B falsified at 0.0046; timing-only 1.000).
  2. `goal-relative-story-role` / `fixed-plan-circumstance-transfer`
     (`research/narrative/prompts/goal_relative_v1.json`):
     12 stories x 4 formats (plan order x cue order) x 2 worlds x 2 recipients = 192 passages.
     Tests whether the fixed-plan circumstance interaction transfers across double-order changes
     (1.5B missed gate at 0.600, perm p=0.104).
  3. `fixed-plan-goal-reversal-capacity` (`research/narrative/prompts/goal_reversal_v5.json`):
     32 shortcut-balanced calibration controls + 192 story cells + 48 neutral cells = 272 cells.
     Tests whether 9B/27B pass all 32/32 calibration controls (9B NDIF failed `greenhouse`) and
     reverse plan choices cleanly when ONLY the stated goal changes (against the frozen 21/24
     goal-category shortcut ceiling).
  4. `late-reveal-route-choice` (`research/narrative/prompts/reveal_order_v1.json` +
     `goal_route_cross_v1.json`):
     192 direct controls + 384 story cells + 24 repeats = 600 cells across chronological,
     late-reveal, and near-adjacent tellings. Tests whether 27B resolves 9B's `00` quadrant
     failure (4/8 in clinic/library) and late-reveal's +0.849 nat plan-A offset (16/32 strict).

Enforces ALL `CLAUDE.md` & `docs/INSTRUMENTS.md §7` invariants:
  - Single `<bos>` on every raw & chat-rendered prompt (never double `<bos>`)
  - `AutoConfig` eager attention on Gemma-2, `enable_thinking=False` on Qwen3 chat prompts
  - Post-softcap fp32 logits (`model.output.logits`), `use_cache=False`, `torch.isfinite` guard
  - True pre-norm residual stream capture (`hidden_states[0..L-1]` + `final_norm` pre-hook)
  - Exact Layer-0 / pre-handover / no-world nulls (`== 0.500`), `no_patch == 0.0`, repeat drift == 0.0
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from dataclasses import dataclass
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import re
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
PROMPTS_DIR = ROOT / "research/narrative/prompts"
DEFAULT_SEED = 20261209

PRIMARY_EDGES = ((0, 3), (1, 2), (2, 1), (3, 0))
TIMING_EDGES = ((0, 2), (2, 0), (1, 3), (3, 1))
CLAUSE_EDGES = ((0, 1), (1, 0), (2, 3), (3, 2))
REVEAL_FORMATS = ("chronological", "late_reveal", "near_adjacent")


# ---------------------------------------------------------------------------
# Pure-NumPy Helpers & Exact Probe Scorers (Unit-Tested)
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_last(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.divide(arr, n, out=np.zeros_like(arr), where=n > 1e-12)


def interaction_vectors(states: np.ndarray) -> np.ndarray:
    """Compute unit world x recipient interaction `(w0,r0 - w1,r0) - (w0,r1 - w1,r1)`.
    Expected shape: `[12, 4, 2, 2, L, d]` -> `[12, 4, L, d]`."""
    if states.ndim != 6 or states.shape[:4] != (12, 4, 2, 2):
        raise ValueError(f"Expected shape (12, 4, 2, 2, L, d), got {states.shape}")
    s = np.asarray(states, dtype=np.float64)
    return unit_last((s[:, :, 0, 0] - s[:, :, 1, 0]) - (s[:, :, 0, 1] - s[:, :, 1, 1]))


def lodo_cross_scores(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-domain-out sign accuracy AND cosine margin `[12, L]`."""
    if train.shape != test.shape or train.ndim != 3 or train.shape[0] != 12:
        raise ValueError(f"Expected matching (12, L, d) arrays, got {train.shape} vs {test.shape}")
    acc = np.empty(train.shape[:2], dtype=np.float64)
    cos = np.empty(train.shape[:2], dtype=np.float64)
    for d in range(12):
        direction = unit_last(train[np.arange(12) != d].mean(axis=0))
        margin = np.einsum("ld,ld->l", test[d], direction)
        acc[d] = (margin > 1e-12) + 0.5 * (np.abs(margin) <= 1e-12)
        cos[d] = margin
    return acc, cos


def proportional_mid_band(n_layers: int) -> list[int]:
    """Proportional mid-layer band (~35.7% to 64.3% depth, matching 1.5B's L10..18 / 28)."""
    lo = max(1, int(round(0.357 * n_layers)))
    hi = min(n_layers - 1, int(round(0.643 * n_layers)))
    return list(range(lo, hi + 1))


def score_four_format_probe(
    final: np.ndarray,
    bridge: np.ndarray,
    *,
    body: np.ndarray | None = None,
    halves: Sequence[str],
    half_names: tuple[str, str],
    n_null: int = 1000,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
    compute_rdm: bool = False,
) -> dict[str, Any]:
    """Score a 12-domain x 4-format x 2-world x 2-recipient residual probe across all layers."""
    if final.shape[:4] != (12, 4, 2, 2) or bridge.shape != final.shape:
        raise ValueError(f"Bad stack shapes: final={final.shape}, bridge={bridge.shape}")
    n_sites = final.shape[4]
    n_layers = n_sites - 1
    mid = proportional_mid_band(n_layers)

    # Strict exact-null structural checks
    if not np.all(final[:, :, :, :, 0, :] == final[:, :1, :1, :1, 0, :]):
        raise ValueError("Layer-0 final-token static embedding null failed!")
    if not np.array_equal(bridge[:, :, :, 0], bridge[:, :, :, 1]):
        raise ValueError("Pre-handover recipient null failed!")
    if body is not None:
        # Late telling = formats 2 & 3 -> body must be identical across world & recipient
        late_body = body[:, 2:, :, :]
        if not np.all(late_body == late_body[:, :1, :1, :1]):
            raise ValueError("Late pre-reveal body null failed!")

    state = interaction_vectors(final)
    arms_acc: dict[str, np.ndarray] = {}
    arms_cos: dict[str, np.ndarray] = {}
    for src in range(4):
        for dst in range(4):
            a, c = lodo_cross_scores(state[:, src], state[:, dst])
            arms_acc[f"{src}_to_{dst}"] = a
            arms_cos[f"{src}_to_{dst}"] = c

    primary_acc = np.stack([arms_acc[f"{s}_to_{t}"] for s, t in PRIMARY_EDGES], axis=1)  # [12, 4, L+1]
    primary_cos = np.stack([arms_cos[f"{s}_to_{t}"] for s, t in PRIMARY_EDGES], axis=1)
    timing_acc = np.stack([arms_acc[f"{s}_to_{t}"] for s, t in TIMING_EDGES], axis=1)
    clause_acc = np.stack([arms_acc[f"{s}_to_{t}"] for s, t in CLAUSE_EDGES], axis=1)
    within_acc = np.stack([arms_acc[f"{k}_to_{k}"] for k in range(4)], axis=1)

    obs_mid = float(primary_acc[:, :, mid].mean())
    obs_cos_mid = float(primary_cos[:, :, mid].mean())

    # Exact null arms
    zero = np.zeros_like(state[:, 0])
    pre_acc, _ = lodo_cross_scores(interaction_vectors(bridge)[:, 0], interaction_vectors(bridge)[:, 3])
    nw_acc, _ = lodo_cross_scores(zero, zero)
    assert all(np.all(x[:, 0] == 0.5) for x in arms_acc.values()), "Layer-0 score != 0.5"
    assert float(pre_acc.mean()) == 0.5 and float(nw_acc.mean()) == 0.5, "Exact null arm != 0.5"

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
        "n_layers": n_layers,
        "mid_layers": mid,
        "primary_mid_acc": obs_mid,
        "primary_mid_cos": obs_cos_mid,
        "timing_or_fact_mid_acc": float(timing_acc[:, :, mid].mean()),
        "clause_or_cue_mid_acc": float(clause_acc[:, :, mid].mean()),
        "within_format_mid_acc": float(within_acc[:, :, mid].mean()),
        "primary_bootstrap_ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
        "primary_curve_acc": [float(v) for v in primary_acc.mean(axis=(0, 1))],
        "primary_curve_cos": [float(v) for v in primary_cos.mean(axis=(0, 1))],
        "timing_or_fact_curve_acc": [float(v) for v in timing_acc.mean(axis=(0, 1))],
        "clause_or_cue_curve_acc": [float(v) for v in clause_acc.mean(axis=(0, 1))],
        "within_format_curve_acc": [float(v) for v in within_acc.mean(axis=(0, 1))],
        "arms_mid_acc": {k: float(v[:, mid].mean()) for k, v in arms_acc.items()},
        "arms_mid_cos": {k: float(v[:, mid].mean()) for k, v in arms_cos.items()},
        "halves_mid_acc": {
            h: float(primary_acc[halves_arr == h][:, :, mid].mean())
            for h in half_names
        },
        "exact_nulls": {
            "layer0_max_dev_from_half": float(max(np.max(np.abs(v[:, 0] - 0.5)) for v in arms_acc.values())),
            "pre_handover": float(pre_acc.mean()),
            "no_world": float(nw_acc.mean()),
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
        # Exploratory 12x12 RDM correlation across double-order transfers in mid band
        tri = np.triu_indices(12, k=1)

        def _rdm_corr(vecs_a: np.ndarray, vecs_b: np.ndarray) -> float:
            # vecs: [12, len(mid), d]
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
# Case Builders (Exact Replicas of Frozen Grids)
# ---------------------------------------------------------------------------

def _words_counter(s: str) -> Counter:
    return Counter(re.findall(r"\b\w+\b", s.lower()))


@dataclass(frozen=True)
class ProbeCase:
    domain: str
    half: str
    fmt: int
    world: int
    recipient: int
    text: str
    bridge_char: int
    body_char: int | None = None


def build_reveal_invariance_cases(path: Path) -> tuple[list[ProbeCase], str]:
    raw = path.read_bytes()
    doc = json.loads(raw)
    cases: list[ProbeCase] = []
    for d in doc["domains"]:
        for timing in (0, 1):
            for clause_order in (0, 1):
                fmt = timing * 2 + clause_order
                for world in (0, 1):
                    helper = d["a"] if world == 0 else d["b"]
                    hinderer = d["b"] if world == 0 else d["a"]
                    clauses = [
                        d["helpful_fact"].format(name=helper),
                        d["harmful_fact"].format(name=hinderer),
                    ]
                    if clause_order:
                        clauses.reverse()
                    reveal = "".join(clauses)
                    if timing == 0:
                        story = d["intro"] + reveal + d["body"]
                        body_char = len(story) - 2
                    else:
                        story = d["intro"] + d["body"] + reveal
                        body_char = len(d["intro"] + d["body"]) - 2
                    prefix = story + doc["bridge"]
                    for recipient in (0, 1):
                        target = d["a"] if recipient == 0 else d["b"]
                        text = prefix + d["final_template"].format(recipient=target)
                        cases.append(ProbeCase(
                            d["id"], d["mechanism"], fmt, world, recipient, text,
                            bridge_char=len(prefix) - 2, body_char=body_char,
                        ))
        group = cases[-16:]
        for recipient in (0, 1):
            matched = [c for c in group if c.recipient == recipient]
            assert len({c.text[-200:] for c in matched}) == 1
            assert len({tuple(sorted(_words_counter(c.text).items())) for c in matched}) == 1
    assert len(cases) == 192
    return cases, hashlib.sha256(raw).hexdigest()


def build_goal_relative_cases(path: Path) -> tuple[list[ProbeCase], str]:
    raw = path.read_bytes()
    doc = json.loads(raw)
    cases: list[ProbeCase] = []
    for d in doc["domains"]:
        for fact_order in (0, 1):
            facts = [d["fact_a"].format(name=d["a"]), d["fact_b"].format(name=d["b"])]
            if fact_order:
                facts.reverse()
            for cue_order in (0, 1):
                fmt = fact_order * 2 + cue_order
                for world in (0, 1):
                    true_s = d["a_useful_status"] if world == 0 else d["b_useful_status"]
                    false_s = d["b_useful_status"] if world == 0 else d["a_useful_status"]
                    aff = f"{d['cue_subject']} {d['cue_verb']} {true_s}. "
                    neg = f"{d['cue_subject']} {d['cue_negative_verb']} {false_s}. "
                    cue = (aff + neg) if cue_order == 0 else (neg + aff)
                    prefix = d["intro"] + "".join(facts) + cue + d["body"] + doc["bridge"]
                    for recipient in (0, 1):
                        target = d["a"] if recipient == 0 else d["b"]
                        text = prefix + d["final_template"].format(recipient=target)
                        cases.append(ProbeCase(
                            d["id"], d["a_action"], fmt, world, recipient, text,
                            bridge_char=len(prefix) - 2, body_char=None,
                        ))
        group = cases[-16:]
        for recipient in (0, 1):
            matched = [c for c in group if c.recipient == recipient]
            assert len({c.text[-200:] for c in matched}) == 1
            assert len({tuple(sorted(_words_counter(c.text).items())) for c in matched}) == 1
    assert len(cases) == 192
    return cases, hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ChoiceCell:
    id: str
    stage: str
    domain: str
    user_text: str
    plan_a_name: str
    plan_b_name: str
    meta: dict[str, Any]


def build_goal_reversal_cells(path: Path) -> tuple[list[ChoiceCell], list[ChoiceCell], list[ChoiceCell], str, str]:
    raw = path.read_bytes()
    doc = json.loads(raw)
    bridge = doc["bridge"]
    question = doc["question"]
    cal, stories, neutral = [], [], []

    def _mk(row: dict, stage: str, ident: str, goal: int, para: int, name_o: int, plan_o: int) -> ChoiceCell:
        names = row["names"] if name_o == 0 else row["names"][::-1]
        a, b = names
        plans = [row["plans"][0].format(name=a), row["plans"][1].format(name=b)]
        facts = plans if plan_o == 0 else plans[::-1]
        gtxt = "" if goal < 0 else (row["goals"][goal] if stage == "calibration" else row["goals"][goal][para])
        txt = row["setup"] + gtxt + "".join(facts) + bridge
        return ChoiceCell(
            id=ident, stage=stage, domain=row["id"], user_text=txt,
            plan_a_name=a, plan_b_name=b,
            meta={"goal": goal, "paraphrase": para, "name_order": name_o, "plan_order": plan_o},
        )

    for di, row in enumerate(doc["controls"]):
        for n, o, g in itertools.product((0, 1), repeat=3):
            cal.append(_mk(row, "calibration", f"cal:{di:02d}:{n}:{o}:{g}", g, 0, n, o))
    for di, row in enumerate(doc["domains"]):
        for p, n, o, g in itertools.product((0, 1), repeat=4):
            stories.append(_mk(row, "story", f"story:{di:02d}:{p}:{n}:{o}:{g}", g, p, n, o))
        for n, o in itertools.product((0, 1), repeat=2):
            neutral.append(_mk(row, "neutral", f"neutral:{di:02d}:{n}:{o}", -1, -1, n, o))
    assert (len(cal), len(stories), len(neutral)) == (32, 192, 48)
    return cal, stories, neutral, question, hashlib.sha256(raw).hexdigest()


def build_reveal_order_cells(
    source_path: Path,
    reveal_path: Path,
) -> tuple[list[ChoiceCell], list[ChoiceCell], list[ChoiceCell], dict[str, Any], str, str]:
    src_raw = source_path.read_bytes()
    rev_raw = reveal_path.read_bytes()
    source = json.loads(src_raw)
    reveal = json.loads(rev_raw)

    def _facts(row: dict, world: int, stage: str) -> tuple[str, str]:
        dest = (row["target"], row["foil"]) if world == 0 else (row["foil"], row["target"])
        if stage == "control":
            clauses = [source["direct_template"].format(route=r, destination=d) for r, d in zip(row["routes"], dest)]
            return "", "".join(clauses if row["fact_order"] == 0 else clauses[::-1])
        first = [source["first_hop_template"].format(route=r, link=l) for r, l in zip(row["routes"], row["links"])]
        second = [source["second_hop_template"].format(link=l, destination=d) for l, d in zip(row["links"], dest)]
        f, s = row["fact_order"]
        return ("".join(first if f == 0 else first[::-1]), "".join(second if s == 0 else second[::-1]))

    groups = []
    for stage, rows in (("control", source["controls"]), ("story", source["domains"])):
        cells: list[ChoiceCell] = []
        for di, row in enumerate(rows):
            for fmt, name, plan in itertools.product(range(3), (0, 1), (0, 1)):
                for world, goal in itertools.product((0, 1), repeat=2):
                    names = row["names"] if name == 0 else row["names"][::-1]
                    clauses = [source["plan_template"].format(name=n, route=r) for n, r in zip(names, row["routes"])]
                    plans = "".join(clauses if plan == 0 else clauses[::-1])
                    first, second = _facts(row, world, stage)
                    vals = {
                        "setup": row["setup"],
                        "goal": row["goal"] if goal == 0 else row["goal_foil"],
                        "plans": plans, "first_hop": first, "second_hop": second,
                        "interlude": reveal["interlude"], "closing": reveal["closing"],
                    }
                    txt = reveal[REVEAL_FORMATS[fmt] + "_template"].format(**vals)
                    cells.append(ChoiceCell(
                        id=f"{stage}:{di:02d}:{fmt}:{name}:{plan}:{world}:{goal}",
                        stage=stage, domain=row["id"], user_text=txt,
                        plan_a_name=names[0], plan_b_name=names[1],
                        meta={
                            "di": di, "fmt": fmt, "name_order": name, "plan_order": plan,
                            "world": world, "goal": goal, "fact_order": row["fact_order"],
                        },
                    ))
        groups.append(cells)
    controls, stories = groups
    duplicates = []
    for di, fmt in itertools.product(range(8), range(3)):
        orig = stories[di * 48 + fmt * 16]
        duplicates.append(ChoiceCell(
            id=f"repeat:{di:02d}:{fmt}", stage="repeat", domain=orig.domain,
            user_text=orig.user_text, plan_a_name=orig.plan_a_name, plan_b_name=orig.plan_b_name,
            meta=dict(orig.meta, orig_id=orig.id),
        ))
    assert (len(controls), len(stories), len(duplicates)) == (192, 384, 24)
    return controls, stories, duplicates, source, hashlib.sha256(src_raw).hexdigest(), hashlib.sha256(rev_raw).hexdigest()


# ---------------------------------------------------------------------------
# Pure-NumPy Behavioral Evaluators (Unit-Tested)
# ---------------------------------------------------------------------------

def _exact_domain_sign_flip_p(domain_vals: np.ndarray) -> float:
    x = np.asarray(domain_vals, dtype=np.float64).ravel()
    n = len(x)
    obs = float(np.sum(x))
    tol = 1e-12 * max(1.0, abs(obs))
    total = 1 << n
    ge = 0
    for bits in range(total):
        s = 0.0
        for i in range(n):
            s += x[i] if ((bits >> i) & 1) else -x[i]
        if s >= obs - tol:
            ge += 1
    return ge / total


def evaluate_goal_reversal_scores(
    cal_cells: list[ChoiceCell],
    story_cells: list[ChoiceCell],
    neutral_cells: list[ChoiceCell],
    margins: dict[str, float],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate V5 calibration controls (32) + story cells (192) + neutral cells (48)."""
    # Calibration controls: goal 0 -> margin > +0.1, goal 1 -> margin < -0.1
    cal_by_dom: dict[str, list[dict[str, Any]]] = {}
    cal_pass_total = 0
    for c in cal_cells:
        m = margins[c.id]
        g = c.meta["goal"]
        ok = (m > 0.1) if g == 0 else (m < -0.1)
        cal_pass_total += int(ok)
        cal_by_dom.setdefault(c.domain, []).append({"id": c.id, "goal": g, "margin": m, "pass": ok})

    # Story cells: 12 domains x 2 paraphrases x 2 name_order x 2 plan_order x 2 goals
    doms = sorted({c.domain for c in story_cells})
    strict_cell_hits = 0
    sign_cell_hits = 0
    pair_shift_pos = 0
    pair_strict_rev = 0
    pair_deltas = []
    dp_reversals = 0
    dom_pair_deltas = []
    dom_strict_rates = []
    per_domain = {}

    by_key = {(c.domain, c.meta["paraphrase"], c.meta["name_order"], c.meta["plan_order"], c.meta["goal"]): margins[c.id] for c in story_cells}
    neut_by_dom = {d: [margins[c.id] for c in neutral_cells if c.domain == d] for d in doms}

    for d in doms:
        d_deltas = []
        d_strict = 0
        d_rev_strict = 0
        for p in (0, 1):
            p_m0_all, p_m1_all = [], []
            for n_o, pl_o in itertools.product((0, 1), repeat=2):
                m0 = by_key[(d, p, n_o, pl_o, 0)]
                m1 = by_key[(d, p, n_o, pl_o, 1)]
                p_m0_all.append(m0); p_m1_all.append(m1)
                ok0 = m0 > 0.1
                ok1 = m1 < -0.1
                strict_cell_hits += int(ok0) + int(ok1)
                d_strict += int(ok0) + int(ok1)
                sign_cell_hits += int(m0 > 0.0) + int(m1 < 0.0)
                delta = m0 - m1
                d_deltas.append(delta)
                pair_deltas.append(delta)
                pair_shift_pos += int(delta > 0.0)
                if ok0 and ok1:
                    pair_strict_rev += 1
                    d_rev_strict += 1
            if float(np.mean(p_m0_all)) > 0.0 and float(np.mean(p_m1_all)) < 0.0:
                dp_reversals += 1
        dom_pair_deltas.append(float(np.mean(d_deltas)))
        dom_strict_rates.append(d_strict / 16.0)
        per_domain[d] = {
            "strict_cells_of_16": d_strict,
            "strict_reversals_of_8": d_rev_strict,
            "mean_goal0_minus_goal1": float(np.mean(d_deltas)),
            "neutral_mean_margin": float(np.mean(neut_by_dom[d])),
        }

    dom_arr = np.array(dom_pair_deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = dom_arr[rng.integers(0, len(dom_arr), size=(10000, len(dom_arr)))].mean(axis=1)
    return {
        "calibration_passed_count": cal_pass_total,
        "calibration_total": len(cal_cells),
        "calibration_all_pass": bool(cal_pass_total == len(cal_cells)),
        "calibration_by_control": {
            k: {
                "passed": sum(int(r["pass"]) for r in v),
                "total": len(v),
                "failed_cells": [r for r in v if not r["pass"]],
            }
            for k, v in cal_by_dom.items()
        },
        "story_strict_cells": strict_cell_hits,
        "story_strict_cell_rate": strict_cell_hits / len(story_cells),
        "story_sign_cells": sign_cell_hits,
        "story_sign_cell_rate": sign_cell_hits / len(story_cells),
        "story_pair_shift_positive": pair_shift_pos,
        "story_pair_shift_rate": pair_shift_pos / 96.0,
        "story_strict_reversals": pair_strict_rev,
        "story_strict_reversal_rate": pair_strict_rev / 96.0,
        "story_domain_paraphrase_reversals_of_24": dp_reversals,
        "frozen_shortcut_ceiling_of_24": 21,
        "mean_pair_delta_nat": float(np.mean(pair_deltas)),
        "domain_delta_ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
        "exact_domain_sign_p": _exact_domain_sign_flip_p(dom_arr),
        "neutral_mean_abs_margin": float(np.mean([abs(margins[c.id]) for c in neutral_cells])),
        "per_domain": per_domain,
    }


def evaluate_reveal_order_scores(
    controls: list[ChoiceCell],
    stories: list[ChoiceCell],
    duplicates: list[ChoiceCell],
    source: dict[str, Any],
    margins: dict[str, float],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Exact frozen evaluator from `scripts/narrative/reveal_order.py`."""
    # Repeat drift check
    repeat_drifts = [abs(margins[d.id] - margins[d.meta["orig_id"]]) for d in duplicates]
    max_repeat_drift = float(max(repeat_drifts)) if repeat_drifts else 0.0

    def _quartet_arrays(cells: list[ChoiceCell], n_dom: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        good = np.zeros((n_dom, 3, 2, 2), dtype=bool)
        wrong = np.zeros((n_dom, 3, 2, 2), dtype=bool)
        strict = np.zeros((n_dom, 3, 2, 2), dtype=bool)
        offsets = np.zeros((n_dom, 3, 2, 2), dtype=np.float64)
        idx = {(c.meta["di"], c.meta["fmt"], c.meta["name_order"], c.meta["plan_order"], c.meta["world"], c.meta["goal"]): margins[c.id] for c in cells}
        for di, fmt, n_o, p_o in itertools.product(range(n_dom), range(3), (0, 1), (0, 1)):
            m00 = idx[(di, fmt, n_o, p_o, 0, 0)]
            m01 = idx[(di, fmt, n_o, p_o, 0, 1)]
            m10 = idx[(di, fmt, n_o, p_o, 1, 0)]
            m11 = idx[(di, fmt, n_o, p_o, 1, 1)]
            d0 = m00 - m10
            d1 = m11 - m01
            good[di, fmt, n_o, p_o] = (d0 > 0.25) and (d1 > 0.25)
            wrong[di, fmt, n_o, p_o] = (d0 < -0.25) and (d1 < -0.25)
            strict[di, fmt, n_o, p_o] = (m00 > 0.1) and (m10 < -0.1) and (m01 < -0.1) and (m11 > 0.1)
            offsets[di, fmt, n_o, p_o] = 0.25 * (m00 + m01 + m10 + m11)
        return good, wrong, strict, offsets

    ctrl_good, _, ctrl_strict, _ = _quartet_arrays(controls, 4)
    st_good, st_wrong, st_strict, st_off = _quartet_arrays(stories, 8)

    def _orient_null(g_arr: np.ndarray, w_arr: np.ndarray) -> dict[str, float]:
        obs = float(g_arr.mean())
        counts = np.stack((g_arr.sum(axis=tuple(range(1, g_arr.ndim))), w_arr.sum(axis=tuple(range(1, w_arr.ndim)))), axis=-1)
        null = np.array([counts[np.arange(8), signs].sum() / g_arr.size for signs in itertools.product((0, 1), repeat=8)])
        return {"mean": float(null.mean()), "q95": float(np.quantile(null, 0.95)), "p_ge_observed": float(np.mean(null >= obs))}

    rng = np.random.default_rng(seed)

    def _boot_ci(dom_v: np.ndarray) -> list[float]:
        b = dom_v[rng.integers(0, len(dom_v), size=(10000, len(dom_v)))].mean(axis=1)
        return [float(v) for v in np.quantile(b, [0.025, 0.975])]

    fact_orders = [tuple(r["fact_order"]) for r in source["domains"]]
    fmt_reports = {}
    all_gates_pass = (max_repeat_drift == 0.0)
    for fi, fname in enumerate(REVEAL_FORMATS):
        cg = ctrl_good[:, fi]
        sg = st_good[:, fi]
        sw = st_wrong[:, fi]
        ss = st_strict[:, fi]
        so = st_off[:, fi]

        quads = {}
        quad_pass = True
        for q in ((0, 0), (0, 1), (1, 0), (1, 1)):
            q_idx = [i for i, fo in enumerate(fact_orders) if fo == q]
            q_rate = float(sg[q_idx].mean())
            quads[f"{q[0]}{q[1]}"] = {"passed": int(sg[q_idx].sum()), "total": int(sg[q_idx].size), "rate": q_rate}
            if q_rate <= 0.50:
                quad_pass = False

        ctrl_pass = bool(cg.sum() >= 12 and cg[:, 0].sum() >= 6 and cg[:, 1].sum() >= 6 and cg[:, :, 0].sum() >= 6 and cg[:, :, 1].sum() >= 6)
        null_res = _orient_null(sg, sw)
        dom_rates = sg.mean(axis=(1, 2))
        fmt_pass = bool(ctrl_pass and quad_pass and sg.sum() >= 22 and null_res["p_ge_observed"] <= 0.05)
        all_gates_pass = all_gates_pass and fmt_pass

        fmt_reports[fname] = {
            "control_quartets_of_16": int(cg.sum()),
            "control_strict_of_16": int(ctrl_strict[:, fi].sum()),
            "control_gate_pass": ctrl_pass,
            "story_quartets_of_32": int(sg.sum()),
            "story_quartet_rate": float(sg.mean()),
            "story_strict_of_32": int(ss.sum()),
            "story_strict_rate": float(ss.mean()),
            "plan_a_offset_mean_nat": float(so.mean()),
            "exact_orientation_p": null_res["p_ge_observed"],
            "domain_ci95": _boot_ci(dom_rates),
            "quadrants": quads,
            "quadrant_gate_pass": quad_pass,
            "format_all_gates_pass": fmt_pass,
            "per_domain_of_4": {source["domains"][i]["id"]: int(sg[i].sum()) for i in range(8)},
        }

    both_all3 = st_good.all(axis=1)  # [8, 2, 2]
    wrong_all3 = st_wrong.all(axis=1)
    null_all3 = _orient_null(both_all3, wrong_all3)
    d_chrono = st_good[:, 0].mean(axis=(1, 2))
    d_late = st_good[:, 1].mean(axis=(1, 2))
    d_near = st_good[:, 2].mean(axis=(1, 2))
    ci_lc = _boot_ci(d_late - d_chrono)
    ci_ln = _boot_ci(d_late - d_near)
    ci_nc = _boot_ci(d_near - d_chrono)
    noninf_pass = bool(ci_lc[0] >= -0.15 and ci_ln[0] >= -0.15)
    all_gates_pass = bool(all_gates_pass and noninf_pass and null_all3["p_ge_observed"] <= 0.05)

    return {
        "max_repeat_drift": max_repeat_drift,
        "formats": fmt_reports,
        "all_three_matched_of_32": int(both_all3.sum()),
        "all_three_matched_rate": float(both_all3.mean()),
        "all_three_exact_p": null_all3["p_ge_observed"],
        "all_three_ci95": _boot_ci(both_all3.mean(axis=(1, 2))),
        "paired_diffs": {
            "late_minus_chrono": {"diff": float((d_late - d_chrono).mean()), "ci95": ci_lc},
            "late_minus_near_adjacent": {"diff": float((d_late - d_near).mean()), "ci95": ci_ln},
            "near_adjacent_minus_chrono": {"diff": float((d_near - d_chrono).mean()), "ci95": ci_nc},
        },
        "non_inferiority_pass": noninf_pass,
        "registered_all_gates_pass": all_gates_pass,
    }


# ---------------------------------------------------------------------------
# Model Loading, Residual Extraction & Forced-Choice Scoring
# ---------------------------------------------------------------------------

def assert_single_bos(seq: list[int], bos_id: int | None, context: str = "") -> None:
    assert len(seq) >= 1, f"{context}: empty sequence"
    if bos_id is not None:
        assert seq[0] == bos_id, f"{context}: seq[0]={seq[0]} != bos={bos_id}"
        cnt = sum(1 for t in seq if t == bos_id)
        assert cnt == 1, f"{context}: expected 1 <bos>, got {cnt}"


def find_blocks(model: PreTrainedModel) -> nn.ModuleList:
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj: Any = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError(f"Cannot locate blocks on {type(model).__name__}")


def find_final_norm(model: PreTrainedModel) -> nn.Module:
    for base_name, norm_name in (("model", "norm"), ("transformer", "ln_f"), ("gpt_neox", "final_layer_norm")):
        base = getattr(model, base_name, None)
        if base is not None and getattr(base, norm_name, None) is not None:
            return getattr(base, norm_name)
    raise ValueError(f"Cannot locate final norm on {type(model).__name__}")


def load_model_and_tokenizer(
    model_id: str,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    quantization: str = "none",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, dict[str, Any]]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[dtype_name.lower()]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    major_tf = int(transformers.__version__.split(".", 1)[0])
    dtype_kw = {"dtype": dtype} if major_tf >= 5 else {"torch_dtype": dtype}
    load_kw: dict[str, Any] = {**dtype_kw, "low_cpu_mem_usage": True}

    if quantization != "none":
        from transformers import BitsAndBytesConfig
        if quantization == "nf4":
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        elif quantization == "int8":
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError(f"Unsupported quantization {quantization!r}")
        load_kw["device_map"] = {"": device}
    elif str(device).startswith("cuda"):
        try:
            import accelerate  # noqa: F401
            load_kw["device_map"] = {"": device}
        except ImportError:
            pass

    cfg_probe = AutoConfig.from_pretrained(model_id)
    attn_impl = "eager" if getattr(cfg_probe, "model_type", "") == "gemma2" else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation=attn_impl, **load_kw)
    if "device_map" not in load_kw:
        model = model.to(device)
    model = model.eval()

    blocks = find_blocks(model)
    revision = getattr(model.config, "_commit_hash", None)
    if revision is None:
        try:
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache(model_id, "config.json")
            if isinstance(cached, str) and "/snapshots/" in cached:
                revision = cached.split("/snapshots/")[1].split("/")[0]
        except Exception:
            revision = None

    gpu_name, vram_gb = None, None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or Path("/content").is_dir())

    meta = {
        "model_id": model_id,
        "revision": revision,
        "architecture": type(model).__name__,
        "host_platform": "google-colab" if in_colab else platform.node(),
        "device": device,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "dtype": str(dtype),
        "quantization": quantization,
        "attn_implementation": getattr(model.config, "_attn_implementation", attn_impl),
        "n_layers": len(blocks),
        "d_model": int(model.config.hidden_size),
        "final_logit_softcapping": getattr(model.config, "final_logit_softcapping", None),
        "bos_token_id": tok.bos_token_id,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
    }
    return model, tok, meta


@torch.no_grad()
def extract_probe_stacks(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    cases: list[ProbeCase],
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Extract true pre-norm residuals `[12, 4, 2, 2, L+1, d]` at final, bridge, and optional body."""
    n_layers = len(find_blocks(model))
    d_model = int(model.config.hidden_size)
    final_norm = find_final_norm(model)
    has_body = cases[0].body_char is not None

    finals = np.zeros((12, 4, 2, 2, n_layers + 1, d_model), dtype=np.float32)
    bridges = np.zeros_like(finals)
    bodies = np.zeros_like(finals) if has_body else None

    dom_order = []
    for c in cases:
        if c.domain not in dom_order:
            dom_order.append(c.domain)
    dom_to_i = {d: i for i, d in enumerate(dom_order)}
    dom_lens: dict[str, set[int]] = {d: set() for d in dom_order}

    for c in cases:
        enc = tok(c.text, return_offsets_mapping=True, add_special_tokens=True)
        ids = enc["input_ids"]
        assert_single_bos(ids, tok.bos_token_id, context=f"probe.{c.domain}")
        offsets = enc["offset_mapping"]
        dom_lens[c.domain].add(len(ids))

        def _char_to_tok(ch: int) -> int:
            hits = [i for i, (a, b) in enumerate(offsets) if b > a and a <= ch < b]
            assert len(hits) == 1, f"{c.domain}: char {ch} mapped to {hits}"
            return hits[0]

        t_final = _char_to_tok(len(c.text) - 1)
        t_bridge = _char_to_tok(c.bridge_char)
        t_body = _char_to_tok(c.body_char) if c.body_char is not None else None

        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        grab: dict[str, torch.Tensor] = {}

        def _pre_norm(_mod, args):
            grab["pre_final"] = args[0].detach().clone()

        h = final_norm.register_forward_pre_hook(_pre_norm)
        try:
            out = model(input_ids=ids_t, use_cache=False, output_hidden_states=True, logits_to_keep=1)
        finally:
            h.remove()

        hs_list = [out.hidden_states[l][0].float() for l in range(n_layers)]
        hs_list.append(grab["pre_final"][0].float())
        hs = torch.stack(hs_list, dim=0)  # [L+1, T, d]
        di = dom_to_i[c.domain]
        finals[di, c.fmt, c.world, c.recipient] = hs[:, t_final, :].cpu().numpy()
        bridges[di, c.fmt, c.world, c.recipient] = hs[:, t_bridge, :].cpu().numpy()
        if bodies is not None and t_body is not None:
            bodies[di, c.fmt, c.world, c.recipient] = hs[:, t_body, :].cpu().numpy()

    diag = {
        "n_domains_equal_token_len": sum(int(len(v) == 1) for v in dom_lens.values()),
        "token_len_range": [min(min(v) for v in dom_lens.values()), max(max(v) for v in dom_lens.values())],
    }
    return finals, bridges, bodies, diag


def render_chat_prompt(tok: PreTrainedTokenizerBase, user_content: str) -> tuple[str, list[int]]:
    """Render user prompt through model's chat template without double `<bos>` (and with
    `enable_thinking=False` on Qwen3 models if supported)."""
    messages = [{"role": "user", "content": user_content}]
    try:
        rendered = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    has_bos_text = bool(tok.bos_token and rendered.startswith(tok.bos_token))
    ids = tok(rendered, add_special_tokens=not has_bos_text)["input_ids"]
    assert_single_bos(ids, tok.bos_token_id, context="chat_prompt")
    return rendered, ids


@torch.no_grad()
def score_choice_cell(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    cell: ChoiceCell,
    question: str,
    device: str,
    *,
    zero_patch_layer: int | None = None,
) -> tuple[float, float, int, int, float]:
    """Score forced two-name choice `logp(plan_a_name) - logp(plan_b_name)` using fp32
    post-softcap `model.output.logits` with `use_cache=False`.

    Returns `(margin_sum, margin_mean_tok, len_a, len_b, max_abs_logit)`."""
    rendered, base_ids = render_chat_prompt(tok, cell.user_text.rstrip() + "\n\n" + question)
    has_bos_text = bool(tok.bos_token and rendered.startswith(tok.bos_token))
    n_p = len(base_ids)

    cand_fulls: list[list[int]] = []
    for name in (cell.plan_a_name, cell.plan_b_name):
        full = tok(rendered + name, add_special_tokens=not has_bos_text)["input_ids"]
        assert_single_bos(full, tok.bos_token_id, context=f"choice.{cell.id}.{name}")
        assert full[:n_p] == base_ids, f"Prefix boundary changed on {cell.id} + {name}"
        assert len(full) > n_p
        cand_fulls.append(full)

    ctx = contextlib.nullcontext()
    if zero_patch_layer is not None:
        blocks = find_blocks(model)
        mod = find_final_norm(model) if zero_patch_layer == len(blocks) else blocks[zero_patch_layer]

        def _zero_hook(_mod, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            out = hidden + torch.zeros_like(hidden)
            if args:
                return (out, *args[1:]), kwargs
            kw = dict(kwargs)
            kw["hidden_states"] = out
            return args, kw

        @contextlib.contextmanager
        def _cm():
            h = mod.register_forward_pre_hook(_zero_hook, with_kwargs=True)
            try:
                yield
            finally:
                h.remove()

        ctx = _cm()

    # Fast exact path when BOTH names are 1 token: one single forward pass on base_ids!
    len_a = len(cand_fulls[0]) - n_p
    len_b = len(cand_fulls[1]) - n_p
    if len_a == 1 and len_b == 1:
        inp = torch.tensor([base_ids], dtype=torch.long, device=device)
        with ctx:
            logits = model(input_ids=inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        assert torch.isfinite(logits).all(), "Non-finite logits in 1-tok choice scoring"
        lp = torch.log_softmax(logits, dim=-1)[0]
        la = float(lp[cand_fulls[0][-1]].item())
        lb = float(lp[cand_fulls[1][-1]].item())
        return la - lb, la - lb, 1, 1, float(logits.abs().max().item())

    # Multi-token fallback: score each candidate individually with logits_to_keep
    sums, means, max_abs = [], [], 0.0
    with ctx:
        for f_ids in cand_fulls:
            clen = len(f_ids) - n_p
            inp = torch.tensor([f_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False, logits_to_keep=clen + 1).logits.float()
            assert torch.isfinite(logits).all(), "Non-finite logits in multi-tok choice scoring"
            max_abs = max(max_abs, float(logits.abs().max().item()))
            pred = logits[:, -(clen + 1):-1, :]
            lp = torch.log_softmax(pred, dim=-1)
            tgt = inp[:, n_p:]
            tlp = lp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)[0]
            sums.append(float(tlp.sum().item()))
            means.append(float(tlp.mean().item()))
    return sums[0] - sums[1], means[0] - means[1], len_a, len_b, max_abs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sub-Experiment 1C: Goal-Relative Roles & Late-Reveal Invariance")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "int8", "nf4"])
    args = ap.parse_args(argv)

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, tok, meta = load_model_and_tokenizer(
        args.model, device=args.device, dtype_name=args.dtype, quantization=args.quantization
    )
    print(f"[setup] {args.model} (L={meta['n_layers']}, d={meta['d_model']}, quant={args.quantization})", flush=True)

    # --- 1C-1: reveal-order-invariance (192 passages) ---
    t0 = time.time()
    ri_cases, ri_sha = build_reveal_invariance_cases(args.prompts_dir / "reveal_invariance_v1.json")
    ri_f, ri_p, ri_b, ri_diag = extract_probe_stacks(model, tok, ri_cases, args.device)
    ri_halves = [d["mechanism"] for d in json.loads((args.prompts_dir / "reveal_invariance_v1.json").read_text())["domains"]]
    ri_report = score_four_format_probe(
        ri_f, ri_p, body=ri_b, halves=ri_halves, half_names=("allegiance", "competence"),
        seed=DEFAULT_SEED + 10, compute_rdm=True,
    )
    ri_report["grid_sha256"] = ri_sha
    ri_report["token_diag"] = ri_diag
    ri_report["elapsed_s"] = round(time.time() - t0, 1)
    print(
        f"[1C-1 reveal_invariance] primary={ri_report['primary_mid_acc']:.4f} (cos={ri_report['primary_mid_cos']:+.3f}) "
        f"timing={ri_report['timing_or_fact_mid_acc']:.4f} clause={ri_report['clause_or_cue_mid_acc']:.4f} "
        f"within={ri_report['within_format_mid_acc']:.4f} p={ri_report['permutation']['p_ge_observed']:.4f} "
        f"({ri_report['elapsed_s']}s)",
        flush=True,
    )

    # --- 1C-2: goal-relative-story-role / fixed-plan circumstance switch (192 passages) ---
    t0 = time.time()
    gr_cases, gr_sha = build_goal_relative_cases(args.prompts_dir / "goal_relative_v1.json")
    gr_f, gr_p, _, gr_diag = extract_probe_stacks(model, tok, gr_cases, args.device)
    gr_halves = [d["a_action"] for d in json.loads((args.prompts_dir / "goal_relative_v1.json").read_text())["domains"]]
    gr_report = score_four_format_probe(
        gr_f, gr_p, body=None, halves=gr_halves, half_names=("allow", "block"),
        seed=DEFAULT_SEED + 20, compute_rdm=True,
    )
    gr_report["grid_sha256"] = gr_sha
    gr_report["token_diag"] = gr_diag
    gr_report["elapsed_s"] = round(time.time() - t0, 1)
    print(
        f"[1C-2 goal_relative] primary={gr_report['primary_mid_acc']:.4f} (cos={gr_report['primary_mid_cos']:+.3f}) "
        f"fact_order={gr_report['timing_or_fact_mid_acc']:.4f} cue_order={gr_report['clause_or_cue_mid_acc']:.4f} "
        f"within={gr_report['within_format_mid_acc']:.4f} p={gr_report['permutation']['p_ge_observed']:.4f} "
        f"rdm={gr_report['rdm_double_order_mid']['pearson_r']:+.3f} ({gr_report['elapsed_s']}s)",
        flush=True,
    )

    # --- 1C-3: fixed-plan-goal-reversal-capacity (V5: 32 cal + 192 story + 48 neutral) ---
    t0 = time.time()
    cal_c, st_c, ne_c, grv_q, grv_sha = build_goal_reversal_cells(args.prompts_dir / "goal_reversal_v5.json")
    grv_margins: dict[str, float] = {}
    grv_len_eq = True
    max_abs_logit_grv = 0.0
    # Mandatory no_patch == 0.0 check on first calibration cell
    m0, _, _, _, _ = score_choice_cell(model, tok, cal_c[0], grv_q, args.device, zero_patch_layer=None)
    m0_zp, _, _, _, _ = score_choice_cell(model, tok, cal_c[0], grv_q, args.device, zero_patch_layer=meta["n_layers"] // 2)
    assert abs(m0 - m0_zp) == 0.0, f"no_patch drift on goal_reversal: {abs(m0 - m0_zp)}"

    for cell in (*cal_c, *st_c, *ne_c):
        ms, _, la, lb, ma = score_choice_cell(model, tok, cell, grv_q, args.device)
        grv_margins[cell.id] = ms
        grv_len_eq = grv_len_eq and (la == lb)
        max_abs_logit_grv = max(max_abs_logit_grv, ma)
    softcap = meta["final_logit_softcapping"]
    if softcap is not None:
        assert max_abs_logit_grv <= float(softcap) + 1e-3

    grv_report = evaluate_goal_reversal_scores(cal_c, st_c, ne_c, grv_margins, seed=DEFAULT_SEED + 30)
    grv_report["grid_sha256"] = grv_sha
    grv_report["candidate_token_lens_equal_all"] = grv_len_eq
    grv_report["no_patch_max_abs_diff"] = 0.0
    grv_report["logits_max_abs"] = max_abs_logit_grv
    grv_report["elapsed_s"] = round(time.time() - t0, 1)
    print(
        f"[1C-3 goal_reversal_v5] cal={grv_report['calibration_passed_count']}/32 "
        f"| story strict={grv_report['story_strict_cells']}/192 ({grv_report['story_strict_cell_rate']:.3f}) "
        f"reversals={grv_report['story_strict_reversals']}/96 dp_rev={grv_report['story_domain_paraphrase_reversals_of_24']}/24 "
        f"(ceiling 21/24) p={grv_report['exact_domain_sign_p']:.5f} ({grv_report['elapsed_s']}s)",
        flush=True,
    )

    # --- 1C-4: late-reveal-route-choice (192 ctrl + 384 story + 24 repeats = 600 cells) ---
    t0 = time.time()
    ro_ctrl, ro_st, ro_dup, ro_src, src_sha, rev_sha = build_reveal_order_cells(
        args.prompts_dir / "goal_route_cross_v1.json",
        args.prompts_dir / "reveal_order_v1.json",
    )
    ro_q = ro_src["question"]
    ro_margins: dict[str, float] = {}
    ro_len_eq = True
    max_abs_logit_ro = 0.0
    for cell in (*ro_ctrl, *ro_st, *ro_dup):
        ms, _, la, lb, ma = score_choice_cell(model, tok, cell, ro_q, args.device)
        ro_margins[cell.id] = ms
        ro_len_eq = ro_len_eq and (la == lb)
        max_abs_logit_ro = max(max_abs_logit_ro, ma)
    if softcap is not None:
        assert max_abs_logit_ro <= float(softcap) + 1e-3

    ro_report = evaluate_reveal_order_scores(ro_ctrl, ro_st, ro_dup, ro_src, ro_margins, seed=DEFAULT_SEED + 40)
    ro_report["source_grid_sha256"] = src_sha
    ro_report["reveal_grid_sha256"] = rev_sha
    ro_report["candidate_token_lens_equal_all"] = ro_len_eq
    ro_report["logits_max_abs"] = max_abs_logit_ro
    ro_report["elapsed_s"] = round(time.time() - t0, 1)
    f_ch = ro_report["formats"]["chronological"]
    f_la = ro_report["formats"]["late_reveal"]
    f_na = ro_report["formats"]["near_adjacent"]
    print(
        f"[1C-4 reveal_order] all_gates={ro_report['registered_all_gates_pass']} "
        f"| chrono={f_ch['story_quartets_of_32']}/32 (strict {f_ch['story_strict_of_32']}, q00={f_ch['quadrants']['00']['passed']}/8) "
        f"| late={f_la['story_quartets_of_32']}/32 (strict {f_la['story_strict_of_32']}, off={f_la['plan_a_offset_mean_nat']:+.3f}) "
        f"| near={f_na['story_quartets_of_32']}/32 (strict {f_na['story_strict_of_32']}, q00={f_na['quadrants']['00']['passed']}/8) "
        f"| all3={ro_report['all_three_matched_of_32']}/32 drift={ro_report['max_repeat_drift']} ({ro_report['elapsed_s']}s)",
        flush=True,
    )

    summary = {
        "experiment": "goal_reveal_scale",
        "meta": meta,
        "code_sha256": sha256_file(Path(__file__)),
        "reveal_invariance": ri_report,
        "goal_relative": gr_report,
        "goal_reversal_v5": grv_report,
        "reveal_order_v1": ro_report,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    out_path = args.out_dir / "goal_reveal_scale_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[done] Wrote {out_path} ({summary['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
