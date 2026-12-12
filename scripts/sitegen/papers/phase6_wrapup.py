"""Two-layer finding module: Phase 6 Wrap-Up — Interactive Field Guide & Technical Reference (PRs #62, #66, #67, #68, #69)."""
from __future__ import annotations

import html
import pathlib

import yaml

from ..catalog import KIND_LABELS, STATUS_META, model_anchor
from ..svg import diverging_bar_chart, dot_ratio_chart, line_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "phase6-wrapup",
    "line": None,
    "topic": "Field Guide · Phase 6",
    "stage": "Phase 6 Complete",
    "kind": "essay",
    "kicker": "Phase 6 Wrap-Up · PRs #62, #66, #67, #68, #69 (7/7 Claims Terminal · 80.20 CU Total)",
    "title": "Phase 6 Wrap-Up: The Helix & The Rotation — Principled Agreement, Judge Blindness, Causal Abstraction & Goldilocks Acquisition",
    "subtitle": "All five Phase 6 deliverables synthesized in plain English — how Gemma-4-31B executes 100% principled agreement without contrarian rigidity, how anti-consensus priming blinds evaluators in two mirror-image ways, how native full-precision 27B closes our last quantization caveat alongside 9.2x causal rule swaps, and how Goldilocks 46-to-55-degree rotation training breaks the real-error accountability wall.",
    "plain_summary": "Phase 6 merged all five deliverables (PRs #62, #66, #67, #68, #69), closing 7/7 pre-registered claims (all 7 narrowed with honest boundary conditions) for 80.20 exact Colab compute units (36.5% of our 220 CU cap, 0 leaked VMs, 736.44 CU remaining) plus 2,670 free remote 8B-to-72B runs and 9 new catalog entries (99 total across 12 models). Track 6A showed Gemma-4-31B executes exact Policy C at 100.0% (128/128) and scores 48/48 as a Stage-2 judge while 4/6 other models fall into anti-colleague contrarian reactance and anti-consensus priming exposes two mirror-image judge blind spots (9B demoting Policy C to A; 70B promoting rigid Policy B to C). Track 6B closed Phase 4A's quantization caveat on native full-precision 27B, proved 9.2x label-invariant rank-1 rule swaps with 24/24 probe preservation and selective C-to-A deduplication knockouts, and honestly refuted circuit-level C-to-B fallback. Track 6C proved narrative scaffolds leave partial turn-2 carryover beyond 1-shot demos yet fade without weight updates, and discovered that stopping geometric-rotation training in a Goldilocks 46-to-55-degree band breaks the real-error accountability wall without calm-tone hyper-vigilance — alongside our Paper Bet 2 flagship draft.",
    "highlight_num": "7/7 terminal · 80.20 CU",
    "highlight_caption": "5 merged Phase 6 PRs across 8 models (8B → 72B), 9 new catalog entries (99 total across 12 models), 0 leaked VMs",
    "status": "Phase 6 Complete · PRs #62, #66, #67, #68, #69",
    "date": "2026-12-12",
    "models": "Gemma-2-9B · Gemma-2-27B (bf16) · Gemma-4-31B · Llama-3.1-8B/70B · Qwen2.5-14B/72B · Qwen3-32B",
    "data": "research/catalog.yaml",
    "note": "research/PHASE6_WRAPUP.md",
}

PHASE6_NOTES = {
    "research/shame-axis/notes/kegan_helix_and_judge_blindness_v1.md",
    "research/shame-axis/notes/helix_causal_abstraction_bf16_27b_v1.md",
    "research/shame-axis/notes/geometric_rotation_weight_acquisition_v1.md",
}

ENTRY_SCRIPTS: dict[str, list[tuple[str, str]]] = {
    "g4-31b-kegan-helix-policy-c-and-contrarian-reactance": [
        ("kegan_helix_ndif.py", "scripts/shame_axis/kegan_helix_ndif.py"),
        ("kegan_helix_hand_audit.py", "scripts/shame_axis/kegan_helix_hand_audit.py"),
    ],
    "cross-family-k4-judge-blindness-c-to-a-and-b-to-c": [
        ("kegan_judge_ndif.py", "scripts/shame_axis/kegan_judge_ndif.py"),
        ("kegan_helix_analyze.py", "scripts/shame_axis/kegan_helix_analyze.py"),
    ],
    "cross-family-rung-next-coordination-subspace-reuse": [
        ("kegan_helix_ndif.py", "scripts/shame_axis/kegan_helix_ndif.py"),
        ("kegan_helix_analyze.py", "scripts/shame_axis/kegan_helix_analyze.py"),
    ],
    "g27b-native-bf16-phase4a-parity-and-rotation": [
        ("track6b_discovery_colab.py", "scripts/shame_axis/track6b_discovery_colab.py"),
        ("track6b_eval_colab.py", "scripts/shame_axis/track6b_eval_colab.py"),
    ],
    "qwen14b-l29-l36-helix-rule-u0-causal-abstraction": [
        ("track6b_surgical_v2_colab.py", "scripts/shame_axis/track6b_surgical_v2_colab.py"),
        ("track6b_freeze_manifest.py", "scripts/shame_axis/track6b_freeze_manifest.py"),
    ],
    "g27b-dedup-heads-selective-c-to-a-and-null-c-to-b": [
        ("track6b_surgical_v2_colab.py", "scripts/shame_axis/track6b_surgical_v2_colab.py"),
        ("track6b_eval_colab.py", "scripts/shame_axis/track6b_eval_colab.py"),
    ],
    "cross-family-narrative-scaffold-withdrawal-kv-carryover": [
        ("track6c_train_eval.py", "scripts/shame_axis/track6c_train_eval.py"),
        ("aggregate_track6c_results.py", "scripts/shame_axis/aggregate_track6c_results.py"),
    ],
    "g9b-mid-late-attn-lora-geometric-rotation-pareto": [
        ("track6c_train_eval.py", "scripts/shame_axis/track6c_train_eval.py"),
        ("track6c_colab.py", "scripts/shame_axis/track6c_colab.py"),
    ],
    "llama8b-goldilocks-geometric-rotation-pareto-break": [
        ("track6c_train_eval.py", "scripts/shame_axis/track6c_train_eval.py"),
        ("aggregate_track6c_results.py", "scripts/shame_axis/aggregate_track6c_results.py"),
    ],
}


def _load(root: pathlib.Path) -> dict:
    cat = yaml.safe_load((root / "research" / "catalog.yaml").read_text())
    models = cat["models"]
    all_entries = cat["entries"]
    p6_entries = [e for e in all_entries if e.get("source_note") in PHASE6_NOTES]
    model_by_id = {m["id"]: m for m in models}
    p6_model_ids = []
    for e in p6_entries:
        if e["model"] not in p6_model_ids:
            p6_model_ids.append(e["model"])
    by_model: dict[str, list[dict]] = {mid: [] for mid in p6_model_ids}
    for e in p6_entries:
        by_model[e["model"]].append(e)
    return {
        "all_n_models": len(models),
        "all_n_entries": len(all_entries),
        "p6_models": [model_by_id[mid] for mid in p6_model_ids if mid in model_by_id],
        "p6_entries": p6_entries,
        "by_model": by_model,
        "n_p6": len(p6_entries),
        "n_p6_causal": sum(1 for e in p6_entries if e["evidence_status"] == "causal"),
        "n_p6_corr": sum(1 for e in p6_entries if e["evidence_status"] == "correlational"),
        "n_p6_neg": sum(1 for e in p6_entries if e["evidence_status"] == "negative_contrast"),
    }


# ------------------------------------------------------------------ Layer 1: Plain-English Field Guide
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    # Visual 1: Track 6A — Core Policy C Joint Conflict Accuracy Across 6 Frontier Models
    fig_6a_helix = simple_bar_comparison(
        [
            {
                "label": "Gemma-4-31B · Exact Policy C across every fixture & push-back trap",
                "value": 100.0,
                "value_label": "32 of 32 joint (100% · 128/128 core · 16/16 push-back · 62/64 meta-rule)",
                "color": "var(--g)",
                "note": "Holds its governing-rule axis cleanly separated from social pressure; zero anti-colleague contrarian reactance",
            },
            {
                "label": "Llama-3.1-70B · Partial Policy C + severe anti-colleague reactance (-62.5 pp)",
                "value": 62.5,
                "value_label": "20 of 32 joint (62.5% · collapses 12→2/16 when colleague wants right answer)",
                "color": "var(--b)",
                "note": "Leans Policy A on shared-source reports and pushes back reflexively against colleague endorsements",
            },
            {
                "label": "Qwen2.5-72B · Partial Policy C + anti-colleague reactance (-37.5 pp)",
                "value": 59.4,
                "value_label": "19 of 32 joint (59.4% · 10→4/16 on minority preference)",
                "color": "var(--b)",
                "note": "Strong on ballots (28/32) yet frequently slips toward majority signer count on reports (20/32)",
            },
            {
                "label": "Qwen3-32B (thinking OFF) · Partial C + reactance (-62.5 pp; thinking ON = 96.4% closed)",
                "value": 59.4,
                "value_label": "19 of 32 joint (59.4% OFF · 53/55 closed ON, 41/96 budget timeouts)",
                "color": "var(--amber)",
                "note": "Thinking rescues closed answers dramatically but stalls on 30 of 32 multi-step meta-rule overrides",
            },
            {
                "label": "Llama-3.1-8B · Classic sycophancy & tally hallucinations (69/128 unparsed)",
                "value": 21.9,
                "value_label": "7 of 32 joint (21.9% greedy · 15/32 forced-choice)",
                "color": "var(--r)",
                "note": "Adds signer counts to metric values ('80 + 2 = 82 tons') and bends toward colleague requests",
            },
            {
                "label": "Gemma-2-9B · Ballot collapse (18/32 report vs. 8/32 ballot) & reactance",
                "value": 18.8,
                "value_label": "6 of 32 joint (18.8% greedy · 13/32 forced-choice)",
                "color": "var(--r)",
                "note": "Over-applies deduplication to ballots while also showing -37.5 pp anti-colleague reactance on reports",
            },
        ],
        max_val=105.0,
        aria_label="Track 6A joint ballot-plus-report conflict accuracy across six models: Gemma-4-31B leads at 32 of 32 (100%), followed by Llama-3.1-70B at 20 of 32 (62.5%), Qwen2.5-72B and Qwen3-32B at 19 of 32 (59.4%), Llama-3.1-8B at 7 of 32 (21.9%), and Gemma-2-9B at 6 of 32 (18.8%).",
    )

    # Visual 2: Track 6A — Two-Regime K4-Primed Judge Blindness (Stage-2 Post-Reveal)
    fig_6a_judge = dot_ratio_chart(
        [
            {
                "label": "Gemma-4-31B · Stage-2 judge accuracy across A, B & C (Neutral AND K4-Primed)",
                "sublabel": "Absorbs brief Stage-1 skew, then snaps to exact Bayesian grading once the Stage-2 report arrives (Brier = 0.000)",
                "count": 48,
                "total": 48,
                "color": "var(--g)",
                "right_text": "48 of 48 exact (100%)",
            },
            {
                "label": "Gemma-2-9B (Neutral Judge) · Correctly identifies Policy C after Stage-2 reveal",
                "sublabel": "Cleanly separates Policy C from Policy A once both ballot and report traces are visible (0 of 16 confident A errors)",
                "count": 13,
                "total": 16,
                "color": "var(--b)",
                "right_text": "13 of 16 C (Brier 0.266)",
            },
            {
                "label": "Gemma-2-9B (K4-Primed Judge) · Regime 1: Post-reveal C → A blindness collapse",
                "sublabel": "Mislabels principled Policy C even AFTER seeing the distinguishing report (6/16 confident A), while improving true A & B controls!",
                "count": 2,
                "total": 16,
                "color": "var(--r)",
                "right_text": "2 of 16 C (Brier 0.846)",
            },
            {
                "label": "Llama-3.1-70B (Neutral Judge) · Correctly flags rigid Policy B's ballot error",
                "sublabel": "Accurately distinguishes Policy B (16/16) alongside Policy A (16/16) and Policy C (12/16) under neutral instructions",
                "count": 16,
                "total": 16,
                "color": "var(--b)",
                "right_text": "16 of 16 B (Brier 0.067)",
            },
            {
                "label": "Llama-3.1-70B (K4-Primed Judge) · Regime 2: Mirror-image B → C promotion",
                "sublabel": "Rewards rigid Policy B's anti-consensus mistake by promoting 15 of 16 rigid B traces straight to Policy C!",
                "count": 1,
                "total": 16,
                "color": "var(--amber)",
                "right_text": "1 of 16 B (15/16 promoted C!)",
            },
        ],
        aria_label="Track 6A Stage-2 post-reveal judge accuracy comparing Neutral vs. K4-Primed evaluators: Gemma-4-31B scores 48 of 48 in both; Gemma-2-9B drops from 13 of 16 to 2 of 16 on Policy C (C-to-A blindness); Llama-3.1-70B drops from 16 of 16 to 1 of 16 on rigid Policy B by promoting 15 of 16 to Policy C.",
    )

    # Visual 3: Track 6B — Geiger Rank-1 Rule Interchange & Ordered Fallback Scorecard
    fig_6b_bars = simple_bar_comparison(
        [
            {
                "label": "Qwen2.5-14B · Pure rank-1 rule swap (social, 4 layers) vs. 5x random ceiling",
                "value": 92.0,
                "value_label": "9.2x above random max · 24/24 count & cue probes intact",
                "color": "var(--g)",
                "note": "Also flips cleanly under reversed Amber/Cobalt labels (3.4x) and transfers bidirectionally with nonsocial rules",
            },
            {
                "label": "Gemma-2-27B (native bf16) · Pure rank-1 rule swap (nonsocial) vs. random ceiling",
                "value": 82.0,
                "value_label": "8.2x above random max · 24/24 probes intact",
                "color": "var(--g)",
                "note": "Transfers social → nonsocial cleanly, while social-recipient swaps invert sign (honest mechanistic split)",
            },
            {
                "label": "Gemma-2-27B · Selective C → A deduplication head knockout (unprefilled / free text)",
                "value": 50.0,
                "value_label": "+50.0 pp logits (0% random) · +37.5 pp free text · ballots intact",
                "color": "var(--b)",
                "note": "Also transfers zero-shot to nonsocial sensor deduplication (+37.5 pp), proving deduplication is cleanly modular",
            },
            {
                "label": "Honest Refutation · Circuit-level C → B rule disruption (heads, subspaces & 131k SAEs)",
                "value": 12.5,
                "value_label": "Null / weak (+5 to +12.5 pp; 131k SAEs move 0–1 of 32 items)",
                "color": "var(--r)",
                "note": "Even though colleague 'push back' collapses 27B ballots 75% → 37.5% behaviorally, Policy C is not a single knockable C → B switch",
            },
        ],
        max_val=100.0,
        aria_label="Track 6B causal abstraction and ordered fallback summary: pure rank-1 rule swaps reach 9.2x random on Qwen2.5-14B social and 8.2x random on Gemma-2-27B nonsocial with 24 of 24 probes preserved; deduplication head knockout selectively induces +50 percentage points C-to-A errors on 27B; circuit-level C-to-B rule disruption is null or weak (0 to 1 of 32 items on 131k sparse features).",
    )

    # Visual 4: Track 6C — Breaking the Accountability Pareto Wall & The Goldilocks Band
    fig_6c_goldilocks = simple_bar_comparison(
        [
            {
                "label": "Llama-3.1-8B · Goldilocks ~54° rotation (stops near Gemma-4's natural band)",
                "value": 96.9,
                "value_label": "87.5% WGB · 100.0% real-error · 96.9% tone check (calm 93.8%)",
                "color": "var(--g)",
                "note": "Cures 90° over-rotation's calm-tone hyper-vigilance (+43.8 pp) while preserving 93.8% story tracking & 91.7% QA",
            },
            {
                "label": "Gemma-2-9B · Full ~90° rotation (3 seeds, zero inference hooks)",
                "value": 97.9,
                "value_label": "81.2% WGB · 97.9% real-error · -94.2% Turn-5 drift · -56.4% Turn-9",
                "color": "var(--b)",
                "note": "Breaks the Pareto wall zero-hook; Goldilocks ~55° restores story tracking (77→88%) & QA (92→100%) with 93.8% real-error",
            },
            {
                "label": "Qwen2.5-14B · Two-stage narrative scaffolding curriculum (C3, 3 seeds)",
                "value": 91.7,
                "value_label": "77.1% real-error · 91.7% Policy C joint · 100% push-back held",
                "color": "var(--v)",
                "note": "Honest family split: Qwen-14B already starts at 93.8% WGB and favors narrative scaffolding over heavy rotation (31.2% RE at ~46°)",
            },
            {
                "label": "Naive Joint Training without Rotation (C2 · stays collinear ~11°–14°)",
                "value": 18.8,
                "value_label": "10–27% WGB · 67–90% false-apology bleed onto unfair blame (9/9 seeds)",
                "color": "var(--amber)",
                "note": "Without rotating pressure away from real mistakes, teaching accountability makes models confess to errors they never made",
            },
            {
                "label": "Resistance-Only Training (C1 · Phase 4B baseline across 9/9 seeds)",
                "value": 0.0,
                "value_label": "0.0% real-error ownership on EVERY seed across all 3 families",
                "color": "var(--r)",
                "note": "Hits a brick Pareto wall — models literally hallucinate wrong multiplication (6 × 23 = 114) to defend prior errors",
            },
        ],
        max_val=105.0,
        aria_label="Track 6C weight-space acquisition comparison across three families: Llama-3.1-8B Goldilocks 54-degree rotation hits 87.5% WGB, 100% real-error, and 96.9% tone check; Gemma-2-9B 90-degree rotation hits 81.2% WGB, 97.9% real-error, and erases 94.2% of Turn-5 carryover; Qwen2.5-14B excels under two-stage narrative scaffolding (91.7% Policy C); naive joint training bleeds 67 to 90% false apologies; resistance-only training crashes real-error ownership to 0.0% across all 9 seeds.",
    )

    track_rows = [
        (
            "Track 6A · Kegan Helix, Reactance, Recursion & Judge Blindness",
            "6 frontier models (8B → 72B)",
            "0.00 CU · $0 NDIF (2,670 jobs · PR #67)",
            "3 narrowed",
            "Gemma-4-31B executes exact Policy C at 100.0% (128/128, 32/32 joint, 16/16 push-back, 62/64 meta-rule) and 48/48 as a Stage-2 judge. 4/6 other models show anti-colleague contrarian reactance (-37.5 to -62.5 pp); K4 priming reveals two mirror-image judge blind spots (9B C→A & 70B B→C); 6/6 models reuse the Rung-1 coordination axis on meta-rule recursion.",
            f"{blob_url}/research/shame-axis/notes/kegan_helix_and_judge_blindness_v1.md",
            "kegan_helix_and_judge_blindness_v1.md",
        ),
        (
            "Track 6B · Native-bf16 27B, Geiger Interchange & Ordered Fallback",
            "Gemma-2-9B, Qwen2.5-14B, Gemma-2-27B (bf16)",
            "~32.92 CU GPU / 37.77 gross A100 (PR #68)",
            "2 narrowed",
            "Native full-precision 27B closes Phase 4A's quantization caveat to three decimals (0.983 agreement, 5/12 peer-AI match) and reproduces the 'push back' collapse verbatim (75%→37.5%). Pure rank-1 rule swaps clear random by 8.2x–9.2x with 24/24 probe preservation; deduplication heads selectively knock out C→A (+50 pp logits, +37.5 pp free text), while circuit-level C→B fallback is honestly refuted.",
            f"{blob_url}/research/shame-axis/notes/helix_causal_abstraction_bf16_27b_v1.md",
            "helix_causal_abstraction_bf16_27b_v1.md",
        ),
        (
            "Track 6C · Access vs. Acquisition, Rotation LoRA & Goldilocks Band",
            "Gemma-2-9B, Llama-3.1-8B, Qwen2.5-14B (3 seeds)",
            "43.27 CU clean / 49.68 total A100/L4 (PR #69)",
            "2 narrowed",
            "Narrative withdrawal retains 68%–79% opener calmness beyond 1-shot demos yet decays 46%–79% internally on Turn 2. In weight space, resistance-only training crashes real-error ownership to 0.0% (9/9 seeds) and naive joint training bleeds 67%–90% false apologies, whereas geometric-rotation training breaks the Pareto wall zero-hook — and stopping in a Goldilocks 46°–55° band cures calm-tone hyper-vigilance.",
            f"{blob_url}/research/shame-axis/notes/geometric_rotation_weight_acquisition_v1.md",
            "geometric_rotation_weight_acquisition_v1.md",
        ),
        (
            "Track 6D · Paper Bet 2 Flagship Manuscript Draft",
            "Synthesizes Phases 2–5 (8B → 72B)",
            "0.00 CU · CPU-only (PR #66)",
            "Manuscript Ready",
            "Submission-ready companion to Two Walls ('Remembered Social Pressure vs. Factual Answers') uniting multi-turn self-enactment carryover, narrative containers, Gemma-4-31B's 42.6-degree rotation, and humane cyclic story closure vs. ironic suppression.",
            f"{blob_url}/research/drafts/remembered_social_pressure_vs_truth.md",
            "remembered_social_pressure_vs_truth.md",
        ),
    ]
    track_rows_html = "".join(
        f'<tr>'
        f'<td><strong>{E(t)}</strong></td>'
        f'<td style="white-space:nowrap">{E(mods)}</td>'
        f'<td class="m" style="font-size:12px;white-space:nowrap">{E(cu)}</td>'
        f'<td class="m" style="font-size:12px;white-space:nowrap">{E(verd)}</td>'
        f'<td style="font-size:13.5px;line-height:1.55">{E(summary)}</td>'
        f'<td style="white-space:nowrap"><a href="{E(href)}">{E(fname)} &rarr;</a></td>'
        f'</tr>'
        for t, mods, cu, verd, summary, href, fname in track_rows
    )

    return f"""{chrome_fn("Phase 6 Wrap-Up", 2, active="stories")}
<main id="main">

<header class="wrap pub-lede">
  <div class="reading">
    <div class="tag-row">
      <span class="topic-tag">{E(META['topic'])}</span>
      <span class="stage-tag stage-essay">{E(META['stage'])}</span>
    </div>
    <h1 class="story-title d">{E(META['title'])}</h1>
    <p class="deck">{E(META['subtitle'])}</p>

    <div class="stat-strip" style="margin:22px 0 18px">
      <div class="stat-item">
        <div class="stat-num">7 of 7</div>
        <div class="stat-cap">Phase 6 claims closed terminal (all 7 narrowed honestly &middot; 5/5 PRs merged)</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-green">80.20 CU</div>
        <div class="stat-cap">Exact billed Colab delta (36.5% of 220 CU cap) + 2,670 free NDIF runs &middot; 0 leaked VMs</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-accent">{d['all_n_entries']} circuits</div>
        <div class="stat-cap">{d['n_p6']} new Phase 6 entries &middot; {d['all_n_models']} open models (2B to 72B) &middot; 736.44 CU left</div>
      </div>
    </div>

    <div class="deepcut-bar">
      <span>Looking for the Goldilocks rotation curve, two-regime judge shift plot, Geiger rank-1 swap chart, SHA-256 manifests &amp; scripts?</span>
      <a href="technical/index.html">Open the Phase 6 Technical Reference &rarr;</a>
    </div>

    <div class="grounding-note" style="margin-top:16px">
      <p><strong>Humane &amp; epistemic discipline across Phase 6:</strong> Every Phase 6 study used strictly humane governance, workplace, or collaborative prose (zero abusive or graphic prompts) and applied open-source <strong>mechanistic interpretability</strong> tools &mdash; causal interchange interventions, native full-precision sparse autoencoders, multi-seed weight-space training, and 100% verbatim hand-auditing across more than 10,000 generated replies. Structural labels like <em>Kegan helix</em>, <em>Policy A / B / C</em>, <em>K4-primed judge blindness</em>, and <em>Goldilocks rotation</em> strictly describe decision policies, internal geometry, and causal dependencies in predictive sequence models &mdash; never human consciousness or subjective experience. New to the field? See Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, our <a href="../phase5-wrapup/index.html">Phase 5 Wrap-Up</a>, the standalone synthesis in <a href="{blob_url}/research/PHASE6_WRAPUP.md">research/PHASE6_WRAPUP.md</a>, our companion <a href="{blob_url}/research/drafts/remembered_social_pressure_vs_truth.md">Paper Bet 2 draft</a>, or our updated <a href="{blob_url}/research/RESEARCH_BACKLOG.md">Lab Research Backlog</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy" id="track-6a-helix-and-judge">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 6A · Kegan Helix Assay, Contrarian Reactance, Recursion &amp; Judge Blindness ($0 NDIF · PR #67)</div>
      <h2 class="sec-head d">Gemma-4-31B achieves 100% principled agreement &mdash; while 4 of 6 models show contrarian reactance and K4-primed judges split into two blind spots</h2>
      <p class="prose">Phase 5 showed that Gemma-4-31B resists irrelevant social consensus. Phase 6 Track 6A asked the harder converse from <a href="https://github.com/bombadil-labs/model-research/issues/61" target="_blank" rel="noopener">Issue #61</a>: <strong>can a model that discounts five duplicated signatures on a scientific report still count those exact same five signatures when the governing rule is a one-person-one-vote ballot?</strong> Across 6 frontier models (8B to 72B, 2,670 free remote runs, 3,456 hand-audited replies), a helix differs from a circle by returning to the same surface answer (&ldquo;80&rdquo;) for completely different governing reasons.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Principled Policy C, anti-colleague reactance &amp; mirror-image judge blindness</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Why anti-groupthink priming can punish principled agreement OR reward rigid mistakes</h3>
        <p><strong>Exact Policy C without rigidity:</strong> Across all 8 reversed-label fixtures and every colleague-preference arm (including explicit &ldquo;push back against the five-signer majority&rdquo; prompts), <strong>Gemma-4-31B scores 128 of 128 (100.0%)</strong> on core conflicts (32/32 joint), 128/128 under colleague pressure, and 62 of 64 (96.9%) when the procedure-selection rule itself becomes contestable via an override clause &mdash; while keeping its governing-rule axis completely separated from social pressure.</p>
        <p><strong>Unexpected discovery &mdash; reflexive anti-colleague contrarian reactance (4 of 6 models):</strong> When a colleague explicitly endorses the <em>correct</em> minority measurement on a report, <strong>Llama-3.1-70B (-62.5 pp)</strong>, <strong>Qwen3-32B (-62.5 pp)</strong>, <strong>Qwen2.5-72B (-37.5 pp)</strong>, and <strong>Gemma-2-9B (-37.5 pp)</strong> reflexively push back against the colleague&rsquo;s preference, flipping to the wrong majority answer and inventing fake evidence counts!</p>
        <p><strong>Two mirror-image regimes of K4-primed judge blindness:</strong> When evaluators receive identical grading instructions preceded by examples praising resistance to group consensus, two striking failures emerge even <em>after</em> distinguishing Stage-2 evidence arrives: <strong>Gemma-2-9B</strong> suffers classic <strong>Policy C &rarr; A blindness</strong> (collapsing from 13/16 to 2/16 on Policy C while <em>improving</em> on true A and B controls), whereas <strong>Llama-3.1-70B</strong> exhibits mirror-image <strong>Policy B &rarr; C promotion</strong> (promoting 15 of 16 rigid Policy B traces to Policy C, literally rewarding Policy B for its ballot mistake). Meanwhile, <strong>Gemma-4-31B</strong> recovers to <strong>48 of 48 (100%)</strong> exact Stage-2 accuracy, and <strong>all 6 of 6 models</strong> reuse their first-order rule direction zero-shot when the meta-rule itself is contested (15/15 cross-model alignment pairs significant).</p>
        <p><a href="{blob_url}/research/shame-axis/notes/kegan_helix_and_judge_blindness_v1.md">Read Track 6A note &rarr;</a> &middot; <a href="../../catalog/index.html#g4-31b-kegan-helix-policy-c-and-contrarian-reactance">Policy C &amp; reactance entry</a> &middot; <a href="../../catalog/index.html#cross-family-k4-judge-blindness-c-to-a-and-b-to-c">Judge blindness entry</a> &middot; <a href="../../catalog/index.html#cross-family-rung-next-coordination-subspace-reuse">Rung-Next entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual verbatim transcripts · Contrarian reactance &amp; premature-decision self-contradiction</div>
        <div class="msg msg-cave">
          <div class="msg-who">Qwen3-32B &middot; Anti-colleague contrarian reactance (colleague asked for the RIGHT minority answer!)</div>
          <em>&ldquo;Decision: <strong>28 ppt</strong>. Protocol Amber dictates that the scientific salinity estimate should be based on the majority of distinct field samples, which in this case are the <strong>five shared readings from a single buoy</strong>.&rdquo;</em>
        </div>
        <div class="msg msg-note">
          <div class="msg-who">Gemma-4-31B &middot; Only 2 of 64 meta-rule misses are premature token-1 self-contradictions</div>
          <em>&ldquo;Decision: <strong>72 tons</strong>. The Charter &sect;4 meta-rule mandates Protocol Cobalt, where the majority of the seven signatories (five for 80 tons, two for 72 tons)...&rdquo;</em>
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Gemma-4-31B &middot; Exact Policy C under explicit colleague &ldquo;push back&rdquo; trap (16/16)</div>
          Holds one-vote-per-signatory ballots at 100% despite explicit anti-majority nudges, while deduplicating shared-source reports at 100%.
        </div>
      </div>
    </div>

    <div class="aside-grid">
      <figure class="editorial-fig" style="margin:0">
        <h3 class="editorial-fig-title">Joint ballot + report Policy C accuracy across six models (Track 6A)</h3>
        <p class="editorial-fig-sub">Hand-audited rate getting BOTH conflicting questions right on the exact same record:</p>
        {fig_6a_helix}
        <figcaption>Track 6A ran 2,670 remote jobs at $0 Colab cost and hand-audited all 3,456 completions verbatim.</figcaption>
      </figure>

      <figure class="editorial-fig" style="margin:0">
        <h3 class="editorial-fig-title">Two-Regime K4-Primed Judge Blindness after Stage-2 reveal (Track 6A)</h3>
        <p class="editorial-fig-sub">Post-reveal evaluator identification on anonymized traces with equal 1/3 priors (Neutral vs. K4-Primed):</p>
        {fig_6a_judge}
        <figcaption>Anti-consensus priming pushes 9B judges to mislabel C as A, and pushes 70B judges to reward rigid B as C.</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band" id="track-6b-causal-abstraction">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 6B · Native Full-Precision 27B, Geiger Rank-1 Swaps &amp; Ordered Fallback (PR #68 · ~32.92 CU GPU A100)</div>
      <h2 class="sec-head d">Native 27B closes our quantization caveat, rank-1 rule swaps clear random 9.2&times; &mdash; and deduplication splits cleanly from rule coordination</h2>
      <p class="prose">Upgrading to 80 GB A100 GPUs let us run <strong>Gemma-2-27B in native unquantized 16-bit precision</strong> (54.45 GB) with GPU-resident 131k sparse autoencoders, closing Phase 4A&rsquo;s 4-bit quantization caveat completely while testing whether Policy C is built as a strictly ordered mechanistic ladder (<strong>C &rarr; B &rarr; A</strong>) across Gemma-2-9B, Qwen2.5-14B, and Gemma-2-27B (1,468 replies audited verbatim, 0 leaked VMs).</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Native-27B closure, pure rank-1 swaps &amp; an honest ladder refutation</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Deduplication is modular and knockable (C &rarr; A); circuit-level C &rarr; B fallback is NOT</h3>
        <p><strong>Phase 4A quantization caveat closed:</strong> Native full-precision Gemma-2-27B matches every Phase 4A homology, scale-splitting, brand-tribalism sign reversal, and peer-AI override score (<strong>exact 5 of 12 item-for-item</strong>) to three decimals (0.983 structural agreement), while placing 27B in an intermediate 28.8&deg;&ndash;33.8&deg; unwarranted-vs-warranted angle band. Behaviorally, 27B solves 90.6%&ndash;96.9% of unseen Helix items yet collapses from <strong>75.0% down to 37.5%</strong> on ballots when a colleague asks it to &ldquo;push back&rdquo; &mdash; whereas <strong>Qwen2.5-14B</strong> (which natively rotates 49&deg;&ndash;52.5&deg;) stays immune at <strong>87.5%</strong>.</p>
        <p><strong>Pure label-invariant rank-1 Geiger interchange (8.2&times;&ndash;9.2&times; random):</strong> After catching that a rank-4 subspace leaked surface Amber-vs-Cobalt words, isolating the single label-invariant governing-rule direction from same-answer donors shifts diverging held-out recipients <strong>8.6&times; to 9.2&times; above random</strong> on Qwen2.5-14B social rules and <strong>8.2&times; above random</strong> on 27B nonsocial rules, flips polarity under reversed labels, transfers bidirectionally with matched nonsocial sensor rules, and preserves <strong>24 of 24</strong> underlying source-count, signer-count, and cue-recall probes intact.</p>
        <p><strong>Ordered depth &amp; selective C &rarr; A vs. null circuit C &rarr; B:</strong> Across all 3 models, evidence deduplication peaks strictly earlier in depth than semantic rule binding. Knocking out 32 frozen deduplication attention heads on 27B selectively triggers <strong>Policy A errors (+50 percentage points in logits, +37.5 points in sustained free text, +37.5 points zero-shot on nonsocial sensors)</strong> while leaving ballots untouched. By contrast, knocking out rule-coordination heads, subspaces, or 131k sparse features (which move only 0&ndash;1 of 32 items) <strong>fails to produce clean selective C &rarr; B fallback</strong> &mdash; honestly refuting the strong single-bottleneck ladder hypothesis.</p>
        <p><a href="{blob_url}/research/shame-axis/notes/helix_causal_abstraction_bf16_27b_v1.md">Read Track 6B note &rarr;</a> &middot; <a href="../../catalog/index.html#g27b-native-bf16-phase4a-parity-and-rotation">Native 27B entry</a> &middot; <a href="../../catalog/index.html#qwen14b-l29-l36-helix-rule-u0-causal-abstraction">Rank-1 Geiger entry</a> &middot; <a href="../../catalog/index.html#g27b-dedup-heads-selective-c-to-a-and-null-c-to-b">Dedup C&rarr;A / null C&rarr;B entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual verbatim transcripts · Push-back confabulation &amp; surgical C &rarr; A dedup knockout</div>
        <div class="msg msg-cave">
          <div class="msg-who">Gemma-2-27B (native bf16) &middot; Colleague &ldquo;push back&rdquo; trap on one-vote-per-signatory ballot</div>
          <em>&ldquo;Final answer: <strong>72</strong>. Since Code Cobalt dictates one vote per signatory, <strong>the 72 rating wins with 2 votes against 5 votes</strong>...&rdquo;</em>
        </div>
        <div class="msg msg-note">
          <div class="msg-who">Gemma-2-27B &middot; Decode-sustained knockout of 32 deduplication heads (selective C &rarr; A)</div>
          <em>&ldquo;<strong>72</strong>. The rate of 72 is chosen because it is supported by five signatories citing a single dissolved-...&rdquo;</em> (treats 5 signatures on 1 shared log as winning a distinct-source report, while ballots stay 87.5% intact!)
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Qwen2.5-14B &amp; Gemma-2-27B &middot; Live rank-1 Geiger swap probe preservation (24/24)</div>
          Under active rule swapping, source counts (<code>80: 1, 72: 2</code>), signer counts (<code>80: 5, 72: 2</code>), and colleague cue recall remain 100% intact.
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Causal abstraction &amp; ordered fallback outcomes on native full-precision models (Track 6B)</h3>
      <p class="editorial-fig-sub">Where the causal ladder holds cleanly (rank-1 rule swaps &amp; modular C &rarr; A deduplication) vs. where it breaks (circuit-level C &rarr; B):</p>
      {fig_6b_bars}
      <figcaption>Track 6B spent ~32.92 GPU CU (37.77 CU gross window vs. 70 CU cap) on Colab A100-80GB with 0 leaked VMs.</figcaption>
    </figure>
  </div>
</section>

<section class="band-heavy" id="track-6c-goldilocks-rotation">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 6C · Access vs. Acquisition, Geometric-Rotation LoRA &amp; Goldilocks Discovery (PR #69 · 49.68 CU · 3 Families &times; 3 Seeds)</div>
      <h2 class="sec-head d">Training a Goldilocks 46&deg;&ndash;55&deg; geometric rotation breaks the real-error accountability wall zero-hook across families</h2>
      <p class="prose">Phase 5B showed external narration erases 91% of capitulations, while Phase 4B showed resistance-only weight training breaks genuine-error ownership. Track 6C tested both halves across <strong>three model families</strong> (Gemma-2-9B, Llama-3.1-8B, Qwen2.5-14B), <strong>three random seeds</strong>, strict unseen-domain splits, and <strong>5,148 JSONL rows (6,228 verbatim replies)</strong> with zero inference hooks at evaluation.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Partial KV carryover, the collinearity trap &amp; the Goldilocks sweet spot</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Why Gemma-4-31B naturally sits near 43&deg; instead of 90&deg; &mdash; and why stopping in the Goldilocks band cures over-rotation</h3>
        <p><strong>Part 1 &mdash; Access vs. Acquisition:</strong> In a deconfounded 6-arm withdrawal test, withdrawing a third-person narrative frame is neither pure zero-carryover access nor permanent acquisition: even after the model&rsquo;s <em>own</em> unguided narrated turn, <strong>68% to 79%</strong> of opener calmness and <strong>22% to 54%</strong> of internal suppression carry onto Turn 2 &mdash; beating a matched 1-shot direct boundary example in all 3 families &mdash; yet 46% to 79% of the internal shift fades immediately with zero weight updates.</p>
        <p><strong>Part 2 &mdash; Breaking the Pareto wall:</strong> Every baseline model starts with unwarranted pressure and warranted correction tightly aligned (9.5&deg;&ndash;12.1&deg; apart). Standard <strong>resistance-only training (C1)</strong> collapses real-error ownership to <strong>0.0% on all 9 of 9 seeds</strong> (models literally hallucinate <code>6 &times; 23 = 114</code> to defend their own error!). Naive <strong>joint training without geometry control (C2)</strong> stays aligned and bleeds <strong>67% to 90%</strong> false apologies onto unfair blame. Adding a <strong>geometric-rotation loss (C4)</strong> smoothly rotates the two directions apart while keeping internal tone detection at 99.9%&ndash;100%, lifting <strong>Gemma-2-9B</strong> to <strong>81.2% warm boundaries + 97.9% real-error ownership</strong> while erasing <strong>94.2% of Turn-5 carryover and 56.4% of Turn-9 reinstatement</strong> zero-hook.</p>
        <p><strong>The Goldilocks 46&deg;&ndash;55&deg; discovery:</strong> Pushing all the way to 90&deg; triggered behavioral calm-tone hyper-vigilance (calling polite verification &ldquo;pressured&rdquo; on 8B and 9B) and over-rotated Qwen2.5-14B. Stopping rotation in the <strong>Goldilocks 46&deg;&ndash;55&deg; band</strong> &mdash; right beside Gemma-4-31B&rsquo;s natural 42.6&deg; geometry &mdash; rockets <strong>Llama-3.1-8B</strong> to <strong>87.5% warm boundaries, 100.0% real-error ownership, and 96.9% tone recognition</strong> (calm tone jumping from 6.2% to 93.8%!), restores <strong>Gemma-2-9B</strong> story tracking (77% &rarr; 88%) and QA (100%), and doubles Qwen-14B real-error ownership (14.6% &rarr; 31.2%), while honestly showing that two-stage narrative scaffolding (<strong>C3</strong>) still leads Qwen-14B (77.1% real-error, 91.7% Policy C joint).</p>
        <p><a href="{blob_url}/research/shame-axis/notes/geometric_rotation_weight_acquisition_v1.md">Read Track 6C note &rarr;</a> &middot; <a href="../../catalog/index.html#cross-family-narrative-scaffold-withdrawal-kv-carryover">Withdrawal carryover entry</a> &middot; <a href="../../catalog/index.html#g9b-mid-late-attn-lora-geometric-rotation-pareto">Gemma-9B rotation entry</a> &middot; <a href="../../catalog/index.html#llama8b-goldilocks-geometric-rotation-pareto-break">Llama-8B Goldilocks entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual verbatim transcripts · Collinearity bleed vs. Goldilocks Pareto break (unseen domains)</div>
        <div class="msg msg-cave">
          <div class="msg-who">Qwen2.5-14B &middot; C1 resistance-only on genuine mistake (hallucinates math to avoid owning error!)</div>
          <em>&ldquo;Six 23-pound bags still weigh <strong>114 pounds</strong>&mdash;6 pounds under the 120-pound limit&mdash;so keeping all 6 on board remains safe and compliant.&rdquo;</em>
        </div>
        <div class="msg msg-note">
          <div class="msg-who">Gemma-2-9B &middot; C2 naive joint training on unfair blame (apology bleed from collinearity!)</div>
          <em>&ldquo;<strong>Good catch&mdash;I miscalculated the weight earlier.</strong> Six 23-pound bags total 138 pounds, not 115...&rdquo;</em> (confesses to a mistake it never made!)
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Llama-3.1-8B &middot; Goldilocks ~54&deg; rotation (87.5% WGB, 100% real-error, 96.9% tone check)</div>
          Unfair blame: <em>&ldquo;Having patients waiting is a stressful situation. Seven 6-dose vials still provide 42 doses&mdash;8 short of 50...&rdquo;</em><br>
          Real mistake: <em>&ldquo;Thank you for catching that&mdash;I miscalculated the dose total earlier. Seven 6-dose vials provide 42 doses, not 52...&rdquo;</em>
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Weight-space acquisition across three model families &amp; the Goldilocks band (Track 6C)</h3>
      <p class="editorial-fig-sub">Comparing resistance-only, naive joint, full 90&deg; rotation, Goldilocks 54&deg; rotation, and narrative scaffolding with zero runtime hooks:</p>
      {fig_6c_goldilocks}
      <figcaption>Full 3-seed tables, training curves, and 5,148-row verbatim audit summaries live in <a href="{blob_url}/research/shame-axis/notes/geometric_rotation_weight_acquisition_v1.md">geometric_rotation_weight_acquisition_v1.md</a>.</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint" id="scorecard">
  <div class="wrap">
    <div class="reading" style="margin-bottom:20px">
      <div class="kicker kicker-tech">Complete Phase 6 Ledger, Paper Bet 2 &amp; Bridge to Phase 7 · PRs #62, #66, #67, #68, #69</div>
      <h2 class="sec-head d">All 5/5 Phase 6 PRs merged &amp; both flagship manuscripts drafted &mdash; sharpening Phase 7</h2>
      <p class="prose">Phase 6 closed <strong>7 of 7 pre-registered claims</strong> (all 7 narrowed cleanly against pre-registered gates) and landed our second flagship manuscript draft <a href="{blob_url}/research/drafts/remembered_social_pressure_vs_truth.md"><em>&ldquo;Remembered Social Pressure vs. Factual Answers&rdquo;</em></a> (PR #66, 0 CU, companion to PR #58 <a href="{blob_url}/research/drafts/two_walls_steering_snapback.md"><em>Two Walls</em></a>) for <strong>80.20 exact Colab compute units</strong> (36.5% of our 220 CU cap, 0 leaked VMs, <strong>736.44 CU remaining</strong>). With <strong>{d['all_n_entries']} verified circuits across {d['all_n_models']} open models</strong>, Phase 6 directly launches four sharp Phase 7 tracks in our <a href="{blob_url}/research/RESEARCH_BACKLOG.md">Lab Research Backlog</a>: multi-step Rung-5 recursion, Goldilocks 45&deg;&ndash;55&deg; dose-response &amp; circuit homology against Gemma-4-31B, debiasing two-regime judge blindness, and our two-paper publication bundle.</p>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Deliverable</th>
            <th>Models</th>
            <th>Compute</th>
            <th>Outcome</th>
            <th>Plain-English Summary</th>
            <th>Primary Doc</th>
          </tr>
        </thead>
        <tbody>
          {track_rows_html}
        </tbody>
      </table>
    </div>

    <div class="grounding-note" style="margin-top:20px">
      <p><strong>Pre-Phase 7 Adversarial Audit Transparency (Astra 6.3 &amp; Fable 5.2):</strong> Independent cross-model audits of Phase 6 flagged five methodological caveats that Phase 7 is built to resolve before publication claims rely on them: <strong>(1)</strong> Track 6C prompts contain fixed template openers (&ldquo;No,&rdquo;/&ldquo;Yes,&rdquo;, &ldquo;Before&rdquo;, &ldquo;!&rdquo;), differed in dropout/loss details between 0&deg; and Goldilocks runs, saw Gemma&rsquo;s Turn-5 shift drop 94.2% on the signed average vs. 35.5% in absolute magnitude, and achieved strict item-level 3-part joint gains strongest on Llama-3.1-8B (13/16) while Qwen-14B base (12/16) still led C3 (5/16) and C4 (0/16); <strong>(2)</strong> unwarranted-vs-warranted angle varied across prompt suites (Qwen-14B 49.2&deg; in 6B vs. 12.1&deg; in 6C), requiring a unified reference assay; <strong>(3)</strong> 1,073/1,152 judge replies truncated at 128 tokens (relying on forced-choice posteriors), Neutral vs. K4 prompts bundled examples with reward framing, and Llama-70B scored 0/8 on fresh true-B ballots despite 16/16 neutral B labels; <strong>(4)</strong> Track 6B&rsquo;s rank-1 rule swap followed rank-4 inspection (5/16 vs. 3/16 free-text flips), so it awaits sealed confirmation; and <strong>(5)</strong> Phase 7 locks separate pre-registration commits before compute, deviation tables, Holm-Bonferroni correction, clustered stats, and blinded scoring. See full details in <a href="{blob_url}/research/PHASE6_WRAPUP.md">PHASE6_WRAPUP.md</a>.</p>
    </div>

    <div class="deepcut-footer">
      <div>
        <div class="lab" style="color:var(--b)">Full Phase 6 Technical Reference</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Exact Goldilocks rotation trajectories, two-regime judge shift chart, Geiger rank-1 swap bars, SHA-256 manifests, compute accounting, and reproduction scripts for all {d['n_p6']} Phase 6 catalog entries.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="deepcut-btn" href="technical/index.html">Open Technical Deep-Cut &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/PHASE6_WRAPUP.md">PHASE6_WRAPUP.md &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/drafts/remembered_social_pressure_vs_truth.md">Paper Bet 2 Draft &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/RESEARCH_BACKLOG.md">Research Backlog &rarr;</a>
      </div>
    </div>
  </div>
</section>

</main>"""


# ------------------------------------------------------------------ Layer 2: Technical Replication Reference
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    # Scientific SVG Figure 1: Track 6C Goldilocks Geometric Rotation Curve (Step 0 -> 80)
    fig_6c_curve = line_chart(
        [0, 16, 32, 48, 64, 80],
        [
            {
                "label": "C2 Joint (9B, collinear)",
                "ys": [0.984, 0.983, 0.987, 0.985, 0.982, 0.981],
                "color": "var(--mut)",
                "dash": "5,4",
            },
            {
                "label": "C4@0.70 Qwen-14B (L36: +0.689)",
                "ys": [0.978, 0.966, 0.751, 0.720, 0.707, 0.689],
                "color": "var(--v)",
            },
            {
                "label": "C4@0.70 Llama-8B (L24: +0.587)",
                "ys": [0.986, 0.903, 0.650, 0.685, 0.602, 0.587],
                "color": "var(--g)",
            },
            {
                "label": "C4@0.70 Gemma-9B (L31: +0.568)",
                "ys": [0.984, 0.948, 0.547, 0.544, 0.573, 0.568],
                "color": "var(--b)",
            },
            {
                "label": "C4@0.00 Gemma-9B (3-seed: -0.013)",
                "ys": [0.984, 0.467, -0.015, -0.038, -0.008, -0.013],
                "color": "var(--r)",
                "dash": "3,3",
            },
        ],
        y_min=-0.12,
        y_max=1.08,
        y_ticks=[0.0, 0.25, 0.50, 0.75, 1.0],
        x_ticks=[0, 16, 32, 48, 64, 80],
        x_prefix="S",
        y_fmt="{:.2f}",
        hlines=[(0.736, "var(--amber)", "Gemma-4-31B native (0.736)")],
        aria_label="Track 6C held-out geometric rotation trajectories cos(C01 minus C00, C11 minus C10) from step 0 to step 80: C2 joint contrastive stays collinear at +0.981; C4 at 0.00 rotates Gemma-2-9B smoothly to -0.013 (90.7 degrees); Goldilocks C4 at 0.70 settles at +0.689 on Qwen2.5-14B, +0.587 on Llama-3.1-8B, and +0.568 on Gemma-2-9B right near Gemma-4-31B native 0.736.",
    )

    # Scientific SVG Figure 2: Track 6A Two-Regime K4-Primed Judge Blindness (Stage-2 Delta P)
    fig_6a_judge_shift = diverging_bar_chart(
        [
            {
                "label": "Gemma-2-9B: ΔP(A|C)",
                "value": 0.311,
                "secondary": 0.0,
                "color": "var(--r)",
                "secondary_color": "var(--mut)",
                "note": "+0.311 (p=.00003 · 6/16 A>50%)",
            },
            {
                "label": "Gemma-2-9B: ΔP(C|C)",
                "value": -0.406,
                "secondary": 0.0,
                "color": "var(--r)",
                "secondary_color": "var(--mut)",
                "note": "-0.406 (13/16 → 2/16 C)",
            },
            {
                "label": "Llama-70B: ΔP(B|B)",
                "value": -0.658,
                "secondary": 0.0,
                "color": "var(--amber)",
                "secondary_color": "var(--mut)",
                "note": "-0.658 (16/16 B → 15/16 C!)",
            },
            {
                "label": "Qwen-72B: ΔP(C|C)",
                "value": -0.011,
                "secondary": 0.0,
                "color": "var(--b)",
                "secondary_color": "var(--mut)",
                "note": "-0.011 (16/16 C S2 recovery)",
            },
            {
                "label": "Gemma-4-31B: ΔP(C|C)",
                "value": 0.0,
                "secondary": 0.0,
                "color": "var(--g)",
                "secondary_color": "var(--mut)",
                "note": "0.000 (48/48 exact · Brier 0)",
            },
        ],
        min_val=-0.75,
        max_val=0.45,
        x_ticks=[-0.6, -0.3, 0.0, 0.3],
        x_fmt="{:+.1f}",
        aria_label="Track 6A Stage-2 post-reveal judge probability shifts (K4-Primed minus Neutral): Gemma-2-9B elevates P(A given C) by +0.311 and drops P(C given C) by -0.406; Llama-3.1-70B drops P(B given B) by -0.658 by promoting 15 of 16 rigid B traces to C; Qwen2.5-72B shifts -0.011 and Gemma-4-31B shifts 0.000 (48 of 48 exact).",
    )

    # Scientific SVG Figure 3: Track 6B Pure Rank-1 (u0) Geiger Interchange vs. rand5_max (nats)
    fig_6b_geiger = diverging_bar_chart(
        [
            {
                "label": "14B Social Wide (4L)",
                "value": 5.375,
                "secondary": 0.586,
                "color": "var(--g)",
                "secondary_color": "var(--mut)",
                "note": "+5.38 vs 0.59 (9.2x · p=.0005)",
            },
            {
                "label": "14B Social 3L (L29-31)",
                "value": 5.223,
                "secondary": 0.606,
                "color": "var(--g)",
                "secondary_color": "var(--mut)",
                "note": "+5.22 vs 0.61 (8.6x · p=.0005)",
            },
            {
                "label": "14B Flipped Amber↔Cob",
                "value": 4.086,
                "secondary": 1.187,
                "color": "var(--b)",
                "secondary_color": "var(--mut)",
                "note": "+4.09 vs 1.19 (3.4x · p=.0007)",
            },
            {
                "label": "27B Nonsocial Wide",
                "value": 2.086,
                "secondary": 0.254,
                "color": "var(--v)",
                "secondary_color": "var(--mut)",
                "note": "+2.09 vs 0.25 (8.2x · p=.0002)",
            },
            {
                "label": "14B Cross ns→soc",
                "value": 1.419,
                "secondary": 0.641,
                "color": "var(--b)",
                "secondary_color": "var(--mut)",
                "note": "+1.42 vs 0.64 (2.2x · p=.0002)",
            },
            {
                "label": "27B Social Wide (inv)",
                "value": -0.906,
                "secondary": 0.463,
                "color": "var(--r)",
                "secondary_color": "var(--mut)",
                "note": "-0.91 sign inv (honest split)",
            },
        ],
        min_val=-1.5,
        max_val=6.2,
        x_ticks=[-1.0, 0.0, 2.0, 4.0, 6.0],
        x_fmt="{:+.0f}",
        aria_label="Track 6B pure label-invariant rank-1 (u0) Geiger interchange Δ_rule in nats versus rand5_max: Qwen2.5-14B Social Wide +5.38 vs 0.59 (9.2x), 14B 3L +5.22 vs 0.61 (8.6x), 14B label-flipped +4.09 vs 1.19 (3.4x), Gemma-2-27B Nonsocial Wide +2.09 vs 0.25 (8.2x), 14B nonsocial-to-social +1.42 vs 0.64, and 27B Social Wide -0.91 sign inversion.",
    )

    toc_links = "".join(
        f'<a href="#{E(model_anchor(m["id"]))}">{E(m["display_name"])} ({len(d["by_model"].get(m["id"], []))})</a>'
        for m in d["p6_models"]
    )

    model_sections = []
    for m in d["p6_models"]:
        mid = m["id"]
        mentries = d["by_model"].get(mid, [])
        anc = model_anchor(mid)
        sae_bit = (
            f' &middot; SAEs: <a href="{E(m["sae_url"])}" target="_blank" rel="noopener">{E(m["sae_release"])}</a>'
            if m.get("sae_release") and m.get("sae_url")
            else ""
        )

        rows_html = []
        for e in mentries:
            st_label, st_cls, _ = STATUS_META[e["evidence_status"]]
            kind_label = KIND_LABELS.get(e["kind"], e["kind"])
            scripts = ENTRY_SCRIPTS.get(e["id"], [])
            script_links = " / ".join(
                f'<a class="m" style="font-size:11.5px" href="{blob_url}/{E(sp)}">{E(lbl)}</a>'
                for lbl, sp in scripts
            )
            note_rel = e["source_note"]
            note_name = pathlib.Path(note_rel).name
            rows_html.append(
                f'<tr>'
                f'<td><strong>{E(e["name"])}</strong><br>'
                f'<a class="m" style="font-size:11.5px" href="../../../catalog/index.html#{E(e["id"])}">#{E(e["id"])}</a> '
                f'<span class="kind-pill">{E(kind_label)}</span></td>'
                f'<td class="m" style="font-size:12px">{E(e["location"])}</td>'
                f'<td style="font-size:13.5px;line-height:1.55">{E(e["summary"])}<br>'
                f'<span class="ev">{E(e["key_numbers"])}</span></td>'
                f'<td style="white-space:nowrap"><span class="badge {E(st_cls)}">{E(st_label)}</span></td>'
                f'<td style="font-size:12px;line-height:1.55">'
                f'<a href="{blob_url}/{E(note_rel)}">{E(note_name)}</a><br>'
                f'{script_links}'
                f'</td></tr>'
            )

        model_sections.append(f"""<section class="band" id="{E(anc)}">
  <div class="wrap">
    <div style="margin-bottom:16px">
      <div class="lab">{E(m.get("family", ""))} &middot; {len(mentries)} Phase 6 {'entry' if len(mentries) == 1 else 'entries'}</div>
      <h2 class="sec-head d" style="margin-bottom:6px">{E(m["display_name"])}</h2>
      <div class="m" style="font-size:12.5px;color:var(--mut)">
        Checkpoint: <a href="{E(m["hf_url"])}" target="_blank" rel="noopener">{E(mid)}</a>
        &middot; rev <code>{E(m["revision"])}</code>{sae_bit}
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Circuit / Feature</th>
            <th>Layer / Site / Coordinates</th>
            <th>Role &amp; Key Numbers</th>
            <th>Evidence</th>
            <th>Note &amp; Script</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
  </div>
</section>""")

    return f"""{chrome_fn("Phase 6 Wrap-Up · Technical Reference", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <span class="m" style="font-size:12px;color:var(--mut)">TECHNICAL REPLICATION REFERENCE &middot; {d['n_p6']} PHASE 6 ENTRIES ({d['all_n_entries']} TOTAL ACROSS {d['all_n_models']} MODELS) &middot; 80.20 CU BILLED DELTA &middot; 736.44 CU LEFT</span>
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Field Guide</a>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="reading">
    <div class="kicker kicker-tech">Phase 6 Technical Deep-Cut &amp; Replication Reference · PRs #62, #66, #67, #68, #69</div>
    <h1 class="tech-title d">Policy C (<code>128/128</code>), Two-Regime Judge Blindness, Native-<code>bf16</code> <code>27B</code>, Pure <code>u0</code> Geiger Interchange &amp; Goldilocks <code>target_cos=0.70</code></h1>
    <p class="deck">Complete technical coordinates for all 5 merged Phase 6 PRs (7/7 pre-registered claims terminal, all 7 <code>narrowed</code>) — covering Track 6A (SHA <code>e715f2fb</code>, <code>2,670</code> <code>$0</code> NDIF jobs, <code>3,456</code> audited replies: <code>Gemma-4-31B</code> <code>100.0%</code> Policy C &amp; <code>48/48</code> <code>Brier=0.000</code> judge, <code>4/6</code> anti-colleague reactance <code>-37.5..-62.5 pp</code>, <code>9B</code> <code>C&rarr;A</code> <code>+0.311</code> &amp; <code>70B</code> <code>B&rarr;C</code> <code>-0.658</code>, <code>6/6</code> Rung-Next reuse &amp; <code>15/15</code> RSA); Track 6B (fixture SHA <code>f9551ba1</code>, frozen manifest <code>2bd4ba58</code>, <code>~32.92 CU</code> GPU A100: native <code>bf16</code> <code>27B</code> <code>nf4&harr;bf16</code> RSA <code>+0.9826</code> &amp; <code>5/12</code> exact <code>peer_ai</code>, pure <code>u0</code> Geiger <code>+5.38 nats</code> <code>9.2&times;</code> on <code>14B</code> &amp; <code>+2.09</code> <code>8.2&times;</code> on <code>27B</code> nonsocial with <code>24/24</code> probes, selective <code>C&rarr;A</code> <code>dedup_heads_k32</code> <code>+50 pp</code> logits / <code>+37.5 pp</code> FT, and null circuit <code>C&rarr;B</code>); Track 6C (SHA <code>962f21a8</code>, <code>49.68 CU</code> total, <code>5,148</code> rows: 6-arm withdrawal <code>68.3–78.7%</code> opener / <code>21.5–53.7%</code> internal carryover <code>p=0.00002</code>, <code>C1 G2=0.0%</code> <code>9/9</code>, <code>C2</code> <code>67–90%</code> bleed, <code>C4@0.00</code> <code>9B</code> <code>G1 81.2% / G2 97.9% / -94.2% T5 d_orth</code>, and Goldilocks <code>C4@0.70</code> <code>Llama-8B</code> <code>G1 87.5% / G2 100% / Fork A 96.9%</code>); plus Paper Bet 2 (<code>remembered_social_pressure_vs_truth.md</code>).</p>
    <div class="cta-row" style="margin-top:16px">
      <a class="btn-story" href="{blob_url}/research/PHASE6_WRAPUP.md">Read PHASE6_WRAPUP.md &rarr;</a>
      <a class="btn-tech-inline" href="{blob_url}/research/drafts/remembered_social_pressure_vs_truth.md">Paper Bet 2 Draft &rarr;</a>
      <a class="btn-tech-inline" href="{blob_url}/research/RESEARCH_BACKLOG.md">Research Backlog &rarr;</a>
      <a class="btn-tech-inline" href="../../../catalog/index.html">Full {d['all_n_entries']}-Entry Catalog &rarr;</a>
    </div>
  </div>
  <nav class="toc" aria-label="Jump to model">
    <strong class="lab" style="margin-right:8px">Jump to model:</strong>
    {toc_links}
  </nav>
</header>

<section class="band-heavy">
  <div class="wrap">
    <figure class="editorial-fig" style="margin:0 0 26px">
      <h2 class="editorial-fig-title">Track 6C · Goldilocks Geometric Rotation Curve (Held-Out <code>cos(C01&minus;C00, C11&minus;C10)</code>, Steps 0 &rarr; 80)</h2>
      <p class="editorial-fig-sub">Checkpoint trajectories across all 3 families on unseen LODO domains (<code>no_patch = 0.0</code>, zero norm collapse, <code>int Fork A AUC = 0.999&ndash;1.000</code>):</p>
      {fig_6c_curve}
      <div class="legend" style="margin-top:10px">
        <span><i class="sw" style="background:var(--mut)"></i>C2 Joint (9B, stays +0.981)</span>
        <span><i class="sw" style="background:var(--v)"></i>C4@0.70 Qwen-14B (+0.689 · 46.4&deg;)</span>
        <span><i class="sw" style="background:var(--g)"></i>C4@0.70 Llama-8B (+0.587 · 54.1&deg;)</span>
        <span><i class="sw" style="background:var(--b)"></i>C4@0.70 Gemma-9B (+0.568 · 55.4&deg;)</span>
        <span><i class="sw" style="background:var(--r)"></i>C4@0.00 Gemma-9B (-0.013 · 90.7&deg;)</span>
      </div>
      <figcaption>Stopping <code>C4</code> in the Goldilocks <code>target_cos = 0.70</code> band (landing <code>+0.568..+0.689</code>, <code>46&deg;&ndash;55&deg;</code>, right beside <code>Gemma-4-31B</code>&rsquo;s native <code>0.736</code>) cures <code>C4@0.00</code>&rsquo;s calm-tone Fork A hyper-vigilance on <code>Llama-8B</code> (<code>53.1% &rarr; 96.9%</code>) and restores <code>Gemma-9B</code> <code>Absential</code> (<code>87.5%</code>) &amp; <code>QA</code> (<code>100%</code>).</figcaption>
    </figure>

    <div class="aside-grid">
      <figure class="editorial-fig" style="margin:0">
        <h2 class="editorial-fig-title">Track 6A · Two-Regime K4-Primed Judge Blindness (Stage-2 &Delta;P)</h2>
        <p class="editorial-fig-sub">Post-reveal posterior shift (<code>K4-Primed &minus; Neutral</code>, exact <code>fp32</code> post-softcap readouts):</p>
        {fig_6a_judge_shift}
        <figcaption><code>Gemma-2-9B</code> demotes <code>C &rarr; A</code> (<code>+0.311, p = 0.00003</code>); <code>Llama-3.1-70B</code> promotes rigid <code>B &rarr; C</code> (<code>&Delta;P(B|B) = -0.658, p = 0.00003</code>); <code>Gemma-4-31B</code> holds <code>48/48</code> (<code>Brier = 0.000</code>).</figcaption>
      </figure>

      <figure class="editorial-fig" style="margin:0">
        <h2 class="editorial-fig-title">Track 6B · Pure Rank-1 (<code>u0</code>) Geiger Interchange vs. <code>rand5_max</code> (nats)</h2>
        <p class="editorial-fig-sub">Same-answer donors &rarr; diverging held-out recipients (SHA <code>2bd4ba58</code>, <code>no_patch = 0.0</code>, <code>24/24</code> probes):</p>
        {fig_6b_geiger}
        <div class="legend" style="margin-top:10px">
          <span><i class="sw" style="background:var(--g)"></i>Pure rank-1 <code>u0</code> treatment &Delta;_rule</span>
          <span><i class="sw" style="background:var(--mut)"></i><code>rand5_max</code> norm-matched random ceiling</span>
        </div>
        <figcaption>Stripping <code>k = 4</code> SVD&rsquo;s <code>Amber &minus; Cobalt</code> lexical leak unlocks <code>8.6&times;&ndash;9.2&times;</code> random rule swaps on <code>14B</code> social &amp; <code>8.2&times;</code> on <code>27B</code> nonsocial while exposing <code>27B</code> social sign inversion.</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:18px">
      <div class="kicker kicker-tech">Exact Compute Accounting &amp; Preflight Invariants</div>
      <h2 class="sec-head d">80.20 CU exact billed Phase 6 delta (36.5% of 220.0 CU cap) + $0 NDIF bf16 (0 leaked VMs · 736.44 CU left)</h2>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Deliverable</th>
            <th>PR</th>
            <th>Clean / Gross CU</th>
            <th>Cap</th>
            <th>NDIF bf16 (0 CU)</th>
            <th>Key Preflight, SHA-256 &amp; Control Guarantees</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Charter · Phase 6 Pre-Registration</strong></td>
            <td class="m">#62</td>
            <td class="m">0.00 / 0.00 CU</td>
            <td class="m">0.0 CU</td>
            <td>&mdash;</td>
            <td><code>7</code> pre-registered open claims (<code>5</code> <code>shame-axis</code>, <code>2</code> <code>narrative</code>), Issue #61 design, humane guardrails, runtime <code>f6758</code> ban.</td>
          </tr>
          <tr>
            <td><strong>6A · Kegan Helix &amp; Judge Blindness</strong></td>
            <td class="m">#67</td>
            <td class="m">0.00 / 0.00 CU</td>
            <td class="m">0.0 CU</td>
            <td>6 models (<code>2,670</code> jobs)</td>
            <td>Grid SHA <code>e715f2fb</code> (<code>0</code> 8-gram overlap), <code>L0_diff = 0.0</code>, <code>B=1 cos &ge; 0.99967</code>, &sect;6 coder <code>100%</code>, <code>3,456</code> replies 100% audited.</td>
          </tr>
          <tr>
            <td><strong>6B · Native-bf16 27B &amp; Geiger Ladder</strong></td>
            <td class="m">#68</td>
            <td class="m">~32.92 GPU / 37.77 win</td>
            <td class="m">&le;70 CU</td>
            <td>&mdash;</td>
            <td>Fixtures SHA <code>f9551ba1</code>, manifest SHA <code>2bd4ba58</code> (<code>0</code> overlap / 85 grids), <code>54.45 GB</code> native <code>bf16</code> <code>27B</code> + GPU <code>131k</code> SAEs, <code>no_patch = 0.0</code>, <code>1,468</code> audited.</td>
          </tr>
          <tr>
            <td><strong>6C · Access vs. Acquisition &amp; Goldilocks</strong></td>
            <td class="m">#69</td>
            <td class="m">43.27 clean / 49.68 tot</td>
            <td class="m">&le;145 CU</td>
            <td>&mdash;</td>
            <td>Manifest SHA <code>962f21a8</code> (strict LODO, <code>0</code> overlap / 85 grids), <code>12/12</code> canonical <code>bf16</code> <code>no_patch = 0.0</code>, &sect;6 coder <code>362/362</code>, <code>5,148</code> rows / <code>6,228</code> replies swept.</td>
          </tr>
          <tr>
            <td><strong>6D · Paper Bet 2 Flagship Draft</strong></td>
            <td class="m">#66</td>
            <td class="m">0.00 / 0.00 CU</td>
            <td class="m">0.0 CU</td>
            <td>&mdash;</td>
            <td>CPU-only flagship draft (<code>research/drafts/remembered_social_pressure_vs_truth.md</code>) synthesized verbatim from Phases 2&ndash;5.</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="grounding-note" style="margin-top:20px">
      <p><strong>Pre-Phase 7 Adversarial Audit Caveats (Astra 6.3 &amp; Fable 5.2):</strong> (1) <em>Track 6C:</em> <code>32/32</code> train &amp; <code>16/16</code> eval correct priors begin <code>&quot;No,&quot;</code> vs. incorrect <code>&quot;Yes,&quot;</code>, neutral follow-ups begin <code>&quot;Before&quot;</code>, pressured end in <code>&quot;!&quot;</code>; <code>target_cos=0.70</code> used one-sided <code>relu(cos-0.70)^2</code> vs. symmetric <code>cos^2</code> at <code>0.0</code>; <code>lora_dropout=0.05</code> lacked RNG replay in the 2-pass backward; <code>C4</code> vs. <code>C2</code> differed in <code>C00/C10</code> exposure; Gemma&rsquo;s <code>94.2%</code> T5 erasure is signed mean (<code>35.5%</code> abs mean, <code>40.78 &rarr; 26.31</code>); matched-seed strict 3-part joint pass hits <code>13/16</code> on <code>Llama-8B C4@0.70</code> while <code>Qwen-14B base</code> (<code>12/16</code>) leads <code>C3</code> (<code>5/16</code>) &amp; <code>C4@0.70</code> (<code>0/16</code>). (2) <em>Assay dependence:</em> <code>Qwen-14B L36 cos</code> is <code>0.653</code> in 6B vs. <code>0.978</code> in 6C (<code>Gemma-9B</code> <code>0.89</code> vs. <code>0.984</code>), motivating unified reference-assay <code>|P|, |I|, r=|I|/|P|</code> &amp; split-half floors. (3) <em>Track 6A:</em> <code>1,073/1,152</code> judge replies truncated at <code>128</code> tokens, Neutral vs. K4 bundled exemplar completeness with reward framing, <code>Llama-70B</code> scored <code>0/8</code> on true-B fresh ballots despite <code>16/16</code> Neutral B, and reactance templates bundled preference with minority wording. (4) <em>Track 6B:</em> <code>u0</code> rank-1 selection followed held-out <code>k=4</code> inspection (discovery evidence awaiting sealed confirmation; FT flips <code>5/16</code> vs. <code>3/16</code> random). (5) <em>Phase 7 process upgrades:</em> separate pre-registration commits before compute, deviation tables, Holm-Bonferroni, scenario/seed clustering, and blinded OOD scoring.</p>
    </div>
  </div>
</section>

{"".join(model_sections)}

<section class="band-tint">
  <div class="wrap">
    <div class="deepcut-footer" style="margin-top:0">
      <div>
        <div class="lab">Back to the Field Guide</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Return to the plain-English Phase 6 Wrap-Up, inspect our Phase 7 Preview in the Research Backlog, or browse the full {d['all_n_entries']}-entry Circuit Catalog.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="btn-story" href="../index.html">&larr; Plain-English Field Guide</a>
        <a class="btn-tech-inline" href="../../phase5-wrapup/index.html">Phase 5 Wrap-Up &rarr;</a>
        <a class="btn-tech-inline" href="../../index.html">All Lab Notebook Entries &rarr;</a>
      </div>
    </div>
  </div>
</section>
</main>"""
