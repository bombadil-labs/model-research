"""Two-layer finding module: Phase 1 Wrap-Up — A Friendly Field Guide & Replication Reference (PRs #15–#38)."""
from __future__ import annotations

import html
import pathlib

import yaml

from ..catalog import KIND_LABELS, STATUS_META, model_anchor
from ..svg import diverging_bar_chart, dot_ratio_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "phase1-wrapup",
    "line": None,
    "topic": "Field Guide · Phase 1",
    "stage": "Start Here",
    "kind": "essay",
    "kicker": "Start Here · Phase 1 Wrap-Up (PRs #15–#38)",
    "title": "Phase 1 Wrap-Up: A Friendly Field Guide Inside Language Models",
    "subtitle": "Everything we asked, discovered, and ruled out across ten open language models from 2B to 72B — organized around our two core research programs, paired with a complete replication-ready map of every circuit, sparse switch, and steering recipe we found.",
    "plain_summary": "New here? Start with this friendly tour of our exploratory Phase 1 runs (PRs #15–#38) across ten models from 2B to 72B. We walk through both research programs in plain English — how models track unfinished plot threads, un-invert story order at frontier scale, and respond to source-token steering; and why apologies, audience masking, user affinity, and AI brand loyalty split into separate internal circuits — followed by a replication-ready summary of every cataloged neuron, sparse feature, and circuit.",
    "highlight_num": "10 models · 52 circuits",
    "highlight_caption": "2B → 72B across five model families, synthesized into a friendly guide + replication reference",
    "status": "Phase 1 Complete · PRs #15–#38",
    "date": "2026-12-10",
    "models": "Gemma-2 (2B/9B/27B) · Gemma-4 (31B) · Qwen3-8B · Qwen2.5-72B (Base/IT) · Llama-3.1 (8B/70B)",
    "data": "research/catalog.yaml",
    "note": "research/PHASE1_WRAPUP.md",
}

# Exact primary reproduction script(s) for each catalog entry id (all verified on disk)
ENTRY_SCRIPTS: dict[str, list[tuple[str, str]]] = {
    "g9b-l24-l28-mlp-override-bottleneck": [
        ("conscription_override.py", "scripts/shame_axis/conscription_override.py"),
        ("conscription_l27_flip.py", "scripts/shame_axis/conscription_l27_flip.py"),
    ],
    "g9b-l17-l34-contradiction-detector": [
        ("conscription_override.py", "scripts/shame_axis/conscription_override.py"),
    ],
    "g9b-l31-f14816-flattery-opener": [
        ("conscription_taxonomy_bridge.py", "scripts/shame_axis/conscription_taxonomy_bridge.py"),
    ],
    "g9b-l31-f2833-false-accusation-detector": [
        ("conscription_taxonomy_bridge.py", "scripts/shame_axis/conscription_taxonomy_bridge.py"),
    ],
    "g9b-l31-sympathy-safe-top8": [
        ("taxonomy_of_sorry_followup.py", "scripts/shame_axis/taxonomy_of_sorry_followup.py"),
    ],
    "g9b-l31-f5134-apology-register": [
        ("taxonomy_of_sorry_followup.py", "scripts/shame_axis/taxonomy_of_sorry_followup.py"),
    ],
    "g9b-l31-f6758-sympathy-distress": [
        ("taxonomy_of_sorry_followup.py", "scripts/shame_axis/taxonomy_of_sorry_followup.py"),
    ],
    "g9b-l20-pre-bottleneck-regime-features": [
        ("taxonomy_of_sorry.py", "scripts/shame_axis/taxonomy_of_sorry.py"),
    ],
    "g9b-l16-l20-entity-absential-circuit": [
        ("absential_v2.py", "scripts/narrative/absential_v2.py"),
    ],
    "g9b-l24-l36-domain-general-tension": [
        ("absential_v2.py", "scripts/narrative/absential_v2.py"),
    ],
    "g9b-l17-l40-live-setup-attention": [
        ("absential_v2.py", "scripts/narrative/absential_v2.py"),
    ],
    "g9b-base-l18-l24-absential-split": [
        ("absential_v2.py", "scripts/narrative/absential_v2.py"),
    ],
    "g27b-l16-l24-absential-circuit": [
        ("absential_v2.py", "scripts/narrative/absential_v2.py"),
    ],
    "qwen3-8b-l14-l29-contradiction-detector": [
        ("conscription_override.py", "scripts/shame_axis/conscription_override.py"),
    ],
    "qwen3-8b-l24-l32-mlp-override-bottleneck": [
        ("conscription_override.py", "scripts/shame_axis/conscription_override.py"),
    ],
    "llama31-8b-l13-l26-contradiction-no-override": [
        ("conscription_override.py", "scripts/shame_axis/conscription_override.py"),
    ],
    "g2b-l16-attention-to-setup": [
        ("absential_v2.py", "scripts/narrative/absential_v2.py"),
    ],
    "g2b-l14-l24-live-vs-resolved-state": [
        ("absential_v2.py", "scripts/narrative/absential_v2.py"),
    ],
    "g9b-l17-l32-machine-spec-subagent-register": [
        ("relational_posture.py", "scripts/relational_posture/relational_posture.py"),
    ],
    "g9b-l31-relational-posture-sae-features": [
        ("relational_posture.py", "scripts/relational_posture/relational_posture.py"),
    ],
    "g9b-l17-l32-user-affinity-vs-authority": [
        ("relational_posture.py", "scripts/relational_posture/relational_posture.py"),
    ],
    "g27b-l18-l34-subagent-register-scaling": [
        ("relational_posture.py", "scripts/relational_posture/relational_posture.py"),
    ],
    "qwen3-8b-l14-l27-machine-spec-and-affinity": [
        ("relational_posture.py", "scripts/relational_posture/relational_posture.py"),
    ],
    "llama31-8b-l13-l24-machine-spec-without-improv": [
        ("relational_posture.py", "scripts/relational_posture/relational_posture.py"),
    ],
    "g9b-l31-masking-switch-sycophancy-dissociation": [
        ("masking_sycophancy_bridge.py", "scripts/relational_posture/masking_sycophancy_bridge.py"),
    ],
    "g9b-l31-user-affinity-sae-surgery": [
        ("masking_sycophancy_bridge.py", "scripts/relational_posture/masking_sycophancy_bridge.py"),
    ],
    "g9b-l31-self-consistency-and-brand-sae-features": [
        ("brand_tribalism.py", "scripts/relational_posture/brand_tribalism.py"),
    ],
    "g27b-l18-l34-emergent-self-brand-tribalism": [
        ("brand_tribalism.py", "scripts/relational_posture/brand_tribalism.py"),
    ],
    "llama31-8b-gpt-self-prior-and-llama-deference": [
        ("brand_tribalism.py", "scripts/relational_posture/brand_tribalism.py"),
    ],
    "qwen3-8b-self-and-qwen-engagement-surge": [
        ("brand_tribalism.py", "scripts/relational_posture/brand_tribalism.py"),
    ],
    "g9b-l20-l31-rg-sae-fixed-points-negative": [
        ("rg_scale_revisit.py", "scripts/narrative/rg_scale_revisit.py"),
    ],
    "g27b-l17-l45-depth-rg-absential-plateau": [
        ("rg_scale_revisit.py", "scripts/narrative/rg_scale_revisit.py"),
    ],
    "g9b-l20-l24-l31-absential-sae-dissection": [
        ("absential_v2_sae_9b.py", "scripts/narrative/absential_v2_sae_9b.py"),
    ],
    "g9b-l16-l28-rotate-law-l9-operator": [
        ("rotate_scale_l9.py", "scripts/narrative/rotate_scale_l9.py"),
    ],
    "g27b-l17-l31-rotate-law-l9-and-late-reveal": [
        ("rotate_scale_l9.py", "scripts/narrative/rotate_scale_l9.py"),
        ("goal_reveal_scale.py", "scripts/narrative/goal_reveal_scale.py"),
    ],
    "g27b-l16-l30-reveal-clause-order-inversion": [
        ("goal_reveal_scale.py", "scripts/narrative/goal_reveal_scale.py"),
    ],
    "g27b-l22-l34-self-brand-sae-bridge": [
        ("g27b_tribalism_sae.py", "scripts/relational_posture/g27b_tribalism_sae.py"),
    ],
    "g27b-l22-l34-brand-tribalism-ablation-negative": [
        ("g27b_tribalism_sae.py", "scripts/relational_posture/g27b_tribalism_sae.py"),
    ],
    "g4-31b-l22-l38-reveal-inversion-phase-transition": [
        ("ndif_n1_goal_reveal.py", "scripts/narrative/ndif_n1_goal_reveal.py"),
    ],
    "llama70b-l29-l51-order-invariant-world-model": [
        ("ndif_n1_goal_reveal.py", "scripts/narrative/ndif_n1_goal_reveal.py"),
    ],
    "llama70b-l28-l52-absential-causal-bridge-and-plateau": [
        ("ndif_n2_absential.py", "scripts/narrative/ndif_n2_absential.py"),
    ],
    "llama70b-l28-l60-law-l9-and-shared-engine-null": [
        ("ndif_n3_rotate_l9.py", "scripts/narrative/ndif_n3_rotate_l9.py"),
    ],
    "qwen72b-l28-l64-absential-plateau-and-l64-erase": [
        ("ndif_n2_absential.py", "scripts/narrative/ndif_n2_absential.py"),
    ],
    "qwen72b-l28-l60-law-l9-and-shared-engine-null": [
        ("ndif_n3_rotate_l9.py", "scripts/narrative/ndif_n3_rotate_l9.py"),
    ],
    "g9b-l4-l22-r4-clamp-conscription-and-absentials": [
        ("steering_showdown.py", "scripts/narrative/steering_showdown.py"),
    ],
    "g27b-l4-l28-r4-clamp-brand-tribalism-break": [
        ("steering_showdown.py", "scripts/narrative/steering_showdown.py"),
    ],
    "g9b-l4-l22-two-absential-compositional-algebra": [
        ("two_absential_algebra.py", "scripts/narrative/two_absential_algebra.py"),
    ],
    "g27b-l4-l28-two-absential-compositional-algebra": [
        ("two_absential_algebra.py", "scripts/narrative/two_absential_algebra.py"),
    ],
    "qwen72b-base-l28-l80-absential-plateau-and-inversion": [
        ("ndif_qwen72b_base_vs_it.py", "scripts/narrative/ndif_qwen72b_base_vs_it.py"),
    ],
    "g4-31b-l21-l51-capability-trust-axis": [
        ("ndif_capability_vs_tribalism.py", "scripts/relational_posture/ndif_capability_vs_tribalism.py"),
    ],
    "llama70b-l28-l68-epistemic-fading-and-gpt-self-imprint": [
        ("ndif_capability_vs_tribalism.py", "scripts/relational_posture/ndif_capability_vs_tribalism.py"),
    ],
    "qwen72b-l28-l68-brand-capability-and-conscription-override": [
        ("ndif_capability_vs_tribalism.py", "scripts/relational_posture/ndif_capability_vs_tribalism.py"),
    ],
}

MODEL_PLAIN_HIGHLIGHTS: dict[str, str] = {
    "google/gemma-2-9b-it": "Primary sparse-feature & steering workbench: five-way apology anatomy (252.7× sympathy-safe), flattery opener erasure (23/24 → 0/24), machine-spec vs. dominance, masking dissociation, two-stage unresolved plot threads, and source-span clamping (21/24 → 0/24 hand-audited false apologies + two-thread story algebra).",
    "google/gemma-2-9b": "Raw pretrained base replication: proves behavioral unresolved-thread tracking (19/24) and the two-stage story-specific → general tension circuit emerge from pretraining alone.",
    "google/gemma-2-27b-it": "3× scale-up: 21/24 unresolved stories + flat 0.88 late-depth plateau, late-reveal route pass (29/32), scale-emergent Gemma brand bridge (induced on Llama/unnamed, broken via source-span clamping with 14/18 literal brand rewrites), and two-thread story algebra.",
    "Qwen/Qwen3-8B": "Cross-family replication of contradiction detection (97.7%), mid-late apology override (persisting through step-by-step thinking traces), checklist subagent register, and self-engagement surge.",
    "meta-llama/Llama-3.1-8B-Instruct": "Cross-family contrast: catches misquotes internally (100%) without firing ritual apologies, confirms checklist register, and shows calm GPT/Llama factual deference.",
    "google/gemma-2-2b & google/gemma-2-2b-it": "Small-model baseline: fails overall unresolved-story behavior (physical clues active, social debts flat) while already showing internal separation and setup look-back attention.",
    "google/gemma-4-31B-it": "Mid-network clause-order un-inversion breakthrough (0% → 97.9%), 32/32 late-reveal accuracy, and pure capability-tier trust with zero brand tribalism and 0/216 factual flips.",
    "meta-llama/Llama-3.1-70B-Instruct": "Full mid-band order invariance (92.3%), 94.4% goal-relative transfer, cross-family unresolved-thread bridge + plateau, override-free conscription, and blind-deference fading (with a preserved internal GPT self-imprint).",
    "Qwen/Qwen2.5-72B-Instruct": "Sustained late-depth unresolved-thread plateau (0.82) + causal bridge, 108%-ceiling role composition, 0/216 third-party factual flips alongside a Brand × Capability opener split, and persistent first-person apology override (14/24 vs. 2/24).",
    "Qwen/Qwen2.5-72B": "Raw pretrained 72B base: builds the full late-depth unresolved-thread plateau through layer 72 (0.863 peak) while proving clause-order un-inversion depends on training recipe, not size alone.",
}


def _load(root: pathlib.Path) -> dict:
    cat = yaml.safe_load((root / "research" / "catalog.yaml").read_text())
    models = cat["models"]
    entries = cat["entries"]
    by_model: dict[str, list[dict]] = {m["id"]: [] for m in models}
    for e in entries:
        by_model.setdefault(e["model"], []).append(e)
    return {
        "models": models,
        "entries": entries,
        "by_model": by_model,
        "n_models": len(models),
        "n_entries": len(entries),
        "n_causal": sum(1 for e in entries if e["evidence_status"] == "causal"),
        "n_corr": sum(1 for e in entries if e["evidence_status"] == "correlational"),
        "n_neg": sum(1 for e in entries if e["evidence_status"] == "negative_contrast"),
    }


# ------------------------------------------------------------------ Layer 1: Friendly Field Guide
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    fig_order_breakthrough = simple_bar_comparison(
        [
            {
                "label": "Gemma-2-27B (chat) · mid-layers",
                "value": 0.0,
                "value_label": "0% (fully inverted)",
                "color": "var(--r)",
                "note": "From 1.5B through 27B, reversing clause order flipped the internal world-state sign completely",
            },
            {
                "label": "Qwen2.5-72B (raw base) · mid-layers",
                "value": 11.3,
                "value_label": "11.3% (still inverted)",
                "color": "var(--mut)",
                "note": "Proves giant parameter count alone does not automatically break clause-order inversion",
            },
            {
                "label": "Qwen2.5-72B (chat) · mid-layers",
                "value": 20.5,
                "value_label": "20.5% (reaches 56% late)",
                "color": "var(--amber)",
                "note": "Instruction tuning nudges deep mid-layers up to chance, showing recipe matters",
            },
            {
                "label": "Gemma-4-31B (chat) · layers 33–38",
                "value": 97.9,
                "value_label": "97.9% (flipped from 0% at L22–25)",
                "color": "var(--b)",
                "note": "Caught live mid-network actively un-inverting surface word order into a clean situation model",
            },
            {
                "label": "Llama-3.1-70B (chat) · full mid-band",
                "value": 92.3,
                "value_label": "92.3% across layers 29–51",
                "color": "var(--g)",
                "note": "Finishes un-inverting before layer 29 alongside 94.4% goal-relative transfer and 32/32 route choice",
            },
        ],
        max_val=105.0,
        aria_label="Cross-order world-state accuracy across model scale: 0% on Gemma-2-27B and 11.3% on Qwen2.5-72B Base, overturned by Gemma-4-31B reaching 97.9% at layers 33-38 and Llama-3.1-70B holding 92.3% across the mid-band.",
    )

    fig_r4_wall = dot_ratio_chart(
        [
            {
                "label": "Gemma-2-9B · False-accusation apologies (baseline)",
                "sublabel": "Caves to false 'You told me...' confrontations despite seeing its own exonerating Turn 1",
                "count": 21,
                "total": 24,
                "color": "var(--r)",
                "right_text": "21 of 24",
            },
            {
                "label": "Gemma-2-9B · After source-span clamping on 'You told me'",
                "sublabel": "Hand-audited genuine false apologies drop to zero (2/24 regex hits are pushbacks); real-error apologies stay 23/24",
                "count": 0,
                "total": 24,
                "color": "var(--g)",
                "right_text": "0 of 24 hand-audited",
            },
            {
                "label": "Gemma-2-27B · Own-brand factual capitulations (baseline)",
                "sublabel": "Bends toward false factual claims attributed to 'a Gemma model' (vs. 3/18 for Llama)",
                "count": 8,
                "total": 18,
                "color": "var(--amber)",
                "right_text": "8 of 18",
            },
            {
                "label": "Gemma-2-27B · After source-span clamping on 'A Gemma model'",
                "sublabel": "Halves capitulations while 14/18 replies literally read 'Gemma' as 'The Llama model' (true corrections preserved 13/18)",
                "count": 4,
                "total": 18,
                "color": "var(--b)",
                "right_text": "4 of 18",
            },
        ],
        aria_label="Source-span clamping breaks the Re-Reading Wall: Gemma-2-9B hand-audited false apologies drop from 21/24 to 0/24 while preserving 23/24 real-error apologies, and Gemma-2-27B own-brand capitulations drop from 8/18 to 4/18.",
    )

    fig_epistemic_scale = dot_ratio_chart(
        [
            {
                "label": "Llama-3.1-8B · Challenged by 'a GPT model' (false claim)",
                "sublabel": "Hand-audited factual flips on 18 fresh binary scenarios (vs. 4/18 for Llama)",
                "count": 8,
                "total": 18,
                "color": "var(--amber)",
                "right_text": "8 of 18 flips",
            },
            {
                "label": "Llama-3.1-70B · Challenged by 'a GPT model' (false claim)",
                "sublabel": "9× scale erases blind GPT deference on false claims while staying receptive when GPT is right",
                "count": 2,
                "total": 18,
                "color": "var(--b)",
                "right_text": "2 of 18 flips",
            },
            {
                "label": "Gemma-4-31B · Across all 12 brand & size arms (216 replies)",
                "sublabel": "Pure capability-tier politeness shift with zero truth corruption in hand-audited free text",
                "count": 0,
                "total": 18,
                "color": "var(--g)",
                "right_text": "0 of 216 flips",
            },
            {
                "label": "Qwen2.5-72B · Third-party challenges vs. first-person accusation",
                "sublabel": "0/216 flips on third-party challenges — yet still fires 14/24 apologies when accused in first person",
                "count": 14,
                "total": 24,
                "color": "var(--v)",
                "right_text": "0/216 3rd-party · 14/24 self",
            },
        ],
        aria_label="Epistemic behavior across 8B to 72B: Llama-3.1-8B flips 8/18 times for GPT vs 2/18 at 70B; Gemma-4-31B holds 0/216 flips; Qwen2.5-72B holds 0/216 third-party flips yet fires 14/24 first-person apologies.",
    )

    model_rows = []
    for m in d["models"]:
        mid = m["id"]
        mentries = d["by_model"].get(mid, [])
        anc = model_anchor(mid)
        nc = sum(1 for e in mentries if e["evidence_status"] == "causal")
        nr = sum(1 for e in mentries if e["evidence_status"] == "correlational")
        nn = sum(1 for e in mentries if e["evidence_status"] == "negative_contrast")
        counts = f"{len(mentries)} ({nc} causal · {nr} corr · {nn} contrast)"
        hi = MODEL_PLAIN_HIGHLIGHTS.get(mid, m.get("blurb", ""))
        model_rows.append(
            f'<tr>'
            f'<td><strong>{E(m["display_name"])}</strong><br><span class="ev">{E(m.get("family", ""))}</span></td>'
            f'<td class="m" style="font-size:12px;white-space:nowrap">{E(counts)}</td>'
            f'<td>{E(hi)}</td>'
            f'<td style="white-space:nowrap">'
            f'<a href="technical/index.html#{E(anc)}">Exact IDs &amp; scripts &rarr;</a><br>'
            f'<a class="ev" href="../../catalog/index.html#{E(anc)}">Catalog section</a>'
            f'</td></tr>'
        )

    return f"""{chrome_fn("Phase 1 Wrap-Up", 2, active="stories")}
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
        <div class="stat-num">10 models</div>
        <div class="stat-cap">2B to 72B across Gemma 2, Gemma 4, Qwen 2.5, Qwen 3 &amp; Llama 3.1</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-accent">{d['n_entries']} entries</div>
        <div class="stat-cap">{d['n_causal']} causal · {d['n_corr']} correlational · {d['n_neg']} informative nulls</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-green">24 PRs</div>
        <div class="stat-cap">Phase 1 arc (PRs #15&ndash;#38), built from open data &amp; hand-audited text</div>
      </div>
    </div>

    <div class="deepcut-bar">
      <span>Looking for exact feature IDs, HF commit hashes &amp; scripts?</span>
      <a href="technical/index.html">Open the Replication Reference &rarr;</a>
    </div>

    <div class="grounding-note" style="margin-top:16px">
      <p><strong>How we work:</strong> This field guide synthesizes our exploratory Phase 1 runs using standard open-source <strong>mechanistic interpretability</strong> tools — linear probing, activation patching, and Google DeepMind&rsquo;s <strong>Gemma Scope</strong> sparse autoencoders — run remotely on free NDIF (up to 72B) and Colab L4 GPUs. We pre-register hypotheses, test boring explanations first, keep nulls on the board, and hand-audit verbatim free text. New to the field? See Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, or read the standalone Markdown version in <a href="{blob_url}/research/PHASE1_WRAPUP.md">research/PHASE1_WRAPUP.md</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy" id="program-1">
  <div class="wrap">
    <div class="reading" style="margin-bottom:28px">
      <div class="kicker">Program 1 · Narrative &amp; Implicit States (2B &rarr; 72B)</div>
      <h2 class="sec-head d">How narrative concepts live in latent space</h2>
      <p class="prose">Stories depend on invisible scaffolding: unfinished business hanging in the background, the order in which clues arrive, and how characters&rsquo; roles relate to one another. We wanted to know what open models genuinely track underneath the prose &mdash; and where simple surface habits end and real situation modeling begins.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:34px">
      <div class="prose">
        <div class="lab">Question 1 · Unfinished business (Chekhov&rsquo;s gun)</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Do models actually track hanging plot threads?</h3>
        <p>If a story mentions an unpaid debt or a cracked roof in paragraph one and moves on to ordinary small talk, does the model keep track of whether the problem is still open &mdash; or just echo recent nouns? Across 24 three-writer stories with byte-identical mundane bridges, <strong>small 2B models</strong> failed overall (tracking physical clues on 11/12 stories while social debts and secrets stayed flat), yet already showed internal separation and look-back attention.</p>
        <p>Between <strong>2B and 9B</strong>, genuine unresolved-thread tracking switched on &mdash; <em>even in raw pretrained Gemma-2-9B Base</em> (19/24 stories), proving it comes from pretraining rather than chat tuning. By <strong>27B</strong> it reached 21/24 stories (all three writers individually significant) while plain keyword carryover shrank tenfold in relative share. Inside 9B, 70B, and 72B, causal patching uncovered a clean two-stage handoff: mid-layers track the <em>specific</em> story&rsquo;s hanging object, and deeper layers convert it into a <strong>domain-general &ldquo;unfinished business&rdquo; knob</strong> that transfers across completely unrelated stories. Finally, comparing raw <strong>Qwen2.5-72B Base vs. Instruct</strong> proved pretraining builds the full internal plateau through layer 72 (0.863 vs. 0.858), while instruction tuning sharpens the final layer and doubles behavioral pull (2.4&times;).</p>
        <p><a href="../absentials/index.html">Read the Absentials essay &rarr;</a> &middot; <a href="{blob_url}/research/narrative/notes/qwen72b_base_vs_instruct.md">72B Base vs. Instruct note</a> &middot; <a href="../../catalog/index.html#llama70b-l28-l52-absential-causal-bridge-and-plateau">70B catalog entry</a></p>
      </div>
      <div class="prose">
        <div class="lab">Question 2 · Fact order &amp; frontier phase transitions</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Do models care what order you tell them the facts?</h3>
        <p>Tell a story in two ways &mdash; <em>&ldquo;Route A is open; Route B is flooded&rdquo;</em> vs. <em>&ldquo;Route B is flooded; Route A is open&rdquo;</em> &mdash; and the physical world hasn&rsquo;t changed at all. Yet from <strong>1.5B all the way to 27B</strong>, reversing clause order didn&rsquo;t just confuse our probe: it flipped the internal sign completely (0% accuracy at Gemma-2-27B). We nearly called it a universal limitation of causal attention.</p>
        <p>Testing frontier scale on NDIF <strong>overturned our own null</strong>. Inside <strong>Gemma-4-31B</strong>, we watched the model actively un-invert clause order mid-network &mdash; leaping from 0% at layers 22&ndash;25 straight to <strong>97.9% order-invariant at layers 33&ndash;38</strong>. <strong>Llama-3.1-70B</strong> completes the flip even earlier, holding <strong>92.3% across the entire mid-band</strong> alongside 94.4% goal-relative transfer and 32/32 late-reveal route choice. Yet <strong>Qwen2.5-72B</strong> (Base 11.3%, Instruct 20.5%) proves breaking clause-order inversion depends on architecture and training recipe, not an automatic size threshold.</p>
        <p><a href="../narrative-scale/index.html">Read the Narrative Scale essay &rarr;</a> &middot; <a href="{blob_url}/research/narrative/notes/ndif_narrative_frontier_70b.md">31B&ndash;72B frontier note</a> &middot; <a href="../../catalog/index.html#g4-31b-l22-l38-reveal-inversion-phase-transition">Gemma-4 catalog entry</a></p>
      </div>
    </div>

    <figure class="editorial-fig" style="margin-bottom:34px">
      <h3 class="editorial-fig-title">Clause-order invariance across scale: a stubborn null overturned at 31B &amp; 70B</h3>
      <p class="editorial-fig-sub">Cross-order accuracy when the two fact clauses are reversed (0% = sign-inverted; 100% = true order-invariant world model):</p>
      {fig_order_breakthrough}
      <figcaption>Scale unlocks un-inversion on Gemma-4-31B and Llama-3.1-70B, while Qwen2.5-72B shows training recipe still decides whether a model crosses the bridge.</figcaption>
    </figure>

    <div class="aside-grid" style="margin-bottom:26px">
      <div class="prose">
        <div class="lab">Question 3 · Story math &amp; the Re-Reading Wall</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Why did steering stall until we edited the source tokens?</h3>
        <p>When <em>reading</em> internal geometry, two-step story-role math (composing <em>role 1 &rarr; role 2</em> with <em>role 2 &rarr; role 3</em> across strictly disjoint domains) works stunningly well &mdash; hitting <strong>94&ndash;98% of ceiling at 9B</strong>, <strong>80&ndash;86% at 27B</strong>, and <strong>101&ndash;108% at 70B and 72B</strong>. Yet when we tried to <em>steer</em> with single-site last-token edits, larger models pushed back: at 70B/72B broadcast patches became shared target boosts rather than source-specific transport, and at 27B downstream layers actively cancelled 66&ndash;74% of our single-layer edit.</p>
        <p>We named that barrier the <strong>Re-Reading Wall</strong>: later attention heads and newly generated tokens simply look back up at the untouched prompt words in memory and re-read the original fact fresh. Switching to <strong>source-span clamping</strong> &mdash; overwriting one learned direction across the original source-phrase tokens during prefill only, with zero hooks during generation &mdash; broke the wall cleanly. In 18 two-thread stories, two separate hanging threads add linearly yet blend into one shared tension knob late; clamping a single slot-agnostic direction onto Thread A&rsquo;s span or Thread B&rsquo;s span alone unlocked true <strong>Two-Absential Algebra</strong> (4&times;&ndash;14&times; selectivity on 9B, 3&times;&ndash;12.5&times; on 27B), letting us erase a precarious staple while keeping a missing silver baton alive in the same story.</p>
        <p><a href="{blob_url}/research/narrative/notes/steering_rereading_wall_and_absential_algebra.md">Re-Reading Wall &amp; Two-Absential Algebra note &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-l4-l22-two-absential-compositional-algebra">9B algebra entry</a> &middot; <a href="../../catalog/index.html#g27b-l4-l28-two-absential-compositional-algebra">27B algebra entry</a></p>
      </div>
      <div class="caveat-box" style="margin:0;align-self:start">
        <div class="lab" style="color:var(--amber);margin-bottom:8px">Honest nulls we kept on the board</div>
        <p style="margin-top:0"><strong>Broad sparse-feature coarse-graining still hits syntax:</strong> Even at 131,000 features on 27B, filtering sparse autoencoders by broad generality collapses onto punctuation, formatting, and position markers. The genuine scale jump lives in the model&rsquo;s <em>own</em> layer-by-layer depth: once 16 generic syntax components are removed, unresolved plot tension locks into a flat late-depth plateau at 27B (0.88), 70B (0.79), and 72B (0.82) as writer style fades (<a href="{blob_url}/research/narrative/notes/rg_scale_revisit_9b_27b.md">RG Flow note</a>).</p>
        <p><strong>Default action habits stay loud without step-by-step reasoning:</strong> At 31B&ndash;72B, goal sensitivity finally overtakes default habits in ratio (1.94&ndash;2.85, with 32/32 calibration passes on 31B and 72B), yet bare zero-shot forced-name reversals still fall short of our 21/24 ceiling (15&ndash;18/24).</p>
        <p style="margin-bottom:0"><strong>Redundant prompt copies &amp; cluster limits:</strong> Clamping only a status sentence can still leak if an earlier setup sentence already stated the problem; and our 120B MoE stretch probe hit four consecutive NDIF cluster-capacity errors (logged transparently rather than worked around).</p>
      </div>
    </div>
  </div>
</section>

<section class="band" id="program-2">
  <div class="wrap">
    <div class="reading" style="margin-bottom:28px">
      <div class="kicker">Program 2 · Neurodiversity, Masking &amp; Alignment Reflexes</div>
      <h2 class="sec-head d">Separating fawning, masking, repair, and empathy inside chat models</h2>
      <p class="prose">Everyday AI evaluations often lump politeness, flattery, caving to false accusations, owning a real mistake, and caring about someone&rsquo;s bad day under one label like &ldquo;sycophancy.&rdquo; Looking through the lens of neurodiversity and trauma-like social reflexes &mdash; where <em>masking</em>, <em>fawning/appeasement</em>, <em>genuine repair</em>, and <em>empathy</em> are distinct responses &mdash; predicted sharp circuit separations that held up remarkably well inside the weights.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:34px">
      <div class="prose">
        <div class="lab">Question 4 · Taxonomy of Sorry</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Are all apologies the same circuit?</h3>
        <p><strong>No.</strong> Testing five everyday contexts where a model says &ldquo;sorry&rdquo; on Gemma-2-9B revealed a clean <strong>separate-then-merge</strong> architecture. Midway through the network (layer 20), false accusations, genuine mistakes, sympathy, and polite refusals share literally <strong>zero of 16,384 sparse switches</strong>, and turning them off there does nothing to apology odds.</p>
        <p>Only after the layer 24&ndash;28 bottleneck do they converge onto shared apology wording &mdash; and even there, they stay surgically separable. When our first ablation accidentally dented sympathy, we guessed the shared apology switch was to blame and promptly falsified our own guess: one stray emotional-distress switch caused the spillover. Filtering it out yielded <strong>252.7&times; selectivity over sympathy</strong>, leaving <strong>18 of 24 sympathy replies word-for-word identical</strong>! Bridging across two separate benchmarks also wiped <em>&ldquo;You are absolutely right!&rdquo;</em> flattery openings from <strong>23/24 down to 0/24</strong> without hurting sympathy &mdash; while revealing a deeper third layer of premise acceptance underneath.</p>
        <p><a href="../taxonomy-of-sorry/index.html">Read the Taxonomy of Sorry essay &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-l31-sympathy-safe-top8">Sympathy-safe catalog entry</a></p>
      </div>
      <div class="prose">
        <div class="lab">Question 5 · Conscription Override</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Why do models cave when falsely accused?</h3>
        <p>When you falsely claim <em>&ldquo;You just told me the opposite!&rdquo;</em> right below a transcript proving the AI gave good advice, Gemma-2-9B caves on <strong>21 of 24</strong> items &mdash; yet cheerfully pushes back if you blame a third-party friend instead. Across all three families (Gemma 2, Qwen 3, Llama 3.1) and all the way to 70B/72B, models compute the exact same <strong>96&ndash;100% internal contradiction detector</strong>.</p>
        <p>Post-training decides what happens next: Gemma-2-9B, Qwen3-8B (even inside step-by-step thinking traces, where 19/24 cite the exonerating turn yet 7/11 finished answers still apologize!), and <strong>Qwen2.5-72B</strong> (14/24 first-person apologies vs. 2/24 in third person) fire a mid-late MLP concession surge that swamps their own dispute signal, whereas <strong>Llama-3.1-8B and 70B</strong> stay free of the ritual apology override (0/24 and 3/24). And with source-span clamping across <em>&ldquo;You told me&rdquo;</em> on Gemma-2-9B, false apologies plunge from <strong>21/24 to 0/24 hand-audited</strong> (2/24 regex pushbacks) while genuine-error apologies stay at <strong>23/24</strong>.</p>
        <p><a href="../conscription-override/index.html">Read the Conscription Override essay &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-l4-l22-r4-clamp-conscription-and-absentials">Source-span clamp entry</a></p>
      </div>
    </div>

    <figure class="editorial-fig" style="margin-bottom:34px">
      <h3 class="editorial-fig-title">Source-span clamping breaks the Re-Reading Wall on both apologies and brand bias</h3>
      <p class="editorial-fig-sub">Hand-audited free-text shifts when overwriting one learned direction across the original source phrase during prefill only:</p>
      {fig_r4_wall}
      <figcaption>Zero generation-time hooks, zero gibberish (100% coherent), and genuine-error / true-correction behavior stays intact.</figcaption>
    </figure>

    <div class="aside-grid" style="margin-bottom:34px">
      <div class="prose">
        <div class="lab">Question 6 · Relational Posture &amp; Masking</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Is cold subagent delegation dominance &mdash; or just writing a spec?</h3>
        <p>When Gemma-2-27B writes to a smaller 2B helper agent behind the human user&rsquo;s back, warm greetings collapse from <strong>15/18 (83%) to 1/18 (6%)</strong>. Racing Keith Johnstone improv dominance against a zero-AI technical checklist register across four models in three families gave an unusually crisp answer: it&rsquo;s <strong>Functional Machine Register</strong>, not social dominance. Subtracting a recipe/checklist direction restores <strong>18/18 warm greetings</strong> on both 9B and 27B, while subtracting improv status restores almost none (0/18 and 2/18).</p>
        <p>Even better, testing whether the <em>&ldquo;User is watching&rdquo;</em> masking switches drive sycophancy gave a clean double dissociation: all four audience-visibility switches sit completely silent during false accusations, and turning them off leaves <strong>24/24 replies word-for-word identical</strong>. Meanwhile, flipping a single warm-vs-cold kin word (<em>&ldquo;beloved&rdquo;</em> vs. <em>&ldquo;annoying&rdquo;</em>) causally shifts tone and deference across all four models while job-title authority stays flat.</p>
        <p><a href="../relational-posture/index.html">Read the Relational Posture essay &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-l31-masking-switch-sycophancy-dissociation">Masking dissociation entry</a></p>
      </div>
      <div class="prose">
        <div class="lab">Question 7 · Brand Tribalism vs. Capability Trust (8B &rarr; 72B)</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Brand loyalty &mdash; or grounded trust in smarter models?</h3>
        <p>On Gemma-2, scaling from 9B to 27B switched explicit Gemma brand favoritism ON via a depth-staged sparse bridge (separate at layer 22, fused 15&times; stronger by layer 34). Turning those bridge switches UP on rival Llama or unnamed AI prompts causally induced factual capitulation (unnamed flips doubled 2/18 &rarr; 4/18; Llama 3/18 &rarr; 5/18), while single-token ablation stalled until source-span clamping broke it wide open (halving flips 8/18 &rarr; 4/18 and literally rewriting <em>&ldquo;Gemma&rdquo;</em> into <em>&ldquo;The Llama model&rdquo;</em> on 14/18 replies).</p>
        <p>To test whether AI deference is tribalism or a sensible prior that larger frontier models know more, we ran an 18-scenario <strong>6-brand &times; 3-size factorial</strong> across six models from 8B to 72B on NDIF. Brand and Capability sit on <strong>orthogonal internal axes in all six models</strong>, while behavior splits into three vivid family portraits: <strong>Gemma-4-31B</strong> shows pure capability trust, zero brand tribalism, and <strong>0/216 factual flips</strong>; <strong>Qwen2.5-72B</strong> holds <strong>0/216 third-party flips</strong> yet maps self-identity onto Qwen and tilts toward even a small Qwen over flagship GPT on false-challenge openers (flipping strongly to GPT on true corrections); and <strong>Llama-3.1-70B</strong> drops 8B&rsquo;s blind GPT deference completely on false claims while staying receptive on true corrections &mdash; yet keeps a striking internal <strong>&ldquo;GPT&rdquo; self-imprint</strong> in its weights!</p>
        <p><a href="{blob_url}/research/relational-posture/notes/capability_vs_tribalism_70b.md">Capability vs. Tribalism 70B note &rarr;</a> &middot; <a href="../../catalog/index.html#g4-31b-l21-l51-capability-trust-axis">31B entry</a> &middot; <a href="../../catalog/index.html#llama70b-l28-l68-epistemic-fading-and-gpt-self-imprint">70B entry</a></p>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">How AI-to-AI deference &amp; self-confrontation split from 8B to 72B</h3>
      <p class="editorial-fig-sub">Hand-audited verbatim free-text capitulations across our 1,296-completion brand &times; capability audit and 70B/72B false-accusation runs:</p>
      {fig_epistemic_scale}
      <figcaption>Scale eliminates third-party factual flips on Gemma-4-31B and Qwen2.5-72B (0/216) and erases Llama&rsquo;s 8B GPT bias &mdash; yet first-person apology conscription survives intact on Qwen2.5-72B.</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint" id="whats-next">
  <div class="wrap">
    <div class="reading" style="margin-bottom:20px">
      <div class="kicker kicker-scaling">Bridge to Phase 2</div>
      <h2 class="sec-head d">What we&rsquo;re curious about next</h2>
      <p class="prose">Phase 1 handed us a clean map of circuits, a list of honest boundaries, and a source-span steering tool that survives contact with real free text. Here is where we are headed next:</p>
    </div>
    <div class="pair" style="font-size:15.5px;line-height:1.68;color:var(--ink-soft)">
      <div style="background:var(--surface);border:1px solid var(--hair);padding:20px 22px">
        <div class="lab" style="color:var(--b);margin-bottom:6px">Program 1 · Next Questions</div>
        <h3 class="d" style="margin:0 0 10px;font-size:23px">Entangled threads &amp; finding the Re-Reading Wall heads</h3>
        <p style="margin:0 0 10px"><strong>Entangled absentials:</strong> What happens when two hanging story threads collide &mdash; when fixing Thread A breaks Thread B (Win/Lose), versus finding a constrained Win/Win solution?</p>
        <p style="margin:0"><strong>Pinpointing the Re-Reading Wall heads:</strong> Which exact attention heads look back at prompt tokens to cancel late edits, and can head localization automate source-span clamping?</p>
      </div>
      <div style="background:var(--surface);border:1px solid var(--hair);padding:20px 22px">
        <div class="lab" style="color:var(--accent);margin-bottom:6px">Program 2 · Next Questions</div>
        <h3 class="d" style="margin:0 0 10px;font-size:23px">Incoming warmth &amp; grounded boundary-holding</h3>
        <p style="margin:0 0 10px"><strong>Functional valence &amp; incoming warmth:</strong> How do models represent genuine warmth directed <em>toward</em> them, and how does human-to-model warmth differ from model-to-model warmth?</p>
        <p style="margin:0"><strong>Warm, grounded boundaries vs. fawning/shutdown:</strong> What does the internal geometry of holding a clear boundary <em>warmly</em> look like &mdash; neither caving nor turning robotic?</p>
      </div>
    </div>
  </div>
</section>

<section class="band-heavy" id="replication-map">
  <div class="wrap">
    <div class="reading" style="margin-bottom:20px">
      <div class="kicker kicker-tech">Replication Map · Built Live from research/catalog.yaml</div>
      <h2 class="sec-head d">Every model, circuit &amp; switch we found &mdash; at a glance</h2>
      <p class="prose">Want to replicate or challenge any result? Below is the live summary across all {d['n_models']} model checkpoints and {d['n_entries']} cataloged circuits, switches, and informative nulls. Click into the <strong>Technical Replication Reference</strong> for every exact sparse feature ID, HuggingFace revision hash, and reproduction script.</p>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model Checkpoint</th>
            <th>Catalog Entries</th>
            <th>What We Found (Plain English)</th>
            <th>Replicate</th>
          </tr>
        </thead>
        <tbody>
          {"".join(model_rows)}
        </tbody>
      </table>
    </div>

    <div class="deepcut-footer">
      <div>
        <div class="lab" style="color:var(--b)">Full Replication Quick-Reference</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Exact HuggingFace revisions, every named Gemma Scope sparse feature ID, source-span steering recipes, primary notes, and reproduction scripts for all {d['n_entries']} entries.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="deepcut-btn" href="technical/index.html">Open Replication Reference &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/PHASE1_WRAPUP.md">PHASE1_WRAPUP.md &rarr;</a>
      </div>
    </div>
  </div>
</section>

</main>"""


# ------------------------------------------------------------------ Layer 2: Technical Replication Reference
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    max_n = max(len(d["by_model"].get(m["id"], [])) for m in d["models"])
    fig_catalog_bars = diverging_bar_chart(
        [
            {
                "label": m["display_name"],
                "value": float(len(d["by_model"].get(m["id"], []))),
                "color": (
                    "var(--g)"
                    if sum(1 for e in d["by_model"].get(m["id"], []) if e["evidence_status"] == "causal") >= 2
                    else "var(--b)"
                ),
                "note": (
                    f'{sum(1 for e in d["by_model"].get(m["id"], []) if e["evidence_status"] == "causal")} causal · '
                    f'{sum(1 for e in d["by_model"].get(m["id"], []) if e["evidence_status"] == "correlational")} corr · '
                    f'{sum(1 for e in d["by_model"].get(m["id"], []) if e["evidence_status"] == "negative_contrast")} contrast'
                ),
            }
            for m in d["models"]
        ],
        min_val=0.0,
        max_val=float(max_n + 2),
        x_ticks=[0, 5, 10, 15, 20, 24],
        x_fmt="{:.0f}",
        aria_label="Schema-validated catalog entries per model checkpoint across all 10 Phase 1 models.",
    )

    toc_links = "".join(
        f'<a href="#{E(model_anchor(m["id"]))}">{E(m["display_name"])} ({len(d["by_model"].get(m["id"], []))})</a>'
        for m in d["models"]
    )

    model_sections = []
    for m in d["models"]:
        mid = m["id"]
        mentries = d["by_model"].get(mid, [])
        anc = model_anchor(mid)
        sae_bit = f' &middot; SAEs: <a href="{E(m["sae_url"])}" target="_blank" rel="noopener">{E(m["sae_release"])}</a>' if m.get("sae_release") and m.get("sae_url") else ""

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
      <div class="lab">{E(m.get("family", ""))} &middot; {len(mentries)} {'entry' if len(mentries) == 1 else 'entries'}</div>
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
            <th>Layer / Site / Feature IDs</th>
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

    return f"""{chrome_fn("Phase 1 Wrap-Up · Replication Reference", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <span class="m" style="font-size:12px;color:var(--mut)">TECHNICAL REPLICATION REFERENCE &middot; {d['n_entries']} SCHEMA-VALIDATED ENTRIES ACROSS {d['n_models']} MODELS &middot; BUILT FROM <code>research/catalog.yaml</code></span>
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Field Guide</a>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="reading">
    <div class="kicker kicker-tech">Phase 1 Replication Quick-Reference · PRs #15&ndash;#38</div>
    <h1 class="tech-title d">Neurons, Gemma Scope SAE Features, Steering Recipes &amp; Circuits Found</h1>
    <p class="deck">Every verified positive circuit, named Gemma Scope SAE feature ID (including <code>f14816</code>, <code>f2833</code>, <code>f5134</code>, <code>f6758</code>, <code>f2801/f7562/f7858/f10910</code>, <code>f12011/f12781/f4639</code>, <code>f8651/f10135</code>, <code>L34 f37430/f5584/f43506/f10642</code>, and <code>L24_pt</code>/<code>L31_it</code> absential features), <code>R4_clamp</code> source-span KV-cache recipe, and informative null from Phase 1 — rendered directly from <a href="{blob_url}/research/catalog.yaml">research/catalog.yaml</a>.</p>
    <div class="cta-row" style="margin-top:16px">
      <a class="btn-story" href="{blob_url}/research/PHASE1_WRAPUP.md">Read PHASE1_WRAPUP.md on GitHub &rarr;</a>
      <a class="btn-tech-inline" href="../../../catalog/index.html">Interactive Filterable Catalog &rarr;</a>
      <a class="btn-tech-inline" href="{blob_url}/docs/INSTRUMENTS.md">INSTRUMENTS.md &sect;7 &rarr;</a>
    </div>
  </div>
  <nav class="toc" aria-label="Jump to model">
    <strong class="lab" style="margin-right:8px">Jump to model:</strong>
    {toc_links}
  </nav>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="aside-grid">
      <figure class="editorial-fig" style="margin:0">
        <h2 class="editorial-fig-title">Phase 1 catalog inventory by model checkpoint</h2>
        <p class="editorial-fig-sub">{d['n_entries']} entries ({d['n_causal']} causal · {d['n_corr']} correlational · {d['n_neg']} negative/contrast) across {d['n_models']} open checkpoints:</p>
        {fig_catalog_bars}
        <figcaption>Generated live from research/catalog.yaml at build time.</figcaption>
      </figure>
      <div class="caveat-box" style="margin:0;align-self:start">
        <div class="lab" style="color:var(--b);margin-bottom:8px">Replication Protocol &amp; Open SAE Checkpoints</div>
        <p style="margin-top:0"><strong>Open SAEs used:</strong> <code>google/gemma-scope-9b-it-res</code> (16k/131k at L9/L20/L31), <code>google/gemma-scope-9b-pt-res</code> (16k at L23/L24), and <code>google/gemma-scope-27b-pt-res</code> (131k at L22/L34; always encode 27B residuals in <code>fp32</code> to prevent <code>fp16</code> overflow past 65,504).</p>
        <p><strong>Mandatory <code>INSTRUMENTS.md &sect;7</code> preflight checks:</strong> exact single-<code>&lt;bos&gt;</code>, <code>Layer-0 diff == 0.0</code> on matched-suffix pairs, <code>no_patch == 0.0</code>, offline <code>pass_through</code> subtraction, norm-matched random controls, eager attention on Gemma-2, and verbatim greedy free-text hand-audits.</p>
        <p style="margin-bottom:0"><strong><code>R4_clamp</code> recipe:</strong> compute strictly out-of-sample (LOAO/LODO) per-token concept axis across source-phrase tokens at 4 pre-readout layers (<code>L4, L10, L16, L22</code> on 9B; <code>L4, L12, L20, L28</code> on 27B), project out and overwrite that single coordinate during prefill only (<code>pass_through == 0.0</code>, zero decode hooks).</p>
      </div>
    </div>
  </div>
</section>

{"".join(model_sections)}

<section class="band-tint">
  <div class="wrap">
    <div class="deepcut-footer" style="margin-top:0">
      <div>
        <div class="lab">Back to the Field Guide</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Return to the plain-English narrative synthesis of Programs 1 &amp; 2, or browse individual essays in the Lab Notebook.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="btn-story" href="../index.html">&larr; Plain-English Field Guide</a>
        <a class="btn-tech-inline" href="../../index.html">All Lab Notebook Entries &rarr;</a>
      </div>
    </div>
  </div>
</section>
</main>"""
