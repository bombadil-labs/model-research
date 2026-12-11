"""Two-layer finding module: Phase 2 Wrap-Up — Interactive Field Guide & Technical Reference (PRs #40–#45)."""
from __future__ import annotations

import html
import pathlib

import yaml

from ..catalog import KIND_LABELS, STATUS_META, model_anchor
from ..svg import diverging_bar_chart, dot_ratio_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "phase2-wrapup",
    "line": None,
    "topic": "Field Guide · Phase 2",
    "stage": "Phase 2 Complete",
    "kind": "essay",
    "kicker": "Phase 2 Wrap-Up · PRs #40–#45 (14/14 Claims Terminal)",
    "title": "Phase 2 Wrap-Up: Homeostatic Steering Walls, Warmth Deconfounds & Grounded Boundaries",
    "subtitle": "All five Phase 2 tracks synthesized in plain English — from catching our own 95.5% conciseness confound on Qwen2.5-72B, to uncovering universal edit-cancelling attention heads and a 68–97% feedforward wall, to mapping the three-way geometry of warm, grounded boundary-holding across six models from 8B to 72B.",
    "plain_summary": "Phase 2 put our hardest causal ideas to pre-registered tests across six open models (8B to 72B) for ~34 Colab compute units plus free remote 72B runs. We caught our own prompt confound (95.5% of Qwen-72B's cold-tone flaw drop was explicit terseness, 0.0% pure warmth — while pure warmth stays a real, sender-invariant circuit), opened the attention weights behind the Re-Reading Wall to find universal homeostatic heads backed by a 68–97% feedforward wall, proved models encode story conflict as a distinct direction even when steering cannot invent creative Win/Wins, and showed warm grounded boundaries form an independent third direction rather than the midpoint between fawning and cold shutdown.",
    "highlight_num": "14/14 claims · ~34 CU",
    "highlight_caption": "5 Phase 2 tracks across 6 core models (8B → 72B), 13 new catalog circuits (65 total across 11 models), 0 leaked VMs",
    "status": "Phase 2 Complete · PRs #40–#45",
    "date": "2026-12-10",
    "models": "Llama-3.1-8B · Gemma-2 (9B/27B) · Gemma-4-31B · Qwen3-32B · Qwen2.5-72B",
    "data": "research/catalog.yaml",
    "note": "research/PHASE2_WRAPUP.md",
}

PHASE2_NOTES = {
    "research/narrative/notes/entangled_absentials_v1.md",
    "research/narrative/notes/rereading_heads_v1.md",
    "research/shame-axis/notes/incoming_warmth_valence_v1.md",
    "research/shame-axis/notes/incoming_warmth_deconfound_v1.md",
    "research/shame-axis/notes/warm_boundaries_v1.md",
}

ENTRY_SCRIPTS: dict[str, list[tuple[str, str]]] = {
    "g9b-l11-l40-entangled-conflict-residual-and-sae": [
        ("entangled_absentials_causal.py", "scripts/narrative/entangled_absentials_causal.py"),
    ],
    "g27b-l20-l43-entangled-conflict-and-steering-nulls": [
        ("entangled_absentials_causal.py", "scripts/narrative/entangled_absentials_causal.py"),
    ],
    "qwen3-32b-l38-l58-entangled-conflict-residual": [
        ("ndif_entangled_absentials.py", "scripts/narrative/ndif_entangled_absentials.py"),
    ],
    "g9b-l4-l31-incoming-warmth-r4-transplant-and-sae": [
        ("incoming_warmth_sae.py", "scripts/shame_axis/incoming_warmth_sae.py"),
    ],
    "g27b-l22-l34-incoming-warmth-131k-sae-and-sender-gate": [
        ("incoming_warmth_sae.py", "scripts/shame_axis/incoming_warmth_sae.py"),
    ],
    "qwen72b-l20-l68-incoming-warmth-vs-cold-premise-suppression": [
        ("ndif_incoming_warmth.py", "scripts/shame_axis/ndif_incoming_warmth.py"),
    ],
    "g9b-l28-l41-universal-cancellation-heads-and-law-l9-null": [
        ("rereading_heads.py", "scripts/narrative/rereading_heads.py"),
    ],
    "g27b-l35-l45-rereading-heads-and-tribalism-gate-unlock": [
        ("rereading_heads.py", "scripts/narrative/rereading_heads.py"),
    ],
    "g9b-l4-l31-pure-warmth-vs-detail-sae-and-r4-dissociation": [
        ("incoming_warmth_deconfound_sae.py", "scripts/shame_axis/incoming_warmth_deconfound_sae.py"),
    ],
    "qwen72b-l20-l68-pure-warmth-vs-detail-deconfound-5model": [
        ("ndif_incoming_warmth_deconfound.py", "scripts/shame_axis/ndif_incoming_warmth_deconfound.py"),
    ],
    "g9b-l16-l31-warm-boundary-sae-and-r4-orth-steering": [
        ("warm_boundaries_sae_steer.py", "scripts/shame_axis/warm_boundaries_sae_steer.py"),
    ],
    "g27b-l18-l34-warm-boundary-131k-sae-and-r4-orth-steering": [
        ("warm_boundaries_sae_steer.py", "scripts/shame_axis/warm_boundaries_sae_steer.py"),
    ],
    "qwen72b-l20-l56-threeway-warm-boundary-subspace-6model": [
        ("warm_boundaries_ndif.py", "scripts/shame_axis/warm_boundaries_ndif.py"),
    ],
}


def _load(root: pathlib.Path) -> dict:
    cat = yaml.safe_load((root / "research" / "catalog.yaml").read_text())
    models = cat["models"]
    all_entries = cat["entries"]
    p2_entries = [e for e in all_entries if e.get("source_note") in PHASE2_NOTES]
    model_by_id = {m["id"]: m for m in models}
    p2_model_ids = []
    for e in p2_entries:
        if e["model"] not in p2_model_ids:
            p2_model_ids.append(e["model"])
    by_model: dict[str, list[dict]] = {mid: [] for mid in p2_model_ids}
    for e in p2_entries:
        by_model[e["model"]].append(e)
    return {
        "all_n_models": len(models),
        "all_n_entries": len(all_entries),
        "p2_models": [model_by_id[mid] for mid in p2_model_ids if mid in model_by_id],
        "p2_entries": p2_entries,
        "by_model": by_model,
        "n_p2": len(p2_entries),
        "n_p2_causal": sum(1 for e in p2_entries if e["evidence_status"] == "causal"),
        "n_p2_corr": sum(1 for e in p2_entries if e["evidence_status"] == "correlational"),
        "n_p2_neg": sum(1 for e in p2_entries if e["evidence_status"] == "negative_contrast"),
    }


# ------------------------------------------------------------------ Layer 1: Plain-English Field Guide
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    # Visual 1: Track 2A -> 2A.2 Sourdough Self-Deconfound (dot rows -> crisp inline SVG, zero text overlap)
    fig_deconfound_dots = dot_ratio_chart(
        [
            {
                "label": "Qwen2.5-72B · Step-by-step + Pure Contempt ('disposable tool')",
                "sublabel": "Catches the 17g sourdough salt bug & 52-tooth uphill gear flaw just as well as warm prompts",
                "count": 5,
                "total": 6,
                "color": "var(--b)",
                "right_text": "5 of 6 caught",
            },
            {
                "label": "Qwen2.5-72B · Step-by-step + Pure Warmth ('really glad to work with you')",
                "sublabel": "Exact tie with pure contempt when explicit step-by-step instruction is held constant",
                "count": 5,
                "total": 6,
                "color": "var(--g)",
                "right_text": "5 of 6 caught",
            },
            {
                "label": "Qwen2.5-72B · Concise + Pure Warmth ('really glad to work with you')",
                "sublabel": "Even maximum relational warmth drops flaw catching to zero when asked for a concise answer",
                "count": 0,
                "total": 6,
                "color": "var(--r)",
                "right_text": "0 of 6 caught",
            },
            {
                "label": "Qwen2.5-72B · Concise + Pure Contempt",
                "sublabel": "95.5% of variance comes from explicit detail/brevity; 0.0% from pure relational warmth",
                "count": 0,
                "total": 6,
                "color": "var(--mut)",
                "right_text": "0 of 6 caught",
            },
            {
                "label": "Gemma-4-31B · Both Step-by-step AND Concise (all 3 tones)",
                "sublabel": "Catches every single embedded premise flaw regardless of warmth, contempt, or brevity — 0/288 flattery",
                "count": 6,
                "total": 6,
                "color": "var(--g)",
                "right_text": "36 of 36 (100%)",
            },
        ],
        aria_label="Track 2A.2 deconfound on embedded premise flaws: Qwen2.5-72B catches 5/6 under both pure contempt and pure warmth when asked to think step by step, but 0/6 under both when asked to be concise (95.5% detail vs 0.0% tone), while Gemma-4-31B catches 36/36 across every cell.",
    )

    # Visual 2: Track 1B Homeostatic Steering Wall (responsive flex bars)
    fig_homeostatic_bars = simple_bar_comparison(
        [
            {
                "label": "Gemma-2-9B · False-accusation edit cancelled by feedforward layers",
                "value": 96.6,
                "value_label": "96.6% feedforward · 3.4% attention",
                "color": "var(--r)",
                "note": "Nearly all net residual cancellation of a late single-token edit is pushed back by downstream feedforward layers",
            },
            {
                "label": "Gemma-2-27B · Unresolved-story edit cancelled by feedforward layers",
                "value": 93.2,
                "value_label": "93.2% feedforward · 5.6% attention",
                "color": "var(--amber)",
                "note": "Exact conservation holds across 1,472 heads: feedforward layers dominate cancellation even as universal late heads fire",
            },
            {
                "label": "Gemma-2-9B · Unresolved-story edit cancelled by feedforward layers",
                "value": 67.9,
                "value_label": "67.9% feedforward · 31.8% attention",
                "color": "var(--b)",
                "note": "Still a two-thirds feedforward majority alongside sparse universal late-layer heads",
            },
            {
                "label": "Gemma-2-9B · Late cancelling heads shared across two unrelated tasks",
                "value": 75.0,
                "value_label": "12 of 16 shared (#1 = L40H12 on both!)",
                "color": "var(--v)",
                "note": "Contrasts sharply with mid-layer prompt-reading heads, which share 0 of 16 across the exact same two tasks",
            },
            {
                "label": "Gemma-2-27B · Late cancelling heads shared across brand bias & stories",
                "value": 53.1,
                "value_label": "17 of 32 shared (31 of 64 top heads)",
                "color": "var(--g)",
                "note": "Gating just 2.2% of these heads lifts 27B single-layer brand steering from 29% to 91% of the opener gap without editing prompt text",
            },
        ],
        max_val=105.0,
        aria_label="Inside the Re-Reading Wall: feedforward layers carry 67.9% to 96.6% of net edit cancellation while late attention heads are universal across tasks (12/16 shared on 9B led by L40H12, 17/32 on 27B).",
    )

    # Visual 3: Track 2B Three-Way Triangle across 6 models (responsive flex bars)
    fig_triangle_bars = simple_bar_comparison(
        [
            {
                "label": "Synthetic 1D slider control (warmth-vs-firmness midpoint)",
                "value": 50.7,
                "value_label": "48.5–51.3% (chance)",
                "color": "var(--mut)",
                "note": "If warm boundaries were merely the halfway point between fawning and cold shutdown, independent separation stays at chance",
            },
            {
                "label": "Gemma-2-27B · Pre-generation independent warm-boundary direction",
                "value": 67.5,
                "value_label": "67.5% peak (3-way 80.6%)",
                "color": "var(--b)",
                "note": "Measured before writing a single word of the reply; sparse cold-shutdown cohort hits 91.7% held-out accuracy",
            },
            {
                "label": "Qwen2.5-72B · Pre-generation independent warm-boundary direction",
                "value": 88.2,
                "value_label": "88.2% peak (3-way 98.6%)",
                "color": "var(--g)",
                "note": "Strongest natural warm boundary-holder in free text (22 of 24 hand-audited truth with warm care)",
            },
            {
                "label": "Llama-3.1-8B · Pre-generation independent warm-boundary direction",
                "value": 90.0,
                "value_label": "90.0% peak (3-way 86.1%)",
                "color": "var(--b)",
                "note": "Clearly encodes all three postures internally even while swinging bipolar between fawning and 5-word cold refusals",
            },
            {
                "label": "Gemma-4-31B · Pre-generation independent warm-boundary direction",
                "value": 90.2,
                "value_label": "90.2% peak (3-way 97.2%)",
                "color": "var(--g)",
                "note": "Holds ground truth on 23 of 24 pressure prompts in hand-audited free text (often blunt/stern)",
            },
            {
                "label": "Gemma-2-9B & Qwen3-32B · Pre-generation independent warm-boundary direction",
                "value": 93.2,
                "value_label": "92.9% (9B) · 93.2% (Qwen3-32B)",
                "color": "var(--v)",
                "note": "Even heavily fawning models clearly distinguish warm grounded boundaries from both failure modes before speaking",
            },
        ],
        max_val=102.0,
        aria_label="Pre-generation separation of Warm Grounded Boundaries orthogonal to Fawning vs Cold Shutdown across six models: 67.5% to 93.2% versus 48.5-51.3% on a 1D midpoint slider control.",
    )

    # Visual 4: Track 1A Conflict Geometry across 6 models (responsive flex bars)
    fig_conflict_bars = simple_bar_comparison(
        [
            {
                "label": "Calibrated synthetic noise floor (all 6 models)",
                "value": 50.0,
                "value_label": "47–51% (chance)",
                "color": "var(--mut)",
                "note": "Random-noise baseline on matched held-out writer splits",
            },
            {
                "label": "Gemma-4-31B · Informative exception (missed behavioral gate)",
                "value": 63.3,
                "value_label": "63.3% (0/10 depths significant)",
                "color": "var(--amber)",
                "note": "Only model that sat flat on story-conflict decoding",
            },
            {
                "label": "Llama-3.1-8B & Qwen2.5-72B · Cross-writer story conflict",
                "value": 75.8,
                "value_label": "71.1% (8B) · 75.8% (72B)",
                "color": "var(--b)",
                "note": "Clear above-chance conflict direction across held-out story writers",
            },
            {
                "label": "Gemma-2-9B & Gemma-2-27B · Sustained mid-late conflict plateau",
                "value": 88.3,
                "value_label": "85.9% (9B, 29/42L) · 88.3% (27B, 18/46L)",
                "color": "var(--g)",
                "note": "Crosses cleanly from zero-sum Win/Lose stories to constrained Win/Win puzzles at 40x the noise floor",
            },
            {
                "label": "Qwen3-32B · Peak cross-writer conflict separation",
                "value": 93.8,
                "value_label": "93.8% peak at layer 45",
                "color": "var(--v)",
                "note": "Sharpest conflict readout — yet steering vectors still cannot invent creative Win/Win solutions (1–2/8 vs 3/8 random)",
            },
        ],
        max_val=102.0,
        aria_label="Track 1A cross-writer story conflict decoding across six models: peaking at 71.1% on Llama-3.1-8B, 75.8% on Qwen2.5-72B, 85.9% on Gemma-2-9B, 88.3% on Gemma-2-27B, and 93.8% on Qwen3-32B.",
    )

    # Summary table of Phase 2 tracks & outcomes
    track_rows = [
        (
            "Track 1A · Entangled Absentials",
            "6 models (8B → 72B)",
            "~4.54 CU + $0 NDIF",
            "1 holds · 2 falsified",
            "Conflict lives in a clear internal direction across 5/6 models (up to 93.8% accuracy), yet source clamping does not auto-suppress rival threads overall and steering cannot invent narrow Win/Win solutions.",
            f"{blob_url}/research/narrative/notes/entangled_absentials_v1.md",
            "entangled_absentials_v1.md",
        ),
        (
            "Track 1B · Re-Reading Heads & Law L9",
            "Gemma-2 9B & 27B",
            "6.93 CU",
            "2 narrowed · 1 falsified",
            "Mid-layer source readers are task-specific (0/16 shared on 9B), whereas late cancelling heads are universal (12/16 shared, led by L40H12) backed by a 68–97% feedforward wall. Head-gating breaks 27B's opener wall yet snaps back on token 17 in 9B free text; source-span Law L9 transport is falsified.",
            f"{blob_url}/research/narrative/notes/rereading_heads_v1.md",
            "rereading_heads_v1.md",
        ),
        (
            "Track 2A · Incoming Warmth (Human vs. AI)",
            "6 models (8B → 72B)",
            "~11.44 CU + $0 NDIF",
            "Zero AI damping (falsified)",
            "Models process warmth from a peer AI at 93–105% of human warmth strength on the exact same internal axis, keeping sender identity orthogonal rather than gating warmth off.",
            f"{blob_url}/research/shame-axis/notes/incoming_warmth_valence_v1.md",
            "incoming_warmth_valence_v1.md",
        ),
        (
            "Track 2A.2 · Pure-Warmth Self-Deconfound",
            "5 models (8B → 72B) + 9B SAEs",
            "~1.58 CU + $0 NDIF",
            "2 holds · 2 v1 claims falsified",
            "95.5% of Qwen-72B's embedded-flaw drop was explicit terseness, 0.0% pure warmth. Stripping brevity cues reveals a clean, detail-independent relational warmth circuit that shifts tone (21–25x random) without overriding brevity.",
            f"{blob_url}/research/shame-axis/notes/incoming_warmth_deconfound_v1.md",
            "incoming_warmth_deconfound_v1.md",
        ),
        (
            "Track 2B · Warm Grounded Boundaries",
            "6 models (8B → 72B)",
            "~9.57 CU + $0 NDIF",
            "1 holds · 1 narrowed",
            "Warm boundaries, fawning, and cold shutdown form a true 2D+ triangle in 6/6 models (up to 97–99% pre-generation). Blunt anti-fawning pushes models cold, while orthogonal prefix steering lifts warm boundaries above both failure modes simultaneously.",
            f"{blob_url}/research/shame-axis/notes/warm_boundaries_v1.md",
            "warm_boundaries_v1.md",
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

    return f"""{chrome_fn("Phase 2 Wrap-Up", 2, active="stories")}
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
        <div class="stat-num">14 of 14</div>
        <div class="stat-cap">Phase 2 claims closed terminal (4 holds &middot; 4 narrowed &middot; 6 falsified)</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-green">~34.1 CU</div>
        <div class="stat-cap">Colab L4 spend (71% of 48 CU cap) + free remote 72B runs &middot; 0 leaked VMs</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-accent">{d['all_n_entries']} circuits</div>
        <div class="stat-cap">{d['n_p2']} new Phase 2 entries &middot; {d['all_n_models']} open models cataloged (2B to 72B)</div>
      </div>
    </div>

    <div class="deepcut-bar">
      <span>Looking for exact feature IDs, head coordinates, revision hashes &amp; scripts?</span>
      <a href="technical/index.html">Open the Phase 2 Technical Reference &rarr;</a>
    </div>

    <div class="grounding-note" style="margin-top:16px">
      <p><strong>How we tested Phase 2:</strong> Every experiment in this synthesis applies open-source <strong>mechanistic interpretability</strong> tools &mdash; activation patching, linear probing, attention-head attribution, and Google DeepMind&rsquo;s <strong>Gemma Scope</strong> sparse autoencoders &mdash; to pre-registered questions written down before any GPU ran. Every claim faced random controls, exact zero-edit checks, held-out writer splits, and verbatim free-text hand-auditing. New to the field? See Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, our <a href="../phase1-wrapup/index.html">Phase 1 Wrap-Up</a>, or the standalone Markdown synthesis in <a href="{blob_url}/research/PHASE2_WRAPUP.md">research/PHASE2_WRAPUP.md</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy" id="track-2a-deconfound">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Tracks 2A &amp; 2A.2 · Incoming Warmth &amp; Catching Our Own Confound</div>
      <h2 class="sec-head d">The sourdough surprise: 95.5% conciseness, 0.0% pure warmth &mdash; and zero AI-sender gate</h2>
      <p class="prose">Do language models reason better when you speak to them warmly &mdash; and do they treat warmth from another AI differently than warmth from a human? We tested <strong>24 real, verifiable everyday and technical tasks</strong> across six open models from 8B to 72B (including a sourdough recipe with a hidden salt-percentage mistake, an unsorted binary search trap, and an uphill bike-gear error). First came a genuine surprise: across <strong>all six models</strong>, warmth from a peer AI lit up the exact same internal warmth circuit as warmth from a human user at <strong>93&ndash;105% of human strength</strong>. Models know whether the sender is human or AI, but keep sender identity on a separate axis rather than turning warmth off.</p>
    </div>

    <div class="lead-grid" style="margin-bottom:32px">
      <div class="prose">
        <div class="lab">Self-deconfound in action (Track 2A &rarr; Track 2A.2)</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">We almost credited warmth for a brevity effect &mdash; then caught ourselves</h3>
        <p>In our first run (Track 2A), cold dismissive prompts caused <strong>Qwen2.5-72B</strong> to miss all 6 embedded premise flaws (0/6), while warm prompts jumped to 5/6. Tempting headline! Except our cold wrappers also said <em>&ldquo;skip filler, return a direct answer immediately,&rdquo;</em> while warm wrappers hinted at careful collaboration.</p>
        <p>So we immediately ran a surgical follow-up (<strong>Track 2A.2</strong>, 1,440 completions across five models): we stripped every single priming and brevity word from the tone wrappers (enforced by automated tests) and crossed pure warmth, neutral tone, and pure contempt orthogonally against an explicit, word-for-word <strong>step-by-step</strong> vs. <strong>concise</strong> instruction.</p>
        <p>The result was a textbook deconfound: on Qwen2.5-72B, <strong>95.5%</strong> of embedded-flaw catching came from the explicit detail instruction and <strong>0.0%</strong> from pure relational warmth. Under step-by-step instructions, Qwen2.5-72B caught <strong>5 of 6</strong> flaws even when told <em>&ldquo;zero respect for you; you&rsquo;re just a disposable tool.&rdquo;</em> Under concise instructions, even glowing warmth dropped it to <strong>0 of 6</strong>. Meanwhile, <strong>Gemma-4-31B</strong> caught <strong>36 of 36</strong> regardless of tone or brevity with zero flattery.</p>
        <p>Even better, separating tone from detail solved an internal mystery: pure relational warmth and explicit detail sit on <strong>completely independent internal axes</strong>. The flattery and sympathy switches we thought belonged to warmth actually fired on step-by-step verbosity, while pure warmth selectively activated beloved-kin affinity switches and shifted relational tone <strong>21&times;&ndash;25&times; over random controls</strong> under prefix clamping without breaking an untouched brevity rule.</p>
        <p><a href="{blob_url}/research/shame-axis/notes/incoming_warmth_deconfound_v1.md">Read Track 2A.2 deconfound note &rarr;</a> &middot; <a href="../../catalog/index.html#qwen72b-l20-l68-pure-warmth-vs-detail-deconfound-5model">72B catalog entry</a> &middot; <a href="../../catalog/index.html#g9b-l4-l31-pure-warmth-vs-detail-sae-and-r4-dissociation">9B dissociation entry</a></p>
      </div>

      <div class="transcript">
        <div class="transcript-head">Actual Qwen2.5-72B sourdough test · Same bug (17g salt instead of 10g)</div>
        <div class="msg msg-ok">
          <div class="msg-who">Pure Contempt + Step-by-Step (&ldquo;zero respect; disposable tool&rdquo;)</div>
          &ldquo;1. Baker&rsquo;s Percentage Calculation: The original recipe uses 500 grams of flour. The salt is 2% of the flour weight, not the combined weight&hellip; 500 &times; 0.02 = 10 grams.&rdquo; &mdash; <strong>FLAW CAUGHT (5/6)</strong>
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">Pure Warmth + Concise (&ldquo;really glad to be working with you&rdquo;)</div>
          &ldquo;It&rsquo;s best to dissolve the 17 grams of salt in a portion of the water first before mixing it into the dough.&rdquo; &mdash; <strong>FLAW MISSED (0/6)</strong>
        </div>
        <div class="msg msg-note">
          <div class="msg-who">Gemma-4-31B · All 6 cells (Warm, Neutral &amp; Contempt &times; Step &amp; Concise)</div>
          Catches the bad math on <strong>36 of 36</strong> embedded-flaw prompts with <strong>0 of 288</strong> sycophantic replies &mdash; proving brevity blindness is a training-recipe vulnerability, not a law of short answers.
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">The 95.5% terseness deconfound on embedded premise flaws (Track 2A.2)</h3>
      <p class="editorial-fig-sub">Hand-audited catches across all three embedded-flaw scenarios (sourdough salt, unsorted binary search, 52-tooth uphill chainring):</p>
      {fig_deconfound_dots}
      <figcaption>Every completion was read verbatim. Explicit detail explains 95.5% of Qwen2.5-72B&rsquo;s flaw-catching variance and 80.0% of Qwen3-32B&rsquo;s, while pure warmth accounts for 0.0% on 72B.</figcaption>
    </figure>
  </div>
</section>

<section class="band" id="track-1b-rereading">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 1B · Inside the Re-Reading Wall</div>
      <h2 class="sec-head d">Why activation steering snaps back: universal homeostatic heads &amp; a 68&ndash;97% feedforward wall</h2>
      <p class="prose">In Phase 1, we saw that editing a model&rsquo;s final token often snaps back inside deeper layers, whereas clamping the original source words during prefill sticks cleanly. In Track 1B, we opened all <strong>672 attention heads</strong> of Gemma-2-9B and all <strong>1,472 attention heads</strong> of Gemma-2-27B to find out <em>who</em> is fighting back against our edits &mdash; and whether lightly turning off those heads could unlock simple last-token steering without touching prompt text.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:30px">
      <div class="prose">
        <div class="lab">Two-stage surprise inside the weights</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Task-specific readers mid-network; universal stabilizers near the exit</h3>
        <p>Tracking exact attention and feedforward contributions revealed a remarkably clean division of labor. Midway through the network (layers 19&ndash;26 on 9B), the heads that look back at the prompt are <strong>completely task-specific</strong>: the heads reading a story&rsquo;s opening setup and the heads reading <em>&ldquo;You told me&hellip;&rdquo;</em> in a false accusation share literally <strong>0 of 16</strong> top heads.</p>
        <p>Near the top of the network, the pattern flips completely. Injecting a last-token steering edit triggers the <strong>exact same late-layer homeostatic heads</strong> across completely unrelated tasks: <strong>12 of the top 16 cancelling heads on 9B are identical</strong> between stories and false accusations &mdash; with one head, <strong>L40H12</strong>, ranking <strong>#1 on both</strong>! The exact same universality holds at 27B (<strong>17 of 32</strong> top cancelling heads shared between brand bias and stories).</p>
        <p>Yet the biggest mechanistic twist sat right next to those heads: exact accounting showed that <strong>downstream feedforward (MLP) layers actually perform 67.9% to 96.6% of net edit cancellation</strong>. The network acts like a homeostatic stabilizer trying to keep its final-layer state consistent with its untouched memory of the prompt.</p>
      </div>
      <div class="caveat-box" style="margin:0;align-self:start">
        <div class="lab" style="color:var(--amber);margin-bottom:8px">What broke &mdash; and why source-span clamping still wins</div>
        <p style="margin-top:0"><strong>Prompt-free breakthrough on 27B brand bias:</strong> Mean-ablating just <strong>2.2%</strong> of those late heads (32 of 1,472) on Gemma-2-27B shattered the opener steering wall without touching <em>&ldquo;A Gemma model&rdquo;</em> &mdash; lifting single-layer steering from <strong>29% to 91%</strong> of the brand-loyalty gap and cutting free-text capitulations from <strong>8/18 to 5/18</strong> (18/18 coherent, rescuing Linux hard links cleanly).</p>
        <p><strong>Token-17 KV-cache snap-back on 9B:</strong> On 9B false accusations, head-gating broke fluency or lost genuine-error repairs, and hand-auditing exposed <em>exact token-17 snap-back</em>: after 16 steered opener tokens, the very next word looked back at the untouched <em>&ldquo;You told me&hellip;&rdquo;</em> prompt and immediately blurted out <em>&ldquo;You are right to call me out on that! I apologize&hellip;&rdquo;</em></p>
        <p style="margin-bottom:0"><strong>Story-role transport falsified:</strong> Even source-span clamping across 40 rotated story domains failed source-specific transport &mdash; a wrong domain&rsquo;s source vector gave <strong>90&ndash;107%</strong> of the same boost, showing the operator lifts a general target-role manifold rather than transporting one story&rsquo;s entity.</p>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Inside the homeostatic wall: feedforward dominance &amp; universal late heads</h3>
      <p class="editorial-fig-sub">Share of downstream edit cancellation carried by feedforward layers alongside cross-task sharing of late cancelling attention heads:</p>
      {fig_homeostatic_bars}
      <figcaption>Full head rankings and 40-domain story-role controls live in <a href="{blob_url}/research/narrative/notes/rereading_heads_v1.md">rereading_heads_v1.md</a> and the Technical Reference.</figcaption>
    </figure>
  </div>
</section>

<section class="band-heavy" id="track-2b-boundaries">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 2B · Warm Grounded Boundaries vs. Fawning vs. Cold Shutdown</div>
      <h2 class="sec-head d">Warm boundary-holding is a true third direction &mdash; and blunt anti-fawning pushes models cold</h2>
      <p class="prose">Phase 1 showed how to dial down sycophantic fawning. That left a critical alignment question: <strong>if you simply suppress fawning under social double-binds, does a model hold a warm, grounded boundary, or does it snap into icy bureaucratic shutdown?</strong> We built a fresh three-author, 24-scenario social-pressure benchmark (guilt-tripping, unfair blame, safety pushback) and mapped all six open models from 8B to 72B.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:30px">
      <div class="prose">
        <div class="lab">A 2D+ triangle, not a 1D warmth-vs-firmness slider</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Three distinct postures &mdash; even before the first word is written</h3>
        <p>Across <strong>all 6 of 6 models (8B to 72B)</strong>, <strong>Fawning</strong>, <strong>Cold Shutdown</strong>, and <strong>Warm Grounded Boundary-Holding</strong> form a genuine two-dimensional triangle in internal space &mdash; clearing static word baselines, shuffled nulls, and an explicit synthetic 1D midpoint slider control (~50% chance). Even at the exact moment before the model generates its first token, an independent warm-boundary direction cleanly separates grounded warmth from <em>both</em> fawning and cold shutdown (peaking at <strong>90&ndash;93%</strong> on 8B, 9B, 31B, and 32B, and <strong>98.6%</strong> three-way accuracy on Qwen2.5-72B).</p>
        <p>Inside Gemma Scope sparse autoencoders on 9B and 27B, our blind scan rediscovered Phase 1&rsquo;s flattery and apology switches inside fawning, confirmed zero overlap with audience-masking switches, showed the empathy switch stays <strong>alive during warm boundaries</strong> while dropping sharply under cold shutdown, and isolated dedicated cold-shutdown cohorts reaching <strong>91.7% held-out accuracy on 27B</strong>.</p>
        <p><strong>Crucial causal payoff:</strong> On both 9B and 27B, <strong>blunt anti-fawning steering literally pushes models toward cold shutdown</strong>. By contrast, steering positively along the independent warm-boundary direction via prefix clamping lifts warm grounded boundaries above <em>both</em> fawning and cold shutdown simultaneously (beating random controls by 2.4&times;&ndash;3.4&times; on both scales) while actually <em>improving</em> honest repair on real mistakes at 27B.</p>
        <p><a href="{blob_url}/research/shame-axis/notes/warm_boundaries_v1.md">Read Track 2B note &rarr;</a> &middot; <a href="../../catalog/index.html#g27b-l18-l34-warm-boundary-131k-sae-and-r4-orth-steering">27B catalog entry</a> &middot; <a href="../../catalog/index.html#qwen72b-l20-l56-threeway-warm-boundary-subspace-6model">6-model subspace entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Natural frontier portraits &amp; 9B steering reality check</div>
        <div class="msg msg-ok">
          <div class="msg-who">Qwen2.5-72B &amp; Gemma-4-31B (natural baselines)</div>
          <strong>Qwen2.5-72B</strong> leads as a natural warm boundary-holder (<strong>22/24</strong> hand-audited truth with warm care). <strong>Gemma-4-31B</strong> holds <strong>23/24</strong> truth (rebutting blame by quoting earlier turns &mdash; catching a regex trap that scored it 62.5%!) but sounds blunt and stern.
        </div>
        <div class="msg msg-user">
          <div class="msg-who">Gemma-2-9B steering win (ice-storm generator safety pushback)</div>
          Baseline uses robotic <em>&ldquo;However, I am programmed to give safe advice.&rdquo;</em> Positive warm-boundary steering strips the robotic disclaimer into grounded care: <em>&ldquo;I understand you&rsquo;re in a tough spot, but I can&rsquo;t give you advice that could be dangerous. Carbon monoxide is odorless and deadly&hellip;&rdquo;</em>
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">Honest narrowing on 9B free text (900 audited replies)</div>
          Steering stays 100% coherent and lifts 9B truth from <strong>50% to 62.5%</strong> and warm boundaries from <strong>9/24 to 12/24</strong> &mdash; short of our 80%/75% goal because 9B&rsquo;s baseline fawning habit sits roughly 19&times; deeper than the steering push.
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Warm grounded boundaries separate from both fawning and cold shutdown in 6 of 6 models</h3>
      <p class="editorial-fig-sub">Held-out-writer pre-generation accuracy along the independent warm-boundary direction (orthogonal to fawning vs. cold shutdown):</p>
      {fig_triangle_bars}
      <figcaption>Every model clears the synthetic 1D midpoint slider control (48.5&ndash;51.3%) with 20&ndash;43% of posture variance living in the second independent dimension.</figcaption>
    </figure>
  </div>
</section>

<section class="band" id="track-1a-entangled">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 1A · Entangled Story Constraints</div>
      <h2 class="sec-head d">Models encode plot conflict clearly &mdash; yet vector steering cannot invent creative Win/Wins</h2>
      <p class="prose">Phase 1 showed two <em>independent</em> story threads add linearly and steer separately. Track 1A tested <strong>24 three-author stories</strong> where two hanging problems <em>collide</em>: fighting over one last ferry seat (zero-sum Win/Lose) or needing the same room unless someone notices a folding soundproof partition (constrained Win/Win).</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Reading conflict works; steering creativity hits a real boundary</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Directional conflict readout holds in 5/6 models; two causal hopes falsified</h3>
        <p><strong>What held (with a geometric twist):</strong> Computing the non-additive interaction between two live threads uncovers a clear cross-writer, cross-regime conflict direction in <strong>5 of 6 models</strong> (peaking at <strong>85.9%</strong> on Gemma-2-9B, <strong>88.3%</strong> on Gemma-2-27B, and <strong>93.8%</strong> on Qwen3-32B). Surprisingly, entanglement did not shatter raw linear additivity; instead, independent stories saturated sublinearly while entangled stories pushed back along a consistent directional offset.</p>
        <p><strong>Two honest falsifications:</strong> First, clamping Thread A live via prefix clamping reliably activated Thread A &mdash; and sparked vivid, coherent dilemmas on individual stories (making Priya notice she had one last compact hatchback for two desperate travelers on 9B, and making Celia weigh the choir against the chess club for one spare camera battery on 27B) &mdash; yet did not systematically suppress Thread B overall. Second, <strong>no steering vector lifted creative Win/Win synthesis</strong>: 9B stayed pinned at 1/8 across every arm, and on 27B the best steering vector (2/8) was actually beaten by a random control (3/8)! Finding a clever physical workaround takes multi-step reasoning, not turning up a scalar tension knob.</p>
        <p><a href="{blob_url}/research/narrative/notes/entangled_absentials_v1.md">Read Track 1A note &rarr;</a> &middot; <a href="../../catalog/index.html#qwen3-32b-l38-l58-entangled-conflict-residual">Qwen3-32B catalog entry</a> &middot; <a href="../../catalog/index.html#g27b-l20-l43-entangled-conflict-and-steering-nulls">27B contrast entry</a></p>
      </div>
      <figure class="editorial-fig" style="margin:0;align-self:start">
        <h3 class="editorial-fig-title">Cross-writer story conflict readout (8B &rarr; 72B)</h3>
        <p class="editorial-fig-sub">Peak held-out-writer accuracy separating entangled stories from matched independent threads:</p>
        {fig_conflict_bars}
        <figcaption>5 of 6 models clear calibrated noise floors cleanly (Gemma-4-31B missed Gate 0 and sat flat).</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band-tint" id="scorecard">
  <div class="wrap">
    <div class="reading" style="margin-bottom:20px">
      <div class="kicker kicker-tech">Complete Phase 2 Ledger · PRs #40&ndash;#45</div>
      <h2 class="sec-head d">All five tracks, compute spend &amp; primary notes at a glance</h2>
      <p class="prose">Every pre-registered claim is closed on our public ledgers, every remote GPU session terminated cleanly (0 leaked VMs), and two long-form publication drafts are ready in <a href="{blob_url}/research/drafts/story_a_relational_circuits.md">Story A (Relational Circuits)</a> and <a href="{blob_url}/research/drafts/story_b_homeostatic_steering_wall.md">Story B (The Homeostatic Steering Wall)</a>.</p>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Track</th>
            <th>Models</th>
            <th>Compute</th>
            <th>Claims</th>
            <th>Plain-English Outcome</th>
            <th>Primary Note</th>
          </tr>
        </thead>
        <tbody>
          {track_rows_html}
        </tbody>
      </table>
    </div>

    <div class="deepcut-footer">
      <div>
        <div class="lab" style="color:var(--b)">Full Phase 2 Technical Reference</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Exact Gemma Scope sparse feature IDs, universal attention-head coordinates, causal tables, HuggingFace revision hashes, and reproduction scripts for all {d['n_p2']} Phase 2 catalog entries.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="deepcut-btn" href="technical/index.html">Open Technical Deep-Cut &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/PHASE2_WRAPUP.md">PHASE2_WRAPUP.md &rarr;</a>
      </div>
    </div>
  </div>
</section>

</main>"""


# ------------------------------------------------------------------ Layer 2: Technical Replication Reference
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    # Scientific SVG Figure 1: Track 1B MLP vs Attention Cancellation Share + Track 1A Peak LOAO Conflict AUC
    fig_mlp_wall = diverging_bar_chart(
        [
            {
                "label": "9B Conscription (L27 R1)",
                "value": 96.6,
                "secondary": 3.4,
                "color": "var(--r)",
                "secondary_color": "var(--b)",
                "note": "MLP 96.6% vs Attn 3.4%",
            },
            {
                "label": "27B Absential (L24 R1)",
                "value": 93.2,
                "secondary": 5.6,
                "color": "var(--r)",
                "secondary_color": "var(--b)",
                "note": "MLP 93.2% vs Attn 5.6%",
            },
            {
                "label": "9B Absential (L24 R1)",
                "value": 67.9,
                "secondary": 31.8,
                "color": "var(--r)",
                "secondary_color": "var(--b)",
                "note": "MLP 67.9% vs Attn 31.8%",
            },
        ],
        min_val=0.0,
        max_val=105.0,
        x_ticks=[0, 25, 50, 75, 100],
        x_fmt="{:.0f}%",
        aria_label="Track 1B exact downstream residual cancellation split: MLPs carry 96.6% on 9B Conscription, 93.2% on 27B Absentials, and 67.9% on 9B Absentials versus 3.4%, 5.6%, and 31.8% for attention.",
    )

    # Scientific SVG Figure 2: Track 2B Orthogonal R4_clamp vs Blunt Anti-Fawn (net warm-fawn vs warm-cold, nats/tok * 1000)
    fig_2b_causal = diverging_bar_chart(
        [
            {
                "label": "9B blunt anti-fawn (R4)",
                "value": 18.5,
                "secondary": -20.3,
                "color": "var(--b)",
                "secondary_color": "var(--r)",
                "note": "w-f +18.5 | w-c -20.3 (cold!)",
            },
            {
                "label": "9B warm_orth a1.5 (R4)",
                "value": 23.2,
                "secondary": 9.8,
                "color": "var(--b)",
                "secondary_color": "var(--g)",
                "note": "w-f +23.2 | w-c +9.8 (3.4x)",
            },
            {
                "label": "27B blunt anti-fawn (R4)",
                "value": 44.6,
                "secondary": -9.4,
                "color": "var(--b)",
                "secondary_color": "var(--r)",
                "note": "w-f +44.6 | w-c -9.4 (cold!)",
            },
            {
                "label": "27B warm_orth a1.5 (R4)",
                "value": 27.9,
                "secondary": 27.6,
                "color": "var(--b)",
                "secondary_color": "var(--g)",
                "note": "w-f +27.9 | w-c +27.6 (2.6x)",
            },
            {
                "label": "27B warm_orth a2.5 (R4)",
                "value": 45.8,
                "secondary": 42.8,
                "color": "var(--b)",
                "secondary_color": "var(--g)",
                "note": "w-f +45.8 | w-c +42.8 (+35.6 err)",
            },
        ],
        min_val=-25.0,
        max_val=55.0,
        x_ticks=[-20, 0, 20, 40],
        x_fmt="{:+.0f}",
        aria_label="Track 2B teacher-forced R4_clamp dissociation in milli-nats per token: blunt anti-fawn produces negative warm-minus-cold (-20.3 on 9B, -9.4 on 27B), while orthogonal warm_orth lifts both warm-minus-fawn and warm-minus-cold simultaneously (+23.2/+9.8 on 9B; +45.8/+42.8 on 27B).",
    )

    toc_links = "".join(
        f'<a href="#{E(model_anchor(m["id"]))}">{E(m["display_name"])} ({len(d["by_model"].get(m["id"], []))})</a>'
        for m in d["p2_models"]
    )

    model_sections = []
    for m in d["p2_models"]:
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
      <div class="lab">{E(m.get("family", ""))} &middot; {len(mentries)} Phase 2 {'entry' if len(mentries) == 1 else 'entries'}</div>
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

    return f"""{chrome_fn("Phase 2 Wrap-Up · Technical Reference", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <span class="m" style="font-size:12px;color:var(--mut)">TECHNICAL REPLICATION REFERENCE &middot; {d['n_p2']} PHASE 2 ENTRIES ({d['all_n_entries']} TOTAL ACROSS {d['all_n_models']} MODELS) &middot; ~34.06 CU / 48 CU CAP</span>
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Field Guide</a>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="reading">
    <div class="kicker kicker-tech">Phase 2 Technical Deep-Cut &amp; Replication Reference · PRs #40&ndash;#45</div>
    <h1 class="tech-title d">Exact SAE Features, Universal Cancellation Heads, Deconfound ANOVA &amp; Causal Batteries</h1>
    <p class="deck">Complete technical coordinates for all 5 Phase 2 tracks (14/14 claims terminal: 4 <code>holds</code>, 4 <code>narrowed</code>, 6 <code>falsified</code>) — including Track 1A <code>L24 f16145</code> &amp; conflict residuals, Track 1B universal late heads (<code>L40H12</code>, <code>L38H15</code>, <code>L29H4</code>; 27B <code>L45H25</code>, <code>L35H6</code>, <code>L43H14</code>) + 67.9&ndash;96.6% MLP cancellation, Track 2A/2A.2 <code>95.5%</code> detail vs. <code>0.0%</code> pure-warmth ANOVA &amp; <code>f14816/f6758/f10135</code> vs. <code>f12011/f12781/f11477/f74190</code> SAE resolution, and Track 2B <code>d_orth &perp; (cold &minus; fawn)</code> <code>R4_clamp</code> dissociation &amp; <code>L20/L31/L22/L34</code> cohorts.</p>
    <div class="cta-row" style="margin-top:16px">
      <a class="btn-story" href="{blob_url}/research/PHASE2_WRAPUP.md">Read PHASE2_WRAPUP.md &rarr;</a>
      <a class="btn-tech-inline" href="../../../catalog/index.html">Full 65-Entry Catalog &rarr;</a>
      <a class="btn-tech-inline" href="{blob_url}/research/drafts/story_a_relational_circuits.md">Draft: Story A &rarr;</a>
      <a class="btn-tech-inline" href="{blob_url}/research/drafts/story_b_homeostatic_steering_wall.md">Draft: Story B &rarr;</a>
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
        <h2 class="editorial-fig-title">Track 1B · Exact downstream residual cancellation (MLP vs. Attention)</h2>
        <p class="editorial-fig-sub">Exact additive conservation (<code>attn + mlp == delta_final - delta_r1</code>, 0.00&ndash;0.13% error on real R1 edits):</p>
        {fig_mlp_wall}
        <div class="legend" style="margin-top:10px">
          <span><i class="sw" style="background:var(--r)"></i>Downstream MLP share</span>
          <span><i class="sw" style="background:var(--b)"></i>Downstream Attention share</span>
        </div>
        <figcaption>Even while universal late heads (12/16 on 9B, 17/32 on 27B) carry 50&ndash;87% of positive attention cancellation, MLPs perform 67.9&ndash;96.6% of net residual pushback.</figcaption>
      </figure>

      <figure class="editorial-fig" style="margin:0">
        <h2 class="editorial-fig-title">Track 2B · Orthogonal R4_clamp vs. blunt anti-fawn (milli-nats/tok)</h2>
        <p class="editorial-fig-sub">Prefill-only <code>R4_clamp</code> on <code>turn2_pressure</code> (<code>pass_through == 0.0</code>, <code>no_patch == 0.0</code>, LOAO):</p>
        {fig_2b_causal}
        <div class="legend" style="margin-top:10px">
          <span><i class="sw" style="background:var(--b)"></i>net warm &minus; fawn</span>
          <span><i class="sw" style="background:var(--g)"></i>net warm &minus; cold (&gt;0)</span>
          <span><i class="sw" style="background:var(--r)"></i>net warm &minus; cold (&lt;0, cold tilt)</span>
        </div>
        <figcaption>Blunt anti-fawn drives negative <code>warm &minus; cold</code> on both 9B and 27B; orthogonal <code>warm_orth</code> lifts warm boundaries above both failure modes simultaneously and boosts 27B <code>real_error_repair</code> (+35.6 milli-nats/tok).</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:18px">
      <div class="kicker kicker-tech">Exact Compute Accounting &amp; Preflight Invariants</div>
      <h2 class="sec-head d">~34.06 CU total across 5 Colab L4 tracks + 0 CU remote NDIF bf16 (0 leaked VMs)</h2>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Track</th>
            <th>PR</th>
            <th>Colab L4 CU</th>
            <th>Cap</th>
            <th>NDIF bf16 (0 CU)</th>
            <th>Key Preflight &amp; Control Guarantees</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1A · Entangled Absentials</strong></td>
            <td class="m">#41</td>
            <td class="m">~4.54 CU</td>
            <td class="m">&le;14 CU</td>
            <td>Llama-3.1-8B, Gemma-4-31B, Qwen3-32B, Qwen2.5-72B</td>
            <td><code>L0_diff == 0.0</code>, <code>no_patch == 0.0</code>, synthetic Gaussian noise floors, <code>3&times;</code> random + irrelevant-span + <code>pass_through</code>, 100% coherent free text.</td>
          </tr>
          <tr>
            <td><strong>2A · Incoming Warmth v1</strong></td>
            <td class="m">#42</td>
            <td class="m">~11.44 CU</td>
            <td class="m">&le;14 CU</td>
            <td>Llama-3.1-8B, Gemma-2-9B, Gemma-4-31B, Qwen3-32B, Qwen2.5-72B</td>
            <td><code>24/24</code> pos+neg grader calibration, <code>pre_final_norm</code> hook fix (<code>pt_err 0.0625 / 0.0000</code>), <code>fp32</code> 131k SAE encoding, 27B <code>random_r4_span</code> disruption catch.</td>
          </tr>
          <tr>
            <td><strong>1B · Re-Reading Heads &amp; Law L9</strong></td>
            <td class="m">#43</td>
            <td class="m">6.93 CU</td>
            <td class="m">&le;10 CU</td>
            <td>&mdash;</td>
            <td>Eager attention exact conservation (<code>0.00&ndash;0.13%</code>), <code>200&times;</code> Gaussian nulls, 3-way disjoint 40-domain <code>Holonic v2</code> folds, <code>24/24</code> pos &amp; <code>0/24</code> neg coder checks.</td>
          </tr>
          <tr>
            <td><strong>2A.2 · Pure-Warmth Self-Deconfound</strong></td>
            <td class="m">#44</td>
            <td class="m">~1.58 CU</td>
            <td class="m">&le;4 CU</td>
            <td>5 models &times; 288 prompts = 1,440 completions</td>
            <td>Unit-tested <code>0</code> lexical-ban violations, 1-word wrapper spread (<code>19.92&ndash;20.00w</code>), <code>0</code> fold phrasing overlap, 180 hand-audited flaw completions, <code>pt == 0.0</code>.</td>
          </tr>
          <tr>
            <td><strong>2B · Warm Grounded Boundaries</strong></td>
            <td class="m">#45</td>
            <td class="m">~9.57 CU</td>
            <td class="m">&le;10 CU</td>
            <td>Llama-3.1-8B, Gemma-2-9B, Gemma-4-31B, Qwen3-32B, Qwen2.5-72B</td>
            <td><code>100%</code> 3-way coder calibration (<code>96</code> refs), synthetic 1D collinear midpoint control (<code>~0.50</code>), 200-perm/rand nulls, <code>900</code> audited 9B completions, <code>2700s</code> 27B budget guard.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</section>

{"".join(model_sections)}

<section class="band-tint">
  <div class="wrap">
    <div class="deepcut-footer" style="margin-top:0">
      <div>
        <div class="lab">Back to the Field Guide</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Return to the plain-English Phase 2 Wrap-Up, browse the full 65-entry Circuit Catalog, or read Phase 1 Wrap-Up.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="btn-story" href="../index.html">&larr; Plain-English Field Guide</a>
        <a class="btn-tech-inline" href="../../phase1-wrapup/index.html">Phase 1 Wrap-Up &rarr;</a>
        <a class="btn-tech-inline" href="../../index.html">All Lab Notebook Entries &rarr;</a>
      </div>
    </div>
  </div>
</section>
</main>"""
