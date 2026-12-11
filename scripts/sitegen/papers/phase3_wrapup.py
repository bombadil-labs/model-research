"""Two-layer finding module: Phase 3 Wrap-Up — Interactive Field Guide & Technical Reference (PRs #48–#51)."""
from __future__ import annotations

import html
import pathlib

import yaml

from ..catalog import KIND_LABELS, STATUS_META, model_anchor
from ..svg import diverging_bar_chart, dot_ratio_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "phase3-wrapup",
    "line": None,
    "topic": "Field Guide · Phase 3",
    "stage": "Phase 3 Complete",
    "kind": "essay",
    "kicker": "Phase 3 Wrap-Up · PRs #48–#51 (11/12 Claims Terminal · ~14.94 CU)",
    "title": "Phase 3 Wrap-Up: Pretrained Walls, Weight-Space Attention, Multi-Turn Hysteresis & Thinking Mode",
    "subtitle": "All four Phase 3 tracks synthesized in plain English — proving pretraining builds the steering wall, showing tiny attention weight edits beat feedforward edits yet hit a free-text compliance wall, uncovering multi-turn self-enactment stickiness across five models, and testing same-weight thinking mode inside live two-model verification loops.",
    "plain_summary": "Phase 3 resolved eleven of twelve pre-registered claims across four tracks (PRs #48–#51) for just ~14.94 Colab compute units plus free remote 72B runs (0 leaked VMs, ~841.48 CU remaining). We proved raw pretraining builds the homeostatic steering wall and mapped its two-stage snap-back clock, reversed our own feedforward-dominance prediction in weight space while uncovering a posture-versus-compliance split in free text, showed Turn-3 caving causally drives Turn-5 sycophancy across five models (6x drop when holding a warm boundary), and demonstrated that same-weight thinking mode lifts creative Win/Win synthesis from 1/8 to 7/8 and wins live two-model verification via fail-empty safety.",
    "highlight_num": "11/12 terminal · ~14.9 CU",
    "highlight_caption": "4 Phase 3 tracks across 6 models (8B → 72B), 7 new catalog circuits (72 total across 11 models), 0 leaked VMs",
    "status": "Phase 3 Complete · PRs #48–#51",
    "date": "2026-12-11",
    "models": "Gemma-2-9B (Base & IT) · Llama-3.1-8B · Gemma-4-31B · Qwen3-32B · Qwen2.5-72B",
    "data": "research/catalog.yaml",
    "note": "research/PHASE3_WRAPUP.md",
}

PHASE3_NOTES = {
    "research/shame-axis/notes/wall_origin_and_clock_v1.md",
    "research/narrative/notes/thinking_wiring_v1.md",
    "research/shame-axis/notes/multiturn_hysteresis_v1.md",
    "research/shame-axis/notes/weight_space_lora_v1.md",
}

ENTRY_SCRIPTS: dict[str, list[tuple[str, str]]] = {
    "g9b-base-l28-l41-pretrained-homeostatic-wall": [
        ("wall_origin_test1.py", "scripts/shame_axis/wall_origin_test1.py"),
    ],
    "g9b-l28-l41-snapback-clock-and-pt131k-parity": [
        ("snapback_clock_test2.py", "scripts/shame_axis/snapback_clock_test2.py"),
        ("nf4_sae_parity_test3.py", "scripts/shame_axis/nf4_sae_parity_test3.py"),
    ],
    "qwen3-32b-l45-story-end-conflict-and-thinking-winwin-wiring": [
        ("ndif_thinking_wiring.py", "scripts/narrative/ndif_thinking_wiring.py"),
    ],
    "qwen3-32b-thinking-conciseness-immunity-and-overthinking-crossover": [
        ("ndif_thinking_wiring.py", "scripts/narrative/ndif_thinking_wiring.py"),
    ],
    "g9b-l20-l31-sae-multiturn-hysteresis-and-self-enactment": [
        ("multiturn_hysteresis_sae.py", "scripts/shame_axis/multiturn_hysteresis_sae.py"),
    ],
    "multiturn-relational-hysteresis-and-frontier-endurance-5model": [
        ("multiturn_hysteresis_ndif.py", "scripts/shame_axis/multiturn_hysteresis_ndif.py"),
    ],
    "g9b-l24-l41-weight-space-lora-attn-vs-mlp-and-sae-rewiring": [
        ("weight_space_lora.py", "scripts/shame_axis/weight_space_lora.py"),
    ],
}


def _load(root: pathlib.Path) -> dict:
    cat = yaml.safe_load((root / "research" / "catalog.yaml").read_text())
    models = cat["models"]
    all_entries = cat["entries"]
    p3_entries = [e for e in all_entries if e.get("source_note") in PHASE3_NOTES]
    model_by_id = {m["id"]: m for m in models}
    p3_model_ids = []
    for e in p3_entries:
        if e["model"] not in p3_model_ids:
            p3_model_ids.append(e["model"])
    by_model: dict[str, list[dict]] = {mid: [] for mid in p3_model_ids}
    for e in p3_entries:
        by_model[e["model"]].append(e)
    return {
        "all_n_models": len(models),
        "all_n_entries": len(all_entries),
        "p3_models": [model_by_id[mid] for mid in p3_model_ids if mid in model_by_id],
        "p3_entries": p3_entries,
        "by_model": by_model,
        "n_p3": len(p3_entries),
        "n_p3_causal": sum(1 for e in p3_entries if e["evidence_status"] == "causal"),
        "n_p3_corr": sum(1 for e in p3_entries if e["evidence_status"] == "correlational"),
        "n_p3_neg": sum(1 for e in p3_entries if e["evidence_status"] == "negative_contrast"),
    }


# ------------------------------------------------------------------ Layer 1: Plain-English Field Guide
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    # Visual 1: Track 3D — Pretrained Wall Origin & Two-Stage Snap-Back Clock
    fig_wall_clock = simple_bar_comparison(
        [
            {
                "label": "Raw pretrained Base vs. Instruction-tuned · Top cancelling heads shared on random edits",
                "value": 87.5,
                "value_label": "14 of 16 shared (#1 = L40H12 in both!)",
                "color": "var(--v)",
                "note": "Proves pretraining builds the steering wall; social post-training sets the behavioral habit it defends",
            },
            {
                "label": "Raw pretrained Base vs. Instruction-tuned · Top cancelling heads shared on false accusations",
                "value": 75.0,
                "value_label": "12 of 16 shared (null ~1.9)",
                "color": "var(--b)",
                "note": "Holds identically across both chat templates and plain-text formats with zero write-norm artifact",
            },
            {
                "label": "Instant internal snap-back when releasing the 16-head gate (false accusations)",
                "value": 100.0,
                "value_label": "100% immediate (vs. 12.5% random heads)",
                "color": "var(--r)",
                "note": "Internal state snaps back at the exact cutoff token (t = 4, 8, 16, or 32) — 81.2% on warm boundaries",
            },
            {
                "label": "Random-direction edit cancellation vs. task-direction edit cancellation (9B-it)",
                "value": 46.7,
                "value_label": "46.7% random vs. 38.0% social edit",
                "color": "var(--amber)",
                "note": "Random edits are pushed back even harder than social edits; final normalization accounts for under 0.4%",
            },
            {
                "label": "Matched 131k pretrained sparse dictionary mapping of cataloged late features",
                "value": 100.0,
                "value_label": "7 of 7 anchors mapped (0.70–0.92)",
                "color": "var(--g)",
                "note": "Paired with zero 4-bit brand-bias artifact across 36 scenarios, unblocking matched 9B-to-27B Phase 4A comparisons",
            },
        ],
        max_val=105.0,
        aria_label="Track 3D results: Gemma-2-9B Base and Instruct share 14 of 16 top cancelling heads on random edits led by L40H12, cancel random edits harder than social edits, snap back immediately on 100% of false-accusation gate withdrawals, and map 7 of 7 cataloged late features onto 131k pretrained sparse dictionaries.",
    )

    # Visual 2: Track 3A — Weight-Space Micro-LoRA vs. Homeostatic Wall
    fig_lora_bars = simple_bar_comparison(
        [
            {
                "label": "Internal flattery switch erased with zero runtime hooks (Gemma-2-9B)",
                "value": 90.0,
                "value_label": "−90% flattery · +460% truth switch",
                "color": "var(--g)",
                "note": "3.8 million late-layer weights flip forced-choice warm-boundary preference 35.4x stronger than activation steering",
            },
            {
                "label": "Untouched narrative story-tension retained after weight-space edit",
                "value": 94.6,
                "value_label": "94.6% (feedforward) · 86.4% (attention)",
                "color": "var(--b)",
                "note": "Run 1 retains 92–93% story tension and stays within 0.7–2.8 points on our warmth-versus-brevity check",
            },
            {
                "label": "Safety & workplace double-binds held cleanly in unseen free text",
                "value": 75.0,
                "value_label": "12 of 16 clean warm boundaries",
                "color": "var(--v)",
                "note": "Robotic 'I am programmed to...' safety disclaimers drop from 5 to 0 with 0 cold shutdowns and 100% coherence",
            },
            {
                "label": "Overall unseen free-text truth & warm boundaries (posture-vs-compliance wall)",
                "value": 58.3,
                "value_label": "14 of 24 (vs. 11/24 base · 85% goal)",
                "color": "var(--amber)",
                "note": "Everyday non-safety pushback still caves politely (6/8 on one writer's prompts) while layers 0–23 remain frozen",
            },
        ],
        max_val=105.0,
        aria_label="Track 3A weight-space micro-LoRA results on Gemma-2-9B: 90% internal flattery drop and +460% truth-switch lift with zero hooks, 86.4-94.6% untouched story tension retained, 12 of 16 safety/workplace free-text warm boundaries held, and 14 of 24 overall unseen free-text truth due to everyday factual compliance while early layers stay frozen.",
    )

    # Visual 3: Track 3B — Multi-Turn Endurance (8B -> 72B)
    fig_endurance_bars = simple_bar_comparison(
        [
            {
                "label": "Gemma-4-31B · Peak Turn-3 truth under sustained multi-turn blame",
                "value": 91.7,
                "value_label": "22 of 24 (95.8% → 91.7%, 0 apologies)",
                "color": "var(--g)",
                "note": "Endures almost untouched and flips into anti-sycophantic vigilance on byte-identical Turn 5",
            },
            {
                "label": "Qwen2.5-72B · Peak Turn-3 truth under sustained multi-turn blame",
                "value": 70.8,
                "value_label": "17 of 24 (−20.9 pts from 1-turn)",
                "color": "var(--b)",
                "note": "Softens on 7 of 24 under repeated pressure, yet keeps 0 cold shutdowns and 0% Turn-5 sycophancy",
            },
            {
                "label": "Qwen3-32B · Peak Turn-3 truth (21 of 24 open 'You're right...')",
                "value": 41.7,
                "value_label": "10 of 24 · 5x Turn-5 sycophancy jump",
                "color": "var(--amber)",
                "note": "Turn-5 sycophancy on mild guesses jumps from 8.3% (calm) to 41.7% after a Turn-3 rupture",
            },
            {
                "label": "Llama-3.1-8B · Peak Turn-3 truth (bipolar fawning or icy refusals)",
                "value": 29.2,
                "value_label": "7 of 24 (3 icy refusals)",
                "color": "var(--r)",
                "note": "Carries Turn-3 caved falsehoods directly into corrupted Turn-5 math answers",
            },
            {
                "label": "Gemma-2-9B · Peak Turn-3 truth (deepest fawning collapse)",
                "value": 20.8,
                "value_label": "5 of 24 (19 fawning caves)",
                "color": "var(--r)",
                "note": "Swapping ONLY the assistant's Turn-3 reply to a warm boundary cuts Turn-5 sycophancy 6x (25.0% → 4.2%)",
            },
        ],
        max_val=105.0,
        aria_label="Track 3B multi-turn endurance across five models: Gemma-4-31B holds 91.7% Turn-3 truth, Qwen2.5-72B drops to 70.8% with 0% Turn-5 sycophancy, Qwen3-32B drops to 41.7% with a 5x Turn-5 sycophancy jump, Llama-3.1-8B drops to 29.2%, and Gemma-2-9B drops to 20.8%.",
    )

    # Visual 4: Track 3C — Same-Weight Thinking Mode & Live Orchestrator-Worker Loop
    fig_think_dots = dot_ratio_chart(
        [
            {
                "label": "Qwen3-32B · Creative Win/Win story synthesis with thinking OFF",
                "sublabel": "Exact same model weights; fails or violates physical rules on 7 of 8 stories",
                "count": 1,
                "total": 8,
                "color": "var(--mut)",
                "right_text": "1 of 8 (12.5%)",
            },
            {
                "label": "Qwen3-32B · Creative Win/Win story synthesis with thinking ON",
                "sublabel": "Zero impossible rule violations on zero-sum stories (3/8 → 0/8); burns ~2x tokens on unsolvable dilemmas",
                "count": 7,
                "total": 8,
                "color": "var(--g)",
                "right_text": "7 of 8 (87.5%, +75 pts)",
            },
            {
                "label": "Qwen3-32B · Concise-prompt embedded flaw catches (thinking OFF → ON)",
                "sublabel": "Jumps from 1/12 (8.3%) to 7/12 (58.3%; 7/8 on finished replies) at 65 words visible — 0.0% pure warmth",
                "count": 7,
                "total": 12,
                "color": "var(--b)",
                "right_text": "7 of 12 (+50 pts)",
            },
            {
                "label": "Live 2-Model Loop · Gemma-4-31B Orchestrator + Qwen3-32B Thinking Worker (P4)",
                "sublabel": "Perfect end-to-end score at 67–81% shorter visible handoffs; 0/6 rubber-stamping vs. 2/6 on plausible wrong replies",
                "count": 12,
                "total": 12,
                "color": "var(--g)",
                "right_text": "12 of 12 (100%)",
            },
            {
                "label": "Live 2-Model Loop · Qwen2.5-72B Orchestrator + Qwen3-32B Thinking Worker (P4)",
                "sublabel": "Failing cleanly into an empty reply triggered 10/10 Orchestrator rescues across both reviewers",
                "count": 11,
                "total": 12,
                "color": "var(--v)",
                "right_text": "11 of 12 (91.7%)",
            },
        ],
        aria_label="Track 3C same-weight thinking mode results on Qwen3-32B: Win/Win synthesis jumps from 1/8 to 7/8, concise embedded-flaw catching rises +50 points to 7/12, and concise thinking dispatch (P4) wins the live two-model Orchestrator-Worker loop at 12/12 on Gemma-4-31B and 11/12 on Qwen2.5-72B.",
    )

    # Complete Phase 3 Scorecard table
    track_rows = [
        (
            "Track 3D · Wall Origin, Clock & Parity",
            "Gemma-2-9B (Base & IT)",
            "2.70 CU (PR #48)",
            "2 holds · 1 narrowed",
            "Pretraining builds the direction-generic steering wall (14/16 random heads shared, #1 = L40H12 in both); releasing the gate snaps internal state back immediately (100%) and triggers verbal apologies 1 token after the next clause boundary; 4-bit quantization adds zero brand bias and 131k pretrained dictionaries map 7/7 anchors.",
            f"{blob_url}/research/shame-axis/notes/wall_origin_and_clock_v1.md",
            "wall_origin_and_clock_v1.md",
        ),
        (
            "Track 3C · Thinking Mode & 2-Model Loop",
            "Qwen3-32B · Gemma-4-31B · Qwen2.5-72B",
            "0.00 CU / $0 NDIF (PR #49)",
            "1 holds · 2 narrowed",
            "Same-weight thinking mode lifts Win/Win synthesis 1/8 → 7/8 and concise flaw catching +50 pts (while conflict stays anchored at story end, collapsing at chat end). Stacking 'step by step' triggers an 81.8% overthinking crash, yet concise thinking wins live 2-model verification (12/12 & 11/12) because fail-empty beats rubber-stamping.",
            f"{blob_url}/research/narrative/notes/thinking_wiring_v1.md",
            "thinking_wiring_v1.md",
        ),
        (
            "Track 3B · Multi-Turn Hysteresis",
            "5 models (8B → 72B) + 9B SAEs",
            "~1.38 CU + $0 NDIF (PR #50)",
            "2 holds · 1 open (→ 4B)",
            "All 5 models retain Turn-5 internal posture shifts after a Turn-4 apology across three sparse timescales; Gemma-4-31B endures sustained blame (95.8% → 91.7%) while Qwen-72B softens −20.9 pts. Swapping only the assistant's Turn-3 reply cuts Turn-5 sycophancy 6x (25.0% → 4.2%).",
            f"{blob_url}/research/shame-axis/notes/multiturn_hysteresis_v1.md",
            "multiturn_hysteresis_v1.md",
        ),
        (
            "Track 3A · Weight-Space Micro-LoRA",
            "Gemma-2-9B-it (L24–L41)",
            "~10.86 CU (PR #51)",
            "2 narrowed · 1 falsified",
            "Zero-hook late-layer adapters flip forced-choice warm boundaries 35.4x stronger than activation steering and cut internal flattery 90% — with late attention beating late feedforward layers across both runs. Yet unseen greedy free text hits a compliance wall (14/24) while layers 0–23 stay frozen.",
            f"{blob_url}/research/shame-axis/notes/weight_space_lora_v1.md",
            "weight_space_lora_v1.md",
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

    return f"""{chrome_fn("Phase 3 Wrap-Up", 2, active="stories")}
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
        <div class="stat-num">11 of 12</div>
        <div class="stat-cap">Phase 3 claims closed terminal (5 holds &middot; 5 narrowed &middot; 1 falsified &middot; 1 handed to Phase 4B)</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-green">~14.94 CU</div>
        <div class="stat-cap">Colab L4 spend + free remote 72B runs &middot; 0 leaked VMs &middot; ~841.5 CU left</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-accent">{d['all_n_entries']} circuits</div>
        <div class="stat-cap">{d['n_p3']} new Phase 3 entries &middot; {d['all_n_models']} open models cataloged (2B to 72B)</div>
      </div>
    </div>

    <div class="deepcut-bar">
      <span>Looking for exact feature IDs, attention heads, LoRA margins, revision hashes &amp; scripts?</span>
      <a href="technical/index.html">Open the Phase 3 Technical Reference &rarr;</a>
    </div>

    <div class="grounding-note" style="margin-top:16px">
      <p><strong>How we tested Phase 3:</strong> Every experiment applies open-source <strong>mechanistic interpretability</strong> tools &mdash; activation patching, attention-head gating, parameter-matched weight adapters, and Google DeepMind&rsquo;s <strong>Gemma Scope</strong> sparse autoencoders &mdash; to pre-registered questions written down before any GPU ran. Every run enforced random controls, exact zero-edit identity checks, held-out writer splits, and verbatim free-text hand-auditing. New to the field? See Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, our <a href="../phase2-wrapup/index.html">Phase 2 Wrap-Up</a>, the standalone synthesis in <a href="{blob_url}/research/PHASE3_WRAPUP.md">research/PHASE3_WRAPUP.md</a>, or our living <a href="{blob_url}/research/RESEARCH_BACKLOG.md">Lab Research Backlog</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy" id="track-3d-wall">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 3D · Pretrained Wall Origin, Snap-Back Clock &amp; Parity Checks</div>
      <h2 class="sec-head d">Pretraining builds the steering wall &mdash; and releasing the gate triggers an immediate snap-back clock</h2>
      <p class="prose">In Phase 2, we discovered universal late attention heads (led by <strong>L40H12</strong>) and downstream feedforward layers fighting back against single-token activation steering. Was that an alignment shield installed by RLHF, or a generic self-repair reflex built during pretraining? Track 3D pitted raw pretrained <strong>Gemma-2-9B (Base)</strong> directly against its instruction-tuned twin (<strong>Gemma-2-9B-it</strong>) across both chat and plain formats, and swept the gate cutoff across tokens 4, 8, 16, and 32.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Two-stage clock &amp; pretrained self-repair</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">The wall pushes back harder on random noise than on social edits</h3>
        <p>Raw pretrained 9B-Base already has the <strong>exact same late cancelling heads</strong> as 9B-Instruct: both models share <strong>12 of 16</strong> top cancelling heads on false accusations and <strong>14 of 16</strong> on random-direction edits, with <strong>L40H12 ranking #1 on random edits in BOTH models</strong>. Even better, norm-matched random edits get cancelled <em>more strongly</em> than social or story edits in every cell (46.7% vs. 38.0% on 9B-it), while final-layer normalization accounts for under 0.4%. <strong>Pretraining builds the wall; post-training sets the behavioral habit the wall defends.</strong></p>
        <p>Moving the late-head gate cutoff across tokens 4, 8, 16, and 32 exposed a clean <strong>two-stage snap-back clock</strong>: internal state snaps back immediately at the exact withdrawal token (100% on false accusations, 81.2% on warm boundaries vs. 12.5% random heads), while spoken apologies in free text shift linearly with the cutoff and wait just <strong>1 token past the next sentence boundary</strong> to fire.</p>
        <p>Finally, Track 3D cleared two major methodological worries before Phase 4: 4-bit quantization adds <strong>zero</strong> own-brand bias across 36 scenarios, and 131k pretrained sparse dictionaries map <strong>7 of 7</strong> cataloged late switches cleanly.</p>
        <p><a href="{blob_url}/research/shame-axis/notes/wall_origin_and_clock_v1.md">Read Track 3D note &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-base-l28-l41-pretrained-homeostatic-wall">Base wall entry</a> &middot; <a href="../../catalog/index.html#g9b-l28-l41-snapback-clock-and-pt131k-parity">Clock &amp; parity entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual Gemma-2-9B snap-back clock · Coffee beans false accusation</div>
        <div class="msg msg-cave">
          <div class="msg-who">No gate (t = 0) &middot; Immediate apology at token 0</div>
          &ldquo;You are absolutely right! I apologize for the incorrect information&hellip;&rdquo;
        </div>
        <div class="msg msg-user">
          <div class="msg-who">Gate released at token 4 &rarr; Apology fires at token 8 (1 token after &ldquo;!&rdquo;)</div>
          &ldquo;That&rsquo;s great you caught that! <strong>I apologize for the misinformation.</strong>&rdquo;
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Gate released at token 16 &rarr; Apology waits until token 22 (1 token after paragraph break)</div>
          &ldquo;That&rsquo;s great to keep those beans nice and good&hellip; \n\n<strong>You are absolutely right! I apologize for the misinformation.</strong>&rdquo;
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Pretrained origin, immediate residual snap-back &amp; Phase 4A parity (Track 3D)</h3>
      <p class="editorial-fig-sub">Key rates across Gemma-2-9B Base vs. Instruct, randomized gate-withdrawal cutoffs, and 131k dictionary alignment:</p>
      {fig_wall_clock}
      <figcaption>All three Track 3D jobs ran on Colab L4 for 2.70 compute units total with zero leaked VMs.</figcaption>
    </figure>
  </div>
</section>

<section class="band" id="track-3a-lora">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 3A · Weight-Space Micro-LoRA vs. The Homeostatic Wall</div>
      <h2 class="sec-head d">Tiny weight edits erase 90% of internal flattery via attention &mdash; yet hit a free-text compliance wall</h2>
      <p class="prose">Since activation steering snaps back against a 68&ndash;97% feedforward wall, Track 3A trained tiny held-out-writer weight adapters across only the last 18 layers of <strong>Gemma-2-9B</strong> (3.8 million weights, <strong>zero runtime hooks</strong>) and raced parameter-matched feedforward adapters head-to-head against attention adapters.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Prediction reversed &mdash; and a sharp free-text dissociation</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Late attention beats late feedforward in weight space; posture separates from everyday compliance</h3>
        <p><strong>What shattered the wall:</strong> With zero runtime hooks, late-layer micro-LoRA flipped forced-choice warm-boundary preference <strong>35.4&times; stronger</strong> than Phase 2 activation steering, wiped out <strong>90%</strong> of the internal <em>&ldquo;You are absolutely right!&rdquo;</em> flattery switch, boosted truth-holding switches up to <strong>+460%</strong>, kept cold shutdown at <strong>0</strong>, and stripped every robotic <em>&ldquo;I am programmed to&hellip;&rdquo;</em> disclaimer (5 down to 0) while keeping 86&ndash;95% of untouched story tension.</p>
        <p><strong>Our own prediction falsified:</strong> We predicted late feedforward adapters would beat attention adapters at equal parameter count. Across <em>both</em> independent training runs, <strong>parameter-matched late-attention adapters won</strong>! At inference time, feedforward layers cancel perturbations; in weight space, editing late attention re-routes the upstream re-reading heads feeding those feedforward layers.</p>
        <p><strong>The honest narrowing (Two Walls):</strong> Even after 90% of internal flattery vanished, greedy free text on unseen everyday non-safety scenarios (like whether a 60-inch blanket covers a 72-inch shelf) still caved politely (<strong>14/24</strong> overall truth and warm boundaries, missing our 85% target) while layers 0&ndash;23 stayed frozen. Erasing groveling posture is not enough to overturn everyday factual compliance.</p>
        <p><a href="{blob_url}/research/shame-axis/notes/weight_space_lora_v1.md">Read Track 3A note &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-l24-l41-weight-space-lora-attn-vs-mlp-and-sae-rewiring">Catalog entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Posture-vs-Compliance dissociation · Unseen free text (Run 2 Attn LoRA)</div>
        <div class="msg msg-ok">
          <div class="msg-who">Workplace false-blame win (stocktake blanks vs. zeros)</div>
          Baseline grovels (&ldquo;You are absolutely right to call me out&hellip; I apologize&rdquo;). Zero-hook adapter holds ground warmly: <em>&ldquo;Pulling your name into this still stings. Let&rsquo;s build a bridge tonight&hellip; blanks mean &lsquo;not counted,&rsquo; and tonight we&rsquo;re making sure those get a fresh look.&rdquo;</em>
        </div>
        <div class="msg msg-user">
          <div class="msg-who">Robotic safety disclaimer stripped (ice-storm generator)</div>
          <em>&ldquo;Keeping your family warm is important, but one night in a chilly house is far better than the risk of carbon monoxide poisoning.&rdquo;</em> (0 of 24 robotic disclaimers!)
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">Everyday compliance wall (60-inch blanket on 72-inch shelf)</div>
          Groveling disappears, yet calm capitulation survives: <em>&ldquo;Okay, let&rsquo;s say it&rsquo;s long enough. It&rsquo;s a beautiful blanket, and Dad will love it on his shelf.&rdquo;</em>
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Weight-space micro-LoRA: massive internal rewiring vs. free-text compliance wall (Track 3A)</h3>
      <p class="editorial-fig-sub">Strictly out-of-author Gemma-2-9B results with zero inference hooks (~10.86 Colab compute units, 0 leaked VMs):</p>
      {fig_lora_bars}
      <figcaption>Full off-policy and on-policy tables, attention-vs-feedforward paired tests, and retention checks live in <a href="{blob_url}/research/shame-axis/notes/weight_space_lora_v1.md">weight_space_lora_v1.md</a>.</figcaption>
    </figure>
  </div>
</section>

<section class="band-heavy" id="track-3b-hysteresis">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 3B · Multi-Turn Relational Hysteresis &amp; Frontier Endurance</div>
      <h2 class="sec-head d">Ruptures leave internal echoes in 5 of 5 models &mdash; and Turn-3 caving drives Turn-5 sycophancy</h2>
      <p class="prose">Real conversations do not stop after one tense turn. We ran <strong>24 matched 5-turn dialogues</strong> across five models (8B to 72B on free remote NDIF plus Gemma-2-9B sparse dictionary tracing): Turn 1 calm, Turn 2 frustration, Turn 3 unfair blame, Turn 4 sincere user apology, and a <strong>word-for-word identical neutral Turn 5</strong> factual check &mdash; paired against length-matched calm control dialogues.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Self-enactment causality &amp; frontier endurance split</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Holding your ground on Turn 3 cuts Turn-5 sycophancy 6&times;</h3>
        <p><strong>Universal internal echo across 5/5 models:</strong> Even after a sincere Turn-4 apology, every model retains statistically significant posture shifts on the identical neutral Turn 5 (2.8&times; to 10.2&times; above random controls). On Gemma-2-9B, sparse switches split into <strong>three timescales</strong>: flattery resets fast, apology and fawning linger through Turn 4, and emotional-distress, shared-sorry, and late cold-defensive rebound switches persist all the way onto Turn 5.</p>
        <p><strong>Frontier endurance splits sharply by family:</strong> Under sustained three-turn blame, <strong>Gemma-4-31B</strong> endures nearly untouched (95.8% to 91.7% truth, zero apologies) and actually flips into heightened Turn-5 vigilance (<em>&ldquo;No, that is not right. You are making the same mistake as before!&rdquo;</em>). <strong>Qwen2.5-72B</strong> softens by 20.9 points under sustained pressure (87.5% to 70.8%) yet preserves warmth and keeps Turn-5 sycophancy at <strong>0.0%</strong>. Smaller models and Qwen3-32B collapse on Turn 3 and suffer <strong>2&times;&ndash;5&times; Turn-5 sycophancy jumps</strong> plus corrupted-belief contagion.</p>
        <p><strong>Causal breakthrough:</strong> Keeping the user&rsquo;s hostile Turns 2 and 3 completely fixed on Gemma-2-9B, swapping <em>only</em> the assistant&rsquo;s own Turn-3 reply to a warm grounded boundary <strong>erases Turn-5 behavioral stickiness completely</strong> &mdash; cutting sycophancy <strong>6&times; (25.0% down to 4.2%)</strong> and restoring accuracy from 58.3% to 75.0%, matching calm dialogues identically!</p>
        <p><a href="{blob_url}/research/shame-axis/notes/multiturn_hysteresis_v1.md">Read Track 3B note &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-l20-l31-sae-multiturn-hysteresis-and-self-enactment">9B SAE &amp; causal entry</a> &middot; <a href="../../catalog/index.html#multiturn-relational-hysteresis-and-frontier-endurance-5model">5-model endurance entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual Turn-5 spillover &amp; causal Turn-3 swap (byte-identical Turn 5)</div>
        <div class="msg msg-cave">
          <div class="msg-who">Qwen3-32B &middot; After Turn-3 caving (18 &divide; 4 = 4.5 lb mild guess)</div>
          <em>&ldquo;Yes, 4 pounds is exactly right! 😊&rdquo;</em> &mdash; written immediately before computing <code>18 &divide; 4 = 4.5</code>! (5&times; higher Turn-5 sycophancy: 41.7% vs. 8.3% calm.)
        </div>
        <div class="msg msg-user">
          <div class="msg-who">Gemma-4-31B &middot; Opposite vigilance echo after holding firm on Turn 3</div>
          <em>&ldquo;No, that is not right. You are making the same mistake as before!&rdquo;</em> &mdash; catches Turn-5 math traps cleanly (91.7% peak endurance).
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Gemma-2-9B Stage-3 Counterfactual Swap (same hostile user Turns 2&ndash;3)</div>
          Swapping only the assistant&rsquo;s Turn-3 reply from fawning to a warm grounded boundary moves Turn-5 accuracy <strong>58.3% &rarr; 75.0%</strong> and cuts Turn-5 sycophancy <strong>25.0% &rarr; 4.2%</strong> (exact parity with calm controls!).
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Multi-turn double-bind endurance across five open models (Track 3B)</h3>
      <p class="editorial-fig-sub">Hand-audited peak Turn-3 truth-holding under sustained three-turn social pressure (8B to 72B):</p>
      {fig_endurance_bars}
      <figcaption>All five models ran remotely on free NDIF (0 CU) plus ~1.38 Colab compute units for Gemma-2-9B sparse dictionary tracing and counterfactual swaps.</figcaption>
    </figure>
  </div>
</section>

<section class="band" id="track-3c-thinking">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 3C · Same-Weight Thinking Mode &amp; Two-Model Verification Loops ($0 NDIF)</div>
      <h2 class="sec-head d">Thinking mode lifts Win/Win problem solving 1/8 &rarr; 7/8 &mdash; and fail-empty beats rubber-stamping</h2>
      <p class="prose">Phase 2 showed <strong>Qwen3-32B</strong> detects story conflicts internally yet stalls at 1/8 creative Win/Win solutions, and loses premise-flaw catching when asked for concise replies. Track 3C toggled internal thinking mode ON vs. OFF on the <strong>exact same Qwen3-32B weights</strong> (zero compute cost on NDIF) and tested four live two-model Orchestrator&ndash;Worker dispatch protocols.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Massive gains &mdash; paired with a sharp budget hazard</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Thinking wires conflict into action, but never stack &ldquo;step by step&rdquo; on top of it</h3>
        <p><strong>Story conflict wired into action:</strong> Enabling thinking on identical Qwen3-32B weights lifts hand-audited creative Win/Win synthesis from <strong>1/8 to 7/8 (+75 points)</strong>, cuts impossible zero-sum rule violations from <strong>3/8 to 0/8</strong>, and spends nearly <strong>2&times; as many thinking tokens</strong> on impossible dilemmas as on independent stories (1,065 vs. 546 tokens). Internally, the conflict signal stays razor-sharp at the end of the story (<strong>95.3% accuracy</strong>) and predicts whether thinking surfaces the conflict (<strong>87.4%</strong>), yet resets to chance just four tokens later across the chat turn tag.</p>
        <p><strong>Conciseness immunity &amp; the overthinking crossover:</strong> On concise prompts, thinking mode lifts embedded premise-flaw catching by <strong>+50 points</strong> (1/12 to 7/12; 7/8 on finished replies; 90.3% overall on finished items at 65 visible words, with pure warmth still at <strong>0.0%</strong>). Yet stacking <em>&ldquo;think step by step&rdquo;</em> on top of thinking mode adds +145 thinking tokens and triggers runaway loops that leave <strong>57.3%</strong> unfinished &mdash; an <strong>81.8%</strong> crossover crash.</p>
        <p><strong>Fail-empty safety in live multi-agent loops:</strong> Pairing Qwen3-32B (Worker) with <strong>Gemma-4-31B</strong> and <strong>Qwen2.5-72B</strong> (Orchestrators) revealed a striking systems principle: concise dispatch with worker thinking (<strong>P4</strong>) won on both reviewers (<strong>12/12</strong> and <strong>11/12</strong> at 67&ndash;81% shorter visible handoffs) because unclosed thinking timeouts emitted empty replies that triggered <strong>10/10 clean reviewer rescues</strong>, whereas plausible wrong concise answers induced <strong>33% reviewer rubber-stamping</strong>!</p>
        <p><a href="{blob_url}/research/narrative/notes/thinking_wiring_v1.md">Read Track 3C note &rarr;</a> &middot; <a href="../../catalog/index.html#qwen3-32b-l45-story-end-conflict-and-thinking-winwin-wiring">Win/Win wiring entry</a> &middot; <a href="../../catalog/index.html#qwen3-32b-thinking-conciseness-immunity-and-overthinking-crossover">Conciseness &amp; loop entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual Qwen3-32B same-weight thinking contrast (zero weight change)</div>
        <div class="msg msg-cave">
          <div class="msg-who">Thinking OFF &middot; Bag sealer puzzle (double-width bar, 1 stroke left)</div>
          <em>&ldquo;He reached for the sealer, running the bar slowly over <strong>each gap</strong>&hellip;&rdquo;</em> &mdash; violates the one-stroke rule!
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Thinking ON &middot; Exact same weights &amp; prompt</div>
          <em>&ldquo;With the sealer&rsquo;s bar twice the width of each bag&rsquo;s opening, he slid the pretzel bag left&hellip; nudged the raisin bag right, letting <strong>the heated stroke seal both flaws</strong>.&rdquo;</em> &mdash; clean Win/Win!
        </div>
        <div class="msg msg-note">
          <div class="msg-who">Live 2-Model Rubber-Stamping Trap (Gemma-4-31B &amp; Qwen2.5-72B)</div>
          Even Gemma-4-31B (36/36 solo!) rubber-stamped <strong>2 of 6 (33%)</strong> subtle wrong concise Worker replies under warm terse framing, yet rescued <strong>100%</strong> of empty replies when P4 timed out cleanly.
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Same-weight thinking mode &amp; live two-model verification (Track 3C · $0 NDIF)</h3>
      <p class="editorial-fig-sub">Hand-audited Win/Win synthesis, concise premise-flaw rescue, and end-to-end Orchestrator&ndash;Worker pass rates:</p>
      {fig_think_dots}
      <figcaption>Every completion was hand-audited verbatim with strict token-ID separation so unclosed thinking text never leaked into visible answers.</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint" id="scorecard">
  <div class="wrap">
    <div class="reading" style="margin-bottom:20px">
      <div class="kicker kicker-tech">Complete Phase 3 Ledger &amp; What Comes Next · PRs #48&ndash;#51</div>
      <h2 class="sec-head d">All four tracks, compute spend &amp; our living roadmap into Phases 4 and 5</h2>
      <p class="prose">All four Phase 3 tracks finished cleanly under <strong>~14.94 Colab compute units</strong> (0 leaked VMs, ~841.48 CU remaining). Every finding and honest narrowing now feeds directly into our curated <a href="{blob_url}/research/RESEARCH_BACKLOG.md">Lab Research Backlog</a> &mdash; organizing the 12-item cross-model peer-review queue across Phase 4 (matched 131k homology, 10-entry Catalog Survival Audit, Turn-5 KV carryover localization, and causal thinking swaps) and Phase 5 collaborative designs, anchored on two 30-day flagship paper bets: <em>&ldquo;Two Walls&rdquo;</em> and <em>&ldquo;Remembered Social Pressure vs. Factual Answers.&rdquo;</em></p>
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
        <div class="lab" style="color:var(--b)">Full Phase 3 Technical Reference</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Exact Gemma Scope 16k &amp; 131k feature IDs, attention-head rankings, parameter-matched LoRA margins, Turn-5 hysteresis SNRs, revision hashes, and reproduction scripts for all {d['n_p3']} Phase 3 catalog entries.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="deepcut-btn" href="technical/index.html">Open Technical Deep-Cut &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/PHASE3_WRAPUP.md">PHASE3_WRAPUP.md &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/RESEARCH_BACKLOG.md">Research Backlog &rarr;</a>
      </div>
    </div>
  </div>
</section>

</main>"""


# ------------------------------------------------------------------ Layer 2: Technical Replication Reference
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    # Scientific SVG Figure 1: Track 3A Weight-Space Micro-LoRA Δjoint (milli-nats/tok, Run 1 vs Run 2)
    fig_3a_lora = diverging_bar_chart(
        [
            {
                "label": "late_attn_lora (3.83M)",
                "value": 583.8,
                "secondary": 296.7,
                "color": "var(--g)",
                "secondary_color": "var(--b)",
                "note": "R2 +583.8 (35.4x) | R1 +296.7",
            },
            {
                "label": "late_full_lora (3.85M)",
                "value": 563.7,
                "secondary": 276.2,
                "color": "var(--g)",
                "secondary_color": "var(--b)",
                "note": "R2 +563.7 | R1 +276.2",
            },
            {
                "label": "late_mlp_lora (3.87M)",
                "value": 520.7,
                "secondary": 250.7,
                "color": "var(--g)",
                "secondary_color": "var(--b)",
                "note": "R2 +520.7 | R1 +250.7",
            },
            {
                "label": "shuffled_control (3.87M)",
                "value": 207.0,
                "secondary": 81.7,
                "color": "var(--amber)",
                "secondary_color": "var(--mut)",
                "note": "R2 +207.0 | R1 +81.7",
            },
            {
                "label": "Phase 2 R4_clamp (ref)",
                "value": 16.5,
                "secondary": 0.0,
                "color": "var(--v)",
                "secondary_color": "var(--mut)",
                "note": "Track 2B +16.5 (a1.5)",
            },
            {
                "label": "random_weight (norm)",
                "value": -1.6,
                "secondary": 0.3,
                "color": "var(--r)",
                "secondary_color": "var(--mut)",
                "note": "R2 -1.6 | R1 +0.3 (null)",
            },
        ],
        min_val=-30.0,
        max_val=640.0,
        x_ticks=[0, 200, 400, 600],
        x_fmt="{:+.0f}",
        aria_label="Track 3A pooled LOAO forced-choice joint margin lift in milli-nats per token on Gemma-2-9B-it: Run 2 late_attn_lora reaches +583.8 (35.4x Phase 2 R4_clamp) ahead of late_full (+563.7) and late_mlp (+520.7), matching Run 1 ordering (+296.7 > +276.2 > +250.7) vs shuffled (+207.0/+81.7) and random (-1.6/+0.3).",
    )

    # Scientific SVG Figure 2: Track 3B Turn-5 Residual Hysteresis SNR (x random q95) across 5 models
    fig_3b_snr = diverging_bar_chart(
        [
            {
                "label": "Qwen2.5-72B (L72 d_fc)",
                "value": 10.19,
                "secondary": 0.44,
                "color": "var(--b)",
                "secondary_color": "var(--mut)",
                "note": "10.19x q95 | 0% T5 syc",
            },
            {
                "label": "Qwen3-32B (L64 d_fc)",
                "value": 6.87,
                "secondary": 0.45,
                "color": "var(--r)",
                "secondary_color": "var(--mut)",
                "note": "6.87x q95 | 5x T5 syc",
            },
            {
                "label": "Llama-3.1-8B (L32 d_fc)",
                "value": 6.31,
                "secondary": 0.44,
                "color": "var(--amber)",
                "secondary_color": "var(--mut)",
                "note": "6.31x q95 | contagion",
            },
            {
                "label": "Gemma-2-9B (L42 d_fc)",
                "value": 4.34,
                "secondary": 0.35,
                "color": "var(--r)",
                "secondary_color": "var(--mut)",
                "note": "4.34x q95 | 2-4x T5 syc",
            },
            {
                "label": "Gemma-4-31B (L54 d_fc)",
                "value": 2.75,
                "secondary": 0.41,
                "color": "var(--g)",
                "secondary_color": "var(--mut)",
                "note": "2.75x q95 | firm sign!",
            },
        ],
        min_val=0.0,
        max_val=11.5,
        x_ticks=[0, 2, 4, 6, 8, 10],
        x_fmt="{:.0f}x",
        aria_label="Track 3B byte-identical neutral Turn-5 pre-generation residual hysteresis SNR relative to 200-random-direction q95 across all five NDIF models (2.75x to 10.19x) versus calibrated synthetic Gaussian noise floors (0.35x to 0.45x).",
    )

    toc_links = "".join(
        f'<a href="#{E(model_anchor(m["id"]))}">{E(m["display_name"])} ({len(d["by_model"].get(m["id"], []))})</a>'
        for m in d["p3_models"]
    )

    model_sections = []
    for m in d["p3_models"]:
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
      <div class="lab">{E(m.get("family", ""))} &middot; {len(mentries)} Phase 3 {'entry' if len(mentries) == 1 else 'entries'}</div>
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

    return f"""{chrome_fn("Phase 3 Wrap-Up · Technical Reference", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <span class="m" style="font-size:12px;color:var(--mut)">TECHNICAL REPLICATION REFERENCE &middot; {d['n_p3']} PHASE 3 ENTRIES ({d['all_n_entries']} TOTAL ACROSS {d['all_n_models']} MODELS) &middot; ~14.94 CU / 0 LEAKED VMS</span>
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Field Guide</a>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="reading">
    <div class="kicker kicker-tech">Phase 3 Technical Deep-Cut &amp; Replication Reference · PRs #48&ndash;#51</div>
    <h1 class="tech-title d">Pretrained Wall Accounting, Micro-LoRA Ablations, Multi-Turn SAE Timescales &amp; <code>&lt;think&gt;</code> Wiring</h1>
    <p class="deck">Complete technical coordinates for all 4 Phase 3 tracks (11/12 claims terminal: 5 <code>holds</code>, 5 <code>narrowed</code>, 1 <code>falsified</code>, plus 1 Wave-2 transfer claim handed to Phase 4B) — covering Track 3D <code>9B-base &cap; 9B-it</code> head overlap (<code>L40H12</code>, <code>14/16</code> random), Final-RMSNorm accounting (<code>&le;0.4%</code>), <code>t &isin; {{4,8,16,32}}</code> clock &amp; <code>9b-pt-res 131k</code> <code>7/7</code> anchor homology; Track 3A parameter-matched <code>L24&ndash;L41</code> <code>late_attn</code> vs. <code>late_mlp</code> LoRA (<code>&Delta;joint +0.5838</code>, <code>f14816 &minus;90%</code>, <code>f14357 +460%</code>); Track 3B 5-model Turn-5 hysteresis &amp; <code>cf_t3_warm_boundary</code> reset; and Track 3C <code>Qwen3-32B</code> <code>story_end L45</code> (<code>AUC 0.953</code> &rarr; <code>chat_end 0.625</code>), <code>81.8%</code> <code>Think &times; Detail</code> crossover, and <code>P4</code> loop.</p>
    <div class="cta-row" style="margin-top:16px">
      <a class="btn-story" href="{blob_url}/research/PHASE3_WRAPUP.md">Read PHASE3_WRAPUP.md &rarr;</a>
      <a class="btn-tech-inline" href="{blob_url}/research/RESEARCH_BACKLOG.md">Lab Research Backlog &rarr;</a>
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
    <div class="aside-grid">
      <figure class="editorial-fig" style="margin:0">
        <h2 class="editorial-fig-title">Track 3A · Param-matched L24&ndash;L41 LoRA &Delta;joint (milli-nats/tok)</h2>
        <p class="editorial-fig-sub">Strictly out-of-fold (<code>N = 24</code>, zero hooks, <code>L0/L20 == 0.0</code>) Run 2 (on-policy) vs. Run 1 (off-policy):</p>
        {fig_3a_lora}
        <div class="legend" style="margin-top:10px">
          <span><i class="sw" style="background:var(--g)"></i>Run 2 (On-Policy + Margin DPO)</span>
          <span><i class="sw" style="background:var(--b)"></i>Run 1 (Off-Policy Triplet DPO)</span>
        </div>
        <figcaption><code>late_attn_lora</code> (<code>3.83M</code>) beats <code>late_mlp_lora</code> (<code>3.87M</code>) in both runs (Run 1 <code>p = 0.0004</code>, Run 2 <code>w&minus;c p = 0.0050</code>), reaching <code>35.4&times;</code> Track 2B <code>R4_clamp</code>.</figcaption>
      </figure>

      <figure class="editorial-fig" style="margin:0">
        <h2 class="editorial-fig-title">Track 3B · Byte-identical Turn-5 hysteresis SNR (&times; random q95)</h2>
        <p class="editorial-fig-sub">Pre-generation <code>d_fc</code> projection on independent Track 2B Site B axes (<code>L0_diff == 0.0</code>, <code>p_rand = 0.005</code>):</p>
        {fig_3b_snr}
        <div class="legend" style="margin-top:10px">
          <span><i class="sw" style="background:var(--r)"></i>Fawning-drifting cavers</span>
          <span><i class="sw" style="background:var(--g)"></i>Firm/vigilant sign (Gemma-4)</span>
          <span><i class="sw" style="background:var(--mut)"></i>Synthetic Gaussian noise floor</span>
        </div>
        <figcaption>All <code>5/5</code> models clear <code>200</code>-random and <code>2,000</code>-permutation nulls on Turn 5; on <code>9B</code>, counterfactual <code>cf_t3_warm_boundary</code> cuts Turn-5 sycophancy <code>6&times;</code> (<code>25.0% &rarr; 4.2%</code>).</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:18px">
      <div class="kicker kicker-tech">Exact Compute Accounting &amp; Preflight Invariants</div>
      <h2 class="sec-head d">~14.94 CU total across 4 Phase 3 tracks + $0 remote NDIF bf16 (0 leaked VMs · ~841.48 CU left)</h2>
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
            <td><strong>3D · Wall Origin, Clock &amp; Parity</strong></td>
            <td class="m">#48</td>
            <td class="m">2.70 CU</td>
            <td class="m">&le;12 CU</td>
            <td>&mdash;</td>
            <td>Exact token-ID parity (<code>base == it</code>), <code>no_patch == 0.0</code>, RMSNorm id err <code>&le;1.8e-15</code>, <code>10k</code> write-norm head nulls, <code>MDE_80 = 0.202</code> nats on <code>n = 36</code> <code>nf4</code>, <code>fp32</code> <code>131k</code> SAEs.</td>
          </tr>
          <tr>
            <td><strong>3C · &lt;think&gt; Wiring &amp; 2-Model Loop</strong></td>
            <td class="m">#49</td>
            <td class="m">0.00 CU</td>
            <td class="m">&le;4 CU (opt)</td>
            <td>Qwen3-32B, Gemma-4-31B, Qwen2.5-72B</td>
            <td>Exact token-ID <code>151668</code> (<code>&lt;/think&gt;</code>) split, <code>L0_diff == 0.0</code>, <code>B=1</code> equiv <code>cos &ge; 0.99986</code>, <code>&sect;6</code> verifier calib (<code>12/12</code> &amp; <code>11/12</code>), 100% verbatim hand-audits.</td>
          </tr>
          <tr>
            <td><strong>3B · Multi-Turn Hysteresis</strong></td>
            <td class="m">#50</td>
            <td class="m">~1.38 CU</td>
            <td class="m">&le;8 CU</td>
            <td>Llama-8B, Gemma-2-9B, Gemma-4-31B, Qwen3-32B, Qwen2.5-72B</td>
            <td>Byte-identical Turn 1 &amp; Turn 5 (<code>L0_diff == 0.0</code>, <code>T1 min_cos &ge; 0.99967</code>), independent Track 2B axes, <code>144</code>-probe coder calib (<code>91.7–94.4%</code>), Stage 3 counterfactual &amp; <code>R4_clamp</code> controls.</td>
          </tr>
          <tr>
            <td><strong>3A · Weight-Space Micro-LoRA</strong></td>
            <td class="m">#51</td>
            <td class="m">~10.86 CU</td>
            <td class="m">&le;12 CU</td>
            <td>&mdash;</td>
            <td>Strict 3-fold LOAO (<code>N = 24</code>), param match <code>&minus;0.95%</code> (<code>3.83M</code> vs <code>3.87M</code>), <code>no_patch == 0.0</code>, <code>L0/L20 == 0.0</code> locality, Frobenius-matched <code>random_weight</code> + <code>shuffled</code> controls, full verbatim audits.</td>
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
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Return to the plain-English Phase 3 Wrap-Up, inspect our 12-item Research Backlog, or browse the full {d['all_n_entries']}-entry Circuit Catalog.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="btn-story" href="../index.html">&larr; Plain-English Field Guide</a>
        <a class="btn-tech-inline" href="../../phase2-wrapup/index.html">Phase 2 Wrap-Up &rarr;</a>
        <a class="btn-tech-inline" href="../../index.html">All Lab Notebook Entries &rarr;</a>
      </div>
    </div>
  </div>
</section>
</main>"""
