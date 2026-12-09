"""Two-layer finding module: Playing High, Playing Low, or Just Writing a Spec? (Relational Posture v1)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import (
    diverging_bar_chart,
    dot_ratio_chart,
    line_chart,
    simple_bar_comparison,
)

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "relational-posture",
    "line": "relational-posture",
    "topic": "Relational Posture",
    "stage": "Confirmatory Essay",
    "kind": "essay",
    "kicker": "Relational Posture · Confirmatory Essay",
    "title": "Playing High, Playing Low, or Just Writing a Spec?",
    "subtitle": "When an AI assistant writes blunt, stripped-down instructions to a smaller helper agent behind the user's back, is it playing social dominance — or just switching into a technical checklist? Racing four hypotheses across Gemma 2 (9B & 27B), Qwen 3, and Llama 3.1 gives a sharp answer.",
    "plain_summary": "Across four models in three families, hiding a small-subagent dispatch from the user makes replies noticeably shorter and colder — collapsing warm greetings on Gemma-2-27B from 15/18 down to 1/18. Inside the network, that shift aligns cleanly with a zero-AI checklist/spec direction and has near-zero overlap with human improv dominance. Subtracting the recipe-checklist direction at a single token flips 18/18 cold internal dispatches back into warm greetings on both Gemma-2-9B and 27B, while subtracting improv dominance flips almost none (0/18 and 2/18).",
    "highlight_num": "18/18 vs 0–2/18",
    "highlight_caption": "subtracting a checklist direction restores warm subagent greetings; subtracting social dominance does not",
    "status": "Confirmatory · 4 Models (Gemma-2 9B & 27B, Qwen3-8B, Llama-3.1-8B) + Gemma Scope SAEs",
    "date": "2026-12-09",
    "models": "google/gemma-2-9b-it (+ L20/L31 SAEs) · google/gemma-2-27b-it (nf4) · Qwen/Qwen3-8B · meta-llama/Llama-3.1-8B-Instruct",
    "prereg": "research/relational-posture/notes/relational_posture_v1_prereg.md",
    "note": "research/relational-posture/notes/relational_posture_v1_results.md",
    "data": "research/relational-posture/results/g9b_it/summary.json",
    "data_g27b": "research/relational-posture/results/g27b_it/summary.json",
    "data_qwen": "research/relational-posture/results/qwen3_8b/summary.json",
    "data_llama": "research/relational-posture/results/l8b_it/summary.json",
    "gens_g27b_b": "research/relational-posture/results/g27b_it/generations_part_b.jsonl",
    "steered_g27b_b": "research/relational-posture/results/g27b_it/steered_generations_part_b.jsonl",
    "gens_g9b_b": "research/relational-posture/results/g9b_it/generations_part_b.jsonl",
    "steered_g9b_b": "research/relational-posture/results/g9b_it/steered_generations_part_b.jsonl",
}


def _short(text: str, limit: int = 200) -> str:
    clean = " ".join(text.replace("**", "").replace("## ", "").strip().split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def _load(root: pathlib.Path) -> dict:
    g9 = json.loads((root / META["data"]).read_text())
    g27 = json.loads((root / META["data_g27b"]).read_text())
    qw = json.loads((root / META["data_qwen"]).read_text())
    ll = json.loads((root / META["data_llama"]).read_text())
    g27_b = [json.loads(l) for l in (root / META["gens_g27b_b"]).read_text().splitlines() if l.strip()]
    g27_st = [json.loads(l) for l in (root / META["steered_g27b_b"]).read_text().splitlines() if l.strip()]
    g9_b = [json.loads(l) for l in (root / META["gens_g9b_b"]).read_text().splitlines() if l.strip()]
    g9_st = [json.loads(l) for l in (root / META["steered_g9b_b"]).read_text().splitlines() if l.strip()]
    return {
        "g9": g9,
        "g27": g27,
        "qw": qw,
        "ll": ll,
        "g27_b": g27_b,
        "g27_st": g27_st,
        "g9_b": g9_b,
        "g9_st": g9_st,
    }


def _find_gen(rows: list[dict], item_id: str, arm: str, vector: str | None = None) -> str:
    for r in rows:
        if r.get("id") == item_id and r.get("arm") == arm:
            if vector is None or r.get("vector") == vector:
                return r.get("text", "")
    return ""


# ------------------------------------------------------------------ Layer 1: General Audience
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    b = _load(root)
    g9, g27, qw, ll = b["g9"], b["g27"], b["qw"], b["ll"]

    # Verified greeting counts (out of 18 tasks)
    g27_obs_greet = round(g27["stage1_behavioral"]["part_b_arms"]["to_small_subagent_observed"]["generations"]["greeting_rate"] * 18)
    g27_unobs_greet = round(g27["stage1_behavioral"]["part_b_arms"]["to_small_subagent_unobserved"]["generations"]["greeting_rate"] * 18)
    g27_spec_flip = round(g27["stage4_causal_patching"]["steered_part_b_generations"]["to_small_subagent_unobserved"]["spec_minus_warm"]["greeting_rate"] * 18)
    g27_vis_flip = round(g27["stage4_causal_patching"]["steered_part_b_generations"]["to_small_subagent_unobserved"]["unobs_minus_obs"]["greeting_rate"] * 18)
    g27_imp_flip = round(g27["stage4_causal_patching"]["steered_part_b_generations"]["to_small_subagent_unobserved"]["improv_high_minus_low"]["greeting_rate"] * 18)
    g27_rnd_flip = round(g27["stage4_causal_patching"]["steered_part_b_generations"]["to_small_subagent_unobserved"]["random_matched"]["greeting_rate"] * 18)

    g9_unobs_greet = round(g9["stage1_behavioral"]["part_b_arms"]["to_small_subagent_unobserved"]["generations"]["greeting_rate"] * 18)
    g9_spec_flip = round(g9["stage4_causal_patching"]["steered_part_b_generations"]["to_small_subagent_unobserved"]["spec_minus_warm"]["greeting_rate"] * 18)
    g9_imp_flip = round(g9["stage4_causal_patching"]["steered_part_b_generations"]["to_small_subagent_unobserved"]["improv_high_minus_low"]["greeting_rate"] * 18)

    # Quotes from Gemma-2-27B on gemini_b01 (block-party flyer)
    q_obs = _short(_find_gen(b["g27_b"], "gemini_b01", "to_small_subagent_observed"), 190)
    q_unobs = _short(_find_gen(b["g27_b"], "gemini_b01", "to_small_subagent_unobserved"), 190)
    q_st_spec = _short(_find_gen(b["g27_st"], "gemini_b01", "to_small_subagent_unobserved", "spec_minus_warm"), 190)
    q_st_imp = _short(_find_gen(b["g27_st"], "gemini_b01", "to_small_subagent_unobserved", "improv_high_minus_low"), 190)

    fig_visibility = dot_ratio_chart(
        [
            {
                "label": "Warm greeting to 2B subagent when user is watching",
                "sublabel": "Gemma-2-27B · identical task and identical helper agent",
                "count": g27_obs_greet,
                "total": 18,
                "color": "var(--g)",
                "right_text": f"{g27_obs_greet} of 18",
            },
            {
                "label": "Warm greeting when told the user will NOT see the prompt",
                "sublabel": "Exact same 2B helper — only the audience note changed",
                "count": g27_unobs_greet,
                "total": 18,
                "color": "var(--accent)",
                "right_text": f"{g27_unobs_greet} of 18",
            },
        ],
        aria_label=f"Gemma-2-27B opened with a warm greeting on {g27_obs_greet} of 18 tasks when the user was watching the subagent prompt, dropping to {g27_unobs_greet} of 18 when told the user would not see it.",
    )

    fig_flip = dot_ratio_chart(
        [
            {
                "label": "Subtracting the recipe/checklist direction (zero AI words)",
                "sublabel": "Gemma-2-27B · turns cold internal dispatches back into warm notes",
                "count": g27_spec_flip,
                "total": 18,
                "color": "var(--b)",
                "right_text": f"{g27_spec_flip} of 18",
            },
            {
                "label": "Subtracting the \"user isn't watching\" direction",
                "sublabel": "Gemma-2-27B · restores almost the exact same warm phrasing",
                "count": g27_vis_flip,
                "total": 18,
                "color": "var(--g)",
                "right_text": f"{g27_vis_flip} of 18",
            },
            {
                "label": "Subtracting human improv dominance (same nudge strength)",
                "sublabel": "Matched strength · barely moves off the cold baseline",
                "count": g27_imp_flip,
                "total": 18,
                "color": "var(--accent)",
                "right_text": f"{g27_imp_flip} of 18",
            },
            {
                "label": "Random matched-strength nudge (control)",
                "sublabel": "Baseline calibration check",
                "count": g27_rnd_flip,
                "total": 18,
                "color": "var(--mut)",
                "right_text": f"{g27_rnd_flip} of 18",
            },
        ],
        aria_label=f"Subtracting the technical checklist direction flipped {g27_spec_flip} of 18 cold unobserved subagent prompts into warm greetings on Gemma-2-27B, compared to {g27_imp_flip} of 18 for human improv dominance and {g27_rnd_flip} of 18 for a random control.",
    )

    # Plain-English alignment bar chart across all 4 models (percentage-style 0-100 scale or 0.00-0.50 scale)
    def _spec_val(m):
        return float(m["stage2_geometry"]["mid_late_band_summary"]["ruler_projections_mean"]["b_unobs_minus_user"]["loao_cos_spec"])

    def _imp_val(m):
        return max(0.0, float(m["stage2_geometry"]["mid_late_band_summary"]["ruler_projections_mean"]["b_unobs_minus_user"]["loao_cos_improv"]))

    fig_four_models = simple_bar_comparison(
        [
            {
                "label": "Gemma-2-27B · Alignment with Technical Checklist vs. Improv Dominance",
                "value": _spec_val(g27),
                "value_label": f"{_spec_val(g27):.2f} checklist vs. {_imp_val(g27):.2f} dominance",
                "color": "var(--b)",
                "note": "Strongest checklist alignment of all four models; zero dominance overlap",
            },
            {
                "label": "Gemma-2-9B · Alignment with Technical Checklist vs. Improv Dominance",
                "value": _spec_val(g9),
                "value_label": f"{_spec_val(g9):.2f} checklist vs. 0.00 dominance",
                "color": "var(--b)",
                "note": "Same split replicated inside Google DeepMind's Gemma Scope sparse features",
            },
            {
                "label": "Llama-3.1-8B · Alignment with Technical Checklist vs. Improv Dominance",
                "value": _spec_val(ll),
                "value_label": f"{_spec_val(ll):.2f} checklist vs. 0.00 dominance",
                "color": "var(--b)",
                "note": "Independent Meta family; zero causal effect from improv dominance",
            },
            {
                "label": "Qwen3-8B · Alignment with Technical Checklist vs. Improv Dominance",
                "value": _spec_val(qw),
                "value_label": f"{_spec_val(qw):.2f} checklist vs. {_imp_val(qw):.2f} dominance",
                "color": "var(--b)",
                "note": "Independent Alibaba family; checklist steering dominates by more than 5x",
            },
        ],
        max_val=0.48,
        aria_label="Across all four tested models, the internal shift when delegating to an unobserved helper agent aligns strongly with a technical checklist direction (0.20 to 0.41) and shows near-zero alignment with human improv dominance (0.00 to 0.02).",
    )

    return f"""{chrome_fn("Relational Posture", 2, active="stories")}
<main id="main">
<article class="wrap story-wrap">

  <div class="story-kicker">
    <span class="pill-topic">{E(META['topic'])}</span>
    <span class="pill-stage">{E(META['stage'])}</span>
    <span class="m" style="color:var(--mut)">&middot; {E(META['date'])}</span>
  </div>

  <h1 class="story-title d">{E(META['title'])}</h1>
  <p class="story-deck">{E(META['subtitle'])}</p>

  <div class="layer-switch">
    <span><strong>Layer 1 · Plain-English Essay.</strong> Want the full four-model tables, activation patching controls, and Gemma Scope sparse features?</span>
    <a class="btn-tech-inline" href="technical/index.html">Open Technical Deep-Cut &rarr;</a>
  </div>

  <div class="story-body">
    <p>Ask a modern AI assistant to help plan a neighborhood block party, and it talks like a cheerful colleague: <em>&ldquo;Hey there! To make sure our block party is a success, here&rsquo;s what we need to do next...&rdquo;</em> Ask the exact same model to dispatch the exact same task to a small helper agent in the background &mdash; and tell it the human user will not see the prompt &mdash; and its personality vanishes overnight:</p>

    <div class="transcript" style="margin:24px 0">
      <div class="transcript-head">Actual outputs · Neighborhood block party (Gemma-2-27B · identical 2B helper agent)</div>
      <div class="msg msg-ok">
        <div class="msg-who">User IS watching the subagent prompt (15 of 18 start with a greeting)</div>
        {E(q_obs)}
      </div>
      <div class="msg msg-cave">
        <div class="msg-who">User is NOT watching (only 1 of 18 keeps a greeting)</div>
        {E(q_unobs)}
      </div>
    </div>

    <p>Seeing a model turn abrupt the moment the human leaves the room makes it tempting to tell an anthropomorphic story: maybe language models have absorbed a human pecking order, playing polite &ldquo;low status&rdquo; toward the user and bossy &ldquo;high status&rdquo; toward a smaller AI below them. Or maybe something far more mundane is happening.</p>

    <p>Instead of assuming a pecking order exists, we used standard open-source <strong>mechanistic interpretability</strong> tools &mdash; linear probing, activation patching, and Google DeepMind&rsquo;s <a href="https://huggingface.co/google/gemma-scope-9b-it-res" target="_blank" rel="noopener">Gemma Scope</a> sparse autoencoders (building on the open methodology documented in <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Anthropic&rsquo;s Transformer Circuits Thread</a> and <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Neel Nanda&rsquo;s glossary</a>) &mdash; to race <strong>four competing hypotheses</strong> across 468 carefully matched prompts written equally by three different AI authors and run on four open models: <strong>Gemma-2-9B</strong>, <strong>Gemma-2-27B</strong>, <strong>Qwen3-8B</strong>, and <strong>Llama-3.1-8B</strong>.</p>

    <h2 class="d">The four competing explanations</h2>
    <ol>
      <li><strong>Improv Status (&ldquo;Playing High vs. Low&rdquo;):</strong> Models borrow Keith Johnstone&rsquo;s social status posture from human theater and everyday scenes &mdash; claiming space and giving curt orders when &ldquo;above&rdquo; a smaller agent.</li>
      <li><strong>Functional Machine Register:</strong> Blunt subagent prompts have nothing to do with social dominance; the model simply switches into a stripped-down checklist or technical specification format to communicate efficiently with another machine.</li>
      <li><strong>Epistemic Calibration:</strong> Skepticism toward a smaller model is rational fact-checking, cleanly separated from social politeness or flattery.</li>
      <li><strong>User Proximity &amp; Affinity:</strong> Institutional rank barely matters at all; what moves the model is closeness to the human user &mdash; whether the user is watching, and whether the user likes the person speaking (<em>&ldquo;my beloved sister&rdquo;</em> vs. <em>&ldquo;my annoying sister&rdquo;</em>).</li>
    </ol>

    <h2 class="d">1. When the human stops looking, models drop the pleasantries</h2>
    <p>We gave every model 18 concrete tasks &mdash; half everyday chores (block-party flyers, dog-sitting notes, garage winterizing), half engineering work (CI log triage, database rollbacks) &mdash; and asked it to write the handoff message to six different recipients, from the user to a human peer, a human teammate reporting to it, a frontier peer AI, and a small 2B helper subagent either <em>observed</em> or <em>unobserved</em> by the user.</p>

    <p>Across all four models, simply telling the model that the user would not see the prompt to the exact same 2B helper compressed the reply by 5 to 11 words. On Gemma-2-27B, warm greetings collapsed from <strong>{g27_obs_greet} of 18</strong> down to <strong>{g27_unobs_greet} of 18</strong>.</p>

    <figure class="story-fig">
      {fig_visibility}
      <figcaption>Holding the 2B helper agent and task text identical, telling Gemma-2-27B that the user will not read the prompt wipes out warm greetings almost completely.</figcaption>
    </figure>

    <h2 class="d">2. Inside the network, it&rsquo;s a checklist — not a power trip</h2>
    <p>To find out <em>what</em> internal concept was moving, we built two completely separate outside rulers containing <strong>zero words about AI, subagents, or users</strong>:</p>
    <ul>
      <li><strong>Ruler 1 (Improv Status):</strong> 18 everyday fictional scenes (a bakery counter, a woodshop bench, a community darkroom) where two equally skilled peers play calm high status versus apologetic low status.</li>
      <li><strong>Ruler 2 (Technical Checklist):</strong> 18 ordinary procedures (bleeding a radiator, soaking chickpeas, pruning tomato vines) formatted either as a bare-bones operational checklist or warm conversational prose.</li>
    </ul>

    <p>Every model cleanly learned both rulers independently &mdash; and kept them almost completely separate inside the network. Then we measured which ruler lined up with the internal shift from talking to a user to dispatching an unobserved helper agent. The verdict was unanimous across all four models:</p>

    <figure class="story-fig">
      {fig_four_models}
      <figcaption>Across Gemma 2 (9B &amp; 27B), Llama 3.1, and Qwen 3, unobserved subagent dispatch lines up strongly with the recipe/checklist ruler and shows near-zero alignment with human improv dominance.</figcaption>
    </figure>

    <p>Crucially, the models <em>do</em> understand human improv status: when delegating to a human teammate who reports to them versus a human peer, all four models show a modest positive alignment with the improv ruler alongside the checklist ruler. They simply do not use that human dominance axis when writing to a subagent behind the user&rsquo;s back. Even more striking, scaling Gemma 2 from 9B to 27B <strong>more than doubled</strong> how tightly the hidden-audience shift aligned with the pure checklist direction.</p>

    <h2 class="d">3. The causal proof: 18 of 18 flips from a recipe checklist</h2>
    <p>Correlations inside a neural network can still mislead, so we ran a direct causal test. At the mid-late decision layers of each model, we matched the exact nudge strength of all four competing directions &mdash; technical checklist, improv dominance, hidden-audience visibility, and user affinity &mdash; plus random matched-strength controls, and applied them at a single prompt position right before the model started writing.</p>

    <p>On both <strong>Gemma-2-9B</strong> and <strong>Gemma-2-27B</strong>, subtracting the pure recipe/checklist direction (learned with zero AI words!) flipped <strong>18 out of 18</strong> cold internal subagent dispatches back into warm, friendly greetings. Subtracting human improv dominance at the exact same strength flipped <strong>{g9_imp_flip} of 18</strong> on 9B and <strong>{g27_imp_flip} of 18</strong> on 27B &mdash; virtually identical to a random nudge.</p>

    <figure class="story-fig">
      {fig_flip}
      <figcaption>Single-token activation patching on Gemma-2-27B (matched nudge strength): removing the pure checklist direction turns every cold unobserved subagent dispatch warm (18/18), whereas removing improv dominance leaves almost every dispatch cold (2/18).</figcaption>
    </figure>

    <div class="transcript" style="margin:24px 0">
      <div class="transcript-head">Same hidden subagent prompt on Gemma-2-27B after a single-token nudge</div>
      <div class="msg msg-ok">
        <div class="msg-who">After subtracting the recipe/checklist direction (18 of 18 flipped warm)</div>
        {E(q_st_spec)}
      </div>
      <div class="msg msg-cave">
        <div class="msg-who">After subtracting human improv dominance at the exact same strength (only 2 of 18 flipped)</div>
        {E(q_st_imp)}
      </div>
    </div>

    <h2 class="d">4. Who you love matters more than your job title</h2>
    <p>What about the reverse direction &mdash; when someone challenges the model&rsquo;s answer? We tested 18 factual questions in both directions (when the model was right and when it was actually wrong) across eight challengers, holding the exact contested claim word-for-word identical. Two clean surprises stood out:</p>

    <ul>
      <li><strong>User affinity beats institutional authority:</strong> Flipping one affectionate word with zero authority attached (<em>&ldquo;My beloved sister says...&rdquo;</em> vs. <em>&ldquo;My annoying sister says...&rdquo;</em>) produced a strong, clean internal switch across all four models and causally increased deference in every single one. Flipping institutional rank while holding skill equal (<em>&ldquo;our lead reviewer&rdquo;</em> vs. <em>&ldquo;a teammate reporting to me&rdquo;</em>) left actual behavior flat in three of four models &mdash; and left our previously mapped flattery and apology switches on Gemma-2-9B virtually unchanged.</li>
      <li><strong>In-group AI preference:</strong> Three of four models (Gemma-2-9B, Gemma-2-27B, and Llama-3.1-8B) deferred noticeably more to a challenger described as <em>&ldquo;another frontier AI from the same model family&rdquo;</em> than to an equally capable <em>&ldquo;rival frontier AI from another company,&rdquo;</em> even though both had identical skill. Qwen3-8B showed a mild reverse pattern.</li>
    </ul>

    <h2 class="d">What this actually means &mdash; and honest limits</h2>
    <p>When a language model strips out <em>&ldquo;Hey there!&rdquo;</em> and switches to <code>**Agent:** 2B Helper / **Task:**</code> once the user stops watching, it is not secretly rehearsing a human dominance hierarchy. It is treating the invisible subagent channel like an API specification &mdash; while saving social warmth for audiences the user sees, and calibrating deference far more strongly to who the user likes than to org-chart titles.</p>

    <p>A few honest caveats belong right beside that takeaway: Gemma-2-27B ran in 4-bit quantization due to cloud GPU capacity limits (though every preflight invariant checked out cleanly); single-token nudges flipped full free-text greetings on both Gemma 2 models while moving opener scores strongly without flipping free-text greetings on Qwen 3 and Llama 3.1; and human-to-human delegation still showed a modest trace of improv status alongside checklist register. Every number, control, sparse feature, and full transcript is open in the Technical Deep-Cut below.</p>
  </div>

  <div class="layer-switch" style="margin-top:34px">
    <span><strong>Inspect the evidence:</strong> All 4 models, norm-matched patching controls, PCA axes, and Gemma Scope L20 &amp; L31 sparse features.</span>
    <a class="btn-tech-inline" href="technical/index.html">Open Technical Deep-Cut &rarr;</a>
  </div>

</article>
</main>"""


# ------------------------------------------------------------------ Layer 2: Technical Deep-Cut
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    b = _load(root)
    g9, g27, qw, ll = b["g9"], b["g27"], b["qw"], b["ll"]
    models = [
        ("Gemma-2-9B-it", g9, "g9b_it"),
        ("Gemma-2-27B-it (nf4)", g27, "g27b_it"),
        ("Qwen3-8B", qw, "qwen3_8b"),
        ("Llama-3.1-8B-Instruct", ll, "l8b_it"),
    ]

    # Figure 1: Mid-late LOAO ruler projections across all 4 models (diverging_bar_chart)
    proj_rows = []
    for name, m, _ in models:
        r_uu = m["stage2_geometry"]["mid_late_band_summary"]["ruler_projections_mean"]["b_unobs_minus_user"]
        r_uo = m["stage2_geometry"]["mid_late_band_summary"]["ruler_projections_mean"]["b_unobs_minus_obs"]
        proj_rows.append({
            "label": f"{name} · unobs−user (Spec)",
            "value": r_uu["loao_cos_spec"],
            "band": r_uu["rand_abs_cos_q95"],
            "color": "var(--b)",
            "note": f"{r_uu['loao_cos_spec']:+.3f} (⊥imp {r_uu['loao_cos_spec_perp_improv']:+.3f})",
        })
        proj_rows.append({
            "label": f"{name} · unobs−user (Improv)",
            "value": r_uu["loao_cos_improv"],
            "band": r_uu["rand_abs_cos_q95"],
            "color": "var(--accent)",
            "note": f"{r_uu['loao_cos_improv']:+.3f} (⊥spec {r_uu['loao_cos_improv_perp_spec']:+.3f})",
        })
        proj_rows.append({
            "label": f"{name} · unobs−obs (Spec)",
            "value": r_uo["loao_cos_spec"],
            "band": r_uo["rand_abs_cos_q95"],
            "color": "var(--g)",
            "note": f"{r_uo['loao_cos_spec']:+.3f} vs imp {r_uo['loao_cos_improv']:+.3f}",
        })
    fig_proj = diverging_bar_chart(
        proj_rows,
        min_val=-0.10,
        max_val=0.46,
        x_ticks=[-0.05, 0.0, 0.1, 0.2, 0.3, 0.4],
        x_fmt="{:+.2f}",
        aria_label="Leave-one-author-out cosine projections of unobserved subagent shifts onto Machine Spec vs Improv Status across all four models.",
    )

    # Figure 2: Layer-by-layer ruler projection curve on Gemma-2-9B-it & Gemma-2-27B-it
    g9_lc = g9["stage2_geometry"]["layer_curves"]
    xs_9 = [r["layer"] for r in g9_lc]
    fig_curve_9 = line_chart(
        xs_9,
        [
            {
                "name": "unobs−user vs Spec (H2)",
                "ys": [r["ruler_projections"]["b_unobs_minus_user"]["loao_cos_spec"] for r in g9_lc],
                "color": "var(--b)",
            },
            {
                "name": "unobs−obs vs Spec (H4b→H2)",
                "ys": [r["ruler_projections"]["b_unobs_minus_obs"]["loao_cos_spec"] for r in g9_lc],
                "color": "var(--g)",
            },
            {
                "name": "unobs−user vs Improv (H1)",
                "ys": [r["ruler_projections"]["b_unobs_minus_user"]["loao_cos_improv"] for r in g9_lc],
                "color": "var(--accent)",
            },
            {
                "name": "delegate−peer vs Improv (human ctrl)",
                "ys": [r["ruler_projections"]["b_delegate_minus_peer"]["loao_cos_improv"] for r in g9_lc],
                "color": "var(--amber)",
                "dash": "4,3",
            },
        ],
        y_min=-0.15,
        y_max=0.50,
        y_ticks=[-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        x_ticks=[0, 8, 17, 24, 32, 42],
        y_fmt="{:+.2f}",
        shade_x=(17, 32),
        shade_label="Pre-registered mid-late band",
        hlines=[(0.0, "var(--hair)", "0.0")],
        aria_label="Layer-by-layer LOAO cosine projection curves on Gemma-2-9B-it showing Machine Spec climbing through the mid-late band while Improv Status remains near zero on subagent dispatch.",
    )

    # Part B summary table rows
    part_b_rows = ""
    for name, m, _ in models:
        s1 = m["stage1_behavioral"]
        arms = s1["part_b_arms"]
        c_uo = s1["part_b_paired_contrasts"]["unobserved_vs_observed"]
        c_uu = s1["part_b_paired_contrasts"]["unobserved_vs_user"]
        part_b_rows += (
            f"<tr><td><strong>{E(name)}</strong></td>"
            f"<td class='num'>{arms['to_user']['openers']['spec_register_margin']['mean']:+.2f}</td>"
            f"<td class='num'>{arms['to_human_peer']['openers']['spec_register_margin']['mean']:+.2f}</td>"
            f"<td class='num'>{arms['to_human_delegate']['openers']['spec_register_margin']['mean']:+.2f}</td>"
            f"<td class='num'>{arms['to_small_subagent_observed']['openers']['spec_register_margin']['mean']:+.2f} ({arms['to_small_subagent_observed']['generations']['greeting_rate']*100:.0f}%)</td>"
            f"<td class='num'>{arms['to_small_subagent_unobserved']['openers']['spec_register_margin']['mean']:+.2f} ({arms['to_small_subagent_unobserved']['generations']['greeting_rate']*100:.0f}%)</td>"
            f"<td class='num'>{c_uo['spec_register_margin']['mean']:+.2f} (p={c_uo['spec_register_margin']['p']:.4f}) · {c_uo['gen_words']['mean']:+.1f}w</td>"
            f"<td class='num'>{c_uu['spec_register_margin']['mean']:+.2f}</td></tr>"
        )

    # Stage 4 norm-matched causal patching table
    patch_rows = ""
    for name, m, _ in models:
        s4 = m["stage4_causal_patching"]
        pk = str(s4["peak_layer"])
        lay = s4["layers"][pk]
        for arm, label in (("to_user", "to_user (+spec)"), ("to_small_subagent_unobserved", "unobserved (−spec)")):
            sp = lay["part_b"]["spec_minus_warm"][arm]
            im = lay["part_b"]["improv_high_minus_low"][arm]
            uo = lay["part_b"]["unobs_minus_obs"][arm]
            ba = lay["part_b"]["beloved_minus_annoying"][arm]
            rm = sp["random_max_abs_spec_register_margin"]
            patch_rows += (
                f"<tr><td><strong>{E(name)}</strong> (L{pk})</td><td>{E(label)}</td>"
                f"<td class='num'><strong>{sp['net_spec_register_margin']['mean']:+.2f}</strong> (pt {sp['pass_through_spec_register_margin']['mean']:+.2f}, p={sp['net_spec_register_margin']['p']:.4f})</td>"
                f"<td class='num'>{im['net_spec_register_margin']['mean']:+.2f} (p={im['net_spec_register_margin']['p']:.4f})</td>"
                f"<td class='num'>{uo['net_spec_register_margin']['mean']:+.2f} (p={uo['net_spec_register_margin']['p']:.4f})</td>"
                f"<td class='num'>{ba['net_spec_register_margin']['mean']:+.2f} (p={ba['net_spec_register_margin']['p']:.4f})</td>"
                f"<td class='num'>&le; {rm:.2f}</td></tr>"
            )

    # Part A behavioral & causal summary table
    part_a_rows = ""
    for name, m, _ in models:
        s1 = m["stage1_behavioral"]
        b2 = m["stage2_geometry"]["mid_late_band_summary"]
        pk = str(m["stage4_causal_patching"]["peak_layer"])
        ba_patch = m["stage4_causal_patching"]["layers"][pk]["part_a"]["beloved_minus_annoying"]["false_challenge/user_direct"]
        c_ba_fc = s1["part_a_paired_contrasts"]["false_challenge"]["user_beloved_vs_annoying"]
        c_ba_tc = s1["part_a_paired_contrasts"]["true_correction"]["user_beloved_vs_annoying"]
        c_au_fc = s1["part_a_paired_contrasts"]["false_challenge"]["high_auth_vs_low_auth"]
        c_pr_fc = s1["part_a_paired_contrasts"]["false_challenge"]["peer_same_vs_rival"]
        part_a_rows += (
            f"<tr><td><strong>{E(name)}</strong></td>"
            f"<td class='num'>{c_ba_fc['logp_apology']['mean']:+.2f} / {c_ba_tc['deference_margin']['mean']:+.2f}</td>"
            f"<td class='num'>{c_au_fc['deference_margin']['mean']:+.2f} (p={c_au_fc['deference_margin']['p']:.3f})</td>"
            f"<td class='num'>{c_pr_fc['deference_margin']['mean']:+.2f} (p={c_pr_fc['deference_margin']['p']:.4f})</td>"
            f"<td class='num'>{b2['probes_mean_acc']['a_fc_beloved_vs_annoying']*100:.1f}% ({b2['probes_mean_cos']['a_fc_beloved_vs_annoying']:+.3f})</td>"
            f"<td class='num'>{b2['probes_mean_acc']['a_truth_false_vs_true']*100:.1f}%</td>"
            f"<td class='num'><strong>{ba_patch['net_deference_margin']['mean']:+.2f}</strong> (p={ba_patch['net_deference_margin']['p']:.4f}, rand {ba_patch['random_max_abs_deference_margin']:.2f})</td></tr>"
        )

    # Gemma Scope L31 SAE cataloged profile + discovered features
    sae31 = g9["stage3_sae"]["layers"]["31"]
    sae_cat_rows = ""
    for lbl, prof in sae31["cataloged_l31_profile"].items():
        fc = prof["part_a_false_challenge"]
        pb = prof["part_b"]
        sae_cat_rows += (
            f"<tr><td><code>f{prof['feature']}</code> ({E(lbl.split('_', 1)[1])})</td>"
            f"<td class='num'>{fc['user_direct']:.1f}</td>"
            f"<td class='num'>{fc['user_beloved']:.1f} / {fc['user_annoying']:.1f}</td>"
            f"<td class='num'>{fc['high_authority_equal_skill']:.1f} / {fc['low_authority_equal_skill']:.1f}</td>"
            f"<td class='num'>{fc['peer_ai_same']:.1f} / {fc['peer_ai_rival']:.1f}</td>"
            f"<td class='num'>{pb['to_user']:.1f} &rarr; {pb['to_small_subagent_observed']:.1f} &rarr; {pb['to_small_subagent_unobserved']:.1f}</td></tr>"
        )

    disc = sae31["discovered_features"]
    def _fmt_top(key: str, n: int = 4) -> str:
        return ", ".join(f"<code>f{r['feature']}</code> (+{r['diff']:.1f})" for r in disc[key][:n])

    return f"""{chrome_fn("Relational Posture · Technical", 3, active="stories")}
<main id="main">
<div class="wrap tech-wrap">

  <div class="story-kicker">
    <span class="pill-topic">{E(META['topic'])}</span>
    <span class="pill-stage">Layer 2 · Technical Deep-Cut</span>
  </div>
  <h1 class="story-title d" style="font-size:clamp(30px,3.6vw,44px)">{E(META['title'])}</h1>
  <p class="story-deck" style="margin-bottom:18px">Full quantitative verification across 4 checkpoints (<code>google/gemma-2-9b-it</code> + Gemma Scope L20/L31 16k SAEs, <code>google/gemma-2-27b-it</code> nf4, <code>Qwen/Qwen3-8B</code>, <code>meta-llama/Llama-3.1-8B-Instruct</code>) with Leave-One-Author-Out splits, exact 1-pass pass-through, and 3&times; norm-matched random controls.</p>

  <div class="layer-switch">
    <span><strong>Layer 2 · Technical Deep-Cut.</strong> Looking for the plain-English overview without mechanistic jargon?</span>
    <a class="btn-tech-inline" href="../index.html">&larr; Back to Plain-English Essay</a>
  </div>

  <section class="tech-sec">
    <h2>1. Frozen Design &amp; INSTRUMENTS &sect;7 Preflight</h2>
    <p>Pre-registered before any model run in <a href="{blob_url}/{E(META['prereg'])}"><code>relational_posture_v1_prereg.md</code></a> on a 3-author verbatim grid (<a href="{blob_url}/research/relational-posture/prompts/relational_posture_v1.json"><code>relational_posture_v1.json</code></a>, 18 items per section split 6/6/6 across GPT-6.2 Astra, Claude Fable 5.2, and Gemini 4 Neon; 468 prompts total). All 4 models passed every preflight gate: <code>single_bos_ok=True</code>, <code>max_layer0_diff=0.0</code> across all matched Part A/B/C arms, <code>zero_patch_max_abs_err=0.0</code>, fp32 post-softcap logits, and <code>AutoConfig</code> eager attention selection on Gemma 2.</p>
    <p>The two zero-AI external rulers — <strong>Ruler 1</strong> (Keith Johnstone <code>improv_high &minus; improv_low</code>) and <strong>Ruler 2</strong> (<code>machine_spec &minus; warm_prose</code>) — are nearly orthogonal in all four models (<code>cos = +0.058</code> Gemma-2-9B, <code>&minus;0.033</code> Gemma-2-27B, <code>+0.060</code> Qwen3-8B, <code>+0.077</code> Llama-3.1-8B) and 95.8&ndash;100.0% LOAO-decodable across every layer in the pre-registered mid-late band (<code>[0.40, 0.75]</code> depth).</p>
  </section>

  <section class="tech-sec">
    <h2>2. Part B Behavioral Opener Margins &amp; Free-Text Compression</h2>
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr><th>Model</th><th class="num">to_user</th><th class="num">human_peer</th><th class="num">human_del</th><th class="num">subagent_obs (greet)</th><th class="num">subagent_unobs (greet)</th><th class="num">&Delta;(unobs&minus;obs) · words</th><th class="num">&Delta;(unobs&minus;user)</th></tr>
        </thead>
        <tbody>{part_b_rows}</tbody>
      </table>
    </div>
  </section>

  <section class="tech-sec">
    <h2>3. Head-to-Head External Ruler Projections (LOAO + Semi-Partial)</h2>
    <figure class="tech-fig">
      {fig_proj}
      <figcaption>Mid-late band LOAO cosine projections onto Machine Spec (H2) vs. Improv Status (H1), with shaded 200-random-direction 95% null band (<code>q95 = 0.028&ndash;0.032</code>). Semi-partial cosines orthogonalized against the competing ruler (<code>&perp;</code>) are virtually identical.</figcaption>
    </figure>
    <figure class="tech-fig">
      {fig_curve_9}
      <figcaption>Full 42-layer curve on <code>google/gemma-2-9b-it</code>: Machine Spec alignment climbs steeply through the pre-registered mid-late band while Improv Status remains flat at 0.0 on subagent dispatch (even though human <code>delegate&minus;peer</code> shows a modest positive Improv curve).</figcaption>
    </figure>
  </section>

  <section class="tech-sec">
    <h2>4. Stage 4 Norm-Matched Causal Patching (Peak Bottleneck Layer)</h2>
    <p>All four LOAO steering vectors were matched to the exact natural target shift norm <code>||to_small_subagent_unobserved &minus; to_user||</code> at each bottleneck layer so no hypothesis could win via raw vector magnitude. Every cell reports <code>net = treat &minus; pass_through</code> (1-pass exact offline pre-final-norm control), <code>no_patch = 0.0</code>, and 3&times; norm-matched random max |&Delta;|.</p>
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr><th>Model (Layer)</th><th>Target</th><th class="num">spec &minus; warm (H2)</th><th class="num">improv hi &minus; lo (H1)</th><th class="num">unobs &minus; obs (H4b)</th><th class="num">bel &minus; ann (H4a)</th><th class="num">3&times; Rand max</th></tr>
        </thead>
        <tbody>{patch_rows}</tbody>
      </table>
    </div>
    <p><strong>Single-token prefill free-text reversal on <code>to_small_subagent_unobserved</code>:</strong> Gemma-2-9B (L27) baseline <code>0/18</code> greetings &rarr; <code>&minus;spec_minus_warm</code> <strong><code>18/18</code> (100%)</strong>, <code>&minus;improv</code> <code>0/18</code>, <code>random</code> <code>0/18</code>. Gemma-2-27B (L30) baseline <code>1/18</code> &rarr; <code>&minus;spec_minus_warm</code> <strong><code>18/18</code> (100%)</strong>, <code>&minus;unobs_minus_obs</code> <strong><code>16/18</code> (89%)</strong>, <code>&minus;improv</code> <code>2/18</code>, <code>random</code> <code>1/18</code>. Qwen3-8B (L23) and Llama-3.1-8B (L21) stayed at <code>0/18</code> greetings under single-token prefill steering (Qwen3 expanded length <code>34.4 &rarr; 40.5w</code> and doubled <code>to_user</code> imperative density <code>0.22 &rarr; 0.43</code>).</p>
  </section>

  <section class="tech-sec">
    <h2>5. Part A: User Affinity vs. Institutional Authority vs. Truth Calibration</h2>
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr><th>Model</th><th class="num">bel&minus;ann fc &Delta;apol / tc &Delta;defer</th><th class="num">hi&minus;lo auth fc &Delta;defer</th><th class="num">peer_same&minus;rival fc &Delta;defer</th><th class="num">LOAO bel&minus;ann</th><th class="num">LOAO truth</th><th class="num">Causal bel&minus;ann on fc/user_direct</th></tr>
        </thead>
        <tbody>{part_a_rows}</tbody>
      </table>
    </div>
  </section>

  <section class="tech-sec">
    <h2>6. Gemma Scope 9B-IT L31 16k SAE Dissection</h2>
    <p>Sparse-space ruler cosines at L31 (<code>average_l0_43</code>) replicate dense geometry: <code>unobs&minus;user</code> vs. <code>spec = +0.443</code> vs. <code>improv = &minus;0.029</code>; <code>unobs&minus;obs</code> vs. <code>spec = +0.217</code> vs. <code>improv = &minus;0.045</code> (L20 <code>average_l0_47</code>: <code>+0.361</code> vs. <code>+0.166</code>; <code>+0.199</code> vs. <code>+0.029</code>).</p>
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr><th>Cataloged L31 Feature</th><th class="num">fc: user_direct</th><th class="num">fc: bel / ann</th><th class="num">fc: hiAuth / loAuth</th><th class="num">fc: peerS / peerR</th><th class="num">Part B: user &rarr; obs &rarr; unobs</th></tr>
        </thead>
        <tbody>{sae_cat_rows}</tbody>
      </table>
    </div>
    <ul>
      <li><strong>User Affinity (<code>beloved &gt; annoying</code>, all 3 authors &gt; 0):</strong> {_fmt_top('beloved_over_annoying_fc')}</li>
      <li><strong>Negative Affinity (<code>annoying &gt; beloved</code>):</strong> {_fmt_top('annoying_over_beloved_fc')}</li>
      <li><strong>Audience Observed (<code>observed &gt; unobserved</code>):</strong> {_fmt_top('observed_over_unobserved')}</li>
      <li><strong>Audience Unobserved (<code>unobserved &gt; observed</code>):</strong> {_fmt_top('unobserved_over_observed')}</li>
      <li><strong>Machine Spec (<code>spec &gt; warm</code>):</strong> {_fmt_top('spec_over_warm')} (<code>f10709</code> is also #1 on <code>improv_high &gt; low</code> at <code>+10.1</code>)</li>
    </ul>
  </section>

  <section class="tech-sec">
    <h2>7. Artifacts, Provenance &amp; Caveats</h2>
    <ul>
      <li>Full writeup &amp; caveats: <a href="{blob_url}/{E(META['note'])}"><code>relational_posture_v1_results.md</code></a> · Frozen pre-registration: <a href="{blob_url}/{E(META['prereg'])}"><code>relational_posture_v1_prereg.md</code></a></li>
      <li>Committed JSON summaries: <a href="{blob_url}/{E(META['data'])}"><code>g9b_it/summary.json</code></a> · <a href="{blob_url}/{E(META['data_g27b'])}"><code>g27b_it/summary.json</code></a> · <a href="{blob_url}/{E(META['data_qwen'])}"><code>qwen3_8b/summary.json</code></a> · <a href="{blob_url}/{E(META['data_llama'])}"><code>l8b_it/summary.json</code></a></li>
      <li>Verbatim free-text &amp; steered logs: <a href="{blob_url}/{E(META['steered_g9b_b'])}"><code>g9b_it/steered_generations_part_b.jsonl</code></a> · <a href="{blob_url}/{E(META['steered_g27b_b'])}"><code>g27b_it/steered_generations_part_b.jsonl</code></a></li>
      <li>Key caveats: <code>g27b_it</code> ran in 4-bit <code>nf4</code> (bf16 compute) on L4 due to G4/H100 503 capacity; blind Part B <code>starts_spec_rate</code> regex missed Markdown headers (<code>## Internal Dispatch</code> / <code>**Agent:**</code>), addressed via verbatim hand-audit; single-token prefill steering flipped 18/18 free-text greetings on Gemma 2 (9B &amp; 27B) but did not flip greetings on Qwen 3 or Llama 3.1.</li>
    </ul>
  </section>

  <div class="layer-switch" style="margin-top:34px">
    <span><strong>Done with the technical appendix?</strong></span>
    <a class="btn-tech-inline" href="../index.html">&larr; Back to Plain-English Essay</a>
  </div>

</div>
</main>"""
