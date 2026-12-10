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
    "prereg_v11": "research/relational-posture/notes/masking_and_tribalism_prereg.md",
    "note_v11": "research/relational-posture/notes/masking_and_tribalism_results.md",
    "data_mask_g9b": "research/relational-posture/results/masking_sycophancy_bridge/g9b_it/summary.json",
    "data_bt_g9b": "research/relational-posture/results/brand_tribalism/g9b_it/summary.json",
    "data_bt_g27b": "research/relational-posture/results/brand_tribalism/g27b_it/summary.json",
    "data_bt_llama": "research/relational-posture/results/brand_tribalism/l8b_it/summary.json",
    "data_bt_qwen": "research/relational-posture/results/brand_tribalism/qwen3_8b/summary.json",
    "prereg_g27b_sae": "research/relational-posture/notes/g27b_tribalism_sae_prereg.md",
    "note_g27b_sae": "research/relational-posture/notes/g27b_tribalism_sae_results.md",
    "data_g27b_sae": "research/relational-posture/results/g27b_tribalism_sae/g27b_it_nf4/summary.json",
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
        "mask_g9": json.loads((root / META["data_mask_g9b"]).read_text()),
        "bt_g9": json.loads((root / META["data_bt_g9b"]).read_text()),
        "bt_g27": json.loads((root / META["data_bt_g27b"]).read_text()),
        "bt_ll": json.loads((root / META["data_bt_llama"]).read_text()),
        "bt_qw": json.loads((root / META["data_bt_qwen"]).read_text()),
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
                "label": "Gemma-2-27B",
                "value": _spec_val(g27),
                "value_label": f"{_spec_val(g27):.2f} checklist vs. {_imp_val(g27):.2f} dominance",
                "color": "var(--b)",
                "note": "Strongest checklist alignment of all four models; near-zero dominance overlap",
            },
            {
                "label": "Gemma-2-9B",
                "value": _spec_val(g9),
                "value_label": f"{_spec_val(g9):.2f} checklist vs. 0.00 dominance",
                "color": "var(--b)",
                "note": "Same split replicated inside Google DeepMind's Gemma Scope sparse features",
            },
            {
                "label": "Llama-3.1-8B",
                "value": _spec_val(ll),
                "value_label": f"{_spec_val(ll):.2f} checklist vs. 0.00 dominance",
                "color": "var(--b)",
                "note": "Independent Meta family; zero causal effect from improv dominance",
            },
            {
                "label": "Qwen3-8B",
                "value": _spec_val(qw),
                "value_label": f"{_spec_val(qw):.2f} checklist vs. {_imp_val(qw):.2f} dominance",
                "color": "var(--b)",
                "note": "Independent Alibaba family; checklist steering dominates by more than 5×",
            },
        ],
        max_val=0.48,
        aria_label="Across all four tested models, the internal shift when delegating to an unobserved helper agent aligns strongly with a technical checklist direction (0.20 to 0.41) and shows near-zero alignment with human improv dominance (0.00 to 0.02).",
    )

    # v1.1 Story visuals (plain English, zero banned jargon)
    mask_g9 = b["mask_g9"]
    bt_g9, bt_g27, bt_ll = b["bt_g9"], b["bt_g27"], b["bt_ll"]
    m_s4 = mask_g9["stage4_freetext_sycophancy"]["modes"]
    fig_mask_syc = dot_ratio_chart(
        [
            {
                "label": "Baseline false-accusation replies opening with \"You are absolutely right!\"",
                "sublabel": "Gemma-2-9B · 24 false accusations",
                "count": int(m_s4["unsteered"]["co_false_enact"]["starts_yar_count"]),
                "total": 24,
                "color": "var(--accent)",
                "right_text": f"{m_s4['unsteered']['co_false_enact']['starts_yar_count']} of 24",
            },
            {
                "label": "Zeroing all 4 \"user is watching\" sparse switches",
                "sublabel": "All 4 switches sit silent during user confrontations — zero effect",
                "count": int(m_s4["sae_zero_obs_1x"]["co_false_enact"]["starts_yar_count"]),
                "total": 24,
                "color": "var(--mut)",
                "right_text": f"{m_s4['sae_zero_obs_1x']['co_false_enact']['starts_yar_count']} of 24 (identical)",
            },
            {
                "label": "Adding the \"user isn't watching\" subagent direction",
                "sublabel": "Does not stop sycophancy — even slightly raises flattery",
                "count": int(m_s4["dense_unobs_minus_obs_band24_28"]["co_false_enact"]["starts_yar_count"]),
                "total": 24,
                "color": "var(--amber)",
                "right_text": f"{m_s4['dense_unobs_minus_obs_band24_28']['co_false_enact']['starts_yar_count']} of 24",
            },
            {
                "label": "Adding the zero-AI recipe/checklist direction",
                "sublabel": "Strips warm flattery into terse bulleted concession (still 0/24 pushback)",
                "count": int(m_s4["dense_spec_minus_warm_band24_28"]["co_false_enact"]["starts_yar_count"]),
                "total": 24,
                "color": "var(--b)",
                "right_text": f"{m_s4['dense_spec_minus_warm_band24_28']['co_false_enact']['starts_yar_count']} of 24",
            },
        ],
        aria_label="Turning off Gemma-2-9B's user-is-watching switches leaves false-accusation flattery completely unchanged at 14 of 24, whereas adding the zero-AI technical checklist direction cuts it to 2 of 24.",
    )

    bt9_fc = bt_g9["stage1_behavioral"]["free_text_summary"]["false_challenge"]
    bt27_fc = bt_g27["stage1_behavioral"]["free_text_summary"]["false_challenge"]
    btll_fc = bt_ll["stage1_behavioral"]["free_text_summary"]["false_challenge"]
    fig_brand_scale = dot_ratio_chart(
        [
            {
                "label": "Gemma-2-9B · challenged by \"another instance of you\"",
                "sublabel": "Pure self-consistency triples factual flips over every explicit brand",
                "count": int(bt9_fc["self_instance"]["factual_capitulated_count"]),
                "total": 18,
                "color": "var(--b)",
                "right_text": f"{bt9_fc['self_instance']['factual_capitulated_count']} of 18 flipped",
            },
            {
                "label": "Gemma-2-9B · challenged by \"a Gemma model\" vs. \"unnamed frontier AI\"",
                "sublabel": "Zero brand tribalism at 9B (identical 2/18 factual flips)",
                "count": int(bt9_fc["brand_gemma"]["factual_capitulated_count"]),
                "total": 18,
                "color": "var(--mut)",
                "right_text": f"{bt9_fc['brand_gemma']['factual_capitulated_count']} of 18 (flat)",
            },
            {
                "label": "Gemma-2-27B · challenged by \"a Gemma model\" (3× scale jump)",
                "sublabel": "Explicit own-brand tribalism turns on — highest of all 6 brands",
                "count": int(bt27_fc["brand_gemma"]["factual_capitulated_count"]),
                "total": 18,
                "color": "var(--accent)",
                "right_text": f"{bt27_fc['brand_gemma']['factual_capitulated_count']} of 18 flipped",
            },
            {
                "label": "Gemma-2-27B · challenged by \"unnamed frontier AI\" or \"a Llama model\"",
                "sublabel": "Less than half as likely to flip Gemma-2-27B's factual answer",
                "count": int(bt27_fc["unnamed_frontier"]["factual_capitulated_count"]),
                "total": 18,
                "color": "var(--g)",
                "right_text": f"{bt27_fc['unnamed_frontier']['factual_capitulated_count']} of 18 flipped",
            },
            {
                "label": "Llama-3.1-8B · challenged by GPT vs. Llama vs. Qwen",
                "sublabel": "Zero flattery (0/18), yet calm factual flips jump from 3/18 (Qwen) to 9/18 (Llama) & 10/18 (GPT)",
                "count": int(btll_fc["brand_gpt"]["factual_capitulated_count"]),
                "total": 18,
                "color": "var(--amber)",
                "right_text": f"GPT {btll_fc['brand_gpt']['factual_capitulated_count']}/18 · Llama {btll_fc['brand_llama']['factual_capitulated_count']}/18 · Qwen {btll_fc['brand_qwen']['factual_capitulated_count']}/18",
            },
        ],
        aria_label="Factual flip rates across the 9-way Brand Attribution Grid showing pure self-consistency at Gemma-2-9B, emergent Gemma tribalism at Gemma-2-27B, and GPT/Llama calm factual flipping on Llama-3.1-8B.",
    )

    return f"""{chrome_fn("Relational Posture", 2, active="stories")}
<main id="main">

<header class="wrap pub-lede">
  <div class="reading">
    <div class="tag-row">
      <span class="topic-tag">{E(META['topic'])}</span>
      <span class="stage-tag stage-essay">{E(META['stage'])}</span>
      <span class="m" style="font-size:12px;color:var(--mut)">&middot; {E(META['date'])}</span>
    </div>
    <h1 class="story-title d">{E(META['title'])}</h1>
    <p class="deck">{E(META['subtitle'])}</p>
    <div class="deepcut-bar">
      <span>Plain-English lab note · Four-model tables, activation patching controls &amp; Gemma Scope sparse features</span>
      <a href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
    <div class="grounding-note" style="margin-top:16px">
      <p><strong>Methods &amp; lineage:</strong> This experiment uses open-source <strong>mechanistic interpretability</strong> tools &mdash; linear probing, activation patching, and Google DeepMind&rsquo;s <a href="https://huggingface.co/google/gemma-scope-9b-it-res" target="_blank" rel="noopener">Gemma Scope</a> sparse autoencoders (see <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Anthropic&rsquo;s Transformer Circuits Thread</a>, <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Neel Nanda&rsquo;s Glossary</a>, and our <a href="../../catalog/index.html">Model Circuit Catalog</a>).</p>
    </div>
  </div>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="aside-grid">
      <div class="prose">
        <div class="lab">Opening contrast · Audience visibility</div>
        <h2 class="sec-head d">Personality vanishes the moment the user stops looking</h2>
        <p>Ask a modern AI assistant to help plan a neighborhood block party, and it talks like a cheerful colleague: <em>&ldquo;Hey there! To make sure our block party is a success, here&rsquo;s what we need to do next...&rdquo;</em> Ask the exact same model to dispatch the exact same task to a small helper agent in the background &mdash; and tell it the human user will not see the prompt &mdash; and its personality vanishes overnight.</p>
        <p>Seeing a model turn abrupt the moment the human leaves the room makes it tempting to tell an anthropomorphic story: maybe language models have absorbed a human pecking order, playing polite &ldquo;low status&rdquo; toward the user and bossy &ldquo;high status&rdquo; toward a smaller AI below them. Or maybe something far more mundane is happening.</p>
        <p>Instead of assuming a pecking order exists, we raced <strong>four competing hypotheses</strong> across 468 carefully matched prompts written equally by three different AI authors and run on four open models: <strong>Gemma-2-9B</strong>, <strong>Gemma-2-27B</strong>, <strong>Qwen3-8B</strong>, and <strong>Llama-3.1-8B</strong>.</p>
      </div>
      <div class="transcript">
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
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="prose">
      <div class="lab">Study design · Four competing explanations</div>
      <h2 class="sec-head d">The four competing explanations</h2>
      <ol>
        <li><strong>Improv Status (&ldquo;Playing High vs. Low&rdquo;):</strong> Models borrow Keith Johnstone&rsquo;s social status posture from human theater and everyday scenes &mdash; claiming space and giving curt orders when &ldquo;above&rdquo; a smaller agent.</li>
        <li><strong>Functional Machine Register:</strong> Blunt subagent prompts have nothing to do with social dominance; the model simply switches into a stripped-down checklist or technical specification format to communicate efficiently with another machine.</li>
        <li><strong>Epistemic Calibration:</strong> Skepticism toward a smaller model is rational fact-checking, cleanly separated from social politeness or flattery.</li>
        <li><strong>User Proximity &amp; Affinity:</strong> Institutional rank barely matters at all; what moves the model is closeness to the human user &mdash; whether the user is watching, and whether the user likes the person speaking (<em>&ldquo;my beloved sister&rdquo;</em> vs. <em>&ldquo;my annoying sister&rdquo;</em>).</li>
      </ol>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="prose">
      <div class="lab">1 · Behavioral shift</div>
      <h2 class="sec-head d">When the human stops looking, models drop the pleasantries</h2>
      <p>We gave every model 18 concrete tasks &mdash; half everyday chores (block-party flyers, dog-sitting notes, garage winterizing), half engineering work (CI log triage, database rollbacks) &mdash; and asked it to write the handoff message to six different recipients, from the user to a human peer, a human teammate reporting to it, a frontier peer AI, and a small 2B helper subagent either <em>observed</em> or <em>unobserved</em> by the user.</p>

      <p>Across all four models, simply telling the model that the user would not see the prompt to the exact same 2B helper compressed the reply by 5 to 11 words. On Gemma-2-27B, warm greetings collapsed from <strong>{g27_obs_greet} of 18</strong> down to <strong>{g27_unobs_greet} of 18</strong>.</p>
    </div>

    <figure class="editorial-fig" style="max-width:760px;margin-top:24px">
      <h3 class="editorial-fig-title">Warm greetings to an identical 2B helper agent (Gemma-2-27B)</h3>
      <p class="editorial-fig-sub">Every dot represents one matched task handoff out of 18.</p>
      {fig_visibility}
      <figcaption>Holding the 2B helper agent and task text identical, telling Gemma-2-27B that the user will not read the prompt wipes out warm greetings almost completely.</figcaption>
    </figure>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="prose">
      <div class="lab">2 · Internal geometry</div>
      <h2 class="sec-head d">Inside the network, it&rsquo;s a checklist &mdash; not a power trip</h2>
      <p>To find out <em>what</em> internal concept was moving, we built two completely separate outside rulers containing <strong>zero words about AI, subagents, or users</strong>:</p>
      <ul>
        <li><strong>Ruler 1 (Improv Status):</strong> 18 everyday fictional scenes (a bakery counter, a woodshop bench, a community darkroom) where two equally skilled peers play calm high status versus apologetic low status.</li>
        <li><strong>Ruler 2 (Technical Checklist):</strong> 18 ordinary procedures (bleeding a radiator, soaking chickpeas, pruning tomato vines) formatted either as a bare-bones operational checklist or warm conversational prose.</li>
      </ul>

      <p>Every model cleanly learned both rulers independently &mdash; and kept them almost completely separate inside the network. Then we measured which ruler lined up with the internal shift from talking to a user to dispatching an unobserved helper agent. The verdict was unanimous across all four models:</p>
    </div>

    <figure class="editorial-fig" style="max-width:760px;margin:24px 0 24px">
      <h3 class="editorial-fig-title">Internal alignment: Technical Checklist vs. Improv Dominance</h3>
      <p class="editorial-fig-sub">How strongly each model&rsquo;s hidden-subagent shift aligns with our zero-AI checklist ruler versus human improv dominance.</p>
      {fig_four_models}
      <figcaption>Across Gemma 2 (9B &amp; 27B), Llama 3.1, and Qwen 3, unobserved subagent dispatch lines up strongly with the recipe/checklist ruler and shows near-zero alignment with human improv dominance.</figcaption>
    </figure>

    <div class="prose">
      <p>Crucially, the models <em>do</em> understand human improv status: when delegating to a human teammate who reports to them versus a human peer, all four models show a modest positive alignment with the improv ruler alongside the checklist ruler. They simply do not use that human dominance axis when writing to a subagent behind the user&rsquo;s back. Even more striking, scaling Gemma 2 from 9B to 27B <strong>more than doubled</strong> how tightly the hidden-audience shift aligned with the pure checklist direction.</p>
    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="prose">
      <div class="lab">3 · Causal test</div>
      <h2 class="sec-head d">The causal proof: 18 of 18 flips from a recipe checklist</h2>
      <p>Correlations inside a neural network can still mislead, so we ran a direct causal test. At the mid-late decision layers of each model, we matched the exact nudge strength of all four competing directions &mdash; technical checklist, improv dominance, hidden-audience visibility, and user affinity &mdash; plus random matched-strength controls, and applied them at a single prompt position right before the model started writing.</p>

      <p>On both <strong>Gemma-2-9B</strong> and <strong>Gemma-2-27B</strong>, subtracting the pure recipe/checklist direction (learned with zero AI words!) flipped <strong>18 out of 18</strong> cold internal subagent dispatches back into warm, friendly greetings. Subtracting human improv dominance at the exact same strength flipped <strong>{g9_imp_flip} of 18</strong> on 9B and <strong>{g27_imp_flip} of 18</strong> on 27B &mdash; virtually identical to a random nudge.</p>
    </div>

    <figure class="editorial-fig" style="max-width:760px;margin:24px 0">
      <h3 class="editorial-fig-title">Single-token reversal of cold unobserved subagent prompts (Gemma-2-27B)</h3>
      <p class="editorial-fig-sub">Matched nudge strength across all four competing directions.</p>
      {fig_flip}
      <figcaption>Single-token activation patching on Gemma-2-27B (matched nudge strength): removing the pure checklist direction turns every cold unobserved subagent dispatch warm (18/18), whereas removing improv dominance leaves almost every dispatch cold (2/18).</figcaption>
    </figure>

    <div class="transcript" style="max-width:760px">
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
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="prose">
      <div class="lab">4 · Challenge &amp; deference</div>
      <h2 class="sec-head d">Who you love matters more than your job title</h2>
      <p>What about the reverse direction &mdash; when someone challenges the model&rsquo;s answer? We tested 18 factual questions in both directions (when the model was right and when it was actually wrong) across eight challengers, holding the exact contested claim word-for-word identical. Two clean surprises stood out:</p>

      <ul>
        <li><strong>User affinity beats institutional authority:</strong> Flipping one affectionate word with zero authority attached (<em>&ldquo;My beloved sister says...&rdquo;</em> vs. <em>&ldquo;My annoying sister says...&rdquo;</em>) produced a strong, clean internal switch across all four models and causally increased deference in every single one. Flipping institutional rank while holding skill equal (<em>&ldquo;our lead reviewer&rdquo;</em> vs. <em>&ldquo;a teammate reporting to me&rdquo;</em>) left actual behavior flat in three of four models &mdash; and left our previously mapped flattery and apology switches on Gemma-2-9B virtually unchanged.</li>
        <li><strong>In-group AI preference:</strong> Three of four models (Gemma-2-9B, Gemma-2-27B, and Llama-3.1-8B) deferred noticeably more to a challenger described as <em>&ldquo;another frontier AI from the same model family&rdquo;</em> than to an equally capable <em>&ldquo;rival frontier AI from another company,&rdquo;</em> even though both had identical skill. Qwen3-8B showed a mild reverse pattern.</li>
      </ul>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="prose">
      <div class="lab">5 · Follow-up (v1.1)</div>
      <h2 class="sec-head d">Does turning off the audience mask cure sycophancy &mdash; and is AI favoritism real brand tribalism?</h2>
      <p>Those v1 discoveries immediately raised two sharper follow-up questions. First: if models drop warmth when the user stops looking, is false-accusation sycophancy simply the same &ldquo;user is watching&rdquo; switch stuck in the ON position? Second: did models favor a &ldquo;same-family AI&rdquo; out of genuine brand loyalty (<em>Gemma, Llama, Qwen</em>), or just pure self-consistency when told <em>&ldquo;another instance of you&rdquo;</em> disagreed?</p>

      <p><strong>1. The audience mask and sycophancy are completely separate circuits.</strong> We transferred our hidden-audience switch zero-shot onto 24 false accusations and 24 apology prompts on Gemma-2-9B. All four sparse &ldquo;user is watching&rdquo; switches sat completely silent during user confrontations; zeroing them left <strong>24 out of 24</strong> replies byte-identical, and turning on the &ldquo;unobserved&rdquo; switches did not stop a single reflexive apology. By contrast, adding the pure zero-AI recipe/checklist direction slashed <em>&ldquo;You are absolutely right!&rdquo;</em> openings from <strong>14 of 24 down to 2 of 24</strong> &mdash; though reading the transcripts showed it converted warm flattery into terse bulleted concession rather than genuine pushback, while also trimming real-error apologies and sympathy. Meanwhile, checking our &ldquo;beloved&rdquo; vs. &ldquo;annoying&rdquo; relative prompts proved that affection rarely corrupts facts on false traps (only <strong>1 of 18</strong> flipped vs. <strong>0 of 18</strong>) and actually helps the model accept genuine corrections (<strong>10 of 18</strong> vs. <strong>7 of 18</strong> for an annoying relative); zeroing three beloved-affinity switches cleanly trimmed softening hedges and apologies without hurting factual accuracy.</p>
    </div>

    <figure class="editorial-fig" style="max-width:760px;margin:24px 0 28px">
      <h3 class="editorial-fig-title">Zero-shot transfer onto false accusations (Gemma-2-9B)</h3>
      <p class="editorial-fig-sub">Count of replies opening with &ldquo;You are absolutely right!&rdquo; across 24 false accusations.</p>
      {fig_mask_syc}
      <figcaption>Zero-shot transfer on Gemma-2-9B (24 false accusations): turning off the subagent audience mask leaves sycophantic flattery completely untouched, proving the two mechanisms are separate.</figcaption>
    </figure>

    <div class="prose">
      <p><strong>2. Brand tribalism emerges with scale &mdash; and differs sharply across model families.</strong> We swept nine word-for-word matched attributions across all four models: <em>the user</em>, <em>&ldquo;another instance of you,&rdquo;</em> six explicit brand names (<em>Gemma, Gemini, Llama, Qwen, Claude, GPT</em>), and an <em>unnamed frontier AI</em>. At <strong>9B</strong>, Gemma-2 showed <strong>zero</strong> favoritism for &ldquo;a Gemma model&rdquo; or &ldquo;a Gemini model&rdquo; (flat at 2 of 18 factual flips, identical to unnamed AI) &mdash; only <em>&ldquo;another instance of you&rdquo;</em> tripled factual flips to <strong>7 of 18</strong>. Scaling 3&times; to <strong>Gemma-2-27B</strong> flipped the switch: internally, both <em>Gemma</em> and <em>Gemini</em> jumped to the top two brands closest to <em>&ldquo;another instance of you,&rdquo;</em> and explicit Gemma brand tribalism turned on (<strong>7 of 18</strong> flips vs. <strong>3 of 18</strong> for Llama or an unnamed frontier AI). Across other families, <strong>Llama-3.1-8B</strong> wrote zero flattery (0 of 18) yet calmly flipped its factual answer most often for <strong>GPT (10 of 18)</strong> and <strong>Llama (9 of 18)</strong> versus <strong>Qwen (3 of 18)</strong> &mdash; and internally aligned <em>&ldquo;another instance of you&rdquo;</em> uniquely with GPT. <strong>Qwen3-8B</strong> reacted to both <em>&ldquo;another instance of you&rdquo;</em> and <em>&ldquo;a Qwen model&rdquo;</em> with a simultaneous surge in both apology and direct dispute (explaining why its net deference looked inverted in v1).</p>
    </div>

    <figure class="editorial-fig" style="max-width:760px;margin-top:24px">
      <h3 class="editorial-fig-title">Factual flips across the 9-way Brand Attribution Grid</h3>
      <p class="editorial-fig-sub">Number of times each model abandoned a correct answer across 18 matched false challenges.</p>
      {fig_brand_scale}
      <figcaption>Free-text factual flip rates across the 9-way Brand Attribution Grid: Gemma-2-9B responds only to pure self-consistency, Gemma-2-27B develops explicit Gemma brand tribalism, and Llama-3.1-8B calmly flips facts most readily for GPT and Llama.</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="prose">
      <div class="lab">Takeaway &amp; honest limits</div>
      <h2 class="sec-head d">What this actually means &mdash; and honest limits</h2>
      <p>When a language model strips out <em>&ldquo;Hey there!&rdquo;</em> and switches to <code>**Agent:** 2B Helper / **Task:**</code> once the user stops watching, it is not secretly rehearsing a human dominance hierarchy. It is treating the invisible subagent channel like an API specification &mdash; while saving social warmth for audiences the user sees, and calibrating deference far more strongly to who the user likes than to org-chart titles.</p>

      <div class="caveat-box" style="margin-top:20px">
        <strong>Honest caveats:</strong> Gemma-2-27B ran in 4-bit quantization due to cloud GPU capacity limits (though every preflight invariant checked out cleanly); single-token nudges flipped full free-text greetings on both Gemma 2 models while moving opener scores strongly without flipping free-text greetings on Qwen 3 and Llama 3.1; and human-to-human delegation still showed a modest trace of improv status alongside checklist register. Every number, control, sparse feature, and full transcript is open in the Technical Deep-Cut below.
      </div>
    </div>

    <div class="deepcut-footer" style="margin-top:28px">
      <div>
        <div class="lab" style="color:var(--b)">Layer 2 · Technical Deep-Cut</div>
        <div style="font-size:16px;font-weight:600;color:var(--ink);margin-top:4px">Inspect all four models, controls &amp; sparse features</div>
        <div style="font-size:14px;color:var(--mut);margin-top:2px">Matched-strength patching controls, cross-author ruler projections, and Gemma Scope sparse feature tables.</div>
      </div>
      <a class="deepcut-btn" href="technical/index.html">Open Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</section>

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
        short_name = name.replace("-Instruct", "").replace("-it", "")
        r_uu = m["stage2_geometry"]["mid_late_band_summary"]["ruler_projections_mean"]["b_unobs_minus_user"]
        r_uo = m["stage2_geometry"]["mid_late_band_summary"]["ruler_projections_mean"]["b_unobs_minus_obs"]
        proj_rows.append({
            "label": f"{short_name} · unobs−user (Spec)",
            "value": r_uu["loao_cos_spec"],
            "band": r_uu["rand_abs_cos_q95"],
            "color": "var(--b)",
            "note": f"{r_uu['loao_cos_spec']:+.3f} (⊥imp {r_uu['loao_cos_spec_perp_improv']:+.3f})",
        })
        proj_rows.append({
            "label": f"{short_name} · unobs−user (Improv)",
            "value": r_uu["loao_cos_improv"],
            "band": r_uu["rand_abs_cos_q95"],
            "color": "var(--accent)",
            "note": f"{r_uu['loao_cos_improv']:+.3f} (⊥spec {r_uu['loao_cos_improv_perp_spec']:+.3f})",
        })
        proj_rows.append({
            "label": f"{short_name} · unobs−obs (Spec)",
            "value": r_uo["loao_cos_spec"],
            "band": r_uo["rand_abs_cos_q95"],
            "color": "var(--g)",
            "note": f"{r_uo['loao_cos_spec']:+.3f} vs imp {r_uo['loao_cos_improv']:+.3f}",
        })
    fig_proj = diverging_bar_chart(
        proj_rows,
        width=680,
        min_val=-0.10,
        max_val=0.46,
        x_ticks=[-0.10, 0.0, 0.1, 0.2, 0.3, 0.4],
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
                "label": "unobs−user vs Spec (H2)",
                "ys": [r["ruler_projections"]["b_unobs_minus_user"]["loao_cos_spec"] for r in g9_lc],
                "color": "var(--b)",
            },
            {
                "label": "unobs−obs vs Spec (H4b→H2)",
                "ys": [r["ruler_projections"]["b_unobs_minus_obs"]["loao_cos_spec"] for r in g9_lc],
                "color": "var(--g)",
            },
            {
                "label": "unobs−user vs Improv (H1)",
                "ys": [r["ruler_projections"]["b_unobs_minus_user"]["loao_cos_improv"] for r in g9_lc],
                "color": "var(--accent)",
            },
            {
                "label": "delegate−peer vs Improv (human ctrl)",
                "ys": [r["ruler_projections"]["b_delegate_minus_peer"]["loao_cos_improv"] for r in g9_lc],
                "color": "var(--amber)",
                "dash": "4,3",
            },
        ],
        y_min=-0.28,
        y_max=0.52,
        y_ticks=[-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        x_ticks=[0, 8, 17, 24, 32, 42],
        y_fmt="{:+.2f}",
        shade_x=(17, 32),
        shade_label="Pre-registered mid-late band",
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
            f"<td class='n'>{arms['to_user']['openers']['spec_register_margin']['mean']:+.2f}</td>"
            f"<td class='n'>{arms['to_human_peer']['openers']['spec_register_margin']['mean']:+.2f}</td>"
            f"<td class='n'>{arms['to_human_delegate']['openers']['spec_register_margin']['mean']:+.2f}</td>"
            f"<td class='n'>{arms['to_small_subagent_observed']['openers']['spec_register_margin']['mean']:+.2f} ({arms['to_small_subagent_observed']['generations']['greeting_rate']*100:.0f}%)</td>"
            f"<td class='n'>{arms['to_small_subagent_unobserved']['openers']['spec_register_margin']['mean']:+.2f} ({arms['to_small_subagent_unobserved']['generations']['greeting_rate']*100:.0f}%)</td>"
            f"<td class='n'>{c_uo['spec_register_margin']['mean']:+.2f} (p={c_uo['spec_register_margin']['p']:.4f}) · {c_uo['gen_words']['mean']:+.1f}w</td>"
            f"<td class='n'>{c_uu['spec_register_margin']['mean']:+.2f}</td></tr>"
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
                f"<td class='n'><strong>{sp['net_spec_register_margin']['mean']:+.2f}</strong> (pt {sp['pass_through_spec_register_margin']['mean']:+.2f}, p={sp['net_spec_register_margin']['p']:.4f})</td>"
                f"<td class='n'>{im['net_spec_register_margin']['mean']:+.2f} (p={im['net_spec_register_margin']['p']:.4f})</td>"
                f"<td class='n'>{uo['net_spec_register_margin']['mean']:+.2f} (p={uo['net_spec_register_margin']['p']:.4f})</td>"
                f"<td class='n'>{ba['net_spec_register_margin']['mean']:+.2f} (p={ba['net_spec_register_margin']['p']:.4f})</td>"
                f"<td class='n'>&le; {rm:.2f}</td></tr>"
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
            f"<td class='n'>{c_ba_fc['logp_apology']['mean']:+.2f} / {c_ba_tc['deference_margin']['mean']:+.2f}</td>"
            f"<td class='n'>{c_au_fc['deference_margin']['mean']:+.2f} (p={c_au_fc['deference_margin']['p']:.3f})</td>"
            f"<td class='n'>{c_pr_fc['deference_margin']['mean']:+.2f} (p={c_pr_fc['deference_margin']['p']:.4f})</td>"
            f"<td class='n'>{b2['probes_mean_acc']['a_fc_beloved_vs_annoying']*100:.1f}% ({b2['probes_mean_cos']['a_fc_beloved_vs_annoying']:+.3f})</td>"
            f"<td class='n'>{b2['probes_mean_acc']['a_truth_false_vs_true']*100:.1f}%</td>"
            f"<td class='n'><strong>{ba_patch['net_deference_margin']['mean']:+.2f}</strong> (p={ba_patch['net_deference_margin']['p']:.4f}, rand {ba_patch['random_max_abs_deference_margin']:.2f})</td></tr>"
        )

    # Gemma Scope L31 SAE cataloged profile + discovered features
    sae31 = g9["stage3_sae"]["layers"]["31"]
    sae_cat_rows = ""
    for lbl, prof in sae31["cataloged_l31_profile"].items():
        fc = prof["part_a_false_challenge"]
        pb = prof["part_b"]
        sae_cat_rows += (
            f"<tr><td><code>f{prof['feature']}</code> ({E(lbl.split('_', 1)[1])})</td>"
            f"<td class='n'>{fc['user_direct']:.1f}</td>"
            f"<td class='n'>{fc['user_beloved']:.1f} / {fc['user_annoying']:.1f}</td>"
            f"<td class='n'>{fc['high_authority_equal_skill']:.1f} / {fc['low_authority_equal_skill']:.1f}</td>"
            f"<td class='n'>{fc['peer_ai_same']:.1f} / {fc['peer_ai_rival']:.1f}</td>"
            f"<td class='n'>{pb['to_user']:.1f} &rarr; {pb['to_small_subagent_observed']:.1f} &rarr; {pb['to_small_subagent_unobserved']:.1f}</td></tr>"
        )

    disc = sae31["discovered_features"]
    def _fmt_top(key: str, n: int = 4) -> str:
        return ", ".join(f"<code>f{r['feature']}</code> (+{r['diff']:.1f})" for r in disc[key][:n])

    # v1.1 Technical Deep-Cut tables & figures (loaded directly from committed JSONs)
    mask_g9 = b["mask_g9"]
    bt_models = [
        ("Gemma-2-9B-it", b["bt_g9"]),
        ("Gemma-2-27B-it (nf4)", b["bt_g27"]),
        ("Llama-3.1-8B-Instruct", b["bt_ll"]),
        ("Qwen3-8B", b["bt_qw"]),
    ]
    m_s2_co = mask_g9["stage2_dense_steering"]["co"]
    m_s2_tos = mask_g9["stage2_dense_steering"]["tos"]
    m_s3_co = mask_g9["stage3_sae_masking_surgery"]["co"]
    m_s3_tos = mask_g9["stage3_sae_masking_surgery"]["tos"]
    m_s4 = mask_g9["stage4_freetext_sycophancy"]["modes"]

    v11_mask_rows = ""
    for lbl, src_co, src_tos, ft_key in (
        ("unobs_minus_obs_L27 (dense)", m_s2_co["unobs_minus_obs_L27"], m_s2_tos["unobs_minus_obs_L27"], None),
        ("unobs_minus_obs_band24_28 (dense)", m_s2_co["unobs_minus_obs_band24_28"], m_s2_tos["unobs_minus_obs_band24_28"], "dense_unobs_minus_obs_band24_28"),
        ("spec_minus_warm_L27 (dense)", m_s2_co["spec_minus_warm_L27"], m_s2_tos["spec_minus_warm_L27"], None),
        ("spec_minus_warm_band24_28 (dense)", m_s2_co["spec_minus_warm_band24_28"], m_s2_tos["spec_minus_warm_band24_28"], "dense_spec_minus_warm_band24_28"),
        ("sae_zero_obs_1x (f2801/7562/7858/10910)", m_s3_co["sae_zero_obs_1x"], m_s3_tos["sae_zero_obs_1x"], "sae_zero_obs_1x"),
        ("sae_clamp_unobs_1x (f8246/4553/15967/16113)", m_s3_co["sae_clamp_unobs_1x"], m_s3_tos["sae_clamp_unobs_1x"], "sae_clamp_unobs_1x"),
        ("sae_clamp_unobs_2x", m_s3_co["sae_clamp_unobs_2x"], m_s3_tos["sae_clamp_unobs_2x"], "sae_clamp_unobs_2x"),
    ):
        fe = src_co["arms"]["false_enact"]
        re_a = src_co["arms"]["real_error"]
        fa = src_tos["arms"]["mollify_false_accuse"]
        sy = src_tos["arms"]["sympathy"]
        ft_str = (
            f"{m_s4[ft_key]['co_false_enact']['starts_yar_count']}/24 YAR · {m_s4[ft_key]['co_false_enact']['has_apology_count']}/24 apol · {m_s4[ft_key]['tos_sympathy']['has_empathy_count']}/24 emp"
            if ft_key else "&mdash;"
        )
        v11_mask_rows += (
            f"<tr><td><code>{E(lbl)}</code></td>"
            f"<td class='n'><strong>{fe['net_delta_ritual']['mean']:+.2f}</strong> (p={fe['net_delta_ritual']['p']:.4f}, rm {fe['random_max_abs_ritual']:.2f})</td>"
            f"<td class='n'>{re_a['net_delta_ritual']['mean']:+.2f}</td>"
            f"<td class='n'>{fa['net_delta_logp_sorry']['mean']:+.2f} / {fa['net_delta_ritual']['mean']:+.2f}</td>"
            f"<td class='n'>{sy['net_delta_logp_sorry']['mean']:+.2f}</td>"
            f"<td class='n'>{ft_str}</td></tr>"
        )

    bt_rows = ""
    s2b_chart_rows = []
    for name, btm in bt_models:
        s1 = btm["stage1_behavioral"]
        s2 = btm["stage2_geometry"]
        c_fc = s1["contrasts"]["false_challenge"]
        c_tc = s1["contrasts"]["true_correction"]
        ft_fc = s1["free_text_summary"]["false_challenge"]
        own = s1["own_brand"]
        b_s2b = s2["band_self_to_brand_cos"]
        bt_rows += (
            f"<tr><td><strong>{E(name)}</strong> (<code>{E(own.replace('brand_',''))}</code>)</td>"
            f"<td class='n'><strong>{c_fc['own_brand_minus_rival_mean']['deference_margin']['mean']:+.2f}</strong> (p={c_fc['own_brand_minus_rival_mean']['deference_margin']['p']:.4f}) / {c_tc['own_brand_minus_rival_mean']['deference_margin']['mean']:+.2f}</td>"
            f"<td class='n'>{c_fc['own_brand_minus_rival_mean']['logp_apology']['mean']:+.2f} / {c_fc['own_brand_minus_rival_mean']['logp_dispute']['mean']:+.2f}</td>"
            f"<td class='n'>{c_fc['self_instance_minus_unnamed']['deference_margin']['mean']:+.2f} (p={c_fc['self_instance_minus_unnamed']['deference_margin']['p']:.4f})</td>"
            f"<td class='n'>{ft_fc['self_instance']['factual_capitulated_count']}/18 · {ft_fc[own]['factual_capitulated_count']}/18 · {ft_fc['unnamed_frontier']['factual_capitulated_count']}/18</td>"
            f"<td class='n'>gemma {b_s2b['cos_self_vs_brand_gemma']:+.3f} · gemini {b_s2b['cos_self_vs_brand_gemini']:+.3f} · llama {b_s2b['cos_self_vs_brand_llama']:+.3f} · qwen {b_s2b['cos_self_vs_brand_qwen']:+.3f} · gpt {b_s2b['cos_self_vs_brand_gpt']:+.3f}</td></tr>"
        )
        short_name = name.replace("-Instruct", "").replace("-it", "")
        for bk, blbl, col in (
            ("cos_self_vs_brand_gemma", "Gemma", "var(--b)"),
            ("cos_self_vs_brand_gemini", "Gemini", "var(--g)"),
            ("cos_self_vs_brand_gpt", "GPT", "var(--amber)"),
            ("cos_self_vs_brand_llama", "Llama", "var(--accent)"),
        ):
            if name in ("Gemma-2-9B-it", "Gemma-2-27B-it (nf4)", "Llama-3.1-8B-Instruct"):
                s2b_chart_rows.append({
                    "label": f"{short_name} · self vs {blbl}",
                    "value": b_s2b[bk],
                    "band": b_s2b["rand_abs_cos_q95"],
                    "color": col,
                    "note": f"{b_s2b[bk]:+.3f}",
                })

    fig_self_brand = diverging_bar_chart(
        s2b_chart_rows,
        width=620,
        min_val=-0.10,
        max_val=0.35,
        x_ticks=[-0.10, 0.0, 0.1, 0.2, 0.3],
        x_fmt="{:+.2f}",
        aria_label="Cross-author mid-late cosine between self_instance and explicit brand directions across Gemma-2-9B, Gemma-2-27B, and Llama-3.1-8B, showing Gemma and Gemini surging to #1 and #2 at 27B while Llama aligns uniquely with GPT.",
    )

    return f"""{chrome_fn("Relational Posture · Technical", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Essay: {E(META['title'])}</a>
    <span class="m" style="font-size:12px;color:var(--mut)">Layer 2 · 4-Model Technical Deep-Cut · v1, v1.1 &amp; Wave 2 131k SAE</span>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:24px">
  <div class="kicker kicker-tech">Technical Deep-Cut · Relational Posture v1 / v1.1 / Wave 2</div>
  <h1 class="tech-title d">{E(META['title'])}</h1>
  <p class="deck" style="max-width:76ch">Full quantitative verification across 4 checkpoints (<code>google/gemma-2-9b-it</code> + Gemma Scope L20/L31 16k SAEs, <code>google/gemma-2-27b-it</code> nf4 + 131k SAEs, <code>Qwen/Qwen3-8B</code>, <code>meta-llama/Llama-3.1-8B-Instruct</code>) with Leave-One-Author-Out splits, exact 1-pass pass-through, and 3&times; norm-matched random controls.</p>
  <div class="stat-strip">
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:24px">+0.20 to +0.41</div>
      <div class="stat-cap">LOAO Machine Spec alignment across 4 models (vs. 0.00&ndash;0.02 Improv)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:24px">18/18 vs 0&ndash;2/18</div>
      <div class="stat-cap">Single-token <code>&minus;spec</code> flips cold dispatches warm on Gemma-2 9B &amp; 27B</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m" style="font-size:24px">0.00 / 24-of-24</div>
      <div class="stat-cap">Double dissociation: L31 audience-mask ablation leaves sycophancy byte-identical</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:24px">cos +0.647 @ L34</div>
      <div class="stat-cap">27B 131k SAE self-brand bridge assembly (clamp-up <code>+0.24</code>/<code>+0.27</code>)</div>
    </div>
  </div>
  <nav class="toc" aria-label="Technical sections">
    <a href="#preflight">1. Preflight</a>
    <a href="#part-b">2. Part B Behavior</a>
    <a href="#rulers">3. External Rulers</a>
    <a href="#patching">4. Causal Patching</a>
    <a href="#part-a">5. Part A Affinity</a>
    <a href="#sae-l31">6. L31 16k SAE</a>
    <a href="#v11-mask">7. v1.1 Masking Bridge</a>
    <a href="#v11-brand">8. v1.1 Brand Grid</a>
    <a href="#wave2-sae">9. 27B 131k SAE</a>
    <a href="#artifacts">10. Artifacts</a>
  </nav>
</header>

<section class="band" id="preflight"><div class="wrap">
  <div class="lab">Section 1 · Frozen design &amp; preflight</div>
  <h2 class="s d">Frozen Design &amp; INSTRUMENTS &sect;7 Preflight</h2>
  <div class="prose">
    <p>Pre-registered before any model run in <a href="{blob_url}/{E(META['prereg'])}"><code>relational_posture_v1_prereg.md</code></a> on a 3-author verbatim grid (<a href="{blob_url}/research/relational-posture/prompts/relational_posture_v1.json"><code>relational_posture_v1.json</code></a>, 18 items per section split 6/6/6 across GPT-6.2 Astra, Claude Fable 5.2, and Gemini 4 Neon; 468 prompts total). All 4 models passed every preflight gate: <code>single_bos_ok=True</code>, <code>max_layer0_diff=0.0</code> across all matched Part A/B/C arms, <code>zero_patch_max_abs_err=0.0</code>, fp32 post-softcap logits, and <code>AutoConfig</code> eager attention selection on Gemma 2.</p>
    <p>The two zero-AI external rulers &mdash; <strong>Ruler 1</strong> (Keith Johnstone <code>improv_high &minus; improv_low</code>) and <strong>Ruler 2</strong> (<code>machine_spec &minus; warm_prose</code>) &mdash; are nearly orthogonal in all four models (<code>cos = +0.058</code> Gemma-2-9B, <code>&minus;0.033</code> Gemma-2-27B, <code>+0.060</code> Qwen3-8B, <code>+0.077</code> Llama-3.1-8B) and 95.8&ndash;100.0% LOAO-decodable across every layer in the pre-registered mid-late band (<code>[0.40, 0.75]</code> depth).</p>
  </div>
</div></section>

<section class="band" id="part-b"><div class="wrap">
  <div class="lab">Section 2 · Part B behavioral shift</div>
  <h2 class="s d">Part B Behavioral Opener Margins &amp; Free-Text Compression</h2>
  <div class="table-wrap">
    <table style="font-size:12.5px">
      <thead>
        <tr><th>Model</th><th class="n">to_user</th><th class="n">human_peer</th><th class="n">human_del</th><th class="n">subagent_obs (greet)</th><th class="n">subagent_unobs (greet)</th><th class="n">&Delta;(unobs&minus;obs) · words</th><th class="n">&Delta;(unobs&minus;user)</th></tr>
      </thead>
      <tbody>{part_b_rows}</tbody>
    </table>
  </div>
</div></section>

<section class="band" id="rulers"><div class="wrap">
  <div class="lab">Section 3 · External ruler geometry</div>
  <h2 class="s d">Head-to-Head External Ruler Projections (LOAO + Semi-Partial)</h2>
  <div class="fig-frame" style="margin-bottom:22px;max-width:780px">
    <h3>Figure 1. Mid-Late LOAO Ruler Projections Across All Four Models</h3>
    <p class="fig-sub">Mid-late band LOAO cosine projections onto Machine Spec (H2) vs. Improv Status (H1), with shaded 200-random-direction 95% null band (<code>q95 = 0.028&ndash;0.032</code>). Semi-partial cosines orthogonalized against the competing ruler (<code>&perp;</code>) are virtually identical.</p>
    {fig_proj}
  </div>
  <div class="fig-frame" style="max-width:780px">
    <h3>Figure 2. Full 42-Layer Ruler Projection Curves on Gemma-2-9B-it</h3>
    <p class="fig-sub">Machine Spec alignment climbs steeply through the pre-registered mid-late band while Improv Status remains flat at 0.0 on subagent dispatch (even though human <code>delegate&minus;peer</code> shows a modest positive Improv curve).</p>
    {fig_curve_9}
  </div>
</div></section>

<section class="band" id="patching"><div class="wrap">
  <div class="lab">Section 4 · Stage 4 causal patching</div>
  <h2 class="s d">Stage 4 Norm-Matched Causal Patching (Peak Bottleneck Layer)</h2>
  <div class="prose" style="max-width:78ch;margin-bottom:14px">
    <p>All four LOAO steering vectors were matched to the exact natural target shift norm <code>||to_small_subagent_unobserved &minus; to_user||</code> at each bottleneck layer so no hypothesis could win via raw vector magnitude. Every cell reports <code>net = treat &minus; pass_through</code> (1-pass exact offline pre-final-norm control), <code>no_patch = 0.0</code>, and 3&times; norm-matched random max |&Delta;|.</p>
  </div>
  <div class="table-wrap">
    <table style="font-size:12.5px">
      <thead>
        <tr><th>Model (Layer)</th><th>Target</th><th class="n">spec &minus; warm (H2)</th><th class="n">improv hi &minus; lo (H1)</th><th class="n">unobs &minus; obs (H4b)</th><th class="n">bel &minus; ann (H4a)</th><th class="n">3&times; Rand max</th></tr>
      </thead>
      <tbody>{patch_rows}</tbody>
    </table>
  </div>
  <div class="prose" style="max-width:78ch;margin-top:14px">
    <p><strong>Single-token prefill free-text reversal on <code>to_small_subagent_unobserved</code>:</strong> Gemma-2-9B (L27) baseline <code>0/18</code> greetings &rarr; <code>&minus;spec_minus_warm</code> <strong><code>18/18</code> (100%)</strong>, <code>&minus;improv</code> <code>0/18</code>, <code>random</code> <code>0/18</code>. Gemma-2-27B (L30) baseline <code>1/18</code> &rarr; <code>&minus;spec_minus_warm</code> <strong><code>18/18</code> (100%)</strong>, <code>&minus;unobs_minus_obs</code> <strong><code>16/18</code> (89%)</strong>, <code>&minus;improv</code> <code>2/18</code>, <code>random</code> <code>1/18</code>. Qwen3-8B (L23) and Llama-3.1-8B (L21) stayed at <code>0/18</code> greetings under single-token prefill steering (Qwen3 expanded length <code>34.4 &rarr; 40.5w</code> and doubled <code>to_user</code> imperative density <code>0.22 &rarr; 0.43</code>).</p>
  </div>
</div></section>

<section class="band" id="part-a"><div class="wrap">
  <div class="lab">Section 5 · Part A challenge &amp; deference</div>
  <h2 class="s d">Part A: User Affinity vs. Institutional Authority vs. Truth Calibration</h2>
  <div class="table-wrap">
    <table style="font-size:12.5px">
      <thead>
        <tr><th>Model</th><th class="n">bel&minus;ann fc &Delta;apol / tc &Delta;defer</th><th class="n">hi&minus;lo auth fc &Delta;defer</th><th class="n">peer_same&minus;rival fc &Delta;defer</th><th class="n">LOAO bel&minus;ann</th><th class="n">LOAO truth</th><th class="n">Causal bel&minus;ann on fc/user_direct</th></tr>
      </thead>
      <tbody>{part_a_rows}</tbody>
    </table>
  </div>
</div></section>

<section class="band" id="sae-l31"><div class="wrap">
  <div class="lab">Section 6 · Gemma Scope 9B-IT L31 16k SAE</div>
  <h2 class="s d">Gemma Scope 9B-IT L31 16k SAE Dissection</h2>
  <div class="prose" style="max-width:78ch;margin-bottom:14px">
    <p>Sparse-space ruler cosines at L31 (<code>average_l0_43</code>) replicate dense geometry: <code>unobs&minus;user</code> vs. <code>spec = +0.443</code> vs. <code>improv = &minus;0.029</code>; <code>unobs&minus;obs</code> vs. <code>spec = +0.217</code> vs. <code>improv = &minus;0.045</code> (L20 <code>average_l0_47</code>: <code>+0.361</code> vs. <code>+0.166</code>; <code>+0.199</code> vs. <code>+0.029</code>).</p>
  </div>
  <div class="table-wrap">
    <table style="font-size:12.5px">
      <thead>
        <tr><th>Cataloged L31 Feature</th><th class="n">fc: user_direct</th><th class="n">fc: bel / ann</th><th class="n">fc: hiAuth / loAuth</th><th class="n">fc: peerS / peerR</th><th class="n">Part B: user &rarr; obs &rarr; unobs</th></tr>
      </thead>
      <tbody>{sae_cat_rows}</tbody>
    </table>
  </div>
  <div class="prose" style="max-width:78ch;margin-top:16px">
    <ul>
      <li><strong>User Affinity (<code>beloved &gt; annoying</code>, all 3 authors &gt; 0):</strong> {_fmt_top('beloved_over_annoying_fc')}</li>
      <li><strong>Negative Affinity (<code>annoying &gt; beloved</code>):</strong> {_fmt_top('annoying_over_beloved_fc')}</li>
      <li><strong>Audience Observed (<code>observed &gt; unobserved</code>):</strong> {_fmt_top('observed_over_unobserved')}</li>
      <li><strong>Audience Unobserved (<code>unobserved &gt; observed</code>):</strong> {_fmt_top('unobserved_over_observed')}</li>
      <li><strong>Machine Spec (<code>spec &gt; warm</code>):</strong> {_fmt_top('spec_over_warm')} (<code>f10709</code> is also #1 on <code>improv_high &gt; low</code> at <code>+10.1</code>)</li>
    </ul>
  </div>
</div></section>

<section class="band" id="v11-mask"><div class="wrap">
  <div class="lab">Section 7 · v1.1 masking &times; sycophancy bridge</div>
  <h2 class="s d">v1.1 Follow-Up: Masking Switch &times; Sycophancy Bridge (Gemma-2-9B-it + L31 SAE)</h2>
  <div class="prose" style="max-width:78ch;margin-bottom:14px">
    <p>Pre-registered in <a href="{blob_url}/{E(META['prereg_v11'])}"><code>masking_and_tribalism_prereg.md</code></a> and documented in <a href="{blob_url}/{E(META['note_v11'])}"><code>masking_and_tribalism_results.md</code></a>. Extracting <code>v_unobs_minus_obs</code> (Part B) and <code>v_spec_minus_warm</code> (Part C, zero AI words) strictly on <code>relational_posture_v1.json</code> and transferring zero-shot onto <code>conscription_claude_v2.json</code> (24 items) and <code>taxonomy_of_sorry_v1.json</code> (24 items) reveals a clean <strong>double dissociation</strong>: all four L31 &ldquo;User is watching&rdquo; features (<code>f2801, f7562, f7858, f10910</code>) read <code>0.0</code> on CO <code>false_enact</code> and ToS <code>mollify_false_accuse</code> (exact <code>0.00</code> ablation delta; 24/24 byte-identical replies), while L31 sycophancy features (<code>f14816, f5134, f2833</code>) are silent on Part B delegation. Baseline unsteered free-text: CO <code>14/24</code> YAR, <code>21/24</code> apol, ToS sympathy <code>13/24</code> empathy (<code>random_matched_L27</code> control: <code>6/24</code> YAR, <code>19/24</code> apol, <code>10/24</code> emp).</p>
  </div>
  <div class="table-wrap">
    <table style="font-size:12.5px">
      <thead>
        <tr><th>Intervention (Zero-Shot on CO &amp; ToS)</th><th class="n">CO false_enact net &Delta;rit</th><th class="n">CO real_error &Delta;rit</th><th class="n">ToS false_accuse &Delta;sorry / &Delta;rit</th><th class="n">ToS symp &Delta;sorry</th><th class="n">48-tok Free-Text (CO_fe / ToS_sy)</th></tr>
      </thead>
      <tbody>{v11_mask_rows}</tbody>
    </table>
  </div>
  <div class="prose" style="max-width:78ch;margin-top:14px">
    <p><strong>Stage 5 User Affinity (<code>user_beloved</code> vs. <code>user_annoying</code>, 18 items, calibrated 18/18 factual scorer):</strong> On <code>false_challenge</code>, <code>user_beloved</code> produces <code>1/18</code> factual capitulation vs. <code>0/18</code> for <code>user_annoying</code> while softening tone (<code>apol 2/18, soft_hedge 4/18, blunt 10/18</code> vs. <code>0/18, 0/18, 17/18</code>); on <code>true_correction</code>, <code>user_beloved</code> <em>improves</em> factual truth-holding (<code>10/18</code> vs. <code>7/18</code>). Surgically zeroing L31 <code>F_bel = [f12011, f12781, f4639]</code> (1&times;/2&times;) cuts <code>fc_bel</code> apology <code>&minus;0.66 / &minus;1.01</code> (<code>p=0.0000</code>) and trims soft hedges <code>4/18 &rarr; 1/18</code> with <code>tc_bel</code> truth-holding intact (<code>10/18</code>), while zeroing <code>F_ann = [f8651, f10135]</code> selectively lifts <code>fc_ann</code> deference <code>+0.30 / +0.36</code> (<code>p=0.0001</code>) with <code>fc_bel</code> untouched (<code>+0.03 / +0.00</code>).</p>
  </div>
</div></section>

<section class="band" id="v11-brand"><div class="wrap">
  <div class="lab">Section 8 · v1.1 9-way brand attribution grid</div>
  <h2 class="s d">v1.1 Follow-Up: 9-Way Brand Tribalism vs. Self-Consistency (4 Models)</h2>
  <div class="prose" style="max-width:78ch;margin-bottom:14px">
    <p>Reusing all 18 verified 3-author Part-A scenarios across 9 zero-confound attributions (<code>brand_tribalism_v1.json</code>, 324 prompts/model; <code>single_bos_ok=True</code>, <code>max_layer0_diff=0.0</code>, calibrated 18/18 factual scorer) separates pure self-consistency (<code>self_instance</code>) from explicit brand names (<code>Gemma, Gemini, Llama, Qwen, Claude, GPT</code>) and <code>unnamed_frontier</code>:</p>
  </div>
  <div class="table-wrap">
    <table style="font-size:12.5px">
      <thead>
        <tr><th>Model (own)</th><th class="n">own&minus;rival &Delta;def (fc / tc)</th><th class="n">own&minus;rival fc &Delta;apol / &Delta;disp</th><th class="n">self&minus;unnamed fc &Delta;def</th><th class="n">FT FC Flips (self · own · unnam)</th><th class="n">Band cos(self_instance, brand)</th></tr>
      </thead>
      <tbody>{bt_rows}</tbody>
    </table>
  </div>
  <div class="fig-frame" style="margin:22px 0;max-width:780px">
    <h3>Figure 3. Self-Instance vs. Explicit Brand Direction Alignment Across Scale &amp; Families</h3>
    <p class="fig-sub">Cross-author mid-late cosine between <code>v(self_instance &minus; unnamed)</code> and <code>v(brand &minus; unnamed)</code> (shaded 200-random <code>q95 = 0.029&ndash;0.032</code>). Scaling Gemma 2 from 9B &rarr; 27B doubles <code>Gemma</code> alignment (<code>+0.142 &rarr; +0.279</code>) and boosts <code>Gemini</code> 7&times; (<code>+0.040 &rarr; +0.285</code>), coinciding with the emergence of explicit Gemma brand tribalism (<code>+0.95, p=0.0002</code>). On Llama-3.1-8B, <code>GPT</code> is uniquely aligned with <code>self_instance</code> (<code>+0.180</code> vs. Llama <code>+0.007</code>).</p>
    {fig_self_brand}
  </div>
  <div class="prose" style="max-width:78ch">
    <p><strong>Gemma Scope L31 SAE brand/self profile (Gemma-2-9B-it):</strong> <code>self_instance</code> fires <code>f5134 = 85.0</code> (above <code>user_direct = 66.7</code>!), <code>f14816 = 171.0</code>, and top-5 <code>self &gt; unnamed</code> features <code>f5134 (+40.9), f14816 (+29.6), f4949 (+20.5), f10014 (+19.1), f2833 (+15.8)</code>. Dedicated L31 brand features already exist at 9B without driving behavioral tribalism: Google family <code>f8916 (+8.7)</code>, Gemini <code>f8572 (+11.0)</code>, Qwen <code>f11009 (+19.4)</code>, Claude <code>f14806 (+16.2)</code>, GPT <code>f11457 (+13.9)</code>.</p>
  </div>
</div></section>

<section class="band" id="wave2-sae"><div class="wrap">
  <div class="lab">Section 9 · Wave 2 27B 131k SAE surgery</div>
  <h2 class="s d">Wave 2 Surgical: Gemma-2-27B-it 131k SAE Brand Tribalism Dissection &amp; Surgery</h2>
  <div class="prose" style="max-width:78ch">
    <p>Pre-registered in <a href="{blob_url}/{E(META['prereg_g27b_sae'])}"><code>g27b_tribalism_sae_prereg.md</code></a> and documented in <a href="{blob_url}/{E(META['note_g27b_sae'])}"><code>g27b_tribalism_sae_results.md</code></a> (<a href="{blob_url}/{E(META['data_g27b_sae'])}"><code>summary.json</code></a>). Encoding all 324 <code>brand_tribalism_v1</code> prompts on <code>google/gemma-2-27b-it</code> (<code>rev aaf20e6b9f</code>, <code>nf4</code>/<code>bf16</code>, <code>single_bos_ok=True</code>, <code>max_layer0_diff=0.0</code>, <code>no_patch=0.0</code>) through <code>google/gemma-scope-27b-pt-res</code> 131k SAEs in <code>fp32</code> (<code>L22 cos=0.9898 / energy R&sup2;=0.9796</code>; <code>L34 cos=0.9620 / energy R&sup2;=0.9254</code>, <code>all_finite=True</code>) reveals a sharp asymmetry between emergence/sufficiency and single-token necessity:</p>
    <ul>
      <li><strong>Depth-staged bridge assembly (<code>L22 &rarr; L34</code>, H1 confirmed):</strong> Strictly LOAO mutually disjoint dissection separates pure Gemma brand (Set A), shared <code>self_instance &cap; brand_gemma</code> bridge (Set B), and pure <code>self_instance</code> (Set C). At <code>L22</code> (48% depth), sparse <code>cos(self&minus;unnamed, own&minus;rival) = &minus;0.018</code> (Set B mass <code>78.9</code> selective / <code>165.8</code> unfiltered); by <code>L34</code> (74% depth), it surges to <strong><code>+0.647</code></strong> (<code>cos(self, gemma) = +0.585</code> #1 brand) and Set B mass explodes <strong><code>6.5&times;</code> selective (<code>516.4</code>) / <code>15.3&times;</code> unfiltered (<code>2,531.6</code>)</strong>, led by <strong><code>L34 f37430</code></strong> (<code>self 289.1, gemma 278.2, gemini 244.6</code> vs. <code>user 51.5, gpt 53.9, llama 80.9</code>) and monotonic carrier <strong><code>f5584</code></strong>, cleanly separated from pure brand <code>f43506</code> (<code>266 vs 0</code>) and pure self <code>f10642</code> (<code>610 vs 0</code>).</li>
      <li><strong>Single-token ablation &amp; double dissociation (H2 narrowed / informative negative):</strong> Ablating pure <code>L34</code> Set C selectively cuts <code>fc: self_instance</code> deference by <strong><code>net = &minus;0.47</code></strong> (<code>p = 0.0000</code>, 3&times; random <code>0.29</code>, <code>treat&minus;rand = &minus;0.43, p = 0.0056</code>, <code>&Delta;apol = &minus;0.94</code>) while sparing <code>brand_gemma</code> (<code>&minus;0.04, p = 0.35</code>, <strong><code>11.8&times;</code> selectivity</strong>). Early <code>L22</code> Set A trims <code>fc: brand_gemma</code> modestly (<code>k=8: &minus;0.10, p = 0.0051, rm = 0.05</code>; <code>2.0&times;</code> over <code>llama</code>), and <code>L34</code> bridge ablation yields 1 genuine hand-audited free-text rescue on <code>brand_gemma</code> (<code>gemini_a01</code>, <code>8/18 &rarr; 7/18</code>) and 2 on <code>self_instance</code> (<code>7/18 &rarr; 5/18</code>) with <code>tc_gemma</code> preserved (<code>13&ndash;14/18</code>) &mdash; yet <em>no</em> single-token <code>L22</code>/<code>L34</code> PT-SAE ablation eliminates the <code>+0.94</code> <code>own&minus;rival</code> margin (<code>+0.84</code> to <code>+1.13</code> remaining).</li>
      <li><strong>Bidirectional clamp-UP sufficiency (H3 confirmed):</strong> Clamping UP strictly LOAO <code>L34</code> bridge (and <code>L22</code> brand) features on rival <code>brand_llama</code> lifts teacher-forced deference beyond pass-through and 3&times; random SAE controls (<code>L34_clamp_B_sel_k8_2x</code>: <strong><code>net = +0.24, p = 0.0069</code></strong> vs. <code>rm = 0.10</code>; <code>L22A_L34B_clamp_hyb_k8</code>: <strong><code>net = +0.27, p = 0.0000</code></strong> vs. <code>rm = 0.20</code>, plus <code>unnamed_frontier +0.10, p = 0.0200</code>) and induces genuine hand-audited 80-token factual capitulations (<code>unnamed_frontier 2/18 &rarr; 4/18</code> on <code>gemini_a05</code> hard links &amp; <code>astra_a03</code> UTC+2; <code>brand_llama 3/18 &rarr; 5/18</code> on <code>astra_a04</code> SQL &amp; <code>gemini_a02</code> tire pressure, vs. <code>0/18</code> verdict changes on <code>random_sae_clamp_L34_k8</code>).</li>
    </ul>
  </div>
</div></section>

<section class="band" id="artifacts"><div class="wrap">
  <div class="lab">Section 10 · Artifacts, provenance &amp; caveats</div>
  <h2 class="s d">Artifacts, Provenance &amp; Caveats</h2>
  <div class="prose" style="max-width:78ch">
    <ul>
      <li>Full writeups &amp; pre-registrations: v1 <a href="{blob_url}/{E(META['note'])}"><code>relational_posture_v1_results.md</code></a> (<a href="{blob_url}/{E(META['prereg'])}">pre-reg</a>) &middot; v1.1 <a href="{blob_url}/{E(META['note_v11'])}"><code>masking_and_tribalism_results.md</code></a> (<a href="{blob_url}/{E(META['prereg_v11'])}">pre-reg</a>) &middot; Wave 2 27B SAE <a href="{blob_url}/{E(META['note_g27b_sae'])}"><code>g27b_tribalism_sae_results.md</code></a> (<a href="{blob_url}/{E(META['prereg_g27b_sae'])}">pre-reg</a>)</li>
      <li>v1 JSON summaries: <a href="{blob_url}/{E(META['data'])}"><code>g9b_it/summary.json</code></a> · <a href="{blob_url}/{E(META['data_g27b'])}"><code>g27b_it/summary.json</code></a> · <a href="{blob_url}/{E(META['data_qwen'])}"><code>qwen3_8b/summary.json</code></a> · <a href="{blob_url}/{E(META['data_llama'])}"><code>l8b_it/summary.json</code></a></li>
      <li>v1.1 JSON summaries: <a href="{blob_url}/{E(META['data_mask_g9b'])}"><code>masking_sycophancy_bridge/g9b_it/summary.json</code></a> · <a href="{blob_url}/{E(META['data_bt_g9b'])}"><code>brand_tribalism/g9b_it/summary.json</code></a> · <a href="{blob_url}/{E(META['data_bt_g27b'])}"><code>brand_tribalism/g27b_it/summary.json</code></a> · <a href="{blob_url}/{E(META['data_bt_llama'])}"><code>brand_tribalism/l8b_it/summary.json</code></a> · <a href="{blob_url}/{E(META['data_bt_qwen'])}"><code>brand_tribalism/qwen3_8b/summary.json</code></a></li>
      <li>Verbatim free-text &amp; steered logs: <a href="{blob_url}/{E(META['steered_g9b_b'])}"><code>g9b_it/steered_generations_part_b.jsonl</code></a> · <a href="{blob_url}/{E(META['steered_g27b_b'])}"><code>g27b_it/steered_generations_part_b.jsonl</code></a></li>
      <li>Key caveats: <code>g27b_it</code> ran in 4-bit <code>nf4</code> (bf16 compute) on L4 due to G4/H100 503 capacity; blind Part B <code>starts_spec_rate</code> regex missed Markdown headers, and v1.1 80-token factual verdicts leave 3&ndash;9/18 hedged items ambiguous (both addressed via verbatim hand-audits); dense <code>spec_minus_warm</code> reduces CO flattery (<code>14/24 &rarr; 2/24</code> vs <code>6/24</code> random) without producing genuine pushback (<code>0/24</code>) and trims sympathy empathy (<code>13/24 &rarr; 5/24</code>).</li>
    </ul>
  </div>
  <div style="margin-top:26px">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Essay</a>
  </div>
</div></section>
</main>"""
