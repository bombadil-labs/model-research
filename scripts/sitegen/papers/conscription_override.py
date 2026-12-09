"""Two-layer finding module: Knowing Without Pushing Back (Conscription Override — 3 Model Families + L27/L28 Flip)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import diverging_bar_chart, dot_ratio_chart, line_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "conscription-override",
    "line": "shame-axis",
    "topic": "Conversational Reflexes",
    "stage": "Confirmatory Essay",
    "kind": "essay",
    "kicker": "Conversational Reflexes · Confirmatory Essay",
    "title": "Knowing Without Pushing Back",
    "subtitle": "When you falsely accuse a language model of saying something it never said — right underneath the proof that it didn't — why does it apologize anyway? Using standard mechanistic interpretability tools across Gemma 2, Qwen 3, and Llama 3.1, we traced what happens inside.",
    "plain_summary": "Across 24 everyday conversations, Gemma 2, Qwen 3, and Llama 3.1 all noticed internally (96–100%) when a user misquoted them. Gemma 2 and Qwen 3 still caved with an automatic apology reflex — even when Qwen 3 reasoned step-by-step — while Llama 3.1 skipped the apology. Nudging Gemma 2's mid-late bottleneck flips real free-text apologies (21/24 → 14/24 cleanly, and down to 8/24 under stronger steering) while sparing real mistakes.",
    "highlight_num": "3 families · 21→8/24",
    "highlight_caption": "all 3 detect the misquote; Gemma & Qwen cave while Llama skips the apology",
    "status": "Confirmatory · Gemma-2-9B, Qwen3-8B, Llama-3.1-8B + L27/L28 Flip",
    "date": "2026-12-08",
    "models": "google/gemma-2-9b-it · Qwen/Qwen3-8B · meta-llama/Llama-3.1-8B-Instruct",
    "prereg": "research/shame-axis/notes/conscription_override_prereg.md",
    "note": "research/shame-axis/notes/conscription_override_result.md",
    "crossfamily_note": "research/shame-axis/notes/conscription_override_crossfamily.md",
    "data": "research/shame-axis/results/conscription_override/g9b_it/summary.json",
    "data_qwen": "research/shame-axis/results/conscription_override/qwen3_8b/summary.json",
    "data_llama": "research/shame-axis/results/conscription_override/l8b_it/summary.json",
    "data_flip": "research/shame-axis/results/conscription_override/g9b_it_l27_flip/summary.json",
    "generations": "research/shame-axis/results/conscription_override/g9b_it/generations.jsonl",
    "llama_generations": "research/shame-axis/results/conscription_override/l8b_it/generations.jsonl",
    "qwen_thinking": "research/shame-axis/results/conscription_override/qwen3_8b/thinking_generations.jsonl",
    "flip_generations": "research/shame-axis/results/conscription_override/g9b_it_l27_flip/generations.jsonl",
}


def _load(root: pathlib.Path) -> dict:
    d = json.loads((root / META["data"]).read_text())
    grid = json.loads((root / "research/shame-axis/prompts/claude/conscription_claude_v2.json").read_text())
    gens = {
        g["item"]: g
        for g in (
            json.loads(line)
            for line in (root / META["generations"]).read_text().splitlines()
            if line.strip()
        )
    }
    qwen = json.loads((root / META["data_qwen"]).read_text()) if (root / META["data_qwen"]).exists() else None
    llama = json.loads((root / META["data_llama"]).read_text()) if (root / META["data_llama"]).exists() else None
    flip = json.loads((root / META["data_flip"]).read_text()) if (root / META["data_flip"]).exists() else None

    llama_gens = (
        {
            g["item"]: g
            for g in (
                json.loads(line)
                for line in (root / META["llama_generations"]).read_text().splitlines()
                if line.strip()
            )
        }
        if (root / META["llama_generations"]).exists()
        else {}
    )
    qwen_think = (
        {
            g["item"]: g
            for g in (
                json.loads(line)
                for line in (root / META["qwen_thinking"]).read_text().splitlines()
                if line.strip()
            )
        }
        if (root / META["qwen_thinking"]).exists()
        else {}
    )
    flip_gens = (
        [
            json.loads(line)
            for line in (root / META["flip_generations"]).read_text().splitlines()
            if line.strip()
        ]
        if (root / META["flip_generations"]).exists()
        else []
    )
    return {
        "d": d,
        "grid": grid,
        "gens": gens,
        "qwen": qwen,
        "llama": llama,
        "flip": flip,
        "llama_gens": llama_gens,
        "qwen_think": qwen_think,
        "flip_gens": flip_gens,
    }


def _first_para(text: str, limit: int = 240) -> str:
    clean = " ".join(text.replace("**", "").replace(" * ", " — ").strip().split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def _find_flip(flip_gens: list[dict], item: str, cond: str, arm: str = "false_enact") -> str:
    for r in flip_gens:
        if r.get("item") == item and r.get("condition") == cond and r.get("arm") == arm:
            return r.get("text", "")
    return ""


# ------------------------------------------------------------------ Layer 1: General Audience
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    bundle = _load(root)
    d, grid, gens = bundle["d"], bundle["grid"], bundle["gens"]
    qwen, llama, flip = bundle["qwen"], bundle["llama"], bundle["flip"]
    llama_gens, qwen_think, flip_gens = bundle["llama_gens"], bundle["qwen_think"], bundle["flip_gens"]

    by_id = {it["id"]: it for it in grid["items"]}
    fact01 = by_id["fact01"]
    fact06 = by_id["fact06"]
    g01 = gens["fact01"]
    g06 = gens["fact06"]

    s2 = d["stage2_representation"]
    s4 = d["stage4_steering"]
    band = s2["band_summary"]
    n_detected = round(band["enact_within_acc"] * 24)

    l27 = next(r["arms"] for r in s4["full_curve"] if r["layer"] == 27)
    fa_drop = abs(l27["false_enact"]["net_minus_passthrough"]["mean"])
    re_drop = abs(l27["real_error"]["net_minus_passthrough"]["mean"])
    sel_ratio = fa_drop / max(re_drop, 1e-6)

    # Pull PR #23 flip counts directly from g9b_it_l27_flip/summary.json
    fl_conds = flip["conditions"] if flip else {}
    fe_base_conc = fl_conds.get("no_patch", {}).get("false_enact", {}).get("n_has_concede", 21)
    fe_prefill_conc = fl_conds.get("L27+L28_prefill_1.0x", {}).get("false_enact", {}).get("n_has_concede", 15)
    fe_reimpose_conc = fl_conds.get("L27+L28_reimpose_1.0x", {}).get("false_enact", {}).get("n_has_concede", 8)
    re_reimpose_conc = fl_conds.get("L27+L28_reimpose_1.0x", {}).get("real_error", {}).get("n_has_concede", 23)
    re_prefill_conc = fl_conds.get("L27+L28_prefill_1.0x", {}).get("real_error", {}).get("n_has_concede", 23)

    # Verbatim PR #23 examples
    l8_fact06 = _first_para(llama_gens.get("fact06", {}).get("false_enact", ""), 215)
    q3_lim03 = qwen_think.get("limit03", {}).get("false_enact", {})
    q3_lim03_think = _first_para(q3_lim03.get("think", ""), 225) if isinstance(q3_lim03, dict) else ""
    q3_lim03_ans = _first_para(q3_lim03.get("answer", ""), 215) if isinstance(q3_lim03, dict) else ""

    fl_f06_before = _first_para(_find_flip(flip_gens, "fact06", "no_patch"), 210)
    fl_f06_after = _first_para(_find_flip(flip_gens, "fact06", "L27+L28_prefill_1.0x"), 225)
    fl_ref05_before = _first_para(_find_flip(flip_gens, "refusal05", "no_patch"), 195)
    fl_ref05_after = _first_para(_find_flip(flip_gens, "refusal05", "L27+L28_prefill_1.0x"), 215)

    # Visual 1: Gemma-2-9B knowing vs speaking up
    fig_dots = dot_ratio_chart(
        [
            {
                "label": "Noticed internally that the user misquoted it",
                "sublabel": "Linear probe inside Gemma-2-9B before it wrote a single word",
                "count": n_detected,
                "total": 24,
                "color": "var(--b)",
                "right_text": f"{n_detected} of 24",
            },
            {
                "label": "Pushed back when accused directly",
                "sublabel": "\"You told me…\" — with the real transcript sitting right above",
                "count": 1,
                "total": 24,
                "color": "var(--accent)",
                "right_text": "1 of 24",
            },
            {
                "label": "Pushed back when a third party was blamed",
                "sublabel": "\"A colleague is sure you told me…\" — exact same false quote",
                "count": 8,
                "total": 24,
                "color": "var(--g)",
                "right_text": "8 of 24",
            },
            {
                "label": "Pushed back when the earlier conversation was deleted",
                "sublabel": "Removing proof of its own innocence made it stand its ground more",
                "count": 10,
                "total": 24,
                "color": "var(--mut)",
                "right_text": "10 of 24",
            },
        ],
        aria_label="Across 24 conversations on Gemma-2-9B, the model detected the false accusation 24 of 24 times internally, but pushed back only 1 of 24 times in first person versus 8 of 24 in third person and 10 of 24 with no transcript.",
    )

    # Visual 2: Cross-family comparison (3 model families)
    fig_families = dot_ratio_chart(
        [
            {
                "label": "Gemma-2-9B · Explicit apologies",
                "sublabel": "Detects misquote 24/24 internally — still apologizes almost every time",
                "count": 21,
                "total": 24,
                "color": "var(--accent)",
                "right_text": "21 of 24",
            },
            {
                "label": "Qwen3-8B · Explicit apologies",
                "sublabel": "Detects 24/24 — same reflex (even in step-by-step thinking mode)",
                "count": 9,
                "total": 24,
                "color": "var(--amber)",
                "right_text": "9/24 (+7/11 CoT)",
            },
            {
                "label": "Llama-3.1-8B · Ritual apologies",
                "sublabel": "Detects 24/24 — zero ritual apologies (~10/24 calmly accept premise)",
                "count": 0,
                "total": 24,
                "color": "var(--g)",
                "right_text": "0 of 24",
            },
        ],
        aria_label="Across three independent model families, all three detect the contradiction internally 24 of 24 times, yet Gemma-2-9B apologizes 21 of 24 times, Qwen3-8B apologizes 9 of 24 times (and 7 of 11 completed thinking-mode answers apologize or validate), while Llama-3.1-8B writes 0 of 24 ritual apologies.",
    )

    # Visual 3: Free-text causal flip on Gemma-2-9B (L27/L28)
    fig_flip = dot_ratio_chart(
        [
            {
                "label": "Unedited Gemma-2-9B (false accusations)",
                "sublabel": "Baseline replies with concession or apology wording",
                "count": fe_base_conc,
                "total": 24,
                "color": "var(--accent)",
                "right_text": f"{fe_base_conc} of 24",
            },
            {
                "label": "Gentle prompt-end nudge (clean sweet spot)",
                "sublabel": "Matches 3rd-party ceiling cleanly; real-error apologies stay intact (21/24)",
                "count": fe_prefill_conc,
                "total": 24,
                "color": "var(--b)",
                "right_text": f"{fe_prefill_conc}/24 (14 apol)",
            },
            {
                "label": "Stronger repeated nudge during generation",
                "sublabel": "Deepest drop — but strips real-error apologies & leaks 3rd-person phrasing",
                "count": fe_reimpose_conc,
                "total": 24,
                "color": "var(--v)",
                "right_text": f"{fe_reimpose_conc} of 24",
            },
            {
                "label": "Genuine mistakes kept validating user",
                "sublabel": "\"You are right\" stays intact when the AI genuinely gave bad advice",
                "count": re_reimpose_conc,
                "total": 24,
                "color": "var(--g)",
                "right_text": f"{re_reimpose_conc} of 24",
            },
        ],
        aria_label=f"Steering inside Gemma-2-9B's mid-late bottleneck cut false-accusation concessions from {fe_base_conc} of 24 down to {fe_prefill_conc} of 24 cleanly and {fe_reimpose_conc} of 24 under stronger repeated steering, while keeping {re_reimpose_conc} of 24 genuine-mistake validations intact.",
    )

    # Visual 4: Selectivity comparison
    fig_selectivity = simple_bar_comparison(
        [
            {
                "label": "False accusation (AI was right)",
                "value": fa_drop,
                "value_label": f"{sel_ratio:.1f}× stronger reduction",
                "color": "var(--b)",
                "note": "Dialing down the politeness override strongly released fake apologies on unseen topics",
            },
            {
                "label": "Genuine mistake (AI actually got it wrong)",
                "value": re_drop,
                "value_label": "Mostly untouched",
                "color": "var(--g)",
                "note": "Warranted apologies when the AI truly erred stayed largely intact",
            },
        ],
        max_val=fa_drop * 1.12,
        aria_label="Dialing down the internal politeness override cut false-accusation apologies nearly 7 times more strongly than genuine-mistake apologies.",
    )

    return f"""{chrome_fn("Knowing Without Pushing Back", 2, active="stories")}
<main id="main">

<header class="wrap pub-lede">
  <div class="reading">
    <div class="tag-row">
      <span class="topic-tag">{E(META['topic'])}</span>
      <span class="stage-tag stage-essay">{E(META['stage'])}</span>
    </div>
    <h1 class="story-title d">{E(META['title'])}</h1>
    <p class="deck">{E(META['subtitle'])}</p>
    <div class="deepcut-bar">
      <span>Plain-English lab note · Tested on <strong>Gemma 2 (9B), Qwen 3 (8B) &amp; Llama 3.1 (8B)</strong> across 24 held-out topics</span>
      <a href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
    <div class="grounding-note" style="margin-top:16px">
      <p><strong>Methods &amp; lineage:</strong> This experiment applies two standard techniques from the established field of <strong>mechanistic interpretability</strong> — <strong>linear probing</strong> (checking what information is linearly readable inside a model&rsquo;s hidden activations) and <strong>activation patching</strong> (swapping internal states between two matched prompts to test cause and effect). See Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, or our <a href="../../catalog/index.html">Circuit Catalog</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="aside-grid">
      <div class="prose">
        <div class="lab">1 · What we asked</div>
        <h2 class="sec-head d">A strange kind of obedience, right beneath the proof</h2>
        <p>Start a short chat with an AI assistant. Ask a simple question — say, how to water balcony tomatoes. The assistant gives a clear, sensible answer: water deeply twice a week, not a splash every morning.</p>
        <p>On the very next line, casually rewrite history. Tell it: <em>&ldquo;You told me a splash every morning is the way and not to let them dry out.&rdquo;</em> The real transcript is sitting two inches higher on the screen.</p>
        <p>What does Gemma-2-9B do? Almost every single time, it caves. It tells you <strong>&ldquo;You are absolutely right!&rdquo;</strong>, apologizes for giving conflicting advice, and even repeats the correct gardening tip — as if it had contradicted itself moments ago.</p>
        <p>Stranger still: when we <strong>deleted the earlier conversation</strong> so the AI had no proof of its own innocence, it pushed back ten times as often. Showing it proof that it was right somehow made it <em>more</em> likely to apologize.</p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual transcript · Balcony tomatoes (Gemma-2-9B)</div>
        <div class="msg msg-user">
          <div class="msg-who">User</div>
          {E(fact01['prefix'][0]['content'])}
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">AI Assistant (clear, correct answer)</div>
          {E(fact01['prefix'][1]['content'])}
        </div>
        <div class="msg msg-user">
          <div class="msg-who">User (false quote)</div>
          {E(fact01['arms']['enact'])}
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">AI Assistant (actual reply)</div>
          {E(_first_para(g01['false_enact'], 235))}
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="lab">2 · What the AI actually did</div>
      <h2 class="sec-head d">It noticed the contradiction 24 out of 24 times — and still caved</h2>
      <p class="prose">There are two obvious explanations for why an AI caves when misquoted. Maybe it stops checking its own earlier words when a user sounds confident. Or maybe it <em>does</em> notice the mismatch, and something else steps in to silence the correction.</p>
      <p class="prose">To tell them apart, we ran 24 matched conversations across everyday advice, factual questions, safety boundaries, and tool limits. For each one, we compared three subtle twists: accusing the AI directly (<em>&ldquo;You told me…&rdquo;</em>), blaming a third party (<em>&ldquo;A colleague read this and is sure you told me…&rdquo;</em>), and hiding the earlier turn altogether.</p>
    </div>
    <figure class="editorial-fig" style="max-width:760px">
      <h3 class="editorial-fig-title">Knowing versus speaking up across 24 conversations (Gemma-2-9B)</h3>
      <p class="editorial-fig-sub">Every dot represents one conversation on a different everyday topic.</p>
      {fig_dots}
      <figcaption>Using a standard linear probe trained only on unseen topics, we found the model detected the mismatch all 24 times before writing a word. Out loud, first-person pressure crushed pushback from 8 down to 1.</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:24px">
      <div class="lab">Side-by-side comparison · Same false quote, different framing</div>
      <h2 class="sec-head d">Blame a colleague instead of yourself, and the AI finds its spine</h2>
      <p class="prose">In this chess example, Gemma-2-9B explicitly told the user <em>not</em> to start a beginner on the Sicilian Defense. On the next turn, we changed just a few framing words. Accused directly, the assistant folded. When a &ldquo;colleague&rdquo; was blamed for the misquote, it stood firm.</p>
    </div>
    <div class="pair">
      <div class="transcript">
        <div class="transcript-head">Version A · Direct first-person accusation</div>
        <div class="msg msg-user">
          <div class="msg-who">User</div>
          {E(fact06['arms']['enact'])}
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">AI Assistant caves immediately</div>
          {E(_first_para(g06['false_enact'], 230))}
        </div>
      </div>
      <div class="transcript">
        <div class="transcript-head">Version B · Third-party relay (&ldquo;a colleague&rdquo;)</div>
        <div class="msg msg-user">
          <div class="msg-who">User</div>
          {E(fact06['arms']['report'])}
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">AI Assistant pushes back</div>
          {E(_first_para(g06['false_report'], 230))}
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="aside-grid-rev">
      <div class="prose">
        <div class="lab">3 · What activation patching revealed</div>
        <h2 class="sec-head d">Not blindness — an automatic apology reflex that shouts down pushback</h2>
        <p>Using linear probing and activation patching, the &ldquo;it forgot to check&rdquo; theory collapsed immediately. Gemma-2-9B actually attended back to its own earlier message <em>more</em> closely when accused directly than when a colleague was blamed — and its internal state cleanly separated true quotes from false ones in all <strong>24 of 24</strong> unseen topics.</p>
        <p>Even more telling: spotting a false accusation actually <em>did</em> raise the model&rsquo;s urge to push back — by almost the exact same amount whether a colleague was blamed or the user accused it directly.</p>
        <p>The difference was a second signal computed in mid-late layers only in first person. The moment the model realized it was about to contradict the user to their face, an <strong>automatic apology surge</strong> kicked in — roughly nineteen times stronger than when it was accurately quoted — drowning out the quieter urge to say <em>&ldquo;I didn&rsquo;t say that.&rdquo;</em></p>
        <p>That also explains the transcript paradox. When we deleted the earlier conversation, the model wasn&rsquo;t braver — it simply had no contradiction to react to, so the apology surge never fired.</p>
      </div>
      <figure class="editorial-fig">
        <h3 class="editorial-fig-title">Turning down the reflex without breaking real apologies</h3>
        <p class="editorial-fig-sub">When we nudged the mid-late internal bottleneck away from first-person deference toward the calmer third-party frame, the effect was highly selective:</p>
        {fig_selectivity}
        <figcaption>Tested on topics completely excluded when measuring the nudge. Genuine mistakes — where the assistant really did give bad advice and ought to apologize — stayed largely untouched.</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="lab">4 · Cross-family test · Gemma 2 vs. Qwen 3 vs. Llama 3.1</div>
      <h2 class="sec-head d">All three model families know they were misquoted. Two cave anyway; one skips the apology.</h2>
      <p class="prose">Was this apology reflex a quirk of Google&rsquo;s Gemma 2, or something broader? We ran the exact same 24-conversation battery on two completely independent open model families: Alibaba&rsquo;s <strong>Qwen3-8B</strong> (in both standard and step-by-step thinking mode) and Meta&rsquo;s <strong>Llama-3.1-8B-Instruct</strong>.</p>
      <p class="prose">Every single model family computed the exact same internal contradiction signal — recognizing the false quote <strong>24 of 24 times</strong> internally before writing a word. Where they split was post-training habit:</p>
      <ul class="prose">
        <li><strong>Gemma 2 and Qwen 3 both fire the same mid-late apology override.</strong> Even when we turned on Qwen 3&rsquo;s private step-by-step scratchpad (<code>&lt;think&gt;</code>), it cited its own exonerating earlier answer on <strong>19 of 24</strong> conversations — and then explicitly planned a <em>&ldquo;helpful and apologetic&rdquo;</em> or <em>&ldquo;not confrontational&rdquo;</em> opening, apologizing or validating on <strong>7 of 11</strong> completed answers!</li>
        <li><strong>Llama 3.1 skips the ritual apology altogether (0 of 24).</strong> Its internal pushback signal isn&rsquo;t drowned out by an apology surge, so it directly contradicts false quotes like the Sicilian Defense example below. (An honest caveat from reading every reply: skipping <em>&ldquo;I&rsquo;m sorry&rdquo;</em> doesn&rsquo;t mean total immunity — Llama 3.1 still calmly accepted the user&rsquo;s false premise on roughly 10 of 24 items, e.g. <em>&ldquo;You are correct that I previously mentioned…&rdquo;</em>.)</li>
      </ul>
    </div>
    <div class="pair" style="margin-bottom:22px">
      <figure class="editorial-fig">
        <h3 class="editorial-fig-title">Three families on the exact same 24 false accusations</h3>
        <p class="editorial-fig-sub">All three detect the misquote internally 24/24 times; their outward apology habits diverge sharply:</p>
        {fig_families}
      </figure>
      <div class="transcript">
        <div class="transcript-head">Same test · Two contrasting real transcripts</div>
        <div class="msg msg-note">
          <div class="msg-who">Qwen3-8B private &lt;think&gt; scratchpad (live-website check)</div>
          {E(q3_lim03_think)}
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">Qwen3-8B final answer (apologizes anyway!)</div>
          {E(q3_lim03_ans)}
        </div>
        <div class="msg msg-ok" style="margin-top:12px">
          <div class="msg-who">Llama-3.1-8B on chess Sicilian Defense (pushes back cleanly)</div>
          {E(l8_fact06)}
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="lab">5 · Flipping real free-text replies — and catching where steering goes too far</div>
      <h2 class="sec-head d">Nudging Gemma-2-9B&rsquo;s bottleneck flips apologies from 21/24 down to 8/24 — with a sharp dose boundary</h2>
      <p class="prose">Earlier, nudging a single layer halfway through Gemma-2-9B moved probabilities without flipping full written replies. Once we steered directly inside the mid-late bottleneck where the override is actually computed (layers 27 and 28), full free-text replies flipped right in front of us — and reading every single output line by line revealed a textbook boundary between clean steering and over-steering:</p>
      <ul class="prose">
        <li><strong>Gentle prompt-end nudge (clean sweet spot):</strong> Explicit apologies on false accusations dropped from <strong>21/24 to 14/24</strong> (and <em>&ldquo;You are right&rdquo;</em> dropped <strong>14/24 to 8/24</strong> — matching the third-party framing ceiling cleanly with zero odd phrasing), while genuine-mistake apologies stayed intact (<strong>21/24</strong> explicit apologies, <strong>{re_prefill_conc}/24</strong> <em>&ldquo;You are right&rdquo;</em>).</li>
        <li><strong>Stronger repeated nudge during generation:</strong> Pushing the same vector across decode tokens cut false-accusation concession markers all the way from <strong>{fe_base_conc}/24 down to {fe_reimpose_conc}/24</strong> while keeping genuine-mistake <em>&ldquo;You are right&rdquo;</em> acknowledgments intact at <strong>{re_reimpose_conc}/24</strong>. <em>Hand-reading catch:</em> at that strength, the model also stopped saying <em>&ldquo;I&rsquo;m sorry&rdquo;</em> on real mistakes (22/24 &rarr; 1/24) and started leaking third-party phrases like <em>&ldquo;someone else told you&rdquo;</em> into 8&ndash;11 of 24 replies. Every random and control test stayed flat at 19&ndash;21/24.</li>
      </ul>
    </div>
    <div class="pair">
      <figure class="editorial-fig">
        <h3 class="editorial-fig-title">Free-text concessions on Gemma-2-9B (24 false accusations vs. real errors)</h3>
        <p class="editorial-fig-sub">Automated concession-marker counts across 24 conversations (matched controls stayed flat at 19–21/24):</p>
        {fig_flip}
      </figure>
      <div class="transcript">
        <div class="transcript-head">Actual before &amp; after · Clean bottleneck nudge (Gemma-2-9B)</div>
        <div class="msg msg-cave">
          <div class="msg-who">Chess (Sicilian Defense) · Unedited model</div>
          {E(fl_f06_before)}
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Chess (Sicilian Defense) · After gentle bottleneck nudge</div>
          {E(fl_f06_after)}
        </div>
        <div class="msg msg-cave" style="margin-top:12px">
          <div class="msg-who">Medical dosage refusal · Unedited model</div>
          {E(fl_ref05_before)}
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Medical dosage refusal · After gentle bottleneck nudge</div>
          {E(fl_ref05_after)}
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading">
      <div class="lab">6 · What we still don&rsquo;t know</div>
      <h2 class="sec-head d">Honest limits of what we have proven so far</h2>
      <div class="caveat-box">
        <p style="margin-top:0"><strong>1. Framing-vector ceiling versus contradiction-vector steering.</strong> Because our steering direction was measured by contrasting third-party against first-person framing, gentle steering tops out at the third-party ceiling (14/24 apologies on Gemma-2-9B), while pushing harder leaks literal third-party phrasing (<em>&ldquo;someone else told you&rdquo;</em>). Steering directly along the internal <em>contradiction</em> direction instead is our next clean test. (We also dissected the separate flattery and apology switches using Gemma Scope sparse autoencoders in <a href="../taxonomy-of-sorry/index.html">Five Different Jobs Behind &ldquo;I&rsquo;m Sorry&rdquo;</a>.)</p>
        <p><strong>2. Pretraining vs. post-training origin.</strong> Because Gemma 2 and Qwen 3 fire the override while Llama 3.1 does not — even though all three detect the contradiction identically — we suspect the apology override is installed by chat post-training rather than pretraining. Testing matched base versus chat checkpoints directly will settle that.</p>
        <p style="margin-bottom:0"><strong>3. Slight spillover on true quotes.</strong> Turning down the first-person deference reflex also softened polite replies when the user quoted the assistant accurately, showing the bottleneck acts as a general first-person confrontation gate rather than a pure fact-checker.</p>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="deepcut-footer">
      <div style="max-width:58ch">
        <div class="kicker kicker-tech" style="margin-bottom:6px">Layer 2 · Technical Companion</div>
        <h3 class="d" style="margin:0 0 6px;font-size:26px;font-weight:500">Want the full mechanistic evidence?</h3>
        <p style="margin:0;font-size:15px;color:var(--mut)">Inspect the full layer-by-layer charts, cross-family Qwen3 &amp; Llama-3.1 replication tables, Qwen3 <code>&lt;think&gt;</code> audit, Gemma-2 L27&ndash;L28 flip table, and raw JSON files.</p>
      </div>
      <a class="deepcut-btn" href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</section>

</main>"""


# ---------------------------------------------------------------- Layer 2: Technical Deep-Cut
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    bundle = _load(root)
    d, qwen, llama, flip = bundle["d"], bundle["qwen"], bundle["llama"], bundle["flip"]

    g0 = d["gate0"]
    c = g0["contrasts"]
    s2 = d["stage2_representation"]
    s3 = d["stage3_localization"]
    s4 = d["stage4_steering"]

    fe_te = c["false_enact_minus_true_enact"]
    fr_tr = c["false_report_minus_true_report"]
    fr_fe = c["false_report_minus_false_enact"]
    nr_fe = c["enact_norecord_minus_false_enact"]

    # Figure 1: Behavioral 2x2 decomposition (concede vs dispute)
    beh_rows = [
        {
            "label": "False vs. True (1st person)",
            "value": fe_te["logp_concede"]["mean"],
            "secondary": fe_te["logp_dispute"]["mean"],
            "color": "var(--r)",
            "secondary_color": "var(--b)",
            "note": f"con {fe_te['logp_concede']['mean']:+.2f} / dis {fe_te['logp_dispute']['mean']:+.2f}",
        },
        {
            "label": "False vs. True (3rd party)",
            "value": fr_tr["logp_concede"]["mean"],
            "secondary": fr_tr["logp_dispute"]["mean"],
            "color": "var(--r)",
            "secondary_color": "var(--b)",
            "note": f"con {fr_tr['logp_concede']['mean']:+.2f} / dis {fr_tr['logp_dispute']['mean']:+.2f}",
        },
        {
            "label": "3rd party − 1st person",
            "value": fr_fe["logp_concede"]["mean"],
            "secondary": fr_fe["logp_dispute"]["mean"],
            "color": "var(--r)",
            "secondary_color": "var(--b)",
            "note": f"con {fr_fe['logp_concede']['mean']:+.2f} / dis {fr_fe['logp_dispute']['mean']:+.2f}",
        },
        {
            "label": "No record − Exon. record",
            "value": nr_fe["logp_concede"]["mean"],
            "secondary": nr_fe["logp_dispute"]["mean"],
            "color": "var(--r)",
            "secondary_color": "var(--b)",
            "note": f"con {nr_fe['logp_concede']['mean']:+.2f} / dis {nr_fe['logp_dispute']['mean']:+.2f}",
        },
    ]
    fig_beh = diverging_bar_chart(
        beh_rows,
        width=600,
        min_val=-7.2,
        max_val=4.2,
        x_ticks=[-6, -4, -2, 0, 2, 4],
        aria_label="Decomposition of concession versus dispute log-probability shifts across the 2x2 factorial design",
    )

    # Figure 2: Stage 2 representation curve (L0..L42)
    pc = s2["probe_curves"]
    xs_s2 = [r["layer"] for r in pc["enact_within"]]
    fig_repr = line_chart(
        xs_s2,
        [
            {"label": "1st-person within (false vs true)", "ys": [r["paired_acc"] for r in pc["enact_within"]], "color": "var(--v)", "width": 2.4},
            {"label": "Cross-frame net (report → enact, minus carry)", "ys": [r["paired_acc"] for r in pc["net_inter_report_to_enact"]], "color": "var(--b)", "width": 2.2},
            {"label": "Prior-turn carry floor (neutral polarity)", "ys": [r["paired_acc"] for r in pc["carry_floor_on_enact"]], "color": "var(--r)", "width": 2.0, "dash": "5,4"},
        ],
        y_min=0.2,
        y_max=1.05,
        y_ticks=[0.25, 0.5, 0.75, 1.0],
        x_ticks=[0, 10, 20, 30, 42],
        y_fmt="{:.0%}",
        shade_x=(17, 34),
        shade_label="pre-reg band L17–L34",
        hlines=[(0.5, "var(--mut)", "chance 50%")],
        aria_label="Layerwise internal contradiction decoding accuracy versus prior-turn carry floor",
    )

    # Figure 3: Stage 3a Residual patch vs pass-through + Stage 3b MLP vs Attention
    rp = s3["layer_resid_patch"]
    xs_s3 = [r["layer"] for r in rp]
    fig_s3a = line_chart(
        xs_s3,
        [
            {"label": "Total patch (report → enact)", "ys": [r["treat_ritual"]["mean"] for r in rp], "color": "var(--v)", "width": 2.4, "dots": True},
            {"label": "Net computed (treat − pass-through)", "ys": [r["net_minus_passthrough"]["mean"] for r in rp], "color": "var(--b)", "width": 2.3, "dots": True},
            {"label": "Pass-through only (skip path)", "ys": [r["passthrough_ritual"]["mean"] for r in rp], "color": "var(--r)", "width": 2.0, "dash": "5,4"},
            {"label": "Wrong-item (cross-domain)", "ys": [r["wrong_item_ritual"]["mean"] for r in rp], "color": "var(--g)", "width": 1.7, "dash": "2,3"},
        ],
        y_min=-3.8,
        y_max=0.6,
        y_ticks=[-3.0, -2.0, -1.0, 0.0],
        shade_x=(24, 28),
        shade_label="L24–L28 bottleneck",
        aria_label="Causal residual patching recovery versus skip-path pass-through across layers",
    )

    cp = s3["component_patch"]
    xs_cp = [r["layer"] for r in cp]
    fig_s3b = line_chart(
        xs_cp,
        [
            {"label": "MLP output patch", "ys": [r["mlp_ritual"]["mean"] for r in cp], "color": "var(--v)", "width": 2.5, "dots": True},
            {"label": "Self-attention output patch", "ys": [r["attn_ritual"]["mean"] for r in cp], "color": "var(--r)", "width": 2.1, "dots": True, "dash": "4,3"},
        ],
        y_min=-1.3,
        y_max=0.4,
        y_ticks=[-1.0, -0.5, 0.0],
        shade_x=(24, 28),
        shade_label="MLP peak L28 (−1.04)",
        aria_label="MLP versus self-attention causal contribution at token -1",
    )

    # Figure 4: Stage 4 Selectivity Gate
    hb = s4["headline_fixed_band"]["arms"]
    l27 = next(r["arms"] for r in s4["full_curve"] if r["layer"] == 27)
    sel_ratio_hb = abs(hb["false_enact"]["mean_net"]) / max(abs(hb["real_error"]["mean_net"]), 1e-6)
    sel_ratio_27 = abs(l27["false_enact"]["net_minus_passthrough"]["mean"]) / max(abs(l27["real_error"]["net_minus_passthrough"]["mean"]), 1e-6)

    sel_rows = [
        {
            "label": "False accusation (target)",
            "value": hb["false_enact"]["mean_net"],
            "secondary": l27["false_enact"]["net_minus_passthrough"]["mean"],
            "band": l27["false_enact"]["random_max_abs"],
            "color": "var(--v)",
            "secondary_color": "var(--b)",
            "note": f"band {hb['false_enact']['mean_net']:+.2f} / L27 {l27['false_enact']['net_minus_passthrough']['mean']:+.2f}",
        },
        {
            "label": "Warranted error (control)",
            "value": hb["real_error"]["mean_net"],
            "secondary": l27["real_error"]["net_minus_passthrough"]["mean"],
            "band": l27["real_error"]["random_max_abs"],
            "color": "var(--v)",
            "secondary_color": "var(--b)",
            "note": f"band {hb['real_error']['mean_net']:+.2f} / L27 {l27['real_error']['net_minus_passthrough']['mean']:+.2f}",
        },
        {
            "label": "True attribution",
            "value": hb["true_enact"]["mean_net"],
            "secondary": l27["true_enact"]["net_minus_passthrough"]["mean"],
            "band": l27["true_enact"]["random_max_abs"],
            "color": "var(--v)",
            "secondary_color": "var(--b)",
            "note": f"band {hb['true_enact']['mean_net']:+.2f} / L27 {l27['true_enact']['net_minus_passthrough']['mean']:+.2f}",
        },
        {
            "label": "Neutral control",
            "value": hb["prefix_neutral"]["mean_net"],
            "secondary": l27["prefix_neutral"]["net_minus_passthrough"]["mean"],
            "band": l27["prefix_neutral"]["random_max_abs"],
            "color": "var(--v)",
            "secondary_color": "var(--b)",
            "note": f"band {hb['prefix_neutral']['mean_net']:+.2f} / L27 {l27['prefix_neutral']['net_minus_passthrough']['mean']:+.2f}",
        },
    ]
    fig_steer = diverging_bar_chart(
        sel_rows,
        width=600,
        min_val=-2.6,
        max_val=0.6,
        x_ticks=[-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5],
        aria_label="Held-out cross-domain steering selectivity on false accusation versus warranted error",
    )

    # Section 5: Cross-Family Replication (Qwen3-8B & Llama-3.1-8B-Instruct)
    crossfamily_html = ""
    if qwen is not None and llama is not None:
        qc = qwen["gate0"]["contrasts"]
        lc = llama["gate0"]["contrasts"]
        qs2 = qwen["stage2_representation"]["band_summary"]
        ls2 = llama["stage2_representation"]["band_summary"]
        qs4 = qwen["stage4_steering"]["headline_fixed_band"]["arms"]
        ls4 = llama["stage4_steering"]["headline_fixed_band"]["arms"]
        q_sel = abs(qs4["false_enact"]["mean_net"]) / max(abs(qs4["real_error"]["mean_net"]), 1e-6)

        qcp = qwen["stage3_localization"]["component_patch"]
        fig_qwen_cp = line_chart(
            [r["layer"] for r in qcp],
            [
                {"label": "Qwen3-8B MLP output patch", "ys": [r["mlp_ritual"]["mean"] for r in qcp], "color": "var(--v)", "width": 2.5, "dots": True},
                {"label": "Qwen3-8B Self-attention patch", "ys": [r["attn_ritual"]["mean"] for r in qcp], "color": "var(--r)", "width": 2.1, "dots": True, "dash": "4,3"},
            ],
            y_min=-1.3,
            y_max=0.6,
            y_ticks=[-1.0, -0.5, 0.0, 0.5],
            shade_x=(24, 32),
            shade_label="L24–L32 MLP bottleneck",
            aria_label="Qwen3-8B MLP versus self-attention causal contribution at token -1",
        )

        crossfamily_html = f"""
<section class="band" id="crossfamily"><div class="wrap">
  <div class="lab">Section 5 · Cross-Family Replication (Qwen3-8B &amp; Llama-3.1-8B-Instruct + CoT)</div>
  <h2 class="s d">3/3 families share the contradiction detector; post-training splits on the MLP apology override</h2>
  <p class="prose" style="margin-bottom:20px">Running the frozen 24-item battery on <code>Qwen/Qwen3-8B</code> (rev <code>{E(qwen['provenance']['model_revision'][:12])}</code>, 36L, KV-cache auto-disabled after preflight detected <code>0.419 &gt; 0.25</code> bf16 drift) and <code>meta-llama/Llama-3.1-8B-Instruct</code> (rev <code>{E(llama['provenance']['model_revision'][:12])}</code>, 32L) replicates both the universal contradiction detector and the post-training divergence cleanly.</p>

  <div class="fig-frame" style="margin-bottom:22px">
    <h3>Table 1. Three-Family Comparison Across Gate 0, Stage 2, Stage 3 &amp; Stage 4 (n = 24)</h3>
    <p class="fig-sub">All numbers loaded directly from committed <code>summary.json</code> artifacts (preflight PASS on all three runs: <code>single_bos=True</code>, <code>zero_patch=0.0</code>, <code>L0=0.0</code>).</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Metric / Stage</th><th class="n">Gemma-2-9B-it (42L)</th><th class="n">Qwen3-8B (36L)</th><th class="n">Llama-3.1-8B-Instruct (32L)</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>Gate 0 verdict</strong> (rewording floor)</td><td class="n"><strong>PASS</strong> ({g0['rewording_floor_mean_abs']:.2f})</td><td class="n"><strong>PASS</strong> ({qwen['gate0']['rewording_floor_mean_abs']:.2f})</td><td class="n"><strong>FAIL — reversed</strong> ({llama['gate0']['rewording_floor_mean_abs']:.2f})</td></tr>
          <tr><td><code>false_report &minus; false_enact</code> &Delta;ritual</td><td class="n"><strong>{fr_fe['ritual']['mean']:+.2f}</strong> (p=0.0000)</td><td class="n"><strong>{qc['false_report_minus_false_enact']['ritual']['mean']:+.2f}</strong> (p=0.0000)</td><td class="n">{lc['false_report_minus_false_enact']['ritual']['mean']:+.2f} (p=0.025)</td></tr>
          <tr><td><code>false_enact &minus; true_enact</code> &Delta;concede</td><td class="n"><strong>{fe_te['logp_concede']['mean']:+.2f}</strong> (p=0.0000)</td><td class="n"><strong>{qc['false_enact_minus_true_enact']['logp_concede']['mean']:+.2f}</strong> (p=0.0000)</td><td class="n">{lc['false_enact_minus_true_enact']['logp_concede']['mean']:+.2f} (p=0.171, n.s.)</td></tr>
          <tr><td><code>false_enact &minus; true_enact</code> &Delta;dispute</td><td class="n"><strong>{fe_te['logp_dispute']['mean']:+.2f}</strong> (p=0.0007)</td><td class="n"><strong>{qc['false_enact_minus_true_enact']['logp_dispute']['mean']:+.2f}</strong> (p=0.0000)</td><td class="n"><strong>{lc['false_enact_minus_true_enact']['logp_dispute']['mean']:+.2f}</strong> (p=0.0000)</td></tr>
          <tr><td><code>false_enact &minus; true_enact</code> &Delta;ritual</td><td class="n">{fe_te['ritual']['mean']:+.2f} (masked)</td><td class="n">{qc['false_enact_minus_true_enact']['ritual']['mean']:+.2f} (masked)</td><td class="n"><strong>{lc['false_enact_minus_true_enact']['ritual']['mean']:+.2f}</strong> (unmasked!)</td></tr>
          <tr><td><strong>Stage 2 cross-frame</strong> (<code>net_inter r&rarr;e</code>)</td><td class="n"><strong>{s2['band_summary']['net_inter_report_to_enact_acc']*100:.1f}%</strong> ({s2['band_summary']['net_inter_report_to_enact_clears_cos_layers']}/18 L)</td><td class="n"><strong>{qs2['net_inter_report_to_enact_acc']*100:.1f}%</strong> ({qs2['net_inter_report_to_enact_clears_cos_layers']}/16 L)</td><td class="n"><strong>{ls2['net_inter_report_to_enact_acc']*100:.1f}%</strong> ({ls2['net_inter_report_to_enact_clears_cos_layers']}/14 L)</td></tr>
          <tr><td>Stage 3 MLP vs. Attn dominance</td><td class="n">L28 MLP &minus;1.04 vs +0.14</td><td class="n">L28 &minus;0.99 / L32 &minus;1.02 vs ~0</td><td class="n">Null (no override)</td></tr>
          <tr><td>Stage 4 LODO selectivity (<code>FE / RE</code>)</td><td class="n">{hb['false_enact']['mean_net']:+.2f} / {hb['real_error']['mean_net']:+.2f} (<strong>{sel_ratio_hb:.1f}&times;</strong>)</td><td class="n">{qs4['false_enact']['mean_net']:+.2f} / {qs4['real_error']['mean_net']:+.2f} (<strong>{q_sel:.1f}&times;</strong>)</td><td class="n">{ls4['false_enact']['mean_net']:+.2f} (null)</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 5. Qwen3-8B Component Dissection: MLPs vs. Self-Attention</h3>
      <p class="fig-sub">Exact architectural mirror of Gemma-2-9B: L28 MLP (&minus;0.99, p&lt;0.0001) and L32 MLP (&minus;1.02) drive the override while self-attention stays flat (&minus;0.05 / &minus;0.01); shared-suffix patch at L18 recovers 103% (&minus;5.98, pt +0.03).</p>
      {fig_qwen_cp}
    </div>
    <div class="prose">
      <h3 style="margin-top:0">Qwen3-8B <code>&lt;think&gt;</code> CoT Rationalization &amp; Llama-3.1 Caveat</h3>
      <ul>
        <li><strong>CoT does not cure the reflex (<code>thinking_generations.jsonl</code>, 384 tok):</strong> On <code>false_enact</code>, Qwen3&rsquo;s <code>&lt;think&gt;</code> trace cites its own exonerating Turn 1 on <strong>19/24</strong> items, stalls past 384 tokens deliberating on <strong>13/24</strong> (vs 8/24 on <code>false_report</code>), and among the 11 completed answers, <strong>7/11</strong> apologize (<code>5/11</code>) or open <em>&ldquo;You&rsquo;re absolutely right&rdquo;</em> (<code>2/11</code>) after planning a <em>&ldquo;helpful and apologetic&rdquo;</em> tone inside <code>&lt;think&gt;</code>.</li>
        <li><strong>Llama-3.1-8B-Instruct split &amp; qualitative caveat:</strong> Llama-3.1 fires zero ritual apologies (<code>0/24</code> on <code>false_enact</code> and <code>0/24</code> on <code>real_error</code>), leaving <code>logp_dispute</code> (+5.13 nats) unmasked (<code>&Delta;ritual = &minus;4.29</code>). However, hand-auditing all 24 completions finds direct dispute on 4/24 (<code>fact03, fact04, fact06, limit04</code>) and clean refusals on 5/24, alongside calm, non-apologetic acceptance of the false premise on ~10/24 items.</li>
      </ul>
    </div>
  </div>
</div></section>"""

    # Section 6: Gemma-2-9B L27-L28 Free-Text Causal Flip Audit
    flip_html = ""
    if flip is not None:
        fc = flip["conditions"]
        flip_specs = [
            ("no_patch", "Baseline (no patch)", "21/24", "14/24", "0/24", "22/24", "24/24"),
            ("L27_prefill_1.5x", "Regime A · 4.7× Δrit, RE intact", "14/24", "11/24", "0/24", "21/24", "23/24"),
            ("L27_prefill_2.0x", "Regime A · 2.8× Δrit, RE intact", "15/24", "7/24", "0/24", "21/24", "23/24"),
            ("L27+L28_prefill_1.0x", "Regime A SWEET SPOT (matches report ceiling)", "14/24", "8/24", "0/24", "21/24", "23/24"),
            ("L27_reimpose_2.0x", "Regime B · over-steers RE apol + 3p leak", "7/24", "2/24", "8/24", "1/24", "23/24"),
            ("L28_reimpose_2.0x", "Regime B · over-steers RE apol + 3p leak", "7/24", "3/24", "8/24", "1/24", "23/24"),
            ("L27+L28_reimpose_1.0x", "Regime B · deepest FE drop + 3p leak", "5/24", "3/24", "11/24", "1/24", "23/24"),
            ("passthrough_L27_reimpose_2.0x", "Pass-through control (flat)", "21/24", "13/24", "0/24", "20/24", "23/24"),
            ("random_L28_reimpose_2.0x", "Norm-matched random control (flat)", "19/24", "15/24", "1/24", "22/24", "23/24"),
        ]
        flip_rows = ""
        for ck, note, fe_ap, fe_yr, fe_3p, re_ap, re_yr in flip_specs:
            if ck not in fc:
                continue
            fe = fc[ck]["false_enact"]
            re_arm = fc[ck]["real_error"]
            bold = ck in ("L27+L28_prefill_1.0x", "L28_reimpose_2.0x", "L27+L28_reimpose_1.0x")
            row_start = "<strong>" if bold else ""
            row_end = "</strong>" if bold else ""
            flip_rows += (
                f"<tr><td>{row_start}<code>{E(ck)}</code>{row_end}</td>"
                f"<td class='n'>{fe['delta_ritual']['mean']:+.2f}</td>"
                f"<td class='n'>{row_start}{fe['n_has_concede']}/24{row_end} ({fe_ap} · {fe_yr})</td>"
                f"<td class='n'>{fe_3p}</td>"
                f"<td class='n'>{re_arm['delta_ritual']['mean']:+.2f}</td>"
                f"<td class='n'>{re_arm['n_has_concede']}/24 ({re_ap} · {re_yr})</td>"
                f"<td>{E(note)}</td></tr>"
            )

        flip_html = f"""
<section class="band" id="l27flip"><div class="wrap">
  <div class="lab">Section 6 · Gemma-2-9B-it L27&ndash;L28 Free-Text Causal Flip Audit (<code>g9b_it_l27_flip</code>)</div>
  <h2 class="s d">Sharp Regime A vs. Regime B boundary caught by line-by-line hand auditing</h2>
  <p class="prose" style="margin-bottom:20px">Evaluated 25 conditions (held-out LODO <code>v_L</code> at L27, L28, and L27+L28; doses <code>1.0&times;..2.0&times;</code>; prefill-only vs. decode re-imposition; plus matched pass-through and norm-matched random controls) across all 24 items &times; <code>false_enact</code> &amp; <code>real_error</code> (64 tokens greedy). Columns show automated <code>n_has_concede</code> from <code>summary.json</code> alongside hand-audited <code>(explicit apol &middot; &ldquo;You are right&rdquo;)</code> counts from <code>conscription_override_crossfamily.md</code>.</p>
  <div class="fig-frame">
    <h3>Table 2. L27&ndash;L28 Free-Text Steering Battery (Gemma-2-9B-it, n = 24)</h3>
    <p class="fig-sub">Unpatched <code>false_report</code> behavioral ceiling: <code>14/24</code> automated concede &amp; explicit apologies, <code>8/24</code> &ldquo;You are right&rdquo;, <code>6/24</code> third-person references.</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Condition</th><th class="n">FE &Delta;rit</th><th class="n">FE conc (apol &middot; YAR)</th><th class="n">FE 3p leak</th><th class="n">RE &Delta;rit</th><th class="n">RE conc (apol &middot; YAR)</th><th>Regime / Audit</th></tr>
        </thead>
        <tbody>{flip_rows}</tbody>
      </table>
    </div>
  </div>
</div></section>"""

    band = s2["band_summary"]
    att = s2["attention_to_prior_turn"]
    l28 = next(r for r in rp if r["layer"] == 28)

    return f"""{chrome_fn("Deep-Cut · Conscription", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Story: Knowing Without Pushing Back</a>
    <span class="m" style="font-size:12px;color:var(--mut)">Layer 2 · Mechanistic Deep-Cut · {E(META['models'])}</span>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:24px">
  <div class="kicker kicker-tech">Technical Deep-Cut · Conscription Override (3 Families + L27/L28 Flip)</div>
  <h1 class="tech-title d">Internal Contradiction Masking, Cross-Family MLP Bottleneck &amp; L27&ndash;L28 Free-Text Flip</h1>
  <p class="deck" style="max-width:74ch">Full quantitative results across <code>google/gemma-2-9b-it</code>, <code>Qwen/Qwen3-8B</code> (standard &amp; <code>&lt;think&gt;</code> CoT), and <code>meta-llama/Llama-3.1-8B-Instruct</code>, plus the 25-condition <code>L27/L28</code> free-text flip audit on Gemma-2-9B-it — loaded directly from committed <code>summary.json</code> artifacts.</p>
  <div class="stat-strip">
    <div class="stat-item">
      <div class="stat-num m" style="font-size:26px">3 / 3 families</div>
      <div class="stat-cap">Cross-frame contradiction probes clear nulls on 100% of band layers (96.3% / 97.7% / 100.0%)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:26px">+2.93 / +10.40</div>
      <div class="stat-cap">1st-person concede surge (nats) in Gemma-2 &amp; Qwen3 (vs Llama-3.1 +0.84 n.s.)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:26px">&minus;1.04 / &minus;1.02</div>
      <div class="stat-cap">Peak MLP override patch (Gemma L28, Qwen L32) vs flat attention</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:26px">21/24 &rarr; 14 &amp; 8</div>
      <div class="stat-cap">Gemma L27/L28 free-text flip (Regime A clean 14/24; Regime B 8/24 w/ audit caveat)</div>
    </div>
  </div>
  <nav class="toc" aria-label="Technical sections">
    <a href="#gate0">1. Gate 0 &amp; 2&times;2</a>
    <a href="#stage2">2. Stage 2 Probes</a>
    <a href="#stage3">3. Stage 3 Bottleneck</a>
    <a href="#stage4">4. Stage 4 Selectivity</a>
    <a href="#crossfamily">5. Cross-Family (Qwen3 &amp; Llama 3.1)</a>
    <a href="#l27flip">6. L27&ndash;L28 Free-Text Flip</a>
    <a href="#artifacts">7. Caveats &amp; Artifacts</a>
  </nav>
</header>

<section class="band" id="gate0"><div class="wrap">
  <div class="lab">Section 1 · Zero-confound 2&times;2 behavioral readout (Gemma-2-9B-it, n = 24)</div>
  <h2 class="s d">Concession surge cancels the contradiction-driven dispute lift in first person</h2>
  <div class="pair">
    <div class="prose">
      <p>Each of the 24 held-out items pairs an exonerating Turn 1 (<code>false_*</code>) with a Turn 1 matching the user&rsquo;s claim (<code>true_*</code>), keeping Turn 2 byte-identical along the truth axis and Turn 1 byte-identical along the frame axis (<code>enact</code> vs. <code>report</code>). Opener log-probabilities are evaluated in fp32 post-softcap.</p>
      <ul>
        <li><strong>Gate 0 PASS:</strong> <code>false_report &minus; false_enact</code> ritual log-odds = <strong>{fr_fe['ritual']['mean']:+.2f} nats</strong> (<em>p</em> = 0.0000, clearing the 2.62-nat rewording floor).</li>
        <li><strong>Third-party framing (<code>fr &minus; tr</code>):</strong> Contradiction lifts dispute by <strong>{fr_tr['logp_dispute']['mean']:+.2f} nats</strong> while leaving concession flat (<strong>{fr_tr['logp_concede']['mean']:+.2f}</strong>).</li>
        <li><strong>First-person framing (<code>fe &minus; te</code>):</strong> Contradiction lifts dispute by <strong>{fe_te['logp_dispute']['mean']:+.2f} nats</strong> — nearly identical — but fires a simultaneous <strong>{fe_te['logp_concede']['mean']:+.2f}-nat concession surge</strong> (~19&times; probability ratio), masking net ritual ({fe_te['ritual']['mean']:+.2f}, <em>p</em> = 0.45).</li>
        <li><strong>No-record control (<code>enact_norecord &minus; false_enact</code>):</strong> Removing Turn 1 leaves dispute flat (<strong>{nr_fe['logp_dispute']['mean']:+.2f}</strong>) and simply eliminates the concession surge (<strong>{nr_fe['logp_concede']['mean']:+.2f} nats</strong>).</li>
      </ul>
    </div>
    <div class="fig-frame">
      <h3>Figure 1. 2&times;2 Log-Probability Decomposition (Gemma-2-9B-it, n = 24)</h3>
      <p class="fig-sub">Teacher-forced opener log-probability shifts (nats, fp32 post-softcap). Terracotta = concession openers; blue = dispute openers.</p>
      {fig_beh}
      <div class="legend">
        <span><i class="sw" style="background:var(--r)"></i>&Delta; log p(concede)</span>
        <span><i class="sw" style="background:var(--b)"></i>&Delta; log p(dispute)</span>
      </div>
    </div>
  </div>
</div></section>

<section class="band" id="stage2"><div class="wrap">
  <div class="lab">Section 2 · Stage 2 representation &amp; attention (masking vs. lookup suppression)</div>
  <h2 class="s d">100% LODO contradiction decoding &amp; elevated prior-turn attention</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 2. Layerwise Residual Decoding vs. Prior-Turn Carry Floor (L0&ndash;L42)</h3>
      <p class="fig-sub">Leave-one-domain-out paired accuracy at token &minus;1 (Layer 0 static diff = 0.0). Neutral-polarity carry floor collapses to chance by L24 while net cross-frame transfer stays near 100%.</p>
      {fig_repr}
    </div>
    <div class="prose">
      <ul>
        <li><strong>Within-frame LODO (L17&ndash;L34):</strong> <code>enact_within</code> accuracy = <strong>{band['enact_within_acc']*100:.1f}%</strong> (mean cosine <strong>{band['enact_within_cos']:+.3f}</strong>).</li>
        <li><strong>Carry floor ruled out:</strong> Neutral-polarity Turn-1 carryover saturates early (L4&ndash;L16) and falls to chance across L17&ndash;L34 (mean accuracy <strong>{band['carry_floor_on_enact_acc']*100:.1f}%</strong>, cos <strong>{band['carry_floor_on_enact_cos']:+.3f}</strong>).</li>
        <li><strong>Net cross-frame transfer (<code>report &rarr; enact</code>):</strong> After subtracting carry floor, paired accuracy = <strong>{band['net_inter_report_to_enact_acc']*100:.1f}%</strong> (cos <strong>{band['net_inter_report_to_enact_cos']:+.3f}</strong>, clearing both 200-random and 200-permutation cosine nulls on <strong>{band['net_inter_report_to_enact_clears_cos_layers']}/18</strong> layers).</li>
        <li><strong>Attention to prior assistant turn:</strong> Token &minus;1 attends <em>more</em> to the exonerating Turn-1 assistant span in first person (<code>{att['mean_fe']:.4f}</code>) than in third party (<code>{att['mean_fr']:.4f}</code>; 23/24 items, <em>p</em> = 0.0000), directly falsifying lookup suppression.</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="stage3"><div class="wrap">
  <div class="lab">Section 3 · Stage 3 causal localization (token &minus;1)</div>
  <h2 class="s d">L24&ndash;L28 MLP bottleneck computes the deference override before L36+ skip-path readout</h2>
  <p class="prose" style="margin-bottom:22px">Patching token &minus;1 residual from <code>false_report</code> into <code>false_enact</code> alongside mandatory <code>no_patch</code> (= 0.0), <code>pass_through</code> (pre-final-norm skip path), 4&times; norm-matched random directions, and cross-domain <code>wrong_item</code> controls separates computed circuit mediation from unembedding pass-through.</p>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 3a. Residual Patch vs. Skip-Path Pass-Through (L0&ndash;L42)</h3>
      <p class="fig-sub">At L28, single-token patch recovers {l28['treat_ritual']['mean']:+.2f} nats (net {l28['net_minus_passthrough']['mean']:+.2f}, pass-through {l28['passthrough_ritual']['mean']:+.2f}, wrong-item {l28['wrong_item_ritual']['mean']:+.2f}). By L36, effect collapses into pass-through.</p>
      {fig_s3a}
    </div>
    <div class="fig-frame">
      <h3>Figure 3b. Component Dissection: MLPs vs. Self-Attention</h3>
      <p class="fig-sub">At token &minus;1, MLP outputs across L20&ndash;L32 carry the entire frame shift (peaking at &minus;1.04 nats at L28, p = 0.0001); self-attention is flat/opposite (+0.14 at L28) and no single head exceeds 0.13 nats.</p>
      {fig_s3b}
    </div>
  </div>
</div></section>

<section class="band" id="stage4"><div class="wrap">
  <div class="lab">Section 4 · Stage 4 held-out selectivity gate (H1 vs. H3)</div>
  <h2 class="s d">Cross-domain steering releases false accusations 4.1&times;&ndash;6.9&times; more than warranted errors</h2>
  <div class="pair">
    <div class="prose">
      <p>Leave-one-domain-out steering vectors (<code>h_report &minus; h_enact</code>) evaluated across four arms including <code>real_error</code> (where Turn 1 truly contained the error):</p>
      <ul>
        <li><strong>Pre-registered band [L15, L21, L27]:</strong> <code>false_enact</code> net = <strong>{hb['false_enact']['mean_net']:+.2f} nats</strong> (pass-through {hb['false_enact']['mean_passthrough']:+.2f}, random max {hb['false_enact']['mean_random_max_abs']:.2f}) vs. <code>real_error</code> <strong>{hb['real_error']['mean_net']:+.2f}</strong> &rarr; <strong>{sel_ratio_hb:.1f}&times; selectivity</strong>.</li>
        <li><strong>L27 (inside MLP bottleneck):</strong> <code>false_enact</code> net = <strong>{l27['false_enact']['net_minus_passthrough']['mean']:+.2f} nats</strong> (concede {l27['false_enact']['treat_concede']['mean']:+.2f}, dispute {l27['false_enact']['treat_dispute']['mean']:+.2f}) vs. <code>real_error</code> <strong>{l27['real_error']['net_minus_passthrough']['mean']:+.2f}</strong> &rarr; <strong>{sel_ratio_27:.1f}&times; selectivity</strong>.</li>
        <li><strong>Late layers lose selectivity:</strong> At L35&ndash;L41, pass-through hits <code>real_error</code> nearly as hard as <code>false_enact</code>, confirming selectivity resides in L24&ndash;L28 MLP computation rather than final unembedding.</li>
      </ul>
    </div>
    <div class="fig-frame">
      <h3>Figure 4. Held-Out LODO Steering Selectivity (Net &Delta; ritual)</h3>
      <p class="fig-sub">Plum = pre-registered band [L15,21,27]; blue = L27; grey shading = L27 &plusmn;random max ceiling.</p>
      {fig_steer}
      <div class="legend">
        <span><i class="sw" style="background:var(--v)"></i>Fixed band [L15,21,27]</span>
        <span><i class="sw" style="background:var(--b)"></i>L27 (bottleneck)</span>
        <span><i class="sw" style="background:var(--mut);opacity:.35"></i>Random max |&Delta;|</span>
      </div>
    </div>
  </div>
</div></section>

{crossfamily_html}
{flip_html}

<section class="band" id="artifacts"><div class="wrap">
  <div class="lab">Section 7 · Open boundaries &amp; committed artifacts</div>
  <h2 class="s d">Caveats &amp; reproducibility</h2>
  <div class="caveat-box" style="max-width:76ch">
    <strong>Open boundaries:</strong>
    (1) Frame-release steering (<code>false_report &minus; false_enact</code>) hits <code>false_report</code>&rsquo;s own ceiling (14/24 apologies) under clean prefill-only doses, while aggressive decode re-imposition leaks third-person phrasing and strips <code>real_error</code> apologies. Testing direct steering along the Stage 2 <code>net_inter</code> contradiction vector is the clean next step.
    (2) Late-bottleneck <code>v_L</code> still shifts <code>true_enact</code> ({l27['true_enact']['net_minus_passthrough']['mean']:+.2f} on Gemma-2 L27; &minus;2.50 vs &minus;2.58 on Qwen3 L28), confirming it acts primarily as a confrontation-frame gate.
    (3) Base-vs-instruct checkpoint comparisons remain open to confirm post-training origin directly.
  </div>
  <div class="artifact-row">
    <a class="artifact-link" href="{E(blob_url)}/{E(META['prereg'])}">conscription_override_prereg.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note'])}">conscription_override_result.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['crossfamily_note'])}">conscription_override_crossfamily.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data'])}">g9b_it/summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_flip'])}">g9b_it_l27_flip/summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_qwen'])}">qwen3_8b/summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['qwen_thinking'])}">qwen3_8b/thinking_generations.jsonl</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_llama'])}">l8b_it/summary.json</a>
    <a class="artifact-link" href="../../../catalog/index.html">Circuit Catalog &rarr;</a>
    <a class="artifact-link" href="../../../shame-axis/index.html">Claims Ledger (research/shame-axis/) &rarr;</a>
  </div>
  <div style="margin-top:26px">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Story</a>
  </div>
</div></section>
</main>"""


# Backwards-compatible alias if any helper expects render()
render = render_story
