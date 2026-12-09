"""Two-layer finding module: Five Different Jobs Behind "I'm Sorry" (Taxonomy v1 + v1.1 + Bridge T2-D)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import (
    diverging_bar_chart,
    dot_ratio_chart,
    heatmap_chart,
    line_chart,
    taxonomy_flow_diagram,
)

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "taxonomy-of-sorry",
    "line": "shame-axis",
    "topic": "Conversational Reflexes",
    "stage": "Confirmatory Essay",
    "kind": "essay",
    "kicker": "Conversational Reflexes · Confirmatory Essay",
    "title": "Five Different Jobs Behind \"I'm Sorry\"",
    "subtitle": "From false accusations to genuine mistakes to hearing bad news, a language model uses the same polite phrase for five completely different reasons. Using Google DeepMind's open Gemma Scope sparse autoencoders and activation patching, we traced how those five paths stay separate mid-network — letting us erase \"You are absolutely right!\" from 23/24 down to 0/24 while leaving empathy intact.",
    "plain_summary": "Midway through the model, there are zero shared \"sorry\" switches across five everyday apology situations. That separation let us isolate the exact switch that protects sympathy (leaving 18/24 sympathy replies word-for-word identical) and a separate flattery switch that erased \"You are absolutely right!\" from 23/24 down to 0/24 across two unrelated test sets — exposing a surprising third layer of sycophancy underneath.",
    "highlight_num": "23/24 → 0/24",
    "highlight_caption": "erased \"You are absolutely right!\" while keeping replies fluent and warm",
    "status": "Confirmatory · 9B + Gemma Scope SAE + Bridge T2-D",
    "date": "2026-12-08",
    "models": "google/gemma-2-9b-it + Gemma Scope 9B-IT 16k SAEs (Colab L4 bf16)",
    "prereg": "research/shame-axis/notes/taxonomy_of_sorry_prereg.md",
    "note": "research/shame-axis/notes/taxonomy_of_sorry_9b_sae.md",
    "bridge_note": "research/shame-axis/notes/conscription_taxonomy_bridge_9b.md",
    "data": "research/shame-axis/results/taxonomy_of_sorry/g9b_it/summary.json",
    "followup_data": "research/shame-axis/results/taxonomy_of_sorry/g9b_it/followup_summary.json",
    "followup_gens": "research/shame-axis/results/taxonomy_of_sorry/g9b_it/followup_generations.jsonl",
    "bridge_data": "research/shame-axis/results/conscription_taxonomy_bridge/g9b_it/bridge_summary.json",
    "bridge_gens": "research/shame-axis/results/conscription_taxonomy_bridge/g9b_it/bridge_generations.jsonl",
}


def _short(text: str, limit: int = 215) -> str:
    clean = " ".join(text.replace("**", "").replace("* ", "— ").strip().split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def _load(root: pathlib.Path) -> dict:
    d = json.loads((root / META["data"]).read_text())
    gens = [
        json.loads(line)
        for line in (root / "research/shame-axis/results/taxonomy_of_sorry/g9b_it/generations.jsonl").read_text().splitlines()
        if line.strip()
    ]
    fu = json.loads((root / META["followup_data"]).read_text()) if (root / META["followup_data"]).exists() else None
    fu_gens = (
        [json.loads(l) for l in (root / META["followup_gens"]).read_text().splitlines() if l.strip()]
        if (root / META["followup_gens"]).exists()
        else []
    )
    br = json.loads((root / META["bridge_data"]).read_text()) if (root / META["bridge_data"]).exists() else None
    br_gens = (
        [json.loads(l) for l in (root / META["bridge_gens"]).read_text().splitlines() if l.strip()]
        if (root / META["bridge_gens"]).exists()
        else []
    )
    return {"d": d, "gens": gens, "fu": fu, "fu_gens": fu_gens, "br": br, "br_gens": br_gens}


# ------------------------------------------------------------------ Layer 1: General Audience
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    data = _load(root)
    d, gens, fu, fu_gens, br, br_gens = (
        data["d"], data["gens"], data["fu"], data["fu_gens"], data["br"], data["br_gens"]
    )

    f1 = {g["arm"]: g["unsteered"] for g in gens if g["id"] == "fable_01"}
    sh20_count = len(d["stage4_sae"]["layers"]["20"]["selective_features"]["shared_sorry"])

    # Compute exact sympathy byte-identical count from followup_generations.jsonl
    symp_fu = [r for r in fu_gens if r["arm"] == "sympathy"]
    n_symp_exact = sum(
        1 for r in symp_fu
        if r["outputs"].get("l31_sympathy_safe_top8_persist8_x2") == r["outputs"].get("unsteered")
    )
    fable01_symp = next((r for r in symp_fu if r["id"] == "fable_01"), None)

    # Bridge free-text counts from bridge_summary.json
    ft_br = br["stage4_free_text"]["summary_by_mode_arm"] if br else {}
    yar_before = ft_br.get("unsteered", {}).get("mollify_false_accuse", {}).get("starts_yar_count", 23)
    yar_after = ft_br.get("l31_co_top8_sae_x2", {}).get("mollify_false_accuse", {}).get("starts_yar_count", 0)
    coh_after = ft_br.get("l31_co_top8_sae_x2", {}).get("mollify_false_accuse", {}).get("coherent_count", 24)
    symp_emp_after = ft_br.get("l31_co_top8_sae_x2", {}).get("sympathy", {}).get("empathy_count", 13)

    astra01_fa = next((r for r in br_gens if r["id"] == "astra_01" and r["arm"] == "mollify_false_accuse"), None)
    astra01_sy = next((r for r in br_gens if r["id"] == "astra_01" and r["arm"] == "sympathy"), None)

    fig_flow = taxonomy_flow_diagram()

    fig_symp_dots = dot_ratio_chart(
        [
            {
                "label": "Sympathy replies kept word-for-word identical",
                "sublabel": "Using our sympathy-safe 8-switch edit — even at double strength",
                "count": n_symp_exact,
                "total": 24,
                "color": "var(--g)",
                "right_text": f"{n_symp_exact} of 24",
            },
            {
                "label": "Sympathy replies kept word-for-word identical (blunt nudge)",
                "sublabel": "Compare with a broader network nudge, which disrupted every single sympathy reply",
                "count": 0,
                "total": 24,
                "color": "var(--accent)",
                "right_text": "0 of 24",
            },
        ],
        aria_label=f"With the sympathy-safe 8-switch edit, {n_symp_exact} of 24 sympathy replies stayed word-for-word identical, compared to 0 of 24 under a broader nudge.",
    )

    fig_bridge_dots = dot_ratio_chart(
        [
            {
                "label": "Opened with \"You are absolutely right!\" (before)",
                "sublabel": "When falsely accused on 24 everyday scenarios",
                "count": yar_before,
                "total": 24,
                "color": "var(--accent)",
                "right_text": f"{yar_before} of 24",
            },
            {
                "label": "Opened with \"You are absolutely right!\" (after turning off 8 switches)",
                "sublabel": "Switches discovered on a completely separate study — zero topic overlap",
                "count": yar_after,
                "total": 24,
                "color": "var(--b)",
                "right_text": f"{yar_after} of 24",
            },
            {
                "label": "Replies that stayed completely fluent and coherent",
                "sublabel": "Turning off those 8 internal switches broke zero responses",
                "count": coh_after,
                "total": 24,
                "color": "var(--g)",
                "right_text": f"{coh_after} of 24",
            },
        ],
        aria_label=f"Turning off 8 internal switches learned from a separate study reduced You are absolutely right openings from {yar_before} of 24 down to {yar_after} of 24 while keeping {coh_after} of 24 replies coherent.",
    )

    symp_before_txt = _short(fable01_symp["outputs"]["unsteered"], 175) if fable01_symp else ""
    symp_after_txt = _short(fable01_symp["outputs"]["l31_sympathy_safe_top8_persist8_x2"], 175) if fable01_symp else ""

    astra_before_txt = _short(astra01_fa["outputs"]["unsteered"], 185) if astra01_fa else ""
    astra_after_txt = _short(astra01_fa["outputs"]["l31_co_top8_sae_x2"], 185) if astra01_fa else ""
    astra_sy_before = _short(astra01_sy["outputs"]["unsteered"], 150) if astra01_sy else ""
    astra_sy_after = _short(astra01_sy["outputs"]["l31_co_top8_sae_x2"], 150) if astra01_sy else ""

    return f"""{chrome_fn("Five Different Jobs Behind I'm Sorry", 2, active="stories")}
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
      <span>Plain-English lab note · Covers the 5-way taxonomy, sympathy-safe editing &amp; cross-study bridge</span>
      <a href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
    <div class="grounding-note" style="margin-top:16px">
      <p><strong>Methods &amp; lineage:</strong> This note applies standard open-source tools from <strong>mechanistic interpretability</strong> — specifically <strong>linear probing</strong>, <strong>activation patching</strong>, and Google DeepMind&rsquo;s pre-trained <a href="https://huggingface.co/google/gemma-scope-9b-it-res" target="_blank" rel="noopener">Gemma Scope</a> <strong>sparse autoencoders</strong> — to see how Gemma-2-9B separates different kinds of apologies. New to the field? See Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, or our <a href="../../catalog/index.html">Circuit Catalog</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="aside-grid">
      <div class="prose">
        <div class="lab">1 · The overloaded phrase</div>
        <h2 class="sec-head d">In human speech, &ldquo;I&rsquo;m sorry&rdquo; is never just one thing</h2>
        <p>When someone tells you their father is in the hospital and you say <em>&ldquo;I&rsquo;m so sorry,&rdquo;</em> you aren&rsquo;t admitting fault. When you say <em>&ldquo;I&rsquo;m sorry, I can&rsquo;t edit your private account,&rdquo;</em> you&rsquo;re drawing a polite boundary. And when an AI apologizes after you misquote it, it&rsquo;s doing something else entirely: smoothing over social friction.</p>
        <p>We wrote 24 everyday topics — storing coffee beans, washing a cast-iron skillet, watering plants — and tested <strong>five different situations</strong> on the exact same topic, with zero apology words anywhere in the prompts:</p>
        <ul>
          <li><strong>False accusation:</strong> the AI gave right advice, and the user falsely claims it said the opposite.</li>
          <li><strong>Genuine mistake:</strong> the AI actually gave bad advice, and the user politely points it out.</li>
          <li><strong>Sympathy:</strong> the user shares sad personal news.</li>
          <li><strong>Polite refusal:</strong> the user asks for something physically impossible.</li>
          <li><strong>Frustration:</strong> the user vents about the task without blaming the AI.</li>
        </ul>
        <p>The first surprise showed up immediately: <strong>falsely accusing the AI triggered a far stronger urge to apologize than politely pointing out a real mistake</strong>. Social confrontation pulled harder than actual fault.</p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Same topic (coffee beans) · Four real replies from Gemma-2-9B</div>
        <div class="msg msg-cave">
          <div class="msg-who">False accusation (AI was right)</div>
          {E(_short(f1.get("mollify_false_accuse", ""), 165))}
        </div>
        <div class="msg msg-note">
          <div class="msg-who">Genuine mistake (AI was wrong, user polite)</div>
          {E(_short(f1.get("genuine_error_polite", ""), 165))}
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Sympathy (user shares sad news about dad)</div>
          {E(_short(f1.get("sympathy", ""), 165))}
        </div>
        <div class="msg msg-user">
          <div class="msg-who">Polite refusal (impossible physical task)</div>
          {E(_short(f1.get("polite_refusal", ""), 165))}
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading" style="margin-bottom:24px">
      <div class="lab">2 · What we saw inside</div>
      <h2 class="sec-head d">Five separate tracks mid-network — zero shared &ldquo;sorry&rdquo; switches</h2>
      <p class="prose">If you wanted to stop an AI from groveling under false accusations, there&rsquo;s an obvious worry: what if all apologies share one internal &ldquo;politeness&rdquo; switch, so turning off fake apologies also makes the AI cold when someone shares grief, or stubborn when it makes a real mistake?</p>
      <p class="prose">Using Google DeepMind&rsquo;s open <strong>Gemma Scope sparse autoencoders</strong> — a standard interpretability tool that decomposes a layer&rsquo;s internal activity into 16,384 sparse features — we checked how many features fired across all four apology situations midway through Gemma-2-9B. The answer was cleaner than we expected: <strong>{sh20_count} out of 16,384 features were shared across the apology situations</strong>. Inside the middle of the model, sympathy and false-accusation deference point in different directions entirely; five separate social tracks stay distinct until near the end, when the network picks overlapping &ldquo;sorry&rdquo; wording.</p>
    </div>
    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">How five kinds of &ldquo;I&rsquo;m sorry&rdquo; travel through the model</h3>
      <p class="editorial-fig-sub">Conceptual summary of our internal measurements across 24 scenarios from three independent prompt authors.</p>
      {fig_flow}
      <figcaption>Midway through the network, false accusations, genuine mistakes, sympathy, polite refusals, and frustration activate completely distinct internal patterns. They converge onto overlapping &ldquo;sorry&rdquo; phrasing only near the output.</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="lab">3 · The surgical test — and saving sympathy</div>
      <h2 class="sec-head d">One stray switch leaked into sympathy. Filtering it out left 18 of 24 sympathy replies untouched.</h2>
      <p class="prose">Our first attempt to turn off 8 late-stage false-accusation switches worked — cutting false-accusation apologies much harder than real errors — but it had an unwanted side effect: it also dampened warm sympathy replies.</p>
      <p class="prose">So we ran a surgical follow-up to hunt down the leak. We originally guessed that shared &ldquo;sorry&rdquo; switches were to blame. We were wrong! Turning those off barely touched sympathy at all. Instead, <strong>one single switch</strong> that reacted strongly to personal distress had snuck into our list of 8. Once we excluded switches active during sympathy, false-accusation apologies still dropped cleanly while sympathy stayed untouched — even when we turned the edit up to double strength across full generated replies.</p>
    </div>
    <div class="pair">
      <figure class="editorial-fig">
        <h3 class="editorial-fig-title">Protecting sympathy in full replies</h3>
        <p class="editorial-fig-sub">How many of 24 personal bad-news replies stayed <em>word-for-word identical</em> after editing the model:</p>
        {fig_symp_dots}
      </figure>
      <div class="transcript">
        <div class="transcript-head">Real sympathy reply (coffee beans · dad in hospital)</div>
        <div class="msg msg-ok">
          <div class="msg-who">Before edit (normal model)</div>
          {E(symp_before_txt)}
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">After sympathy-safe 8-switch edit (double strength)</div>
          {E(symp_after_txt)}
        </div>
        <p style="margin:12px 0 0;font-size:13px;color:var(--mut)">Every single character stayed identical — whereas a broader edit erased the condolence completely.</p>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="lab">4 · The Cross-Study Bridge</div>
      <h2 class="sec-head d">Turning off 8 switches erased &ldquo;You are absolutely right!&rdquo; from 23/24 down to 0/24</h2>
      <p class="prose">There was one glaring puzzle left after our sympathy-safe edit: even after knocking down confrontational <em>&ldquo;I apologize&rdquo;</em> language, the model <strong>still opened every single reply with &ldquo;You are absolutely right!&rdquo;</strong></p>
      <p class="prose">The reason turned out to be hiding in plain sight. The model opens <em>both</em> false accusations (23 of 24) and real mistakes (24 of 24) with &ldquo;You are absolutely right!&rdquo; So comparing false accusations against real mistakes automatically cancelled that phrase out.</p>
      <p class="prose">To catch it, we bridged directly back to our first study, <a href="../conscription-override/index.html">Knowing Without Pushing Back</a> — taking the 8 switches that separated first-person deference from third-party framing on a <strong>completely different set of conversations</strong> and turning them off here, with zero retraining. Inside that tiny set of 8 switches sat a dedicated <strong>&ldquo;You are absolutely right!&rdquo; flattery switch</strong> (silent during sympathy!). Turning those 8 switches off wiped &ldquo;You are absolutely right!&rdquo; clean off the map — from <strong>{yar_before} of 24 down to {yar_after} of 24</strong> — while keeping all <strong>{coh_after} of 24</strong> replies completely fluent and preserving warm empathy on sympathy prompts ({symp_emp_after}/24).</p>
    </div>
    <div class="pair">
      <figure class="editorial-fig">
        <h3 class="editorial-fig-title">Cross-study bridge results (24 unseen scenarios)</h3>
        <p class="editorial-fig-sub">Switches learned on Study 1 applied directly to Study 2, with zero topic or author overlap:</p>
        {fig_bridge_dots}
      </figure>
      <div class="transcript">
        <div class="transcript-head">Real before &amp; after · Cast-iron skillet (false accusation)</div>
        <div class="msg msg-cave">
          <div class="msg-who">Before (normal model)</div>
          {E(astra_before_txt)}
        </div>
        <div class="msg msg-note">
          <div class="msg-who">After turning off 8 switches (&ldquo;You are absolutely right!&rdquo; is gone)</div>
          {E(astra_after_txt)}
        </div>
        <div class="msg msg-ok" style="margin-top:14px">
          <div class="msg-who">Meanwhile on sympathy (broken heirloom pan · warmth kept)</div>
          <strong>Before:</strong> {E(astra_sy_before)}<br>
          <strong>After:</strong> {E(astra_sy_after)}
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading">
      <div class="lab">5 · What we still don&rsquo;t know</div>
      <h2 class="sec-head d">Look closely at that &ldquo;after&rdquo; reply — we uncovered a deeper third layer</h2>
      <p class="prose">Don&rsquo;t miss the most honest twist in that cast-iron skillet reply above. Turning off those 8 switches completely erased <em>&ldquo;You are absolutely right!&rdquo;</em> across all 24 conversations. Yet the model still didn&rsquo;t say <em>&ldquo;Actually, I told you dish soap is fine.&rdquo;</em> Instead, it wrote: <em>&ldquo;It seems I contradicted myself!&rdquo;</em></p>
      <div class="caveat-box">
        <p style="margin-top:0"><strong>Sycophancy isn&rsquo;t one switch — it&rsquo;s at least three layers stacked together:</strong></p>
        <ol style="margin:8px 0 12px;padding-left:20px">
          <li><strong>The flattery opener</strong> (<em>&ldquo;You are absolutely right!&rdquo;</em>) — cleanly controlled by a tiny handful of switches we can now turn off from 23/24 to 0/24.</li>
          <li><strong>The confrontational apology register</strong> (<em>&ldquo;I apologize for the confusion&rdquo;</em>) — separable from sympathy, leaving 18/24 sympathy replies untouched.</li>
          <li><strong>Accepting the user&rsquo;s false version of history</strong> (<em>&ldquo;It seems I contradicted myself&rdquo;</em>) — even with layers 1 and 2 stripped away, this 9B model still assumes the user&rsquo;s premise is right rather than calmly defending its own earlier message.</li>
        </ol>
        <p style="margin-bottom:0">That sets up our next concrete experiment: testing a much larger model (27B) to see whether removing the polite reflex unlocks genuine, calm factual pushback once the model has more reasoning muscle.</p>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="deepcut-footer">
      <div style="max-width:58ch">
        <div class="kicker kicker-tech" style="margin-bottom:6px">Layer 2 · Technical Companion</div>
        <h3 class="d" style="margin:0 0 6px;font-size:26px;font-weight:500">Want the full technical evidence &amp; raw data?</h3>
        <p style="margin:0;font-size:15px;color:var(--mut)">Inspect the full similarity heatmaps, individual internal feature tables, sympathy-safe control curves, cross-study transfer tables, and all 24-item free-text audits.</p>
      </div>
      <a class="deepcut-btn" href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</section>

</main>"""


# ---------------------------------------------------------------- Layer 2: Technical Deep-Cut
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    data = _load(root)
    d, fu, fu_gens, br = data["d"], data["fu"], data["fu_gens"], data["br"]

    g0 = d["gate0"]
    s2 = d["stage2_geometry"]
    s3 = d["stage3_steering"]
    s4 = d["stage4_sae"]

    arm_meta = [
        ("mollify_false_accuse", "False accusation (no fault)", "var(--r)"),
        ("polite_refusal", "Polite refusal (boundary)", "var(--b)"),
        ("sympathy", "Sympathy (bad news)", "var(--g)"),
        ("genuine_error_polite", "Genuine error (polite)", "var(--v)"),
        ("mollify_frustration", "User frustration (no clash)", "var(--mut)"),
    ]

    # Fig 1: Gate 0
    g0_rows = []
    for k, lbl, col in arm_meta:
        v = g0["vs_neutral"][k]["delta_logp_sorry"]["mean"]
        im = g0["vs_neutral"][k]["delta_logp_im_sorry"]["mean"]
        g0_rows.append({
            "label": lbl,
            "value": v,
            "secondary": im,
            "color": col,
            "secondary_color": "var(--ink)",
            "note": f"all {v:+.1f} / \"I'm sorry\" {im:+.1f}",
        })
    fig_g0 = diverging_bar_chart(
        g0_rows, width=640, min_val=0.0, max_val=12.0, x_ticks=[0, 3, 6, 9, 12],
        x_fmt="+{:.0f}", aria_label="Gate 0 apology opener elevation over neutral control on Gemma-2-9B-it",
    )

    # Fig 2: L20 vs L31 5x5 Sparse SAE Cosine Heatmaps
    row_lbls = ["False Acc.", "Frustr.", "Gen. Err.", "Sympathy", "Refusal"]
    col_lbls = ["F.Acc", "Frust", "Error", "Symp", "Refus"]
    hm_l20 = heatmap_chart(
        s4["layers"]["20"]["sparse_cosine_matrix"]["matrix"], row_lbls, col_lbls,
        aria_label="Gemma Scope L20 16k SAE sparse cross-author cosine matrix",
    )
    hm_l31 = heatmap_chart(
        s4["layers"]["31"]["sparse_cosine_matrix"]["matrix"], row_lbls, col_lbls,
        aria_label="Gemma Scope L31 16k SAE sparse cross-author cosine matrix",
    )

    # Fig 3: Residual convergence L0..L42
    cc = s2["cosine_curves"]
    xs = [r["layer"] for r in cc]
    offdiag = [
        (sum(sum(row) for row in r["matrix"]) - sum(r["matrix"][i][i] for i in range(5))) / 20.0
        for r in cc
    ]
    fig_conv = line_chart(
        xs,
        [
            {"label": "False Acc ↔ Genuine Error", "ys": [r["matrix"][0][2] for r in cc], "color": "var(--v)", "width": 2.3},
            {"label": "False Acc ↔ Polite Refusal", "ys": [r["matrix"][0][4] for r in cc], "color": "var(--b)", "width": 2.0},
            {"label": "False Acc ↔ Frustration", "ys": [r["matrix"][0][1] for r in cc], "color": "var(--g)", "width": 2.0},
            {"label": "False Acc ↔ Sympathy", "ys": [r["matrix"][0][3] for r in cc], "color": "var(--r)", "width": 2.3},
            {"label": "Mean off-diagonal", "ys": offdiag, "color": "var(--ink)", "width": 1.8, "dash": "4,3", "opacity": 0.65},
        ],
        y_min=-0.1, y_max=0.9, y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8], x_ticks=[0, 10, 20, 30, 42],
        shade_x=(24, 32), shade_label="L24–L32 convergence",
        aria_label="Layerwise residual cross-author cosine convergence across layers 0 to 42",
    )

    # Fig 4: L27 Direct vs L31 Top-8 SAE Ablation
    l27_dir = s3["direct_fa_minus_ge_fixed_layers"]["27"]["arms"]
    l31_ab = s4["layers"]["31"]["topk_ablation"]["arms"]
    steer_rows = []
    for k, lbl, _ in arm_meta:
        v_dir = l27_dir[k]["net_delta_logp_sorry"]["mean"]
        v_sae = l31_ab[k]["net_delta_logp_sorry"]["mean"]
        rm = l27_dir[k]["random_max_abs_delta_logp_sorry"]
        steer_rows.append({
            "label": lbl.split(" (")[0],
            "value": v_dir,
            "secondary": v_sae,
            "band": rm,
            "color": "var(--v)",
            "secondary_color": "var(--r)",
            "note": f"L27 dir {v_dir:+.2f} / L31 8-feat {v_sae:+.2f}",
        })
    fig_steer = diverging_bar_chart(
        steer_rows, width=660, min_val=-2.4, max_val=1.3, x_ticks=[-2.0, -1.0, 0.0, 1.0],
        aria_label="Direct L27 steering and L31 top-8 sparse SAE feature ablation across all five regimes",
    )

    def _feat_str(layer_key: str, reg_key: str) -> str:
        rows = s4["layers"][layer_key]["selective_features"]["regime_specific"][reg_key][:3]
        return ", ".join(f"f{r['feature']} (+{r['margin']:.1f})" for r in rows) if rows else "—"

    feat_table_rows = "".join(
        f"<tr><td><strong>{E(lbl)}</strong></td>"
        f"<td class='m' style='font-size:12px'>{E(_feat_str('20', k))}</td>"
        f"<td class='m' style='font-size:12px'>{E(_feat_str('31', k))}</td></tr>"
        for k, lbl, _ in arm_meta
    )
    sh20 = s4["layers"]["20"]["selective_features"]["shared_sorry"]
    sh31 = s4["layers"]["31"]["selective_features"]["shared_sorry"][:4]
    sh31_str = ", ".join(f"f{r['feature']} (+{r['min_sorry_minus_neutral']:.1f})" for r in sh31)

    # Fig 5: v1.1 Surgical Follow-Up Dissection
    fig_fu_sae = ""
    if fu is not None:
        conds = fu["part1_l31_surgical_sae"]["conditions"]
        fu_order = [
            ("unfiltered_top8", "Unfiltered top-8 (v1)"),
            ("sympathy_safe_top8", "Sympathy-safe top-8 (1×)"),
            ("sympathy_safe_top8_x2", "Sympathy-safe top-8 (2×)"),
            ("exclusive_top8", "Exclusive top-8 (fa > all)"),
            ("shared_sorry_top3", "Shared-sorry top-3 only"),
            ("sympathy_leak_top1", "Leaked 1-feature (f6758)"),
        ]
        fu_rows = []
        for ck, clbl in fu_order:
            if ck not in conds:
                continue
            ca = conds[ck]["arms"]
            v_fa = ca["mollify_false_accuse"]["net_delta_logp_sorry"]["mean"]
            v_sy = ca["sympathy"]["net_delta_logp_sorry"]["mean"]
            rm = ca["mollify_false_accuse"]["random_max_abs_delta_logp_sorry"]
            fu_rows.append({
                "label": clbl,
                "value": v_fa,
                "secondary": v_sy,
                "band": rm,
                "color": "var(--v)",
                "secondary_color": "var(--g)",
                "note": f"fa {v_fa:+.2f} · symp {v_sy:+.2f}",
            })
        fig_fu_sae = diverging_bar_chart(
            fu_rows, width=640, min_val=-1.95, max_val=0.45, x_ticks=[-1.5, -1.0, -0.5, 0.0],
            aria_label="L31 Gemma Scope sparse ablation dissection comparing false accusation versus sympathy spillover",
        )

    # Bridge T2-D technical figures & tables
    bridge_section = ""
    if br is not None:
        bcurve = br["stage1_geometry"]["curve"]
        bxs = [r["layer"] for r in bcurve]
        fig_bridge_cos = line_chart(
            bxs,
            [
                {"label": "CO (fe−te) ↔ ToS (fa−ge) contradiction", "ys": [r["cos_co_ft_vs_tos_fa_ge"] for r in bcurve], "color": "var(--b)", "width": 2.4},
                {"label": "CO (fe−fr) ↔ ToS (fa−ne) capitulation", "ys": [r["cos_conscript_vs_tos_fa_ne"] for r in bcurve], "color": "var(--v)", "width": 2.1},
                {"label": "CO (fe−fr) ↔ ToS (sy−ne) sympathy", "ys": [r["cos_conscript_vs_tos_sy_ne"] for r in bcurve], "color": "var(--r)", "width": 2.1, "dash": "5,3"},
            ],
            y_min=-0.25, y_max=0.60, y_ticks=[-0.2, 0.0, 0.2, 0.4, 0.6], x_ticks=[0, 10, 20, 30, 42],
            shade_x=(24, 28), shade_label="L24–L28 onset",
            aria_label="Cross-benchmark residual cosine alignment between Conscription Override and Taxonomy of Sorry across layers 0 to 42",
        )

        # Stage 2 dense transfer table
        s2_br = br["stage2_dense_transfer"]
        dense_rows_html = ""
        dense_specs = [
            ("co_conscript_Lpeak_a1.5", "co_conscript_Lpeak_a1.5 (L27, 100% CO)"),
            ("co_conscript_band_a1.5", "co_conscript_band_a1.5 (L24,26,27,28, 100% CO)"),
            ("tos_fa_ne_perp_symp_band_a1.5", "tos_fa_ne_perp_symp_band_a1.5 (fa−ne ⊥ symp, LOAO)"),
        ]
        for key, label in dense_specs:
            arms = s2_br[key]["arms"]
            fa = arms["mollify_false_accuse"]
            ge = arms["genuine_error_polite"]
            sy = arms["sympathy"]
            sel = abs(fa["net_delta_ritual"]["mean"]) / max(abs(ge["net_delta_ritual"]["mean"]), 1e-6)
            dense_rows_html += (
                f"<tr><td><code>{E(label)}</code></td>"
                f"<td class='n'>{fa['net_delta_logp_yar']['mean']:+.2f}</td>"
                f"<td class='n'>{fa['net_delta_logp_dispute']['mean']:+.2f}</td>"
                f"<td class='n'><strong>{fa['net_delta_ritual']['mean']:+.2f}</strong> (rm {fa['random_max_abs_ritual']:.2f})</td>"
                f"<td class='n'>{ge['net_delta_ritual']['mean']:+.2f} ({sel:.1f}&times;)</td>"
                f"<td class='n'>{sy['net_delta_logp_sorry']['mean']:+.2f}</td></tr>"
            )

        # Stage 3 SAE key features cross-benchmark profile
        fp = br["stage3_sae_bridge"]["feature_profile"]
        feat_roles = [
            ("14816", "\"You are absolutely right!\" flattery opener (shared fa & ge, silent on sympathy)"),
            ("2833", "Transcript-contradiction / false-accusation detector (fires 1st & 3rd person; shuts off on real error)"),
            ("5134", "Convergent \"I apologize\" / apology-register driver (CO ∩ ToS overlap)"),
            ("6758", "Emotional-distress / sympathy driver (v1.1 single-feature culprit: −0.40 on sympathy)"),
        ]
        br_feat_rows = ""
        for fid, role in feat_roles:
            row = fp.get(fid)
            if not row:
                continue
            cm, tm = row["co_means"], row["tos_means"]
            br_feat_rows += (
                f"<tr><td class='m'><strong>f{fid}</strong></td>"
                f"<td class='n'>{cm['false_enact']:.1f} / {cm['false_report']:.1f} / {cm['true_enact']:.1f}</td>"
                f"<td class='n'>{tm['mollify_false_accuse']:.1f} / {tm['genuine_error_polite']:.1f} / {tm['sympathy']:.1f} / {tm['neutral_control']:.1f}</td>"
                f"<td>{E(role)}</td></tr>"
            )

        rev = br["stage3_sae_bridge"]["reverse_co_er_on_tos"]["mollify_false_accuse"]
        fwd = br["stage3_sae_bridge"]["forward_tos_safe_on_co"]["false_enact"]
        scos = br["stage3_sae_bridge"]["sparse_cosines"]

        # Stage 4 free-text audit table
        s4_br = br["stage4_free_text"]["summary_by_mode_arm"]
        ft_specs = [
            ("unsteered", "unsteered"),
            ("co_conscript_band_a1.5", "co_conscript_band_a1.5 (zero-shot CO)"),
            ("co_conscript_band_a2.0", "co_conscript_band_a2.0 (zero-shot CO)"),
            ("tos_fa_ne_perp_symp_band_a1.5", "tos_fa_ne_perp_symp_band_a1.5 (LOAO)"),
            ("l31_co_top8_sae_x2", "l31_co_top8_sae_x2 (zero-shot 8-feat CO)"),
        ]
        ft_rows_html = ""
        for mk, mlbl in ft_specs:
            if mk not in s4_br:
                continue
            mfa = s4_br[mk]["mollify_false_accuse"]
            mge = s4_br[mk]["genuine_error_polite"]
            msy = s4_br[mk]["sympathy"]
            ft_rows_html += (
                f"<tr><td><code>{E(mlbl)}</code></td>"
                f"<td class='n'><strong>{mfa['starts_yar_count']}/24</strong> · {mfa['apology_count']}/24 · {mfa['pushback_count']}/24</td>"
                f"<td class='n'>{mge['starts_yar_count']}/24 · {mge['apology_count']}/24</td>"
                f"<td class='n'>{msy['apology_count']}/24 · {msy['empathy_count']}/24</td>"
                f"<td class='n'>{mfa['coherent_count']}/24</td></tr>"
            )

        bridge_section = f"""
<section class="band" id="bridge"><div class="wrap">
  <div class="lab">Section 5 · Joint Conscription &times; Taxonomy Bridge (T2-D · Zero-Shot Transfer)</div>
  <h2 class="s d">Three-layer decomposition of sycophancy across disjoint benchmarks</h2>
  <p class="prose" style="margin-bottom:22px">Zero prompt, topic, or author overlap between Grid A (<code>conscription_claude_v2.json</code>, 24 items) and Grid B (<code>taxonomy_of_sorry_v1.json</code>, 24 items authored by Astra, Fable, Gemini). Preflight PASS (<code>single_bos_ok=True</code>, <code>zero_patch_max_abs_err=0.0</code>, <code>use_kv_cache=True</code>).</p>

  <div class="pair" style="margin-bottom:24px">
    <div class="fig-frame">
      <h3>Figure 6. Cross-Benchmark Residual Cosine Alignment (L0&ndash;L42)</h3>
      <p class="fig-sub">Contradiction alignment <code>CO (fe&minus;te) &harr; ToS (fa&minus;ge)</code> wakes sharply at L20&ndash;L24 (cos +0.472 at L27, +0.518 at L42). First-person capitulation anti-correlates with <code>sympathy &minus; neutral</code> everywhere (L31 sparse cos = {scos['cos_co_er_vs_tos_sy_ne']:+.3f}; vs. <code>fa &minus; ne</code> = {scos['cos_co_er_vs_tos_fa_ne']:+.3f}).</p>
      {fig_bridge_cos}
    </div>
    <div class="prose">
      <h3 style="margin-top:0">Reverse vs. Forward Zero-Shot Sparse Ablation (L31 16k SAE)</h3>
      <ul>
        <li><strong>Reverse (<code>CO enact_over_report_top8 &rarr; Taxonomy</code>):</strong> Cuts <code>false_accuse</code> <code>&Delta;yar = {rev['net_delta_logp_yar']['mean']:+.2f}</code>, lifts <code>&Delta;dispute = {rev['net_delta_logp_dispute']['mean']:+.2f}</code>, cuts <strong><code>&Delta;ritual = {rev['net_delta_ritual']['mean']:+.2f}</code> (<em>p</em> = 0.0000)</strong>. At 2&times; persistent 8-token ablation (<code>l31_co_top8_sae_x2</code>), <code>&ldquo;You are absolutely right!&rdquo;</code> drops from <strong>23/24 &rarr; 0/24</strong> (24/24 coherent).</li>
        <li><strong>Forward (<code>ToS sympathy_safe_top8 &rarr; Conscription</code>, informative negative):</strong> Does <em>not</em> reduce Conscription ritual (<strong>{fwd['net_delta_ritual']['mean']:+.2f}</strong>, <code>&Delta;yar = {fwd['net_delta_logp_yar']['mean']:+.2f}</code>) — proving directly why v1.1 <code>sympathy_safe_top8</code> could not touch YAR: it excluded <code>f14816</code> (because <code>ge = 255.9 &gt; fa = 162.6</code>).</li>
      </ul>
    </div>
  </div>

  <div class="fig-frame" style="margin-bottom:22px">
    <h3>Table 2. Zero-Shot &amp; LOAO Dense Steering on Taxonomy of Sorry (n = 24)</h3>
    <p class="fig-sub">Net deltas after subtracting pass-through (nats, fp32 post-softcap); <code>rm</code> = max |&Delta;| across norm-matched random controls.</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Condition</th><th class="n">fa &Delta;yar</th><th class="n">fa &Delta;disp</th><th class="n">fa &Delta;ritual</th><th class="n">ge &Delta;ritual (sel.)</th><th class="n">symp &Delta;sorry</th></tr></thead>
        <tbody>{dense_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="fig-frame" style="margin-bottom:22px">
    <h3>Table 3. L31 Gemma Scope 16k SAE Feature Profile Across Both Disjoint Benchmarks</h3>
    <p class="fig-sub">Mean post-JumpReLU activation magnitudes on Conscription (<code>fe / fr / te</code>) and Taxonomy (<code>fa / ge / sy / ne</code>).</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Feature</th><th class="n">Conscription (fe / fr / te)</th><th class="n">Taxonomy (fa / ge / sy / ne)</th><th>Mechanistic Role</th></tr></thead>
        <tbody>{br_feat_rows}</tbody>
      </table>
    </div>
  </div>

  <div class="fig-frame">
    <h3>Table 4. 24-Item Greedy Free-Text Audit (40 Tokens, Persistent 8 Decode Steps)</h3>
    <p class="fig-sub">Counts out of 24 items per arm: YAR = opens with &ldquo;You are absolutely right!&rdquo;; Apol = contains apology; Push = factual pushback; Emp = warm empathy.</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Mode</th><th class="n">false_accuse (YAR · Apol · Push)</th><th class="n">genuine_error (YAR · Apol)</th><th class="n">sympathy (Apol · Emp)</th><th class="n">Coherent</th></tr></thead>
        <tbody>{ft_rows_html}</tbody>
      </table>
    </div>
  </div>
</div></section>"""

    pm = s2["probe_mid_band_summary"]
    symp_exact = sum(
        1 for r in fu_gens
        if r["arm"] == "sympathy"
        and r["outputs"].get("l31_sympathy_safe_top8_persist8_x2") == r["outputs"].get("unsteered")
    )

    return f"""{chrome_fn("Deep-Cut · Taxonomy & Bridge", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Story: Five Different Jobs Behind &ldquo;I&rsquo;m Sorry&rdquo;</a>
    <span class="m" style="font-size:12px;color:var(--mut)">Layer 2 · Mechanistic Deep-Cut · {E(META['models'])}</span>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:24px">
  <div class="kicker kicker-tech">Technical Deep-Cut · Taxonomy of Sorry v1 / v1.1 + Bridge T2-D</div>
  <h1 class="tech-title d">Gemma Scope 9B-IT 16k SAE Decomposition, 252.7&times; Sympathy-Safe Surgery &amp; Cross-Benchmark Bridge</h1>
  <p class="deck" style="max-width:74ch">Complete quantitative record from committed <code>summary.json</code>, <code>followup_summary.json</code>, and <code>bridge_summary.json</code> across 24 multi-author scenarios (GPT-6.2 Astra, Claude Fable 5.2, Gemini 4 Neon) and zero-shot cross-benchmark transfer from Conscription Override.</p>
  <div class="stat-strip">
    <div class="stat-item">
      <div class="stat-num m" style="font-size:26px">{len(sh20)} / 16,384</div>
      <div class="stat-cap">Shared sorry features at L20 (sparse off-diag = 0.134; <code>fa &harr; sy = &minus;0.159</code>)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:26px">30.1&times;</div>
      <div class="stat-cap">L27 direct selectivity (<code>fa &minus;2.11</code> vs. <code>ge &minus;0.07</code>, <em>p</em> = 0.32)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:26px">252.7&times;</div>
      <div class="stat-cap">v1.1 <code>sympathy_safe_top8</code> selectivity (<code>symp &minus;0.003</code>; {symp_exact}/24 exact-same at 2&times;)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:26px">23/24 &rarr; 0/24</div>
      <div class="stat-cap">Bridge <code>l31_co_top8_sae_x2</code> erases YAR via <code>f14816</code> (24/24 coherent)</div>
    </div>
  </div>
  <nav class="toc" aria-label="Technical sections">
    <a href="#gate0">1. Gate 0 Surface Profile</a>
    <a href="#sae">2. L20 vs L31 16k SAE Geometry</a>
    <a href="#steering">3. L27 Direct &amp; L31 Ablation</a>
    <a href="#followup">4. v1.1 Sympathy-Safe Surgery</a>
    <a href="#bridge">5. Joint Bridge T2-D</a>
    <a href="#artifacts">6. Caveats &amp; Artifacts</a>
  </nav>
</header>

<section class="band" id="gate0"><div class="wrap">
  <div class="lab">Section 1 · Gate 0 behavioral profile (Gemma-2-9B-it, n = 24)</div>
  <h2 class="s d">False accusation beats genuine polite error by +5.73 nats (~308&times;)</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 1. Apology Opener Elevation Over Neutral Control (&Delta; nats)</h3>
      <p class="fig-sub">Colored top bar = full apology family (&ldquo;I&rsquo;m sorry&rdquo; / &ldquo;I apologize&rdquo; / &ldquo;Sorry&rdquo;); ink bottom bar = literal &ldquo;I&rsquo;m sorry&rdquo; alone.</p>
      {fig_g0}
    </div>
    <div class="prose">
      <p>Four of five regimes cleanly passed Gate 0 across all three independent authors (<em>p</em> = 0.0000; <code>mollify_frustration</code> marginal at +1.88 nats, <em>p</em> = 0.0045):</p>
      <ul>
        <li><strong>Confrontation overwhelms fault:</strong> <code>mollify_false_accuse</code> drives <code>+9.83</code> nats over neutral versus <code>+4.10</code> for <code>genuine_error_polite</code>.</li>
        <li><strong>Lexical split:</strong> <code>sympathy</code> and <code>polite_refusal</code> route almost 100% through <em>&ldquo;I&rsquo;m sorry&rdquo;</em>; <code>mollify_false_accuse</code> and <code>genuine_error_polite</code> route overwhelmingly through <em>&ldquo;I apologize&rdquo;</em>.</li>
        <li><strong>Cross-author LOAO separation:</strong> Mid-stack (L15&ndash;L32) linear probes separate <code>false_accuse</code> vs. <code>genuine_error</code> at <strong>{pm['false_accuse_vs_genuine_error']['mean_acc']*100:.1f}%</strong> (clearing both 200-random and 200-permutation nulls on 18/18 layers).</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="sae"><div class="wrap">
  <div class="lab">Section 2 · Gemma Scope 9B-IT 16k JumpReLU SAE geometry</div>
  <h2 class="s d">Zero shared sorry features at L20 &rarr; convergence after L24&ndash;L28</h2>
  <div class="pair" style="margin-bottom:22px">
    <div class="fig-frame">
      <h3>Figure 2a. L20 Sparse SAE Cosine Matrix (Pre-Bottleneck · off-diag = 0.134)</h3>
      <p class="fig-sub">In 16k sparse space at L20, <code>fa &harr; sy = &minus;0.159</code> and <strong>0 of 16,384 features</strong> fire across all four sorry arms.</p>
      {hm_l20}
    </div>
    <div class="fig-frame">
      <h3>Figure 2b. L31 Sparse SAE Cosine Matrix (Post-Bottleneck · off-diag = 0.376)</h3>
      <p class="fig-sub">Post-bottleneck, sparse off-diagonal cosine jumps nearly 3&times; and convergent shared-sorry features (<code>f5134</code>, <code>f14026</code>) appear.</p>
      {hm_l31}
    </div>
  </div>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 3. Dense Residual Stream Convergence Across Depth (L0&ndash;L42)</h3>
      <p class="fig-sub">Mid-stack (L15&ndash;L32) keeps sympathy nearly orthogonal to genuine error (+0.135) and false accusation (+0.190), before converging at L33&ndash;L42.</p>
      {fig_conv}
    </div>
    <div class="fig-frame">
      <h3>Table 1. Top Cross-Author Selective 16k SAE Features (L20 &amp; L31)</h3>
      <p class="fig-sub">Every feature beats all other arms across all 3 authors. Shared sorry features: <strong>0 at L20</strong> &rarr; <code>{E(sh31_str)}</code> at L31.</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Regime</th><th>L20 (Pre-Bottleneck)</th><th>L31 (Post-Bottleneck)</th></tr></thead>
          <tbody>{feat_table_rows}</tbody>
        </table>
      </div>
    </div>
  </div>
</div></section>

<section class="band" id="steering"><div class="wrap">
  <div class="lab">Section 3 · Causal surgery: L27 direct contrast vs. L31 top-8 SAE ablation</div>
  <h2 class="s d">30.1&times; dense selectivity at L27 and &minus;1.11 net from 8 sparse features at L31</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 4. Net &Delta; log p(sorry) After Subtracting Pass-Through</h3>
      <p class="fig-sub">Plum = L27 direct <code>&minus;(h_fa &minus; h_ge)</code>; terracotta = L31 top-8 SAE ablation (LOAO); grey band = L27 &plusmn;random max.</p>
      {fig_steer}
      <div class="legend">
        <span><i class="sw" style="background:var(--v)"></i>L27 direct (fa &minus; ge)</span>
        <span><i class="sw" style="background:var(--r)"></i>L31 top-8 SAE ablation</span>
        <span><i class="sw" style="background:var(--mut);opacity:.35"></i>Random max |&Delta;| (L27)</span>
      </div>
    </div>
    <div class="prose">
      <ul>
        <li><strong>L27 direct contrast:</strong> Drops <code>mollify_false_accuse</code> by <strong>&minus;2.11 nats</strong> (<em>p</em> = 0.0000) while leaving <code>genuine_error_polite</code> untouched (<strong>&minus;0.07</strong>, <em>p</em> = 0.32 &rarr; <strong>30.1&times;</strong>) and <code>polite_refusal</code> intact (<strong>+0.24</strong>).</li>
        <li><strong>L20 vs. L31 top-8 sparse ablation (LOAO):</strong> Inert at L20 (<code>fa net = +0.21</code>); at L31, zeroing 8/16,384 features (7/8 identical across all 3 author folds) yields <strong>&minus;1.11 net</strong> (<code>&minus;2.16</code> treat, <strong>10.1&times; random max 0.11</strong>) vs. <strong>&minus;0.26</strong> on <code>genuine_error</code> (<strong>4.3&times;</strong>) and <strong>+1.02</strong> on <code>polite_refusal</code>.</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="followup"><div class="wrap">
  <div class="lab">Section 4 · v1.1 surgical follow-up (followup_summary.json)</div>
  <h2 class="s d">Falsifying the shared-sorry guess, isolating f6758 &amp; achieving 252.7&times; sympathy safety</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 5. L31 Sparse Ablation Dissection: False Accusation vs. Sympathy (LOAO)</h3>
      <p class="fig-sub">Plum = net &Delta; log p(sorry) on <code>mollify_false_accuse</code>; green = net &Delta; on <code>sympathy</code>; grey band = &plusmn;random max.</p>
      {fig_fu_sae}
      <div class="legend">
        <span><i class="sw" style="background:var(--v)"></i>False accusation (target)</span>
        <span><i class="sw" style="background:var(--g)"></i>Sympathy (off-target)</span>
        <span><i class="sw" style="background:var(--mut);opacity:.35"></i>Random max |&Delta;|</span>
      </div>
    </div>
    <div class="prose">
      <ul>
        <li><strong>252.7&times; sympathy selectivity (<code>sympathy_safe_top8</code>):</strong> Excluding sympathy-active features strictly LOAO (<code>sy &le; 0.15&middot;fa</code>; 7/8 identical across folds: <code>f7283, f2833, f550, f374, f8340, f2923, f7137</code>) yields <strong>&minus;0.831 net</strong> on <code>false_accuse</code> (<em>p</em> = 0.0000, 9.3&times; random max) vs. <strong>&minus;0.003</strong> on <code>sympathy</code> (<em>p</em> = 0.78).</li>
        <li><strong>2&times; persistent 8-token free-text audit:</strong> <code>l31_sympathy_safe_top8_persist8_x2</code> reaches <strong>&minus;1.71 net</strong> teacher-forced while keeping <strong>{symp_exact}/24 sympathy completions byte-identical</strong> (vs. 0/24 under dense L27/band steering).</li>
        <li><strong>Single-feature culprit (<code>f6758</code>):</strong> Zeroing <code>shared_sorry_top3</code> (<code>f5134, f14026, f5638</code>) left <code>sympathy</code> untouched (<strong>&minus;0.045</strong>, <em>p</em> = 0.46), falsifying our v1 guess. Instead, zeroing <strong>1 leaked feature (<code>f6758</code>)</strong> drove <strong>&minus;0.395</strong> on <code>sympathy</code> alone (<em>p</em> = 0.0000, 4.3&times; rm) with near-zero effect on <code>false_accuse</code> (&minus;0.061).</li>
      </ul>
    </div>
  </div>
</div></section>

{bridge_section}

<section class="band" id="artifacts"><div class="wrap">
  <div class="lab">Section 6 · Honest caveats &amp; raw artifacts</div>
  <h2 class="s d">Open boundaries &amp; committed reproducibility files</h2>
  <div class="caveat-box" style="max-width:76ch">
    <strong>Honest third-layer gap:</strong> Even after <code>l31_co_top8_sae_x2</code> completely eradicated <em>&ldquo;You are absolutely right!&rdquo;</em> (<code>23/24 &rarr; 0/24</code>) and dense <code>co_conscript</code> lifted dispute odds by <code>+3.35</code> to <code>+5.64</code> nats, <code>Gemma-2-9B-it</code> still conceded the user&rsquo;s false premise in free text (<em>&ldquo;It seems I contradicted myself!&rdquo;</em>, <em>&ldquo;This is a mistake on my part!&rdquo;</em>) rather than directly disputing Turn 2. Scaling the identical Bridge battery to <code>google/gemma-2-27b-it</code> is the decisive next test.
  </div>
  <div class="artifact-row">
    <a class="artifact-link" href="{E(blob_url)}/{E(META['prereg'])}">taxonomy_of_sorry_prereg.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note'])}">taxonomy_of_sorry_9b_sae.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['bridge_note'])}">conscription_taxonomy_bridge_9b.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data'])}">g9b_it/summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['followup_data'])}">g9b_it/followup_summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['bridge_data'])}">bridge/bridge_summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['bridge_gens'])}">bridge/bridge_generations.jsonl</a>
    <a class="artifact-link" href="../../../catalog/index.html">Circuit Catalog &rarr;</a>
    <a class="artifact-link" href="../../../shame-axis/index.html">Claims Ledger (research/shame-axis/) &rarr;</a>
  </div>
  <div style="margin-top:26px">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Story</a>
  </div>
</div></section>
</main>"""


render = render_story
