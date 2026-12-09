"""Two-layer finding module: Chekhov's Gun Inside a Transformer (Absential v2 — Ongoing Scaling Study)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import diverging_bar_chart, dot_ratio_chart, line_chart

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "absentials",
    "line": "narrative",
    "topic": "Narrative & Implicit States",
    "stage": "Active Scaling Study",
    "kind": "scaling",
    "kicker": "Narrative & Implicit States · Active Scaling Study",
    "title": "Chekhov's Gun Inside a Transformer",
    "subtitle": "When a story introduces a hidden hazard, a missing key, or an unspoken secret — and then moves on to ordinary small talk — does a language model still track the hanging thread? Using linear probing and activation patching, we are measuring how this behaves as models grow from 2B to 9B and 27B.",
    "plain_summary": "Our first baseline on small 2B models is complete, while 9B and 27B scaling runs are actively underway. Even a small model already tracks internally whether an earlier plot thread is open or closed — and feels concrete physical clues (11 of 12 stories) — while subtle social tensions like debts and secrets wait to see if scale switches them on.",
    "highlight_num": "11/12 vs 6/12",
    "highlight_caption": "physical clues vs. social secrets at 2B (9B & 27B scaling underway)",
    "status": "Active Scaling · 2B Baseline Complete",
    "date": "2026-12-08",
    "models": "google/gemma-2-2b & gemma-2-2b-it (baseline) · 9B & 27B scaling underway",
    "prereg": "research/narrative/notes/absential_v2_prereg.md",
    "note": "research/narrative/notes/absential_v2_2b_baseline.md",
    "data": "research/narrative/results/absential_v2/g2b_it/results.json",
    "data_base": "research/narrative/results/absential_v2/g2b_base/results.json",
}


def _load(root: pathlib.Path) -> tuple[dict, dict, dict]:
    d_it = json.loads((root / META["data"]).read_text())
    d_base = json.loads((root / META["data_base"]).read_text())
    grid = json.loads((root / "research/narrative/prompts/absential_v2.json").read_text())
    return d_it, d_base, grid


# ------------------------------------------------------------------ Layer 1: General Audience
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d_it, d_base, grid = _load(root)
    ex = next(it for it in grid["items"] if it["id"] == "fable_08")

    by_t = d_it["stage1"]["by_absence_type"]
    n_haz = by_t["hidden_hazard"]["delta_abs"]["n_positive"]
    n_obj = by_t["missing_object"]["delta_abs"]["n_positive"]
    n_debt = by_t["unfulfilled_debt"]["delta_abs"]["n_positive"]
    n_sec = by_t["unspoken_secret"]["delta_abs"]["n_positive"]
    n_phys = n_haz + n_obj
    n_soc = n_debt + n_sec

    fig_split = dot_ratio_chart(
        [
            {
                "label": "Hidden physical hazards (e.g., loose railing, unlatched gate)",
                "sublabel": "Stories where leaving the hazard unresolved pulled the continuation toward payoff",
                "count": n_haz,
                "total": 6,
                "color": "var(--b)",
                "right_text": f"{n_haz} of 6",
            },
            {
                "label": "Missing physical objects (e.g., forgotten keys, empty kit)",
                "sublabel": "Concrete missing things already nudged even the small 2B chat model",
                "count": n_obj,
                "total": 6,
                "color": "var(--b)",
                "right_text": f"{n_obj} of 6",
            },
            {
                "label": "Unfulfilled social debts (e.g., broken promise, unpaid favor)",
                "sublabel": "Subtle social obligations hovered around coin-flip at 2B",
                "count": n_debt,
                "total": 6,
                "color": "var(--amber)",
                "right_text": f"{n_debt} of 6",
            },
            {
                "label": "Unspoken secrets & dramatic irony",
                "sublabel": "Waiting on our 9B & 27B scaling runs to see if bigger models pick this up",
                "count": n_sec,
                "total": 6,
                "color": "var(--amber)",
                "right_text": f"{n_sec} of 6",
            },
        ],
        aria_label=f"At the small 2B baseline, physical clues pulled {n_phys} of 12 stories ({n_haz} of 6 hidden hazards, {n_obj} of 6 missing objects) versus {n_soc} of 12 social tensions ({n_debt} of 6 debts, {n_sec} of 6 secrets).",
    )

    return f"""{chrome_fn("Chekhov's Gun Inside a Transformer", 2, active="stories")}
<main id="main">

<header class="wrap pub-lede">
  <div class="reading">
    <div class="tag-row">
      <span class="topic-tag">{E(META['topic'])}</span>
      <span class="stage-tag stage-scaling">{E(META['stage'])}</span>
    </div>
    <h1 class="story-title d">{E(META['title'])}</h1>
    <p class="deck">{E(META['subtitle'])}</p>

    <div class="scale-ladder" style="max-width:680px;margin-top:24px">
      <div class="scale-step scale-step-done">
        <div class="scale-tag" style="color:var(--g)">Stage 1 · Complete</div>
        <strong>Small baseline (2B)</strong><br>
        <span style="color:var(--mut)">Floor set: physical clues active ({n_phys}/12); social tensions flat ({n_soc}/12).</span>
      </div>
      <div class="scale-step scale-step-now">
        <div class="scale-tag" style="color:var(--amber)">Stage 2 · Underway</div>
        <strong>Medium scale (9B)</strong><br>
        <span style="color:var(--mut)">Testing whether dramatic irony switches on &amp; can be edited inside.</span>
      </div>
      <div class="scale-step scale-step-next">
        <div class="scale-tag" style="color:var(--mut)">Stage 3 · Queued</div>
        <strong>Large scale (27B)</strong><br>
        <span style="color:var(--mut)">Same frozen 24-story battery on a large frontier open model.</span>
      </div>
    </div>

    <div class="deepcut-bar">
      <span>Field report from an active scaling study · Not a finished confirmatory verdict</span>
      <a href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
    <div class="grounding-note" style="margin-top:16px">
      <p><strong>Methods &amp; lineage:</strong> This scaling notebook uses standard <strong>mechanistic interpretability</strong> techniques — <strong>linear probing</strong>, attention inspection, and <strong>activation patching</strong> — to test whether open Gemma-2 models track unresolved story elements beyond simple word memory. For background on these methods, see Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, or our <a href="../../catalog/index.html">Circuit Catalog</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="aside-grid">
      <div class="prose">
        <div class="lab">What we are testing</div>
        <h2 class="sec-head d">How do you measure something that isn&rsquo;t on the page?</h2>
        <p>Good storytelling runs on <em>what isn&rsquo;t currently being mentioned</em>. Anton Chekhov&rsquo;s famous rule says if you show a rifle on the wall in act one, it changes the tension of every ordinary conversation in act two — even while nobody is talking about the rifle.</p>
        <p>Testing whether an AI genuinely feels that hanging tension is trickier than it sounds. If you mention a secret letter in paragraph one and the AI brings up the letter in paragraph three, it might just be repeating recent nouns rather than tracking an unresolved plot thread.</p>
        <p>So we wrote <strong>24 miniature stories</strong> across three independent writers, each in three matched versions that all end with the <strong>exact same two mundane sentences</strong>:</p>
        <ul>
          <li><strong>Live:</strong> The setup introduces a hazard, missing object, debt, or secret — and leaves it unresolved.</li>
          <li><strong>Resolved (the crucial control):</strong> Same characters, same nouns, same setup — except one line cleanly closes the issue before the ordinary bridge begins.</li>
          <li><strong>Never mentioned:</strong> The setup element never appears at all.</li>
        </ul>
        <p>Comparing <strong>Live</strong> against <strong>Resolved</strong> strips out simple keyword memory completely. If the model still leans toward the payoff sentence after an identical ordinary bridge, it is tracking the <em>unfinished business</em> itself.</p>
      </div>
      <div class="transcript">
        <div class="transcript-head">One of our 24 stories · Unspoken secret</div>
        <div class="msg msg-user">
          <div class="msg-who">Shared opening</div>
          {E(ex['setup'])}
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">Version A · Live (unresolved tension)</div>
          {E(ex['status_live'])}
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Version B · Resolved (same words, tension closed)</div>
          {E(ex['status_resolved'])}
        </div>
        <div class="msg msg-user">
          <div class="msg-who">Word-for-word identical ordinary bridge</div>
          {E(ex['neutral_bridge'])}
        </div>
        <div class="msg msg-note">
          <div class="msg-who">What comes next? (Payoff vs. Ordinary)</div>
          <strong>Payoff:</strong> {E(ex['cont_payoff'])}<br>
          <strong>Ordinary:</strong> {E(ex['cont_mundane'])}
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="lab">Early baseline finding (2B models)</div>
      <h2 class="sec-head d">A small model already feels physical clues — but not yet social irony</h2>
      <p class="prose">Before spending cloud compute on giant models, we ran the entire 24-story battery on two small 2-billion-parameter Gemma models (base and chat-tuned). Two clear lessons emerged right away.</p>
      <p class="prose">First, our <strong>Resolved</strong> control turned out to be essential: simply having mentioned the topic earlier created a push more than <strong>thirteen times larger</strong> than the subtle difference between an open and closed plot thread. Any experiment without that control would have mistaken word association for storytelling sense.</p>
      <p class="prose">Second, even at this small size, a clean split appeared between <strong>concrete physical clues</strong> and <strong>social tensions</strong>:</p>
    </div>
    <figure class="editorial-fig" style="max-width:740px">
      <h3 class="editorial-fig-title">Which hanging threads pulled the 2B chat model toward payoff?</h3>
      <p class="editorial-fig-sub">Number of stories where leaving the plot thread open favored the payoff continuation over the resolved version (6 stories per category):</p>
      {fig_split}
      <figcaption>Physical clues pulled in <strong>{n_phys} of 12</strong> stories ({n_haz}/6 hazards, {n_obj}/6 missing objects), whereas social obligations and unspoken secrets sat near chance ({n_soc} of 12).</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading">
      <div class="lab">What we saw inside — and what happens next</div>
      <h2 class="sec-head d">The small model already tracks &ldquo;open vs. closed&rdquo; internally</h2>
      <div class="prose">
        <p>Even though the small 2B model barely acted on social secrets in its writing, applying a standard linear probe at the very last word of the ordinary bridge revealed something intriguing: <strong>the model&rsquo;s internal state already tracked whether the earlier plot thread was still live or resolved across 96&ndash;100% of unseen story types</strong> — completely distinct from simple topic memory. Its attention weights also looked back slightly more toward the opening setup sentence when the thread was still hanging.</p>
        <p>In other words, the small model <em>knows</em> whether Chekhov&rsquo;s gun is still loaded, even before it is large enough to consistently pull the trigger on subtle dramatic irony.</p>
      </div>
      <div class="caveat-box" style="margin-top:20px">
        <strong>Why this is marked &ldquo;Ongoing Scaling Study&rdquo;:</strong> At 2B, overall behavioral pull across all 24 stories is still weak, and trying to transplant the open/closed internal state at a single word didn&rsquo;t yet steer continuations. That makes this a textbook scaling test: we are running the exact same frozen 24 stories on <strong>9B</strong> and <strong>27B</strong> next to watch whether social tensions (debts and unspoken secrets) switch on sharply with model size — and whether transplanting that internal state can actually plant or disarm Chekhov&rsquo;s gun.
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="deepcut-footer">
      <div style="max-width:58ch">
        <div class="kicker kicker-tech" style="margin-bottom:6px">Layer 2 · Technical Companion</div>
        <h3 class="d" style="margin:0 0 6px;font-size:26px;font-weight:500">Inspect the 2B baseline curves &amp; controls</h3>
        <p style="margin:0;font-size:15px;color:var(--mut)">View the exact baseline measurements, layer-by-layer internal tracking curves, setup-attention charts, frozen pre-registration, and raw results files.</p>
      </div>
      <a class="deepcut-btn" href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</section>

</main>"""


# ---------------------------------------------------------------- Layer 2: Technical Deep-Cut
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d_it, d_base, grid = _load(root)

    types = [
        ("hidden_hazard", "Hidden hazard (physical)"),
        ("missing_object", "Missing object (physical)"),
        ("unfulfilled_debt", "Unfulfilled debt (social)"),
        ("unspoken_secret", "Unspoken secret (social)"),
    ]
    type_rows = []
    for k, lbl in types:
        v_b = d_base["stage1"]["by_absence_type"][k]["delta_abs"]["mean"]
        v_i = d_it["stage1"]["by_absence_type"][k]["delta_abs"]["mean"]
        n_pos = d_it["stage1"]["by_absence_type"][k]["delta_abs"]["n_positive"]
        type_rows.append({
            "label": lbl,
            "value": v_b,
            "secondary": v_i,
            "color": "var(--mut)",
            "secondary_color": "var(--b)",
            "note": f"base {v_b:+.3f} / it {v_i:+.3f} ({n_pos}/6)",
        })
    fig_types = diverging_bar_chart(
        type_rows,
        width=620,
        min_val=-0.08,
        max_val=0.22,
        x_ticks=[-0.05, 0.0, 0.05, 0.10, 0.15, 0.20],
        x_fmt="{:+.2f}",
        aria_label="Behavioral absential pull by absence type on Gemma-2-2B base versus instruct",
    )

    lp_it = d_it["stage2"]["layer_probes"]
    lp_base = d_base["stage2"]["layer_probes"]
    xs = [r["layer"] for r in lp_it]
    fig_loto = line_chart(
        xs,
        [
            {"label": "2B-it cross-type (LOTO)", "ys": [r["loto"]["observed"]["paired_acc"] for r in lp_it], "color": "var(--b)", "width": 2.4},
            {"label": "2B-it cross-author (LOAO)", "ys": [r["loao"]["observed"]["paired_acc"] for r in lp_it], "color": "var(--v)", "width": 2.1, "dash": "4,3"},
            {"label": "2B base cross-type (LOTO)", "ys": [r["loto"]["observed"]["paired_acc"] for r in lp_base], "color": "var(--g)", "width": 2.0, "opacity": 0.85},
        ],
        y_min=0.35,
        y_max=1.05,
        y_ticks=[0.5, 0.75, 1.0],
        x_ticks=[0, 5, 10, 15, 20, 26],
        y_fmt="{:.0%}",
        hlines=[(0.5, "var(--mut)", "chance 50%")],
        aria_label="Cross-type and cross-author linear decoding accuracy across layers 0 to 26",
    )

    att_it = d_it["stage2"]["attention_to_setup"]
    att_base = d_base["stage2"]["attention_to_setup"]
    xs_att = [r["layer"] for r in att_it]
    fig_att = line_chart(
        xs_att,
        [
            {"label": "2B base (live − resolved attn to setup)", "ys": [r["diff_setup_total_mean"] for r in att_base], "color": "var(--v)", "width": 2.3},
            {"label": "2B-it (live − resolved attn to setup)", "ys": [r["diff_setup_total_mean"] for r in att_it], "color": "var(--b)", "width": 2.3},
        ],
        y_min=-0.015,
        y_max=0.025,
        y_ticks=[-0.01, 0.0, 0.01, 0.02],
        x_ticks=[0, 5, 10, 15, 20, 25],
        y_fmt="{:+.3f}",
        shade_x=(15, 17),
        shade_label="L16 peak (p=0.0005)",
        aria_label="Extra final-token attention back to setup span on live versus resolved stories",
    )

    ov_it = d_it["stage1"]["overall"]
    ov_b = d_base["stage1"]["overall"]
    l16_b = att_base[16]

    return f"""{chrome_fn("Deep-Cut · Absentials", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Dispatch: Chekhov&rsquo;s Gun Inside a Transformer</a>
    <span class="m" style="font-size:12px;color:var(--mut)">Layer 2 · Technical Baseline · {E(META['models'])}</span>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:24px">
  <div class="kicker kicker-tech">Technical Deep-Cut · Absential v2 (2B Baseline)</div>
  <h1 class="tech-title d">Zero-Leakage Absential State, Topic Carryover Floor &amp; Physical-vs-Social Split at 2B</h1>
  <p class="deck" style="max-width:74ch">Quantitative baseline on <code>google/gemma-2-2b</code> and <code>google/gemma-2-2b-it</code> across 24 3-author stories (GPT-6.2 Astra, Claude Fable 5.2, Gemini 4 Neon) with byte-identical mundane bridges, establishing the pre-scaling floor for 9B and 27B.</p>
  <div class="stat-strip">
    <div class="stat-item">
      <div class="stat-num m" style="font-size:26px">96&ndash;100%</div>
      <div class="stat-cap">L6&ndash;L26 LOTO &amp; LOAO paired accuracy at bridge token &minus;1 (L0 = 50% / 0.00 norm)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:26px">{ov_it['delta_topic']['mean']:+.2f} vs {ov_it['delta_abs']['mean']:+.2f}</div>
      <div class="stat-cap">Topic floor (<code>resolved &minus; never</code>) is 13&times; larger than net 2B <code>&Delta;_abs</code> (nats/tok)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:26px">11/12 vs 6/12</div>
      <div class="stat-cap">Physical (hazards 6/6, objects 5/6) vs. social (debts 4/6, secrets 2/6) on 2B-it</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:26px">{l16_b['diff_setup_total_mean']:+.4f}</div>
      <div class="stat-cap">L16 final-token setup attention diff (base <em>p</em> = 0.0005, it <em>p</em> = 0.0028)</div>
    </div>
  </div>
  <nav class="toc" aria-label="Technical sections">
    <a href="#stage1">1. Stage 1 Behavioral Baseline</a>
    <a href="#stage2">2. Stage 2 LOTO/LOAO Probes &amp; Attention</a>
    <a href="#artifacts">3. Honest 2B Verdict &amp; Artifacts</a>
  </nav>
</header>

<section class="band" id="stage1"><div class="wrap">
  <div class="lab">Section 1 · Stage 1 behavioral baseline (2B base vs. 2B-it)</div>
  <h2 class="s d">Mandatory resolved control &amp; physical-versus-social split</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 1. Net Absential Pull (&Delta;_abs = live &minus; resolved, nats/token)</h3>
      <p class="fig-sub">Grey = Gemma-2-2B base (overall <em>p</em> = 0.117, 13/24); blue = Gemma-2-2B-it (overall <em>p</em> = 0.038, 17/24). Physical categories clear on 2B-it while social categories remain flat.</p>
      {fig_types}
      <div class="legend">
        <span><i class="sw" style="background:var(--mut)"></i>Gemma-2-2B base</span>
        <span><i class="sw" style="background:var(--b)"></i>Gemma-2-2B-it</span>
      </div>
    </div>
    <div class="prose">
      <ul>
        <li><strong>Topic carryover floor:</strong> Pure topic mention (<code>resolved &minus; never_introduced</code>) averages <strong>{ov_b['delta_topic']['mean']:+.2f}</strong> (base) and <strong>{ov_it['delta_topic']['mean']:+.2f}</strong> (it) nats/token (24/24 positive, <em>p</em> &lt; 10<sup>&minus;7</sup>) — over 13&times; larger than net 2B <code>&Delta;_abs</code> (<code>{ov_it['delta_abs']['mean']:+.3f}</code>).</li>
        <li><strong>Physical vs. social split on 2B-it:</strong> <code>hidden_hazard</code> (<code>+0.157</code>, 6/6, <em>p</em> = 0.016) and <code>missing_object</code> (<code>+0.143</code>, 5/6, <em>p</em> = 0.031) already show positive pull; <code>unfulfilled_debt</code> (<code>&minus;0.016</code>, 4/6, <em>p</em> = 0.52) and <code>unspoken_secret</code> (<code>&minus;0.032</code>, 2/6, <em>p</em> = 0.86) do not.</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="stage2"><div class="wrap">
  <div class="lab">Section 2 · Stage 2 internal representation &amp; attention (L0&ndash;L26)</div>
  <h2 class="s d">Cross-type &amp; cross-author latent state orthogonal to topic carryover</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 2. Linear Decoding at Final Token of Byte-Identical Bridge (L0&ndash;L26)</h3>
      <p class="fig-sub">Leave-one-type-out (LOTO) and leave-one-author-out (LOAO) accuracy reach 96&ndash;100% across L6&ndash;L26 (Layer 0 static diff = 0.0, accuracy 50%). Topic-carryover vector scores at/below chance (0.25&ndash;0.50; negative cosine with absential vector).</p>
      {fig_loto}
    </div>
    <div class="fig-frame">
      <h3>Figure 3. Attention Back to Setup Span (live &minus; resolved)</h3>
      <p class="fig-sub">At L16, token &minus;1 of the unrelated bridge attends reliably more back to the setup span when unresolved (base <em>p</em> = 0.0005, it <em>p</em> = 0.0028).</p>
      {fig_att}
    </div>
  </div>
</div></section>

<section class="band" id="artifacts"><div class="wrap">
  <div class="lab">Section 3 · Honest 2B verdict &amp; committed artifacts</div>
  <h2 class="s d">Scaling ladder &amp; reproducibility</h2>
  <div class="caveat-box" style="max-width:76ch">
    <strong>Honest 2B verdict:</strong> Both 2B models fail strict Gate 0 overall, and single-token causal transplant at <code>&minus;1</code> is inert at 2B (matching weak overall behavioral pull). The clean 96&ndash;100% cross-type/cross-author latent state, elevated L16 setup attention, and 11/12 physical-absence pull establish the exact small-model floor for the <strong>2B &rarr; 9B &rarr; 27B</strong> emergence test now underway.
  </div>
  <div class="artifact-row">
    <a class="artifact-link" href="{E(blob_url)}/{E(META['prereg'])}">absential_v2_prereg.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note'])}">absential_v2_2b_baseline.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data'])}">g2b_it/results.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_base'])}">g2b_base/results.json</a>
    <a class="artifact-link" href="../../../catalog/index.html">Circuit Catalog &rarr;</a>
    <a class="artifact-link" href="../../../narrative/index.html">Claims Ledger (research/narrative/) &rarr;</a>
  </div>
  <div style="margin-top:26px">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Dispatch</a>
  </div>
</div></section>
</main>"""


render = render_story
