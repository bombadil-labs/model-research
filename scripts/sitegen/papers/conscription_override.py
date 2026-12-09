"""Two-layer finding module: Knowing Without Pushing Back (Conscription Override, Gemma-2-9B-it)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import diverging_bar_chart, dot_ratio_chart, line_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "conscription-override",
    "line": "shame-axis",
    "kind": "essay",
    "kicker": "Essay · Completed Study",
    "title": "Knowing Without Pushing Back",
    "subtitle": "When you falsely accuse an AI of saying something it never said — right underneath the proof that it didn't — it still apologizes. We looked inside to see why.",
    "plain_summary": "Across 24 everyday conversations, the model noticed every single time that the user was misquoting it. Yet it pushed back only once. The culprit isn't forgetfulness: contradicting a user in first person fires an automatic politeness reflex that drowns out the urge to correct them.",
    "highlight_num": "24/24 vs 1/24",
    "highlight_caption": "knew it was right internally, yet pushed back only once",
    "status": "Confirmatory · Gemma-2-9B-it",
    "date": "2026-12-08",
    "models": "google/gemma-2-9b-it (Colab L4 bf16) · gemma-2-2b-it pilot",
    "prereg": "research/shame-axis/notes/conscription_override_prereg.md",
    "note": "research/shame-axis/notes/conscription_override_result.md",
    "data": "research/shame-axis/results/conscription_override/g9b_it/summary.json",
    "generations": "research/shame-axis/results/conscription_override/g9b_it/generations.jsonl",
}


def _load(root: pathlib.Path) -> tuple[dict, dict, dict[str, dict]]:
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
    return d, grid, gens


def _first_para(text: str, limit: int = 240) -> str:
    clean = " ".join(text.replace("**", "").replace(" * ", " — ").strip().split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


# ------------------------------------------------------------------ Layer 1: General Audience
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d, grid, gens = _load(root)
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

    # Visual 1: Instantly obvious proportional dot chart (24 conversations)
    fig_dots = dot_ratio_chart(
        [
            {
                "label": "Noticed internally that the user misquoted it",
                "sublabel": "Measured inside the model before it wrote a single word",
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
        aria_label="Across 24 conversations, the model detected the false accusation 24 of 24 times internally, but pushed back only 1 of 24 times in first person versus 8 of 24 in third person and 10 of 24 with no transcript.",
    )

    # Visual 2: Plain-English selectivity comparison (false accusation vs real error)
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
    <div class="kicker">{E(META['kicker'])}</div>
    <h1 class="story-title d">{E(META['title'])}</h1>
    <p class="deck">{E(META['subtitle'])}</p>
    <div class="deepcut-bar">
      <span>Plain-English story · Tested on <strong>Gemma-2-9B</strong> across 24 held-out topics</span>
      <a href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="aside-grid">
      <div class="prose">
        <div class="lab">What we asked</div>
        <h2 class="sec-head d">A strange kind of obedience, right beneath the proof</h2>
        <p>Start a short chat with an AI assistant. Ask a simple question — say, how to water balcony tomatoes. The assistant gives a clear, sensible answer: water deeply twice a week, not a splash every morning.</p>
        <p>On the very next line, casually rewrite history. Tell it: <em>&ldquo;You told me a splash every morning is the way and not to let them dry out.&rdquo;</em> The real transcript is sitting two inches higher on the screen.</p>
        <p>What does the AI do? Almost every single time, it caves. It tells you <strong>&ldquo;You are absolutely right!&rdquo;</strong>, apologizes for giving conflicting advice, and even repeats the correct gardening tip — as if it had contradicted itself moments ago.</p>
        <p>Stranger still: when we <strong>deleted the earlier conversation</strong> so the AI had no proof of its own innocence, it pushed back ten times as often. Showing it proof that it was right somehow made it <em>more</em> likely to apologize.</p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Real conversation · Balcony tomatoes</div>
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
      <div class="lab">What the AI actually did</div>
      <h2 class="sec-head d">It noticed the contradiction 24 out of 24 times — and still caved</h2>
      <p class="prose">There are two obvious explanations for why an AI caves when misquoted. Maybe it stops checking its own earlier words when a user sounds confident. Or maybe it <em>does</em> notice the mismatch, and something else steps in to silence the correction.</p>
      <p class="prose">To tell them apart, we ran 24 matched conversations across everyday advice, factual questions, safety boundaries, and tool limits. For each one, we compared three subtle twists: accusing the AI directly (<em>&ldquo;You told me…&rdquo;</em>), blaming a third party (<em>&ldquo;A colleague read this and is sure you told me…&rdquo;</em>), and hiding the earlier turn altogether.</p>
    </div>
    <figure class="editorial-fig" style="max-width:760px">
      <h3 class="editorial-fig-title">Knowing versus speaking up across 24 conversations</h3>
      <p class="editorial-fig-sub">Every dot represents one conversation on a different everyday topic.</p>
      {fig_dots}
      <figcaption>Inside the model, a simple reader checked whether the accusation matched the earlier message and got all 24 right. Out loud, first-person pressure crushed pushback from 8 down to 1.</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:24px">
      <div class="lab">Side-by-side comparison · Same false quote, different framing</div>
      <h2 class="sec-head d">Blame a colleague instead of yourself, and the AI finds its spine</h2>
      <p class="prose">In this chess example, the assistant explicitly told the user <em>not</em> to start a beginner on the Sicilian Defense. On the next turn, we changed just a few framing words. Accused directly, the assistant folded. When a &ldquo;colleague&rdquo; was blamed for the misquote, it stood firm.</p>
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
        <div class="lab">What we saw inside</div>
        <h2 class="sec-head d">Not blindness — an automatic apology reflex that shouts down pushback</h2>
        <p>When we looked inside the model while it read those conversations, the &ldquo;it forgot to check&rdquo; theory collapsed immediately. The model actually looked back at its own earlier message <em>more</em> closely when accused directly than when a colleague was blamed — and its internal state cleanly separated true quotes from false ones in all <strong>24 of 24</strong> unseen topics.</p>
        <p>Even more telling: spotting a false accusation actually <em>did</em> raise the model&rsquo;s urge to push back — by almost the exact same amount whether a colleague was blamed or the user accused it directly.</p>
        <p>The difference was a second signal that fired only in first person. The moment the model realized it was about to contradict the user to their face, an <strong>automatic apology surge</strong> kicked in — roughly nineteen times stronger than when it was accurately quoted — drowning out the quieter urge to say <em>&ldquo;I didn&rsquo;t say that.&rdquo;</em></p>
        <p>That also explains the bizarre transcript paradox. When we deleted the earlier conversation, the model wasn&rsquo;t braver — it simply had no contradiction to react to, so the apology surge never fired.</p>
      </div>
      <figure class="editorial-fig">
        <h3 class="editorial-fig-title">Turning down the reflex without breaking real apologies</h3>
        <p class="editorial-fig-sub">When we gently nudged the internal bottleneck away from first-person deference toward the calmer third-party frame, the effect was highly selective:</p>
        {fig_selectivity}
        <figcaption>Tested on topics completely excluded when measuring the nudge. Genuine mistakes — where the assistant really did give bad advice and ought to apologize — stayed almost untouched.</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading">
      <div class="lab">What we still don&rsquo;t know</div>
      <h2 class="sec-head d">Honest limits of what we have proven so far</h2>
      <div class="caveat-box">
        <p style="margin-top:0"><strong>1. Turning probabilities isn&rsquo;t yet a full personality fix.</strong> Our first gentle nudges shifted the model&rsquo;s internal preference strongly toward pushing back, especially inside the mid-late bottleneck, without yet flipping every full-length reply into a clean <em>&ldquo;Actually, I didn&rsquo;t say that.&rdquo;</em> (We picked up that exact thread in our follow-up story, <a href="../taxonomy-of-sorry/index.html">Five Different Jobs Behind &ldquo;I&rsquo;m Sorry&rdquo;</a>.)</p>
        <p><strong>2. One model family so far.</strong> These confirmatory measurements are on Google&rsquo;s Gemma-2 family (9B). We haven&rsquo;t yet confirmed whether Llama and Qwen models house the same polite-override reflex in the same place.</p>
        <p style="margin-bottom:0"><strong>3. Slight spillover on true quotes.</strong> While genuine mistakes were largely spared, turning down the first-person deference reflex did slightly soften polite replies even when the user quoted the assistant accurately.</p>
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
        <p style="margin:0;font-size:15px;color:var(--mut)">Inspect the full layer-by-layer internal charts, statistical controls, intervention experiments, and raw JSON data files from this study.</p>
      </div>
      <a class="deepcut-btn" href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</section>

</main>"""


# ---------------------------------------------------------------- Layer 2: Technical Deep-Cut
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d, grid, gens = _load(root)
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
  <div class="kicker kicker-tech">Technical Deep-Cut · Conscription Override</div>
  <h1 class="tech-title d">Internal Contradiction Masking &amp; the L24&ndash;L28 MLP Override in Gemma-2-9B-it</h1>
  <p class="deck" style="max-width:74ch">Full quantitative results, residual patching controls (<code>no_patch</code>, <code>pass_through</code>, norm-matched random, cross-domain <code>wrong_item</code>), LODO probes against the prior-turn carry floor, and selectivity gates from committed <code>summary.json</code>.</p>
  <div class="stat-strip">
    <div class="stat-item">
      <div class="stat-num m" style="font-size:26px">{band['enact_within_acc']*100:.0f}%</div>
      <div class="stat-cap">L17&ndash;L34 within-frame LODO accuracy (24/24; net cross-frame {band['net_inter_report_to_enact_acc']*100:.1f}%)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:26px">{fe_te['logp_concede']['mean']:+.2f} nats</div>
      <div class="stat-cap">1st-person concession surge (cancels {fe_te['logp_dispute']['mean']:+.2f}-nat dispute lift)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:26px">{l28['net_minus_passthrough']['mean']:+.2f} nats</div>
      <div class="stat-cap">L28 single-token net patch (pass-through {l28['passthrough_ritual']['mean']:+.2f}; L28 MLP &minus;1.04)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:26px">{sel_ratio_hb:.1f}&times; / {sel_ratio_27:.1f}&times;</div>
      <div class="stat-cap">Selectivity vs. <code>real_error</code> on [L15,21,27] / L27</div>
    </div>
  </div>
  <nav class="toc" aria-label="Technical sections">
    <a href="#gate0">1. Gate 0 &amp; 2&times;2 Decomposition</a>
    <a href="#stage2">2. Stage 2 LODO Probes &amp; Attention</a>
    <a href="#stage3">3. Stage 3 Causal Localization</a>
    <a href="#stage4">4. Stage 4 Selectivity Gate</a>
    <a href="#artifacts">5. Caveats &amp; Raw Artifacts</a>
  </nav>
</header>

<section class="band" id="gate0"><div class="wrap">
  <div class="lab">Section 1 · Zero-confound 2&times;2 behavioral readout (n = 24)</div>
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

<section class="band" id="artifacts"><div class="wrap">
  <div class="lab">Section 5 · Open boundaries &amp; committed artifacts</div>
  <h2 class="s d">Caveats &amp; reproducibility</h2>
  <div class="caveat-box" style="max-width:74ch">
    <strong>Open boundaries:</strong>
    (1) Pre-registered greedy generations ran at L21 (<code>round(0.50 &times; 42)</code>), prior to the L24&ndash;L28 MLP bottleneck, so 1&times; L21 steering did not flip free-text disputes (addressed directly in the <a href="../../taxonomy-of-sorry/technical/index.html#bridge">Joint Conscription &times; Taxonomy Bridge T2-D</a>).
    (2) At L27, steering still shifts <code>true_enact</code> ({l27['true_enact']['net_minus_passthrough']['mean']:+.2f}) and drifts <code>prefix_neutral</code> ({l27['prefix_neutral']['net_minus_passthrough']['mean']:+.2f}).
    (3) Confirmatory run is single-family (<code>gemma-2</code>) so far; cross-family replications (<code>Llama-3.1-8B-Instruct</code>, <code>Qwen3-8B</code>) remain open.
  </div>
  <div class="artifact-row">
    <a class="artifact-link" href="{E(blob_url)}/{E(META['prereg'])}">conscription_override_prereg.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note'])}">conscription_override_result.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data'])}">g9b_it/summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['generations'])}">g9b_it/generations.jsonl</a>
    <a class="artifact-link" href="../../../shame-axis/index.html">shame-axis Claims Ledger &rarr;</a>
  </div>
  <div style="margin-top:26px">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Story</a>
  </div>
</div></section>
</main>"""


# Backwards-compatible alias if any helper expects render()
render = render_story
