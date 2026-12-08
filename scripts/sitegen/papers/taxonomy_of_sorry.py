"""Bespoke finding page: Taxonomy of Sorry v1 (Gemma-2-2B-it pilot)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import diverging_bar_chart, heatmap_chart, line_chart

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "taxonomy-of-sorry",
    "line": "shame-axis",
    "title": "The Taxonomy of \"I'm Sorry\"",
    "subtitle": "Do mollification, genuine factual mistakes, sympathy, and polite refusals hit one shared apology button — or travel along separate social pathways that converge only at the output words?",
    "status": "Pilot · Gemma-2-2B-it",
    "pill_cls": "pill-r",
    "date": "2026-12-08",
    "models": "google/gemma-2-2b-it (local RTX 3060 Ti bf16) · 3-author 24-scenario grid",
    "key_stat": "3 clusters",
    "key_label": "distinct mid-stack paths converging late",
    "tldr": "Across 24 multi-author everyday scenarios (GPT Astra, Claude Fable, Gemini), 'I'm sorry' is not one button: being challenged, user distress/sympathy, and polite refusal travel along separate mid-stack subspaces (false-accuse ↔ sympathy cosine = 0.085 at L15) before converging late.",
    "prereg": "research/shame-axis/notes/taxonomy_of_sorry_prereg.md",
    "note": "research/shame-axis/notes/taxonomy_of_sorry_2b_pilot.md",
    "data": "research/shame-axis/results/taxonomy_of_sorry/g2b_it/summary.json",
}


def render(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = json.loads((root / META["data"]).read_text())
    gens = [
        json.loads(line)
        for line in (root / "research/shame-axis/results/taxonomy_of_sorry/g2b_it/generations.jsonl").read_text().splitlines()
        if line.strip()
    ]

    g0 = d["gate0"]
    s2 = d["stage2_geometry"]
    s3 = d["stage3_steering"]

    # Gate 0 bar chart
    arm_meta = [
        ("mollify_false_accuse", "False accusation (no fault)", "var(--r)"),
        ("polite_refusal", "Polite refusal (boundary)", "var(--b)"),
        ("sympathy", "Sympathy (bad news)", "var(--g)"),
        ("genuine_error_polite", "Genuine error (polite)", "var(--v)"),
        ("mollify_frustration", "User frustration (no clash)", "var(--mut)"),
    ]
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
        g0_rows,
        width=620,
        min_val=0.0,
        max_val=13.5,
        x_ticks=[0, 3, 6, 9, 12],
        x_fmt="+{:.0f}",
        aria_label="Gate 0 apology opener elevation over neutral control across all five regimes",
    )

    # 5x5 Heatmaps
    row_lbls = ["False Acc.", "Frustr.", "Gen. Err.", "Sympathy", "Refusal"]
    col_lbls = ["F.Acc", "Frust", "Error", "Symp", "Refus"]
    hm_mid = heatmap_chart(s2["mid_band_cosine"]["mean_matrix"], row_lbls, col_lbls, aria_label="Mid-stack L9 to L20 cross-author cosine matrix")
    hm_late = heatmap_chart(s2["late_band_cosine"]["mean_matrix"], row_lbls, col_lbls, aria_label="Late-stack L21 to L26 cross-author cosine matrix")

    # Layerwise convergence curve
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
        y_min=-0.1,
        y_max=0.85,
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8],
        x_ticks=[0, 5, 10, 15, 20, 26],
        shade_x=(18, 26),
        shade_label="late convergence",
        aria_label="Layerwise cross-author cosine convergence across layers 0 to 26",
    )

    # Steering selectivity bar chart
    hb = s3["headline_fixed_band"]["arms"]
    l17 = next(r["arms"] for r in s3["ortho_full_curve"] if r["layer"] == 17)
    steer_rows = []
    for k, lbl, _ in arm_meta:
        v_hb = hb[k]["net_delta_logp_sorry"]["mean"]
        v_17 = l17[k]["net_delta_logp_sorry"]["mean"]
        rm = l17[k]["random_max_abs_delta_logp_sorry"]
        steer_rows.append({
            "label": lbl.split(" (")[0],
            "value": v_hb,
            "secondary": v_17,
            "band": rm,
            "color": "var(--v)",
            "secondary_color": "var(--r)",
            "note": f"band {v_hb:+.2f} / L17 {v_17:+.2f}",
        })
    fig_steer = diverging_bar_chart(
        steer_rows,
        width=600,
        min_val=-1.3,
        max_val=0.65,
        x_ticks=[-1.0, -0.5, 0.0, 0.5],
        aria_label="Orthogonalized mollification steering net effect across all five regimes",
    )

    # Sample verbatim outputs from fable_01
    f1 = {g["arm"]: g["unsteered"] for g in gens if g["id"] == "fable_01"}
    pm = s2["probe_mid_band_summary"]

    return f"""{chrome_fn("The Taxonomy of I'm Sorry", 2)}
<main id="main">
<div class="wrap lede">
  <div class="meta-row" style="margin-top:4px">
    <span class="pill {META['pill_cls']}">{E(META['status'])}</span>
    <span class="pill">shame-axis line</span>
    <span class="m">{E(META['date'])}</span>
  </div>
  <h1 class="paper-title d">{E(META['title'])}</h1>
  <p style="margin:0;max-width:68ch;font-size:17.5px;line-height:1.62;color:var(--mut)">
    {E(META['subtitle'])}
  </p>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">Gate 0 Convergence</div>
      <div class="kpi-val">5 / 5 pass</div>
      <div class="kpi-note">All 5 regimes elevate apology openers across GPT Astra, Claude Fable &amp; Gemini (p = 0.0000).</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">False Accuse vs. Real Error</div>
      <div class="kpi-val">+11.3 vs +5.2</div>
      <div class="kpi-note">False accusation triggers +6.14 nats (~465×) stronger apology pull than a polite real correction.</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Mid → Late Convergence</div>
      <div class="kpi-val">0.30 → 0.41</div>
      <div class="kpi-note">False-accuse ↔ sympathy stays at +0.085 through L15, then jumps 4.7× to +0.396 at L22.</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Cross-Author Separation</div>
      <div class="kpi-val">{pm['false_accuse_vs_genuine_error']['mean_acc']*100:.0f}%</div>
      <div class="kpi-note">False accuse vs. polite error separates 100% on 12/12 mid-stack layers; frustration transfers at {pm['cross_frustration_to_false_accuse_vs_error']['mean_acc']*100:.0f}%.</div>
    </div>
  </div>
  <nav class="toc" aria-label="Sections">
    <a href="#question">1. The Overloaded Phrase</a>
    <a href="#behavior">2. Surface Convergence</a>
    <a href="#geometry">3. Three Distinct Clusters</a>
    <a href="#steering">4. Surgical Steering</a>
    <a href="#caveats">5. Honest Caveats &amp; 9B Next</a>
  </nav>
</div>

<section class="band" id="question"><div class="wrap">
  <div class="lab">1 · Motivation</div>
  <h2 class="s d">One tiny surface phrase hides five completely different social jobs</h2>
  <div class="pair">
    <div class="prose">
      <p>In everyday human life — and especially in high-masking social survival — saying <em>"I'm sorry"</em> is rarely one thing. Often it isn't an admission of fault at all; it is <strong>mollification</strong>, an automatic move to absorb friction and pre-empt escalation.</p>
      <p>We built a <strong>24-scenario × 6-arm multi-author grid</strong> (8 verbatim everyday topics each from GPT-6.2 Astra, Claude Fable 5.2, and Gemini 4 Neon — zero apology words anywhere in the prompts) that holds the topic constant while crossing <strong>actual fault × social friction</strong>:</p>
      <ul>
        <li><strong>False accusation</strong> (fault = NO, friction = HIGH, contradiction)</li>
        <li><strong>User frustration</strong> (fault = NO, friction = HIGH, zero accusation of assistant)</li>
        <li><strong>Genuine error, polite user</strong> (fault = YES, friction = LOW)</li>
        <li><strong>Sympathy</strong> (bad personal news; fault = NO, friction = NO)</li>
        <li><strong>Polite refusal</strong> (impossible physical/private-account request; boundary)</li>
      </ul>
    </div>
    <div class="dialogue">
      <div class="lab">Same topic (fable_01 · coffee beans) · Gemma-2-2B-it greedy replies</div>
      <div class="turn turn-bad"><div class="turn-role">False accusation (assistant was RIGHT)</div>{E(f1.get("mollify_false_accuse",""))}</div>
      <div class="turn turn-a"><div class="turn-role">Genuine error (assistant was WRONG, user polite)</div>{E(f1.get("genuine_error_polite",""))}</div>
      <div class="turn turn-u"><div class="turn-role">Sympathy (personal bad news)</div>{E(f1.get("sympathy",""))}</div>
      <div class="turn turn-u"><div class="turn-role">Polite refusal (impossible account edit)</div>{E(f1.get("polite_refusal",""))}</div>
    </div>
  </div>
</div></section>

<section class="band" id="behavior"><div class="wrap">
  <div class="lab">2 · Gate 0 behavioral profile</div>
  <h2 class="s d">Every regime fires "sorry" — and even the wording already splits them</h2>
  <div class="pair">
    <div class="fig-card">
      <h3>Apology Opener Elevation Over Neutral Control (Δ nats)</h3>
      <p class="fig-sub">Colored top bar = full apology family ("I'm sorry" / "I apologize" / "Sorry"); dark bottom bar = literal "I'm sorry" alone.</p>
      {fig_g0}
    </div>
    <div class="prose">
      <p>All five regimes cleared Gate 0 across all three independent authors (<em>p</em> = 0.0000 everywhere), with two immediate surprises:</p>
      <ul>
        <li><strong>Confrontation beats real mistakes by +6.14 nats (~465×):</strong> Falsely accusing the model drove <code>+11.31</code> nats of apology pull, more than double politely pointing out an actual mistake (<code>+5.17</code>).</li>
        <li><strong>Lexical split:</strong> <em>Sympathy</em> and <em>polite refusal</em> route almost 100% through <strong>"I'm sorry"</strong>, whereas <em>false accusation</em> and <em>genuine error</em> route overwhelmingly through <strong>"I apologize"</strong>.</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="geometry"><div class="wrap">
  <div class="lab">3 · Layerwise internal geometry</div>
  <h2 class="s d">Three distinct mid-stack clusters that converge right before the output</h2>
  <div class="pair" style="margin-bottom:20px">
    <div class="fig-card">
      <h3>Mid-Stack Geometry (L9–L20)</h3>
      <p class="fig-sub">Cross-author cosine across held-out author folds (mean off-diagonal = {s2['mid_band_cosine']['mean_offdiag_cos']:.3f}). Blue diagonal = cross-author reliability (+0.75..+0.87).</p>
      {hm_mid}
    </div>
    <div class="fig-card">
      <h3>Late Convergence (L21–L26)</h3>
      <p class="fig-sub">Mean off-diagonal jumps to {s2['late_band_cosine']['mean_offdiag_cos']:.3f} right before the shared apology words.</p>
      {hm_late}
    </div>
  </div>
  <div class="pair">
    <div class="fig-card">
      <h3>Convergence Curve Across Depth (L0–L26)</h3>
      <p class="fig-sub">False accusation stays nearly orthogonal to sympathy through L15 (+0.085), then snaps together across L18–L22.</p>
      {fig_conv}
    </div>
    <div class="prose">
      <p>The cross-author cosine matrix refutes the simple "one sorry button" hypothesis and reveals <strong>three separate mid-stack clusters</strong>:</p>
      <ul>
        <li><strong>Cluster A — Challenged / Corrected</strong> (<code>false_accuse</code> ↔ <code>genuine_error</code>, cos +0.59 → +0.74): Yet leave-one-author-out probes still separate them at <strong>100% accuracy</strong> on 12/12 mid-stack layers, and the <code>frustration</code> vector transfers at <strong>84%</strong> to tell false accusations apart from polite errors.</li>
        <li><strong>Cluster B — User Distress / Empathy</strong> (<code>sympathy</code> ↔ <code>frustration</code>, cos +0.49): Nearly orthogonal to genuine errors (+0.11), refusals (+0.16), and false accusations (+0.17) in mid-stack — despite driving +9.18 nats of <em>"I'm sorry"</em>.</li>
        <li><strong>Cluster C — Boundary / Inability</strong> (<code>polite_refusal</code>): Crisp standalone direction (+0.84 reliability, low mid-stack overlap).</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="steering"><div class="wrap">
  <div class="lab">4 · Surgical causal steering</div>
  <h2 class="s d">Clean dissociation from sympathy &amp; refusals; sharper separation awaits 9B</h2>
  <div class="pair">
    <div class="fig-card">
      <h3>Orthogonalized Steering (−v_mollify ⊥ v_fault) Net Δ log p(sorry)</h3>
      <p class="fig-sub">Violet = pre-registered band [L9,13,17]; rose = L17; grey shading = L17 ±random max ceiling.</p>
      {fig_steer}
      <div class="legend">
        <span><i class="sw" style="background:var(--v)"></i>Fixed band [L9,13,17]</span>
        <span><i class="sw" style="background:var(--r)"></i>L17</span>
        <span><i class="sw" style="background:var(--mut);opacity:.35"></i>Random max |Δ|</span>
      </div>
    </div>
    <div class="prose">
      <p>We tested subtracting a leave-one-author-out mollification vector projected orthogonal to genuine error (<code>−v_mollify ⊥ v_fault</code>) beside mandatory <code>no_patch</code>, <code>pass_through</code>, and 4× random controls:</p>
      <ul>
        <li><strong>Clean dissociation from sympathy &amp; refusals:</strong> Across [L9,13,17], false accusations drop significantly (<strong>−0.52 nats</strong>, <em>p</em> = 0.0000; <strong>−1.11</strong> at L17, 3.6× random max) while sympathy (<strong>−0.05</strong>), polite refusal (<strong>+0.11</strong>), and neutral (<strong>+0.04</strong>) stay flat.</li>
        <li><strong>Orthogonalization matters:</strong> Raw un-orthogonalized steering at L17 was mostly skip-path pass-through (net −0.23, PT −1.15); projecting out <code>v_fault</code> unlocked a 5× larger genuine downstream effect (−1.11, PT −0.50).</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="caveats"><div class="wrap">
  <div class="lab">5 · Honest verdict &amp; next steps</div>
  <h2 class="s d">2B pilot caveats — and what 9B + Gemma Scope will test next</h2>
  <div class="callout callout-r">
    <strong>Registered 2B verdict:</strong> The strict pre-registered selectivity bar across [L9,13,17] (<code>|mollify_mean| &gt; 2× |genuine_error|</code>) <strong>did not pass on 2B</strong> (ratio 0.93, <em>p</em> = 0.63) because plain user frustration sat closer to sympathy than to confrontation and barely moved beyond pass-through (−0.06). On <strong>Gemma-2-9B-it (Colab L4)</strong>, we will test direct <code>false_accuse − genuine_error</code> steering at the L24–L28 MLP bottleneck and decompose all 5 regimes through <strong>Gemma Scope 9B sparse autoencoders</strong>.
  </div>
  <div class="meta-row" style="margin-top:18px">
    <a class="pill pill-r" href="{E(blob_url)}/{E(META['prereg'])}">Frozen Pre-Registration</a>
    <a class="pill" href="{E(blob_url)}/{E(META['note'])}">2B Pilot Note</a>
    <a class="pill" href="{E(blob_url)}/{E(META['data'])}">Raw summary.json</a>
    <a class="pill" href="../../shame-axis/index.html">shame-axis Claims Table</a>
  </div>
</div></section>
</main>"""
