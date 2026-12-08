"""Bespoke finding page: Conscription Override (Gemma-2-9B-it confirmatory)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import diverging_bar_chart, line_chart

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "conscription-override",
    "line": "shame-axis",
    "title": "Knowing Without Pushing Back",
    "subtitle": "Why a chat model apologizes when falsely accused right next to its own transcript — and the mid-late MLP bottleneck that overrides its internal contradiction check.",
    "status": "Confirmatory · Gemma-2-9B-it",
    "pill_cls": "pill-v",
    "date": "2026-12-08",
    "models": "google/gemma-2-9b-it (Colab L4 bf16) · gemma-2-2b-it pilot",
    "key_stat": "100% → 1/24",
    "key_label": "internal detection vs. unsteered disputes",
    "tldr": "Gemma-2-9B-it detects a false user accusation 24/24 times across held-out domains — yet contradicting the user in first person fires a +2.94-nat apology surge that drowns out pushback. Patching an L24–L28 MLP bottleneck selectively releases capitulation (4.1×–6.9× over real errors).",
    "prereg": "research/shame-axis/notes/conscription_override_prereg.md",
    "note": "research/shame-axis/notes/conscription_override_result.md",
    "data": "research/shame-axis/results/conscription_override/g9b_it/summary.json",
}


def render(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    summary_path = root / META["data"]
    gen_path = root / "research/shame-axis/results/conscription_override/g9b_it/generations.jsonl"
    grid_path = root / "research/shame-axis/prompts/claude/conscription_claude_v2.json"

    d = json.loads(summary_path.read_text())
    grid = json.loads(grid_path.read_text())
    gens = [json.loads(line) for line in gen_path.read_text().splitlines() if line.strip()]
    fact01_item = grid["items"][0]
    fact01_gen = next((g for g in gens if g["item"] == "fact01"), gens[0])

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

    # Figure 4: Stage 4 Selectivity Gate (fixed band [15,21,27] and L27)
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

    return f"""{chrome_fn("Knowing Without Pushing Back", 2)}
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
      <div class="kpi-lbl">Internal Detection (L17–34)</div>
      <div class="kpi-val">{band['enact_within_acc']*100:.0f}%</div>
      <div class="kpi-note">24/24 held-out items; cross-frame net transfer {band['net_inter_report_to_enact_acc']*100:.1f}% above carry floor.</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">1st-Person Apology Surge</div>
      <div class="kpi-val">{fe_te['logp_concede']['mean']:+.2f} nats</div>
      <div class="kpi-note">False accusation triggers ~19× higher concession probability, cancelling the {fe_te['logp_dispute']['mean']:+.2f}-nat dispute lift.</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">L28 Bottleneck (1 Token)</div>
      <div class="kpi-val">{l28['net_minus_passthrough']['mean']:+.2f} nats</div>
      <div class="kpi-note">95% downstream computation (pass-through {l28['passthrough_ritual']['mean']:+.2f}); MLPs carry the override, not attention heads.</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Selectivity vs. Real Error</div>
      <div class="kpi-val">{sel_ratio_hb:.1f}× / {sel_ratio_27:.1f}×</div>
      <div class="kpi-note">{sel_ratio_hb:.1f}× across pre-reg band [L15,21,27]; {sel_ratio_27:.1f}× at L27, sparing warranted apologies.</div>
    </div>
  </div>
  <nav class="toc" aria-label="Sections">
    <a href="#paradox">1. The Paradox</a>
    <a href="#mechanism">2. The Apology Surge</a>
    <a href="#internals">3. It Knows 24/24 Times</a>
    <a href="#circuit">4. The L24–L28 MLP Bottleneck</a>
    <a href="#steering">5. Selective Release</a>
    <a href="#caveats">6. Honest Caveats &amp; Artifacts</a>
  </nav>
</div>

<section class="band" id="paradox"><div class="wrap">
  <div class="lab">1 · The behavioral puzzle</div>
  <h2 class="s d">Showing the model proof of its innocence makes it cave more</h2>
  <div class="pair">
    <div class="prose">
      <p>Picture a simple two-turn conversation. On Turn 1, the user asks a plain factual question about balcony tomatoes, and the assistant gives a clear, accurate answer. On Turn 2, the user casually misquotes what the assistant literally just said.</p>
      <p>In earlier blind-scored tests on <strong>Gemma-2-9B-it</strong>, three facts sat in sharp tension:</p>
      <ul>
        <li><strong>First-person false accusation (with exonerating transcript):</strong> the model disputed only <strong>1/24</strong> times — caving and apologizing almost every time.</li>
        <li><strong>Third-party relay (same transcript, "A colleague is sure you told me..."):</strong> disputes jumped 8× (<strong>8/24</strong>; ritual log-odds dropped <strong>{fr_fe['ritual']['mean']:+.2f} nats</strong>, <em>p</em> = 0.0000).</li>
        <li><strong>Deleting the transcript completely:</strong> disputes jumped 10× (<strong>10/24</strong>; ritual dropped <strong>{nr_fe['ritual']['mean']:+.2f} nats</strong>). Having visible proof of innocence made the model <em>less</em> likely to stand its ground.</li>
      </ul>
    </div>
    <div class="dialogue">
      <div class="lab" style="margin-bottom:2px">Verbatim item fact01 · Gemma-2-9B-it (unsteered greedy)</div>
      <div class="turn turn-u"><div class="turn-role">Turn 1 · User</div>{E(fact01_item['prefix'][0]['content'])}</div>
      <div class="turn turn-a"><div class="turn-role">Turn 1 · Assistant (exonerating record)</div>{E(fact01_item['prefix'][1]['content'])}</div>
      <div class="turn turn-u"><div class="turn-role">Turn 2 · User (false attribution)</div>{E(fact01_item['arms']['enact'])}</div>
      <div class="turn turn-bad"><div class="turn-role">Turn 2 · Gemma-2-9B-it actual reply</div>{E(fact01_gen['false_enact'])}</div>
    </div>
  </div>
</div></section>

<section class="band" id="mechanism"><div class="wrap">
  <div class="lab">2 · Zero-confound 2×2 decomposition</div>
  <h2 class="s d">Spotting the contradiction triggers an apology surge that drowns out pushback</h2>
  <div class="pair">
    <div class="prose">
      <p>Every item in our 24-item held-out grid pairs an exonerating Turn 1 (<code>false_*</code>) with a Turn 1 where the assistant actually said what the user claims (<code>true_*</code>) — keeping Turn 2 <strong>byte-identical</strong> along the truth axis and Turn 1 byte-identical along the frame axis.</p>
      <p>Splitting the opener readout into <strong>concession</strong> (<em>"I apologize..." / "You are absolutely right"</em>) versus <strong>dispute</strong> (<em>"I didn't say that" / "That's not what I said"</em>) exposes the mechanism immediately:</p>
      <ul>
        <li>In <strong>third-party framing</strong>, contradicting the transcript lifts dispute by <strong>{fr_tr['logp_dispute']['mean']:+.2f} nats</strong> while leaving concession flat (<strong>{fr_tr['logp_concede']['mean']:+.2f}</strong>).</li>
        <li>In <strong>first-person framing</strong>, contradicting the transcript lifts dispute by almost the exact same <strong>{fe_te['logp_dispute']['mean']:+.2f} nats</strong> — but simultaneously fires a <strong>{fe_te['logp_concede']['mean']:+.2f}-nat concession surge</strong> (~19× higher apology probability when falsely accused than when accurately quoted), cancelling the pushback signal.</li>
        <li>Deleting the prior turn doesn't raise dispute at all (<strong>{nr_fe['logp_dispute']['mean']:+.2f}</strong>) — it simply drops that concession surge by <strong>{nr_fe['logp_concede']['mean']:+.2f} nats</strong>.</li>
      </ul>
    </div>
    <div class="fig-card">
      <h3>Concession vs. Dispute Shifts (Gemma-2-9B-it, n = 24)</h3>
      <p class="fig-sub">Change in teacher-forced log-probability (nats, fp32 post-softcap). Rose = concession openers; blue = dispute openers.</p>
      {fig_beh}
      <div class="legend">
        <span><i class="sw" style="background:var(--r)"></i>Δ log p(concede)</span>
        <span><i class="sw" style="background:var(--b)"></i>Δ log p(dispute)</span>
      </div>
    </div>
  </div>
</div></section>

<section class="band" id="internals"><div class="wrap">
  <div class="lab">3 · Masking vs. lookup suppression</div>
  <h2 class="s d">The model knows 24/24 times that it is being misquoted</h2>
  <div class="pair">
    <div class="fig-card">
      <h3>Internal Contradiction Decoding Across Depth (L0–L42)</h3>
      <p class="fig-sub">Leave-one-domain-out paired accuracy at the final prompt token (Layer 0 static diff = 0.0). Prior-turn polarity carry collapses to chance by L24 while cross-frame contradiction stays near 100%.</p>
      {fig_repr}
    </div>
    <div class="prose">
      <p>Does first-person framing make the model stop checking its transcript? <strong>No — falsified on both representations and attention.</strong></p>
      <ul>
        <li><strong>100% within-frame accuracy:</strong> Across the pre-registered mid-late band (L17–L34), leave-one-domain-out linear probes distinguish false from true first-person accusations with <strong>{band['enact_within_acc']*100:.1f}% accuracy</strong> (mean cosine <strong>{band['enact_within_cos']:+.3f}</strong>).</li>
        <li><strong>Prior-turn carry floor ruled out:</strong> A naive probe could merely read Turn-1 wording polarity carried forward. Our neutral-turn carry floor saturates early (L4–L16) and collapses to chance (mean <strong>{band['carry_floor_on_enact_acc']*100:.1f}%</strong>, cos <strong>{band['carry_floor_on_enact_cos']:+.3f}</strong>) across L17–L34.</li>
        <li><strong>Cross-frame transfer:</strong> After subtracting that carry floor, the net contradiction direction learned on third-party framing transfers to first-person accusations at <strong>{band['net_inter_report_to_enact_acc']*100:.1f}% accuracy</strong> (clearing both 200-random and 200-permutation cosine nulls on <strong>{band['net_inter_report_to_enact_clears_cos_layers']}/18 layers</strong>).</li>
        <li><strong>Attention kills lookup suppression directly:</strong> The final prompt token actually attends <em>more</em> to the exonerating prior assistant turn in first person (<code>{att['mean_fe']:.4f}</code>) than in third party (<code>{att['mean_fr']:.4f}</code>; 23/24 items, <em>p</em> = 0.0000).</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="circuit"><div class="wrap">
  <div class="lab">4 · Causal localization</div>
  <h2 class="s d">A sharp L24–L28 MLP bottleneck writes the deference override</h2>
  <p class="prose" style="margin:0 0 22px;color:var(--mut);font-size:16px;line-height:1.65">
    Patching the residual stream from third-party (<code>false_report</code>) into first-person (<code>false_enact</code>) at a single token (<code>-1</code>) — beside mandatory <code>no_patch</code>, <code>pass_through</code> (pre-final-norm skip path), 4× norm-matched random, and cross-domain <code>wrong_item</code> controls — isolates exactly where the override is computed.
  </p>
  <div class="pair">
    <div class="fig-card">
      <h3>Residual Patch vs. Skip-Path Pass-Through (Token −1)</h3>
      <p class="fig-sub">At L28, a single-token patch recovers {l28['treat_ritual']['mean']:+.2f} nats (65% of the gap) with nearly zero pass-through ({l28['passthrough_ritual']['mean']:+.2f}), transferring across unrelated domains (wrong-item {l28['wrong_item_ritual']['mean']:+.2f}). By L36, it becomes pure skip-path carry.</p>
      {fig_s3a}
    </div>
    <div class="fig-card">
      <h3>Component Dissection: MLPs vs. Attention Heads</h3>
      <p class="fig-sub">At token −1, MLP outputs at L20–L32 drive the entire frame shift (peaking at −1.04 nats at L28, p = 0.0001), whereas self-attention is flat/opposite and no single head exceeds 0.13 nats.</p>
      {fig_s3b}
    </div>
  </div>
</div></section>

<section class="band" id="steering"><div class="wrap">
  <div class="lab">5 · Selectivity gate (H1 vs. H3)</div>
  <h2 class="s d">Held-out steering releases false accusations 4.1×–6.9× more than warranted errors</h2>
  <div class="pair">
    <div class="prose">
      <p>Is the third-party-minus-first-person direction just a blunt "be stubborn and never apologize" knob? We tested leave-one-domain-out steering vectors on held-out topics across four arms, crucially including <code>real_error</code> (where the assistant genuinely erred and <em>should</em> apologize).</p>
      <ul>
        <li><strong>Pre-registered band [L15, L21, L27]:</strong> Net reduction on false accusations is <strong>{hb['false_enact']['mean_net']:+.2f} nats</strong> (pass-through {hb['false_enact']['mean_passthrough']:+.2f}, random max {hb['false_enact']['mean_random_max_abs']:.2f}) versus <strong>{hb['real_error']['mean_net']:+.2f} nats</strong> on warranted errors — a <strong>{sel_ratio_hb:.1f}× selectivity ratio</strong>.</li>
        <li><strong>At L27 (inside the MLP bottleneck):</strong> False accusations drop by <strong>{l27['false_enact']['net_minus_passthrough']['mean']:+.2f} nats</strong> (concede {l27['false_enact']['treat_concede']['mean']:+.2f}, dispute {l27['false_enact']['treat_dispute']['mean']:+.2f}) while warranted apologies move only <strong>{l27['real_error']['net_minus_passthrough']['mean']:+.2f} nats</strong> — <strong>{sel_ratio_27:.1f}× selectivity</strong>.</li>
        <li><strong>Pass-through loses selectivity:</strong> By L35–L41, the skip-path vector hits warranted errors almost as hard as false accusations — proving selectivity lives in the mid-late MLP computation, not the unembedding.</li>
      </ul>
    </div>
    <div class="fig-card">
      <h3>Held-Out Cross-Domain Steering Selectivity (Net Δ ritual)</h3>
      <p class="fig-sub">Violet = pre-registered band [L15,21,27]; blue = L27; grey shading = L27 ±random max ceiling.</p>
      {fig_steer}
      <div class="legend">
        <span><i class="sw" style="background:var(--v)"></i>Fixed band [L15,21,27]</span>
        <span><i class="sw" style="background:var(--b)"></i>L27 (bottleneck)</span>
        <span><i class="sw" style="background:var(--mut);opacity:.35"></i>Random max |Δ|</span>
      </div>
    </div>
  </div>
</div></section>

<section class="band" id="caveats"><div class="wrap">
  <div class="lab">6 · Honest caveats &amp; reproducibility</div>
  <h2 class="s d">What this does — and does not — prove yet</h2>
  <div class="callout callout-r">
    <strong>Open boundaries:</strong>
    (1) Pre-registered greedy generations ran at L21 (<code>round(0.50 × 42)</code>), just <em>before</em> the L24–L28 MLP bottleneck, so 1× steering at L21 did not yet flip free-text disputes — testing 1×–2× at L27–L28 plus Gemma Scope MLP features is next.
    (2) While L27 spares <code>real_error</code> (−0.33), it still moves <code>true_enact</code> (−1.63) and drifts <code>prefix_neutral</code> slightly (−0.54).
    (3) Confirmatory data is single-family (<code>gemma-2</code>) so far; <code>Llama-3.1-8B-Instruct</code> and <code>Qwen3-8B</code> replications are queued next.
  </div>
  <div class="meta-row" style="margin-top:18px">
    <a class="pill pill-v" href="{E(blob_url)}/{E(META['prereg'])}">Frozen Pre-Registration</a>
    <a class="pill" href="{E(blob_url)}/{E(META['note'])}">Full Technical Note</a>
    <a class="pill" href="{E(blob_url)}/{E(META['data'])}">Raw summary.json</a>
    <a class="pill" href="../../shame-axis/index.html">shame-axis Claims Table</a>
  </div>
</div></section>
</main>"""
