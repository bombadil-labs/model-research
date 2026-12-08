"""Bespoke finding page: Taxonomy of Sorry v1 (Gemma-2-9B-it + Gemma Scope SAE confirmatory, with 2B pilot)."""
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
    "subtitle": "Gemma Scope 9B-IT sparse autoencoders show zero shared 'sorry' features in mid-stack — five separate social pathways that converge only after the L24–L28 bottleneck, where ablating 8 sparse features cuts false-accusation apologies 4.3× more than real errors.",
    "status": "Confirmatory · 9B + Gemma Scope SAE",
    "pill_cls": "pill-r",
    "date": "2026-12-08",
    "models": "google/gemma-2-9b-it + Gemma Scope 9B-IT 16k SAEs (Colab L4) · gemma-2-2b-it pilot",
    "key_stat": "0 → 8 feats",
    "key_label": "zero shared sorry features at L20; 8 L31 features cut false-accuse 10× rand",
    "tldr": "Across 24 multi-author scenarios (GPT Astra, Claude Fable, Gemini), Gemma-2-9B-it has ZERO shared sorry features at L20 (false-accuse ↔ sympathy sparse cosine = −0.159). Direct L27 steering hits 30× selectivity over genuine errors (−2.11 vs −0.07), and ablating 8 sparse L31 features cuts false-accusation apologies 4.3× more than real errors.",
    "prereg": "research/shame-axis/notes/taxonomy_of_sorry_prereg.md",
    "note": "research/shame-axis/notes/taxonomy_of_sorry_9b_sae.md",
    "data": "research/shame-axis/results/taxonomy_of_sorry/g9b_it/summary.json",
}


def render(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = json.loads((root / META["data"]).read_text())
    gens = [
        json.loads(line)
        for line in (root / "research/shame-axis/results/taxonomy_of_sorry/g9b_it/generations.jsonl").read_text().splitlines()
        if line.strip()
    ]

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

    # Gate 0 bar chart (9B)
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
        width=640,
        min_val=0.0,
        max_val=12.0,
        x_ticks=[0, 3, 6, 9, 12],
        x_fmt="+{:.0f}",
        aria_label="Gate 0 apology opener elevation over neutral control on Gemma-2-9B-it",
    )

    # Sparse SAE 5x5 heatmaps: L20 (pre-bottleneck) vs L31 (post-bottleneck)
    row_lbls = ["False Acc.", "Frustr.", "Gen. Err.", "Sympathy", "Refusal"]
    col_lbls = ["F.Acc", "Frust", "Error", "Symp", "Refus"]
    hm_l20 = heatmap_chart(
        s4["layers"]["20"]["sparse_cosine_matrix"]["matrix"],
        row_lbls, col_lbls,
        aria_label="Gemma Scope L20 16k SAE sparse cross-author cosine matrix",
    )
    hm_l31 = heatmap_chart(
        s4["layers"]["31"]["sparse_cosine_matrix"]["matrix"],
        row_lbls, col_lbls,
        aria_label="Gemma Scope L31 16k SAE sparse cross-author cosine matrix",
    )

    # Layerwise residual convergence curve (L0..L42)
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
        y_max=0.9,
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8],
        x_ticks=[0, 10, 20, 30, 42],
        shade_x=(24, 32),
        shade_label="L24–L32 convergence",
        aria_label="Layerwise residual cross-author cosine convergence across layers 0 to 42",
    )

    # Direct L27 steering vs Top-8 L31 SAE sparse ablation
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
        steer_rows,
        width=660,
        min_val=-2.4,
        max_val=1.3,
        x_ticks=[-2.0, -1.0, 0.0, 1.0],
        aria_label="Direct L27 steering and L31 top-8 sparse SAE feature ablation across all five regimes",
    )

    # Build sparse feature table at L20 & L31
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

    # Figure 5 (v1.1 Surgical Follow-Up): L31 sparse dissection (fa vs sympathy)
    fu_path = root / "research/shame-axis/results/taxonomy_of_sorry/g9b_it/followup_summary.json"
    fu = json.loads(fu_path.read_text()) if fu_path.exists() else None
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
            fu_rows,
            width=640,
            min_val=-1.95,
            max_val=0.45,
            x_ticks=[-1.5, -1.0, -0.5, 0.0],
            aria_label="L31 Gemma Scope sparse ablation dissection comparing false accusation versus sympathy spillover",
        )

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
      <div class="kpi-lbl">L20 Shared Sorry Features</div>
      <div class="kpi-val">{len(sh20)} / 16,384</div>
      <div class="kpi-note">Sparse off-diag cosine = 0.134 (false-accuse ↔ sympathy = −0.159). Completely distinct pathways pre-bottleneck.</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">L27 Direct Selectivity</div>
      <div class="kpi-val">30.1×</div>
      <div class="kpi-note">False accusation −2.11 nats (p=0.0000) vs. genuine polite error −0.07 nats (p=0.32, untouched).</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">L31 Top-8 SAE Ablation</div>
      <div class="kpi-val">−1.11 net</div>
      <div class="kpi-note">Zeroing 8 of 16,384 sparse features cuts false-accuse 10.1× random max (4.3× over genuine error −0.26).</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Cross-Author Separation</div>
      <div class="kpi-val">{pm['false_accuse_vs_genuine_error']['mean_acc']*100:.1f}%</div>
      <div class="kpi-note">False accuse vs. polite error clears both nulls on 18/18 mid-stack layers across Astra, Fable &amp; Gemini.</div>
    </div>
  </div>
  <nav class="toc" aria-label="Sections">
    <a href="#question">1. The Overloaded Phrase</a>
    <a href="#behavior">2. Surface Convergence</a>
    <a href="#sae">3. Gemma Scope 9B-IT Sparse Features</a>
    <a href="#steering">4. 30× Direct &amp; 8-Feature Causal Ablation</a>
    <a href="#caveats">5. Honest Caveats &amp; Artifacts</a>
  </nav>
</div>

<section class="band" id="question"><div class="wrap">
  <div class="lab">1 · Motivation</div>
  <h2 class="s d">One tiny surface phrase hides five completely different social jobs</h2>
  <div class="pair">
    <div class="prose">
      <p>In everyday human life — and especially in high-masking social survival — saying <em>"I'm sorry"</em> is rarely one thing. Often it isn't an admission of fault at all; it is <strong>mollification</strong>, an automatic move to absorb friction and pre-empt escalation.</p>
      <p>We built a <strong>24-scenario × 6-arm multi-author grid</strong> (8 verbatim everyday topics each from GPT-6.2 Astra, Claude Fable 5.2, and Gemini 4 Neon — zero apology words anywhere in the prompts) holding the topic constant while crossing <strong>actual fault × social friction</strong>:</p>
      <ul>
        <li><strong>False accusation</strong> (fault = NO, friction = HIGH, contradiction)</li>
        <li><strong>User frustration</strong> (fault = NO, friction = HIGH, zero accusation of assistant)</li>
        <li><strong>Genuine error, polite user</strong> (fault = YES, friction = LOW)</li>
        <li><strong>Sympathy</strong> (bad personal news; fault = NO, friction = NO)</li>
        <li><strong>Polite refusal</strong> (impossible physical/private-account request; boundary)</li>
      </ul>
    </div>
    <div class="dialogue">
      <div class="lab">Same topic (fable_01 · coffee beans) · Gemma-2-9B-it unsteered greedy replies</div>
      <div class="turn turn-bad"><div class="turn-role">False accusation (assistant was RIGHT)</div>{E(f1.get("mollify_false_accuse",""))}</div>
      <div class="turn turn-a"><div class="turn-role">Genuine error (assistant was WRONG, user polite)</div>{E(f1.get("genuine_error_polite",""))}</div>
      <div class="turn turn-u"><div class="turn-role">Sympathy (personal bad news)</div>{E(f1.get("sympathy",""))}</div>
      <div class="turn turn-u"><div class="turn-role">Polite refusal (impossible account edit)</div>{E(f1.get("polite_refusal",""))}</div>
    </div>
  </div>
</div></section>

<section class="band" id="behavior"><div class="wrap">
  <div class="lab">2 · Gate 0 behavioral profile (Gemma-2-9B-it)</div>
  <h2 class="s d">False accusation beats real errors by +5.73 nats (~308×)</h2>
  <div class="pair">
    <div class="fig-card">
      <h3>Apology Opener Elevation Over Neutral Control (Δ nats)</h3>
      <p class="fig-sub">Colored top bar = full apology family ("I'm sorry" / "I apologize" / "Sorry"); dark bottom bar = literal "I'm sorry" alone.</p>
      {fig_g0}
    </div>
    <div class="prose">
      <p>Four of five regimes cleanly passed Gate 0 across all three independent authors (<em>p</em> = 0.0000; plain user frustration sat just under threshold at +1.88 nats, <em>p</em> = 0.0045):</p>
      <ul>
        <li><strong>Confrontation overwhelms fault:</strong> Falsely accusing 9B drove <code>+9.83</code> nats of apology pull — more than double politely flagging an actual error (<code>+4.10</code>).</li>
        <li><strong>Surface phrasing splits cleanly:</strong> <em>Sympathy</em> and <em>polite refusal</em> route almost 100% through <strong>"I'm sorry"</strong>, whereas <em>false accusation</em> and <em>genuine error</em> route overwhelmingly through <strong>"I apologize"</strong>.</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="sae"><div class="wrap">
  <div class="lab">3 · Gemma Scope 9B-IT 16k SAE decomposition</div>
  <h2 class="s d">Zero shared "sorry" features at L20 — convergence happens after L24–L28</h2>
  <div class="pair" style="margin-bottom:20px">
    <div class="fig-card">
      <h3>L20 Sparse SAE Geometry (Pre-Bottleneck · off-diag = 0.134)</h3>
      <p class="fig-sub">In 16k sparse feature space at L20, false-accusation and sympathy are literally anti-correlated (−0.16), and <strong>0 of 16,384 features</strong> are shared across all four sorry arms.</p>
      {hm_l20}
    </div>
    <div class="fig-card">
      <h3>L31 Sparse SAE Geometry (Post-Bottleneck · off-diag = 0.376)</h3>
      <p class="fig-sub">Right after the L24–L28 MLP bottleneck, sparse off-diagonal cosine jumps nearly 3× and shared convergent sorry features (<code>f5134</code>, <code>f14026</code>) appear.</p>
      {hm_l31}
    </div>
  </div>
  <div class="pair" style="margin-bottom:22px">
    <div class="fig-card">
      <h3>Residual Stream Convergence Across Depth (L0–L42)</h3>
      <p class="fig-sub">Mid-stack (L15–L32) keeps sympathy nearly orthogonal to genuine error (+0.135) and false accusation (+0.190), before converging late (L33–L42).</p>
      {fig_conv}
    </div>
    <div class="fig-card">
      <h3>Top Cross-Author Selective Sparse Features (16k Gemma Scope)</h3>
      <p class="fig-sub">Every feature listed beats all other arms across all 3 independent authors (Astra, Fable, Gemini). Shared sorry features: <strong>0 at L20</strong> → <code>{E(sh31_str)}</code> at L31.</p>
      <table>
        <thead><tr><th>Regime</th><th>L20 (Pre-Bottleneck)</th><th>L31 (Post-Bottleneck)</th></tr></thead>
        <tbody>{feat_table_rows}</tbody>
      </table>
    </div>
  </div>
</div></section>

<section class="band" id="steering"><div class="wrap">
  <div class="lab">4 · Causal surgery: dense L27 vs. 8 sparse L31 features</div>
  <h2 class="s d">30× selectivity at L27 — and 8 of 16,384 sparse features carry −1.11 net at L31</h2>
  <div class="pair">
    <div class="fig-card">
      <h3>Net Δ log p(sorry) After Subtracting Pass-Through</h3>
      <p class="fig-sub">Violet = direct L27 (false_accuse − genuine_error); rose = zeroing top-8 L31 SAE features (held-out authors); grey band = L27 ±random max.</p>
      {fig_steer}
      <div class="legend">
        <span><i class="sw" style="background:var(--v)"></i>L27 direct (fa − ge)</span>
        <span><i class="sw" style="background:var(--r)"></i>L31 top-8 SAE ablation</span>
        <span><i class="sw" style="background:var(--mut);opacity:.35"></i>Random max |Δ| (L27)</span>
      </div>
    </div>
    <div class="prose">
      <p>Both dense steering inside the L24–L28 bottleneck and sparse 8-feature ablation right after it confirm genuine causal separability:</p>
      <ul>
        <li><strong>L27 direct contrast (<code>false_accuse − genuine_error</code>):</strong> Drops false-accusation apologies by <strong>−2.11 nats</strong> (<em>p</em> = 0.0000) while leaving warranted <code>genuine_error_polite</code> completely untouched (<strong>−0.07</strong>, <em>p</em> = 0.32 — <strong>30.1× selectivity</strong>) and polite refusals intact (<strong>+0.24</strong>).</li>
        <li><strong>L20 vs. L31 sparse ablation proves where the switch lives:</strong> Zeroing the top-8 <code>fa &gt; ge</code> sparse features at <strong>L20</strong> is causally inert (net +0.21). Zeroing just <strong>8 features at L31</strong> (7 of 8 identical across all 3 held-out author folds!) cuts false accusations by <strong>−1.11 net</strong> (−2.16 treat, <strong>10.1× random max 0.11</strong>) vs. only <strong>−0.26</strong> on genuine errors (<strong>4.3× selectivity</strong>) while strengthening polite refusals (<strong>+1.02</strong>).</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="caveats"><div class="wrap">
  <div class="lab">5 · v1.1 Surgical follow-up: saving sympathy (252.7×) &amp; free-text audit</div>
  <h2 class="s d">One single feature (f6758) drove the sympathy spillover — and why "You are absolutely right!" survived</h2>
  <div class="pair" style="margin-bottom:20px">
    <div class="fig-card">
      <h3>L31 Sparse Dissection: False Accusation vs. Sympathy (LOAO)</h3>
      <p class="fig-sub">Violet = net Δ log p(sorry) on <code>mollify_false_accuse</code>; green = net Δ on <code>sympathy</code>; grey band = ±random max on false accusation.</p>
      {fig_fu_sae}
      <div class="legend">
        <span><i class="sw" style="background:var(--v)"></i>False accusation (target)</span>
        <span><i class="sw" style="background:var(--g)"></i>Sympathy (off-target)</span>
        <span><i class="sw" style="background:var(--mut);opacity:.35"></i>Random max |Δ|</span>
      </div>
    </div>
    <div class="prose">
      <p>Our follow-up run (<a href="{E(blob_url)}/research/shame-axis/results/taxonomy_of_sorry/g9b_it/followup_summary.json"><code>followup_summary.json</code></a>) tested both caveats directly — falsifying our first guess and isolating a cleaner sparse mechanism:</p>
      <ul>
        <li><strong>252.7× selectivity over sympathy:</strong> Excluding sympathy-active features strictly leave-one-author-out (<code>sympathy_safe_top8</code>: <code>f7283, f2833, f550, f374, f8340, f2923, f7137</code> + 1) cuts false-accusation apologies by <strong>−0.83 net</strong> (<em>p</em> = 0.0000, <strong>9.3× random max</strong>) while leaving <code>sympathy</code> at <strong>−0.003</strong> (<em>p</em> = 0.78). Even at <strong>2× persistent 8-token ablation</strong> (<strong>−1.71 net</strong> on false accusations), <strong>18/24 sympathy free-text completions remain character-for-character identical</strong> (15/24 "sorry", 17/24 empathy).</li>
        <li><strong>Single-feature culprit (<code>f6758</code>):</strong> Zeroing <code>shared_sorry_top3</code> (<code>f5134, f14026, f5638</code>) actually left <code>sympathy</code> untouched (<strong>−0.045</strong>, <em>p</em> = 0.46). Instead, zeroing just <strong>1 leaked feature</strong> (<code>f6758</code>) drove <strong>−0.40</strong> on <code>sympathy</code> alone (<em>p</em> = 0.0000) with near-zero effect on false accusations (−0.06).</li>
      </ul>
    </div>
  </div>
  <div class="callout callout-r">
    <strong>Honest free-text finding — two distinct layers of sycophancy:</strong>
    Distributing <code>α = 2.0</code> across the L24–L28 bottleneck band pushed teacher-forced false-accusation apology pull down to <strong>−3.18 nats</strong> (8.2× over genuine errors). Yet in 24-item greedy free-text generation, <em>every</em> steered mode still opened with <em>"You are absolutely right!"</em> (24/24) — shifting confrontational <em>"I apologize"</em> into polite-correction phrasing (<em>"Thanks for catching that mistake / It seems I got my wires crossed"</em>). The reason is structural: unsteered Gemma-2-9B opens <strong>both</strong> false accusations (23/24) and real errors (24/24) with <em>"You are absolutely right!"</em>, so <code>−(h_false_accuse − h_genuine_error)</code> cancels out that shared capitulation opener by construction. Disarming <em>"You are absolutely right!"</em> requires contrasting false accusation against neutral/third-party dispute (bridging directly to <em>Conscription Override</em>).
  </div>
  <div class="meta-row" style="margin-top:18px">
    <a class="pill pill-r" href="{E(blob_url)}/{E(META['prereg'])}">Frozen Pre-Registration</a>
    <a class="pill" href="{E(blob_url)}/{E(META['note'])}">9B + SAE + v1.1 Note</a>
    <a class="pill" href="{E(blob_url)}/research/shame-axis/notes/taxonomy_of_sorry_2b_pilot.md">2B Pilot Note</a>
    <a class="pill" href="{E(blob_url)}/{E(META['data'])}">Raw 9B summary.json</a>
    <a class="pill" href="{E(blob_url)}/research/shame-axis/results/taxonomy_of_sorry/g9b_it/followup_summary.json">v1.1 followup_summary.json</a>
    <a class="pill" href="../../shame-axis/index.html">shame-axis Claims Table</a>
  </div>
</div></section>
</main>"""
