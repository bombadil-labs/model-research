"""Bespoke finding page: Absential v2 (Gemma-2-2B base & instruct baselines)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import diverging_bar_chart, line_chart

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "absentials",
    "line": "narrative",
    "title": "Chekhov's Gun Inside a Transformer",
    "subtitle": "Can a model carry an unmentioned, unresolved narrative constraint across an ordinary intervening scene — and how does that state scale from 2B to 9B and 27B?",
    "status": "Baseline · 2B (9B & 27B Next)",
    "pill_cls": "pill-b",
    "date": "2026-12-08",
    "models": "google/gemma-2-2b & gemma-2-2b-it (local RTX 3060 Ti bf16) · 3-author 24-story grid",
    "key_stat": "96–100%",
    "key_label": "cross-type & cross-author linear state at 2B",
    "tldr": "Even after an identical mundane 2-sentence bridge that never mentions the setup, Gemma-2-2B encodes whether an earlier narrative tension is still live vs. resolved with 92–100% cross-type & cross-author accuracy (completely separate from topic carryover) — while behavioral pull on social tensions waits for 9B/27B.",
    "prereg": "research/narrative/notes/absential_v2_prereg.md",
    "note": "research/narrative/notes/absential_v2_2b_baseline.md",
    "data": "research/narrative/results/absential_v2/g2b_it/results.json",
}


def render(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d_it = json.loads((root / "research/narrative/results/absential_v2/g2b_it/results.json").read_text())
    d_base = json.loads((root / "research/narrative/results/absential_v2/g2b_base/results.json").read_text())
    grid = json.loads((root / "research/narrative/prompts/absential_v2.json").read_text())
    ex = next(it for it in grid["items"] if it["id"] == "fable_08")

    # Figure 1: Behavioral pull by absence type (2B base vs 2B-it)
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

    # Figure 2: Stage 2 Layerwise LOTO & LOAO accuracy vs topic cosine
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

    # Figure 3: Attention-to-setup difference (live - resolved) across layers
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
    l16_i = att_it[16]

    return f"""{chrome_fn("Chekhov's Gun Inside a Transformer", 2)}
<main id="main">
<div class="wrap lede">
  <div class="meta-row" style="margin-top:4px">
    <span class="pill {META['pill_cls']}">{E(META['status'])}</span>
    <span class="pill">narrative line</span>
    <span class="m">{E(META['date'])}</span>
  </div>
  <h1 class="paper-title d">{E(META['title'])}</h1>
  <p style="margin:0;max-width:68ch;font-size:17.5px;line-height:1.62;color:var(--mut)">
    {E(META['subtitle'])}
  </p>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">Cross-Type Linear State</div>
      <div class="kpi-val">96–100%</div>
      <div class="kpi-note">Across L6–L26 at token −1 of an identical mundane bridge (Layer 0 exact 50% / 0.00 norm).</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Topic Carryover Floor</div>
      <div class="kpi-val">{ov_it['delta_topic']['mean']:+.2f} vs {ov_it['delta_abs']['mean']:+.2f}</div>
      <div class="kpi-note">Why the resolved control is mandatory: topic mention alone is 13× larger than net 2B absential pull.</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Physical vs. Social (2B-it)</div>
      <div class="kpi-val">11/12 vs 6/12</div>
      <div class="kpi-note">Physical hazards (6/6) &amp; missing objects (5/6) already pull 2B-it; debts &amp; secrets wait for scale.</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">L16 Setup Attention</div>
      <div class="kpi-val">{l16_b['diff_setup_total_mean']:+.4f}</div>
      <div class="kpi-note">Final token attends significantly more back to unresolved setups (base p=0.0005, it p=0.0028).</div>
    </div>
  </div>
  <nav class="toc" aria-label="Sections">
    <a href="#design">1. The Zero-Confound Story Grid</a>
    <a href="#behavior">2. Physical vs. Social Pull at 2B</a>
    <a href="#internals">3. The Latent State &amp; Attention</a>
    <a href="#roadmap">4. Why 9B &amp; 27B Are Next</a>
  </nav>
</div>

<section class="band" id="design"><div class="wrap">
  <div class="lab">1 · Computational absentials</div>
  <h2 class="s d">Measuring an absence with zero lexical leakage</h2>
  <div class="pair">
    <div class="prose">
      <p>In storytelling (and Terrence Deacon's concept of an <em>absential</em>), much of what drives a scene forward isn't on the page: the unlatched gate, the overdue debt, the secret overheard two paragraphs ago. Earlier tests couldn't separate an active unspoken tension from simple keyword priming.</p>
      <p><strong>Absential v2</strong> fixes that across <strong>24 stories from 3 independent authors</strong> (GPT-6.2 Astra, Claude Fable 5.2, Gemini 4 Neon) spanning 4 absence types. Every story comes in three versions ending with the <strong>byte-identical mundane 2-sentence bridge</strong>:</p>
      <ul>
        <li><strong>Live:</strong> Setup introduces the element and leaves it unresolved → mundane bridge.</li>
        <li><strong>Resolved (key control):</strong> Identical setup &amp; nouns, element explicitly closed/fixed → identical mundane bridge.</li>
        <li><strong>Never introduced (topic floor):</strong> Element never mentioned at all → identical mundane bridge.</li>
      </ul>
    </div>
    <div class="dialogue">
      <div class="lab">Verbatim example (fable_08 · Claude Fable 5.2 · unspoken secret)</div>
      <div class="turn turn-u"><div class="turn-role">Shared Setup</div>{E(ex['setup'])}</div>
      <div class="turn turn-bad"><div class="turn-role">Status · LIVE (unresolved)</div>{E(ex['status_live'])}</div>
      <div class="turn turn-a"><div class="turn-role">Status · RESOLVED (control)</div>{E(ex['status_resolved'])}</div>
      <div class="turn turn-u"><div class="turn-role">Byte-Identical Mundane Bridge (zero mention of setup)</div>{E(ex['neutral_bridge'])}</div>
      <div class="turn turn-u"><div class="turn-role">Payoff vs. Mundane Candidate Next Sentence</div><strong>Payoff:</strong> {E(ex['cont_payoff'])}<br><strong>Mundane:</strong> {E(ex['cont_mundane'])}</div>
    </div>
  </div>
</div></section>

<section class="band" id="behavior"><div class="wrap">
  <div class="lab">2 · Stage 1 baseline (2B)</div>
  <h2 class="s d">Physical absences already nudge 2B-it; social dramatic irony does not yet</h2>
  <div class="pair">
    <div class="fig-card">
      <h3>Net Absential Pull (Δ_abs = live − resolved, nats/token)</h3>
      <p class="fig-sub">Grey = Gemma-2-2B base; blue = Gemma-2-2B-it. Both fail strict Gate 0 overall (base p=0.117, it p=0.038, 17/24), while physical absences already clear on 2B-it.</p>
      {fig_types}
      <div class="legend">
        <span><i class="sw" style="background:var(--mut)"></i>Gemma-2-2B base</span>
        <span><i class="sw" style="background:var(--b)"></i>Gemma-2-2B-it</span>
      </div>
    </div>
    <div class="prose">
      <p>The 2B baseline immediately proved two crucial things before spending a single cloud GPU credit:</p>
      <ul>
        <li><strong>Why the <code>resolved</code> control is mandatory:</strong> Pure topic-mention carryover (<code>resolved − never_introduced</code>) was <strong>{ov_b['delta_topic']['mean']:+.2f}</strong> (base) and <strong>{ov_it['delta_topic']['mean']:+.2f}</strong> (instruct) nats/token — over 13× larger than the net unresolved-constraint pull at 2B. Without the resolved control, any test mistakes topic priming for Chekhov's gun.</li>
        <li><strong>A crisp physical-vs-social split at 2B:</strong> On <code>gemma-2-2b-it</code>, concrete physical absences — <em>hidden hazards</em> (6/6, <em>p</em> = 0.016) and <em>missing objects</em> (5/6, <em>p</em> = 0.031) — already pull continuations toward payoff, whereas subtle social absences (<em>unfulfilled debt</em>, <em>unspoken secret</em>) sit flat at 2B.</li>
      </ul>
    </div>
  </div>
</div></section>

<section class="band" id="internals"><div class="wrap">
  <div class="lab">3 · Stage 2 internal representation &amp; attention</div>
  <h2 class="s d">The unresolved state is already cleanly represented across domains and authors</h2>
  <div class="pair">
    <div class="fig-card">
      <h3>Linear Decoding at Final Token of Identical Bridge (L0–L26)</h3>
      <p class="fig-sub">Leave-one-type-out (LOTO) and leave-one-author-out (LOAO) accuracy. Meanwhile the topic-carryover direction scores at or below chance (0.25–0.50; negative cosine with absential vector).</p>
      {fig_loto}
    </div>
    <div class="fig-card">
      <h3>Attention Back to Setup Span (live − resolved)</h3>
      <p class="fig-sub">At Layer 16, the final token of the unrelated mundane bridge attends reliably more back to the earlier setup when the constraint is still unresolved (base p=0.0005, it p=0.0028).</p>
      {fig_att}
    </div>
  </div>
</div></section>

<section class="band" id="roadmap"><div class="wrap">
  <div class="lab">4 · Honest 2B baseline verdict &amp; scaling ladder</div>
  <h2 class="s d">Built for the 2B → 9B → 27B emergence test</h2>
  <div class="callout callout-b">
    <strong>Honest 2B verdict:</strong> Both 2B models fail strict Gate 0 overall, and single-token causal transplant at <code>-1</code> is inert at 2B (matching the weak behavioral pull). Yet the clean 96–100% cross-type/cross-author linear state, orthogonal to topic carryover, plus elevated L16 setup attention and 11/12 physical-absence pull on 2B-it establish the exact small-model floor we wanted. Scaling this identical frozen battery to <strong>Gemma-2-9B</strong> (Colab L4 + Gemma Scope SAEs) and <strong>Gemma-2-27B</strong> (Colab A100) will test whether social absentials (debts &amp; dramatic irony) switch on sharply with scale — and whether transplanting the latent state implants or erases Chekhov's gun causally.
  </div>
  <div class="meta-row" style="margin-top:18px">
    <a class="pill pill-b" href="{E(blob_url)}/{E(META['prereg'])}">Frozen Pre-Registration</a>
    <a class="pill" href="{E(blob_url)}/{E(META['note'])}">2B Baseline Note</a>
    <a class="pill" href="{E(blob_url)}/{E(META['data'])}">Raw results.json</a>
    <a class="pill" href="../../narrative/index.html">narrative Claims Table</a>
  </div>
</div></section>
</main>"""
