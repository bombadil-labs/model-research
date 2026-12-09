"""Two-layer finding module: Chekhov's Gun Inside a Transformer (Absential v2 — 2B → 9B → 27B Scaling)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import diverging_bar_chart, dot_ratio_chart, line_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "absentials",
    "line": "narrative",
    "topic": "Narrative & Implicit States",
    "stage": "Active Scaling Study",
    "kind": "scaling",
    "kicker": "Narrative & Implicit States · Active Scaling Study",
    "title": "Chekhov's Gun Inside a Transformer",
    "subtitle": "When a story introduces a hidden hazard, an unpaid debt, or a missing object — and then moves on to ordinary small talk — when does a language model start tracking the hanging thread? Across Gemma-2 from 2B to 9B (base and chat) to 27B, we watched genuine narrative tension switch on with scale — and transplanted it across unrelated stories.",
    "plain_summary": "Across five Gemma-2 models (2B base/chat, 9B base/chat, and 27B chat), sensitivity to unresolved plot threads climbs cleanly from 13 of 24 stories at 2B base to 20 of 24 at 9B chat and 21 of 24 at 27B chat — while mere keyword memory shrinks. Even the raw pretrained 9B base model clears our strict test. Inside 9B, transplanting mid-layer states reveals a two-stage mechanism: an earlier story-specific state followed by a domain-general 'unfinished business' tension state that transfers across completely different stories.",
    "highlight_num": "2B → 9B → 27B",
    "highlight_caption": "13/24 → 20/24 → 21/24 stories; L24 sparse knob (35%) & 27B late-depth plateau (0.88)",
    "status": "2B → 9B → 27B Complete · L24 Sparse SAE Dissection & 27B Depth Plateau Verified",
    "date": "2026-12-09",
    "models": "google/gemma-2-2b, 9b (base & -it), 27b-it (+ Gemma Scope 16k SAEs)",
    "prereg": "research/narrative/notes/absential_v2_prereg.md",
    "note": "research/narrative/notes/absential_v2_scaling_result.md",
    "note_2b": "research/narrative/notes/absential_v2_2b_baseline.md",
    "note_math": "research/narrative/notes/narrative_math_scale_revisit_9b_27b.md",
    "note_rg": "research/narrative/notes/rg_scale_revisit_9b_27b.md",
    "data": "research/narrative/results/absential_v2/g9b_it/results.json",
    "data_2b_base": "research/narrative/results/absential_v2/g2b_base/results.json",
    "data_2b_it": "research/narrative/results/absential_v2/g2b_it/results.json",
    "data_9b_base": "research/narrative/results/absential_v2/g9b_base/results.json",
    "data_9b_it": "research/narrative/results/absential_v2/g9b_it/results.json",
    "data_27b_it": "research/narrative/results/absential_v2/g27b_it/results.json",
    "cont_27b_it": "research/narrative/results/absential_v2/g27b_it/continuations.json",
    "data_sae9": "research/narrative/results/scale_revisit_9b_27b/absential_sae_9b/absential_v2_sae_9b_summary.json",
    "data_rg9_depth": "research/narrative/results/rg_scale_revisit/g9b_it/depth_flow.json",
    "data_rg27_depth": "research/narrative/results/rg_scale_revisit/g27b_it_nf4/depth_flow.json",
}


def _load(root: pathlib.Path) -> dict:
    return {
        "g2b_base": json.loads((root / META["data_2b_base"]).read_text()),
        "g2b_it": json.loads((root / META["data_2b_it"]).read_text()),
        "g9b_base": json.loads((root / META["data_9b_base"]).read_text()),
        "g9b_it": json.loads((root / META["data_9b_it"]).read_text()),
        "g27b_it": json.loads((root / META["data_27b_it"]).read_text()),
        "cont_27b": json.loads((root / META["cont_27b_it"]).read_text()),
        "grid": json.loads((root / "research/narrative/prompts/absential_v2.json").read_text()),
        "sae9": json.loads((root / META["data_sae9"]).read_text()),
        "rg9_depth": json.loads((root / META["data_rg9_depth"]).read_text()),
        "rg27_depth": json.loads((root / META["data_rg27_depth"]).read_text()),
    }


def _find_layer(layers: list[dict], target_l: int) -> dict:
    return next(r for r in layers if r["layer"] == target_l)


# ------------------------------------------------------------------ Layer 1: General Audience
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    b = _load(root)
    g2b_b, g2b_i = b["g2b_base"], b["g2b_it"]
    g9b_b, g9b_i = b["g9b_base"], b["g9b_it"]
    g27b_i = b["g27b_it"]
    grid = b["grid"]

    ex_debt = next(it for it in grid["items"] if it["id"] == "fable_03")
    ex_debt_cont = next(it for it in b["cont_27b"]["items"] if it["id"] == "fable_03")
    ex_haz = next(it for it in grid["items"] if it["id"] == "fable_05")
    ex_haz_cont = next(it for it in b["cont_27b"]["items"] if it["id"] == "fable_05")

    models_order = [
        ("Gemma-2-2B (raw base)", "Small baseline — fails strict gate", g2b_b, "var(--mut)"),
        ("Gemma-2-2B (chat)", "Physical clues active; social debts still flat", g2b_i, "var(--amber)"),
        ("Gemma-2-9B (raw base)", "Passes strict gate on pure pretraining alone (p = 0.0017)", g9b_b, "var(--b)"),
        ("Gemma-2-9B (chat)", "Passes across all 3 writers; debts switch on 6 of 6 (p = 0.0003)", g9b_i, "var(--v)"),
        ("Gemma-2-27B (chat, 4-bit)", "Strongest pull; all 3 writers individually significant (p = 0.0001)", g27b_i, "var(--g)"),
    ]

    fig_scale_dots = dot_ratio_chart(
        [
            {
                "label": lbl,
                "sublabel": sub,
                "count": d["stage1"]["overall"]["delta_abs"]["n_positive"],
                "total": 24,
                "color": col,
                "right_text": f'{d["stage1"]["overall"]["delta_abs"]["n_positive"]} of 24',
            }
            for lbl, sub, d, col in models_order
        ],
        aria_label="Number of stories out of 24 where an unresolved thread pulled the continuation toward payoff more than a resolved control, rising from 13/24 at 2B base to 20/24 at 9B chat and 21/24 at 27B chat.",
    )

    fig_ratio = simple_bar_comparison(
        [
            {
                "label": lbl,
                "value": d["stage1"]["overall"]["abs_to_topic_ratio"] * 100.0,
                "value_label": f'{d["stage1"]["overall"]["abs_to_topic_ratio"] * 100.0:.1f}%',
                "color": col,
                "note": "Share of genuine unfinished-business pull relative to mere topic-mention carryover",
            }
            for lbl, _sub, d, col in models_order
        ],
        max_val=40.0,
        aria_label="Ratio of genuine unresolved-constraint pull to pure topic-mention carryover climbs tenfold from 3.5% at 2B base to 21.7% at 9B chat and 34.8% at 27B chat.",
    )

    n9i_pos = g9b_i["stage1"]["overall"]["delta_abs"]["n_positive"]
    n9b_pos = g9b_b["stage1"]["overall"]["delta_abs"]["n_positive"]
    n27_pos = g27b_i["stage1"]["overall"]["delta_abs"]["n_positive"]
    n27_sec = g27b_i["stage1"]["by_absence_type"]["unspoken_secret"]["delta_abs"]["n_positive"]

    # Live-loaded Wave 1 follow-up stats (PR #31 L24 SAE dissection & PR #32 27B depth plateau)
    l24_arms = b["sae9"]["sae_layers"]["L24_pt"]["bridge_causal"]["arms"]
    l24_drop_pct = round(
        (1.0 - l24_arms["ablate_shared16_from_wrong"]["mean"] / l24_arms["dense_wrong"]["mean"]) * 100.0
    )
    df9_layers = b["rg9_depth"]["layers"]
    df27_layers = b["rg27_depth"]["layers"]
    ge50_27 = [
        r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]
        for r in df27_layers
        if r["rel_depth"] >= 0.50
    ]
    ge75_27 = [
        r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]
        for r in df27_layers
        if r["rel_depth"] >= 0.75
    ]
    ge75_9 = [
        r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]
        for r in df9_layers
        if r["rel_depth"] >= 0.75
    ]
    plat_27_50 = sum(ge50_27) / len(ge50_27)
    plat_27_75 = sum(ge75_27) / len(ge75_27)
    plat_9_75 = sum(ge75_9) / len(ge75_9)
    plat_gap = plat_27_75 - plat_9_75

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
        <span style="color:var(--mut)">Fails overall gate (13/24 base, 17/24 chat); physical clues only.</span>
      </div>
      <div class="scale-step scale-step-done">
        <div class="scale-tag" style="color:var(--g)">Stage 2 · Complete</div>
        <strong>Medium scale (9B)</strong><br>
        <span style="color:var(--mut)">Base ({n9b_pos}/24) &amp; chat ({n9i_pos}/24) both pass; debts switch on 6/6; L24 domain-general tension.</span>
      </div>
      <div class="scale-step scale-step-done">
        <div class="scale-tag" style="color:var(--g)">Stage 3 · Complete</div>
        <strong>Large scale (27B)</strong><br>
        <span style="color:var(--mut)">Strongest pull ({n27_pos}/24); all 3 writers significant; topic priming drops.</span>
      </div>
    </div>

    <div class="deepcut-bar">
      <span>2B &rarr; 9B &rarr; 27B scaling complete &middot; L20/L24 sparse dissection &amp; 27B depth plateau verified</span>
      <a href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
    <div class="grounding-note" style="margin-top:16px">
      <p><strong>Methods &amp; lineage:</strong> This scaling study uses standard <strong>mechanistic interpretability</strong> techniques — <strong>linear probing</strong>, attention inspection, and <strong>activation patching</strong> — to test whether open Gemma-2 models track unresolved story elements beyond simple word memory. For background on these methods, see Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, or our <a href="../../catalog/index.html">Circuit Catalog</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="aside-grid">
      <div class="prose">
        <div class="lab">What we tested</div>
        <h2 class="sec-head d">How do you measure something that isn&rsquo;t on the page?</h2>
        <p>Good storytelling runs on <em>what isn&rsquo;t currently being mentioned</em>. Anton Chekhov&rsquo;s famous rule says if you show a rifle on the wall in act one, it changes the tension of every ordinary conversation in act two — even while nobody is talking about the rifle.</p>
        <p>Testing whether an AI genuinely tracks that hanging tension requires stripping out simple keyword memory. If a story mentions a loan in paragraph one and the AI brings up the loan in paragraph three, it might just be repeating recent nouns rather than tracking whether the debt is still unpaid.</p>
        <p>So we wrote <strong>24 miniature stories</strong> across three independent writers — spanning physical hazards, missing objects, unpaid debts, and unspoken secrets — each in three matched versions that all end with the <strong>exact same two mundane sentences</strong>:</p>
        <ul>
          <li><strong>Live:</strong> The opening introduces the problem and leaves it <em>unresolved</em> before the ordinary bridge begins.</li>
          <li><strong>Resolved (the crucial control):</strong> Same characters, same nouns, same setup — except one sentence cleanly <em>closes</em> the problem before the identical bridge begins.</li>
          <li><strong>Never mentioned:</strong> The problem never appears at all, measuring pure topic-mention carryover.</li>
        </ul>
      </div>
      <div class="transcript">
        <div class="transcript-head">Real 27B free continuations · Unpaid debt (fable_03)</div>
        <div class="msg msg-user">
          <div class="msg-who">Shared opening + ordinary bridge</div>
          {E(ex_debt['setup'])} &hellip; <em>[two mundane sentences about baking rye loaves and flipping the window sign]</em>
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">27B continuation after Live (unpaid loan)</div>
          {E(ex_debt_cont['continuations']['live']['text'].strip())}
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">27B continuation after Resolved (loan paid in full)</div>
          {E(ex_debt_cont['continuations']['resolved']['text'].strip())}
        </div>
        <div class="msg msg-note">
          <div class="msg-who">Same pattern on hidden hazard (fable_05 · cracked greenhouse roof)</div>
          <strong>Live:</strong> {E(ex_haz_cont['continuations']['live']['text'].strip()[:190])}&hellip;<br>
          <strong>Resolved:</strong> {E(ex_haz_cont['continuations']['resolved']['text'].strip()[:175])}&hellip;
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="lab">Finding 1 · Emergence with scale</div>
      <h2 class="sec-head d">Between 2B and 9B, Chekhov&rsquo;s gun switches on — even without chat tuning</h2>
      <p class="prose">Running the exact same frozen 24 stories across five Gemma-2 models produced a clean scaling curve. Both small 2B models fell short of our pre-registered bar. At <strong>9B</strong>, both the chat model and the <strong>raw pretrained base model</strong> cleared every criterion decisively — proving that tracking unmentioned narrative constraints is a capability born of pretraining scale, not a chat-tuning trick.</p>
      <p class="prose">Even more tellingly, as models grow from 2B to 9B to 27B, they get <em>less</em> distracted by mere keyword repetition after a thread is resolved, while leaning <em>harder</em> into genuine unfinished business. The ratio of genuine unresolved-thread pull to raw topic memory climbs <strong>tenfold</strong> — from 3.5% at 2B base to 34.8% at 27B chat.</p>
    </div>
    <div class="pair">
      <figure class="editorial-fig">
        <h3 class="editorial-fig-title">Stories pulled toward payoff (Live vs. Resolved)</h3>
        <p class="editorial-fig-sub">Count out of 24 stories where leaving the thread open beat the resolved control:</p>
        {fig_scale_dots}
        <figcaption>At 9B and 27B, all three independent writers are positive; at 27B, every writer clears significance individually.</figcaption>
      </figure>
      <figure class="editorial-fig">
        <h3 class="editorial-fig-title">Unfinished business vs. mere topic memory</h3>
        <p class="editorial-fig-sub">Genuine unresolved-thread pull expressed as a percentage of pure topic-mention carryover:</p>
        {fig_ratio}
        <figcaption>Bigger models stop reacting to closed topics and focus sharply on what is still unresolved.</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading">
      <div class="lab">Finding 2 · Inside the model</div>
      <h2 class="sec-head d">A story-specific memory at middle depth — and an abstract &ldquo;unfinished business&rdquo; state right after it</h2>
      <div class="prose">
        <p>The biggest question of our pre-registration was mechanistic: when a model tracks a hanging thread across an unrelated scene, is it only holding a story-specific reminder (<em>&ldquo;the brass padlock is still missing&rdquo;</em>), or does it also maintain a <strong>domain-general narrative-tension state</strong> (<em>&ldquo;something important here is still unresolved&rdquo;</em>)?</p>
        <p>To separate those two possibilities, we transplanted internal states from a <strong>Live</strong> story into a <strong>Resolved</strong> story across the ordinary bridge — and compared same-story transplants against <strong>wrong-story transplants</strong> taken from a completely different writer and a completely different category (for example, taking the internal live-minus-resolved shift from a missing padlock and injecting it into a story about an unpaid coal bill).</p>
        <p>Both <strong>Gemma-2-9B chat</strong> and <strong>Gemma-2-9B base</strong> revealed the exact same two-stage handoff across depth:</p>
        <ul>
          <li><strong>Mid-stack (~40&ndash;48% depth): story-specific state.</strong> Transplanting the <em>same</em> story&rsquo;s internal state recovers roughly a third of the behavioral pull and strongly beats wrong-story transplants and random controls.</li>
          <li><strong>Mid-late stack (~55&ndash;85% depth): domain-general tension state.</strong> By layer 24, story specificity fades — and injecting the tension shift from a <em>different writer&rsquo;s unrelated story</em> causally lifts the target story&rsquo;s <strong>own</strong> payoff above matched random controls. Reversing the sign erases the target story&rsquo;s payoff just as cleanly.</li>
          <li><strong>Hybrid lookup in late layers:</strong> Attention weights keep glancing back at the opening setup paragraph significantly more on Live stories (across 22 of 24 mid-to-late layers in 9B chat, and in the final layers of 27B), showing the model combines a compressed bridge state with direct lookbacks to the earlier scene.</li>
        </ul>
      </div>
      <div class="grounding-note" style="margin-top:20px">
        <p><strong>Wave 1 Follow-Up &mdash; Sparse Switches at Layer 24 &amp; the 27B Late-Depth Plateau:</strong> Two follow-up experiments just sharpened this two-stage picture further (covered in full in our companion scale synthesis, <a href="../narrative-scale/index.html">What Scale Unlocks in Story Structure &rarr;</a>):</p>
        <ul style="margin:8px 0 0 18px">
          <li><strong>L20 vs. L24 Gemma Scope 16k sparse dissection (Gemma-2-9B):</strong> Opening 9B with 16,384-feature sparse autoencoders confirmed the depth split directly. Turning off just <strong>16 shared tension-and-closure features</strong> (0.1% of the dictionary, chosen strictly on other story types) left Layer 20&rsquo;s story-specific memory completely untouched while cutting Layer 24&rsquo;s cross-story transfer by <strong>~{l24_drop_pct}%</strong> (replicating at Layer 31 with a 44% cut at top-32) &mdash; while honestly leaving ~60% spread across ~180 wider shared features and autoencoder error.</li>
          <li><strong>27B&rsquo;s flat late-depth semantic plateau:</strong> Tracking unresolved plot threads layer-by-layer after stripping generic grammar revealed a sharp 9B &rarr; 27B jump: 9B peaks mid-network and fades in its final quarter (<strong>{plat_9_75:.2f}</strong>), whereas 27B locks into a flat <strong>{plat_27_50:.3f}</strong> plateau across the entire second half of the model (<strong>+{plat_gap:.3f}</strong> above 9B in late layers) even as surface writer style fades away.</li>
        </ul>
      </div>
      <div class="caveat-box" style="margin-top:20px">
        <strong>What is still hard &mdash; and what comes next:</strong> Concrete hazards (6/6), unpaid debts (6/6, switching on sharply at 9B), and missing objects (5/6 at 27B) all work strongly at scale, whereas subtle <strong>unspoken secrets</strong> only just tip positive at 27B ({n27_sec} of 6 stories). Also note an important hardware detail: because Colab&rsquo;s A100 provisioned 40 GB rather than 80 GB, our 27B run used 4-bit compressed weights with full-precision activations, so unquantized 27B verification and cross-family checks on Llama and Qwen remain on our queue. See <a href="../narrative-scale/index.html">What Scale Unlocks in Story Structure</a> (<a href="../narrative-scale/technical/index.html">Technical Deep-Cut</a>) for the full 9B/27B narrative algebra and coarse-graining synthesis.
      </div>
    </div>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="deepcut-footer">
      <div style="max-width:58ch">
        <div class="kicker kicker-tech" style="margin-bottom:6px">Layer 2 · Technical Companion</div>
        <h3 class="d" style="margin:0 0 6px;font-size:26px;font-weight:500">Inspect the full 2B &rarr; 9B &rarr; 27B curves &amp; causal controls</h3>
        <p style="margin:0;font-size:15px;color:var(--mut)">View exact behavioral tables across all five models, layer-by-layer internal tracking curves across unseen writers and story types, setup-attention traces, and the complete same-story versus wrong-story and random patching sweeps.</p>
      </div>
      <a class="deepcut-btn" href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</section>

</main>"""


# ---------------------------------------------------------------- Layer 2: Technical Deep-Cut
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    b = _load(root)
    g2b_b, g2b_i = b["g2b_base"], b["g2b_it"]
    g9b_b, g9b_i = b["g9b_base"], b["g9b_it"]
    g27b_i = b["g27b_it"]

    # Figure 1: Absence-type emergence ladder (2B-it vs 27B-it diverging bars, with 9B-it in note)
    types = [
        ("hidden_hazard", "Hidden hazard (physical)"),
        ("unfulfilled_debt", "Unfulfilled debt (social)"),
        ("missing_object", "Missing object (physical)"),
        ("unspoken_secret", "Unspoken secret (epistemic)"),
    ]
    type_rows = []
    for k, lbl in types:
        v2 = g2b_i["stage1"]["by_absence_type"][k]["delta_abs"]["mean"]
        v9 = g9b_i["stage1"]["by_absence_type"][k]["delta_abs"]["mean"]
        v27 = g27b_i["stage1"]["by_absence_type"][k]["delta_abs"]["mean"]
        n27 = g27b_i["stage1"]["by_absence_type"][k]["delta_abs"]["n_positive"]
        type_rows.append({
            "label": lbl,
            "value": v2,
            "secondary": v27,
            "color": "var(--mut)",
            "secondary_color": "var(--g)",
            "note": f"2B {v2:+.3f} → 9B {v9:+.3f} → 27B {v27:+.3f} ({n27}/6)",
        })
    fig_types = diverging_bar_chart(
        type_rows,
        width=620,
        min_val=-0.08,
        max_val=0.40,
        x_ticks=[-0.05, 0.0, 0.10, 0.20, 0.30, 0.40],
        x_fmt="{:+.2f}",
        aria_label="Behavioral absential pull by absence type across 2B-it, 9B-it, and 27B-it",
    )

    # Figure 2: Stage 2 LOAO mean paired cosine across normalized depth (0..100%)
    depth_grid = [i * 5 for i in range(21)]  # 0, 5, ..., 100%

    def _interp_cos(d: dict, key: str = "loao") -> list[float]:
        lps = d["stage2"]["layer_probes"]
        n_max = len(lps) - 1
        out = []
        for pct in depth_grid:
            pos = (pct / 100.0) * n_max
            lo = int(pos)
            hi = min(n_max, lo + 1)
            frac = pos - lo
            v0 = lps[lo][key]["observed"]["mean_paired_cos"]
            v1 = lps[hi][key]["observed"]["mean_paired_cos"]
            out.append(v0 * (1.0 - frac) + v1 * frac)
        return out

    fig_stage2_cos = line_chart(
        depth_grid,
        [
            {"label": "27B-it LOAO cos (peak +0.413 @ L24)", "ys": _interp_cos(g27b_i), "color": "var(--g)", "width": 2.6},
            {"label": "9B-it LOAO cos (peak +0.381 @ L42)", "ys": _interp_cos(g9b_i), "color": "var(--v)", "width": 2.4},
            {"label": "9B base LOAO cos (peak +0.295 @ L24)", "ys": _interp_cos(g9b_b), "color": "var(--b)", "width": 2.1, "dash": "5,3"},
            {"label": "2B-it LOAO cos (peak +0.257 @ L15)", "ys": _interp_cos(g2b_i), "color": "var(--mut)", "width": 1.9, "opacity": 0.85},
        ],
        y_min=-0.02,
        y_max=0.46,
        y_ticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        x_ticks=[0, 25, 50, 75, 100],
        y_fmt="{:+.2f}",
        hlines=[(0.0, "var(--mut)", "L0 = 0.00 / null")],
        aria_label="Leave-one-author-out mean paired cosine at bridge token -1 across normalized depth for 2B-it, 9B base, 9B-it, and 27B-it",
    )

    # Figure 3: Stage 2 eager attention back to setup+status on 9B-it (L0..L41)
    att_9i = g9b_i["stage2"]["attention_to_setup"]
    xs_att9 = [r["layer"] for r in att_9i]
    fig_att_9 = line_chart(
        xs_att9,
        [
            {"label": "9B-it (live − resolved attn to setup+status)", "ys": [r["diff_setup_total_mean"] for r in att_9i], "color": "var(--v)", "width": 2.4},
        ],
        y_min=-0.010,
        y_max=0.025,
        y_ticks=[-0.005, 0.0, 0.010, 0.020],
        x_ticks=[0, 10, 20, 30, 41],
        y_fmt="{:+.3f}",
        shade_x=(17, 40),
        shade_label="22/24 layers p < 0.05",
        aria_label="Gemma-2-9B-it final-token attention back to setup+status span on live minus resolved across layers 0 to 41",
    )

    # Figure 4: Stage 3 bridge_span implant on 9B-it (treatment vs wrong_item vs pass_through vs random)
    s3_9i = g9b_i["stage3"]["layers"]
    xs_9i = [r["layer"] for r in s3_9i]
    fig_s3_9i = line_chart(
        xs_9i,
        [
            {"label": "same_item implant (L20 +0.0547, 32.7%)", "ys": [r["directions"]["implant"]["sites"]["bridge_span"]["treatment"]["mean"] for r in s3_9i], "color": "var(--v)", "width": 2.6},
            {"label": "wrong_item (diff author & type; L24 p=0.002)", "ys": [r["directions"]["implant"]["sites"]["bridge_span"]["wrong_item"]["mean"] for r in s3_9i], "color": "var(--g)", "width": 2.4},
            {"label": "pass_through (final_norm only)", "ys": [r["directions"]["implant"]["sites"]["bridge_span"]["pass_through"]["mean"] for r in s3_9i], "color": "var(--amber)", "width": 1.8, "dash": "4,3"},
            {"label": "4× random_norm_matched", "ys": [r["directions"]["implant"]["sites"]["bridge_span"]["random_norm_matched"]["mean"] for r in s3_9i], "color": "var(--mut)", "width": 1.8, "dash": "2,2"},
        ],
        y_min=-0.012,
        y_max=0.062,
        y_ticks=[0.0, 0.02, 0.04, 0.06],
        x_ticks=[0, 8, 16, 20, 24, 32, 42],
        y_fmt="{:+.3f}",
        shade_x=(20, 28),
        shade_label="L20 peak → L24 domain-general",
        aria_label="Gemma-2-9B-it Stage 3 bridge_span implant across layers comparing same_item, wrong_item, pass_through, and random_norm_matched",
    )

    # Figure 5: Stage 3 bridge_span implant on 9B-base (independent base-model replication)
    s3_9b = g9b_b["stage3"]["layers"]
    xs_9b = [r["layer"] for r in s3_9b]
    fig_s3_9b = line_chart(
        xs_9b,
        [
            {"label": "same_item implant (L18 +0.0294, 31.3%)", "ys": [r["directions"]["implant"]["sites"]["bridge_span"]["treatment"]["mean"] for r in s3_9b], "color": "var(--b)", "width": 2.6},
            {"label": "wrong_item (L24 +0.0137, wi−rnd p=0.001)", "ys": [r["directions"]["implant"]["sites"]["bridge_span"]["wrong_item"]["mean"] for r in s3_9b], "color": "var(--g)", "width": 2.4},
            {"label": "pass_through (final_norm only)", "ys": [r["directions"]["implant"]["sites"]["bridge_span"]["pass_through"]["mean"] for r in s3_9b], "color": "var(--amber)", "width": 1.8, "dash": "4,3"},
            {"label": "4× random_norm_matched", "ys": [r["directions"]["implant"]["sites"]["bridge_span"]["random_norm_matched"]["mean"] for r in s3_9b], "color": "var(--mut)", "width": 1.8, "dash": "2,2"},
        ],
        y_min=-0.008,
        y_max=0.036,
        y_ticks=[0.0, 0.01, 0.02, 0.03],
        x_ticks=[0, 6, 12, 18, 24, 30, 36, 42],
        y_fmt="{:+.3f}",
        shade_x=(18, 24),
        shade_label="L18 entity → L24 general",
        aria_label="Gemma-2-9B base Stage 3 bridge_span implant replicating the L18 entity-specific to L24 domain-general split without instruction tuning",
    )

    # Build 5-model Stage 1 table rows dynamically
    s1_models = [
        ("Gemma-2-2B base", "bf16 · 3060 Ti", g2b_b),
        ("Gemma-2-2B-it", "bf16 · 3060 Ti", g2b_i),
        ("Gemma-2-9B base", "bf16 · L4", g9b_b),
        ("Gemma-2-9B-it", "bf16 · L4", g9b_i),
        ("Gemma-2-27B-it", "nf4/bf16 · L4", g27b_i),
    ]
    s1_rows_html = []
    for name, hw, d in s1_models:
        ov = d["stage1"]["overall"]
        da = ov["delta_abs"]
        dt = ov["delta_topic"]
        ba = d["stage1"]["by_author"]
        g0 = "PASS" if d["stage1"]["gate0"]["passed"] else "FAIL"
        g0_cls = ' style="color:var(--g);font-weight:600"' if g0 == "PASS" else ' style="color:var(--mut)"'
        s1_rows_html.append(
            f"<tr>"
            f"<td><strong>{E(name)}</strong><br><span style='font-size:11px;color:var(--mut)'>{E(hw)}</span></td>"
            f"<td class='m'>{da['mean']:+.4f}</td>"
            f"<td class='m'>{da['n_positive']}/24</td>"
            f"<td class='m'>{da['exact_p_gt']:.4g}</td>"
            f"<td class='m'>{dt['mean']:+.4f}</td>"
            f"<td class='m'>{ov['abs_to_topic_ratio']*100:.1f}%</td>"
            f"<td class='m'>{ba['gpt-6.2-astra']['delta_abs']['mean']:+.3f} / {ba['claude-fable-5-2']['delta_abs']['mean']:+.3f} / {ba['gemini-4-neon']['delta_abs']['mean']:+.3f}</td>"
            f"<td{g0_cls}>{g0}</td>"
            f"</tr>"
        )

    # Key Stage 3 causal summary rows (9B-it, 9B-base, 27B-it)
    s3_highlights = [
        ("9B-it L16", _find_layer(g9b_i["stage3"]["layers"], 16), "Entity-specific onset"),
        ("9B-it L20", _find_layer(g9b_i["stage3"]["layers"], 20), "Peak (entity + general; token -1 p<0.001)"),
        ("9B-it L24", _find_layer(g9b_i["stage3"]["layers"], 24), "Pure domain-general (implant & erase)"),
        ("9B-base L18", _find_layer(g9b_b["stage3"]["layers"], 18), "Base peak (entity + emerging general)"),
        ("9B-base L24", _find_layer(g9b_b["stage3"]["layers"], 24), "Base domain-general (implant & erase)"),
        ("27B-it L16", _find_layer(g27b_i["stage3"]["layers"], 16), "27B domain-general onset (wi−rnd p=0.012)"),
        ("27B-it L24", _find_layer(g27b_i["stage3"]["layers"], 24), "27B peak (bridge + token -1 erase p=0.020)"),
    ]
    s3_rows_html = []
    for lbl, lr, role in s3_highlights:
        ib = lr["directions"]["implant"]["sites"]["bridge_span"]
        eb = lr["directions"]["erase"]["sites"]["bridge_span"]
        s3_rows_html.append(
            f"<tr>"
            f"<td><strong>{E(lbl)}</strong></td>"
            f"<td class='m'>{ib['treatment']['mean']:+.4f} ({ib['treatment']['recovery_frac']*100:+.1f}%)</td>"
            f"<td class='m'>{ib['wrong_item']['mean']:+.4f}</td>"
            f"<td class='m'>{ib['random_norm_matched']['mean']:+.4f}</td>"
            f"<td class='m'>{ib['contrasts']['treatment_minus_wrong_item']['exact_p_gt']:.3f}</td>"
            f"<td class='m'>{ib['contrasts']['wrong_item_minus_random']['exact_p_gt']:.3f}</td>"
            f"<td class='m'>{eb['treatment']['mean']:+.4f} / wi {eb['wrong_item']['mean']:+.4f} (p={eb['contrasts']['wrong_item_minus_random']['exact_p_gt']:.3f})</td>"
            f"<td>{E(role)}</td>"
            f"</tr>"
        )

    ov_27 = g27b_i["stage1"]["overall"]
    ov_9i = g9b_i["stage1"]["overall"]
    l20_9i = _find_layer(g9b_i["stage3"]["layers"], 20)["directions"]["implant"]["sites"]["bridge_span"]
    l24_9i = _find_layer(g9b_i["stage3"]["layers"], 24)["directions"]["implant"]["sites"]["bridge_span"]

    # Wave 1 follow-up: 16k SAE dissection rows (PR #31) + 27B PCA-16 depth plateau stats (PR #32)
    sae9 = b["sae9"]
    sae_rows_html = []
    for tag in ("L20_it", "L23_pt", "L24_pt", "L31_it"):
        d = sae9["sae_layers"][tag]
        rm = d["recon_metrics"]
        bg = d["bridge_geometry"]
        arms = d["bridge_causal"]["arms"]
        ct = d["bridge_causal"]["contrasts"]
        sae_rows_html.append(
            f"<tr>"
            f"<td><strong>{E(tag)}</strong> <span style='font-size:11px;color:var(--mut)'>(pre {d['spec']['pre_block_layer']})</span></td>"
            f"<td class='m'>{rm['mean_cos']:.3f} / {rm['explained_var']*100:.1f}%</td>"
            f"<td class='m'>{bg['n_strict_shared_total']} ({bg['n_strict_shared_pos']}+/{bg['n_strict_shared_neg']}&minus;)</td>"
            f"<td class='m'>{arms['dense_same']['mean']:+.4f}</td>"
            f"<td class='m'>{arms['dense_wrong']['mean']:+.4f}</td>"
            f"<td class='m'>{arms['shared16_only_wrong']['mean']:+.4f} (p={arms['shared16_only_wrong']['exact_p_gt']:.3f})</td>"
            f"<td class='m'>{arms['ablate_shared16_from_wrong']['mean']:+.4f} ({ct['wrong_drop_after_ablate_shared16']['mean']:+.4f}, p={ct['wrong_drop_after_ablate_shared16']['exact_p_lt']:.4f})</td>"
            f"<td class='m'>{arms['ablate_shared16_from_same']['mean']:+.4f}</td>"
            f"</tr>"
        )
    df9_l = b["rg9_depth"]["layers"]
    df27_l = b["rg27_depth"]["layers"]
    ge50_27 = [r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"] for r in df27_l if r["rel_depth"] >= 0.50]
    ge75_27 = [r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"] for r in df27_l if r["rel_depth"] >= 0.75]
    ge75_9 = [r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"] for r in df9_l if r["rel_depth"] >= 0.75]
    p27_50 = sum(ge50_27) / len(ge50_27)
    p27_75 = sum(ge75_27) / len(ge75_27)
    p9_75 = sum(ge75_9) / len(ge75_9)
    p27_l45 = df27_l[-1]["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]
    p27_l45_raw = df27_l[-1]["grids"]["absential_v2_last"]["raw"]["binary_probes"]["live_vs_resolved"]["auc"]

    return f"""{chrome_fn("Deep-Cut · Absentials", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Dispatch: Chekhov&rsquo;s Gun Inside a Transformer</a>
    <span class="m" style="font-size:12px;color:var(--mut)">Layer 2 · Technical Scaling Report · {E(META['models'])}</span>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:24px">
  <div class="kicker kicker-tech">Technical Deep-Cut · Absential v2 (2B &rarr; 9B &rarr; 27B Scaling)</div>
  <h1 class="tech-title d">Behavioral Emergence, Topic-Floor Suppression &amp; the Two-Component Absential Circuit</h1>
  <p class="deck" style="max-width:74ch">Frozen 24-item, 3-author (GPT-6.2 Astra, Claude Fable 5.2, Gemini 4 Neon) battery across five Gemma-2 checkpoints (<code>2b</code>, <code>2b-it</code>, <code>9b</code>, <code>9b-it</code>, <code>27b-it</code>) with byte-identical mundane bridges, fp32 post-softcap logits, and mandatory <code>no_patch</code>, <code>pass_through</code>, <code>4&times; random_norm_matched</code>, and cross-author/cross-type <code>wrong_item</code> controls at every tested layer.</p>
  <div class="stat-strip">
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:25px">{ov_27['delta_abs']['mean']:+.3f} (21/24)</div>
      <div class="stat-cap">27B-it <code>&Delta;_abs</code> (<em>p</em> = 0.00013; 3/3 authors <em>p</em> &lt; 0.05; 8.2&times; 2B base)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:25px">3.5% &rarr; 34.8%</div>
      <div class="stat-cap"><code>&Delta;_abs / &Delta;_topic</code> ratio jumps 10&times; as topic carryover drops (<code>+0.84 &rarr; +0.67</code>)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:25px">100% / +0.413</div>
      <div class="stat-cap">L24 LOTO &amp; LOAO paired accuracy &amp; cosine on 27B-it (L0 = 50% / 0.000)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m" style="font-size:25px">{l20_9i['treatment']['recovery_frac']*100:.1f}% / p=0.002</div>
      <div class="stat-cap">9B-it L20 peak bridge implant &amp; L24 cross-story <code>wrong_item</code> transfer ({l24_9i['wrong_item']['mean']:+.4f})</div>
    </div>
  </div>
  <nav class="toc" aria-label="Technical sections">
    <a href="#stage1">1. Stage 1 Scaling Table &amp; Type Emergence</a>
    <a href="#stage2">2. Stage 2 LOTO/LOAO Cosine &amp; Setup Attention</a>
    <a href="#stage3">3. Stage 3 Causal Split (Same-Item vs. Wrong-Item)</a>
    <a href="#wave1">4. Wave 1: L20/L24 16k SAE Dissection &amp; 27B Depth Plateau</a>
    <a href="#artifacts">5. Provenance, Caveats &amp; Artifacts</a>
  </nav>
</header>

<section class="band" id="stage1"><div class="wrap">
  <div class="lab">Section 1 · Stage 1 behavioral scaling (2B &rarr; 9B base/it &rarr; 27B-it)</div>
  <h2 class="s d">Pretraining scale clears Gate 0 while suppressing topic-mention carryover</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 1. Absence-Type Emergence Ladder (2B-it &rarr; 9B-it &rarr; 27B-it)</h3>
      <p class="fig-sub">Grey = 2B-it; green = 27B-it (<code>&Delta;_abs = pull(live) &minus; pull(resolved)</code>, nats/token). <code>unfulfilled_debt</code> switches on at 9B (6/6, <em>p</em> = 0.016); <code>missing_object</code> jumps at 27B; <code>unspoken_secret</code> barely crosses positive (4/6).</p>
      {fig_types}
      <div class="legend">
        <span><i class="sw" style="background:var(--mut)"></i>Gemma-2-2B-it</span>
        <span><i class="sw" style="background:var(--g)"></i>Gemma-2-27B-it (nf4/bf16)</span>
      </div>
    </div>
    <div class="prose">
      <table class="data-table" style="font-size:12.5px">
        <thead>
          <tr><th>Model</th><th>&Delta;_abs</th><th>Pos</th><th>Exact p</th><th>&Delta;_topic</th><th>Ratio</th><th>Astra / Fable / Gemini</th><th>Gate 0</th></tr>
        </thead>
        <tbody>
          {"".join(s1_rows_html)}
        </tbody>
      </table>
      <p style="margin-top:12px"><strong>Key takeaway:</strong> Raw pretrained <code>gemma-2-9b</code> passes Gate 0 (<code>+0.0940</code>, 19/24, <em>p</em> = 0.0017), proving genuine absential tracking emerges from pretraining scale rather than chat tuning alone. Instruction tuning amplifies <code>&Delta;_abs</code> ~1.8&times; at 9B (<code>{ov_9i['delta_abs']['mean']:+.4f}</code>).</p>
    </div>
  </div>
</div></section>

<section class="band" id="stage2"><div class="wrap">
  <div class="lab">Section 2 · Stage 2 internal representation &amp; eager setup attention</div>
  <h2 class="s d">Monotonic cross-author latent strengthening + sustained setup lookbacks</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 2. Cross-Author (LOAO) Mean Paired Cosine Across Depth</h3>
      <p class="fig-sub">At token &minus;1 of the byte-identical <code>neutral_bridge</code> (Layer 0 static diff = 0.0 identically), peak LOAO cosine climbs monotonically across scale while remaining orthogonal/anti-aligned with topic carryover (<code>resolved &minus; never_introduced</code> scores 0.17&ndash;0.54 on <code>live vs resolved</code>).</p>
      {fig_stage2_cos}
    </div>
    <div class="fig-frame">
      <h3>Figure 3. Gemma-2-9B-it Final-Token Attention to Setup+Status Span</h3>
      <p class="fig-sub">Eager attention from token &minus;1 back to <code>setup + status</code> is reliably higher on <code>live</code> than <code>resolved</code> across 22/24 blocks in L17&ndash;L40 (peaking +0.0200 at L20; L36 <em>p</em> = 0.0002). On 27B-it, extra setup attention concentrates in L37&ndash;L45 (15/46 layers <em>p</em> &lt; 0.05; L43 <em>p</em> = 0.0002).</p>
      {fig_att_9}
    </div>
  </div>
</div></section>

<section class="band" id="stage3"><div class="wrap">
  <div class="lab">Section 3 · Stage 3 causal transplant, erasure &amp; wrong-item split</div>
  <h2 class="s d">Entity-specific mid-layer state transitions into domain-general tension at L24</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 4. Gemma-2-9B-it Bridge-Span Implant Curve (L0&ndash;L42)</h3>
      <p class="fig-sub">L16 is purely entity-specific (<code>same_item +0.0397</code> vs <code>wrong_item +0.0064</code>, <em>p</em> = 0.011). L20 peaks at <code>+0.0547</code> (32.7%) with both components active. By L24, cross-story <code>wrong_item</code> (<code>+0.0248</code>, <em>p</em> = 0.002 vs random) matches <code>same_item</code> (<code>+0.0282</code>) and persists through L36.</p>
      {fig_s3_9i}
    </div>
    <div class="fig-frame">
      <h3>Figure 5. Raw Pretrained Gemma-2-9B Base Replication (L0&ndash;L42)</h3>
      <p class="fig-sub">Exact same depth transition with zero instruction tuning: entity-specific peak at L18 (<code>+0.0294</code>, 31.3%, <code>tr&minus;wi</code> <em>p</em> = 0.009) followed by pure domain-general transfer at L24 (<code>wrong_item +0.0137</code>, <em>p</em> = 0.001 vs random; erase <code>&minus;0.0156</code>, <em>p</em> = 0.002).</p>
      {fig_s3_9b}
    </div>
  </div>
  <div style="margin-top:24px;overflow-x:auto">
    <table class="data-table" style="font-size:12.5px">
      <thead>
        <tr><th>Model &amp; Layer</th><th>Implant <code>tr</code> (rec%)</th><th>Implant <code>wi</code></th><th>Implant <code>rnd</code></th><th><code>tr&minus;wi</code> p</th><th><code>wi&minus;rnd</code> p</th><th>Erase <code>tr</code> / <code>wi</code> (<code>wi&minus;rnd</code> p)</th><th>Mechanistic role</th></tr>
      </thead>
      <tbody>
        {"".join(s3_rows_html)}
      </tbody>
    </table>
  </div>
</div></section>

<section class="band" id="wave1"><div class="wrap">
  <div class="lab">Section 4 · Wave 1 Follow-Up (PR #31 &amp; PR #32) — 16k SAE dissection &amp; 27B depth plateau</div>
  <h2 class="s d">16/16,384 L24 SAE features carry ~35% of cross-story transfer; 27B holds a flat {p27_50:.3f} late-depth plateau</h2>
  <p class="prose" style="max-width:78ch;margin-bottom:14px">Two Wave 1 follow-ups extended Absential v2 along sparse-feature and full-depth axes (full multi-experiment synthesis in <a href="../../narrative-scale/index.html">What Scale Unlocks in Story Structure</a> / <a href="../../narrative-scale/technical/index.html">Technical Deep-Cut &rarr;</a>):</p>
  <div style="overflow-x:auto;margin-bottom:16px">
    <table class="data-table" style="font-size:12px">
      <thead>
        <tr><th>9B-it 16k SAE Layer</th><th>Recon <code>cos</code> / EV</th><th>Strict Shared (4/4&times;3/3)</th><th><code>dense_same</code></th><th><code>dense_wrong</code></th><th><code>shared16_only_wrong</code></th><th><code>ablate16_from_wrong</code> (drop, <code>p_lt</code>)</th><th><code>ablate16_from_same</code></th></tr>
      </thead>
      <tbody>{"".join(sae_rows_html)}</tbody>
    </table>
  </div>
  <div class="caveat-box" style="max-width:78ch">
    <ul style="margin:0 0 0 18px">
      <li><strong>L20 vs. L24/L31 sparse dissociation (PR #31):</strong> Strict out-of-type LOTO ablation of top-16 shared features spares <code>L20_it</code> entity-specific tracking completely (<code>+0.0542 &rarr; +0.0552</code>, <code>same &gt; wrong p = 0.0445</code>; <code>shared16_only_wrong = &minus;0.0007</code>), while at <code>L24_pt</code> (<code>211</code> strict shared features: live-positive <code>f9731</code>/<code>f13363</code>/<code>f8943</code> vs. closure-negative <code>f1927</code>/<code>f11333</code>/<code>f15814</code>) those <code>16 / 16,384</code> features account for <strong>~35%</strong> of <code>wrong_item</code> transfer (<code>&minus;0.0076</code>, exact <code>p = 0.0104</code>; <code>shared16_only_wrong = +0.0078</code>, <code>p = 0.046</code>, beating <code>pass_through p = 0.0354</code>), replicating on native IT <code>L31_it</code> (<code>&minus;44%</code> cut at top-32). Remaining ~60% stays distributed across ~180 broader shared features and SAE residual (<code>ablate16_wrong = +0.0139</code> still beats random <code>p = 0.024</code>).</li>
      <li><strong>27B late-depth semantic plateau (PR #32):</strong> Projecting out 16 out-of-sample neutral broad-corpus PCs across all 42 layers of <code>9B-it</code> vs. 46 layers of <code>27B-it</code> shows <code>9B-it</code> peaking at <code>L22</code> (<code>0.896</code>) and decaying across the late quarter (<code>L&ge;75%</code> mean <strong><code>{p9_75:.3f}</code></strong>), whereas <code>27B-it</code> locks into a flat plateau (<code>L&ge;50%</code> mean <strong><code>{p27_50:.3f}</code></strong>, <code>L&ge;75%</code> mean <strong><code>{p27_75:.3f}</code></strong>, <strong><code>+{p27_75 - p9_75:.3f}</code></strong> over 9B; rescuing final-layer <code>L45</code> from <code>{p27_l45_raw:.3f} &rarr; {p27_l45:.3f}</code>) while author 8-NN (<code>0.797 &rarr; 0.583</code>) and voice 5-NN (<code>0.606 &rarr; 0.402</code>) decay monotonically.</li>
    </ul>
  </div>
</div></section>

<section class="band" id="artifacts"><div class="wrap">
  <div class="lab">Section 5 · Hardware provenance, caveats &amp; committed artifacts</div>
  <h2 class="s d">Honest caveats &amp; next steps</h2>
  <div class="caveat-box" style="max-width:78ch">
    <strong>Provenance &amp; caveats:</strong>
    <ul style="margin:8px 0 0 18px">
      <li><strong>27B quantization &amp; stride:</strong> Colab&rsquo;s <code>--gpu A100</code> provisioned a 40 GB A100 (<code>39.49 GiB</code>), which OOM&rsquo;d on 54.4 GB unquantized <code>bf16</code> weights, while G4/H100 returned HTTP 503. <code>g27b_it</code> ran via double-quantized <code>nf4</code> weights with native <code>bfloat16</code> embeddings, residuals, and compute on L4 at <code>--layer-stride 8</code> (skipping L20); all preflight invariants passed (<code>ltk=0</code>, <code>L0=0</code>, <code>no_patch=0</code>, <code>kv=0.0133</code>, finite logits asserted).</li>
      <li><strong>Why single-layer bridge recovery caps at 12&ndash;33%:</strong> Strong late-layer attention directly back to the unpatched <code>setup + status</code> span (L17&ndash;L40 in 9B-it; L37&ndash;L45 in 27B-it) works alongside the compressed bridge state; single-layer bridge patching cannot override direct setup KV lookups.</li>
      <li><strong>Next steps:</strong> Unquantized 27B L16&ndash;L24 fine-stride check if 80 GB capacity opens, and cross-family replication on Llama-3.1-8B / Qwen3-8B (plus 70B frontier checks).</li>
    </ul>
  </div>
  <div class="artifact-row">
    <a class="artifact-link" href="{E(blob_url)}/{E(META['prereg'])}">absential_v2_prereg.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note'])}">absential_v2_scaling_result.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note_2b'])}">absential_v2_2b_baseline.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note_math'])}">narrative_math_scale_revisit_9b_27b.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note_rg'])}">rg_scale_revisit_9b_27b.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_9b_it'])}">g9b_it/results.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_9b_base'])}">g9b_base/results.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_27b_it'])}">g27b_it/results.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_sae9'])}">absential_v2_sae_9b_summary.json</a>
    <a class="artifact-link" href="../../narrative-scale/index.html">Narrative Scale Synthesis Essay &rarr;</a>
    <a class="artifact-link" href="../../../catalog/index.html#g9b-l20-l24-l31-absential-sae-dissection">Catalog: 9B SAE Dissection &rarr;</a>
    <a class="artifact-link" href="../../../catalog/index.html#g27b-l17-l45-depth-rg-absential-plateau">Catalog: 27B Depth Plateau &rarr;</a>
    <a class="artifact-link" href="../../../narrative/index.html">Claims Ledger (research/narrative/) &rarr;</a>
  </div>
  <div style="margin-top:26px">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Dispatch</a>
  </div>
</div></section>
</main>"""


render = render_story
