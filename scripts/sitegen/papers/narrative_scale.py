"""Two-layer finding module: What Scale Unlocks in Story Structure — and What Stays Broken (Narrative Math & RG Flow at 9B & 27B)."""
from __future__ import annotations

import html
import json
import pathlib

from ..svg import diverging_bar_chart, dot_ratio_chart, line_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "narrative-scale",
    "line": "narrative",
    "topic": "Narrative & Implicit States",
    "stage": "Confirmatory Essay",
    "kind": "essay",
    "kicker": "Narrative & Implicit States · Scale Synthesis (9B & 27B)",
    "title": "What Scale Unlocks in Story Structure — and What Stays Broken",
    "subtitle": "Scaling our small-model story algebra and coarse-graining tests from 1.5B up to 9B and 27B draws a sharp boundary: two-step role composition, late-reveal route planning, goal-relative roles, and a flat late-depth story plateau genuinely emerge — while clause-order inversion, louder default priors, and sparse-feature syntax collapse refuse to budge.",
    "plain_summary": "Across Gemma-2-9B, Gemma-2-27B, and Qwen3-8B, scaling draws a clean line between true capacity limits and structural habits. Two-step story-role shifts compose across unseen domains at 94–98% of ceiling on 9B and 80–86% on 27B; 27B flips late-reveal route choice to all gates passing (29/32 across all three orders, cutting late-reveal bias 17×); goal-relative story roles emerge at 9B (82%) and 27B (72%); and once generic grammar is removed, 27B locks unresolved plot threads into a flat 0.88 late-depth plateau (+0.17 over 9B). Yet three nulls survive an 18× scale jump: reversing clause order flips the final-period sign even more sharply at 27B (0%), default action habits grow faster (+70%) than goal sensitivity (+39%), and filtering sparse features by broad generality still collapses onto punctuation and formatting.",
    "highlight_num": "94–98% · 29/32 · 0.88",
    "highlight_caption": "two-step role composition, 27B late-reveal pass (17× lower bias), and 27B late-depth story plateau — alongside 3 persistent nulls",
    "status": "Wave 1 Complete · PR #31 (Narrative Math) & PR #32 (RG Flow Revisited)",
    "date": "2026-12-09",
    "models": "google/gemma-2-9b-it · google/gemma-2-27b-it (nf4/bf16) · Qwen/Qwen3-8B",
    "note_math": "research/narrative/notes/narrative_math_scale_revisit_9b_27b.md",
    "note_rg": "research/narrative/notes/rg_scale_revisit_9b_27b.md",
    "prereg_rg": "research/narrative/notes/rg_scale_revisit_prereg.md",
    "data": "research/narrative/results/scale_revisit_9b_27b/rotate_l9/g9b_it/rotate_scale_l9_summary.json",
    "data_rot27": "research/narrative/results/scale_revisit_9b_27b/rotate_l9/g27b_it/stage2_selector_l9_checkpoint.json",
    "data_sae9": "research/narrative/results/scale_revisit_9b_27b/absential_sae_9b/absential_v2_sae_9b_summary.json",
    "data_gr9": "research/narrative/results/scale_revisit_9b_27b/goal_reveal/g9b_it/goal_reveal_scale_summary.json",
    "data_gr27": "research/narrative/results/scale_revisit_9b_27b/goal_reveal/g27b_it/goal_reveal_scale_summary.json",
    "data_grq3": "research/narrative/results/scale_revisit_9b_27b/goal_reveal/qwen3_8b/goal_reveal_scale_summary.json",
    "data_rg9_sum": "research/narrative/results/rg_scale_revisit/g9b_it/summary.json",
    "data_rg9_depth": "research/narrative/results/rg_scale_revisit/g9b_it/depth_flow.json",
    "data_rg9_ablate": "research/narrative/results/rg_scale_revisit/g9b_it/causal_ablation.json",
    "data_rg27_sum": "research/narrative/results/rg_scale_revisit/g27b_it_nf4/summary.json",
    "data_rg27_depth": "research/narrative/results/rg_scale_revisit/g27b_it_nf4/depth_flow.json",
}


def _load(root: pathlib.Path) -> dict:
    return {
        "rot9": json.loads((root / META["data"]).read_text()),
        "rot27": json.loads((root / META["data_rot27"]).read_text()),
        "sae9": json.loads((root / META["data_sae9"]).read_text()),
        "gr9": json.loads((root / META["data_gr9"]).read_text()),
        "gr27": json.loads((root / META["data_gr27"]).read_text()),
        "grq3": json.loads((root / META["data_grq3"]).read_text()),
        "rg9_sum": json.loads((root / META["data_rg9_sum"]).read_text()),
        "rg9_depth": json.loads((root / META["data_rg9_depth"]).read_text()),
        "rg9_ablate": json.loads((root / META["data_rg9_ablate"]).read_text()),
        "rg27_sum": json.loads((root / META["data_rg27_sum"]).read_text()),
        "rg27_depth": json.loads((root / META["data_rg27_depth"]).read_text()),
    }


def _interp_by_rel_depth(points: list[tuple[float, float]], grid_pct: list[int]) -> list[float]:
    """Linearly interpolate `(rel_depth_0_to_1, value)` pairs onto a 0..100% grid."""
    pts = sorted(points, key=lambda kv: kv[0])
    out: list[float] = []
    for pct in grid_pct:
        x = pct / 100.0
        if x <= pts[0][0]:
            out.append(pts[0][1])
            continue
        if x >= pts[-1][0]:
            out.append(pts[-1][1])
            continue
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            if x0 <= x <= x1:
                frac = (x - x0) / max(x1 - x0, 1e-9)
                out.append(y0 * (1.0 - frac) + y1 * frac)
                break
    return out


# ------------------------------------------------------------------ Layer 1: General Audience
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    b = _load(root)
    rot9, rot27 = b["rot9"], b["rot27"]
    sae9 = b["sae9"]
    gr9, gr27, grq3 = b["gr9"], b["gr27"], b["grq3"]
    df9 = b["rg9_depth"]["layers"]
    df27 = b["rg27_depth"]["layers"]

    # Verified Law L9 % of empirical ceiling
    l9_9_16 = rot9["layer_curve"]["16"]["law_l9"]["means"]
    l9_9_pct = 100.0 * l9_9_16["cos_comp_direct"] / l9_9_16["cos_direct_split_ceiling"]
    l9_27_24 = rot27["layer_curve"]["24"]["law_l9"]["means"]
    l9_27_pct = 100.0 * l9_27_24["cos_comp_direct"] / l9_27_24["cos_direct_split_ceiling"]

    # Verified goal-relative & reveal-invariance accuracies
    gr9_goal = gr9["goal_relative"]["primary_mid_acc"] * 100.0
    gr27_goal = gr27["goal_relative"]["primary_mid_acc"] * 100.0
    grq3_goal = grq3["goal_relative"]["primary_mid_acc"] * 100.0
    gr9_rev = gr9["reveal_invariance"]["primary_mid_acc"] * 100.0
    gr27_rev = gr27["reveal_invariance"]["primary_mid_acc"] * 100.0

    # Verified late-reveal route choice counts
    lr9 = gr9["reveal_order_v1"]["formats"]
    lr27 = gr27["reveal_order_v1"]["formats"]
    lr9_strict = int(lr9["late_reveal"]["story_strict_of_32"])
    lr27_strict = int(lr27["late_reveal"]["story_strict_of_32"])
    lr9_q00 = int(lr9["near_adjacent"]["quadrants"]["00"]["passed"])
    lr27_q00 = int(lr27["near_adjacent"]["quadrants"]["00"]["passed"])
    lr9_off = abs(float(lr9["late_reveal"]["plan_a_offset_mean_nat"]))
    lr27_off = abs(float(lr27["late_reveal"]["plan_a_offset_mean_nat"]))
    bias_drop = round(lr9_off / max(lr27_off, 1e-9))

    # Verified V5 neutral-prior paradox numbers
    v5_9 = gr9["goal_reversal_v5"]
    v5_27 = gr27["goal_reversal_v5"]
    goal_growth_pct = round(((v5_27["mean_pair_delta_nat"] / v5_9["mean_pair_delta_nat"]) - 1.0) * 100.0)
    neut_growth_pct = round(((v5_27["neutral_mean_abs_margin"] / v5_9["neutral_mean_abs_margin"]) - 1.0) * 100.0)

    # Verified L24 sparse SAE drop
    l24_arms = sae9["sae_layers"]["L24_pt"]["bridge_causal"]["arms"]
    l24_drop_pct = round(
        (1.0 - l24_arms["ablate_shared16_from_wrong"]["mean"] / l24_arms["dense_wrong"]["mean"]) * 100.0
    )

    # Verified 9B vs 27B late-depth plateau means
    ge75_9 = [
        r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]
        for r in df9
        if r["rel_depth"] >= 0.75
    ]
    ge75_27 = [
        r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]
        for r in df27
        if r["rel_depth"] >= 0.75
    ]
    ge50_27 = [
        r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]
        for r in df27
        if r["rel_depth"] >= 0.50
    ]
    mean_ge75_9 = sum(ge75_9) / len(ge75_9)
    mean_ge75_27 = sum(ge75_27) / len(ge75_27)
    mean_ge50_27 = sum(ge50_27) / len(ge50_27)
    plateau_gap = mean_ge75_27 - mean_ge75_9

    # Editorial Visual 1: Emergence vs Honest Nulls bar comparison (plain English, 0..100%)
    fig_emerge_vs_null = simple_bar_comparison(
        [
            {
                "label": "EMERGED · Two-step story-role composition (9B / 27B)",
                "value": l9_9_pct,
                "value_label": f"{l9_9_pct:.0f}% (9B) · {l9_27_pct:.0f}% (27B)",
                "color": "var(--g)",
                "note": "Share of direct-jump accuracy achieved by chaining two hops on unseen domains",
            },
            {
                "label": "EMERGED · Late-reveal route choice (27B, all 3 orders)",
                "value": lr27["late_reveal"]["story_quartet_rate"] * 100.0,
                "value_label": f"{lr27['late_reveal']['story_quartets_of_32']}/32 (PASS)",
                "color": "var(--g)",
                "note": "Flips from 9B failure to every gate passing; late-reveal Plan-A bias drops 17×",
            },
            {
                "label": "EMERGED · Goal-relative story role tracking (1.5B → 9B / 27B)",
                "value": gr9_goal,
                "value_label": f"60% → {gr9_goal:.0f}% (9B) · {gr27_goal:.0f}% (27B)",
                "color": "var(--b)",
                "note": "Clears our 70% double-order transfer bar where the small 1.5B baseline failed",
            },
            {
                "label": "BROKEN · Forced-name goal reversal (27B strict flips)",
                "value": v5_27["story_strict_reversal_rate"] * 100.0,
                "value_label": f"{v5_27['story_strict_reversals']}/96 ({v5_27['story_strict_reversal_rate']*100:.0f}%)",
                "color": "var(--amber)",
                "note": f"Goal sensitivity climbs +{goal_growth_pct}%, but default no-goal habits grow +{neut_growth_pct}% faster",
            },
            {
                "label": "BROKEN · Clause-order invariance (1.5B → 9B → 27B)",
                "value": max(gr27_rev, 0.5),
                "value_label": f"0.5% → {gr9_rev:.1f}% → {gr27_rev:.1f}%",
                "color": "var(--accent)",
                "note": "Reversing two fact clauses flips the final-period sign completely at 27B",
            },
        ],
        max_val=105.0,
        aria_label="Comparison of story capabilities that emerged at 9B and 27B (two-step role composition at 98% and 80%, late-reveal route planning at 29/32, goal-relative transfer at 82% and 72%) versus stubborn nulls (forced-name goal reversals at 36% and clause-order invariance collapsing to 0.0% at 27B).",
    )

    # Editorial Visual 2: 9B -> 27B Late-Reveal Route Choice unlock (dot_ratio_chart)
    fig_late_reveal = dot_ratio_chart(
        [
            {
                "label": "Gemma-2-9B · Strict four-cell choices when key fact arrives late",
                "sublabel": "Fails overall gate — strong Plan-A default bias when the reveal comes last",
                "count": lr9_strict,
                "total": 32,
                "color": "var(--mut)",
                "right_text": f"{lr9_strict} of 32",
            },
            {
                "label": "Gemma-2-27B · Strict four-cell choices when key fact arrives late",
                "sublabel": f"+50% jump in strict accuracy; late-reveal Plan-A bias shrinks {bias_drop}×",
                "count": lr27_strict,
                "total": 32,
                "color": "var(--g)",
                "right_text": f"{lr27_strict} of 32",
            },
            {
                "label": "Gemma-2-9B · Toughest near-adjacent quadrant (00 pair)",
                "sublabel": "Stuck at a 50/50 coin flip (FAIL)",
                "count": lr9_q00,
                "total": 8,
                "color": "var(--accent)",
                "right_text": f"{lr9_q00} of 8",
            },
            {
                "label": "Gemma-2-27B · Toughest near-adjacent quadrant (00 pair)",
                "sublabel": "Clears the quadrant gate cleanly (7/8 in chronological & late reveal)",
                "count": lr27_q00,
                "total": 8,
                "color": "var(--b)",
                "right_text": f"{lr27_q00} of 8",
            },
        ],
        aria_label=f"Scaling from Gemma-2-9B to Gemma-2-27B lifts strict late-reveal route choices from {lr9_strict} of 32 to {lr27_strict} of 32 and lifts the toughest near-adjacent quadrant from {lr9_q00} of 8 to {lr27_q00} of 8, flipping the benchmark from fail to all gates passing.",
    )

    # Editorial Visual 3: 9B decay vs 27B late-depth semantic plateau (line_chart over 0..100% depth)
    depth_pct = [i * 5 for i in range(21)]
    pts_27_abs = [
        (r["rel_depth"], r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"])
        for r in df27
    ]
    pts_9_abs = [
        (r["rel_depth"], r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"])
        for r in df9
    ]
    pts_27_auth = [
        (r["rel_depth"], r["grids"]["absential_v2_last"]["content_pca16"]["axes"]["author"]["knn_purity"])
        for r in df27
    ]
    fig_plateau = line_chart(
        depth_pct,
        [
            {
                "label": f"27B · Unresolved plot thread (flat {mean_ge75_27:.2f} late plateau)",
                "ys": _interp_by_rel_depth(pts_27_abs, depth_pct),
                "color": "var(--g)",
                "width": 2.8,
            },
            {
                "label": f"9B · Unresolved plot thread (fades to {mean_ge75_9:.2f} late)",
                "ys": _interp_by_rel_depth(pts_9_abs, depth_pct),
                "color": "var(--v)",
                "width": 2.3,
            },
            {
                "label": "27B · Surface writer identity (peaks early, fades to 0.58)",
                "ys": _interp_by_rel_depth(pts_27_auth, depth_pct),
                "color": "var(--mut)",
                "width": 1.8,
                "dash": "5,3",
            },
        ],
        width=620,
        height=255,
        y_min=0.45,
        y_max=0.96,
        y_ticks=[0.50, 0.60, 0.70, 0.80, 0.90],
        x_ticks=[0, 25, 50, 75, 100],
        x_prefix="",
        y_fmt="{:.2f}",
        shade_x=(75, 100),
        shade_label=f"Late quarter: 27B +{plateau_gap:.2f} over 9B",
        hlines=[(0.50, "var(--hair)", "chance (0.50)")],
        aria_label=f"Grammar-cleaned separation of unresolved versus resolved plot threads across network depth from 0% to 100%. Gemma-2-9B peaks mid-network and fades to {mean_ge75_9:.2f} in the final quarter, while Gemma-2-27B locks into a flat {mean_ge75_27:.2f} plateau all the way to the output layer as surface writer identity fades away.",
    )

    return f"""{chrome_fn("Narrative Math at Scale", 2, active="stories")}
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
      <span>Plain-English lab note · Exact tables, kernel-algebra tautology catch &amp; 131k sparse audits in the appendix</span>
      <a href="technical/index.html">Go deeper: Technical Deep-Cut &rarr;</a>
    </div>
    <div class="grounding-note" style="margin-top:16px">
      <p><strong>Methods &amp; lineage:</strong> This synthesis combines two Wave 1 scale-up studies using open <strong>mechanistic interpretability</strong> tools &mdash; linear probing, activation patching, and Google DeepMind&rsquo;s <a href="https://huggingface.co/google/gemma-scope-9b-it-res" target="_blank" rel="noopener">Gemma Scope</a> sparse autoencoders (see <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Anthropic&rsquo;s Transformer Circuits Thread</a>, <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Neel Nanda&rsquo;s Glossary</a>, and our <a href="../../catalog/index.html">Model Circuit Catalog</a>).</p>
    </div>
  </div>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="prose">
      <p>When a small 1.5-billion-parameter language model fails a storytelling test, it is always tempting to guess that scale will fix everything: make the model ten or twenty times bigger, and surely clean narrative reasoning, smooth role algebra, and high-level story archetypes will pop right out. Sometimes that guess is right. Just as often, it is wrong.</p>

      <p>We took our earlier small-model story benchmarks &mdash; role rotations, delayed plot reveals, goal-relative obstacles, unresolved plot threads, and sparse-feature coarse-graining &mdash; and reran them cleanly across <strong>Gemma-2-9B</strong>, <strong>Gemma-2-27B</strong>, and cross-family <strong>Qwen3-8B</strong>. Instead of a blanket &ldquo;bigger is better&rdquo; story, scaling drew a razor-sharp line between <strong>four genuine emergences</strong> and <strong>three stubborn nulls</strong> that survived an 18&times; jump in model size.</p>
    </div>

    <figure class="editorial-fig" style="max-width:760px;margin-top:24px">
      <h3 class="editorial-fig-title">What emerged vs. what stayed broken (1.5B &rarr; 9B &rarr; 27B)</h3>
      <p class="editorial-fig-sub">Five matched narrative benchmarks tested across an 18&times; jump in model size.</p>
      {fig_emerge_vs_null}
      <figcaption>Scale separates genuine capacity limits (green &amp; blue) from structural model habits (amber &amp; red) across an 18&times; jump from 1.5B to 27B parameters.</figcaption>
    </figure>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="prose">
      <div class="lab">Part 1 · Genuine scale emergences</div>
      <h2 class="sec-head d">What genuinely emerged at 9B and 27B</h2>

    <p><strong>1. Story roles obey clean two-step algebra (and our unit tests caught a subtle math trap first).</strong> In a story with recurring roles &mdash; hero, obstacle, ally, mentor, betrayal, turning point &mdash; can a single linear map rotate one role&rsquo;s internal state into another? Even better: if you learn a map from Role A to Role B on one set of stories, and a map from Role B to Role C on a <em>different</em> set of stories, does chaining the two hops together match a direct A&rarr;C map learned on a <em>third</em> set of stories?</p>

    <p>Before touching a GPU, running our test harness on pure random noise caught a nasty mathematical hall of mirrors: when both hops are fit on the same small set of training stories, high-dimensional matrix algebra forces two hops to cancel onto the direct map automatically, scoring a bogus 94% match on pure noise! Splitting our 40 story domains into <strong>three strictly disjoint sets</strong> collapsed the noise score to 0.0% &mdash; and on real models, two-step composition held cleanly anyway: <strong>94&ndash;98%</strong> of the empirical ceiling on Gemma-2-9B and <strong>80&ndash;86%</strong> on Gemma-2-27B, beating wrong-hop and wrong-source controls by roughly fourfold. Injecting those two-step predictions back into the network also scaled generation lift <strong>5&times;</strong> over 1.5B &mdash; though honestly, about 70% of that generation boost is still a shared nudge toward the target role rather than pure source-specific precision.</p>

    <p><strong>2. Gemma-2-27B unlocks late-reveal route planning.</strong> Imagine a short two-step puzzle: a traveler can take Route A or Route B, one of the bridges is washed out, and the story either tells you the bridge status in chronological order, drops it right at the end as a <em>late reveal</em>, or places the clues right next to each other. At 9B, Gemma-2 failed our strict multi-order test: it stumbled on one near-adjacent quadrant (stuck at 4 of 8, pure coin-flip territory) and carried a heavy bias toward Plan A whenever the crucial fact arrived late.</p>

    <p>Scaling 3&times; to <strong>Gemma-2-27B</strong> flipped every single gate from fail to pass. Across all three disclosure orders &mdash; chronological, late reveal, and near-adjacent &mdash; 27B hit <strong>29 of 32</strong> matched quartets, lifted the failing near-adjacent quadrant from <strong>4 of 8 to 6 of 8</strong> (and 7 of 8 on the other two orders), raised strict four-cell late-reveal choices by <strong>50%</strong> (from <strong>16 of 32 to 24 of 32</strong>), and shrank 9B&rsquo;s Plan-A option bias by <strong>{bias_drop}&times;</strong>.</p>

    </div>

    <figure class="editorial-fig" style="max-width:760px;margin:24px 0 28px">
      <h3 class="editorial-fig-title">Late-reveal route planning: Gemma-2-9B vs. Gemma-2-27B</h3>
      <p class="editorial-fig-sub">Every dot represents one matched story quartet across all three disclosure orders.</p>
      {fig_late_reveal}
      <figcaption>Holding all 600 test items word-for-word identical, scaling from Gemma-2-9B to Gemma-2-27B clears every registered late-reveal route-choice gate and collapses late-reveal option bias {bias_drop}&times;.</figcaption>
    </figure>

    <div class="prose">

    <p><strong>3. Goal-relative story roles switch on at 9B and 27B.</strong> Does a model track whether a world event <em>helps</em> or <em>blocks</em> a character&rsquo;s fixed plan even when we scramble how the facts are phrased and ordered? At 1.5B, the probe hovered at a noisy 60% failure. At <strong>9B</strong> it jumped cleanly to <strong>{gr9_goal:.0f}%</strong>, held solidly at <strong>{gr27_goal:.0f}%</strong> on <strong>27B</strong>, and replicated at <strong>{grq3_goal:.0f}%</strong> on cross-family <strong>Qwen3-8B</strong> &mdash; clearing our pre-registered 70% double-order transfer bar on both scaled Gemma-2 models.</p>

    <p><strong>4. Sparse &ldquo;unfinished business&rdquo; switches at 9B &mdash; and a flat late-depth story plateau at 27B.</strong> In our companion essay <a href="../absentials/index.html">Chekhov&rsquo;s Gun Inside a Transformer</a>, we showed that Gemma-2-9B separates a story-specific reminder at layer 20 from a domain-general &ldquo;unfinished business&rdquo; tension state at layer 24. Opening 9B with 16,384-feature Gemma Scope sparse autoencoders confirmed that split: turning off just <strong>16 shared features</strong> (0.1% of the dictionary) left layer 20&rsquo;s story-specific memory completely untouched while cutting layer 24&rsquo;s cross-story transfer by <strong>{l24_drop_pct}%</strong> (and replicating at layer 31). And when we traced unresolved plot tension across every single layer of 9B versus 27B after removing generic grammar, a dramatic scale shift appeared:</p>

    </div>

    <figure class="editorial-fig" style="max-width:760px;margin-top:24px">
      <h3 class="editorial-fig-title">Unresolved plot tension across network depth (9B vs. 27B)</h3>
      <p class="editorial-fig-sub">Grammar-cleaned separation of live versus resolved plot threads from 0% to 100% depth.</p>
      {fig_plateau}
      <figcaption>Grammar-cleaned separation of unresolved versus resolved plot threads from layer 0% to 100%. Gemma-2-9B peaks mid-network and fades to {mean_ge75_9:.2f} in its final quarter; Gemma-2-27B locks into a flat {mean_ge75_27:.2f} plateau (+{plateau_gap:.2f}) all the way to the output while surface writer style fades away.</figcaption>
    </figure>
  </div>
</section>

<section class="band">
  <div class="wrap">
    <div class="prose">
      <div class="lab">Part 2 · Persistent nulls</div>
      <h2 class="sec-head d">What stayed stubbornly broken (three honest nulls)</h2>

    <p>Just as informative as what emerged is what refused to budge even at 27 billion parameters:</p>

    <ol>
      <li><strong>Clause-order sign inversion gets <em>sharper</em> with scale.</strong> If a story states two facts &mdash; one helpful, one harmful &mdash; and we simply swap which clause comes first without changing the story&rsquo;s meaning, the linear readout at the final period does not become invariant as models grow. Instead, it flips sign even more cleanly: from 0.5% at 1.5B, to 2.3% on Qwen3-8B, to 1.4% on Gemma-2-9B, down to an exact <strong>0.0%</strong> (complete sign inversion) on Gemma-2-27B &mdash; even while moving reveal <em>timing</em> with fixed clause order stays 100% invariant on every model.</li>
      <li><strong>The Neutral-Prior Paradox on forced-name goal reversals.</strong> Suppose we flip a character&rsquo;s goal in a short story and check whether the model flips its bare one-word action choice. Scaling from 9B to 27B actually makes the model&rsquo;s sensitivity to the goal flip <strong>{goal_growth_pct}% stronger</strong> (with <strong>87 of 96</strong> pairs shifting in the right direction!). Yet strict reversals actually <em>fell</em> from 39 of 96 to 35 of 96, and every model failed calibration. Why? Checking our no-goal neutral baseline exposed the paradox: scaling simultaneously amplified the model&rsquo;s unconditioned default habit by <strong>{neut_growth_pct}%</strong> (and Qwen3-8B&rsquo;s default habit was even louder). Bigger models listen harder to the goal, but have to shout over an even stronger default bias.</li>
      <li><strong>Coarse-graining sparse autoencoders still collapses onto punctuation and formatting at 27B.</strong> Earlier we tested whether filtering a sparse autoencoder dictionary to keep only the most broadly active features would reveal universal narrative archetypes &mdash; a neural version of renormalization-group flow in physics. Re-testing across both <strong>9B</strong> and <strong>27B</strong> (using 131,072-feature dictionaries with 99% reconstruction fidelity) confirmed our negative law: broadly active sparse features stay dominated by sentence-initial tokens, periods, and line breaks. Even after masking out syntax using 111 unrelated neutral passages, unresolved plot tension decays to chance and causal ablation at 9B is null; and the handful of broad discourse features that still correlate with social apologies explain under 1% of the apology margin and are actively dampened by later layers.</li>
    </ol>

    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="prose">
      <div class="lab">Takeaway &amp; honest limits</div>
      <h2 class="sec-head d">The bottom line: depth carries story geometry, not sparse generality</h2>
      <p>Put both studies side by side and a clear picture clicks into place. High-level story structure in large transformers does <em>not</em> live in a few ultra-broad sparse autoencoder features that fire on every paragraph. It lives in the <strong>layer-by-layer depth hierarchy</strong> &mdash; where 27B strips away surface writer style and locks latent plot tension into a flat plateau across the second half of the network, composes two-step role relations cleanly across unseen domains, and resolves late-arriving plot facts without falling back on Plan A. Meanwhile, surface ordering quirks and loud unconditioned priors remain baked into the architecture and grow right alongside capability.</p>

      <div class="caveat-box" style="margin-top:20px">
        <strong>Honest caveats &amp; open boundaries:</strong> Gemma-2-27B ran in 4-bit compressed weights with full-precision activations on cloud L4 GPUs (every preflight invariant passed, including an automatic catch of a 16-bit outlier overflow in 27B&rsquo;s sparse cache); 27B&rsquo;s slow Stage 3 generation-patching sweep logged layers 17 and 24 before hitting a 90-minute timeout on layer 31 (so only its complete JSON selector/composition curves are treated as full committed sweeps); and on 9B&rsquo;s layer 24 sparse dissection, 16 features carry ~{l24_drop_pct}% of cross-story transfer while the remaining ~60% stays distributed across ~180 broader shared features and autoencoder error.
      </div>
    </div>

    <div class="deepcut-footer" style="margin-top:28px">
      <div>
        <div class="lab" style="color:var(--b)">Layer 2 · Technical Deep-Cut</div>
        <div style="font-size:16px;font-weight:600;color:var(--ink);margin-top:4px">Inspect every table, p-value &amp; sparse audit</div>
        <div style="font-size:14px;color:var(--mut);margin-top:2px">Kernel-algebra tautology math, 131k fp32 SAE audits, and catalog anchors.</div>
      </div>
      <a class="deepcut-btn" href="technical/index.html">Open Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</section>

</main>"""


# ------------------------------------------------------------------ Layer 2: Technical Deep-Cut
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    b = _load(root)
    rot9, rot27 = b["rot9"], b["rot27"]
    sae9 = b["sae9"]
    gr9, gr27, grq3 = b["gr9"], b["gr27"], b["grq3"]
    rg9_sum, rg27_sum = b["rg9_sum"], b["rg27_sum"]
    df9, df27 = b["rg9_depth"]["layers"], b["rg27_depth"]["layers"]
    ca9 = b["rg9_ablate"]

    # 1. Law L9 composition curve across normalized depth (9B & 27B)
    depth_grid = [i * 5 for i in range(21)]

    def _rot_pts(rot: dict, n_max: int, field: str) -> list[tuple[float, float]]:
        return [
            (int(k) / n_max, float(v["law_l9"]["means"][field]))
            for k, v in sorted(rot["layer_curve"].items(), key=lambda kv: int(kv[0]))
        ]

    fig_l9_curve = line_chart(
        depth_grid,
        [
            {"label": "9B-it cos(comp, dir) (94–98% ceil)", "ys": _interp_by_rel_depth(_rot_pts(rot9, 42, "cos_comp_direct"), depth_grid), "color": "var(--v)", "width": 2.6},
            {"label": "9B-it split-fold ceiling", "ys": _interp_by_rel_depth(_rot_pts(rot9, 42, "cos_direct_split_ceiling"), depth_grid), "color": "var(--v)", "width": 1.6, "dash": "4,3", "opacity": 0.75},
            {"label": "27B-it cos(comp, dir) (80–86% ceil)", "ys": _interp_by_rel_depth(_rot_pts(rot27, 46, "cos_comp_direct"), depth_grid), "color": "var(--g)", "width": 2.6},
            {"label": "27B-it split-fold ceiling", "ys": _interp_by_rel_depth(_rot_pts(rot27, 46, "cos_direct_split_ceiling"), depth_grid), "color": "var(--g)", "width": 1.6, "dash": "4,3", "opacity": 0.75},
            {"label": "27B-it wrong_src null", "ys": _interp_by_rel_depth(_rot_pts(rot27, 46, "cos_wrong_src_direct"), depth_grid), "color": "var(--mut)", "width": 1.8, "dash": "2,2"},
        ],
        width=600,
        height=245,
        y_min=-0.02,
        y_max=0.38,
        y_ticks=[0.0, 0.1, 0.2, 0.3],
        x_ticks=[0, 25, 50, 75, 100],
        x_prefix="",
        y_fmt="{:+.2f}",
        hlines=[(0.0, "var(--hair)", "pure noise = -0.0002")],
        aria_label="Law L9 two-hop composition cosine versus empirical split-fold ceiling and wrong-source null across normalized depth for Gemma-2-9B-it and Gemma-2-27B-it.",
    )

    # Law L9 table rows (9B & 27B key layers)
    l9_rows = []
    for label, rot, layers in (
        ("9B-it", rot9, ["0", "16", "22", "24", "28"]),
        ("27B-it", rot27, ["0", "17", "24", "31"]),
    ):
        for ly in layers:
            row = rot["layer_curve"][ly]
            sel = row["selector"]["means"]
            lm = row["law_l9"]["means"]
            lc = row["law_l9"]["contrasts"]
            pct = 100.0 * lm["cos_comp_direct"] / max(lm["cos_direct_split_ceiling"], 1e-9)
            p_wh2 = lc["cos_comp_vs_wrong_hop2"]["p_gt"]
            p_wsrc = lc["cos_comp_vs_wrong_src"]["p_gt"]
            l9_rows.append(
                f"<tr>"
                f"<td><strong>{E(label)} L{E(ly)}</strong></td>"
                f"<td class='m'>{sel['rr_true']:.3f} / {sel['rr_wrong']:.3f} ({sel['paired_win']*100:.1f}%)</td>"
                f"<td class='m'><strong>{lm['cos_comp_direct']:+.3f}</strong></td>"
                f"<td class='m'>{lm['cos_direct_split_ceiling']:+.3f} ({pct:.1f}%)</td>"
                f"<td class='m'>{lm['cos_wrong_hop2_direct']:+.3f} / {lm['cos_wrong_src_direct']:+.3f}</td>"
                f"<td class='m'>{lm['cos_perm_direct']:+.3f} / {lm['cos_rev_direct']:+.3f}</td>"
                f"<td class='m'>{lm['rr_comp']:.3f} vs {lm['rr_wrong_hop2']:.3f}</td>"
                f"<td class='m'>{p_wh2:.5f} / {p_wsrc:.5f}</td>"
                f"</tr>"
            )

    # Engine patching rows (9B from JSON + 27B streamed-log disclosure)
    ep_rows = []
    for ly in ("16", "22", "28"):
        ep = rot9["engine_patching"][ly]
        m = ep["means"]
        cs = ep["contrasts_sum"]
        ep_rows.append(
            f"<tr>"
            f"<td><strong>9B-it L{E(ly)}</strong></td>"
            f"<td class='m'>{m['rel_extra_sum']:+.3f}</td>"
            f"<td class='m'><strong>{m['comp_norm_extra_sum']:+.3f}</strong></td>"
            f"<td class='m'>{m['wrong_nat_extra_sum']:+.3f} / {m['wrong_norm_extra_sum']:+.3f}</td>"
            f"<td class='m'>{m['rand_extra_sum']:+.3f} / {m['pt_rel_extra_sum']:+.3f}</td>"
            f"<td class='m'>{cs['rel_minus_rand']['mean']:+.3f} (p={cs['rel_minus_rand']['p_gt']:.4f})</td>"
            f"<td class='m'>{cs['rel_minus_wrong_nat']['mean']:+.3f} (p={cs['rel_minus_wrong_nat']['p_gt']:.3f}) / comp {cs['comp_norm_minus_wrong_norm']['mean']:+.3f} (p={cs['comp_norm_minus_wrong_norm']['p_gt']:.4f})</td>"
            f"<td class='m'>{m['role_only_rank_sum']:.3f} &rarr; {m['rel_rank_sum']:.3f}</td>"
            f"</tr>"
        )
    # 27B streamed log values (explicitly marked as streamed log prior to 5400s L31 timeout)
    ep_rows.append(
        "<tr><td><strong>27B-it L17*</strong></td><td class='m'>+0.246</td><td class='m'>+0.228</td>"
        "<td class='m'>+0.311 / +0.303</td><td class='m'>+0.049 / &minus;0.081</td>"
        "<td class='m'>+0.197 <em>(log)</em></td><td class='m'>&minus;0.065 / &minus;0.075 <em>(log)</em></td><td class='m'>&mdash;</td></tr>"
    )
    ep_rows.append(
        "<tr><td><strong>27B-it L24*</strong></td><td class='m'><strong>+0.673</strong></td><td class='m'><strong>+0.693</strong></td>"
        "<td class='m'>+0.546 / +0.550</td><td class='m'>&minus;0.236 / &minus;0.005</td>"
        "<td class='m'>+0.909 <em>(log)</em></td><td class='m'>+0.127 / +0.143 <em>(log)</em></td><td class='m'>&mdash;</td></tr>"
    )

    # 2. Neutral-Prior Paradox diverging/comparison chart (1C-3)
    v5_models = [
        ("Gemma-2-9B-it", gr9["goal_reversal_v5"]),
        ("Gemma-2-27B-it (nf4)", gr27["goal_reversal_v5"]),
        ("Qwen3-8B", grq3["goal_reversal_v5"]),
    ]
    fig_v5_paradox = diverging_bar_chart(
        [
            {
                "label": lbl,
                "value": d["mean_pair_delta_nat"],
                "secondary": d["neutral_mean_abs_margin"],
                "color": "var(--b)",
                "secondary_color": "var(--accent)",
                "note": f"Δ {d['mean_pair_delta_nat']:+.2f} vs |neut| {d['neutral_mean_abs_margin']:.2f} ({d['story_strict_reversals']}/96)",
            }
            for lbl, d in v5_models
        ],
        width=620,
        min_val=0.0,
        max_val=9.8,
        x_ticks=[0.0, 2.0, 4.0, 6.0, 8.0],
        x_fmt="{:.1f}",
        aria_label="Comparison of goal-reversal shift (blue) against unconditioned neutral action prior magnitude (red) across Gemma-2-9B-it, Gemma-2-27B-it, and Qwen3-8B.",
    )

    # 1C-1 & 1C-2 Probe table rows
    probe_rows = [
        "<tr><td>Qwen2.5-1.5B <em>(prior, L10&ndash;18)</em></td><td class='m'>0.0046</td><td class='m'>&mdash;</td>"
        "<td class='m'>1.000 / 0.000</td><td class='m'>0.600</td><td class='m'>&mdash;</td><td class='m'>0.104 <em>(FAIL)</em></td>"
        "<td class='m'>+0.275 (0.001)</td></tr>"
    ]
    for lbl, band, gd in (
        ("Qwen3-8B", "L13&ndash;23", grq3),
        ("Gemma-2-9B-it", "L15&ndash;27", gr9),
        ("Gemma-2-27B-it (nf4)", "L16&ndash;30", gr27),
    ):
        ri = gd["reveal_invariance"]
        gl = gd["goal_relative"]
        rdm = gl["rdm_double_order_mid"]
        p_perm = gl["permutation"]["p_ge_observed"]
        verdict = "PASS" if gl["primary_mid_acc"] >= 0.70 and p_perm < 0.05 else "borderline"
        probe_rows.append(
            f"<tr>"
            f"<td><strong>{E(lbl)}</strong> <span style='font-size:11px;color:var(--mut)'>({band})</span></td>"
            f"<td class='m'>{ri['primary_mid_acc']:.4f}</td>"
            f"<td class='m'>{ri['primary_mid_cos']:+.3f}</td>"
            f"<td class='m'>{ri['timing_or_fact_mid_acc']:.3f} / {ri['clause_or_cue_mid_acc']:.3f}</td>"
            f"<td class='m'><strong>{gl['primary_mid_acc']:.4f}</strong></td>"
            f"<td class='m'>{gl['primary_mid_cos']:+.3f}</td>"
            f"<td class='m'>{p_perm:.4f} ({verdict})</td>"
            f"<td class='m'>{rdm['pearson_r']:+.3f} (p={rdm['p_ge_observed']:.3f})</td>"
            f"</tr>"
        )

    # 1C-4 Late-reveal table rows
    lr_rows = [
        "<tr><td>Gemma-2-9B-it <em>(prior NDIF)</em></td><td style='color:var(--accent)'><strong>FAIL</strong></td>"
        "<td class='m'>28/32 (24, 5/8, &minus;0.095)</td><td class='m'>30/32 (16, 6/8, +0.849)</td>"
        "<td class='m'>28/32 (19, 4/8 FAIL, &minus;0.047)</td><td class='m'>27/32 (1/256)</td><td class='m'>0.0</td></tr>"
    ]
    for lbl, gd in (
        ("Gemma-2-9B-it (Colab L4)", gr9),
        ("Qwen3-8B (Colab L4)", grq3),
        ("Gemma-2-27B-it (nf4 L4)", gr27),
    ):
        rv = gd["reveal_order_v1"]
        fm = rv["formats"]
        ok = rv["registered_all_gates_pass"]
        st_html = "<td style='color:var(--g)'><strong>PASS</strong></td>" if ok else "<td style='color:var(--accent)'><strong>FAIL</strong></td>"

        def _fcell(f: dict) -> str:
            q00 = f["quadrants"]["00"]["passed"]
            return f"{f['story_quartets_of_32']}/32 ({f['story_strict_of_32']}, {q00}/8, {f['plan_a_offset_mean_nat']:+.3f})"

        lr_rows.append(
            f"<tr><td><strong>{E(lbl)}</strong></td>{st_html}"
            f"<td class='m'>{_fcell(fm['chronological'])}</td>"
            f"<td class='m'>{_fcell(fm['late_reveal'])}</td>"
            f"<td class='m'>{_fcell(fm['near_adjacent'])}</td>"
            f"<td class='m'>{rv['all_three_matched_of_32']}/32 (p={rv['all_three_exact_p']:.4g})</td>"
            f"<td class='m'>{rv['max_repeat_drift']:.1f}</td></tr>"
        )

    # 3. 1A Absential 16k SAE table rows
    sae_rows = []
    for tag in ("L20_it", "L23_pt", "L24_pt", "L31_it"):
        d = sae9["sae_layers"][tag]
        rm = d["recon_metrics"]
        bg = d["bridge_geometry"]
        arms = d["bridge_causal"]["arms"]
        ct = d["bridge_causal"]["contrasts"]
        sae_rows.append(
            f"<tr>"
            f"<td><strong>{E(tag)}</strong> <span style='font-size:11px;color:var(--mut)'>(pre {d['spec']['pre_block_layer']})</span></td>"
            f"<td class='m'>{rm['mean_cos']:.3f} / {rm['explained_var']*100:.1f}%</td>"
            f"<td class='m'>{bg['n_strict_shared_total']} ({bg['n_strict_shared_pos']}+/{bg['n_strict_shared_neg']}&minus;)</td>"
            f"<td class='m'>{arms['dense_same']['mean']:+.4f}</td>"
            f"<td class='m'>{arms['dense_wrong']['mean']:+.4f} (rnd {arms['rand_dense_mean']['mean']:+.4f})</td>"
            f"<td class='m'>{arms['shared16_only_wrong']['mean']:+.4f} (p={arms['shared16_only_wrong']['exact_p_gt']:.3f}, vs pt {ct['shared16_wrong_vs_pt']['exact_p_gt']:.3f})</td>"
            f"<td class='m'>{arms['ablate_shared16_from_wrong']['mean']:+.4f} ({ct['wrong_drop_after_ablate_shared16']['mean']:+.4f}, p={ct['wrong_drop_after_ablate_shared16']['exact_p_lt']:.4f})</td>"
            f"<td class='m'>{arms['ablate_shared16_from_same']['mean']:+.4f} ({ct['same_drop_after_ablate_shared16']['mean']:+.4f})</td>"
            f"</tr>"
        )

    # 4. RG Flow Technical depth chart (PCA-16 & raw on 9B vs 27B)
    pts_27_p16 = [(r["rel_depth"], r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]) for r in df27]
    pts_27_raw = [(r["rel_depth"], r["grids"]["absential_v2_last"]["raw"]["binary_probes"]["live_vs_resolved"]["auc"]) for r in df27]
    pts_9_p16 = [(r["rel_depth"], r["grids"]["absential_v2_last"]["content_pca16"]["binary_probes"]["live_vs_resolved"]["auc"]) for r in df9]
    pts_27_auth = [(r["rel_depth"], r["grids"]["absential_v2_last"]["content_pca16"]["axes"]["author"]["knn_purity"]) for r in df27]

    fig_rg_depth = line_chart(
        depth_grid,
        [
            {"label": "27B-it PCA-16 AUC (L≥50% 0.878 · L45 0.870)", "ys": _interp_by_rel_depth(pts_27_p16, depth_grid), "color": "var(--g)", "width": 2.6},
            {"label": "27B-it Raw AUC (L45 0.734 → rescued +0.136)", "ys": _interp_by_rel_depth(pts_27_raw, depth_grid), "color": "var(--b)", "width": 1.8, "dash": "4,3"},
            {"label": "9B-it PCA-16 AUC (peak 0.896 @ L22 → L≥75% 0.706)", "ys": _interp_by_rel_depth(pts_9_p16, depth_grid), "color": "var(--v)", "width": 2.3},
            {"label": "27B-it Author 8-NN (0.797 @ L11 → 0.583 @ L45)", "ys": _interp_by_rel_depth(pts_27_auth, depth_grid), "color": "var(--mut)", "width": 1.6, "dash": "2,2"},
        ],
        width=620,
        height=250,
        y_min=0.45,
        y_max=0.96,
        y_ticks=[0.5, 0.6, 0.7, 0.8, 0.9],
        x_ticks=[0, 25, 50, 75, 100],
        x_prefix="",
        y_fmt="{:.2f}",
        shade_x=(75, 100),
        shade_label="L≥75%: 27B 0.876 vs 9B 0.706 (+0.170)",
        aria_label="42-layer 9B-it versus 46-layer 27B-it residual-depth RG flow showing PCA-16 syntax-residualized Absential v2 LOAO AUC locking into a 0.878 plateau on 27B while 9B decays to 0.706 and author 8-NN purity decays monotonically.",
    )

    # RG 131k PT->IT SAE audit & causal ablation summary numbers
    r27_22 = rg27_sum["sae_overview"]["l22_131k"]["recon_audit"]
    r27_34 = rg27_sum["sae_overview"]["l34_131k"]["recon_audit"]
    wl20 = rg9_sum["width_ladder_nulls"]["l20_131k_to_l20_16k"]
    wl31 = rg9_sum["width_ladder_nulls"]["l31_131k_to_l31_16k"]
    ca_abs_rows = []
    for gk in ("g0.00", "g0.55", "g0.70"):
        c = ca9["absential_l20"]["conditions"][gk]
        ca_abs_rows.append(
            f"<tr><td><strong>Absential v2 L20 16k</strong> ({E(gk)})</td>"
            f"<td class='m'>{c['mean_last_tok_delta_norm']:.1f}</td>"
            f"<td class='m'>{c['treatment_shift_delta_abs']['mean']:+.4f} (p={c['treatment_shift_delta_abs']['p_two_sided']:.2f})</td>"
            f"<td class='m'>{c['pass_through_shift_delta_abs']['mean']:+.4f}</td>"
            f"<td class='m'>{c['random_mean_shift_delta_abs']['mean']:+.4f}</td>"
            f"<td class='m'>{c['treatment_minus_pass_through']['mean']:+.4f} (p={c['treatment_minus_pass_through']['p_two_sided']:.2f})</td>"
            f"<td class='m'>{c['treatment_minus_random_mean']['mean']:+.4f} (p={c['treatment_minus_random_mean']['p_two_sided']:.2f})</td></tr>"
        )
    ca_tos_rows = []
    for gk in ("g0.00", "g0.55", "g0.70"):
        c = ca9["taxonomy_l31"]["conditions"][gk]
        ca_tos_rows.append(
            f"<tr><td><strong>Taxonomy L31 16k</strong> ({E(gk)})</td>"
            f"<td class='m'>{c['mean_delta_norm']:.1f}</td>"
            f"<td class='m'>{c['pooled_5sorry_treatment']['mean']:+.4f} (p={c['pooled_5sorry_treatment']['p_two_sided']:.4f})</td>"
            f"<td class='m'><strong>{c['pooled_5sorry_pass_through']['mean']:+.4f}</strong></td>"
            f"<td class='m'>{c['pooled_5sorry_random_mean']['mean']:+.4f}</td>"
            f"<td class='m'>{c['pooled_5sorry_net_minus_pass_through']['mean']:+.4f} (p={c['pooled_5sorry_net_minus_pass_through']['p_two_sided']:.4f}, <em>attenuated</em>)</td>"
            f"<td class='m'>{c['pooled_5sorry_net_minus_random_mean']['mean']:+.4f} (p={c['pooled_5sorry_net_minus_random_mean']['p_two_sided']:.4f})</td></tr>"
        )

    return f"""{chrome_fn("Deep-Cut · Narrative Scale", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Essay: What Scale Unlocks in Story Structure</a>
    <span class="m" style="font-size:12px;color:var(--mut)">Layer 2 · Wave 1 Technical Synthesis · PR #31 &amp; PR #32</span>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:24px">
  <div class="kicker kicker-tech">Technical Deep-Cut · Narrative Math (PR #31) &amp; RG Flow Revisited (PR #32)</div>
  <h1 class="tech-title d">Law L9 Composition, Goal/Reveal Scaling, 16k SAE Dissection &amp; 27B Depth RG Flow</h1>
  <p class="deck" style="max-width:76ch">Full quantitative synthesis across <code>google/gemma-2-9b-it</code> (bf16), <code>google/gemma-2-27b-it</code> (nf4 weights / bf16 compute), and <code>Qwen/Qwen3-8B</code> (bf16, <code>enable_thinking=False</code>), with Gemma Scope <code>16k</code> &amp; <code>131k</code> JumpReLU SAEs, exact preflight invariants (<code>single_bos=True</code>, <code>L0=0.0</code>, <code>no_patch=0.0</code>, <code>fp32</code> post-softcap logits, <code>repeat_drift=0.0</code>), and strictly disjoint domain/author folds.</p>
  <div class="stat-strip">
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:24px">94&ndash;98% / 80&ndash;86%</div>
      <div class="stat-cap">Law L9 two-hop ceiling on 9B &amp; 27B (strict 3-way disjoint folds; noise <code>&minus;0.0002</code>, <em>p</em> = 0.00001)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:24px">29/32 · 17&times; drop</div>
      <div class="stat-cap">27B <code>late-reveal</code> flips to <code>all_gates=TRUE</code> (strict 16&rarr;24/32, offset <code>+0.834 &rarr; +0.049</code> nat)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m" style="font-size:24px">cos {r27_22['broad_cos_mean']:.3f} · +0.170</div>
      <div class="stat-cap">27B <code>131k</code> fp32 PT&rarr;IT SAE transfer &amp; PCA-16 late-depth plateau (<code>0.876</code> vs 9B <code>0.706</code>)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:24px">0.0000 / +70%</div>
      <div class="stat-cap">Persistent nulls: 27B clause inversion (<code>cos &minus;0.582</code>) &amp; V5 <code>|neutral|</code> growth outpacing <code>&Delta;_goal</code> (+39%)</div>
    </div>
  </div>
  <nav class="toc" aria-label="Technical sections">
    <a href="#law-l9">1. Tautology Catch &amp; Law L9 (1B)</a>
    <a href="#goal-reveal">2. Goal/Reveal Scaling &amp; Nulls (1C)</a>
    <a href="#sae-absential">3. Absential 16k SAE Dissection (1A)</a>
    <a href="#rg-flow">4. RG Flow Revisited (PR #32)</a>
    <a href="#artifacts">5. Catalog Anchors &amp; Artifacts</a>
  </nav>
</header>

<section class="band" id="law-l9"><div class="wrap">
  <div class="lab">Section 1 · Sub-Experiment 1B — Kernel-algebra tautology catch, Law L9 &amp; engine patching</div>
  <h2 class="s d">Strictly disjoint 3-way domain folds confirm Law L9 at 9B &amp; 27B</h2>
  <div class="caveat-box" style="max-width:78ch;margin-bottom:20px">
    <strong>Instrument Catch (Pure-Noise Unit Test):</strong> Before running GPU compute, testing <code>rotate_scale_l9.py</code> on pure Gaussian noise (<code>240 &times; 6 &times; 3584</code>) revealed that fitting <code>op12 = rotate(r1&rarr;r2)</code> and <code>op23 = rotate(r2&rarr;r3)</code> on the <em>same</em> <code>n = 234</code> training rows in dual/kernel form (<code>d &gt;&gt; n</code>) yields <code>Y2 @ S2^T (S2 S2^T + ridge I)^(-1) &approx; I_n</code> by kernel algebra alone &mdash; producing a spurious <code>cos(op23(op12(x)), op13(x)) = +0.944</code> on pure noise! Partitioning the 39 training domains per LODO fold into <strong>three strictly disjoint 13-domain folds <code>(F0, F1, F2)</code></strong> (role-centered independently per fold, fitting <code>op12</code> on <code>F0</code>, <code>op23</code> on <code>F1</code>, <code>op13</code> on <code>F2</code>) eliminates the tautology completely: pure Gaussian noise drops from <strong><code>+0.944 &rarr; &minus;0.0002</code></strong> (<code>rr_comp = 3.496</code>, chance <code>3.500</code>).
  </div>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 1. Law L9 Composition Cosine vs. Empirical Ceiling &amp; Nulls</h3>
      <p class="fig-sub">Strictly disjoint 3-way domain folds across 40 domains &times; 120 ordered distinct role triples on <code>holonic_v2_rotated.json</code>. Solid curves track <code>cos(op23(op12(x)), op13(x))</code>; dashed curves show empirical split-fold ceiling <code>cos(op13_F0, op13_F2)</code>.</p>
      {fig_l9_curve}
    </div>
    <div class="prose">
      <div class="table-wrap">
      <table style="font-size:12px">
        <thead>
          <tr><th>Model &amp; Layer</th><th>Sel <code>rr_t</code> / <code>rr_w</code> (win)</th><th>L9 <code>cos</code></th><th>Ceiling (% ceil)</th><th><code>wh2</code> / <code>wsrc</code></th><th><code>perm</code> / <code>rev</code></th><th><code>rr_comp</code> vs <code>wh2</code></th><th><code>p</code> vs <code>wh2</code> / <code>wsrc</code></th></tr>
        </thead>
        <tbody>{"".join(l9_rows)}</tbody>
      </table>
      </div>
      <p style="margin-top:10px;font-size:13.5px"><code>ridge=100</code> mid-layer sensitivity check holds identically (<code>9B L22</code> <code>sel_rr=1.553</code>, <code>L9_cos=+0.299</code>; <code>27B L24</code> <code>sel_rr=2.097</code>, <code>L9_cos=+0.263</code>). Exact <code>rr_mean = 3.500</code> at every layer.</p>
    </div>
  </div>
  <div style="margin-top:24px">
    <h3 class="d" style="font-size:21px;margin:0 0 8px">Stage 3 Engine Patching at Scale (12 held-out domains &times; 6 pairs, &lambda; = 0.5, exact batch-1)</h3>
    <p style="margin:0 0 12px;font-size:14px;color:var(--mut);max-width:78ch">Preflight caught bf16 batch-padding drift (<code>0.204</code> nats on 9B, <code>0.578</code> on 27B) and switched scoring to exact batch-1 (<code>no_patch=0.0</code>, <code>rank=3.500</code>). Two-hop composed L9 patches lift the generator 5&times; stronger than 1.5B (<code>+0.998</code> at 9B L28, <code>p = 0.0403</code> vs norm-matched wrong source), yet ~70% of generator gain stays shared across wrong-source inputs (<code>+0.666</code>) and rank does not beat <code>role_only</code>.</p>
    <div class="table-wrap">
    <table style="font-size:12px">
      <thead>
        <tr><th>Model &amp; Layer</th><th><code>relation</code></th><th><code>comp_l9_norm</code></th><th><code>wrong_nat</code> / <code>norm</code></th><th><code>rand</code> / <code>pt</code></th><th><code>rel &minus; rand</code> (p)</th><th><code>rel &minus; wn</code> / <code>comp &minus; wm</code> (p)</th><th><code>ro</code> &rarr; <code>rel</code> rank</th></tr>
      </thead>
      <tbody>{"".join(ep_rows)}</tbody>
    </table>
    </div>
    <p style="margin-top:8px;font-size:12px;color:var(--mut)">*27B-it Stage 3 rows come from the streamed Colab execution log prior to the 5400s session timeout during L31 (not re-run to respect the &le;12 CU budget cap); Stage 2 selector &amp; Law L9 JSON is committed in full.</p>
  </div>
</div></section>

<section class="band" id="goal-reveal"><div class="wrap">
  <div class="lab">Section 2 · Sub-Experiment 1C — Goal-relative emergence, 27B late-reveal pass &amp; honest nulls</div>
  <h2 class="s d">27B unlocks late-reveal route choice while sharpening clause-order inversion and neutral priors</h2>
  <div style="margin-bottom:22px">
    <h3 class="d" style="font-size:20px;margin:0 0 8px">2.1 Probe Benchmarks (1C-1 <code>reveal-order-invariance</code> &amp; 1C-2 <code>goal-relative</code>)</h3>
    <div class="table-wrap">
    <table style="font-size:12.5px">
      <thead>
        <tr><th>Model (Mid-Band)</th><th>1C-1 Primary</th><th>1C-1 <code>cos</code></th><th>1C-1 Timing / Clause</th><th>1C-2 Primary</th><th>1C-2 <code>cos</code></th><th>1C-2 <code>p_perm</code></th><th>1C-2 RDM <code>r</code> (p)</th></tr>
      </thead>
      <tbody>{"".join(probe_rows)}</tbody>
    </table>
    </div>
  </div>
  <div style="margin-bottom:22px">
    <h3 class="d" style="font-size:20px;margin:0 0 8px">2.2 <code>1C-4 late-reveal-route-choice</code> (600 cells: 192 controls + 384 stories + 24 repeats)</h3>
    <div class="table-wrap">
    <table style="font-size:12.5px">
      <thead>
        <tr><th>Model</th><th>All-Gates</th><th>Chronological (strict, q00, off)</th><th>Late Reveal (strict, q00, off)</th><th>Near-Adjacent (strict, q00, off)</th><th>All-3 Matched (p)</th><th>Drift</th></tr>
      </thead>
      <tbody>{"".join(lr_rows)}</tbody>
    </table>
    </div>
  </div>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 2. The Neutral-Prior Paradox on <code>1C-3 goal-reversal V5</code></h3>
      <p class="fig-sub">Blue = story goal-reversal shift <code>&Delta;_goal</code> (nats); red = unconditioned no-goal prior <code>|neutral|</code> (nats). Scaling 9B &rarr; 27B grows <code>&Delta;_goal</code> +39% (<code>+5.81 &rarr; +8.09</code>, 87/96 = 90.6% pairs right, <em>p</em> = 0.00024), yet <code>|neutral|</code> grows +70% (<code>3.99 &rarr; 6.79</code>), causing strict zero-crossing reversals to drop (<code>39/96 &rarr; 35/96</code>; Qwen3 <code>22/96</code> at <code>|neutral| = 8.97</code>).</p>
      {fig_v5_paradox}
      <div class="legend">
        <span><i class="sw" style="background:var(--b)"></i>Mean goal-reversal shift &Delta;_goal (nats)</span>
        <span><i class="sw" style="background:var(--accent)"></i>No-goal baseline prior |neutral| (nats)</span>
      </div>
    </div>
    <div class="prose">
      <h3 class="d" style="font-size:20px;margin:0 0 10px">Exact V5 Calibration &amp; Reversal Summary</h3>
      <ul>
        <li><strong>Gemma-2-9B-it:</strong> Calib <code>27/32</code> (FAIL: <code>greenhouse 5/8</code>, <code>aquarium 6/8</code>); <code>&Delta;_goal = +5.81</code> (<code>82/96</code> pairs +, <code>p = 0.00024</code>), <code>|neutral| = 3.99</code>, ratio <code>1.46</code>, strict reversals <code>39/96</code> (<code>13/24</code> domain&times;para vs <code>21/24</code> shortcut ceiling).</li>
        <li><strong>Gemma-2-27B-it (nf4):</strong> Calib <code>26/32</code> (FAIL: <code>greenhouse 5/8</code>, <code>aquarium 5/8</code>); <code>&Delta;_goal = +8.09</code> (<strong><code>87/96 = 90.6%</code></strong> pairs +, <code>12/12</code> domains, <code>p = 0.00024</code>), <code>|neutral| = 6.79</code>, ratio <code>1.19</code>, strict reversals <code>35/96</code> (<code>9/24</code>).</li>
        <li><strong>Qwen3-8B:</strong> Calib <code>25/32</code> (FAIL); <code>&Delta;_goal = +5.75</code> (<code>73/96</code>, <code>p = 0.00122</code>), <code>|neutral| = 8.97</code>, ratio <code>0.64</code>, strict reversals <code>22/96</code> (<code>3/24</code>).</li>
      </ul>
      <p>Across all three models, <code>&Delta;_goal / |neutral|</code> (<code>1.46 &rarr; 1.19 &rarr; 0.64</code>) tracks strict zero-crossing reversal rate monotonically, giving a clean mechanistic explanation for why bare forced-name V5 remains confounded despite strong underlying goal sensitivity.</p>
    </div>
  </div>
</div></section>

<section class="band" id="sae-absential"><div class="wrap">
  <div class="lab">Section 3 · Sub-Experiment 1A — Absential v2 16k Gemma Scope SAE dissection (9B-it)</div>
  <h2 class="s d">Top-16 LOTO shared features spare L20 entity tracking and carry 35% of L24 wrong-item transfer</h2>
  <p class="prose" style="max-width:78ch;margin-bottom:14px">Baseline Gate 0 replicated PR #27 exactly (<code>&Delta;_abs = +0.1675</code>, 20/24, exact <code>p = 0.000316</code>). Because <code>gemma-scope-9b-it-res</code> publishes 16k SAEs only at layers 9, 20, and 31, we audited <code>L20_it</code>, <code>L23_pt</code>, <code>L24_pt</code> (PT SAEs transfer cleanly to 9B-it at <code>cos 0.914&ndash;0.922</code>), and native IT <code>L31_it</code> using strictly out-of-type LOTO top-16/32 feature selection. Cross-linked with our companion <a href="../../absentials/technical/index.html">Absentials Technical Deep-Cut</a>.</p>
  <div class="table-wrap">
    <table style="font-size:12px">
      <thead>
        <tr><th>SAE Layer</th><th>Recon <code>cos</code> / EV</th><th>Strict Shared (4/4&times;3/3)</th><th><code>dense_same</code></th><th><code>dense_wrong</code> (rnd)</th><th><code>shared16_only_wrong</code></th><th><code>ablate16_from_wrong</code> (drop, <code>p_lt</code>)</th><th><code>ablate16_from_same</code></th></tr>
      </thead>
      <tbody>{"".join(sae_rows)}</tbody>
    </table>
  </div>
  <div class="caveat-box" style="max-width:78ch;margin-top:16px">
    <strong>Bipolar code &amp; honest ~60% residual caveat:</strong> Across every layer, the sparse <code>live &minus; resolved</code> delta is anti-aligned with topic carryover (<code>cos &minus;0.43</code> to <code>&minus;0.51</code>) and splits into live-unresolved features (<code>L24_pt</code>: <code>f9731</code>, <code>f13363</code>, <code>f8943</code>, <code>f11879</code>; <code>L31_it</code>: <code>f15277</code>, <code>f11137</code>) versus explicit-closure features (<code>L24_pt</code>: <code>f1927</code>, <code>f11333</code>, <code>f15814</code>, <code>f13023</code>; <code>L31_it</code>: <code>f6583</code>, <code>f6715</code>, <code>f10701</code>). At <code>L20_it</code>, <code>ablate16</code> spares <code>same_item</code> completely (<code>+0.0552</code>, <code>same &gt; wrong p = 0.0445</code>); at <code>L24_pt</code>, removing <code>16 / 16,384</code> features cuts <code>wrong_item</code> by <strong>&minus;35%</strong> (<code>p = 0.0104</code>; native <code>L31_it</code> top-32 cuts <strong>&minus;44%</strong>) — yet remaining <code>ablate16_wrong = +0.0139</code> still beats random (<code>p = 0.024</code>), showing ~60% of domain-general variance stays distributed across ~180 shared features and SAE error (<code>FVU = 0.404</code>).
  </div>
</div></section>

<section class="band" id="rg-flow"><div class="wrap">
  <div class="lab">Section 4 · Leg 3 (PR #32) — Renormalization-Group (RG) Flow Revisited at 9B &amp; 27B</div>
  <h2 class="s d">Law L7 holds for SAE coarse-graining (even at 131k / 27B), qualified by a 27B dense depth plateau</h2>
  <div class="pair">
    <div class="fig-frame">
      <h3>Figure 3. Full Residual-Depth Flow (9B 42L vs. 27B 46L)</h3>
      <p class="fig-sub">Projecting out top-16 neutral broad-corpus PCs (out-of-sample on 111 neutral passages; L0 diff = 0.0) reveals a sharp 9B &rarr; 27B scale transition: 27B locks <code>Absential v2</code> LOAO AUC into a flat plateau (<code>L&ge;50% 0.878</code>, <code>L&ge;75% 0.876</code>, <code>+0.170</code> over 9B&rsquo;s <code>0.706</code>; rescuing <code>L45</code> from <code>0.734 &rarr; 0.870</code>) while author 8-NN (<code>0.797 &rarr; 0.583</code>) and voice 5-NN (<code>0.606 &rarr; 0.402</code>) decay.</p>
      {fig_rg_depth}
    </div>
    <div class="prose">
      <h3 class="d" style="font-size:20px;margin:0 0 8px">131k <code>fp32</code> PT&rarr;IT SAE Transfer &amp; Width-Ladder Law L5</h3>
      <ul>
        <li><strong>27B <code>fp16</code> overflow catch &rarr; clean <code>fp32</code> transfer:</strong> Our pre-registered audit caught <code>recon_cos = NaN</code> when <code>float16</code> overflowed Gemma-2-27B&rsquo;s outlier channels (<code>&gt; 65,504</code>). Switching the token cache to <code>fp32</code> with <code>np.isfinite</code> assertions yielded clean <code>27B</code> PT&rarr;IT <code>131k</code> transfer: <strong><code>L22</code> <code>cos = {r27_22['broad_cos_mean']:.4f}</code>, <code>R&sup2; = {r27_22['broad_r2_mean']:.4f}</code></strong>; <strong><code>L34</code> <code>cos = {r27_34['broad_cos_mean']:.4f}</code>, <code>R&sup2; = {r27_34['broad_r2_mean']:.4f}</code></strong> (<code>0</code> NaN/Inf across all 7 JSON files).</li>
        <li><strong>Law L5 width-ladder replication (9B-it):</strong> <code>L20 131k &rarr; 16k</code> Null 1 merge <strong>{wl20['null1_observed']}/15</strong> (null {wl20['null1_mean']:.2f}, <code>p = {wl20['null1_p']:.2e}</code>; Null 2 <code>z = {wl20['null2_z']:.2f}</code>); <code>L31 131k &rarr; 16k</code> <strong>{wl31['null1_observed']}/15</strong> (null {wl31['null1_mean']:.2f}, <code>p = {wl31['null1_p']:.2e}</code>; Null 2 <code>z = {wl31['null2_z']:.2f}</code>).</li>
        <li><strong>Law L7 confirmed for SAE generality flow:</strong> At 27B <code>L22 131k</code>, 13&ndash;16/20 raw top fixed points (<code>g &ge; 0.70</code>) are out-of-sample syntax/position markers (<code>f73910</code>, <code>f5771</code>, <code>f116188</code>). After strict syntax masking, <code>Absential v2</code> decays to permutation noise by <code>g &ge; 0.40</code> at both 9B and 27B, and late-depth <code>Taxonomy</code> linear survival (<code>0.95 / 0.90</code> AUC) collapses to <code>0.36 / 0.58</code> once <code>g &ge; 0.90</code> discourse/turn-initiation features (<code>f10701</code>, <code>f8246</code>) are excluded.</li>
      </ul>
    </div>
  </div>
  <div style="margin-top:22px">
    <h3 class="d" style="font-size:20px;margin:0 0 8px">Causal Faithfulness of High-<code>g</code> Content Survivors (Gemma-2-9B-it, 3-fold LOAO top-8 ablation)</h3>
    <div class="table-wrap">
    <table style="font-size:12px">
      <thead>
        <tr><th>Task &amp; Generality Pool</th><th>Mean <code>||&Delta;||</code></th><th>Treatment Shift (p)</th><th>Pass-Through (<code>pt</code>)</th><th>Random (3&times;)</th><th>Net &minus; <code>pt</code> (p)</th><th>Net &minus; Random (p)</th></tr>
      </thead>
      <tbody>{"".join(ca_abs_rows + ca_tos_rows)}</tbody>
    </table>
    </div>
    <p style="margin-top:8px;font-size:13px;color:var(--mut)">Every <code>Absential v2</code> threshold is causally null (<code>p &ge; 0.28</code>). On <code>Taxonomy of Sorry L31</code>, high-<code>g</code> survivors move the 5-sorry margin by only <code>&minus;0.060</code> nats (&lt;1% of the <code>+8.74</code> false-accuse margin) — strictly <em>smaller</em> than offline direct <code>pass_through</code> (<code>&minus;0.095</code> nats, <code>net &minus; pt = +0.035</code>, <code>p = 0.0003</code>), proving downstream layers dampen rather than route apology behavior through high-<code>g</code> features.</p>
  </div>
</div></section>

<section class="band" id="artifacts"><div class="wrap">
  <div class="lab">Section 5 · Model Circuit Catalog anchors &amp; committed repository artifacts</div>
  <h2 class="s d">Direct links to catalog entries, primary notes &amp; raw JSON</h2>
  <div class="artifact-row">
    <a class="artifact-link" href="../../../catalog/index.html#g9b-l20-l24-l31-absential-sae-dissection">Catalog: 9B Absential SAE Dissection &rarr;</a>
    <a class="artifact-link" href="../../../catalog/index.html#g9b-l16-l28-rotate-law-l9-operator">Catalog: 9B Law L9 Operator &rarr;</a>
    <a class="artifact-link" href="../../../catalog/index.html#g27b-l17-l31-rotate-law-l9-and-late-reveal">Catalog: 27B Law L9 &amp; Late-Reveal Pass &rarr;</a>
    <a class="artifact-link" href="../../../catalog/index.html#g27b-l16-l30-reveal-clause-order-inversion">Catalog: 27B Clause-Order &amp; Prior Nulls &rarr;</a>
    <a class="artifact-link" href="../../../catalog/index.html#g9b-l20-l31-rg-sae-fixed-points-negative">Catalog: 9B Law L7 Negative &rarr;</a>
    <a class="artifact-link" href="../../../catalog/index.html#g27b-l17-l45-depth-rg-absential-plateau">Catalog: 27B Depth Plateau &rarr;</a>
  </div>
  <div class="artifact-row" style="margin-top:10px">
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note_math'])}">narrative_math_scale_revisit_9b_27b.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['note_rg'])}">rg_scale_revisit_9b_27b.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['prereg_rg'])}">rg_scale_revisit_prereg.md</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data'])}">g9b rotate_scale_l9_summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_rot27'])}">g27b stage2_selector_l9_checkpoint.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_sae9'])}">absential_v2_sae_9b_summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_gr27'])}">g27b goal_reveal_scale_summary.json</a>
    <a class="artifact-link" href="{E(blob_url)}/{E(META['data_rg27_depth'])}">g27b depth_flow.json</a>
    <a class="artifact-link" href="../../absentials/index.html">Companion: Chekhov&rsquo;s Gun (Absentials) &rarr;</a>
    <a class="artifact-link" href="../../../narrative/index.html">Claims Ledger (research/narrative/) &rarr;</a>
  </div>
  <div style="margin-top:26px">
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Essay</a>
  </div>
</div></section>
</main>"""


render = render_story
