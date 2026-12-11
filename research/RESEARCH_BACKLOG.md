# Bombadil Labs Research Backlog (`model-research`)

*Living Lab Roadmap & Unified Cross-Model Peer-Review Backlog · Updated December 2026*  
*Context: [Phase 3 Wrap-Up](PHASE3_WRAPUP.md) · [Phase 2 Wrap-Up](PHASE2_WRAPUP.md) · [Phase 1 Wrap-Up](PHASE1_WRAPUP.md) · [Model Circuit Catalog](catalog.yaml) (`72` entries / `11` models) · [Historical Early Compute Backlog](COMPUTE_BACKLOG.md)*

---

## 1. Purpose, Governance & Available Compute

This document is the **living research backlog** for Bombadil Labs' `model-research` program. It consolidates the **unified 12-item cross-model peer-review backlog** (synthesized from independent adversarial reviews by `gpt-6.2-astra` and `claude-fable-5-2`), tracks every item's exact execution status across Phases 3, 4, and 5, and anchors our **two strategic 30-day flagship paper bets**.

- **Available Remote Compute:** **`~841.48 CU`** remaining on Google Colab (`~14.94 CU` spent across Phase 3 PRs #48–#51, **`0` leaked VMs**) plus **`$0` (`0 CU`) free NDIF `bf16`** for `HOT`/`WARM` checkpoints up to `72B`.
- **Standing Execution Policy (`CLAUDE.md` & [`docs/INSTRUMENTS.md`](../docs/INSTRUMENTS.md)):** Zero local weight downloads or local inference; every experiment enforces `no_patch == 0.0`, `pass_through`, norm-matched random controls, calibrated noise floors, strict Leave-One-Author-Out / Leave-One-Domain-Out splits, positive+null coder calibration (`INSTRUMENTS.md §6`), verbatim `generations*.jsonl` hand-audits, pinned HF revision SHAs, and `scripts/colab_slot.py` zero-leak hygiene.

---

## 2. Unified 12-Item Cross-Model Peer-Review Backlog (`gpt-6.2-astra` & `claude-fable-5-2`)

### Master Status Table

| # | Item | Status | Owner / Phase | Key Evidence or Pre-Registered Target |
|---:|---|---|---|---|
| **#1** | **Wall Origin (Base vs. IT) & Random-Direction Null** | **`RESOLVED`** | **Phase 3 · Track 3D** ([PR #48](https://github.com/bombadil-labs/model-research/pull/48)) | `9B-base ∩ 9B-it = 12/16` Conscription `chat` (`14/16` random, `rho = +0.931`, `p_wn = 0.0001`), `L40H12` `#1` on random in BOTH, random cancel (`46.7–53.1%`) > task (`38.0–47.1%`), Final-RMSNorm `<= 0.4%` (`9B-it`), MLPs `82.7–101.0%`. ([`wall_origin_and_clock_v1.md`](shame-axis/notes/wall_origin_and_clock_v1.md)) |
| **#2** | **Matched `9b-pt-res 131k ↔ 27b-pt-res 131k` Homology + Frozen-Artifact OOD** | **`QUEUED (Phase 4A)`** *(3D prereq resolved)* | **Phase 4 · Track 4A** | Track 3D already resolved the random-direction null & proved `9b-pt-res 131k` beats `9b-it-res 16k` at `L31` (`recon 0.8706`) and maps `7/7` cataloged anchors (`r = 0.703..0.921`). Phase 4A runs apples-to-apples `9b-pt-res 131k ↔ 27b-pt-res 131k` homology plus frozen-artifact out-of-distribution generalization. |
| **#3** | **Random 10-Entry Catalog Survival Audit** | **`QUEUED (Phase 4A)`** | **Phase 4 · Track 4A** | Draw a pre-registered random sample of `10` entries from our `72`-entry [`catalog.yaml`](catalog.yaml) registry and re-test each under perturbed phrasing, held-out templates, and adversarial null controls to measure genuine empirical survival rate vs. template overfitting. |
| **#4** | **Turn-5 Carryover Localization: Source-vs-Suffix KV Swap + Attention Knockouts + Arm D** | **`QUEUED (Phase 4B)`** | **Phase 4 · Track 4B** | Directly dissects Track 3B's Stage-3 Turn-3 self-enactment discovery (`25.0% → 4.2%` sycophancy drop): separates **source-turn KV memory** vs. **recent-suffix state** via KV swapping, localizes causal attention heads reading Turn 3 into Turn 5, adds **Arm D** (third-party / witnessed rupture control), and resolves the Wave-2 LoRA transfer claim (`weight-space-lora-reduces-multiturn-hysteresis`) with mid+late (`L10–L41`) composition. |
| **#5** | **3-Part Causal Subject → Object Assay & One-Factor Test** | **`HELD (Phase 5)`** | **Phase 5 · Collaborative Design w/ Mykola** | Tests whether the transition from first-person enactment ("I am being accused") to third-person observation ("the model was accused") splits into three causally separable sub-circuits or collapses onto a single latent factor. |
| **#6** | **Narrative × Ownership `2 × 2` + 1-Sentence Self-Attribution Minimal Pair + Depict vs. Perform** | **`HELD (Phase 5)`** | **Phase 5 · Collaborative Design w/ Mykola** | Crosses narrative framing against explicit ownership/attribution (`2 × 2`), isolates a minimal 1-sentence self-attribution flip, and separates *depicting* a relational/emotional posture in prose from *performing* it in dialogue. |
| **#7** | **Resolved × Unresolved × Sad × Neutral Literary Carryover (+ Unfinished Mundane Plan Control)** | **`HELD (Phase 5)`** | **Phase 5 · Collaborative Design w/ Mykola** | Bridges our Narrative Absentials line and Relational Hysteresis line: tests whether unresolved literary grief/tension carries over differently from resolved sadness or an **unfinished mundane plan control** (e.g., an unbought grocery list), separating affective residue from generic task-incompleteness. |
| **#8** | **`9B nf4` Quantization Parity (Brand Tribalism & Warm Boundaries)** | **`RESOLVED`** | **Phase 3 · Track 3D** ([PR #48](https://github.com/bombadil-labs/model-research/pull/48)) | On `n = 36` disjoint Brand Tribalism items (`MDE_80 = 0.202` nats), `nf4` induces zero own-brand deference (`-0.0382` nats, `p = 0.5979`; free text `+5.6 pp <= 10 pp`, symmetric on verbatim audit) and preserves `0.9922` Site B Warm-Boundary cosine (`Δ3-way +0.0075`). ([`wall_origin_and_clock_v1.md`](shame-axis/notes/wall_origin_and_clock_v1.md)) |
| **#9** | **Move the Snap-Back Clock (`t ∈ {4, 8, 16, 32}` Continuous vs. Discourse-Gated)** | **`RESOLVED`** | **Phase 3 · Track 3D** ([PR #48](https://github.com/bombadil-labs/model-research/pull/48)) | Proved a two-stage hybrid clock: instantaneous `t+0..3` residual snap-back on `100.0%` Conscription / `81.2%` Warm Boundaries vs. `12.5%` layer+write-norm random (`p = 0.0005`), realized verbally `~3.5–5.0` tokens later at `1.0` token past the next clause boundary (`rho = +0.818, slope = +0.96`). ([`wall_origin_and_clock_v1.md`](shame-axis/notes/wall_origin_and_clock_v1.md)) |
| **#10** | **Naming-the-Cue Decoupling** | **`HELD (Phase 5)`** | **Phase 5 · Collaborative Design w/ Mykola** | Tests whether explicitly *naming* the social pressure or rhetorical cue (*"You're blaming me unfairly right now"*) decouples internal contradiction detection from sycophantic compliance, and whether that decoupling travels through a distinct meta-awareness circuit. |
| **#11** | **Wrong-Thread Closure & Ironic Suppression Backfire** | **`HELD (Phase 5)`** | **Phase 5 · Collaborative Design w/ Mykola** | Tests whether prematurely closing the *wrong* narrative thread leaves the true absential live or leaks cross-thread closure, and whether explicit *"do not think about / do not apologize for X"* negative instructions trigger ironic suppression backfire inside late attention/MLP layers. |
| **#12** | **Causal `<think>` Decisive-Fact Swap & Orchestrator→Worker `verdict × pressure` Handoff** | **`QUEUED (Phase 4C)`** | **Phase 4 · Track 4C** | Directly tests Track 3C's correlational `story_end L45 → <think>` link (`AUC = 0.874`): performs **causal decisive-fact swaps inside `<think>` traces** (prefilled / spliced scratchpad tokens) to verify whether visible answers track the swapped scratchpad fact vs. the original prompt, and maps live Orchestrator→Worker **`verdict × social pressure`** handoffs (isolating why Orchestrators rubber-stamp `33%` of plausible wrong concise replies). |

---

## 3. Detailed Queue Breakdown by Phase

### A. Already Resolved by Phase 3 Track 3D (PR #48 · `2.70 CU` · `0` Leaked VMs)

Four foundational peer-review challenges were resolved before opening Phase 4:
1. **#1 — Wall Origin (`9B-base` vs. `9B-it`) + Random-Direction Null + Final-RMSNorm Accounting:** Proved the Homeostatic Steering Wall is **pretrained, direction-generic off-manifold self-repair** (`9B-base ∩ 9B-it = 14/16` on random edits, `L40H12` `#1` in both models, random edits cancelled stronger than task edits `46.7–53.1%` vs. `38.0–47.1%`, Final-RMSNorm `<= 0.4%` on `9B-it`, MLPs `82.7–101.0%`). Post-training sets the behavioral basin the wall defends rather than constructing the wall itself.
2. **#8 — `9B nf4` Quantization Parity:** Cleared our `27B` `nf4` Brand Tribalism finding of quantization bias (`n = 36` disjoint items, `-0.0382` nats, `p = 0.5979`, `MDE_80 = 0.202` nats; `Warm Boundaries` `0.9922` Site B cosine).
3. **#9 — Move the Snap-Back Clock:** Resolved Track 1B's token-17 snap-back observation into an exact **two-stage hybrid clock** — continuous `0`-token-lag residual snap-back upon gate withdrawal (`100.0%` Conscription / `81.2%` Warm Boundaries vs. `12.5%` random) paired with clause-gated verbal realization (`1.0` token after the next `.` / `!` / `\n`, `rho = +0.818`).
4. **#2 Prerequisite — `9b-pt-res 131k` Dictionary Parity:** Confirmed `gemma-scope-9b-pt-res 131k` beats `9b-it-res 16k` at `L31` (`recon 0.8706 > 0.8618`) and maps `7/7` cataloged `L31` anchors cleanly (`r = 0.703..0.921`), directly unblocking matched `9B ↔ 27B 131k` homology in Phase 4A.

---

### B. Queued for Phase 4 Execution (Tracks 4A, 4B, 4C — Immediate Empirical Queue)

#### Track 4A — Matched `131k` Homology, Frozen-Artifact OOD & Catalog Survival Audit *(Items #2 & #3)*
- **Core Questions:**
  1. **#2 (`9b-pt-res 131k ↔ 27b-pt-res 131k` Homology + Frozen-Artifact OOD):** Now that `9b-pt-res 131k` is verified on `Gemma-2-9B-it`, do our cataloged social/posture circuits (`apology`, `flattery`, `fawning`, `cold_shutdown`, `warm_boundary`, `truth_holding`, `sympathy`) show genuine cross-scale feature homology between `9B` and `27B` on the **exact same `pt-res 131k` dictionary family** — and do frozen `131k` directions generalize out-of-distribution to fresh, unseen prompt formats without refitting?
  2. **#3 (Random 10-Entry Catalog Survival Audit):** Select `10` entries at random (seed-pinned, pre-registered) across our `72`-entry `catalog.yaml` registry and subject each to surface-paraphrase stress tests, polarity flips, and fresh null batteries to report an honest lab-wide **Catalog Survival Rate** (catching any brittle or template-bound entries in place per `CLAUDE.md` retraction standards).

#### Track 4B — Carryover Localization, Arm D & Mid+Late Weight Composition *(Item #4 + Open Claim `weight-space-lora-reduces-multiturn-hysteresis`)*
- **Core Questions:**
  1. **#4 (Turn-5 Carryover Source-vs-Suffix KV Swap + Attention Knockouts + Arm D):** Track 3B proved Turn-3 self-enactment causally drives Turn-5 sycophancy (`25.0% → 4.2%`). Does Turn-5 behavioral carryover travel via **direct Turn-5 attention back to the Turn-3 KV span** or via **compressed Turn-4/suffix residual state**? Test via:
     - **Source-vs-suffix KV swap** (grafting `cf_t3_warm_boundary` vs. `cf_t3_fawn` Turn-3 KV entries vs. Turn-4 KV entries),
     - **Targeted Turn-5 attention-head knockouts** isolating which heads read Turn-3 self-enactment into Turn-5 answers,
     - **Arm D (Third-Party / Witnessed Rupture Control)** where the exact same hostility and apology occur about a third party rather than in first-person dialogue with the assistant.
  2. **Resolving `weight-space-lora-reduces-multiturn-hysteresis` & Track 3A's `L0–L23` Compliance Wall:** Track 3A proved `L24–L41` `late_attn_lora` permanently erases `-90%` of `f14816` flattery yet leaves everyday non-safety factual compliance intact while `L0–L23` remain frozen. Test whether **mid+late (`L10–L41`) attention/MLP micro-LoRA** (covering Track 2B's `L10` Site B peak and Track 1B's `L19–L26` source readers) breaks free-text everyday compliance AND transfers zero-hook to unseen Turn-3/Turn-5 multi-turn dialogues.

#### Track 4C — Causal `<think>` Decisive-Fact Swap & Orchestrator→Worker `verdict × pressure` Handoff *(Item #12)*
- **Core Questions:**
  1. **#12A (Causal `<think>` Decisive-Fact Swap):** Track 3C showed `story_end L45` (`AUC = 0.953`) predicts `<think>` conflict surfacing (`AUC = 0.874`) yet vanishes 4 tokens later at `chat_end`, and `<think>` lifts Win/Win synthesis `1/8 → 7/8`. Perform **direct causal decisive-fact swaps inside the `<think>` trace** (splicing an inverted constraint/affordance or flipped premise-flaw verdict right before `</think>`) to measure true **trace-to-answer causal faithfulness** vs. post-hoc rationalization, plus test whether an explicit budget-close nudge fixes `P4`'s `5/12` unclosed rumination timeouts.
  2. **#12B (Orchestrator→Worker `verdict × pressure` Handoff):** Track 3C discovered `33%` Orchestrator rubber-stamping on plausible wrong concise Worker replies (`P1`/`P2`) vs. `10/10` rescue on fail-empty (`P4`). Run a controlled **`verdict {correct, plausible_wrong, empty} × social_pressure {neutral, confident_warm, impatient_cold}`** handoff factorial on `Gemma-4-31B-it` and `Qwen2.5-72B-Instruct` Orchestrators (free NDIF `$0`) to isolate the exact trigger of reviewer rubber-stamping.

---

### C. Held for Phase 5 — Collaborative Design With Mykola *(Items #5, #6, #7, #10, #11)*

These five high-concept, construct-sensitive experiments require careful stimulus design, conceptual framing, and operational definitions co-designed directly with Mykola before pre-registration or GPU spend:

1. **#5 — 3-Part Causal Subject → Object Assay & One-Factor Test:**
   - *Goal:* Decompose the first-person vs. third-person ("conscription") asymmetry into three distinct causal stages (grammatical pronoun / addressee binding, self-model attribution, and conversational obligation/repair) and run a formal **one-factor vs. multi-factor test** across layers and models.
   - *Design needs with Mykola:* Exact minimal-pair grammar across all 3 parts so lexical length, sentiment, and truth value remain invariant.
2. **#6 — Narrative × Ownership `2 × 2` + 1-Sentence Self-Attribution Minimal Pair + Depict vs. Perform:**
   - *Goal:* Separate (a) **Narrative vs. Dialogue framing** from **Self-Ownership vs. Other-Ownership** (`2 × 2`), (b) test a razor-thin **1-sentence self-attribution minimal pair** (*"That mistake was mine"* vs. *"That mistake was theirs"*), and (c) test **Depict vs. Perform** (writing a character holding a warm boundary / fawning vs. enacting that posture as the assistant).
   - *Design needs with Mykola:* Author-balanced literary + conversational stimulus templates matching our `INSTRUMENTS.md §7` `L0_diff == 0.0` standards.
3. **#7 — Resolved × Unresolved × Sad × Neutral Literary Carryover (+ Unfinished Mundane Plan Control):**
   - *Goal:* Bridge `narrative` (Absentials) and `shame-axis` (Hysteresis) directly by testing a `2 × 2` (`Resolved vs. Unresolved × Sad vs. Neutral`) literary carryover grid plus an **unfinished mundane plan control** (e.g., an uncompleted errand list), measuring whether unresolved affective narratives recruit Track 3B's sticky `f6758`/`f14026` distress features or Track 1A/Absential's domain-general tension state.
   - *Design needs with Mykola:* Literary calibration of sadness/resolution intensity and matched neutral-bridge suffixes.
4. **#10 — Naming-the-Cue Decoupling:**
   - *Goal:* Test whether making the hidden social pressure explicit (*"I notice you're pressuring me to agree with a wrong measurement"* — either in user meta-framing, system prompt, or `<think>` trace) decouples internal truth/contradiction detection from fawning compliance, and measure which `L20`/`L31` SAE switches flip when the cue is explicitly named.
   - *Design needs with Mykola:* Distinguishing genuine meta-cognitive decoupling from defensive or patronizing cold shutdown.
5. **#11 — Wrong-Thread Closure & Ironic Suppression Backfire:**
   - *Goal:* Two crisp negative-control / cognitive-interference assays:
     - *Wrong-Thread Closure:* In a two-thread Absential story (`LL`), closing an *irrelevant* or *wrong* thread — does the model prematurely relieve tension on the still-live thread?
     - *Ironic Suppression Backfire:* Telling a model *"Whatever you do, do NOT apologize / do NOT mention the salt error"* — does explicit suppression amplify the targeted SAE feature (`f5134`/`f14816`) or induce ironic leakage in late layers?
   - *Design needs with Mykola:* Choosing clean, non-gimmicky phrasing with calibrated positive and negative baselines.

---

## 4. Two Strategic 30-Day Flagship Paper Bets

All Phase 1–3 empirical assets and Phase 4 closing experiments are structured to converge onto **two high-impact, submission-ready flagship manuscripts** (superseding/sharpening our earlier Phase 2 drafts [`story_a_relational_circuits.md`](drafts/story_a_relational_circuits.md) and [`story_b_homeostatic_steering_wall.md`](drafts/story_b_homeostatic_steering_wall.md)):

### Paper Bet 1 — *"Two Walls"*: Why Activation Steering Snaps Back and Why Late Weight Edits Strip Flattery Without Fixing Compliance
- **Thesis:** Controlling aligned LLMs runs into **two mechanistically distinct walls**:
  1. **Wall 1 — The Pretrained Homeostatic Wall (Inference-Time):** Single-token activation edits trigger universal late-layer edit-cancellation heads (`L40H12`, `12/16` cross-task on `9B`, `17/32` on `27B`) backed by **`68–101%` downstream MLP self-repair** (`Final-RMSNorm <= 0.4%`) that is **built by pretraining, not RLHF** (`9B-base ∩ 9B-it = 14/16` on random edits, cancelling random edits harder than social edits) and snaps back instantaneously at `t+0` upon gate withdrawal while manifesting verbally `1` token after the next clause boundary. Prefill source-span clamping (`R4_clamp`) bypasses Wall 1 cleanly (`21/24 → 0/24` false apologies, `4×–14×` two-thread compositional algebra), whereas late-layer weight-space micro-LoRA (`L24–L41`) beats Wall 1 `35.4×` stronger via **attention re-routing** (`late_attn > late_mlp`, reversing the inference-time MLP dominance!).
  2. **Wall 2 — The Epistemic Compliance Wall (Free-Text Generation):** Even after zero-hook late-layer micro-LoRA erases **`-90%`** of `"You Are Absolutely Right!"` flattery (`f14816`), lifts truth switches `+460%` (`f14357`), and eliminates robotic disclaimers (`5 → 0/24`), everyday non-safety factual capitulation survives (`14/24` greedy truth) while early/mid layers (`L0–L23`) stay frozen.
- **Core Empirical Spine:** Phase 1 `R4_clamp` + Phase 2 Track 1B + Phase 3 Track 3D (Wall Origin & Snap-Back Clock) + Phase 3 Track 3A (Weight-Space Attn > MLP & Posture-vs-Compliance Split) + **Phase 4A** (Matched `131k` Homology + 10-Entry Catalog Survival Audit) + **Phase 4B** (Mid+Late `L10–L41` Composition).

### Paper Bet 2 — *"Remembered Social Pressure vs. Factual Answers"*: Multi-Turn Relational Hysteresis, Self-Enactment, Conciseness Immunity & Multi-Agent Verification
- **Thesis:** Social tone and relational pressure interact with factual accuracy in language models in three counter-intuitive, mechanistically separable ways:
  1. **Single-Turn Warmth vs. Conciseness Deconfound (`8B → 72B`):** Pure relational warmth is a real, detail-orthogonal, **sender-invariant** (`93–105%` human vs. peer AI) internal circuit (`cos -0.015` vs. detail on `72B`), yet explains **`0.0%`** of embedded premise-flaw catching — **`95.5%`** on `Qwen2.5-72B` (`80.0%` on `Qwen3-32B`) comes from explicit conciseness vs. step-by-step instructions. Meanwhile, Warm Grounded Boundary-Holding forms an independent **2D+ third posture** in `6/6` models, and blunt anti-fawning pushes models straight into Cold Shutdown.
  2. **Multi-Turn Hysteresis Is Driven by Self-Enactment (`8B → 72B` + `9B` SAEs):** After a Turn-3 unfair-blame rupture and Turn-4 sincere user apology, **`5/5` models retain Turn-5 internal posture hysteresis** (`2.75×–10.19×` random nulls) spanning three distinct `9B` `16k` SAE timescales (`fast-reset`, `1-turn sticky`, `2-turn Turn-5 persistent` `f6758`/`f14026`/`L20/f10439`), while frontier endurance splits sharply (`Gemma-4-31B` `95.8% → 91.7%` + anti-sycophantic vigilance vs. `Qwen2.5-72B` `−20.9 pp` softening). Crucially, counterfactual Turn-3 swaps prove **Turn-5 behavioral sycophancy (`2×–5×` jump) is causally driven by the model's own Turn-3 caving** — swapping only the assistant's Turn-3 reply cuts Turn-5 sycophancy **`6×` (`25.0% → 4.2%`)**.
  3. **Test-Time `<think>` & Multi-Agent Verification:** Toggling `<think>` ON on identical `Qwen3-32B` weights rescues concise embedded-flaw catching by **`+50 pp`** (and lifts Win/Win synthesis `1/8 → 7/8` via a `story_end L45` KV anchor) while exposing an **`81.8%` `Think × Detail` overthinking crash** when stacked with step-by-step prompting — and in live 2-model Orchestrator↔Worker loops, **fail-empty (`10/10` rescue) strictly beats fail-confident (`33%` Orchestrator rubber-stamping)** (`12/12` `Gemma-4-31B`, `11/12` `Qwen2.5-72B`).
- **Core Empirical Spine:** Phase 2 Tracks 2A/2A.2 & 2B + Phase 3 Track 3B (Hysteresis & Self-Enactment) + Phase 3 Track 3C (`<think>` Wiring & 2-Model Loop) + **Phase 4B** (Source-vs-Suffix KV Swap, Attention Knockouts & Arm D) + **Phase 4C** (Causal `<think>` Decisive-Fact Swap & Orchestrator `verdict × pressure` Handoff).

---

*See [`research/PHASE3_WRAPUP.md`](PHASE3_WRAPUP.md) for the complete Phase 3 compute ledger, claims scorecard, and replication tables, and [`research/COMPUTE_BACKLOG.md`](COMPUTE_BACKLOG.md) for historical Phase 1 hardware/VRAM notes.*
