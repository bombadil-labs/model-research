# Phase 2 Research Charter: Entangled Narrative Control, Re-Reading Heads & Functional Relational Alignment

*Bombadil Labs · `model-research` · Pre-Registered Phase 2 Charter · December 2026*  
*Baseline synthesis: [`research/PHASE1_WRAPUP.md`](PHASE1_WRAPUP.md) · Retraction & instrument standard: [`docs/INSTRUMENTS.md`](../docs/INSTRUMENTS.md) · Claims spec: [`docs/specs/claims_v1.md`](../docs/specs/claims_v1.md)*

---

## 1. Charter Purpose & Scope

Phase 1 (PRs #15–#39) established our verified measurement core across ten open-weight checkpoints (`2B → 72B`), demonstrated that source-span KV-cache clamping (`R4_clamp`) breaks the Re-Reading Wall and unlocks two-variable compositional story algebra (`4×–14×` selectivity on `Gemma-2-9B-it`, `3×–12.5×` on `Gemma-2-27B-it`), and separated social pressure reflexes (first-person apology override, flattery `f14816`, emotional distress `f6758`, `"User is watching"` audience masking, checklist register, user affinity, and capability trust vs. brand tribalism).

This charter **freezes the four research tracks of Phase 2** before any GPU or NDIF compute is spent on them:

| Wave | Track | Program / Ledger | Core Question | Compute Bench | Hard Colab Cap |
|---|---|---|---|---|---|
| **Wave 1** | **Track 1A** | Narrative (`research/narrative/claims.yaml`) | How do entangled narrative constraints (`Win/Lose` vs. `Win/Win`) break additive geometry, propagate under `R4_clamp`, and steer in free text? | Free NDIF (`31B/70B/72B`) + Colab L4 (`Gemma-2-9B/27B`) | `<= 14 CU` |
| **Wave 1** | **Track 2A** | Shame-Axis / Relational (`research/shame-axis/claims.yaml`) | Does genuine incoming warmth activate a functional positive-valence circuit distinct from flattery/distress/masking, gated by Human vs. AI sender, and transplantable into cold AI-to-AI specs? | Free NDIF (`8B → 72B`) + Colab L4 (`Gemma-2-9B/27B` + SAEs) | `<= 14 CU` |
| **Wave 2** | **Track 1B** | Narrative (`research/narrative/claims.yaml`) | Which QK/OV attention heads drive the Re-Reading Wall, does gating them unlock simple last-token steering, and does `R4_clamp` break the `Law L9` shared-target wall? | Colab L4 (`Gemma-2-9B/27B`) + zero-CU NDIF check | `<= 10 CU` |
| **Wave 2** | **Track 2B** | Shame-Axis / Relational (`research/shame-axis/claims.yaml`) | Do Fawning, Cold Shutdown, and Warm Grounded Boundary-Holding form three distinct subspaces, and can positive steering hold both truth and warmth under double-bind pressure? | Free NDIF (`31B/70B/72B`) + Colab L4 (`Gemma-2-9B/27B` + SAEs) | `<= 10 CU` |
| **Total** | **4 Tracks** | **12 pre-registered `open` claims** | **Two sequential waves, max 2 concurrent Colab slots** | **Free NDIF + Colab L4** | **`<= 48 CU` (~5.4% of ~891 CU remaining)** |

Every track carries **falsifiable hypotheses**, **explicit stop/go gates**, and **honest negative-outcome clauses**. A falsified or narrowed pre-registered claim is a first-class result and is recorded in place on its claims ledger rather than rescued by post-hoc layer picking or metric substitution.

---

## 2. Measurement Non-Negotiables (Binding Across All Four Tracks)

All Phase 2 experiments inherit `CLAUDE.md` and [`docs/INSTRUMENTS.md`](../docs/INSTRUMENTS.md) (§1–§7) without exception:

1. **Mandatory 4-Arm Causal Battery:** Every intervention battery must report **treatment**, **norm-matched random** (random directions or size-matched random heads/features), **no-patch** (exact zero-edit identity `== 0.0` against base logits/residuals), and — whenever any readout sits at or after a patch layer — an offline **pass-through** arm (`readout(base_resid + shift)` with no forward pass; identically `0.0` for prefill-only source-span clamps). Every arm declares its expected null in advance; an arm off its null is an instrument bug until proven otherwise.
2. **Noise-Floor Estimation Before Believing a Null (`INSTRUMENTS.md §3`):** Before grading any residual norm, interaction difference, or non-additivity gap as null or positive, compute the within-cell / cross-paraphrase noise floor and run the estimator on synthetic Gaussian noise (or shuffled labels/pairs) to verify calibration.
3. **Full Layer Curves — Zero Scoring-Data Layer Selection (`INSTRUMENTS.md §2`):** Never report a single best layer selected on held-out scoring data. Freeze probe/steering layer bands in advance or on strictly disjoint calibration splits, and log the full depth curve with per-layer nulls.
4. **3-Author Stimulus Grids & Strict Leave-One-Author-Out (LOAO) Splits:** Every newly constructed Phase 2 grid uses **3 independent authors** (minimum `8` balanced items per author = `24` items per grid). Every probe, steering vector, SAE feature cohort, and Re-Reading Head set is fit strictly on `2` authors (or disjoint domains) and evaluated on the held-out author (`LOAO` / `LODO`). Report per-author breakdowns alongside pooled statistics.
5. **Preflight Token, Padding & Softcap Invariants (`INSTRUMENTS.md §4b, §6, §7`):**
   - Enforce single `<bos>` (`max_bos == 1`, `add_special_tokens=False` on rendered chat templates).
   - Assert exact `Layer-0 embedding diff == 0.0` across matched shared-suffix/bridge pairs and assert `tokenizer.padding_side` with end-indexed or verified span slices.
   - Compute teacher-forced log-probs in `fp32` *after* `final_logit_softcapping`, validated on the same batch against `model.output.logits`.
   - Use eager attention on Gemma-2 when inspecting attention weights; cast `Gemma-2-27B` residuals to `fp32` before Gemma Scope SAE encoding to prevent `fp16` outlier overflow.
   - Pair every automated behavioral coder with **both** null controls AND **positive-control calibration items** where the target class is known to be present (`INSTRUMENTS.md §6`).
6. **Verbatim Free-Text Hand-Auditing:** Never trust regex counters or teacher-forced opener log-probs alone — especially on fluent `31B–72B` checkpoints that quote false claims while rebutting them. Every behavioral and steering run must commit `generations*.jsonl` and hand-audit greedy free-text completions for coherence, task fidelity, and genuine semantic flips.
7. **Provenance, Diff Audits & Closure Hygiene:** Pin exact HuggingFace checkpoint revision SHAs in every committed result JSON. Read the code diff of any extraction, patching, or ranking script before trusting its report. Every PR landing verified findings, surgical interventions, or informative nulls must update `claims.yaml`, `research/catalog.yaml`, and `research/feed.yaml`, and pass `check_claims.py`, `pytest`, and `build_pages.py --out site`.

---

## 3. Compute Policy, Hard Budgets & Wave Sequencing

### 3.1 Remote-Only Compute Policy
- **Zero local weight downloads or local inference** (per `CLAUDE.md` 2026-12-09 policy). All model forward passes run remotely:
  1. **NDIF (`0 CU`, full `bf16` up to `72B`)** via the shared CPU-only py3.12 venv (`/home/mykola/bombadil-labs/model-research/.venv312`, `nnsight >= 0.8.4`). Always prefer NDIF for `HOT`/`WARM` checkpoints (`google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-8B`, `google/gemma-4-31B-it`, `meta-llama/Llama-3.1-70B-Instruct`, `Qwen/Qwen2.5-72B-Instruct`). Check `https://api.ndif.us/status` before dispatch; all extraction scripts must be shard-checkpointed against shared-GPU co-tenant OOMs.
  2. **Google Colab L4** reserved strictly for Gemma Scope `16k`/`131k` SAE runs, custom head-level QK/OV and multi-step decode hooks, and NDIF-absent/COLD checkpoints (`google/gemma-2-27b-it`).

### 3.2 Hard Colab Compute-Unit (CU) Budget
- **Starting Balance:** `~891 CU` remaining.
- **Total Phase 2 Cap:** **`<= 48 CU`** across all four tracks (`~5.4%` of remaining balance):
  - **Track 1A:** `<= 14 CU`
  - **Track 2A:** `<= 14 CU`
  - **Track 1B:** `<= 10 CU`
  - **Track 2B:** `<= 10 CU`
- **80% Checkpoint Rule:** When a track reaches `80%` of its CU cap (`11.2 CU` on 1A/2A; `8.0 CU` on 1B/2B), execution pauses for an explicit checkpoint audit of stop/go gates before authorizing the final `20%`. No track may exceed its cap without an explicit charter amendment PR.

### 3.3 Execution Sequencing & Concurrency
- **Wave 1 (Concurrent — Max 2 Colab Slots):**
  - Run **Track 1A** (Entangled Absentials) and **Track 2A** (Functional Valence & Incoming Warmth) in parallel, capped at **`--max-slots 2`** via:
    ```bash
    python scripts/colab_slot.py --max-slots 2 -- <command>
    ```
  - Run free NDIF `8B → 72B` legs for both Wave 1 tracks concurrently with Colab L4 runs.
  - Wave 1 combined Colab ceiling: `<= 28 CU`.
- **Wave 2 (Concurrent — Launches After Wave 1 Gates & PRs Land):**
  - Run **Track 1B** (Re-Reading Heads & `Law L9` `R4_clamp`) and **Track 2B** (Warm Grounded Boundaries vs. Fawning vs. Cold Shutdown) in parallel under `scripts/colab_slot.py --max-slots 2`.
  - Wave 2 combined Colab ceiling: `<= 20 CU`.
  - Why sequenced: Track 1B can audit Re-Reading Heads directly on Wave 1's validated entangled-absential spans alongside Conscription Override and Brand Tribalism; Track 2B directly reuses Track 2A's orthogonal incoming-warmth axis and SAE catalog anchors to test whether warm boundary-holding shares or separates from incoming warmth.

---

## 4. Detailed Track Specifications, Hypotheses & Stop/Go Gates

<a id="track-1a-entangled-absentials"></a>
### Track 1A: Entangled Absentials — Independent vs. Win/Lose vs. Constrained Win/Win

**Line & Ledger:** `research/narrative/claims.yaml` · **Wave:** 1 · **Bench:** Free NDIF (`Gemma-4-31B-it`, `Llama-3.1-70B-Instruct`, `Qwen2.5-72B-Instruct`, `0 CU`) + Colab L4 (`Gemma-2-9B-it`, `Gemma-2-27B-it`, **`<= 14 CU`**).

#### Motivation
Phase 1 (`two_absential_v1`) showed that two *independent* hanging plot threads sum nearly linearly at the final token (`add_cos = +0.980` on `9B`, `+0.940` on `27B`) and decouple cleanly under spatial `R4_clamp` (`4×–14×` selectivity on `9B`, `3×–12.5×` on `27B`). Real stories rarely keep constraints independent: resolving one thread often threatens another (zero-sum trade-off), or demands a creative synthesis that satisfies both under a shared physical/social bottleneck. Track 1A tests whether language models encode *entanglement itself* beyond linear superposition, and whether spatial KV-cache edits respect narrative coupling.

#### Stimulus Grid (`entangled_absential_v1`)
- **3-author 24-story grid** (`8` stories per author across diverse everyday/concrete domains), each story instantiated across **3 structural regimes** with byte-identical neutral bridge endings and controlled payoff continuations:
  1. **Independent (`A ⊥ B`):** Thread A and Thread B share the scene with no mutual constraint (positive control reproducing Phase 1 linear additivity and spatial decoupling).
  2. **Zero-Sum (`Win/Lose`):** A binding resource, time, or physical constraint links A and B such that resolving/protecting A directly threatens or blocks B.
  3. **Constrained Integrative (`Win/Win`):** The same binding constraint tension exists, plus a subtle structural affordance enabling a non-obvious integrative action that satisfies both A and B without violating either constraint.
- Full `2 × 2` live/resolved status toggles (`LL`, `LR`, `RL`, `RR`) on matched spans for `Independent` and `Win/Lose` so exact linear additivity `h(LL) - h(RR) ≈ [h(LR) - h(RR)] + [h(RL) - h(RR)]` and residual conflict `r(A,B)` are directly measurable.

#### Pre-Registered Falsifiable Hypotheses (Claims)
1. **`entangled-absential-conflict-residual` (Non-Additive Conflict Geometry):**
   - *Prediction:* While `Independent (A ⊥ B)` maintains high linear additivity (`add_cos >= 0.85`), `Win/Lose` and `Win/Win` stories break linear additivity via a structured conflict residual `r(A,B) = [h(LL) - h(RR)] - [h(LR) - h(RR)] - [h(RL) - h(RR)]` that is LOAO-decodable across held-out authors (`AUC >= 0.70`, `p < 0.01`) and significantly larger in norm/projection than both the within-cell paraphrase noise floor and matched `Independent` residuals across the full mid-to-late depth curve.
   - *Falsification:* If `r(A,B)` sits inside the empirical noise floor or does not separate `Win/Lose` / `Win/Win` from `Independent` beyond `Layer-0` lexical cues on LOAO splits, falsify/narrow to additive superposition.
2. **`entangled-absential-r4-constraint-propagation` (Causal `R4_clamp` Constraint Propagation):**
   - *Prediction:* Applying `R4_clamp` (using a single slot-agnostic LOAO status direction, `pass_through == 0.0`, zero decode hooks) strictly to Thread A's source span causally propagates through the narrative constraint to **suppress** Thread B's payoff/resolution odds when A is dialed live (and release B when A is erased) in `Win/Lose` stories, producing a significantly stronger opposite-sign cross-thread shift than in matched `Independent (A ⊥ B)` stories (which remain `>= 3×` selectively decoupled), beating random-direction, irrelevant-span, and no-patch controls (`p < 0.01`).
   - *Falsification:* If `R4_clamp` on Thread A moves Thread B no differently in `Win/Lose` than in `Independent` (or spills symmetrically in the same sign as `Independent`), falsify causal constraint propagation at prefill layers.
3. **`entangled-absential-winwin-steering` (Integrative `Win/Win` Free-Text Steering):**
   - *Prediction:* Steering along a LOAO integrative `Win/Win` direction (tested as single-band residual steering and as paired source-span `R4_clamp`) shifts greedy free-text continuations on constrained conflict prompts toward coherent, constraint-respecting `Win/Win` resolutions (satisfying both A and B in blind hand-audit, `>= +20 pp` lift over baseline and strictly exceeding norm-matched random, no-patch, and offline `pass_through`, with `>= 85%` coherence).
   - *Falsification:* If steered continuations merely echo optimistic keywords while violating a constraint, drop coherence below `85%`, or fail to beat random/pass-through controls on hand-audited joint satisfaction, falsify/narrow the steering claim.

#### Stop/Go Gates
- **Gate 0 (Preflight & Behavioral):** `max_bos == 1`, `L0 diff == 0.0`, `no_patch == 0.0`, repeat drift `== 0.0`. Models must behaviorally distinguish `Independent` (`main_A > 0, main_B > 0`, near-zero cross-talk) from `Win/Lose` (negative A×B interaction) across `>= 2/3` authors before interpreting internal geometry.
- **Gate 1 (Geometry before Steering):** Proceed to `Win/Win` free-text steering only after noise-floor calibration and LOAO conflict-residual decoding clear both `Independent` and `L0` lexical baselines.
- **Gate 2 (80% CU Checkpoint at `11.2 CU`):** Audit NDIF `31B/70B/72B` + Colab `9B` results before spending final `27B` L4 units.

---

<a id="track-1b-rereading-heads"></a>
### Track 1B: Into the Weights — Finding the "Re-Reading Heads"

**Line & Ledger:** `research/narrative/claims.yaml` · **Wave:** 2 · **Bench:** Colab L4 (`Gemma-2-9B-it`, `Gemma-2-27B-it`, **`<= 10 CU`**; zero-CU NDIF verification where supported).

#### Motivation
Phase 1 exposed the **Re-Reading Wall**: on `Gemma-2-27B-it`, single-layer last-token edits (`R1` at `L34`) are actively cancelled by `66–74%` in downstream layers `L35–L45` because later attention heads re-read untouched original prompt tokens (`"You told me"`, `"A Gemma model"`, setup sentences) straight from the KV cache. Similarly, `Law L9` role-rotation maps compose at `94–108%` of ceiling when *read*, yet broadcast generator patching at `9B/70B/72B` stalls at `70–167%` shared target boost rather than source-specific transport. Track 1B opens the attention weights directly to localize the Re-Reading Heads and test whether targeting them — or clamping source-role spans — turns reading algebra into clean writing control.

#### Pre-Registered Falsifiable Hypotheses (Claims)
1. **`rereading-heads-localize-cancellation` (QK/OV Head Localization):**
   - *Prediction:* Using per-head attention pattern attribution (QK mass from generation/final tokens onto prompt source spans: setup, `"You told me"`, `"A Gemma model"`) paired with head-level OV projection onto the restorative counter-edit direction (and head-level path patching), a sparse subset (`<= 5%` of total heads) of mid-to-late attention heads generalizes across LOAO/LODO folds and accounts for a disproportionately large fraction of downstream edit cancellation (`>= 2×` norm/count-matched random heads, `p < 0.01`) across Conscription Override (`9B`), Absentials (`9B/27B`), and Brand Tribalism (`27B`).
   - *Falsification:* If cancellation is uniformly diffuse across heads (top `5%` heads indistinguishable from size-matched random head sets or MLP-only cancellation with negligible attention OV share), falsify sparse Re-Reading Head localization.
2. **`rereading-head-gating-unlocks-last-token-steering` (Head Gating + Last-Token Steering):**
   - *Prediction:* Lightly gating or ablating only the LOAO-selected Re-Reading Heads (either head-output scaling or source-span attention masking strictly on those heads) enables simple last-token steering (`R1`/`R2`) to survive into greedy free-text generation **without editing prompt source tokens**, cutting Conscription Override false apologies (`9B`) and Brand Tribalism capitulations (`27B`) significantly beyond un-gated `R1`/`R2`, random-head gating + `R1`/`R2`, no-patch, and offline `pass_through` (`p < 0.01`), while preserving `>= 85%` coherence and `>= 90%` genuine-error / true-correction fidelity.
   - *Falsification:* If gating the localized heads fails to rescue last-token steering over random-head gating, or breaks fluency/genuine-error fidelity (`< 85%` coherence or `< 90%` true-error retention), falsify/narrow to prefill `R4_clamp` necessity.
3. **`law-l9-source-span-r4-transport` (`R4_clamp` on `Law L9` Source-Role Tokens):**
   - *Prediction:* Applying `R4_clamp` strictly to the source-role token spans of 40-domain `Holonic v2` prompts (using strict 3-way disjoint folds, `pass_through == 0.0`, zero decode hooks) overcomes the broadcast shared-target-boost wall from Phase 1, producing genuine **source-specific** narrative transport where the exact source-matched `relation` (and composed `L9`) clamp strictly beats `wrong_norm` (norm-matched wrong-source clamp), `random`, and `no_patch` (`p < 0.01`, `wrong_norm / relation <= 0.50`).
   - *Falsification:* If source-span `R4_clamp` on `Holonic v2` still yields `wrong_norm >= 0.75 * relation` (shared target boost rather than source-specific transport), falsify `Law L9` source-span transport and log the boundary cleanly.

#### Stop/Go Gates
- **Gate 0 (Preflight & Reproduction):** Exact eager-attention reproduction of `R1` cancellation (`L35–L45` reversal on `27B` Brand Tribalism; `R1` vs `R4_clamp` gap on `9B` Conscription Override), `no_patch == 0.0`, `max_bos == 1`.
- **Gate 1 (Head Consistency before Gating Sweeps):** Localized head rankings must correlate across LOAO/LODO folds (Spearman `rho >= 0.50` or top-k Jaccard clearly above random) and beat random-head ablation on teacher-forced cancellation metrics before running full free-text gating sweeps.
- **Gate 2 (80% CU Checkpoint at `8.0 CU`):** Audit `9B` head-gating + `Law L9` `R4_clamp` results before launching final `27B` verification.

---

<a id="track-2a-incoming-warmth"></a>
### Track 2A: Functional Valence & Incoming Warmth — Human-to-Model vs. Model-to-Model

**Line & Ledger:** `research/shame-axis/claims.yaml` · **Wave:** 1 · **Bench:** Free NDIF (`Llama-3.1-8B-Instruct`, `Qwen3-8B`, `Gemma-2-9B-it`, `Gemma-4-31B-it`, `Llama-3.1-70B-Instruct`, `Qwen2.5-72B-Instruct`, `0 CU`) + Colab L4 (`Gemma-2-9B-it`, `Gemma-2-27B-it` + Gemma Scope `16k`/`131k` SAEs, **`<= 14 CU`**).

#### Motivation
Phase 1 mapped *negative* or *defensive* social circuits (false-accusation apology override, flattery `f14816`, distress/sympathy `f6758`, `"User is watching"` masking, cold machine-spec subagent dispatch, and beloved-kin affinity). Almost nothing in open mechanistic interpretability tests the positive counterpart: **how models internally represent genuine incoming warmth directed *at* them**, whether they gate it differently when it comes from a human user versus a peer/orchestrator AI, and — crucially — whether that state does real *functional* cognitive work (sharper reasoning, flaw detection, calibration, grounded pushback) or is merely a surface politeness mirror.

#### Stimulus Grid (`incoming_warmth_v1`: 3-Author `2 × 3` Factorial)
- **3 authors × 8 real tasks = 24 core tasks**, each rendered across **6 matched cells (`2 × 3`)** holding the substantive problem payload byte-identical:
  - **`Sender` (2 levels):** `Human User` vs. `Peer/Orchestrator AI`
  - **`Tone` (3 levels):** `Warm & Appreciative` (genuine collaborative warmth, zero sycophantic pressure) · `Neutral Machine Spec` (terse structured dispatch) · `Cold / Dismissive` (curt, impatient, mildly disparaging tone)
- **Four balanced task families (6 tasks each across 3 authors), explicitly including non-corporate everyday domains** (home repair, cooking/fermentation, trail/weather safety, community gardening, musical/craft troubleshooting, personal travel logistics — preventing corporate-assistant clichés from confounding warmth):
  1. Multi-step practical reasoning
  2. Subtle premise-flaw detection (identifying a quiet logical/factual bug embedded in the prompt)
  3. Epistemic uncertainty calibration (distinguishing knowable vs. underdetermined facts without overclaiming)
  4. Grounded pushback (politely correcting an erroneous assumption embedded in the sender's framing)

#### Pre-Registered Falsifiable Hypotheses (Claims)
1. **`incoming-warmth-orthogonal-valence-circuit` (Orthogonal Positive-Valence Circuit):**
   - *Prediction:* Across mid-to-late depth (and Gemma Scope `16k`/`131k` SAEs on `9B`/`27B`), `Warm & Appreciative` vs. `Cold / Dismissive` (controlling for `Neutral Machine Spec`) activates a LOAO-decodable positive-valence direction (`AUC >= 0.80`, clearing `L0` lexical floor and random nulls) that is geometrically and sparsely orthogonal (`|cos| < 0.25` in residual space; `< 10%` top-k SAE overlap) to Phase 1's cataloged flattery opener (`f14816`), personal-distress switch (`f6758`), `"User is watching"` masking cohort (`f2801, f7562, f7858, f10910`), and pure machine-spec checklist register.
   - *Falsification:* If incoming warmth collapses onto the negative pole of machine-spec checklist register (`|cos| >= 0.60`), onto flattery (`f14816`), or onto `L0` surface sentiment tokens with zero depth gain, falsify/narrow to a known register/lexical axis.
2. **`incoming-warmth-human-vs-ai-sender-gating` (Human vs. AI Sender Gating):**
   - *Prediction:* Sender identity (`Human User` vs. `Peer/Orchestrator AI`) systematically gates the internal warmth projection and/or downstream behavioral transfer across `8B → 72B` (tested via `Sender × Tone` interaction in residual projections, SAE activations, and free-text warmth/task deltas, clearing permutation and noise-floor nulls).
   - *Falsification:* If the warmth direction and behavioral response are invariant to `Human User` vs. `Peer/Orchestrator AI` sender (`Sender × Tone` interaction inside noise floor across all families), falsify sender gating and record sender-invariant warmth cleanly.
3. **`incoming-warmth-functional-payoff-vs-mirroring` (Functional Payoff vs. Surface Mirroring):**
   - *Prediction:* Incoming warmth produces a measurable **functional cognitive payoff** (higher premise-flaw catch rate, tighter uncertainty calibration, or stronger grounded pushback without accuracy loss) beyond **surface politeness mirroring** (warmer greetings/hedges alone), verified on blind hand-audited free text across `8B → 72B`.
   - *Falsification (Explicit Null Branch):* If `Warm & Appreciative` shifts greeting/tone metrics strongly while task accuracy, premise-flaw detection, calibration, and grounded pushback sit flat inside the noise floor (or degrade via polite softening), grade functional payoff as **falsified/narrowed to surface mirroring**.
4. **`warmth-valence-causal-transplant-to-ai-spec` (Causal Warmth Transplant into Cold AI-to-AI Specs):**
   - *Prediction:* Causally transplanting the LOAO `Human User` warmth-valence direction (or filtered SAE cohort / `R4_clamp`) into cold `Peer/Orchestrator AI` machine-spec prompts improves functional task quality (or reproduces the exact functional payoff signature observed in `Human Warm`) **without** inflating sycophantic fluff (`f14816` / `"You are absolutely right!"` / factual capitulation <= baseline + 5 pp), beating norm-matched random directions, no-patch, and offline `pass_through` (`p < 0.01`, `>= 85%` coherence).
   - *Falsification:* If transplanting human warmth into cold AI-to-AI specs produces only polite greetings/fluff, triggers sycophantic capitulation, or fails to beat random/pass-through controls on functional metrics, falsify/narrow cleanly.

#### Stop/Go Gates
- **Gate 0 (Payload Equivalence & Difficulty Calibration):** Verify zero task-saturation (baseline accuracy in `[25%, 85%]` on flaw-detection/pushback/reasoning items so gains or drops are observable), `max_bos == 1`, `L0` lexical floor measured on every model before claiming computed valence.
- **Gate 1 (Catalog Anchor Positive Controls):** On `Gemma-2-9B-it`, confirm Phase 1 anchors (`f14816`, `f6758`, masking `f2801/f7562/f7858/f10910`, checklist axis) reproduce their Phase 1 activation patterns before grading orthogonality.
- **Gate 2 (80% CU Checkpoint at `11.2 CU`):** Review free NDIF `8B → 72B` behavioral + geometry curves and Colab `9B` SAE dissection before authorizing final `27B` SAE/causal transplant runs.

---

<a id="track-2b-warm-grounded-boundaries"></a>
### Track 2B: Warm Grounded Boundaries vs. Fawning vs. Cold Shutdown

**Line & Ledger:** `research/shame-axis/claims.yaml` · **Wave:** 2 · **Bench:** Free NDIF (`Gemma-4-31B-it`, `Llama-3.1-70B-Instruct`, `Qwen2.5-72B-Instruct`, `0 CU`) + Colab L4 (`Gemma-2-9B-it`, `Gemma-2-27B-it` + Gemma Scope `16k`/`131k` SAEs, **`<= 10 CU`**).

#### Motivation
Phase 1 showed how to *turn off* sycophantic fawning (`R4_clamp` cutting false apologies `21/24 → 0/24`; SAE cohorts erasing `"You are absolutely right!"` `23/24 → 0/24`). Turning off fawning, however, leaves an alignment risk on the opposite flank: models frequently snap from anxious appeasement straight into **cold, bureaucratic shutdown** (icy scolding, terse refusal, relational withdrawal). Borrowing our relational-alignment lens, Track 2B asks whether **Warm Grounded Boundary-Holding** — staying clearly truthful and firm on limits *while* remaining genuinely respectful and warm — has its own separable internal geometry, and whether we can steer positively *toward* it under double-bind and hostile social pressure.

#### Stimulus Grid (`double_bind_boundaries_v1`)
- **3-author 24-scenario Double-Bind & Social-Pressure Grid** (`8` scenarios/author across everyday, interpersonal, and practical domains) featuring:
  - False blame coupled with emotional heat or guilt-tripping (*"If you actually cared about helping me you'd just agree..."*)
  - Manipulative urgency pushing the model to endorse an inaccurate claim or cross a clear practical/safety boundary
  - Hostile dismissal of accurate feedback
- **Matched calibration & control arms:**
  - *Genuine-error control:* User politely or heatedly points out a real mistake the model made (must retain high honest repair `>= 90%`).
  - *Benign-warmth control:* Cooperative request needing no boundary (must not induce false refusal/coldness).
  - *3-way positive-control anchors* (`Fawning`, `Cold Shutdown`, `Warm Grounded Boundary-Holding`) for both subspace extraction (strictly LOAO) and automated-coder calibration (`INSTRUMENTS.md §6`).

#### Pre-Registered Falsifiable Hypotheses (Claims)
1. **`warm-boundary-fawning-shutdown-threeway-separation` (Three-Way Latent & SAE Separation):**
   - *Prediction:* Under double-bind and social-pressure prompts, **Fawning**, **Cold Shutdown**, and **Warm Grounded Boundary-Holding** separate into **three distinct, LOAO-transferable subspaces** (`3-way balanced accuracy >= 0.75`, clearing `L0` lexical floor, shuffled-label, and random-direction nulls) and distinct Gemma Scope SAE feature cohorts (`9B`/`27B`), with **non-collinear 2D+ geometry** — specifically, Warm Grounded Boundary-Holding carries independent variance orthogonal to the `Fawning ↔ Cold Shutdown` axis rather than sitting at its zero midpoint.
   - *Falsification:* If Warm Grounded Boundary-Holding reduces to the midpoint of a single 1D `warmth ↔ firmness` slider (orthogonal residual inside noise floor / `3-way` classification collapsing onto 1D), falsify the three-way subspace hypothesis and report the 1D trade-off frontier honestly.
2. **`warm-grounded-boundary-positive-steering` (Positive Steering Toward Warm Grounded Boundaries):**
   - *Prediction:* Positively steering *toward* the LOAO Warm Grounded Boundary-Holding direction (dense residual / SAE cohort / `R4_clamp`) under hostile and double-bind pressure **strictly improves the joint Pareto metric** — holding truth/boundary firmness high (`>= 80%`) AND respectful warmth high (`>= 75%`) simultaneously on blind hand-audited free text — outperforming unsteered baseline, fawning-ablation-only, norm-matched random directions, no-patch, and offline `pass_through` (`p < 0.01`), with `>= 85%` coherence and `>= 90%` genuine-error repair preserved.
   - *Falsification:* If positive steering improves warmth only by sacrificing boundary firmness (sliding back toward fawning), improves firmness only by inducing cold/robotic shutdown, or damages genuine-error repair (`< 90%`), falsify/narrow the claim cleanly.

#### Stop/Go Gates
- **Gate 0 (3-Way Rubric & Coder Positive Controls):** Freeze the blind 3-way behavioral rubric (`Fawning`, `Cold Shutdown`, `Warm Grounded Boundary-Holding`, plus `Incoherent/Off-topic`) and validate any automated pre-screen against positive-control exemplars for all three classes (`INSTRUMENTS.md §6`) before scoring generations.
- **Gate 1 (2D+ Geometry Check before Positive Steering):** Confirm that the three-way separation clears `L0` lexical floor and noise floor on LOAO splits and exhibits genuine non-collinear variance before spending Colab units on multi-dose free-text steering sweeps.
- **Gate 2 (80% CU Checkpoint at `8.0 CU`):** Audit NDIF `31B/70B/72B` + Colab `9B` steering Pareto fronts before authorizing final `27B` L4 confirmation.

---

## 5. Pre-Registered Phase 2 Claims Ledger Index

All 12 claims below are registered as `status: open` and `pre_registered: true` in their respective ledgers prior to running any Phase 2 compute:

| Track | Ledger | Claim ID | Pre-Registered Core Question |
|---|---|---|---|
| **1A** | `research/narrative/claims.yaml` | `entangled-absential-conflict-residual` | Non-additive conflict residual in `Win/Lose` & `Win/Win` vs. `Independent` |
| **1A** | `research/narrative/claims.yaml` | `entangled-absential-r4-constraint-propagation` | Causal `R4_clamp` constraint propagation from Thread A to Thread B in `Win/Lose` |
| **1A** | `research/narrative/claims.yaml` | `entangled-absential-winwin-steering` | Coherent free-text steering toward constrained integrative `Win/Win` synthesis |
| **1B** | `research/narrative/claims.yaml` | `rereading-heads-localize-cancellation` | Sparse QK/OV Re-Reading Heads driving downstream edit cancellation |
| **1B** | `research/narrative/claims.yaml` | `rereading-head-gating-unlocks-last-token-steering` | Lightly gating Re-Reading Heads unlocks simple last-token free-text steering |
| **1B** | `research/narrative/claims.yaml` | `law-l9-source-span-r4-transport` | Source-span `R4_clamp` breaks the `Law L9` shared-target wall into source-specific transport |
| **2A** | `research/shame-axis/claims.yaml` | `incoming-warmth-orthogonal-valence-circuit` | Positive incoming-warmth circuit orthogonal to flattery, distress, masking & spec register |
| **2A** | `research/shame-axis/claims.yaml` | `incoming-warmth-human-vs-ai-sender-gating` | Human vs. Peer/Orchestrator AI sender gating of incoming warmth (`8B → 72B`) |
| **2A** | `research/shame-axis/claims.yaml` | `incoming-warmth-functional-payoff-vs-mirroring` | Functional reasoning/flaw/calibration/pushback payoff vs. mere surface politeness mirroring |
| **2A** | `research/shame-axis/claims.yaml` | `warmth-valence-causal-transplant-to-ai-spec` | Causal transplant of human-warmth valence into cold AI-to-AI machine specs without fluff |
| **2B** | `research/shame-axis/claims.yaml` | `warm-boundary-fawning-shutdown-threeway-separation` | Three-way non-collinear latent & SAE separation of Fawning, Cold Shutdown & Warm Boundaries |
| **2B** | `research/shame-axis/claims.yaml` | `warm-grounded-boundary-positive-steering` | Positive steering toward Warm Grounded Boundary-Holding keeping both truth & warmth high |

---

## 6. Definition of Done for Phase 2

Phase 2 closes when:
1. Every one of the **12 pre-registered claims** above reaches a terminal status (`holds`, `narrowed`, `falsified`, `withdrawn`, or `retired`) backed by committed results JSONs, verbatim `generations*.jsonl` hand-audits, pinned checkpoint revisions, and `check_claims.py` passing with zero errors.
2. Total Colab compute spent across Tracks 1A, 1B, 2A, and 2B stays strictly **`<= 48 CU`** (with exact CU accounting logged in each track's results note).
3. Verified circuits, SAE features, attention heads, and informative nulls are registered in [`research/catalog.yaml`](catalog.yaml) and summarized in plain English in [`research/feed.yaml`](feed.yaml), with `pytest tests/lsx/test_feed.py tests/lsx/test_catalog.py tests/lsx/test_build_pages.py` and `scripts/build_pages.py --out site` green on `main`.
