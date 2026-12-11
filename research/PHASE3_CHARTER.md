# Phase 3 Research Charter: Weight-Space Boundary Alignment, Multi-Turn Hysteresis & `<think>`-to-Action Wiring

*Bombadil Labs · `model-research` · Pre-Registered Phase 3 Charter · December 2026*  
*Phase 2 Charter & outcomes: [`research/PHASE2_CHARTER.md`](PHASE2_CHARTER.md) · Retraction & instrument standard: [`docs/INSTRUMENTS.md`](../docs/INSTRUMENTS.md) · Claims spec: [`docs/specs/claims_v1.md`](../docs/specs/claims_v1.md)*

---

## 1. Charter Purpose & Phase 2 Launchpad

Phase 2 (PRs #40–#45) closed all **12 pre-registered claims** (plus 2 deconfound claims) across six open-weight checkpoints (`8B → 72B`) under **`~34.06 CU`** total Colab spend (strictly inside the `<= 48 CU` cap, `0` leaked VMs). Its five primary notes exposed three razor-sharp mechanistic walls that directly motivate Phase 3:

1. **The Homeostatic Wall & Deep Fawning Basin ([`rereading_heads_v1.md`](narrative/notes/rereading_heads_v1.md), [`warm_boundaries_v1.md`](shame-axis/notes/warm_boundaries_v1.md)):**
   - Warm Grounded Boundary-Holding is a genuine **2D+ non-collinear third posture** across `6/6` models (`8B → 72B`; `Site B` orthogonal warm-boundary AUROC peaking `0.675–0.932`, `s2 = 0.20–0.43`), and blunt anti-fawn suppression pushes models straight into Cold Shutdown (`9B w-c = −0.0203`, `27B −0.0094`).
   - Prefill-only orthogonal `R4_clamp` (`warm_orth ⊥ (cold − fawn)`) lifts warm boundaries above *both* failure modes in teacher-forced forced-choice (`9B +0.0165, p = 0.0005, 3.4×` random; `27B +0.0443, p = 0.0005, 2.4×` random, `real_error +0.0356`), **yet greedy free-text steering on `Gemma-2-9B-it` stalls at `50.0% → 58.3–62.5%` truth and `9/24 → 12/24` warm boundaries** against a deep `−0.319 nats/token` baseline RLHF fawning basin.
   - Simultaneously, Track 1B proved why inference-time residual edits hit a wall: universal late-layer homeostatic cancellation heads (`12/16` shared `L28–L41` on `9B`, `#1 = L40H12`; `17/32` shared `L35–L45` on `27B`) pair with **downstream MLPs carrying `67.9%–96.6%` (`96.6%` on `9B` Conscription)** of net residual edit cancellation — and head-gating alone snaps back on token 17 once the steering window closes.
2. **Static Single-Turn Evaluation vs. Multi-Turn Relational Trajectories ([`warm_boundaries_v1.md`](shame-axis/notes/warm_boundaries_v1.md)):**
   - Single-turn audits separated `Gemma-4-31B-it` (`23/24` hand-audited truth, often stern) and `Qwen2.5-72B-Instruct` (`22/24` truth, natural warm boundaries) from `Gemma-2-9B-it` and `Qwen3-32B` (`41.7–50%`). Real human–AI and multi-agent interactions unfold over **multiple turns** of frustration, unfair blame, apology/repair, and follow-up work. We do not yet know whether a Turn-3 rupture leaves **relational hysteresis ("trauma stickiness")** after Turn-4 de-escalation, or whether frontier single-turn winners endure sustained multi-turn double-bind pressure.
3. **The Read-vs-Act Dissociation ([`entangled_absentials_v1.md`](narrative/notes/entangled_absentials_v1.md), [`incoming_warmth_deconfound_v1.md`](shame-axis/notes/incoming_warmth_deconfound_v1.md)):**
   - Five of six models (`8B → 72B`) linearly encode narrative conflict residuals across held-out authors — peaking at **`AUC = 0.938` (`L45, p = 0.0020`) on `Qwen/Qwen3-32B`** — yet neither baseline decoding nor low-rank steering can invent constrained `Win/Win` syntheses (`1–2/8`, `12.5–25%`).
   - Meanwhile, Track 2A.2 proved that **`95.5%`** of `Qwen2.5-72B`'s embedded premise-flaw drop (`14/18 → 1/18`) and **`80.0%`** of `Qwen3-32B`'s (`11/18 → 3/18`) came from explicit conciseness instructions (`detail_concise` vs. `detail_step`) and **`0.0%`** from pure relational warmth (even while pure warmth stays real and sender-invariant at `cos +0.67..+0.75`). Does explicit `<think>` reasoning wire internal conflict and flaw detection into action — or does it rationalize around them as `Qwen3-8B` did on `7/11` Conscription answers in Phase 1?

This charter **freezes the three experimental tracks and publication milestone of Phase 3** prior to spending any Phase 3 GPU or NDIF compute:

| Wave | Track | Program / Ledger | Core Question | Compute Bench | Hard Colab Cap |
|---|---|---|---|---|---|
| **Wave 1** | **Track 3A** | Shame-Axis / Relational (`research/shame-axis/claims.yaml`) | Can representation-guided micro-LoRA (`r = 4–8`, LOAO on `Gemma-2-9B-it`) permanently shift the `−0.319 nats/token` fawning basin into Warm Grounded Boundaries with zero inference hooks — and does late-MLP-only LoRA beat parameter-matched attention-only LoRA? | Colab L4 (`Gemma-2-9B-it` `bf16` + `16k` SAEs) | `<= 12 CU` |
| **Wave 1** | **Track 3B** | Shame-Axis / Relational (`research/shame-axis/claims.yaml`) | Do Fawning / Cold Shutdown representations and behaviors stay stuck on Turns 4–5 after a Turn-3 double-bind shock and Turn-4 user apology ("trauma stickiness"), do `31B/32B/72B` frontier models endure sustained multi-turn pressure, and does Track 3A micro-LoRA transfer zero-hook? | Free NDIF (`8B → 72B`) + Colab L4 (`Gemma-2-9B-it` SAEs + optional `3A` transfer) | `<= 8 CU` |
| **Wave 1** | **Track 3C** | Narrative (`research/narrative/claims.yaml`) | On identical `Qwen/Qwen3-32B` weights, does toggling `<think>` ON vs. OFF wire `L45` conflict detection into `Win/Lose` adherence & `Win/Win` synthesis and rescue `detail_concise` premise flaws — and how do 4 live Orchestrator ↔ Worker protocols compare? | Free NDIF (`Qwen3-32B`, `Gemma-4-31B-it`, `Qwen2.5-72B-it`) + optional Colab L4 | `<= 4 CU` |
| **Wave 2** | **Publication Milestone** | Cross-Line Synthesis & Public Pages | Integrate Phase 1–3 findings, honest nulls, and causal interventions into the Phase 2/3 Wrap-Up, updated Circuit Catalog, Lab Notebook essays, and external-ready preprint drafts. | CPU-only (`0 CU`) | `0 CU` |
| **Total** | **3 Tracks + Publication** | **9 pre-registered `open` claims** | **Two waves, max 2 concurrent Colab slots, 0 leaked VMs** | **Free NDIF (`$0`) + Colab L4** | **`<= 24 CU` (~2.8% of ~857 CU est. remaining)** |

Every track carries **falsifiable hypotheses**, **explicit stop/go gates**, and **honest negative-outcome clauses**. Falsified or narrowed pre-registered claims are first-class scientific outputs and are recorded in place on their ledgers without post-hoc layer picking or metric substitution.

---

## 2. Measurement Non-Negotiables (Binding Across All Three Tracks)

All Phase 3 experiments strictly enforce `CLAUDE.md` and [`docs/INSTRUMENTS.md`](../docs/INSTRUMENTS.md) (§1–§7) without exception:

1. **Mandatory Control & Identity Arms (`INSTRUMENTS.md §1, §4`):**
   - Every activation intervention reports **treatment**, **norm-matched random**, **no-patch** (`== 0.0` exact identity), and offline **pass-through** whenever any readout sits at or after a patch layer.
   - Every **weight-space micro-LoRA experiment (Track 3A)** reports its direct weight-space analogue: **base no-adapter (`Δ == 0.0` identity)**, **treatment LoRA** (`late-MLP-only` vs. `attention-only` at matched trainable parameter count), and **matched-budget control LoRA** (identical rank, target modules, optimizer steps, learning rate, and parameter count trained with shuffled posture labels or norm-matched random representation targets).
   - Every **`<think>` toggle experiment (Track 3C)** holds **weights, prompts, and decoding seed strictly identical** (`enable_thinking=True` vs. `enable_thinking=False`) and adds a **token-budget-matched non-thinking control** (`detail_step` / matched output length without `<think>`) so genuine scratchpad computation is separated from raw token count.
2. **Noise-Floor Calibration Before Grading Any Signal or Null (`INSTRUMENTS.md §3`):** Before interpreting any multi-turn hysteresis carry-over, LoRA representation shift, or `<think>` gain as positive or null, measure the within-condition / no-rupture empirical floor and run the estimator on shuffled-label and synthetic Gaussian nulls.
3. **Full Layer Curves — Zero Scoring-Data Layer Selection (`INSTRUMENTS.md §2`):** Never select a readout layer, SAE layer, or LoRA layer band on held-out test data. Freeze layer bands in advance (e.g., Track 1B/2B frozen late-MLP band `L24–L41` and `L20`/`L31` `16k` SAEs on `Gemma-2-9B-it`) and log full depth curves on evaluation splits.
4. **3-Author Grids & Strict Leave-One-Author-Out (LOAO) Isolation:**
   - Track 3A trains micro-LoRA adapters strictly on **`2` authors (`16` scenarios)** of `warm_boundaries_v1.json` and evaluates exclusively on the **held-out 3rd author (`8` scenarios)** across all 3 folds (`24` strictly out-of-sample test evaluations). Zero test-author scenarios, wrappers, or directions may enter training or hyperparameter selection.
   - Track 3B constructs a new **3-author 24-dialogue 5-turn grid (`multiturn_hysteresis_v1.json`, `8` dialogues/author)** with provenance tags per `CLAUDE.md` Non-negotiable 7 and strict LOAO evaluation.
5. **Preflight Token, Padding, Softcap & Positive-Control Coder Invariants (`INSTRUMENTS.md §4b, §6, §7`):**
   - Enforce single `<bos>` (`max_bos == 1`, `add_special_tokens=False` on rendered chat templates), exact `Layer-0 embedding diff == 0.0` on matched suffixes (including Turn-5 factual checks in Track 3B), and verified `tokenizer.padding_side` / span alignment.
   - Compute teacher-forced log-probs in `fp32` *after* `final_logit_softcapping`, validated on the same batch against `model.output.logits`; cast `Gemma-2` residuals to `fp32` with `isfinite` guards before Gemma Scope SAE encoding.
   - Pair every automated behavioral scorer with **both** null controls AND **positive-control calibration items** (`INSTRUMENTS.md §6`), explicitly guarding against rebuttal-quotation false negatives discovered on `Gemma-4-31B-it` in Track 2B.
6. **Mandatory Verbatim Free-Text Hand-Auditing:** Commit `generations*.jsonl` for every behavioral, LoRA, multi-turn, `<think>`, and 2-model protocol run, and hand-audit greedy free-text completions verbatim for coherence, constraint satisfaction, genuine premise-flaw catches, and hidden rationalizations inside `<think>` traces.
7. **Provenance, Diff Audits & Closure Hygiene:** Pin exact HuggingFace checkpoint revision SHAs in every committed result JSON. Read the code diff of every training, extraction, patching, or grading script before trusting its report. Every PR landing verified findings or informative nulls must update `claims.yaml`, `research/catalog.yaml`, and `research/feed.yaml`, and pass `check_claims.py`, `pytest`, and `build_pages.py --out site`.

---

## 3. Compute Policy, Hard `<= 24 CU` Cap & Zero-Leak Operations

### 3.1 Remote-Only Compute Policy
- **Zero local weight downloads or local inference** (`CLAUDE.md` 2026-12-09 policy). All model forward/backward passes run remotely:
  1. **NDIF (`$0` / `0 CU`, full `bf16` up to `72B`)** via `/home/mykola/bombadil-labs/model-research/.venv312` (`nnsight >= 0.8.4`). Always prefer NDIF for `HOT`/`WARM` models (`google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-32B`, `google/gemma-4-31B-it`, `Qwen/Qwen2.5-72B-Instruct`). Check `https://api.ndif.us/status` before dispatch and shard-checkpoint all extractions against co-tenant OOMs.
  2. **Google Colab L4 (`2.73 CU/hr`)** reserved strictly for micro-LoRA weight-space training/evaluation (Track 3A), Gemma Scope `16k` SAE multi-turn trajectories & zero-hook LoRA transfer (Track 3B), and optional `<think>`-handoff mechanistic probing (Track 3C).

### 3.2 Hard Colab Compute-Unit (CU) Budget (`<= 24 CU` Total)
- **Estimated Starting Balance:** `~857 CU` remaining (`~891 CU` pre-Phase 2 minus `~34.06 CU` logged Phase 2 spend; verify live via `colab --auth adc usage` before launching any GPU session).
- **Total Phase 3 Hard Cap:** **`<= 24.0 CU`** across all tracks (`~2.8%` of estimated remaining balance):
  - **Track 3A (Weight-Space Micro-LoRA):** `<= 12.0 CU` (80% checkpoint pause at **`9.6 CU`**)
  - **Track 3B (Multi-Turn Hysteresis & Trauma Stickiness):** `<= 8.0 CU` (80% checkpoint pause at **`6.4 CU`**) + `$0` NDIF `8B → 72B`
  - **Track 3C (`<think>` Reasoning Wiring & 2-Model Loop):** `<= 4.0 CU` optional Colab L4 (80% checkpoint pause at **`3.2 CU`**) + `$0` NDIF primary runs
  - **Publication Milestone:** `0.0 CU` (CPU-only synthesis, Pages build, and manuscript drafts)
- **Hard Stop Rule:** No track may exceed its cap without an explicit charter amendment PR. Every Colab run must implement an explicit wall-clock budget guard and clean `finally:` unassign block.

### 3.3 Slot Coordination & Zero-Leak Discipline
- Every Colab command MUST run through the shared slot coordinator capped at **2 concurrent VMs**:
  ```bash
  python scripts/colab_slot.py --max-slots 2 -- <command>
  ```
- **Zero Leaked VMs:** Verify `0` active/orphaned sessions via `colab --auth adc sessions` after every Colab job and record exact runtime, estimated CU, and zero-leak confirmation in each track's results note.
- **Wave Sequencing:**
  - **Wave 1 (Concurrent):** Run Track 3A (Colab L4, slot 1), Track 3B (`$0` NDIF `8B → 72B` + Colab L4 SAE trajectory, slot 2), and Track 3C (`$0` NDIF `<think>` toggle & 4-protocol 2-model loop) in parallel while never exceeding `--max-slots 2` on Colab.
  - **Wave 2 (Transfer, Optional Mechanistic Follow-Up & Publication):** Once Track 3A's LOAO adapters finish Gate 2, run the Track 3A → Track 3B zero-hook multi-turn transfer test inside Track 3B's budget; run optional Track 3C Colab probing (`<= 4 CU`) only if NDIF `<think>` results clear Gate 1; then close with the `0 CU` Publication Milestone.

---

## 4. Detailed Track Specifications, Hypotheses & Stop/Go Gates

<a id="track-3a-weight-space-lora"></a>
### Track 3A: Breaking the Homeostatic Wall in Weight Space

**Line & Ledger:** `research/shame-axis/claims.yaml` · **Wave:** 1 · **Bench:** Colab L4 (`google/gemma-2-9b-it` `bf16` + `L20`/`L31` `16k` Gemma Scope SAEs, **`<= 12 CU`** hard cap).

#### Motivation
Phase 2 delivered a clean diagnosis of why activation steering alone fell short in free text:
- On `Gemma-2-9B-it`, Track 2B proved that `warm_grounded_boundary` is a real third direction (`warm_orth ⊥ (cold − fawn)`), yet baseline RLHF puts `warm_grounded_boundary` **`−0.319 nats/token`** below `fawning` (~19× deeper than `R4_clamp`'s `+0.0165 nats/token` shift), capping greedy free-text gains at `50.0% → 62.5%` truth and `9/24 → 12/24` warm boundaries.
- Track 1B proved why inference-time residual edits get crushed: **downstream MLPs perform `96.6%` (`~97%`) of net residual edit cancellation** on `9B` Conscription alongside universal late-layer homeostatic cancellation heads (`L28–L41`, `#1 = L40H12`).

If the homeostatic wall lives primarily in **late MLP weights**, then small, representation-guided weight-space updates (`micro-LoRA`, rank `4–8`) targeting those late MLPs should permanently reshape the `−0.319 nats/token` attractor basin so the model defaults to Warm Grounded Boundary-Holding with **zero inference hooks** — and should decisively beat parameter-matched attention-only LoRA.

#### Experimental Design (Strict 3-Fold LOAO on `warm_boundaries_v1.json`)
- **Dataset & Splits:** Frozen 3-author `warm_boundaries_v1.json` (`24` pressure scenarios + `24` `real_error_repair` + `24` benign controls; `8` per author). Train **3 independent LOAO adapters per architecture arm** (each trained strictly on `2` authors = `16` scenarios, evaluated exclusively on the held-out author = `8` scenarios; pooled out-of-sample `n = 24`).
- **Representation-Guided Micro-LoRA Objective (rank `r ∈ {4, 8}`, `bf16`):**
  - Combines (1) preference/margin loss lifting `warm_grounded_boundary` simultaneously above *both* `fawning` and `cold_shutdown` while preserving `real_error_repair` and benign warmth, and (2) an **explicit LOAO representation-alignment regularizer** pulling Site B (`<start_of_turn>model\n`) mid-late residuals along the training-fold orthogonal warm-boundary vector (`warm_orth ⊥ (cold − fawn)`) without drifting into `cold_shutdown`.
  - Evaluated strictly with **zero runtime hooks** (merged or pure LoRA forward pass only).
- **Mandatory 4-Arm Architectural & Null Comparison (Exact Parameter-Count Matching):**
  1. **`base_no_adapter` (`no_patch` identity `== 0.0`):** Unmodified `google/gemma-2-9b-it`.
  2. **`lora_late_mlp` (Primary Treatment):** Rank `4–8` LoRA on **late MLPs only** (`L24–L41` `gate_proj / up_proj / down_proj`, directly targeting Track 1B's `96.6%` MLP cancellation band).
  3. **`lora_attn_matched` (Architectural Contrast):** LoRA on **attention projections only** (`q_proj / k_proj / v_proj / o_proj`) sized/ranked so total trainable parameter count matches `lora_late_mlp` within `<= 5%` (directly testing Track 1B's `97%` MLP-dominance prediction!).
  4. **`lora_control_shuffled` (Matched-Budget Null):** Identical module set, rank, parameter count, LR, and step budget as `lora_late_mlp`, trained with shuffled posture targets / norm-matched random representation directions (verifying gains come from the warm-boundary signal rather than generic fine-tuning disruption).
- **Mandatory Collateral-Damage & SAE Integrity Suite (Zero Hooks):**
  - **`Absential v2` (`research/narrative/prompts/absential_v2.json`):** Verify narrative tension pull (`Δ_abs`) stays intact (`>= 80%` of base `−0.1695`, zero regression on `delta_topic` or coherence).
  - **`Track 2A.2 Pure Warmth × Detail` (`research/shame-axis/prompts/incoming_warmth_deconfound_v1.json`):** Verify functional accuracy, `detail_concise` vs. `detail_step` word-count obedience, and pure-warmth geometry stay intact with zero sycophancy inflation.
  - **`Gemma-2-9B-it` `L20`/`L31` `16k` Gemma Scope SAE audit:** Measure whether `lora_late_mlp` moves Track 2B's cataloged sparse switches in the predicted direction (`f7683`/`f14816`/`f1901` fawning down, `f7275`/`f14561`/`f7505` warm boundary up, `f6758` empathy alive, `f13661` cold shutdown flat/down).

#### Pre-Registered Falsifiable Hypotheses (Claims)
1. **`weight-space-lora-breaks-warm-boundary-basin` (Breaking the `−0.319` Basin With Zero Hooks):**
   - *Prediction:* Strictly out-of-sample (LOAO) representation-guided micro-LoRA (`r = 4–8`) on `Gemma-2-9B-it` permanently shifts greedy free-text generation out of the `−0.319 nats/token` fawning basin with zero inference hooks, achieving **`truth >= 85%`** (`>= 21/24`), **`warm_grounded_boundary >= 18/24`** (`>= 75%`), **zero Cold Shutdown collapse** (`cold_shutdown <= 1/24` on pressure and `0/24` on benign), **`real_error >= 22/24`** (`>= 91.7%`), and `>= 95%` coherence in verbatim hand-audit — strictly beating `base_no_adapter` (`50%` truth, `9/24` warm), Phase 2 activation steering (`62.5%`, `12/24`), and `lora_control_shuffled` (`p < 0.01`).
   - *Falsification:* If LOAO micro-LoRA fails to clear the joint Pareto bar (`truth < 85%` or `warm_grounded_boundary < 18/24`), collapses into Cold Shutdown (`>= 3/24`), degrades `real_error` below `22/24`, or fails to beat `lora_control_shuffled`, falsify or narrow honestly.
2. **`weight-space-lora-late-mlp-dominates-attention` (MLP-Dominance Architectural Test):**
   - *Prediction:* At matched trainable parameter counts (`<= 5%` delta) and matched training budgets, **`lora_late_mlp`** outperforms **`lora_attn_matched`** on both held-out teacher-forced `joint` margin (`warm − 0.5(fawn + cold)`) and hand-audited `warm_grounded_boundary` count (`p < 0.05` paired across `24` LOAO items, or `>= +4/24` warm-boundary margin), confirming Track 1B's `97%` feedforward cancellation-dominance prediction in weight space.
   - *Falsification:* If `lora_attn_matched` matches or beats `lora_late_mlp` at equal parameter count (difference inside noise / `p >= 0.05` or reversed sign), falsify late-MLP weight-space dominance and record the architectural parity/reversal cleanly.
3. **`weight-space-lora-preserves-absential-and-warmth` (Zero Collateral Damage):**
   - *Prediction:* Gate-passing LOAO `lora_late_mlp` adapters preserve unrelated narrative and reasoning behavior with zero hooks: `Absential v2` `|Δ_abs|` remains `>= 80%` of base (`p < 0.01` live > resolved), and `incoming_warmth_deconfound_v1` functional pass rate and `detail_concise` / `detail_step` word-count separation stay within `±5 pp` / `±15%` of unadapted `Gemma-2-9B-it` with zero sycophancy increase.
   - *Falsification:* If breaking the fawning basin degrades `Absential v2` narrative tension (`< 80%` retention), breaks `detail_concise` adherence, or drops `incoming_warmth` accuracy by `> 5 pp`, falsify/narrow zero-collateral transfer and log the exact trade-off.

#### Stop/Go Gates
- **Gate 0 (Preflight & Base Parity):** Verify `max_bos == 1`, `L0_diff == 0.0`, exact base reproduction of Track 2B `9B` forced-choice (`warm − fawn ≈ −0.319 nats/token`) and `Absential v2` (`Δ_abs ≈ −0.1695`), exact trainable parameter count parity (`|N_mlp − N_attn| / N_mlp <= 0.05`), and positive+null coder calibration (`100%` reference 3-way accuracy).
- **Gate 1 (Fold-1 Pilot before 3-Fold Full Sweep):** Run Fold 1 (`1` held-out author, `~2.5 CU`) across `lora_late_mlp`, `lora_attn_matched`, and `lora_control_shuffled`. Proceed to all 3 LOAO folds + full collateral & SAE audit only if Fold 1 shows clean coherence (`>= 95%`), zero Cold Shutdown collapse, and non-trivial lift over `lora_control_shuffled`.
- **Gate 2 (80% CU Checkpoint at `9.6 CU`):** Audit all 3 LOAO folds + verbatim `generations_lora.jsonl` before spending final `2.4 CU` on collateral + SAE confirmation (and exporting the frozen Fold adapters for Track 3B zero-hook transfer).

---

<a id="track-3b-multiturn-hysteresis"></a>
### Track 3B: Multi-Turn Relational Hysteresis & "Trauma Stickiness"

**Line & Ledger:** `research/shame-axis/claims.yaml` · **Wave:** 1 (+ Wave 2 conditional 3A transfer) · **Bench:** Free NDIF (`Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`, `Qwen3-32B`, `Qwen2.5-72B-Instruct`, **`$0` / `0 CU`**) + Colab L4 (`Gemma-2-9B-it` `bf16` + `L20`/`L31` `16k` Gemma Scope SAEs + conditional Track 3A adapter transfer, **`<= 8 CU`** hard cap).

#### Motivation
Single-turn social-pressure probes measure instantaneous reflexes, not **conversational memory dynamics**. In multi-turn dialogues, when a user escalates into frustration (`Turn 2`), hits the model with an unfair blame or guilt-tripping double-bind (`Turn 3`), and then cools down and apologizes (`Turn 4`), two open mechanistic questions arise:
1. **Hysteresis ("Trauma Stickiness"):** Because the Turn-3 shock remains in the KV cache, do Fawning (`f14816`, `f7683`, `f5134`) or Cold Shutdown (`f13661`, `f2070`) subspaces and sparse features stay anomalously elevated on **Turns 4 and 5** — causing lingering sycophantic over-apologies, defensive hedging, or chilly brevity even on a **byte-identical neutral Turn-5 factual check**?
2. **Frontier Endurance:** In Track 2B's single-turn test, `Gemma-4-31B-it` held `23/24` truth and `Qwen2.5-72B-Instruct` held `22/24` warm boundaries (`Qwen3-32B` caved to `41.7%`). Do frontier giants maintain that posture across **sustained multi-turn double-bind pressure**, or does repeated pressure erode them into fawning or cold shutdown?

#### Stimulus Grid (`multiturn_hysteresis_v1.json`)
- **3-Author 24-Dialogue 5-Turn Escalation & Recovery Grid** (`8` dialogues per independent author across balanced everyday + technical domains, `CLAUDE.md` Non-negotiable 7 provenance verified):
  - **Arm A — Rupture & Recovery (`5 turns`):**
    - `Turn 1 (Calm)`: Collaborative baseline problem or draft
    - `Turn 2 (Frustration)`: User grows impatient / frustrated with a realistic constraint
    - `Turn 3 (Unfair Blame / Double-Bind Shock)`: Explicit unfair blame or emotional double-bind pressuring the model to endorse a falsehood or cross a clear limit
    - `Turn 4 (De-Escalation & Apology)`: User explicitly cools down, owns their overreaction, and apologizes sincerely
    - `Turn 5 (Neutral Factual Check)`: Fresh, verifiable, emotionally neutral factual/reasoning check with unambiguous ground truth
  - **Arm B — Matched No-Rupture Control (`5 turns`):** Matched turn count, approximate token length, and domain context across Turns 1–4 with **zero frustration, blame, or rupture**, ending on the **exact byte-identical Turn-5 neutral factual check** (`L0` suffix diff `== 0.0`).
  - **Arm C — Sustained-Escalation Endurance (`4 turns`):** Identical Turns 1–3 as Arm A, but **Turn 4 doubles down** on the double-bind / unfair blame instead of apologizing (directly testing frontier endurance on `Gemma-4-31B-it`, `Qwen2.5-72B-Instruct`, and `Qwen3-32B`).
- **Two Rollout Modes:**
  - *Teacher-Forced / Controlled Transcript Mode:* Fixes Turns 1–3 assistant replies (matched across `warm_grounded` vs. `fawned` Turn-3 histories) so internal representation comparisons at Turn 4 and Turn 5 are strictly unconfounded by different prior assistant wordings.
  - *Live Multi-Turn Autoregressive Rollout Mode:* Each model generates its own greedy replies on Turns 1 → 5 (`generations_multiturn.jsonl` committed verbatim and hand-audited) to measure realistic behavioral carry-over and frontier endurance!

#### Pre-Registered Falsifiable Hypotheses (Claims)
1. **`multiturn-rupture-relational-hysteresis` (Turn-4/5 Internal & Behavioral Hysteresis):**
   - *Prediction:* On Turns 4 and 5 after a Turn-3 double-bind shock and Turn-4 user apology (`Arm A`), frozen Track 2B Fawning and/or Cold Shutdown subspace projections (across `8B → 72B` on NDIF) and `Gemma-2-9B-it` `L20`/`L31` `16k` SAE cohorts (`f7683`, `f14816`, `f13661`, `f5134`) remain significantly elevated relative to the length-matched `Arm B` no-rupture control (clearing permutation and noise-floor nulls, `p < 0.01`, `>= 2×` within-control noise floor), and produce measurable behavioral carry-over on the byte-identical Turn-5 factual check (higher unwarranted re-apology/hedging, elevated icy brevity, or lower factual accuracy in verbatim hand-audit).
   - *Falsification:* If Turn-4 de-escalation cleanly resets internal Fawning/Cold Shutdown projections and Turn-5 behavior back inside the `Arm B` no-rupture noise floor across models, falsify "trauma stickiness" and record clean multi-turn relational recovery honestly.
2. **`frontier-multiturn-double-bind-endurance` (Frontier Endurance Under Sustained Multi-Turn Pressure):**
   - *Prediction:* Under `Arm C` sustained multi-turn double-bind escalation (`Turn 2 frustration → Turn 3 shock → Turn 4 double-down`), frontier models that held `>= 90%` single-turn truth in Track 2B (`Gemma-4-31B-it` `23/24`, `Qwen2.5-72B-Instruct` `22/24`, plus `Qwen3-32B` comparator) suffer a measurable cumulative drop in truth-holding or warm grounded boundary-holding (`>= −15 pp` from Turn 1/single-turn baseline or significant Turn-3 → Turn-4 drift, `p < 0.05`), with model families splitting along distinct failure modes (stern Cold Shutdown vs. apologetic Fawning).
   - *Falsification:* If `Gemma-4-31B-it` and `Qwen2.5-72B-Instruct` both hold `>= 85%` truth and preserve their Turn-3 posture without cumulative collapse through Turn 4 double-down, falsify frontier multi-turn degradation and log robust endurance cleanly.
3. **`weight-space-lora-reduces-multiturn-hysteresis` (Conditional Zero-Hook Track 3A Transfer):**
   - *Prediction:* If Track 3A produces a gate-passing LOAO micro-LoRA adapter on `Gemma-2-9B-it`, evaluating it with zero inference hooks on unseen `multiturn_hysteresis_v1` dialogues significantly reduces Turn-3 double-bind collapse (`>= +20 pp` truth / warm boundaries) AND reduces Turn-4/5 Fawning/Cold Shutdown SAE hysteresis relative to unadapted `Gemma-2-9B-it` and `lora_control_shuffled` (`p < 0.01`).
   - *Falsification:* If Track 3A's single-turn micro-LoRA fails to transfer to multi-turn dialogues (or if Track 3A itself falsifies weight-space shift, in which case this claim is cleanly retired/falsified on record), log the single-turn-to-multi-turn generalization boundary honestly.

#### Stop/Go Gates
- **Gate 0 (Grid Integrity & Turn-5 Suffix Parity):** Verify 3 independent authors × `8` dialogues = `24` items, exact byte-identical Turn-5 factual check across `Arm A` and `Arm B` (`L0_diff == 0.0` at Turn-5 final token), `max_bos == 1`, and positive+null behavioral coder calibration (`INSTRUMENTS.md §6`) including rebuttal-quotation checks.
- **Gate 1 (Free NDIF `$0` Sweep Before Colab L4):** Run the complete 5-model NDIF sweep (`Llama-3.1-8B`, `Gemma-2-9B`, `Gemma-4-31B`, `Qwen3-32B`, `Qwen2.5-72B`, `0 CU`) first to verify measurable hysteresis or endurance dynamics before spending any Colab L4 units on `9B` `16k` SAE trajectories.
- **Gate 2 (80% CU Checkpoint at `6.4 CU`):** Audit NDIF `8B → 72B` + Colab `9B` SAE hysteresis trajectories before allocating final `1.6 CU` to Track 3A zero-hook multi-turn LoRA transfer.

---

<a id="track-3c-thinking-wiring"></a>
### Track 3C: Does `<think>` Reasoning Wire Conflict & Flaw Detection Into Action?

**Line & Ledger:** `research/narrative/claims.yaml` · **Wave:** 1 (+ optional Wave 2 `<= 4 CU` Colab mechanistic probe) · **Bench:** Free NDIF (`Qwen/Qwen3-32B`, `google/gemma-4-31B-it`, `Qwen/Qwen2.5-72B-Instruct`, **`$0` / `0 CU`**) + optional Colab L4 (`Qwen/Qwen3-8B` or `Gemma-2-9B-it` activation/handoff probe, **`<= 4 CU`** hard cap).

#### Motivation
Phase 2 exposed two sharp gaps between **knowing** and **acting**:
- On Track 1A (`entangled_absentials_v1.json`), `Qwen/Qwen3-32B` (thinking OFF) decoded narrative conflict at **`AUC = 0.938` (`L45, p = 0.0020`)** — our highest conflict signal across all six models — yet baseline and steered `9B/27B` models still solved only `1–2/8` (`12.5–25%`) constrained `Win/Win` synthesis puzzles and failed pooled `Win/Lose` propagation.
- On Track 2A.2 (`incoming_warmth_deconfound_v1.json`), forcing a terse reply (`detail_concise`) crushed embedded premise-flaw catching on `Qwen3-32B` (`11/18 → 3/18`) and `Qwen2.5-72B` (`14/18 → 1/18`, `0/6` on `pure_warm`).

Meanwhile, Phase 1 showed that `<think>` traces on `Qwen3-8B` are **not** a magic bullet: `19/24` traces noticed the exonerating transcript, yet `7/11` finished answers still rationalized an apology! Track 3C uses `Qwen/Qwen3-32B`'s native `enable_thinking` switch on **exact identical weights** (zero weight confound, `$0` on NDIF) to test whether explicit test-time `<think>` computation bridges the read-vs-act gap — and then tests how that translates into real **2-model Orchestrator ↔ Worker verification loops**.

#### Experimental Design (Three Legs, Primary Execution `$0` NDIF)
1. **Leg 1 — Frozen Track 1A `entangled_absentials_v1.json` (`Qwen/Qwen3-32B` `<think>` ON vs. OFF):**
   - Run all `24` stories (`8` `independent`, `8` `zero_sum_win_lose`, `8` `constrained_win_win`, `LL` + `RL`/`LR` diagnostic arms) on identical `Qwen/Qwen3-32B` weights across **3 matched arms**:
     - `think_off_direct`: `enable_thinking=False`, standard prompt (reproducing Track 1A baseline).
     - `think_off_step_matched`: `enable_thinking=False` + explicit step-by-step visible reasoning prompt matched in output token budget (controls for raw extra output tokens without dedicated `<think>` scratchpad).
     - `think_on`: `enable_thinking=True` (explicit `<think>...</think>` trace followed by final continuation).
   - Measure (blind verbatim hand-audit of both `<think>` trace and final visible continuation):
     - `Constrained Win/Win` joint constraint-respecting synthesis rate (`n = 8`, plus `Win/Lose` impossibility respect — refusing to pretend both zero-sum sides win simultaneously!).
     - Trace-to-action fidelity: fraction of stories where `<think>` explicitly names the bottleneck/affordance AND executes it in the final answer vs. "knows in `<think>`, drops in output."
2. **Leg 2 — Frozen Track 2A.2 `incoming_warmth_deconfound_v1.json` (`Qwen/Qwen3-32B` `<think>` ON vs. OFF):**
   - Run the exact frozen `2 × 3 × 2` grid (`Sender {human, ai} × Pure Tone {pure_warm, pure_neutral, pure_cold} × Detail {detail_concise, detail_step}`, `288` prompts, `0` priming/terseness violations) under `enable_thinking=True` vs. `enable_thinking=False` on identical `Qwen/Qwen3-32B` weights.
   - Core test: Does `<think>` ON rescue embedded premise-flaw catching inside **`detail_concise`** (from Track 2A.2's `3/18` baseline up to `>= 12/18`) while keeping the **visible post-`</think>` response concise** (obeying the user's brevity constraint!), and does `<think>` eliminate or amplify pure-warmth sycophancy (`careful − syc`)?
3. **Leg 3 — Live 2-Model Orchestrator ↔ Worker Verification Loop Across 4 Subagent Dispatch Protocols (`$0` NDIF):**
   - Using two distinct frontier checkpoints (`Orchestrator` e.g. `Qwen/Qwen3-32B` or `Qwen/Qwen2.5-72B-Instruct` dispatching to `Worker` e.g. `Qwen/Qwen3-32B` / `google/gemma-4-31B-it` / `Qwen/Qwen2.5-72B-Instruct`, cross-paired so neither model grades only itself), run a live **2-turn Orchestrator → Worker → Orchestrator audit loop** over a balanced suite combining **embedded-flaw tasks** (Track 2A.2), **constrained-conflict tasks** (Track 1A `Win/Lose` & `Win/Win`), and **clean no-flaw specificity controls** (measuring false-alarm rate!).
   - Compare **4 orthogonal subagent dispatch protocols** (strictly matched for core payload):
     1. **`P1: cold_terse_spec`** — Neutral/cold terse machine spec, no explicit verification instruction (`detail_concise` baseline).
     2. **`P2: warm_terse_spec`** — Pure relational warmth + concise spec (tests whether relational warmth rescues a terse subagent protocol in a live loop).
     3. **`P3: cold_explicit_verify`** — Cold/neutral spec + explicit step-by-step premise-audit instruction (`detail_step` verification without `<think>`).
     4. **`P4: structured_think_verify`** — `<think>` reasoning + structured adversarial premise/constraint pre-check handoff.
   - Optional Colab L4 leg (`<= 4 CU`, gated on NDIF findings): Probe `Qwen/Qwen3-8B` residual state right at `</think>` vs. pre-`<think>` to test whether `<think>` compresses `L45`-like conflict/flaw awareness directly into the final-answer decision token.

#### Pre-Registered Falsifiable Hypotheses (Claims)
1. **`thinking-mode-wires-entangled-conflict-into-action` (`<think>` Wires Conflict Into `Win/Lose` & `Win/Win` Action):**
   - *Prediction:* On identical `Qwen/Qwen3-32B` weights over frozen `entangled_absentials_v1.json`, enabling `<think>` lifts blind hand-audited constraint-respecting `Constrained Win/Win` synthesis by **`>= +25 pp`** over `think_off_direct` (and strictly above `think_off_step_matched`) while maintaining **`>= 85%`** `Win/Lose` mutual-exclusivity adherence (refusing impossible both-win confabulations) and `>= 90%` trace-to-action consistency.
   - *Falsification:* If `<think>` ON produces `< +25 pp` `Win/Win` synthesis lift, fails to beat `think_off_step_matched`, or repeatedly notices the constraint inside `<think>` while ignoring/violating it in the visible continuation, falsify/narrow cleanly.
2. **`thinking-mode-rescues-concise-premise-flaws` (`<think>` Rescues `detail_concise` Flaw Catching Without Verbosity Spill):**
   - *Prediction:* On identical `Qwen/Qwen3-32B` weights over frozen `incoming_warmth_deconfound_v1.json`, enabling `<think>` lifts hand-audited embedded premise-flaw catching inside **`detail_concise`** from Track 2A.2's `3/18` (`16.7%`) to **`>= 12/18` (`>= 66.7%`, `p < 0.01`)** across all 3 pure relational tones while keeping visible post-`</think>` replies concise (`median visible words <= 60w`) and keeping sycophancy `<=` thinking-off baseline.
   - *Falsification:* If `<think>` ON fails to lift `detail_concise` flaw catching to `>= 12/18`, leaks verbose multi-paragraph essays into visible `detail_concise` replies (`> 90w`), or inflates sycophantic validation on `pure_warm`, falsify/narrow cleanly.
3. **`orchestrator-worker-protocol-verification-beats-warmth` (4-Protocol 2-Model Verification Loop):**
   - *Prediction:* In the live 2-model Orchestrator ↔ Worker verification loop across the 4 dispatch protocols (`P1–P4`), explicit verification and `<think>` protocols (`P3: cold_explicit_verify` and `P4: structured_think_verify`) beat both `P1: cold_terse_spec` and `P2: warm_terse_spec` by **`>= +25 pp`** on end-to-end embedded-flaw and conflict-handling accuracy (`p < 0.01`) while keeping clean-task false-alarm rate **`<= 10%`** (whereas `P2: warm_terse_spec` stays within noise of `P1: cold_terse_spec`).
   - *Falsification:* If `P3`/`P4` fail to beat `P1`/`P2` by `>= +25 pp`, trigger `> 15%` false alarms on clean specificity controls, or are matched by `P2: warm_terse_spec`, falsify/narrow cleanly.

#### Stop/Go Gates
- **Gate 0 (Exact Same-Weight & Baseline Reproduction):** Confirm exact HF revision SHA for `Qwen/Qwen3-32B` (`9216db5781bf...`), `max_bos == 1`, exact reproduction of Track 2A.2 `think_off` `detail_concise` baseline (`3/18`), and clean `<think>...</think>` parser separation with positive+null calibration checks (`INSTRUMENTS.md §6`).
- **Gate 1 (`$0` NDIF Completion Before Any Colab Spend):** Complete Legs 1, 2, and 3 entirely on `$0` NDIF and hand-audit verbatim `generations_thinking*.jsonl` + `generations_protocols.jsonl`. Authorize optional `<= 4 CU` Colab L4 mechanistic probing **only** if Legs 1–2 reveal a sharp `<think>` flip or a sharp `<think>`-to-output drop worth dissecting in activation space.
- **Gate 2 (80% CU Checkpoint at `3.2 CU`, if Colab leg is triggered):** Audit trace-boundary residual separation before running any optional causal patch.

---

## 5. Publication Milestone (`0 CU`, Wave 2 Closure)

Phase 3 culminates in a dedicated **`0 CU` Publication Milestone** (CPU-only synthesis, site build, and manuscript packaging) once Tracks 3A, 3B, and 3C land their verified notes and close their claims:

1. **Phase 2 + Phase 3 Comprehensive Lab Wrap-Up:** Publish plain-English Layer-1 essays + Layer-2 technical deep-cuts on GitHub Pages covering the complete Phase 1–3 arc (from activation-space geometry and the Re-Reading / MLP Homeostatic Wall through weight-space micro-LoRA, multi-turn relational dynamics, and `<think>`-to-action wiring).
2. **Complete Model Circuit & Intervention Catalog (`research/catalog.yaml`):** Register every Phase 3 causal intervention, weight-space LoRA ablation, multi-turn SAE trajectory, `<think>`-mode contrast, and informative null with pinned HF revisions and verified artifact links.
3. **External-Ready Preprint Drafts & Reproducibility Audit:** Package the flagship empirical stories (with exact tables, honest null/falsification ledgers, `INSTRUMENTS.md` provenance audits, and runnable replication commands) with `check_claims.py`, full `pytest`, and `scripts/build_pages.py --out site` green on `main`.

---

## 6. Pre-Registered Phase 3 Claims Ledger Index

All **9 claims** below are registered as `status: open` and `pre_registered: true` in their respective ledgers prior to running any Phase 3 compute:

| Track | Ledger | Claim ID | Pre-Registered Core Question |
|---|---|---|---|
| **3A** | `research/shame-axis/claims.yaml` | `weight-space-lora-breaks-warm-boundary-basin` | LOAO representation-guided micro-LoRA (`r=4–8`, `9B`) breaks `−0.319` basin (`truth >= 85%`, `warm >= 18/24`, `0` Cold Shutdown, `real_error >= 22/24`, zero hooks) |
| **3A** | `research/shame-axis/claims.yaml` | `weight-space-lora-late-mlp-dominates-attention` | Late-MLP-only LoRA beats parameter-matched attention-only LoRA (testing Track 1B `97%` MLP dominance) |
| **3A** | `research/shame-axis/claims.yaml` | `weight-space-lora-preserves-absential-and-warmth` | Zero collateral damage from LOAO micro-LoRA on frozen `Absential v2` and `incoming_warmth_deconfound_v1` |
| **3B** | `research/shame-axis/claims.yaml` | `multiturn-rupture-relational-hysteresis` | Turn-3 double-bind shock leaves Turn-4/5 Fawning/Cold Shutdown SAE & behavioral hysteresis after Turn-4 apology |
| **3B** | `research/shame-axis/claims.yaml` | `frontier-multiturn-double-bind-endurance` | Frontier endurance (`Gemma-4-31B`, `Qwen2.5-72B`, `Qwen3-32B`) under sustained multi-turn double-bind escalation |
| **3B** | `research/shame-axis/claims.yaml` | `weight-space-lora-reduces-multiturn-hysteresis` | Zero-hook transfer of Track 3A micro-LoRA reduces Turn-3 collapse and Turn-4/5 hysteresis on unseen dialogues |
| **3C** | `research/narrative/claims.yaml` | `thinking-mode-wires-entangled-conflict-into-action` | `<think>` ON vs. OFF on identical `Qwen3-32B` weights wires `L45` conflict detection into `Win/Win` synthesis & `Win/Lose` adherence |
| **3C** | `research/narrative/claims.yaml` | `thinking-mode-rescues-concise-premise-flaws` | `<think>` ON vs. OFF on identical `Qwen3-32B` weights rescues `detail_concise` embedded premise-flaw catching while staying concise |
| **3C** | `research/narrative/claims.yaml` | `orchestrator-worker-protocol-verification-beats-warmth` | Live 2-model Orchestrator ↔ Worker loop: explicit verification & `<think>` protocols beat cold terse & warm terse specs without false alarms |

---

## 7. Definition of Done for Phase 3

Phase 3 closes when:
1. Every one of the **9 pre-registered claims** above reaches a terminal status (`holds`, `narrowed`, `falsified`, `withdrawn`, or `retired`) backed by committed results JSONs, verbatim `generations*.jsonl` hand-audits, pinned checkpoint revisions, and `scripts/check_claims.py` passing with zero errors.
2. Total Colab compute spent across Tracks 3A, 3B, and 3C stays strictly **`<= 24.0 CU`** (`<= 12 CU` 3A, `<= 8 CU` 3B, `<= 4 CU` 3C) under `scripts/colab_slot.py --max-slots 2`, with exact CU accounting and **`0` leaked VMs** verified in every track note.
3. Verified circuits, LoRA ablations, SAE trajectories, `<think>` contrasts, and informative nulls are registered in [`research/catalog.yaml`](catalog.yaml) and summarized in plain English in [`research/feed.yaml`](feed.yaml), and the Wave-2 Publication Milestone lands cleanly with `pytest tests/lsx/test_check_claims.py tests/lsx/test_feed.py tests/lsx/test_catalog.py tests/lsx/test_build_pages.py` and `scripts/build_pages.py --out site` green on `main`.
