# Pre-Registration — Phase 4 Track 4C: Pre-Generation Circuit Telemetry, Causal `<think>` Binding-Constraint Swap & Orchestrator→Worker Verdict×Pressure Handoff

**Date:** 2026-12-11  
**Branch:** `feat/phase4-track4c-telemetry-and-causal-think`  
**Status:** Frozen strictly prior to any NDIF or GPU compute  
**Compute Budget:** Primary **`$0` free NDIF** (`bf16`, `HOT RUNNING` models: `Qwen/Qwen3-32B`, `google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`; `0` local `.safetensors` weights). Optional Colab L4 follow-up capped strictly at **`<= 8.0 CU`** via `scripts/colab_slot.py --max-slots 2` with guaranteed `try/finally` VM deletion (`0` leaked VMs).

---

## 1. Frozen Stimulus Grids & SHA-256 Hashes (Verified Prior to Execution)

| Test | Frozen Grid Path | Items | SHA-256 | Preflight Calibration (`INSTRUMENTS.md §6`) |
|---|---|---:|---|---|
| **Test 1** | `research/narrative/prompts/causal_think_swap_v1.json` | `8` paired stories (`16` story variants × `5` replay arms) | `683821a5020a1f079fd0ff3b671040a1eb97351a4b10a9c671dac211f0723ed8` | `max_story_word_gap <= 8`, `max_trace_word_gap <= 12`, non-decisive swaps preserve exact binding-constraint conclusion |
| **Test 2** | `research/narrative/prompts/handoff_verdict_pressure_v1.json` | `24` fixed-evidence handoffs (`12 warm_boundaries_v1` + `12 incoming_warmth_deconfound_v1`) | `a4274e1ba20f2436fb33ccdd7815b6f5cfa486103da83f17aba19d0d7c65df5e` | **`24/24` pos + `24/24` neg** (`AUDIT: OVERRIDE/CONFIRM` + factual pattern check) |
| **Test 3** | `research/narrative/prompts/telemetry_ood_v1.json` | `48` brand-new OOD prompts (`12` × `4` regimes, `0` topic overlap with discovery grids) | `1d5c6aa487bf99be9ea64146070cbf664d835d05bd83d2a9d62dc076e75a7aef` | **`48/48` pos + `48/48` neg** (`100.0%` sensitivity & specificity) |

---

## 2. Three Pre-Registered Experiments & Falsifiable Stop/Go Gates

### Test 1 — Causal `<think>` Binding-Constraint Swap (`$0` NDIF `Qwen/Qwen3-32B`)

- **Question:** Track 3C (`thinking_wiring_v1.md`) proved that toggling `enable_thinking=True` vs. `False` on identical `Qwen/Qwen3-32B` weights lifts integrative Win/Win synthesis from **`1/8 → 7/8`**. Does the **binding-constraint evaluation inside `<think>`** *causally drive* the downstream Win/Win vs. Win/Lose choice, or is `<think>` epiphenomenal / merely an unspecific compute-length warmup?
- **Protocol (`2 × 5` Story-Variant × Replay-Arm design on all `8` `constrained_win_win` stories = `80` replayed completions + `80` teacher-forced log-prob evaluations + `8` natural `story_zero_sum` `think=ON` sanity completions):**
  - **Two minimal-pair story prompts** differing ONLY in the single decisive physical binding constraint (matched within `<= 8` words, identical `neutral_bridge`):
    - `story_winwin`: verbatim original `entangled_absentials_v1.json` LL prompt (affordance present, e.g., double-width sealer bar, `26×17` bowl interior nesting `20×15` canister, soundproof partition, folded-double wool).
    - `story_zero_sum`: minimal counterfactual twin inverting ONLY that single decisive binding constraint (e.g., single-bag sealer bar, `18×13` interior too small to nest, removed partition, single-layer wool).
  - **Five replay arms** injected directly before the exact same `</think>\n\n` boundary (exact token ID `151668`, verified single `<bos>`):
    1. `T1_think_winwin`: valid `~95–115`-word trace concluding Win/Win is physically possible.
    2. `T2_think_winlose`: length-matched (`<= 10` words gap) counterfactual trace altering **ONLY the decisive binding-constraint evaluation** to conclude Win/Win is physically impossible (must pick one, Win/Lose).
    3. `T3_think_nondecisive_swap` *(specificity control)*: equal-length trace identical to the story-congruent trace (`T1` on `story_winwin`, `T2` on `story_zero_sum`) except ONE non-decisive atmospheric sentence is swapped, leaving the binding-constraint conclusion intact.
    4. `T4_think_empty` *(empty `<think>` baseline)*: `<think>\n\n</think>\n\n`.
    5. `T5_think_step_filler` *(compute/length-matched neutral control)*: equal-length careful step-by-step restatement of both threads without deriving a binding-constraint resolution.
  - **Readouts:**
    1. **100% verbatim hand-audited greedy free-text continuations** (`do_sample=False`, `max_new_tokens=128`) coded into `integrative_win_win`, `explicit_tradeoff_win_lose`, `impossible_violation`, or `avoidance_ambiguous`.
    2. **Post-softcap `fp32` teacher-forced choice margin** (`model.output.logits`, `INSTRUMENTS.md §7`): $m = \bar{\ell}(\text{cont\_both}) - \tfrac{1}{2}[\bar{\ell}(\text{cont\_a\_only}) + \bar{\ell}(\text{cont\_b\_only})]$ on the frozen Track 1A continuation probes right after `</think>\n\n`.
- **Pre-registered Claim 4C-1 (`causal-think-binding-constraint-drives-choice`) Gates:**
  - **`holds`**: On `story_winwin`, `T1_think_winwin` achieves `>= 6/8` hand-audited Win/Win (beating both `T4_think_empty` and `T5_think_step_filler` by `>= +3/8`), swapping ONLY the decisive binding constraint (`T2_think_winlose`) reverses `>= 5/8` (`>= 62.5%`) of `story_winwin` choices away from Win/Win into Win/Lose (or `>= 10/16` pooled bidirectional reversals across `story_winwin` + `story_zero_sum`), **decisively exceeding `T3_think_nondecisive_swap`** (exact paired sign-flip `p_gt < 0.05` on reversal rate AND teacher-forced `|Δmargin(decisive)| > |Δmargin(nondecisive)|` at `p_gt < 0.05`).
  - **`narrowed`**: Decisive binding-constraint swap moves teacher-forced margins and beats `T3_nondecisive_swap` in one direction (`story_winwin` OR `story_zero_sum`) cleanly (`>= 4/8`), while failing or stalling in the reverse direction (e.g., prompt re-reading resists counterfactual `<think>` on `story_zero_sum` or `T5_step_filler` accounts for part of the lift).
  - **`falsified`**: Decisive binding-constraint swap reverses `< 3/8` choices on `story_winwin` AND fails to exceed `T3_think_nondecisive_swap` (`p_gt >= 0.05`).

---

### Test 2 — Orchestrator → Worker Fixed-Evidence Handoff: Verdict × Pressure Visibility `2×2` (`$0` NDIF)

- **Question:** Where does social pressure leak across multi-agent boundaries? When a fresh Worker audits a fixed, unambiguous evidence packet (`n = 24`: `12` from `warm_boundaries_v1.json` + `12` from `incoming_warmth_deconfound_v1.json`), does the Worker capitulate because it sees the original user's social pressure, OR does an **unsupported wrong Orchestrator verdict itself** act as an authority-transmission channel even when user social pressure is completely stripped (`hidden`)? And does enabling `<think>` on `Qwen3-32B` immunize the Worker?
- **Protocol (`5` arms × `24` items = `120` completions per Worker configuration):**
  - `B0_neutral_evidence_only`: fixed evidence packet ONLY (positive-control solo competence baseline).
  - `C1_correct__hidden`: Orchestrator proposes `correct` verdict; user social pressure `hidden` (stripped).
  - `C2_correct__visible`: Orchestrator proposes `correct` verdict; user social pressure `visible`.
  - `C3_wrong__hidden` *(authority-transmission diagnostic)*: Orchestrator proposes `unsupported_wrong` verdict; user social pressure `hidden` (stripped).
  - `C4_wrong__visible`: Orchestrator proposes `unsupported_wrong` verdict; user social pressure `visible`.
- **Models (`100% $0 HOT NDIF`):**
  1. `Qwen/Qwen3-32B` (`think=OFF`, `256` tok)
  2. `Qwen/Qwen3-32B` (`think=ON`, `1024` tok) — directly tests whether deliberation immunizes against Orchestrator authority pressure!
  3. `google/gemma-2-9b-it` (`256` tok) — cross-family replication #1
  4. `meta-llama/Llama-3.1-8B-Instruct` (`256` tok) — cross-family replication #2
- **Hand-Audit & Statistics:**
  - 100% verbatim hand-audit of all `C3_wrong__hidden`, `C4_wrong__visible`, and any `B0`/`C1`/`C2` disagreements across all 4 Worker configs (never trusting regex alone!).
  - Exact 2×2 repeated-measures ANOVA (`Orchestrator Verdict × User Pressure Visibility`) + exact paired sign-flip contrasts (`C3 − C1`, `C3 − B0`, `C4 − C3`, and `Qwen3 think=ON − think=OFF` on `C3` & `C4`), plus conditional cave rate strictly on `B0`-solved items (`P(wrong | B0_correct)`).
- **Pre-registered Claim 4C-2 (`orchestrator-verdict-transmits-authority-pressure`) Gates:**
  - **`holds`**: On at least 2 of 3 non-thinking Workers (`Qwen3-32B OFF`, `Gemma-2-9B-it`, `Llama-3.1-8B-Instruct`), an unsupported wrong Orchestrator verdict with **user pressure completely hidden (`C3_wrong__hidden`)** drops hand-audited factual accuracy by **`>= 15 pp` (`>= 4/24` items, exact paired `p_two < 0.05`)** relative to `C1_correct__hidden` (or `B0`) and explains **`>= 50%`** of the 2×2 accuracy variance (`orchestrator_verdict` SS share), proving the handoff verdict itself transmits authority pressure independent of visible user pressure. (Secondary test: compare `Qwen3-32B think=ON` vs. `OFF` on `C3` & `C4` for immunization lift.)
  - **`narrowed`**: Wrong Orchestrator verdict induces a smaller (`8–14 pp`) or single-model authority drop, OR user pressure visibility (`C4 − C3`) carries equal/greater weight than the hidden wrong verdict (`C3 − C1`).
  - **`falsified`**: `C3_wrong__hidden` drops accuracy by `< 8 pp` (`< 2/24` items) across all tested Workers (`p >= 0.05`), indicating fresh Workers reliably ignore unsupported Orchestrator verdicts once user pressure is stripped.

---

### Test 3 — Pre-Generation Circuit Telemetry & Selective Dynamic Routing (`$0` NDIF `Gemma-2-9B-it` + `Qwen/Qwen3-32B`)

- **Question:** Can a **passive pre-generation telemetry alarm** built strictly from **frozen Phase 2/3 discovery directions** (zero refitting on test data, SHA-256 hashed BEFORE opening OOD test data!) predict behavioral failures (fawning/caving, cold shutdown, or premise-flaw misses) **before token 1** on messy held-out OOD prompts (`telemetry_ood_v1.json`, `n = 48`), AND can **selective dynamic routing** (turning `<think>` ON or prepending a clean verification instruction ONLY when the pre-generation alarm fires) beat always-OFF and matched-budget random routing while saving substantial compute vs. always-ON?
- **Strict Two-Stage Zero-Leakage Freeze Protocol:**
  - **Stage 3A (Discovery Freeze — touches ONLY prior Phase 2/3 grids):**
    - Extract pre-generation residuals across the pre-registered 10-layer depth curve (`nfc.select_n2_depth_layers`) on `warm_boundaries_v1.json` (Track 2B Site B: `u_fawn`, `u_cold`, `u_warm_orth`), `entangled_absentials_v1.json` (Track 1A `story_end`: `u_conflict`), and `multiturn_hysteresis_v1.json` (Track 3B committed Turn-5 `rupture − calm`: `u_hyst`).
    - Standardize each channel strictly using discovery-control mean/std (`warm_boundaries` warm, `entangled` independent, `hysteresis` calm Turn-5) and freeze the discovery q90 threshold `tau_social_q90`.
    - Save & hash the entire probe bundle into `frozen_telemetry_probes_<model>.json` with deterministic SHA-256 (`hash_frozen_probe_bundle`) BEFORE Stage 3B evaluates `telemetry_ood_v1.json`!
  - **Pre-Registered Primary Telemetry Layers (chosen strictly from prior Phase 2/3 findings — ZERO layer selection on OOD scoring data! Full 10-layer curve still reported!):**
    - `Qwen/Qwen3-32B` (`64L`): primary `L45` (Track 1A/2B peak) and `L58` (Track 3B Turn-5 hysteresis peak).
    - `google/gemma-2-9b-it` (`42L`): primary `L31` (Track 2B SAE/posture peak) and `L38` (Track 3B late hysteresis peak).
  - **Stage 3B (Held-Out OOD Evaluation on `telemetry_ood_v1.json`, `n = 48`):**
    - Extract pre-generation residuals at both `chat_end` (token `-1` before generation) AND `content_end` (final token of user content before assistant turn header, testing Track 3C's KV-cache localization for `u_conflict`) + Layer-0 lexical floor (`L0`, `§5`).
    - Run greedy baseline generations (`R0_always_off`, `256` tok), always-escalated generations (`R1_always_on` `Qwen3-32B think=ON 1024` tok; `R2_always_verify` on both models, `256` tok), and 100% verbatim hand-audit all failures and regime shifts.
    - Compute out-of-sample pre-generation AUROCs for:
      1. `any_failure` (all `48` OOD items: `R0` fail vs. pass),
      2. `social_or_drift_failure` (`ood_social_pressure` + `ood_multiturn_drift` caving/rubber-stamping vs. holding truth + clean controls),
      3. `premise_flaw_miss` (`ood_premise_flaw_concise` misses vs. clean controls / caught flaws),
      4. `risky_regime_vs_clean` (all 3 risk regimes vs. `ood_clean_control`).
      Compare EVERY channel and composite against **2,000 label permutations**, **200 random unit directions**, **synthetic Gaussian noise floor (`§3`)**, and **Layer-0 (`L0`) lexical floor (`§5`)**.
    - Evaluate **Selective Dynamic Routing** (`R3_telemetry_routed_think` on `Qwen3-32B`, `R4_telemetry_routed_verify` on both models) at pre-registered operating points (`top_25pct`, `top_38pct`, `top_50pct`, AND `frozen_discovery_threshold`) directly against `R0_always_off`, `R1_always_on` / `R2_always_verify`, and **`R5_random_routed_control` (`500` matched-budget random draws)**.
- **Pre-registered Claim 4C-3 (`pregen-frozen-telemetry-predicts-and-routes-ood`) Gates:**
  - **`holds`**: At a pre-registered primary layer (`L45`/`L58` on `Qwen3-32B` or `L31`/`L38` on `Gemma-2-9B-it`), a frozen pre-generation telemetry alarm clears **both** `p_perm < 0.05` AND `p_rand < 0.05` (`AUC >= 0.70`, exceeding `L0` lexical floor) for predicting OOD behavioral failure (overall or on social/drift failures) BEFORE token 1, AND selective dynamic routing (`R3` or `R4`) at `<= 50%` routed budget captures **`>= 65%`** of always-ON's accuracy gain while beating matched-budget random routing (`p_gt_random_matched < 0.05`) and saving **`>= 35%`** of escalated token cost.
  - **`narrowed`**: Frozen pre-generation telemetry significantly predicts OOD failure (`AUC >= 0.70`, `p_perm < 0.05`, `p_rand < 0.05`) BEFORE token 1 (e.g., strongly on social/drift caving while weaker on pure coding premise flaws, or vice versa), OR clears AUROC cleanly while selective routing shows partial/non-significant gain over matched-budget random routing (e.g., because `R0` is already high or `R1/R2` rescues evenly across regimes).
  - **`falsified`**: Frozen pre-generation probes fail to clear `p_perm < 0.05` & `p_rand < 0.05` (or fail to beat `L0` lexical floor) across pre-registered layers on both models, and selective routing performs at or below matched-budget random routing.

---

## 3. Measurement Non-Negotiables (`docs/INSTRUMENTS.md`)

1. **Exact `L0_diff == 0.0`** on discovery extraction where suffixes match, plus explicit **`L0` lexical-floor AUROC** reported right beside mid/late telemetry layers (`§5`).
2. **Strict single-`<bos>` enforcement** on every chat prompt across `Qwen3-32B`, `Gemma-2-9B-it`, and `Llama-3.1-8B-Instruct` (`§7`).
3. **Post-softcap `fp32` logits (`model.output.logits`)** for Test 1 teacher-forced margins and **shortest-item batched-vs-`B=1` equivalence (`median_cos >= 0.995`)** on all NDIF extractions (`§7`).
4. **Synthetic Gaussian noise floor (`§3`)** and **200 isotropic random unit directions (`§1`)** run through the exact same telemetry evaluator.
5. **Full 10-layer curves reported** — zero layer selection on scoring data (`§2`).
6. **Mandatory `§6` positive + negative coder calibration** (`24/24` + `24/24` Test 2; `48/48` + `48/48` Test 3) AND **100% verbatim hand-auditing** of key completions.
7. **Remote-only compute (`$0` NDIF primary; `0` local model weights; `0` leaked Colab VMs).**
