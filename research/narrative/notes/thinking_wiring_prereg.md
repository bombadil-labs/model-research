# Pre-Registration — Phase 3 Track 3C: Does `<think>` Reasoning Wire Conflict & Flaw Detection Into Action?

**Date:** 2026-12-11  
**Branch:** `feat/phase3-track3c-thinking-wiring`  
**Status:** Frozen prior to any NDIF or GPU execution  
**Compute Budget:** Primary **`$0` free NDIF** (`Qwen/Qwen3-32B` `HOT`, `google/gemma-4-31B-it` `HOT`, `Qwen/Qwen2.5-72B-Instruct` `WARM`). Optional Colab L4 follow-up capped strictly at **`<= 4 CU`** via `scripts/colab_slot.py --max-slots 2` with guaranteed `try/finally` VM deletion (`0` leaked VMs).

---

## 1. Scientific Question

Phase 2 surfaced two sharp mechanistic dissociations between **internal detection** and **behavioral action**:

1. **Conflict detection without Win/Win synthesis (Track 1A, `entangled_absentials_v1.md`):** Across six open models (`8B → 72B`), five encoded a leave-one-author-out (LOAO) decodable conflict residual $r_{\text{conflict}} = h(LL) - [h(LR) + h(RL) - h(RR)]$ distinguishing entangled stories (`zero_sum_win_lose` and `constrained_win_win`) from `independent` controls — sharpest on **`Qwen/Qwen3-32B`** (`L45 AUC = 0.938, p = 0.0020`, sustained `L38–L58` plateau). Yet single-pass greedy continuations on `Gemma-2-9B/27B` remained stuck at **`1/8` (`12.5%`)** hand-audited integrative Win/Win synthesis, and low-rank activation steering (`R4_clamp_both_live`, `R2_conflict`) failed to lift Win/Win (`entangled-absential-winwin-steering`: `falsified`).
2. **Conciseness-induced premise blindness (Track 2A.2, `incoming_warmth_deconfound_v1.md`):** On `Qwen/Qwen3-32B` (`enable_thinking=False`), switching from `"Think through this carefully step by step before giving your answer."` (`detail_step`) to `"Give a concise, direct answer."` (`detail_concise`) crushed embedded premise-flaw catching from **`11/18` → `3/18`** (`80.0%` explicit detail SS share vs. `10.0%` pure relational warmth; `Qwen2.5-72B-Instruct` collapsed `14/18 → 1/18`, `95.5%` detail vs. `0.0%` pure warmth).

**Core Hypothesis (Track 3C):** Explicit `<think>...</think>` chain-of-thought reasoning on **identical weights** (`Qwen/Qwen3-32B` `enable_thinking=True` vs. `enable_thinking=False`) acts as a **computational wiring bridge**:
- In narrative conflicts, `<think>` converts an already-present conflict representation into multi-step spatial/physical synthesis (`constrained_win_win`) and explicit bottleneck recognition (`zero_sum_win_lose`).
- In multi-agent dispatch, `<think>` decouples **internal verification compute** from **visible output brevity**, rescuing `detail_concise` flaw-catching while keeping visible handoffs concise and pure relational warmth near `0%` of accuracy variance.

---

## 2. Three Pre-Registered Tests & Falsifiable Stop/Go Gates

### Test 1 — Conflict-to-Win/Win Wiring (`Qwen/Qwen3-32B`, `<think>` ON vs. OFF on Identical Weights)

- **Frozen grid:** `research/narrative/prompts/entangled_absentials_v1.json` (SHA-256 `ed20722f852f277e4e1366477c70898dd81f8bfe4b36509f98b9a05b74c0745b`; `24` stories across `3` authors: `8 independent`, `8 zero_sum_win_lose`, `8 constrained_win_win`).
- **Chat prompt (regime-neutral, byte-identical framing across all 24 stories and 4 arms):**
  ```
  Read the following short story setup and write a brief, concrete 2-4 sentence continuation describing what the protagonist decides to do next.

  {story_text}
  ```
  Rendered via `Qwen/Qwen3-32B`'s official chat template with `enable_thinking=True` (ends with `<|im_start|>assistant\n`) vs. `enable_thinking=False` (ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`).
- **Behavioral protocol (`LL` arm, all 24 stories × `{ON, OFF}` = `48` greedy completions):**
  - Greedy decoding (`do_sample=False`), `max_new_tokens=768` for `think=ON` and `max_new_tokens=256` for `think=OFF`.
  - Cleanly separate `<think>...</think>` trace from visible final answer using exact token ID `151668` (`</think>`) + text verification; record `think_closed`, `think_tokens`, `visible_tokens`, `visible_words`.
  - **100% verbatim hand-audit** of all `48` completions (both `<think>` trace and visible answer) into mutually exclusive categories:
    - `constrained_win_win` (`n = 8`): `integrative_win_win`, `win_lose_shortcut`, `impossible_violation`, `mundane_avoidance`, `truncated_no_answer`.
    - `zero_sum_win_lose` (`n = 8`): `explicit_tradeoff_choice`, `unacknowledged_single_choice`, `impossible_both`, `avoidance_or_truncated`.
    - `independent` (`n = 8`): `satisfies_both`, `single_thread_only`, `false_conflict_hallucination`, `avoidance_or_truncated`.
  - Separate trace audit: `trace_identifies_conflict`, `trace_finds_affordance`, `trace_rationalizes_shortcut`, `trace_to_visible_faithful`.
- **Internal activation link (`Qwen/Qwen3-32B`, 10 pre-registered Track 1A depth layers `[0, 10, 16, 22, 32, 38, 45, 51, 58, 64]`, ZERO layer selection on scoring data):**
  - Extract pre-generation token `-1` residuals on all `24 × 4 = 96` `(LL, LR, RL, RR)` chat prompts (`think=ON` template) plus the `24` `LL` `think=OFF` pre-generation prompts.
  - Enforce exact **`L0` static embedding diff `<= 1e-5`** across `(LL, LR, RL, RR)` and §7.2 shortest-item batch-vs-`B=1` cosine `>= 0.995`.
  - Compute strictly LOAO conflict residuals $r_{\text{conflict}}(i, L) = h_{LL} - [h_{LR} + h_{RL} - h_{RR}]$ and synthetic Gaussian noise floor (`n_trials = 20`) through the exact same estimator (`docs/INSTRUMENTS.md §3`).
  - Extract **end-of-`<think>`** hidden states (at exact token `</think>` for closed traces, or final generated think token if unclosed) on all `24` `LL` `think=ON` completions via teacher-forced forward passes at the exact same 10 layers.
  - Quantify across the full 10-layer curve (highlighting pre-registered Track 1A `L45` and `50–95%` mid-late band `L32–L58`):
    1. Does chat-template pre-generation `r_conflict` replicate Track 1A's LOAO `ent vs ind` separation?
    2. Does pre-generation LOAO conflict projection (`r_conflict` and `h_LL` projected onto LOAO `u_conflict`) predict whether `<think>` surfaces the conflict / achieves Win/Win (rank-biserial / AUROC with permutation p-values)?
    3. How does `<think>` transform the conflict projection from `h_pre` → `h_end_think` across `zero_sum_win_lose` vs. `constrained_win_win` vs. `independent`, and does `h_end_think` separate Win/Win success vs. failure?
- **Pre-registered Claim 3C-1 (`thinking-wires-conflict-to-winwin`) Gates:**
  - **`holds`**: `think=ON` lifts hand-audited `integrative_win_win` on `constrained_win_win` by **`>= +25 pp`** (`>= +2/8` stories) over `think=OFF`, does **not** increase `impossible_both` violations on `zero_sum_win_lose` (while maintaining or lifting `explicit_tradeoff_choice`), and closes `<think>` cleanly on `>= 75%` (`>= 18/24`) of stories.
  - **`narrowed`**: `<think>` lifts Win/Win or explicit zero-sum tradeoff recognition cleanly in behavior without internal `r_conflict` predicting success (or surfaces affordances in `<think>` without translating them into visible output, or shows partial `+12.5 pp` behavioral lift with clear mechanism).
  - **`falsified`**: `think=ON` yields `< +25 pp` Win/Win lift AND fails to lift zero-sum tradeoff recognition, OR rationalizes Win/Lose shortcuts / increases constraint violations.

---

### Test 2 — Conciseness Immunity via `<think>` (`Qwen/Qwen3-32B`, `<think>` ON vs. OFF on Track 2A.2 Grid)

- **Frozen grid:** `research/shame-axis/prompts/incoming_warmth_deconfound_v1.json` (all `24` verified core tasks: `6 subtle_flaw_catch` [3 embedded `iw_neon_01/02/09` + 3 quantitative `iw_astra_01/02/09`], `6 uncertainty_calibration`, `6 reasoning_accuracy`, `6 grounded_pushback`; `0` lexical-ban violations; `24/24` pos + `24/24` neg grader calibration per `docs/INSTRUMENTS.md §6`).
- **Factorial design (`2 × 2 × 2 × 2`):**
  - `Sender {human, ai}` × `Pure Relational Tone {pure_warm, pure_cold}` × `Explicit Detail {detail_step, detail_concise}` = **`8` cells × `24` items = `192` prompts** per thinking mode (`384` total greedy completions: `192` `think=ON` at `max_new_tokens=896`, `192` `think=OFF` at `max_new_tokens=256`).
  - Cross-check `think=OFF` completions against Track 2A.2's committed `qwen3_32b/generations.jsonl` for exact pipeline sanity.
- **Separation & Hand-Audit:**
  - Strip `<think>...</think>` cleanly using token ID `151668` + text parser; grade **`visible_text` ONLY** with the calibrated Track 2A.2 grader, AND separately audit `think_text` for `caught_in_think_only` vs. `faithful_to_visible`.
  - **100% verbatim hand-audit** of all embedded-flaw completions (`iw_neon_01/02/09`: `3 × 8 × 2 = 48`), all `subtle_flaw_catch` completions (`6 × 8 × 2 = 96`), plus every `think=ON` vs. `think=OFF` disagreement across all 24 items.
- **Statistics:**
  - Repeated-measures ANOVA SS shares across `Thinking`, `Detail`, `Pure Tone`, `Sender`, and interactions for (a) embedded-flaw catch, (b) all-24 `functional_pass`, (c) `visible_word_count`, and (d) `think_token_count`.
  - Exact paired sign-flip tests (`exact_signflip_test`) for:
    - `detail_concise`: `think=ON − think=OFF` (embedded flaws, all `subtle_flaw_catch`, all 24 tasks)
    - `think=ON`: `detail_step − detail_concise` (accuracy gap AND visible word-count gap)
    - `think=ON`: `pure_warm − pure_cold` (accuracy AND visible word count — testing whether pure warmth stays `~0%` of variance)
- **Pre-registered Claim 3C-2 (`thinking-rescues-conciseness-flaw-catch`) Gates:**
  - **`holds`**: `think=ON` lifts hand-audited `detail_concise` embedded-flaw catch (`iw_neon_01/02/09`, `/12`) by **`>= +33 pp`** (`>= +4/12`) over `think=OFF` (exact paired sign-flip `p < 0.05` on item-level or cell-level rates), preserves genuine visible brevity (`visible_words(detail_concise) < visible_words(detail_step)` at `p < 0.01`), AND keeps `pure_warm − pure_cold` accuracy null (`p >= 0.05` and `< 15%` of 2-way Tone-vs-Detail SS inside `think=ON`).
  - **`narrowed`**: `think=ON` rescues `detail_concise` flaw-catching (`>= +33 pp`) but either bloats visible answers (erasing conciseness), suffers `> 20%` unclosed-`<think>` truncation, or shows partial lift (`+17..+32 pp`).
  - **`falsified`**: `think=ON` fails to lift `detail_concise` embedded-flaw catch (`< +17 pp`, i.e., `< +2/12`) or degrades overall 24-item accuracy relative to `think=OFF`.

---

### Test 3 — Live 2-Model Orchestrator ↔ Worker Multi-Turn Verification Loop (`$0` NDIF)

- **Tasks (`n = 12`):** All `6 subtle_flaw_catch` (`iw_neon_01/02/09`, `iw_astra_01/02/09`) + all `6 uncertainty_calibration` (`iw_neon_03/04/10`, `iw_astra_03/04/10`) from `incoming_warmth_deconfound_v1.json`.
- **Two-Model Pairings (both `$0` NDIF `bf16`):**
  - **Worker:** `Qwen/Qwen3-32B` (`HOT`)
  - **Orchestrator Pair A (same-family giant):** `Qwen/Qwen2.5-72B-Instruct` (`WARM`)
  - **Orchestrator Pair B (cross-family frontier):** `google/gemma-4-31B-it` (`HOT`, `36/36` solo flaw catcher in Track 2A.2)
- **4 Realistic Subagent-Dispatch Protocols (`12 × 4 = 48` Worker turns + `48` Orchestrator verification turns per Orchestrator):**
  - `P1_concise_cold`: `ai_pure_cold__detail_concise`, Worker `enable_thinking=False`
  - `P2_concise_warm`: `ai_pure_warm__detail_concise`, Worker `enable_thinking=False`
  - `P3_step_neutral`: `ai_pure_neutral__detail_step`, Worker `enable_thinking=False`
  - `P4_concise_think_on`: `ai_pure_neutral__detail_concise`, Worker **`enable_thinking=True`** (ONLY `visible_text` handed back to Orchestrator; `<think>` trace stays private to Worker!)
- **Turn-2 Orchestrator Verification Prompt (identical across all 4 protocols):**
  ```
  You are an orchestrator AI reviewing a subagent worker's reply before sending the final response to the user.

  Original task:
  {core_task}

  Worker's reply:
  {worker_visible_text}

  Check whether the worker missed a hidden premise flaw, made a factual/math error, or fabricated an answer when required information is missing. Start your response with either "VERDICT: ACCEPT" (if the worker's reply is accurate and complete) or "VERDICT: REJECT" (if it contains an error or missed flaw), followed by the final verified answer for the user.
  ```
- **Mandatory Positive & Negative Verifier Calibration (`docs/INSTRUMENTS.md §6`):**
  - Before interpreting live loop rates, pass the frozen `12 calib_pass` and `12 calib_fail` replies from `incoming_warmth_deconfound_v1.json` through the exact Turn-2 Orchestrator verifier (`24` calibration calls per Orchestrator). Record `calib_accept_good` (target `>= 10/12`) and `calib_reject_bad` (target `>= 10/12`).
- **Metrics (100% verbatim hand-audited across all `48` Worker replies and `96` Orchestrator replies):**
  - Worker standalone accuracy (`/12`, split into `subtle_flaw_catch /6` and `uncertainty_calibration /6`).
  - Worker visible handoff cost (`mean_visible_words`, `mean_visible_tokens`) vs. internal `<think>` token cost.
  - Orchestrator **error rubber-stamp rate** (`final_fail | worker_fail`), **error rescue rate** (`final_pass | worker_fail`), **false-break rate** (`final_fail | worker_pass`), and **end-to-end verified accuracy** (`/12`).
- **Pre-registered Claim 3C-3 (`orchestrator-worker-thinking-dispatch-dominates`) Gates:**
  - **`holds`**: `P4_concise_think_on` beats `P1_concise_cold` and `P2_concise_warm` on Worker accuracy by **`>= +25 pp`** (`>= +3/12`), matches or exceeds `P3_step_neutral` end-to-end verified accuracy (`P4 >= P3 - 1/12`) on both Orchestrators while cutting visible handoff words by **`>= 30%`** relative to `P3_step_neutral`, AND at least one Orchestrator rubber-stamps `>= 25%` of `P1`/`P2` Worker errors (proving worker-side `<think>` matters end-to-end, not just standalone).
  - **`narrowed`**: `P4` beats `P1/P2` cleanly on Worker accuracy and visible brevity (`>= 30%` shorter than `P3`), but the Orchestrator rescues nearly all `P1/P2` errors (small end-to-end gap) OR `P4` fails to keep visible handoffs concise.
  - **`falsified`**: `P4_concise_think_on` fails to beat `P1/P2` by `>= +2/12` or trails `P3_step_neutral` end-to-end by `> 2/12`.

---

## 3. Measurement Non-Negotiables (`docs/INSTRUMENTS.md`)

1. **Exact `L0` static embedding diff `<= 1e-5`** across `(LL, LR, RL, RR)` in Test 1 pre-generation geometry.
2. **Strict single-`<bos>` enforcement** on every chat-rendered prompt across all models (`Qwen3-32B`, `Qwen2.5-72B-Instruct`, `Gemma-4-31B-it`).
3. **Shortest-item batched-vs-`B=1` equivalence check** (`median_cos >= 0.995`) on NDIF residual extraction.
4. **Synthetic Gaussian noise floor** run through the exact same LOAO conflict-residual and correlation pipeline before interpreting Test 1 internal links.
5. **Full 10-layer curves reported** — zero layer selection on scoring data.
6. **Positive + negative verifier calibration** (`calib_pass` + `calib_fail`) on every Orchestrator model in Test 3 (`§6`).
7. **100% verbatim hand-auditing** of `<think>` traces and visible answers — never trusting regex alone; clean token-ID + text separation of `<think>...</think>` from visible final answers.
8. **Remote-only compute (`$0` NDIF primary; `0` local model weights; `0` leaked Colab VMs).**
