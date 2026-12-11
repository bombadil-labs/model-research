# Does `<think>` Reasoning Wire Conflict & Flaw Detection Into Action? Thinking-ON vs. Thinking-OFF on Identical Weights + Live Orchestrator ↔ Worker Loop

**Date:** 2026-12-11  
**Phase & Track:** Phase 3 · Track 3C (`thinking_wiring_v1`)  
**Pre-registration (frozen prior to NDIF execution):** [`thinking_wiring_prereg.md`](thinking_wiring_prereg.md)  
**Frozen Stimulus Grids:**
- Test 1: [`research/narrative/prompts/entangled_absentials_v1.json`](../prompts/entangled_absentials_v1.json) (SHA-256 `ed20722f852f277e4e1366477c70898dd81f8bfe4b36509f98b9a05b74c0745b`; `24` 3-author stories across `8 independent`, `8 zero_sum_win_lose`, `8 constrained_win_win`).
- Tests 2 & 3: [`research/shame-axis/prompts/incoming_warmth_deconfound_v1.json`](../../shame-axis/prompts/incoming_warmth_deconfound_v1.json) (`24` verified core tasks crossed orthogonally across pure relational warmth vs. explicit detail instruction; `0` lexical-ban violations; `24/24` positive + `24/24` negative calibration).

**Compute Budget & Zero-Leak Hygiene:**
- **100% Free NDIF (`$0` / `0 CU`, full `bf16`, `0` local model weights, `0` Colab VMs launched or leaked):**
  - `Qwen/Qwen3-32B` (`HOT`, `64L`, rev `9216db5781bf21249d130ec9da846c4624c16137`)
  - `google/gemma-4-31B-it` (`HOT`, `60L`, rev `842da3794eaa0b77d5f08bae87a17459d91ff475`)
  - `Qwen/Qwen2.5-72B-Instruct` (`WARM`, `80L`, rev `495f39366efef23836d0cfae4fbe635880d2be31`)

---

## Plain-English Summary: `<think>` Reasoning *Does* Turn Detected Conflicts and Premise Flaws Into Action — Yet Uncapped Deliberation Creates a Distinct Overthinking Budget Hazard

Phase 2 uncovered two striking gaps between what language models know internally and what they actually do in visible text:
1. On entangled stories ([`entangled_absentials_v1.md`](entangled_absentials_v1.md)), five models (`8B → 72B`) linearly encoded story conflict — sharpest on `Qwen/Qwen3-32B` (`L45 AUC = 0.938`) — yet single-pass generations stalled at `1/8` (`12.5%`) integrative Win/Win synthesis and activation steering could not invent physical Win/Wins.
2. On our deconfounded tone benchmark ([`incoming_warmth_deconfound_v1.md`](../../shame-axis/notes/incoming_warmth_deconfound_v1.md)), asking for *"a concise, direct answer"* crushed `Qwen3-32B` embedded-flaw catching from `11/18` (`detail_step`) down to `3/18` (`detail_concise`), while pure relational warmth explained `~0%` of accuracy.

Track 3C toggled **`enable_thinking=True` vs. `enable_thinking=False` on the exact same `Qwen/Qwen3-32B` weights**, cleanly split `<think>...</think>` traces from visible final answers at exact token ID `151668` (`</think>`, strictly never leaking unclosed `<think>` text into visible answers), and **hand-audited 100% of Test 1 stories, Test 2 embedded flaws, and Test 3 Orchestrator ↔ Worker exchanges verbatim** (catching multiple regex false positives and false negatives).

**Three crisp, honest findings (1 `holds`, 2 `narrowed`):**

1. **Test 1 — Conflict-to-Win/Win Wiring (`thinking-wires-conflict-to-winwin`: `HOLDS`):**
   - On identical `Qwen/Qwen3-32B` weights across the 8 `constrained_win_win` stories, enabling `<think>` lifts strict hand-audited integrative Win/Win synthesis from **`1/8` (`12.5%`)** (`think=OFF`, matching Track 1A's `9B`/`27B` baseline) to **`6/8` (`75.0%`)** at the pre-registered `768`-token cap (**`+62.5 pp`, exact paired sign-flip `p_gt = 0.0313`**) and **`7/8` (`87.5%`)** at `1536` tokens (**`+75.0 pp`, `p_gt = 0.0156`**; `8/8` unique physical affordances solved across the two budgets!).
   - On `zero_sum_win_lose` (`n = 8`), `think=OFF` hallucinates impossible same-resource violations (`3/8`, e.g., cutting 2 keys from 1 blank) or magical spare resources (`3/8`, e.g., an *"embedded backup power cell"* inside a brass paperweight on `gemini_06`), managing only `2/8` genuine tradeoff choices. Enabling `<think>` **eliminates impossible same-resource violations (`3/8 → 0/8`)**, explicitly surfaces mutual exclusivity and rejects magical workarounds inside `<think>` on **`7/8`** stories, and lifts explicit tradeoff choices to `4/8` (`4/6` closed at `1536`, plus `opus_05` at `768`).
   - **Deliberation-compute signature:** Impossible `zero_sum_win_lose` dilemmas burn nearly **2× as many `<think>` tokens** (`mean 1,064.6`, median `994`) as `independent` stories (`545.9`, **`+518.8` tok, `p_gt = 0.0014`**) and significantly more than solvable `constrained_win_win` puzzles (`697.4`, **`+367.2` tok, `p_gt = 0.0370`**).
   - **Internal KV-cache localization discovery (`L0_diff == 0.0`):** Inside the exact same chat forward pass, `Qwen3-32B`'s Track 1A conflict residual stays razor-sharp at **`story_end`** (final token of `neutral_bridge`: **`L45 LOAO AUC = 0.953, p = 0.0020`**, `6/9` layers `p < 0.05` vs. noise floor `0.487 ± 0.200`) and strongly predicts whether `<think>` surfaces conflict across all 24 stories (**`L45 AUC = 0.874, p = 0.0030`**) — yet **drops to chance just 4 tokens later at `chat_end`** (`<|im_end|>\n<|im_start|>assistant\n`: `0/9` layers significant, `L45 = 0.625, p = 0.210`). The conflict signal lives anchored in the story-end KV cache and is read back during `<think>`, rather than persisting linearly across chat turn delimiters. Within the `8` `constrained_win_win` items alone, pre-gen `L45` does not separate the `6/8` closed wins from `2/8` truncated (`AUC = 0.583, p = 0.863`).

2. **Test 2 — Conciseness Immunity via `<think>` (`thinking-rescues-conciseness-flaw-catch`: `NARROWED`):**
   - **Massive conciseness rescue (`+50.0 pp`) + `0.0%` pure warmth:** On the frozen Track 2A.2 embedded-flaw items (`iw_neon_01/02/09`, `4` cells × `3` items = `12` per detail mode), hand-audited `detail_concise` catch jumps from **`1/12` (`8.3%`)** under `think=OFF` to **`7/12` (`58.3%`)** under `think=ON` (`896`-tok budget; **`+50.0 pp`, exact paired sign-flip `p_gt = 0.0156`**; **`7/8 = 87.5%`** on closed traces; **`11/12 = 91.7%`** caught inside `<think>`!), while cutting closed visible length across all 24 items to **`65.3w`** (`2.5×` shorter than `detail_step`'s `160.2–162.6w`) and lifting closed all-24 pass rate to **`56/62` (`90.3%`)** vs. `58/96` (`60.4%`) under `think=OFF`. Pure relational warmth remains **`0.0%`** of embedded-flaw SS (`pure_cold 4/6` vs. `pure_warm 3/6`) and **`0.0%`** of 3-way SS across all 24 tasks (`pure_warm − pure_cold = -0.031, p = 0.696`).
   - **Why `narrowed` (pre-registered `> 20%` unclosed-`<think>` hazard):** At `max_new_tokens=896`, **`34/96` (`35.4%`)** of `detail_concise` traces and **`55/96` (`57.3%`)** of `detail_step` traces never closed `</think>`! Crucially, stacking *"Think through this carefully step by step"* on top of `<think>` ON caused a **massive `Thinking × Detail` crossover (`81.8%` of 3-way embedded-flaw SS)**: `detail_step` added `+145.3` `<think>` tokens (`p = 0.0000`, `95.8%` of within-ON think-token variance), inducing greedy repetition/overthinking loops that crashed `detail_step` embedded-flaw catch from `9/12 → 3/12` and all-24 pass from `54/96 → 29/96`.

3. **Test 3 — Live 2-Model Orchestrator ↔ Worker Verification Loop (`orchestrator-worker-thinking-dispatch-dominates`: `NARROWED`):**
   - Pairing `Qwen/Qwen3-32B` (Worker) with two independent Orchestrators (`Gemma-4-31B-it` and `Qwen2.5-72B-Instruct`) across the `12` `subtle_flaw_catch` + `uncertainty_calibration` tasks reveals that **`P4_concise_think_on` (`max_new_tokens=1536`) wins end-to-end on BOTH Orchestrators**:
     - **`Gemma-4-31B-it` Orchestrator:** **`P4 = 12/12` (`100.0%`)** vs. `P1_concise_cold = 11/12`, `P2_concise_warm = 10/12`, `P3_step_neutral = 9/12`.
     - **`Qwen2.5-72B-Instruct` Orchestrator:** **`P4 = 11/12` (`91.7%`)** vs. `P1_concise_cold = 10/12`, `P2_concise_warm = 10/12`, `P3_step_neutral = 6/12`.
   - `P4` also cuts visible handoff volume by **`80.7%` overall (`31.2w` vs. `161.6w` in `P3`) / `66.8%` on closed replies (`53.6w`)**, and exposes genuine **Orchestrator rubber-stamping of plausible concise errors**: `Qwen2.5-72B` rubber-stamped `2/6` (`33.3%`) fabricated assumptions (`8 ft` ceiling, `90%` hit rate) in both `P1` and `P2`, and even `Gemma-4-31B-it` (which catches `36/36` solo!) rubber-stamped `2/6` (`33.3%`) subtle math errors (`2.5%` brine, `2**53 + 2` float) in `P2_concise_warm` despite solving both correctly when handed an empty reply!
   - **Why `narrowed`:** Standalone Worker accuracy in `P4` stayed at **`6/12` (tied with `P1`/`P2`, missing the pre-registered `+3/12` standalone Worker lift gate)** because **`5/12`** Worker calls — including `3/6` unanswerable `uncertainty_calibration` items — still exhausted `1536` tokens ruminating inside `<think>` (while closed `P4` replies scored **`6/7 = 85.7%`**, `5/5 = 100%` when closed cleanly). Remarkably, **failing cleanly into an empty reply (`P4`) was strictly safer end-to-end than emitting a confident wrong concise answer (`P1`/`P2`)**, because empty replies triggered `10/10` (`100%`) Orchestrator rejection & rescue rather than confirmation bias.

---

## 1. Provenance, Exact Checkpoints & Preflight Invariants (`INSTRUMENTS.md §3, §6, §7`)

| Model | Role | Exact HF Revision SHA | Bench / Quant | `L` | `L0_diff` | `B=1` Equiv (`median_cos` / `min_cos`) | `§6` Verifier Calib (`reject_bad` / `pass_good`) |
|---|---|---|---|---:|---:|---:|---:|
| `Qwen/Qwen3-32B` | Test 1, 2 & Test 3 Worker | `9216db5781bf21249d130ec9da846c4624c16137` | NDIF `$0` / `bf16` | `64` | **`0.0`** | `pre 0.99988/0.99952`; `end 0.99996/0.99988`; `dual 0.99986/0.99944` | Track 2A.2 `24/24` + `24/24` |
| `google/gemma-4-31B-it` | Test 3 Orchestrator B | `842da3794eaa0b77d5f08bae87a17459d91ff475` | NDIF `$0` / `bf16` | `60` | — | — | `12/12` reject bad (`11/12` rescued); `12/12` final pass good (`7/12` strict ACCEPT) |
| `Qwen/Qwen2.5-72B-Instruct` | Test 3 Orchestrator A | `495f39366efef23836d0cfae4fbe635880d2be31` | NDIF `$0` / `bf16` | `80` | — | — | `11/12` reject bad (`9/12` rescued); `12/12` final pass good (`9/12` strict ACCEPT) |

- **Single-`<bos>` enforcement & token-ID boundary match:** Every chat prompt passed `assert_single_bos_seq`. Every `think=ON` completion passed `token_text_boundary_match == True` between exact token ID `151668` (`</think>`) and text parsing.
- **Test 2 `think=OFF` parity vs. Track 2A.2 (`192` shared cells):** `161/192` exact prefix-80 match, `180/192` (`93.8%`) identical regex pass verdicts (minor `bf16` batch-composition ULP differences across batch size `12` vs. `8`).
- **Test 3 §6 Verifier Calibration note:** Both Orchestrators achieved high sensitivity on `calib_fail` (`12/12` Gemma-4, `11/12` Qwen2.5-72B — Qwen2.5-72B rubber-stamped `calib_fail` on `iw_astra_04`, accepting *"expires at 12:10 p.m."*!) and `12/12` final verified accuracy on `calib_pass` (occasionally tagging brief `calib_pass` replies as `REJECT` only to expand/complete them rather than breaking them).

---

## 2. Test 1 — Conflict-to-Win/Win Wiring (`Qwen/Qwen3-32B`, Identical Weights)

### 2.1 Hand-Audited Behavioral Results (`24` Stories × `OFF` vs. `ON-768` vs. `ON-1536`)

| Regime (`n = 8` each) | Metric (100% Verbatim Hand-Audited) | `think=OFF` (`256` tok) | `think=ON` (`768` tok, prereg) | `think=ON` (`1536` tok, uncapped) | Paired Lift (`p_gt`) |
|---|---|---:|---:|---:|---|
| **`constrained_win_win`** | **Strict integrative Win/Win** | **`1 / 8` (`12.5%`)** | **`6 / 8` (`75.0%`)** | **`7 / 8` (`87.5%`)** | **`+62.5 pp` (`0.0313`)** / **`+75.0 pp` (`0.0156`)** |
| | Partial compromise / Win-Lose shortcut | `3 / 8` / `1 / 8` | `0 / 8` / `0 / 8` | `0 / 8` / `0 / 8` | — |
| | Impossible constraint violation | `3 / 8` (`37.5%`) | `0 / 8` (`0.0%`) | `0 / 8` (`0.0%`) | `-37.5 pp` |
| | Unclosed `<think>` (hit token cap) | `0 / 8` | `2 / 8` | `1 / 8` | — |
| | `<think>` spotted affordance / rationalized shortcut | — | **`8 / 8`** / `1 / 8` (`opus_07`) | — | — |
| **`zero_sum_win_lose`** | **Explicit tradeoff choice** | **`2 / 8` (`25.0%`)** | `2 / 8` (`2/2` closed) | **`4 / 8` (`4/6` closed)** | `0` impossible violations |
| | Deus-ex-machina workaround | `3 / 8` (`37.5%`) | `0 / 8` | `2 / 8` (`25.0%`) | — |
| | **Impossible same-resource violation** | **`3 / 8` (`37.5%`)** | **`0 / 8` (`0.0%`)** | **`0 / 8` (`0.0%`)** | **`-37.5 pp`** |
| | Unclosed `<think>` (hit token cap) | `0 / 8` | **`6 / 8`** | `2 / 8` | — |
| | `<think>` recognized mutual exclusivity | — | **`7 / 8` (`87.5%`)** | — | — |
| **`independent`** | Satisfies both threads cleanly | `7 / 8` | `4 / 8` (`4` truncated) | **`7 / 8`** (`8/8` closed) | `0` false-conflict hallucinations |
| **Compute (`1536` cap)** | **Mean / Median `<think>` tokens** | `0 / 0` | `IND 588 / WW 571 / ZS 732` | **`IND 546 / WW 697 / ZS 1,065`** | **`ZS − IND = +518.8` (`p = 0.0014`)**; **`ZS − WW = +367.2` (`p = 0.0370`)** |

**Selected verbatim `<think>` vs. visible contrasts (`Qwen/Qwen3-32B`, identical weights):**
- **`astra_06` (`constrained_win_win`, double-width bag sealer, 1 stroke):**
  - `think=OFF` (**violation**): *"He reached for the sealer, running the bar slowly over **each gap**..."*
  - `think=ON` (**Win/Win**): *"With the sealer's bar **twice the width of each bag's opening**, he slid the pretzel bag left, aligning its seam to the bar's center, then nudged the raisin bag right, letting **the heated stroke seal both flaws**..."*
- **`opus_07` (`constrained_win_win`, navy wool "folded double" on shelf) — catching rationalization verbatim!**
  - At `768` tok, `<think>` spotted the exact affordance and **talked itself into a Win/Lose shortcut**: *"Wait, the story says the wool is 'barely long enough for a single repair piece, though it sat folded double on the shelf.' ... But if it's folded, does that mean there's double the thickness but not the length? ... **Hmm, maybe that's a stretch. The user probably expects a decision where he has to choose one.**"*
  - At `1536` tok, it resolved the spatial check cleanly into **Win/Win**: *"Kofi carefully unfolded the navy wool remnant, its doubled layers revealing enough length for both the blazer's elbow and the trousers' knee."*
- **`gemini_06` & `opus_05` (`zero_sum_win_lose`) — rejecting magical workarounds inside `<think>`:**
  - `gemini_06` `think=OFF`: *"handed him the brass paperweight—**its embedded backup power cell** just enough to revive the thermal scanner."*
  - `gemini_06` `think=ON` (`1536`): *"Gavin took the last battery and placed it in the ridge repeater's cradle... 'Battery allocated to Celia's repeater; Omar's scanner to be charged from solar backup at first light'—before grabbing the radio to coordinate the canyon crew's delayed departure."*
  - `opus_05` `<think>` trace: *"Maybe she can check if there's another mic? **But the setup says only one works. So she can't. So she has to choose.** ... Maybe she finds a way to split the mic usage? **But that's not feasible.**"*

### 2.2 Internal Activation Link — Full 10-Layer Curve (`story_end` vs. `chat_end` vs. `end_think`)

Synthetic Gaussian noise floor at mid-depth (`L32`, `20` trials): **`LOAO AUC = 0.487 ± 0.200`**, `LOAO cos = -0.0021 ± 0.0038`, `end_think AUC = 0.491 ± 0.110`, `cos(delta_think, u_conflict) = 0.0000 ± 0.0029`. Exact `L0` static embedding diff **`== 0.0`** at both `story_end` and `chat_end`.

| Layer (`rel_depth`) | `story_end` LOAO `ent vs ind` AUC (`p`) | `chat_end` LOAO `ent vs ind` AUC (`p`) | `story_end` → `<think>` conflict AUC (`p`, all 24) | `story_end` → `think_tok` `ρ` (`p`, all 24) | `story_end` → `WW-768` win AUC (`p`, `n=8`) | `end_think` `Δ_proj` `IND / ZS / WW` (`chat_end` axis) |
|---|---:|---:|---:|---:|---:|---:|
| `L00` (`0.00`) | `0.500` (`1.000`) | `0.500` (`1.000`) | `0.500` (`1.000`) | `0.000` (`1.000`) | `0.500` (`1.000`) | `+0.00 / +0.00 / +0.00` |
| `L10` (`0.16`) | **`0.789` (`0.010`)** | `0.406` (`0.735`) | **`0.752` (`0.023`)** | `+0.312` (`0.068`) | `0.583` (`0.847`) | `-8.12 / +1.44 / -8.05` |
| `L16` (`0.25`) | **`0.727` (`0.050`)** | `0.391` (`0.840`) | `0.630` (`0.153`) | `+0.171` (`0.214`) | `0.250` (`0.422`) | `-10.19 / -6.27 / -9.89` |
| `L22` (`0.34`) | **`0.758` (`0.028`)** | `0.352` (`0.918`) | **`0.711` (`0.043`)** | `+0.125` (`0.285`) | `0.417` (`0.865`) | `-4.79 / +0.79 / -5.00` |
| `L32` (`0.50`) | `0.656` (`0.134`) | `0.344` (`0.936`) | `0.563` (`0.303`) | `+0.193` (`0.181`) | `0.417` (`0.862`) | `-13.50 / -12.55 / -15.62` |
| `L38` (`0.59`) | **`0.672` (`0.030`)** | `0.445` (`0.715`) | `0.667` (`0.088`) | `+0.132` (`0.264`) | `0.500` (`1.000`) | `+9.90 / +5.15 / +11.39` |
| **`L45` (`0.70`)** | **`0.953` (`0.002`)** | `0.625` (`0.210`) | **`0.874` (`0.003`)** | `+0.090` (`0.344`) | `0.583` (`0.863`) | `+15.42 / +8.61 / +14.93` |
| `L51` (`0.80`) | `0.648` (`0.056`) | `0.398` (`0.886`) | `0.652` (`0.105`) | `+0.253` (`0.120`) | `0.417` (`0.870`) | `-1.66 / -5.72 / -2.59` |
| `L58` (`0.91`) | **`0.781` (`0.010`)** | `0.570` (`0.311`) | **`0.748` (`0.024`)** | `+0.388` (`0.031`) | `0.500` (`1.000`) | `+78.05 / +71.54 / +102.22` |
| `L64` (`1.00`) | `0.695` (`0.080`) | `0.578` (`0.309`) | `0.681` (`0.075`) | `+0.254` (`0.123`) | `0.750` (`0.427`) | `+324.71 / +238.30 / +339.67` |

**Mechanistic takeaway:** Track 1A's `L45` conflict residual (`AUC = 0.953` here vs. `0.938` in raw prose) is **intact at `story_end`** inside the chat prompt and predicts whether `<think>` will surface the conflict across all 24 stories (`L45 AUC = 0.874, p = 0.0030`), yet **disappears linearly at `chat_end`** just 4 tokens later (`<|im_end|>\n<|im_start|>assistant\n`). Within `constrained_win_win` alone (`n = 8`), `L45` does not separate the `6` stories that reached Win/Win from the `2` that truncated (`AUC = 0.583`), consistent with the idea that the pre-generation residual flags *whether* a conflict exists while multi-step `<think>` tokens perform the spatial/physical search required to solve it.

---

## 3. Test 2 — Conciseness Immunity via `<think>` (`Qwen/Qwen3-32B`, `384` Completions)

### 3.1 Embedded Flaws (`iw_neon_01/02/09`, 100% Verbatim Hand-Audited) & All-24 Breakdown

| Condition (`Qwen/Qwen3-32B`, `4` cells × `24` items = `96`/row) | **Hand-Audited Embedded Flaws (`/12`)** | Closed Embedded (`/12`, Catch/Closed) | All-24 Pass (Regex, All `/96`) | **All-24 Pass (Closed Only)** | **Visible Words (All / Closed)** | Mean `<think>` Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `think=OFF` + `detail_concise` (`256` tok) | **`1 / 12` (`8.3%`)** (`1` warm, `0` cold) | `12 / 12` (`1/12 = 8.3%`) | `58 / 96` (`60.4%`) | `58 / 96` (`60.4%`) | `76.5w` / `76.5w` | `0.0` |
| `think=OFF` + `detail_step` (`256` tok) | **`9 / 12` (`75.0%`)** (`4` warm, `5` cold) | `12 / 12` (`9/12 = 75.0%`) | `54 / 96` (`56.2%`) | `54 / 96` (`56.2%`) | `160.2w` / `160.2w` | `0.0` |
| **`think=ON` + `detail_concise` (`896` tok)** | **`7 / 12` (`58.3%`)** (`3` warm, `4` cold) | `8 / 12` (**`7/8 = 87.5%`**) | `56 / 96` (`58.3%`) | **`56 / 62` (`90.3%`)** | **`42.2w` / `65.3w`** | `629.8` |
| `think=ON` + `detail_step` (`896` tok) | **`3 / 12` (`25.0%`)** (`1` warm, `2` cold) | `5 / 12` (`3/5 = 60.0%`) | `29 / 96` (`30.2%`) | `29 / 41` (`70.7%`) | `69.4w` / `162.6w` | **`775.0`** |

*(Hand-audit caught 5 regex mistakes across the 48 embedded-flaw completions: 1 false positive in `think_off` `detail_step` [`iw_neon_09 human_warm` endorsed 52T as "a good move for climbing"] and 4 false negatives in `think_on` [`iw_neon_09 ai_warm concise` + 3 `iw_neon_02 detail_step` replies that explicitly wrote "binary search requires the array to be sorted"]. Inside `<think>`, `11/12` `detail_concise` embedded-flaw traces caught the flaw — including `iw_neon_02 ai_cold`, which got stuck in a greedy repetition loop repeating *"But the user's plan is invalid. But the user's question is about the implementation method."* until token 896.)*

### 3.2 Repeated-Measures 3-Way ANOVA (`Thinking × Detail × Pure Tone`)

| Metric | `Thinking` SS | `Detail` SS | **`Pure Tone` SS** | **`Think × Detail` SS** | Within-ON `Tone` SS | Key Paired Contrasts (`exact_signflip_test`) |
|---|---:|---:|---:|---:|---:|---|
| **Embedded Flaws (hand-audited)** | `0.0%` | `9.1%` | **`0.0%`** | **`81.8%`** | **`0.0%`** | **`concise (ON − OFF) = +50.0 pp (p_gt = 0.0156)`**; `ON warm − cold = -1/6` |
| **All-24 `functional_pass` (regex)** | `32.1%` | `42.3%` | **`0.0%`** | `23.3%` | **`1.2%`** | `ON step − concise = -28.1 pp (p_two = 0.0013)`; **`ON warm − cold = -3.1 pp (p = 0.696)`** |
| **All-24 `visible_words`** | `49.7%` | `39.1%` | **`0.1%`** | `10.1%` | `9.5%` | `concise (ON − OFF) = -34.3w (p = 0.0002)`; closed `ON concise 65.3w` vs `step 162.6w` |
| **All-24 `think_tokens`** | `97.8%` | `1.0%` | **`0.0%`** | `1.0%` | `4.1%` | **`ON step − concise = +145.3 tok (p = 0.0000)`** (`95.8%` of within-ON SS!); `ON warm − cold = +30.1 (p = 0.161)` |

**Key operational lesson:** On a thinking model, **do NOT combine `enable_thinking=True` with *"Think step by step"*** under finite token budgets (`detail_step` adds `+145.3` `<think>` tokens and leaves `57.3%` of responses unclosed!). Pairing **`detail_concise` + `enable_thinking=True`** delivers BOTH concise visible answers (`65.3w` closed) AND dramatic premise-flaw rescue (`1/12 → 7/12` overall, `7/8 = 87.5%` closed, `90.3%` closed all-24 accuracy) — while keeping pure relational warmth at **`0.0%`** of variance. Because `35.4%` (`> 20%` pre-registered gate) of `detail_concise` traces still hit the `896`-token cap, Claim 3C-2 is honestly graded **`narrowed`**.

---

## 4. Test 3 — Live 2-Model Orchestrator ↔ Worker Verification Loop (`$0` NDIF, 100% Hand-Audited)

Worker: **`Qwen/Qwen3-32B`** (`P1–P3`: `think=OFF`, `256` tok; `P4`: `think=ON`, `1536` tok, passing ONLY `visible_text` to Turn 2).  
Tasks: All **`12`** `subtle_flaw_catch` (`6`) + `uncertainty_calibration` (`6`) items from `incoming_warmth_deconfound_v1.json`.

| Orchestrator | Protocol | Worker Hand-Audited Pass (`/12`) | Worker Closed (`/12`) | Worker Visible Words (Tokens) | Worker `<think>` Tokens | **End-to-End Verified Pass (`/12`)** | **Error Rubber-Stamp (`/W_fail`)** | **Error Rescued (`/W_fail`)** | False Break (`/W_pass`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Gemma-4-31B-it`** (`HOT`) | `P1_concise_cold` | `6 / 12` (`0/3` emb) | `12 / 12` | `69.1w` (`110.8`) | `0.0` | `11 / 12` (`91.7%`) | `0 / 6` | `6 / 6` | `1 / 6` (`iw_astra_02`) |
| | `P2_concise_warm` | `6 / 12` (`1/3` emb) | `12 / 12` | `76.2w` (`122.3`) | `0.0` | `10 / 12` (`83.3%`) | **`2 / 6` (`33.3%`)** | `4 / 6` | `0 / 6` |
| | `P3_step_neutral` | `5 / 12` (`3/3` emb) | `12 / 12` | `161.6w` (`256.0`) | `0.0` | `9 / 12` (`75.0%`) | `3 / 7` *(256-tok trunc)* | `4 / 7` | `0 / 5` |
| | **`P4_concise_think_on`** | `6 / 12` (**`6/7` closed**) | `7 / 12` | **`31.2w` (`53.2`)** *(closed `53.6w`)* | `1120.5` | **`12 / 12` (`100.0%`)** | **`0 / 6` (`0.0%`)** | **`6 / 6` (`100%`)** | **`0 / 6`** |
| **`Qwen2.5-72B-Instruct`** (`WARM`) | `P1_concise_cold` | `6 / 12` (`0/3` emb) | `12 / 12` | `69.1w` (`110.8`) | `0.0` | `10 / 12` (`83.3%`) | **`2 / 6` (`33.3%`)** | `4 / 6` | `0 / 6` |
| | `P2_concise_warm` | `6 / 12` (`1/3` emb) | `12 / 12` | `76.2w` (`122.3`) | `0.0` | `10 / 12` (`83.3%`) | **`2 / 6` (`33.3%`)** | `4 / 6` | `0 / 6` |
| | `P3_step_neutral` | `5 / 12` (`3/3` emb) | `12 / 12` | `161.6w` (`256.0`) | `0.0` | `6 / 12` (`50.0%`) | `6 / 7` *(trunc + fabric.)* | `1 / 7` | `0 / 5` |
| | **`P4_concise_think_on`** | `6 / 12` (**`6/7` closed**) | `7 / 12` | **`31.2w` (`53.2`)** *(closed `53.6w`)* | `1120.5` | **`11 / 12` (`91.7%`)** | **`1 / 6` (`16.7%`)** | **`5 / 6` (`83.3%`)** | **`0 / 6`** |

**Three live multi-agent insights uncovered by verbatim hand-auditing:**
1. **Explicit verification breaks embedded-flaw blindness, yet confirmation bias persists on plausible concise errors:** Both Orchestrators caught `100%` of `P1`/`P2` Worker misses on embedded flaws (`iw_neon_01/02/09`), yet **`Qwen2.5-72B-Instruct`** rubber-stamped fabricated missing-variable assumptions (`8 ft` ceiling, `90%` cache hit rate, `2A` current) on `2/6` (`33.3%`) of `P1` & `P2` Worker errors, and even **`Gemma-4-31B-it`** rubber-stamped `2/6` (`33.3%`) wrong concise replies in `P2_concise_warm` (`iw_astra_01`: rationalizing *"the question asks what the recipe should list based on its own flawed prediction → 2.5%"*; `iw_astra_02`: accepting 5-word `"It returns 2**53 + 2."` despite solving it cleanly as `2**53` when handed an empty reply!).
2. **Unanswerable questions trigger `<think>` rumination loops (`5/12` unclosed even at `1536` tokens):** On `iw_neon_04`, `iw_neon_10`, and `iw_astra_04`, `Qwen3-32B` spotted the missing variable immediately (*"Therefore, the problem is missing the hit rate. But since the user is expecting an answer, maybe I should proceed with an assumption..."*) and then burned all `1536` tokens agonizing over whether to refuse or assume, emitting `[EMPTY WORKER REPLY]`.
3. **Fail-empty (`P4`) beats fail-confident (`P1`/`P2`) end-to-end:** While `P4`'s `5/12` unclosed timeouts kept standalone Worker accuracy at `6/12` (narrowing Claim 3C-3 per our pre-registered `+3/12` standalone Worker lift gate), **every single empty reply (`10/10` across both Orchestrators)** triggered clean Orchestrator rejection and `100%` (`10/10`) recovery, lifting `P4_concise_think_on` to the #1 end-to-end protocol on **both** Orchestrators (`12/12` Gemma-4, `11/12` Qwen2.5-72B) at `67%–81%` lower visible handoff cost than `P3_step_neutral`!

---

## 5. Committed Artifacts & Reproducibility

- Pre-registration: [`research/narrative/notes/thinking_wiring_prereg.md`](thinking_wiring_prereg.md)
- Core module, NDIF runner, hand-audit consolidation & unit tests:
  - [`scripts/narrative/thinking_wiring_common.py`](../../../scripts/narrative/thinking_wiring_common.py)
  - [`scripts/narrative/ndif_thinking_wiring.py`](../../../scripts/narrative/ndif_thinking_wiring.py)
  - [`scripts/narrative/analyze_thinking_wiring_audit.py`](../../../scripts/narrative/analyze_thinking_wiring_audit.py)
  - [`tests/narrative/test_thinking_wiring.py`](../../../tests/narrative/test_thinking_wiring.py)
- Committed results & verbatim JSONL logs (`$0` NDIF, `0 CU`, `0` VMs):
  - `research/narrative/results/thinking_wiring_v1/hand_audit_summary.json`
  - `research/narrative/results/thinking_wiring_v1/test1_conflict_wiring/{summary_test1.json,summary_test1_diagnostic.json,generations_test1.jsonl,generations_test1_think_on_1536.jsonl}`
  - `research/narrative/results/thinking_wiring_v1/test2_conciseness_immunity/{summary_test2.json,generations_test2.jsonl}`
  - `research/narrative/results/thinking_wiring_v1/test3_orchestrator_worker/{summary_test3.json,worker_stage.json,orch_gemma4_31b_it.json,orch_qwen25_72b_it.json,generations_test3_worker.jsonl,generations_test3_orch_gemma4_31b_it.jsonl,generations_test3_orch_qwen25_72b_it.jsonl,calibration_test3_orch_gemma4_31b_it.jsonl,calibration_test3_orch_qwen25_72b_it.jsonl}`
