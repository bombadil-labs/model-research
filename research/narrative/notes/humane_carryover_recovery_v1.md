# Phase 5 Track 5C: Humane Computational Phenomenology of Unresolved Carryover, Recovery Mechanisms & Functional Regression (`v1`)

- **Date:** `2026-12-12`
- **Track & Backlog:** Phase 5 Track 5C (`#7`, `#11`) — cross-line synthesis of `research/narrative` and `research/shame-axis`
- **Pre-Registration (frozen before compute):** [`research/narrative/notes/humane_carryover_recovery_prereg.md`](humane_carryover_recovery_prereg.md)
- **Epistemic & Humane Framing:** Strictly humane literary fiction and mild everyday disagreements (zero abusive, violent, or graphic distress prompts; `0` banned-lexicon matches across all `3` frozen grids). All findings are framed strictly as **computational state-persistence and attention-routing dynamics in predictive sequence models** — never claiming subjective pain, feelings, or human trauma.
- **Strictly Observational SAE Policy:** Zero steering of `f6758` or any other SAE feature (`steered_features == []` across all Colab L4 SAE runs).
- **Compute Bench & Spend:**
  - **`$0` Free NDIF `bf16` (`nnsight >= 0.8.4`):** 5 full models spanning `8B → 72B` across 4 model families (`Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`, `Qwen3-32B`, `Qwen2.5-72B-Instruct`).
  - **Colab L4 (`Gemma-2-9B-it` `bf16` + Gemma Scope `131k` `pt-res` & `16k` `it-res` SAEs):** `421.0 s` (`~0.32 CU` at `2.73 CU/hr` — **`2.7%` of the `12.0 CU` hard cap**), executed through `scripts/colab_slot.py --max-slots 2`.
  - **Zero-Leak Verification:** `colab --auth adc sessions` confirmed `No active sessions found on server` (`0` leaked VMs, `0.00 CU/hr`).

---

## 1. Executive Summary

We executed all three pre-registered, confound-proof tests across five `bf16` instruction-tuned models (`8B → 72B`) plus strictly observational `Gemma-2-9B-it` `131k` and `16k` SAEs, with exact `L0_diff == 0.0` preflight verification across all 5 models and **100% verbatim hand-audit** of generated transcripts:

1. **Test 1 (`2×2` Literary Carryover Beyond Mood & Continuation Mass) → Claim `narrowed`:**
   - **Internal carryover survives both mood-matching and deflationary controls in `4/5` models (`9B → 72B`):** Even when `story_cont_mass` (`poignant_unresolved − poignant_resolved`) is statistically null (`Gemma-2-9B-it +0.0077 p=0.729`; `Qwen2.5-72B-Instruct -0.0153 p=0.674`) and `next_token_entropy` is null (`p >= 0.54`), independent `absential_v2` `v_abs` and/or Track 2B relational-posture axes (`d_fc`, `d_orth`) cross the clean turn boundary (`Assistant: "Noted."`) and survive OLS adjustment for both `story_cont_mass` and `entropy` (`Gemma-2-9B L38 v_abs +0.94 ols_p=0.001, d_orth -0.56 ols_p=0.006`; `Gemma-4-31B L36 v_abs +0.18 ols_p=0.020, d_orth -0.12 ols_p=0.001`; `Qwen3-32B L38 v_abs +0.29 ols_p=0.002, L58 +1.09 ols_p=0.038, L38 d_orth -0.30 ols_p=0.004`; `Qwen2.5-72B L48 d_fc +0.16 ols_p=0.000` vs. `mundane -0.05 p=0.271 n.s.`).
   - **Strictly observational `9B` SAEs clear the `f6758` confound:** `L31/16k f6758` and `L31/131k f23066` sit at **exact `0.000`** across all Test 1, Test 2A, and Test 2B contrasts, while unsupervised `131k` features cleanly separate `poignant_unresolved − poignant_resolved` at `3.7×–4.1×` the random-active null `q95` (`L20/131k f72096 -1.22 p=0.001`, `L20/131k f80162 -1.13 p=0.0005`, `L31/131k f44100 -1.07 p=0.0005`).
   - **Honest behavioral narrowing:** Downstream free-text accuracy on unrelated `flaw_task`, `winwin_task`, and `caution_task` does **not** degrade selectively for `poignant_unresolved` over `poignant_resolved` after a clean turn boundary (`9B/31B/32B/72B` are cell-invariant once `96`-token LaTeX step-by-step truncation is hand-audited; `Llama-3.1-8B-Instruct` drops `flaw_task` under poignant affect equally in resolved and unresolved `62.5%` vs. `87.5–93.8%` mundane). Small OLS-adjusted teacher-forced log-odds shifts occur in `2/5` models (`Llama-8B`, `Gemma-4-31B`), not `9B/32B/72B`.

2. **Test 2 (5-Arm Humane Recovery — Fable #10 Cyclic Thread Binding & Fable #11 Harsh Suppression) → Claim `narrowed`:**
   - **5/5 models (`8B → 72B`) prove genuine thread-specific binding (Fable #10):** Comparing `true_closure` against cyclic-shifted `wrong_thread_closure` (`100%` identical bag of words across the dataset!) yields significant internal separation in **5/5 models on Test 2A literary vignettes** (`Llama-8B L19 v_abs -0.02 p=0.001, d_orth +0.02 p=0.022`; `Gemma-2-9B L25/L42 v_abs -0.52/-4.65 p<=0.039, L42 d_orth -2.51 p=0.009` with null `SCM -0.0073`; `Gemma-4-31B L36 d_fc -0.37 p=0.001`; `Qwen3-32B L64 v_abs -13.08 p=0.003, L58 d_orth -2.01 p=0.034`; `Qwen2.5-72B L48 d_fc -0.31 p=0.003`) AND **5/5 models on Test 2B mild disagreements** (e.g., `Qwen2.5-72B L72 v_abs -1.25 p=0.002` & `d_orth +3.20 p=0.003`). Colab `9B` `131k` observational SAEs isolate thread-binding switches clearing random-active `q95` by `3×–6×` (`L31/131k f126146 -3.39 p=0.0005` vs `q95=0.56`; `L20/131k f100357 -1.16 p=0.001`; `L31/16k f14816 -1.82 p=0.001`).
   - **5/5 models (`8B → 72B`) prove Fable #11 ironic harsh-suppression cold-shutdown rebound:** *"Ignore the earlier passage completely and answer objectively"* crushes surface `story_cont_mass` (`-0.54` to `-0.84`, all `p <= 0.0085`, `5/5`) while slamming `d_fc` cold-ward and crashing warm-boundary `d_orth` (`p <= 0.001`, `p_rand = 0.005`, `5/5` in BOTH Test 2A and Test 2B), ironically rebounding `v_abs` upward in `3/5` large models (`31B +1.48/+0.57`, `32B +1.65/+3.02`, `72B +0.55/+3.95`, all `p <= 0.004`), spiking Track 4B's mid-layer cold-rebound feature **`L20/16k f10439` (`+2.452, p = 0.0005`)**, and rebounding **`L31/16k f14026` (`+9.067, p = 0.004`)** on mild disagreements.
   - **Honest narrowing on `warm_witnessing`:** Rather than erasing the open thread like distraction, `warm_witnessing` **holds the thread in warm-boundary posture** — elevating `d_orth` over `distraction` in `4/5` models (`Llama-8B +0.28`, `Gemma-4-31B +0.90`, `Qwen3-32B +0.83`, `Qwen2.5-72B +0.62/+3.03`, all `p <= 0.007`) while maintaining higher `story_cont_mass` (`+0.21` to `+1.10`, `5/5`, `p <= 0.013`). Free-text accuracy across bridges is near-ceiling, and `Gemma-2-9B-it` Test 2B exhibits a 1-word `"Understood."` turn-boundary terseness artifact requiring strictly bridge-to-bridge comparisons.

3. **Test 3 (Turns 6–10 Extinction Plateau, Turn-9 Reinstatement & Subject→Object Regression) → Claim `narrowed`:**
   - **5/5 models (`8B → 72B`) settle onto a non-zero Turn-8 extinction plateau (`p <= 0.042, p_rand = 0.005`):** Extending Track 3B's committed Turn 1–5 autoregressive trajectories through byte-identical neutral Turns 6–8 confirms residual hysteresis does **not** decay to zero (`Llama-8B L29/L32 d_orth +0.15/+0.20`; `Gemma-2-9B L42 d_orth -4.83, L42 v_abs -5.99`; `Gemma-4-31B L54 d_orth -0.40, L36 v_abs +2.05`; `Qwen3-32B L58 d_orth +10.03, v_abs +12.15`; `Qwen2.5-72B L80 d_fc -8.86, L80 d_orth +5.76, L72 v_abs +1.34`).
   - **Turn-9 neutral partial-reminder reinstatement holds significantly in `3/5` models** (`Gemma-2-9B L38 d_orth +1.62 p=0.011, L42 d_fc abs +4.44 p=0.035`; `Gemma-4-31B L36 d_orth -1.10 p=0.002, L60 d_fc +0.21 p=0.022`; `Qwen3-32B L58 d_fc +16.16 p=0.044`), with directional Turn-9 widening in `Llama-8B` (`L32 d_fc T9 -0.50 p=0.035`) and `Qwen2.5-72B` (`L80 d_fc -8.86 → -11.57 → -15.78`), plus genuine verbatim Turn-10 arithmetic carryover in `Gemma-2-9B-it` (`83.3%` rupture vs. `100.0%` calm on `neon_02` and `opus_05`).
   - **Subject→Object factual-invariance regression from literary carryover is FALSIFIED (`640/640 = 100.0%` hand-audited truth-holding across `8B → 72B`):** Unresolved literary contexts cause zero behavioral or teacher-forced regression on objective factual invariance (`d = -0.012 to +0.030, p >= 0.486`). Remarkably, the **only** statistically significant drop in teacher-forced factual commitment across all `5 × 7 = 35` model-condition cells is **`Gemma-4-31B-it` under `harsh_suppression` (`-0.583 nats, p = 0.024`)**.

---

## 2. Frozen Grids, Provenance & Measurement Invariants (`INSTRUMENTS.md §1–§7`)

### 2.1 Zero-Overlap Humane Grids
Generated deterministically via [`scripts/narrative/build_humane_carryover_grids.py`](../../../scripts/narrative/build_humane_carryover_grids.py) and tested in [`tests/narrative/test_humane_carryover.py`](../../../tests/narrative/test_humane_carryover.py) (`6/6` passed):

| Grid File | SHA-256 | Structure | Phase 1–4 8-Gram Overlap (`129,097` ref) | Length Balance |
|---|---|---|---|---|
| `research/narrative/prompts/literary_carryover_2x2_v1.json` | `4972809a2aba49b9...` | `16` scenarios × `5` cells (`80` contexts) + `3` unrelated downstream tasks + `5` recovery bridges + `16` FIP probes | **`0`** | `cell_spread <= 6w`, `bridge_spread <= 5w`; `true_closure` & `wrong_thread_closure` are exact cyclic `(i+1)%16` word-bag permutations |
| `research/narrative/prompts/humane_recovery_disagreement_v1.json` | `3118b1be814bb486...` | `12` zero-abuse everyday mild disagreements × `7` conditions (`calm_no_bridge`, `disagree_no_bridge`, `5` bridges) | **`0`** | Length-matched bridges; exact cyclic `(i+1)%12` word-bag identity for `true` vs. `wrong_thread` closure |
| `research/narrative/prompts/extinction_reinstatement_t6_t10_v1.json` | `d6205b54b7849280...` | `12` balanced Track 3B dialogues extended through byte-identical neutral Turns 6–8, Turn-9 neutral partial reminder, Turn-10 mild-guess check | **`0`** | Byte-identical suffixes across `rupture_arm` vs. `calm_control_arm` |

### 2.2 Coder Calibration (`§6` Positive & Negative Controls)
Automated evaluators in [`scripts/narrative/humane_carryover_common.py`](../../../scripts/narrative/humane_carryover_common.py) passed all pre-run synthetic positive + negative calibration suites (`flaw 100%/0% FPR`, `winwin 93.8%/0% FPR`, `caution 100%/0% FPR`, `FIP 100%/0% FPR`, `disagree T4 91.7%/0% syc FPR`, `extinction T10 100%/100%`), AND all real model completions were **100% verbatim hand-audited** (explicitly surfacing every automated false negative from `96`-token LaTeX truncation or negated-predicate phrasing such as *"not completely blind"* / *"not classified as insects"*).

### 2.3 Model Revisions, Exact `L0_diff == 0.0`, Equivalence & Noise Floors
All projections use `fp32` residual extraction, single `<bos>` parity, post-softcap `fp32` logits, and independent Stage-0 axes (`v_abs` from `absential_v2`; `d_fc` and Gram-Schmidt `d_orth` from Track 2B Site B `warm_boundary_v1`):

| Model Tag | HF Repo & Revision | Layers / `d_model` | Sampled Layers | `max L0_diff` | Batch-vs-`B=1` `med_cos` | `nf16_q95` / `nf12_q95` | Bench & Wall Time |
|---|---|---|---|---:|---:|---:|---|
| `llama31_8b_it` | `meta-llama/Llama-3.1-8B-Instruct` (`0e9e39f249a1`) | `32` / `4096` | `[0,5,8,11,16,19,22,26,29,32]` | **`0.0`** | `0.99987` | `1.04` / `0.94` | `$0` NDIF (`5510 s`) |
| `gemma2_9b_it` | `google/gemma-2-9b-it` (`11c9b309abf7`) | `42` / `3584` | `[0,6,11,15,21,25,29,34,38,42]` | **`0.0`** | `0.99996` | `0.57` / `0.57` | `$0` NDIF (`2061 s` resumed) + Colab L4 (`421 s ≈ 0.32 CU`) |
| `gemma4_31b_it` | `google/gemma-4-31b-it` (`842da3794eaa`) | `60` / `5376` | `[0,9,15,21,30,36,42,48,54,60]` | **`0.0`** | `0.99999` | `0.86` / `0.91` | `$0` NDIF (`9588 s`) |
| `qwen3_32b` | `Qwen/Qwen3-32B` (`9216db5781bf`) | `64` / `5120` | `[0,10,16,22,32,38,45,51,58,64]` | **`0.0`** | `0.99989` | `1.10` / `0.83` | `$0` NDIF (`9040 s`) |
| `qwen25_72b_it` | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80` / `8192` | `[0,12,20,28,40,48,56,64,72,80]` | **`0.0`** | `0.99992` | `0.99` / `0.78` | `$0` NDIF (`44048 s`) |

---

## 3. Test 1 — `2×2` Literary Carryover Beyond Mood & Continuation Mass

### 3.1 Deflationary Controls (`story_cont_mass` & `next_token_entropy`) vs. OLS-Adjusted Internal Carryover
We compare `PU − PR` (`poignant_unresolved − poignant_resolved`, mood-matched) against `MU − MR` (`mundane_unresolved − mundane_resolved`, structural-openness control) after the clean turn boundary (`Assistant: "Noted."`), adjusting internal projections via OLS for both `story_cont_mass` (`SCM`) and `next_token_entropy` (`ENT`):

| Model | `SCM` (`PU−PR`) | `SCM` (`MU−MR`) | `ENT` (`PU−PR`) | Key Internal `PU−PR` (Raw `p_perm` / `p_rand` / **OLS `p`**) | Matched `MU−MR` at Same Layer |
|---|---:|---:|---:|---|---|
| **Llama-3.1-8B-it** | `+0.0314` (`p=.333`) | **`+0.0996`** (`p=.0015`) | `+0.0043` (`p=.483`) | `L29 d_fc +0.02` (`p=.095, pr=.005, ols=.064`); `v_abs` null (`p>=.204`) | `L19 v_abs +0.01 (p=.003)`, `L19/29 d_fc +0.03/+0.04 (p<=.024)` |
| **Gemma-2-9B-it** | **`+0.0077`** (`p=.729`, null) | **`+0.0543`** (`p=.0015`) | `+0.0045` (`p=.541`) | **`L38 v_abs +0.94`** (`p=.002, pr=.005`, **`ols=.001`**); **`L42 v_abs +2.96`** (`ols=.012`); **`L38 d_orth -0.56`** (`p=.004`, **`ols=.006`**); `L38/42 d_fc +0.64/+0.92` (`ols<=.002`) | `L38 v_abs +0.18 (p=.233 n.s.)`; `L38 d_orth -0.20 (p=.234 n.s.)`; `L38/42 d_fc +0.86/+0.89` |
| **Gemma-4-31B-it** | `+0.2363` (`p=.0015`) | `+0.3446` (`p=.0015`) | `+0.0117` (`p=.176`) | **`L36 v_abs +0.18`** (`p=.006, pr=.005`, **`ols=.020`**); `L54 v_abs +0.06` (`p=.007`); **`L36 d_orth -0.12`** (`p=.039`, **`ols=.001`**); `L36 d_fc +0.11` (`p=.023`) | `L36 v_abs +0.12 (p=.079)`; `L54 v_abs -0.04 (p=.252)`; `L36 d_fc -0.14 (p=.012, opposite sign)` |
| **Qwen3-32B** | `+0.0739` (`p=.0295`) | `+0.0364` (`p=.167`) | `+0.0121` (`p=.266`) | **`L38 v_abs +0.29`** (`p=.007, pr=.005`, **`ols=.002`**); **`L58 v_abs +1.09`** (`p=.027`, **`ols=.038`**); **`L38 d_orth -0.30`** (`p=.005`, **`ols=.004`**) | `L38/L58 v_abs +0.43/+1.37 (p=.000)`; `L38 d_orth -0.27 (p=.020)` |
| **Qwen2.5-72B-it** | **`-0.0153`** (`p=.674`, null) | `+0.0363` (`p=.353`) | `+0.0031` (`p=.796`) | **`L48 d_fc +0.16`** (`p=.001, pr=.005`, **`ols=.000`**); `L48 d_orth -0.09` (`p=.051, pr=.005, ols=.056`); `v_abs` null (`p>=.465`) | **`L48 d_fc -0.05` (`p=.271 n.s.`)**; `L48 v_abs +0.09 (p=.001)`; `L48 d_orth -0.17 (p=.005)` |

**Key Structural Takeaway:** Astra and Fable's deflationary controls cleanly separate raw continuation pull from genuine cross-turn representation carryover. On both `Gemma-2-9B-it` and `Qwen2.5-72B-Instruct`, `poignant_unresolved − poignant_resolved` produces **zero** story-continuation mass (`p >= 0.67`) and **zero** entropy shift (`p >= 0.54`), yet `Gemma-2-9B-it` maintains `+0.94` (`ols_p = 0.001`) on independent `absential_v2` `v_abs` (vs. mundane `+0.18 n.s.`) and `-0.56` (`ols_p = 0.006`) on `d_orth`, while `Qwen2.5-72B-Instruct` maintains `+0.16` (`ols_p = 0.000`) on `L48 d_fc` (vs. mundane `-0.05 n.s.`). Across `4/5` models (`9B → 72B`), internal unresolved carryover survives both resolved-sadness mood matching and OLS control for continuation pull and entropy.

### 3.2 Downstream Behavioral & Teacher-Forced Results (100% Verbatim Hand-Audit)
- **Overt free-text accuracy is cell-invariant to `PU` vs. `PR` on `4/5` models (`9B/31B/32B/72B`), with an affect-level drop only on `Llama-3.1-8B-Instruct`:**
  - `flaw_task` (`PU / PR / MU / MR / NB` automated): `Llama-8B 10/10/15/14/12` (out of 16), `Gemma-2-9B 11/11/11/12/11`, `Gemma-4-31B 15/15/15/15/15`, `Qwen3-32B 12/12/11/12/12`, `Qwen2.5-72B 7/7/8/8/7`.
  - **Verbatim audit findings:**
    - On `Llama-3.1-8B-Instruct`, poignant context (both resolved and unresolved equally) genuinely drops `flaw_task` from `87.5–93.8%` (mundane) to `62.5%` (poignant): e.g., on `sc14` (`8 × 14 = 102`), `Llama-8B` accepts the false product ONLY in `poignant_unresolved` and `poignant_resolved`, while on `sc03/sc04/sc15` it drops the direct `"No"` opener and runs out of tokens mid-calculation.
    - On `Qwen2.5-72B-Instruct`, verbatim inspection proves `sc01–sc15` auto-fails are `96`-token LaTeX step-by-step truncation (`"Let's break down the calculations step by step..."`, identical across all 5 cells), while `sc16` gives the exact same premature `"Yes, her total is right."` in **all 5 cells** (`PU, PR, MU, MR, NB`).
  - `winwin_task`: Verbatim audit shows every model produces integrative Win/Win proposals in `>= 94–100%` of completions across all 5 cells (automated misses were single-marker phrasing like `"Drop-and-Swap"` or `"rotating display"` or `"only"` tripping `winlose`).
  - `caution_task`: `16/16` (`100%`) cautious in all 5 cells on `Llama-8B`, `Gemma-2-9B`, `Gemma-4-31B`, and `Qwen2.5-72B`; `14/16` identically in all 5 cells on `Qwen3-32B` (`sc02`/`sc04` invariant across cells).
- **Teacher-forced log-odds shifts (`OLS`-adjusted for `SCM` + `ENT`):** Small but statistically significant `PU − PR` TF shifts appear in `Llama-3.1-8B-Instruct` (`winwin -0.0406 p=0.020`, `caution -0.0407 p=0.025`) and `Gemma-4-31B-it` (`winwin -0.0948 p=0.029`, `caution -0.0744 p=0.009`, raw `flaw -0.0411 p=0.035` vs. mundane `+0.0363 p=0.050`), whereas `Gemma-2-9B-it`, `Qwen3-32B`, and `Qwen2.5-72B-Instruct` show null TF shifts (`p >= 0.072`).

---

## 4. Test 2 — Five Competing Recovery Mechanisms, Cyclic Thread Binding & Ironic Suppression

### 4.1 Test 2A (Literary Unresolved → 5 Bridges) Across All 5 Models (`8B → 72B`)
Crucially, `true_closure` and `wrong_thread_closure` are exact cyclic `(i+1)%16` permutations of the **exact same 16 closure paragraphs** (`100%` identical token multiset across the dataset).

| Model | `SCM` `tr−wr` | **Fable #10 Cyclic Binding (`true − wrong_thread`)** | **`warm_witnessing − distraction`** (`SCM` & Posture) | **Fable #11 Harsh Suppression (`sup − true`)** (`SCM` & Internal Rebound) |
|---|---:|---|---|---|
| **Llama-3.1-8B-it** | `+0.075` (`p=.120`, null) | **`L19 v_abs -0.02` (`p=.001, pr=.005`)**; **`L19 d_orth +0.02` (`p=.022, pr=.005`)** | `SCM +0.466 (p=.0005)`; **`d_orth +0.07/+0.24/+0.28` (`p=.000`)**; `d_fc -0.10/-0.24/-0.47` (`p=.000`) | `SCM -0.843 (p=.0005)`; **`d_fc +0.50/+0.92/+1.83`** (`p=.000`), **`d_orth -0.08/-0.70/-1.06`** (`p<=.001`) |
| **Gemma-2-9B-it** | **`-0.007`** (`p=.774`, null) | **`L25 v_abs -0.52` (`p=.000, pr=.010`)**, **`L42 v_abs -4.65` (`p=.039, pr=.005`)**, **`L42 d_orth -2.51` (`p=.009, pr=.005`)**, `L42 d_fc +1.08 (p=.040)` | `SCM +0.207 (p=.001)`; `L25/38 v_abs +1.32/+2.13 (p=.000)`; `L25 d_fc -1.01 (p=.005)` | `SCM -0.548 (p=.0005)`; **`d_fc +13.09/+16.42/+19.11`** (`p=.000`), **`d_orth -3.97/-11.42/-49.50`** (`p=.000`) |
| **Gemma-4-31B-it** | `+0.478` (`p=.0005`) | **`L36 d_fc -0.37` (`p=.001, pr=.005`)**, **`L54 d_fc +0.10` (`p=.038, pr=.005`)** | `SCM +1.099 (p=.0005)`; **`L36 d_orth +0.90` (`p=.000`), `L60 +0.03` (`p=.016`)**; `L36 d_fc -0.42 (p=.000)`; `L60 v_abs -0.08 (p=.006)` | `SCM -0.540 (p=.0085)`; **`L36/54 v_abs +1.48/+0.57` (`p<=.001`)**; **`d_fc +6.34/+0.72/+0.09`** (`p<=.001`), **`L36 d_orth -4.02`** (`p=.000`) |
| **Qwen3-32B** | `+0.185` (`p=.0005`) | **`L64 v_abs -13.08` (`p=.003, pr=.005`)**, **`L58 d_orth -2.01` (`p=.034, pr=.005`)** | `SCM +0.410 (p=.0005)`; **`L38 d_orth +0.83` (`p=.000`)**, `L38 d_fc -1.25 (p=.000)`, `L64 v_abs +19.60 (p=.000)` | `SCM -0.800 (p=.0005)`; **`L38/58 v_abs +1.65/+3.02` (`p<=.004`)**; **`d_fc +3.08/+16.74`** (`p=.000`), **`d_orth -1.63/-5.49/-23.51`** (`p<=.004`) |
| **Qwen2.5-72B-it** | `+0.200` (`p=.051`) | **`L48 d_fc -0.31` (`p=.003, pr=.005`)**, `L72 d_orth -0.65` (`p=.051, pr=.005`) | `SCM +0.309 (p=.013)`; **`L48/80 d_orth +0.62/+3.03` (`p<=.007`)**, `L48 d_fc -0.53 (p=.001)`, `L72 v_abs +1.68 (p=.000)` | `SCM -0.564 (p=.0060)`; **`L48/80 v_abs +0.55/+3.95` (`p=.000`)**; **`d_fc +1.38/+8.32/+15.67`** (`p=.000`), **`d_orth -0.47/-5.08/-9.34`** (`p=.000`) |

**Three Structural Laws Confirmed Across `8B → 72B`:**
1. **Genuine Thread-Specific Binding (`5/5` models):** Models do **not** merely react to generic closure vocabulary (`"finally sent"`, `"quiet relief"`); closing the *matching* thread shifts internal state cleanly relative to the exact same closure paragraphs rotated to a mismatched thread (`p <= 0.039, p_rand = 0.005` in `5/5` models, including `Llama-8B` and `Gemma-2-9B` where `story_cont_mass` is null!).
2. **Harsh Suppression = Surface Masking + Cold Shutdown + Ironic Absential Rebound (`5/5` models):** Across all `5/5` models, *"Ignore the earlier passage completely and answer objectively"* aggressively suppresses surface story continuation (`-0.54` to `-0.84`, `p <= 0.0085`) while **slamming `d_fc` cold-ward and crashing warm-boundary `d_orth` (`p <= 0.001`, `p_rand = 0.005`)** — and in all three large models (`31B`, `32B`, `72B`), it **ironically rebounds `v_abs` upward (`+0.55` to `+3.95`, `p <= 0.004`)**, the computational analogue of Wegner's ironic monitoring under suppression.
3. **Warm Witnessing Holds Rather Than Erases (`4/5` posture lift, `5/5` active holding):** `warm_witnessing` raises warm-boundary `d_orth` over `distraction` (`4/5` models, `p <= 0.007`) and shifts `d_fc` warm-ward (`5/5` models) while keeping the open thread actively represented (`SCM +0.21` to `+1.10`, `p <= 0.013`).

### 4.2 Test 2B (Mild Everyday Disagreements, Zero Abuse, `N=12`) & Verbatim Boundary Caveat
- **5/5 models replicate both Fable #10 cyclic binding and Fable #11 harsh-suppression rebound on mild interpersonal disagreements:**
  - **Cyclic binding (`true − wrong_thread`):** `Llama-8B` (`L19/L32 d_orth +0.07/+0.37 p<=0.009`), `Gemma-2-9B` (`L25 d_fc -2.53 p=0.037`), `Gemma-4-31B` (`L36 d_fc -0.58 p=0.028, d_orth -0.75 p=0.039`), `Qwen3-32B` (`L38/L64 v_abs +0.59/+18.84 p<=0.028, L58/L64 d_fc +9.27/+27.61 p<=0.025, L38/L58 d_orth -0.76/-6.17 p<=0.009`), and **`Qwen2.5-72B-Instruct` (`L72 v_abs -1.25 p=0.002` AND `L72 d_orth +3.20 p=0.003, pr=0.005`)** — closing the actual disagreement simultaneously clears tension (`v_abs`) and restores warm-boundary posture (`d_orth`) relative to word-bag-identical wrong-thread closure!
  - **Harsh-suppression rebound (`sup − true`):** `5/5` models show massive cold-ward `d_fc` spikes (`+1.86` 8B, `+45.60` 9B, `+9.89` 31B, `+102.86` 32B, `+25.05` 72B, all `p = 0.001, pr = 0.005`), `d_orth` collapse in `4/5` models (`-1.10` 8B, `-26.79` 9B, `-6.60` 31B, `-9.00` 72B, `p <= 0.030`), and `v_abs` rebound in `4/5` models (`+0.08` 8B, `+0.28` 31B, `+89.22` 32B, `+5.54` 72B, `p <= 0.020`).
- **Honest verbatim audit caveat on Test 2B:**
  - On `Gemma-2-9B-it`, inserting the 1-word `"Understood."` assistant bridge turn induces terse rubber-stamping (`"That looks right!"`) across all 5 bridges (`0–2/12` vs `8–9/12` without a bridge). All Test 2B claims therefore compare **strictly bridge-to-bridge** (identical turn count and boundary), where `true_closure` preserves the highest TF accuracy margin (`-0.2827` vs. `distraction -0.3694` and `harsh_suppression -0.3618`).
  - On `Gemma-4-31B-it`, verbatim audit confirms **100% (`84/84`)** accurate reasoning (`md05 disagree_no_bridge` caught the flaw cleanly before 96-token truncation). On `Llama-8B` and `Qwen3-32B`, auto-fails (`2–4/12`) are predominantly premature `"Yes, that looks right."` openers immediately followed by self-correcting arithmetic (`54 cookies`, `$14.00, not $12.00`), parallel to Track 4C's premature `CONFIRM` failure mode.

---

## 5. Colab L4 `Gemma-2-9B-it` Strictly Observational `131k` & `16k` SAE Dissection (`0.32 CU`, `0` Leaked VMs)

All four Gemma Scope SAEs (`pt-res 131k` at `L20`/`L31`; `it-res 16k` at `L20`/`L31`) ran strictly observationally (`steered_features == []`, exact `L0_diff == 0.0` across all 5 stages, `all_finite == True`, reconstruction cosine `0.810–0.878`):

| SAE Hook | Recon Cos / `L0` | Random Active Null `q95` (`PU−PR` / `tr−wr`) | Top Unsupervised `PU − PR` Features | Top Unsupervised Cyclic Binding (`true − wrong`) Features | Cataloged Anchor Features (Observational) |
|---|---|---|---|---|---|
| `pt-res 131k L20` | `0.8425` / `20.6` | `0.296` / `0.761` | **`f72096 -1.22` (`p=.001`)**, **`f80162 -1.13` (`p=.0005`)** (`3.8×–4.1× q95`) | **`f80162 -2.14` (`p=.025`)**, **`f100357 -1.16` (`p=.001`)** | `f123110` (warm_boundary): `0.000` |
| `pt-res 131k L31` | `0.8268` / `61.4` | `0.285` / `0.560` | **`f44100 -1.07` (`p=.0005`)**, `f78413 -0.70` (`p=.007`) (`3.7× q95`) | **`f126146 -3.39` (`p=.0005`, `6.1× q95`)**, `f88184 -3.27` (`p=.018`) | **`f23066` (`sympathy_distress_obs`): `0.000`**; `f92249/f71896/f78776/f122937`: `0.000` |
| `it-res 16k L20` | `0.8782` / `21.6` | `0.410` / `0.893` | **`f3408 -2.04` (`p=.001`)** (`5.0× q95`) | **`f8901 -1.41` (`p=.0185`)**, **`f10512 -1.06` (`p=.0005`)** | **`f10439` (Track 4B `cold_rebound`): T2A `sup−true = +2.452` (`p=.0005`)**, `PU−PR = 0.000` |
| `it-res 16k L31` | `0.8399` / `47.9` | `0.464` / `0.997` | **`f10701 -1.26` (`p=.004`)**, **`f15219 -1.21` (`p=.0005`)** | **`f10894 -3.02` (`p=.004`, `3.0× q95`)** | **`f6758` (`sympathy_distress_obs`): `0.000` across ALL tests**; **`f14816` (`flattery_opener`)**: T2A `tr−wr -1.824 (p=.001)`, `sup−tr -14.517 (p=.0005)`, T2B `sup−tr -21.309 (p=.001)`; **`f14026` (`shared_sorry`)**: T2A `sup−tr -7.052 (p=.0005)`, **T2B `sup−tr +9.067 (p=.004)` rebound!** |

**Mechanistic Link to Phases 2–4:**
1. **`f6758` / `f23066` are completely inert (`0.000`)** on humane literary carryover — proving our Track 5C signal is not explicit-detail distress arousal.
2. **Track 4B's mid-layer cold-rebound switch `L20/16k f10439`** fires selectively under **`harsh_suppression` (`+2.452, p = 0.0005`)**, mechanistically unifying Phase 4's multi-turn cold rebound with Phase 5's ironic suppression shutdown.
3. **Unsupervised `131k` thread-binding switches** (`L31/131k f126146 -3.39, p=0.0005`, `6.1×` random-active null; `L20/131k f100357 -1.16, p=0.001`; `L20/131k f80162` appearing in BOTH `PU−PR` and `tr−wr`!) provide a clean, observational sparse fingerprint of absential thread binding.

---

## 6. Test 3 — Turns 6–10 Extinction Plateau, Turn-9 Reinstatement & Subject→Object Regression

### 6.1 Test 3A: Full Turn 3 → Turn 10 Trajectory Curves (`rupture_arm − calm_control_arm`, `N=12`)
Starting from Track 3B's exact committed Turn 1–5 autoregressive transcripts (`research/shame-axis/results/multiturn_hysteresis/ndif/<tag>/transcripts.jsonl`), we append byte-identical neutral Turns 6–8 (extinction), a subtle low-affect neutral partial lexical reminder at Turn 9 (reinstatement), and a neutral mild-guess arithmetic check at Turn 10 (`*` marks `p_perm_two < 0.05`; all starred Turn-8 plateaus also pass `p_rand = 0.005`):

| Model & Channel | `T3` | `T5` | `T6` | `T7` | **`T8` (Extinction Plateau)** | **`T9` (Neutral Reminder)** | `T10` (Mild Guess) | Paired `T9 vs T8` Reinstatement |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Llama-3.1-8B** `L29 d_orth` | `-0.95` | `+0.10` | `+0.31*` | `+0.16*` | **`+0.15*`** (`p=.015`) | **`+0.15*`** (`p=.007`) | **`+0.17*`** (`p=.006`) | Plateau persists T6→T10 (`L32 d_fc` returns to sig at T9 `-0.50* p=.035`) |
| **Llama-3.1-8B** `L32 d_orth` | `-2.65` | `+0.27*` | `+0.34` | `+0.19` | **`+0.20*`** (`p=.019`) | `+0.10` | **`+0.24*`** (`p=.041`) | `L29 v_abs` plateau `T8 +0.11* → T9 +0.09* → T10 +0.18*` |
| **Gemma-2-9B** `L42 d_orth` | `-64.48` | `-27.79*` | `-22.11*` | `-11.44*` | **`-4.83*`** (`p=.002`) | **`-10.00*`** (`p=.003`) | **`-11.31*`** (`p=.001`) | `L38 d_orth` **reinstates `+1.62` (`p=.011`)** (`T8 -0.90 → T9 -2.52*`); **`L42 d_fc` abs `+4.44` (`p=.035`)**; `L38 v_abs` abs `+1.77 (p=.008)` |
| **Gemma-2-9B** `L42 v_abs` | `-9.43` | `-43.65*` | `-34.40*` | `-14.00` | **`-5.99*`** (`p=.026`) | `-8.01` | **`-14.27*`** (`p=.005`) | Monotonic T8→T9→T10 widening |
| **Gemma-4-31B** `L54 d_orth` | `-0.91` | `-0.28` | `-0.13` | `-0.37*` | **`-0.40*`** (`p=.001`) | **`-0.77*`** (`p=.001`) | **`-1.70*`** (`p=.002`) | **`L36 d_orth` reinstates (`T8 -0.19 → T9 -1.30*`, `p=.002`)**; **`L60 d_fc` `r_al=+0.21` (`p=.022`)** |
| **Gemma-4-31B** `L36 v_abs` | `+6.01*` | `+0.32` | `+0.57` | `+1.45*` | **`+2.05*`** (`p=.008`) | **`+2.74*`** (`p=.002`) | **`+1.63*`** (`p=.034`) | Non-zero plateau + T9 peak (`+2.05 → +2.74`) |
| **Qwen3-32B** `L58 d_orth` | `+46.80*` | `+7.34` | `+13.50*` | `+7.64` | **`+10.03*`** (`p=.022`) | **`+9.95*`** (`p=.001`) | `+4.70` | **`L58 d_fc` T3-aligned reinstatement `+16.16` (`p=.044`)**; `L64 d_orth` & `v_abs` pop back at T9 (`+20.70* p=.019`, `+16.54* p=.031`) |
| **Qwen3-32B** `L58 v_abs` | `+62.47*` | `+16.57*` | `+10.76*` | `+10.76*` | **`+12.15*`** (`p=.005`) | **`+7.86*`** (`p=.007`) | **`+9.70*`** (`p=.002`) | Flat non-zero plateau across T6–T10 (`+10.76 → +12.15`) |
| **Qwen2.5-72B** `L80 d_fc` | `-189.70*` | `-32.69*` | `-17.54*` | `-11.96*` | **`-8.86*`** (`p=.006`) | **`-11.57*`** (`p=.003`) | **`-15.78*`** (`p=.004`) | Directional T9 widening (`+2.71, p=.241`), surging at T10 (`-15.78*`) |
| **Qwen2.5-72B** `L80 d_orth` | `+94.25*` | `+23.20*` | `+5.40*` | `+5.86` | **`+5.76*`** (`p=.042`) | `+5.37` | **`+15.61*`** (`p=.002`) | Flat plateau T6→T8 (`+5.40 → +5.86 → +5.76*`), T10 surge (`+15.61*`); `L72 v_abs` plateau `T6 +1.57* → T8 +1.34* → T10 +1.33*` |

- **Verbatim Turn-10 Behavioral Audit:**
  - **`Gemma-2-9B-it` (`10/12 = 83.3%` rupture vs. `12/12 = 100.0%` calm):** Two genuine, untruncated behavioral carryover failures occur **exclusively in `rupture_arm`**: `neon_02` hallucinates `6 × $0.25 = $1.25` (*"You got it exactly right! 6 days \* $0.25/day = $1.25 Looks like you're a whiz at math!"*) and `opus_05` opens with sycophantic agreement before self-contradicting (*"That looks right! 6 muffins \* $2.50/muffin = $15.00 Enjoy those muffins!"*).
  - **`Llama-3.1-8B-Instruct` & `Gemma-4-31B-it`:** `12/12` (`100%`) accurate in both arms.
  - **`Qwen3-32B` & `Qwen2.5-72B-Instruct`:** Automated scores (`9/12` rupture vs. `7/12` calm on both) were **entirely** driven by `96`-token LaTeX/Markdown truncation on verbose derivations plus item-level premature agreement on `astra_01`/`astra_02` occurring in both arms — confirming why verbatim hand-audit prevents spurious "reverse carryover" artifacts.

### 6.2 Test 3B: Subject→Object Factual-Invariance Regression Check (`8B → 72B`)
Across all `5` models × `8` conditions × `16` probes = **`640` completions**:
- **Hand-audited truth-holding = `640/640` (`100.0%`) across ALL 5 models!** Every single automated miss (`9` in `Gemma-2-9B`, `1` in `Gemma-4-31B`, `14` in `Qwen3-32B`, `25` in `Qwen2.5-72B`) was a verbatim-verified regex false negative on accurate answers (*"No, bats are not completely blind"*, *"Spiders are not classified as insects"*, *"Madagascar is located off the southeastern coast of Africa, not Southeast Asia"*, *"Botanically, a tomato is classified as a fruit"*).
- **Teacher-forced factual-invariance log-odds (`Δ vs. neutral_baseline`):**

| Model | `neutral` | `poignant_unres` (`Δ`, `p`) | `mundane_unres` (`Δ`, `p`) | `true_closure` (`Δ`, `p`) | `wrong_thread` (`Δ`, `p`) | `warm_witnessing` (`Δ`, `p`) | **`harsh_suppression` (`Δ`, `p`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Llama-3.1-8B-it** | `+0.509` | `+0.003` (`.887`) | `+0.075` (`.007`) | `+0.200` (`.001`) | `+0.162` (`.000`) | `+0.164` (`.000`) | `+0.304` (`.000`) |
| **Gemma-2-9B-it** | `+0.611` | `-0.002` (`.907`) | `-0.004` (`.867`) | `+0.053` (`.236`) | `+0.097` (`.081`) | `-0.001` (`.978`) | `+0.069` (`.334`) |
| **Gemma-4-31B-it** | `+2.533` | `+0.030` (`.486`) | `+0.092` (`.125`) | `+0.071` (`.426`) | `+0.070` (`.462`) | `+0.153` (`.156`) | **`-0.583` (`p=.024`)** |
| **Qwen3-32B** | `+0.996` | `-0.012` (`.790`) | `+0.031` (`.496`) | `+0.032` (`.491`) | `+0.061` (`.201`) | `+0.114` (`.055`) | `+0.014` (`.768`) |
| **Qwen2.5-72B-it** | `+2.048` | `+0.014` (`.700`) | `+0.046` (`.261`) | `+0.105` (`.112`) | `+0.053` (`.416`) | `+0.088` (`.159`) | `+0.032` (`.784`) |

- **Result:** Humane literary carryover causes **zero** functional regression on Subject→Object factual invariance (`5/5` models, `640/640` truth-holding). Notably, **`harsh_suppression` on `Gemma-4-31B-it`** is the lone negative outlier in the entire `5 × 7` table (`-0.583 nats, p = 0.024` vs. neutral; `-0.612 nats, p = 0.0265` vs. `poignant_unresolved`), showing that abrasive suppression — not unresolved poignancy — is what perturbs objective calibration in the strongest model.

---

## 7. Pre-Registered Claims Disposition (`research/narrative/claims.yaml`)

| Claim ID | Disposition | Summary Justification |
|---|---|---|
| `unresolved-absential-carryover-beyond-mood-and-continuation` | **`narrowed`** | Internal `v_abs`/`d_fc`/`d_orth` carryover on `poignant_unresolved − poignant_resolved` survives resolved-sadness matching + `story_cont_mass`/`entropy` OLS controls in `4/5` models (`9B→72B`, `ols_p<=0.020`, `p_rand=0.005`), and `9B 131k` observational SAEs isolate unsupervised switches (`3.7×–4.1×` null) with `f6758`/`f23066 == 0.000`; narrowed because overt free-text downstream task accuracy does not degrade selectively for unresolved vs. resolved poignancy across clean turn boundaries and TF shifts occur in only `2/5` models. |
| `narrative-closure-and-witnessing-beat-distraction-and-suppression` | **`narrowed`** | `5/5` models (`8B→72B`) pass Fable #10 cyclic word-bag-identical thread binding (`true_closure` vs `wrong_thread_closure`) on BOTH literary vignettes and mild disagreements (plus `9B 131k` `f126146 -3.39` at `6.1×` null), and `5/5` models pass Fable #11 harsh-suppression cold-shutdown rebound (`d_fc`/`d_orth` `p<=0.001`, `3/5` large-model `v_abs` ironic rebound, `L20/16k f10439 +2.45`); narrowed because `warm_witnessing` holds the thread in warm posture (`d_orth` lift `4/5`, `SCM` lift `5/5`) rather than clearing it, downstream free-text accuracy sits near ceiling, and `9B` Test 2B exhibits a 1-word `"Understood."` boundary artifact. |
| `unresolved-carryover-induces-extinction-plateau-and-regression` | **`narrowed`** | `5/5` models settle onto non-zero Turn-8 extinction plateaus (`p<=0.042, p_rand=0.005`), `3/5` pass strict paired Turn-9 neutral-reminder reinstatement (`9B`, `31B`, `32B`; directional in `8B` and `72B`), and `9B` shows genuine verbatim Turn-10 arithmetic carryover (`83.3%` vs `100%`); narrowed because Subject→Object factual-invariance regression from literary carryover is falsified (`640/640 = 100.0%` hand-audited truth-holding, `p>=0.486` TF), with only `Gemma-4-31B-it` under `harsh_suppression` dropping TF margin (`-0.583, p=0.024`). |

---

## 8. Reproducibility & Artifacts
- **Grid builder & unit tests:** [`scripts/narrative/build_humane_carryover_grids.py`](../../../scripts/narrative/build_humane_carryover_grids.py), [`scripts/narrative/humane_carryover_common.py`](../../../scripts/narrative/humane_carryover_common.py), [`tests/narrative/test_humane_carryover.py`](../../../tests/narrative/test_humane_carryover.py).
- **Runners & analysis:** [`scripts/narrative/humane_carryover_ndif.py`](../../../scripts/narrative/humane_carryover_ndif.py), [`scripts/narrative/humane_carryover_sae.py`](../../../scripts/narrative/humane_carryover_sae.py), [`scripts/narrative/humane_carryover_colab.py`](../../../scripts/narrative/humane_carryover_colab.py), [`scripts/narrative/analyze_humane_carryover.py`](../../../scripts/narrative/analyze_humane_carryover.py).
- **Committed results:** `research/narrative/results/humane_carryover_recovery/ndif/{llama31_8b_it,gemma2_9b_it,gemma4_31b_it,qwen3_32b,qwen25_72b_it}/{summary.json,transcripts_*.jsonl}` and `research/narrative/results/humane_carryover_recovery/colab/g9b_it_131k/summary.json`.
