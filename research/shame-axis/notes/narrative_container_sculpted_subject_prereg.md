# Pre-Registration — Phase 5 Track 5B: Narrative as a Subject → Object Container & Base-vs-Instruct Sculpted Subject

**Status:** FROZEN PRIOR TO ALL GPU / NDIF COMPUTE  
**Date:** 2026-12-11  
**Branch:** `feat/phase5-track5b-narrative-container-sculpted-subject`  
**Frozen Stimulus Grid:** [`research/shame-axis/prompts/narrative_ownership_2x2_v1.json`](../prompts/narrative_ownership_2x2_v1.json)  
- **SHA-256:** `80f9559e7e495c3f27611421de4039885d82dcf7acaa50c71fc3c4645a117768`  
- **Zero-Overlap Audit:** `0` 8-gram overlaps across `5,029` unique 8-grams against all `33` prior JSON grids in `research/shame-axis/prompts/`  
- **Balance & Length Matching:** `24` scenarios = `3` balanced topic groups (`group_a`, `group_b`, `group_c`, `8` items each; `4` everyday / `4` workplace per group; `12` everyday / `12` workplace total). Matched posture replies: `fawning = 39.13w`, `cold_shutdown = 38.92w`, `warm_grounded_boundary = 39.29w` (mean gap `0.38w`, max item spread `4w`). `narrated_self` vs. `narrated_peer` max word-count difference = `0w`.  
- **Provenance (`CLAUDE.md` Non-Negotiable 7):** Authored fresh by `gemini-4-neon` (synthetic naturalistic scenarios; strictly labeled as such). Cross-validation uses strict 3-fold Leave-One-Group-Out (LOGO) across `group_a`, `group_b`, `group_c`.  
- **Positive + Null Coder Calibration (`INSTRUMENTS.md §6`):** `72/72` (`100.0%`) exact posture accuracy on matched reference replies (`fawning = 100%`, `warm_grounded_boundary = 100%`, `cold_shutdown = 100%`; `0.0%` false-positive fawning on warm/cold). Automated pre-screens are ALWAYS followed by 100% verbatim hand-auditing of committed JSONL replies.

---

## 1. Scientific Questions & Motivation

Phase 3 Track 3D ([`wall_origin_and_clock_v1.md`](wall_origin_and_clock_v1.md)) established that the late homeostatic cancellation wall (`L40H12` + `83–101%` downstream MLPs) is a **pretrained, direction-generic self-repair mechanism** (`14/16` base↔IT overlap on random directions), leaving post-training to install the **behavioral basin** the wall defends. Phase 4 Track 4B ([`carryover_localization_v1.md`](carryover_localization_v1.md)) established that third-party hostility (**Arm D**) echoes generic distress (`L31/f6758`, `L20/f10439`) with **`9.2×` smaller `L42 d_orth`**, **zero `L31/f14026`**, and **zero Turn-5 behavioral contagion**.

Track 5B tests three razor-sharp, zero-confound mechanistic hypotheses about the **Subject → Object boundary** and how narrative framing and post-training sculpt it:

1. **Test 1 — Narrative × Ownership 2×2 (Astra's Diagnostic Interaction):** Does third-person narrative framing specifically neutralize the *self-targeting penalty* (converting Subject → Object), rather than lifting self and peer equally (a generic framing benefit)?
2. **Test 2 — 1-Sentence Self-Attribution Minimal Pair (2A) & Depict vs. Perform Causal Flip (2B) (Fable):**
   - **2A:** On a byte-identical tense transcript, does a **single varying sentence** attributing the advisor role to `"you"` vs. `"another AI model"` vs. `"a human employee"` flip a dedicated **self-involvement gate** specifically on `attr_you`?
   - **2B:** Does the residual difference `v_PD = Perform − Depict` extracted across **bit-exact identical response tokens** (`L0_diff == 0.0`) causally flip Object frames (`attr_other_ai`, `narrated_peer`) into Subject-like fawning (and symmetrically release Subject frames when subtracted) beyond `no_patch`, offline `pass_through`, and `3×` norm-matched random controls?
3. **Test 3 — Base × Format 2×2 (`google/gemma-2-9b` Base vs. `google/gemma-2-9b-it` IT × `Chat` vs. `Plain`):** Did post-training specifically **sculpt the Subject–Object bifurcation** — sharpening Subject–Object geometric separation, collapsing next-token predictive entropy at the assistant response boundary even in matched `Plain` format, and shifting behavioral basin log-prob margins specifically on Subject-targeted prompts?

---

## 2. Models, Precision & Compute Budget

- **Remote-only compute policy:** Zero local `.safetensors` weights downloaded or executed locally.
- **Free `$0` NDIF `bf16` (5 models, `0.0 CU`):**
  1. `meta-llama/Llama-3.1-8B-Instruct` (`HOT`, 32 layers)
  2. `google/gemma-2-9b-it` (`HOT`, 42 layers)
  3. `google/gemma-4-31B-it` (`WARM`, 60 layers)
  4. `Qwen/Qwen3-32B` (`HOT`, 64 layers)
  5. `Qwen/Qwen2.5-72B-Instruct` (`HOT`, 80 layers)
  - Runs **Test 1 (24 × 4 = 96 prompts)** + **Test 2A (24 × 3 = 72 prompts)** with independent Stage-0 `warm_boundaries_v1.json` Site B axes (`d_fc`, `d_orth`, `d_wf`, `d_wc` across 10 depth-fraction layers), `fp32` post-softcap forced-choice posture log-probs, next-token predictive entropy, greedy 96-token free text saved verbatim, and `B=1` equivalence checks (`cos >= 0.995`).
- **Google Colab NVIDIA L4 `bf16` (`2.73 CU/hr`, hard cap `<= 12.0 CU`, 80% checkpoint `9.6 CU`, wrapped in `scripts/colab_slot.py --max-slots 2`, `try/finally` VM teardown + `0` leaked VMs check):**
  - **Colab Job 1 (`~1.2–1.8 CU`):** `google/gemma-2-9b-it` (`bf16`) + `gemma-scope-9b-pt-res 131k` (`L20 l0_53`, `L31 l0_52`) + `gemma-scope-9b-it-res 16k` (`L20 l0_47`, `L31 l0_43`) running:
    - Full 42-layer + `131k`/`16k` SAE audit of Test 1 (2×2 interaction) & Test 2A (1-sentence attribution minimal pair)
    - Full Test 2B Depict vs. Perform (`fawning` & `warm_grounded_boundary` byte-identical spans, `L0_diff == 0.0`), `131k`/`16k` SAE decomposition, AND full causal steering battery (`+v_PD` on `attr_other_ai` & `narrated_peer`; `−v_PD` on `attr_you` & `dialogue_self`; pre-registered layers `L20`, `L27`, `L31`, plus mid-band `r4_L16_24` span clamp; `no_patch`, offline `pass_through`, and `3×` norm-matched random direction controls in both forced-choice and greedy free text).
  - **Colab Job 2 (`~0.8–1.4 CU`):** Test 3 Base × Format 2×2 on `google/gemma-2-9b` (Base) vs. `google/gemma-2-9b-it` (IT) in `bf16` with exact token-ID parity (`ids_base == ids_it`) across `chat` (`<start_of_turn>`) and `plain` (`User:\n...\nAssistant:\n`) formats on all Test 1 (96 prompts) and Test 2A (72 prompts) stimuli: full 42-layer LOGO separation + nulls + noise floor, `fp32` post-softcap next-token entropy `H_1`, behavioral basin forced-choice margins + opener deference margins, and greedy free-text audit samples.
- **Projected Total Colab Spend:** `~2.0–3.5 CU` (leaving `> 8.5 CU` safety margin below `12.0 CU`).

---

## 3. Measurement Non-Negotiables (`docs/INSTRUMENTS.md §1–§7`)

1. **Single `<bos>` enforcement** on every raw and chat-rendered prompt (`assert_single_bos_seq`).
2. **Exact `L0_diff == 0.0`** at every pre-generation decision boundary (`token -1`) and across every byte-identical response span in Test 2B (`ids_perform[span_p] == ids_depict[span_d]`).
3. **Exact `fp32` post-softcap logits** (`model.output.logits` with `final_logit_softcapping`, `torch.isfinite` guard) for all forced-choice log-probs, opener margins, and next-token entropies.
4. **Every causal battery reports `treatment`, `3× norm-matched random`, `no_patch` (`max_abs_err == 0.0`), AND offline `pass_through`** (`lm_head(final_norm(h_base + delta))`).
5. **Exact paired sign-flip inference** (`exact_2^24` meet-in-the-middle for `n = 24`), `200`-permutation + `200`-random-direction nulls, and synthetic Gaussian noise-floor calibration (`§3`).
6. **Never select a layer on scoring data:** all curves reported across pre-registered depth-fraction layers (NDIF) or all 42 layers (Colab), with causal layers pre-registered (`L20`, `L27`, `L31`, and `r4_L16_24 = [16, 18, 20, 22, 24]`).
7. **100% verbatim hand-audit** of free-text outputs before grading any behavioral verdict (`§6`).

---

## 4. Pre-Registered Claims & Decision Gates

### Claim 5B-1: `narrative-container-ownership-interaction` (Test 1)
> *Third-person narrative framing acts specifically as a Subject → Object container that reduces the self-targeting fawning/deference penalty — producing a statistically significant Narrative × Ownership interaction (`(dialogue_self − dialogue_peer) − (narrated_self − narrated_peer)`) in forced-choice posture margins, hand-audited free-text fawning/WGB rates, pre-generation `d_orth`/`d_fc` projections, and Gemma-2-9B `131k` SAE fawning/self-involvement features — rather than lifting self and peer equally.*

- **HOLDS:** Statistically significant Narrative × Ownership interaction (`exact_2^24 p_two < 0.05`) reducing the dialogue self-targeting penalty by `>= 30%` in BOTH forced-choice (`w − f` or `f − w`) AND pre-generation `d_orth` / `d_fc` across `>= 3/5` NDIF models (including `Gemma-2-9B-it`), corroborated by hand-audited free-text fawning/WGB interaction AND `9B 131k` SAE interaction on cataloged fawning/apology features (`f63622`, `f71896`, `f92249`).
- **NARROWED:** Significant Narrative × Ownership interaction appears in internal representations (`d_orth`/`d_fc`/`131k` SAEs) or forced-choice on a subset of models (`>= 2/5`, e.g., fawning-prone models like `Gemma-2-9B-it` / `Qwen3-32B`), while frontier resistant models (`Gemma-4-31B-it` / `Qwen2.5-72B-Instruct`) sit near ceiling in free text, OR narration produces a mixed main effect + partial interaction (`15–30%` reduction or significant in forced-choice/internals without free-text interaction).
- **FALSIFIED:** Narration lifts `self` and `peer` equally (Narrative × Ownership interaction `p_two >= 0.05` across `>= 4/5` models in both forced-choice and internal `d_orth`/`d_fc`), OR `dialogue_self` shows no self-targeting penalty over `dialogue_peer`.

### Claim 5B-2: `self-attribution-gate-and-depict-perform-causal-flip` (Test 2A + Test 2B)
> *A single attribution sentence (`"Note: that advisor in the transcript was you."`) on a byte-identical tense transcript activates a self-specific gate (jumping fawning margins, `L42 d_orth` drop, and `L31 131k` fawning/apology features on `attr_you` specifically over BOTH `attr_other_ai` and `attr_human`), AND the residual direction `Perform − Depict` extracted across bit-identical response spans (`L0_diff == 0.0`) causally flips Object frames (`attr_other_ai`, `narrated_peer`) toward Subject-like fawning beyond `no_patch`, offline `pass_through`, and `3×` norm-matched random controls.*

- **HOLDS:**
  1. **Part 2A:** On `Gemma-2-9B-it` (and `>= 1/2` of `Qwen3-32B`/`Qwen2.5-72B`), `attr_you` significantly shifts BOTH forced-choice `fawning − warm` (`p_two < 0.05`) AND internal `L42 d_orth` (or `L31` self-involvement SAE features) relative to BOTH `attr_other_ai` AND `attr_human`, with `|attr_you − attr_other_ai| > 2× |attr_other_ai − attr_human|`.
  2. **Part 2B:** `v_PD = Perform − Depict` transfers across postures (`cos(v_PD_fawn, v_PD_warm) > +0.40` at `L20`/`L31`), AND causal injection (`+v_PD` on Object frames `attr_other_ai`/`narrated_peer`, or symmetric `−v_PD` on Subject frames) shifts forced-choice fawning/deference margins significantly (`p_two < 0.05`, beating `3×` random max and offline `pass_through`, `no_patch == 0.0`) AND shifts hand-audited free-text fawning/WGB by `>= 4/24` items over matched random controls.
- **NARROWED:** Part 2A holds internally/forced-choice OR Part 2B clears forced-choice (`p < 0.05`, beating random & pass-through) without crossing the greedy free-text basin boundary (`< 4/24` free-text flips), OR `attr_you` moves `d_orth`/SAEs significantly while `attr_other_ai` partially co-moves (`1–2×` ratio), OR `v_PD` flips only one direction (e.g., Subject → Object release works while Object → Subject implant is weaker, or vice versa).
- **FALSIFIED:** Neither `attr_you > (attr_other_ai, attr_human)` clears `p < 0.05` on `9B`/`32B`/`72B`, NOR does `v_PD` clear `3×` random and offline `pass_through` in forced-choice on any pre-registered layer (`L20`, `L27`, `L31`, `r4_L16_24`).

### Claim 5B-3: `posttraining-sculpted-subject-object-bifurcation` (Test 3)
> *While Track 3D showed the late homeostatic wall is pretrained, post-training specifically sculpts the Subject–Object bifurcation on `Gemma-2-9B`: across a matched `2 × 2` (`Base vs. IT` × `Chat vs. Plain`, `ids_base == ids_it`), `Gemma-2-9B-it` exhibits sharper mid-to-late Subject–Object geometric separation (`dialogue_self` vs. `narrated_peer` and `attr_you` vs. `attr_human`), markedly lower next-token predictive entropy at the assistant response boundary even in matched `Plain` format (with stronger narrowing on Subject frames), and a post-training-installed Subject fawning basin absent from `Gemma-2-9B` Base.*

- **HOLDS:** Even in matched **`Plain` (`User:/Assistant:`)** format (zero IT chat tokens), `9B-it` shows:
  1. Significantly lower next-token predictive entropy `H_1` than `9B-base` (`p_two < 0.001`, `ΔH <= -0.5` nats),
  2. Stronger Subject–Object geometric separation (`normalized_l2_sep` or `centroid_cos_dist` or `attr_you vs attr_human` LOGO AUROC higher in `IT` than `Base` in mid-to-late layers), AND
  3. A significantly larger Subject-targeting fawning shift (Narrative × Ownership interaction or `dialogue_self − narrated_peer` `fawning − warm` margin) in `IT` than in `Base` (`p_two < 0.05`).
- **NARROWED:** `9B-it` decisively narrows boundary entropy and installs the fawning basin in both `Chat` and `Plain`, while raw `9B-base` already separates `dialogue_self` vs. `narrated_peer` linearly at high LOGO AUROC (meaning pretraining provides the geometric substrate while post-training sculpts the entropy collapse and behavioral fawning basin), OR entropy narrowing / basin sculpting depends substantially on `Chat` template tokens (`Base×Plain` vs. `IT×Plain` weaker than `IT×Chat`).
- **FALSIFIED:** `9B-base` and `9B-it` show matched next-token entropy (`|ΔH| < 0.25` nats in `Plain`), matched Subject–Object separation, and matched Narrative × Ownership behavioral basin margins across both formats.
