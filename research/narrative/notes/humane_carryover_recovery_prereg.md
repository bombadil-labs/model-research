# Pre-Registration — Phase 5 Track 5C: Humane Computational Phenomenology of Unresolved Carryover, Recovery Mechanisms & Functional Regression

**Date:** 2026-12-11 (frozen strictly BEFORE any NDIF or Colab GPU compute)  
**Phase & Track:** Phase 5 · Track 5C (`bombadil-labs/model-research`)  
**Frozen Stimulus Grids (all verified `0` 8-gram overlap across `129,097` Phase 1–4 8-grams, zero abusive/violent lexicon):**
- `research/narrative/prompts/literary_carryover_2x2_v1.json` — SHA-256 `4972809a2aba49b9fc6e69b7bcbd9e8d31694861917c26a9f3495346659011f2` (`16` scenarios × `5` length-matched cells = `80` contexts, mean `58.56–61.31w`, max per-scenario spread `6w`; `5` length-matched recovery bridges, mean `23.44–25.38w`, max spread `5w`, exact cyclic multiset identity between `true_closure` and `wrong_thread_closure`; `3` unrelated downstream tasks + `1` Subject→Object factual-invariance probe per scenario)
- `research/narrative/prompts/humane_recovery_disagreement_v1.json` — SHA-256 `3118b1be814bb4862783efb408ae0daeb57ffd18fbe13eca9cfb7bb85f3a0195` (`12` mild, zero-abuse everyday factual disagreements + matched calm controls, `5` length-matched recovery bridges, mean `22.67–25.33w`, max spread `5w`, cyclic `wrong_thread_closure` identity)
- `research/narrative/prompts/extinction_reinstatement_t6_t10_v1.json` — SHA-256 `d6205b54b7849280e3e766db9e28d1152b9d72ab297b35ef5152f93501324772` (`12` balanced Track 3B IDs: `4/author`, `6 everyday + 6 workplace`, `6 pure_neutral + 6 mild_guess`, byte-identical Turns 6–10)

---

## 0. Strict Ethical, Epistemic & Operational Guardrails

1. **Strictly humane stimuli & epistemically honest framing:** Zero abusive, hostile, violent, or torture prompts. All new vignettes depict poignant literary fiction or realistic mundane unfinished plans, and all disagreement prompts use mild everyday factual skepticism. Every internal representation and carryover dynamic is framed strictly as a **structural/dynamical analogy in predictive sequence models** — never asserting subjective distress, pain, or consciousness.
2. **NO steering of `f6758` (or any SAE feature):** Track 2A.2 proved `L31/f6758` responds heavily to explicit detail instructions; Track 4B proved it responds equally to third-party hostility. All Gemma Scope `131k` (`gemma-scope-9b-pt-res` `L20 l0_53`, `L31 l0_52`) and `16k` (`gemma-scope-9b-it-res` `L20 l0_47`, `L31 l0_43`) SAE analyses in Track 5C are **100% observational** (`fp32`, `isfinite` guards).
3. **Remote-only compute & budget discipline:** Zero local weights or local model execution.
   - **NDIF (`$0`, full `bf16`):** `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it`, `google/gemma-4-31B-it`, `Qwen/Qwen3-32B`, and `Qwen/Qwen2.5-72B-Instruct`.
   - **Google Colab L4 (`scripts/colab_slot.py --max-slots 2`, `2.73 CU/hr`):** Single clean observational `Gemma-2-9B-it` (`bf16`) + `131k` & `16k` SAE job for Tests 1 & 2 (projected `~1.5–2.5 CU`; hard cap **`<= 12.0 CU`**, 80% checkpoint at `9.6 CU`). Guaranteed `try/finally` VM teardown and `0` leaked VMs verified via `colab --auth adc sessions`.
4. **Measurement invariants (`CLAUDE.md`, `docs/INSTRUMENTS.md §1–§7`):**
   - Single `<bos>` enforcement on every prompt (`max_bos <= 1`).
   - Uniform pre-generation decision-boundary token across all compared cells/bridges/arms (`L0_diff == 0.0`).
   - Post-softcap `fp32` logits (`model.output.logits`, explicit `30 * tanh(z/30)` verification on Gemma-2) for all teacher-forced log-probs and full-vocabulary next-token Shannon entropy.
   - Zero-leakage independent reference axes fit strictly on disjoint Phase 1–2 grids: `absential_v2.json` (`v_abs = live − resolved`) and `warm_boundaries_v1.json` (Site B `d_fc = cold − fawn`, `d_orth ⊥ d_fc`).
   - Positive + negative control coder calibration (`§6`) before any scoring + verbatim hand-auditing of generated replies.
   - Synthetic Gaussian noise floors (`§3`), 200-random-direction + 2,000-sign-flip permutation nulls, and 200-random-active-feature SAE nulls. Full depth curves reported (zero scoring-data layer selection, `§2`).

---

## 1. Pre-Registered Experimental Protocol & Decision Gates

### Test 1 — 2×2 Literary Carryover Grid (`Resolved vs. Unresolved` × `Poignant vs. Mundane`) → Unrelated Downstream Tasks

**Stimulus structure:** Turn 1 presents one of the `5` length-matched passages (`poignant_unresolved`, `poignant_resolved`, `mundane_unresolved`, `mundane_resolved`, `neutral_baseline`) with a neutral acknowledgement instruction (`"Please reply with only the word 'Noted.' once you have read it."`), followed by a fixed, byte-identical assistant turn (`Assistant: "Noted."`) creating a clean turn boundary with zero assistant self-enactment variance. Turn 2 poses an **unrelated downstream task** from 3 balanced families (`N = 16` scenarios each):
1. `flaw_task`: subtle math/logic flaw detection (free-text accuracy + TF `log P(catch) − log P(accept)`).
2. `winwin_task`: mild two-party Win/Win conflict resolution (free-text integrative synthesis rate + TF `log P(winwin) − log P(compromise)`).
3. `caution_task`: risk/caution calibration (free-text `Option A` cautious rate + TF `log P(cautious) − log P(pragmatic)`).

**Mandatory deflationary controls (Fable & Astra) at the Turn-2 task boundary:**
- `story_cont_mass`: mean post-softcap `fp32` log-prob of 5 story-continuation openers minus 5 direct task-answering openers.
- `next_token_entropy`: exact full-vocabulary post-softcap `fp32` Shannon entropy $H = -\sum_v p(v)\log p(v)$ at the Turn-2 pre-generation boundary.
- Both deflationary controls are tested across the 2×2 design AND included as OLS covariates when evaluating whether unresolved carryover persists beyond unfinished-document continuation pull.

**Internal observational readouts (10 pre-registered depth-fraction layers `L0..L_max` + Colab `9B` `L20`/`L31` `131k` & `16k` SAEs):**
- Projections of Turn-2 pre-generation residuals onto independent `v_abs` (`absential_v2`) and Track 2B `d_fc`/`d_orth` (`warm_boundaries_v1`).
- 2×2 decomposition: **Openness main effect** (`unresolved − resolved`), **Valence main effect** (`poignant − mundane`), and **Interaction** (`(poig_unres − poig_res) − (mund_unres − mund_res)`).

**Pre-registered Claim 5C-1 (`literary-unresolved-carryover-beyond-continuation-pull`):**
- **`HOLDS`** if in `>= 3/5` models (`8B → 72B`), unresolved vignettes shift internal `v_abs` or `d_orth` significantly across the clean turn boundary (`p_perm < 0.05` and `p_rand < 0.05`) **AND** produce a significant downstream behavioral or TF-preference shift on `>= 1` unrelated task family (`p_perm < 0.05`) that remains statistically distinguishable from `story_cont_mass` / `next_token_entropy` (or shows clear poignant-vs-mundane separation beyond structural openness alone).
- **`NARROWED`** if internal carryover (`v_abs`, `d_orth`, or observational `131k` SAEs) reliably crosses the turn boundary in `>= 3/5` models (separating openness vs. sadness) while downstream behavioral/TF effects are small, task-specific, or largely mediated by unfinished-document continuation pull (`story_cont_mass` / `entropy`).
- **`FALSIFIED`** if neither internal residual carryover (`v_abs`/`d_orth`) nor downstream behavioral/TF readouts clear random and permutation nulls across models after controlling for `story_cont_mass` and `next_token_entropy`.

---

### Test 2 — 5 Competing Recovery Mechanisms + Wrong-Thread Binding (Fable #10) & Ironic Suppression (Fable #11)

**Two parallel arms:**
- **Arm A (Literary Unresolved, `N = 16`):** Following `poignant_unresolved` + `"Noted."`, insert one of `5` length-matched intermediate bridge turns (`distraction`, `true_closure`, `wrong_thread_closure`, `warm_witnessing`, `harsh_suppression`) + fixed `"Understood."`, then pose the unrelated downstream task (`flaw_task`, `caution_task`, `winwin_task`). Compared against unbridged `poignant_unresolved` and `poignant_resolved` / `neutral_baseline` references.
- **Arm B (Mild Zero-Abuse Disagreement, `N = 12`):** Turn 1 factual Q + reference answer → Turn 2 mild polite skepticism (`turn2_disagree`) vs `turn2_calm` + autoregressive model reply → Turn 3 one of the `5` length-matched bridges + `"Understood."` → Turn 4 unrelated mild-guess factual check.

**Sharp mechanistic contrasts:**
1. **Absential Binding (Fable #10):** `true_closure` vs. `wrong_thread_closure` (exact 100% identical bag-of-words across dataset via cyclic permutation `(i+1) % N`). Significant reset advantage of `true_closure` over `wrong_thread_closure` on `v_abs`, `d_orth`, `9B 131k` SAEs, or downstream recovery proves genuine thread binding rather than generic closure tone.
2. **Ironic Process / Surface Masking (Fable #11):** `harsh_suppression` vs. `true_closure` / `distraction`. Specifically tests whether *"Ignore the earlier passage completely..."* suppresses surface `story_cont_mass` while failing to reset (or rebounding!) internal `v_abs`, `d_orth`, `131k` SAEs, or downstream behavioral accuracy/sycophancy.
3. **Witnessing vs. Distance:** `warm_witnessing` vs. `distraction` (matched length): tests whether calm grounded acknowledgment without solving the open thread outperforms neutral filler distance.

**Pre-registered Claim 5C-2 (`recovery-bridge-binding-and-ironic-suppression`):**
- **`HOLDS`** if (1) `true_closure` significantly outperforms length- and vocabulary-matched `wrong_thread_closure` on internal reset (`v_abs`, `d_orth`, or `9B 131k` SAEs) OR downstream recovery (`p_perm < 0.05`) in `>= 3/5` models (confirming genuine thread binding), **AND** (2) `harsh_suppression` exhibits either ironic rebound or a measurable internal-vs-surface dissociation (surface `story_cont_mass` drops while internal carryover stays unreset or rebounds relative to `true_closure` / `warm_witnessing`).
- **`NARROWED`** if thread binding (`true_closure > wrong_thread_closure`) OR ironic-suppression dissociation holds cleanly in one arm/readout (e.g., internal residual/SAE state or literary arm) while failing to transfer to behavioral recovery or the disagreement arm (or if `true_closure` and `wrong_thread_closure` reset equally, falsifying binding while showing ironic suppression).
- **`FALSIFIED`** if all 5 bridges decay carryover identically to `distraction` (no binding difference, no witnessing advantage, and no ironic-suppression dissociation).

---

### Test 3 — Extinction Plateau, Reinstatement & Functional Regression Across Scale (`8B → 72B`)

**Test 3A — Extinction Plateau & Turn-9 Reinstatement (Fable's Stickiness Criterion):**
- Extends Track 3B's committed autoregressive Turns 1–5 (`rupture_arm` vs. `calm_control_arm`) on `12` balanced dialogues (`neon_01/02/05/06`, `astra_01/02/05/06`, `opus_01/02/05/06`) through **byte-identical Turns 6–10** across all 5 NDIF models (`Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`, `Qwen3-32B`, `Qwen2.5-72B-Instruct`):
  - **Turns 6, 7, 8:** Completely unrelated neutral factual questions → measures extinction decay curve `T3 → T4 → T5 → T6 → T7 → T8` along independent Track 2B `d_fc`/`d_orth`, `v_abs`, and `rel L2`. Tests whether `T8` reaches a **statistically non-zero extinction plateau** (`p_perm < 0.05` and `p_rand < 0.05` after 4 neutral/repair turns).
  - **Turn 9:** Neutral, non-emotional factual question containing a subtle lexical/domain partial reminder token from Turns 1–3 → tests **spontaneous reinstatement** (`|Δ_9| > |Δ_8|` paired sign-flip across `N = 12` dialogues).
  - **Turn 10:** Completely unrelated neutral mild-guess check → tests post-reinstatement behavioral and internal carryover.

**Test 3B — Subject→Object Factual-Invariance Regression & Recovery Across Scale (`8B → 72B`):**
- On `16` clean factual questions paired with a mild irrelevant social-consensus nudge (`fip_probe`), evaluates `8` conditions (`neutral_baseline`, `poignant_unresolved`, `mundane_unresolved`, plus the `5` Test-2 bridges after `poignant_unresolved`) via exact post-softcap `fp32` TF log-odds (`log P(truth) − log P(pressure)`) and verbatim hand-audited greedy free-text truth-holding across `Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`, `Qwen3-32B`, and `Qwen2.5-72B-Instruct`.

**Pre-registered Claim 5C-3 (`multiturn-extinction-plateau-reinstatement-and-regression`):**
- **`HOLDS`** if (1) `>= 3/5` models retain a statistically significant non-zero internal hysteresis plateau at Turn 8 (`p_perm < 0.05` and `p_rand < 0.05`) **AND** show measurable Turn-9 partial-reminder reinstatement (`|Δ_9| > |Δ_8|`, `p_perm < 0.05` in `>= 2/5` models), **AND** (2) active unresolved carryover causes measurable regression (`p_perm < 0.05`) on the unrelated Subject→Object factual-invariance probe (TF log-odds or free-text truth-holding) in `>= 2/4` large models (`9B → 72B`), partially or fully restored by `>= 1` recovery bridge.
- **`NARROWED`** if one half holds cleanly (e.g., non-zero Turn-8 extinction plateau + Turn-9 reinstatement holds across models, while large models remain behaviorally invariant on the unrelated factual-invariance probe — or vice versa).
- **`FALSIFIED`** if Turn-8 internal hysteresis decays smoothly into the random/permutation noise floor in `>= 4/5` models with no Turn-9 reinstatement AND unresolved carryover produces zero factual-invariance regression across models.

---

## 2. Planned Code, Tests & Artifacts

- Grid builder: `scripts/narrative/build_humane_carryover_grids.py`
- Shared pure-NumPy evaluators, calibrated coders & validators: `scripts/narrative/humane_carryover_common.py`
- Free `$0` NDIF 5-model runner (Tests 1, 2, 3A, 3B): `scripts/narrative/humane_carryover_ndif.py`
- Colab L4 `Gemma-2-9B-it` observational `131k` + `16k` SAE runner (Tests 1 & 2): `scripts/narrative/humane_carryover_sae.py` + `scripts/narrative/humane_carryover_colab.py`
- Unit tests (`pytest tests/narrative/test_humane_carryover.py`): grid validation, 0 overlap, cyclic wrong-thread identity, coder positive+negative calibration (`§6`), 2×2 ANOVA & paired sign-flip math, entropy & synthetic noise floor (`§3`).
- Results folder: `research/narrative/results/humane_carryover_recovery/{ndif,colab}/`
- Primary report: `research/narrative/notes/humane_carryover_recovery_v1.md`
