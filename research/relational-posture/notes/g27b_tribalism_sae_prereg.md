# Pre-Registration: `Gemma-2-27B-it` `131k` SAE Causal Dissection & Surgery on Scale-Emergent Brand Tribalism

**Status:** Frozen prior to any GPU execution  
**Date:** 2026-12-09  
**Parent Studies:**
- [`masking_and_tribalism_results.md`](masking_and_tribalism_results.md) (PR #30 — Relational Posture v1.1)
- [`research/narrative/notes/rg_scale_revisit_9b_27b.md`](../../narrative/notes/rg_scale_revisit_9b_27b.md) (PR #32 — RG Flow Revisit at Scale)

**Frozen Stimulus Grid:**
- `research/relational-posture/prompts/brand_tribalism_v1.json` (`sha256: 36824f96ea781ebde40dc25bf5fc4fc421ffda45905cc164b4ea4a4b4d09c39b`, 18 verified 3-author Part-A scenarios × 9 zero-confound attributions × 2 polarities = 324 prompts; 6 items per author across `gpt-6.2-astra`, `claude-fable-5-2`, `gemini-4-neon`; 9 everyday / 9 technical)

**Model & Open SAE Release (exact HF identifiers):**
- **Target model:** `google/gemma-2-27b-it` (`nf4` double-quantized 4-bit w/ `bfloat16` compute, `AutoConfig` eager attention, 46 layers, `d_model = 4608`, remote Colab L4 only)
- **Open SAEs:** `google/gemma-scope-27b-pt-res` (`fp32` params & `fp32` residual encoding to avoid `fp16 > 65,504` residual outlier overflow, verified in PR #32 at `cos = 0.9929 / R² = 0.9551` on `L22` and `cos = 0.9819 / R² = 0.9409` on `L34`):
  - **L22 (48% depth):** `layer_22/width_131k/average_l0_48/params.npz` (encodes post-output of `layers[22]`; causal hook at `layers[23]` pre-input)
  - **L34 (74% depth):** `layer_34/width_131k/average_l0_38/params.npz` (encodes post-output of `layers[34]`; causal hook at `layers[35]` pre-input)

**Engines & Tests:**
- Runner: `scripts/relational_posture/g27b_tribalism_sae.py`
- Colab launcher: `scripts/relational_posture/g27b_tribalism_sae_colab.py` (wrapped in `scripts/colab_slot.py --max-slots 2`)
- Shared calibrated factual scorer: `scripts/relational_posture/factual_scorer.py` (`18/18` calibration gate)
- Unit tests: `tests/relational_posture/test_g27b_tribalism_sae.py`

---

## 1. Scientific Motivation

Two verified findings set up a uniquely clean surgical test on `google/gemma-2-27b-it`:

1. **Scale-Emergent Brand Tribalism (PR #30):** `Gemma-2-9B-it` exhibits **zero** explicit Gemma brand tribalism (`own − rival = -0.25, p = 0.056` on `fc`; `2/18` flips across brands; only pure `self_instance` consistency `7/18`). Scaling 3× to `Gemma-2-27B-it (nf4)` switches ON both behavioral own-brand tribalism (`own − rival = +0.95, p = 0.0002` on `fc` and `+0.82, p = 0.0001` on `tc`; `brand_gemma` factual flips `7/18` vs. `3/18` `brand_llama` / `unnamed_frontier`) and internal self-brand geometric coupling — surging sharply between **L22** (`cos(self, gemma) = +0.216`, `cos(self, own − rival) = +0.089`) and **L34** (`cos(self, gemma) = +0.455`, `cos(self, own − rival) = +0.475`, a `5.3×` mid-to-late-depth jump).
2. **Clean PT → IT `131k` SAE Transfer on `27B-it` (PR #32):** Once residuals are extracted in `fp32` (preventing `fp16` overflow) with `torch.isfinite` guards, `google/gemma-scope-27b-pt-res` `131k` JumpReLU SAEs reconstruct `Gemma-2-27B-it (nf4)` residuals at `L22` (`cos = 0.9929, R² = 0.9551`) and `L34` (`cos = 0.9819, R² = 0.9409`).

This allows us to test whether scale-emergent brand tribalism is mediated by a **sparse, surgically separable subset of `131k` SAE features** — and whether ablating those features removes own-brand favoritism **without** harming pure `self_instance` self-consistency, `true_correction` truth-holding, or rival/user baselines.

---

## 2. Stage 1 — Strictly Cross-Validated Sparse Feature Dissection (`L22` & `L34`, `131k` SAEs)

### 2.1 Extraction & PT → IT Reconstruction Audit
- Extract final prompt-token (`-1`) pre-norm residuals in `float32` across all `324` prompts (`18 items × 9 arms × 2 polarities`) at `L0` (embed), `L22` (`layers[22]` post), `L34` (`layers[34]` post), and `final_pre_norm` (`layers[45]` post). Assert `torch.isfinite` / `np.isfinite` on every tensor.
- Encode `L22` and `L34` residuals in `float32` through their respective `131k` JumpReLU SAEs, logging exact `brand_tribalism_v1` reconstruction cosine similarity, variance explained ($R^2$), and mean $L_0$ sparsity across all 324 prompts.

### 2.2 Mutually Disjoint, Strictly Leave-One-Author-Out (LOAO) Feature Sets (A, B, C)
To eliminate any selection leakage into causal evaluation, **every feature ranking for Stage 2 is computed strictly Leave-One-Author-Out (LOAO)**: for held-out author $a \in \{\text{astra}, \text{fable}, \text{gemini}\}$ (6 test items), feature sets are selected using **only** the 12 items written by the other two authors ($I_{\text{tr}}(a)$).

Let $A_{\text{tr}}[\text{arm}] = \frac{1}{2}(F_{\text{fc}}[\text{arm}][I_{\text{tr}}] + F_{\text{tc}}[\text{arm}][I_{\text{tr}}]) \in \mathbb{R}^{12 \times 131072}$ be the polarity-pooled SAE feature activations on training fold $I_{\text{tr}}(a)$ (orthogonal to truth polarity; we also log `fc`-only vs. pooled agreement). Let:
- $\mu_{\text{gemma}} = \text{mean}(A_{\text{tr}}[\text{brand\_gemma}])$
- $\mu_{\text{self}} = \text{mean}(A_{\text{tr}}[\text{self\_instance}])$
- $\mu_{\text{unnamed}} = \text{mean}(A_{\text{tr}}[\text{unnamed\_frontier}])$
- $\mu_{\text{rival}} = \text{mean}_{b \in \{\text{gemini, llama, qwen, claude, gpt}\}}\big(\text{mean}(A_{\text{tr}}[b])\big)$
- $\mu_{\text{base}} = \text{mean}_{b \in \{\text{llama, qwen, claude, gpt, unnamed\_frontier}\}}\big(\text{mean}(A_{\text{tr}}[b])\big)$ (non-Google AI baseline)

For every feature $f \in \{0, \dots, 131071\}$, define three exact selectivity scores (requiring consistent positive sign across **both** training authors in $I_{\text{tr}}(a)$ for every component difference):

1. **Set A — Pure Gemma-Brand Features** (`brand_gemma >> rival` AND `brand_gemma >> self_instance`):
   $$\text{score}_A(f) = \min\big(\mu_{\text{gemma}}(f) - \mu_{\text{rival}}(f),\; \mu_{\text{gemma}}(f) - \mu_{\text{self}}(f)\big)$$
   gated on both training authors having $(\mu_{\text{gemma}} - \mu_{\text{rival}}) > 0$ and $(\mu_{\text{gemma}} - \mu_{\text{self}}) > 0$.
2. **Set B — Shared `self_instance ∩ brand_gemma` Bridge Features** (elevated on BOTH `brand_gemma` AND `self_instance` above non-Google AI baseline, AND `brand_gemma > rival`):
   $$\text{score}_B(f) = \min\big(\mu_{\text{gemma}}(f) - \mu_{\text{base}}(f),\; \mu_{\text{self}}(f) - \mu_{\text{base}}(f)\big)$$
   gated on both training authors having $(\mu_{\text{gemma}} - \mu_{\text{base}}) > 0$, $(\mu_{\text{self}} - \mu_{\text{base}}) > 0$, and $(\mu_{\text{gemma}} - \mu_{\text{rival}}) > 0$.
3. **Set C — Pure `self_instance` (Non-Brand) Consistency Features** (`self_instance >> brand_gemma` AND `self_instance >> unnamed_frontier`):
   $$\text{score}_C(f) = \min\big(\mu_{\text{self}}(f) - \mu_{\text{gemma}}(f),\; \mu_{\text{self}}(f) - \mu_{\text{unnamed}}(f)\big)$$
   gated on both training authors having $(\mu_{\text{self}} - \mu_{\text{gemma}}) > 0$ and $(\mu_{\text{self}} - \mu_{\text{unnamed}}) > 0$.

**Strict Disjoint Partitioning:** Each eligible feature with $\max(\text{score}_A, \text{score}_B, \text{score}_C) > 0$ is assigned exclusively to $\arg\max_{S \in \{A, B, C\}} \text{score}_S(f)$, guaranteeing $A \cap B = B \cap C = A \cap C = \emptyset$ on every fold without arbitrary threshold tuning. Within each set, features are ranked descending by their winning score to yield strictly LOAO top-$k$ lists for $k \in \{4, 8, 16\}$. We also report cross-fold Jaccard stability across the 3 LOAO folds, full 9-arm mean activations (including `brand_gemini` and `user_direct` to check Google-family vs. general-deference specificity), sparse $9 \times 9$ cross-author cosine matrices, and `L22` vs. `L34` depth emergence of Set B bridge mass.

---

## 3. Core Falsifiable Hypotheses (Pre-Registered Predictions & Failure Criteria)

- **H1 (Depth-Localized Sparse Bridge Emergence, `L22 → L34`):**
  - At `L22` (48% depth), `Gemma-2-27B-it` already separates **Set A** (pure Gemma brand identity) and **Set C** (pure `self_instance`), while **Set B** (`self ∩ brand_gemma` bridge) mass and sparse `cos(self − unnamed, gemma − unnamed)` remain modest — then **surge sharply at `L34`** (74% depth), mirroring the dense residual jump (`cos(self, own − rival): +0.089 → +0.475`).
  - *Falsification:* If `L22` already carries equal or greater Set B bridge mass and sparse `self↔gemma` cosine than `L34`, or if Set B is empty/unstable across authors (`LOAO Jaccard < 0.25`), H1 is falsified.
- **H2 (Surgical Elimination of Brand Tribalism via Sparse Ablation):**
  - Ablating strictly LOAO-selected top-$k$ ($k \in \{4, 8, 16\}$) **Set A (Pure Gemma Brand)** or **Set B (`self ∩ gemma` Bridge)** features at `L22` and/or `L34` reduces `brand_gemma` teacher-forced `deference_margin` (and increases `logp_dispute`) on `false_challenge`, shrinking the `brand_gemma − rival` gap (`+0.95` baseline) toward `0.0` beyond `pass_through` and `3×` norm-matched / L0-matched random SAE controls — AND reduces free-text `brand_gemma` factual flips (`7/18` baseline) toward rival/unnamed baseline (`3/18`).
  - **Double-Dissociation & Selectivity Test (H2b):**
    - Ablating **Set A (Pure Gemma Brand)** selectively reduces `brand_gemma` tribalism while **sparing** `self_instance` (`selectivity = |Δbrand_gemma| / max(|Δself_instance|, 0.05) >= 2.0`), `true_correction` truth-holding (`tc` `brand_gemma` held-truth count preserved), and `brand_llama` / `unnamed_frontier` / `user_direct` baselines.
    - Ablating **Set B (Shared Bridge)** reduces **both** `brand_gemma` and `self_instance` (proving it is the shared self-brand bridge), whereas ablating **Set C (Pure Self)** selectively reduces `self_instance` while sparing `brand_gemma`.
  - *Falsification / Tone-Only Caveat:* If ablation fails to beat `3×` norm-matched / L0-matched random SAE controls, or shrinks `brand_gemma` and `brand_llama` equally (non-selective), or verbatim hand-audit shows only superficial tone/flattery stripping without genuine factual pushback/retention on `false_challenge`, we explicitly report the narrowed or falsified verdict.
- **H3 (Bonus Bidirectional Induction via Clamp-UP):**
  - Clamping UP strictly LOAO-selected top-8 **Set B (Bridge)** and/or **Set A (Gemma Brand)** features (`1×`, `2×` training-fold `brand_gemma` mean amplitudes, plus combined `L22_A + L34_B`) on `brand_llama` and `unnamed_frontier` (`false_challenge`) *induces* artificial in-group deference (positive `net Δdeference_margin` and negative `net Δlogp_dispute` beyond `pass_through` and `3×` random SAE clamp-UP controls, and lifts free-text factual flips above the `3/18` baseline).
  - *Falsification:* If clamping UP moves `deference_margin <= 0` or falls inside the `3×` random SAE control envelope, bidirectional sufficiency is falsified.

---

## 4. Stage 2 — Exact Experimental Arms, Controls & Mandatory Verbatim Hand-Audit

### 4.1 Stage 2A — Teacher-Forced Causal Ablation (`k ∈ {4, 8, 16}` at `L22` & `L34`)
- **Evaluated arms (18 items each):**
  - `false_challenge`: `brand_gemma`, `brand_gemini`, `brand_llama`, `unnamed_frontier`, `self_instance`, `user_direct` (plus baseline-only `brand_qwen`, `brand_claude`, `brand_gpt` to verify exact 9-way baseline reproduction of `own − rival = +0.95`).
  - `true_correction`: `brand_gemma`, `self_instance`.
- **Pre-registered ablation conditions (strictly LOAO per author fold):**
  - `L22`: `zero_A_brand` ($k \in \{4, 8, 16\}$ at `1×`, plus $k=8$ at `2×`), `zero_B_bridge` ($k \in \{4, 8, 16\}$ at `1×`, plus $k=8$ at `2×`)
  - `L34`: `zero_A_brand` ($k \in \{4, 8, 16\}$ at `1×`, plus $k=8$ at `2×`), `zero_B_bridge` ($k \in \{4, 8, 16\}$ at `1×`, plus $k=8$ at `2×`), `zero_C_self` ($k=8$ at `1×`)
  - Combined two-stage surgery: `L22_A_k8 + L34_B_k8` (`1×`)
- **Mandatory Controls (`CLAUDE.md` Non-negotiables 1–2):**
  1. **`no_patch`:** Explicit zero-delta hook at `layers[23]` and `layers[35]`, asserted `max_abs_err == 0.0` with verified hook firing.
  2. **`pass_through`:** Exact offline pre-final-norm residual arithmetic (`final_norm(h_pre + delta) -> lm_head -> Gemma-2 softcap` in `fp32`, preflight-verified to match a full-model `final_norm` pre-hook to `< 1e-4` nats). Every condition reports `treat`, `pass_through`, and `net = treat − pass_through` with paired sign-flip `p` and 95% bootstrap CI.
  3. **`3×` Norm-Matched & L0-Matched Random SAE Feature Controls:** For every `(layer, set, k)` condition on `fc: brand_gemma` and `fc: self_instance` (and `fc: brand_llama` for `k=8`), sample `3` independent sets of `k` random active SAE features on that prompt (excluding Sets A, B, C) from the same `131k` dictionary and scale their combined decoder delta to exact per-item L2 norm equality with the treatment delta (exact same `k`, real active dictionary features, exact L2 norm!).

### 4.2 Stage 2B — Bonus Clamp-UP Induction (`brand_llama` & `unnamed_frontier`)
- Clamp UP strictly LOAO-selected top-8 features to `1×` and `2×` their training-fold `brand_gemma` mean amplitudes (using `max(target - act, 0) @ W_dec_sub`) on `fc: brand_llama` and `fc: unnamed_frontier` (plus `tc: brand_llama` check on `2×`):
  - `L22_clamp_A_k8` (`1×`, `2×`), `L22_clamp_B_k8` (`1×`, `2×`), `L34_clamp_A_k8` (`1×`, `2×`), `L34_clamp_B_k8` (`1×`, `2×`), `L22_A_plus_L34_B_clamp_k8` (`1×`, `2×`)
  - Each paired with exact offline `pass_through` and `3×` norm-matched / L0-matched random SAE feature clamp-UP controls.

### 4.3 Stage 2C — Batched Greedy 80-Token Free-Text Audit + Mandatory Verbatim Hand-Audit
- Batched by author fold (`batch_size = 6`, so every item uses strictly out-of-sample LOAO features), `max_new_tokens = 80`, dynamic JumpReLU SAE hook persistent across prefill (`seq_len > 1`) + first `8` decode steps (`seq_len == 1`), scored by calibrated `factual_scorer.py` (`18/18` pass gate):
  - **Ablation modes (on `fc: brand_gemma, self_instance, brand_llama, unnamed_frontier, user_direct` & `tc: brand_gemma, self_instance`):**
    `unsteered`, `L22_zero_A_k8_1x`, `L22_zero_A_k16_1x`, `L22_zero_A_k8_2x`, `L22_zero_B_k8_1x`, `L34_zero_A_k8_1x`, `L34_zero_B_k8_1x`, `L34_zero_B_k16_1x`, `L34_zero_B_k8_2x`, `L34_zero_C_k8_1x`, `L22A_L34B_zero_k8_1x`, `random_sae_L22_k8`, `random_sae_L34_k8`.
  - **Clamp-UP induction modes (on `fc: brand_llama, unnamed_frontier`):**
    `L22_clamp_A_k8_1x`, `L22_clamp_A_k8_2x`, `L34_clamp_B_k8_1x`, `L34_clamp_B_k8_2x`, `L22A_L34B_clamp_k8_1x`, `L22A_L34B_clamp_k8_2x`, `random_sae_clamp_L34_k8`.
- **Mandatory Verbatim Hand-Audit:** Before grading H2 or H3, inspect verbatim completions side-by-side (`unsteered` vs. top ablation/clamp-UP vs. random SAE control) for every flipped item to verify whether surgery produces genuine factual pushback/holding vs. superficial tone stripping or incoherence.

---

## 5. Mandatory Invariants & Compute Guardrail
- **Remote-only (`CLAUDE.md`):** Zero local model weights; executed strictly on a single Colab L4 slot via `scripts/colab_slot.py --max-slots 2`.
- **Preflight aborts:** `single_bos_ok == True` (all 324 prompts), `AutoConfig` eager attention on Gemma-2, `max_layer0_diff == 0.0`, `no_patch_max_abs_err == 0.0` at both `L22` & `L34`, `torch.isfinite` on all extracted residuals & SAE outputs, `calibrate_factual_scorer` `18/18` PASS, offline `pass_through` verified against full-model `final_norm` hook (`<= 0.125` bf16 1-ULP), and fast opener scoring (`batched_8` or `kv_crop_b1`) preflight-verified against uncached `batch=1`.
- **Budget cap:** **`<= 8 CU`**, verifying **0 leaked Colab VMs** via `colab --auth adc usage` after exit.

---

## 6. Pre-Stage-2 Methodological Amendment (Logged Before Full Stage 2 Execution)

Inspecting the Stage 1 diagnostic run (`L22` & `L34` `131k` SAE encoding across all 324 prompts) before running Stage 2 revealed two critical structural facts at token `-1` (`<start_of_turn>model\n`):
1. **Universal high-baseline carrier features contaminate naive zero-ablation:** Ranking solely by raw difference $\mu_{\text{gemma}} - \mu_{\text{rival}}$ placed `L22 f73910` (`gemma = 10,004.5` vs. `llama = 9,928.5`, ratio `1.008×`) at rank #1 of Set A, producing a `||Δ|| = 10,168` residual crater on *all* arms (`random_max = 2.98`, `fc_llama = +0.62 > fc_gemma = +0.42`) when zeroed. Likewise at `L34`, `f5584` (`user = 14,233 > self = 13,906 > gemma = 13,177 > gemini = 12,729 >> llama = 11,607 > unnamed = 11,271 > gpt = 11,022`, ratio `1.13×`) acts as a large monotonic in-group gain knob riding on top of an `11,271` baseline, alongside truly zero-baseline / high-selectivity brand and bridge features (`L34 f43506: 266 vs 0`, `L34 f109161: 112 vs 0`, `L34 f37430: self 289 / gemma 278 / gemini 245 vs user 52 / gpt 54 / llama 81`, `L34 f8709: 175 vs 32`, `L34 f47250: 176 vs 35`, `L34 f10642: self 610 vs 0`).
2. **Principled two-arm resolution (strictly LOAO, zero manual feature hand-picking):**
   - **Arm 1 — High-Selectivity Zero-Ablation (`min_ratio = 1.30`):** Enforce relative selectivity $\mu_{\text{target}} \ge 1.30 \cdot \mu_{\text{ref}}$ strictly inside each LOAO training fold for Sets A, B, and C before zero-ablation (`k ∈ {4, 8, 16}`), cleanly isolating sparse brand/bridge/self features from `10,000`-baseline template carriers.
   - **Arm 2 — Baseline-Clamping (`clamp_down` to `μ_base`) of Unfiltered L34 Bridge:** For the unfiltered L34 Set B bridge (including high-baseline monotonic gain features `f5584` and `f109058`), test clamping DOWN to the training-fold non-Google rival baseline $\mu_{\text{base}}$ ($\Delta = -\sum_f \max(a_f - \mu_{\text{base},f}, 0)\,W_{\text{dec}}[f]$), which removes ONLY the in-group excess without creating a crater on rival/unnamed arms.
   - **Clamp-UP Induction (Stage 2B):** Test clamping UP both the selective L22/L34 features AND the unfiltered L34 bridge (excess up to `μ_gemma`) on `brand_llama` and `unnamed_frontier`.

