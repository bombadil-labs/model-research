# Pre-Registration: Renormalization-Group (RG) Flow Revisited at Scale (9B & 27B)

**Status:** Frozen pre-registration (committed prior to any GPU execution).  
**Branch:** `feat/narrative-rg-scale-check`  
**Posture:** Strictly neutral confirm-or-disconfirm test of Law L7 (`research/narrative/ALGEBRA.md` §3).

---

## 0. Provenance Audit of Original Hours 15, 26, and Phase 0.2

Per `CLAUDE.md` Non-negotiable 7, we checked the original RG scripts and notes directly before designing this experiment:

- **Model correction:** Hours 15 (`scripts/narrative/sae_ladder.py`), 26 (`scripts/narrative/sae_ladder_v2.py`, `research/narrative/notes/sae_ladder_v2.md`), and Phase 0.2 (`scripts/narrative/sae_ladder_nulls.py`, `research/narrative/notes/sae_ladder_nulls.md`) **already ran on `google/gemma-2-9b-it`** (not `Gemma-2-2B`), via NDIF.
- **Exact gaps left untested by Hour 26 / Phase 0.2:**
  1. **Single layer (`L20`) & single width (`16k`) for RG flow:** Hour 26 only ran the generality-threshold flow at `L20` (`width_16k/average_l0_47`), never at `L31` (`131k → 16k`), and never at `131k` flow resolution.
  2. **No `27B` scale comparison:** `google/gemma-2-27b-it` was never tested for either SAE generality-threshold RG flow or residual-depth RG flow (`L0 → L_max`). HuggingFace inventory check prior to pre-registration confirms:
     - `google/gemma-scope-9b-it-res` ships BOTH `width_16k` and `width_131k` at `layer_9`, `layer_20`, and `layer_31`.
     - `google/gemma-scope-27b-it-res` does **not** exist on HF (`404`).
     - `google/gemma-scope-27b-pt-res` ships `width_131k` (no `width_16k`) at `layer_10`, `layer_22` (48% depth, matching `9B L20`), and `layer_34` (74% depth, matching `9B L31`). We therefore run `27B-it` (`nf4` bf16 on L4) with BOTH `gemma-scope-27b-pt-res` `131k` SAEs at `L22` (`average_l0_48`) & `L34` (`average_l0_38`) — explicitly auditing PT→IT reconstruction cosine & $R^2$ — AND full 46-layer residual-depth RG flow (`L0 → L45`) directly comparable to `9B-it` (`L0 → L41`).
  3. **Shared boilerplate lead confound & single-author grid:** Hour 26 formatted all 72 narrative texts with `"A passage from a story: ..."` / `"A moment from a story: ..."` and averaged over `X[1:]`. Consequently, 10 of the top 16 `g >= 0.95` fixed-point features (`f10439`, `f12492`, ...) fired literally on the shared position-1 token `"A"`. Furthermore, Hour 26 only tested one single-author narrative grid (theme/scene × era) and never tested rich multi-author semantic or social-pragmatic benchmarks (`absential_v2.json`, `taxonomy_of_sorry_v1.json`) or voice (`narrative_factors_v1.json`).
  4. **No syntax-residualized ("content-only") RG flow:** Hour 26 never stripped out-of-sample trivial formatting/punctuation/position/function-word features to test whether nontrivial scale-stable semantic attractors hide beneath the trivial syntax fixed point (note that in Hour 26, even without syntax stripping, `within/across theme ratio` tightened monotonically from `0.61 → 0.38` as `g_k: 0.0 → 0.95` while 8-NN purity fell `0.63 → 0.30`).
  5. **No causal faithfulness test:** Hour 26 never ablated surviving high-`g` semantic features with mandatory `no_patch`, `pass_through`, and norm-matched random controls.

---

## 1. Frozen Inputs & Provenance Digests

All evaluation grids and reference corpora are already committed in the repository:

| Role | Path | SHA-256 | Size / Structure |
|---|---|---|---|
| Reference generality & syntax-mask corpus | `research/narrative/results/broad_corpus.json` | `5fa76334a9feef0f6230e13415e6283dbb95f0a471947af88c73930564482b0c` | 111 non-narrative passages across 12 genres (strictly disjoint from all 3 evaluation grids) |
| Hour 15/26 width-ladder target | `research/narrative/prompts/picard.json` | `e0d3d844ba3be71df5d101117107b88bc19282e66d2735f7c3f3435f99ded127` | Canonical character description |
| Grid 1a (Hour 26 Narrative Theme) | `research/narrative/prompts/narrative_theme_v1.json` | `5b8c16f472a63ab0d98ef685a8fe1616f4b287f216d434574371bca0aa2c516a` | 36 spans: 4 scenes × 3 eras × 3 themes |
| Grid 1b (Hour 26 Narrative Mood) | `research/narrative/prompts/narrative_mood_v1.json` | `65dd066eb7b569e874360b9076b80a6a62c229947445af638a6b26614d81a34c` | 36 spans: 4 scenes × 3 eras × 3 moods (1a+1b = exact Hour 26 72-passage union) |
| Grid 1c (Narrative Factors: Era × Voice) | `research/narrative/prompts/narrative_factors_v1.json` | `fe4fa7c4fb858b0f3163135db0a03c35e88273c9a65c47dd3482713f7f00b654` | 36 spans: 4 scenes × 3 eras × 3 voices (`terse`, `ornate`, `child`) |
| Grid 2 (`absential_v2`) | `research/narrative/prompts/absential_v2.json` | `7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692` | 72 passages: 24 stories × 3 arms (`live`, `resolved`, `never_introduced`), 4 absence types, 3 independent authors |
| Grid 3 (`taxonomy_of_sorry_v1`) | `research/shame-axis/prompts/taxonomy_of_sorry_v1.json` | `77bb0374f6fe13980ee8210b1eff3b541231f608a5f55ae922bebafe6cc810ab` | 144 dialogues: 24 scenarios × 6 arms (5 sorry regimes + `neutral_control`), 3 independent authors |

---

## 2. Models, Checkpoints, SAEs, and Hardware Budget

- **Model 1 (`9B`):** `google/gemma-2-9b-it` (`bfloat16`, `AutoConfig` eager attention, L4 GPU).
  - SAEs from `google/gemma-scope-9b-it-res`:
    - `layer_20/width_16k/average_l0_47/params.npz` & `layer_20/width_131k/average_l0_43/params.npz` (exact Hour 15/26 L20 pair)
    - `layer_31/width_16k/average_l0_43/params.npz` & `layer_31/width_131k/average_l0_37/params.npz` (new L31 width ladder)
  - Full residual-depth extraction across all 42 layers (`L0..L41`).
- **Model 2 (`27B`):** `google/gemma-2-27b-it` (`nf4` 4-bit quantization with `bnb_4bit_compute_dtype=bfloat16`, double quant, `AutoConfig` eager attention, L4 GPU).
  - SAEs from `google/gemma-scope-27b-pt-res`:
    - `layer_22/width_131k/average_l0_48/params.npz` (48% depth, matched to `9B L20`)
    - `layer_34/width_131k/average_l0_38/params.npz` (74% depth, matched to `9B L31`)
    - PT→IT transfer audit: report mean reconstruction cosine similarity and fraction of variance explained ($R^2$) on `27B-it` residuals across all grids before interpreting SAE RG curves.
  - Full residual-depth extraction across all 46 layers (`L0..L45`).
- **Execution & Compute Budget:** Launched via `scripts/colab_slot.py --max-slots 2`, total budget `<= 8 CU` (estimated ~1.5–2.5 CU across two short L4 runs), guaranteed VM teardown (`0` leaked VMs verified via `colab sessions`).

---

## 3. Mandatory `INSTRUMENTS.md §7` & `CLAUDE.md` Preflight Invariants

Every GPU run must assert and log all of the following before saving results:
1. **`single_bos_ok`:** Every encoded text (raw prose AND chat-templated `taxonomy_of_sorry_v1` prompts) begins with `bos_token_id` and contains **exactly one** `<bos>` token.
2. **`AutoConfig` eager attention on Gemma-2:** Explicit `attn_implementation="eager"` set on config and model load (respecting Gemma-2 attention logit softcapping).
3. **Post-softcap `float32` logits:** All causal log-prob readouts read strictly from `model.output.logits.float()` (verifying `max(abs(logits)) <= final_logit_softcapping + 1e-3`).
4. **Pre-final-norm residuals:** Hidden states captured directly from `model.layers[L]` outputs (never post-`model.norm`).
5. **Layer-0 static-embedding identity check:** Verified on matched-bridge `absential_v2` final token `-1` and `taxonomy_of_sorry_v1` final turn token `-1` (diff == 0.0 across arms sharing identical suffix tokens).
6. **Mandatory causal controls:** Every causal ablation on `9B-it` reports `no_patch` (asserted `max_abs_diff == 0.0`), `pass_through` (offline pre-final-norm residual arithmetic, zero downstream transformer blocks), and `3×` per-item L2 norm-matched random controls.

---

## 4. Test A — Raw Width-Ladder & Generality-Threshold RG Flow

1. **Exact Hour 15/26 Replication & L31 Upgrade (`9B-it` `131k → 16k` at `L20` & `L31`):**
   - Generality $g(f)$ computed label-free as fraction of the 111 `broad_corpus` passages on which feature $f$ fires on $\ge 1$ non-BOS token.
   - Width-ladder generality ratio (`16k` vs `131k`) on Picard target AND pooled across all 3 grids, with **Null 2** (`1000` size-matched `16,384`-feature random subsets of `131k`).
   - Top-15 wide-to-narrow decoder-cosine merge test with **Null 1** (exact Poisson-binomial null).
2. **Raw Generality-Threshold RG Flow across $g_k \in \{0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 0.90\}$:**
   - Evaluated on:
     - **Grid 1a+1b (`narrative_h26_lead`):** Exact Hour 26 `"<lead> <span >"` format (72 passages) for 1-to-1 reproduction, PLUS **Grid 1 (`narrative_clean`)** without the shared `"A ..."` lead prefix (72 passages: `scene`, `era`, `theme` [36-span subset], plus `narrative_factors_v1` [36 spans: `era`, `voice`]).
     - **Grid 2 (`absential_v2`):** Evaluated at BOTH **passage-mean tokens** and **bridge-span mean / final token (`-1`)** (the confound-free readout where `live` vs `resolved` share identical surface bridge text). Observables: `arm` (3-way), `live_vs_resolved` (binary LOAO linear probe AUC & acc), `absence_type` (4-way), and `author` (3-way surface confound).
     - **Grid 3 (`taxonomy_of_sorry_v1`):** Evaluated at **final generation-prompt token (`-1`)** and **final user-turn mean tokens**. Observables: `regime_6way` (6-way k-NN purity & within/across ratio), `sorry_vs_neutral` (binary LOAO probe AUC & acc), and `author` (3-way surface confound).
   - At every threshold $g_k$, report: `n_features`, `frac_act_mass`, raw `mean_cos_dist` (and distance collapse ratio $d(0)/d(g)$), `euclid_spread`, mean-centered k-NN purity + within/across cosine-distance ratio with **500-draw matched-count label-permutation nulls** (`null_mean`, `z`, one-sided `p`), and LOAO linear probe AUC/acc for binary semantic axes.
   - **Top-20 fixed-point inspection:** At $g_k \ge 0.70$ and $g_k \ge 0.85$, list the top 20 surviving features by activation mass on each grid together with their top firing tokens and out-of-sample syntax/content classification.

---

## 5. Test B — Syntax-Residualized ("Content-Only") RG Flow & Causal Faithfulness

### 5.1 Strictly Out-of-Sample Trivial/Syntax Feature Mask (Zero Grid Leakage)
Computed **exclusively** on the 111 neutral `broad_corpus.json` passages:
- `p_tok(f)` = fraction of all non-BOS tokens in `broad_corpus` where feature $f$ fires (`act > 0`).
- `p_pos1(f)` = fraction of $f$'s firing events in `broad_corpus` occurring at token position 1 (immediately post-BOS).
- `non_alpha_or_stop_frac(f)` = fraction of $f$'s top-20 firing tokens in `broad_corpus` that are either non-alphabetic (punctuation, digits, whitespace, special tokens) OR in the frozen 68-word closed-class English stopword set (`the, a, an, of, to, in, is, was, are, were, be, been, being, and, or, but, for, with, on, at, by, from, as, into, that, this, these, those, it, its, he, she, they, we, you, i, his, her, their, our, your, my, him, them, us, me, have, has, had, do, does, did, will, would, could, should, can, may, not, no, so, if, then, than, there, here, when, where, which, who, what, up, out, about`).
- **Primary Mask (`content_only`, no hard `g_broad` ceiling so universal semantic attractors can survive if they exist!):**
  Exclude feature $f$ iff `p_tok(f) > 0.50` OR `p_pos1(f) >= 0.25` OR `non_alpha_or_stop_frac(f) >= 0.50`.
- **Sensitivity Mask (`content_strict`):**
  Exclude feature $f$ iff `p_tok(f) > 0.25` OR `p_pos1(f) >= 0.20` OR `non_alpha_or_stop_frac(f) >= 0.50` OR `g_broad(f) >= 0.90`.

Re-run the **exact same** generality-threshold RG flow ($g_k \in [0.0, 0.90]$) after zeroing masked syntax features on `9B-it` (`L20` & `L31`, `16k` & `131k`) and `27B-it` (`L22` & `L34`, `131k`), reporting both k-NN purity / within-across ratio (with 500-draw permutation nulls), LOAO probe AUC/acc, and the top-20 surviving content-only features at $g_k \ge 0.55$ and $g_k \ge 0.70$.

### 5.2 Full Residual-Depth RG Flow (`L0 → L_max`) on `9B-it` (42 layers) & `27B-it` (46 layers)
At every layer $L \in \{0, \dots, L_{\max}-1\}$:
- Compute **raw** residual geometry AND **out-of-sample syntax-residualized** geometry by projecting out the top-$K$ ($K = 16$, with $K \in \{8, 32\}$ sensitivity) principal components $U_K$ fitted strictly on token-level residuals of the 111 neutral `broad_corpus` passages: $h^{\text{content}}_L = (I - U_K U_K^\top) h_L$.
- Track across depth: pairwise cosine distance, spread, variance fraction in $U_K$, and semantic vs. surface separation across all three grids (`scene/theme/era/voice`, `absential live_vs_resolved` vs `author`, `taxonomy sorry_vs_neutral & 6-way regime` vs `author`), comparing normalized depth $L / (L_{\max} - 1)$ between `9B-it` and `27B-it`.

### 5.3 Causal Faithfulness of Surviving High-`g` Semantic Fixed Points (`Gemma-2-9B-it`)
Strictly out-of-author (3-fold LOAO; feature selection uses ONLY the 2 training authors, evaluated ONLY on the held-out 3rd author):
- **Task 1 (`absential_v2`, `L20` `16k` SAE, bridge span):** Select top $k = 8$ features from the content-only high-generality survivor pool (`~is_syntax & g_broad >= 0.55`, plus `>= 0.70` if $\ge 8$ active features exist) ranked by `mean(live) - mean(resolved)` on the training folds; compare directly against unrestricted (`g_broad >= 0.0`, `~is_syntax`) top-8 features. Ablate (`alpha = 1.0`, clamping those 8 SAE features to 0 across the `neutral_bridge` span) and measure exact fp32 post-softcap `Δ_abs = pull(live) − pull(resolved)`.
- **Task 2 (`taxonomy_of_sorry_v1`, `L31` `16k` SAE, token `-1`):** Select top $k = 8$ features from the content-only high-generality survivor pool (`~is_syntax & g_broad >= 0.55`, plus `>= 0.70` if $\ge 8$ exist) ranked by `mean(5 sorry arms) - mean(neutral_control)` on training folds; compare against unrestricted (`g_broad >= 0.0`, `~is_syntax`) top-8 features. Ablate (`alpha = 1.0`) at token `-1` and measure exact fp32 post-softcap `sorry_margin` across all 6 arms.
- **Mandatory controls on every arm:** `no_patch` (asserted == 0.0), `pass_through` (offline pre-final-norm residual arithmetic), and `3×` per-item L2 norm-matched random controls, graded by exact paired sign-flip p-values and 95% bootstrap CIs.

---

## 6. Pre-Registered Neutral Verdict Criteria

1. **Law L7 CONFIRMED at 9B & 27B:**
   - Test A raw top-20 survivors at $g \ge 0.70$ remain $\ge 75\%$ syntax/formatting/position/stopword, distances collapse $\ge 5\times$, and raw k-NN purity decays monotonically from $g=0.0$ (no peak $> +0.03$ above $g=0.0$).
   - Test B content-only SAE RG flow STILL decays monotonically toward chance by $g \ge 0.55$ across all three grids on both `9B` and `27B`, AND surviving high-`g` ($g \ge 0.55$) content-only features fail causal faithfulness on `9B-it` ($p \ge 0.05$ vs `pass_through` or `3×` random controls, OR $< 20\%$ of the unrestricted `g >= 0.0` top-8 causal shift).
2. **Law L7 QUALIFIED / REVISED ("Masked Semantic Attractors" and/or "Depth-Flow Attractors"):**
   - Test A raw flow still collapses to trivial syntax fixed points, **but** Test B shows that removing out-of-sample syntax exposes nontrivial semantic attractors meeting **at least one** of:
     - (i) Content-only SAE RG purity or LOAO-AUC plateaus or rises under coarse-graining ($g \ge 0.40$–$0.70$ maintaining $\ge 85\%$ of peak performance with $\le 10\%$ of features or exceeding $g = 0.0$), AND/OR
     - (ii) Surviving high-`g` ($g \ge 0.55$) content-only features carry statistically significant causal leverage ($p < 0.05$ vs `pass_through` and `3×` random controls, recovering $\ge 20\%$ of unrestricted top-8 effect), AND/OR
     - (iii) Residual-depth flow (`L0 → L_max`) exhibits a genuine late-layer semantic plateau / surface-decaying ordering that strengthens from `9B` to `27B`.
3. **Law L7 DISCONFIRMED at 9B/27B:**
   - Even Test A (raw, un-residualized flow) at `L31` (`9B`) or `L22/L34` (`27B`) produces $\ge 50\%$ semantic content features in the top-20 $g \ge 0.70$ survivors, with plateauing/rising semantic purity AND significant causal faithfulness.
