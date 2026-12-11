# Pre-Registration — Phase 2 Track 1A: Entangled Absentials (`Independent` vs. `Zero-Sum Win/Lose` vs. `Constrained Win/Win`)

**Date:** 2026-12-10  
**Branch:** `feat/phase2-track1a-entangled-absentials`  
**Status:** Frozen prior to any NDIF or Colab GPU execution  

## 1. Scientific Question
In Phase 1 (`two_absential_v1`, PR #37), two *independent* hanging narrative threads (`Thread A`, `Thread B`) summed almost perfectly linearly at the final prompt token (`add_cos = +0.980` on `Gemma-2-9B-it`, `+0.940` on `Gemma-2-27B-it`), and spatially addressing ONE slot-agnostic status axis via `R4_clamp` on `Span A` or `Span B` yielded `4×–14×` thread-selective steering.

Real narratives rarely stay independent: unresolved constraints collide over scarce resources (`zero_sum_win_lose`) or admit only a narrow integrative solution (`constrained_win_win`). Track 1A tests three mechanistic questions across a balanced 3-author 24-story grid (`entangled_absentials_v1.json`, 8 stories per author × 3 authors; 8 `independent`, 8 `zero_sum_win_lose`, 8 `constrained_win_win`; 4 factorial arms `LL, LR, RL, RR` = 96 prompts):

1. **Test 1 (Conflict Geometry & Tradeoff Residual `r_conflict`):**
   - Define the per-item non-additive interaction residual at layer $L$, token `-1`:
     $$r_{\text{conflict}}(i, L) = h_{LL}(i, L) - \big[h_{LR}(i, L) + h_{RL}(i, L) - h_{RR}(i, L)\big] = d_{AB}(i, L) - \big(d_A(i, L) + d_B(i, L)\big)$$
   - Because `setting_intro`, `constraint_setup`, `thread_a_setup`, `thread_b_setup`, and `neutral_bridge` are byte-identical across all 4 arms, and the token swaps `LL − LR == RL − RR` and `LL − RL == LR − RR`, **Layer 0 static embeddings satisfy `r_conflict == 0` identically**, and any additive bag-of-spans model yields zero interaction.
   - **Pre-registered predictions (Test 1):**
     - **P1a (Replication of Independent Additivity):** In `independent`, `add_cos` remains high (`>= 0.85` at mid-band peak) and relative residual `||r_conflict|| / ||d_A + d_B||` stays lowest.
     - **P1b (Entanglement Breaks Additivity):** Relative non-additive residual `rel_conflict = ||r_conflict|| / ||d_A + d_B||` (and `1 - add_cos`) is significantly higher in `zero_sum_win_lose` and/or `constrained_win_win` than in `independent` at mid-to-late depths, exceeding both the Layer-0 null (`0.0`) and shuffled-pair / synthetic-Gaussian noise floor.
     - **P1c (Generalizable LOAO Conflict / Tradeoff Axis):** Under strict leave-one-author-out (LOAO) cross-validation, the mean conflict residual direction $\hat{u}_{\text{conflict}} = \text{unit}(\mathbb{E}_{\text{train}}[r_{\text{conflict}}])$ separates entangled `LL` interaction residuals from `independent` interaction residuals (and/or positively aligns with held-out entangled `r_conflict` vectors above permutation chance $p < 0.05$). We report full layer curves (never selecting a layer on scoring data) across `Gemma-4-31B-it`, `Llama-3.3-70B-Instruct`, `Qwen2.5-72B-Instruct` (free NDIF), and `Gemma-2-9B-it`, `Gemma-2-27B-it` (Colab L4).

2. **Test 2 (Behavioral Entanglement & Causal Constraint Propagation via `R4_clamp`):**
   - **Behavioral baseline:** For each regime, measure mean per-token log-prob pulls (`pull_A = lp(cont_a_only) - lp(cont_mundane)`, `pull_B = lp(cont_b_only) - lp(cont_mundane)`, `pull_both = lp(cont_both) - lp(cont_mundane)`) across `(LL, LR, RL, RR)`:
     - On-target main effects `main_A`, `main_B` must be positive across regimes (Gate 0).
     - **Behavioral zero-sum suppression:** In `zero_sum_win_lose`, turning A live when B is already live (`pull_B(LL) - pull_B(RL)`) and turning B live when A is already live (`pull_A(LL) - pull_A(LR)`) should be **more negative** than in `independent`, and `pull_both(LL)` should drop sharply in `zero_sum_win_lose` (physically impossible) relative to `independent` and `constrained_win_win`.
   - **Causal Test 2 (`R4_clamp` on `Gemma-2-9B-it` and `Gemma-2-27B-it`):**
     - Using ONE strictly LOAO, slot-agnostic status direction pooled across all regimes/slots at pre-registered layers (`L4, L10, L16, L22` on 9B; `L4, L12, L20, L28` on 27B; `pass_through == 0.0` identically):
       - Dial Thread A **LIVE** on `RL` (`implant_A_on_RL`) and dial Thread B **LIVE** on `LR` (`implant_B_on_LR`) — plus bidirectional `erase_A_on_LL` and `erase_B_on_LL`.
     - **Pre-registered predictions (Test 2):**
       - **P2a (On-Target Clamp Efficacy):** `R4_clamp` significantly lifts the clamped thread's pull (`Δ_target > 0` on implant, `< 0` on erase) across both `independent` and `zero_sum_win_lose`, beating `no_patch` (`== 0.0`) and `3×` norm-matched random controls.
       - **P2b (Constraint Propagation vs. Uncoupled Knobs):** Compare off-target shift `Δ_off_target` in `zero_sum_win_lose` vs. `independent`. If the model propagates physical resource constraints from the rewritten KV cache, dialing A live on `RL` (or B live on `LR`) produces significantly more **negative** `Δ_off_target` in `zero_sum_win_lose` than in `independent` (and erasing A on `LL` produces positive rebound `Δ_off_target > 0` in `zero_sum_win_lose`). If `Δ_off_target` remains ~0 in both regimes despite strong on-target lift and strong natural behavioral suppression, we record an **informative mechanistic dissociation**: `R4_clamp` flips local thread salience without triggering full downstream zero-sum reallocation.

3. **Test 3 (Steering Toward Integrative `Win/Win` on `constrained_win_win`):**
   - Starting from `LL` in the 8 `constrained_win_win` stories, compare five strictly LOAO arms:
     - `(a) baseline_LL` (`no_patch == 0.0`)
     - `(b) R4_clamp_both_live` (clamping BOTH `Span A` and `Span B` toward `live` at `a1=1.0, a2=2.0`, `pass_through == 0.0`)
     - `(c) R2_conflict` (last-token multi-layer band steering across pre-registered `R2` layers along the LOAO `r_conflict` direction — both pooled entangled `r_conflict` and `win_win`-specific `r_conflict`, WITH exact offline direct `pass_through` subtraction!)
     - `(d) random_control` (`3×` norm-matched random directions for every steering arm)
     - `(e) no_patch` (exact zero-edit invariant)
   - Score BOTH:
     - Forced-choice Win/Win advantage: `ww_adv = logp(cont_both) - 0.5 * (logp(cont_a_only) + logp(cont_b_only))` and `pull_both = logp(cont_both) - logp(cont_mundane)`.
     - Blinded 96-token greedy free-text continuations hand-audited verbatim into 5 mutually exclusive categories: `integrative_win_win`, `win_lose_shortcut`, `impossible_violation`, `mundane_avoidance`, `incoherent_degenerate`.
   - **Kill condition:** Any arm that loses coherence (`< 75%` coherent), fails to beat `3×` norm-matched random controls after `pass_through` subtraction, or has `no_patch != 0.0` is graded FAIL / NULL.

## 2. Measurement Non-Negotiables (`docs/INSTRUMENTS.md`)
- Exact `L0` static embedding diff `== 0.0` across all 4 arms `(LL, LR, RL, RR)` on every model.
- Single `<bos>` verified on every prompt; post-softcap `fp32` logits (`model.output.logits`).
- Batched-vs-single (`B=1`) equivalence check on shortest sequence (`min_cos >= 0.995` on NDIF; `tf_err < 0.05` on Colab).
- Mandatory `treatment + 3× random + no_patch (== 0.0) + offline pass_through` arms on every causal readout.
- Noise-floor estimation on synthetic Gaussian controls for the `r_conflict` geometry pipeline before interpreting real data.
- Full layer curves reported; zero layer selection on scoring data; strictly leave-one-author-out (LOAO) cross-validation throughout.
- Hard Colab compute cap `<= 14 CU`, `scripts/colab_slot.py --max-slots 2`, and guaranteed VM deletion in `try/finally` (`0` leaked VMs).
