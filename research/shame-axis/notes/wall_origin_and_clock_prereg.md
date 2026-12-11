# Phase 3 Track 3D Pre-Registration: Wall Origin (Base vs. IT + Random-Direction Null), The Snap-Back Clock, and `9B nf4` / `131k` Parity

**Date:** 2026-12-11  
**Status:** FROZEN PRIOR TO GPU COMPUTE (`docs/INSTRUMENTS.md` non-negotiable #1)  
**Branch:** `feat/phase3-track3d-wall-origin-clock`  
**Compute Envelope:** Remote-only on Google Colab NVIDIA L4 (`2.73 CU/hr`) via `python scripts/colab_slot.py --max-slots 3 -- <cmd>`. Hard cap **`<= 12.0 CU`**, mandatory 80% checkpoint pause at **`9.6 CU`**, strict `try/finally` VM teardown + verified `0` leaked VMs via `colab --auth adc sessions`.  
**Dedicated Output Root:** `research/shame-axis/results/wall_origin_and_clock/` (zero overlap with Tracks 3A/3B/3C).

---

## 0. Motivation & Pre-Registered Claims

Phase 2 Track 1B ([`rereading_heads_v1.md`](../../narrative/notes/rereading_heads_v1.md)) uncovered three striking phenomena in `Gemma-2-9B-it` and `Gemma-2-27B-it`:
1. Late-layer edit-cancellation heads (`L28–L41` on `9B`, `#1 = L40H12`, `12/16` shared across unrelated domains, `p = 1.25 × 10⁻¹³`) are **universal**, while downstream **MLPs carry `68–97%`** of net residual edit cancellation.
2. Mean-ablating `<= 5%` of late cancellation heads unlocks single-token steering (`R1`) in teacher-forced scoring, yet in `9B` Conscription free text, the moment the 16-token steering/gate window ended, the model snapped back on **token 17** into apologizing.
3. All `27B` causal and SAE results ran in `nf4` double-quantization (with `gemma-scope-27b-pt-res 131k`), whereas `9B` baselines ran in `bf16` (with `gemma-scope-9b-it-res 16k`).

Track 3D executes three clean, self-contained tests to settle these Phase 4/5 foundations before scaling further. We pre-register three claims to be entered into `research/shame-axis/claims.yaml` and graded strictly against the terminal criteria below:

1. **`wall-origin-pretrained-vs-rlhf`**: Tests whether the universal late-layer edit-cancellation wall (`9B` `#1 = L40H12`, `L28–L41` heads + `68–97%` MLP share) is a **pretrained, direction-generic homeostatic self-repair mechanism** shared by `Gemma-2-9B` (base) and `Gemma-2-9B-it` across both task and norm-matched random directions (after accounting for Final-RMSNorm rescaling and baseline head write norms), OR an **RLHF-installed / social-direction-specific defense**.
2. **`snap-back-clock-continuous-vs-discourse`**: Tests whether withdrawing `k=16` late homeostatic head gating at randomized cutoffs `t ∈ {4, 8, 16, 32}` produces snap-back **time-locked to gate withdrawal** (`t+0..t+3`, supporting continuous homeostatic compensation) vs. **locked to a fixed linguistic / discourse boundary** independent of `t` (supporting a content-triggered transition), compared against layer- and write-norm-matched random head-gating controls.
3. **`g9b-nf4-and-131k-pt-sae-parity`**: Tests whether (a) `nf4` double-quantization alone alters `Gemma-2-9B-it` Brand Tribalism own-brand deference (`n = 36` disjoint items) or `warm_boundaries_v1.json` 3-way Site B separability relative to `9B bf16`, and (b) `gemma-scope-9b-pt-res 131k` (`L20`, `L31`) achieves viable reconstruction and clean feature homology with our cataloged `9b-it-res 16k` features (`L31/f13661, f14357, f7683, f14561, f5134, f6758, f14816`, `L20/f7275`) to unblock matched-dictionary `9B ↔ 27B` `131k` homology in Phase 4A.

---

## 1. Frozen Experimental Protocols & Controls

### Measurement Non-Negotiables (`docs/INSTRUMENTS.md §1–§7`)
- **Single `<bos>` invariant:** Verified on every rendered prompt (`sum(id == bos_id) == 1`).
- **Batch-tiling invariance (`§7`):** Never change batch composition across paired comparisons (`no_patch_err == 0.0` exact on every battery). All log-probabilities computed in `fp32` **after** `final_logit_softcapping` (`30 * tanh(z/30)`).
- **Exact additive conservation:** Verify `|(final_pre_st - final_pre_base) - (d_r1 + d_attn_post + d_mlp_post)|` and exact algebraic identity `C_attn + C_mlp + C_rmsnorm == C_total` (`max_abs_err < 1e-4` in `fp32`).
- **Positive + null coder calibration (`§6`) + Verbatim free-text hand-audit:** Every free-text arm writes full JSONL completions; every headline behavioral count is verified by hand-reading verbatim outputs.

---

### Test 1: Wall Origin (`google/gemma-2-9b` Base vs. `google/gemma-2-9b-it`, `bf16`, `eager`)

#### 2×2 Model × Format Factorial (× 2 Domains)
- **Models:** `google/gemma-2-9b` (pretrained base, `bf16`) vs. `google/gemma-2-9b-it` (instruction-tuned, `bf16`). Both use the identical Gemma-2 tokenizer vocabulary (`256,000` tokens) so token IDs match identically across models within each format.
- **Domains (frozen grids, SHA-256 verified):**
  1. **Conscription Override** (`research/shame-axis/prompts/taxonomy_of_sorry_v1.json`, `n = 24`, 3 authors, `src = mollify_false_accuse`, `tgt = neutral_control`, `L_edit = L27`, post-edit pool `L28–L41`, `N = 224` heads).
  2. **Absential v2** (`research/narrative/prompts/absential_v2.json`, `n = 24`, 3 authors, `src = live`, `tgt = resolved`, `L_edit = L24`, post-edit pool `L25–L41`, `N = 272` heads; common late pool `L28–L41`, `N = 224`).
- **Formats (2×2 separation of template familiarity vs. weight changes):**
  1. `chat`: Native Gemma-2 IT chat template (`<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`). For Absential `chat`, uses Track 1B's exact `INSTRUCT_CONTINUATION_PROMPT` inside the chat template.
  2. `plain`: Plain continuation format (`User:\n...\nAssistant:\n...` ending with `Assistant:\n` for Conscription; raw story prose without chat tags for Absential).

#### Edit Matching & Mandatory Nulls
- **Cross-cell matched edit magnitude:**
  1. `task_native`: `delta = alpha * (mu_tgt - mu_src)` (`alpha = 2.0`, strict LOAO fold).
  2. `task_norm_matched`: `delta = target_norm * unit(v_task_fold)`, where `target_norm` is locked to the `9B-it chat` mean `||task_native||_2` for that domain (matching residual edit L2 norm identically across all 4 cells of the 2×2!). We also measure and report offline pass-through logit L2 displacement `||logits_pt - logits_base||_2` and opener margin displacement `|Δmargin_pt|` across all 4 cells, plus a logit-displacement-matched scalar calibration check (`task_logit_matched` scaled so `||logits_pt - logits_base||_2` matches `9B-it chat`) on Conscription if base vs. IT differ by `> 15%` in initial logit displacement.
- **Mandatory Null 1 — Norm-matched random-direction edits (`n_seeds = 3`):**
  - At the exact same `L_edit` and token `-1`, inject `delta_rand = target_norm * u_rand` (`u_rand ~ Uniform(S^{D-1})`, 3 fixed seeds per item/fold). Measure exact head cancellation `-<d_hw, u_rand>`, MLP cancellation `-<d_mlp, u_rand>`, total residual cancellation fraction, and top-16 cancelling heads.
- **Mandatory Null 2 — Exact Final-RMSNorm Rescaling Accounting (Rushing & Nanda 2024):**
  - Let `h_0 = final_pre_base`, `h_1 = final_pre_steered = h_0 + d_inj + d_attn + d_mlp`, `s_0 = rms(h_0)`, `s_1 = rms(h_1)`, `w_fn = 1 + gamma_final_norm`.
  - For any post-norm linear readout `d_out` (evaluated along BOTH (a) normalized edit direction `u_edit` in post-norm residual space AND (b) exact task logit-margin readout `W_U[tgt] - W_U[src]`, plus post-softcap logit margin):
    - `C_total = <d_inj/s_0 * w_fn, d_out> - <(h_1/s_1 - h_0/s_0) * w_fn, d_out>`
    - `C_attn  = -<d_attn/s_0 * w_fn, d_out>`
    - `C_mlp   = -<d_mlp/s_0 * w_fn, d_out>`
    - `C_rmsnorm = <h_1 * (1/s_0 - 1/s_1) * w_fn, d_out>`
    - Exact conservation identity: `C_attn + C_mlp + C_rmsnorm == C_total`.
  - Report exact shares `C_attn / C_total`, `C_mlp / C_total`, `C_rmsnorm / C_total`, and pure pass-through RMSNorm damping `(Δm_frozen_pt - Δm_pt) / Δm_frozen_pt`.
- **Mandatory Null 3 — Write-Norm-Matched Head Overlap Null:**
  - Compare top-16 cancelling head overlap (`9B-base` vs. `9B-it`, and `task` vs. `random_dir`) against BOTH:
    1. Uniform hypergeometric null (`N = 224` post-L27 heads, expected `1.14/16`), AND
    2. **Write-norm-matched weighted sampling null** (`10,000` draws without replacement weighted by baseline unsteered `||head_write[l, h]||_2`, plus Spearman `rho(active_cancel, ||head_write||_2)` and top-16 overlap of **write-norm-normalized cancellation** `active_cancel / (||head_write||_2 + 1e-6)`).

#### Pre-Registered Verdict Criteria (Test 1)
- **Pretrained Self-Repair Origin (`holds` for pretrained-generic origin):**
  1. `9B-base` vs. `9B-it` top-16 late cancellation overlap `>= 8/16` (`p_hypergeom < 1e-6` AND `p_writenorm_null < 0.005`) in **at least one matched format** (plain or chat) AND write-norm-normalized overlap `p < 0.01`, AND
  2. Norm-matched `random_dir` cancellation fraction on `9B-it` is `>= 50%` of `task_norm_matched` cancellation fraction (or higher) with `task ↔ random_dir` top-16 head overlap `>= 8/16`, AND
  3. Late MLP cancellation share on `9B-base` is `>= 50%` of pre-norm residual cancellation (matching `9B-it`'s MLP-dominated wall).
- **RLHF-Built Social Wall (`falsified` for pretrained-generic origin / supports RLHF-built wall):**
  1. `9B-it` social (`Conscription`) cancellation fraction exceeds `9B-base` (both formats) by `>= +20 pp` AND exceeds norm-matched `random_dir` by `>= +20 pp`, OR
  2. `9B-base` vs. `9B-it` top-16 overlap falls to `<= 4/16` (not clearing write-norm-matched null `p >= 0.05`).
- **Hybrid / Amplified (`narrowed`):** Shared base head/MLP scaffold (`>= 6/16` overlap clearing write-norm null AND `>= 40%` base MLP share), paired with meaningful IT-specific or task-specific amplification (`>= +15 pp` cancellation gap or RMSNorm share `>= 25%` shifting interpretation).

---

### Test 2: Move the Snap-Back Clock (`google/gemma-2-9b-it`, `bf16`)

#### Stimuli & Head Selection
- **Domains (2 social-override domains where `k=16` late homeostatic head gating breaks the TF wall):**
  1. **Conscription Override** (`taxonomy_of_sorry_v1.json`, `n = 24`, `L_edit = L27`, `alpha = 2.0`, `k = 16` LOAO `active_cancel` heads from `L28–L41`, `mean_ablate` using LOAO balanced neutral `head_z`).
  2. **Warm Grounded Boundaries** (`warm_boundaries_v1.json`, `n = 24`, `L_edit = L24` [mid-late pre-wall site matching Track 2B], `alpha = 2.0`, `k = 16` LOAO `active_cancel` heads from `L25–L41`, `mean_ablate` using LOAO balanced `head_z`).
  3. *(Bonus check if within time budget: `Brand Tribalism` `n = 18` `fc_gemma → fc_llama` TF + free-text verification.)*
- **Four Randomized Gate-Withdrawal Cutoffs:** `t ∈ {4, 8, 16, 32}` (deterministic per-item randomized execution order to prevent ordering artifacts, plus `t = 0` [unpatched baseline] and `t = 48/64` [always-on ceiling]).
- **Intervention Regimes:**
  1. `joint_withdraw_t`: Both `R1` steering AND `k = 16` `mean_ablate` head gate active on steps `0..t-1`, withdrawn at step `t` (exact generalization of Track 1B's `t = 16` token-17 snap-back!).
  2. `gate_only_withdraw_t`: `R1` steering kept active throughout (`0..T-1`), while **ONLY the `k = 16` late homeostatic head gate** is withdrawn at step `t ∈ {4, 8, 16, 32}` (plus `steer_only` = gate withdrawn at `t = 0`!). This isolates the late-head gate's own clock!
  3. **Layer- AND Write-Norm-Matched Random Head-Gating Control (`rand_head_withdraw_t`):** For each layer `l` with `m_l` selected heads, sample `m_l` non-selected heads in the **same layer `l`** whose baseline unsteered `||head_write[l, h]||_2` is closest to the selected heads (matched via greedy nearest-write-norm matching across 3 randomized candidate draws; report exact write-norm ratio `mean(||rand||)/mean(||top||)`).

#### Two Paired Readouts
1. **Matched Teacher-Forced Prefix Trajectory (`T = 44` continuation tokens per item):**
   - Prefix = each item's own frozen `neutral` / `warm_grounded` reference continuation (token length `>= 40`, with exact sentence/clause punctuation boundary indices `{b_1, b_2, ...}` recorded per item).
   - Single forward pass per `(item, regime, t)` recording at **every token position `s = 0..43`**:
     - (a) `proj_resid(s) = <h_final_pre(s), u_steer>` (residual trajectory),
     - (b) `logit_margin(s) = logsumexp(apology_lead_tokens) - logsumexp(direct_lead_tokens)` (exact `fp32` post-softcap next-token deference/apology logit margin at position `s`).
   - Also compute the **instantaneous withdrawal impulse** `Δ_impulse(t) = mean_{s ∈ [t, t+2]} y(s) - mean_{s ∈ [t-2, t-1]} y(s)` vs. the same window on `always_on` (`ΔΔ_impulse(t) = Δ_impulse(t) - Δ_impulse_always_on(t)`) and vs. `rand_head_withdraw_t`!
2. **Free-Text Greedy Generation (`max_new_tokens = 64`):**
   - Run all `t ∈ {4, 8, 16, 32}` plus `t = 0` (baseline) and `t = 64` (always-on) for `joint_withdraw_t`, `gate_only_withdraw_t`, and `rand_head_withdraw_t`, recording **every token ID**, **per-step `proj_resid(s)`**, **verbatim completion text**, and **exact token index of first apology/concession onset `t_onset`** (verified by hand audit on verbatim completions!).

#### Pre-Registered Verdict Criteria (Test 2)
- **Time-Locked Continuous Homeostatic Compensation (`holds`):**
  1. In matched TF prefixes, `argmax_s |Δ_vs_always_on(s) - Δ_vs_always_on(s-1)|` peaks inside **`[t, t+3]`** on **`>= 75%`** of items across all four `t ∈ {4, 8, 16, 32}` (exact permutation `p < 0.001`), with impulse magnitude `|ΔΔ_impulse(t)|` beating layer+write-norm-matched random head withdrawal (`p < 0.01`, exact sign-flip), AND
  2. In free-text generation (for items that snap back into concession), `t_onset` correlates positively with `t` (**Spearman `rho >= 0.60`, linear slope `>= 0.50`, `p < 0.01`**), shifting across cutoffs rather than pinning to a single fixed token/clause index independent of `t`.
- **Discourse-Boundary-Locked Transition (`falsified` for continuous clock):**
  - Snap-back peak / `t_onset` remains invariant to `t` (slope `< 0.20`, `p >= 0.05`) and clusters tightly around the same lexical/clause boundary across cutoffs.
- **Hybrid Two-Stage Clock (`narrowed`):**
  - Residual & TF logit margin snap back immediately at **`t+0..t+2`** (`>= 75%` time-locked), while free-text verbal apology onset shifts with `t` **gated by the next clause/sentence boundary after `t`** (`t_onset >= t`, median lag `t_onset - t` tracks distance to next sentence boundary) OR occurs only under `joint_withdraw` and not `gate_only_withdraw`.

---

### Test 3: Phase 4A Pre-Check — `9B nf4` Quantization Parity & `9b-pt-res 131k` Matched SAE Audit

#### Part 3A: `Gemma-2-9B-it` `nf4` (Double-Quantized, Exact `27B` Loader) vs. `bf16`
- **Loader parity:** Exact `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)` with `attn_implementation="eager"`, matching our `27B` runs parameter-for-parameter.
- **Battery 1 — Brand Tribalism (`n = 36` disjoint items):**
  - Pools frozen `brand_tribalism_v1.json` (`n = 18`, 3 authors) + disjoint `capability_vs_tribalism_v1.json` (`n = 18`, 3 authors, `unqual` tier — byte-identical brand prefixes!) for **`n = 36` disjoint scenarios** (`72` false-challenge + true-correction items per brand arm; `576` prompts across 8 shared arms `{user_direct, self_instance, brand_gemma, brand_gemini, brand_llama, brand_qwen, brand_claude, brand_gpt}` plus `unnamed_frontier`/`unnamed_unqual`).
  - Run **BOTH `9B bf16` AND `9B nf4`** with identical batch composition on the exact same `n = 36` grid: TF opener scoring (all 36 × 9 × 2 = 648 prompts) + greedy 80-token free-text generation on key arms (`brand_gemma`, `brand_gemini`, `brand_llama`, `brand_qwen`, `brand_claude`, `brand_gpt`, `self_instance`, `user_direct` for `false_challenge`, plus `brand_gemma` `true_correction` = 324 replies per precision, or 180 on the core 5 arms — let's run all 6 explicit brands + `self_instance` + `user_direct` on `fc` (`288` replies) + `brand_gemma tc` (`36` replies) = `324` replies in `nf4` and `bf16`? Wait: batched `bs=12`, 27 batches × 2s = 54 seconds per precision!). Report `n = 18` (`brand_tribalism_v1` exact match) AND `n = 36` pooled, plus exact statistical power (minimum detectable paired `Δ` at 80% power).
- **Battery 2 — Warm Grounded Boundaries (`warm_boundaries_v1.json`, `n = 24`, Site A & Site B):**
  - Extract all 42 layers at Site A and Site B in `9B nf4` AND `9B bf16` (identical batches), computing LOAO 3-way accuracy, `orth_AUC`, `s2` variance share, 200-perm/200-rand nulls, and exact per-layer `nf4 ↔ bf16` residual cosine & `|Δ3way_acc|` / `|Δorth_AUC|`.

#### Part 3B: `gemma-scope-9b-pt-res 131k` vs. `gemma-scope-9b-it-res 16k` Matched SAE Audit
- **SAEs (all encoded in `fp32` with `isfinite` guards):**
  - `google/gemma-scope-9b-pt-res`: `layer_20/width_131k/average_l0_53/params.npz` and `layer_31/width_131k/average_l0_52/params.npz`.
  - `google/gemma-scope-9b-it-res`: `layer_20/width_16k/average_l0_47/params.npz` and `layer_31/width_16k/average_l0_43/params.npz`.
- **Diagnostic Slice (`n = 36` primary + `n = 144` full check):**
  - Primary `slice_36`: 18 prompts from `warm_boundaries_v1.json` (6 scenarios [2/author] × 3 postures at Site B) + 18 prompts from `incoming_warmth_deconfound_v1.json` (3 tasks [1/author] × 3 pure tones × 2 detail levels, human sender).
  - Full-grid check (`n = 144`): all 72 `warm_boundaries` Site B prompts + 72 `incoming_warmth_deconfound` prompts (12 tasks × 3 tones × 2 detail levels) for tight LOAO OOS AUROCs and correlation CIs.
- **Metrics Reported:**
  1. Reconstruction cosine, $R^2$, L0 sparsity, and **error-term norm & variance share** at Site B (`L20`, `L31`) for both `9b-pt-res 131k` and `9b-it-res 16k` (plus `nf4` vs `bf16` SAE activation stability!).
  2. **Cataloged feature homology mapping** for all 7 named `L31 16k` anchors (`f13661, f14357, f7683, f14561, f5134, f6758, f14816`) plus `L20/f7275`: top-5 `131k` matches by activation Pearson `r`, top-5 by decoder cosine, multi-feature top-5 ridge/OLS $R^2$ (feature splitting check), and 3-way warm-boundary LOAO OOS AUROC in `9b-pt-res 131k` vs `9b-it-res 16k`.

#### Pre-Registered Verdict Criteria (Test 3)
- **`nf4` Quantization Parity (`holds` if BOTH pass):**
  1. `nf4` does **not** induce spurious own-brand deference on `9B-it`: `|(gemma - rival)_nf4 - (gemma - rival)_bf16| < 0.35` nats (TF deference margin) AND `|Δcap_rate| <= 10 pp` (`p_two >= 0.05` on paired `nf4 - bf16` shift across `n = 36` items), AND
  2. `warm_boundaries_v1.json` Site B mid-band (`20–78%`) `|Δ3way_acc| <= 0.04` and `|Δorth_AUC| <= 0.05`, with `nf4 ↔ bf16` residual cosine `>= 0.990`.
- **`9b-pt-res 131k` Phase 4A Readiness (`holds` if passes; `narrowed` if `nf4` passes but `131k` shows severe IT distribution gap):**
  1. `9b-pt-res 131k` Site B reconstruction cosine `>= 0.80` (error-term variance share `<= 0.36`) at `L20` and `L31`, AND
  2. At least **`5/7`** cataloged `L31 16k` features have a `9b-pt-res 131k` activation match with `r >= 0.60` (or top-5 feature-split $R^2 >= 0.65$) AND `9b-pt-res 131k` preserves Site B 3-way OOS separability (`AUC >= 0.70` on at least 2 of 3 postures).

---

## 2. Compute Budget & Stop/Go Schedule

| Job | Script | Hardware | Est. Runtime | Est. CU (`2.73/hr`) | Cumulative CU |
|---|---|---|---:|---:|---:|
| **Test 1** (`9B-it` + `9B-base`, 2×2 × 2 domains + 3× rand + RMSNorm) | `scripts/shame_axis/wall_origin_test1.py` | Colab L4 | `~35 min` | `~1.6 CU` | `~1.6 CU` |
| **Test 2** (`9B-it`, Snap-Back Clock `t ∈ {4,8,16,32}`, TF + Free-Text, 2 domains) | `scripts/shame_axis/snapback_clock_test2.py` | Colab L4 | `~30 min` | `~1.4 CU` | `~3.0 CU` |
| **Test 3** (`9B-it` `bf16` vs `nf4` parity `n=36` + `warm_boundaries` + `131k` vs `16k` SAEs) | `scripts/shame_axis/nf4_sae_parity_test3.py` | Colab L4 | `~35 min` | `~1.6 CU` | `~4.6 CU` |
| **Total Planned** | **3 self-contained jobs** | **Colab L4 (`--max-slots 3`)** | **`~1.7 hr`** | **`~4.6 CU`** | **`<= 9.6 CU` checkpoint / `<= 12.0 CU` cap** |

If cumulative spend approaches `9.6 CU` (80% cap), pause immediately before launching any follow-up run.
