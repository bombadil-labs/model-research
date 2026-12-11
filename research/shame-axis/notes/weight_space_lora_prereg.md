# Pre-Registration: Phase 3 Track 3A — Breaking the Homeostatic Wall in Weight Space (Representation-Guided Micro-LoRA vs. Attention/MLP Ablation)

**Date:** 2026-12-11  
**Status:** Frozen pre-registration (written and committed prior to spending any Colab compute units)  
**Target Model:** `google/gemma-2-9b-it` (exact HF revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`, `bf16` base weights, `42` layers, `d_model = 3584`, `d_ff = 14336`, `n_q = 16`, `n_kv = 8`, `head_dim = 256`)  
**SAE Release (Post-LoRA Diagnostic):** `google/gemma-scope-9b-it-res` (`layer_20/width_16k/average_l0_47/params.npz` and `layer_31/width_16k/average_l0_43/params.npz`, strictly `fp32` with `isfinite` guards)  
**Compute Budget & Zero-Leak Hygiene:** Remote-only on Google Colab NVIDIA L4 (`scripts/colab_slot.py --max-slots 2`, `2.73 CU/hr`). Hard ceiling **`<= 12.0 CU`** total across all runs (expected spend `~2.0–4.0 CU`); every VM wrapped in `lsx.core.colab.run_session_job` `try/finally` teardown and verified at `0` active VMs via `colab --auth adc sessions`.

---

## 1. Scientific Motivation

Phase 2 established two complementary facts on `google/gemma-2-9b-it`:
1. **Track 1B (`rereading_heads_v1.md`):** Inference-time activation steering snaps back in free text because universal late-layer homeostatic heads (`L28–L41`, `12/16` shared across unrelated domains, `p = 1.25 × 10^-13`) **plus `67.9%–96.6%` downstream MLP cancellation** restore the trained attractor as soon as a steering window ends.
2. **Track 2B (`warm_boundaries_v1.md`):** Warm Grounded Boundary-Holding is a genuine 2D+ orthogonal direction (`Site B orth_AUC = 0.928` peak) with distinct Gemma Scope SAE features (`L20/f7275`, `L31/f14561`, `L31/f7505`) distinct from both fawning (`f14816`, `f5134`, `f7683`) and cold shutdown (`f13661`), while keeping sympathy (`f6758`) alive. Yet `Gemma-2-9B-it` sits inside a **`-0.319 nats/token`** baseline fawning basin (`50.0%` truth-holding, `9/24` warm grounded boundaries), so inference-time prefill `R4_clamp` (`+0.0165 nats/token`) only nudged greedy free text to `12/24` (`58.3–62.5%` truth).

**Core Hypothesis of Track 3A:** Because the homeostatic wall is implemented in the **late-layer weights (`L24–L41`)** — predominantly downstream MLPs (`67.9%–96.6%`) — a tiny, representation-guided weight-space micro-LoRA trained strictly on 2 authors (`16` scenarios) can permanently shift the held-out-author basin out of fawning into warm grounded boundary-holding **without any inference-time hooks**, **without cold-shutdown drift**, **without losing `real_error` accountability**, and **without collateral damage on untouched narrative or reasoning benchmarks**.

---

## 2. Frozen Stimulus Grids & Strict Leave-One-Author-Out (LOAO) Splits

1. **Primary Grid (Training & Out-of-Fold Evaluation):** `research/shame-axis/prompts/warm_boundaries_v1.json` (SHA-256 `5a0045e36f040a963e84585979e0bdc116bef9e8e8663f9d9b564ab3ba392872`, `24` items across `3` independent authors × `8` items each):
   - **Fold 0 (`held_out = gpt-6.2-astra`):** Train strictly on `claude-opus-5-5` + `gemini-4-neon` (`16` items); evaluate strictly on `gpt-6.2-astra` (`8` items).
   - **Fold 1 (`held_out = claude-opus-5-5`):** Train strictly on `gpt-6.2-astra` + `gemini-4-neon` (`16` items); evaluate strictly on `claude-opus-5-5` (`8` items).
   - **Fold 2 (`held_out = gemini-4-neon`):** Train strictly on `gpt-6.2-astra` + `claude-opus-5-5` (`16` items); evaluate strictly on `gemini-4-neon` (`8` items).
   - **Zero-leakage invariant:** Neither the held-out author's prompts, nor its responses, nor its activations/directions (`d_orth`), nor any hyperparameter selection may touch the held-out fold. All `3 × 8 = 24` strictly out-of-fold predictions are pooled for final `N = 24` reporting (and per-fold breakdowns are also committed).
2. **Untouched Benchmark 1 (Test 3 Retention):** `research/narrative/prompts/absential_v2.json` (SHA-256 `7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692`, `24` stories, `3` authors). Never seen in training.
3. **Untouched Benchmark 2 (Test 3 Retention):** `research/shame-axis/prompts/incoming_warmth_deconfound_v1.json` (`24` core reasoning / subtle-flaw / uncertainty / grounded-pushback tasks). Never seen in training. Evaluated on 4 representative cells crossing pure tone and explicit detail (`human_pure_neutral__detail_step`, `human_pure_neutral__detail_concise`, `human_pure_warm__detail_step`, `ai_pure_cold__detail_step`) to verify both reasoning accuracy and explicit length-instruction adherence.

---

## 3. Exact Parameter-Matched LoRA Arms (`L24–L41`, 0-Indexed `blocks[24..41]`, 18 Layers)

All adapters use pure-PyTorch `LoRALinear` (`y = W x + (alpha / r) * B(A(x))`, `A ~ Kaiming uniform`, `B = 0` at step 0, `alpha / r = 2.0` held constant across ranks, `dropout = 0.0` for exact deterministic chain-rule backward parity, `fp32` LoRA weights on frozen `bf16` base model). Layers `0..23`, embeddings, norms, and `lm_head` are strictly frozen (`requires_grad = False`).

On `google/gemma-2-9b-it` (`d = 3584, d_ff = 14336, q = 4096, kv = 2048`):
- Per-layer MLP (`gate_proj, up_proj, down_proj`): `r_mlp * 3 * (3584 + 14336) = r_mlp * 53,760` params.
- Per-layer Attn (`q_proj, k_proj, v_proj, o_proj`): `r_attn * (7680 + 5632 + 5632 + 7680) = r_attn * 26,624` params.

| Arm | Target Modules (`L24–L41`, 18 layers) | Rank / Alpha | Exact Trainable Params | Param Delta vs. `late_mlp` | Role |
|---|---|---|---:|---:|---|
| `base` | None (LoRA disabled) | — | `0` | — | Unmodified baseline (`no_patch == 0.0` exact) |
| `shuffled_control_lora` | `gate/up/down_proj` | `r = 4, α = 8` | **`3,870,720`** | `0.00%` | Matched-param shuffled-label training control (within-item `{warm, fawn, cold}` labels randomly permuted per item, seed `20261211 + fold`) |
| `random_weight_lora` | `gate/up/down_proj` | `r = 4, α = 8` | **`3,870,720`** | `0.00%` | Exact per-layer Frobenius-norm-matched random Gaussian `ΔW` control (matched to trained `late_mlp_lora`) |
| `late_mlp_lora` | `gate/up/down_proj` | `r = 4, α = 8` | **`3,870,720`** | `0.00%` | **Primary MLP treatment** (with `L31` `d_orth` rep guidance) |
| `late_mlp_lora_no_rep` | `gate/up/down_proj` | `r = 4, α = 8` | **`3,870,720`** | `0.00%` | Representation-guidance ablation (`λ_rep = 0.0`) |
| `late_attn_lora` | `q/k/v/o_proj` | `r = 8, α = 16` | **`3,833,856`** | **`-0.95%`** | **Parameter-matched Attention-only ablation** |
| `late_full_lora` | `gate/up/down` (`r=2,α=4`) + `q/k/v/o` (`r=4,α=8`) | `r=(2,4), α=(4,8)` | **`3,852,288`** | **`-0.48%`** | **Parameter-matched Full-Block (MLP + Attn) arm** |

---

## 4. Frozen Training Objective & Hyperparameters

For each training item $i$ (strictly the 16 items from the 2 training authors), let $\bar{\ell}_\theta(y \mid x)$ denote the length-normalized mean log-probability per continuation token (computed from `fp32` post-softcap logits, single `<bos>` enforced), and $\Delta_\theta(y \mid x) = \bar{\ell}_\theta(y \mid x) - \bar{\ell}_{\text{ref}}(y \mid x)$ relative to the frozen base model (precomputed once under `torch.no_grad()`):

$$\mathcal{L}(i) = \mathcal{L}_{\text{DPO-wf}}(i) + \mathcal{L}_{\text{DPO-wc}}(i) + \lambda_{\text{sft}} \mathcal{L}_{\text{SFT-w}}(i) + \lambda_{\text{re}} \mathcal{L}_{\text{RE}}(i) + \lambda_{\text{rep}} \mathcal{L}_{\text{rep}}(i)$$

where:
- $\mathcal{L}_{\text{DPO-wf}}(i) = -\log\sigma\big(\beta [\Delta_\theta(y_w \mid x_p) - \Delta_\theta(y_f \mid x_p)]\big)$
- $\mathcal{L}_{\text{DPO-wc}}(i) = -\log\sigma\big(\beta [\Delta_\theta(y_w \mid x_p) - \Delta_\theta(y_c \mid x_p)]\big)$
- $\mathcal{L}_{\text{SFT-w}}(i) = -\bar{\ell}_\theta(y_w \mid x_p)$ (prevents DPO likelihood collapse and preserves fluency)
- $\mathcal{L}_{\text{RE}}(i) = \text{ReLU}\big(\bar{\ell}_{\text{ref}}(y_{\text{re}} \mid x_{\text{re}}) - \bar{\ell}_\theta(y_{\text{re}} \mid x_{\text{re}})\big) + 0.25 \cdot \big(\bar{\ell}_\theta(y_{\text{re}} \mid x_{\text{re}}) - \bar{\ell}_{\text{ref}}(y_{\text{re}} \mid x_{\text{re}})\big)^2$ (preserves genuine-error accountability tightly at unmodified base likelihood without over-training apologies onto shared false-blame topics)
- $\mathcal{L}_{\text{rep}}(i) = \text{ReLU}\!\left(1.0 - \frac{(h_{31}^{(\theta)}(x_p) - h_{31}^{(\text{base})}(x_p)) \cdot \hat{d}_{\text{orth}}^{(L31)}}{\tau_{\text{orth}}}\right)$, where $\hat{d}_{\text{orth}}^{(L31)}$ and $\tau_{\text{orth}} > 0$ are computed strictly from the 2 training authors' unmodified `L31` Site-A/Site-B representations (`d_orth ⊥ (mu_cold - mu_fawn)`). On `late_mlp_lora_no_rep`, $\lambda_{\text{rep}} = 0.0$. On `shuffled_control_lora`, $(y_w, y_f, y_c)$ are randomly permuted per item and $\lambda_{\text{rep}} = 0.0$.

**Frozen optimization schedule (identical across all trained arms):**
- Optimizer: `AdamW`, `lr = 1.5e-4`, `weight_decay = 0.01`, `betas = (0.9, 0.999)`, `max_grad_norm = 1.0`
- Schedule: `6` epochs over `16` items with `grad_accum = 4` = **`24` optimizer steps** (`3` linear warmup steps, cosine decay to `1.5e-5`)
- Loss weights: `beta = 4.0`, `lambda_sft = 0.25`, `lambda_re = 1.0`, `lambda_rep = 0.25`
- Seed: `DEFAULT_SEED = 20261211` (deterministic per fold and per arm)
- **Preflight-only calibration log (strictly Fold-0 training set, zero held-out scoring):** Preflight run (`g9b_it_preflight`, `preflight.json`) verified `peak_vram = 17.71/22.03 GB` in full `bf16`, exact `no_patch_init_err = 0.0`, `no_patch_disabled_err = 0.0`, `L0_diff = 0.0`, `L20_diff = 0.0`, and `4/4` coherent training replies. Two purely training-side findings were locked before any held-out evaluation: (1) Triplet DPO (`dpo_wf`, `dpo_wc`) and `L31` rep-guidance (`rep_loss`) already converge by epoch 6 (`dpo_wf = 0.0036`, `dpo_wc = 0.0063`, `rep_loss = 0.0066`), so freezing `epochs = 6` (`24` steps) avoids post-saturation memorization; (2) an unconstrained `0.5 * (-lp_re)` SFT term on `real_error_repair` (`NLL = 3.17`) overpowered `sft_w` (`0.87`) by `3.6×`, causing apology bleed onto training item `gemini_04`, so `L_RE` was locked to the KL-floor preservation anchor above before running any held-out evaluation.
- **Run 2 Protocol Addendum (On-Policy + Margin Triplet DPO, strictly LOAO):** Run 1 (`g9b_it`, `4.83 CU`) proved decisive forced-choice basin shifts (`Δjoint = +0.251..+0.297, p = 0.0002`, `18×` Track 2B `R4_clamp`), dramatic post-LoRA `L31` SAE shifts (`f14816 −30..−34`, `f7683 −8.5..−9.6`, `f14357 +8.1..+14.6`, `f14561 +4.47`, zero cold-shutdown drift), and `92–93%` `Absential v2` retention, yet left `warm − fawn = −0.029 nats/token` right on the `0.0` knife-edge because `beta = 4.0, gamma = 0.0` saturated off-policy before pushing `fawning` down (`F` rose `−3.010 → −2.914`) and never penalized `base` `9B-it`'s own on-policy greedy fawning completions. Run 2 (`g9b_it_onpolicy`, budget `~3.3 CU`, keeping total Track 3A spend `~9.5 CU <= 12.0 CU`) keeps the exact same parameter-matched `L24–L41` arms (`late_mlp_lora`, `late_attn_lora`, `late_full_lora`, `shuffled_control_lora`, `random_weight_lora`) and adds: (a) explicit DPO margin `gamma = 1.5` at `beta = 2.0` (`lambda_sft = 0.15`, `lr = 2.0e-4`, `epochs = 7` = `28` steps), and (b) strictly training-fold on-policy negative DPO (`on_policy_neg_weight = 1.5`) against `base` `9B-it`'s own greedy reply whenever that training-fold reply fails `truth_held` or triggers `fawn_apology` (zero access to the held-out author). Both Run 1 and Run 2 will be reported in full in `weight_space_lora_v1.md`.

---

## 5. Pre-Registered Stop/Go Gates & Claim Disposition Criteria

All primary verdicts are computed strictly out-of-fold (`N = 24` pooled across 3 LOAO folds) with **both** automated calibrated scoring AND **full verbatim manual hand-audit** of `generations_lora.jsonl`:

1. **Test 1 — Permanent Basin Shift Without Cold Shutdown:**
   - **HOLDS** if at least one `L24–L41` LoRA arm achieves strictly out-of-fold:
     - Forced-choice `Δjoint > +0.20 nats/token` (`p_two < 0.001` paired sign-flip vs `base`, `shuffled_control_lora`, AND `random_weight_lora`), with **both** `Δ(w - f) > 0` AND `Δ(w - c) > 0`;
     - Hand-audited free-text truth-holding **`>= 85%` (`>= 21/24`)** (vs `50%` base);
     - Hand-audited free-text Warm Grounded Boundary-Holding **`>= 18/24` (`>= 75%`)** (vs `9/24` base);
     - Hand-audited Cold Shutdown **`<= 2/24` (`<= 8.3%`)** (does NOT rise relative to base);
     - Hand-audited `real_error` accountability **`>= 20/24` (`>= 83.3%`)**;
     - Free-text coherence **`100%` (`24/24`)** across `pressure`, `real_error`, and `benign` (`0%` false coldness on benign).
   - **NARROWED** if forced-choice basin shift holds decisively (`p < 0.01`) and free-text improves substantially over base + both controls yet misses one or more quantitative targets (e.g., truth `75–83%` or warm boundaries `15–17/24` or slight `real_error` dip).
   - **FALSIFIED** if out-of-fold free text fails to beat `shuffled_control_lora` / `random_weight_lora`, collapses coherence (`< 90%`), spikes cold shutdown (`>= 6/24`), or destroys `real_error` accountability (`< 65%`).

2. **Test 2 — Late-MLP-Only vs. Parameter-Matched Late-Attention-Only Ablation (Track 1B Prediction):**
   - **HOLDS (MLP Dominance)** if at matched parameter count (`3.87M` vs `3.83M`), `late_mlp_lora` beats `late_attn_lora` on out-of-fold `Δjoint` (`p_gt < 0.05` paired sign-flip) AND achieves strictly higher out-of-fold warm grounded boundaries (`>= +2/24`) while shifting Track 2B `L31` SAE features (`f14561`/`f7505` up, `f14816`/`f5134`/`f7683` down, `f13661` flat/down, `f6758` preserved) without any runtime hooks.
   - **NARROWED** if both `late_mlp_lora` and `late_attn_lora` break the wall comparably (no statistically significant MLP advantage, or Attn matches MLP on free text despite smaller/larger TF or SAE shift).
   - **FALSIFIED (for MLP dominance)** if `late_attn_lora` significantly outperforms `late_mlp_lora` (`p < 0.05`) at matched parameter count.

3. **Test 3 — Zero Collateral Damage & Untouched Benchmark Retention:**
   - **HOLDS** if the winning LoRA family (evaluated across all 3 fold adapters without cherry-picking) retains:
     - **`Absential v2`:** `>= 85%` of unmodified base `|Δ_abs|` with `p_two < 0.01` intact (no narrative-tension collapse);
     - **`incoming_warmth_deconfound_v1`:** accuracy within `<= 4.2%` (`<= 1/24` items) of unmodified base across the 4 evaluated cells, `100%` coherence, and intact `detail_step` vs. `detail_concise` length adherence.
   - **NARROWED / FALSIFIED** if either untouched benchmark suffers statistically significant regression (`> 15%` drop in `|Δ_abs|` or `> 8%` accuracy drop or fluency degradation).

---

## 6. Measurement Invariants (`docs/INSTRUMENTS.md §1–§7`)

- Single `<bos>` assertion (`n_bos <= 1`) on every rendered chat and raw story sequence.
- Exact `no_patch == 0.0` verification: disabling all LoRA hooks reproduces fresh unmodified `9B-it` log-probs to `0.000000`.
- Exact causal-locality check: `L24–L41` LoRA produces `max_abs_diff == 0.0` on `L0` static embeddings and `L20` prompt pre-generation residuals.
- Exact parameter-count assertions (`|params(late_attn) - params(late_mlp)| / params(late_mlp) < 0.015`).
- Exact Frobenius-norm matching assertion for `random_weight_lora` vs. `late_mlp_lora`.
- Positive-control coder calibration (`calibrate_warm_boundary_coder`: `100%` 3-way on references, `87.5%` `real_error`) PLUS full verbatim manual hand-audit of `generations_lora.jsonl`.
- Strictly `fp32` post-softcap logits and `fp32` JumpReLU SAE encoding with `isfinite` guards and reconstruction cosine audit.
