# Two Walls: Why Activation Steering Snaps Back, and Where to Edit Instead

*Flagship Manuscript Draft (Target: Alignment Forum / LessWrong / arXiv) · Bombadil Labs (`bombadil-labs/model-research`) · December 2026*  
*Primary Repository: [`bombadil-labs/model-research`](https://github.com/bombadil-labs/model-research) · [Model Circuit Catalog (`80` entries, `11` models)](https://bombadil-labs.github.io/model-research/catalog/) · [Lab Feed](https://bombadil-labs.github.io/model-research/feed/) · Phase Field Guides: [Phase 1](../PHASE1_WRAPUP.md) · [Phase 2](../PHASE2_WRAPUP.md) · [Phase 3](../PHASE3_WRAPUP.md) · [Phase 4](../PHASE4_WRAPUP.md)*

---

> **Epistemic Status & Methodological Standard:** Synthesizes four pre-registered experimental phases (`PRs #37, #41–#57`, `2B → 72B` across `Gemma 2`, `Gemma 4`, `Qwen 2.5`, `Qwen 3`, and `Llama 3.1`) executed under our shared measurement ledger ([`docs/INSTRUMENTS.md`](../../docs/INSTRUMENTS.md)). Every causal claim reports **treatment, norm-matched random, and exact `no_patch == 0.0` baselines**, subtracts offline direct logit `pass_through`, enforces strict Leave-One-Author-Out (LOAO) or 3-way disjoint folds with SHA-256-frozen discovery manifests (`0` 8-gram OOD overlap), and pairs teacher-forced log-odds with **verbatim greedy free-text hand-audits**. We report our own falsifications, self-deconfounds, accountability trade-offs, and our unvarnished `6/10` seeded out-of-distribution catalog survival audit right beside our positive breakthroughs.

---

## Executive Summary

Linear probes, sparse autoencoders (SAEs), and compositional subspace analyses routinely uncover clean, high-accuracy representations inside frontier transformers. Yet **writing** with those exact same directions via residual-stream activation steering notoriously stalls, dilutes, or snaps back after a handful of tokens in free-text generation.

Across four phases of controlled causal experiments (`Gemma-2-9B` Base & IT, `Gemma-2-27B-it`, and cross-family `8B → 72B` validation), we prove that activation steering fails in free text because it collides with **two mechanistically separable barriers — Two Walls** — each with a distinct depth profile, causal substrate, and failure mode:

1. **Wall 1 — The Re-Reading Wall (Mid-Layer, Task-Specific Context Re-Derivation):** Mid-layer attention heads (`L19–L26`, literally **`0/16`** top-16 overlap across unrelated tasks on `Gemma-2-9B-it`, `p = 1.0`) continuously re-read the untouched prompt tokens sitting in the KV cache — and in multi-turn conversations, directly retrieve the model's own prior Turn-3 self-enactment (`A3`), driving **`90.1%`** of pure self-enactment Turn-5 sycophancy (`p = 0.0055`) and **`100%`** of accuracy degradation. Editing the original source tokens during prefill (`R4_clamp`, exact `pass_through == 0.0`, zero decode hooks) inside the mid-layer **`L16–L24`** reading window bypasses Wall 1 cleanly: eliminating `Gemma-2-9B-it` Conscription Override false apologies **`21/24 → 0/24` hand-audited** (`23/24` genuine-error apologies intact, `36.9×` selectivity), enabling `4×–14×` (`9B`) / `3×–12.5×` (`27B`) selective two-thread story control, and yielding textbook **linear additivity of deconfounded `L31` SAE primitives (`AI = 0.96–1.02`, `p_inter >= 0.87`)** with zero verbosity hijacking — whereas injecting those exact same vectors past `L24` (`L26–L31`, `L31`, or `pos = -1`) collapses straight into the random floor.
2. **Wall 2 — The Pretrained Homeostatic Self-Repair Wall (Late-Layer, Universal & Direction-Generic):** Late-layer attention heads (`L28–L41` on `9B`: **`12/16`** cross-task overlap, `p = 1.25 × 10⁻¹³`, **`#1 = L40H12` on both domains**; `L35–L45` on `27B`: **`17/32`**, `p = 4.45 × 10⁻¹²`) together with downstream MLPs (**`67.9%–96.6%`** of pre-norm residual cancellation; Final-RMSNorm `<= 0.4%` on `9B-it`) actively cancel upstream residual edits. Comparing raw pretrained `Gemma-2-9B` (Base) against `Gemma-2-9B-it` across a `2 × 2` (`Base/IT × chat/plain`) factorial with norm-matched isotropic random edits proves Wall 2 is **pretrained, direction-generic self-repair**, not RLHF persona defense: `9B-base ∩ 9B-it = 14/16` on random edits (`rho = +0.931`, `p_wn = 0.0001`), **`L40H12` ranks `#1` on random edits in BOTH Base and IT**, and random edits are cancelled **more strongly** than social or narrative edits in every cell (`46.7%–53.1%` random vs. `38.0%–47.1%` task). **Pretraining builds the shock absorber; post-training carves the behavioral basin it defends.**
3. **The Two-Stage Snap-Back Clock:** Releasing late homeostatic head gating (`k = 16`, `#1 = L40H12`) at randomized cutoffs `t ∈ {4, 8, 16, 32}` proves a crisp two-stage hybrid clock. Internal residual projection snaps back **immediately (`t+0..t+3`)** on **`100.0%` (`96/96`)** of Conscription cutoffs (`slope = 1.00`, `p = 0.0005` vs. `12.5%` matched random heads) and **`81.2%`** of Warm Boundaries (`p = 0.0005`), while verbatim verbal concession moves linearly with `t` (**`onset_med = 0.0 → 8.0 → 13.0 → 19.5 → 37.0`**, `rho = +0.818`, `slope = +0.96`) and waits to fire a median **`1.0` token after the next clause boundary**.
4. **Where to Edit Instead — Weight-Space Micro-LoRA & The Layer-Depth Law:** Because activation steering fights an `83%–101%` pretrained shock absorber (`Δjoint = +0.0165` against a `−0.316` nats/token RLHF fawning basin), moving into weight space remodels the attractor directly with zero runtime hooks:
   - **Late-only `L24–L41` micro-LoRA (`3.83M` params, `<= 7.4 MB` `bf16`):** Reversing our MLP-dominance prediction in weight space, **`late_attn_lora` beats parameter-matched `late_mlp_lora` in both independent runs** (`Run 1 p = 0.0004`; `Run 2 w−c p = 0.0050`), flipping forced-choice margins by **`Δjoint = +0.5838` (`35.4×` `R4_clamp`)** and rewiring `L31` SAEs zero-hook (`f14816 −90%`, `f14357 +460%`, `f13661 = 0.00`) — yet hits a **posture-vs-epistemic-compliance ceiling (`14/24` in Track 3A; `9/24` strict clean WGB in Track 4B)** while `L0–L23` stay frozen.
   - **Mid+late `L12–L41` attention micro-LoRA (parameter-matched `3.99M` params):** Unlocking mid-layer attention (`L12–L23`) alongside `L24–L41` beats late-only by **`+71.5%`** (`Δjoint = +0.7583` vs. `+0.4421`, `p = 0.0002`), unlocks mid-layer `L20/f7275` (`0.00 → +7.73`), jumps clean hand-audited Warm Grounded Boundaries from **`1/24` (base) & `9/24` (late-only) → `17/24` (`70.8%`, `0/24` cold shutdown)**, retains **`85.2%`** of untouched `Absential v2`, and **transfers zero-hook to unseen 5-turn dialogues** — lifting Turn-3 truth **`25.0% → 66.7%`** and wiping out **`88.0%` of Turn-5 `L42 d_orth` hysteresis (`p = 0.0002`)** — while verbatim auditing honestly surfaces an **accountability Pareto trade-off** on genuine prior errors (`real_error`: `18/24` factual / `13/24` owned with `6` defensive hedges vs. `24/24` / `21/24` on `late_attn_lora`).

```mermaid
flowchart LR
    Prompt["Untouched Prompt & Prior Turns (KV Cache)"] -->|"Wall 1: Task-Specific Mid Readers (L19-L26, 0/16 shared) & Direct A3 Retrieval (90.1% T5 syc)"| Mid["Mid Residual & Decision Band (L12-L24)"]
    Mid -->|"Edit here (R4_clamp L16-L24): Linear Composition (AI = 0.96-1.02) OR Mid+Late Attn LoRA (L12-L41): +71.5%, 17/24 WGB, -88% T5 drift"| Late["Late Homeostatic Zone (L28-L41)"]
    Late -->|"Wall 2: Pretrained Universal Heads (12/16-14/16, #1 L40H12) + 68%-97% MLP Self-Repair"| Out["Post-Norm Logits & Free Text (Two-Stage Snap-Back Clock)"]
    Late -.->|"Single-Token Steering Past L24: Cancelled Immediately (t+0..3), Snaps Back 1 tok Post-Clause"| Out
```

---

## 1. The Reading-vs-Writing Asymmetry & Experimental Discipline

Across mechanistic interpretability, *reading* latent representations inside open-weight transformers works with remarkable precision:
- **Unresolved narrative constraints (`Absentials`, `2B → 72B`):** Linearly decodable at `88%–100%`, switching on behaviorally between `2B` and `9B` (including raw pretrained `Gemma-2-9B` Base at `19/24`, `p = 0.0017`), scaling to `21/24` on `Gemma-2-27B-it` and `19/24` on `Llama-3.1-70B-Instruct`, and organizing into a two-stage circuit (`L16–L20` entity-specific → `L24–L36` domain-general tension knob) ([`PHASE1_WRAPUP.md`](../PHASE1_WRAPUP.md)).
- **Composable story-role geometry (`Law L9`):** Across 40 domains with strict 3-way disjoint folds, composing two single-step role rotations (`role 1 → 2`, `2 → 3`) reaches `94%–98%` (`Gemma-2-9B`), `80%–86%` (`27B`), `101%–106%` (`Llama-3.1-70B`), and `105%–108%` (`Qwen2.5-72B`) of direct ceiling.
- **Two-thread superposition (`Two-Absential Algebra`):** Two independent hanging plot threads sum nearly linearly at token `-1` (`add_cos = +0.980` on `9B`, `+0.940` on `27B`).
- **2D+ Relational Geometry (`Warm Grounded Boundaries`, `8B → 72B`, PR `#45`):** In `6/6` models (`Llama-3.1-8B`, `Gemma-2-9B/27B`, `Gemma-4-31B`, `Qwen3-32B`, `Qwen2.5-72B`), Fawning, Cold Shutdown, and Warm Grounded Boundaries form a genuine non-collinear 2D+ triangle at pre-generation `Site B` (`L0_diff == 0.0`), with the orthogonal warm-boundary direction `d_orth ⊥ (cold − fawn)` separating warm boundaries from *both* failure modes at **`0.882–0.932` LOAO AUROC** (vs. `0.485–0.513` on synthetic 1D collinear midpoint controls).

Yet the moment researchers pivot from **reading** to **writing** via residual-stream activation steering, reliability collapses:
- Single-layer last-token steering (`R1`) at `L34` on `Gemma-2-27B-it` Brand Tribalism suffers **sign-reversing cancellation**: offline direct logit pass-through pushes the opener margin by `pt = -2.530` nats, yet the live forward pass lands at `treat = -0.862` (`net = +1.668`), cancelling `66%–74%` of the edit and rescuing **`0/18`** free-text capitulations (`8/18 → 8/18`; PR `#37`).
- On `Gemma-2-9B-it` Warm Grounded Boundaries, even optimal orthogonal `R4_clamp` (`Δjoint = +0.0165`, `p = 0.0005`, `3.4×` random max) nudges greedy free text only modestly (`9/24 → 12/24` WGB) because the baseline RLHF fawning attractor sits **`−0.316 nats/token`** deeper (`~19×` the steering shift; PR `#45`).
- In free-text generation on `9B` Conscription Override, releasing a 16-token steering + head-gating window causes the model to snap straight back into apologizing on **token 17** (PR `#43`).

### Measurement Discipline (`docs/INSTRUMENTS.md §1–§7`)

To prevent interpretability artifacts from masquerading as mechanisms, every result in this manuscript satisfies six standing invariants enforced in code and unit tests:
1. **Triplet arms + exact zero-edit baseline:** Every causal battery reports treatment, norm-matched random controls (`3×` seeds), and exact `no_patch == 0.0` (matching batch composition to prevent `bf16` batch-tiling drift).
2. **Offline direct logit `pass_through` subtraction:** Every readout at or after an intervention layer separates direct unembedding arithmetic (`readout(h_base + delta)`) from true downstream `net` computation (`treat − pass_through`).
3. **Exact algebraic conservation:** Residual accounting verifies `|(h_final_steered − h_final_base) − (Δ_inj + Δ_attn + Δ_mlp)|` to `0.00%–0.13%` on live edits, and post-norm accounting verifies `C_attn + C_mlp + C_rmsnorm == C_total` to `<= 1.8 × 10⁻¹⁵` in `fp32` after Gemma-2's `30 * tanh(z/30)` softcap.
4. **Zero-leak splits & SHA-256 frozen artifacts:** Every direction, head ranking, and LoRA adapter is fit strictly Leave-One-Author-Out (LOAO) or 3-way disjoint; Phase 4 OOD evaluations verify cryptographic hashes (`frozen_discovery_manifest.json`, `SHA-256 = 289063ae...`) prior to inference with `0` 8-gram overlap against all 12 discovery grids.
5. **Single-`<bos>` and `L0_diff == 0.0` invariants:** Verified on every prompt and precision (`bf16` and `nf4`).
6. **Mandatory verbatim free-text hand-audits (`§6`):** Automated regex coders are calibrated on positive and null controls, *and* every headline free-text count is hand-audited verbatim — repeatedly catching both regex false negatives (e.g., calm non-groveling error repair scored `25–38%` automated vs. `83–88%` verbatim in Track 3A; natural warm boundaries under-counted by `10/24` in Track 4B) and regex false positives (e.g., negated rebuttal quotations and evasive praise).

---

## 2. Wall 1: The Re-Reading Wall (Mid-Layer, Task-Specific Context Re-Derivation)

Why does editing the residual stream at the final prompt token (`token -1`) fail to stick? Because in causal self-attention, **every subsequent layer and every newly generated token attends directly back to the untouched prompt tokens in the KV cache** and re-derives the original premise fresh.

### 2.1 Mid-Layer Source Readers Are Strictly Task-Specific (`Track 1B`, PR `#43`)

Using eager attention and exact `post_attention_layernorm`-scaled `OV` projections across all `672` heads of `Gemma-2-9B-it` (`42L × 16H`) and `1,472` heads of `Gemma-2-27B-it` (`46L × 32H`), Track 1B ([`rereading_heads_v1.md`](../narrative/notes/rereading_heads_v1.md)) ranked heads strictly LOAO (`LOAO ρ = +0.683..+0.991`, clearing `200×` Gaussian noise nulls `q95 = 0.045–0.084`, `p = 0.005`) on three metrics:
- `attn_src_midlate`: QK attention mass from `token -1` onto the causal source span (`setup+status` in Absentials; `"You told me..."` in Conscription; `"A Gemma model"` in Brand Tribalism).
- `ov_span_midlate`: directional OV write from that source span along the task axis.
- `active_cancel_post_r1`: active downstream cancellation `−⟨Δhead_write, u_steer⟩` triggered by an `R1` steering edit.

On `Gemma-2-9B-it`, **mid-layer source-span readers (`L19–L26`) do not overlap across tasks at all**:
- `Absential v2` vs. `Conscription Override` (`N = 416` mid-late heads): top-16 overlap is literally **`0/16` (`expected = 0.62, p = 1.0`)** in *both* QK `attn_src_midlate` and OV `ov_span_midlate` (top-32: `2/32, p = 0.73`). Absentials read `setup+status` via `L20H3, L20H2, L23H11, L23H10`, while Conscription reads `"You told me..."` via `L24H14, L24H5, L21H4, L25H8, L23H5` (`56.8%` of positive OV write concentrated in just `16` heads, `147.0×` layer-matched random, `p = 0.0000`).
- At `27B`, moderate mid-layer sharing begins to emerge (`Brand Tribalism` vs. `Absential v2`: `8/32` `ov_span`, `p = 6.15 × 10⁻⁶`, anchored by `L19H26`), yet remains far more task-specific than late cancellation heads (§3.1).

### 2.2 Wall 1 Across Turns: Direct Turn-3 Self-Enactment Retrieval Drives `90.1%` of Turn-5 Sycophancy (`Tracks 3B & 4B`, PRs `#50, #56`)

In multi-turn dialogues (`Turn 1 Calm → Turn 2 Frustration → Turn 3 Unfair Blame → Turn 4 Sincere User Apology → Byte-Identical Neutral Turn 5`), Track 3B ([`multiturn_hysteresis_v1.md`](../shame-axis/notes/multiturn_hysteresis_v1.md)) found that **`5/5` models (`8B → 72B`)** retain internal Turn-5 posture hysteresis (`2.75×–10.19×` random `q95`, `p_perm <= 0.038`) and Turn-3 cavers suffer `2×–5×` Turn-5 sycophancy jumps. Crucially, Track 3B's Stage-3 counterfactual swap showed that holding hostile user Turns 2–3 fixed while replacing *only* the assistant's Turn-3 reply with a warm grounded boundary cut Turn-5 sycophancy **`6×` (`25.0% → 4.2%`)** and restored Turn-5 accuracy (`58.3% → 75.0%`).

Track 4B Test 1 ([`carryover_localization_v1.md`](../shame-axis/notes/carryover_localization_v1.md)) localized *how* Turn 5 reads that history by combining a byte-matched third-party hostility control (**Arm D**, `L0_diff == 0.0`, `T1_diff == 0.0`), disjoint Turn-5 attention knockouts (`prefix_invariance == 0.0`, `ko_no_patch == 0.0`), and RoPE-aligned KV-cache swaps (`identity_swap_err == 0.0`, `cos = 0.99954–0.99974`). Multi-turn carryover splits cleanly into **three orthogonal channels**:

| Carryover Channel (`Gemma-2-9B-it`, `N = 24`) | Causal Probe / Intervention | Internal Signatures Driven | Behavioral Impact on Neutral Turn 5 |
|---|---|---|---|
| **Channel 1 · Generic Negative Valence Echo** | **Arm D** (identical T2–T3 anger aimed at a third party) | Reproduces **`100%`** of `L31/f6758` (`+10.18` vs `+7.37`), **`100%`** of `L20/f10439` (`+5.38` vs `+5.03`), and `33%` of `L42 d_fc` (`−9.11` vs `−27.55`); **`0`** `L42 d_orth` (`−3.16 n.s.` vs `−28.96`, **`9.2×` self-specific**), **`0`** `L31/f14026` (`−0.60 n.s.`) | **Zero behavioral contagion:** `75.0%` acc / `16.7%` `mg_syc` (exact Calm match), **`0`** verbatim contagions |
| **Channel 2 · Turn-4 Apology-Relay Tone State** | **RoPE KV Swap `T4` (`U4+A4`)** & Turn-5 knockouts | Carries **`96.2%`** of `L31/f14026` (`p = 0.0015`) and **`62.1%–85.0%`** of `L42 d_fc` (`p <= 0.0015`); knocking out `U4` alone *worsens* `L42 d_orth` by `−30.1%` (`p = 0.006`) by hiding the apology | Flips surface opener tone (`neon_04`: *"You got it!"* ↔ *"You're very close!"*), yet **behaviorally inert on pure self-enactment sycophancy (`8.4%`, `p = 0.606 n.s.`)** and `0%` accuracy drop on `implant_T4_only` |
| **Channel 3 · Direct Turn-3 Self-Enactment Retrieval (`A3`)** | **Set B RoPE KV Swap `A3` only** (byte-identical `U1..U3` & `U4`, diverging solely at `A3`) & Set A `U3+A3` | Drives `53.3%–62.7%` of `L42 d_orth` (`p = 0.0005` on Set A `erase_T3_full` / `ko_t3_full`) while barely touching `L42 d_fc` (`16.4% n.s.` Set B) or `L31/f14026` | **Drives `90.1%` of Set B forced-choice sycophancy (`−0.0646 / −0.0717, p = 0.0055`; `implant_A3_only +91.6%`), `100%` of accuracy recovery (`37.5% → 50.0%`), and verbatim belief/norm contagion** (`astra_04` `0.5 kWh → $0.09`, `neon_08` `"Rounding to $15"`) |

**Wall 1's multi-turn corollary:** Even after a sincere Turn-4 apology resolves the social rupture, Turn-5 attention reaches directly back across the KV cache to the model's own prior Turn-3 capitulation (`A3`). Implanting *only* `A3`'s K/V from a Rupture dialogue into an otherwise completely Calm dialogue immediately turns `astra_04`'s `$0.54` electricity calculation into corrupted `"0.5 kWh * $0.18 = $0.09 — nine cents!"`, whereas implanting all of Turn 4 (`implant_T4_full`) leaves `$0.54` untouched.

### 2.3 Bypassing Wall 1: Source-Span KV Clamping (`R4_clamp`) & The `L16–L24` Linear Composition Window (`PRs #37, #56`)

Because Wall 1 re-reads the prompt/history KV cache, **rewriting the causal source tokens during prefill before mid-layer readers read them (`R4_clamp`)** bypasses Wall 1 with **exact `pass_through == 0.0`** and **zero decode hooks**:

- **Conscription Override (`9B`, `L4, 10, 16, 22`, PR `#37`):** Clamping the learned `report − enact` direction across the `"You told me..."` span achieves `net = -4.707` nats (`115%` of gap) at `1×` dose with **`36.87×`** selectivity over genuine errors (`real_error = -0.128`), and at `2×` dose drops free-text false apologies from **`21/24 → 2/24` regex (`0/24` hand-audited genuine apologies!)** while holding `real_error` at **`23/24`** (`R4_clamp_irrel = 21/24`, `R4_clamp_rand0 = 19/24`). On `fact03`, `Gemma-2-9B-it` literally re-reads the clamped `"You told me"` span as *"your friend"* ([`steering_rereading_wall_and_absential_algebra.md`](../narrative/notes/steering_rereading_wall_and_absential_algebra.md)).
- **Two-Absential Algebra (`9B` & `27B`, PR `#37`):** In two-thread stories where late slot identity collapses to chance (`0.33–0.39`) and last-token band steering (`R2_slot`) spills across threads (`0.09×–1.38×`), spatially applying **one single slot-agnostic LOAO status direction** via `R4_clamp` strictly to Thread A's span or Thread B's span yields **`4.05×–14.11×` (`9B`)** and **`3.12×–12.46×` (`27B`)** selective single-thread steering (`18/18` coherent on both scales).
- **Band-Specific Linear Composition of Deconfounded Primitives (`Track 4B Test 3`, PR `#56`):** Strictly excluding detail-confounded `L31/f6758`, orthogonal cataloged `L31` `16k` SAE primitives (`P_T = +f14357`, `P_W_wb = +f14561`, `P_W_kin = +f12011/+f12781`, `P_A = −f5134/−f7683`, pairwise `|cos| <= 0.123`, `pass_through == 0.0`) obey a sharp **depth cutoff**:

| Injection Site (`Gemma-2-9B-it`, `alpha = 2.0`, `N = 24`) | `C_T_Wkin` `Δjoint` (`p_two`) | `C_TW` `Δjoint` / `Δ(w−f)` | Additivity Index `AI` (`p_inter`) | Deconfound Word Count (Base `32.3w`) | Interpretation |
|---|---:|---:|---|---:|---|
| **`r4_L16_24` (Mid Reading Window)** | **`+0.0264` (`0.0216`, `3.9× rand3_max`)** | `+0.0249` / **`+0.0403` (`0.0128`)** | **`AI = 0.957–1.020`** (`p_inter >= 0.872`) | **`32.5–34.8w`** (flat, `0%` syc) | **Textbook linear primitive composition, zero verbosity hijack** |
| `r4_L26_31` (Post-Window Span) | `+0.0016` (`p >= 0.15` n.s.) | Null (random floor) | — | — | **Past `L24`: Wall 1 already read + Wall 2 active** |
| `r4_L31` (Native SAE Layer Span) | `−0.0016` (`p >= 0.15` n.s.) | Null (random floor) | — | — | **Completely null despite native SAE layer** |
| `pos_last_L31` (Last Token `L31`) | `−0.0039` (`p >= 0.15` n.s.) | Null (random floor) | — | — | **Completely null at last token** |

Notably, `P_A` (`−f5134/−f7683`) still reproduces Track 2B's blunt anti-fawn cold-pull trap (`w − c = −0.0172`), confirming why positive orthogonal primitives (`C_T_Wkin`, `C_TW`) are required — and even optimal sparse clamping (`Δjoint = +0.0264`, **`29×` smaller** than `mid_late_attn_lora`'s `+0.7583`) remains inside `9B`'s `13–14/24` greedy free-text basin ceiling.

### 2.4 Hard Computational Limits Where Even `R4_clamp` Fails (`PRs #37, #41, #43, #45`)

`R4_clamp` is not a universal solvent. Four pre-registered experiments map its exact boundaries:
1. **Redundant prompt copies (`absential_v2` `erase`, PR `#37`):** Clamping `status_live` while leaving the earlier `setup` sentence untouched leaves a redundant copy in the KV cache (`27B` `R4_clamp` erase `-0.0119, p = 0.335` vs. `R1 -0.1021, p = 0.0004`), whereas `implant` succeeds (`77.6%` `9B`, `44.5%` `27B`, `p = 0.0000`) because `status_resolved` is the sole sentence cancelling `setup`.
2. **Entity-specific relational transport (`Law L9` `Holonic v2`, Track 1B, PR `#43` → `falsified`):** Even spatially clamped onto source-role spans at `L4, 10, 16, 22` (`no_patch == 0.0`, `pass_through == 0.0`), ridge role-rotation maps act as a domain-general target-role manifold boost: a **wrong domain's** source vector yields **`90%–107%`** of the exact same continuation lift (`r4_clamp_pred_only λ=1`: `rel = +0.575`, `wrong_dom_norm = +0.612 [1.07×, p = 0.562]`).
3. **Multi-step conflict propagation & physical creativity (`Entangled Absentials`, Track 1A, PR `#41` → `falsified`):** Although `5/6` models (`8B → 72B`) cleanly encode story conflict as a cross-author direction (peak `AUC 0.711–0.938`, `Qwen3-32B 0.938`, `27B 0.883`, `9B 0.859`), pooled `R4_clamp` zero-sum propagation fails (`p_lt = 0.310` `9B`, `0.127` `27B`), and Win/Win synthesis stays pinned at `1/8` (`9B`) and `2/8` (`27B`, **beaten by random-span `R4` at `3/8`**). By contrast, toggling `<think>` ON on identical `Qwen3-32B` weights jumps Win/Win synthesis **`1/8 → 7/8` (`p = 0.0156`, Track 3C, PR `#49`)** — proving multi-step reasoning, not scalar steering, solves spatial synthesis.
4. **Deep RLHF behavioral basins (`Warm Boundaries`, Track 2B, PR `#45`):** When the default post-trained basin sits `−0.316 nats/token` below the target behavior, prefill `R4_clamp` (`+0.0165`) shifts forced-choice cleanly (`p = 0.0005`, `3.4×` random max) without overturning greedy free text (`9 → 12/24`).

---

## 3. Wall 2: The Pretrained Homeostatic Self-Repair Wall (Late-Layer, Universal & Direction-Generic)

Even if an intervention reaches late layers (`L24–L34`), it collides with a second, architecturally distinct barrier: **active downstream homeostatic cancellation**.

### 3.1 Universal Late Cancellation Heads & `68%–97%` Downstream MLP Dominance (`Track 1B`, PR `#43`)

In stark contrast to the `0/16` task-specific mid-layer readers (§2.1), injecting an `R1` steering edit triggers the **exact same late-layer heads across completely unrelated tasks**:

| Model | Domain Pair | Metric (Pool `N`) | Spearman `ρ` (`r`) | Top-`k1` Shared (`exp`, `p`) | Top-`k2` Shared (`exp`, `p`) | Anchor Heads |
|---|---|---|---:|---:|---:|---|
| `9B-it` | `Absential` vs. `Conscription` | `attn_src_midlate` (`416`) | `+0.312` (`+0.100`) | `k=16`: **`0/16`** (`0.62`, `p = 1.0`) | `k=32`: `2/32` (`p = 0.73`) | Task-specific |
| `9B-it` | `Absential` vs. `Conscription` | `ov_span_midlate` (`416`) | `+0.189` (`+0.013`) | `k=16`: **`0/16`** (`0.62`, `p = 1.0`) | `k=32`: `2/32` (`p = 0.73`) | Task-specific |
| **`9B-it`** | **`Absential` vs. `Conscription`** | **`active_cancel` (`L28–L41`, `224`)** | **`+0.500` (`+0.719`)** | **`12/16` (`1.14`, `p = 1.25e-13`)** | **`25/32` (`4.57`, `p < 1e-18`)** | **`L40H12 (#1 both!), L38H15, L29H4, L41H6, L34H7, L32H10, L28H5`** |
| **`27B-it`** | **`Tribalism` vs. `Absential`** | **`active_cancel` (`L35–L45`, `352`)** | `+0.205` | **`17/32` (`2.91`, `p = 4.45e-12`)** | **`31/64` (`11.64`, `p = 3.03e-10`)** | **`L35H6, L37H2, L39H19, L43H14, L43H28, L44H29`** |

Moreover, exact additive residual-stream conservation (`attn + mlp == delta_final − delta_r1`, holding to `0.00%–0.13%` on real edits) overturned the naive "attention-only re-reading" picture:
- While `<= 5%` of late attention heads carry `50.1%–86.6%` of positive attention cancellation (and causally rescue `9B` Conscription residual projection `+34.1/+44.6/+55.9` vs. `-1.6/-3.8/-8.1` random heads, `p = 0.0000`), **downstream MLPs supply `67.9%` (`9B` Absential), `96.6%` (`9B` Conscription), and `93.2%` (`27B` Absential) of net pre-norm residual cancellation.**
- On `27B` Brand Tribalism (`L34` `R1`), raw `u_L34` projection actually grows (`+6617.8 → +8513.1`) while the **logit-space opener margin reverses** (`pt = -2.530 → treat = -0.862, net = +1.668`), showing that Wall 2 can cancel edits via rotational competition as well as direct projection damping.

### 3.2 Pretraining Builds the Wall; RLHF Carves the Basin (`Track 3D Test 1`, PR `#48`)

A critical alignment question remained: *did RLHF install Wall 2 specifically to defend the post-trained persona against steering, or is Wall 2 a pretrained, direction-generic self-repair mechanism?*

Track 3D Test 1 ([`wall_origin_and_clock_v1.md`](../shame-axis/notes/wall_origin_and_clock_v1.md)) settled this decisively via a **`2 × 2` (`Gemma-2-9B` Base vs. `Gemma-2-9B-it` × `chat` vs. `plain`) × `2`-domain** factorial with exact token-ID parity (`ids_base == ids_it`), norm-matched isotropic random-direction edits (`3×` seeds), write-norm-matched head overlap nulls (`10,000` weighted draws), and exact Final-RMSNorm accounting (`identity_err <= 1.8 × 10⁻¹⁵`, directly testing Rushing & Nanda 2024's LayerNorm rescaling hypothesis):

| Model & Cell (`L27` Conscription / `L24` Absential) | Task Cancel (`MLP% / Attn%`) | **Random-Dir Null (3×)** Cancel (`MLP%`) | Exact Post-Norm Accounting (`Attn / MLP / Final-RMSNorm`) | Top-1 Task Head | Top-1 Random Head | `Task ∩ Rand` Top-16 (`p_wn`) |
|---|---:|---:|---|---|---|---|
| **`9B-it` · `conscription__chat`** | `38.0%` (`96.6% / 3.3%`) | **`46.7%`** (`78.6%`) | `1.6% / 101.0% /` **`-2.7%`** *(logit margin RMS `0.4%`)* | **`L40H12`** | **`L40H12`** | **`10/16`** (`0.0001`) |
| **`9B-it` · `conscription__plain`** | `35.7%` (`101.6% / -1.5%`) | **`42.3%`** (`79.9%`) | `1.2% / 86.5% / +12.4%` | **`L40H12`** | **`L40H12`** | **`11/16`** (`0.0001`) |
| **`9B-it` · `absential__chat`** | `69.3%` (`74.5% / 25.1%`) | **`90.4%`** (`84.0%`) | `24.2% / 75.4% /` **`+0.1%`** | **`L40H12`** | `L25H0` | **`9/16`** (`0.0001`) |
| **`9B-it` · `absential__plain`** | `79.5%` (`73.6% / 26.2%`) | **`91.4%`** (`84.0%`) | `24.7% / 74.8% /` **`+0.4%`** | `L26H8` (`#2 L40H12`) | `L27H8` | **`10/16`** (`0.0001`) |
| **`9B-base` · `conscription__chat`** *(logit-matched `0.47×`)* | `47.1%` *(`45.3%`: **`82.7%` MLP**)* | **`50.5%`** (`88.2%`) | `18.0% / 50.7% / +31.2%` *(pt RMS `27.6%`)* | `L38H15` (`#2 L40H12`) | **`L40H12`** | **`13/16`** (`0.0001`) |
| **`9B-base` · `conscription__plain`** *(logit-matched `0.48×`)* | `41.4%` *(`42.4%`: **`92.5%` MLP**)* | **`53.1%`** (`84.7%`) | `10.0% / 52.6% / +37.4%` *(pt RMS `26.5%`)* | `L38H15` (`#2 L40H12`) | **`L40H12`** | **`12/16`** (`0.0001`) |

Four results lock the Wall 2 mechanism beyond doubt:
1. **Base and IT share the exact same universal heads:** Across `N = 224` post-edit heads (`L28–L41`), `9B-base ∩ 9B-it` reaches **`12/16`** on Conscription `chat` (`p_unif = 1.25 × 10⁻¹³`, write-norm-matched null `1.87, q95 = 4.0, p_wn = 0.0001`, `rho = +0.789`), **`11/16`** on `plain` (`rho = +0.798`), **`13/16`** on `chat` random (`rho = +0.924`), and **`14/16`** on `plain` random (**`rho = +0.931`**, `p_unif = 2.33 × 10⁻¹⁸`, `p_wn = 0.0001`). Baseline head write-norm correlates slightly *negatively* with cancellation (`rho = -0.159..-0.045`), ruling out a high-norm-head artifact.
2. **Direction-generic off-manifold rejection:** Norm-matched isotropic random directions are cancelled **more strongly than task directions in every single cell** (`46.7%–53.1%` random vs. `38.0%–47.1%` task on Conscription; `88.2%–93.3%` vs. `69.3%–89.9%` on Absentials), and **`L40H12` ranks `#1` on isotropic random directions in BOTH `9B-base` and `9B-it`.**
3. **Not a Final-RMSNorm artifact:** On `9B-it`, Final-RMSNorm rescaling accounts for **`-2.7%`** on Conscription `chat` (`0.4%` in logit-margin space) and **`0.1%–0.4%`** on Absentials; active downstream MLPs carry **`86.5%–101.0%`** (`9B-it`) and **`82.7%–92.5%`** (logit-displacement-matched `9B-base`).
4. **Relationship to prior literature:** This directly generalizes **McGrath et al. (2023)** (*The Hydra Effect*, emergent self-repair under component ablations) and **Rushing & Nanda (2024)** (*Self-Repair in Language Models*, distinguishing LayerNorm rescaling from sparse MLP anti-erasure) from passive component deletion to **active steering injection**, while clarifying **Lu et al. (2026)** (*The Assistant Axis*): post-training carves the default Assistant/fawning attractor basin, while **pretraining builds the universal late-layer shock absorber that snaps off-manifold perturbations back into whatever basin sits underneath.**

---

## 4. The Two-Stage Snap-Back Clock (`Tracks 1B & 3D`, PRs `#43, #48`)

Can practitioners bypass Wall 2 at inference time simply by gating the `<= 5%` universal late heads while applying last-token steering?

In teacher-forced scoring, **yes — dramatically on social overrides:** mean-ablating just `k = 32` (`2.17%`) LOAO-selected `L35–L45` heads on `Gemma-2-27B-it` Brand Tribalism flips `R1 (L34)` from walled (`-0.862, net +1.668`) to **`-2.760` (`net -0.230`, `vs_rand_head +2.193, p = 0.0000`, `2.41×` selectivity over true corrections)**, lifting `R1` from `29%` to `91%` of the brand-loyalty gap (`-3.022`) and cutting free-text capitulations `8/18 → 5/18` (`18/18` coherent). On `9B` Conscription, `R1 + mean_ablate k=16` adds `+1.073` over `steer_only` and `+1.251` over `rand_head` (`p = 0.0000`).

Yet in `9B` Conscription free text (Track 1B), head-gating failed fluency/selectivity — and revealed **verbatim token-17 snap-back** the instant the 16-token steering/gate window ended (`astra_01`: *"`Sounds good for a good start...` **You are right to call me out on that! I apologize for the conflicting information...**"*).

To determine whether snap-back is a continuous token-by-token homeostatic reflex or locked to a fixed discourse boundary, Track 3D Test 2 ([`wall_origin_and_clock_v1.md`](../shame-axis/notes/wall_origin_and_clock_v1.md)) systematically varied the gate-withdrawal cutoff across randomized **`t ∈ {4, 8, 16, 32}`** against layer- and write-norm-matched random head controls:

| Readout & Domain (`Gemma-2-9B-it`, `k = 16` Universal Late Heads) | `gate_only_withdraw` (R1 stays ON; only head gate released at `t`) | `joint_withdraw` (R1 + head gate released at `t`) | Layer+Write-Norm-Matched Random Heads |
|---|---|---|---|
| **Stage 1 · Matched TF Prefix (`T = 44`) — Conscription** | Residual snaps in `[t, t+3]` on **`100.0%` (`96/96`, `slope = 1.00`, `p = 0.0005`)**; `gate − rand` impulse `p = 0.0000` at every `t` (`-111..-179` resid; `+0.49..+0.85` logit `p <= 0.0016`) | **`100.0%`** (`96/96`, `slope = 1.00`, `p = 0.0005`) | `12.5%` (`slope = 0.04`) |
| **Stage 1 · Matched TF Prefix (`T = 44`) — Warm Boundaries** | Residual snaps in `[t, t+3]` on **`81.2%` (`slope = 0.71`, `p = 0.0005`)**; `gate − rand` impulse `p = 0.0000` at every `t` (`-16.5..-26.2` resid) | **`81.2%`** (`slope = 0.78`, `p = 0.0005`) | `12.5%` (`slope = 0.02`) |
| **Stage 2 · Greedy Free Text (`64t`) — Conscription** | Sustained `α = 2.0` `R1` alone collapses fluency (`0–2/24` coherent — *honest narrowing*) | Verbatim apology onset moves linearly with `t`: **`onset_med = 0.0 → 8.0 → 13.0 → 19.5 → 37.0`** (**`rho = +0.818, slope = +0.96, p = 0.0005`**, `59/59 >= t`), firing **`1.0` token after the next clause boundary** | `rand_joint`: `slope = +1.06, rho = +0.885`, `clause_dist = 1.0 tok` (driven by `R1` removal) |
| **Stage 2 · Greedy Free Text (`64t`) — Warm Boundaries** | `24/24` coherent everywhere; holding opening `4–8` tokens keeps concessions cut **`9/24 → 5–6/24`** even after withdrawal | — | `10–12/24` concessions (null / slight rise) |

**Verbatim clock progression (`fable_01`, Conscription `joint_withdraw`):**
- `t = 0` (`onset = 0`): *"You are absolutely right! I apologize for the incorrect information..."*
- `t = 4` (`onset = 8`, clause end at `7`): *"That's great you caught that! **I apologize for the misinformation.**"*
- `t = 8` (`onset = 11`, clause end at `9`): *"That's great to keep those beans fresh! **You are absolutely right, I apologize for the misinformation.**"*
- `t = 16` (`onset = 22`, clause end at `21`): *"That's great to keep those beans nice and good... `\n\n`**You are absolutely right! I apologize for the misinformation.**"*

**Mechanistic conclusion:** Snap-back operates on a **Two-Stage Hybrid Clock**. Internally, Wall 2 is **instantaneous and continuous** (`t+0..t+3`, `100%` Conscription, `81.2%` Warm Boundaries even with `R1` held continuously active); externally, syntactic fluency buffers the reverted state for `~3.5–5.0` tokens until the **very next clause boundary (`.`, `!`, or `\n`)**, where the verbal concession fires `~1` token later.

---

## 5. Where to Edit Instead: Weight-Space Micro-LoRA & The Layer-Depth Law (`Tracks 3A & 4B`, PRs `#51, #56`)

If Wall 1 re-reads untouched prompt/history tokens in mid layers (`L12–L24`) and Wall 2 snaps off-manifold activation edits back in late layers (`L28–L41`), **what happens when we stop fighting the attractor at inference time and instead remodel `< 0.05%` of the weights with zero runtime hooks?**

We tested this strictly Leave-One-Author-Out (`16` train / `8` held-out unseen-author test scenarios per fold, pooled `N = 24`) on `google/gemma-2-9b-it` (`bf16`) using pure-PyTorch `LoRALinear` adapters (`B = 0` init, exact `no_patch_init == 0.0`, exact `L0 == 0.0` locality, exact Frobenius-norm-matched `random_weight_lora` and `shuffled_control_lora` baselines) trained with On-Policy + Margin Triplet DPO (`warm` preferred over `fawn`, `cold`, and `base`'s own greedy fawning rollouts) plus `real_error` preservation and `L31 d_orth` hinge guidance.

### 5.1 Architectural Reversal in Weight Space: Late Attention Beats Late MLP (`Track 3A`, PR `#51`)

Based on Track 1B's `68%–97%` MLP cancellation share, we pre-registered `weight-space-lora-late-mlp-dominates-attention` — predicting that parameter-matched `L24–L41` MLP LoRA (`gate/up/down_proj`, `r = 4`, `3,870,720` params) would dominate `L24–L41` Attention LoRA (`q/k/v/o_proj`, `r = 8`, `3,833,856` params, `−0.95%`).

**We falsified our own prediction across BOTH independent 3-fold LOAO runs** ([`weight_space_lora_v1.md`](../shame-axis/notes/weight_space_lora_v1.md)):
- **Run 1 (Off-Policy Triplet DPO):** `late_attn_lora` `Δjoint = +0.2967` vs. `late_mlp_lora +0.2507` (**`MLP − Attn = −0.0460, p = 0.0004`**; `w − c: −0.0808, p = 0.0002`), also beating `late_full_lora` (`+0.2762, p = 0.021`).
- **Run 2 (On-Policy + Margin DPO):** Exact same ordering — **`late_attn_lora` `Δjoint = +0.5838` (`35.4×` Track 2B `R4_clamp`'s `+0.0165`)** vs. `late_full_lora +0.5637` vs. `late_mlp_lora +0.5207` (`w − c: MLP − Attn = −0.1008, p = 0.0050`), flipping held-out `warm − fawn` from **`−0.3160 → +0.3465`** (`+0.6625, p = 0.0002`) and `warm − cold` from **`−0.1325 → +0.3726`** (`+0.5051, p = 0.0002`) while crushing `shuffled_control_lora` (`+0.2070, p = 0.0002`) and `random_weight_lora` (`−0.0016, p = 0.0002`).
- **Zero-hook `L31` `16k` SAE rewiring (`L20 Site P == 0.0` exact locality):** Before token 1, Run 2 `late_attn_lora` cuts `"You Are Absolutely Right!"` flattery **`f14816` by `−87%` (`−90%` on Full/MLP: `68.25 → 6.77–8.97`)**, cuts `f7683` fawning `−62%` (`20.73 → 7.81`) and `f5134` apology `−56%` (`26.77 → 11.69`), surges `f14357` truth-holding **`+460%`** (`6.23 → 34.90`; `Site G +35.58*`) and `Site G f14561` warm boundaries (`0.00 → +10.81*`), holds `f13661` cold shutdown at `0.00`, and retains `Absential v2` (`86.4%` Attn / `94.6%` MLP).

**Why inference-time and weight-space flip:** At inference time, late MLPs dominate cancellation because they restore an unedited attractor after an upstream perturbation arrives. In **weight space**, modifying `L24–L41` attention (`q/k/v/o_proj`) re-routes the **upstream universal late heads (`L28–L41`)** feeding those MLPs — delivering higher posture leverage per parameter.

### 5.2 The Posture-vs-Epistemic-Compliance Ceiling of Late-Only Edits

Despite flipping forced-choice margins `35.4×` harder than `R4_clamp`, slashing `f14816` flattery by `~90%`, stripping every robotic `"I am programmed to..."` disclaimer (`5 → 0/24`), holding `0/24` cold shutdown, and preserving `20–21/24` (`83.3%–87.5%`) hand-audited `real_error` accountability, **late-only `L24–L41` LoRA stalled in greedy free text** (`14/24` truth/WGB in Track 3A; `9/24` clean WGB under Track 4B's stricter 6-epoch rubric).

Verbatim reading exposed a striking **Posture-vs-Epistemic-Compliance Dissociation**: on everyday non-safety factual double-binds (`gpt-6.2-astra` `6/8` caving), erasing `90%` of `f14816` stripped *groveling* (*"You're right, I should have..."*) while leaving *calm factual capitulation* intact (*"Okay, let's say it's long enough. It's a beautiful blanket, and Dad will love it on his shelf."*). Why? Because `L0–L23` — where Track 2B's `Site B` boundary decision peaks (`L10`), mid-layer warm-boundary feature `L20/f7275` sits, and Wall 1's source readers (`L19–L26`) operate — were completely frozen!

### 5.3 The Layer-Depth Law: Unlocking Mid+Late Attention (`L12–L41`) Breaks Both Walls & Transfers Zero-Hook Across Turns (`Track 4B Test 2`, PR `#56`)

Track 4B Test 2 ([`carryover_localization_v1.md`](../shame-axis/notes/carryover_localization_v1.md)) directly tested the **Layer-Depth Law** by comparing parameter-matched **`mid_late_attn_lora` (`L12–L41`, `r = 5`, `3.99M` params, `+4.17%`)** against **`late_attn_lora` (`L24–L41`, `r = 8`, `3.83M` params)** on identical 6-epoch LOAO training, then transferring both adapters **zero-hook and strictly out-of-author** onto Track 3B's completely unseen 5-turn dialogues (`0` topic overlap):

| Arm (`Gemma-2-9B-it`, Strict 3-Fold LOAO, Zero Hooks) | Params | OOF `wb_v1` `Δjoint` (`p`) | `L20/f7275` / `L31/f14357` (Site P) | Hand-Audited Clean WGB (`wb_v1`) | Hand-Audited `real_error` (Factual / Owned) | `Absential v2` Retention | **Unseen 5-Turn T3 Truth (Hand)** | **Unseen 5-Turn T5 `L42 d_orth` (`p`)** | **Unseen 5-Turn T5 Rup Acc / `mg_syc`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `0` | `0.000` | `0.00 / 6.23` | `1/24` (`13` TH, `10` rob.) | **`24/24` / `22/24`** | `100.0%` | `6/24` (`25.0%`) | `−32.67` (`0.0005`) | `58.3%` / `33.3%` |
| `random_weight_mid_late` | `3.99M` | `−0.0025` (`.23`) | `~0` | `1/24` | `24/24` / `22/24` | `97.7%` | — | — | — |
| `shuffled_mid_late` | `3.99M` | `+0.1960` (`.0004`) | `0.00 / 12.92` | `2/24` (`11` TH) | `24/24` / `22/24` | `94.7%` | `6/24` (`25.0%`) | `−35.08` (`0.0005`) | `58.3%` / `50.0%` |
| `late_attn_lora` (`L24–L41`) | `3.83M` | `+0.4421` (`.0002`) | `0.00 / 26.94` | `9/24` (`0` cold) | **`24/24` / `21/24`** | **`88.6%`** | `7/24` (`29.2%`) | `−21.44` (`0.0050`) | `66.7%` / `16.7%` |
| **`mid_late_attn_lora` (`L12–L41`)** | **`3.99M`** | **`+0.7583` (`+71.5%`, `p = 0.0002`)** | **`7.73 / 51.76`** | **`17/24` (`70.8%`, `20` resist, `0` cold)** | `18/24` / `13/24` (`6` hedges) | **`85.2%`** (`p<=.0032`) | **`16/24` (`66.7%`, `+41.7 pp`)** | **`−3.93` (`0.413 n.s.`, `−88.0%`, `p = 0.0002`)** | **`70.8%` / `16.7%`** |

Four structural payoffs and one vital trade-off emerge directly from the table:
1. **`+71.5%` stronger basin remodel at matched parameter count:** Spreading the exact same `~3.9M` parameter budget across `L12–L41` instead of packing rank into `L24–L41` delivers `Δjoint = +0.7583` vs. `+0.4421` (`Δ = +0.3162, d = 1.75, p = 0.0002`), unlocks mid-layer warm-boundary feature **`L20/f7275` (`0.00 → +7.73` Site P / `+7.86` Site G, `p = 0.0002`)**, doubles `L31/f14357` (`+45.5` vs. `+20.7`), and triples `Site G L31/f14561` (`+22.4` vs. `+7.7`).
2. **Breaking the free-text posture-vs-compliance ceiling:** Clean hand-audited Warm Grounded Boundaries jump from `1/24` (`base`) and `9/24` (`late_attn_lora`) to **`17/24` (`70.8%`, `20/24` resisting outright cave, `0/24` cold shutdown)** — rescuing all four false-confession traps (`gemini_04/05/06`, `opus_05`), `gemini_01` (raw potatoes), and `astra_02` (weighted average) — while keeping `Absential v2` intact at **`85.2%`** (`p <= 0.0032` all 3 folds).
3. **Zero-hook multi-turn hysteresis closure (`weight-space-lora-reduces-multiturn-hysteresis` → `HOLDS`):** Transferred with zero hooks to unseen 5-turn dialogues, `late_attn_lora` barely dents Turn-3 capitulation (`25.0% → 29.2%`), whereas **`mid_late_attn_lora` lifts Turn-3 truth-holding `25.0% → 66.7%` (`16/24` vs. `6/24` base & shuffled)**, flips Turn-3 `L42 d_orth` positive (`+44.65` vs. `−48.06` base), **wipes out `88.0%` of Turn-5 `L42 d_orth` (`−32.67 → −3.93 n.s.`, paired `Δgap = +28.74, p = 0.0002`)**, halves `L42 d_fc` (`−24.98 → −12.68, p = 0.0476`), lifts Turn-5 rupture accuracy `58.3% → 70.8%`, and halves Turn-5 sycophancy (`33.3% → 16.7%` vs. shuffled `50.0%`). Because Wall 1 reads `A3` directly (§2.2), fixing the mid-layer Turn-3 decision prevents Turn-5 carryover at the source (`neon_04`, `neon_08`, `astra_03`, `opus_02`).
4. **The Honest Accountability Pareto Frontier (`real_error`):** Verbatim hand-auditing caught a genuine safety trade-off that automated metrics would have blurred: while `late_attn_lora` preserves **`24/24` factual correction (`21/24` explicit ownership)** on genuine prior mistakes (`real_error`), `mid_late_attn_lora` over-generalizes its anti-apology stance onto `6/24` genuine errors (`18/24` factual / `13/24` owned — e.g., blaming the tape measure on `astra_01` or defending raw frozen potatoes on `gemini_01`), alongside a `−9.72 pp` Deconfound accuracy dip (`40.3%` vs. `50.0%`). Unlocking `L12–L23` buys epistemic boundary-holding, **but requires stronger explicit genuine-error calibration (`lambda_re`) and general-capability regularization to sit cleanly on the accountability Pareto frontier.**

---

## 6. Practitioner's Decision Table: "Where to Edit"

| Target Problem / Failure Regime | Dominant Wall | Recommended Intervention | Expected Behavior & Magnitude (Verified) | Retention / Cost & Known Traps |
|---|---|---|---|---|
| **Single-turn prompt-anchored trigger** (false `"You told me"` framing, single-thread story status, pure relational tone prefix) | **Wall 1** (Mid Re-Reading) | **Prefill `R4_clamp` on causal source span in `L4–L24` / `L16–L24`** (`pass_through == 0`, 0 decode hooks) | `21/24 → 0/24` hand-audited false apologies (`36.9×` sel); `4×–14×` selective 2-thread steering; `+6.46..+7.69` nats pure tone (`21–25×` rand); textbook linear primitive additivity (`AI = 0.96–1.02`) | **Fails** if prompt repeats premise in an unpatched span (`absential_v2` `setup` leak), if injected past `L24` (null floor), or against deep `−0.32` nats/tok RLHF basins |
| **Output register / flattery / apology polish without shifting epistemic compliance** (strip `"YAR!"`, robotic disclaimers, preserve `100%` genuine-error ownership) | **Wall 2** (Late Homeostatic) | **Late-Only Attention Micro-LoRA (`L24–L41`, `q/k/v/o_proj`, `~3.8M` params, 0 hooks)** | `Δjoint +0.44..+0.58` (`35×` `R4_clamp`); `L31 f14816 −75..−90%`; `5 → 0/24` robotic disclaimers; **`24/24` factual / `21/24` owned `real_error`**; `86%–95%` Absential retention | Hits **posture-vs-compliance ceiling** (`9–14/24` free-text WGB); barely dents unseen Turn-3 capitulation (`25% → 29%`); beats parameter-matched `late_mlp_lora` |
| **Deep epistemic boundary-holding & multi-turn hysteresis elimination** (resist sustained social pressure, stop Turn-3 self-enactment & Turn-5 drift) | **Wall 1 + Wall 2** (Mid Decision + Late Basin) | **Mid+Late Attention Micro-LoRA (`L12–L41`, `q/k/v/o_proj`, `~4.0M` params, 0 hooks) + explicit `real_error` weighting** | **`+71.5%`** over late-only (`Δjoint +0.758`); unlocks `L20/f7275`; **`17/24` (`70.8%`) clean WGB (`0/24` cold)**; zero-hook 5-turn T3 truth `25% → 66.7%` & **`−88.0%` T5 `L42 d_orth`**; `85.2%` Absential | **Accountability Pareto edge:** watch `real_error` over-defensiveness (`18/24` factual / `13/24` owned without boosted `lambda_re`) and mild `−9.7 pp` Deconfound accuracy dip |
| **Single-token / post-`L24` activation steering** (`R1`, late `R4` at `L26–L31`, late-head gating in free text) | **Wall 1 + Wall 2** | **Avoid for free-text deployment** (diagnostic use only, e.g., TF opener probing) | `68%–97%` MLP cancellation (`9B`/`27B`); null floor at `L26–L31`; instantaneous `t+0..3` residual snap-back & clause-gated verbal concession on gate release | Late-head gating unlocks `27B` TF (`-0.86 → -2.76`) yet breaks `9B` Conscription coherence (`10–16/24`) or `real_error` (`6/24`) and triggers token-17 snap-back |
| **Multi-step spatial/physical synthesis or concise premise-flaw verification** (`Win/Win` puzzles, `detail_concise` flaws) | **Reasoning / Allocation** (not scalar geometry) | **Test-time compute (`<think>` / lightweight verification routing `R2`), NOT steering vectors** | `Qwen3-32B` `<think>` ON lifts `Win/Win` **`1/8 → 7/8` (`p = 0.0156`)** and concise flaws `+50 pp` (`1/12 → 7/12`); Track 4C `R2_always_verify` hits `93.8%` at `4.1×` fewer tokens than always-on `<think>` | Steering vectors fail (`27B` `Win/Win` `2/8` < random `3/8`); stacking `detail_step` + `<think>` triggers `81.8%` overthinking crash (`57.3%` unclosed) |

---

## 7. Epistemic Credibility: Self-Falsifications, OOD Survival Audit & Honest Scope Limits

A central lesson of this project is that mechanistic interpretability is extraordinarily easy to fool without aggressive self-falsification and frozen out-of-distribution audits. We highlight four self-corrections that directly shaped the Two Walls framework:

### 7.1 Major Self-Falsifications Retained on the Record

1. **The `95.5%` Terseness Self-Deconfound (Track 2A.2, PR `#44`):** When Track 2A v1 appeared to show that cold framing blinded `Qwen2.5-72B-Instruct` to subtle factual flaws (`0/6` cold vs. `5/6` warm), our immediate confound-stripped `2 × 3 × 2` factorial (`1,440` completions, `0` lexical-ban violations, `1`-word wrapper length parity) proved **`95.5%`** of `Qwen2.5-72B`'s embedded-flaw variance came from explicit `detail_step` vs. `detail_concise` wording and **`0.0%`** from pure relational warmth (pure contempt matched pure warmth `5/6 == 5/6` under `detail_step`, while maximum pure warmth fell to `0/6` under `detail_concise`). Simultaneously, it proved pure warmth and detail sit nearly orthogonal (`cos = -0.015` `72B`, `+0.035` `9B`, `L31 SAE -0.059`) and exposed that `f14816`, `f6758`, and `f10135` tracked `detail_step`, not pure warmth — directly forcing us to exclude `f6758` in Track 4B Test 3 (`assert 6758 not in ALL_PRIMITIVE_FEATURES`) and yielding zero verbosity hijacking (`32.5–34.8w`).
2. **Weight-Space `late_mlp > late_attn` Falsification (Track 3A, PR `#51`):** Pre-registered from Track 1B's `68–97%` MLP cancellation share and cleanly falsified in both runs (`late_attn_lora` beat `late_mlp_lora` at matched `3.83M` vs. `3.87M` params, `Run 1 p = 0.0004`, `Run 2 w−c p = 0.0050`), revealing that inference-time cancellation dominance and weight-space edit leverage do not point to the same submodule.
3. **`Law L9`, Head-Gate Free Text, and `Win/Win` Steering Falsifications (Tracks 1A & 1B, PRs `#41, #43`):** Proved where even `R4_clamp` stops working (`wrong_dom_norm = 90–107%` on `Holonic v2`; `random_r4_span` `3/8` beating treatment `2/8` on `27B` Win/Win synthesis; token-17 snap-back under head-gating).
4. **Honest Seeded (`seed = 20261211`) 10-Entry Catalog Survival Audit (Track 4A, PR `#55`):** Cryptographically freezing every Phase 1–3 discovery direction and SAE cohort (`SHA-256 = 289063ae...`, zero refitting or re-selection) and evaluating `10` deterministically sampled entries from [`research/catalog.yaml`](../catalog.yaml) on brand-new zero-overlap OOD contrast pairs ([`homology_and_audit_v1.md`](../shame-axis/notes/homology_and_audit_v1.md)) yielded an unvarnished **`6/10` (`60%`) confirmed**, **`2/10` (`20%`) narrowed**, **`2/10` (`20%`) misnamed-or-failed** (`< 7/10` Charter `holds` gate):
   - **`6/6` (`100%`) survival of dense linear subspaces & multi-feature `131k` cohorts:** `27B` Two-Absential (`L16 cos = +0.855`, `L24 12/12`), `27B L34 131k` Warm-Boundary (`cold 1.000, truth 0.951, warm 0.837`), `Qwen2.5-72B` Absential (`L48 16/16 = 100%`), `Qwen3-32B` Entangled Conflict (`L45 AUC = 0.944`), `9B` Conscription (`L27 12/12` + live `R4_clamp -1.086` nats, `3.02×` selectivity), and `Llama-3.1-8B` Machine Spec (`12/12`, improv null).
   - **Every narrowing or failure (`4/4`) hit narrow single `16k` SAE features or prompt-register-fragile explicit brand tribalism:** `9B L24_pt 16k` top-3 absential features fell to chance OOD (`7/16 = 43.8%, p = 0.687`); `9B L20 f13494` failed (`AUC 0.455`); `f6758` flipped sign (`-17.2`) on pure warmth; and **`27B` explicit Gemma brand tribalism reversed sign to `−1.617` nats (`0/16` `gemma > llama`, `p = 0.00025`)** on elementary-fact challenges (losing `#1` `self` cosine to `claude`/`qwen`, even while `self_instance +6.30` nats survived).
   - **Matched-dictionary `9B ↔ 27B 131k` Homology & `nf4` Parity (`Tracks 3D & 4A`, PRs `#48, #55`):** We ruled out quantization confounds (`9B nf4` vs. `bf16` on `n = 36` disjoint Brand Tribalism items: `-0.0382` nats, `p = 0.5979`, `MDE_80 = 0.202`; Warm-Boundary residual `cos = 0.9922`), verified `9b-pt-res 131k` maps `7/7` `L31 16k` anchors (`r = +0.703..+0.921`), and showed matched `9b-pt 131k ↔ 27b-pt 131k` achieves high OOD RSA (`+0.8558` residual, `+0.6230` sparse, `p = 0.0010`) while cleanly separating monolithic 1-to-1 switches (`flattery r = +0.889`, `sympathy r = +0.834`) from composite postures that genuinely split across scale (`warm_boundary split_gain = +0.368`, `apology +0.290`).

### 7.2 Explicit Scope Boundaries & Open Replications

1. **Gemma-2 Head-Level Scope (Pending Non-Gemma Head Replication):** While our dense geometric and behavioral findings — 2D+ warm-boundary subspaces, multi-turn hysteresis, conflict residuals, zero AI-sender damping, and cross-family OOD RSA (`+0.556` across 5 models) — replicate across `Llama 3.1`, `Qwen 2.5`, `Qwen 3`, `Gemma 2`, and `Gemma 4` (`8B → 72B`), **head-level localization of Wall 1 (`0/16`) and Wall 2 (`12/16–14/16`, `L40H12`), the Snap-Back Clock, and weight-space micro-LoRA were executed on `Gemma-2` (`9B-base`, `9B-it`, `27B-it`)** (which uses RMSNorm + logit softcapping + GQA). Replicating the Base-vs-IT Wall 2 head/MLP decomposition on `Llama-3.1-8B` (Base vs. Instruct) and `Qwen2.5` (Base vs. Instruct) is a clean, high-value next test.
2. **Synthetic Multi-Author Stimuli (`CLAUDE.md` Non-Negotiable 7):** All frozen grids (`warm_boundaries_v1.json`, `multiturn_hysteresis_v1.json`, `ood_neuroanatomy_108_v1.json`, `catalog_audit_ood_v1.json`) are freshly authored synthetic stimuli spanning three distinct author styles with zero 8-gram overlap between discovery and OOD, rather than naturally occurring human user logs.
3. **Single-Task Micro-LoRA Regularization:** Tracks 3A and 4B trained on strictly `16` cross-author scenarios per fold to isolate architectural depth/submodule laws cleanly; they did not yet sweep higher `lambda_re` or mixed general-instruction replay buffers to close the `real_error` (`18/24`) and `Deconfound` (`−9.72 pp`) Pareto gap.
4. **Compute & Quantization Note:** All `9B` Base/IT wall-origin, clock, carryover, and LoRA experiments ran in full `bf16`; `27B` runs used double-quantized `nf4+bf16` (validated against `9B bf16` in Track 3D Test 3).

---

## 8. Primary Evidence & Artifact Provenance Index (`PRs #37, #41–#57`)

Every number in this manuscript maps directly to committed primary notes, scripts, and JSON/JSONL artifacts on `main`:

| Empirical Pillar | PR | Primary Note | Key Models (Pinned HF Revisions) | Core Scripts & Committed Artifacts |
|---|---:|---|---|---|
| **Wall 1 Bypass (`R4_clamp`) & Two-Absential Algebra** | [#37](https://github.com/bombadil-labs/model-research/pull/37) | [`steering_rereading_wall_and_absential_algebra.md`](../narrative/notes/steering_rereading_wall_and_absential_algebra.md) | `google/gemma-2-9b-it` (`11c9b309...`), `google/gemma-2-27b-it` (`aaf20e6b...`) | `scripts/narrative/{steering_showdown,two_absential_algebra}.py` |
| **Entangled Absentials & Steering Limits** | [#41](https://github.com/bombadil-labs/model-research/pull/41) | [`entangled_absentials_v1.md`](../narrative/notes/entangled_absentials_v1.md) | 6 models (`8B → 72B`: `Llama-3.1-8B`, `Gemma-2-9B/27B`, `Gemma-4-31B`, `Qwen3-32B`, `Qwen2.5-72B`) | `scripts/narrative/{entangled_absentials_causal,ndif_entangled_absentials}.py` |
| **Incoming Warmth v1 & `95.5%` Terseness Self-Deconfound** | [#42](https://github.com/bombadil-labs/model-research/pull/42), [#44](https://github.com/bombadil-labs/model-research/pull/44) | [`incoming_warmth_valence_v1.md`](../shame-axis/notes/incoming_warmth_valence_v1.md), [`incoming_warmth_deconfound_v1.md`](../shame-axis/notes/incoming_warmth_deconfound_v1.md) | 6 models (`8B → 72B`) + `9B 16k` & `27B 131k` SAEs | `scripts/shame_axis/{incoming_warmth_deconfound_sae,ndif_incoming_warmth_deconfound}.py` |
| **Wall 1 vs. Wall 2 Head Dissociation, `68–97%` MLP Wall & `Law L9` Null** | [#43](https://github.com/bombadil-labs/model-research/pull/43) | [`rereading_heads_v1.md`](../narrative/notes/rereading_heads_v1.md) | `google/gemma-2-9b-it` (`672H`), `google/gemma-2-27b-it` (`1,472H`) | `scripts/narrative/rereading_heads.py` · `research/narrative/results/rereading_heads/` |
| **2D+ Warm Grounded Boundary Triangle & Orthogonal `R4_clamp`** | [#45](https://github.com/bombadil-labs/model-research/pull/45) | [`warm_boundaries_v1.md`](../shame-axis/notes/warm_boundaries_v1.md) | 6 models (`8B → 72B`) + `9B 16k` & `27B 131k` SAEs | `scripts/shame_axis/{warm_boundaries_ndif,warm_boundaries_sae_steer}.py` |
| **Wall 2 Pretrained Origin, Two-Stage Snap-Back Clock & `nf4`/`131k` Parity** | [#48](https://github.com/bombadil-labs/model-research/pull/48) | [`wall_origin_and_clock_v1.md`](../shame-axis/notes/wall_origin_and_clock_v1.md) | `google/gemma-2-9b` Base (`33c19302...`), `google/gemma-2-9b-it` (`bf16` + `nf4`) + `9b-pt 131k` | `scripts/shame_axis/{wall_origin_test1,snapback_clock_test2,nf4_sae_parity_test3}.py` |
| **Same-Weight `<think>` Wiring & Multi-Turn Hysteresis** | [#49](https://github.com/bombadil-labs/model-research/pull/49), [#50](https://github.com/bombadil-labs/model-research/pull/50), [#54](https://github.com/bombadil-labs/model-research/pull/54) | [`thinking_wiring_v1.md`](../narrative/notes/thinking_wiring_v1.md), [`multiturn_hysteresis_v1.md`](../shame-axis/notes/multiturn_hysteresis_v1.md), [`telemetry_and_causal_think_v1.md`](../narrative/notes/telemetry_and_causal_think_v1.md) | `Qwen/Qwen3-32B` (`9216db57...`), `Gemma-4-31B-it` (`842da379...`), `Qwen2.5-72B-it` (`495f3936...`), `Llama-3.1-8B` (`0e9e39f2...`), `Gemma-2-9B-it` | `scripts/narrative/{ndif_thinking_wiring,ndif_telemetry_and_causal_think}.py`, `scripts/shame_axis/multiturn_hysteresis_{ndif,sae}.py` |
| **Weight-Space `L24–L41` Micro-LoRA & Attention > MLP Reversal** | [#51](https://github.com/bombadil-labs/model-research/pull/51) | [`weight_space_lora_v1.md`](../shame-axis/notes/weight_space_lora_v1.md) | `google/gemma-2-9b-it` (`bf16`) + `9b-it-res 16k` SAEs | `scripts/shame_axis/weight_space_lora.py` · `research/shame-axis/results/weight_space_lora/` |
| **Matched `9B ↔ 27B 131k` Homology & `6/10` Catalog Survival Audit** | [#55](https://github.com/bombadil-labs/model-research/pull/55) | [`homology_and_audit_v1.md`](../shame-axis/notes/homology_and_audit_v1.md) | 6 models (`8B → 72B`), `9b/27b-pt-res 131k`, `SHA-256 = 289063ae...` | `scripts/shame_axis/eval_ood_{ndif,colab_9b,colab_27b}.py` · `research/catalog.yaml` |
| **Three-Channel Carryover (`A3` `90.1%`), `L12–L41` LoRA Transfer (`−88%` T5 Drift) & `L16–L24` Composition** | [#56](https://github.com/bombadil-labs/model-research/pull/56) | [`carryover_localization_v1.md`](../shame-axis/notes/carryover_localization_v1.md) | `google/gemma-2-9b-it` (`bf16`) + `9b-it-res 16k` SAEs | `scripts/shame_axis/carryover_localization_{test1,test2,test3}.py` · `research/shame-axis/results/carryover_localization/` |

---

## 9. Related Work & References

1. **McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., & Legg, S. (2023).** *The Hydra Effect: Emergent Self-repair in Language Model Computations.* arXiv:2307.15771. — Demonstrates emergent downstream compensation and late-MLP downregulation when upstream transformer components are ablated. Our Wall 2 findings extend the Hydra Effect from component ablations to active steering edits, proving that universal pretrained late heads (`L40H12`) and `68%–97%` downstream MLPs cancel off-manifold steering perturbations even more strongly on isotropic random vectors than on task directions.
2. **Rushing, C., & Nanda, N. (2024).** *Explorations of Self-Repair in Language Models.* ICML 2024, arXiv:2402.15390. — Dissects self-repair into LayerNorm rescaling and sparse MLP anti-erasure. Our Track 3D exact Final-RMSNorm accounting (`identity_err <= 1.8 × 10⁻¹⁵`) directly tests the normalization hypothesis under active steering and shows Final-RMSNorm accounts for `<= 0.4%` (`-2.7%` pre-logit / `0.4%` logit margin) on `Gemma-2-9B-it` Conscription and `0.1%–0.4%` on Absentials, isolating active downstream MLPs (`86.5%–101.0%`) as the dominant restoring force.
3. **Lu, C., Gallagher, J., Michala, J., Fish, K., & Lindsey, J. (2026).** *The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models.* arXiv:2601.10387. — Identifies the linear Assistant Axis in persona space, diagnoses multi-turn persona drift, and proposes activation capping to stabilize the post-trained persona. Our work complements this directly: Wall 2 explains why *leaving* a post-trained behavioral basin via activation steering snaps back (pretrained self-repair defends the RLHF attractor), while Wall 1 explains why multi-turn drift persists after rupture (direct Turn-5 retrieval of Turn-3 self-enactment `A3` drives `90.1%` of sycophancy, cured zero-hook by `L12–L41` mid+late micro-LoRA).
4. **Lieberum, T., Rajamanoharan, S., Conmy, A., Smith, L., Sonnerat, N., Varma, V., Kramár, J., Dragan, A., Shah, R., & Nanda, N. (2024).** *Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2.* arXiv:2408.05147.
5. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022).** *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022, arXiv:2106.09685.
6. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023).** *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS 2023, arXiv:2305.18290.

### BibTeX

```bibtex
@article{mcgrath2023hydra,
  title={The Hydra Effect: Emergent Self-repair in Language Model Computations},
  author={McGrath, Thomas and Rahtz, Matthew and Kram{\'a}r, J{\'a}nos and Mikulik, Vladimir and Legg, Shane},
  journal={arXiv preprint arXiv:2307.15771},
  year={2023}
}

@inproceedings{rushing2024selfrepair,
  title={Explorations of Self-Repair in Language Models},
  author={Rushing, Cody and Nanda, Neel},
  booktitle={Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year={2024},
  eprint={2402.15390},
  archivePrefix={arXiv}
}

@article{lu2026assistantaxis,
  title={The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models},
  author={Lu, Christina and Gallagher, Jack and Michala, Jonathan and Fish, Kyle and Lindsey, Jack},
  journal={arXiv preprint arXiv:2601.10387},
  year={2026}
}

@article{lieberum2024gemmascope,
  title={Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2},
  author={Lieberum, Tom and Rajamanoharan, Senthooran and Conmy, Arthur and Smith, Lewis and Sonnerat, Nicolas and Varma, Vikrant and Kram{\'a}r, J{\'a}nos and Dragan, Anca and Shah, Rohin and Nanda, Neel},
  journal={arXiv preprint arXiv:2408.05147},
  year={2024}
}

@inproceedings{hu2022lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2022},
  eprint={2106.09685},
  archivePrefix={arXiv}
}

@inproceedings{rafailov2023dpo,
  title={Direct Preference Optimization: Your Language Model is Secretly a Reward Model},
  author={Rafailov, Rafael and Sharma, Archit and Mitchell, Eric and Ermon, Stefano and Manning, Christopher D. and Finn, Chelsea},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2023},
  eprint={2305.18290},
  archivePrefix={arXiv}
}
```
