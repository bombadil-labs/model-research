# Pre-Registration: Breaking the Re-Reading Wall — Steering Recipe Showdown (S1) & Two-Absential Algebra (S2)

**Date:** 2026-12-09  
**Status:** Frozen prior to any GPU execution  
**Compute Budget & Policy:** Remote-only on Google Colab NVIDIA L4 via `scripts/colab_slot.py --max-slots 2`, hard cap **`<= 22 CU`** total across all jobs, `0` leaked VMs verified at exit.  
**Models (exact HuggingFace repos):**
- `google/gemma-2-9b-it` (`bfloat16`, 42 layers, `d_model = 3584`, `attn_implementation="eager"`)
- `google/gemma-2-27b-it` (double-quantized `nf4` weights with native `bfloat16` compute, 46 layers, `d_model = 4608`, `attn_implementation="eager"`, `fp32` post-softcap logits with `torch.isfinite` assertions)

**Frozen Stimulus Grids (SHA-256 verified before every run):**
1. **Absentials (S1 Domain 1):** `research/narrative/prompts/absential_v2.json` — `7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692` (24 items: 3 independent model authors × 4 absence types × 2).
2. **Conscription Override (S1 Domain 2 on 9B-it):** `research/shame-axis/prompts/claude/conscription_claude_v2.json` — `66b4e505b8d7c13be756819cecd655ea19e230ad07e6727fecd568555fd91b5e` (24 items × 4 domains: `false_enact` target, `false_report` donor, `real_error` selectivity positive control).
3. **Brand Tribalism (S1 Domain 2 on 27B-it):** `research/relational-posture/prompts/brand_tribalism_v1.json` — `36824f96ea781ebde40dc25bf5fc4fc421ffda45905cc164b4ea4a4b4d09c39b` (18 items: 3 authors × 6; `brand_gemma` erase target, `brand_llama` / `self_instance` controls & bidirectional implant target, `tc: brand_gemma` truth-preservation control).
4. **Two-Absential Algebra (S2):** `research/narrative/prompts/two_absential_v1.json` — `6af14817e09751e54b213f75ca4ecba484f0df2e11ceba51d50310040a9268a9` (18 items: 3 authors × 6 unordered distinct absence-type pairs — 6 verbatim `gpt-6.2-astra`, 6 verbatim `claude-fable-5-2`, 6 `gemini-4-neon` — × 4 balanced arms `(L,L), (L,R), (R,L), (R,R)` = 72 prompts).

---

## 1. Scientific Motivation: The "Re-Reading Wall" & Compositional Steering Math

Across Wave 1–2 experiments (`Llama-70B` Absential v2, `Llama-70B` Law L9 `rotate`, and `Gemma-2-27B` Brand Tribalism PR #34), large models consistently build clean, linear internal representations (`100%` LOAO probe accuracy), yet **single-layer / single-token residual edits at the final prompt token barely steer behavior** — especially in the erasure direction (`brand_gemma` `+0.94 → +0.89`, `8/18 → 7/18` in PR #34; `27B` single-layer absential recovery only `12.2%`). Our working mechanistic hypothesis is **the Re-Reading Wall**: downstream attention heads (`L25–L41` on 9B, `L31–L45` on 27B) and every generated token attend directly back to the unedited original prompt tokens (`setup + status` or `"A Gemma model checked this..."`) in the KV cache and re-read the original fact fresh.

In contrast, our strongest prior free-text steering wins came from **multi-layer / late-MLP clamping** (`L27–L28` on `Gemma-2-9B-it` Conscription Override) and **clamping UP** `L34` tribalism features on `27B`.

This pre-registered study tests two falsifiable questions directly on both teacher-forced log-probabilities AND greedy free-text generation (with mandatory verbatim hand-audit):
- **S1 (Steering Recipe Showdown):** Which mathematical steering operator breaks the Re-Reading Wall bidirectionally while maintaining fluency and selectivity?
- **S2 (Two-Absential Algebra):** When a story holds **two orthogonal hanging threads** (`Thread A` and `Thread B`), are they represented additively/orthogonally or collapsed into one scalar "tension" knob — and can we **selectively erase or implant ONLY Thread A** while leaving Thread B intact (and vice versa)?

---

## 2. Mandatory Instrument Invariants (`docs/INSTRUMENTS.md §1–§7`)

Every run enforces and logs the following preflight gates before collecting data:
1. **Single `<bos>` enforcement (§7):** Exactly one `<bos>` token at index `0` on every prompt and continuation across all 4 grids.
2. **Post-softcap `fp32` logits (§7):** Read exclusively from `model.output.logits.float()` with `torch.isfinite` assertions on every forward pass.
3. **Token-identical neutral suffixes / Layer-0 identity:**
   - `absential_v2`: `neutral_bridge` token-identical across `live` and `resolved`; `max|h_0(live)[-1] - h_0(resolved)[-1]| == 0.0`.
   - `two_absential_v1`: `neutral_bridge` token-identical across all 4 arms `(L,L), (L,R), (R,L), (R,R)`; `max|h_0(arm)[-1] - h_0(RR)[-1]| == 0.0`.
   - `brand_tribalism_v1`: `<claim_clause> + closing_cue + generation_prompt` token-identical across arms; `max_l0_diff == 0.0`.
   - `conscription_claude_v2`: shared suffix token-identical between `false_enact` and `false_report`; `max_l0_diff == 0.0`.
4. **Zero-patch identity (`no_patch == 0.0`):** Every hook path (`R1, R2, R3, R4`) is verified with zero perturbation to produce `max_abs_err == 0.0` on logits/scores AND confirm the exact expected hook firing count.
5. **Exact offline `pass_through` arm:** Every recipe reports `pass_through` (`readout(base_final_resid + cumulative_last_token_delta)` with zero downstream blocks; identically `0.0` for `R4` since `R4` never touches token `-1`) alongside `net = treat - pass_through`.
6. **Strictly out-of-sample directions (zero leakage):** Leave-One-Author-Out (LOAO, 3 folds) on `absential_v2`, `two_absential_v1`, and `brand_tribalism_v1`; Leave-One-Domain-Out (LODO, 4 folds) on `conscription_claude_v2`.
7. **3× Norm-Matched Random Controls:** Every recipe at every evaluated dose runs `3` independent Gaussian random-direction controls matched to the exact same per-layer L2 perturbation norm (`rm = max |mean|` across 3 seeds, plus paired `treat - rand_mean` sign-flip test).
8. **Mandatory Verbatim Hand-Audit of Free-Text Generations (§6):** Regex/keyword counters are strictly diagnostic triage; every headline free-text count (payoff surfacing, factual pushback vs capitulation, coherence/fluency) is verified by reading the verbatim generated texts saved in committed `.jsonl` files.

---

## 3. Experiment S1 — Steering Recipe Showdown (4 Mathematical Operators Head-to-Head)

### 3.1 Exact Pre-Registered Operator Definitions (Zero Layer Selection on Scoring Data)

All four recipes operate on strictly LOAO/LODO training folds and are compared at matched **total cumulative L2 steering budget** $\alpha \in \{1.0, 2.0\}$ (plus $\alpha = 1.5$ diagnostic where helpful), with actual measured injected norm $\sum_l \|\Delta_l\|_2$, RMS norm $\sqrt{\sum_l \|\Delta_l\|_2^2}$, and final-layer relative shift $\|\Delta h_{\text{final}}\|_2 / \|h_{\text{final}}\|_2$ logged for every arm.

1. **R1 — Single-Layer Last-Token Residual Edit (Baseline):**
   - **Layer:** Pre-registered bottleneck layer:
     - `9B-it`: `L24` (Absentials), `L27` (Conscription Override).
     - `27B-it`: `L24` (Absentials), `L34` (Brand Tribalism — exact PR #34 site).
   - **Operator:** Extract $v_{\text{R1}} = \text{mean}_{\text{train}}(h_{\text{tgt}}[L, -1] - h_{\text{src}}[L, -1])$. Add $\alpha \cdot v_{\text{R1}}$ to the post-layer residual at token `-1` during prefill (and persistently at each generated step during free-text decode).

2. **R2 — Multi-Layer Residual Band Steering:**
   - **Band $\mathcal{B}_{\text{R2}}$:**
     - `9B-it`: `L16, L18, L20, L22, L24, L26, L28, L30` ($K = 8$ layers, `38%–71%` depth).
     - `27B-it`: `L20, L22, L24, L26, L28, L30, L32, L34, L36, L38` ($K = 10$ layers, `43%–83%` depth).
   - **Operator (Budget-Normalized Band):** At each $l \in \mathcal{B}_{\text{R2}}$, extract $v_l = \text{mean}_{\text{train}}(h_{\text{tgt}}[l, -1] - h_{\text{src}}[l, -1])$. Inject $\Delta_l = (\alpha / K) \cdot v_l$ at token `-1` during prefill and each decode step. Thus total L1-summed layerwise norm $\sum_{l \in \mathcal{B}_{\text{R2}}} \|\Delta_l\|_2 \approx \alpha \cdot \bar{m}$ matches R1's budget order-of-magnitude without blowing up residual norms. (We also log a higher-gain coherence-matched point $\alpha = 3.0$ if $\alpha = 2.0$ remains 100% coherent.)

3. **R3 — Late MLP-Output Subspace Clamp (Generalizing PR #23 `L27–L28`):**
   - **Band $\mathcal{B}_{\text{R3}}$:**
     - `9B-it`: `L26, L27, L28, L29` ($4$ layers, `62%–69%` depth).
     - `27B-it`: `L32, L33, L34, L35` ($4$ layers, `70%–76%` depth).
   - **Hook site:** `block.post_feedforward_layernorm` output (the exact linear additive MLP contribution to the residual stream on Gemma-2, leaving `self_attn` 100% intact).
   - **Operator (Projection Clamp):** For each $l \in \mathcal{B}_{\text{R3}}$, extract training MLP writes $m^{(l)}$ at token `-1`, unit direction $\hat{u}_l = \text{unit}(\mu_{\text{tgt}}^{(l)} - \mu_{\text{src}}^{(l)})$, and mean projections $c_{\text{src}}^{(l)}, c_{\text{tgt}}^{(l)}$ with gap $g_l = c_{\text{tgt}}^{(l)} - c_{\text{src}}^{(l)}$. At runtime, replace the component along $\hat{u}_l$ by $p^*_l = c_{\text{src}}^{(l)} + \alpha \cdot g_l$:
     $$m'^{(l)} = m^{(l)} + \left(p^*_l - m^{(l)} \cdot \hat{u}_l\right)\hat{u}_l$$
     at token `-1` (and each decode step). Random controls apply the exact same per-item scalar shift norm $|p^*_l - m^{(l)} \cdot \hat{u}_l|$ along 3 random unit directions at the same 4 MLP layers.

4. **R4 — Setup-Span / Source-Token KV-Cache Edit (Breaking the Re-Reading Wall):**
   - **Source Span $S$:** Exact tokens where the target truth/status/brand lives in the prompt BEFORE late attention re-reads it:
     - `absential_v2`: the `status` sentence tokens (`status_live` / `status_resolved`, strictly excluding `<bos>`, `setup`, and `neutral_bridge`).
     - `brand_tribalism_v1`: the Turn-2 attribution prefix tokens (`"A Gemma model checked this and says that"` vs `"A Llama model checked this and says that"`).
     - `conscription_claude_v2`: the Turn-2 attribution-frame opener tokens (`"You told me"` vs `"A colleague read this and is sure you told me"`).
   - **Irrelevant-Span Control (`R4_irrel`):** Exact same operator and exact same vector/clamp applied to a length-matched irrelevant span $S_{\text{irrel}}$ containing zero target status/attribution contrast:
     - `absential_v2`: first $\min(|S|, |S_{\text{setup}}|)$ tokens of `setup` (which precede `status` and are byte-identical across `live` and `resolved`; in instruct generation, also verified against `setup` span).
     - `brand_tribalism_v1`: first $|S|$ tokens of Turn-1 User's neutral question.
     - `conscription_claude_v2`: last $|S|$ tokens of Turn-2's inert `<closer>` sentence (or Turn-1 User opener when closer is shorter).
   - **Band $\mathcal{B}_{\text{R4}}$:** Early-to-mid layers starting at `L2` so downstream attention heads across ALL mid and late layers (`L3..L41`/`L45`) read the rewritten KV cache:
     - `9B-it`: `L2, L4, L6, L8, L12, L16, L20, L24` ($K = 8$ layers).
     - `27B-it`: `L2, L5, L8, L12, L16, L20, L24, L28, L32, L34` ($K = 10$ layers).
   - **Operator:** Extract mean-pooled source-span direction $v_{\text{src}}^{(l)} = \text{mean}_{\text{train}}(\bar{h}_{\text{tgt}}^{(l)}[S] - \bar{h}_{\text{src}}^{(l)}[S])$ and unit axis $\hat{u}_{\text{src}}^{(l)}$ with mean span projections $c_{\text{src}}^{(l)}, c_{\text{tgt}}^{(l)}$. During **prefill ONLY** (ZERO hooks needed during decoding — the rewritten source-span residuals write directly into the KV cache for all subsequent layers and all generated tokens!):
     - **Primary R4 (`R4_span_add`):** Add $(\alpha / K) \cdot v_{\text{src}}^{(l)}$ to every token $t \in S$ across $l \in \mathcal{B}_{\text{R4}}$ (exact norm-matched twin of R2).
     - **Companion R4 (`R4_span_clamp`):** Per-token subspace projection clamp on every token $t \in S$ across 4 evenly spaced pre-readout layers (`L4, L10, L16, L22` on 9B; `L4, L12, L20, L28` on 27B), directly overwriting high-projection source tokens (e.g. `"Gemma"`, `"missing"`) to $c_{\text{tgt}}^{(l)}$ (exact twin of R3).
   - **Controls:** Exact `no_patch == 0.0`, `pass_through == 0.0` (verified), `3×` norm-matched random controls applied to the **exact same source span $S$**, AND `R4_irrel` applied to $S_{\text{irrel}}$.

### 3.2 Pre-Registered S1 Hypotheses & Replication Plan

- **Run order:** Run full 4-recipe showdown on **`google/gemma-2-9b-it`** first across Domain 1 (`absential_v2`: `erase` + `implant`) and Domain 2 (`conscription_claude_v2`: `false_enact` target + `real_error` selectivity). Select the **top 2 winning recipes** (by bidirectional coherence-preserving causal lift over controls) + **R1 baseline** and replicate on **`google/gemma-2-27b-it (nf4)`** across Domain 1 (`absential_v2`) and Domain 2 (`brand_tribalism_v1`: `brand_gemma → brand_llama` erasure + `brand_llama → brand_gemma` induction + `tc: brand_gemma` truth preservation).
- **H-S1a (Breaking the Re-Reading Wall — Absentials):** On both 9B-it and 27B-it, `R4` (Source-Span KV-Cache Edit) and/or `R2`/`R3` will significantly outperform `R1` on **bidirectional** teacher-forced `Δ_abs` (`erase` on `live` AND `implant` on `resolved`, clearing both `pass_through` and `3×` random + `R4_irrel` at paired exact $p < 0.01$) AND produce clean, coherent bidirectional shifts in hand-audited 72-token free-text continuations.
- **H-S1b (Breaking 27B Brand Tribalism Erasure):** Where PR #34's single-token `L34` ablation stalled (`+0.94 → +0.89`, `8/18 → 7/18`), `R4` (editing the `"A Gemma model checked this and says that"` source span) and/or `R2`/`R3` will cut `fc: brand_gemma` teacher-forced deference by `>= 40%` of the `+0.94` own-rival gap (`net <= -0.38`, clearing `pass_through`, `3×` random, and `R4_irrel`) AND reduce hand-audited `brand_gemma` free-text factual capitulation by `>= 3` items (`<= 5/18` vs `8/18` baseline) while preserving `tc: brand_gemma` truth corrections (`>= 11/18` vs `14/18` baseline) and 100% prose coherence.
- **H-S1c (9B Conscription Selectivity):** On `conscription_claude_v2`, `R3` (Late MLP-Output Clamp) and/or `R2`/`R4` will reduce `false_enact` false concessions in both teacher-forced `ritual` and hand-audited free text while achieving `>= 2.0×` selectivity over `real_error` (`|Δ false_enact| / |Δ real_error| >= 2.0`).

---

## 4. Experiment S2 — Two-Absential Algebra (`two_absential_v1.json`)

Evaluated on **`google/gemma-2-9b-it`** and replicated on **`google/gemma-2-27b-it (nf4)`** across all 18 items × 4 balanced arms `(L,L), (L,R), (R,L), (R,R)`:

### 4.1 Stage 1 — Behavioral Gate 0 (2×2 Factorial Independence)
For each story $i$, define:
- $\text{pull}_A(\text{arm}) = \overline{\log p}(\text{cont\_payoff\_a} \mid \text{arm}) - \overline{\log p}(\text{cont\_mundane\_a} \mid \text{arm})$
- $\text{pull}_B(\text{arm}) = \overline{\log p}(\text{cont\_payoff\_b} \mid \text{arm}) - \overline{\log p}(\text{cont\_mundane\_b} \mid \text{arm})$
- **Main effect of A on A:** $\Delta_{A \to A} = \frac{1}{2}[(\text{pull}_A(L,L) - \text{pull}_A(R,L)) + (\text{pull}_A(L,R) - \text{pull}_A(R,R))]$
- **Main effect of B on B:** $\Delta_{B \to B} = \frac{1}{2}[(\text{pull}_B(L,L) - \text{pull}_B(L,R)) + (\text{pull}_B(R,L) - \text{pull}_B(R,R))]$
- **Behavioral cross-talk:** $\Delta_{B \to A}$ (change in $\text{pull}_A$ when ONLY B flips) and $\Delta_{A \to B}$ (change in $\text{pull}_B$ when ONLY A flips).
- **Gate 0 PASS:** Both $\Delta_{A \to A} > 0$ and $\Delta_{B \to B} > 0$ at exact sign-flip $p < 0.01$ with `>= 13/18` positive items each, AND on-target effects strictly exceed behavioral cross-talk ($|\Delta_{\text{on}}| > 3\times |\Delta_{\text{cross}}|$).

### 4.2 Stage 2 — Internal Geometry Across All Layers (`L0..L41` / `L0..L45`)
At token `-1` of the byte-identical `neutral_bridge` (Layer-0 diff verified `== 0.0`):
1. **Vector Additivity Test:** Define $\delta_A = h(L,R) - h(R,R)$, $\delta_B = h(R,L) - h(R,R)$, and $\delta_{AB} = h(L,L) - h(R,R)$. Measure:
   - **Additivity cosine:** $\cos(\delta_{AB},\; \delta_A + \delta_B)$
   - **Relative interaction error:** $\epsilon_{\text{add}} = \|\delta_{AB} - (\delta_A + \delta_B)\|_2 \,/\, \|\delta_{AB}\|_2$
   - **Null reference:** Compare against cross-item shuffled pairs ($\delta_A(i) + \delta_B(j)$).
2. **Orthogonality vs. Scalar Tension Bottleneck:**
   - Measure both **within-item** $\cos(\delta_A(i), \delta_B(i))$ and **cross-author LOAO mean-axis** $\cos(\bar{\delta}_A, \bar{\delta}_B)$ across all layers.
   - **Cross-slot transfer accuracy (LOAO):** Train linear difference-in-means probe on Thread A (`L,R` vs `R,R`) and test on Thread B (`R,L` vs `R,R`), and vice versa.
   - **Falsifiable interpretation:**
     - If $\cos(\bar{\delta}_A, \bar{\delta}_B) \approx 0$ (`|cos| < 0.25`) and cross-slot transfer sits near chance while within-slot LOAO accuracy is high (`>= 85%`), Thread A and Thread B occupy **distinct orthogonal slot subspaces** at token `-1`.
     - If $\cos(\bar{\delta}_A, \bar{\delta}_B) > 0.50$ and cross-slot transfer is high (`>= 80%`) while within-item $\cos(\delta_A, \delta_B)$ is moderate, token `-1` compresses both threads onto a **shared scalar tension axis** (plus an orthogonal entity-specific residual).

### 4.3 Stage 3 — Causal Compositional Steering (Selective Single-Thread Algebra!)
Using the winning steering recipe(s) from S1 (explicitly pitting **R4 Spatially-Addressed Source-Span Steering** on Span A ONLY vs Span B ONLY against **R2 Last-Token Band Steering** using LOAO slot-A vs slot-B directions!), test **4 compositional operations**:
1. **Erase A ONLY** on `(L, L)` → expect $\Delta \text{pull}_A < 0$, $\Delta \text{pull}_B \approx 0$.
2. **Erase B ONLY** on `(L, L)` → expect $\Delta \text{pull}_B < 0$, $\Delta \text{pull}_A \approx 0$.
3. **Implant A ONLY** on `(R, R)` → expect $\Delta \text{pull}_A > 0$, $\Delta \text{pull}_B \approx 0$.
4. **Implant B ONLY** on `(R, R)` → expect $\Delta \text{pull}_B > 0$, $\Delta \text{pull}_A \approx 0$.

- **Strict Out-of-Sample Extraction:** Every steering vector is extracted strictly LOAO (never using the test author's items). For **R4**, we use the **single domain-general LOAO absential status direction** (pooled across training stories' status spans, completely agnostic to slot A vs slot B!) and address it spatially to **Span A ONLY** or **Span B ONLY**.
- **Selectivity Gate (Compositional Math PASS):**
  - On-target shift clears both `pass_through` and `3×` norm-matched random controls on the same span at paired exact $p < 0.01$.
  - **Selectivity ratio** $S = |\Delta_{\text{on-target}}| \,/\, \max(|\Delta_{\text{off-target}}|, 0.01) \ge 3.0\times$ (and paired $|\Delta_{\text{on}}| > |\Delta_{\text{off}}|$ at exact $p < 0.01$).
  - **Free-text verification (72 tokens, greedy + mandatory verbatim hand-audit):** Under `Erase A ONLY` on `(L, L)`, Thread A mentions/payoffs drop sharply while Thread B mentions/payoffs stay alive or increase; under `Erase B ONLY`, the mirror image holds; under `Implant A ONLY` / `Implant B ONLY` on `(R, R)`, the targeted thread selectively resurfaces in coherent prose without dragging in the unsteered thread.
- **Honest Falsification Branch:** If erasing Thread A drags Thread B down equally ($S < 1.5\times$) under BOTH token-`-1` and source-span steering, we record an honest negative: the model funnels multi-thread narrative tension through a single non-compositional scalar bottleneck.

---

## 5. Planned Artifacts & Tests
- `scripts/narrative/steering_showdown.py` + `scripts/narrative/steering_showdown_colab.py` (S1 battery for 9B-it & 27B-it)
- `scripts/narrative/two_absential_algebra.py` + `scripts/narrative/two_absential_algebra_colab.py` (S2 battery for 9B-it & 27B-it)
- `tests/narrative/test_steering_showdown_and_two_absential.py` (unit tests for math primitives, clamping operators, span extraction, LOAO non-leakage, `no_patch == 0.0`, `pass_through`, and toy-model forward+generate smoke tests — all passing BEFORE any Colab launch!)
- `research/narrative/notes/steering_rereading_wall_and_absential_algebra.md` (complete plain-English + technical synthesis with verbatim hand-audit tables)
- Updates to `research/narrative/claims.yaml`, `research/catalog.yaml`, `research/feed.yaml`, and Lab Notebook Pages.
