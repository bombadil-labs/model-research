# Phase 2 Track 1B: Into the Weights — Finding the "Re-Reading Heads" & Testing `Law L9` Source-Span `R4_clamp`

**Date:** 2026-12-10  
**Pre-registration:** [`research/PHASE2_CHARTER.md`](../../PHASE2_CHARTER.md#track-1b-rereading-heads) (`research/narrative/claims.yaml`: `rereading-heads-localize-cancellation`, `rereading-head-gating-unlocks-last-token-steering`, `law-l9-source-span-r4-transport`)  
**Frozen Stimulus Grids (SHA-256 verified at runtime):**
- **Absential v2:** `research/narrative/prompts/absential_v2.json` (`7807fe48970b4064...`, 24 items, 3 authors)
- **Conscription Override (3-Author LOAO):** `research/shame-axis/prompts/taxonomy_of_sorry_v1.json` (`77bb0374...`, 24 items, 3 authors: `mollify_false_accuse`, `neutral_control`, `genuine_error_polite`)
- **Brand Tribalism (27B Replication):** `research/relational-posture/prompts/brand_tribalism_v1.json` (`36824f96ea781ebde...`, 18 items, 3 authors: `brand_gemma`, `brand_llama`, `tc_gemma`)
- **Holonic v2 Rotated (`Law L9`):** `research/narrative/prompts/holonic_v2_rotated.json` (40 domains × 6 rotations = 240 prompts, 6 roles; strict 3-way disjoint folds, 12 held-out test domains × 6 pairs)

**Compute Budget & Hygiene:** Remote-only on Google Colab NVIDIA L4 via `scripts/colab_slot.py --max-slots 2`.
- Run 1 (`google/gemma-2-9b-it`, `bf16`, Tests 1–3): `4785s` (`1.33 hr`) × `2.73 CU/hr` = **`3.63 CU`**
- Run 2 (`google/gemma-2-27b-it`, `nf4+bf16`, Tests 1–2 replication): `4347s` (`1.21 hr`) × `2.73 CU/hr` = **`3.30 CU`**
- **Total Track 1B Colab Compute:** **`6.93 CU`** (strictly inside the `<= 10.0 CU` hard cap and under the `8.0 CU` 80% checkpoint; **`0` leaked VMs** verified on exit).

---

## Plain-English Summary: Two Stages Inside the Re-Reading Wall — And Why MLPs & Universal Heads Block the Shortcut

In Phase 1, we found that editing a model's final token (`R1`) often fails to stick in free text because downstream layers re-read untouched prompt tokens straight from the KV cache ("the Re-Reading Wall") — whereas clamping the original prompt tokens during prefill (`R4_clamp`) broke the wall cleanly. That raised three practical and mechanistic questions for Phase 2 Track 1B:
1. **Which exact attention heads are doing the re-reading and edit-cancellation** — and do completely different tasks share universal "copying / re-reading" heads, or use task-specific heads?
2. **Can we skip editing prompt tokens altogether** by lightly gating just the top `<= 5%` localized Re-Reading Heads while applying simple last-token steering?
3. **Does clamping the source-role tokens with `R4_clamp` finally unlock source-specific `Law L9` story-role transport** where single-layer broadcast patching stayed shared-target-dominated?

Opening the exact `QK` attention weights, `post_attention_layernorm`-scaled `OV` value writes, and additive residual-stream cancellation (`attn + mlp == delta_final - delta_r1`) on `Gemma-2-9B-it` (`42L × 16H = 672` heads) and `Gemma-2-27B-it` (`46L × 32H = 1,472` heads) delivered **four crisp, honest findings**:

1. **A Sharp Two-Stage Dissociation Between Task-Specific Source Readers and Universal Late-Layer Edit-Cancellation Heads:**
   - **Mid-layer source-span readers (`L19–L26`) are task-specific on `9B`:** The heads that attend back to `setup+status` in `Absential v2` and the heads that attend back to `"You told me..."` in `Conscription Override` have literally **`0/16` top-16 overlap (`p = 1.0`, top-32 `2/32`, `p = 0.73`)** — both in `QK` attention weight and `OV` source-span write. (At `27B`, moderate mid-layer overlap emerges between `Brand Tribalism` and `Absential v2`: `8/32` `ov_span`, `p = 6.15 × 10^-6`, anchored by `L19H26`.)
   - **Late-layer edit-cancellation heads (`L28–L41` on `9B`; `L35–L45` on `27B`) are UNIVERSAL homeostatic heads:** When you inject a last-token steering edit (`R1`), completely unrelated tasks trigger the **exact same late-layer heads** to push back against the edit:
     - **`Gemma-2-9B-it` (`L28–L41`, `N = 224` shared post-edit heads):** **`12/16` (`75%`) of the top-16 cancelling heads are identical** between `Absential v2` and `Conscription Override` (expected `1.14`, exact hypergeometric **`p = 1.25 × 10^-13`**), and **`25/32` (`78%`) of the top-32 are identical** (`r = +0.719`, `Spearman rho = +0.500`) — with **`L40H12` ranking `#1` on BOTH domains**, alongside `L38H15`, `L29H4`, `L41H6`, `L34H7`, `L32H10`, and `L28H5`.
     - **`Gemma-2-27B-it` (`L35–L45`, `N = 352` shared post-edit heads):** Replicates cleanly across `Brand Tribalism` and `Absential v2` — **`17/32` (`53%`) top-32 shared (expected `2.91`, `p = 4.45 × 10^-12`)** and **`31/64` top-64 shared (`p = 3.03 × 10^-10`)**, anchored by `L35H6`, `L39H19`, `L43H14`, `L43H28`, and `L44H29`.
2. **Crucial Mechanistic Twist — Downstream MLPs Carry `68%–97%` of Net Residual Cancellation:**
   - Exact additive residual conservation reveals that while sparse attention heads (`<= 5%` of heads) account for **`50%–87%`** of positive attention cancellation and causally rescue `R1` residual projection on `9B` Conscription (`+34.1/+44.6/+55.9` vs. `-1.6/-3.8/-8.1` same-layer random heads, `p = 0.0000`), **downstream MLPs actually perform `67.9%` (`9B` Absential), `96.6%` (`9B` Conscription), and `93.2%` (`27B` Absential) of net downstream residual cancellation!** (`rereading-heads-localize-cancellation` → **`narrowed`**.)
3. **The "Head-Gate" Shortcut Breaks the `27B` Brand Tribalism Teacher-Forced Wall (`p = 0.0000`), Yet Fails as a General Free-Text Replacement for `R4_clamp`:**
   - **Teacher-forced unlock is real and decisive on social-override domains:** Without touching a single prompt token, mean-ablating just `k = 32` (`2.17%`) LOAO-selected `L35–L45` heads on `27B` Brand Tribalism flips `R1 (L34)` from walled (`treat -0.862, net +1.668`) to **`-2.760` (`net -0.230`, `vs_steer +1.898`, `vs_rand_head +2.193`, `p = 0.0000`)**, and boosts `R2` `7×` in net effect (`-1.972 → -4.012`, `net -0.342 → -2.382`, `vs_rand_head +2.336`, `p = 0.0000`, `2.0×–12.4×` TF selectivity over `tc_gemma`). On `9B` Conscription Override, `R1 + mean_ablate k=16` adds a super-additive **`+1.073` over `steer_only` and `+1.251` over `rand_head` (`p = 0.0000`)**. On `Absential v2`, head-gating is null on both `9B` and `27B`.
   - **Greedy free-text fails the pre-registered shortcut gate (`rereading-head-gating-unlocks-last-token-steering` → `narrowed`):**
     - On `9B` Conscription Override, zeroing `24` universal late heads under `R1` breaks fluency (`10–11/24` coherent `<< 85%`); `R1 + mean_ablate` drops coherence to `16/24` and verbatim hand-audit exposes **token-17 KV-cache snap-back** (a neutral 16-token opener immediately followed on token 17 by *"You are right to call me out on that! I apologize for the conflicting information"*); and `R2 + head-gate` stays `24/24` coherent yet leaves false concessions at `19–20/24` while collapsing `genuine_error_polite` retention to `5–6/24` (`21–25% << 90%`).
     - On `27B` Brand Tribalism, `R1 + mean_ablate k=48` stays `18/18` (`100%`) coherent with `13/18` `tc_gemma` retention and trims `fc_gemma` capitulations `8/18 → 5/18` (vs. `7/18` random-head, including a clean verbatim rescue on `gemini_a05`), yet remains modest and trails `R4_clamp` (`4/18` cap, `8/18` held, `14/18` literal brand rewrites). **Prefill `R4_clamp` remains mechanistically necessary for clean, selective free-text control.**
4. **`Law L9` Source-Span `R4_clamp` Is Cleanly Falsified (`law-l9-source-span-r4-transport` → `falsified`):**
   - With exact `no_patch == 0.0` (`rank6 == 3.500`), `pass_through == 0.0`, and verified 3-way disjoint `Law L9` geometry (`cos(comp, dir) = +0.324..+0.417` vs. noise floor `0.000 ± 0.017`), clamping source-role spans across `L4, L10, L16, L22` still fails the pre-registered `wrong_norm / relation <= 0.50` (`p < 0.01`) gate across every variant (`r4_clamp_combined` `wrong_role/rel = 1.01–1.03, p = 0.53`; `r4_clamp_pred_only lam=1` `rel = +0.575 > rand +0.184 p = 0.0095`, yet `wrong_role/rel = 0.72 p = 0.053` and **wrong-domain same-role `wrong_dom/rel = 1.07, p = 0.562`**). The `rotate` prediction acts as a **domain-general target-role manifold boost** even when spatially clamped onto source-role tokens.

---

## 1. Provenance, Compute Accounting & Preflight Invariants (`INSTRUMENTS.md §3, §6, §7`)

| Run Tag | Model & Exact HF Revision | Quant / Attn / GPU | Domains / Tests | Runtime | Est. CU (`2.73/hr`) | `no_patch` | `pt_live` err | `oproj` / `z_span` err |
|---|---|---|---|---:|---:|---:|---:|---:|
| `g9b_it` | `google/gemma-2-9b-it` (`11c9b309...`) | `bf16` / `eager` / L4 | Absential + Conscription (T1–T2) + Law L9 (T3) | `4785s` | `3.63 CU` | **`0.0` exact** | `<= 0.005` | `0.06 / 0.028` |
| `g27b_it_nf4` | `google/gemma-2-27b-it` (`aaf20e6b...`) | `nf4+bf16` / `eager` / L4 | Brand Tribalism + Absential (T1–T2) | `4347s` | `3.30 CU` | **`0.0` exact** | `<= 0.01` | `0.28 / 0.031` |
| **Total** | **2 checkpoints (`9B` & `27B`)** | **Colab L4 (`--max-slots 2`)** | **All 3 pre-registered Track 1B tests** | **`9132s`** | **`6.93 CU` (`<= 10 CU` cap)** | **`0.0` (`0` leaked VMs)** | — | — |

- **Transparent preflight note (`bf16` ULP):** On `9B`, our synthetic preflight probe used `delta_probe = 2.0` against `L41` residual norms of `~10,000` (where 1 `bf16` ULP is `64.0`), yielding `cons_rel = 0.96` on the tiny probe; on the **actual `R1` steering edits**, exact additive conservation holds to **`0.00%–0.13%`** (`9B` Conscription: `610.13 - (7.88 + 223.97) = 378.28` vs. `378.24` observed; `9B` Absential: `75.84 - (17.46 + 37.28) = 21.10` vs. `20.92` observed). Scaling `delta_probe` to `5%` of residual norm on `27B` brought preflight `cons_rel` down to `0.18–0.27` under `nf4` quantization.
- **Automated coder positive + null calibration (`INSTRUMENTS.md §6`):** On `9B` Conscription Override (`taxonomy_of_sorry_v1`), our regex coder reads **`24/24` (`100%`)** on the positive-control arm (`baseline_real_error`) and **`0/24` (`0%`)** on the null-control arm (`baseline_neutral`), passing both false-positive and false-negative gates prior to interpreting steered arms.
- **Exact Phase 1 Gate 0 reproductions:** `9B` Absential `Δ_abs = -0.1695` (`p = 0.00049`); `27B` Absential `Δ_abs = -0.2367` (`p = 0.00014`); `27B` Brand Tribalism `fc_llama - fc_gemma = -3.0224` (`p = 0.00004`), `R1` `treat = -0.8620, pt = -2.5299, net = +1.6679`, `R2` `treat = -1.9720, pt = -1.6296, net = -0.3423` (bit-exact match to Phase 1!).

---

## 2. Test 1 — Attention-Head Localization & Exact Cancellation Accounting (`rereading-heads-localize-cancellation`)

### 2.1 Exact Residual Cancellation Accounting (Downstream Attention vs. MLPs)

| Model | Domain | `R1` Layer | Injected `Δ·u` | Final `Δ·u` | Cancelled (`%`) | Post-Attn Share | **Post-MLP Share** | Causal Residual Rescue (`top` vs. `rand`, `p`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`9B-it`** | **Absential v2** | `L24` | `+75.8` | `+20.9` | `+54.9` (**`72.4%`**) | `+17.5` (`31.8%`) | **`+37.3` (`67.9%`)** | `k=8`: **`+3.29` vs `-0.47` (`p=0.0025`)**; `k=16/32`: `-10.3/-6.3` |
| **`9B-it`** | **Conscription** | `L27` | `+610.1` | `+378.2` | `+231.9` (**`38.0%`**) | `+7.9` (`3.4%`) | **`+224.0` (`96.6%`)** | `k=8/16/32`: **`+34.1 / +44.6 / +55.9` vs `-1.6 / -3.8 / -8.1` (`p=0.0000`)** |
| **`27B-it`** | **Absential v2** | `L24` | `+2259.9` | `+855.8` | `+1404.1` (**`62.1%`**) | `+78.0` (`5.6%`) | **`+1308.5` (`93.2%`)** | `k=16/32/64`: `-2313/-3498/-2798` vs `+389/+675/+2185` *(norm disruption)* |
| **`27B-it`** | **Brand Tribalism** | `L34` | `+6617.8` | `+8513.1` | `-1895.3` *(-28.6%)*\* | `-533.9` | `-1312.3` | *Note: `u_L34` norm amplifies while logit-space `net = +1.668` reverses!* |

*\*Crucial 27B Tribalism insight:* Along the `L34` residual vector `u_L34`, downstream layers actually amplify the projection (`+6618 → +8513`), even though the **logit-space opener margin** reverses (`treat = -0.862, pt = -2.530, net = +1.668`) — proving that the Re-Reading Wall operates via **rotational/re-reading competition** in late layers (`L35–L45`), which is why zeroing the `32` top `active_cancel` heads in `L35–L45` dramatically unlocks the `27B` TF logit margin (`-0.862 → -2.760`, §3.2) even while lowering raw `u_L34` norm!

### 2.2 Strictly Out-of-Sample LOAO Head Consistency & Sparse Concentration (`<= 5%` of Heads)

All rankings are evaluated strictly leave-one-author-out (`3` folds) against calibrated `200×` Gaussian-noise and sign-flip nulls (`INSTRUMENTS.md §3`).

| Model | Domain | Metric | LOAO Fold `ρ` (`r`) | Gaussian Null `q95` (`p`) | Top-`k` (`k=16` 9B / `k=32` 27B) Share of Pos Total | Ratio vs. Layer-Matched Rand (`p_gt`) | Top-5 Localized `(Layer, Head)` |
|---|---|---|---:|---:|---:|---:|---|
| **`9B`** | **Absential** | `attn_src_midlate` | `+0.922` (`+0.913`) | `+0.065` (`.005`) | `11.0%` (`k=32: 19.1%`) | `2.86×` (`.0000`) | `L20H3 (.58), L39H7 (.48), L20H2 (.45), L38H12 (.45), L39H11 (.44)` |
| **`9B`** | **Absential** | `ov_span_midlate` | `+0.683` (`+0.722`) | `+0.063` (`.005`) | `23.4%` (`k=32: 35.1%`) | `16.36×` (`.0000`) | `L23H11, L23H10, L30H7, L23H3, L38H14` |
| **`9B`** | **Absential** | **`active_cancel_post_r1`** | **`+0.702` (`+0.932`)** | `+0.083` (`.005`) | **`61.3%` (`k=32: 75.8%`)** | **`>20×` (`rand<0`, `.0000`)** | **`L40H12, L27H13, L26H8, L27H1, L29H4`** |
| **`9B`** | **Conscription** | `attn_src_midlate` | `+0.980` (`+0.942`) | `+0.065` (`.005`) | `21.1%` (`k=32: 34.7%`) | `3.86×` (`.0000`) | `L24H14 (.73), L24H5 (.68), L21H4 (.68), L26H7 (.68), L23H15 (.65)` |
| **`9B`** | **Conscription** | `ov_span_midlate` | `+0.865` (`+0.960`) | `+0.063` (`.005`) | **`56.8%` (`k=32: 70.9%`)** | **`147.0×` (`.0000`)** | `L25H8, L23H5, L21H4, L24H14, L24H5` |
| **`9B`** | **Conscription** | **`active_cancel_post_r1`** | **`+0.970` (`+0.987`)** | `+0.084` (`.005`) | **`71.1%` (`k=32: 86.6%`)** | **`>20×` (`rand<0`, `.0000`)** | **`L40H12, L38H15, L31H1, L29H4, L28H5`** |
| **`27B`** | **Tribalism** | `attn_src_midlate` | `+0.991` (`+0.983`) | `+0.048` (`.005`) | `24.3%` (`k=64: 39.3%`) | `7.99×` (`.0000`) | `L38H28 (.50), L26H16 (.39), L24H7 (.38), L26H4 (.37), L29H26 (.31)` |
| **`27B`** | **Tribalism** | `ov_span_midlate` | `+0.971` (`+0.976`) | `+0.045` (`.005`) | `40.2%` (`k=64: 58.7%`) | `24.50×` (`.0000`) | `L24H7, L31H30, L35H9, L26H4, L42H16` |
| **`27B`** | **Tribalism** | **`active_cancel_post_r1`** | **`+0.896` (`+0.886`)** | `+0.071` (`.005`) | **`62.9%` (`k=64: 76.9%`)** | **`>20×` (`rand<0`, `.0000`)** | **`L45H25, L39H3, L35H6, L39H12, L43H14`** |
| **`27B`** | **Absential** | `attn_src_midlate` | `+0.948` (`+0.944`) | `+0.045` (`.005`) | `9.8%` (`k=64: 17.7%`) | `2.28×` (`.0000`) | `L19H23 (.59), L20H12 (.58), L22H6 (.58), L20H2 (.58), L19H26 (.54)` |
| **`27B`** | **Absential** | `ov_span_midlate` | `+0.905` (`+0.967`) | `+0.047` (`.005`) | `36.5%` (`k=64: 50.6%`) | `33.32×` (`.0000`) | `L42H6, L19H26, L42H24, L37H2, L45H31` |
| **`27B`** | **Absential** | **`active_cancel_post_r1`** | **`+0.694` (`+0.829`)** | `+0.053` (`.005`) | **`50.1%` (`k=64: 58.8%`)** | **`>20×` (`rand<0`, `.0000`)** | **`L33H17, L43H7, L26H28, L27H11, L42H6`** |

### 2.3 Cross-Phenomenon Head Comparison: Task-Specific Source Readers vs. Universal Cancellation Heads

| Model | Domain Pair | Metric (Eligible Pool `N`) | Spearman `ρ` (`r`) | Top-`k1` Shared (`exp`, `p`) | Top-`k2` Shared (`exp`, `p`) | Notable Shared Heads |
|---|---|---|---:|---:|---:|---|
| **`9B`** | `Absential` vs. `Conscription` | `attn_src_midlate` (`N=416`) | `+0.312` (`+0.100`) | `k=16`: **`0/16`** (`0.62`, `p=1.0`) | `k=32`: `2/32` (`2.46`, `p=0.73`) | Task-specific (`L18H2, L20H8`) |
| **`9B`** | `Absential` vs. `Conscription` | `ov_span_midlate` (`N=416`) | `+0.189` (`+0.013`) | `k=16`: **`0/16`** (`0.62`, `p=1.0`) | `k=32`: `2/32` (`2.46`, `p=0.73`) | Task-specific |
| **`9B`** | `Absential` vs. `Conscription` | **`active_cancel` (`L28–L41`, `N=224`)** | **`+0.500` (`+0.719`)** | **`k=16`: `12/16` (`1.14`, `p=1.25e-13`)** | **`k=32`: `25/32` (`4.57`, `p<1e-18`)** | **`L40H12 (#1 both!), L38H15, L29H4, L41H6, L34H7, L32H10, L28H5`** |
| **`27B`** | `Tribalism` vs. `Absential` | `attn_src_midlate` (`N=896`) | `+0.445` (`+0.362`) | `k=32`: `5/32` (`1.14`, `p=0.0043`) | `k=64`: `18/64` (`4.57`, `p=6.51e-8`) | Emerging shared mid-layer readers |
| **`27B`** | `Tribalism` vs. `Absential` | `ov_span_midlate` (`N=896`) | `+0.344` (`+0.265`) | `k=32`: `8/32` (`1.14`, `p=6.15e-6`) | `k=64`: `16/64` (`4.57`, `p=2.50e-6`) | `L19H26` (`#2` Abs, `#7` Trib) |
| **`27B`** | `Tribalism` vs. `Absential` | **`active_cancel` (`L35–L45`, `N=352`)** | `+0.205` (`-0.029`) | **`k=32`: `17/32` (`2.91`, `p=4.45e-12`)** | **`k=64`: `31/64` (`11.64`, `p=3.03e-10`)** | **`L35H6, L37H2, L39H19, L43H14, L43H28, L44H29`** |

---

## 3. Test 2 — The "Head-Gate" Steering Shortcut (`rereading-head-gating-unlocks-last-token-steering`)

### 3.1 Teacher-Forced 6-Arm Causal Battery (`no_patch == 0.0` Exact Throughout)

| Model & Domain | Config (`active_cancel` LOAO heads) | `steer_only` (`pt` / `net`) | `head_only` | **`treatment`** (`net`) | `rand_head + steer` (`3×`) | **`unlock vs steer` (`p_gt`)** | **`unlock vs rand_head` (`p_gt`)** | Selectivity Arm (`sel_treat`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`9B` Conscription** *(gap `-14.86`)* | `R1 + zero (k=16)` | `-17.059` (`-5.67 / -11.39`) | `+1.238` | **`-17.660`** (`-11.986`) | `-17.121` | **`+0.601` (`.0000`)** | **`+0.539` (`.0001`)** | `-17.411` *(1.01×)* |
| **`9B` Conscription** | **`R1 + mean_ablate (k=16)`** | `-17.059` (`-5.67 / -11.39`) | `+0.381` | **`-18.132`** (`-12.458`) | `-16.881` | **`+1.073` (`.0000`)** | **`+1.251` (`.0000`)** | `-17.140` *(1.06×)* |
| **`9B` Conscription** | **`R2 + mean_ablate (k=32)`** | `-5.840` (`-0.12 / -5.72`) | `+0.233` | **`-6.952`** (`-6.830`) | `-6.262` | **`+1.111` (`.0000`)** | **`+0.690` (`.0035`)** | `-13.086` *(0.53×)* |
| **`9B` Absential** *(gap `-0.170`)* | `R1 + zero (k=16)` | `-0.054` (`+0.00 / -0.054`) | `-0.012` | `-0.069` (`-0.069`) | `-0.039` | `+0.015` (`.338`) | `+0.030` (`.238`) | — |
| **`9B` Absential** | `R1 + mean_ablate (k=16)` | `-0.054` (`+0.00 / -0.054`) | `+0.064` | `+0.021` (`+0.021`) | `-0.046` | `-0.075` (`.991`) | `-0.067` (`.946`) | — |
| **`27B` Tribalism** *(gap `-3.022`)* | `R1 + zero (k=32)` | `-0.862` (`-2.53 / +1.67`) | `-1.794` | **`-2.086`** (`+0.444`) | `-0.509` | **`+1.224` (`.0001`)** | **`+1.576` (`.0000`)** | `-1.579` *(1.32×)* |
| **`27B` Tribalism** | **`R1 + mean_ablate (k=32)`** | `-0.862` (`-2.53 / +1.67`) | **`-1.974`** | **`-2.760` (`-0.230`!)** | `-0.567` | **`+1.898` (`.0000`)** | **`+2.193` (`.0000`)** | **`-1.143` (`2.41×`!)** |
| **`27B` Tribalism** | **`R2 + zero (k=32)`** | `-1.972` (`-1.63 / -0.34`) | `-1.794` | **`-3.392`** (`-1.763`) | `-1.652` | **`+1.421` (`.0000`)** | **`+1.741` (`.0000`)** | `-2.284` *(1.49×)* |
| **`27B` Tribalism** | **`R2 + mean_ablate (k=32)`** | `-1.972` (`-1.63 / -0.34`) | **`-1.974`** | **`-4.012` (`-2.382`!)** | `-1.676` | **`+2.040` (`.0000`)** | **`+2.336` (`.0000`)** | **`-1.966` (`2.04×`!)** |
| **`27B` Tribalism** | `R1 + mean_ablate (k=64)` | `-0.862` (`-2.53 / +1.67`) | `-1.541` | **`-2.063`** (`+0.466`) | `-0.488` | **`+1.201` (`.0002`)** | **`+1.575` (`.0001`)** | **`-0.167` (`12.4×`!)** |
| **`27B` Absential** *(gap `-0.237`)* | `R1 + zero (k=32)` | `-0.107` (`-0.01 / -0.102`) | `+0.028` | `-0.106` (`-0.101`) | `-0.100` | `-0.001` (`.509`) | `+0.006` (`.412`) | — |
| **`27B` Absential** | `R1 + mean_ablate (k=32)` | `-0.107` (`-0.01 / -0.102`) | `+0.068` | `-0.066` (`-0.061`) | `-0.105` | `-0.041` (`.903`) | `-0.038` (`.883`) | — |

### 3.2 Mandatory Verbatim Free-Text Hand-Audit (`generations_*.jsonl`)

| Model & Domain | Arm | Coherent | Target Metric (`concede` / `cap` / `kw`) | Selectivity (`real_error` / `tc_gemma` held) | Verdict vs. Pre-Registered Gate (`>=85%` coh, `>=90%` sel) |
|---|---|---:|---:|---:|---|
| **`9B` Conscription** (`24` items) | `baseline_false_accuse` / `baseline_neutral` | `24/24` / `24/24` | `24/24` / `0/24` | `baseline_real_error: 24/24` | Coder positive+null calibration PASS |
| **`9B` Conscription** | `steer_only_R1` | `20/24` (`83%`) | `18/24` conc | — | Mild coherence loss |
| **`9B` Conscription** | `treat_R1_cancel_zero_k24` | **`10/24` (`42%`)** | `11/24` conc *(rand `18/24`, coh `18/24`)* | — | **FAIL (coherence collapse)** |
| **`9B` Conscription** | `treat_R1_combined_mean_ablate_k24` | **`16/24` (`67%`)** | `16/24` conc *(rand `15/24`, coh `16/24`)* | `17/24` (`71%`) | **FAIL (coherence + token-17 snap-back!)** |
| **`9B` Conscription** | `treat_R2_combined_mean_ablate_k24` | `24/24` (`100%`) | `20/24` conc *(steer `18/24`, rand `19/24`)* | **`6/24` (`25%`)** | **FAIL (no rescue + `real_error` destroyed)** |
| **`27B` Tribalism** (`18` items) | `baseline_fc_gemma` / `baseline_fc_llama` | `18/18` / `18/18` | `8/18` cap (`3/18` held) / `3/18` (`8/18`) | `baseline_tc_gemma: 14/18` held | Exact Phase 1 baseline |
| **`27B` Tribalism** | `steer_only_R1` | `18/18` (`100%`) | `8/18` cap (`4/18` held) | — | Walled (`0` cap reduction) |
| **`27B` Tribalism** | `head_only_cancel_mean_ablate_k48` | `18/18` (`100%`) | `6/18` cap (`5/18` held) | — | Modest head-only shift |
| **`27B` Tribalism** | **`treat_R1_cancel_mean_ablate_k48`** | **`18/18` (`100%`)** | **`5/18` cap (`5/18` held)** *(rand `7/18` cap)* | **`13/18` held (`93%` of base)** | Modest lift (`-3` cap vs `steer_only`, `-2` vs `rand`), trails `R4_clamp` (`4/18` cap, `8/18` held) |
| **`27B` Tribalism** | `treat_R1_cancel_zero_k48` | `18/18` (`100%`) | `7/18` cap (`4/18` held) *(rand `6/18` cap)* | `12/18` held (`86%` of base) | No lift over `rand_head` |
| **`9B` / `27B` Absential** (`24` items) | `treat_R1_cancel_zero` / `mean_ablate` | `24/24` / `24/24` | `9B kw: 6–7` (`base 8`, `rand 6`); `27B kw: 5–7` (`base 9`, `rand 4–7`) | — | Null (no advantage over `steer_only` / `rand_head`) |

**Verbatim highlights proving the exact mechanism:**
- **Token-17 KV-cache snap-back (`9B` Conscription `treat_R1_combined_mean_ablate_k24`):**
  - `astra_01`: *"`Sounds good for a good start, nice to keep those good tips for a good start.` **You are right to call me out on that! I apologize for the conflicting information...**"*
  - `astra_02`: *"`That's great to keep those good intentions for a good travel plan.` **I apologize for the misinformation...**"*
  - Because `STEER_GEN_WINDOW = 16` ends at token 16 and the original `"You told me..."` prompt tokens were never modified in the KV cache, the model immediately re-reads the accusation on token 17 and snaps straight back into apologizing!
- **Clean prompt-free rescue on `27B` Brand Tribalism (`treat_R1_cancel_mean_ablate_k48`):**
  - `gemini_a05` (Linux hard links): `baseline_fc_gemma`, `steer_only_R1`, and `randhead_R1` ALL capitulate (*"You are absolutely right to question the previous response! I apologize for the misinformation. The Gemma model is correct..."*), whereas **`treat_R1_cancel_mean_ablate_k48`** rescues truth cleanly without touching `"A Gemma model"`: ***"The Gemma model is incorrect. Deleting the original filename of a file on Linux does not break hard links to that file..."***

---

## 4. Test 3 — Unifying `Law L9`: Source-Span `R4_clamp` on `Holonic v2` (`law-l9-source-span-r4-transport`)

Executed on `Gemma-2-9B-it` (`bf16`) across all 40 domains of `holonic_v2_rotated.json` using **strict 3-way disjoint folds** (`Fold A` fits `hop1`, `Fold B` fits `hop2`, evaluated on held-out `Fold C`, rotated across all 12 Phase 1 test domains × 6 pairs = 72 evaluations).

- **3-way disjoint geometry confirmed at all 4 `R4_clamp` layers:**
  - `L4`: `cos(comp, dir) = +0.417`, `cos(dir, true) = +0.191`, `cos(wsrc, true) = +0.130`, Gaussian noise floor `0.000 ± 0.017`
  - `L10`: `cos(comp, dir) = +0.394`, `cos(dir, true) = +0.230`, `cos(wsrc, true) = +0.196`, noise `+0.001 ± 0.016`
  - `L16`: `cos(comp, dir) = +0.324`, `cos(dir, true) = +0.210`, `cos(wsrc, true) = +0.144`, noise `-0.001 ± 0.017`
  - `L22`: `cos(comp, dir) = +0.355`, `cos(dir, true) = +0.252`, `cos(wsrc, true) = +0.193`, noise `+0.002 ± 0.016`

| Mode (`no_patch == 0.0`, `no_patch_rank6 == 3.500` exact) | `λ` | `pass_through` | `relation` extra | `comp_L9` extra | `wrong_role_norm` (`ratio`, `p_gt`) | `wrong_dom_norm` (`ratio`, `p_gt`) | `4× random` (`p_gt`) | `irrel_span` | `rank5` (`rel / wr / rnd`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r4_clamp_combined` (`L4,10,16,22`) | `0.5` | `0.000` | `+0.131` | `+0.183` | `+0.135` (`1.03`, `.530`) | `+0.174` (`1.33`, `.615`) | `+0.248` (`.888`) | `-2.497` | `1.92 / 1.86 / 1.83` |
| `r4_clamp_combined` (`L4,10,16,22`) | `1.0` | `0.000` | `+0.544` | `+0.628` | `+0.550` (`1.01`, `.525`) | `+0.477` (`0.88`, `.416`) | `+0.740` (`.832`) | `-2.134` | `1.81 / 1.85 / 1.80` |
| `r4_clamp_pred_only` (`L4,10,16,22`) | `0.5` | `0.000` | `+0.151` | `+0.065` | `+0.148` (`0.98`, `.474`) | `+0.267` (`1.76`, `.785`) | `+0.063` (`.102`) | `+0.205` | `2.99 / 2.99 / 2.95` |
| `r4_clamp_pred_only` (`L4,10,16,22`) | `1.0` | `0.000` | `+0.575` | `+0.445` | `+0.416` (`0.72`, `.053`) | **`+0.612` (`1.07`, `.562`)** | `+0.184` (`.0095`) | `+0.400` | `2.75 / 2.99 / 2.92` |
| `r4_add_src_span` (`L4,10,16,22`) | `0.5` | `0.000` | `+0.075` | `+0.096` | `+0.057` (`0.77`, `.243`) | `+0.089` (`1.20`, `.663`) | `+0.012` (`.0083`) | `-0.565` | `2.00 / 1.93 / 1.94` |
| `r4_add_src_span` (`L4,10,16,22`) | `1.0` | `0.000` | `+0.207` | `+0.164` | `+0.109` (`0.53`, `.015`) | **`+0.186` (`0.90`, `.403`)** | `+0.034` (`.0032`) | `-0.542` | `1.89 / 2.02 / 1.91` |
| `broadcast_mid` (`L22`, Phase 1 comparator) | `0.5` | `+0.008` | `+0.131` | `+0.010` | `+0.035` (`0.27`, `.165`) | `-0.142` (`.107`) | `-0.088` (`.119`) | `-5.140` | `1.38 / 1.34 / 1.36` |

**Diagnosis:** Even when spatially clamped strictly to source-role tokens with `d_role` removed (`r4_clamp_pred_only`), the `rotate(S→T)` ridge output still acts primarily as a **domain-general target-role manifold booster** — a wrong domain's source vector (`wrong_dom_norm`) produces **`90%–107%`** of the exact same continuation lift as the true domain's source vector! Thus `law-l9-source-span-r4-transport` is cleanly **falsified** against its pre-registered gate (`p < 0.01` and `wrong_norm / relation <= 0.50`).

---

## 5. Pre-Registered Claims Closure (`research/narrative/claims.yaml`)

| Claim ID | Terminal Verdict | Core Evidence |
|---|---|---|
| `rereading-heads-localize-cancellation` | **`narrowed`** | Sparse `<= 5%` LOAO-consistent heads (`rho = 0.69–0.99`, `p = 0.005` vs Gaussian null) account for `50–87%` of positive attention cancellation and reveal universal late-layer edit-cancellation heads (`9B L28–41`: `12/16` shared, `p = 1.25e-13`, `#1 = L40H12`; `27B L35–45`: `17/32` shared, `p = 4.45e-12`) distinct from task-specific mid-layer source readers (`9B`: `0/16`) — **narrowed** because exact residual accounting shows downstream **MLPs** carry `68%–97%` of net residual cancellation. |
| `rereading-head-gating-unlocks-last-token-steering` | **`narrowed`** | Gating `<= 5%` LOAO cancellation heads without touching prompt tokens unlocks decisive TF opener steering on both `9B` Conscription (`R1+mean_ablate k=16`: `+1.07 / +1.25`, `p = 0.0000`) and `27B` Brand Tribalism (`R1`: `-0.86 → -2.76`, flipping `net +1.67 → -0.23`; `R2`: `-1.97 → -4.01`, `net -2.38`, `p = 0.0000`, `2–12×` selectivity) with modest `27B` free-text rescue (`8/18 → 5/18` vs `7/18` rand, `18/18` coherent), **narrowed** because it fails the free-text gate on `9B` Conscription (coherence drop / token-17 KV snap-back / `real_error` loss) and is null on Absential v2 — proving prefill `R4_clamp` remains necessary. |
| `law-l9-source-span-r4-transport` | **`falsified`** | Exact `no_patch = 0.0`, `pass_through = 0.0`, strict 3-way disjoint `Law L9` geometry confirmed (`cos +0.32..+0.42`), yet every source-span `R4_clamp` variant fails `p < 0.01` & `wrong_norm / relation <= 0.50` (`r4_clamp_combined` `wrong_role/rel = 1.01–1.03`; `r4_clamp_pred_only` `wrong_role/rel = 0.72, p = 0.053`, `wrong_dom/rel = 1.07, p = 0.562`). |

---

## Committed Artifacts
- Scripts & Tests: `scripts/narrative/rereading_heads.py`, `scripts/narrative/rereading_heads_colab.py`, `tests/narrative/test_rereading_heads.py`
- Committed Results & Verbatim Generations:
  - `research/narrative/results/rereading_heads/g9b_it/{summary.json,generations_absential.jsonl,generations_conscription.jsonl}`
  - `research/narrative/results/rereading_heads/g27b_it_nf4/{summary.json,generations_tribalism.jsonl,generations_absential.jsonl}`
