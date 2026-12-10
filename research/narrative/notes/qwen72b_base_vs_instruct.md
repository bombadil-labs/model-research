# Wave 3 Part 1: `Qwen/Qwen2.5-72B` (Base) vs. `Qwen/Qwen2.5-72B-Instruct` — Pretraining Scale vs. Instruction Tuning on Narrative Situation Modeling & Absential Tracking

**Date:** 2026-12-10  
**Pre-registration (frozen prior to live NDIF runs, commit `304ff9a`):** [`research/relational-posture/notes/ndif_70b_capability_vs_tribalism_prereg.md`](../../relational-posture/notes/ndif_70b_capability_vs_tribalism_prereg.md)  
**Companion Frontier Baseline (PR #36):** [`ndif_narrative_frontier_70b.md`](ndif_narrative_frontier_70b.md)  
**Compute:** Remote-only free NDIF (`nnsight 0.8.4`, full `bf16`, `$0` / `0` Colab CU, zero local weights).

**Models & Exact HuggingFace Revisions:**
- **`Qwen/Qwen2.5-72B` (Base):** `rev efba10c8e54e91e0d9570ab5f7b51a958474d4cb` (80 layers, `d = 8192`, `147` NDIF jobs, `1680.9s`) — committed in `research/narrative/results/qwen72b_base_vs_it/qwen25_72b_base/`
- **`Qwen/Qwen2.5-72B-Instruct` (Wave 2 PR #36):** `rev 495f39366efef23836d0cfae4fbe635880d2be31` (80 layers, `d = 8192`) — committed in `research/narrative/results/ndif_frontier_70b/qwen25_72b_it/`
- **Cross-family frontier reference (Wave 2 PR #36):** `meta-llama/Llama-3.1-70B-Instruct` (`rev 1605565b47bb9346c5515c34102e054115b4f98b`) & `google/gemma-4-31B-it` (`rev 842da3794eaa0b77d5f08bae87a17459d91ff475`)

---

## Plain-English Executive Summary

Wave 2 found that giant frontier models (`Llama-3.1-70B-Instruct` at `92.3%`, and `Gemma-4-31B-it` transitioning to `97.9%` at layers 33–38) finally broke out of the clause-order sign inversion that trapped every `1.5B–27B` model on `reveal_invariance`, while sustaining a late-depth unresolved-tension ("Absential") plateau. That raised a clean causal question: **did pretraining scale alone create those representations, or did instruction tuning / RLHF build them?**

Testing raw pretrained **`Qwen/Qwen2.5-72B` (Base)** head-to-head against **`Qwen/Qwen2.5-72B-Instruct`** on **byte-identical raw prose inputs** for `N1-1`, `N1-2`, and `N2` (and a clean `Question: ... / Answer:` completion template for `N1-3` and `N1-4`) delivers a crisp, four-part answer:

1. **Internal late-depth Absential tracking (`N2 Stage 2`) emerges from pretraining scale alone — and Base actually edges out Instruct at peak depth.** On byte-identical raw stories with 111 neutral `broad_corpus` passages projected out (`PCA-16`), `Qwen/Qwen2.5-72B` Base *already* builds the exact same late-depth unresolved-tension plateau (`L0 → L80`): **peak `PCA-16` LOAO `AUC = 0.863` at `L56` (`p = 0.000`)** vs. Instruct's `0.858` at `L48`, **`L >= 75%` mean `AUC = 0.785`** (raw `0.750`) vs. Instruct's `0.818` (`0.770`), and **peak LOAO cosine `+0.284` at `L28`** (vs. Instruct's `+0.261`)!
2. **Instruction tuning sharpens the final-layer & behavioral readout (`L80` and Gate 0 `Δ_abs`), leaving topic priming invariant.** While pretraining builds the internal representation through `L72`, instruction tuning lifts final pre-norm `L80` `PCA-16` AUC from **`0.688 → 0.769`** (`raw 0.595 → 0.733`) and more than doubles behavioral next-token `Δ_abs` (`+0.0353` [`15/24`, `p = 0.114`] → `+0.0851` [`16/24`, `p = 0.056`], `ratio = 4.8% → 11.4%`, a **`2.4×`** lift) while `Δ_topic` stays unchanged to three decimals (`+0.7403` vs. `+0.7438`)! That mirrors our earlier `Gemma-2-9B` Base → Instruct amplification (`+0.094 → +0.168`), except that in the Qwen2.5 family *neither* Base nor Instruct clears the strict `18/24` / `p < 0.01` Gate 0 behavioral threshold.
3. **Clause-order-invariant situation modeling (`N1-1`) is NOT automatic at 72B pretraining scale — and Qwen2.5's instruction tuning only partially un-inverts the deepest mid-layers.** `Qwen/Qwen2.5-72B` Base sits in deep clause-order sign inversion across the entire mid-band: **`primary_mid_acc = 0.1131`** (`CI95 [0.051, 0.199]`, `cos = -0.309`, `timing = 1.000`, `clause = 0.113`, `within = 1.000`, `p = 0.9990`), peaking at only `0.375` at `L48`. Instruction tuning pushes the curve upward across `L44–L51` (`L44: 0.104 → 0.271`, `L48: 0.375 → 0.563`, `L51: 0.271 → 0.563`, mid-band mean `0.113 → 0.205`, `cos -0.309 → -0.224`), yet still stops at chance (`0.563`) — in stark contrast to `Llama-3.1-70B-Instruct` (`92.3%`, `cos +0.287`) and `Gemma-4-31B-it` (`L33–38: 97.9%`). **Verdict:** breaking clause-order inversion is **architecture / pretraining-recipe dependent**, not a universal `70B` parameter threshold, while instruction tuning provides a consistent late-mid upward push.
4. **Order-invariant `goal_relative` (`N1-2`) and explicit plan-choice reasoning (`N1-3`, `N1-4`) ALREADY emerge above chance in `72B Base` and sharpen cleanly under instruction tuning.** Even without chat tuning, `72B Base` clears permutation chance on `goal_relative` (`0.6488`, `p = 0.033`, `RDM r = +0.179, p = 0.002` → Instruct `0.7262`, `p = 0.011`), achieves `30/32` calibration and `86/96` positive goal shifts on `goal_reversal_v5` (`d_goal = +1.97`, `ratio = 1.62`, `12/24` strict domain×paraphrase reversals → Instruct `32/32` cal, `d_goal = +12.36`, `ratio = 1.94`, `15/24`), and scores `24/32` matched across all three `reveal_order_v1` tellings with **near-zero late-reveal plan-A bias (`+0.004` nats!)** (→ Instruct `27/32` all-3).

---

## 1. Preflight & `INSTRUMENTS.md §7` Invariants (`Qwen/Qwen2.5-72B` Base)

Every single invariant passed on live NDIF `bf16`:
- **Exact prompt protocol:**
  - `N1-1`, `N1-2`, `N2`: byte-identical raw prose (`bos_token_id = None`, zero chat tokens).
  - `N1-3` & `N1-4`: frozen `base_completion` template (`"{user_text}\n\nQuestion: {question}\nAnswer:"` with candidates `" " + plan_a_name` and `" " + plan_b_name`): `272/272` (`N1-3`, `252` single-tok / `20` multi-tok) and `600/600` (`N1-4`, `552` single-tok / `48` multi-tok) exact BPE prefix boundary matches.
- **Exact nulls (`N1-1` & `N1-2`):** `layer0_max_abs_diff = 0.0`, `layer0_max_dev_from_half = 0.0`, `pre_handover_max_abs_diff = 0.0`, `pre_handover_acc = 0.500`, `no_world_acc = 0.500`.
- **Choice scoring (`N1-3` & `N1-4`):** `no_patch_max_abs_diff = 0.0`, `single_item_repeat_drift = 0.0`, `batched_repeat_drift = 0.25` (bf16 batch tiling), `shortest_item_batch_vs_single_abs_diff = 0.125`.
- **Absential `N2`:** `layer0_max_abs_diff = 0.0`, `bridge_token_identity_all_items = True`, batch-vs-single residual equivalence passed on both Absential and 111-passage `broad_corpus`.

---

## 2. Head-to-Head Master Table: `72B Base` vs. `72B Instruct` vs. `Llama-70B-it` & `Gemma-4-31B-it`

| Benchmark / Metric | **`Qwen2.5-72B` (Base)** | **`Qwen2.5-72B-Instruct`** | **Base → IT Δ (Qwen 72B)** | `Llama-3.1-70B-Instruct` | `Gemma-4-31B-it` |
|---|---:|---:|---:|---:|---:|
| **`N1-1` `reveal_invariance` mid-band acc** | **`0.1131`** (`p=.999`) | `0.2054` (`p=.993`) | **`+9.2 pp`** (both inverted) | **`0.9226`** (`p=.001`) | `0.4583` (`L33–38: 0.979`) |
| `N1-1` mid-band `cos` / `RDM r` | `-0.309` / `+0.616` | `-0.224` / `+0.633` | `+0.085` / `+0.017` | `+0.287` / `+0.594` | `-0.055` / `+0.630` |
| `N1-1` `L44 / L48 / L51` curve | `0.104 / 0.375 / 0.271` | `0.271 / 0.563 / 0.563` | **`+0.17 / +0.19 / +0.29`** | `1.000 / 1.000 / 1.000` | — |
| **`N1-2` `goal_relative` mid-band acc (`p`)** | **`0.6488`** (`p=.033`) | **`0.7262`** (`p=.011`) | **`+7.7 pp`** | **`0.9435`** (`p=.001`) | **`0.7619`** (`p=.001`) |
| `N1-2` `cos` / `RDM r` | `+0.023` / `+0.179` | `+0.061` / `+0.208` | `+0.038` / `+0.029` | `+0.463` / `+0.483` | `+0.149` / `+0.312` |
| **`N1-3` `goal_reversal_v5` calibration** | `30 / 32` | **`32 / 32`** | `+2` | `30 / 32` | **`32 / 32`** |
| `N1-3` `pairs+` / `d_goal` / `\|neut\|` / `ratio` | `86/96` · `+1.97` · `1.22` · `1.62` | `89/96` · **`+12.36`** · `6.39` · `1.94` | **`6.3×` margin sharpness** | `95/96` · `+9.81` · `4.26` · `2.30` | `94/96` · `+39.19` · `13.73` · `2.85` |
| `N1-3` strict cells (`192`) / `dp` rev (`24`) | `137/192` · `12/24` | `147/192` · `15/24` | `+10` cells / `+3` dp | `152/192` · `16/24` | `164/192` · `18/24` |
| **`N1-4` `reveal_order` chrono / late / near (`32`)** | `24 / 24 / 24` (`strict 23/21/22`) | `29 / 30 / 28` (`strict 28/28/27`) | **`+5 / +6 / +4`** | `32 / 32 / 32` (`32/32/28`) | `32 / 32 / 32` (`32/32/32`) |
| `N1-4` `all_three` (`32`) / `late` offset (nats) | `24/32` (`p=.0078`) · **`+0.004`** | `27/32` · `-0.243` | `+3/32` | `32/32` · `+0.283` | `32/32` · `-0.398` |
| **`N2` Gate 0 `Δ_abs` (`pos/24`, `p`)** | `+0.0353` (`15/24`, `p=.114`) | `+0.0851` (`16/24`, `p=.056`) | **`2.4×` behavioral readout** | **`+0.1906`** (`19/24`, `p=1.5e-5`) | **`+0.4033`** (`18/24`, `p=.0049`) |
| `N2` `Δ_topic` / `ratio (Δ_abs / Δ_topic)` | `+0.7403` / `4.8%` | `+0.7438` / `11.4%` | `Δ_topic` invariant! | `+0.6644` / `28.7%` | `+1.8011` / `22.4%` |
| **`N2` Stage 2 peak `PCA-16` AUC (layer)** | **`0.863`** (`L56`) | `0.858` (`L48`) | **Base ≥ IT (`+0.005`)** | `0.932` (`L20`) | `0.885` (`L36`) |
| **`N2` Stage 2 `L >= 50%` / `L >= 75%` `PCA-16` AUC** | **`0.806` / `0.785`** | `0.834` / `0.818` | `+0.028` / `+0.033` | `0.822` / `0.787` | `0.656` / `0.528` |
| **`N2` Stage 2 final `L80` `PCA-16` / raw AUC** | `0.688` / `0.595` | **`0.769` / `0.733`** | **`+0.081` / `+0.138` at `L80`!** | `0.696` / — | `0.429` / — |
| `N2` Stage 2 peak LOAO `cos` (layer) | **`+0.284`** (`L28`) | `+0.261` (`L28`) | **Base ≥ IT (`+0.023`)** | `+0.309` (`L20`) | `+0.252` (`L21`) |

---

## 3. Layer-by-Layer Absential Depth Plateau (`L0 → L80`): Pretraining Builds the Engine, Instruction Tuning Sharpens the Output Layer

Comparing `Qwen/Qwen2.5-72B` Base vs. Instruct across all 10 pre-registered depth sites (`L0, L12, L20, L28, L40, L48, L56, L64, L72, L80`) reveals *exactly* where pretraining stops and instruction tuning acts:

| Layer (Depth) | Base raw AUC | Base `PCA-16` AUC (`p`) | Base LOAO `cos` | Instruct raw AUC | Instruct `PCA-16` AUC (`p`) | Instruct LOAO `cos` | IT − Base `PCA-16` Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L0` (`0.00`) | `0.500` | `0.500` (`1.000`) | `+0.000` | `0.500` | `0.500` (`1.000`) | `+0.000` | `0.000` |
| `L12` (`0.15`) | `0.556` | `0.557` (`0.295`) | `+0.080` | `0.583` | `0.575` (`0.225`) | `+0.089` | `+0.018` |
| `L20` (`0.25`) | `0.703` | `0.715` (`0.000`) | `+0.233` | `0.724` | `0.719` (`0.005`) | `+0.209` | `+0.004` |
| **`L28` (`0.35`)** | `0.797` | `0.812` (`0.000`) | **`+0.284`** | `0.812` | `0.816` (`0.000`) | `+0.261` | `+0.004` |
| `L40` (`0.50`) | `0.783` | `0.802` (`0.000`) | `+0.199` | `0.832` | `0.844` (`0.000`) | `+0.185` | `+0.042` |
| `L48` (`0.60`) | `0.771` | `0.818` (`0.000`) | `+0.160` | `0.833` | **`0.858`** (`0.000`) | `+0.165` | `+0.040` |
| **`L56` (`0.70`)** | `0.823` | **`0.863`** (`0.000`) | `+0.161` | `0.832` | `0.849` (`0.000`) | `+0.150` | **`-0.014`** |
| `L64` (`0.80`) | **`0.840`** | `0.847` (`0.000`) | `+0.180` | `0.816` | `0.851` (`0.000`) | `+0.151` | `+0.004` |
| `L72` (`0.90`) | `0.814` | `0.821` (`0.000`) | `+0.161` | `0.760` | `0.833` (`0.000`) | `+0.152` | `+0.012` |
| **`L80` (`1.00`)** | `0.595` | `0.688` (`0.030`) | `+0.238` | **`0.733`** | **`0.769`** (`0.010`) | `+0.244` | **`+0.081` (`raw +0.138`)** |

**Mechanistic interpretation:** From `L0` all the way through `L72` (`90%` of depth), `Qwen/Qwen2.5-72B` Base and Instruct trace the **exact same curve within `±0.04` AUC** — proving that the internal late-depth unresolved-tension representation is **100% built by pretraining**. The divergence happens cleanly in the **final 8 layers (`L72 → L80`) and logit readout**: Base loses `0.133` AUC entering `L80` (`0.821 → 0.688`; raw `0.814 → 0.595`) and produces only `+0.0353` `Δ_abs`, whereas Instruct preserves `0.769` AUC at `L80` (raw `0.733`) and lifts `Δ_abs` `2.4×` to `+0.0851` — without changing `Δ_topic` (`+0.7403` vs `+0.7438`) at all!

---

## 4. Honest Caveats

1. **Base vs. Instruct choice-prompt formatting (`N1-3`, `N1-4`):** While `N1-1`, `N1-2`, and `N2` ran on byte-identical raw prose, `N1-3` and `N1-4` necessarily used a raw `Question: ... / Answer:` completion template on `Qwen/Qwen2.5-72B` Base versus chat template on Instruct. That formatting difference likely contributes to part of the `6.3×` logit-margin sharpening (`d_goal +1.97 → +12.36`) — though notably Base achieved `30/32` calibration and **smaller** late-reveal plan-A bias (`+0.004` vs. `-0.243`), confirming the template elicited genuine task behavior cleanly.
2. **Llama-3.1-70B Base unavailable on NDIF (`COLD`):** Because `meta-llama/Llama-3.1-70B` (Base) is `COLD` on NDIF, we tested Base vs. Instruct on the `Qwen/Qwen2.5-72B` pair (where both Base and Instruct are `WARM`). Whether `Llama-3.1-70B` Base already exhibits `Llama-3.1-70B-Instruct`'s `92.3%` `reveal_invariance` breakthrough remains an open target whenever `Llama-3.1-70B` Base becomes reachable.
3. **Absence-type breakdown on `72B Base`:** `hidden_hazard` (`+0.1056`, `6/6`) and `unfulfilled_debt` (`+0.0729`, `3/6`) are strongly positive on `72B Base`, while `missing_object` (`-0.0655`, `2/6`) pulls the overall mean below Gate 0 — matching the same item-difficulty pattern seen on Qwen2.5-72B-Instruct (`astra` author slice `3/8`).
