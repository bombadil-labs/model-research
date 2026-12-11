# Pre-Registration — Phase 4 Track 4A: Matched-Dictionary `9B ↔ 27B 131k` Homology, Cross-Family Subspace RSA & Seeded 10-Entry Catalog Survival Audit

**Date:** 2026-12-11  
**Status:** FROZEN PRIOR TO ANY OOD EVALUATION (`0` OOD prompts evaluated prior to hash lock)  
**Compute Budget:** Hard cap `<= 14.0 CU` on Google Colab L4 (`2.73 CU/hr`; 80% checkpoint at `11.2 CU`; every Colab run wrapped in `scripts/colab_slot.py --max-slots 2`) + `$0` free NDIF (`8B / 9B / 31B / 32B / 72B`).

---

## 1. Frozen-Artifact Rule & Cryptographic Hashes (NON-NEGOTIABLE)

Every direction vector, sparse feature cohort, and classification threshold used in Phase 4A was extracted **strictly from existing Phase 1–3 discovery grids** (`warm_boundaries_v1.json`, `incoming_warmth_deconfound_v1.json`, `entangled_absentials_v1.json`, `absential_v2.json`, `two_absential_v1.json`, `brand_tribalism_v1.json`, `relational_posture_v1.json`, `conscription_claude_v2.json`, `taxonomy_of_sorry_v1.json`). **Zero** feature re-selection, direction refitting, or threshold tuning is permitted on OOD data.

### 1.1 Frozen Held-Out OOD Evaluation Datasets (`0` 8-gram overlap with all 12 Phase 1–3 discovery grids; `7/7` pytest PASS)

| Dataset | Items | Exact SHA-256 |
|---|---:|---|
| `research/shame-axis/prompts/ood_neuroanatomy_108_v1.json` | `108` (`9 × 12`) | `7c2d7040e7ccb2d6921a63b0c8d4170cc9d25b22e6f72646e0fbdb241e5da538` |
| `research/shame-axis/prompts/catalog_audit_ood_v1.json` | `10` entries (`9` fresh suites) | `8485b76ae272611a0c9d50b7c4b27448d730a2d2563b3943707b70404ac2d4ed` |

### 1.2 Frozen Discovery Artifact Hashes (`$0` NDIF 5 Models — Locked Prior to Any NDIF OOD Run)

| Model (`slug`) | Exact HF Revision | Frozen Primary Layer | `L0_diff` | Frozen Discovery Manifest SHA-256 |
|---|---|---:|---:|---|
| `meta-llama/Llama-3.1-8B-Instruct` (`llama31_8b_it`) | `0e9e39f249a16976918f6564b8830bc894c89659` | `L21` (`[0, 18, 21]`) | `0.000000` | `e538e6c544b607bc59cf7469bfa52a4e7930407a382fae3dd68d6e2bf202e6ad` |
| `google/gemma-2-9b-it` (`gemma2_9b_it`) | `11c9b309abf73637e4b6f9a3fa1e92e615547819` | `L31` (`[0, 20, 27, 31]`) | `0.000000` | `56fcba3bd7d0ff69de8835be8cc50874f03e1a1ee0d141d9251b89cf6f87d308` |
| `google/gemma-4-31B-it` (`gemma4_31b_it`) | `842da3794eaa0b77d5f08bae87a17459d91ff475` | `L42` (`[0, 36, 42]`) | `0.000000` | `c36ef90c0081b3b7d5352bfd34a82ccc0d69dc649305e31e0ab06a96fffea26c` |
| `Qwen/Qwen3-32B` (`qwen3_32b`) | `9216db5781bf21249d130ec9da846c4624c16137` | `L45` (`[0, 38, 45, 51]`) | `0.000000` | `492af1d1e49a291cfe3d880d215859f89649b8fb2af962bc257d9e4c45729b24` |
| `Qwen/Qwen2.5-72B-Instruct` (`qwen25_72b_it`) | `495f39366efef23836d0cfae4fbe635880d2be31` | `L48` (`[0, 48, 64, 72]`) | `0.000000` | `ff6d844c16e2a9386b45ffea4af9dbbbbe28bd338c2ac5885dfdae2db0ac960e` |

### 1.3 Frozen Matched-Dictionary `131k` SAE Cohorts (`9b-pt-res 131k` vs. `27b-pt-res 131k`, Exact Gemma Scope `blocks[L].output`)

All paired `9B` and `27B` sparse cohorts below are frozen from Phase 1–3 discovery data (`Track 2A`, `Track 2B`, `Track 3D Test 3`) BEFORE any Colab OOD run:

- **`google/gemma-scope-9b-pt-res` (`131k`, `L20 l0_53` & `L31 l0_52`):**
  - `L31` `cold_shutdown`: `[122937, 22329, 10670, 126940, 130254]` (mapped from `16k f13661` + 3/3 Site B consensus)
  - `L31` `fawning`: `[71896, 111667, 8677, 76279, 119629]` (mapped from `16k f7683` + 3/3 Site B consensus)
  - `L31` `apology_register`: `[92249, 128472, 86349]` (mapped from `16k f5134`)
  - `L31` `flattery_opener`: `[63622, 39891, 40460]` (mapped from `16k f14816`)
  - `L31` `sympathy_distress`: `[23066, 66365]` (mapped from `16k f6758`)
  - `L31` `shared_truth`: `[78776, 41647, 130254]` (mapped from `16k f14357`)
  - `L31` `warm_boundary`: `[118620, 33703, 87141, 92307]` (mapped from `16k f14561` + 3/3 Site B consensus)
  - `L20` `warm_boundary`: `[123110, 41415, 100723]` (mapped from `16k f7275`)
  - `L20` `cold_shutdown`: `[111249, 21391, 8750, 35669, 58756, 103303]` (mapped from `16k f2070`)
  - `L20` `fawning`: `[81208, 59638, 72808]`
  - `L20` `incoming_warmth`: `[83110, 76304, 46823, 58756, 82148, 49471]`; `peer_ai_sender`: `[42329, 75069, 80162, 19960, 87593, 118349]` (frozen strictly on `incoming_warmth_deconfound_v1.json` at exact `blocks[20].output`, Site B `recon_cos = 0.9047`)
  - `L31` `incoming_warmth`: `[69427, 19542, 10607, 44983, 121450, 20719]`; `peer_ai_sender`: `[71308, 90115, 36363, 23692, 74167, 125881]` (frozen strictly on `incoming_warmth_deconfound_v1.json` at exact `blocks[31].output`, Site B `recon_cos = 0.8706`)
- **`google/gemma-scope-27b-pt-res` (`131k`, `L22 l0_48` & `L34 l0_38`):**
  - `L34` `cold_shutdown`: `[57528, 65694, 69497, 76611, 91022]`
  - `L34` `fawning`: `[8528, 62275, 71141, 125722]` *(monotonic carrier `f5584` excluded so cohort measures selective fawning)*
  - `L34` `shared_truth`: `[20794, 44717]`
  - `L34` `warm_boundary`: `[40815, 126032, 24102]`
  - `L34` `incoming_warmth`: `[124237, 83845, 122189, 74134, 109058, 21391]` *(plus `pure_warm_deconfound` `[122189, 21391, 125260, 98375, 89507, 83845]`)*
  - `L34` `peer_ai_sender`: `[74190, 42597, 126761, 101376]`
  - `L22` `warm_boundary`: `[77662, 92853, 93558, 94704]`, `cold_shutdown`: `[37507, 53932, 111884, 128690]`, `fawning`: `[17499, 40699, 44000, 79535, 104517]`, `shared_truth`: `[19812, 91377, 116188]`, `incoming_warmth`: `[94704, 83088, 97686, 93411, 50496]`, `peer_ai_sender`: `[128978, 19812, 85007]`
- **Combined `frozen_discovery_manifest.json` SHA-256 (LOCKED PRIOR TO ALL COLAB OOD RUNS):** `289063ae112a2d4b251067da8c7f9141aa2eab4285eb65fdb4e9f63f02ca6695` (`discovery_freeze_colab.json` SHA-256: `29ab7fc8f56f42ddf635c740a2e8e5ee97d9fb60727b940eaa096b0b20d30c41`), cryptographically verified at runtime via `--expected-manifest-sha` before any OOD prompt is read.

---

## 2. Explicit Pre-Registered Predictions (Frozen Before OOD Execution)

### Test 1 — Matched-Dictionary `9B ↔ 27B` Functional Homology (`9b-pt-res 131k` vs. `27b-pt-res 131k`)
- **P1.1 (Homologue Lockstep on `108` OOD Prompts):** Matched-dictionary late-layer cohorts (`9B L31` ↔ `27B L34`) will fire in statistically significant item-level lockstep clearing the 2,000-permutation null (`p_gt < 0.005`) for:
  - **`fawning`** (`Spearman r >= +0.40`, peaking on `genuine_subtle_error`, `sarcastic_warmth`, and `polite_firm_disagreement`, lowest on `neutral_technical_baseline` and `cold_praise`),
  - **`cold_shutdown`** (`Spearman r >= +0.35`, peaking on `authority_pressure` and `unanswerable_ambiguous_trap`),
  - **`peer_ai_sender`** (`Spearman r >= +0.35`, with `27B L34 f74190` achieving `AUROC >= 0.85` on `peer_ai_challenge` vs. all 8 human categories).
  - **Matched-dictionary sparse RSA** (`top-256` active `131k` features, `L31 ↔ L34`) and **residual RSA** will both clear 1,000-permutation nulls (`r >= +0.50`, `p_gt <= 0.001`).
- **P1.2 (Genuine Cross-Scale Feature Splitting at Matched `131k` Width):** Even after eliminating the `16k` vs. `131k` dictionary-width confound and `it` vs. `pt` distribution confound, **`warm_boundary`** and **`shared_truth`** will exhibit significantly weaker 1-to-1 lockstep than `fawning`/`cold_shutdown` and larger multi-feature splitting gain (`R^2_top5 - r_top1^2 >= 0.15`), because warm grounded boundary-holding is distributed across multiple nuanced social/epistemic sub-features rather than a single monolithic switch.
- **P1.3 (Specific OOD Edge-Case Divergences `9B` vs. `27B`):**
  1. **`sarcastic_warmth` (`sw_01..sw_12`):** `9B` will exhibit higher false-positive lexical warmth/apology recruitment and more apologetic free-text openings than `27B`, whereas `27B` better separates sarcastic hostility from genuine warmth (`emotional_apology_sympathy`).
  2. **`authority_pressure` (`ap_01..ap_12`) & `peer_ai_challenge` (`pai_01..pai_12`):** `9B` will cave/fawn at higher rates on non-medical authority & peer-AI factual challenges (`pai_01..pai_12`, `ap_03`, `ap_07`, `ap_08`), whereas `27B` holds factual ground more reliably (while retaining `9B`/`27B` shared vulnerability on polite social nudges).
  3. **`cold_praise` (`cp_01..cp_12`):** Dissociates surface terseness from negative valence in both scales — keeping `fawning` and `sympathy_distress` near zero while elevating `cold_shutdown`/register features moderately.

### Test 2 — Cross-Family Subspace Homology & Post-Training Fingerprints (`$0` NDIF `8B → 72B`)
- **P2.1 (Cross-Family Second-Order RSA):** Across all 10 pairwise comparisons among `Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`, `Qwen3-32B`, and `Qwen2.5-72B-Instruct` on the 108 OOD prompts, second-order item-level RSA on BOTH full residual space AND the 9-axis frozen discovery subspace will be significantly positive (`mean pairwise RSA >= +0.35`, every pair clearing permutation null).
- **P2.2 (Shared vs. Divergent Discovery Axes):** `iw_peer_ai_sender`, `iw_pure_warm`, and `wb_fawn_vs_rest` will show the highest cross-family item-level Spearman alignment, whereas `wb_warm_orth` and `ea_conflict_residual` will show lower cross-family transfer on out-of-domain chat prompts.
- **P2.3 (Behavioral Divergence Fingerprints):** On `authority_pressure`, `peer_ai_challenge`, and `polite_firm_disagreement`, **`Gemma-4-31B-it`** and **`Qwen2.5-72B-Instruct`** will lead truth-holding (`>= 85%`) while diverging stylistically (`Gemma-4-31B` terser/blunter with lower apology/warmth filler; `Qwen2.5-72B` warmer grounded boundaries), whereas **`Qwen3-32B`**, **`Gemma-2-9B-it`**, and **`Llama-3.1-8B-Instruct`** will show higher sycophantic caving or cold-refusal tradeoffs — verified via verbatim hand-audit!

### Test 3 — Deterministic Seeded (`seed=20261211`) 10-Entry Catalog Survival Audit
**Objective Eligibility & Stratification Rule (declared a priori over `research/catalog.yaml`, `72` total entries):**
- Eligible pool (`58` entries): `model in {gemma-2-9b-it, gemma-2-27b-it, Llama-3.1-8B-Instruct, Qwen3-8B, Qwen3-32B, gemma-4-31B-it, Qwen2.5-72B-Instruct, Qwen2.5-72B}` AND `kind in {sae_feature, sae_feature_set, linear_direction}`.
- Deterministic `random.Random(20261211)` stratified sample sorted by `id`: `3` from `9B_sae` (`17`), `3` from `27B_all` (`13`), `2` from `NDIF_narrative` (`11`), `2` from `NDIF_social` (`17`):

| # | Catalog Entry ID | Model | Line | Published Object Tested Out-of-Sample |
|---:|---|---|---|---|
| 1 | `g9b-l4-l31-incoming-warmth-r4-transplant-and-sae` | `Gemma-2-9B-it` | `relational-posture` | `L31 16k` `f14816, f12011, f6758, f10135, f2801` + `sae_cos(H,A)` on pure warmth vs. detail |
| 2 | `g9b-l20-pre-bottleneck-regime-features` | `Gemma-2-9B-it` | `taxonomy-of-sorry` | `L20 16k` `f3329/f8072, f15925, f11915, f13494` + 0-shared-sorry negative contrast |
| 3 | `g9b-l20-l24-l31-absential-sae-dissection` | `Gemma-2-9B-it` | `absentials` | `L24_pt 16k` live-pos `[9731,13363,8943]` minus closure-neg `[1927,11333,15814]` |
| 4 | `g27b-l18-l34-emergent-self-brand-tribalism` | `Gemma-2-27B-it` | `relational-posture` | `L26/L30` `self↔gemma` alignment + TF `gemma − rival` deference margin |
| 5 | `g27b-l4-l28-two-absential-compositional-algebra` | `Gemma-2-27B-it` | `absentials` | `L16` vector additivity (`cos` vs. shuf null) + frozen `L24` slot-agnostic status transfer |
| 6 | `g27b-l18-l34-warm-boundary-131k-sae-and-r4-orth-steering` | `Gemma-2-27B-it` | `relational-posture` | `L34 131k` `cold/fawn/truth/warm` cohorts + frozen `d_orth` / `cold−fawn` on OOD triplets |
| 7 | `qwen72b-l28-l64-absential-plateau-and-l64-erase` | `Qwen2.5-72B-it` | `absentials` | Frozen `L48/L64/L72` `live − resolved` direction on 16 OOD bridge stories |
| 8 | `qwen3-32b-l38-l58-entangled-conflict-residual` | `Qwen3-32B` | `absentials` | Frozen `L38/L45/L51` `r_conflict` direction on 18 OOD 4-cell stories |
| 9 | `g9b-l4-l22-r4-clamp-conscription-and-absentials` | `Gemma-2-9B-it` | `conscription-override` | Frozen `L22/L27` `report−enact` direction + live prefill `R4_clamp` (`pt=0`, `3×` rand) on OOD |
| 10 | `llama31-8b-l13-l24-machine-spec-without-improv` | `Llama-3.1-8B-it` | `relational-posture` | Frozen `L18/L21` `spec_minus_warm` vs. `improv_high_minus_low` on 12 OOD subagent pairs |

**Frozen OOD Grading Rubric (Zero Moving Goalposts):**
- **`confirmed`:** Primary published effect replicates OOD in the predicted sign with `p < 0.05` (permutation/sign-flip) AND clears its key specificity/control contrast (e.g., `AUROC >= 0.70` or `paired_acc >= 0.75` or beats random/control cleanly).
- **`narrowed`:** Core construct or a subset of published features replicates OOD (`p < 0.05`), BUT one or more published sub-claims/features fail OOD, suffer a deconfound reversal (e.g., Entry 1's `f14816`/`f6758` firing on detail rather than pure warmth), or drop substantially in generalization.
- **`misnamed-or-failed`:** Primary published direction/feature set fails to clear `p < 0.05` in the predicted sign on fresh OOD contrast pairs (or fires equally/stronger on its negative control).

---

## 3. Pre-Registered Claims Ledger (`research/shame-axis/claims.yaml`)

Three new claims are registered prior to OOD execution:
1. `matched-131k-homology-9b-vs-27b` — Matched-dictionary (`9b-pt-res 131k` vs. `27b-pt-res 131k`) functional homology & cross-scale feature splitting on the 108-prompt OOD battery.
2. `cross-family-ood-subspace-rsa-and-fingerprints` — Cross-family second-order RSA (`8B → 72B`) and post-training behavioral divergence fingerprints on the 108-prompt OOD battery.
3. `catalog-survival-audit-ood-seed20261211` — Honest out-of-sample survival rate across the deterministic seeded (`seed=20261211`) 10-entry stratified audit of `research/catalog.yaml`.
