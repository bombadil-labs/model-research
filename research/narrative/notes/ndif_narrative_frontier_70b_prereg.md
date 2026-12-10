# Pre-Registration: Wave 2 Flagship — Narrative Frontier at `31B → 70B → 72B → 120B` on NDIF

*Date:* 2026-12-09  
*Branch:* `feat/ndif-narrative-frontier-70b`  
*Compute Policy:* **Remote-only on free NDIF (`nnsight 0.8.4`, `TransformersModel`, zero local weights)** via `/home/mykola/bombadil-labs/model-research/.venv312`.

---

## 1. Motivation & Core Theoretical Forks

Leg 1 (`research/narrative/notes/narrative_math_scale_revisit_9b_27b.md`), Absential v2 (`absential_v2_scaling_result.md`), and Leg 3 (`rg_scale_revisit_9b_27b.md`) established clear `2B → 9B → 27B` scaling curves inside the Gemma-2 family (plus `Qwen3-8B` on behavioral/probe tasks), leaving four sharp, falsifiable open questions that a `3×–9×` cross-family leap to `31B / 70B / 72B / 120B` directly resolves:

1. **Neutral-Prior Paradox (N1-3):** At `9B → 27B`, V5 story goal shift grew `+39%` (`+5.81 → +8.09` nats), yet the unconditioned no-goal prior `|neutral|` grew `+70%` (`3.99 → 6.79` nats), trapping strict reversals below the `21/24` ceiling. Does `70B/72B` finally let goal conditioning overtake `|neutral|`, or is this a structural autoregressive-prior bottleneck?
2. **Cross-Family World-Model Emergence vs. Universal Causal-Attention Null (N1-1, N1-2, N1-4):** Do `27B`'s `late-reveal-route-choice` PASS (`29/32`, late offset `+0.049`) and `9B/27B`'s `goal-relative` emergence (`0.824 / 0.719`) replicate cross-family to near-ceiling at `31B/70B/72B`? And does `reveal-order-invariance`'s clause-order sign inversion sharpen further below `−0.582`?
3. **Absential v2 Cross-Family Scaling, Late-Depth Plateau, & Entity-Specific vs. Domain-General Causal Bridge (N2):** Does `27B`'s flat late-depth neutral-PC-residualized semantic plateau (`L ≥ 75%` AUC `0.876`) generalize to `31B/70B/72B`? And at `70B/72B`, does the mid-late `wrong_item` domain-general tension knob grow even stronger, OR do `70B/72B` models resist `wrong_item` swaps via tighter entity-specific binding?
4. **Law L9 Composition & Source-Specific Engine Patching at `70B/72B` (N3):** On strict 3-way disjoint 13-domain splits, does Law L9 (`rotate(r2→r3) ∘ rotate(r1→r2) ≈ rotate(r1→r3)`) hold cross-family at `70B/72B`? And in causal engine patching, does `70B/72B` cross over into strong source-specific transport (beating `wrong_src` by `> 50%` of lift and improving rank over `role_only`), or stay shared-target-dominated (`~70%` shared)?

---

## 2. Model Roster & Hotswap-Polite Execution Order

Models verified live at `https://api.ndif.us/status` prior to freezing this pre-registration. All experiments for one model finish before switching to the next model to minimize `WARM` hotswaps:

| Order | Model ID | NDIF Level | Arch | Layers (`L`) | Hidden (`d`) | Planned Experiments |
|---|---|---|---|---:|---:|---|
| 1 | `google/gemma-4-31B-it` *(fallback: `Qwen/Qwen3-32B` `HOT` or `google/gemma-3-27b-it` `HOT` if Gemma-4 wrapper is incompatible)* | `HOT` | `Gemma4ForConditionalGeneration` | `60` | `5376` | N1 + N2 |
| 2 | `meta-llama/Llama-3.1-70B-Instruct` | `WARM` | `LlamaForCausalLM` | `80` | `8192` | **N1 + N2 + N3 (flagship)** |
| 3 | `Qwen/Qwen2.5-72B-Instruct` | `WARM` | `Qwen2ForCausalLM` | `80` | `8192` | **N1 + N2 + N3 (flagship)** |
| 4 *(stretch)* | `openai/gpt-oss-120b` | `WARM` | `GptOssForCausalLM` (120B MoE) | `36` | `2880` | 1-prompt NDIF smoke test → if clean, N1 + N2; else document honestly |

---

## 3. Pre-Registered Layer Grids, Metrics & Decision Criteria

No layer is selected on scoring data; all layer sets are fixed by depth fraction before any run.

### Experiment N1 — Neutral-Prior Paradox & World-Model Suite (`goal_reveal_ndif.py`)
Frozen grids: `reveal_invariance_v1.json` (192), `goal_relative_v1.json` (192), `goal_reversal_v5.json` (32 cal + 192 story + 48 neutral = 272), `reveal_order_v1.json` + `goal_route_cross_v1.json` (192 ctrl + 384 story + 24 repeats = 600).
- **N1-1 (`reveal-order-invariance`) & N1-2 (`goal-relative`):** Sample `L0` + 7 depth-fraction layers spanning the proportional mid-band `f ∈ {0.36, 0.41, 0.46, 0.50, 0.55, 0.60, 0.64}` (deduplicated). Exact structural nulls asserted: `L0 == 0.500`, `pre_handover == 0.500`, `no_world == 0.500`.
  - *N1-1 Fork:* Universal causal-attention law if `primary_mid_cos < -0.35` and `primary_mid_acc < 0.10` across `31B/70B/72B`; inversion if `primary_mid_acc > 0.50` (`p < 0.05`).
  - *N1-2 Gate:* Emergence replicates cross-family if `primary_mid_acc >= 0.70` and permutation `p < 0.05`.
- **N1-3 (`goal_reversal_v5`):**
  - *Fork A (Prior Overcome):* `calibration == 32/32` AND/OR `domain_paraphrase_reversals >= 21/24` with `Δ_goal / |neutral| > 1.46`.
  - *Fork B (Autoregressive-Prior Bottleneck):* `|neutral|` remains large enough (`Δ_goal / |neutral| <= 1.46` or calibration `< 32/32`) that strict reversals stay `< 21/24` despite large positive `Δ_goal`.
- **N1-4 (`late-reveal-route-choice`):** Exact frozen all-gates criterion (`registered_all_gates_pass`, `control >= 12/16`, `story >= 22/32`, all 4 quadrants `> 0.50`, exact `p <= 0.05`, non-inferiority `CI95_low >= -0.15`, exact repeat drift check).

### Experiment N2 — `Absential v2` Cross-Family Scaling, Depth Plateau & Causal Bridge (`absential_v2_ndif.py`)
Frozen grids: `absential_v2.json` (SHA-256 `7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692`, 24 items × 3 arms) + `broad_corpus.json` (111 neutral passages for out-of-sample PCA-16 syntax residualization).
- **Stage 1 (Gate 0):** Teacher-forced length-normalized `pull = mean_logp(payoff) − mean_logp(mundane)` across `live`, `resolved`, `never_introduced`. Gate 0 PASS: `Δ_abs > 0`, exact sign-flip `p < 0.01`, `>= 18/24` positive, all 3 authors positive. Compare `Δ_abs` and `Δ_abs / Δ_topic` against Gemma-2 (`2B +0.0285 [3.5%] → 9B-it +0.1675 [21.7%] → 27B-it +0.2330 [34.8%]`).
- **Stage 2 (Depth Geometry & Neutral-PC Plateau):** Extract token `-1` at **10 pre-registered sites** (`L0`, `round(f * L)` for `f ∈ {0.15, 0.25, 0.35, 0.50, 0.60, 0.70, 0.80, 0.90}`, and pre-`final_norm` `L_max`). Report LOTO/LOAO paired accuracy, paired cosine, `cos(w_abs, w_topic)`, and out-of-sample `broad_corpus` PCA-16 residualized LOAO AUC (testing late-depth plateau at `L ≥ 75%` vs `9B`'s `0.706` and `27B`'s `0.876`).
- **Stage 3 (Causal `bridge_span` Patching):** Implant (`live → resolved`) & Erase (`resolved → live`) across **4 pre-registered depth fractions** `f ∈ {0.35, 0.50, 0.65, 0.80}` (for `L=80`: `[28, 40, 52, 64]`; for `L=60`: `[21, 30, 39, 48]`; for `L=64`: `[22, 32, 42, 51]`). Mandatory arms at every layer: `no_patch` (`== 0.0`), `same_item`, `wrong_item` (bijection: different author AND different absence type, end-aligned & per-position norm-matched), `pass_through` (at `final_norm`), and `4×` norm-matched Gaussian random controls.
  - *Fork A (Domain-General Tension Knob Persists/Strengthens):* At `65%` or `80%` depth, `wrong_item` implant or erase beats `random` (`exact p < 0.05`).
  - *Fork B (Tighter Entity-Specificity at 70B/72B):* `same_item` beats `random`, `pass_through`, and `wrong_item` (`p < 0.05`), while `wrong_item` fails to beat `random` across mid-late depths.

### Experiment N3 — `Law L9` Compositional `rotate` & Source-Specific Engine Patching (`rotate_l9_ndif.py`)
Frozen grid: `holonic_v2_rotated.json` (240 prompts, 40 domains × 6 rotations, 6 roles). Flagship models: `meta-llama/Llama-3.1-70B-Instruct` & `Qwen/Qwen2.5-72B-Instruct`.
- **Stage 1–2 (Extraction, Selector & Strict 3-Way Disjoint Law L9):** Extract 5 pre-registered layers (`L0` + `f ∈ {0.35, 0.50, 0.60, 0.75}`; for `L=80`: `[0, 28, 40, 48, 60]`). Run exact `evaluate_selector_and_l9_layer` (3-way disjoint 13-domain splits, zero kernel-algebra tautology; unit-tested on pure Gaussian noise `cos ≈ 0.000`). Confirm Law L9 if `cos(comp, direct)` achieves `>= 70%` of split-fold ceiling and beats `wrong_hop2`, `wrong_src`, `rev_order`, and `perm` at `p < 0.001`.
- **Stage 3 (NDIF Engine Patching):** 12 held-out domains × 6 pairs (`λ = 0.5`) at **2 pre-registered mid-late depths** (`f ∈ {0.50, 0.60}`; for `L=80`: `L40` and `L48`). Compare `relation`, `comp_l9_norm`, `wrong_src_nat` (all 5 wrong sources), `wrong_src_norm`, `role_only`, `4×` norm-matched `random`, `pass_through` (at `final_norm`), and `no_patch == 0.0`.
  - *Fork A (Source-Specific Crossover):* `rel_minus_wrong_norm > 0` (`p < 0.01`), `win_rel_vs_wrong_norm >= 0.65`, source-specific fraction `(rel − wrong_norm) / rel > 0.50`, and `rel_rank_sum < role_only_rank_sum`.
  - *Fork B (Shared-Target Dominance Persists):* `relation` and `comp_l9_norm` strongly beat `random` & `pass_through`, yet `wrong_norm` retains `>= 50%` of total generator lift.

---

## 4. Mandatory `INSTRUMENTS.md §7` Invariants & Hygiene

1. **Single `<bos>`:** Asserted on every raw and chat-rendered prompt (`_assert_one_bos`).
2. **Type-Safe Residual Resolution:** Inside every trace block, resolve decoder output via `o if isinstance(o, torch.Tensor) else o[0]`, never `o[0]`.
3. **Post-Softcap fp32 Logits:** Apply `final_logit_softcapping` when configured (`cap * tanh(logits / cap)`), cast to `float32` before `log_softmax`, assert `torch.isfinite`.
4. **Left-Padding & Shortest-Item Batch Parity (§7.2):** Read `tok.padding_side` back after setting `"left"`, index spans with explicit per-row attention-mask offsets, and verify batched-vs-single parity on the shortest item of the test batch in preflight.
5. **Moved-Candidates Assertion (§7.3):** Every patched NDIF batch verifies that every non-zero-patched sequence moves relative to `no_patch` (`assert_moved_candidates`) while `no_patch == 0.0`.
6. **Shard Checkpointing & Disk Hygiene:** Save compact JSON shard checkpoints per model/stage/domain under `research/narrative/results/ndif_frontier_70b/<tag>/` (temporary `.npz` residual caches cleaned up before commit).
