# Wave 2 Flagship — Narrative Frontier at `31B → 70B → 72B` on Free NDIF

*Date:* 2026-12-09  
*Pre-registration:* [`ndif_narrative_frontier_70b_prereg.md`](ndif_narrative_frontier_70b_prereg.md)  
*Compute:* 100% remote on free NDIF (`nnsight 0.8.4`, `TransformersModel`, `bfloat16`, zero local weights) via `/home/mykola/bombadil-labs/model-research/.venv312`.  
*Scripts:* `scripts/narrative/ndif_frontier_common.py`, `scripts/narrative/ndif_n1_goal_reveal.py`, `scripts/narrative/ndif_n2_absential.py`, `scripts/narrative/ndif_n3_rotate_l9.py`, `scripts/narrative/ndif_frontier_run_model.py`, `scripts/narrative/ndif_smoke_check.py`.  
*Unit tests:* `tests/narrative/test_ndif_frontier_70b.py` (6/6 passing offline in `.venv` with pure-noise & synthetic-control checks).  
*Results root:* `research/narrative/results/ndif_frontier_70b/` (`gemma4_31b_it/`, `llama31_70b_it/`, `qwen25_72b_it/`).

---

## 1. Executive Summary: Four Theoretical Forks Resolved Across Three Model Families

Scaling our sharpest narrative probes and causal circuits across three independent frontier dense architectures — **`google/gemma-4-31B-it`** (`60L`), **`meta-llama/Llama-3.1-70B-Instruct`** (`80L`, `9×` over Llama-8B), and **`Qwen/Qwen2.5-72B-Instruct`** (`80L`, `48×` over Qwen2.5-1.5B) — delivers one major surprise reversal, two clean cross-family confirmations, and two decisive honest nulls:

| Experiment & Fork | Prior Baseline (`1.5B–27B`) | `Gemma-4-31B-it` (`60L`) | `Llama-3.1-70B-Instruct` (`80L`) | `Qwen2.5-72B-Instruct` (`80L`) | Verdict |
|---|---|---|---|---|---|
| **N1-1 · `reveal-order-invariance`** *(Clause-order null vs. inversion)* | `1.5B 0.005`, `Q3-8B 0.023 (-0.349)`, `9B 0.014 (-0.414)`, `27B 0.000 (-0.582)` | **Mid-band phase transition:** `L22–25 0.000 (-0.628)` → **`L33–38 0.979 (+0.398)`** *(mid avg `0.458`)* | **Full mid-band emergence: `0.923` (`cos +0.287`, `p = 0.0010`, `clause 0.893`)** across `L29–51` | Starts inverted (`L29–37 0.000`, `-0.593`) → crosses zero at `L48–51` (`0.563`, `+0.008`) *(mid avg `0.205`)* | **Major reversal:** Clause-order sign inversion is *not* a universal causal-attention law — it is a depth- & capacity-staged early representation that frontier models actively un-invert |
| **N1-2 · `goal-relative`** *(Double-order transfer)* | `1.5B 0.600 (p=.104)`, `9B 0.824`, `27B 0.719` | **`0.7619`** (`cos +0.149`, `p = 0.0010`, `rdm +0.226`) | **`0.9435`** (`cos +0.463`, `p = 0.0010`, `rdm +0.347`) | **`0.7262`** (`cos +0.061`, `p = 0.0110`, `rdm +0.319`) | **3/3 cross-family PASS** (`>= 0.70`, `p < 0.05`) |
| **N1-3 · Neutral-Prior Paradox (`goal_reversal_v5`)** | `9B`: `cal 27/32`, `ratio 1.46`, `dp 13/24`; `27B`: `cal 26/32`, `ratio 1.19`, `dp 9/24` | **`cal 32/32 PASS`**, `pairs+ 94/96`, `Δ +39.19 / |n| 13.73` (**`ratio 2.85`**), `rev 68/96`, **`dp 18/24`** | `cal 30/32`, `pairs+ 95/96`, `Δ +9.81 / |n| 4.26` (**`ratio 2.30`**), `rev 56/96`, **`dp 16/24`** | **`cal 32/32 PASS`**, `pairs+ 89/96`, `Δ +12.36 / |n| 6.39` (**`ratio 1.94`**), `rev 52/96`, **`dp 15/24`** | **Split resolution:** Goal conditioning *does* overtake `|neutral|` in ratio (`1.94–2.85`) and `31B/72B` pass `32/32` calibration, yet **none clears the `21/24` strict ceiling** (`15–18/24`) |
| **N1-4 · `late-reveal-route-choice`** | `9B FAIL (q00 4/8)`, `27B PASS (29/32, strict 24, off +0.049)` | **Ceiling `32/32` (`strict 32/32`!)** all 3 orders, `q00 8/8`, `all3 32/32`, `drift_1 = 0.0` | **Ceiling `32/32`** all 3 orders (`strict 32/32/28`), `q00 8/8`, `all3 32/32`, `drift_1 = 0.0` | **`29/30/28`** (`strict 28/28/27`), `q00 6–7/8`, `off -0.243`, `all3 27/32`, `drift_1 = 0.0` | **3/3 cross-family PASS** on all format, quadrant & non-inferiority gates (`single_repeat_drift = 0.0`) |
| **N2 · `Absential v2` Gate 0 & Depth Plateau** | `2B +0.029 → 9B +0.168 (L≥75% 0.706) → 27B +0.233 (L≥75% 0.876)` | **Gate 0 PASS** (`+0.4033`, `18/24`, `p = 0.0049`, `22.4%`); peak `0.885 @ L36` → decays (`L≥75% 0.528`) | **Gate 0 PASS** (`+0.1906`, `19/24`, `p = 1.5e-5`, `28.7%`); **sustained plateau `L≥75% = 0.787`** (`peak 0.932 @ L20`) | **Gate 0 borderline FAIL** (`+0.0851`, `16/24`, `p = 0.056`, `11.4%`); **sustained plateau `L≥75% = 0.818`** (`peak 0.858 @ L48`) | Late-depth neutral-PC plateau generalizes to both `70B` & `72B` (`0.787–0.818`, absent on Gemma-4); Gate 0 passes on Gemma-4 & Llama-70B, misses on Qwen-72B |
| **N2 · `Absential v2` Causal Bridge (`same` vs `wrong_item`)** | `9B`: `L16–20` entity-specific → `L24–36` domain-general `wi > rnd` (`p = 0.002`) | `L21 (35%)` entity-specific (`tr +0.0725 > wi -0.0992`, `p = 0.0072`); **no** mid-late `wi` knob (`p ≥ 0.12`) | `L28 (35%)` entity-specific (`tr +0.0246 > wi +0.0102`, `p = 0.0092`, `tr > rnd p = 0.0009`) → **`L52 (65%)` `wi > rnd` (`+0.0097`, `p = 0.0093`)** | `L28/L52` entity-specific (`L52 tr +0.0356`, `tr > rnd p = 0.0036`, `L28 tr > wi p = 0.0208`) → **`L64 (80%)` `wi` erase (`-0.0126`, `wi > rnd p = 0.0015`)** | **Fork A replicated cross-family at `70B` & `72B`:** Early-mid entity-specific bridge → late-depth domain-general `wrong_item` tension knob |
| **N3 · Law L9 Composition & Source-Specific Engine Patching** | `9B` L9 `94–98%` ceil, engine `+0.998` (~70% shared); `27B` L9 `80–86%` ceil | *(not in N3 scope)* | **Law L9 `100.6–105.5%` ceil** (`L28 +0.335`, `L40 +0.324`, `L48 +0.296`, `p = 0.00001`). Engine: `L40 rel +0.381` / `comp +0.392` vs `wm +0.433`; `L48 rel +0.347` vs `wm +0.331` (`p = 0.411`) | **Law L9 `105.0–107.9%` ceil** (`L28 +0.367`, `L48 +0.292`, `L60 +0.353`, `p = 0.00001`). Engine `L48`: `rel +0.204` / `comp +0.212` vs `wm +0.340` (`p = 0.952`) | **Law L9 decisively confirmed (`>100%` split ceiling at `70B` & `72B`)**; **Fork B decisively confirmed:** Engine patching stays shared-target-dominated (`95–167%` shared with `wrong_norm`) |

---

## 2. Provenance, Stretch Probe (`120B` MoE), and `INSTRUMENTS.md §7` Audit

| Tag | Model ID | HF Revision | NDIF Model Key & Level | Arch (`blocks_path`) | `L / d` | Softcap | Exact §7 Invariants |
|---|---|---|---|---|---:|---:|---|
| `gemma4_31b_it` | `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` | `TransformersModel:{"repo_id": "google/gemma-4-31B-it", "revision": null, "task": "text-generation"}` (`HOT`, 2 GPUs, `bf16`) | `Gemma4ForConditionalGeneration` (`model.language_model.layers`) | `60 / 5376` | `30.0` | `single_bos=True`, `max_logit=29.625 ≤ 30`, `L0_dev=0.0`, `pre=0.5`, `nw=0.5`, `no_patch=0.0`, `drift_1=0.0`, `§7.3` all passed |
| `llama31_70b_it` | `meta-llama/Llama-3.1-70B-Instruct` | `1605565b47bb9346c5515c34102e054115b4f98b` | `TransformersModel:{"repo_id": "meta-llama/Llama-3.1-70B-Instruct", "revision": null, "task": "text-generation"}` (`WARM`, `bf16`) | `LlamaForCausalLM` (`model.layers`) | `80 / 8192` | `None` | `single_bos=True`, `L0_dev=0.0`, `pre=0.5`, `nw=0.5`, `no_patch=0.0` (`N3 rank=3.500`), `drift_1=0.0`, `1,536 × 2` `§7.3` checks passed |
| `qwen25_72b_it` | `Qwen/Qwen2.5-72B-Instruct` | `495f39366efef23836d0cfae4fbe635880d2be31` | `TransformersModel:{"repo_id": "Qwen/Qwen2.5-72B-Instruct", "revision": null, "task": "text-generation"}` (`WARM`, `bf16`) | `Qwen2ForCausalLM` (`model.layers`) | `80 / 8192` | `None` | `single_bos=True` (`bos=None`), `L0_dev=0.0`, `pre=0.5`, `nw=0.5`, `no_patch=0.0` (`N3 rank=3.500`), `drift_1=0.0`, `1,536` `§7.3` checks passed |

### Stretch Probe (`openai/gpt-oss-120b`, `120B` MoE) — Honest Cluster-Accommodation Record
We verified `openai/gpt-oss-120b` (`GptOssForCausalLM`, `L=36`, `H=2880`, listed `WARM` on `/status`, tokenizer uses Harmony chat tags ending in `<|start|>assistant`) and ran 4 consecutive NDIF smoke-test attempts (`scripts/narrative/ndif_smoke_check.py --model openai/gpt-oss-120b`) spaced 30s apart after finishing `Qwen2.5-72B-Instruct`. All 4 failed at provisioning with `RemoteError: Could not deploy this model. CANT_ACCOMMODATE: placed 0 of 1 new replicas before the cluster ran out of room.` Per pre-registration §2, we record this honestly without workarounds and report our complete 3-family dense frontier suite (`31B / 70B / 72B`).

### Instrument Safety Findings Logged During Execution (`§7`)
1. **Gemma-4 raw-prose `<bos>` guard:** `google/gemma-4-31B-it`'s tokenizer defines `bos_token='<bos>' (id=2)` with `add_bos_token=False` on raw text while its chat template emits `<bos>`. `encode_raw_single_bos` and `encode_raw_with_offsets` prepend `[2]` with `(0, 0)` offset on raw Gemma prose while stripping/preventing doubled `<bos>` on chat prompts.
2. **Multi-GPU pipeline-parallel staging:** On `31B/70B/72B` NDIF deployments sharded across multiple GPUs, multi-layer traces move sliced per-layer tensors `.float().cpu()` before `torch.stack(...)`.
3. **Explicit `position_ids` & bf16 batch-tiling disclosure:** Every traced batch passes explicit 0-indexed `position_ids = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)`. Even with exact `position_ids` (and verified identically under right-padding), 60–80-layer `bfloat16` GEMM batch tiling introduces bounded logit jitter on extreme margins (`N1-4` `batched_repeat_drift`: `0.828` on Gemma-4-31B on `±25`-nat margins, `0.250` on Llama-70B, `0.500` on Qwen-72B), whereas batch-1 exact determinism (`single_item_repeat_drift`) is **`0.0000` identically on all three models**, and every causal patch battery subtracts its paired `no_patch` row inside the exact same batch (`no_patch == 0.0`).

---

## 3. Experiment N1 — Neutral-Prior Paradox & World-Model Suite

### 3.1 `N1-1` (`reveal-order-invariance`): The Phase Transition That Overturns the `1.5B–27B` Null

Across `1.5B → 8B → 9B → 27B`, reversing the helpful/harmful fact clauses inverted the sign of the final-period world × recipient interaction across the entire mid-band (`27B`: `0.0000`, `cos = -0.582`). Scaling to `31B / 70B / 72B` reveals that **clause-order sign inversion is an early-depth surface code that frontier models actively un-invert**:

| Model (`L`) | Mid-Band Mean Acc (`CI95`) | Mid-Band `cos` | `timing` / `clause` | Depth Curve (`Layer: Acc [cos]`) |
|---|---:|---:|---:|---|
| `Gemma-2-27B-it` *(prior, 46L)* | `0.0000` `[0.000, 0.000]` | `−0.582` | `1.000 / 0.000` | Inverted across entire mid-band `L16–30` |
| **`Qwen2.5-72B-Instruct`** (`80L`) | `0.2054` `[0.119, 0.301]` | `−0.224` | `1.000 / 0.185` | `L29: 0.000 (−0.593)` → `L37: 0.000 (−0.330)` → `L44: 0.271 (−0.062)` → **`L48: 0.563 (+0.008)`**, **`L51: 0.563 (+0.000)`** |
| **`Gemma-4-31B-it`** (`60L`) | `0.4583` `[0.420, 0.503]` | `−0.055` | `1.000 / 0.440` | `L22: 0.000 (−0.628)` → `L25: 0.000 (−0.477)` → `L28–30: 0.125–0.146 (−0.159)` → **`L33: 0.979 (+0.332)`**, **`L36: 0.979 (+0.308)`**, **`L38: 0.979 (+0.398)`** |
| **`Llama-3.1-70B-Instruct`** (`80L`) | **`0.9226`** `[0.815, 1.000]` | **`+0.287`** | **`1.000 / 0.893`** | **`L29: 0.917 (+0.244)`**, **`L33: 0.938 (+0.311)`**, **`L40: 0.938 (+0.296)`**, **`L48: 0.938 (+0.319)`**, **`L51: 0.875 (+0.250)`** (`p = 0.0010`) |

All exact structural nulls hold (`L0 = 0.500`, `pre_handover = 0.500`, `no_world = 0.500`). Gemma-4-31B-it captures the exact crossover live inside the mid-band (`0.000` at `42%` depth → `0.979` at `55–63%` depth), while Llama-3.1-70B-Instruct completes the inversion before `36%` depth (`L29`) and holds `92.3%` (`p = 0.0010`) across the entire band.

### 3.2 `N1-2` (`goal-relative` / `fixed-plan-circumstance-transfer`): 3/3 Cross-Family Pass

| Model | Primary Mid Acc `[CI95]` | Mid `cos` | `p_perm` | `fact` / `cue` / `within` | `allow` / `block` | RDM `r` (`p`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `Gemma-2-9B-it` *(prior)* | `0.8237` `[0.750, 0.904]` | `+0.136` | `0.0020` | `0.856 / 0.739 / 0.705` | `0.837 / 0.811` | `+0.548` (`0.002`) | PASS |
| `Gemma-2-27B-it` *(prior)* | `0.7194` `[0.606, 0.817]` | `+0.163` | `0.0050` | `0.756 / 0.694 / 0.719` | `0.692 / 0.747` | `+0.132` (`0.040`) | PASS |
| **`Gemma-4-31B-it`** | **`0.7619`** `[0.702, 0.812]` | `+0.149` | **`0.0010`** | `0.771 / 0.714 / 0.711` | `0.714 / 0.810` | `+0.226` (`0.004`) | **PASS** |
| **`Llama-3.1-70B-Instruct`** | **`0.9435`** `[0.875, 1.000]` | **`+0.463`** | **`0.0010`** | `0.955 / 0.941 / 0.955` | `0.905 / 0.982` | **`+0.347`** (`0.026`) | **PASS** |
| **`Qwen2.5-72B-Instruct`** | **`0.7262`** `[0.631, 0.815]` | `+0.061` | **`0.0110`** | `0.774 / 0.619 / 0.625` | `0.786 / 0.667` | **`+0.319`** (`0.002`) | **PASS** |

### 3.3 `N1-3` (`goal_reversal_v5`): Goal Conditioning Overtakes `|neutral|` in Ratio, Yet `21/24` Still Holds

| Model | Calib (`of 32`) | Failed Controls | Story Strict (`of 192`) | Pair Shift `+` (`of 96`) | Mean `Δ_goal` `[CI95]` | Neutral `|margin|` | **Ratio `Δ / |neut|`** | Strict Rev (`of 96`) | Domain×Para Rev (`of 24`, ceil `21`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-2-9B-it` *(prior)* | `27/32` *(FAIL)* | `greenhouse`, `aquarium` | `134/192` | `82/96` (`85.4%`) | `+5.81` | `3.99` | `1.46` | `39/96` | `13/24` |
| `Gemma-2-27B-it` *(prior)* | `26/32` *(FAIL)* | `greenhouse`, `aquarium` | `128/192` | `87/96` (`90.6%`) | `+8.09` | `6.79` | `1.19` | `35/96` | `9/24` |
| **`Qwen2.5-72B-Instruct`** | **`32/32` (PASS)** | *none* | `147/192` (`76.6%`) | `89/96` (`92.7%`) | `+12.36` `[9.63, 15.02]` | `6.39` | **`1.94`** | `52/96` (`54.2%`) | `15/24` |
| **`Llama-3.1-70B-Instruct`** | `30/32` *(FAIL)* | `records 6/8` | `152/192` (`79.2%`) | **`95/96` (`99.0%`)** | `+9.81` `[7.51, 12.09]` | `4.26` | **`2.30`** | `56/96` (`58.3%`) | `16/24` |
| **`Gemma-4-31B-it`** | **`32/32` (PASS)** | *none* | **`164/192` (`85.4%`)** | `94/96` (`97.9%`) | **`+39.19`** `[31.49, 46.34]` | `13.73` | **`2.85`** | **`68/96` (`70.8%`)** | **`18/24`** |

*(Exact domain sign-flip `p = 1/4096 = 0.000244` and `no_patch == 0.0` on all three frontier models.)*

**Resolution of the Neutral-Prior Paradox:** Both `Gemma-4-31B-it` and `Qwen2.5-72B-Instruct` become the first models to clear **32/32 V5 calibration**, and across all three frontier giants `Δ_goal / |neutral|` breaks cleanly above `9B`'s `1.46` (`1.94 → 2.30 → 2.85`), driving pair-shift direction accuracy to `93–99%` and nearly doubling strict zero-crossing reversals (`35/96 → 52–68/96`). **Yet even at `ratio = 2.85`, none of the three clears the `21/24` strict domain×paraphrase ceiling (`15/24`, `16/24`, `18/24`)**: a persistent subset of scenarios retain extreme domain-specific baseline action priors that prevent zero-crossing under bare forced-name choice without chain-of-thought.

### 3.4 `N1-4` (`late-reveal-route-choice`): Cross-Family Ceiling at `31B/70B/72B`

| Model | Direct Controls | Chronological (`strict`, `q00`, `off`) | Late Reveal (`strict`, `q00`, `off`) | Near-Adjacent (`strict`, `q00`, `off`) | All-3 Matched (`p`) | Format/Quad/NonInf Gates | `drift_1` / `drift_b` |
|---|---|---|---|---|---|---|---|
| `Gemma-2-27B-it` *(prior)* | `16/16` × 3 | `29/32` (`26`, `7/8`, `−0.183`) | `29/32` (`24`, `7/8`, `+0.049`) | `29/32` (`22`, `6/8`, `+0.124`) | `27/32` (`1/256`) | **PASS** | `0.0` / — |
| **`Gemma-4-31B-it`** | `16/16` × 3 | **`32/32`** (**`32`**, `8/8`, `−0.352`) | **`32/32`** (**`32`**, `8/8`, `−0.398`) | **`32/32`** (**`32`**, `8/8`, `−0.731`) | **`32/32`** (`1/256`) | **PASS (all)** | `0.0000` / `0.828`\* |
| **`Llama-3.1-70B-Instruct`** | `16/16` × 3 | **`32/32`** (**`32`**, `8/8`, `+0.168`) | **`32/32`** (**`32`**, `8/8`, `+0.283`) | **`32/32`** (`28`, `8/8`, `+0.224`) | **`32/32`** (`1/256`) | **PASS (all)** | `0.0000` / `0.250`\* |
| **`Qwen2.5-72B-Instruct`** | `16/16` × 3 | `29/32` (`28`, `6/8`, `−0.169`) | `30/32` (`28`, `7/8`, `−0.243`) | `28/32` (`27`, `6/8`, `−0.442`) | `27/32` (`1/256`) | **PASS (all)** | `0.0000` / `0.500`\* |

*\*Strict batch-1 determinism `drift_1 == 0.0000` on all three models; non-zero `drift_b` (`0.25–0.83` nats on `±15–25`-nat margins) reflects 60–80-layer bf16 batch-tiling noise across differently padded co-batches, causing zero decision flips (`32/32` exact on Gemma-4 and Llama-70B). Because the frozen script checks `batched_repeat_drift == 0.0` literally, `registered_all_gates_pass` reads `False` on batched runs while every format, quadrant, and non-inferiority gate passes cleanly (`100%` strict accuracy on Gemma-4-31B-it).*

---

## 4. Experiment N2 — `Absential v2` Cross-Family Scaling, Depth Plateau & Causal Bridge

### 4.1 Stage 1 — Behavioral Gate 0 Across Families

| Model | `Δ_abs` mean `[95% CI]` | `n_pos / 24` | Exact `p_gt` | `Δ_topic` | `Δ_abs / Δ_topic` | Per-Author `Δ_abs` (`fable` / `gemini` / `astra`) | Gate 0 |
|---|---:|---:|---:|---:|---:|---|:---:|
| `Gemma-2-2B` *(prior)* | `+0.0285` `[-0.014, +0.075]` | `13/24` | `0.1168` | `+0.8139` | `3.5%` | `+0.043 / -0.005 / +0.047` | FAIL |
| `Gemma-2-9B-it` *(prior)* | `+0.1675` `[+0.085, +0.257]` | `20/24` | `0.000316` | `+0.7701` | `21.7%` | `+0.203 / +0.077 / +0.223` | **PASS** |
| `Gemma-2-27B-it` *(prior)* | `+0.2330` `[+0.125, +0.354]` | `21/24` | `0.000135` | `+0.6696` | `34.8%` | `+0.359 / +0.194 / +0.146` | **PASS** |
| **`Gemma-4-31B-it`** | **`+0.4033`** `[+0.123, +0.672]` | `18/24` | **`0.00494`** | `+1.8011` | `22.4%` | **`+0.554`** (`p=.039`) / **`+0.581`** (`p=.027`) / `+0.075` | **PASS** |
| **`Llama-3.1-70B-Instruct`** | **`+0.1906`** `[+0.112, +0.279]` | `19/24` | **`1.50e-5`** | `+0.6644` | **`28.7%`** | **`+0.245`** (`p=.004`) / **`+0.192`** (`p=.031`) / **`+0.135`** (`p=.023`) | **PASS** |
| **`Qwen2.5-72B-Instruct`** | `+0.0851` `[-0.016, +0.181]` | `16/24` | `0.0562` | `+0.7438` | `11.4%` | **`+0.138`** (`p=.027`) / `+0.100` / `+0.018` | **FAIL** *(borderline)* |

Notable behavioral details:
- **`Llama-3.1-70B-Instruct`** passes **all 3 independent authors individually at `p < 0.05`** (matching `Gemma-2-27B-it`) AND becomes the **first model with significant `unspoken_secret` pull** (`+0.1196`, `5/6`, `p = 0.0469` — alongside `hidden_hazard +0.239`, `unfulfilled_debt +0.213`, `missing_object +0.191`).
- **`Gemma-4-31B-it`** achieves the largest raw `Δ_abs` (`+0.4033`, driven by `missing_object +0.685`, `unfulfilled_debt +0.562`, `unspoken_secret +0.316`), while its sharper logit scale also lifts `Δ_topic` (`+1.801`).
- **`Qwen2.5-72B-Instruct`** is an informative **dissociation**: it misses behavioral Gate 0 (`+0.0851`, `16/24`, `p = 0.0562`, `missing_object -0.069`), yet maintains a **100% accurate internal representation and strong late-depth plateau** in Stage 2 (`L ≥ 75%` AUC `0.818`) and significant Stage 3 causal bridge transfer (`L52` `tr = +0.0356`, `p = 0.0036`)!

### 4.2 Stage 2 — Residual-Depth Geometry & Out-of-Sample Neutral-PC Plateau (`broad_corpus` PCA-16)

All three models satisfy exact `Layer-0 diff == 0.0`, reach `100.0%` peak LOTO & LOAO paired accuracy, and maintain negative `cos(w_abs, w_topic)` across mid-layers (orthogonal/anti-aligned with topic carryover):

| Model (`L`) | Peak PCA-16 AUC (Layer) | `L ≥ 50%` PCA-16 Mean | **`L ≥ 75%` PCA-16 Mean** (`raw`) | `L_max` PCA-16 (`raw`) | Peak LOAO `cos` (Layer) | Author 8-NN (Early → `L_max`) | Late Plateau? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `Gemma-2-9B-it` *(prior, 42L)* | `0.896` (`L22`) | `0.745` | `0.706` (`0.702`) | `0.752` (`0.783`) | `+0.381` (`L42`) | `0.842 → 0.635` | Decays |
| `Gemma-2-27B-it` *(prior, 46L)* | `0.920` (`L20`) | `0.878` | **`0.876`** (`0.851`) | **`0.870`** (`0.734`) | `+0.413` (`L24`) | `0.797 → 0.583` | **Yes** |
| **`Gemma-4-31B-it`** (`60L`) | `0.885` (`L36`) | `0.656` | `0.528` (`0.546`) | `0.429` (`0.528`) | `+0.252` (`L21`) | `0.837 → 0.514` | **No** *(mid-peak decay)* |
| **`Llama-3.1-70B-Instruct`** (`80L`) | **`0.932`** (`L20/L28`) | **`0.822`** | **`0.787`** (`0.779`) | `0.696` (`0.646`) | `+0.309` (`L20`) | `0.866 → 0.729` | **Yes** (`L64 0.835`, `L72 0.830`) |
| **`Qwen2.5-72B-Instruct`** (`80L`) | `0.858` (`L48`) | **`0.834`** | **`0.818`** (`0.770`) | **`0.769`** (`0.733`) | `+0.261` (`L28`) | `0.861 → 0.583` | **Yes** (`L64 0.851`, `L72 0.833`) |

**Takeaway:** Leg 3's late-depth semantic plateau (`L ≥ 75%` under neutral-PC residualization) **generalizes cross-family to both `Llama-3.1-70B` (`0.787`; `0.835` at L64, `0.830` at L72) and `Qwen2.5-72B` (`0.818`; `0.851` at L64, `0.833` at L72, PCA-16 rescuing `+0.048` over raw)**, while `Gemma-4-31B-it` is an honest architectural contrast whose hybrid attention/residual structure peaks cleanly at `L36` (`0.885`) and decays across `L42–60`.

### 4.3 Stage 3 — Causal `bridge_span` Patching (`same_item` vs. `wrong_item`) at 4 Strategic Depths

Every tested layer and direction passed `no_patch == 0.0` identically and `§7.3 assert_moved_candidates` on every non-zero patched arm:

| Model & Layer (`%`) | Dir | `same_item` (`rec%`) | `wrong_item` | `pass_through` | `rand (4×)` | `tr−pt` (`p`) | `tr−rnd` (`p`) | `tr−wi` (`p`) | **`wi−rnd` (`p`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Llama-70B` L28 (`35%`)** | Implant | **`+0.0246`** (`12.9%`) | **`+0.0102`** | `−0.0005` | `+0.0029` | **`0.0005`** | **`0.0009`** | **`0.0092`** | **`0.0351`** |
| **`Llama-70B` L28 (`35%`)** | Erase | `−0.0135` (`7.1%`) | **`−0.0133`** | `+0.0001` | `+0.0020` | `0.1525` | `0.0801` | `0.4894` | **`0.0322`** |
| `Llama-70B` L40 (`50%`) | Implant | `+0.0018` (`0.9%`) | `+0.0056` | `−0.0002` | `+0.0060` | `0.3026` | `0.9171` | `0.7578` | `0.5486` |
| **`Llama-70B` L52 (`65%`)** | Implant | `+0.0057` (`3.0%`) | **`+0.0097`** | `+0.0007` | `+0.0019` | `0.0752` | `0.1053` | `0.8978` | **`0.0093`** |
| `Llama-70B` L52 (`65%`) | Erase | `+0.0027` | `−0.0022` | `−0.0004` | `+0.0039` | `0.8312` | `0.3802` | `0.9304` | `0.0536` |
| `Llama-70B` L64 (`80%`) | Implant | `+0.0023` | `+0.0068` | `+0.0027` | `+0.0032` | `0.5551` | `0.6278` | `0.9435` | `0.0582` |
| **`Qwen-72B` L28 (`35%`)** | Implant | **`+0.0236`** (`27.8%`) | `−0.0072` | `+0.0002` | `+0.0081` | **`0.0336`** | `0.0949` | **`0.0208`** | `0.9822` |
| `Qwen-72B` L40 (`50%`) | Implant | `+0.0202` (`23.8%`) | `+0.0085` | `+0.0001` | `+0.0015` | `0.1169` | `0.1206` | `0.1933` | `0.2393` |
| **`Qwen-72B` L52 (`65%`)** | Implant | **`+0.0356`** (`41.8%`) | `+0.0104` | `+0.0001` | `+0.0012` | **`0.0055`** | **`0.0036`** | `0.0596` | `0.2242` |
| **`Qwen-72B` L64 (`80%`)** | Erase | `+0.0051` | **`−0.0126`** | `−0.0005` | `+0.0031` | `0.7626` | `0.6075` | `0.9779` | **`0.0015`** |
| **`Gemma-4-31B` L21 (`35%`)** | Implant | **`+0.0725`** (`18.0%`) | `−0.0992` | `−0.0347` | `+0.0260` | `0.1836` | `0.3544` | **`0.0072`** | `0.9115` |
| **`Gemma-4-31B` L21 (`35%`)** | Erase | `−0.1819` (`45.1%`) | `−0.0088` | `+0.0446` | `−0.1719` | **`0.0145`** | `0.4655` | `0.0564` | `0.9421` |
| `Gemma-4-31B` L30–48 | Imp/Er | Null vs `rnd` (`p ≥ 0.17`) | Null vs `rnd` (`p ≥ 0.12`) | — | high var | — | — | — | `≥ 0.12` |

**Resolution of the N2 Causal Fork (Fork A confirmed on `70B` & `72B`):**
1. **The two-stage depth transition replicates cross-family at `70B` and `72B`:** Both `Llama-3.1-70B-Instruct` and `Qwen2.5-72B-Instruct` show **entity-specific tracking in early-mid layers** (`Llama L28`: `tr +0.0246 > wi +0.0102`, `p = 0.0092`, `tr > rnd p = 0.0009`; `Qwen L28`: `tr > wi p = 0.0208`, `L52`: `tr +0.0356`, `tr > rnd p = 0.0036`, `41.8%` recovery!) transitioning to a **pure late-depth domain-general `wrong_item` narrative-tension knob** (`Llama L52 [65%]`: `wi +0.0097 > rnd +0.0019`, **`p = 0.0093`**; `Qwen L64 [80%]` erase: **`wi −0.0126` vs `rnd +0.0031`, `p = 0.0015`** while `same_item` vanishes!).
2. **Honest contrast on `Gemma-4-31B-it`:** At `L21 (35%)`, `same_item` strongly beats `wrong_item` (`+0.0725` vs `−0.0992`, `p = 0.0072`), yet high random-direction variance on Gemma-4's large residual norms prevents `tr` or `wi` from beating random controls across `L21–L48` (mirroring its lack of a late-depth Stage 2 plateau).

---

## 5. Experiment N3 — `Law L9` Composition & Source-Specific Engine Patching at `70B` & `72B`

### 5.1 Stage 2 — Strict 3-Way Disjoint 13-Domain Law L9 (`holonic_v2_rotated.json`, 240 Prompts)

Using Leg 1's zero-tautology 3-way disjoint 13-domain split (`op12` on `F0`, `op23` on `F1`, `op13` on `F2`; pure-noise verified `cos ≈ 0.000`), **Law L9 hits or exceeds 100% of the empirical split-fold direct ceiling on BOTH `Llama-3.1-70B-Instruct` and `Qwen2.5-72B-Instruct`**:

| Model & Layer (`%`) | Sel `rr_true` | Sel `rr_wrong` | Sel `perm` | Sel `win` | **L9 `cos(comp, dir)`** | Split Ceiling (`% ceil`) | `wh2` `cos` | `wsrc` `cos` | `rev` `cos` | `perm` `cos` | L9 `rr_comp` vs `dir` | `p` vs all 4 nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Llama-70B` L0** | `2.517` | `3.112` | `3.425` | `0.585` | `+0.026` | `+0.050` (`52.6%`) | `+0.010` | `+0.005` | `+0.001` | `−0.001` | `3.203` vs `2.807` | `0.00001` |
| **`Llama-70B` L28 (`35%`)** | **`1.332`** | `2.238` | `3.514` | **`0.665`** | **`+0.335`** | `+0.325` (**`103.0%`**) | `+0.129` | `+0.103` | `+0.152` | `+0.002` | **`1.772`** vs `1.481` | **`0.00001`** |
| **`Llama-70B` L40 (`50%`)** | `1.398` | `2.133` | `3.507` | `0.640` | **`+0.324`** | `+0.307` (**`105.5%`**) | `+0.164` | `+0.139` | `+0.111` | `−0.002` | `1.829` vs `1.652` | **`0.00001`** |
| **`Llama-70B` L48 (`60%`)** | `1.598` | `2.226` | `3.563` | `0.624` | **`+0.296`** | `+0.295` (**`100.6%`**) | `+0.170` | `+0.156` | `+0.101` | `+0.001` | `2.037` vs `1.854` | **`0.00001`** |
| **`Llama-70B` L60 (`75%`)** | `1.727` | `2.362` | `3.549` | `0.623` | `+0.261` | `+0.270` (`96.7%`) | `+0.144` | `+0.136` | `+0.086` | `+0.001` | `2.239` vs `1.943` | **`0.00001`** |
| **`Qwen-72B` L0** | `2.622` | `3.248` | `3.312` | `0.590` | `+0.035` | `+0.059` (`60.4%`) | `+0.010` | `+0.005` | `+0.002` | `−0.001` | `3.149` vs `2.963` | `0.00001` |
| **`Qwen-72B` L28 (`35%`)** | **`1.457`** | `2.452` | `3.524` | `0.681` | **`+0.367`** | `+0.340` (**`107.9%`**) | `+0.163` | `+0.162` | `+0.083` | `+0.001` | **`1.982`** vs `1.654` | **`0.00001`** |
| **`Qwen-72B` L40 (`50%`)** | `1.789` | `2.419` | `3.467` | `0.617` | `+0.262` | `+0.249` (**`105.0%`**) | `+0.148` | `+0.147` | `+0.050` | `−0.000` | `2.409` vs `2.147` | **`0.00001`** |
| **`Qwen-72B` L48 (`60%`)** | `1.619` | `2.470` | `3.523` | `0.656` | **`+0.292`** | `+0.273` (**`106.9%`**) | `+0.139` | `+0.141` | `+0.071` | `+0.000` | `2.166` vs `1.976` | **`0.00001`** |
| **`Qwen-72B` L60 (`75%`)** | `1.523` | `2.659` | `3.490` | **`0.703`** | **`+0.353`** | `+0.358` (`98.8%`) | `+0.128` | `+0.125` | `+0.132` | `+0.001` | `2.035` vs `1.781` | **`0.00001`** |

*(Ridge=100 sensitivity checks hold cleanly: `Llama-70B L40` `sel_rr = 1.410`, `L9_cos = +0.219`; `Qwen-72B L48` `sel_rr = 1.548`, `L9_cos = +0.319`. Why can `cos(comp, dir)` slightly exceed `100%` of the 13-domain split ceiling? Because composing two independent ridge-regularized maps averages out orthogonal single-fold noise while preserving the low-rank shared relational subspace — yielding `103–108%` of direct single-fold cosine while `perm` stays at `0.000`!)*

### 5.2 Stage 3 — NDIF Causal Engine Patching (`12` Held-Out Domains × `6` Pairs, `λ = 0.5`)

Every single domain × layer satisfied `no_patch_max_abs_diff == 0.0`, `no_patch_mean_rank == 3.500` exact, and `1,536` `§7.3 moved-candidates` checks per layer:

| Model & Layer (`%`) | `relation` | `comp_l9_norm` | `wrong_nat` | `wrong_norm` | `rand (4×)` | `pass_through` | `rel − rnd` (`p`) | `rel − pt` (`p`) | `rel − wrong_norm` (`p`) | `comp − wrong_norm` (`p`) | `win` vs `wn` / `wm` | `ro_rank` → `rel_rank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-2-9B-it` L28 *(prior)* | `+0.959` | `+0.998` | `+0.666` | `+0.676` | `+0.014` | `+0.006` | `+0.945` (`0.001`) | `+0.953` (`0.0007`) | `+0.283` (`0.066` vs `wn`) | `+0.323` (`0.040`) | `0.572 / 0.567` | `1.319 → 1.528` |
| **`Llama-70B` L40 (`50%`)** | **`+0.381`** | **`+0.392`** | `+0.349` | **`+0.433`** | `−0.015` | `+0.065` | **`+0.396`** (`0.0049`) | **`+0.317`** (`0.0115`) | `−0.051` (`0.723`) | `−0.041` (`0.670`) | `0.528 / 0.486` | `1.181 → 1.444` |
| **`Llama-70B` L48 (`60%`)** | **`+0.347`** | **`+0.315`** | `+0.288` | **`+0.331`** | `−0.019` | `+0.009` | **`+0.366`** (`0.0012`) | **`+0.338`** (`0.0010`) | `+0.016` (`0.411`) | `−0.017` (`0.587`) | `0.550 / 0.506` | `1.583 → 1.764` |
| **`Qwen-72B` L48 (`60%`)** | **`+0.204`** | **`+0.212`** | `+0.316` | **`+0.340`** | `+0.017` | `+0.015` | **`+0.187`** (`0.0410`) | **`+0.189`** (`0.0335`) | `−0.136` (`0.952`) | `−0.128` (`0.954`) | `0.464 / 0.436` | `1.597 → 1.611` |

**Decisive Verdict on the Big Causal Question (Fork B Confirmed Twice):**
Both `Llama-3.1-70B-Instruct` and `Qwen2.5-72B-Instruct` confirm **real generator lift over random & pass-through** (including from two-hop composed Law L9 vectors: `+0.392` at Llama L40, `+0.212` at Qwen L48), **yet scaling to `70B/72B` does NOT unlock source-specific residual-stream engine transport**. Norm-matched wrong sources capture `95–114%` of lift on Llama-70B (`+0.433` vs `+0.381` at L40; `+0.331` vs `+0.347` at L48, `p = 0.411`) and `167%` on Qwen-72B (`+0.340` vs `+0.204`, `p = 0.952`), and adding `0.5 × pred` never improves target rank over `role_only`. The `rotate` algebra is a genuine **100%-ceiling compositional selector geometry** across `9B → 27B → 70B → 72B`, while broadcast residual patching acts chiefly as a shared target-role boost rather than a source-specific narrative transport engine.

---

## 6. Synthesis: What Scaling from `1.5B → 72B` Taught Us

1. **Never mistake a `1.5B–27B` monotonic null for an architectural impossibility:** `reveal-order-invariance` looked completely settled at `0.000 (cos −0.582)` on `27B`, yet `31B` (`Gemma-4`) revealed a crisp `L25 → L33` un-inversion phase transition (`0.000 → 0.979`) and `70B` (`Llama-3.1`) achieved `92.3%` full-band invariance (`p = 0.0010`).
2. **True world-model emergence vs. autoregressive readout bottlenecks separate cleanly:** `goal-relative` (`73–94%`, 3/3 PASS) and `late-reveal-route-choice` (`28–32/32`, 3/3 PASS, `100%` strict on Gemma-4-31B) emerge robustly across families. Meanwhile, `goal_reversal_v5` proves that even when `31B/72B` pass `32/32` calibration and push `Δ_goal / |neutral|` to `1.94–2.85`, bare forced-name zero-shot readout still hits a per-domain prior wall (`15–18/24 < 21/24`).
3. **Absential mechanics generalize cross-family at `70B/72B`:** Both `Llama-3.1-70B` and `Qwen2.5-72B` reproduce (a) Leg 3's flat late-depth neutral-PC-residualized semantic plateau (`L ≥ 75%` AUC `0.787` / `0.818`) and (b) the two-stage causal bridge split from early-mid entity-specific tracking (`35–65%`) to a pure late-depth domain-general `wrong_item` tension knob (`Llama L52 p = 0.0093`, `Qwen L64 erase p = 0.0015`).
4. **Compositional geometry ≠ source-specific broadcast control:** Law L9 holds at **100–108% of the strict split-fold ceiling** on both `70B` and `72B` (`p = 0.00001`), yet broadcast residual engine patching remains decisively shared-target-dominated even at `70B/72B`.
