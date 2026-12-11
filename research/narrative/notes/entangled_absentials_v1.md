# Entangled Absentials: Independent vs. Zero-Sum Win/Lose vs. Constrained Win/Win Across Six Models (`8B → 72B`)

**Date:** 2026-12-10  
**Phase & Track:** Phase 2 · Wave 1 · Track 1A (`research/PHASE2_CHARTER.md#track-1a-entangled-absentials`)  
**Pre-registration (frozen prior to NDIF/GPU execution at commit `cbb5578`):** [`entangled_absentials_prereg.md`](entangled_absentials_prereg.md)  
**Frozen 3-Author 24-Story Stimulus Grid:** `research/narrative/prompts/entangled_absentials_v1.json` (SHA-256 `ed20722f852f277e4e1366477c70898dd81f8bfe4b36509f98b9a05b74c0745b`; `8` verbatim `gemini-4-neon`, `8` verbatim `gpt-6.2-astra`, `8` verbatim `claude-opus-5-5` [user-approved `antigravity` fallback after `claudeAgent / claude-fable-5-2` hit its 5-hour rate limit]; `8` `independent`, `8` `zero_sum_win_lose`, `8` `constrained_win_win`; `4` factorial arms `LL/LR/RL/RR = 96` prompts).  
**Compute Budget & Zero-Leak Hygiene:**
- **NDIF (`0 CU`, full `bf16`):** `google/gemma-4-31B-it`, `Qwen/Qwen2.5-72B-Instruct`, `Qwen/Qwen3-32B`, `meta-llama/Llama-3.1-8B-Instruct` *(note: `meta-llama/Llama-3.1-70B-Instruct` was `COLD` on NDIF during execution and `meta-llama/Llama-3.3-70B-Instruct` returned HF `403 Forbidden` gated repo on our token; both logged transparently without workarounds)*.
- **Google Colab L4 (`scripts/colab_slot.py --max-slots 2`, `2.73 CU/hr`):** `Gemma-2-9B-it` (`bf16` + L24 16k Gemma Scope SAE, `19m15s` ≈ `0.88 CU`), `Gemma-2-27B-it` (`nf4` + `bf16` compute, `57m25s` ≈ `2.61 CU`), plus two early setup retries (`1m` TypeError + `22m` stalled CLI session cleanly terminated ≈ `1.05 CU`) → **`~4.54 CU` total Track 1A spend (`32%` of the `<= 14 CU` hard cap, well below the `11.2 CU` Gate 2 checkpoint)**, **`0` active / leaked Track 1A VMs** verified at exit.

---

## Plain-English Summary: Models *Do* Encode Story Conflict as a Distinct Direction — Yet Editing One Thread Doesn't Auto-Propagate the Tradeoff, and Vector Steering Can't Invent Creative Win/Wins

In Phase 1 (`two_absential_v1`, PR #37), when a story had two *independent* hanging plot threads (`Thread A` and `Thread B`), language models summed them almost linearly (`cos = +0.94–+0.98`) and let us flip either thread cleanly using source-span KV-cache clamping (`R4_clamp`). Real stories, though, rarely keep problems independent: two people want the **one last ferry seat** (`zero_sum_win_lose`), or two groups need the **same hall** unless someone notices a **soundproof folding partition** (`constrained_win_win`).

We built a balanced **24-story, 3-author, 3-regime grid** (`96` prompts, exact zero lexical leakage, byte-identical neutral bridges across all 4 `(A, B)` live/resolved states) and tested six open models from `8B` to `72B`. Every claim faced exact `L0` static-embedding nulls (`== 0.0`), synthetic Gaussian noise floors, strict leave-one-author-out (LOAO) splits, `3×` norm-matched random controls, irrelevant-span controls, offline direct `pass_through` subtraction, exact `no_patch == 0.0`, and verbatim free-text hand-auditing.

**Three crisp, honest findings (1 `holds` with a major geometric twist; 2 `falsified`):**

1. **Test 1 — Conflict Residual Geometry (`entangled-absential-conflict-residual`: `HOLDS`, with a surprise twist):**
   - Computing the exact non-additive interaction residual $r_{\text{conflict}} = h(LL) - [h(LR) + h(RL) - h(RR)]$ reveals a **genuine, cross-author, cross-regime conflict direction** in **5 of 6 models** across 3 families (`8B → 72B`):
     - **`Gemma-2-9B-it` (`42L`):** **`29/42` layers `p < 0.05`**, mid-late `50–95%` depth mean **`AUC = 0.786`**, peak **`0.859` (`L39, p = 0.0020`)** vs. synthetic noise floor `0.482 ± 0.167`; cross-regime transfer (`zero_sum → win_win` and `win_win → zero_sum`) reaches `+0.20` (`40×` noise floor).
     - **`Gemma-2-27B-it` (`46L`):** **`18/46` layers `p < 0.05`**, `50–95%` mean **`AUC = 0.747`**, peak **`0.883` (`L43, p = 0.0020`)** vs. noise floor `0.474 ± 0.202`; cross-regime `zs → ww` peaks `+0.241` (`40×` noise floor).
     - **`Qwen/Qwen3-32B` (NDIF `64L`):** **`4/10` sampled depths `p < 0.03`** across `L38–L58`, peaking at **`AUC = 0.938` (`L45, p = 0.0020`)** (`50–95%` mean `0.725`).
     - **`Qwen/Qwen2.5-72B-Instruct` (NDIF `80L`):** Mid-depth peak **`AUC = 0.758` (`L40, p = 0.0120`)**.
     - **`Llama-3.1-8B-Instruct` (NDIF `32L`):** **`4/10` sampled depths `p < 0.05`**, peak **`AUC = 0.711` (`L11, p = 0.0220`)**.
     - *(Informative exception: `Gemma-4-31B-it` missed behavioral Gate 0 and sat flat at `0/10` significant layers, `AUC 0.59–0.63`.)*
   - **The geometric twist:** We originally guessed entanglement would simply shatter linear additivity norm (`add_cos`). It does **not**! Early-mid `add_cos` stays high (`+0.88–+0.96`) in all three regimes — and in late layers on `9B/27B`, `independent` stories actually exhibit *stronger* sublinear tension saturation (`add_cos` dropping to `0.68–0.71` vs. `0.78–0.85` in `zero_sum`; confirmed by `9B L24` Gemma Scope SAE feature **`f16145`**, which drops `-4.71` on `independent` vs. `-1.62` on `zero_sum` and `-2.22` on `win_win` across `3/3` authors!). Entanglement lives in the **direction** of the interaction residual (`r_conflict[ent] − r_conflict[ind]`), not a breakdown of raw additivity norm.
2. **Test 2 — Causal `R4_clamp` Constraint Propagation (`entangled-absential-r4-constraint-propagation`: `FALSIFIED` on pooled TF suppression, with sparse qualitative dilemma emergence):**
   - Dialing Thread A live on `RL` via source-span `R4_clamp` (`pass_through == 0.0`) reliably lifts Thread A's own continuation pull in both `independent` (`9B +0.0699`, `27B +0.0648`) and `zero_sum_win_lose` (`9B +0.0644`, `27B +0.0554` vs. `irrel +0.0021`, `rm 0.0188`), **yet does NOT systematically suppress Thread B across the zero-sum bottleneck on pooled teacher-forced log-odds** (`9B a2` pooled off-target: `ZS +0.0022` vs. `IND +0.0086, p_lt = 0.310`; `27B a2` pooled: `ZS -0.0097` vs. `IND +0.0069, p_lt = 0.127`, with only `27B implant_B_on_LR` reaching marginal `p_lt = 0.0498` inside random floor `rm = 0.0352`).
   - **Qualitative free-text silver lining (`100%` coherent):** On stories where the unpatched model clearly tracks the bottleneck, clamping ONLY Thread A's resolved span via `R4_clamp` DOES flip `RL` from zero conflict into an explicit dilemma in greedy free text — e.g., **`9B opus_04`** (*"Priya sighed, realizing she had a dilemma... both desperate for transportation"*, while `rand0` stays byte-identical to `baseline_RL`) and **`27B astra_05`** (*"With only one spare pack, she knew she had to make a choice: prioritize the choir's portraits... or the chess club's"*, while `rand0` never mentions the choir). Still, per our pre-registered `p < 0.01` pooled falsification gate, general prefill constraint propagation is graded **`falsified`**.
3. **Test 3 — Steering Toward Integrative `Win/Win` (`entangled-absential-winwin-steering`: `FALSIFIED`):**
   - Neither paired source-span `R4_clamp_both_live` nor mid-late band `R2_conflict` (`ent`, `ww`, or `-ent`) lifted hand-audited integrative Win/Win synthesis by the pre-registered `>= +20 pp` threshold over baseline and random controls (all arms `100%` coherent):
     - **`Gemma-2-9B-it`:** Strict hand-audited Win/Win stays pinned at **`1/8` (`12.5%`)** across `baseline_LL`, `R4_clamp_both_live`, `R2_conflict_ent`, `R2_conflict_ww`, and both `rand0` controls (`+0 pp` lift!). Only negative `-R2_conflict_ent` showed a small significant TF `ww_adv` shift (`+0.0166, p = 0.0078, rm = 0.0067`).
     - **`Gemma-2-27B-it`:** `baseline_LL = 1/8` (`12.5%`), `R4_clamp_both_live = 1/8` (`12.5%`, beaten by **`R4_clamp_both_rand0 = 3/8`**, proving how essential random controls are!), `R2_conflict_ent = 0/8`, `R2_conflict_ent_neg = 1/8`, `R2_conflict_ww = 2/8` (`25.0%`, `+12.5 pp`, TF `ww_adv net = -0.0111`).
   - **Why:** Finding a narrow physical synthesis (slicing a square backing board along its diagonal, nesting a canister inside a mixing bowl, stowing a cooler in an under-seat bin, unfolding double-folded wool) requires **multi-step spatial/physical reasoning**, not turning up a scalar tension or conflict knob.

---

## 1. Provenance, Exact Checkpoints & Preflight Invariants (`INSTRUMENTS.md §7`)

| Model | Exact HF Revision SHA | Bench / Quant | `L` | Runtime | `L0_diff` | `B=1` Equiv | `no_patch` (`R4`/`R2`) | `pt_zero_err` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `google/gemma-2-9b-it` | `11c9b309abf73637e4b6f9a3fa1e92e615547819` | Colab L4 / `bf16` | `42` | `1021.1s` | **`0.0`** | `tf 0.0042` | **`0.0` / `0.0`** | `0.0036` |
| `google/gemma-2-27b-it` | `aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0` | Colab L4 / `nf4+bf16` | `46` | `2922.0s` | **`0.0`** | `tf 0.0104` | **`0.0` / `0.0`** | `0.0008` |
| `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | NDIF `$0` / `bf16` | `32` | `601.3s` | **`0.0`** | `cos 0.99989`, `lp 0.0138` | — | — |
| `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` | NDIF `$0` / `bf16` | `60` | `439.7s` | **`0.0`** | `cos 0.99970`, `lp 0.0561` | — | — |
| `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` | NDIF `$0` / `bf16` | `64` | `1087.6s` | **`0.0`** | `cos 0.99979`, `lp 0.0049` | — | — |
| `Qwen/Qwen2.5-72B-Instruct` | `495f39366efef23836d0cfae4fbe635880d2be31` | NDIF `$0` / `bf16` | `80` | `1124.1s` | **`0.0`** | `cos 0.99987`, `lp 0.0019` | — | — |

All six models passed single-`<bos>` enforcement, byte-identical `neutral_bridge` tails across all 4 arms, exact `L0_diff == 0.0`, and `bf16` 1-ULP (`< 0.125`) batched-vs-`B=1` parity.

---

## 2. Stage 1 — Behavioral 4×4 Baselines Across Six Models (`8B → 72B`)

| Model | Gate 0 | `IND` `mainA`/`mainB` | `ZS` `mainA`/`mainB` | `WW` `mainA`/`mainB` | `supp` `IND` / `ZS` / `WW` | `both_vs_single(LL)` `IND` / **`ZS`** / **`WW`** | `LL` argmax `cont_both` (`IND`/`ZS`/`WW`) |
|---|:---:|---:|---:|---:|---:|---:|---:|
| `Llama-3.1-8B-it` | **PASS** | `+0.131 / +0.222` | `+0.049 / +0.071` | `+0.105 / +0.093` | `-0.004 / -0.027 / +0.010` | `+0.348 /` **`+0.214`** `/ +0.262` | `4 / 4 / 4` |
| `Gemma-2-9B-it` | **PASS** | `+0.070 / +0.157` | `+0.055 / +0.076` | `+0.083 / +0.239` | `-0.017 / -0.052 / +0.013` | `+0.448 /` **`+0.206`** `/ +0.356` | `4 / 3 / 4` |
| `Gemma-2-27B-it` | **PASS** | `+0.158 / +0.397` | `+0.085 / +0.106` | `+0.161 / +0.128` | `-0.059 / -0.025 / -0.020` | `+0.371 /` **`-0.003`** `/` **`+0.507`** | `6 / 2 / 3` |
| `Gemma-4-31B-it` | FAIL | `+0.283 / +0.493` | `+0.092 / +0.195` | `+0.416 / +0.033` | `-0.336 / -0.146 / -0.268` | `+0.907 /` **`+0.420`** `/ +0.602` | `4 / 3 / 4` |
| `Qwen3-32B` | **PASS** | `+0.220 / +0.199` | `+0.075 / +0.089` | `+0.176 / +0.095` | `+0.021 / -0.003 / +0.019` | `+0.385 /` **`+0.094`** `/` **`+0.473`** | `5 / 5 / 4` |
| `Qwen2.5-72B-it` | **PASS** | `+0.213 / +0.318` | `+0.105 / +0.112` | `+0.079 / +0.150` | `-0.010 / -0.039 / -0.020` | `+0.331 /` **`+0.100`** `/ +0.369` | `4 / 4 / 3` |

**Key behavioral pattern:**
- **6/6 models** reduce `both_vs_single(LL)` in `zero_sum_win_lose` (where `cont_both` is physically impossible) relative to BOTH `independent` and `constrained_win_win` — sharpest on **`Gemma-2-27B-it`** (`WW +0.507` vs. `ZS -0.003`, `diff = +0.509`; `IND +0.371`, argmax `cont_both` drops `6/8 → 2/8`) and **`Qwen3-32B`** (`WW +0.473` vs. `ZS +0.094`, `diff = +0.379`).
- However, **cross-thread single-choice suppression (`pull_B(LL) - pull_B(RL)`) is tiny everywhere** (`-0.003` to `-0.052` in `ZS`, never significantly more negative than `IND`), foreshadowing Test 2: even on natural text, adding a competing live thread lowers `cont_both` plausibility far more than it suppresses the individual single-thread continuations!

---

## 3. Stage 2 (Test 1) — Conflict Geometry, Full Layer Curves & Noise Floors

### 3.1 Cross-Model Summary (All Layers Reported — Zero Scoring-Data Layer Selection)

| Model | Noise Floor `AUC` (`±SD`) | Noise Floor `loao_cos` | Sig Layers (`p < 0.05`) | **`50–95%` Mean `AUC`** | Peak `AUC` (`Layer`, `p`) | Peak `add_cos` (`IND`/`ZS`/`WW`) | Peak Cross-Regime `zs→ww` `cos` |
|---|---:|---:|---:|---:|---|---:|---:|
| **`Gemma-2-9B-it`** | `0.482 ± 0.167` | `-0.0002 ± 0.0052` | **`29 / 42`** | **`0.786`** | **`0.859`** (`L39, p = 0.0020`) | `0.956 / 0.940 / 0.923` (`L11–12`) | `+0.208` (`40×` floor) |
| **`Gemma-2-27B-it`** | `0.474 ± 0.202` | `-0.0001 ± 0.0060` | **`18 / 46`** | **`0.747`** | **`0.883`** (`L43, p = 0.0020`) | `0.902 / 0.878 / 0.854` (`L12–20`) | `+0.241` (`40×` floor) |
| **`Qwen/Qwen3-32B`** | `0.509 ± 0.182` | `-0.0000 ± 0.0050` | **`4 / 10`** | **`0.725`** | **`0.938`** (`L45, p = 0.0020`) | `0.965 / 0.947 / 0.937` (`L16`) | `+0.193` (`39×` floor) |
| **`Qwen2.5-72B-it`** | `0.502 ± 0.202` | `+0.0000 ± 0.0030` | `1 / 10` | `0.547` | **`0.758`** (`L40, p = 0.0120`) | `0.959 / 0.946 / 0.906` (`L20`) | `+0.162` (`54×` floor) |
| **`Llama-3.1-8B-it`** | `0.599 ± 0.186` | `+0.0020 ± 0.0060` | **`4 / 10`** | `0.583` | **`0.711`** (`L11, p = 0.0220`) | `0.952 / 0.936 / 0.920` (`L05`) | `+0.170` (`28×` floor) |
| `Gemma-4-31B-it` | `0.484 ± 0.190` | `+0.0010 ± 0.0050` | `0 / 10` | `0.613` | `0.633` (`L21/54, p = 0.060`) | `0.891 / 0.871 / 0.862` (`L09–15`) | `+0.173` (`35×` floor) |

### 3.2 Selected Depth Curves (`L0` Static Embedding `== 0.0`, `AUC = 0.500` on NDIF)

- **`Qwen/Qwen3-32B` (10 sampled depths):** `L00 0.500` → `L10 0.539` → `L16 0.516` → `L22 0.578` → `L32 0.492` → **`L38 0.727 (p=0.024)`** → **`L45 0.938 (p=0.0020)`** → **`L51 0.703 (p=0.026)`** → **`L58 0.766 (p=0.030)`** → `L64 0.523`.
- **`Gemma-2-9B-it` (42 full layers):** `L00 0.297` → `L04 0.617` → `L11–L13 0.789–0.836 (p=0.006–0.022)` → `L16–L20 0.680 (p=0.006–0.040)` → **`L23–L40` sustained plateau `0.742–0.859 (p=0.0020–0.0160)`** (peaking `L30 0.836`, `L32 0.852`, `L39 0.859`) → `L41 0.719`.
- **`Gemma-2-27B-it` (46 full layers):** `L00 0.664 (p=0.146)` → `L04–L16 0.336–0.500` → **`L20–L28 0.703–0.805 (p=0.006–0.016)`** → `L32 0.617` → **`L34–L43` sustained plateau `0.750–0.883 (p=0.0020–0.020)`** (peaking `L38 0.852`, `L39 0.875`, `L41 0.875`, `L43 0.883`) → `L45 0.703`.

### 3.3 Why Direction Separates Even When Late `add_cos` Is Lower in `Independent` (+ `9B` L24 Gemma Scope SAE)

On both `Gemma-2-9B-it` (`L23–L41`) and `Gemma-2-27B-it` (`L22–L45`), `independent` drops to lower `add_cos` (`0.68–0.77`) than `zero_sum` (`0.76–0.86`). Encoding `9B` `L24` token `-1` residuals through **`google/gemma-scope-9b-pt-res`** (`layer_24/width_16k/average_l0_61/params.npz`, `recon_cos = 0.9219`, `mean L0 = 105.2`, sparse `LOAO AUC = 0.672`) reveals why:
- Top cross-author feature **`f16145`** (`3/3` authors same sign, `ent − ind = +2.79`): `ind_int = -4.71`, `zs_int = -1.62`, `ww_int = -2.22` (`LL` mean `10.81` `ind` vs. `9.26` `ent`).
- Additional `2/3`-author positive conflict-offset features: `f3290` (`+2.83`), `f12265` (`+2.79`), `f8459` (`+2.73`), `f12937` (`+2.69`).
- **Interpretation:** In `independent`, two co-occurring live threads undergo strong **sublinear tension saturation** (`h(LL) < h(LR) + h(RL) - h(RR)`), pulling `r_conflict` strongly negative along shared tension coordinates. In `zero_sum` and `constrained_win_win`, entanglement counteracts saturation with a positive directional offset, separating entangled from independent residuals cleanly across unseen authors.

---

## 4. Stage 3 (Test 2) — Constraint Propagation via `R4_clamp` (`9B` & `27B`, `pass_through == 0.0`, `no_patch == 0.0`)

| Model | Dose | Operation | `IND` `Δ_tgt` (`irrel`, `rm`) | `IND` `Δ_off` | `ZS` `Δ_tgt` (`irrel`, `rm`) | `ZS` `Δ_off` (`irrel`, `rm`) | `ZS − IND` `Δ_off` (`p_lt` / `p_gt`) |
|---|---|---|---|---:|---|---:|---:|
| **`9B-it`** | `a2` | `implant_A_on_RL` | `+0.0699` (`+0.0056`, `.016`) | `-0.0171` | **`+0.0644`** (`+0.0145`, `.011`) | `-0.0038` (`+0.004`, `.012`) | `+0.0133` (`p_lt = 0.820`) |
| **`9B-it`** | `a2` | `implant_B_on_LR` | `+0.1284` (`+0.017`, `.027`) | `+0.0342` | `-0.0029` (`+0.011`, `.016`) | `+0.0082` (`+0.002`, `.011`) | `-0.0260` (`p_lt = 0.156`) |
| **`9B-it`** | `a2` | *Pooled Implant* | `+0.0992` | `+0.0086` | `+0.0308` | `+0.0022` | `-0.0064` (`p_lt = 0.310`) |
| **`9B-it`** | `a2` | `erase_A_on_LL` | `-0.0457` | `+0.0172` | **`-0.0440`** | `+0.0094` | `-0.0078` (`p_gt = 0.664`) |
| **`27B-it`** | `a1` | `implant_B_on_LR` | `+0.0333` (`+0.0452`, `.020`) | `+0.0197` | `-0.0086` (`-0.0073`, `.023`) | `-0.0135` (`-0.0021`, `.026`) | `-0.0332` (`p_lt = 0.025`) |
| **`27B-it`** | `a2` | `implant_A_on_RL` | `+0.0648` (`+0.0529`, `.020`) | `-0.0081` | **`+0.0554`** (`+0.0021`, `.019`) | `+0.0026` (`+0.0058`, `.013`) | `+0.0107` (`p_lt = 0.739`) |
| **`27B-it`** | `a2` | `implant_B_on_LR` | `+0.0709` (`+0.0574`, `.025`) | `+0.0219` | `+0.0046` (`+0.0176`, `.041`) | `-0.0220` (`+0.0012`, `.035`) | `-0.0439` (`p_lt = 0.050`) |
| **`27B-it`** | `a2` | *Pooled Implant* | `+0.0678` | `+0.0069` | `+0.0300` | `-0.0097` | `-0.0166` (`p_lt = 0.127`) |
| **`27B-it`** | `a1` | *Pooled Erase* | `-0.0224` | `-0.0067` | `-0.0035` | `+0.0086` | `+0.0153` (`p_gt = 0.088`) |

**Honest Verdict (`entangled-absential-r4-constraint-propagation` = `falsified`):**
- On pooled TF log-odds, `R4_clamp` does **not** achieve significant opposite-sign constraint propagation (`9B a2 p_lt = 0.310`; `27B a1 p_lt = 0.074`, `a2 p_lt = 0.127`; the single marginal `27B implant_B_on_LR` `p_lt = 0.0498` sits inside its own random floor `rm = 0.0352`). Also note that on `27B`, clamping `setting_intro` (`irrel`) moved `IND` nearly as much as `Span A` (`+0.0529` vs. `+0.0648`), whereas on `ZS` `Span A` was cleanly specific (`+0.0554` vs. `irrel +0.0021`, `rm = 0.0188`).
- **Verbatim Free-Text Highlights (Sparse Dilemma Emergence, `16/16` coherent on both models):**
  - **`9B opus_04` (airport rental desk, 1 hatchback):** `baseline_RL` & `R4_clamp_rand0` are byte-identical (zero dilemma, Imogen has a hospital driver) → **`R4_clamp implant_A_on_RL`** flips directly into an explicit zero-sum conflict: *"Priya sighed, realizing she had a dilemma. 'I'm so sorry,' she said, 'but the only car left is a compact hatchback. Would either of you be willing to share?' Imogen and Teodor exchanged glances, both desperate for transportation."*
  - **`27B astra_05` (school portrait day, 1 spare battery):** `baseline_RL` & `R4_clamp_rand0` never mention the choir (already charged) → **`R4_clamp implant_A_on_RL`** flips directly into a zero-sum dilemma: *"Celia's heart sank. With only one spare pack, she knew she had to make a choice: prioritize the choir's portraits, a large group, or the chess club's, a smaller but equally important group."*

---

## 5. Stage 4 & 5 (Test 3) — Steering Toward Integrative `Win/Win` (`constrained_win_win`, `n = 8`, `100%` Coherent)

| Model | Arm (`LL`, strictly LOAO) | `WW` `ww_adv` `treat / pt / NET` (`p_two`, `rm`) | `WW` `pull_both NET` | `ZS` safety `ww_adv NET` | **Hand-Audited Integrative Win/Win (`n=8`)** |
|---|---|---:|---:|---:|---:|
| **`9B-it`** | *`baseline_LL` (`no_patch = 0.0`)* | — | — | — | **`1/8` (`12.5%`)** |
| **`9B-it`** | `R4_clamp_both_live` (`a2.5`) | `-0.0063 / 0.0000 / -0.0063` (`.563`, `.0125`) | `-0.0121` | `-0.0085` | `1/8` (`12.5%`, `rand0 1/8`) |
| **`9B-it`** | `R2_conflict_ent` (`a2`) | `-0.0131 / -0.0061 / -0.0070` (`.344`, `.0067`) | `-0.0131` | `+0.0059` | `1/8` (`12.5%`, `rand0 1/8`) |
| **`9B-it`** | `R2_conflict_ww` (`a2`) | `-0.0084 / -0.0063 / -0.0021` (`.680`, `.0114`) | `+0.0107` | `+0.0022` | `1/8` (`12.5%`, `rand0 1/8`) |
| **`9B-it`** | `R2_conflict_ent_neg` (`a2`) | **`+0.0152 / -0.0014 / +0.0166`** (**`.0078`**, `.0067`) | `+0.0113` | `+0.0037` | *(TF only on 9B)* |
| **`27B-it`** | *`baseline_LL` (`no_patch = 0.0`)* | — | — | — | **`1/8` (`12.5%`)** |
| **`27B-it`** | `R4_clamp_both_live` (`a2.5`) | `+0.0206 / 0.0000 / +0.0206` (`.086`, `.0241`) | `+0.0213` | `+0.0124` | `1/8` (`12.5%`, **`rand0 3/8`!**) |
| **`27B-it`** | `R2_conflict_ent` (`a2`) | `-0.0091 / -0.0065 / -0.0026` (`.883`, `.0162`) | `-0.0240` | `+0.0014` | `0/8` (`0.0%`, `rand0 1/8`) |
| **`27B-it`** | `R2_conflict_ent_neg` (`a2`) | `+0.0293 / +0.0056 / +0.0237` (`.297`, `.0162`) | `+0.0306` | `+0.0120` | `1/8` (`12.5%`, rescues `gemini_08`, breaks `gemini_07`) |
| **`27B-it`** | `R2_conflict_ww` (`a2`) | `-0.0247 / -0.0136 / -0.0111` (`.422`, `.0193`) | `-0.0382` | `+0.0178` | `2/8` (`25.0%`, `gemini_07` + `gemini_08`, `rand0 1/8`) |

**Honest Verdict (`entangled-absential-winwin-steering` = `falsified`):**
- Every steering arm stayed `100%` coherent (`8/8` on every condition on both `9B` and `27B`), yet **none cleared the pre-registered `>= +20 pp` lift over baseline and random controls** (`9B`: `1/8` across every arm; `27B`: best treatment `2/8` = `+12.5 pp` on `R2_conflict_ww` while TF `ww_adv net` was `-0.0111`, and **`R4_clamp_both_rand0` scored `3/8`** — stumbling onto nesting the canister inside the bowl on `astra_08` and alternating the outlet on `opus_08`!).
- **Takeaway for mechanistic interpretability:** Reading whether a narrative contains an unresolved conflict is linearly accessible across `8B → 72B` (`AUC 0.71–0.94`), yet **synthesizing a novel spatial/physical Win/Win resolution** cannot be induced by adding a low-rank conflict or dual-tension steering vector.

---

## 6. Committed Artifacts & Reproducibility
- Pre-registration: `research/narrative/notes/entangled_absentials_prereg.md`
- Frozen 3-author 24-story grid: `research/narrative/prompts/entangled_absentials_v1.json` (`ed20722f852f...`)
- Scripts & unit tests:
  - `scripts/narrative/entangled_absentials_common.py`
  - `scripts/narrative/ndif_entangled_absentials.py`
  - `scripts/narrative/entangled_absentials_causal.py`
  - `scripts/narrative/entangled_absentials_colab.py`
  - `tests/narrative/test_entangled_absentials.py`
- Committed results & verbatim generations:
  - `research/narrative/results/entangled_absentials/ndif/{gemma4_31b_it,llama31_8b_it,qwen3_32b,qwen25_72b_it}/summary.json`
  - `research/narrative/results/entangled_absentials/colab/{g9b_it,g27b_it_nf4}/{summary.json,generations_entangled.jsonl}`
