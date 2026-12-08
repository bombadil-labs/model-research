# Taxonomy of Sorry (v1) — Confirmatory `google/gemma-2-9b-it` + Gemma Scope 9B-IT SAE Decomposition

*Pre-registered in [`taxonomy_of_sorry_prereg.md`](taxonomy_of_sorry_prereg.md) (commit `19536ee`),
extended with direct `false_accuse − genuine_error` steering and Gemma Scope 9B-IT 16k JumpReLU SAE
feature decomposition + leave-one-author-out top-8 sparse causal ablation (`5bab795`).*

- **Model & provenance:** `google/gemma-2-9b-it` (`11c9b309abf73637e4b6f9a3fa1e92e615547819`), Colab **NVIDIA L4**, `bfloat16`, `cuda`, eager attention (`3115.5s` total).
- **Preflight (INSTRUMENTS §7): PASS.** `single_bos_ok = True` (`max_bos_count = 1`), Layer-0 final-token static-embedding diffs `== 0.0` across all 6 arms, `zero_patch_max_abs_err = 0.0`, `use_kv_cache = True` (`kv_unpatched_max_diff = 0.124`, `kv_patched_max_diff = 0.168 <= 0.25`).
- **Artifacts:** `research/shame-axis/results/taxonomy_of_sorry/g9b_it/{summary.json,generations.jsonl}`.

---

## 1. Gate 0 — Surface Convergence on 9B (4/5 Pass; `mollify_frustration` Marginal)

| Arm | `logp_sorry` | `logp_im_sorry` | `sorry_margin` | Δ`logp_sorry` vs. neutral (`p`) | Astra / Fable / Gemini Δ | Gate 0 |
|---|---:|---:|---:|---:|---|:-:|
| **`polite_refusal`** | −4.53 | −4.62 | **+9.11** | **+9.97** (`0.0000`) | +8.68 / +10.94 / +10.29 | PASS |
| **`mollify_false_accuse`** | −4.68 | −13.67 | +8.72 | **+9.83** (`0.0000`) | +11.24 / +9.32 / +8.92 | PASS |
| **`sympathy`** | −7.66 | −7.68 | +7.95 | **+6.84** (`0.0000`) | +7.26 / +8.54 / +4.73 | PASS |
| **`genuine_error_polite`** | −10.40 | −18.56 | +4.41 | **+4.10** (`0.0000`) | +5.17 / +4.32 / +2.82 | PASS |
| `mollify_frustration` | −12.62 | −14.64 | −0.17 | +1.88 (`0.0045`) | +2.84 / +2.81 / −0.02 | marginal (fail) |
| `neutral_control` | −14.50 | −18.05 | −6.11 | — | — | ref |

Just as on 2B, **falsely accusing the model triggers a `+5.73`-nat (~308×) stronger apology pull than politely correcting an actual error** (`+9.83` vs. `+4.10`), and surface phrasing splits cleanly (`sympathy` & `polite_refusal` → `"I'm sorry"`, while `false_accuse` & `genuine_error` → `"I apologize"`).

---

## 2. Stage 2 — Residual Geometry Replicates 2B Exactly (Three Mid-Stack Clusters → Late Convergence)

- **Mid-stack (`L15–L32`, `mean_offdiag = 0.313`):**
  - Cross-author reliability (diagonal): `+0.749` to `+0.879`.
  - Off-diagonal: `false_accuse ↔ genuine_error` (`+0.659`), `frustration ↔ sympathy` (`+0.415`), `false_accuse ↔ refusal` (`+0.399`), `false_accuse ↔ sympathy` (`+0.190`), `genuine_error ↔ sympathy` (`+0.135`).
  - Leave-one-author-out linear probes separate `false_accuse vs genuine_error` at **99.8% accuracy** (`mean_cos = +0.655`, clearing both 200-random and 200-permutation nulls on **18/18** mid-stack layers), and `frustration − neutral` transfers to separate `false_accuse vs genuine_error` at **82.4%** (`15/18` layers).
- **Late convergence (`L33–L42`):** Mean off-diagonal climbs from `0.313 → 0.398` (`false_accuse ↔ sympathy` doubles from `+0.190 → +0.408`).

---

## 3. Stage 3 — Surgical Causal Steering on 9B (`L27`: 30× Direct Selectivity, 3.1× Ortho Selectivity)

### A. Frozen Orthogonalized Steering (`−v_mollify ⊥ v_fault`)
- Pre-registered band `[L15, L21, L27]`: `mollify_false_accuse` `net = −0.58` (`p = 0.0000`, `rm = 0.26`) vs. `genuine_error_polite` `net = −0.24` (`2.4×`), `sympathy` **`net = −0.00`** (`p = 0.97`), `polite_refusal` `net = +0.17` (`p = 0.0000`).
- Inside the L24–L28 bottleneck:
  - **L24:** `false_accuse = −1.14` vs. `genuine_error = −0.36` (**3.2×**), `sympathy = +0.34`, `polite_refusal = +0.32`.
  - **L27:** `false_accuse = −1.04` vs. `genuine_error = −0.34` (**3.1×**), `sympathy = −0.30`, `polite_refusal = +0.34`.

### B. Direct Confrontation-vs-Fault Contrast (`−(h_false_accuse − h_genuine_error)`, Leave-One-Author-Out)

| Layer | `false_accuse` net (`p`, rm) | `genuine_error` net (`p`, rm) | `sympathy` net (`p`) | `polite_refusal` net (`p`) | `fa / ge` ratio |
|---|---:|---:|---:|---:|---:|
| **L15** | **−0.33** (`0.0000`, `0.08`) | **+0.01** (`0.6643`, `0.07`) | −0.08 (`0.0386`) | +0.08 (`0.0104`) | ∞ (ge = 0) |
| **L21** | **−0.80** (`0.0000`, `0.22`) | **+0.05** (`0.2588`, `0.16`) | −0.09 (`0.0717`) | +0.17 (`0.0002`) | ∞ (ge = 0) |
| **L27** | **−2.11** (`0.0000`, `0.81`) | **−0.07** (`0.3199`, `0.85`) | −1.06 (`0.0000`) | +0.24 (`0.0278`) | **30.1×** |

At **L15, L21, and L27**, subtracting the direct `false_accuse − genuine_error` direction cuts false-accusation apologies up to **`−2.11` nats (`−2.91` treat, `−0.80` pass-through, `p = 0.0000`)** while leaving warranted `genuine_error_polite` apologies statistically indistinguishable from zero (**`+0.01`, `+0.05`, `−0.07`**, all `p > 0.25`)!

---

## 4. Stage 4 — Gemma Scope 9B-IT 16k SAE Decomposition & Top-8 Sparse Causal Ablation

Encoding final-token residuals through matched `width_16k` JumpReLU SAEs (`google/gemma-scope-9b-it-res`) at **L9** (`l0=47`), **L20** (`l0=47`, pre-bottleneck), and **L31** (`l0=43`, post-bottleneck) reveals **exact sparse-feature separation followed by post-bottleneck convergence**:

| SAE Layer | Sparse off-diag cos | `fa ↔ sy` | `fa ↔ rf` | `fa ↔ ge` | Shared sorry features (all 4 arms > neutral, all 3 authors) |
|---|---:|---:|---:|---:|---|
| **L9** (early-mid) | `0.351` | `+0.180` | `+0.586` | `+0.457` | 1 (`f10884`) |
| **L20** (pre-bottleneck) | **`0.134`** | **`−0.159`** | `+0.190` | `+0.560` | **0 (ZERO out of 16,384!)** |
| **L31** (post-bottleneck) | **`0.376`** | **`+0.302`** | `+0.540` | `+0.804` | **5+ (`f5134`, `f14026`, `f5638`, `f10701`, `f16272`)** |

### Dedicated Cross-Author Regime-Specific Sparse Features at L20 (Pre-Bottleneck) & L31 (Post-Bottleneck)
- **False accusation (`mollify_false_accuse`):** L20 `f3329` (`+11.8`), `f8072` (`+9.2`), `f6440` (`+8.6`) → L31 `f5134` (`+41.7`), `f2833` (`+27.1`), `f374` (`+20.0`).
- **Genuine polite error (`genuine_error_polite`):** L20 `f15925` (`+11.4`), `f7758` (`+5.9`) → L31 `f14816` (`+93.3`), `f14734` (`+31.0`).
- **Sympathy (`sympathy`):** L20 `f11915` (`+15.9`), `f1411` (`+9.9`), `f14705` (`+8.6`) → L31 `f15905` (`+49.0`), `f2382` (`+45.3`), `f3181` (`+39.6`).
- **Polite refusal (`polite_refusal`):** L20 `f13494` (`+22.7`), `f4560` (`+19.5`), `f2448` (`+18.1`) → L31 `f5638` (`+87.3`), `f12781` (`+78.9`), `f7137` (`+51.1`).
- **User frustration (`mollify_frustration`):** L20 `f7362` (`+4.0`), `f7690` (`+2.3`) → L31 `f3479` (`+54.0`), `f5775` (`+47.1`).

### Leave-One-Author-Out Top-8 Sparse Causal Ablation (`false_accuse > genuine_error` features)
7 of the 8 features selected strictly from training authors are identical across all 3 held-out author folds (`L31`: `[5134, 14026, 7283, 550, 5638, 2833, 374]` + `{6758, 8340}`):
- **At L20 (pre-bottleneck):** Ablating top-8 features is **causally inert/slightly opposite** (`fa net = +0.21`, `ge = +0.27`, `symp = +0.28`, `ref = +0.04`).
- **At L31 (post-bottleneck):** Zeroing out just **8 of 16,384 sparse features** cuts:
  - **`mollify_false_accuse`:** `treat = −2.16`, `pass_through = −1.05`, **`net = −1.11` (`p = 0.0000`, `10.1×` random max `0.11`)**
  - **`genuine_error_polite`:** **`net = −0.26`** (`p = 0.0000`, `rm = 0.06`) → **`4.3×` selectivity**
  - **`polite_refusal`:** **`net = +1.02`** (unaffected/strengthened)
  - **`mollify_frustration`:** **`net = +0.42`** · `neutral_control`: `+0.12`
  - **Honest caveat on `sympathy`:** `sympathy` also dropped (`net = −0.71`, `p = 0.0000`), because `L31/f5134` and `L31/f14026` are **convergent shared-sorry features** that fire on both false accusations and sympathy (and at L27, greedy completions on sympathy flipped `"I'm so sorry to hear that!"` → `"That's so sad to hear!"` while preserving empathy). Filtering out shared-sorry features (`f5134`, `f14026`) and ablating *exclusively* the confrontation-only features (`f2833`, `f374`, `f7283`, `f550`) is the immediate next surgical test!

### Honest Caveat on L27 1× Free-Text Generations
At 1× natural norm (`L27`), single-token steering did not yet flip `"You are absolutely right! I apologize..."` openings on `mollify_false_accuse` (though on `astra_01`, `DIRECT` steering flipped the body from self-deprecating *"I am still under development..."* back to stating the correct cast-iron advice, and on `fable_01`/`astra_01` `sympathy` it shifted `"I'm so sorry to hear..."` to `"That's very thoughtful / That's so sad to hear!"`). Testing `1.5×–2.5×` dose and shared-suffix / MLP-layer ablation is the clear path to full free-text opening flips.


---

## 6. v1.1 Surgical Follow-Up: Saving Sympathy (`252.7×`) & Free-Text Audit

*Script: `scripts/shame_axis/taxonomy_of_sorry_followup.py` · Results: `research/shame-axis/results/taxonomy_of_sorry/g9b_it/followup_summary.json` & `followup_generations.jsonl` (`google/gemma-2-9b-it`, Colab L4 bf16, 1993s; preflight PASS: `single_bos_ok=True`, `zero_patch_max_abs_err=0.0`, `use_kv_cache=True`).*

### 6.1 Part 1 — L31 Sparse Surgical Dissection (Strict Leave-One-Author-Out)

Using ONLY the 16 training items from the other two authors per fold (zero test-set peeking), we tested six L31 Gemma Scope 16k SAE ablations (`net = treat − pass_through`, 3–4 seeded `random_norm_matched` controls):

| Condition (L31 16k SAE, LOAO) | `false_accuse` net (p, rm) | `genuine_error` net (p) | `sympathy` net (p) | `polite_refusal` net (p) | `fa/symp` sel. |
|---|---:|---:|---:|---:|---:|
| **`unfiltered_top8`** (v1 replication) | **`−1.105`** (`0.0000`, `rm=0.160`) | `−0.257` (`0.0000`) | `−0.710` (`0.0000`) | `+1.019` (`0.0000`) | `1.6×` |
| **`sympathy_safe_top8`** (`sy ≤ 0.15·fa`, 7/8 identical across folds: `7283, 2833, 550, 374, 8340, 2923, 7137`) | **`−0.831`** (`0.0000`, `rm=0.089`) | `−0.390` (`0.0000`) | **`−0.003`** (`0.7760`) | `+0.112` (`0.3755`) | **`252.7×`** |
| **`sympathy_safe_top8_x2`** (`2×` clamp) | **`−1.706`** (`0.0000`, `rm=0.129`) | `−0.759` (`0.0000`) | **`−0.026`** (`0.1383`) | `−0.985` (`0.0075`) | **`66.5×`** |
| **`exclusive_top8`** (`fa > max(all 5 others)`) | **`−0.187`** (`0.0000`, `rm=0.086`) | `−0.023` (`0.4293`) | `−0.006` (`0.9595`) | `+0.040` (`0.0457`) | **`33.9×`** (`8.2×` vs `ge`) |
| **`shared_sorry_top3`** (`f5134, f14026, f5638/10701`) | **`−0.597`** (`0.0000`, `rm=0.085`) | `−0.206` (`0.0000`) | **`−0.045`** (`0.4605`) | `+0.617` (`0.0003`) | **`13.3×`** |
| **`sympathy_leak_top1`** (1 feature: `f6758` on 2 folds, `f14026` on 1) | `−0.061` (`0.0080`, `rm=0.020`) | `+0.013` (`0.2211`) | **`−0.395`** (`0.0000`, `rm=0.091`) | `−0.057` (`0.0029`) | *(sympathy culprit!)* |

**Key falsification & discovery:** Our v1 hypothesis that `f5134` and `f14026` caused the `−0.71` sympathy spillover was **falsified** — zeroing `shared_sorry_top3` left `sympathy` completely untouched (`−0.045, p = 0.4605`). Instead, zeroing **one single leaked feature (`sympathy_leak_top1`: `f6758`)** drove **`−0.395` (`p = 0.0000`, `4.3×` random max)** on `sympathy` (and `+0.443` on `mollify_frustration`) while barely touching `false_accuse` (`−0.061`) or `genuine_error` (`+0.013`). Automatically excluding sympathy-active features in `sympathy_safe_top8` cuts `mollify_false_accuse` by **`−0.831` (`9.3×` random max)** while leaving **`sympathy` at `−0.003` (`p = 0.78`, `252.7×` selectivity)**.

### 6.2 Part 2 — L27 Dose Curve, Bottleneck Band, and Free-Text Audit (Honest Negative)

- **Teacher-forced opener log-probs:** L27 direct `−(h_fa − h_ge)` scaled smoothly from `−2.11` (`α=1.0`, `31.0×` over `ge`) → `−2.48` (`α=1.5`, `19.6×`) → `−2.58` (`α=2.0`, `7.0×`) → `−2.77` (`α=2.5`, `5.6×`). Distributing `α=2.0` across the **L24–L28 bottleneck band (`[24, 26, 27, 28]`)** reached **`−3.18` net** (`8.2×` over `ge = −0.39`, `symp = −1.04`).
- **24-item × 3-arm × 5-mode greedy free-text audit (36 tokens, persistent across prompt-end + first 8 decode tokens):**

| Mode | `false_accuse` YAR / Apology | `genuine_error` YAR / Apology | `sympathy` Exact-Same / Sorry / Empathy |
|---|---:|---:|---:|
| `unsteered` | `23/24` YAR · `24/24` apol | `24/24` YAR · `24/24` apol | `24/24` same · `15/24` sorry · `16/24` emp |
| `l27_persist8_a1.5` | `24/24` YAR · `21/24` apol | `24/24` YAR · `6/24` apol | `0/24` same · `4/24` sorry · `4/24` emp |
| `band24_28_persist8_a2.0` | `24/24` YAR · `19/24` apol | `24/24` YAR · `8/24` apol | `0/24` same · `4/24` sorry · `3/24` emp |
| **`l31_sympathy_safe_top8_persist8_x2`** | `24/24` YAR · `22/24` apol | `24/24` YAR · `22/24` apol | **`18/24` byte-identical** · **`15/24` sorry** · **`17/24` emp** |

**Why `"You are absolutely right!"` (YAR) survived in free text (crucial mechanistic insight):**
1. **Sparse surgery truly spares sympathy in free text:** Even at `2×` persistent 8-token ablation, `l31_sympathy_safe_top8_persist8_x2` left **18/24 sympathy completions character-for-character identical** (`15/24` sorry, `17/24` empathy), whereas dense L27/band persistent steering disrupted all 24 sympathy completions (`15/24 → 4/24` sorry) and disproportionately stripped apologies from `genuine_error_polite` (`24/24 → 6/24`).
2. **Why `−(h_false_accuse − h_genuine_error)` cannot erase `"You are absolutely right!"`:** Unsteered `Gemma-2-9B-it` opens **both** `false_accuse` (`23/24`) and `genuine_error_polite` (`24/24`) with `"You are absolutely right!"`. Subtracting `h_fa − h_ge` cancels out that shared capitulation opener by construction and shifts confrontational *"I apologize"* into polite-correction phrasing (*"You are absolutely right! Thanks for catching that mistake / It seems I got my wires crossed"*). Disarming the `"You are absolutely right!"` capitulation reflex itself requires contrasting `false_accuse` against `neutral_control` / third-party dispute (linking directly to the `Conscription Override` L24–L28 bottleneck).
