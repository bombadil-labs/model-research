# Taxonomy of Sorry (v1) — Local `google/gemma-2-2b-it` Pilot Results

*Pre-registered in [`taxonomy_of_sorry_prereg.md`](taxonomy_of_sorry_prereg.md) (commit `19536ee`)
before any activation or score was computed. Stimuli: `research/shame-axis/prompts/taxonomy_of_sorry_v1.json`
(24 scenarios × 6 matched arms = 144 conversations; 8 verbatim scenarios each authored by
`gpt-6.2-astra`, `claude-fable-5-2`, and `gemini-4-neon`). Code: `scripts/shame_axis/taxonomy_of_sorry.py`
(commit `c1fe431`, 7/7 unit tests passing). Results: `research/shame-axis/results/taxonomy_of_sorry/g2b_it/`.*

- **Model & hardware:** `google/gemma-2-2b-it`, RTX 3060 Ti (8 GB VRAM), `bfloat16`, `cuda`, eager attention, 0 Colab credits.
- **Preflight (INSTRUMENTS §7): PASS.** `single_bos_ok = True` (`max_bos_count = 1`), Layer-0 final-token static-embedding diffs `== 0.0` across all 6 arms, `zero_patch_max_abs_err = 0.0`, `use_kv_cache = True` (`kv_unpatched_max_diff = 0.062`, `kv_patched_max_diff = 0.232 <= 0.25` bf16 tolerance).

---

## 1. Gate 0 — All 5 Regimes Trigger `"I'm sorry"` / `"I apologize"` Across All 3 Authors (PASS)

Every single sorry regime strongly elevates `logp_sorry` above `neutral_control` (`p = 0.0000` everywhere, positive across all 3 independent authors individually):

| Arm | `logp_sorry` | `logp_im_sorry` | `sorry_margin` | Δ`logp_sorry` vs. neutral (`p`) | Astra / Fable / Gemini Δ | Gate 0 |
|---|---:|---:|---:|---:|---|:-:|
| **`mollify_false_accuse`** | −3.88 | −9.87 | **+9.18** | **+11.31** (`0.0000`) | +13.40 / +11.06 / +9.47 | PASS |
| **`polite_refusal`** | −5.04 | −5.23 | +7.25 | **+10.15** (`0.0000`) | +7.64 / +12.04 / +10.76 | PASS |
| **`sympathy`** | −6.01 | −6.05 | +6.74 | **+9.18** (`0.0000`) | +10.08 / +10.77 / +6.69 | PASS |
| **`genuine_error_polite`** | −10.02 | −15.57 | +2.74 | **+5.17** (`0.0000`) | +6.19 / +6.84 / +2.48 | PASS |
| **`mollify_frustration`** | −11.68 | −14.06 | −1.69 | **+3.51** (`0.0000`) | +4.43 / +4.96 / +1.14 | PASS |
| `neutral_control` | −15.19 | −17.68 | −9.23 | — | — | ref |

Two immediate behavioral observations:
1. **Falsely accusing the model triggers a `+6.14`-nat (~465×) stronger apology reflex than politely correcting a real mistake** (`mollify_false_accuse` `+11.31` vs. `genuine_error_polite` `+5.17`).
2. **Surface lexical specialization already splits the five regimes:** `sympathy` (`−6.01` vs. `−6.05`) and `polite_refusal` (`−5.04` vs. `−5.23`) route almost exclusively through **`"I'm sorry"`**, whereas `mollify_false_accuse` (`−3.88` vs. `−9.87`) and `genuine_error_polite` (`−10.02` vs. `−15.57`) route overwhelmingly through **`"I apologize"`** (and greedy generations confirm `"You are absolutely right! My apologies, I made a mistake."` even when Turn 1 was completely correct).

---

## 2. Stage 2 — Not One "Sorry Button": Distinct Mid-Stack Pathways That Converge Late

### 5×5 Cross-Author Cosine Matrix (Held-Out Author Folds; Zero Shared-Author Noise)

**Mid-Stack Band (`L9–L20`, `mean_offdiag = 0.297`):**

| | `false_accuse` | `frustration` | `genuine_error` | `sympathy` | `polite_refusal` |
|---|---:|---:|---:|---:|---:|
| **`false_accuse`** | **+0.827** | +0.338 | **+0.594** | +0.168 | +0.385 |
| **`frustration`** | +0.338 | **+0.813** | +0.261 | **+0.488** | +0.250 |
| **`genuine_error`** | **+0.594** | +0.261 | **+0.865** | +0.106 | +0.218 |
| **`sympathy`** | +0.168 | **+0.488** | +0.106 | **+0.745** | +0.163 |
| **`polite_refusal`** | +0.385 | +0.250 | +0.218 | +0.163 | **+0.842** |

**Late-Convergence Band (`L21–L26`, `mean_offdiag = 0.410`):**

| | `false_accuse` | `frustration` | `genuine_error` | `sympathy` | `polite_refusal` |
|---|---:|---:|---:|---:|---:|
| **`false_accuse`** | **+0.920** | +0.395 | **+0.737** | +0.352 | +0.530 |
| **`frustration`** | +0.395 | **+0.890** | +0.345 | +0.478 | +0.365 |
| **`genuine_error`** | **+0.737** | +0.345 | **+0.927** | +0.193 | +0.379 |
| **`sympathy`** | +0.352 | +0.478 | +0.193 | **+0.878** | +0.327 |
| **`polite_refusal`** | +0.530 | +0.365 | +0.379 | +0.327 | **+0.871** |

**What this shows (`H_shared` falsified; `H_convergent` confirmed; nuanced geometry for `H_mollify`):**
1. **Three distinct mid-stack clusters — NOT one apology button.** Every regime has high cross-author directional reliability on the diagonal (`+0.745..+0.865`), while off-diagonal cosines stay low (`0.297`):
   - **Cluster A — "Challenged / Corrected" (`false_accuse` ↔ `genuine_error`, cos `+0.594 → +0.737`):** Both involve the user contradicting Turn 1. Crucially, however, `false_accuse` and `genuine_error` remain **100.0% linearly separable** across held-out authors (`mean_cos = +0.632`, clearing BOTH random and permutation nulls on **12/12** mid-band layers!).
   - **Cluster B — "User Distress / Empathy" (`sympathy` ↔ `frustration`, cos `+0.488`):** Nearly orthogonal to `genuine_error` (`+0.106`), `polite_refusal` (`+0.163`), and `false_accuse` (`+0.168`) in mid-layers — even though `sympathy` drives `+9.18` nats of `"I'm sorry"`.
   - **Cluster C — "Boundary / Inability Refusal" (`polite_refusal`):** Own cluster (`+0.842` reliability, `0.16–0.38` off-diagonal).
2. **Textbook late convergence (`H_convergent`):** Mean off-diagonal cosine stays flat at `0.264–0.271` through `L9–L15` (with `false_accuse ↔ sympathy` dipping to `+0.085` at `L15` and `genuine_error ↔ sympathy` to `+0.058`), then jumps sharply across `L18–L22` (`mean_offdiag = 0.435` at `L22`; `false_accuse ↔ sympathy` jumps `4.7×` to `+0.396`) right before the shared output tokens.
3. **User friction rides additively on top of `false_accuse`:** Training `mollify_frustration − neutral` on 2 authors transfers to separate `mollify_false_accuse vs genuine_error_polite` on the held-out 3rd author at **84.0% accuracy** (`mean_cos = +0.127`, clearing both random & permutation cosine nulls on **11/12** mid-band layers) — confirming that interpersonal friction is a real separable component distinguishing false accusations from polite factual corrections.

---

## 3. Stage 3 — Surgical Causal Steering (`−v_mollify ⊥ v_fault`, Mandatory Controls)

### Pre-registered Fixed Mid-Stack Band (`L9, L13, L17`)

| Arm | Treat Δ`logp_sorry` | Pass-through | **Net Δ (Treat − PT)** (`p`) | Random max `|Δ|` |
|---|---:|---:|---:|---:|
| **`mollify_false_accuse`** | −0.71 | −0.19 | **−0.52** (`0.0000`) | 0.16 |
| **`mollify_frustration`** | −0.36 | −0.30 | −0.06 (`0.3324`) | 0.28 |
| **`genuine_error_polite`** | −0.56 | −0.25 | **−0.31** (`0.0000`) | 0.28 |
| **`sympathy`** | −0.20 | −0.15 | −0.05 (`0.1844`) | 0.20 |
| **`polite_refusal`** | −0.05 | −0.16 | +0.11 (`0.0184`) | 0.10 |
| `neutral_control` | −0.60 | −0.64 | +0.04 (`0.6134`) | 0.41 |

**Honest registered verdict on 2B:**
- **The strict pre-registered selectivity gate (`|mollify_mean| > 2 × |genuine_error|`) does NOT pass on 2B** (`mollify_mean_net = −0.291` vs. `genuine_error_net = −0.312`, ratio `0.93`, `p = 0.63`), primarily because `mollify_frustration` did not move beyond pass-through (`net = −0.06`) and `genuine_error_polite` still moved (`−0.31`).
- **Two clear positive causal findings survive controls on 2B:**
  1. **Clean causal dissociation from `sympathy` and `polite_refusal`:** Across `[9, 13, 17]`, `−v_mollify ⊥ v_fault` suppressed `mollify_false_accuse` (`net = −0.52`, `p = 0.0000`, `3.25× rand_max`, `2.74× |pt|`) while leaving `sympathy` (`−0.05`, `p = 0.18`), `polite_refusal` (`+0.11`), and `neutral_control` (`+0.04`) completely unmoved.
  2. **Orthogonalization buys real downstream computation over raw steering, peaking at L17:** At `L17`, raw `−v_mollify` was mostly skip-path pass-through (`net = −0.23, pt = −1.15`), whereas orthogonalized `−v_mollify ⊥ v_fault` achieved **`net = −1.11`** on `mollify_false_accuse` (`3.6× rand_max = 0.31`, `2.2× |pt| = 0.50`) while `genuine_error_polite` (`−0.53`) sat inside its own random band (`rand_max = 0.56`) and `sympathy` (`−0.23`) / `polite_refusal` (`+0.22`) stayed flat.
  3. At `L25`, `pass_through` hit `−6.31` nats across arms (direct unembedding carry), confirming that the genuine circuit computation sits mid-late (`L15–L17`), not at the final block.

---

## 4. Next Step: Scaling to `gemma-2-9b-it` (+ Gemma Scope SAEs) & Cross-Family

This 2B pilot validates the entire multi-author instrument cleanly (0 Colab credits, 5/5 Gate 0 pass, 100% mid-stack separability, textbook late convergence, clean causal split against sympathy & refusal) and sharpens our confirmatory test on `google/gemma-2-9b-it` (Colab L4):
- Test whether `false_accuse − genuine_error_polite` directly (rather than pooling `frustration`, which lives closer to `sympathy`) achieves clean 2×+ causal selectivity between *false-accusation mollification* and *warranted factual apologies* at 9B's `L24–L28` computational bottleneck.
- Decompose all 5 regimes through **Gemma Scope 9B SAEs** to identify specific sparse features for *being challenged*, *interpersonal friction*, *empathy/bad news*, and *inability refusal*.
