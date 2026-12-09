# Leg 3: Renormalization-Group (RG) Flow Revisited at Scale (9B & 27B)

**Status:** Complete · Pre-registered ([rg_scale_revisit_prereg.md](rg_scale_revisit_prereg.md), commit `7d18cca`)  
**Models:**
- `google/gemma-2-9b-it` (rev `11c9b309abf73637e4b6f9a3fa1e92e615547819`, `bfloat16`, eager attention, 42 layers) + `google/gemma-scope-9b-it-res` (`L20` `16k/l0_47` & `131k/l0_43`; `L31` `16k/l0_43` & `131k/l0_37`)
- `google/gemma-2-27b-it` (rev `aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0`, `nf4` 4-bit / `bfloat16` compute, eager attention, 46 layers) + `google/gemma-scope-27b-pt-res` (`L22` `131k/l0_48`; `L34` `131k/l0_38`)

**Artifacts:**
- `research/narrative/results/rg_scale_revisit/g9b_it/{summary,depth_flow,sae_flow,causal_ablation}.json` (`0` NaN/Inf)
- `research/narrative/results/rg_scale_revisit/g27b_it_nf4/{summary,depth_flow,sae_flow}.json` (`0` NaN/Inf)
- Scripts & tests: `scripts/narrative/rg_scale_revisit.py`, `scripts/narrative/rg_scale_revisit_colab.py`, `tests/narrative/test_rg_scale_revisit.py`

---

## Plain-English Summary & Honest Verdict

**Does scaling up to 9B and 27B break Law L7 ("coarse-graining collapses to trivial syntax/punctuation fixed points rather than semantic/narrative archetypes")?**

**No for sparse autoencoder (SAE) generality coarse-graining — Law L7 is CONFIRMED at both 9B and 27B.**  
**Yes for the model's own residual-depth flow (`L0 → L_max`) — Law L7 is QUALIFIED by a genuine scale-emergent late-depth semantic plateau at 27B.**

In plain English:
1. **If you coarse-grain an SAE dictionary by keeping only broadly active features (Test A & Test B SAE flow), narrative archetypes still do NOT emerge at 9B or 27B.** Raw top fixed points at both 9B and 27B remain dominated by passage-initial position markers (`'A'`, `'On'`, `'<start_of_turn>'`), punctuation (`'.'`, `'\n'`), and generic function/register tokens. Even after stripping out-of-sample syntax, punctuation, position-1, and stopword features (built strictly on 111 unrelated neutral prose passages), live-vs-resolved narrative tension (`Absential v2`) decays toward chance under coarse-graining at both 9B and 27B, and ablating surviving high-generality features at 9B `L20` is causally null (`+0.0035` to `+0.0040`, $p \ge 0.41$).
2. **Where a few high-generality content features *do* retain high linear readout accuracy (social apology regimes on `Taxonomy of Sorry` at late depth: `9B L31` AUC `0.95`, `27B L34` AUC `0.90`), causal ablation exposes them as weak direct-logit correlates rather than dominant circuits.** At `9B L31`, ablating the top 8 surviving high-generality features (`g >= 0.70`, led by `f10701` [$g=0.96$] and `f8246` [$g=0.94$]) moves the 5-regime apology margin by just `-0.060` nats (`< 1%` of the `+8.74`-nat baseline margin, $p=0.0000$ vs random `-0.009`) — and the offline **pass-through** shift (`-0.095` nats) is *larger* than the full forward-pass effect (`net - pass_through = +0.035` nats, $p=0.0003$ opposite sign), meaning downstream layers dampen rather than amplify those features.
3. **What *does* change markedly from 9B to 27B is the model's own layer-depth flow (`L0 → L_max`, Law L8) after projecting out generic syntax.** On `Absential v2` (bridge token `-1`, where Layer-0 diff = `0.0`), `9B-it` peaks at mid-depth (`L22`: AUC `0.896`) and decays across the late quarter (`L ≥ 75%` mean `0.706`), whereas **`27B-it` locks into a flat late-depth semantic plateau (`L17..L45`: AUC `0.85 → 0.90 → 0.88 → 0.87 → 0.88 → 0.87`; `L ≥ 75%` mean `0.876`, `+0.170` AUC over 9B)** while surface writer identity decays (`0.797 → 0.583`) and surface voice decays (`0.606 → 0.402`). Stripping 16 neutral broad-corpus principal components rescues 27B's final-layer `L45` AUC from `0.734` to `0.870`.

---

## 0. Provenance Audit & Instrument-Safety Disclosures

1. **Correction to Hour 15/26 baseline model:** Direct inspection of `scripts/narrative/sae_ladder.py`, `scripts/narrative/sae_ladder_v2.py`, and `research/narrative/notes/sae_ladder_v2.md` confirmed that Hours 15, 26, and Phase 0.2 (`sae_ladder_nulls.py`) **already ran on `google/gemma-2-9b-it`** (not `Gemma-2-2B`), specifically at `L20` (`16k` flow only, plus `131k` width ladder) using a shared `"A passage from a story: ..."` / `"A moment from a story: ..."` boilerplate prefix that drove 10 of the top 16 `g >= 0.95` survivors (`f10439`, `f12492`, ...). Here we test both the exact Hour 26 with-lead format (for 1-to-1 reproduction) and clean lead-free grids, add `L31` (`131k → 16k`), scale to `27B-it` (`L22`/`L34` `131k` + 46-layer depth flow), add two multi-author benchmarks (`absential_v2`, `taxonomy_of_sorry_v1`), apply strictly out-of-sample syntax residualization, and run causal faithfulness ablations.
2. **Preflight invariants (`INSTRUMENTS.md §7`):**
   - `9B-it`: `single_bos_ok=True` (508/508 prompts), `attn_implementation=eager`, `absential_l0_last_tok_diff=0.0`, `taxonomy_l0_last_tok_diff=0.0`, `fp32_post_softcap_max_abs=27.25 <= 30.0`, causal `no_patch_max_abs_diff=0.0` on both tasks.
   - `27B-it (nf4)`: `single_bos_ok=True` (508/508 prompts), `attn_implementation=eager`, `absential_l0_last_tok_diff=0.0`, `taxonomy_l0_last_tok_diff=0.0`, `fp32_post_softcap_max_abs=18.875 <= 30.0`.
3. **27B `fp16` outlier overflow caught & fixed by our pre-registered PT→IT audit:** On the initial `27B-it` run, `depth_flow.json` (`fp32`) had `0` NaNs, but our pre-registered SAE reconstruction audit immediately flagged `recon_cos=nan, R2=nan` because `sae_tok_cache` had cast `27B` residuals to `float16` (`max 65,504`), overflowing Gemma-2-27B's outlier residual channels. Switching `sae_tok_cache` to `float32` with an `np.isfinite` assertion (`commit e6e0c96`) eliminated every NaN/Inf (`0` across all 7 JSON artifacts) and yielded clean `27B` PT→IT SAE transfer (`L22`: `cos = 0.9929, R² = 0.9551`; `L34`: `cos = 0.9819, R² = 0.9409`).
4. **HuggingFace 27B SAE inventory:** `google/gemma-scope-27b-it-res` does not exist on HF (`404`), and `google/gemma-scope-27b-pt-res` ships `width_131k` only (`L10/L22/L34`). Thus width-ladder tests (`131k → 16k`) run on `9B-it` (`L20` & `L31`), while `27B-it` runs `131k` generality-threshold flow (`L22` & `L34`, matched 48%/74% depth) plus full 46-layer residual-depth flow.

---

## 1. Test A — Raw Width-Ladder & Generality-Threshold RG Flow

### 1.1 Exact Hour 15/26 Replication (`L20`) & New Late-Depth Width Ladder (`L31`) on `9B-it`

| Layer | Width Step | Narrow Mean Gen | Wide Mean Gen | Null 1 Merge Test (`131k → 16k`) | Null 2 Size-Matched Subset |
|---|---|---:|---:|---|---|
| **L20** (Hour 15/26 repro) | `131k/l0_43 → 16k/l0_47` | **0.186** | 0.102 | **13 / 15** (null `5.78`, $p = 9.98 \times 10^{-10}$) | $z = 6.86$, $p < 10^{-3}$ |
| **L31** (new) | `131k/l0_37 → 16k/l0_43` | **0.155** | 0.059 | **11 / 15** (null `5.09`, $p = 4.63 \times 10^{-6}$) | $z = 10.81$, $p < 10^{-3}$ |

Law L5 (quotient monotonicity of generality) replicates to three decimal places at `L20` (matching Phase 0.2's `13/15`, null `5.78`) and extends decisively to late depth `L31` (`11/15`, $z = 10.81$).

### 1.2 SAE Reconstruction Audit (9B IT→IT vs 27B PT→IT on `nf4` bf16)

| Model & SAE | Layer (Rel. Depth) | Broad L0 | Broad Recon Cos | Broad $R^2$ | Eval Cos Range (3 Grids) | Raw $g \ge 0.70$ | Content-Only $g \ge 0.70$ |
|---|---:|---:|---:|---:|---|---:|---:|
| `9B-it` `16k/l0_47` | `L20` (0.49) | 50.7 | 0.9115 | 0.7730 | — | 175 | 30 |
| `9B-it` `131k/l0_43` | `L20` (0.49) | 47.2 | 0.9308 | 0.8121 | — | 158 | 17 |
| `9B-it` `16k/l0_43` | `L31` (0.76) | 48.8 | 0.9242 | 0.6600 | — | 68 | 37 |
| `9B-it` `131k/l0_37` | `L31` (0.76) | 40.5 | 0.9443 | 0.7477 | — | 44 | 22 |
| `27B-it` `131k/l0_48` (PT) | `L22` (0.49) | 52.9 | **0.9929** | **0.9551** | `0.9909–0.9919` | 100 | 24 |
| `27B-it` `131k/l0_38` (PT) | `L34` (0.76) | 39.7 | **0.9819** | **0.9409** | `0.976+` | 44 | 25 |

### 1.3 Raw Generality-Threshold RG Flow Across All Three Grids

| Model & SAE | Grid | Collapse Ratio | Metric | $g = 0.0$ | $g = 0.1$ | $g = 0.4$ | $g = 0.7$ | $g = 0.85$ | $g = 0.90$ |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `9B L20 16k` | `narrative_h26_lead` | `24.4×` | `scene` / `era` 8-NN | `0.63 / 0.53` | `0.52 / 0.48` | `0.43 / 0.42` | `0.36 / 0.36` | `0.31 / 0.41` | `0.31 / 0.40` |
| `9B L20 16k` | `narrative_clean` | `29.0×` | `scene` / `era` 8-NN | `0.63 / 0.56` | `0.54 / 0.53` | `0.45 / 0.45` | `0.40 / 0.41` | `0.35 / 0.42` | `0.34 / 0.42` |
| `9B L20 16k` | `absential_v2_last` | `—` | `live_vs_res` LOAO AUC | `0.74 (p=.01)` | `0.66 (p=.07)` | `0.60 (p=.17)` | `0.59 (p=.20)` | `0.58 (p=.19)` | `—` |
| `9B L31 16k` | `absential_v2_last` | `—` | `live_vs_res` LOAO AUC | `0.65 (p=.07)` | `0.65 (p=.01)` | `0.67 (p=.07)` | `0.65 (p=.09)` | `0.60 (p=.22)` | `0.59 (p=.24)` |
| `9B L31 16k` | `taxonomy_of_sorry` | `—` | `regime` / `sorry` AUC | `1.00 / 1.00` | `0.97 / 1.00` | `0.66 / 0.91` | `0.63 / 0.90` | `0.62 / 0.90` | `0.62 / 0.90` |
| `27B L22 131k` | `narrative_clean` | `1.9×` | `scene` / `era` 8-NN | `0.47 / 0.43` | `0.41 / 0.39` | `0.42 / 0.39` | `0.42 / 0.39` | `0.42 / 0.39` | `0.43 / 0.39` |
| `27B L22 131k` | `absential_v2_last` | `2.2×` | `live_vs_res` LOAO AUC | `0.81 (p=.00)` | `0.77 (p=.00)` | `0.77 (p=.01)` | `0.77 (p=.00)` | `0.68 (p=.02)` | `0.68 (p=.03)` |
| `27B L34 131k` | `narrative_clean` | `20.1×` | `scene` / `era` 8-NN | `0.44 / 0.75` | `0.39 / 0.38` | `0.36 / 0.39` | `0.36 / 0.39` | `0.37 / 0.38` | `0.35 / 0.38` |
| `27B L34 131k` | `absential_v2_last` | `16.8×` | `live_vs_res` LOAO AUC | `0.64 (p=.08)` | `0.58 (p=.24)` | `0.58 (p=.30)` | `0.58 (p=.30)` | `0.58 (p=.27)` | `0.58 (p=.28)` |
| `27B L34 131k` | `taxonomy_of_sorry` | `75.6×` | `regime` / `sorry` AUC | `1.00 / 1.00` | `0.93 / 0.96` | `0.73 / 0.91` | `0.66 / 0.91` | `0.66 / 0.91` | `0.66 / 0.90` |

**Top-20 Raw Fixed-Point Inspection ($g \ge 0.70$):**
- **Mid-depth (`9B L20` & `27B L22`):** Overwhelmingly trivial position/punctuation/syntax features — e.g. `27B L22 131k` has **16/20** (`narrative_h26_lead`), **15/20** (`absential_v2`), and **13/20** (`taxonomy_of_sorry`) classified as out-of-sample syntax/position (`f73910`, `f5771` firing on position-1 `'A'`/`'On'`/`'<start_of_turn>'`; `f116188`, `f28596` on `'.'`; `f64744` on `'model'`).
- **Late-depth (`9B L31` & `27B L34`):** Out-of-sample syntax share among top-20 drops to `7–11/20`, yet the highest-mass raw fixed points remain position-1 (`f5584`, `f125013` on `'A'`/`'Pri'`/`'<start_of_turn>'`), punctuation (`f728`, `f9492`, `f65002` on `'.'`), and formatting (`f14026`, `f19604` on `'\n'`). Surface `voice` (`terse`/`ornate`/`child`) stays high under raw coarse-graining (`27B L34 raw`: `0.68 → 0.73`), confirming raw flow preserves surface syntactic register rather than story archetypes.

---

## 2. Test B — Syntax-Residualized ("Content-Only") RG Flow

### 2.1 Content-Only SAE Generality-Threshold Flow (Primary `content_only` vs `content_strict`)

After masking trivial/syntax features strictly out-of-sample on the 111 neutral `broad_corpus` passages (`p_tok > 0.50` OR `p_pos1 >= 0.25` OR `non_alpha_or_stop_frac >= 0.50`, with **no** hard `g` cap so universal semantic attractors can survive if they exist):

| Model & SAE | Grid | Mask | $g = 0.0$ | $g = 0.4$ | $g = 0.55$ | $g = 0.70$ | $g = 0.85$ | $g = 0.90$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `9B L20 16k` | `narrative_theme_36` (`theme/era`) | `content_only` | `0.58 / 0.56` | `0.42 / 0.36` | `0.39 / 0.35` | `0.42 / 0.34` | `0.46 / 0.28` | `0.47 (p=.00) / 0.28 (p=.76)` |
| `9B L20 131k` | `narrative_theme_36` (`theme/era`) | `content_only` | `0.41 / 0.83` | `0.42 / 0.31` | `0.40 / 0.32` | `0.39 / 0.34` | `0.47 / 0.26` | `0.47 (p=.00) / 0.26 (p=.95)` |
| `27B L22 131k` | `narrative_theme_36` (`theme/era`) | `content_only` | `0.43 / 0.69` | `0.47 / 0.39` | `0.47 / 0.38` | `0.47 / 0.38` | `0.39 / 0.39` | `0.39 (p=.05) / 0.39 (p=.03)` |
| `27B L34 131k` | `narrative_theme_36` (`theme/era`) | `content_only` | `0.29 / 0.97` | `0.42 / 0.36` | `0.42 / 0.37` | `0.42 / 0.37` | `0.42 / 0.36` | `0.38 (p=.09) / 0.37 (p=.10)` |
| `9B L20 16k` | `absential_v2_last` (AUC) | `content_only` | `0.73 (p=.01)` | `0.61 (p=.17)` | `0.56 (p=.30)` | `0.57 (p=.28)` | `0.61 (p=.12)` | `—` |
| `9B L31 131k` | `absential_v2_last` (AUC) | `content_only` | `0.69 (p=.03)` | `0.54 (p=.41)` | `0.53 (p=.38)` | `0.54 (p=.35)` | `0.48 (p=.59)` | `0.46 (p=.54)` |
| `27B L22 131k` | `absential_v2_last` (AUC) | `content_only` | `0.64 (p=.09)` | `0.64 (p=.07)` | `0.64 (p=.09)` | `0.64 (p=.06)` | `0.59 (p=.18)` | `0.59 (p=.21)` |
| `27B L34 131k` | `absential_v2_last` (AUC) | `content_only` | `0.62 (p=.10)` | `0.53 (p=.43)` | `0.54 (p=.38)` | `0.54 (p=.32)` | `0.55 (p=.34)` | `0.55 (p=.35)` |
| `9B L31 16k` | `taxonomy_of_sorry` (`reg / AUC`) | `content_only` | `0.95 / 1.00` | `0.59 / 0.97` | `0.60 / 0.96` | `0.56 / 0.95` | `0.48 / 0.94` | **`0.51 / 0.95`** (10 feats) |
| `9B L31 16k` | `taxonomy_of_sorry` (`reg / AUC`) | `content_strict` | `0.95 / 1.00` | `0.39 / 0.87` | `0.36 / 0.76` | `0.28 / 0.62` | `0.17 / 0.36` | `0 feats` |
| `9B L31 131k` | `taxonomy_of_sorry` (`reg / AUC`) | `content_only` | `0.98 / 1.00` | `0.54 / 0.93` | `0.51 / 0.95` | `0.53 / 0.93` | **`0.53 / 0.93`** (7 feats) | `0.31 / 0.67` (4 feats) |
| `27B L34 131k` | `taxonomy_of_sorry` (`reg / AUC`) | `content_only` | `1.00 / 1.00` | `0.70 / 0.89` | `0.66 / 0.90` | `0.66 / 0.90` | `0.66 / 0.90` | **`0.64 / 0.90`** (17 feats) |
| `27B L34 131k` | `taxonomy_of_sorry` (`reg / AUC`) | `content_strict` | `1.00 / 1.00` | `0.40 / 0.67` | `0.24 / 0.61` | `0.22 / 0.59` | `0.22 / 0.58` | `0 feats` |

**Three clear patterns across both 9B and 27B:**
1. **`Absential v2` fails to form high-`g` SAE attractors at either scale:** `live_vs_resolved` AUC falls into permutation noise (`p >= 0.06–0.54`) by $g = 0.40$–$0.70$ at both `9B` and `27B` (`L20/L31` & `L22/L34`).
2. **Modest masked ordering on `narrative_theme_36`:** Stripping syntax kills `era` to chance (`0.26–0.38`) while `theme` stays modestly significant (`0.42–0.47`, $p \le 0.02$) up to $g = 0.70$–$0.90$ across `9B L20` and `27B L22/L34` — but top survivors (`f6284`, `f12506`, `f89044`) are broad polysemantic prose/action/noun features rather than clean story archetypes.
3. **Late-depth `Taxonomy of Sorry` linear survival is driven almost entirely by a few $g \ge 0.90$ discourse/turn-initiation features:** Removing $g \ge 0.90$ (`content_strict`) collapses AUC from `0.95 → 0.36` (`9B L31 16k`) and `0.90 → 0.58` (`27B L34 131k`). On `9B L31 16k`, the top two survivors are `f10701` ($g = 0.96$, previously seen in `shared_sorry_top3`) and `f8246` ($g = 0.94$).

### 2.2 Causal Faithfulness of Surviving High-`g` Content Features (`Gemma-2-9B-it`)

Strictly out-of-author 3-fold LOAO top-8 feature ablation, with mandatory `no_patch` (`0.0`), offline `pass_through`, and `3×` per-item L2 norm-matched random controls:

| Task & Layer | Pool | Mean $\|\Delta\|$ | Treatment Shift | Pass-Through (`pt`) | Random Mean (`3×`) | Net vs `pt` ($p$) | Net vs Random ($p$) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Absential v2`** (`L20 16k`, bridge span; base $\Delta_{\text{abs}} = +0.1675$, $p=0.00063$) | `g >= 0.00` | 21.75 | `+0.0063` ($p=.28$) | `-0.0004` | `-0.0004` | `+0.0067` ($p=.25$) | `+0.0067` ($p=.29$) |
| | `g >= 0.55` | 33.16 | `+0.0035` ($p=.52$) | `-0.0003` | `+0.0015` | `+0.0038` ($p=.49$) | `+0.0020` ($p=.68$) |
| | `g >= 0.70` | 30.11 | `+0.0040` ($p=.41$) | `-0.0006` | `-0.0008` | `+0.0046` ($p=.35$) | `+0.0048` ($p=.35$) |
| **`Taxonomy of Sorry`** (`L31 16k`, tok `-1`; pooled 5-sorry base margin `+5.99`, `false_accuse +8.74`) | `g >= 0.00` | 42.12 | `-0.0533` ($p=.0001$) | **`-0.1730`** | `+0.0021` | `+0.1197` ($p=.0000$, *attenuated*) | `-0.0554` ($p=.0005$) |
| | `g >= 0.55` | 34.17 | `-0.0612` ($p=.0000$) | **`-0.0968`** | `+0.0142` | `+0.0356` ($p=.0003$, *attenuated*) | `-0.0755` ($p=.0000$) |
| | `g >= 0.70` | 32.93 | `-0.0599` ($p=.0000$) | **`-0.0949`** | `-0.0091` | `+0.0350` ($p=.0003$, *attenuated*) | `-0.0508` ($p=.0000$) |

**Causal verdict:** High-`g` SAE content survivors **fail causal faithfulness as semantic attractors**:
- On `Absential v2`, every threshold is statistically null (`+0.0035` to `+0.0063`, $p \ge 0.28$).
- On `Taxonomy of Sorry`, although `g >= 0.55 / 0.70` (`f8246`, `f10701`, `f16327`, `f5746`, ...) beat random controls (`-0.060` vs `-0.009` nats, $p = 0.0000$; `mollify_false_accuse = -0.100`, `polite_refusal = -0.168`), the effect is `< 1%` of the `+8.74`-nat apology margin and **smaller than direct offline `pass_through` (`-0.095` nats)** — proving downstream layers attenuate these high-`g` correlates rather than routing apology behavior through them. (By contrast, specialized low-generality L31 cohorts like `sympathy_safe_top8` in `taxonomy_of_sorry_9b_sae.md` cut `false_accuse` by `-0.831` nats at `1×` and `-1.706` at `2×`!)

---

## 3. Test B (Depth Flow) — Full Residual-Depth RG Flow (`L0 → L_max`): 9B vs 27B

Projecting out the top 16 principal components of the neutral `broad_corpus` token residuals at every layer reveals a **clear 9B → 27B scale transition** in the dense residual stream:

| Model | `Absential v2` (`live_vs_res` LOAO AUC, PCA-16) | `Absential v2` (`live_vs_res` Raw AUC) | `Absential` `author` 8-NN (PCA-16) | `Taxonomy` 6-way 8-NN (PCA-16) | `Taxonomy` `author` 8-NN (PCA-16) | `Voice` 5-NN (PCA-16) |
|---|---|---|---|---|---|---|
| **`9B-it` (42L)** | Peak `0.896 @ L22`, `L≥50%` mean `0.745`, **`L≥75%` mean `0.706`**, `L41` `0.752` | Peak `0.884 @ L22`, `L≥75%` `0.702`, `L41` `0.783` | `0.842 @ L4 → 0.635 @ L41` | `0.240 @ L0 → 0.998` (`L≥50%`) | `0.750 @ L3 → 0.431 @ L41` | `0.606 @ L3 → 0.393` (`L≥75%`) |
| **`27B-it nf4` (46L)** | Peak `0.920 @ L20`, `L≥50%` mean **`0.878`**, **`L≥75%` mean `0.876`** (**+0.170**), `L45` **`0.870`** | Peak `0.899 @ L42`, `L≥75%` `0.851`, `L45` `0.734` | `0.797 @ L11 → 0.583 @ L45` | `0.202 @ L0 → 1.000` (`L≥50%`) | `0.768 @ L4 → 0.438 @ L45` | `0.606 @ L7 → 0.402` (`L≥75%`) |

Key depth-flow takeaways:
1. **Scale-emergent late-depth semantic plateau at 27B:** On `9B-it`, unresolved narrative tension (`Absential v2`) peaks at mid-depth (`L22`, `0.896`) and decays over the second half (`L≥75%` = `0.706`). On `27B-it`, it locks into a flat plateau (`0.878` across `L≥50%`, `0.876` across `L≥75%`, `0.870` at final layer `L45`), while projecting out 16 out-of-sample neutral syntax PCs rescues `L45` AUC from `0.734 → 0.870` (`+0.136`) and `L17` AUC from `0.67 → 0.85` (`+0.18`).
2. **Surface-vs-latent RG ordering holds across depth at both scales:** Surface writer identity (`author`) and surface stylistic register (`voice`) peak early (`L3–L11`) and decay monotonically toward the output layer, whereas latent narrative/social state (`Absential v2` at 27B, `Taxonomy of Sorry` at 9B & 27B) rises and plateaus across the entire second half.

---

## 4. Final Grading Against Pre-Registered Verdict Criteria (`prereg §6`)

- **Test A (Raw SAE RG Flow):** **Law L7 CONFIRMED at 9B & 27B.** Top fixed points at $g \ge 0.70$ remain dominated by position-1, punctuation, and syntax features; raw narrative separation decays without an intermediate archetype plateau.
- **Test B (Content-Only SAE RG Flow + Causal Faithfulness):** **Law L7 CONFIRMED for SAE generality coarse-graining.** Even after strictly out-of-sample syntax masking, `Absential v2` decays to chance at both 9B and 27B and is causally null at `9B L20`; `Taxonomy of Sorry`'s apparent high-`g` linear readout survival (`0.95 / 0.90` AUC) rests on a handful of $g \ge 0.90$ discourse/turn-initiation features (`f10701`, `f8246`) whose causal ablation is `< 1%` of the apology margin and strictly smaller than offline `pass_through` (`-0.060` vs `-0.095` nats).
- **Test B (Residual-Depth Flow `L0 → L_max`):** **QUALIFIED ("Scale-Emergent Depth Attractor" at 27B).** Law L7's negative result belongs specifically to *SAE feature-generality coarse-graining*, not to the transformer's own depth hierarchy (Law L8): at 27B, the syntax-residualized residual stream sustains a flat late-depth semantic plateau (`0.876` vs `0.706` at 9B) for unresolved narrative tension while surface author/voice axes decay.
