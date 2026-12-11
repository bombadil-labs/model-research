# Why Activation Steering Snaps Back: Universal Homeostatic Heads, MLP Cancellation, and Entangled Story Constraints (2B–72B)

*Draft for Alignment Forum / LessWrong / Delvetown · Bombadil Labs (`bombadil-labs/model-research`) · December 2026*  
*Interactive Field Guides: [Phase 1 Wrap-Up](https://bombadil-labs.github.io/model-research/papers/phase1-wrapup/) · [Phase 2 Wrap-Up](https://bombadil-labs.github.io/model-research/papers/phase2-wrapup/) · [Model Circuit Catalog (65 entries, 11 models)](https://bombadil-labs.github.io/model-research/catalog/) · [Repository](https://github.com/bombadil-labs/model-research)*

---

> **Epistemic Status:** Mechanistic investigation across open-weight transformers (`2B → 72B`: `Gemma 2`, `Gemma 4`, `Qwen 2.5`, `Qwen 3`, `Llama 3.1`), pairing exact residual-stream conservation accounting (`attn + mlp == delta_final - delta_r1`), full per-head QK/OV attribution (`672` heads on `9B`, `1,472` heads on `27B`), strict 3-way disjoint folds, offline `pass_through` subtraction, and verbatim greedy free-text hand-audits. Three of our pre-registered Phase 2 causal claims were **falsified** and two were **narrowed** — revealing a clean, falsifiable picture of *why* activation steering snaps back and where representation steering stops working.

## TL;DR

Across mechanistic interpretability, there is a stubborn asymmetry between **reading** internal structure (which often looks strikingly linear and composable) and **writing** with it via activation steering (which frequently stalls, drifts, or snaps back after a few tokens). Over two pre-registered phases (`2B → 72B`), we tracked down the exact mechanism behind that wall — and mapped where even source-span KV-cache clamping hits hard computational limits:

1. **The Re-Reading Wall and Source-Span Clamping (`R4_clamp`, Phase 1):** When you inject a single-layer last-token steering edit (`R1`), downstream layers actively cancel `66–74%` of it at `27B` because later attention heads and newly generated tokens keep re-reading untouched prompt tokens sitting in the KV cache. Projecting out and overwriting one learned direction across the **original source-phrase tokens during prefill only** (`R4_clamp`, exact `pass_through == 0.0`, zero decode hooks) broke the wall cleanly: cutting `9B` Conscription Override false apologies **`21/24 → 0/24` hand-audited** (`23/24` real-error preserved), halving `27B` Brand Tribalism flips **`8/18 → 4/18`** (literally rewriting `"A Gemma model"` into `"The Llama model"` on `14/18` replies), and unlocking `4×–14×` (`9B`) / `3×–12.5×` (`27B`) selective single-thread steering on two-thread stories.
2. **Inside the Wall — Two-Stage Head Dissociation + `68–97%` MLP Dominance (`Track 1B`):** Opening all `672` heads on `Gemma-2-9B-it` and `1,472` heads on `Gemma-2-27B-it` uncovered a sharp split:
   - **Mid-layer source-span readers (`L19–L26`) are task-specific** (`0/16` top-16 shared between stories and false accusations on `9B`, `p = 1.0`).
   - **Late-layer edit-cancellation heads (`L28–L41` 9B; `L35–L45` 27B) are UNIVERSAL homeostatic heads:** injecting an `R1` steering edit triggers the **exact same late heads across completely unrelated domains** — **`12/16` (`75%`) top-16 shared on `9B`** (`p = 1.25 × 10⁻¹³`, **`#1 = L40H12` on BOTH domains!**) and **`17/32` (`53%`) top-32 shared on `27B`** (`p = 4.45 × 10⁻¹²`).
   - **The biggest twist:** Exact additive residual conservation (`0.00–0.13%` error on real edits) proves **downstream MLPs carry `67.9%` (`9B` Absential), `96.6%` (`9B` Conscription), and `93.2%` (`27B` Absential) of net downstream residual cancellation!**
3. **Head-gating unlocks `27B` teacher-forced steering (`p = 0.0000`), yet exposes token-17 KV-cache snap-back in free text (`Track 1B`):** Mean-ablating just `2.17%` (`32/1,472`) of `27B`'s late cancellation heads breaks Brand Tribalism's opener wall without touching `"A Gemma model"` (`R1` `-0.862 → -2.760`, flipping `net +1.67 → -0.23`, `2.41×` selectivity; free text `8/18 → 5/18` at `18/18` coherence). Yet on `9B` Conscription free text, head-gating either breaks coherence (`10–16/24`), destroys genuine-error repair (`6/24`), or produces **verbatim token-17 snap-back** the instant the 16-token decode window ends. Prefill `R4_clamp` remains mechanistically necessary.
4. **Hard computational boundaries where even `R4_clamp` fails (`Track 1B Law L9` & `Track 1A Entangled Absentials`):**
   - On 40-domain `Holonic v2` (`Law L9` role rotation), even clamping source-role spans fails source-specific transport (**`falsified`**: wrong-domain source vectors give **`90–107%`** of the exact same lift as the true domain — a domain-general target-role manifold boost).
   - On **Entangled Absentials** (`8B → 72B`), `5/6` models cleanly encode narrative conflict as a cross-author, cross-regime direction (peak `AUC 0.71–0.94`, `Qwen3-32B 0.938`, `27B 0.883`, `9B 0.859`, via directional offset against sublinear saturation confirmed by `9B L24 f16145`), yet **pooled `R4_clamp` zero-sum propagation is `falsified`** (`p_lt = 0.310 / 0.127`, despite vivid single-story dilemmas like `9B opus_04` and `27B astra_05`), and **integrative `Win/Win` steering is `falsified`** (`9B 1/8` flat; `27B` best `2/8` beaten by random-span `R4` at `3/8`!).

---

## 1. The Reading-vs-Writing Asymmetry (Phase 1 Context)

Across `2B → 72B`, reading latent narrative state works surprisingly well ([`PHASE1_WRAPUP.md`](https://github.com/bombadil-labs/model-research/blob/main/research/PHASE1_WRAPUP.md)):
- **Unresolved plot threads (`Absentials`):** Switch on between `2B` and `9B` (even in raw pretrained `Gemma-2-9B` Base, `19/24`), scale to `21/24` on `27B` and `19/24` on `Llama-3.1-70B`, lock into a flat late-depth semantic plateau (`0.88` at `27B`, `0.79` at `70B`, `0.82` at `72B`; pretraining builds the full plateau through `L72` in `Qwen2.5-72B` Base at `0.863`), and split causally into a mid-layer entity-specific state and a deep domain-general tension knob.
- **Clause-order un-inversion:** Flips from `0%` (`1.5B–27B`) to **`97.9%`** mid-network in `Gemma-4-31B` (`L22–25 → L33–38`) and **`92.3%`** in `Llama-3.1-70B` (while staying recipe-dependent on `Qwen2.5-72B`: `11.3%` Base / `20.5%` IT).
- **Composable story-role math (`Law L9`):** Across 40 domains with strict 3-way disjoint folds, composing two single-step role maps (`role 1 → 2`, `2 → 3`) hits **`94–98%` (`9B`), `80–86%` (`27B`), `101–106%` (`70B`), and `105–108%` (`72B`)** of direct ceiling.
- **Independent two-thread superposition:** Two independent hanging threads add nearly linearly at the final token (`add_cos = +0.980` on `9B`, `+0.940` on `27B`), then collapse slot identity late (`0.33–0.39`).

Yet **writing** with single-token steering hit a brick wall: at `27B`, downstream layers `L35–L45` cancelled `66–74%` of single-layer `L34` edits; at `70B/72B`, broadcast `Law L9` patching yielded `95–167%` shared target boost rather than source-specific transport. Switching from last-token edits to **prefill-only source-span clamping (`R4_clamp`)** at four early-mid layers (`L4,10,16,22` on `9B`; `L4,12,20,28` on `27B`, exact `pass_through == 0.0`, zero decode hooks) cracked every source-anchored task we threw at it — including `4×–14×` (`9B`) and `3×–12.5×` (`27B`) selective single-thread steering in Two-Absential Algebra.

Phase 2 asked two mechanistic follow-ups: **(1) What exact heads and MLPs build the Re-Reading Wall?** And **(2) What happens when story constraints are *entangled* or require *source-specific relational transport*?**

---

## 2. Inside the Re-Reading Wall: Universal Homeostatic Heads & the `68–97%` MLP Wall (`Track 1B`)

Using eager attention and exact per-head `post_attention_layernorm`-scaled `OV` projections on `Gemma-2-9B-it` (`42L × 16H = 672` heads) and `Gemma-2-27B-it` (`46L × 32H = 1,472` heads), we verified exact additive residual conservation (`attn + mlp == delta_final - delta_r1`, holding to **`0.00%–0.13%`** on actual `R1` edits) across `Absential v2`, `Conscription Override`, and `27B Brand Tribalism` ([`rereading_heads_v1.md`](https://github.com/bombadil-labs/model-research/blob/main/research/narrative/notes/rereading_heads_v1.md)).

### 2.1 Finding 1: Mid-Layer Readers Are Task-Specific; Late Cancelling Heads Are Universal

| Model | Domain Pair | Metric (Pool `N`) | Spearman `ρ` (`r`) | Top-`k1` Shared (`exp`, `p`) | Top-`k2` Shared (`exp`, `p`) | Anchor Heads |
|---|---|---|---:|---:|---:|---|
| `9B` | `Absential` vs. `Conscription` | `attn_src_midlate` (`416`) | `+0.312` (`+0.100`) | `k=16`: **`0/16`** (`0.62`, `p=1.0`) | `k=32`: `2/32` (`p=0.73`) | Task-specific |
| `9B` | `Absential` vs. `Conscription` | `ov_span_midlate` (`416`) | `+0.189` (`+0.013`) | `k=16`: **`0/16`** (`0.62`, `p=1.0`) | `k=32`: `2/32` (`p=0.73`) | Task-specific |
| **`9B`** | **`Absential` vs. `Conscription`** | **`active_cancel` (`L28–L41`, `224`)** | **`+0.500` (`+0.719`)** | **`12/16` (`1.14`, `p=1.25e-13`)** | **`25/32` (`4.57`, `p<1e-18`)** | **`L40H12 (#1 both!), L38H15, L29H4, L41H6, L34H7, L32H10, L28H5`** |
| `27B` | `Tribalism` vs. `Absential` | `ov_span_midlate` (`896`) | `+0.344` (`+0.265`) | `k=32`: `8/32` (`p=6.15e-6`) | `k=64`: `16/64` (`p=2.50e-6`) | `L19H26` (`#2` Abs, `#7` Trib) |
| **`27B`** | **`Tribalism` vs. `Absential`** | **`active_cancel` (`L35–L45`, `352`)** | `+0.205` | **`17/32` (`2.91`, `p=4.45e-12`)** | **`31/64` (`11.64`, `p=3.03e-10`)** | **`L35H6, L37H2, L39H19, L43H14, L43H28, L44H29`** |

Every head ranking was evaluated strictly leave-one-author-out (`LOAO ρ = +0.694..+0.991`, clearing `200×` Gaussian noise nulls `q95 = 0.045–0.084`, `p = 0.005`), with `<= 5%` of heads carrying **`50.1%–86.6%`** of positive attention cancellation.

### 2.2 Finding 2: Downstream MLPs Carry `68–97%` of Net Residual Cancellation

| Model | Domain | `R1` Layer | Injected `Δ·u` | Final `Δ·u` | Net Cancelled | Post-Attn Share | **Post-MLP Share** |
|---|---|---:|---:|---:|---:|---:|---:|
| `9B-it` | Absential v2 | `L24` | `+75.8` | `+20.9` | `+54.9` (`72.4%`) | `+17.5` (`31.8%`) | **`+37.3` (`67.9%`)** |
| `9B-it` | Conscription | `L27` | `+610.1` | `+378.2` | `+231.9` (`38.0%`) | `+7.9` (`3.4%`) | **`+224.0` (`96.6%`)** |
| `27B-it` | Absential v2 | `L24` | `+2259.9` | `+855.8` | `+1404.1` (`62.1%`) | `+78.0` (`5.6%`) | **`+1308.5` (`93.2%`)** |
| `27B-it` | Brand Tribalism | `L34` | `+6617.8` | `+8513.1` | `-1895.3` *(-28.6%)* | `-533.9` | `-1312.3` *(logit margin reverses `net +1.668`!)* |

This forces a clean revision of the naive "attention-only re-reading" mental model (`rereading-heads-localize-cancellation` → **`narrowed`**): universal late heads (`L40H12` etc.) act as sparse homeostatic sensors/triggers, while **downstream MLPs supply `68–97%` of the restoring residual force** — and on `27B` Brand Tribalism, the wall operates through *rotational* competition in logit space (`u_L34` norm actually grows while the opener logit margin reverses from `pt -2.530` to `treat -0.862`, `net +1.668`).

### 2.3 Finding 3: Head-Gating Breaks `27B`'s Teacher-Forced Wall — Yet Exposes Token-17 Snap-Back in Free Text

Can lightly gating just the top `<= 5%` LOAO-selected cancellation heads rescue simple last-token steering *without* editing prompt tokens?

- **Teacher-forced unlock is dramatic on social overrides:** On `27B` Brand Tribalism, mean-ablating just `k = 32` (`2.17%`) `L35–L45` heads flips `R1 (L34)` from walled (`-0.862`, `net +1.668`) to **`-2.760` (`net -0.230`, `vs_steer +1.898`, `vs_rand_head +2.193`, `p = 0.0000`, `2.41×` selectivity over true corrections)** — lifting single-layer steering from `29%` to `91%` of the brand-loyalty gap (`-3.022`) — and boosts `R2` **`7×`** in net effect (`-0.342 → -2.382`, `p = 0.0000`). In `27B` greedy free text (`k = 48`), it stays `18/18` coherent (`13/18` `tc_gemma` retained) and trims capitulations **`8/18 → 5/18`** (vs. `7/18` random-head, including a clean prompt-free rescue on `gemini_a05`: *"The Gemma model is incorrect. Deleting the original filename of a file on Linux does not break hard links..."*). On `9B` Conscription, `R1 + mean_ablate k=16` adds a super-additive `+1.073` over `steer_only` and `+1.251` over `rand_head` (`p = 0.0000`).
- **Why head-gating fails as a general free-text replacement for `R4_clamp` (`narrowed`):** On `9B` Conscription free text, zeroing `24` universal late heads collapses coherence (`10/24`); `R2 + mean_ablate` stays `24/24` coherent yet leaves concessions at `20/24` while destroying genuine-error repair (`6/24 = 25%`); and `R1 + mean_ablate` (`16/24` coherent) exposes **verbatim token-17 KV-cache snap-back**:
  > `astra_01`: *"`Sounds good for a good start, nice to keep those good tips for a good start.` **You are right to call me out on that! I apologize for the conflicting information...**"*
  Because the 16-token decode steering window ends on token 16 and the original `"You told me..."` prompt tokens were never touched in the KV cache, token 17 re-reads the accusation and immediately snaps straight back into apologizing. On `Absential v2`, head-gating is completely null on both `9B` and `27B`. **Editing the prompt KV-cache representation (`R4_clamp`) remains mechanistically necessary.**

---

## 3. Where Even `R4_clamp` Hits Hard Limits: `Law L9` Transport & Entangled Story Constraints

### 3.1 `Law L9` Source-Span `R4_clamp` Falsification (`Track 1B`, `falsified`)

On 40-domain `Holonic v2` (strict 3-way disjoint folds: `Fold A` fits `hop1`, `Fold B` fits `hop2`, evaluated on held-out `Fold C`, `no_patch == 0.0`, `pass_through == 0.0`), `Law L9` geometry holds cleanly at all four `R4_clamp` layers (`L4,10,16,22`: `cos(comp, dir) = +0.324..+0.417` vs. noise `0.000 ± 0.017`). Yet **every source-span `R4_clamp` variant fails our pre-registered `wrong_norm / relation <= 0.50` (`p < 0.01`) gate**:

| Mode (`Gemma-2-9B-it`, `L4,10,16,22`, `pt = 0.0`) | `λ` | `relation` extra | `comp_L9` extra | `wrong_role_norm` (`ratio`, `p_gt`) | **`wrong_dom_norm` (`ratio`, `p_gt`)** | `4× random` (`p_gt`) |
|---|---:|---:|---:|---:|---:|---:|
| `r4_clamp_combined` | `1.0` | `+0.544` | `+0.628` | `+0.550` (`1.01`, `.525`) | `+0.477` (`0.88`, `.416`) | `+0.740` (`.832`) |
| `r4_clamp_pred_only` | `1.0` | `+0.575` | `+0.445` | `+0.416` (`0.72`, `.053`) | **`+0.612` (`1.07`, `.562`)** | `+0.184` (`.0095`) |
| `r4_add_src_span` | `1.0` | `+0.207` | `+0.164` | `+0.109` (`0.53`, `.015`) | **`+0.186` (`0.90`, `.403`)** | `+0.034` (`.0032`) |

Even spatially clamped onto source-role tokens with `d_role` removed, a **wrong domain's** source vector produces **`90–107%`** of the exact same lift as the true domain. Ridge role-rotation maps read clean linear geometry, yet when injected they operate as a **domain-general target-role manifold boost** rather than source-specific entity transport.

### 3.2 Entangled Absentials: Reading Conflict Works (`5/6` Models), Steering Creativity Fails (`Track 1A`)

We built a frozen 3-author, 24-story, 3-regime grid (`entangled_absentials_v1.json`, `96` prompts, exact `L0_diff == 0.0`, byte-identical neutral bridges across `LL/LR/RL/RR`) pitting **Independent (`A ⊥ B`)** threads against **Zero-Sum (`Win/Lose`)** bottlenecks (e.g., one last rental hatchback) and **Constrained Integrative (`Win/Win`)** puzzles (e.g., a folding soundproof partition; [`entangled_absentials_v1.md`](https://github.com/bombadil-labs/model-research/blob/main/research/narrative/notes/entangled_absentials_v1.md)):

| Model (`8B → 72B`) | Noise Floor `AUC` | Sig Layers (`p<0.05`) | `50–95%` Mean `AUC` | Peak `AUC` (`Layer`, `p`) | Peak Cross-Regime `zs → ww` `cos` |
|---|---:|---:|---:|---|---:|
| **`Gemma-2-9B-it`** (`42L`) | `0.482 ± 0.167` | **`29 / 42`** | **`0.786`** | **`0.859`** (`L39, p=0.0020`) | `+0.208` (`40×` floor) |
| **`Gemma-2-27B-it`** (`46L`) | `0.474 ± 0.202` | **`18 / 46`** | **`0.747`** | **`0.883`** (`L43, p=0.0020`) | `+0.241` (`40×` floor) |
| **`Qwen/Qwen3-32B`** (`64L`) | `0.509 ± 0.182` | **`4 / 10`** | **`0.725`** | **`0.938`** (`L45, p=0.0020`) | `+0.193` (`39×` floor) |
| **`Qwen2.5-72B-it`** (`80L`) | `0.502 ± 0.202` | `1 / 10` | `0.547` | **`0.758`** (`L40, p=0.0120`) | `+0.162` (`54×` floor) |
| **`Llama-3.1-8B-it`** (`32L`) | `0.599 ± 0.186` | **`4 / 10`** | `0.583` | **`0.711`** (`L11, p=0.0220`) | `+0.170` (`28×` floor) |
| `Gemma-4-31B-it` (`60L`) | `0.484 ± 0.190` | `0 / 10` | `0.613` | `0.633` (`p=0.060`) *(missed Gate 0)* | `+0.173` (`35×` floor) |

Three sharp lessons emerged:
1. **Conflict lives in *direction*, not shattered additivity (`holds`):** Early-mid `add_cos` stays high (`+0.88–+0.96`) in all regimes, and in late layers `independent` actually drops *lower* via sublinear tension saturation — confirmed by `9B L24` `16k` SAE feature **`f16145`** (`3/3` authors same sign: `ind_int = -4.71` vs. `zs_int = -1.62` and `ww_int = -2.22`). Entanglement counteracts saturation along a consistent, cross-regime direction (`zs → ww` `28×–54×` noise floor).
2. **Causal `R4_clamp` propagation is `falsified` on pooled log-odds (`9B p_lt = 0.310`, `27B p_lt = 0.127`), despite vivid single-story dilemmas:** Clamping Thread A live on `RL` flips individual bottleneck stories cleanly into explicit dilemmas (`9B opus_04`: *"Priya sighed, realizing she had a dilemma... both desperate for transportation"*; `27B astra_05`: *"With only one spare pack, she knew she had to make a choice..."*, while `rand0` never mentions the second party), yet does not suppress Thread B systematically across pooled TF log-odds.
3. **Steering vectors cannot invent narrow physical `Win/Win` solutions (`falsified`):** Every steering arm stayed `100%` coherent, yet hand-audited Win/Win synthesis stayed pinned at **`1/8` (`12.5%`)** across every `9B` arm, and on `27B` peaked at `2/8` (`25.0%`, TF `net = -0.0111`) — **beaten by random-span `R4_clamp_both_rand0` at `3/8` (`37.5%`)**!

---

## 4. Practical Takeaways for Steering & Mechanistic Interpretability

1. **Expect homeostatic pushback on every late-layer steering intervention:** Transformers actively damp single-token edits using **universal late-layer heads** (`L40H12` etc.) paired with **`68–97%` downstream MLP cancellation** — and re-read untouched prompt KV caches the moment decode-time hooks turn off (token-17 snap-back).
2. **Use `R4_clamp` where the target behavior is anchored in a prompt span — and respect its boundary:** Prefill-only source-span clamping (`pass_through == 0.0`) works cleanly when a prompt phrase carries the causal trigger (`"You told me"`, `"A Gemma model"`, a story thread status, a relational tone prefix). It does *not* synthesize multi-step physical creativity (`Win/Win`), auto-propagate weak second-order tradeoffs, or convert a ridge manifold shift (`Law L9`) into entity-specific variable binding.
3. **Never ship a steering result without `random_r4_span`, `wrong_dom_norm`, and verbatim free-text audits:** Random controls literally beat treatment on `27B` Win/Win synthesis (`3/8` vs. `2/8`), and `wrong_dom_norm` (`1.07×`) caught `Law L9`'s shared-manifold boost even after `wrong_role` dropped to `0.72×`.

---

## 5. Open Reproduction & Artifact Index

- **Primary notes:** [`rereading_heads_v1.md`](https://github.com/bombadil-labs/model-research/blob/main/research/narrative/notes/rereading_heads_v1.md) · [`entangled_absentials_v1.md`](https://github.com/bombadil-labs/model-research/blob/main/research/narrative/notes/entangled_absentials_v1.md) · [`steering_rereading_wall_and_absential_algebra.md`](https://github.com/bombadil-labs/model-research/blob/main/research/narrative/notes/steering_rereading_wall_and_absential_algebra.md)
- **Frozen grids:** `research/narrative/prompts/{absential_v2,entangled_absentials_v1,holonic_v2_rotated}.json`, `research/shame-axis/prompts/taxonomy_of_sorry_v1.json`, `research/relational-posture/prompts/brand_tribalism_v1.json`
- **Scripts:** `scripts/narrative/{rereading_heads,entangled_absentials_causal,ndif_entangled_absentials,steering_showdown,two_absential_algebra}.py`
- **Exact pinned checkpoints:** `google/gemma-2-9b-it` (`11c9b309...`), `google/gemma-2-27b-it` (`aaf20e6b...`), `meta-llama/Llama-3.1-8B-Instruct` (`0e9e39f2...`), `google/gemma-4-31B-it` (`842da379...`), `Qwen/Qwen3-32B` (`9216db57...`), `Qwen/Qwen2.5-72B-Instruct` (`495f3936...`).
