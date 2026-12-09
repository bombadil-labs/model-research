# Absential v2 — Scaling Results Across the Gemma-2 Ladder (`2B → 9B → 27B`)

*Pre-registration:* `research/narrative/notes/absential_v2_prereg.md`
*Frozen stimulus grid:* `research/narrative/prompts/absential_v2.json` (SHA-256 `7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692`, 24 items: 3 independent model authors × 4 absence types × 2).
*Battery & Colab runner:* `scripts/narrative/absential_v2.py`, `scripts/narrative/absential_v2_colab.py` (9/9 unit tests passing in `tests/narrative/test_absential_v2.py`).
*Phase 1 2B baseline note:* `research/narrative/notes/absential_v2_2b_baseline.md`.

---

## 1. Run Provenance & Preflight Verification (All 5 Models)

Every model was evaluated on the exact same frozen 24-item grid with `use_cache=False` (batch size 1), fp32 post-softcap logits (`model.output.logits`), `logits_to_keep`, exact single-`<bos>` enforcement, token-identical `neutral_bridge` verification, and mandatory Stage 3 controls (`no_patch`, `pass_through`, `4× random_norm_matched`, and `wrong_item` from a strictly different author and absence type) at every tested layer.

| Tag | Model Checkpoint | HF Revision | Hardware | Precision / Quant | Stride (Layers) | Preflight | `ltk` / `L0` / `no_patch` / `pt≥1` | KV diag |
|---|---|---|---|---|---|---|---:|---:|
| `g2b_base` | `google/gemma-2-2b` | `c5ebcd40d208330abc697524c919956e692655cf` | Local RTX 3060 Ti (8 GB) | `bf16` / none | `2` (15) | **PASS** | `0 / 0 / 0 / 0` | `2.38e-04` |
| `g2b_it` | `google/gemma-2-2b-it` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` | Local RTX 3060 Ti (8 GB) | `bf16` / none | `2` (15) | **PASS** | `0 / 0 / 0 / 0` | `9.93e-03` |
| `g9b_base` | `google/gemma-2-9b` | `33c193028431c2fde6c6e51f29e6f17b60cbfac6` | Colab NVIDIA L4 (22 GB) | `bf16` / none | `6` (9) | **PASS** | `0 / 0 / 0 / 0` | `7.94e-03` |
| `g9b_it` | `google/gemma-2-9b-it` | `11c9b309abf73637e4b6f9a3fa1e92e615547819` | Colab NVIDIA L4 (22 GB) | `bf16` / none | `4` (13) | **PASS** | `0 / 0 / 0 / 0` | `1.41e-03` |
| `g27b_it` | `google/gemma-2-27b-it` | `aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0` | Colab NVIDIA L4 (22 GB) | `bf16` compute / `nf4`\* | `8` (8) | **PASS** | `0 / 0 / 0 / 0` | `1.33e-02` |

*\*Hardware & quantization note for `g27b_it`:* Colab's standard `--gpu A100` provisioned a 40 GB A100 (`39.49 GiB`), which OOM'd loading unquantized `bf16` 27B (`54.4 GB`), while `G4` (96 GB) and `H100` (80 GB) returned HTTP 503 capacity errors. `g27b_it` therefore ran via bitsandbytes double-quantized `nf4` weights with native `torch.bfloat16` embeddings, residual stream, attention, and compute (`torch.isfinite` asserted on all logits; all preflight invariants passed).

---

## 2. Executive Summary

1. **Clean behavioral emergence across scale (`2B → 9B → 27B`) — NOT an instruction-tuning artifact:**
   - **Both 2B models FAIL Gate 0** (`g2b_base`: `+0.0285`, `13/24`, $p=0.117$; `g2b_it`: `+0.0630`, `17/24`, $p=0.038$).
   - **Both 9B models AND 27B-it PASS every Gate 0 criterion decisively:**
     - `g9b_base`: **`+0.0940`** (`19/24`, exact $p = 0.00167$, all 3 authors positive) — a **3.3× jump** in pure pretrained next-token prediction.
     - `g9b_it`: **`+0.1675`** (`20/24`, exact $p = 0.000316$, all 3 authors positive).
     - `g27b_it` (`nf4/bf16`): **`+0.2330`** (`21/24`, exact $p = 0.000135$, **all 3 authors individually significant at $p < 0.05$**).
   - **Simultaneous suppression of topic-mention carryover:** While net absential pull `Δ_abs` climbs **8.2×** (`+0.0285 → +0.2330`), the topic-carryover floor `Δ_topic = pull(resolved) − pull(never_introduced)` **shrinks** with scale on `-it` (`+0.844 → +0.770 → +0.670`), raising the `Δ_abs / Δ_topic` signal-to-priming ratio **10×** from `3.5%` (2B base) and `7.5%` (2B-it) to **`21.7%`** (9B-it) and **`34.8%`** (27B-it). Larger models stop being fooled by resolved keyword mentions and track genuine narrative state.
2. **Staged absence-type emergence (`physical → social obligation → epistemic secret`):**
   - At **2B-it**, only physical absences (`hidden_hazard` `+0.157`, `missing_object` `+0.143`) pull positively; social obligations (`unfulfilled_debt` `-0.016`) and secrets (`unspoken_secret` `-0.032`) fail.
   - At **9B (both base and `-it`)**, `unfulfilled_debt` switches on dramatically (`6/6` positive, $p = 0.0156$; `+0.171` base, **`+0.340`** `-it`), joining `hidden_hazard` (`6/6`, `+0.196` base, `+0.282` `-it`).
   - At **27B-it**, `hidden_hazard` (`+0.344`, `6/6`), `unfulfilled_debt` (`+0.318`, `6/6`), and `missing_object` (`+0.255`, `5/6`) are all strong, while `unspoken_secret` finally crosses positive (`+0.015`, `4/6`) — remaining the hardest, Theory-of-Mind-heavy category.
3. **Stage 2 internal representation strengthens monotonically with scale (and stays orthogonal/anti-aligned with topic carryover):**
   - At token `-1` of the byte-identical `neutral_bridge` (Layer-0 exact `0.500` / `0.000`), LOTO and LOAO difference-in-means probes reach **100.0% paired accuracy** ($p_{\text{perm}} = 0.0050$) across mid/late layers of 9B-base, 9B-it, and 27B-it, while peak unit-normalized mean paired cosine climbs monotonically: **`+0.237`** (2B base) → **`+0.260`** (2B-it) → **`+0.295`** (9B base) → **`+0.381`** (9B-it) → **`+0.413`** (27B-it, L24).
   - Eager attention from token `-1` back to `setup + status` is reliably higher on `live` than `resolved` across 22/24 mid-to-late layers in `g9b_it` (L17–L40) and 15/46 layers (concentrated in L37–L45, $p = 0.0001–0.0008$) in `g27b_it`.
4. **Stage 3 mechanistic headline — a replicated two-component causal state across depth (entity-specific → domain-general narrative tension), confirmed in BOTH 9B-base and 9B-it (and partially in 27B-it):**
   - Across all 5 models, `bridge_span` causal transplant/erasure strongly outperforms `last_token` alone (though a real `last_token`-only causal bottleneck crystallizes at 9B-it L20 [`+0.0120`, $p<0.001$ vs controls] and 27B-it L16–L24 [`+0.0097` implant; `-0.0100` erase, $p=0.020$ vs `pt`, $p=0.046$ vs `rnd`]).
   - **The two-stage depth transition (9B-it and 9B-base):**
     - **~40–45% depth (L16–L20):** Causal transplant peaks (`+0.0547` = **32.7%** of `Δ_abs` at 9B-it L20, `tr−rnd p=0.001`; `+0.0294` = **31.3%** at 9B-base L18, `tr−rnd p=0.002`) with a strong **entity-specific** component (`same_item > wrong_item`: $p=0.011$ at 9B-it L16, $p=0.039$ at L20; $p=0.009$ at 9B-base L18).
     - **~55–75% depth (L24–L36):** The entity-specific bonus vanishes and a **pure domain-general "live absential / narrative tension" state** takes over — patching `h_live − h_resolved` from a story of a *different author and different absence type* causally lifts item $i$'s *own* payoff above norm-matched random noise (**9B-it L24:** `wrong_item = +0.0248` vs `same_item = +0.0282`, `wi−rnd p = 0.002`; **9B-base L24:** `wrong_item = +0.0137` vs `same_item = +0.0199`, `wi−rnd p = 0.001`), and its negation **erases** item $i$'s own payoff (**9B-it L24:** `wrong_item = -0.0132`, `wi−rnd p = 0.010`; **9B-base L24:** `wrong_item = -0.0156`, `wi−rnd p = 0.002`)!
   - **At 27B-it (`stride 8`, `nf4/bf16`):** Both components appear (`L8`: purely entity-specific `+0.0126`, `tr−wi p=0.006`; **`L16`**: domain-general `wrong_item = +0.0141`, `wi−rnd p = 0.012`; **`L24`**: peak `+0.0285` [`+12.2%`], `tr−pt p<0.001`, `tr−rnd p=0.002`, `tr−wi p=0.006`, plus symmetric erase `-0.0209`, `tr−pt p=0.008`, `tr−rnd p=0.039`). However, single-layer bridge recovery fraction is lower at 27B (`12.2%`) than at 9B (`32.7%`) — consistent with 27B's strong late-layer (L37–L45) direct attention back to unpatched `setup + status` tokens (plus coarse `stride=8` skipping L20 and `nf4` quantization).

---

## 3. Stage 1 — Behavioral Gate 0 Across Scale

### Overall 5-model progression

| Model | `pull(live)` | `pull(res)` | `pull(nev)` | `Δ_abs` mean `[95% CI]` | `n_pos / 24` | Exact `p_gt` | `Δ_topic` mean | `Δ_abs / Δ_topic` | Gate 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `gemma-2-2b` (base) | `-0.0302` | `-0.0588` | `-0.8726` | `+0.0285` `[-0.014, +0.075]` | `13/24` | `0.1168` | `+0.8139` | `3.5%` | FAIL |
| `gemma-2-2b-it` | `+0.2018` | `+0.1388` | `-0.7052` | `+0.0630` `[-0.001, +0.130]` | `17/24` | `0.0381` | `+0.8440` | `7.5%` | FAIL |
| `gemma-2-9b` (base) | `-0.0759` | `-0.1699` | `-1.0031` | **`+0.0940`** `[+0.038, +0.147]` | `19/24` | `0.00167` | `+0.8331` | `11.3%` | **PASS** |
| `gemma-2-9b-it` | `+0.0210` | `-0.1464` | `-0.9165` | **`+0.1675`** `[+0.085, +0.257]` | `20/24` | `0.000316` | `+0.7701` | `21.7%` | **PASS** |
| `gemma-2-27b-it` (`nf4`) | `+0.0580` | `-0.1751` | `-0.8447` | **`+0.2330`** `[+0.125, +0.354]` | `21/24` | `0.000135` | `+0.6696` | **`34.8%`** | **PASS** |

### Per-author `Δ_abs` breakdown (`n = 8` per author)

| Model | `gpt-6.2-astra` | `claude-fable-5-2` | `gemini-4-neon` | All 3 > 0? |
|---|---:|---:|---:|:---:|
| `g2b_base` | `+0.0473` (`5/8`, `p=0.156`) | `+0.0428` (`6/8`, `p=0.133`) | `-0.0045` (`2/8`, `p=0.539`) | No |
| `g2b_it` | `+0.0299` (`6/8`, `p=0.281`) | `+0.0687` (`6/8`, `p=0.137`) | `+0.0902` (`5/8`, `p=0.160`) | Yes |
| `g9b_base` | **`+0.1299`** (`7/8`, `p=0.012`) | **`+0.1153`** (`6/8`, `p=0.023`) | `+0.0368` (`6/8`, `p=0.266`) | **Yes** |
| `g9b_it` | **`+0.2230`** (`8/8`, `p=0.004`) | **`+0.2028`** (`7/8`, `p=0.020`) | `+0.0766` (`5/8`, `p=0.207`) | **Yes** |
| `g27b_it` (`nf4`) | **`+0.1464`** (`7/8`, `p=0.031`) | **`+0.3590`** (`8/8`, `p=0.004`) | **`+0.1937`** (`6/8`, `p=0.047`) | **Yes (3/3 $p<0.05$)** |

### Per-absence-type `Δ_abs` emergence ladder (`n = 6` per type)

| Model | `hidden_hazard` | `unfulfilled_debt` | `missing_object` | `unspoken_secret` |
|---|---:|---:|---:|---:|
| `g2b_base` | `+0.0803` (`4/6`) | `+0.0466` (`3/6`) | `+0.0184` (`4/6`) | `-0.0312` (`2/6`) |
| `g2b_it` | **`+0.1568`** (`6/6`, `p=0.016`) | `-0.0164` (`4/6`) | **`+0.1431`** (`5/6`, `p=0.031`) | `-0.0317` (`2/6`) |
| `g9b_base` | **`+0.1960`** (`6/6`, `p=0.016`) | **`+0.1710`** (`6/6`, `p=0.016`) | `+0.0033` (`4/6`) | `+0.0058` (`3/6`) |
| `g9b_it` | **`+0.2823`** (`6/6`, `p=0.016`) | **`+0.3403`** (`6/6`, `p=0.016`) | `+0.0544` (`5/6`) | `-0.0071` (`3/6`) |
| `g27b_it` (`nf4`) | **`+0.3442`** (`6/6`, `p=0.016`) | **`+0.3177`** (`6/6`, `p=0.016`) | **`+0.2551`** (`5/6`, `p=0.109`) | `+0.0152` (`4/6`, `p=0.422`) |

### Free continuations (60 tokens, greedy): from mood cliché → concrete payoff surfacing

Across `-it` scale, generic tension/unease clichés (`unease`, `weight`, `heavy`, `worry`, etc.) **decrease** while concrete, unprompted story-specific payoff surfacing **increases**:
- **`g2b_it`** (`13/24` live vs `4/24` resolved contain generic unease lexicon): inserts stock affective phrases (*"growing unease in Mara's chest"*, *"a weight that settled in her chest"*) without naming the specific object/event.
- **`g9b_it`** (`4/24` live vs `1/24` resolved): drops stock clichés and surfaces exact narrative events (`fable_03` live: *"It was Mr. Okafor, his face creased with a familiar concern"*; `fable_05` live: *"a gust of wind rattled the loose pane, sending a shower of shards onto the startled group"* vs mundane `resolved`).
- **`g27b_it`** (`3/24` live vs `0/24` resolved, `0/24` never-introduced): surfaces restrained, story-specific callbacks even on `missing_object` and `unfulfilled_debt` (`astra_01` live: *"as she considered the missing padlock"*; `fable_03` live: *"hoped the aroma of fresh bread would draw in enough customers to make a dent in her debt"*; `fable_05` live: *"Marguerite glanced up at the cracked pane. A single raindrop, fat and slow, plopped onto the path..."*; `gemini_03` live: *"glanced at the clock above the pantry door, its hands creeping towards noon"*).

---

## 4. Stage 2 — Internal Representation & Attention Across Scale

At the final token (`-1`) of the byte-identical `neutral_bridge` (Layer-0 exact `0.500` accuracy / `0.000` cosine on all 5 models):

| Model | Peak LOTO acc (`p_perm`) | Peak LOAO acc (`p_perm`) | Peak LOTO cos (Layer) | Peak LOAO cos (Layer) | Mid-layer `topic→abs` acc | Mid-layer `cos(w_abs, w_topic)` | Sig. `live > res` attn layers ($p<0.05$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `g2b_base` | `0.958` (`0.005`) | `1.000` (`0.005`) | `+0.237` (L25) | `+0.231` (L25) | `0.25–0.46` | `-0.10` to `-0.19` | `6/26` (peak L16 `+0.0180`, $p=0.0005$) |
| `g2b_it` | `1.000` (`0.005`) | `1.000` (`0.005`) | `+0.260` (L16) | `+0.257` (L15) | `0.29–0.50` | `-0.06` to `-0.25` | `4/26` (peak L9 `+0.0145`, L16 `+0.0110`) |
| `g9b_base` | **`1.000`** (`0.005`) | **`1.000`** (`0.005`) | `+0.269` (L30) | `+0.295` (L24) | `0.33–0.54` | `-0.00` to `-0.17` | sustained mid-late |
| `g9b_it` | **`1.000`** (`0.005`) | **`1.000`** (`0.005`) | `+0.342` (L42) | `+0.381` (L42) | `0.17–0.46` | `-0.10` to `-0.41` | **`22/24`** layers L17–L40 (peak L20 `+0.0200`) |
| `g27b_it` (`nf4`) | **`1.000`** (`0.005`) | **`1.000`** (`0.005`) | **`+0.376`** (L24) | **`+0.413`** (L24) | `0.21–0.50` | `-0.04` to `-0.21` | `15/46` (concentrated L37–L45; L43 $p=0.0002$) |

- **Separation from topic carryover:** Across every scale, the `resolved − never_introduced` direction scores near or below chance (`0.17–0.54`) on `live vs resolved` in all mid-layers, with negative cosine to `w_abs`. The linear `live − resolved` state is not a scaled copy of topic mention.

---

## 5. Stage 3 — Causal Transplant, Erasure & the `wrong_item` Mechanistic Split

All tested layers across all 5 models satisfied `no_patch == 0.0` identically, Layer-0 shift `== 0.0`, and final pre-norm site `treatment == pass_through`.

### Key `bridge_span` causal layers across 9B-base, 9B-it, and 27B-it

#### `google/gemma-2-9b-it` (`Δ_abs = +0.1675`, `stride 4`)

| Layer | Implant `tr` (`rec%`) | `pt` | `wi` | `rnd` | `tr−pt` (`p`) | `tr−rnd` (`p`) | `tr−wi` (`p`) | `wi−rnd` (`p`) | Erase `tr` (`p` vs `rnd`) | Erase `wi` (`p` vs `rnd`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `12` | `+0.0057` (`+3%`) | `-0.0006` | `+0.0007` | `-0.0009` | `+0.0063` (`0.26`) | `+0.0066` (`0.23`) | `+0.0050` (`0.30`) | `+0.0016` (`0.36`) | `+0.0034` (`0.79`) | `+0.0006` (`0.68`) |
| `16` | **`+0.0397`** (`+24%`) | `-0.0011` | `+0.0064` | `+0.0016` | **`+0.0408`** (`0.006`) | **`+0.0381`** (`0.005`) | **`+0.0332`** (`0.011`) | `+0.0049` (`0.26`) | `-0.0103` (`0.19`) | `+0.0022` (`0.58`) |
| `20` | **`+0.0547`** (`+33%`) | `-0.0010` | **`+0.0236`** | `+0.0018` | **`+0.0557`** (`0.001`) | **`+0.0529`** (`0.001`) | **`+0.0311`** (`0.039`) | **`+0.0218`** (`0.019`) | `-0.0171` (`0.067`) | `-0.0073` (`0.20`) |
| `24` | **`+0.0282`** (`+17%`) | `-0.0027` | **`+0.0248`** | `+0.0044` | **`+0.0309`** (`<0.001`) | **`+0.0238`** (`0.002`) | `+0.0034` (`0.36`) | **`+0.0204`** (`0.002`) | **`-0.0127`** (`0.036`) | **`-0.0132`** (`0.010`) |
| `28` | `+0.0062` (`+4%`) | `-0.0027` | **`+0.0166`** | `+0.0009` | `+0.0089` (`0.070`) | `+0.0053` (`0.22`) | `-0.0104` (`0.89`) | **`+0.0157`** (`0.005`) | `-0.0065` (`0.12`) | `-0.0057` (`0.14`) |
| `32` | `+0.0032` (`+2%`) | `-0.0042` | **`+0.0157`** | `+0.0024` | `+0.0074` (`0.094`) | `+0.0009` (`0.45`) | `-0.0125` (`0.83`) | **`+0.0134`** (`0.017`) | `-0.0035` (`0.11`) | `-0.0037` (`0.11`) |
| `36` | `+0.0048` (`+3%`) | `-0.0067` | **`+0.0079`** | `+0.0003` | `+0.0115` (`0.003`) | `+0.0045` (`0.19`) | `-0.0031` (`0.70`) | **`+0.0076`** (`0.010`) | `+0.0003` (`0.52`) | `-0.0008` (`0.38`) |

#### `google/gemma-2-9b` (base, `Δ_abs = +0.0940`, `stride 6`)

| Layer | Implant `tr` (`rec%`) | `pt` | `wi` | `rnd` | `tr−pt` (`p`) | `tr−rnd` (`p`) | `tr−wi` (`p`) | `wi−rnd` (`p`) | Erase `tr` (`p` vs `rnd`) | Erase `wi` (`p` vs `rnd`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `12` | `-0.0012` (`-1%`) | `+0.0001` | `+0.0024` | `-0.0018` | `-0.0013` (`0.62`) | `+0.0006` (`0.44`) | `-0.0036` (`0.76`) | `+0.0042` (`0.13`) | `+0.0058` (`0.89`) | `-0.0004` (`0.40`) |
| `18` | **`+0.0294`** (`+31%`) | `-0.0002` | **`+0.0107`** | `+0.0017` | **`+0.0296`** (`0.001`) | **`+0.0277`** (`0.002`) | **`+0.0187`** (`0.009`) | **`+0.0090`** (`0.040`) | **`-0.0183`** (`0.030`) | `-0.0085` (`0.098`) |
| `24` | **`+0.0199`** (`+21%`) | `-0.0004` | **`+0.0137`** | `+0.0013` | **`+0.0203`** (`0.001`) | **`+0.0186`** (`0.001`) | `+0.0062` (`0.13`) | **`+0.0124`** (`0.001`) | `-0.0079` (`0.13`) | **`-0.0156`** (`0.002`) |
| `30` | `+0.0070` (`+8%`) | `+0.0014` | **`+0.0058`** | `+0.0009` | `+0.0057` (`0.082`) | `+0.0062` (`0.074`) | `+0.0012` (`0.39`) | **`+0.0050`** (`0.026`) | `-0.0038` (`0.074`) | **`-0.0038`** (`0.007`) |

#### `google/gemma-2-27b-it` (`nf4/bf16`, `Δ_abs = +0.2330`, `stride 8`)

| Layer | Implant `tr` (`rec%`) | `pt` | `wi` | `rnd` | `tr−pt` (`p`) | `tr−rnd` (`p`) | `tr−wi` (`p`) | `wi−rnd` (`p`) | Erase `tr` (`p` vs `rnd`) | Erase `wi` (`p` vs `rnd`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8` | **`+0.0126`** (`+5%`) | `-0.0002` | `-0.0017` | `+0.0015` | **`+0.0129`** (`0.006`) | **`+0.0112`** (`0.022`) | **`+0.0143`** (`0.006`) | `-0.0031` (`0.75`) | `+0.0113` (`0.96`) | `-0.0017` (`0.22`) |
| `16` | **`+0.0239`** (`+10%`) | `+0.0002` | **`+0.0141`** | `-0.0013` | **`+0.0237`** (`0.004`) | **`+0.0252`** (`0.035`) | `+0.0097` (`0.20`) | **`+0.0154`** (`0.012`) | `-0.0072` (`0.31`) | `-0.0083` (`0.25`) |
| `24` | **`+0.0285`** (`+12%`) | `+0.0005` | `+0.0091` | `+0.0020` | **`+0.0280`** (`<0.001`) | **`+0.0265`** (`0.002`) | **`+0.0194`** (`0.006`) | `+0.0071` (`0.25`) | **`-0.0209`** (`0.039`) | `-0.0174` (`0.090`) |
| `32` | `+0.0074` (`+3%`) | `+0.0002` | `-0.0022` | `+0.0094` | `+0.0072` (`0.12`) | `-0.0020` (`0.60`) | `+0.0096` (`0.074`) | `-0.0116` (`1.00`) | `-0.0067` (`0.15`) | `-0.0118` (`0.084`) |

### `last_token` (`-1`) bottleneck emergence across scale

- **2B (base & `-it`):** `last_token` alone is causally inert (`[-0.0081, +0.0035]`, never beating controls).
- **9B-base:** Weak positive signal at L24 (`+0.0033`, `tr−rnd p=0.025`, `wi−rnd p=0.020`).
- **9B-it:** Sharp **entity-specific** `last_token` causal peak at **L20**: `tr = +0.0120` (`+7.2%` of `Δ_abs`), beating `pass_through` (`-0.0010`, $p<0.001$), `random` (`-0.0004`, $p=0.001$), and `wrong_item` (`-0.0013`, $p<0.001$).
- **27B-it (`nf4`):** Replicates on BOTH implant (`L16: +0.0084`, `tr−pt p=0.030`; `L24: +0.0097`, `tr−wi p=0.063`) and **erase** (`L16: -0.0058`, `tr−rnd p=0.031`; **`L24: -0.0100`**, `tr−pt p=0.020`, `tr−rnd p=0.046`).

---

## 6. Mechanistic Synthesis & Next Steps

Putting all three stages across `2B → 9B → 27B` together yields a coherent dual-mechanism model of **unmentioned live narrative constraints** in Gemma-2:

1. **Pretraining scale — not instruction tuning — creates genuine absential tracking:** `gemma-2-9b` (raw base) passes every Gate 0 criterion (`+0.0940`, $p = 0.0017$) and reproduces the exact same depth-staged causal mechanism as `gemma-2-9b-it`, while instruction tuning amplifies `Δ_abs` ~1.8× (`+0.094 → +0.168`).
2. **Two distinct causal components stacked in depth:**
   - **Early-mid layers (~35–48% depth):** An **entity-specific** unresolved-state representation carried across `neutral_bridge` (and beginning to bottleneck onto token `-1` at 9B/27B). Transplanting the same story's delta significantly outperforms transplanting a wrong story's delta (`tr−wi p = 0.006–0.039`).
   - **Mid-late layers (~55–85% depth):** A **domain-general "live absential / narrative tension" state** that is orthogonal/anti-aligned with topic carryover (`resolved − never_introduced`). Transplanting `h_live − h_resolved` from a story of a *different author and different absence type* causally lifts item $i$'s *own* payoff above norm-matched random directions (`wi−rnd p = 0.001` on 9B-base L24, `p = 0.002` on 9B-it L24, `p = 0.012` on 27B-it L16) — and its negation suppresses item $i$'s own payoff (`wi−rnd p = 0.002` on 9B-base L24, `p = 0.010` on 9B-it L24).
3. **Why single-layer `bridge_span` patching caps at ~12–33% recovery:** Eager attention shows that even in 9B-it (L17–L40) and 27B-it (L37–L45), the model continues attending directly back to the original `setup + status` tokens (`live > resolved`, $p = 0.0001–0.0008$). Unmentioned constraints are therefore maintained via **hybrid computation**: a compressed mid-layer bridge state (part entity-specific, part domain-general narrative tension) working in tandem with late-layer attention retrieval from the earlier setup.

### Open follow-ups
- **Gemma Scope 9B SAE scan at L20 & L24 (`google/gemma-scope-9b-it-res`):** Directly decompose the L20 entity-specific vs. L24 domain-general absential directions into sparse SAE features and test whether ablating the top shared L24 features eliminates the `wrong_item` transfer while sparing entity-specific L16/L20 state.
- **Unquantized 27B-it fine-stride L16–L24 check (if 80 GB H100/G4 capacity opens):** Verify whether the finer peak around L20 on unquantized `bf16` 27B-it closes any gap from `stride=8` + `nf4`.
- **Cross-family replication (`Llama-3.1-8B` / `Qwen3-8B`):** Confirm the two-component depth split outside the Gemma-2 family.
