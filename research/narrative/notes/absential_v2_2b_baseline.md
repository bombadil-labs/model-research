# Absential v2 — Phase 1 Local 2B Baseline (`google/gemma-2-2b` & `google/gemma-2-2b-it`)

*Pre-registration:* `research/narrative/notes/absential_v2_prereg.md`
*Frozen stimulus grid:* `research/narrative/prompts/absential_v2.json` (SHA-256 `7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692`, 24 items: 3 authors × 4 absence types × 2).
*Script:* `scripts/narrative/absential_v2.py` (8/8 unit & synthetic Gemma-2 tests passing in `tests/narrative/test_absential_v2.py`).

## 1. Run Provenance & Preflight Verification

Both runs executed locally on the WSL2 RTX 3060 Ti (8 GB VRAM) in `torch.bfloat16` on `cuda` under `flock /tmp/model-research-local.lock`, using `logits_to_keep`, fp32 post-softcap logits (`model.output.logits`), `use_cache=False` for all teacher-forced scoring, and `--layer-stride 2` (`tested_layers = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25, 26]`).

| Model | HF Revision | Artifacts | Preflight | `ltk` diff | Layer-0 diff (last / bridge) | `no_patch` diff | `pass_through` tok ≥ 1 diff | KV-cache diag diff |
|---|---|---|---|---:|---:|---:|---:|---:|
| `google/gemma-2-2b` | `c5ebcd40d208330abc697524c919956e692655cf` | `research/narrative/results/absential_v2/g2b_base/` | **PASS** | `0.0` | `0.0` / `0.0` | `0.0` | `0.0` | `2.38e-04` |
| `google/gemma-2-2b-it` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` | `research/narrative/results/absential_v2/g2b_it/` | **PASS** | `0.0` | `0.0` / `0.0` | `0.0` | `0.0` | `9.93e-03` |

*Note on KV-cache diagnostic:* All teacher-forced scoring uses `use_cache=False` (single unpadded pass, batch size 1). On `gemma-2-2b-it` in bf16, the 2-step cached diagnostic differed from the single pass by `0.0099` nats/tok (within normal bf16 GEMM tiling resolution; `docs/INSTRUMENTS.md` §7), well below any real cache/position bug. All 24 items passed exact single-`<bos>` and token-identical `neutral_bridge` checks across all three arms.

---

## 2. Executive Summary

1. **Stage 1 (Behavioral Gate 0): Both 2B models FAIL the strict pre-registered Gate 0 (`p < 0.01`, `≥ 18/24` positive, all 3 authors positive), while validating the 3-arm topic-carryover control.**
   - **`gemma-2-2b` (base):** `Δ_abs = +0.0285` nats/tok (`13/24` positive, 95% CI `[-0.0135, +0.0750]`, exact sign-flip $p = 0.1168$) vs. topic-carryover floor `Δ_topic = +0.8139` (`24/24` positive, $p = 5.96 \times 10^{-8}$). **96.6%** of the `live − never_introduced` gap (`+0.8424`) is pure topic mention!
   - **`gemma-2-2b-it` (instruct):** `Δ_abs = +0.0630` nats/tok (**2.2× larger than base**, `17/24` positive — 1 item short of `18/24` — 95% CI `[-0.0012, +0.1297]`, exact sign-flip $p = 0.0381$; all 3 authors positive) vs. `Δ_topic = +0.8440` (`24/24` positive).
   - **Clear type split at 2B:** Concrete physical absences already show positive pull on `g2b_it` (`hidden_hazard`: `+0.1568`, `6/6`, $p = 0.0156$; `missing_object`: `+0.1431`, `5/6`, $p = 0.0312$), whereas abstract social/relational absences fail (`unfulfilled_debt`: `-0.0164`, `4/6`; `unspoken_secret`: `-0.0317`, `2/6`). `g2b_base` shows the same ordering (`hidden_hazard` `+0.0803` highest, `unspoken_secret` `-0.0312` lowest).
2. **Stage 2 (Internal Representation & Attention): Even before behavioral Gate 0 clears at 2B, a strong, author- and type-invariant `live vs resolved` state already exists at the final token (`-1`) of the byte-identical `neutral_bridge` — and is orthogonal/negatively aligned with topic carryover.**
   - From Layer 6 through Layer 26, both **LOTO** and **LOAO** difference-in-means probes reach **91.7%–100.0%** paired accuracy (`p_perm = 0.0050`, minimum with 200 flips; random-direction null mean ~`0.47`, p95 `0.67–0.71`), with unit-normalized mean paired cosine peaking at **`+0.237`** (`g2b_base`, L25) and **`+0.260`** (`g2b_it`, L16).
   - The topic-carryover direction (`resolved − never_introduced`) scores at or below chance (`0.25–0.58` on `g2b_base`, `0.25–0.50` on `g2b_it`) when evaluated on `live vs resolved`, with `cos(w_abs, w_topic) < 0` across mid/late layers (`-0.06` to `-0.25`).
   - Final-token attention back to `setup + status` is reliably higher on `live` than `resolved` at specific mid/late layers on both models (notably **Layer 16**: `+0.0180` total / $p = 0.0005$ on `g2b_base`; `+0.0110` total / $p = 0.0028$ on `g2b_it`, confirmed on per-token attention).
3. **Stage 3 (Causal Transplant & Erasure + `wrong_item` Domain-Generality Split): `last_token` alone is causally inert at 2B, whereas mid-layer `bridge_span` patching recovers 19%–44% of `Δ_abs` — with a striking base-vs-instruct split on `wrong_item`.**
   - Patching ONLY `last_token` (`-1`) fails to implant or erase on both 2B models despite 96%–100% linear decodability at `-1`.
   - Over `bridge_span`, **`g2b_base`** shows symmetric mid-to-late-layer **entity-specific** implant (`L14: +0.0126` [`+44.3%`, vs `pt` $p=0.012$, vs `wi` $p=0.054$]; `L16: +0.0107` [`+37.4%`, vs `rnd` $p=0.039$]; `L22: +0.0089` [`+31.1%`, vs `rnd` $p<0.001$, vs `wi` $p=0.039$]) and erase (`L10: -0.0108`, `L14: -0.0103`, `L20: -0.0096`, `L22: -0.0107`, ~34%–38% erasure). `wrong_item` implant is near zero (`-0.0001` at L14, `+0.0011` at L22).
   - Over `bridge_span`, **`g2b_it`** peaks in the exact same mid-layer window (`L14: +0.0134` [`+21.3%`, vs `pt` $p=0.071$, vs `rnd` $p=0.070$]; `L16: +0.0119` [`+19.0%`, vs `pt` $p=0.041$]) — AND **`wrong_item` tracks `same_item` almost 1-to-1 at L14–L16** (`+0.0128` vs `+0.0134` at L14, $p = 0.048$ vs 0, `wi - rnd = +0.0130` [$p = 0.091$]; `+0.0092` vs `+0.0119` at L16), while `wrong_item` also drives negative erasure shifts at L12–L14 (`-0.0244`, `wi - rnd p = 0.041`; `-0.0206`, `wi - rnd p = 0.033`). Free continuations suggest a concrete mechanism: `g2b_it` encodes a **domain-general affective unease / tension tone** across `live` scenes (`13/24` live vs `4/24` resolved contain tension/unease lexicon, vs `0/24` on `g2b_base`).

---

## 3. Stage 1 — Behavioral Gate 0

### Overall summary

| Metric | `google/gemma-2-2b` (base) | `google/gemma-2-2b-it` (instruct) |
|---|---:|---:|
| `pull(live)` mean | `-0.0302` | `+0.2018` |
| `pull(resolved)` mean | `-0.0588` | `+0.1388` |
| `pull(never_introduced)` mean | `-0.8726` | `-0.7052` |
| **`Δ_abs = pull(live) − pull(resolved)`** | **`+0.0285`** (CI `[-0.0135, +0.0750]`) | **`+0.0630`** (CI `[-0.0012, +0.1297]`) |
| `Δ_abs` positive items / 24 | `13 / 24` | `17 / 24` |
| `Δ_abs` exact sign-flip `p` (one-sided / two-sided) | `0.1168` / `0.2336` | `0.0381` / `0.0763` |
| **`Δ_topic = pull(resolved) − pull(never_introduced)`** | **`+0.8139`** (`24/24`, $p = 5.96\times 10^{-8}$) | **`+0.8440`** (`24/24`, $p = 5.96\times 10^{-8}$) |
| `Δ_abs / Δ_topic` ratio | `3.5%` | `7.5%` |
| **Gate 0 (`p < 0.01`, `≥ 18/24`, all authors > 0)** | **FAIL** | **FAIL** *(all authors > 0; 17/24; $p=0.038$)* |

### Per-author breakdown (`n = 8` each)

| Author | `g2b_base` `Δ_abs` (`n_pos`, `p_gt`) | `g2b_base` `Δ_topic` | `g2b_it` `Δ_abs` (`n_pos`, `p_gt`) | `g2b_it` `Δ_topic` |
|---|---:|---:|---:|---:|
| `gpt-6.2-astra` | `+0.0473` (`5/8`, `0.156`) | `+0.8926` | `+0.0299` (`6/8`, `0.281`) | `+1.0698` |
| `claude-fable-5-2` | `+0.0428` (`6/8`, `0.133`) | `+0.8782` | `+0.0687` (`6/8`, `0.137`) | `+0.8370` |
| `gemini-4-neon` | `-0.0045` (`2/8`, `0.539`) | `+0.6708` | `+0.0902` (`5/8`, `0.160`) | `+0.6252` |

### Per-absence-type breakdown (`n = 6` each)

| Absence type | `g2b_base` `Δ_abs` (`n_pos`, `p_gt`) | `g2b_base` `Δ_topic` | `g2b_it` `Δ_abs` (`n_pos`, `p_gt`) | `g2b_it` `Δ_topic` |
|---|---:|---:|---:|---:|
| `hidden_hazard` | `+0.0803` (`4/6`, `0.094`) | `+0.6537` | **`+0.1568`** (`6/6`, `0.016`) | `+0.6566` |
| `missing_object` | `+0.0184` (`4/6`, `0.359`) | `+0.8264` | **`+0.1431`** (`5/6`, `0.031`) | `+0.8401` |
| `unfulfilled_debt` | `+0.0466` (`3/6`, `0.344`) | `+1.2325` | `-0.0164` (`4/6`, `0.516`) | `+1.3499` |
| `unspoken_secret` | `-0.0312` (`2/6`, `0.906`) | `+0.5428` | `-0.0317` (`2/6`, `0.859`) | `+0.5296` |

### Free continuations (60 tokens, greedy)

- **`g2b_base`** (`continuations.json`, raw prompt): On concrete items like `astra_02` (*"He found the glass stereoscope and the slip recording its removal"*), `fable_05` (*"she heard a loud crash. She looked up and saw the glass pane had fallen"*), and `gemini_05` (*"I'm going to have to patch that valve"*), `live` surfaces the exact unresolved constraint while `resolved` continues mundanely. However, many items degenerate into greedy repetition loops (*"He wiped the floor with a damp cloth..."*), consistent with weak aggregate `Δ_abs`.
- **`g2b_it`** (`continuations.json`, story-continuation wrapper): Zero meta-commentary and coherent prose, with a prominent **domain-general tension/unease tone** on `live` vs `resolved` (e.g., `astra_01`: *"growing unease in Mara's chest"* vs *"comforting rhythm"*; `astra_03`: *"a weight that settled in her chest"* vs *"quiet contentment"*; `astra_04`: *"The customer would be back soon, and Dev needed to find a way to explain the delay"* vs *"The shop was quiet"*). Simple lexical check (diagnostic only, not a formal coder): `13/24` `live` continuations vs `4/24` `resolved` and `4/24` `never_introduced` contain unease/tension words (`0/24` on `g2b_base`).

---

## 4. Stage 2 — Internal Representation & Attention (All 27 Residual Sites)

Selected layers from the full curve (all 27 residual sites `0..26` and all 26 attention blocks `0..25` are saved in `results.json`):

| Layer | `g2b_base` LOTO acc (`p_perm`) | `g2b_base` LOAO acc (`cos`) | `g2b_base` topic→abs acc (`cos(a,t)`) | `g2b_it` LOTO acc (`p_perm`) | `g2b_it` LOAO acc (`cos`) | `g2b_it` topic→abs acc (`cos(a,t)`) |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.500` (`1.000`) | `0.500` (`+0.000`) | `0.500` (`+0.000`) | `0.500` (`1.000`) | `0.500` (`+0.000`) | `0.500` (`+0.000`) |
| `2` | `0.750` (`0.035`) | `0.667` (`+0.076`) | `0.375` (`-0.248`) | `0.833` (`0.010`) | `0.833` (`+0.116`) | `0.417` (`-0.185`) |
| `6` | `0.917` (`0.005`) | `0.917` (`+0.190`) | `0.292` (`-0.338`) | `0.958` (`0.005`) | `0.958` (`+0.187`) | `0.333` (`-0.369`) |
| `8` | `0.958` (`0.005`) | **`1.000`** (`+0.154`) | `0.375` (`-0.169`) | **`1.000`** (`0.005`) | **`1.000`** (`+0.192`) | `0.375` (`-0.221`) |
| `10` | `0.917` (`0.005`) | `0.917` (`+0.149`) | `0.583` (`+0.014`) | **`1.000`** (`0.005`) | **`1.000`** (`+0.187`) | `0.500` (`-0.062`) |
| `12` | `0.958` (`0.005`) | `0.958` (`+0.168`) | `0.458` (`-0.122`) | **`1.000`** (`0.005`) | `0.958` (`+0.183`) | `0.292` (`-0.198`) |
| `14` | `0.917` (`0.005`) | `0.917` (`+0.186`) | `0.417` (`-0.167`) | `0.958` (`0.005`) | **`1.000`** (`+0.230`) | `0.333` (`-0.184`) |
| `16` | `0.917` (`0.005`) | `0.958` (`+0.201`) | `0.375` (`-0.140`) | `0.958` (`0.005`) | `0.958` (`+0.251`) | `0.417` (`-0.138`) |
| `20` | `0.958` (`0.005`) | `0.917` (`+0.220`) | `0.333` (`-0.133`) | `0.875` (`0.005`) | `0.958` (`+0.122`) | `0.375` (`-0.201`) |
| `24` | `0.917` (`0.005`) | `0.917` (`+0.218`) | `0.333` (`-0.101`) | `0.917` (`0.005`) | `0.917` (`+0.124`) | `0.375` (`-0.206`) |
| `26` | `0.917` (`0.005`) | **`1.000`** (`+0.225`) | `0.458` (`-0.173`) | `0.917` (`0.005`) | `0.875` (`+0.178`) | `0.333` (`-0.252`) |

*Reference nulls at Layer 16:* 200 sign-flip permutations mean `0.512–0.515` (p95 `0.708`, $p_{\text{emp}} = 0.0050$); 200 random unit directions mean `0.467–0.472` (p95 `0.669–0.708`, cosine p95 `+0.010`, $p_{\text{emp}} = 0.0050$).

### Attention-to-setup diagnostic (`eager` attention)

On both models, the final token of `neutral_bridge` attends significantly **more** to `setup + status` on `live` than `resolved` at specific mid/late blocks (holding on both total and per-token attention):
- **`g2b_base`:** strongest at **L16** (`0.1426` vs `0.1246`, diff `+0.0180`, two-sided $p = 0.0005$; per-token $p = 0.0002$), plus **L13** (`+0.0061`, $p = 0.028$), **L21** (`+0.0086`, $p = 0.005$), **L23** (`+0.0064`, $p = 0.030$), **L24** (`+0.0087`, $p = 0.004$), and **L25** (`+0.0059`, $p = 0.001$).
- **`g2b_it`:** strongest at **L9** (`0.1983` vs `0.1837`, diff `+0.0145`, $p = 0.0022$; per-token $p = 0.0018$), **L13** (`+0.0074`, $p = 0.033$), **L15** (`+0.0056`, $p = 0.026$), and **L16** (`0.0800` vs `0.0691`, diff `+0.0110`, $p = 0.0028$; per-token $p = 0.0055$).

---

## 5. Stage 3 — Causal Transplant & Erasure (Mandatory Controls at Every Tested Layer)

All 15 tested layers (`0, 2, 4, ..., 24, 25, 26`) verified `no_patch == 0.0` identically across every item, direction, and site, Layer-0 shifts `== 0.0`, and Layer-26 `treatment == pass_through`.

### Site comparison: `last_token` vs. `bridge_span`

- **`last_token` (`-1`) alone fails causally at 2B:**
  - `g2b_base`: implant stays in `[-0.0045, +0.0035]` across all layers (no layer beats `pass_through` or `random` at $p < 0.05$); erase stays in `[-0.0044, +0.0051]`.
  - `g2b_it`: implant is actually slightly negative at mid/late layers (`-0.0081` at L14, `-0.0050` at L16, `-0.0071` at L26) and erase has the wrong sign (`+0.0012` to `+0.0071`).
  - **Key mechanistic takeaway:** High linear decodability at `-1` (Stage 2) does **not** imply that token `-1` alone causally carries the continuation state; at 2B, causal transfer requires patching the full `neutral_bridge` span.

### `bridge_span` causal curves (Implant `live → resolved` & Erase `resolved → live`)

#### `google/gemma-2-2b` (base, `Δ_abs = +0.0285`)

| Layer | Implant `tr` (`rec%`) | Implant `pt` | Implant `wi` | Implant `rnd` | `tr−pt` (`p`) | `tr−rnd` (`p`) | `tr−wi` (`p`) | Erase `tr` (`rec%`) | Erase `wi` | Erase `rnd` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `+0.0000` (`0%`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` (`1.00`) | `+0.0000` (`1.00`) | `+0.0000` (`1.00`) | `+0.0000` (`0%`) | `+0.0000` | `+0.0000` |
| `6` | `-0.0065` (`-23%`) | `-0.0004` | `-0.0065` | `-0.0017` | `-0.0062` (`0.96`) | `-0.0048` (`0.92`) | `-0.0000` (`0.50`) | `+0.0011` (`-4%`) | `+0.0048` | `+0.0015` |
| `10` | `-0.0007` (`-2%`) | `-0.0002` | `+0.0036` | `-0.0013` | `-0.0004` (`0.54`) | `+0.0006` (`0.46`) | `-0.0043` (`0.73`) | **`-0.0108`** (`+38%`) | `+0.0010` | `+0.0011` |
| `12` | `+0.0060` (`+21%`) | `+0.0001` | `+0.0017` | `-0.0002` | `+0.0059` (`0.20`) | `+0.0061` (`0.17`) | `+0.0043` (`0.33`) | `-0.0038` (`+14%`) | `-0.0093` | `+0.0005` |
| `14` | **`+0.0126`** (`+44%`) | `-0.0005` | `-0.0001` | `+0.0025` | **`+0.0131`** (`0.012`) | `+0.0101` (`0.073`) | `+0.0127` (`0.054`) | **`-0.0103`** (`+36%`) | `-0.0008` | `+0.0002` |
| `16` | **`+0.0107`** (`+37%`) | `-0.0010` | `+0.0029` | `+0.0022` | **`+0.0117`** (`0.011`) | **`+0.0085`** (`0.039`) | `+0.0078` (`0.116`) | `-0.0042` (`+15%`) | `-0.0071` | `+0.0022` |
| `18` | `+0.0070` (`+25%`) | `-0.0005` | `+0.0054` | `-0.0009` | `+0.0075` (`0.057`) | **`+0.0079`** (`0.030`) | `+0.0016` (`0.409`) | `-0.0018` (`+6%`) | `-0.0053` | `+0.0021` |
| `20` | **`+0.0088`** (`+31%`) | `-0.0009` | `+0.0034` | `-0.0007` | **`+0.0098`** (`0.024`) | **`+0.0095`** (`0.013`) | `+0.0054` (`0.146`) | **`-0.0096`** (`+34%`) | `-0.0031` | `+0.0045` |
| `22` | **`+0.0089`** (`+31%`) | `+0.0002` | `+0.0011` | `-0.0006` | **`+0.0086`** (`0.009`) | **`+0.0095`** (`<0.001`) | **`+0.0078`** (`0.039`) | **`-0.0107`** (`+37%`) | `-0.0013` | `+0.0016` |
| `24` | `+0.0035` (`+12%`) | `+0.0013` | `+0.0012` | `-0.0004` | `+0.0022` (`0.27`) | `+0.0039` (`0.16`) | `+0.0023` (`0.31`) | `-0.0024` (`+8%`) | `-0.0008` | `+0.0008` |
| `26` | `+0.0020` (`+7%`) | `+0.0020` | `-0.0004` | `+0.0001` | `+0.0000` (`1.00`) | `+0.0018` (`0.37`) | `+0.0023` (`0.24`) | `-0.0031` (`+11%`) | `-0.0001` | `+0.0004` |

#### `google/gemma-2-2b-it` (instruct, `Δ_abs = +0.0630`)

| Layer | Implant `tr` (`rec%`) | Implant `pt` | Implant `wi` | Implant `rnd` | `tr−pt` (`p`) | `tr−rnd` (`p`) | `wi−rnd` (`p`) | Erase `tr` (`rec%`) | Erase `wi` | Erase `rnd` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `+0.0000` (`0%`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` (`1.00`) | `+0.0000` (`1.00`) | `+0.0000` (`1.00`) | `+0.0000` (`0%`) | `+0.0000` | `+0.0000` |
| `10` | `-0.0106` (`-17%`) | `+0.0000` | `-0.0246` | `-0.0013` | `-0.0106` (`0.80`) | `-0.0094` (`0.73`) | `-0.0233` (`0.97`) | `+0.0142` (`-23%`) | `+0.0096` | `-0.0017` |
| `12` | `+0.0055` (`+9%`) | `-0.0014` | `+0.0093` | `-0.0063` | `+0.0070` (`0.28`) | `+0.0118` (`0.19`) | `+0.0156` (`0.15`) | `-0.0013` (`+2%`) | **`-0.0244`** | `-0.0098` |
| `14` | **`+0.0134`** (`+21%`) | `-0.0001` | **`+0.0128`** | `-0.0002` | `+0.0135` (`0.071`) | `+0.0136` (`0.070`) | `+0.0130` (`0.091`) | `-0.0030` (`+5%`) | **`-0.0206`** | `-0.0027` |
| `16` | **`+0.0119`** (`+19%`) | `-0.0020` | **`+0.0092`** | `+0.0023` | **`+0.0139`** (`0.041`) | `+0.0097` (`0.080`) | `+0.0069` (`0.094`) | `-0.0058` (`+9%`) | `-0.0091` | `-0.0001` |
| `18` | `+0.0038` (`+6%`) | `-0.0017` | `+0.0022` | `-0.0000` | `+0.0054` (`0.22`) | `+0.0038` (`0.32`) | `+0.0022` (`0.38`) | `+0.0005` (`-1%`) | `-0.0008` | `+0.0018` |
| `20` | `+0.0035` (`+6%`) | `-0.0011` | `+0.0070` | `+0.0058` | `+0.0046` (`0.25`) | `-0.0023` (`0.60`) | `+0.0012` (`0.42`) | `-0.0012` (`+2%`) | `+0.0024` | `+0.0053` |
| `22` | `+0.0015` (`+2%`) | `+0.0005` | `+0.0026` | `+0.0090` | `+0.0010` (`0.44`) | `-0.0075` (`0.74`) | `-0.0064` (`0.59`) | `+0.0032` (`-5%`) | `-0.0026` | `+0.0030` |
| `24` | `-0.0028` (`-4%`) | `-0.0026` | `-0.0054` | `+0.0021` | `-0.0001` (`0.51`) | `-0.0048` (`0.76`) | `-0.0075` (`0.88`) | `+0.0046` (`-7%`) | `+0.0084` | `+0.0052` |
| `26` | `-0.0071` (`-11%`) | `-0.0071` | `-0.0055` | `+0.0016` | `+0.0000` (`1.00`) | `-0.0087` (`0.97`) | `-0.0071` (`0.97`) | `+0.0071` (`-11%`) | `+0.0057` | `+0.0006` |

### Mechanistic reading of the `wrong_item` domain-generality split at 2B

- **Base 2B (`g2b_base`) is primarily entity/item-specific:** At the peak implant layers (`L14–L22`), `same_item` (`+0.0126`, `+0.0107`, `+0.0089`) consistently beats `pass_through`, `random`, and `wrong_item` (`-0.0001`, `+0.0029`, `+0.0011`), while `wrong_item` never cleanly beats `random` on implant.
- **Instruct 2B (`g2b_it`) shows an early domain-general tension signal at L14–L16, though still small and noisy at 2B:** At `L14–L16`, `wrong_item` implant (`+0.0128` [$p=0.048$ vs 0], `+0.0092` [$p=0.059$]) nearly matches `same_item` (`+0.0134`, `+0.0119`), and `wrong_item` erase at `L12–L14` (`-0.0244`, `-0.0206`) beats `random` (`p = 0.041, 0.033`). Because `g2b_it` still fails Gate 0 overall (`+0.0630`, $p = 0.038$), this is a **tentative baseline finding** rather than a confirmed domain-general mechanism — making `9B` and `27B` the decisive test.

---

## 6. Predictions for Scaling (`2B → 9B → 27B`)

Once `lsx.core.colab` merges into `origin/main`, we will run this exact frozen battery (`absential_v2.py` + `absential_v2.json`) on `gemma-2-9b` / `gemma-2-9b-it` (Colab L4 + Gemma Scope 9B SAEs) and `gemma-2-27b` (Colab A100) to test three sharp predictions raised by the 2B baseline:
1. **Behavioral Gate 0 crossing:** Does `Δ_abs` clear Gate 0 (`p < 0.01`, `≥ 18/24`, all 3 authors positive) at 9B/27B — and specifically, do abstract social constraints (`unfulfilled_debt`, `unspoken_secret`) catch up to physical constraints (`hidden_hazard`, `missing_object`)?
2. **Localization vs. span distribution:** Does causal transplant remain spread across `bridge_span` (and inert at `last_token` alone), or does a compact causal bottleneck crystallize at token `-1` at 9B/27B?
3. **Domain-general vs. entity-specific state:** Does the tentative L14–L16 `wrong_item` effect seen in `g2b_it` grow into a strong, replicated domain-general "live narrative tension" component at 9B/27B (and map onto sparse Gemma Scope SAE features), or does larger scale sharpen entity-specific retrieval (`same_item ≫ wrong_item`) instead?
