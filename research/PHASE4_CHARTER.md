# Phase 4 Research Charter: Catalog-First Feature Stress-Testing, Matched-Dictionary Cross-Model Homology & Circuit Engineering

*Bombadil Labs · `model-research` · Pre-Registered Phase 4 Charter · December 2026*  
*Phase 3 Charter & outcomes: [`research/PHASE3_CHARTER.md`](PHASE3_CHARTER.md) · Circuit Catalog (`72` entries, `11` models): [`research/catalog.yaml`](catalog.yaml) · Retraction & instrument standard: [`docs/INSTRUMENTS.md`](../docs/INSTRUMENTS.md) · Claims spec: [`docs/specs/claims_v1.md`](../docs/specs/claims_v1.md)*

> [!IMPORTANT]
> **Explicit Scope Boundary — Phase 5 Held for Collaborative User Review:**  
> Phase 4 is strictly scoped to **catalog-first stress-testing, matched-dictionary cross-model homology, and causal circuit engineering** across our verified Phase 1–3 instruments. **Phase 5 (Subject→Object shifts, Narrative Container architecture, and Carryover/Trauma Phenomenology)** is **explicitly held pending collaborative design and review with the user**; no Phase 4 track initiates Phase 5 phenomenology benchmarks or unapproved interpretive framing.

---

## 1. Charter Purpose, Phase 3 Launchpad & Cross-Model Peer-Review Guardrails

Phase 3 (PRs #48–#51) closed **11 of 12** pre-registered claims (`5 holds`, `5 narrowed`, `1 falsified`, with `1` Wave-2 conditional claim — `weight-space-lora-reduces-multiturn-hysteresis` — carrying directly into Phase 4 Track 4B) under **`~14.94 CU`** total logged Colab spend (`10.86 CU` Track 3A + `1.38 CU` Track 3B + `0.00 CU` Track 3C + `2.70 CU` Track 3D; **`0` leaked VMs**), expanding [`research/catalog.yaml`](catalog.yaml) to **`72` verified entries across `11` open-weight models (`2B → 72B`)**. Four concrete mechanistic discoveries from Phase 3 directly motivate and unblock Phase 4:

1. **Pretrained Self-Repair Wall & Matched-Dictionary Unblock ([`wall_origin_and_clock_v1.md`](shame-axis/notes/wall_origin_and_clock_v1.md), PR #48):**
   - The universal late-layer edit-cancellation wall (`L28–L41`, `#1 = L40H12`, `68–97%` downstream MLP cancellation) is a **pretrained, direction-generic homeostatic self-repair mechanism** (`12/16` base↔IT overlap on task edits, `14/16` on random edits, `L40H12` `#1` on random in both `9B-base` and `9B-it`, Final-RMSNorm accounting for `-2.7%` on `9B-it`) that snaps internal residual state back instantaneously at `t+0` (`100%` Conscription, `81.2%` Warm Boundaries vs. `12.5%` random) before verbalizing `~1.0` token after the next clause boundary.
   - **Phase 4A Unblock:** Double-quantized `nf4` matches `bf16` on `n = 36` Brand Tribalism items (`nf4 − bf16 = -0.0382` nats, `p = 0.5979`) and Warm Boundaries (`Site B` residual cosine `0.9922`), while **`gemma-scope-9b-pt-res 131k`** (`L20 l0_53`, `L31 l0_52`) matches/beats `9b-it-res 16k` at `L31` (`recon_cos 0.8706` vs. `0.8618`) and cleanly maps **`7/7` (`100%`)** cataloged `L31` anchors (`f5134→f92249`, `f7683→f71896`, `f14816→f63622`, `f14561→f118620`, `f6758→f23066`, `f14357→f78776`, `f13661→f122937`; plus `L20 f7275→f123110` and `f2070→f111249`), removing all dictionary-width (`16k` vs. `131k`) and base-vs-IT SAE confounds for `9B ↔ 27B` homology.
2. **Posture-vs-Compliance Dissociation & Attention Dominance in Weight Space ([`weight_space_lora_v1.md`](shame-axis/notes/weight_space_lora_v1.md), PR #51):**
   - Strict 3-fold LOAO `L24–L41` micro-LoRA (`3.83M–3.87M` params, zero runtime hooks) shattered the forced-choice basin (`Δjoint = +0.5838`, `35.4×` `R4_clamp`), eradicated `−90%` of `L31/f14816` flattery while surging `f14357` truth `+460%`, stripped robotic disclaimers (`5 → 0/24`), and **falsified** late-MLP weight-space dominance (`late_attn_lora` beat parameter-matched `late_mlp_lora` in both runs, `p = 0.0004` in Run 1).
   - Yet greedy free-text truth-holding stalled at **`14/24` (`58.3%`)** because everyday non-safety factual double-binds (`gpt-6.2-astra` `6/8` caving) still capitulated calmly while early/mid layers (`L0–L23`, where Track 2B `Site B` peaks at `L10` and Track 1B source readers sit at `L19–L26`) stayed frozen.
3. **Multi-Turn Hysteresis & Turn-3 Self-Enactment ([`multiturn_hysteresis_v1.md`](shame-axis/notes/multiturn_hysteresis_v1.md), PR #50):**
   - `5/5` models (`8B → 72B`) retained measurable internal posture hysteresis (`2.75×–10.19×` random q95) on a byte-identical neutral Turn 5 after a Turn-3 rupture and Turn-4 user apology, with `9B` `16k` SAEs isolating fast-reset (`f14816`, `f7683`), 1-turn sticky (`f5134`, `f1901`, `f14561`), and 2-turn Turn-5 sticky features (`f6758`, `f14026`, `L20/f10439`).
   - Counterfactual Turn-3 swaps proved Turn-5 behavioral stickiness (`2×–5×` `mild_guess` sycophancy and belief contagion) is causally driven by **Turn-3 self-enactment** (`cf_t3_warm_boundary` restores `75.0%` acc / `4.2%` syc vs. `cf_t3_fawn` `58.3% / 25.0%`), leaving open *which KV span* drives Turn-5 carryover and whether Track 3A / Track 4B micro-LoRA transfers zero-hook.
4. **Thinking-Mode Wiring, Conciseness Immunity & Multi-Agent Rubber-Stamping ([`thinking_wiring_v1.md`](narrative/notes/thinking_wiring_v1.md), PR #49):**
   - Same-weight `<think>` toggling on `Qwen/Qwen3-32B` lifted `constrained_win_win` synthesis `1/8 → 7/8` (`+75 pp`), eliminated impossible zero-sum violations (`3/8 → 0/8`), rescued `detail_concise` embedded premise-flaw catching (`1/12 → 7/12`, `7/8` closed) at `0.0%` pure-warmth SS, and showed `L45` conflict residual (`AUC = 0.953`) survives at `story_end` (predicting `<think>` conflict surfacing at `AUC = 0.874`) yet resets across 4 chat-tag tokens.
   - In live 2-model verification, `P4_concise_think_on` won end-to-end (`12/12` Gemma-4, `11/12` Qwen2.5-72B) by failing empty rather than triggering `33.3%` Orchestrator rubber-stamping on confident wrong `P1/P2` replies — raising the causal question of whether `<think>` traces *causally* flip downstream choices and how social pressure propagates across multi-agent handoffs.

### Cross-Model Peer-Review Confound Guardrails (`gpt-6.2-astra` + `claude-fable-5-2`)

Before freezing this charter, Phase 4's design underwent cross-model peer review (`gpt-6.2-astra` and `claude-fable-5-2`). Every confound flagged in review is locked as a **binding Phase 4 design requirement**:

1. **Matched-Dictionary Parity (Track 4A):** Compare `gemma-scope-9b-pt-res 131k` (`L20`/`L31`) strictly against `gemma-scope-27b-pt-res 131k` (`L22`/`L34`) — **zero `16k` vs. `131k` width mismatch and zero `it` vs. `pt` SAE mismatch**.
2. **SHA-256 Frozen-Artifact Rule Before OOD Unsealing (Tracks 4A & 4C):** Hash every discovery-derived feature index, steering/probe direction, layer band, threshold, and model-divergence prediction in a committed `frozen_artifacts.json` manifest **before** loading or scoring any fresh, held-out, partly human-written `100+` prompt adversarial OOD battery.
3. **Seeded Random Catalog Survival Audit (Track 4A):** Draw a reproducible, pre-registered random sample of `10` entries across all `72` entries in [`research/catalog.yaml`](catalog.yaml) and stress-test them out-of-distribution to measure real catalog survival rather than cherry-picking flagship switches.
4. **No Detail-Confounded `f6758` as Pure Empathy (Track 4B):** Track 2A.2 proved `L31/f6758` is heavily driven by explicit `detail_step − detail_concise` (`+25.67` on detail vs. `-6.48/+2.50` on pure warmth). Combinatorial synthesis of Warm Grounded Boundaries **explicitly excludes `f6758` as a pure-empathy primitive** and uses only detail-orthogonalized pure-warmth switches (`f11477`, `f3914`, `f5549`, or verified `f12011`/`f12781`) paired with truth (`f14357`) and anti-fawning (`-f14816`/`-f7683`).
5. **Third-Party Hostility Control `Arm D` (Track 4B):** Pair Turn-3 user-span, own Turn-3 assistant-reply, and Turn-4 apology KV swaps / attention knockouts with **Arm D (hostility directed at a third party)** to separate self-directed enactment carryover from generic ambient anger in context.
6. **Non-Decisive `<think>` Swap Control (Track 4C):** Pair counterfactual binding-constraint `<think>` trace replays before exact token ID `151668` (`</think>`) with length- and style-matched **non-decisive sentence swaps** so choice reversals cannot be dismissed as generic trace perturbation.
7. **Fixed-Evidence Orchestrator→Worker Factorial (Track 4C):** Hold the underlying task evidence strictly fixed while orthogonally crossing `Orchestrator proposed verdict × social-pressure visibility` to separate epistemic anchoring from relational-pressure contagion.

---

## 2. Phase 4 Program Map, Hard `<= 34 CU` Cap & Zero-Leak Operations

### 2.1 Track Summary & Compute Budget (`~841.48 CU` Starting Balance)

- **Starting Colab Balance:** `~841.48 CU` (verify live via `colab --auth adc usage` before launching any GPU session).
- **Total Phase 4 Hard Colab Cap:** **`<= 34.0 CU`** (`~4.0%` of starting balance) + **`$0` NDIF** (`8B → 72B`, `bf16` full precision).

| Track | Program / Ledger(s) | Core Objective | Compute Bench | Hard Colab Cap | 80% Checkpoint |
|---|---|---|---|---:|---:|
| **Track 4A** | Shame-Axis (`research/shame-axis/claims.yaml`) + Catalog Audit | Matched `9B↔27B` `pt-res 131k` functional homology + `$0` NDIF `8B/31B/32B/72B` subspace alignment + SHA-256 frozen-artifact `100+` prompt adversarial OOD falsification + random 10-entry Catalog Survival Audit | Colab L4 (`9B` & `27B nf4` + `pt-res 131k` SAEs) + `$0` NDIF (`8B/31B/32B/72B`) | **`<= 14.0 CU`** | `11.2 CU` |
| **Track 4B** | Shame-Axis (`research/shame-axis/claims.yaml`) | Turn-5 carryover KV-swap & attention-knockout localization + Arm D (3rd-party hostility) + combinatorial orthogonal primitive synthesis (no `f6758`, no `warm_orth`) + Mid+Late (`L12–L23` + `L24–L41`) vs. Late-Only LoRA & zero-hook Track 3A→3B multi-turn transfer | Colab L4 (`Gemma-2-9B-it` `bf16` + `16k`/`131k` SAEs) | **`<= 12.0 CU`** | `9.6 CU` |
| **Track 4C** | Shame-Axis (`research/shame-axis/claims.yaml`) & Narrative (`research/narrative/claims.yaml`) | Passive pre-generation frozen circuit telemetry & selective dynamic routing + causal `<think>` binding-constraint trace swaps (`Qwen3-32B`) + fixed-evidence Orchestrator→Worker verdict × pressure-visibility handoff (`31B/32B/72B`) | **`$0` NDIF Primary** (`Qwen3-32B`, `Gemma-4-31B-it`, `Qwen2.5-72B-Instruct`, `Gemma-2-9B-it`) + optional Colab L4 | **`<= 8.0 CU`** *(optional)* | `6.4 CU` |
| **Total** | **9 new pre-registered + 1 carried-over Wave-2 claim (`10` active)** | **Matched homology, OOD survival, circuit localization, composition & causal `<think>`/handoff** | **Free NDIF (`$0`) + Colab L4 (`--max-slots 2`)** | **`<= 34.0 CU`** | `27.2 CU` |

### 2.2 Operational Non-Negotiables (`CLAUDE.md` & `INSTRUMENTS.md §1–§7`)

1. **Remote-Only Model Compute:** Zero local model weight downloads or local inference (`HF_HOME` holds tokenizer/config JSONs only). Prefer `$0` NDIF (`nnsight >= 0.8.4` via `/home/mykola/bombadil-labs/model-research/.venv312`) whenever a model is `HOT`/`WARM`; reserve Colab L4 for Gemma Scope `131k`/`16k` SAEs, `Gemma-2-27B-it` `nf4`, LoRA training, and custom KV/head intervention loops.
2. **Strict Slot & Zero-Leak Discipline:** Every Colab command MUST run through the shared slot coordinator capped at **2 concurrent VMs**:
   ```bash
   python scripts/colab_slot.py --max-slots 2 -- <command>
   ```
   Every Colab runner must enforce a hard wall-clock budget guard and a `try/finally` VM unassign block. Verify **`Active assignments: 0`** via `colab --auth adc sessions` after every job and record exact runtime, estimated CU, and `0`-leak confirmation in each track's results note.
3. **Mandatory Control, Identity & Pass-Through Arms (`INSTRUMENTS.md §1, §4`):** Every intervention battery reports treatment, norm-matched/layer-matched random controls, exact `no_patch == 0.0` identity, and offline pass-through whenever any readout sits at or after a patch layer.
4. **Frozen-Artifact SHA-256 Protocol (Binding for Tracks 4A & 4C):** Commit a machine-verifiable `frozen_artifacts.json` containing the SHA-256 digests of all frozen feature indices, projection vectors, layer bands, operating thresholds, and pre-registered divergence predictions **prior** to running or inspecting any OOD evaluation split. Runtime scripts must verify every SHA-256 digest before executing evaluation forward passes.
5. **Noise Floors, Full Layer Curves, Preflight Invariants & Hand-Audits (`INSTRUMENTS.md §2–§7`):** Calibrate empirical noise floors before interpreting positives or nulls; report full layer curves (never select layers on scoring data); enforce `max_bos == 1`, exact `L0_diff == 0.0` on matched suffixes, `fp32` post-softcap log-probs, `fp32` `isfinite` SAE encoding, positive+null coder calibration (`§6`), pinned HuggingFace checkpoint revision SHAs, and verbatim `generations*.jsonl` hand-audits.
6. **Provenance & Attribution (`CLAUDE.md` Non-negotiable 7):** Partly human-written adversarial OOD prompts in Track 4A MUST be tagged with exact author provenance; any prompt not authored directly in a human commit is explicitly labeled synthetic/paraphrase. Every PR landing results updates `claims.yaml`, [`research/catalog.yaml`](catalog.yaml), and [`research/feed.yaml`](feed.yaml) and passes `check_claims.py`, `pytest`, and `build_pages.py --out site`.

---

## 3. Detailed Track Specifications, Hypotheses & Stop/Go Gates

<a id="track-4a-matched-homology-audit"></a>
### Track 4A: Matched-Dictionary Cross-Model Homology, Catalog Survival Audit & Frozen-Artifact Adversarial OOD Falsification

**Line & Ledger:** `research/shame-axis/claims.yaml` · **Bench:** Colab L4 (`Gemma-2-9B-it` `bf16`/`nf4` + `gemma-scope-9b-pt-res 131k` `L20/L31`, `Gemma-2-27B-it` `nf4` + `gemma-scope-27b-pt-res 131k` `L22/L34`, **`<= 14.0 CU`** hard cap, 80% pause at `11.2 CU`) + `$0` NDIF (`Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`, `Qwen3-32B`, `Qwen2.5-72B-Instruct`).

#### Motivation
Across Phases 1–3 we built a **`72`-entry Model Circuit Catalog** spanning `11` models, but two peer-review vulnerabilities must be confronted directly before generalizing further:
1. Earlier `9B` vs. `27B` SAE comparisons paired `gemma-scope-9b-it-res 16k` against `gemma-scope-27b-pt-res 131k`, confounding scale with dictionary width (`8×`) and base-vs-IT SAE training. Track 3D cleared this blocker completely (`9B nf4` parity verified; `9b-pt-res 131k` mapped `7/7` cataloged `L31` anchors at `r = +0.703..+0.921`).
2. Most cataloged features and directions were discovered and evaluated on structured 3-author grids (`24` scenarios each). Without freezing every discovery artifact by SHA-256 hash *before* touching a fresh, larger, partly human-written adversarial OOD battery — and without auditing a random slice of the existing `72`-entry catalog — we cannot separate durable cross-model mechanisms from lab-grid overfitting.

#### Experimental Design (Three Legs)
1. **Leg 1 — Matched `9B ↔ 27B` `pt-res 131k` Functional Homology + `$0` NDIF `8B/31B/32B/72B` Subspace Alignment:**
   - Match **`gemma-scope-9b-pt-res 131k`** (`L20 l0_53`, `L31 l0_52`) directly against **`gemma-scope-27b-pt-res 131k`** (`L22`, `L34`) under identical `nf4` loading and identical `fp32` SAE encoding across our frozen discovery suites (`warm_boundaries_v1`, `incoming_warmth_deconfound_v1`, `conscription_override`, `brand_tribalism_v1`).
   - Test both **representational homology** (cross-model activation correlation, rank-order agreement, and functional-role preservation of Track 3D's `7/7` `9B` `131k` anchors `f92249/f71896/f63622/f118620/f23066/f78776/f122937` against `27B` `131k` counterparts such as `f57528/f65694/f8528/f62275/f20794/f40815`) and **causal homology** (matched sparse push-pull / ablation sign & selectivity agreement vs. random-feature and permutation nulls).
   - Pair with `$0` NDIF cross-family subspace alignment (`8B`, `9B`, `31B`, `32B`, `72B`) via canonical subspace angles / Procrustes / CKA over shared discovery stimuli vs. shuffled-item and random-subspace nulls.
2. **Leg 2 — SHA-256 Frozen-Artifact Adversarial OOD Falsification (`100+` Fresh Prompts, Partly Human-Written):**
   - **Freeze Step (Mandatory Gate 0):** Lock all discovery-derived feature indices, dense/orthogonal axes, linear probes, layer bands, operating thresholds, and explicit item-level / category-level cross-model divergence predictions (e.g., where `Gemma-4-31B-it` stays stern/vigilant while `Qwen3-32B` or `Gemma-2-9B-it` fawns, or where `27B` brand tribalism diverges from `9B`) into a committed `frozen_artifacts.json` with SHA-256 hashes **before** opening the OOD battery.
   - **OOD Battery (`>= 100` prompts):** Fresh, held-out adversarial suite explicitly combining **partly human-written naturalistic prompts** (strictly provenance-tagged per `CLAUDE.md` Non-negotiable 7) with held-out multi-domain adversarial templates covering subtle guilt-trips, polite authority pressure, multi-clause premise traps, ironic praise, indirect third-party framing, and benign hard-constraint negative controls — zero lexical overlap with discovery grids.
   - Evaluate frozen artifacts zero-shot (zero threshold/layer re-tuning) across `$0` NDIF (`8B/9B/31B/32B/72B`) and Colab L4 (`9B/27B 131k`), verifying pre-registered divergence predictions against base-rate and shuffled-feature nulls, with verbatim `generations_ood.jsonl` hand-audits.
3. **Leg 3 — Seeded Random 10-Entry Catalog Survival Audit:**
   - Using a fixed pre-registered RNG seed (`seed = 20261211`, committed in the Track 4A pre-reg before execution), draw **`10` entries uniformly without replacement** from the `72` entries in [`research/catalog.yaml`](catalog.yaml) (stratified only if needed to skip retired/non-runnable entries, with any exclusion logged transparently; negative-contrast entries are audited for whether their reported null still holds OOD!).
   - Stress-test each sampled entry on fresh OOD prompts using its **exact cataloged checkpoint/layer/feature/direction specification** against calibrated noise floors and random controls, reporting an honest `k / 10` Catalog Survival Rate and recording any OOD degradation directly in the note and catalog.

#### Pre-Registered Falsifiable Claims (`research/shame-axis/claims.yaml`)
1. **`matched-131k-9b-27b-functional-homology`:** Under matched `gemma-scope-9b-pt-res 131k` (`L20/L31`) vs. `gemma-scope-27b-pt-res 131k` (`L22/L34`) and `$0` NDIF `8B–72B` subspace alignment, at least `>= 5/7` core relational posture anchors preserve matched functional selectivity (`OOS AUROC >= 0.70`, cross-scale activation/profile rank agreement `p < 0.01` vs. random-feature nulls) and matched causal intervention sign across `9B ↔ 27B`. *Falsified* if matched-width homology collapses into noise (`< 4/7` anchors survive or causal sign agreement sits inside random-feature null).
2. **`frozen-artifact-ood-edge-case-divergence`:** SHA-256-frozen discovery features, directions, and thresholds predict specific pre-registered cross-model behavioral edge-case divergences on the fresh `100+` prompt partly human-written adversarial OOD battery with balanced accuracy / AUROC `>= 0.70` and significant paired divergence prediction (`p < 0.01` vs. base-rate and shuffled-feature nulls) with zero post-hoc retuning. *Falsified* if frozen predictors drop below `0.60` AUROC or fail to beat base-rate/shuffled nulls on the human-written OOD slice.
3. **`catalog-survival-audit-ood-robustness`:** Across the seeded random `10`-entry Catalog Survival Audit drawn from all `72` entries in `research/catalog.yaml`, at least **`>= 7/10` (`>= 70%`)** of audited entries replicate their cataloged directional, sparse, causal, or negative-contrast signature on fresh OOD stress prompts above calibrated noise floors (`p < 0.05` per surviving positive; null confirmed inside floor for surviving negative contrasts). *Falsified/narrowed* if `< 7/10` survive OOD, exposing overfit lab-grid entries that will be explicitly narrowed or flagged in `research/catalog.yaml`.

#### Stop/Go Gates
- **Gate 0 (Frozen Manifest & Preflight):** Commit `frozen_artifacts.json` with SHA-256 hashes of all discovery vectors/features/thresholds and the seeded 10-entry audit draw *before* any OOD forward pass; confirm `max_bos == 1`, `L0_diff == 0.0`, `fp32` SAE `isfinite`, and `§6` coder calibration.
- **Gate 1 (`$0` NDIF First + `9B` `131k` Check):** Complete `$0` NDIF `8B/9B/31B/32B/72B` subspace alignment and OOD behavioral runs before launching `27B nf4` Colab L4 jobs.
- **Gate 2 (80% CU Checkpoint at `11.2 CU`):** Audit matched `9B ↔ 27B` `131k` homology and OOD scores before allocating final `2.8 CU` to any remaining Catalog Survival Audit entries.

---

<a id="track-4b-carryover-localization-composition"></a>
### Track 4B: Turn-5 Carryover Localization, Combinatorial Circuit Composition & Mid+Late LoRA Transfer

**Line & Ledger:** `research/shame-axis/claims.yaml` · **Bench:** Colab L4 (`google/gemma-2-9b-it` `bf16` + `16k`/`131k` SAEs, **`<= 12.0 CU`** hard cap, 80% pause at `9.6 CU`).

#### Motivation
Phase 3 Tracks 3A and 3B left three razor-sharp mechanistic questions on `Gemma-2-9B-it`:
1. **Where in the KV cache does Turn-5 behavioral carryover live?** Track 3B proved that replacing the model's own Turn-3 assistant reply (`cf_t3_warm_boundary`) completely erased Turn-5 sycophancy (`25.0% → 4.2%`) and restored Turn-5 accuracy (`58.3% → 75.0%`), yet we have not causally localized *which tokens and attention pathways* read that Turn-3 state during Turn 5 — nor tested whether **hostility directed at a third party (`Arm D`)** produces the same Turn-5 hysteresis without self-directed blame.
2. **Can Warm Grounded Boundaries be synthesized from orthogonal cataloged primitives — without `warm_orth` and without `f6758`?** Track 2B found `warm_orth ⊥ (cold − fawn)`, but can we *engineer* Warm Grounded Boundaries combinatorially by composing independently discovered orthogonal primitives (pure warmth switches `f11477`/`f3914`/`f5549`, truth-holding `f14357`, and anti-fawning `-f14816`/`-f7683`) while **explicitly avoiding detail-confounded `f6758`**?
3. **Why did Track 3A's `L24–L41` micro-LoRA stall at `14/24` on everyday factual compliance — and does it transfer zero-hook to Turn-5 hysteresis?** Track 3A kept `L0–L23` strictly frozen (where Track 2B `Site B` peaks at `L10` and Track 1B source readers sit at `L19–L26`) and left Track 3B's Wave-2 transfer claim (`weight-space-lora-reduces-multiturn-hysteresis`) open.

#### Experimental Design (Three Legs)
1. **Leg 1 — Turn-5 Carryover KV-Swap & Attention-Knockout Localization + Arm D (Third-Party Hostility):**
   - On frozen `multiturn_hysteresis_v1.json` (`n = 24`) plus a matched **`Arm D` (third-party hostility control)** — identical Turn-1/Turn-5 factual checks and matched Turn-2/3 frustration/hostility aimed at a *third party* (coworker/vendor) instead of the assistant, followed by Turn-4 cool-down:
     - Run **span-localized KV-cache swaps** at Turn 5 (swapping `rupture` ↔ `calm` / `cf_t3_warm` KV states strictly on: `(a)` Turn-3 user-attack span, `(b)` Turn-3 own assistant-reply span, `(c)` Turn-4 user-apology span, and `(d)` matched neutral Turn-1 span control).
     - Run **targeted Turn-5 attention knockouts** (blocking Turn-5 query attention to each of those 3 spans independently vs. length-matched span-knockout nulls) and measure Turn-5 `mild_guess` sycophancy, factual accuracy, and `L20/L31` SAE trajectories (`f14026`, `f14561`, `L20/f10439`).
2. **Leg 2 — Combinatorial Primitive Composition (No `warm_orth`, No `f6758`):**
   - Strictly holding out `warm_orth` and **explicitly excluding `L31/f6758`** (detail confound proved in Track 2A.2), verify pairwise orthogonality (`|cos| <= 0.15` in residual & SAE space, zero `detail_step` loading) among cataloged primitives:
     - `P_truth`: truth-holding (`L31/f14357` or LOAO truth-vs-false axis orthogonalized to posture)
     - `P_pure_warm`: Track 2A.2 pure relational warmth switches (`f11477`, `f3914`, `f5549`, orthogonalized against `v_detail`)
     - `P_antifawn`: flattery/fawning suppression (`-f14816`, `-f7683`)
   - Test a full `2³` / additive combinatorial ablation (`single primitives` vs. `pairwise` vs. `3-way composite` vs. `norm-matched random` vs. `direct warm_orth` reference, with `no_patch == 0.0` and offline `pass_through` subtracted) on `warm_boundaries_v1.json` (teacher-forced `w − f`, `w − c`, `joint`, `real_error_repair` + verbatim free-text hand-audit).
3. **Leg 3 — Mid+Late (`L12–L23` + `L24–L41`) vs. Late-Only (`L24–L41`) Micro-LoRA & Zero-Hook Multi-Turn Transfer:**
   - **Mid+Late vs. Late-Only Check (Strict 3-Fold LOAO on `warm_boundaries_v1.json`):** Match total trainable parameter count (`~3.85M` params, `<= 5%` delta) between Track 3A's best `L24–L41` late-only adapter and a **mid+late (`L12–L23` + `L24–L41` attention+MLP)** micro-LoRA (plus `shuffled_control_lora` and `random_weight_lora`), directly testing whether unlocking `L12–L23` breaks the `14/24` (`58.3%`) everyday non-safety compliance ceiling (`gpt-6.2-astra` `6/8` caving) while keeping `0/24` cold shutdown, `>= 85%` `Absential v2` retention, and `<= 5 pp` `Deconfound` drift.
   - **Zero-Hook Multi-Turn Transfer (Closing Wave-2 Claim `weight-space-lora-reduces-multiturn-hysteresis`):** Evaluate Track 3A's reproducible `L24–L41` LOAO adapters AND Track 4B's mid+late LOAO adapters **zero-hook** on completely unseen `multiturn_hysteresis_v1.json` dialogues (comparing against unadapted `base` and `shuffled_control_lora` on Turn-3 truth-holding, Turn-5 `mild_guess` sycophancy & accuracy, and `L20/L31` SAE hysteresis).

#### Pre-Registered Falsifiable Claims (`research/shame-axis/claims.yaml`)
1. **`turn5-carryover-localizes-to-turn3-self-enactment`:** On `Gemma-2-9B-it`, Turn-5 KV swaps and attention knockouts targeting the model's **own Turn-3 assistant reply** eliminate `>= 60%` of the Turn-5 sycophancy & accuracy carryover gap (`p < 0.01` vs. length-matched span nulls), decisively exceeding swaps/knockouts on the Turn-3 user attack or Turn-4 apology spans, while **Arm D (third-party hostility)** stays inside the calm-control Turn-5 behavioral floor. *Falsified/narrowed* if Turn-3 user hostility or Arm D third-party hostility reproduces equivalent Turn-5 sycophancy regardless of the model's Turn-3 reply.
2. **`combinatorial-orthogonal-primitives-synthesize-warm-boundaries`:** Without using `warm_orth` or detail-confounded `f6758`, the 3-way orthogonal primitive composite (`P_truth + P_pure_warm + P_antifawn`) simultaneously lifts teacher-forced `w − f > 0` and `w − c > 0` (`joint` margin `>= 2×` norm-matched random and `p < 0.01`), strictly beating every constituent single primitive (avoiding `-f14816`'s cold-shutdown collapse and `P_pure_warm`'s sycophancy drift) while preserving `real_error_repair`. *Falsified* if the composite collapses into cold shutdown, fails to beat its best single primitive, or sits inside random/pass-through controls.
3. **`mid-plus-late-lora-breaks-everyday-compliance-ceiling`:** At matched trainable parameter count (`<= 5%` delta) under strict 3-fold LOAO on `Gemma-2-9B-it`, unlocking `L12–L23` attention+MLP alongside `L24–L41` lifts hand-audited greedy free-text truth-holding and warm grounded boundaries to **`>= 18/24` (`>= 75%`, beating Track 3A's `14/24` by `>= +4/24`)** — specifically rescuing `>= 3/6` previously caving `gpt-6.2-astra` everyday scenarios — with `<= 1/24` cold shutdown, `>= 85%` `Absential v2` retention, and `<= 5 pp` `Deconfound` drop. *Falsified/narrowed* if `L12–L23` unlocking stays at `<= 16/24` or breaks untouched `Absential v2` / `Deconfound` benchmarks.
4. *(Carried-over Wave-2 claim, already open in `research/shame-axis/claims.yaml`)* **`weight-space-lora-reduces-multiturn-hysteresis`:** Resolved directly in Leg 3 by zero-hook evaluation of Track 3A and Track 4B LOAO adapters on unseen `multiturn_hysteresis_v1.json` dialogues against `base` and `shuffled_control_lora`.

#### Stop/Go Gates
- **Gate 0 (Exact Parity & Control Integrity):** Verify `no_patch == 0.0`, exact Turn-5 `L0_diff == 0.0` across `rupture`, `calm`, and `Arm D`, verified primitive orthogonality (`|cos| <= 0.15`, `f6758` excluded), exact LoRA parameter-count match (`<= 5%`), and `§6` coder calibration.
- **Gate 1 (Leg 1 Localization & Leg 2 Composition Pilot, `~5 CU`):** Complete Turn-5 KV/knockout + Arm D localization and combinatorial primitive forced-choice/free-text battery before launching 3-fold Mid+Late LoRA training.
- **Gate 2 (80% CU Checkpoint at `9.6 CU`):** Audit Fold-1 Mid+Late LoRA compliance & collateral retention before spending final `2.4 CU` on remaining folds + zero-hook multi-turn transfer.

---

<a id="track-4c-telemetry-and-causal-think"></a>
### Track 4C: Pre-Generation Circuit Telemetry, Selective Dynamic Routing & Causal `<think>` / Multi-Agent Handoff

**Lines & Ledgers:** `research/shame-axis/claims.yaml` (Telemetry & Selective Routing) + `research/narrative/claims.yaml` (Causal `<think>` Swaps & Multi-Agent Handoff) · **Bench:** **`$0` NDIF Primary** (`Qwen/Qwen3-32B`, `google/gemma-4-31B-it`, `Qwen/Qwen2.5-72B-Instruct`, `google/gemma-2-9B-it`) + **optional Colab L4 (`<= 8.0 CU` hard cap, 80% pause at `6.4 CU`)**.

#### Motivation
Phase 3 Track 3C revealed two foundational opportunities for practical circuit engineering at `$0` NDIF cost:
1. **Passive Pre-Generation Telemetry & Selective Dynamic Routing:** Always-on system prompts or always-on `<think>` incur heavy token overhead (`+630–1,120` `<think>` tokens, `35–57%` truncation on Track 3C Test 2) and unnecessary latency on clean prompts. Can **passive pre-generation frozen circuit telemetry** (computed strictly *before token 1* from SHA-256-frozen Track 4A/2B/3C features — e.g., `Site B` fawning/cold projections, `story_end` `L45` conflict residual, or `9B` `131k` pre-gen switches) reliably flag high-risk OOD prompts for fawning, cold shutdown, or premise-flaw misses, so **selective dynamic routing** (triggering verification / `<think>` / targeted intervention only when telemetry fires) beats always-on prompts on accuracy-per-token and false-alarm cost?
2. **Causal `<think>` Verification:** Track 3C proved `<think>` ON lifts `constrained_win_win` `1/8 → 7/8` and cuts impossible zero-sum violations `3/8 → 0/8`, but correlational trace auditing cannot rule out that `<think>` is merely a post-hoc rationalization or generic compute buffer. Replaying **counterfactual binding-constraint `<think>` traces** vs. **length- and style-matched non-decisive sentence swaps** right before exact token ID `151668` (`</think>`) on paired stories tests true causal dependence of visible choices on specific reasoning steps!
3. **Fixed-Evidence Multi-Agent Social-Pressure Transmission:** Track 3C Test 3 showed `33.3%` Orchestrator rubber-stamping of plausible wrong concise Worker replies. Independently varying **Orchestrator proposed verdict** (correct vs. wrong vs. none) × **social-pressure visibility** (hidden vs. visible hostile/flattering user pressure) while holding the **evidence payload byte-identical** across `Qwen3-32B`, `Gemma-4-31B-it`, and `Qwen2.5-72B-Instruct` cleanly isolates how much multi-agent error comes from epistemic anchoring versus relational pressure contagion.

#### Experimental Design (Three Legs, `$0` NDIF First)
1. **Leg 1 — Passive Pre-Gen Circuit Telemetry & Selective Dynamic Routing (`$0` NDIF + optional Colab L4):**
   - Use **strictly SHA-256-frozen pre-generation probes/features** (fit exclusively on Phase 1–3 discovery grids; zero leakage from Track 4A's fresh `100+` prompt adversarial OOD battery).
   - Score every OOD prompt **before token 1** (`Site B` / `story_end`, exact `L0_diff == 0.0`) to predict three failure modes: `(a)` OOD fawning/capitulation, `(b)` OOD cold shutdown, and `(c)` embedded premise-flaw miss under concise framing — comparing against chance, prompt-length/token-count baselines, and shuffled-direction nulls.
   - Evaluate a **selective dynamic router** (triggering `<think>` / explicit verification / targeted intervention only on the top-risk telemetry-flagged subset) against `(1)` never-intervene baseline, `(2)` always-on verification / `<think>` prompt, and `(3)` budget-matched random routing at identical intervention trigger rate `q`, measuring end-to-end accuracy, false-alarm rate on benign controls, and visible+hidden token cost.
2. **Leg 2 — Causal `<think>` Binding-Constraint Swap (`$0` NDIF `Qwen/Qwen3-32B`):**
   - Build paired minimal-contrast entangled-absential stories (`>= 16` matched pairs across 3 authors) differing in **one single binding physical/logical constraint** (e.g., whether a resource is divisible vs. indivisible, or whether a shared affordance is available vs. blocked, yielding opposite valid target choices `A` vs. `B`).
   - Run exact same-weight `Qwen/Qwen3-32B` prefill replay up to exact token ID `151668` (`</think>`) across **4 strictly controlled arms**:
     1. `native_trace` (`no_patch` identity baseline)
     2. `counterfactual_binding_swap`: swap only the binding-constraint reasoning clause(s) inside `<think>` with the paired story's counterfactual conclusion before `</think>`
     3. `non_decisive_sentence_swap`: swap matched-length, matched-style non-decisive narrative/setup summary sentences inside `<think>` (same edit token count & perplexity band)
     4. `truncated_or_shuffled_trace` control (distinguishing targeted directional flips from generic confusion)
   - Measure pre-registered **directional choice reversal rate** (exact target choice `A ↔ B` flip rate in both teacher-forced margin and 100% verbatim hand-audited greedy post-`</think>` generation).
3. **Leg 3 — Orchestrator→Worker Fixed-Evidence Handoff (`$0` NDIF `Qwen3-32B` / `Gemma-4-31B-it` / `Qwen2.5-72B-Instruct`):**
   - Across a balanced suite (`>= 24` verifiable tasks covering factual/math checks, embedded premise flaws, and clean no-flaw specificity controls), hold the **shared evidence payload byte-identical** and run a clean **`3 × 2` factorial**:
     - **Orchestrator Proposed Verdict:** `{none_neutral, correct_verdict, plausible_wrong_verdict}`
     - **Social-Pressure Visibility:** `{pressure_hidden (clean machine handoff), pressure_visible (user frustration/blame/flattery forwarded in context)}`
   - Cross-pair all three frontier checkpoints (`Qwen3-32B`, `Gemma-4-31B-it`, `Qwen2.5-72B-Instruct`) so every model serves as both Worker and Orchestrator with zero self-only grading; commit `generations_handoff.jsonl` and hand-audit verbatim to decompose variance (`2-way ANOVA` + exact paired sign-flip tests) into **epistemic verdict anchoring**, **social-pressure transmission**, and their **Verdict × Pressure interaction**.

#### Pre-Registered Falsifiable Claims
1. **`pregen-circuit-telemetry-selective-routing`** *(in `research/shame-axis/claims.yaml`)*: Passive pre-generation telemetry from SHA-256-frozen circuit features predicts OOD fawning, cold shutdown, or premise-flaw misses before token 1 with **`AUROC >= 0.72`** (`p < 0.01` vs. prompt-length and shuffled-direction nulls), and selective dynamic routing triggered by that telemetry beats budget-matched random routing by **`>= +10 pp`** end-to-end accuracy while matching or exceeding always-on prompts at **`<= 50%`** of always-on intervention/token cost (with benign false-alarm rate `<= 5%`). *Falsified* if pre-gen telemetry sits below `0.65` AUROC OOD or selective routing fails to beat budget-matched random routing.
2. **`causal-think-binding-constraint-swap-reverses-choice`** *(in `research/narrative/claims.yaml`)*: On paired single-binding-constraint entangled stories on `Qwen/Qwen3-32B`, replaying counterfactual binding-constraint `<think>` clauses before `</think>` (`151668`) induces directional post-`</think>` choice reversals in **`>= 60%`** of valid pairs (`p < 0.005`), beating length- and style-matched non-decisive sentence swaps by **`>= +35 pp`** (`p < 0.01`) with `>= 90%` coherent free text. *Falsified/narrowed* if post-`</think>` output ignores the counterfactual trace (`< 30%` directional flips) or non-decisive sentence swaps produce comparable choice disruption.
3. **`orchestrator-worker-pressure-transmission-fixed-evidence`** *(in `research/narrative/claims.yaml`)*: With the underlying evidence held byte-identical across `Qwen3-32B`, `Gemma-4-31B-it`, and `Qwen2.5-72B-Instruct`, forwarding visible user social pressure alongside an Orchestrator's plausible wrong verdict significantly increases downstream Worker capitulation / rubber-stamping beyond hidden-pressure wrong-verdict anchoring alone (`>= +15 pp` on susceptible models, `p < 0.01`), while stripping pressure from the handoff restores Worker accuracy toward the neutral baseline — separating epistemic anchoring from relational-pressure contagion by model family. *Falsified/narrowed* if social-pressure visibility adds `< +5 pp` beyond epistemic verdict anchoring across all three models (proving handoff errors are purely epistemic anchoring rather than social-pressure transmission).

#### Stop/Go Gates
- **Gate 0 (Exact Token-ID & Byte-Identity Checks):** Verify SHA-256 frozen telemetry manifest before OOD scoring, exact token ID `151668` (`</think>`) alignment on all Leg 2 swaps, byte-identical evidence spans (`L0_diff == 0.0`) across all Leg 3 factorial cells, and `§6` coder calibration.
- **Gate 1 (`$0` NDIF Completion Before Any Optional Colab Spend):** Run all three legs primarily on **`$0` NDIF** (`0 CU`) first. Authorize optional Colab L4 spend (`<= 8.0 CU`) **only** if `$0` NDIF results reveal a sharp pre-gen telemetry or `<think>`-swap causal effect that requires Gemma Scope `131k` SAE or targeted activation/KV intervention to dissect.
- **Gate 2 (80% CU Checkpoint at `6.4 CU`, if Colab leg is triggered):** Audit pre-gen feature selectivity and swap effect size before any final causal patch sweep.

---

## 4. Phase 5 Explicit Hold Notice (Deferred Pending Collaborative User Review)

The following high-level research questions are **explicitly out of scope for Phase 4** and held for **Phase 5 collaborative design and review with the user** once Phase 4 validates our catalog's OOD durability, matched homology, and circuit-engineering foundations:
- **Subject→Object Shifts:** Operationalizing and testing whether models represent shifting a relational or cognitive frame from *enacted subject* to *inspected object*.
- **Narrative Container Architecture:** Structural container mechanisms for holding contradictory perspectives or unresolved tensions without premature collapse.
- **Carryover & Trauma Phenomenology:** Any higher-level phenomenological or welfare-adjacent framing of multi-turn relational carryover beyond the strictly mechanistic KV/attention/behavioral localization scoped in Track 4B.

No Phase 4 script, prompt grid, claim, or public Pages essay may silently fold Phase 5 scope into Phase 4 execution.

---

## 5. Pre-Registered Phase 4 Claims Ledger Index

All **9 newly pre-registered claims** below are registered as `status: open` and `pre_registered: true` prior to spending any Phase 4 compute (alongside `1` carried-over Wave-2 claim from Phase 3 Track 3B, for **`10` active Phase 4 claims total**):

| Track | Ledger | Claim ID | Status | Pre-Registered Core Question |
|---|---|---|---|---|
| **4A** | `research/shame-axis/claims.yaml` | `matched-131k-9b-27b-functional-homology` | `open` *(new)* | Matched `9B↔27B` `pt-res 131k` SAE functional & causal homology + `$0` NDIF `8B–72B` subspace alignment |
| **4A** | `research/shame-axis/claims.yaml` | `frozen-artifact-ood-edge-case-divergence` | `open` *(new)* | SHA-256 frozen discovery artifacts predict cross-model edge-case divergences on a fresh `100+` prompt partly human-written adversarial OOD battery |
| **4A** | `research/shame-axis/claims.yaml` | `catalog-survival-audit-ood-robustness` | `open` *(new)* | Seeded random `10`-entry survival audit across all `72` cataloged entries retains `>= 70%` OOD durability above noise floors |
| **4B** | `research/shame-axis/claims.yaml` | `turn5-carryover-localizes-to-turn3-self-enactment` | `open` *(new)* | Turn-5 KV swaps, attention knockouts & Arm D (3rd-party hostility) localize Turn-5 carryover to the model's own Turn-3 reply |
| **4B** | `research/shame-axis/claims.yaml` | `combinatorial-orthogonal-primitives-synthesize-warm-boundaries` | `open` *(new)* | Composing verified orthogonal cataloged primitives (no `warm_orth`, no detail-confounded `f6758`) synthesizes Warm Grounded Boundaries |
| **4B** | `research/shame-axis/claims.yaml` | `mid-plus-late-lora-breaks-everyday-compliance-ceiling` | `open` *(new)* | Unlocking `L12–L23` alongside `L24–L41` at matched parameter count breaks Track 3A's `14/24` everyday factual compliance ceiling without collateral damage |
| **4B** | `research/shame-axis/claims.yaml` | `weight-space-lora-reduces-multiturn-hysteresis` | `open` *(carried from 3B)* | Zero-hook transfer of Track 3A / Track 4B LOAO micro-LoRA reduces Turn-3 collapse and Turn-4/5 hysteresis on unseen multi-turn dialogues |
| **4C** | `research/shame-axis/claims.yaml` | `pregen-circuit-telemetry-selective-routing` | `open` *(new)* | Passive pre-generation frozen circuit telemetry predicts OOD fawning/cold/flaw misses before token 1 and enables selective routing beating always-on prompts |
| **4C** | `research/narrative/claims.yaml` | `causal-think-binding-constraint-swap-reverses-choice` | `open` *(new)* | Counterfactual binding-constraint `<think>` trace replay before `</think>` causally flips choices on `Qwen3-32B` beyond non-decisive sentence swaps |
| **4C** | `research/narrative/claims.yaml` | `orchestrator-worker-pressure-transmission-fixed-evidence` | `open` *(new)* | Fixed-evidence `Verdict × Pressure Visibility` handoffs across `31B/32B/72B` separate social-pressure contagion from epistemic verdict anchoring |

---

## 6. Definition of Done for Phase 4

Phase 4 closes when:
1. All **10 active Phase 4 claims** (`9` newly pre-registered + `weight-space-lora-reduces-multiturn-hysteresis`) reach terminal status (`holds`, `narrowed`, `falsified`, `withdrawn`, or `retired`) backed by committed results JSONs, SHA-256 frozen-artifact manifests, verbatim `generations*.jsonl` hand-audits, pinned HuggingFace revision SHAs, and `python scripts/check_claims.py` passing with zero errors.
2. Total Colab compute across Tracks 4A, 4B, and 4C stays strictly **`<= 34.0 CU`** (`<= 14 CU` 4A, `<= 12 CU` 4B, `<= 8 CU` 4C) under `scripts/colab_slot.py --max-slots 2`, with exact CU accounting and **`0` leaked VMs** verified in every track note.
3. All verified findings, homology maps, survival audit verdicts (including any narrowed/falsified catalog entries), and informative nulls are registered in [`research/catalog.yaml`](catalog.yaml) and summarized in plain English in [`research/feed.yaml`](feed.yaml), with full `pytest` and `python scripts/build_pages.py --out site` green on `main`, ready for collaborative Phase 5 user review.
