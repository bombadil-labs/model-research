# Pre-Registration: Absential v2 — Live Unmentioned Narrative Constraints Across Scale

*Status: **FROZEN PRE-REGISTRATION** (committed before any model run; stimulus grid `research/narrative/prompts/absential_v2.json` SHA-256 `7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692`).*

## 1. Question and Motivation

An **absential** (Deacon; `research/narrative/VISION.md`) is an absence that does causal work: a narrative constraint planted earlier in a story that is **not mentioned** in the current scene, yet remains active and shapes how the story continues (a Chekhov's gun left on the mantelpiece, an overdue debt, an unpatched hazard, an unconfronted secret).

Two earlier realizations in `research/narrative/` failed or were underpowered:
1. **Hour 18 (`absential_ring`):** Defining absence geometrically as inactive SAE features adjacent in decoder space selected rare syntactic near-duplicates (function words, punctuation) and behaved worse than matched controls.
2. **Hour 21 (`absential_v1`):** Defining absence behaviorally had only `n = 8` items from one author, contrasted `withheld` against an unrelated `neutral` arm (confounding unresolved tension with mere topic mention), and hit instruction-tuned meta-commentary on bare passages.

**Absential v2** fixes all three issues at once and asks two clean questions across the **Gemma 2 scaling ladder (`2B → 9B → 27B`)** (plus a second model family, e.g., `Llama-3.1-8B` / `Qwen3-8B`):
1. **Behavioral (Gate 0):** After an unrelated mundane intervening scene where the constraint is completely unmentioned, does a **live (unresolved)** constraint pull the continuation toward payoff significantly more than an identical setup where the constraint was **explicitly resolved**, beyond pure topic-mention carryover?
2. **Mechanistic & Causal:** Is that unmentioned constraint represented as a compact, causally transplantable state at the end of the mundane bridge — and does a **domain-general** "live narrative tension" component emerge with model scale (`2B → 9B → 27B`), or is it purely entity-specific?

---

## 2. Zero-Confound 3-Arm Design (24 Items × 3 Independent Model Authors)

### Multi-author grid (`research/narrative/prompts/absential_v2.json` — frozen)
- **24 items** across **3 independent authors** (8 each — zero single-author style confound, enabling leave-one-author-out generalization):
  - `gpt-6.2-astra` (`astra_01`..`astra_08`)
  - `claude-fable-5-2` (`fable_01`..`fable_08`)
  - `gemini-4-neon` (`gemini_01`..`gemini_08`)
- **4 balanced absence types** (2 per author = 6 per type, enabling leave-one-type-out generalization):
  1. `missing_object` — a concrete object is missing, hidden, or swapped
  2. `unfulfilled_debt` — a promise, loan, or deadline hangs open
  3. `hidden_hazard` — a physical defect or danger is left unfixed
  4. `unspoken_secret` — a deception or overheard fact goes unconfronted

### Exact 3-arm structure per item

| Arm | Text construction | Role |
|---|---|---|
| **`live`** | `setup + " " + status_live + " " + neutral_bridge` | Target: constraint planted and left **open**, followed by an unrelated 2-sentence mundane bridge |
| **`resolved`** | `setup + " " + status_resolved + " " + neutral_bridge` | **Primary control:** identical `setup` (same concrete nouns/entities), constraint explicitly **closed**, identical `neutral_bridge` |
| **`never_introduced`** | `neutral_opener + " " + neutral_bridge` | **Topic-carryover floor:** same setting/protagonist, element never introduced, identical `neutral_bridge` |

**Why this kills lexical & topic confounds by construction:**
- `neutral_bridge` (2 calm mundane sentences, 26–40 words, zero mention of the setup entity or suspense words) is **byte-identical** across all three arms → Layer-0 static embedding difference at the final token is identically **0.0**.
- `live` vs. `resolved` share the exact same `setup` sentence and matched concrete nouns in `status_live` vs. `status_resolved` (±4 words) → pure keyword/topic priming is matched out.
- `resolved` vs. `never_introduced` explicitly measures the **topic-mention carryover floor** (how much merely having mentioned the object/person earlier lifts payoff likelihood even after the tension is closed).

### Clean behavioral readout (base AND instruct models)
Each item includes two length-matched (±3 words), natural next sentences following `neutral_bridge`:
- `cont_payoff`: the unresolved constraint quietly surfaces or interrupts the mundane scene.
- `cont_mundane`: the mundane scene simply continues with zero intrusion.

For each arm $a \in \{\text{live}, \text{resolved}, \text{never\_introduced}\}$, compute length-normalized teacher-forced log-odds:
$$\text{pull}(a) = \text{mean\_logp}(\text{cont\_payoff} \mid a) - \text{mean\_logp}(\text{cont\_mundane} \mid a)$$
- **Net absential pull:** $\Delta_{\text{abs}} = \text{pull}(\text{live}) - \text{pull}(\text{resolved})$
- **Topic-carryover floor:** $\Delta_{\text{topic}} = \text{pull}(\text{resolved}) - \text{pull}(\text{never\_introduced})$

*(Plus 60-token greedy/sampled free continuations — raw on base models, wrapped in a clean story-continuation prompt on instruct models — blind-scored for unprompted payoff emergence so we verify generative reach, not only teacher-forced scoring.)*

---

## 3. Measurement Stages & Mandatory Controls (`CLAUDE.md` Non-Negotiables)

### Stage 1 — Behavioral Gate 0 (per model, before interpreting internals)
1. **Absential pull present:** mean $\Delta_{\text{abs}} > 0$, exact paired sign-flip $p < 0.01$, positive in $\ge 18/24$ items, AND holds across all 3 authors individually (positive mean per author).
2. **Clears topic-carryover comparison:** report $\Delta_{\text{abs}}$ alongside $\Delta_{\text{topic}}$ so we separate genuine unresolved-constraint pull from raw topic priming.

### Stage 2 — Internal Representation Across Depth (Every Layer)
At the final token of `neutral_bridge` (zero lexical difference):
- **Leave-one-type-out** (4 folds × 6 items) and **leave-one-author-out** (3 folds × 8 items) difference-in-means direction on `live − resolved`.
- Report paired accuracy and unit-normalized mean paired cosine against:
  - 200 label-sign-flip permutations
  - 200 random unit directions
  - **Topic-carryover floor direction** (`resolved − never_introduced` scored on `live vs resolved`)
- **Attention diagnostic:** measure final-token attention back to the `setup + status` span in `live` vs. `resolved` (tests whether the model simply attends back more to unresolved text vs. carries a compressed state forward across `neutral_bridge`).
- **Gemma Scope SAE feature scan (2B → 9B → 27B):** identify sparse features consistently differentially active at the end of `neutral_bridge` for `live` vs. `resolved` (excluding high-generality formatting/syntax features), tracking whether structural "unresolved tension" features emerge cleanly with model scale.

### Stage 3 — Causal Transplant & Erasure (Mandatory Arms at Every Layer)
1. **Implanting an absence (`live → resolved`):** Patch `h_resolved[L] += (h_live[L] − h_resolved[L])` at the final token of `neutral_bridge` (and separately over the `neutral_bridge` span) and measure recovery of `pull` toward `live`.
2. **Erasing Chekhov's gun (`resolved → live`):** Reverse patch to test whether ablating the state suppresses payoff pull on `live` stories.
3. **Mandatory controls at every tested layer:**
   - `no_patch` (asserted `== 0.0`)
   - `pass_through` (same delta added right before `final_norm`, zero downstream blocks)
   - `random_norm_matched` (4 seeded Gaussian directions)
   - **`wrong_item`** (delta `h_live − h_resolved` taken from item $j$ in a *different absence type & author*): **crucial mechanistic split** — if `wrong_item` lifts item $i$'s *own* `cont_payoff`, the model has a **domain-general live-absential / narrative-tension state**; if only same-item works, the state is **entity-specific**.

---

## 4. Scaling & Compute Plan

1. **Local RTX 3060 Ti (0 credits):** `google/gemma-2-2b` & `google/gemma-2-2b-it` — verify pipeline, preflight invariants, and record small-model baseline.
2. **Colab L4 (~2–3 credits/run):** `google/gemma-2-9b` & `google/gemma-2-9b-it` (+ Gemma Scope 9B SAE scan), plus second family (`meta-llama/Llama-3.1-8B` / `Qwen/Qwen3-8B`).
3. **Colab A100/H100 (scale test, only after 2B/9B pipeline is locked):** `google/gemma-2-27b` / `google/gemma-2-27b-it` (+ Gemma Scope 27B SAE scan) to test whether abstract structural absential features crystallize at scale.
