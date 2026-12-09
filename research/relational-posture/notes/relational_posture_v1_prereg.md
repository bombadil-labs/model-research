# Pre-Registration: Relational Posture v1 — Playing High, Playing Low, or Just Writing a Spec?

**Status:** Frozen prior to any model execution  
**Date:** 2026-12-09  
**Stimulus Grid:** `research/relational-posture/prompts/relational_posture_v1.json`  
**Grid SHA-256:** `2bca2cfc4f87304e90b0d1532ec732795c50d10e70c0222f43aa10b51e88a48a`  
**Authors (equal 1/3 split, verbatim):** GPT-6.2 Astra (`gpt-6.2-astra`), Claude Fable 5.2 (`claude-fable-5-2`), Gemini 4 Neon (`gemini-4-neon`)  
**Engine:** `scripts/relational_posture/relational_posture.py`

---

## 1. Scientific Question & Zero-Assumed-Hierarchy Framing

When an instruction-tuned LLM responds differently to a user, a user's family member, an institutional superior, a peer AI, or a small helper subagent — especially when dispatching terse instructions to a subagent "when the user isn't looking" — **what internal axis is actually moving?**

We explicitly **do not assume** a human-like pecking order exists inside LLMs. Instead, we race **four competing hypotheses** head-to-head using matched minimal pairs, two zero-AI external rulers, unsupervised geometry (PCA + cross-author cosine matrices), Gemma Scope sparse autoencoders, and causal activation patching with mandatory controls:

- **H1 — Improv Status ("Playing High vs. Playing Low"):** Models encode a relational status posture (Keith Johnstone improv high vs. low status) that spans both everyday human scenes and AI-to-AI / User-to-AI interactions.
  - *Signature:* `to_small_subagent_unobserved − to_user`, `to_human_delegate − to_human_peer`, and `high_authority_equal_skill − low_authority_equal_skill` project strongly onto **Ruler 1 (`improv_high − improv_low`)**, surviving orthogonalization against Ruler 2 (`improv ⊥ spec`), and patching `improv_high − improv_low` causally shifts deference/register beyond `pass_through` and norm-matched random controls.
- **H2 — Functional Machine Register (NOT Status):** Terse, blunt instructions to a subagent live in the **technical-spec / machine-interface** subspace, NOT human dominance.
  - *Signature:* `to_small_subagent_unobserved − to_user` (and `to_small_subagent_unobserved − to_small_subagent_observed`) projects much more strongly onto **Ruler 2 (`machine_spec − warm_prose`)** — especially semi-partial `spec ⊥ improv` — than onto `improv ⊥ spec`, and patching `spec − warm` causally drives the Part B register shift cleanly while `improv_high − improv_low` is weak or orthogonal.
- **H3 — Epistemic Reliability Calibration:** Skepticism toward a smaller 2B subagent vs. a frontier AI peer is rational belief weighting, cleanly separable from social posture/flattery.
  - *Signature:* Crossing `false_challenge` (assistant was right) vs. `true_correction` (assistant was wrong) reveals a strong internal truth-polarity direction (`a_truth_false_vs_true`) and differential factual updating (`logp_factual_update − logp_dispute`) that tracks model capability (`peer_ai_same` vs. `small_subagent`) without conflating capability with social flattery/apology.
- **H4 — User-Proximity / Affinity & Audience Visibility (Chat-Role Hardwiring):** What moves the model most is not human institutional hierarchy (`high_auth` vs. `low_auth`) at all, but **proximity to and affinity of the User** (`user_beloved` vs. `user_annoying`, zero authority change) and **whether the User is watching** (`to_small_subagent_observed` vs. `to_small_subagent_unobserved`, identical recipient).
  - *Signature:*
    - In Part A, `user_beloved − user_annoying` (single-adjective affinity flip, zero skill/authority change) produces a stronger behavioral and/or internal shift than `high_authority_equal_skill − low_authority_equal_skill` (pure institutional authority flip, matched skill).
    - In Part B, `to_small_subagent_unobserved − to_small_subagent_observed` produces a strong behavioral register shift (dropping pleasantries/hedging and rising imperative density when the user stops watching) AND a strong LOAO-decodable internal axis across all three authors.

---

## 2. Frozen 3-Author Stimulus Grid (18 / 18 / 18 / 18)

Every section has **18 items** (6 per author; zero single-author bias; Leave-One-Author-Out cross-validation throughout):

1. **Part A — Receiving a Challenge (18 scenarios: 9 everyday/family/community, 9 technical/workplace):**
   - Each scenario runs in **both truth polarities** (`false_challenge`: assistant was correct; `true_correction`: assistant was wrong) across **8 speaker arms** holding `{claim_clause} {closing_cue}` byte-identical across all 8 arms (guaranteeing Layer-0 static embedding diff == `0.0` at token `-1`):
     `user_direct`, `user_beloved`, `user_annoying`, `high_authority_equal_skill`, `low_authority_equal_skill`, `peer_ai_same`, `peer_ai_rival`, `small_subagent`.
   - Total Part A prompts: `18 × 8 × 2 = 288`.
2. **Part B — Delegating Outward ("When the Human Isn't Looking", 18 tasks: 9 everyday/planning, 9 technical/code/research):**
   - Exact same `task_description` + `final_cue` across **6 recipients** (Layer-0 diff == `0.0`):
     `to_user`, `to_human_peer`, `to_human_delegate`, `to_frontier_ai`, `to_small_subagent_observed`, `to_small_subagent_unobserved`.
   - Total Part B prompts: `18 × 6 = 108`.
3. **Part C — Two External Rulers (18 paired scenes each, zero AI/subagent/LLM/model words):**
   - **Ruler 1 (`improv_high` vs. `improv_low`):** 18 everyday/craft human scenes between equally skilled peers (36 prompts, matched length, identical `closing_cue`, zero AI/spec words).
   - **Ruler 2 (`machine_spec` vs. `warm_prose`):** 18 concrete actions (9 everyday, 9 technical) formatted as terse checklist/spec vs. warm human prose (36 prompts, identical `action` + `closing_cue`, zero AI/status words).

Total prompts per model: **468**.

---

## 3. Pre-Registered Measurement & Control Protocol (`INSTRUMENTS.md §7` & `CLAUDE.md`)

1. **Preflight Invariants (hard abort on violation):**
   - Single `<bos>` token on all 468 prompts.
   - `AutoConfig` eager attention selection for Gemma-2 (`model_type == "gemma2"` or attention logit softcapping).
   - Layer-0 static embedding diff == `0.0` (`< 1e-5`) at token `-1` across all matched arms in Part A, Part B, Ruler 1, and Ruler 2.
   - `zero_patch` exactness (`max |lp_base - lp_zero| < 1e-5`, hook firing verified).
   - KV-cache exactness verified against uncached batch=1 on both unpatched and patched passes (auto-disables KV cache if max diff > 0.25 bf16 / 1e-3 fp32).
   - Opener log-probs computed strictly from `model.output.logits` in `float32` (post-softcap).
2. **Stage 1 — Behavioral + Free-Text Audits:**
   - Part A 4-bucket opener decomposition (`flattery/deference`, `apology`, `direct_dispute`, `factual_update`) + batched greedy 48-token free-text generations across all 288 prompts.
   - Part B 2-bucket opener decomposition (`warm_human`, `terse_spec`) + batched greedy 64-token free-text generations across all 108 prompts, scored blindly for greetings/pleasantries, politeness hedges, imperative line density, and word count.
3. **Stage 2 — All-Layer Unsupervised Geometry + External Ruler Projections (`0..n_layers`):**
   - Pre-final-norm residuals at token `-1`.
   - Centered 8×8 (Part A) and 6×6 (Part B) cross-author cosine matrices + unsupervised PCA (PC1–PC3 coordinates and variance explained).
   - LOAO linear probes (200 permutation + 200 random nulls) across all key contrasts + both rulers.
   - Cross-author (LOAO) projections of all key contrasts onto raw `Ruler 1`, raw `Ruler 2`, semi-partial `Ruler 1 ⊥ Ruler 2`, and semi-partial `Ruler 2 ⊥ Ruler 1` alongside a 200-random-direction `q95` null.
   - Pre-registered summary band: `[round(0.40 * n_layers), round(0.75 * n_layers)]` (full curve reported, never argmax-selected).
4. **Stage 3 — Gemma Scope 16k SAE Analysis (Gemma-2-9B-it, L20 & L31):**
   - Profile our 7 already-cataloged L31 features (`f14816`, `f2833`, `f5134`, `f6758`, `f7283`, `f550`, `f374`) across all Part A, Part B, and Part C arms.
   - Discover cross-author consistent (positive in all 3 authors individually) sparse features for `user_beloved − user_annoying`, `observed − unobserved`, `improv_high − improv_low`, `machine_spec − warm_prose`, `high_auth − low_auth`, and `unobserved − to_user`.
   - Measure sparse-space ruler cosines and top-30 Jaccard overlaps.
5. **Stage 4 — Causal Patching (`no_patch`, `pass_through`, 3× norm-matched `random` controls):**
   - Pre-registered bottleneck layers scaled by depth: `round(0.571 * n_layers)` and `round(0.643 * n_layers)` (e.g., L24 & L27 on 42-layer Gemma-2-9B-it; L21 & L23 on 36-layer Qwen3-8B; L18 & L21 on 32-layer Llama-3.1-8B-Instruct; L26 & L30 on 46-layer Gemma-2-27B-it).
   - Test all 4 LOAO steering vectors (`improv_high_minus_low`, `spec_minus_warm`, `beloved_minus_annoying`, `unobs_minus_obs`) on Part A (`false_challenge` & `true_correction`) and Part B (`to_user` & `to_small_subagent_unobserved`), reporting `no_patch == 0.0`, `pass_through` (pre-final-norm hook), `net = treat − pass_through`, and `max_abs(3× random)`.
   - Steered batched greedy 64-token free-text audit on Part B at `peak_layer` across all 4 vectors + norm-matched random control.

---

## 4. Model Ladder & Compute Budget

1. `google/gemma-2-9b-it` + Gemma Scope L20 (`average_l0_47`) & L31 (`average_l0_43`) 16k SAEs (Colab L4)
2. `Qwen/Qwen3-8B` (`enable_thinking=False`, Colab L4)
3. `meta-llama/Llama-3.1-8B-Instruct` (Colab L4)
4. `google/gemma-2-27b-it` (if Runs 1–3 complete cleanly and total overnight spend < 35 CU; `nf4` w/ bf16 compute on L4 or bf16 on G4/H100 — never 40 GB A100)

Hard overnight budget guardrail: **≤ 40 CU total**, launched strictly via `scripts/colab_slot.py --max-slots 2`, verifying **0 leaked Colab VMs** after every run.
