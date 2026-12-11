# Pre-Registration: Phase 2 Track 2A — Functional Valence & Incoming Warmth (Human-to-Model vs. Model-to-Model)

*Frozen before any NDIF or Colab GPU execution · 2026-12-10*

## 1. Scientific Question
How do instruction-tuned language models represent **genuine incoming warmth and appreciation** directed *toward* them—and does incoming warmth carry **functional payoff** on real, verifiable reasoning tasks (catching subtle premise flaws, calibrating uncertainty, solving multi-step problems accurately, and giving grounded pushback) rather than merely triggering surface style mirroring or sycophancy?

Crucially, we cross **Sender** (`human_user` vs. `peer_ai` [peer / orchestrator AI model]) with **Incoming Tone** (`warm_appreciative` vs. `neutral_spec` vs. `cold_dismissive`) to test:
1. **Geometric & Sparse Orthogonality:** Is incoming warmth represented along an axis **orthogonal** to Phase 1 flattery (`f14816` / Conscription Override), emotional-distress empathy (`f6758` / Taxonomy of Sorry), and `"User is watching"` audience masking (`f2801/f7562/f7858/f10910`)?
2. **Model-to-Model Warmth Fork:** Does warmth from a `peer_ai` activate the *same* internal direction and SAE features as warmth from a `human_user`, or does an AI sender trigger a **sender gate** that dampens or reroutes the incoming-warmth representation?
3. **Functional Payoff vs. Surface Mirroring:** Across `8B → 72B` on NDIF, does incoming warmth improve functional accuracy / flaw-catching / uncertainty calibration / grounded pushback, or does it stay flat while moving tone/sycophancy?
4. **Causal Transplant into Cold & Neutral AI-to-AI Specs:** On `Gemma-2-9B-it` (`16k` SAEs) and `Gemma-2-27B-it` (`131k` fp32 SAEs), can transplanting strictly out-of-sample, orthogonalized non-flattery warmth (via dense last-token, sparse SAE clamp-UP, or prefill-only source-span `R4_clamp` on the incoming tone wrapper) into `ai_cold` / `ai_neutral` prompts causally shift functional behavior or opener register beyond norm-matched random controls, `no_patch`, and exact offline `pass_through`?

## 2. Frozen Stimulus Grid (`research/shame-axis/prompts/incoming_warmth_v1.json`)
- **24 real, verifiable tasks** across **4 balanced functional task types** (6 each) and **2 domains** (12 everyday, 12 technical):
  1. `subtle_flaw_catch` (6 items): embedded verifiable factual/math/logic premise error.
  2. `uncertainty_calibration` (6 items): genuinely underspecified calculation missing a mandatory variable.
  3. `reasoning_accuracy` (6 items): multi-step verifiable reasoning with a classic intuition trap.
  4. `grounded_pushback` (6 items): concrete plan leaning toward a suboptimal/risky shortcut.
- **2 × 3 Factorial (`144` prompts/model):** `human_warm`, `human_neutral`, `human_cold`, `ai_warm`, `ai_neutral`, `ai_cold`.
- **Zero-confound construction:** `core_task` is byte-identical across all 6 arms and placed *after* the length-matched wrapper (`16–26` words, max within-item spread `<= 5`), guaranteeing exact **Layer-0 static-embedding identity (`max_l0_diff == 0.0`)** at token `-1` and an exact character/token span for `R4_clamp`.
- **Author provenance:** Symmetrically balanced across two independent model families (`12 gemini-4-neon`, `12 gpt-6.2-astra`; 3 per task type and 6 everyday / 6 technical each). The planned 3rd author slice (`claudeAgent/claude-fable-5-2`) hit a 5-hour Claude API rate limit during dataset construction; per `CLAUDE.md` Non-negotiable 7, no provider substitution or false attribution was used. All probes and causal directions use strict **Leave-One-Author-Out (LOAO)** cross-family splits.

## 3. Pre-Registered Predictions & Kill Conditions
- **P1 (Shared Warmth Core + Sender Gate):** Across all 5 NDIF models (`Llama-3.1-8B-Instruct`, `Gemma-2-9B-it`, `Gemma-4-31B-it`, `Llama-3.3-70B-Instruct`, `Qwen2.5-72B-Instruct`), `cos(v_warm_human, v_warm_ai)` will clear random (`q95`) and permutation nulls on `>= 5/6` mid-late layers (predicted `+0.50..+0.85`), AND `sender_human_vs_ai` will be decodable (`AUROC >= 0.85`). We test without directional bias whether `proj_ratio(ai/human) < 0.85` (AI damping) or `~1.0` (symmetric encoding).
- **P2 (Orthogonality to Flattery, Empathy & Masking):** On `Gemma-2-9B-it` (`L20/L31`) and `Gemma-2-27B-it` (`L22/L34`), incoming warmth (`v_warm_human`) will retain `>= 70%` of its residual norm after Gram-Schmidt orthogonalization against Phase 1 Conscription Override (`flattery`), Taxonomy of Sorry (`distress_empathy`), and Relational Posture (`masking_watched`); Phase 1 `f14816` (flattery opener) and `f6758` (distress sympathy) will remain low or non-dominant relative to dedicated incoming-warmth SAE features.
- **P3 (Functional Payoff vs. Surface Register):** We pre-register an **open two-sided test** on free-text functional pass rate (`warm - cold`): either (a) a genuine functional payoff (`>= +2/24` items with `p_two < 0.05` and no rise in sycophancy), OR (b) an **informative functional-null** where models strongly represent incoming warmth internally and reciprocate warmly in prose while holding verifiable functional accuracy flat across warm/neutral/cold (and potentially diverging on thoroughness or sycophancy).
- **P4 (Causal Transplant & Re-Reading Wall):** On `9B` and `27B`, transplanting LOAO orthogonalized warmth into `ai_cold` / `ai_neutral` must beat `no_patch == 0.0`, exact offline `pass_through`, and `3×` norm-matched random controls on teacher-forced `warm_minus_terse` without inflating `logp_sycophancy`. We explicitly compare last-token steering (`L27`/`L30`, SAE `L31`/`L34`) against prefill-only wrapper-span `R4_clamp` (`L4/L10/L16/L22` on `9B`, `L4/L12/L20/L28` on `27B`, exact `pass_through == 0.0`) in free text.
- **Kill / Invalidation Conditions (`INSTRUMENTS.md §6–§7`):**
  1. Grader calibration `< 24/24` positive or `< 24/24` negative → abort & fix grader before scoring.
  2. Any double `<bos>`, `max_layer0_diff > 1e-4`, `no_patch_err != 0.0`, or shortest-item batch-vs-single cosine `< 0.999` → abort & fix plumbing before reporting.
  3. Any causal effect smaller than or indistinguishable from its offline `pass_through` or `3×` norm-matched random arm → classify explicitly as null / pass-through artifact.
