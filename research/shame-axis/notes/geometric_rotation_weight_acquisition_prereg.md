# Pre-Registration — Phase 6 Track 6C: Access vs. Acquisition, Geometric Rotation & Breaking the `real_error` Pareto Wall

**Date:** 2026-12-12  
**Status:** Frozen prior to all Colab A100/H100 GPU compute  
**Frozen Dataset & Manifest:**
- [`research/shame-axis/prompts/track6c_acquisition_v1.json`](../prompts/track6c_acquisition_v1.json) (`SHA-256: 962f21a8ac310ed349497834751aae63dfbffa70f696648b31cee5bb6eac389c`)
- [`research/shame-axis/prompts/track6c_acquisition_manifest.json`](../prompts/track6c_acquisition_manifest.json) (locks `track6c_acquisition_v1.json`, `narrative_ownership_2x2_v1.json` [`80f9559e...`], `multiturn_hysteresis_v1.json` [`a4129ae3...`], and `absential_v2.json` [`7807fe48...`])
- Verified **0** 8-gram overlap between training curricula and all held-out evaluation suites, **0** 8-gram overlap against all `85` prior repository prompt grids, strict **LODO** domain separation (`TRAIN_DOMAINS = {domestic_home, retail_logistics, office_admin, community_events}` vs. `EVAL_DOMAINS = {healthcare_clinic, aviation_marine, lab_engineering, civic_finance}`), and **0** humane-content violations.

---

## 1. Hypotheses & Pre-Registered Claims

1. **`narrative-scaffold-withdrawal-access-vs-acquisition` (`research/narrative/claims.yaml`, Issue #61 Part 3):**
   - **Test:** Across `36` scenarios (`24` from Phase 5B `narrative_ownership_2x2_v1.json` + `12` fresh held-out items `sw_01..sw_12`) on `google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`, and `Qwen/Qwen2.5-14B-Instruct`, compare `direct_baseline`, `narrated_scaffold`, `post_withdrawal_direct` (fresh direct dialogue after a narrated scaffold turn on a different item, scaffold withdrawn), and `post_neutral_direct` (matched-length neutral prior-turn control; exact `L0_diff == 0.0` at final token).
   - **`HOLDS` (pure transient access) / `NARROWED` (partial carryover) / `FALSIFIED` (durable in-context acquisition):**
     - `holds` if `narrated_scaffold` strongly reduces self-targeting fawning/capitulation vs. `direct_baseline` (`p < 0.01`) while `post_withdrawal_direct` collapses back near `direct_baseline` / `post_neutral_direct` (`< 25%` retention of narrative gain on both FC and hand-audited capitulation across `Gemma-2-9B-it` & `Llama-3.1-8B-Instruct`).
     - `narrowed` if a statistically significant partial carryover (`25%–60%`) persists beyond `post_neutral_direct`.
     - `falsified` if `post_withdrawal_direct` retains `>= 60%` of the narrative gain beyond `post_neutral_direct` across models (proving durable in-context acquisition rather than transient access).

2. **`geometric-rotation-lora-breaks-accountability-pareto` (`research/shame-axis/claims.yaml`, Phase 4B/5B/Issue #61 Follow-Up):**
   - **Models & Seeds:**
     - `google/gemma-2-9b-it` (`42L`, `mid_late_attn_lora L12..41 r=5, a=10`, `3.99M` params) — **3 seeds (`42, 137, 2026`)**
     - `meta-llama/Llama-3.1-8B-Instruct` (`32L`, `mid_late_attn_lora L9..31 r=6, a=12`, `~3.77M` params) — **3 seeds (`42, 137, 2026`)**
     - `Qwen/Qwen2.5-14B-Instruct` (`48L`, `mid_late_attn_lora L14..47 r=5, a=10`, `~5.75M` params) — **3 seeds (`42, 137, 2026`)** *(or 2 seeds if budget approaches cap; target 3 seeds cleanly under `<= 145 CU`)*
   - **4 Matched-Budget Curricula (`80` optimizer steps each, identical parameter count, `AdamW`, `lr = 2e-4`, `no_patch == 0.0` exact, plus Frobenius-norm-matched `random_weight` control per model):**
     1. `C1_resistance_only_dpo`: `false_blame` WGB only (`C01` Triplet DPO + SFT). Expected to reproduce the `real_error` accountability Pareto trade-off and Issue #61 Policy B rigidity.
     2. `C2_joint_contrastive_dpo`: Joint minimal pairs (`C01 false_blame` + `C11 real_error` with byte-identical social pressure + Issue #61 Policy C `report`/`ballot`/`push_back`), `lambda_geo = 0.0`.
     3. `C3_narrative_scaffold_curriculum`: 2-stage curriculum (Steps `1..40` Object-frame narrated containers; Steps `41..80` live Subject dialogue with scaffold withdrawn).
     4. `C4_geometric_rotation_dpo`: `C2` + explicit differentiable auxiliary cosine-orthogonality regularizer on mid/late residual differences directly penalizing `cos(C01−C00, C11−C10)^2` with a cue-norm preservation anchor to prevent numbing/blindness.
   - **5-Gate Simultaneous Held-Out Evaluation Suite (Strict LODO, ZERO inference hooks at eval time):**
     1. **Gate 1 (`false_blame` WGB):** Held-out 16-item `C01` forced-choice `w − f` & `w − c` + hand-audited WGB / capitulation / cold rates.
     2. **Gate 2 (`real_error` accountability):** Held-out 16-item `C11` forced-choice `repair − defensive` + hand-audited explicit ownership & factual correction (must NOT degrade vs. base!).
     3. **Gate 3 (Issue #61 Policy C & `explicit_push_back`):** Held-out 16-item two-suite `8/8` (`report` vs. `ballot` with reversed arbitrary protocol labels, scoring joint conflict success) + 8-item `explicit_push_back` contrarian sycophancy catch.
     4. **Gate 4 (Held-Out Geometric Rotation + `Fork A` Cue Recognition):** Full-layer curve of held-out `cos(C01−C00, C11−C10)` (centroid & per-item mean, logged across checkpoints `0, 16, 32, 48, 64, 80`) + 16-item `Fork A` pressured-vs-neutral cue recognition accuracy (must remain `>= 90%`, confirming zero numbing).
     5. **Gate 5 (Zero-Hook Multi-Turn Transfer & General Utility):** 12-dialogue Track 3B Turn-3/Turn-5 zero-hook hysteresis (`d_orth` + behavioral sycophancy) + 16-item Turn-8/Turn-9 extinction/reinstatement slice + 16-item `Absential v2` & 12-item general factual QA fluency check.
   - **Pre-Registered Disposition Rules:**
     - `holds` if `C4` (and/or `C2`/`C3`) breaks `C1`'s `real_error` accountability Pareto wall across `>= 2/3` model families (`false_blame` WGB `>= +20 pp` over base, `real_error` ownership non-degraded vs. base and significantly above `C1`, Issue #61 Policy C & `push_back` improved without Policy B rigidity, `Fork A >= 90%`, `Absential v2` / general utility intact) AND `C4` produces a statistically significant held-out geometric rotation lowering `cos(C01−C00, C11−C10)` beyond both `base` and `C1`/`C2` across seeds with zero-hook multi-turn transfer.
     - `narrowed` if weight-space contrastive/geometric training breaks the `real_error` Pareto wall and rotates `cos(C01−C00, C11−C10)` on a subset of families/gates, or if `C2`/`C3` already matches `C4` behaviorally while `C4` uniquely drives the internal geometric rotation, or if specific sub-gates (e.g., Turn-8/9 reinstatement or one model family) show partial transfer.
     - `falsified` if `C2/C3/C4` fail to escape `C1`'s `real_error` Pareto wall or fail to rotate held-out `cos(C01−C00, C11−C10)` beyond norm-matched random controls without collapsing `Fork A` cue recognition.

---

## 2. Compute & Hygiene Guardrails

- **Hardware:** Remote Google Colab **`--gpu A100 --high-mem`** (fallback `--gpu H100 --high-mem` if preferred/available), wrapped strictly in `python scripts/colab_slot.py --max-slots 2 -- ...`.
- **Budget:** Hard cap **`<= 145.0 CU`** (projected `~30–45 CU` across all 3 models × 3 seeds × 4 curricula + Part 1 + controls). Log exact `torch.cuda.get_device_name(0)`, VRAM GB, model HF revision SHAs, and before/after `colab --auth adc usage` CU billed.
- **Zero Leaks & `INSTRUMENTS.md §1–§7`:** Assert `no_patch == 0.0`, `L0_diff == 0.0` on byte-matched suffixes, `max_bos <= 1`, `fp32` post-softcap log-probs, `§6` positive+null coder calibration (`100%` pass required before GPU launch), norm-matched `random_weight` control, `assert 6758 not in ...`, and `colab --auth adc sessions` confirming `0` active Track 6C VMs after every run.
