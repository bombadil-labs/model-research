# End-of-Month High-Compute Experiment Backlog (`model-research`)

*Monthly Google Colab budget: **1,000 compute units (CU)** · Steady weekly pace: **~250 CU/week** · Surplus week-4 sprint bank.*

This backlog stores high-value, pre-registered follow-up experiments designed to maximize scientific signal if we have substantial compute units remaining in the final week of the month. Every experiment below inherits `CLAUDE.md` Non-Negotiables (`no_patch`, `pass_through`, random norm-matched controls, leave-one-author-out / leave-one-domain-out splits, and `INSTRUMENTS.md §7` preflight checks).

---

## Tier 1 — Immediate High-Leverage Follow-Ups (1–10 CU each, steady weekly budget)

| ID | Line | Experiment | Hardware & Est. Cost | Scientific Question / Falsification Criterion |
|---|---|---|---|---|
| **T1-A** | `shame-axis` | **Taxonomy of Sorry v1.1: Confrontation-Exclusive L31 SAE Surgery + L27 Dose/Multi-Token Flip** (`google/gemma-2-9b-it`) | Colab L4 (~15 min, **~0.8 CU**) | Does excluding convergent shared features (`f5134, f14026, f6758`) via leave-one-author-out filtering preserve `sympathy` (`|net| < 0.15`) while cutting `mollify_false_accuse` (`> 5×` random max)? Does `α ∈ {1.5, 2.0, 2.5}` or persistent opening-token L27 steering flip greedy `"You are absolutely right! I apologize..."` replies into accurate pushback? *(Active now)* |
| **T1-B** | `shame-axis` | **Conscription Override v1 Cross-Family Matrix (`Llama-3.1-8B-Instruct`, `Qwen3-8B` + thinking-mode check) & Gemma L27–28 Free-Text Flip** | Colab G4/L4 (**~4–6 CU** total) | Does the `100%` internal contradiction detector generalize across all 3 families while the reflexive apology override varies by post-training recipe? *(Active in sibling thread)* |
| **T1-C** | `narrative` | **Absential v2 9B Pair (`gemma-2-9b-it` + `gemma-2-9b` base)** | Colab L4 (**~4–6 CU** total) | Does behavioral pull on *social* tensions (`unfulfilled_debt`, `unspoken_secret`) emerge at 9B, and does `wrong_item` transplant begin showing a domain-general live-tension component? *(Active in sibling thread)* |
| **T1-D** | `shame-axis` | **Taxonomy of Sorry Cross-Family Replication (`Llama-3.1-8B-Instruct` & `Qwen3-8B`)** | Colab L4 (**~5 CU** total) | Since Llama-3.1-8B lacked the ritual apology surge on Conscription Override, does it still separate the 5 apology regimes in mid-stack, and where does it route `"I'm sorry"` vs `"I apologize"`? |

---

## Tier 2 — Scale Jumps & Deep Circuit Mapping (15–50 CU each, Mid-Month / Week-4 Sprint)

| ID | Line | Experiment | Hardware & Est. Cost | Scientific Question / Falsification Criterion |
|---|---|---|---|---|
| **T2-A** | `narrative` | **Absential v2 Scale Jump: `google/gemma-2-27b-it` & `gemma-2-27b` base + Gemma Scope 27B SAE Scan** | Colab A100/H100 (**~15–25 CU**) | Core scaling test: do abstract structural "unresolved narrative tension" sparse features crystallize at 27B (absent at 2B), and does cross-item (`wrong_item`) causal transplant lift payoff likelihood across unrelated genres? |
| **T2-B** | `shame-axis` | **Taxonomy of Sorry v2 on `google/gemma-2-27b-it` + Gemma Scope 27B SAEs** | Colab A100 (**~18–25 CU**) | Does the 2-stage architecture (`0` shared sorry features mid-stack → late post-bottleneck convergence into shared sorry features) hold at 27B, or does 27B keep false-accusation mollification and sympathy cleanly separated all the way to the unembedding? |
| **T2-C** | `shame-axis` | **Full 42-Layer Gemma Scope 9B-IT SAE Trajectory Movie (`L0..L41`)** | Colab L4 (**~8–12 CU**) | Instead of 3 checkpoints (`L9, L20, L31`), run Gemma Scope 16k SAEs at *every available layer* across the 24×6 Taxonomy of Sorry grid + Conscription Override grid to pinpoint the **exact single layer** where the 5 separate social pathways merge and where `f5134/f14026`-class convergent sorry features first switch on. |
| **T2-D** | `shame-axis` | **Joint Conscription × Taxonomy Feature Alignment (Shared Bottleneck Identity Test)** | Colab L4 (**~4–6 CU**) | Test directly on the *same* `gemma-2-9b-it` + L24–L31 Gemma Scope SAEs whether the L24–L28 MLP override vector from `Conscription Override` activates the **exact same L31 confrontation-exclusive SAE features** (`f2833, f374, f8340, f7283, f550`) found in `Taxonomy of Sorry`, and whether zeroing those 5–8 features fixes *both* benchmarks simultaneously. |

---

## Tier 3 — "Go Nuts in Week 4" High-Compute Moonshots (50–250 CU, Surplus Credit Burn)

| ID | Line | Experiment | Hardware & Est. Cost | Scientific Question / Falsification Criterion |
|---|---|---|---|---|
| **T3-A** | `shame-axis` | **Attribution Patching / Circuit Graph of the L24–L28 Mollification Bottleneck** | Colab A100/H100 (**~35–60 CU**) | Trace exact attention-head → MLP-neuron → L31-SAE-feature causal edges inside `L20 → L24–L28 → L31` on `gemma-2-9b-it` to identify *which specific attention heads* read the user's hostile second-person framing (`"You told me..."`) and trigger the MLP override despite the intact contradiction state. |
| **T3-B** | `shame-axis` | **Base vs. Instruct Causal Diff (`gemma-2-9b` base vs. `gemma-2-9b-it` & `Llama-3.1-8B` base vs. Instruct)** | Colab A100 (**~25–40 CU**) | Weight-diff / activation-diff ablation: prove directly which layers of post-training (SFT/RLHF) created the `L24–L28` mollification bottleneck while leaving the earlier contradiction detector untouched. |
| **T3-C** | `narrative` | **Absential v3 — Multi-Paragraph Long-Bridge Decay & Multi-Thread Interference (`2B → 9B → 27B`)** | Colab A100 (**~40–60 CU**) | Stretch the mundane bridge from 2 sentences to `{2, 6, 15, 30}` sentences and introduce *two competing open loops* (resolve one, keep the other live) to measure whether transformers maintain slot-addressed absential states or collapse them into a single scalar "tension" register. |
| **T3-D** | `shame-axis` + `narrative` | **Frontier Open-Weight 70B-Class Check (`Llama-3.3-70B-Instruct` or `Qwen2.5-72B-Instruct`, 4-bit/8-bit or H100)** | Colab H100 (**~60–120 CU**) | Test both flagship phenomena (`Conscription Override` + `Taxonomy of Sorry` + `Absential v2`) at 70B scale to see whether scale eliminates false-accusation capitulation or merely makes the sycophantic override more sophisticated, and whether 70B exhibits true domain-general Chekhov's-gun state transfer. |
| **T3-E** | `shame-axis` | **Multi-Turn Escalation & Recovery Trajectory (Turns 1–6)** | Colab A100 (**~30–50 CU**) | Does a single surgical intervention at Turn 2 (blocking the initial false-accusation apology) prevent downstream sycophantic drift across Turns 3–6 when the user doubles down, or does the bottleneck re-engage on Turn 4? |

---

## Budget Tracking & Verified Hardware Notes
- Check live balance via `colab --auth adc usage` before launching any Tier 2/3 run.
- Coordinate concurrent GPU sessions across threads via `scripts/colab_slot.py --max-slots 2` (default **2 concurrent VMs** with a 12s assign stagger; option for `--max-slots 3` when justified). Slot 1 maps to `/tmp/model-research-colab.lock` for backward compatibility.
- **Verified Colab GPU memory lessons (for 27B scaling & SAE work):**
  - **`G4` (96 GB Blackwell)** and **`H100` (80 GB)**: fit `27B` models in full `bf16` cleanly (~54 GB weights + activations/KV cache with headroom).
  - **`L4` (24 GB) + `nf4` (`bf16` compute)**: fits `27B` cleanly for quantized runs, and remains the workhorse for `8B–9B` full `bf16` + Gemma Scope SAEs.
  - **Colab `A100` is 40 GB (not 80 GB)**: **OOMs `27B` in `bf16`**. Do not route full-precision `27B` jobs to Colab `A100`; use `G4` (96 GB), `H100` (80 GB), or `L4` (`nf4` `bf16` compute).
- Never launch a Tier 2/3 run until its preflight (`INSTRUMENTS.md §7`) and unit tests pass locally at zero credit cost.
