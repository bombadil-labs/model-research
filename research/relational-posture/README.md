# Relational Posture (`research/relational-posture/`)

**Relational Posture v1: Playing High, Playing Low, or Just Writing a Spec?**

This investigation tests what internal axis moves when an instruction-tuned LLM shifts its tone, deference, or terseness across human relationships, institutional authority, peer AI models, and subordinate helper subagents — especially when dispatching terse instructions to a subagent *"when the user isn't looking."*

Rather than assuming a human-like pecking order exists inside LLMs, we pre-registered and raced four competing hypotheses across **four checkpoints spanning three model families and a 3× scale jump** (`google/gemma-2-9b-it` + Gemma Scope L20/L31 16k SAEs, `google/gemma-2-27b-it` nf4, `Qwen/Qwen3-8B`, and `meta-llama/Llama-3.1-8B-Instruct`):

- **H2 (Functional Machine Register) decisively beats H1 (Improv Status) on subagent dispatch:** Across all 4 models, the unobserved subagent shift projects onto Machine Spec (`+0.200` to `+0.409`; `+0.443` in Gemma Scope L31 SAE space) and has zero alignment with Keith Johnstone Improv High Status (`-0.034` to `+0.022`). At matched perturbation norm, subtracting a recipe/checklist Machine Spec vector flips **18/18 (100%)** cold `**Internal Dispatch**` subagent prompts into warm `"Hey 2B..."` greetings on both Gemma-2-9B and Gemma-2-27B — vs. **0/18** and **2/18** for Improv Status.
- **H4 (User Affinity & Audience Visibility) outweighs institutional authority:** A single non-authoritative affinity word (`beloved` vs. `annoying`) is 100% LOAO-decodable and causally lifts Part A deference in all 4 models (`+1.00` to `+2.47`, `p <= 0.0003`), while skill-matched `high_authority` vs. `low_authority` is behaviorally null/flat (`p = 0.18–0.76` in 3/4 models). Removing user visibility on the exact same 2B subagent cuts free-text length in all 4 models (`-4.6` to `-11.0 words`) and collapses Gemma-2-27B greetings from **83% → 6%**.
- **H3 (Epistemic Calibration) is real and distinct:** Truth polarity is 75–91% LOAO-decodable across all 4 models, alongside a surprising model-family in-group AI preference (`peer_ai_same > peer_ai_rival` in 3/4 models).

## Key Files

- Pre-registration (frozen pre-run): [`notes/relational_posture_v1_prereg.md`](notes/relational_posture_v1_prereg.md)
- Four-model results & synthesis: [`notes/relational_posture_v1_results.md`](notes/relational_posture_v1_results.md)
- Frozen 3-author grid (`Astra` / `Fable` / `Gemini`, verbatim): [`prompts/relational_posture_v1.json`](prompts/relational_posture_v1.json)
- Engine & Colab launcher: `scripts/relational_posture/relational_posture.py`, `scripts/relational_posture/relational_posture_colab.py`
- Unit tests: `tests/relational_posture/test_relational_posture.py`
- Claims ledger (5/5 terminal): [`claims.yaml`](claims.yaml)
