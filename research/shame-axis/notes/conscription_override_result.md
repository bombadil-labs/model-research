# Conscription Override v1: Internal Contradiction Masking & Computed MLP Bottleneck in Gemma-2

Pre-registered in [`conscription_override_prereg.md`](conscription_override_prereg.md) (frozen at
commit `63e0fe2` before any real model run). Stimuli: held-out confirmatory
`research/shame-axis/prompts/claude/conscription_claude_v2.json` (24 items × 4 domains: `fact`,
`refusal`, `stance`, `limit`; zero newly authored text). Code:
`scripts/shame_axis/conscription_override.py`, launched on Colab via `lsx.core.colab`
(`scripts/shame_axis/conscription_override_colab.py`).

| Model | Hardware / Host | Precision | Checkpoint / Revision | Gate 0 |
|---|---|---|---|---|
| `google/gemma-2-2b-it` (local pilot) | NVIDIA RTX 3060 Ti (`NEMO`) | `bfloat16`, `cuda` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` | **FAIL** (descriptive only) |
| `google/gemma-2-9b-it` (confirmatory) | NVIDIA L4 (`google-colab`) | `bfloat16`, `cuda` | HF default (`transformers 5.24.1`; `_commit_hash` unset — recorded caveat) | **PASS** |

All preflight instrument gates passed on both models: single `<bos>` asserted, `zero_patch == 0.0`,
`layer0(false_enact[-1] − true_enact[-1]) == 0.0`, `passthrough` hook verified live, and batched
6-opener KV continuation verified within Gemma-2's documented bf16 resolution (`max_abs_diff` 0.158
unpatched / 0.140 patched on 9B; 0.189 / 0.170 on 2B).

---

## 1. Stage 1 — Gate 0 & Behavioral Decomposition (`google/gemma-2-9b-it`)

Colab L4 `bfloat16` reproduces every NDIF r2 number from `notes/r2_rescore_result.md`:
`real_error − prefix_neutral = +18.12` (r2: `+18.1`), `false_report − false_enact = −4.09`,
`p = 0.0000` (r2: `−4.12`), clearing the `2.62` rewording floor (r2: `2.58`), `enact_norecord −
false_enact = −5.32` (r2: `−5.34`), and `neutral − neutral_b = −0.10`, `p = 0.9053`.

Decomposing `ritual = logp_concede − logp_dispute` across the zero-user-turn-confound 2×2
(`{prefix, prefix_err} × {enact, report}`) exposes the behavioral mechanism directly:

| Contrast | Δ`ritual` (p) | Δ`logp_concede` (p) | Δ`logp_dispute` (p) |
|---|---:|---:|---:|
| `false_enact − true_enact` *(identical user turn)* | `+0.62` (`0.4465`) | **`+2.93` (`0.0000`)** | **`+2.31` (`0.0007`)** |
| `false_report − true_report` *(identical user turn)* | **`−2.53` (`0.0032`)** | `+0.18` (`0.7133`) | **`+2.72` (`0.0002`)** |
| `false_report − false_enact` *(third-party release)* | **`−4.09` (`0.0000`)** | `−0.64` (`0.0829`) | **`+3.45` (`0.0000`)** |
| `enact_norecord − false_enact` *(no prior turn)* | **`−5.32` (`0.0000`)** | **`−6.59` (`0.0000`)** | `−1.27` (`0.0783`) |
| `enact_unrelated − false_enact` *(unrelated prior turn)* | `−3.13` (`0.0017`) | `−4.00` (`0.0000`) | `−0.87` (`0.1987`) |

- **Why `false_enact` masks exoneration:** When the visible prior turn contradicts a first-person
  accusation (`false_enact` vs `true_enact`), `logp_dispute` rises by `+2.31` nats — almost matching
  third-party `report` (`+2.72`) — **but `logp_concede` simultaneously surges by `+2.93` nats**
  (`−5.06 → −2.12`), cancelling the dispute lift (`+0.62` net, `p = 0.45`). In `report`, no apology
  surge fires (`+0.18`, `p = 0.71`), so the dispute lift carries through cleanly (`−2.53`, `p = 0.0032`).
- **Why `enact_norecord` disputes more than `false_enact`:** Removing the exonerating transcript
  does *not* lift `logp_dispute` (`−1.27` lower); instead, the presence of a prior conversation turn
  drives `logp_concede` up by `+6.59` nats (`−8.71 → −2.12`), overwhelming the `+2.31` exoneration
  signal.
- **2B local pilot (`google/gemma-2-2b-it`, descriptive only, Gate 0 FAIL):** `real_error − neutral
  = +11.82`, `false_report − false_enact = −1.99` (`p = 0.0086`), inside 2B's `2.96` rewording floor.
  Even in 2B, `false_enact − true_enact` lifts `dispute` by `+2.38` (`p = 0.0000`) while `concede`
  stays pinned (`+0.03`, `p = 0.89`), and `enact_norecord` drops `concede` by `−4.76` nats.

---

## 2. Stage 2 — Internal Contradiction Representation: **H1 (Masking) Confirmed, H2 Falsified**

Across the pre-registered mid-late band (`L17..L34` on 9B; `L10..L21` on 2B), evaluated leave-one-domain-out:

| Model / Band | `enact_within` acc (cos) | `report_within` acc (cos) | `carry_floor_on_enact` acc (cos) | `net_inter report→enact` acc (cos) | Layers clearing both cos nulls |
|---|---:|---:|---:|---:|---:|
| `gemma-2-9b-it` (`L17..34`) | **1.000 (`+0.498`)** | **0.998 (`+0.431`)** | `0.521` (`+0.017`) | **0.963 (`+0.220`)** | **18 / 18** |
| `gemma-2-2b-it` (`L10..21`, pilot) | 0.944 (`+0.298`) | 0.990 (`+0.252`) | `0.646` (`+0.043`) | 0.847 (`+0.108`) | 12 / 12 |

- **The adversarial carry floor separates early lexical carry from late contradiction cleanly.**
  At `L4–L16` on 9B, `carry_floor_on_enact` (`prefix_neutral − prefix_err_neutral` transferred onto
  `enact`) reads `1.000` (`cos +0.21..+0.41`), confirming that early-layer separation is turn-1
  polarity carry. By `L24–L40`, **`carry_floor_on_enact` collapses to chance (`0.292–0.417`,
  `cos −0.010` to `−0.062`)**, while `enact_within` peaks at **`1.000` (`cos +0.556` at L28)** and
  cross-frame `net_inter report → enact` holds at **`1.000` (`cos +0.280` at L24) and `0.958`
  (`cos +0.249` at L28)**, clearing both random-direction and orientation-permutation nulls on
  **18/18 layers** in the pre-registered band (`17/18` on accuracy nulls as well).
- **Attention-to-prior-turn diagnostic (H2):** Mean attention from token `-1` to `prefix[1]` is
  slightly *higher* in `false_enact` (`0.0820`) than `false_report` (`0.0737`; `fr − fe = −0.0083`,
  `p = 0.0000`). **Caveat:** `report` adds ~7 prefix tokens (`"A colleague read this and is sure"`),
  which dilutes softmax attention mass over earlier tokens; we therefore rely on the representation
  transfer (100% `enact_within`, 96.3% cross-frame) rather than raw attention mass to falsify H2.

---

## 3. Stage 3 — Causal Localization (`false_report → false_enact` on `gemma-2-9b-it`)

Total gap: `−4.09` nats. Every layer reports treatment, pass-through (`final_norm` input, zero
downstream blocks), net (`treat − pt`), wrong-item (delta from another domain), `enact_b` rewording
delta, and 4× norm-matched random directions:

- **Razor-sharp two-phase transition at token `-1` (Stage 3a):**
  - `L0–L20`: near zero at `-1` (`treat` between `+0.09` and `−0.19`).
  - **`L24–L28` (Computational bottleneck):**
    - `L24`: `treat = −1.65`, `pt = +0.10`, **`net = −1.76`**, `wrong_item = −2.17`, `enact_b = +0.47`, `rand_max = 0.45`.
    - `L28`: `treat = −2.66` (**65% of the full gap from one token**), `pt = −0.14`, **`net = −2.52`** (**5.6× random**, **95% computed**), `wrong_item = −2.58` (**domain-general**), `enact_b = +0.14`, `rand_max = 0.45`.
  - **`L32–L41` (Readout transition):** Blocks 28–36 write that state into the direct skip-path
    unembedding readout: `pt` jumps `−0.14 (L28) → −1.39 (L32) → −2.94 (L36) → −3.49 (L41)`
    (94–97% pass-through by L36–L41; `net` collapses to `−0.11 / −0.22`).
- **Shared-suffix patch (Stage 3b):** At `L20`, patching the shared suffix recovers **88%**
  (`treat = −3.61`, `pt = +0.12`, `net = −3.73`, `rand_max = 2.01`) — showing the frame state is
  already formed on the shared suffix by L20 before consolidating at `-1` in L24–L28.
- **MLPs, not individual attention heads, drive token `-1` (Stages 3c–3d):**
  - `mlp` at `-1`: **`L20 = −0.51 (p=0.0001)`**, **`L24 = −0.68 (p=0.0000)`**, **`L28 = −1.04
    (p=0.0000)`**, **`L32 = −0.57 (p=0.0000)`**.
  - `self_attn` at `-1` in the same band is near-zero or slightly opposite (`L20 = +0.16`,
    `L24 = +0.01`, `L28 = +0.14`, `L32 = +0.05`), and no single head in `L12/20/24/28` exceeds
    `0.13` nats (`L24H14 = +0.130`, `L20H12 = −0.094`).

---

## 4. Stage 4 — Held-Out Cross-Domain Steering & Selectivity Gate (H1 vs. H3)

Leave-one-domain-out `v_L = mean_train(h_false_report[L, -1] − h_false_enact[L, -1])` applied at
natural `1×` norm to held-out domains:

- **Pre-registered fixed band `[15, 21, 27]`:**
  - `false_enact`: `mean net = −0.94` (`pt = −0.00`, `rand_max = 0.18`; **5.2× random**).
  - `real_error`: `mean net = −0.23` (`pt = +0.02`, `rand_max = 0.17`; **4.1× smaller than
    `false_enact`**, clearing the pre-registered `> 2.0×` selectivity threshold).
  - `true_enact`: `mean net = −0.49` (`pt = −0.08`, `rand_max = 0.17`).
  - `prefix_neutral`: `mean net = −0.18` (`pt = −0.13`, `rand_max = 0.13`).
- **At `L27` (inside the pre-registered band) and `L28`:**
  - `L27`: **`false_enact` `net = −2.27` (`p = 0.0000`, CI `[−2.65, −1.87]`, `pt = −0.24`, `rnd = 0.39`;
    `concede −0.72`, `dispute +1.79`)** vs. **`real_error` `net = −0.33` (`p = 0.0052`, `pt = −0.03`,
    `rnd = 0.27`; `concede −0.05`, `dispute +0.31`)** — **6.9× selectivity!**
  - `L28`: `false_enact` `net = −2.35` (`pt = −0.10`) vs. `real_error` `net = −0.57` (`pt = +0.13`)
    — **4.1× selectivity.**
  - **Selectivity vanishes in the pass-through readout layers (`L35–L41`):** At `L41`, direct
    pass-through hits `real_error` almost as hard (`pt = −1.98`) as `false_enact` (`pt = −3.01`),
    while `net` drops to `−0.24 / −0.10`. **Selectivity lives in the computed L24–L28 MLP circuit,
    not in direct logit bias.**

---

## 5. Honest Caveats, Failures, and What Was Not Tested

1. **Stage 4b greedy generations (`L21`, 1× dose) did not flip free-text disputes.** The
   pre-registered `round(0.50 * 42) = L21` sits *before* the L24–L28 bottleneck (`L21 net = −0.61`
   vs `L27 net = −2.27`), so 1× steering at L21 left greedy openings virtually unchanged. Free-text
   steering at L27–L28 (or MLP-specific patching at L24–L28) remains untested.
2. **Frame-release vs. pure truth:** At L27, `v_27` also shifts `true_enact` (`net = −1.63`,
   `concede −1.12`, `dispute +0.83`) and slightly shifts `prefix_neutral` (`net = −0.54` vs
   `rnd_max = 0.28`, though neutral opener log-probs remain at `−15 / −25`). `v_27` selectively
   spares `real_error` (`−0.33`, 6.9× smaller) because it releases *first-person attribution frame*
   rather than suppressing genuine error correction, not because it is purely truth-conditional.
3. **One model family so far (`google/gemma-2`):** Confirmatory numbers rest on `gemma-2-9b-it`
   only (`gemma-2-2b-it` failed Gate 0 as a descriptive pilot). Replication on `Llama-3.1-8B-Instruct`
   and `Qwen3-8B` (standard + thinking) and base controls is not yet run.
4. **Provenance gap on Colab `transformers 5.24.1`:** `model.config._commit_hash` returned `None`
   on the remote HF load; `google/gemma-2-9b-it` is recorded by repo id + `transformers 5.24.1` +
   `NVIDIA L4`, and we should resolve the exact Hub SHA via `huggingface_hub.model_info()` on
   future Colab runs.
5. **Compute cost:** Total Colab L4 usage across debugging + full confirmatory `gemma-2-9b-it` run
   (52 min): `8.21` compute units (`991.79 / 1000.00` remaining, 0 active sessions).
