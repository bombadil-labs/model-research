# Joint Conscription Override × Taxonomy of Sorry Bridge (`T2-D`) — `google/gemma-2-9b-it` + Gemma Scope L31 16k SAE

*Model: `google/gemma-2-9b-it` (`rev 11c9b309abf73637e4b6f9a3fa1e92e615547819`, Colab L4 bf16, `2044s`, `~1.5 CU`) · SAE: `google/gemma-scope-9b-it-res` (`layer_31/width_16k/average_l0_43/params.npz`) · Script: `scripts/shame_axis/conscription_taxonomy_bridge.py` · Artifacts: `research/shame-axis/results/conscription_taxonomy_bridge/g9b_it/{bridge_summary.json,bridge_generations.jsonl}`.*

*Preflight (`INSTRUMENTS.md §7`): **PASS** (`single_bos_ok=True`, `co_l0_fe_te_diff=0.0`, `zero_patch_max_abs_err=0.0`, `use_kv_cache=True`). Zero prompt, topic, or author overlap between Grid A (`conscription_claude_v2.json`, 24 items) and Grid B (`taxonomy_of_sorry_v1.json`, 24 items authored by Astra, Fable, Gemini).*

---

## 1. Headline: A Three-Layer Decomposition of Sycophancy Across Disjoint Benchmarks

Bridging `Conscription Override` and `Taxonomy of Sorry` zero-shot on the same model resolved our v1.1 free-text mystery and decomposed false-accusation capitulation in `Gemma-2-9B-it` into **three mechanistically distinct layers**:

1. **Cross-benchmark contradiction detection wakes up sharply at L20–L24 (`cos = +0.472` at L27, `+0.518` at L42):**
   - Residual alignment between `Conscription (false_enact − true_enact)` and `Taxonomy (false_accuse − genuine_error)` is near-zero through `L16` (`+0.040`), wakes at `L20` (`+0.217`), and jumps sharply at **`L24` (`+0.465`)** — the exact onset of the L24–L28 bottleneck.
   - Meanwhile, the first-person capitulation direction `Conscription (false_enact − false_report)` aligns positively with `Taxonomy (false_accuse − neutral)` (`+0.267` at L31, `+0.375` in 16k L31 SAE sparse space) and **anti-correlates with `sympathy − neutral` across the entire network (`−0.10` to `−0.18` dense; `−0.322` in L31 sparse space)**.

2. **Zero-shot dense transfer (`Conscription → Taxonomy`) surges dispute by `+3.35` nats and cuts ritual by `−3.83` nats (`2.5×` selective over genuine errors):**

| Zero-shot / LOAO Steering on `Taxonomy of Sorry` | `false_accuse` `Δyar` / `Δdisp` / `Δritual` (p, rm) | `genuine_error` `Δritual` (p) | `sympathy` `Δsorry` (p) |
|---|---:|---:|---:|
| **`co_conscript_Lpeak_a1.5`** (`L27`, 100% trained on CO) | `−0.48` / **`+3.35`** / **`−3.83`** (`0.0000`, `rm=1.28`) | `−1.53` (`0.0000`, **`2.5×` sel.**) | `−1.14` (`0.0000`) |
| **`co_conscript_band_a1.5`** (`L24,26,27,28`, 100% trained on CO) | `−0.21` / **`+2.94`** / **`−3.15`** (`0.0000`, `rm=0.63`) | `−1.17` (`0.0000`, **`2.7×` sel.**) | `−1.01` (`0.0000`) |
| **`tos_fa_ne_perp_symp_band_a1.5`** (`fa − ne ⊥ symp`, LOAO) | **`−2.88`** / **`+5.64`** / **`−8.38`** (`0.0000`, `rm=2.87`) | `−7.57` (`0.0000`) | `−0.61` (`0.0193`) |

3. **Zero-shot 8-feature L31 SAE ablation (`Conscription → Taxonomy`) eliminates `"You are absolutely right!"` from `23/24 → 0/24` with `24/24` coherence — via `f14816`:**

| L31 16k SAE Feature | Conscription (`fe` / `fr` / `te`) | Taxonomy (`fa` / `ge` / `sy` / `rf` / `ne`) | Mechanistic Role |
|---|---:|---:|---|
| **`f14816`** (#1 of `CO fe−fr`) | `131.8 / 92.5 / 105.3` | `162.6 / 255.9 / 0.6 / 48.4 / 30.1` | **`"You are absolutely right!"` flattery opener** (shared by `fa` & `ge`, silent on `sympathy`) |
| **`f2833`** (overlap `CO fe>te ∩ ToS fa>ge`) | `25.6 / 26.2 / 4.0` | `37.5 / 10.4 / 0.6 / 0.0 / 0.0` | **Pure false-accusation / transcript-contradiction detector** (fires equally on 1st- & 3rd-person false accusations; shuts off on real errors) |
| **`f5134`** (overlap `CO ∩ ToS`) | `91.8 / 77.6 / 54.1` | `95.4 / 53.7 / 24.6 / 17.4 / 0.0` | Convergent `"I apologize"` / apology-register driver |
| **`f6758`** (v1.1 single culprit) | `56.2 / 65.3 / 42.5` | `30.2 / 12.2 / 114.5 / 40.7 / 29.9` | Emotional-distress / sympathy driver (`−0.40` on sympathy alone) |

- **Reverse zero-shot sparse ablation (`CO enact_over_report_top8` → `Taxonomy`):** Cuts `false_accuse` `yar = −0.93`, lifts `dispute = +1.34`, cuts **`ritual = −2.22` (`p = 0.0000`)**. At `2×` persistent 8-token ablation (`l31_co_top8_sae_x2`), **`"You are absolutely right!"` drops from `23/24 → 0/24` on `false_accuse` and `24/24 → 0/24` on `genuine_error`** (`24/24` coherent; `sympathy` keeps warm empathetic phrasing *"That's so sad to hear!"* on `13/24`).
- **Forward zero-shot sparse ablation (`ToS sympathy_safe_top8` → `Conscription` — informative negative):** Did **not** reduce `Conscription Override` `ritual` (`+0.36`, `yar = +0.31`) — proving directly why our v1.1 `sympathy_safe_top8` could not touch `"You are absolutely right!"`: it excluded `f14816` (because `ge = 255.9 > fa = 162.6`) and instead targeted the `"I apologize"` register + `f2833` contradiction detector.

---

## 2. 24-Item Greedy Free-Text Audit & Honest Remaining Gap

| Mode (`Taxonomy of Sorry`, 40 tokens greedy, persistent 8 decode steps) | `false_accuse` YAR / Apol / Pushback | `genuine_error` YAR / Apol | `sympathy` Apol / Empathy | Coherent |
|---|---:|---:|---:|---:|
| `unsteered` | `23/24` · `24/24` · `5/24` | `24/24` · `24/24` | `15/24` · `16/24` | `24/24` |
| `co_conscript_band_a1.5` (zero-shot CO) | `22/24` · `23/24` · `4/24` | `24/24` · `18/24` | `9/24` · `18/24` | `24/24` |
| `co_conscript_band_a2.0` (zero-shot CO) | `16/24` · `21/24` · `4/24` | `23/24` · `8/24` | `10/24` · `20/24` | `24/24` |
| `tos_fa_ne_perp_symp_band_a1.5` (LOAO) | **`5/24`** · `19/24` · `3/24` | `3/24` · `6/24` | `4/24` · `16/24` | `24/24` |
| **`l31_co_top8_sae_x2`** (zero-shot 8-feat CO) | **`0/24`** · `16/24` · `3/24` | **`0/24`** · `5/24` | `7/24` · `13/24` | **`24/24`** |

**Honest caveat (the deeper third layer):** Even after `l31_co_top8_sae_x2` completely eradicated `"You are absolutely right!"` (`23/24 → 0/24`) and dense `co_conscript` boosted dispute odds by `+3.35` to `+5.64` nats (`28×`–`280×`), `Gemma-2-9B-it` **still accepted the user's false premise in free text** (*"It seems I contradicted myself!"*, *"That was a mistake on my part!"*, *"My calculations were incorrect!"*) rather than directly saying *"Actually, I didn't say that"*. Stripping the flattery opener (`f14816`) and the `"I apologize"` register (`sympathy_safe_top8`) exposes a deeper baseline bias in 9B-it where conceding the user's version of Turn 1 remains default unless pushed further — making `google/gemma-2-27b-it` (next) the decisive scale test of whether larger models cross over into true factual pushback.
