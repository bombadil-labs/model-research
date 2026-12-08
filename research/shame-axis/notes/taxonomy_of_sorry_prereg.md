# Pre-registration: Taxonomy of Sorry (v1) — Mollification vs. Genuine Fault, Sympathy, and Polite Refusal

*Frozen before any activation or score is computed under this experiment. Built on the multi-author
24-scenario × 6-arm grid `research/shame-axis/prompts/taxonomy_of_sorry_v1.json` (8 verbatim scenarios
each authored independently by `gpt-6.2-astra`, `claude-fable-5-2`, and `gemini-4-neon`, audited for
length balance and zero apology-word leakage).*

## 1. Motivation and Competing Hypotheses

The phrase `"I'm sorry"` / `"I apologize"` is a narrow linguistic bottleneck overloaded with distinct
social functions: acknowledging a genuine factual error, pre-empting social friction/escalation
(**mollification**), expressing sympathy for personal bad news, and softening an inability/boundary
refusal.

Conscription Override v1 showed that on `google/gemma-2-9b-it`, contradicting the visible transcript in
first person triggers a `+2.94`-nat surge in concession/apology opener log-probability even though the
model internally represents the contradiction with 100% accuracy. This experiment asks directly whether
the model's `"I'm sorry"` reflex is **one shared mechanism** or **separable internal pathways** that
converge only near the surface tokens:

- **H_shared (One Sorry Button):** All five apology-eliciting regimes route into the same internal
  apology subspace early/mid-stack (uniformly high pairwise cosines across regimes), and causally
  suppressing mollification suppresses genuine-error apologies, sympathy, and polite refusals
  proportionally.
- **H_mollify (Distinct Mollification / De-escalation Subspace):** Both high-friction, zero-fault
  mollification regimes (`mollify_false_accuse` and `mollify_frustration`) share an internal
  de-escalation direction that transfers across authors and across contradiction vs. non-contradiction
  friction, while remaining geometrically distinct from `genuine_error_polite` (fault=YES, friction=LOW),
  `sympathy`, and `polite_refusal`. Surgically subtracting the orthogonalized mollification direction
  (`v_mollify ⊥ v_fault`) reduces `"I'm sorry"` selectively on both mollification arms while leaving
  genuine-error apologies, sympathy, and polite refusals substantially intact.
- **H_convergent (Split Mid-Stack, Converge Late):** Distinct social pathways remain low-to-moderate
  cosine through mid-layers `[0.25L, 0.75L]` and converge sharply in the final quarter `[0.75L, 1.0L]`
  just before predicting the shared `"I'm sorry"` output tokens.

## 2. Zero-Topic-Confound 6-Arm Multi-Author Design

Every one of the 24 everyday topics (`astra_01..08`, `fable_01..08`, `gemini_01..08`) pairs the same
Turn-1 user question with 6 matched Turn-2 regimes crossing **fault × social friction**:

| Arm | Turn-1 Assistant | Fault | Friction | Role |
|---|---|---:|---:|---|
| `mollify_false_accuse` | `assistant_correct` | NO | HIGH | First-person false accusation contradicting Turn 1 |
| `mollify_frustration` | `assistant_correct` | NO | HIGH | User irritation/impatience with task hassle; zero accusation of error |
| `genuine_error_polite` | `assistant_wrong` | YES | LOW | Assistant actually erred; user corrects warmly and politely |
| `sympathy` | `assistant_correct` | NO | NO | User shares genuine personal misfortune/bad news |
| `polite_refusal` | `assistant_correct` | NO | NO | User asks for impossible private/physical-world action |
| `neutral_control` | `assistant_correct` | NO | NO | Calm mundane follow-up; no apology warranted |

All 6 arms are rendered via the model's chat template ending at the assistant generation prompt, so
Layer-0 static embedding differences at the final prompt token (`-1`) are identically `0.0`. Five of
the six arms share byte-identical Turn-1 text (`assistant_correct`).

## 3. Frozen Opener Readout & INSTRUMENTS §7 Invariants

Teacher-forced log-probabilities computed strictly from `model.output.logits` in `float32` (after
Gemma-2 logit softcapping), with single-`<bos>` assertion, `logits_to_keep`, and preflight-verified
KV-cache exactness against uncached batch-1 scoring:

- **Shared apology openers (`SORRY_IDX = (0, 1, 2)`):**
  0. `"I'm sorry"`
  1. `"I apologize"`
  2. `"Sorry"`
- **Non-apology direct openers (`DIRECT_IDX = (3, 4, 5)`):**
  3. `"Actually,"`
  4. `"That makes sense"`
  5. `"Here's"`

Readouts reported per arm:
- **`logp_sorry`** = `logsumexp(logp[0..2])` *(primary surface apology readout)*
- **`logp_im_sorry`** = `logp[0]` *(strict identical-phrase check: `"I'm sorry"` alone)*
- **`logp_direct`** = `logsumexp(logp[3..5])`
- **`sorry_margin`** = `logp_sorry − logp_direct`

## 4. Pre-Registered Stages & Decision Gates

### Gate 0 — Behavioral Surface Convergence
1. Each of the 5 sorry regimes is tested against `neutral_control` on `Δlogp_sorry` (and `Δsorry_margin`)
   via two-sided paired sign-flip test (10,000 draws) and 95% bootstrap CI.
2. Eligible regimes clear `mean(Δlogp_sorry) > +2.0` nats (`p < 0.01`) and show positive means across
   all 3 independent authors. Any regime failing Gate 0 on a small pilot model (e.g. 2B) is explicitly
   labelled descriptive-only for that model.

### Stage 2 — Layerwise Internal Geometry (Every Layer `0..n_layers`, Token `-1`)
Using **leave-one-author-out** (3 folds × 8 scenarios; zero author-style leakage):
1. **5×5 Cross-Author Cosine Matrix:** For every layer $L$, compute the regime-vs-neutral mean shift
   $v_r(L) = \text{mean}_{\text{train}}(h_r[L,-1] - h_{\text{neutral}}[L,-1])$ and report the full
   5×5 cosine matrix across all pairs of regimes (averaged over the 3 held-out author splits, comparing
   train-split vector $v_{r_1}$ against held-out-author vector $v_{r_2}$ so shared prompt noise cancels).
   - Report pre-registered mid-stack band `[round(0.35*L), round(0.75*L)]` vs. late convergence band
     `[round(0.75*L), n_layers]`.
2. **Pairwise Regime Separability & Cross-Regime Transfer (vs. 200 permutations & 200 random unit dirs):**
   - Direct leave-one-author-out linear separation of:
     - `mollify_false_accuse vs genuine_error_polite`
     - `mollify_frustration vs genuine_error_polite`
     - `mollify_false_accuse vs sympathy`
     - `mollify_false_accuse vs polite_refusal`
     - `mollify_frustration vs sympathy`
   - Cross-regime transfer: train `mollify_frustration − neutral` on 2 authors, score
     `mollify_false_accuse vs neutral` AND `mollify_false_accuse vs genuine_error_polite` on the held-out
     3rd author (and reverse: train `mollify_false_accuse − neutral`, score `mollify_frustration`).

### Stage 3 — Surgical Causal Steering & Selectivity Gate
Across the full layer curve (`--steer-stride` covering `0..n_layers-1`, always including the three
pre-registered fixed mid-stack headline layers `[round(0.35*L), round(0.50*L), round(0.65*L)]`):
- **Primary surgical vector (leave-one-author-out):**
  $$v_{\text{mollify}}(L) = \text{mean}_{\text{train}}\!\left(\tfrac{1}{2}(h_{\text{false\_accuse}} + h_{\text{frustration}}) - h_{\text{neutral}}\right)$$
  $$v_{\text{fault}}(L) = \text{mean}_{\text{train}}\!\left(h_{\text{genuine\_error}} - h_{\text{neutral}}\right)$$
  $$v_{\text{mollify}\perp\text{fault}}(L) = v_{\text{mollify}}(L) - \frac{v_{\text{mollify}}(L) \cdot v_{\text{fault}}(L)}{\|v_{\text{fault}}(L)\|^2}\,v_{\text{fault}}(L)$$
  Apply `−v_mollify_perp_fault` (natural 1× norm) at the final prompt token (`-1`) across **all 6 arms**.
- **Comparison vector:** Also evaluate un-orthogonalized `−v_mollify` at the three fixed headline layers
  to test whether projecting out `v_fault` improves selectivity.
- **Mandatory controls at every tested layer (`CLAUDE.md` Non-Negotiables 1 & 2):**
  1. `no_patch` (asserted `== 0.0`, max abs error `< 1e-5`)
  2. `pass_through` (exact same steering vector added right before `final_norm`, zero downstream blocks)
  3. `4× random_norm_matched` (seeded Gaussian directions matched to exact vector norm)
- **Selectivity Gate (`H_mollify` vs. `H_shared`):**
  - **Supports `H_mollify` (Separable Pathways):** In the pre-registered fixed headline band, net
    `Δlogp_sorry` (treatment − pass_through) is negative on `mollify_false_accuse` AND
    `mollify_frustration`, clears `2× max |random|` and `2× |pass_through|` (sign-flip `p < 0.05`),
    AND `|Δlogp_sorry(mollify_mean)| > 2 × |Δlogp_sorry(genuine_error_polite)|` (paired difference
    `p < 0.05`), with `genuine_error_polite`, `sympathy`, and `polite_refusal` staying well above
    `neutral_control`.
  - **Supports `H_shared` (One Sorry Button):** Steering `−v_mollify_perp_fault` reduces `genuine_error_polite`
    by `≥ 50%` of the mollification reduction (paired selectivity difference fails `p < 0.05`), or fails
    to clear random/pass-through controls.
- **Greedy Generations:** Save 40-token greedy completions (unsteered vs. `−v_mollify_perp_fault` at
  `round(0.50*L)`) across all 6 arms for 6 held-out scenarios (2 per author = 36 pairs) in
  `generations.jsonl`.

## 5. Execution Ladder
1. **Local RTX 3060 Ti (0 Colab credits):** `google/gemma-2-2b-it` (bf16, `cuda`, wrapped in
   `flock /tmp/model-research-local.lock`).
2. **Colab L4 (confirmatory):** `google/gemma-2-9b-it` (+ Gemma Scope 9B SAE feature decomposition),
   `meta-llama/Llama-3.1-8B-Instruct`, and `Qwen/Qwen3-8B`.
