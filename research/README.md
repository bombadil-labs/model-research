# `research/` — Flat Lab Notebook & Model Circuit Catalog

This directory holds our standalone mechanistic interpretability investigations alongside the single unifying registry that ties them together.

## Conventions

### 1. One self-contained folder per investigation (`research/<slug>/`)
Every new curiosity-driven study gets its own flat folder under `research/<slug>/` (for example, `research/relational-posture/`), rather than being forced into an existing "department":

```
research/<slug>/
├── README.md        # what the study asks, which models it runs on, how to reproduce
├── claims.yaml      # machine-validated claims ledger (docs/specs/claims_v1.md)
├── prompts/         # frozen stimuli & third-party provenance (if any)
├── results/         # committed JSON/CSV summaries and verbatim generations.jsonl
└── notes/           # pre-registrations and writeups
```

When published to GitHub Pages (`scripts/sitegen/papers/<slug>.py`), each investigation is tagged lightly by human-readable **topic** (e.g. `Conversational Reflexes`, `Narrative & Implicit States`, `Relational Posture`) and **stage** (`Confirmatory Essay` or `Active Scaling Study`).

### 2. Historical first-cluster folders (kept intact on disk)
Our first two folders stay at their original paths so active sibling branches, scripts, committed artifact paths, and live ledger URLs never break:

- **`research/shame-axis/`** — Historical folder for our early **Conversational Reflexes** cluster (pain-axis replication, Conscription Override across Gemma 2 / Qwen 3 / Llama 3.1, Taxonomy of Sorry, and the Joint Bridge). Public claims ledger stays live at `/shame-axis/`.
- **`research/narrative/`** — Historical folder for our **Narrative & Implicit States** cluster (computational narratology, role tracking, and Absential v2 scaling). Public claims ledger stays live at `/narrative/`.

### 3. Unifying cross-cutting artifact: `research/catalog.yaml`
Because standalone investigations ask completely different questions, the cross-cutting index across the whole lab is **model-organized**, not department-organized:

- Every verified circuit, MLP bottleneck, linear direction, attention mechanism, or open SAE feature (e.g. Google DeepMind's Gemma Scope) — **plus informative negative contrasts** — gets appended to [`research/catalog.yaml`](catalog.yaml) under its exact model checkpoint and revision.
- `tests/lsx/test_catalog.py` validates schema fields, evidence status (`causal` | `correlational` | `negative_contrast`), parent essay slug, and every cited JSON/note path before anything reaches the site.
- `python scripts/build_pages.py --out site` compiles `research/catalog.yaml` directly into `/catalog/` and the front-page model directory.

### 4. Claims gate & compute planning
- Every subfolder under `research/` is validated by `python scripts/check_claims.py` against [`docs/specs/claims_v1.md`](../docs/specs/claims_v1.md). The site build refuses to run if any `claims.yaml` has missing evidence links or dead-end retractions.
- GPU budgeting, multi-slot Colab coordination, and verified hardware/VRAM notes live in [`research/COMPUTE_BACKLOG.md`](COMPUTE_BACKLOG.md).
