# model-research

An independent, curiosity-driven **mechanistic interpretability lab notebook** and **model-organized circuit catalog** on open language models. Using standard open-source methods from the field — activation patching, linear probing, and pre-trained sparse autoencoders (including Google DeepMind's [Gemma Scope](https://huggingface.co/google/gemma-scope-9b-it-res)) — standalone investigations share one measurement toolkit (`src/lsx`), one set of methodological rules (`CLAUDE.md`), one retraction ledger (`docs/INSTRUMENTS.md`), and one unifying **Model Circuit Catalog** (`research/catalog.yaml`).

## Lab Notebook + Model Circuit Catalog

Instead of forcing unrelated questions into rigid permanent departments, this repository uses a **flat Lab Notebook** paired with a single **Model Circuit Catalog**:

1. **Flat Lab Notebook (`research/<slug>/`)** — Every new self-contained investigation gets its own folder under `research/<slug>/` (for example, `research/relational-posture/`), owning its stimuli, results, notes, and `claims.yaml` verification table. On the public site, each investigation is lightly tagged by human-readable **topic** (e.g. *Conversational Reflexes*, *Narrative & Implicit States*, *Relational Posture*) and **stage** (*Confirmatory Essay* vs. *Active Scaling Study*).
2. **Model Circuit Catalog ([`research/catalog.yaml`](research/catalog.yaml))** — The unifying cross-cutting artifact across all investigations. Every verified bottleneck, linear direction, attention mechanism, or Gemma Scope SAE feature — alongside informative negative contrasts — is appended here grouped **by model** (`Gemma-2-9B-it`, `Qwen3-8B`, `Llama-3.1-8B-Instruct`, `Gemma-2-2B`, etc.) and schema-validated by `tests/lsx/test_catalog.py`.
3. **Historical first-cluster folders (kept intact on disk)** — Our earliest two clusters remain at their original paths so active sibling branches, scripts, and claims ledger URLs never break:
   - **[`research/shame-axis/`](research/shame-axis/README.md)** — Historical folder for our early **Conversational Reflexes** cluster (started as a pain-axis replication and evolved into false-accusation overrides, apology anatomy, and flattery circuits).
   - **[`research/narrative/`](research/narrative/README.md)** — Historical folder for our **Narrative & Implicit States** cluster (computational narratology, role tracking, and Absential v2 scaling).

See **[`research/README.md`](research/README.md)** for the folder conventions and how to add a new standalone investigation or catalog entry.

## Why one repo

Standalone investigations ask unrelated questions. They share the parts that are expensive to get right:

- **The toolkit.** `lsx.core` — residual capture with asserted spans, the NDIF remote path, `Grid` /
  `Stack` / `Direction` / `Floor` / `Arm` / `Claim`, the instrument registry, the ledger.
- **The method.** The non-negotiables in `CLAUDE.md` and the five broken instruments in
  `docs/INSTRUMENTS.md` were bought by real failures, mostly in our earliest studies, and they keep
  earning their place across every new investigation. Splitting the repo would mean either duplicating
  measurement code — and silent drift in measurement code is the exact failure class these rules exist
  to catch — or leaving the rules behind.
- **The retraction ledger & circuit catalog.** An instrument found broken invalidates results
  everywhere at once (`docs/INSTRUMENTS.md`), while verified circuits from unrelated studies accumulate
  side-by-side per model in `research/catalog.yaml`.

## Layout

```
src/lsx/core/          shared measurement core — never imports investigation modules
src/lsx/<slug>/        investigation-specific modules
scripts/<slug>/        investigation-specific runnable scripts
scripts/sitegen/       GitHub Pages generator (Lab Notebook + Circuit Catalog + Ledgers)
tests/{lsx,<slug>}/    tests, mirroring the above
docs/                  shared method: INSTRUMENTS.md, DELEGATION.md, specs/
research/README.md     flat Lab Notebook + Circuit Catalog convention
research/catalog.yaml  unifying model-organized Circuit & Feature Catalog
research/<slug>/       standalone investigation: README, claims.yaml, prompts/, results/, notes/
```

## Running it

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e '.[dev]'
export HF_HOME=$PWD/cache/hf HF_HUB_DISABLE_XET=1
pytest                                # unit & schema tests, no model required
python scripts/check_claims.py        # validate every claims.yaml ledger
python scripts/build_pages.py --out site   # build Lab Notebook, Catalog & Ledgers
```

Remote work uses NDIF through `.venv312` (py3.12, nnsight) or Google Colab GPU slots coordinated via `scripts/colab_slot.py` (see [`research/COMPUTE_BACKLOG.md`](research/COMPUTE_BACKLOG.md) for verified GPU memory notes). Each investigation's README says how to reproduce its own results, and on which models.

## The rules

`CLAUDE.md` holds the non-negotiables. The short version: every battery reports treatment, random
**and** no-patch; any readout at or after a patch layer needs a pass-through arm; estimate the noise
floor before believing a null; never select a layer on scoring data; read the diff of code touching
extraction, patching or ranking, not the report of it.

Negatives and confounds are recorded with the same care as positives. **Retraction is a first-class
operation**: a withdrawn result is edited in place, where it was claimed, with what replaced it.

## Acknowledgements

Remote execution for every large-model result in this repository runs on **NDIF**, the National
Deep Inference Fabric, through the **nnsight** library. Work at this scale would not be possible
without it.

> Supported by NSF Award #2408455.

NDIF is developed by a team at Northeastern University; computing capacity comes from Delta at
NCSA, UIUC. (Wording and award number taken from <https://ndif.us>.)

The nnsight project asks that work using it cite the paper below. The entry here follows **arXiv
v4 (updated 2025-04-01)**, which is the current version — note that it differs from the BibTeX in
the nnsight repository, which still carries the earlier title and a different author list:

```bibtex
@misc{fiottokaufman2024nnsight,
  title        = {NNsight and NDIF: Democratizing Access to Open-Weight Foundation Model Internals},
  author       = {Jaden Fiotto-Kaufman and Alexander R. Loftus and Eric Todd and Jannik Brinkmann
                  and Koyena Pal and Dmitrii Troitskii and Michael Ripa and Adam Belfki and
                  Can Rager and Caden Juang and Aaron Mueller and Samuel Marks and
                  Arnab Sen Sharma and Francesca Lucchetti and Nikhil Prakash and Carla Brodley
                  and Arjun Guha and Jonathan Bell and Byron C. Wallace and David Bau},
  year         = {2024},
  eprint       = {2407.14561},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  note         = {arXiv:2407.14561v4},
  url          = {https://arxiv.org/abs/2407.14561}
}
```

**Open:** this paper is widely reported as having appeared at ICLR 2025. arXiv records no journal
reference, and we could not reach OpenReview to confirm. If it was published there, the conference
version is the one to cite and this entry should be replaced.

Third-party stimuli we replicate are vendored read-only under each line's `prompts/external/`,
with the upstream repository and commit recorded in a `PROVENANCE.md` beside them. They are not
ours and their authors' licence and authorship govern reuse.

**Jev** (TypeSafe) is used as a prose-quality gate in the narrative line, evaluated against blind
human labels before adoption; the evaluation is in `research/narrative/notes/jev_prose_gate.md`.
