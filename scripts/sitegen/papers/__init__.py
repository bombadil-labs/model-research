"""Flat Lab Notebook finding registry for GitHub Pages.

Each standalone investigation gets its own two-layer module here — tagged lightly
by human-readable `topic` (e.g. "Conversational Reflexes", "Narrative & Implicit States",
"Relational Posture") and `stage` ("Confirmatory Essay" | "Active Scaling Study")
rather than forced into fixed departments.

How to add a new investigation:
  1. Create `scripts/sitegen/papers/<your_slug>.py` exposing:
       - `META: dict` (including `slug`, `topic`, `stage`, `kind` in {"essay", "scaling"},
         `kicker`, `title`, `subtitle`, `plain_summary`, `highlight_num`,
         `highlight_caption`, `data`, and optional `line` naming its `research/<slug>/`
         claims ledger folder)
       - `render_story(root, chrome_fn, blob_url) -> str` (Layer 1: general-audience essay)
       - `render_technical(root, chrome_fn, blob_url) -> str` (Layer 2: technical deep-cut)
  2. Import it and append it to `PAPERS` below.
  3. Append verified circuits/features to `research/catalog.yaml` and run
     `python scripts/build_pages.py --out site`.
"""
from __future__ import annotations

from . import absentials, conscription_override, narrative_scale, phase1_wrapup, phase2_wrapup, phase3_wrapup, phase4_wrapup, phase5_wrapup, phase6_wrapup, relational_posture, taxonomy_of_sorry

PAPERS = [
    phase6_wrapup,
    phase5_wrapup,
    phase4_wrapup,
    phase3_wrapup,
    phase2_wrapup,
    phase1_wrapup,
    conscription_override,
    taxonomy_of_sorry,
    relational_posture,
    narrative_scale,
    absentials,
]
