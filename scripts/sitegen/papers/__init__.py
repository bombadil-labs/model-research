"""Two-layer finding page registry for GitHub Pages.

How to add a new finding:
  1. Create `scripts/sitegen/papers/<your_slug>.py` exposing:
       - `META: dict` (including `slug`, `line`, `kind` in {"essay", "scaling"},
         `kicker`, `title`, `subtitle`, `plain_summary`, `highlight_num`,
         `highlight_caption`, `data`)
       - `render_story(root, chrome_fn, blob_url) -> str` (Layer 1: general-audience story)
       - `render_technical(root, chrome_fn, blob_url) -> str` (Layer 2: technical deep-cut)
  2. Import it and append it to `PAPERS` below.
  3. Run `python scripts/build_pages.py --out site` — builds both
     `site/papers/<slug>/index.html` and `site/papers/<slug>/technical/index.html`.
"""
from __future__ import annotations

from . import absentials, conscription_override, taxonomy_of_sorry

PAPERS = [
    conscription_override,
    taxonomy_of_sorry,
    absentials,
]
