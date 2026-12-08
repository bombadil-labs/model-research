"""Bespoke per-finding / per-paper page registry for GitHub Pages.

How to add a new bespoke finding page:
  1. Create `scripts/sitegen/papers/<your_slug>.py` exposing `META: dict` and
     `render(root: pathlib.Path, chrome_fn, blob_url: str) -> str` (returning the `<main>` + chrome HTML).
  2. Import it and append it to `PAPERS` below.
  3. Run `python scripts/build_pages.py --out site` — the new page is built at
     `site/papers/<slug>/index.html` and linked automatically from the homepage,
     the `/papers/` archive, and its parent research line page.
"""
from __future__ import annotations

from . import absentials, conscription_override, taxonomy_of_sorry

PAPERS = [
    conscription_override,
    taxonomy_of_sorry,
    absentials,
]
