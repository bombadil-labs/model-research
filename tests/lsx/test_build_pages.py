"""End-to-end tests for scripts/build_pages.py and the two-layer editorial publication."""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

LAYER1_BANNED_JARGON = [
    r"\bnats\b",
    r"\blog-odds\b",
    r"\blogp\b",
    r"\bLOAO\b",
    r"\bLOTO\b",
    r"\bLODO\b",
    r"\bJumpReLU\b",
    r"\bpass-through\b",
    r"\boff-diag\b",
    r"\bcosine\b",
    r"\bresidual stream\b",
    r"\bunembedding\b",
    r"\bf14816\b",
    r"\bf6758\b",
    r"\bsoftcap\b",
]


def _strip_tags(html_text: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", html_text, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def test_build_pages_renders_two_layer_site_and_valid_links(tmp_path: pathlib.Path):
    out = tmp_path / "site"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_pages.py"), "--out", str(out)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"build_pages failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    slugs = ["conscription-override", "taxonomy-of-sorry", "absentials"]
    layer1_pages = [
        out / "index.html",
        out / "papers" / "index.html",
        *[out / "papers" / s / "index.html" for s in slugs],
    ]
    layer2_tech_pages = [out / "papers" / s / "technical" / "index.html" for s in slugs]
    ledger_pages = [
        out / "shame-axis" / "index.html",
        out / "narrative" / "index.html",
    ]
    all_pages = layer1_pages + layer2_tech_pages + ledger_pages

    for page in all_pages:
        assert page.exists(), f"Missing built page: {page}"
        text = page.read_text()
        assert len(text) > 1200, f"Unexpectedly small page: {page}"
        # Every relative internal href (excluding http/https/anchors/mailto) must resolve to an existing file
        for href in re.findall(r'href="([^"]+)"', text):
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_rel = href.split("#")[0]
            if not target_rel:
                continue
            resolved = (page.parent / target_rel).resolve()
            assert resolved.exists(), f"Broken internal link {href!r} in {page} -> {resolved}"

    # Every story page must contain plain-English SVG visuals and link to its technical deep-cut (top & bottom)
    for s in slugs:
        story_html = (out / "papers" / s / "index.html").read_text()
        assert "<svg " in story_html, f"Expected editorial SVG in story page {s}"
        assert story_html.count('href="technical/index.html"') >= 2, (
            f"Expected top & bottom technical deep-cut links in papers/{s}/index.html"
        )

        tech_html = (out / "papers" / s / "technical" / "index.html").read_text()
        assert "<svg " in tech_html, f"Expected scientific SVG figures in technical page {s}"
        assert tech_html.count('href="../index.html"') >= 2, (
            f"Expected top & bottom back-to-story links in papers/{s}/technical/index.html"
        )

    # Layer 1 pages must remain free of unexplained mechinterp jargon
    for page in layer1_pages:
        visible = _strip_tags(page.read_text())
        for pat in LAYER1_BANNED_JARGON:
            m = re.search(pat, visible, flags=re.I)
            assert m is None, f"Found banned Layer 1 jargon {m.group(0)!r} in {page}"

    # Verify latest merged findings appear on Taxonomy technical deep-cut
    tos_tech = (out / "papers" / "taxonomy-of-sorry" / "technical" / "index.html").read_text()
    for needle in ("f14816", "f6758", "252.7", "23/24", "0/24", "bridge_summary.json", "followup_summary.json"):
        assert needle in tos_tech, f"Expected {needle!r} in taxonomy-of-sorry technical deep-cut"

    # Verify ledgers are clearly labeled as technical claims ledgers
    for page in ledger_pages:
        text = page.read_text()
        assert "TECHNICAL CLAIMS LEDGER" in text
