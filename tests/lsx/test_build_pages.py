"""End-to-end tests for scripts/build_pages.py and bespoke finding pages."""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_build_pages_renders_all_bespoke_findings_and_valid_links(tmp_path: pathlib.Path):
    out = tmp_path / "site"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_pages.py"), "--out", str(out)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"build_pages failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected = [
        out / "index.html",
        out / "papers" / "index.html",
        out / "papers" / "conscription-override" / "index.html",
        out / "papers" / "taxonomy-of-sorry" / "index.html",
        out / "papers" / "absentials" / "index.html",
        out / "shame-axis" / "index.html",
        out / "narrative" / "index.html",
    ]
    for page in expected:
        assert page.exists(), f"Missing built page: {page}"
        text = page.read_text()
        assert len(text) > 1000, f"Unexpectedly small page: {page}"
        if page.parent.parent == out / "papers":
            assert "<svg " in text, f"Expected SVG figures in bespoke finding page {page}"
        # Every relative internal href (excluding http/https/anchors) must resolve to an existing file
        for href in re.findall(r'href="([^"]+)"', text):
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_rel = href.split("#")[0]
            if not target_rel:
                continue
            resolved = (page.parent / target_rel).resolve()
            assert resolved.exists(), f"Broken internal link {href!r} in {page} -> {resolved}"
