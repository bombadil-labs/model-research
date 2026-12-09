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

    slugs = ["conscription-override", "taxonomy-of-sorry", "relational-posture", "narrative-scale", "absentials"]
    layer1_pages = [
        out / "index.html",
        out / "feed" / "index.html",
        out / "papers" / "index.html",
        *[out / "papers" / s / "index.html" for s in slugs],
    ]
    layer2_tech_pages = [out / "papers" / s / "technical" / "index.html" for s in slugs]
    catalog_page = out / "catalog" / "index.html"
    ledger_pages = [
        out / "shame-axis" / "index.html",
        out / "narrative" / "index.html",
        out / "relational-posture" / "index.html",
    ]
    all_pages = layer1_pages + layer2_tech_pages + [catalog_page] + ledger_pages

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

    # Verify epistemic grounding & outbound lineage links on landing page and every story page
    index_html = (out / "index.html").read_text()
    for needle in (
        "mechanistic interpretability",
        "transformer-circuits.pub",
        "neelnanda.io/mechanistic-interpretability/glossary",
        "huggingface.co/google/gemma-scope-9b-it-res",
        "catalog/index.html",
    ):
        assert needle in index_html, f"Expected grounding reference {needle!r} on index.html"

    for s in slugs:
        story_html = (out / "papers" / s / "index.html").read_text()
        assert "mechanistic interpretability" in story_html.lower(), f"Missing mechinterp grounding on papers/{s}"
        assert "transformer-circuits.pub" in story_html, f"Missing Transformer Circuits link on papers/{s}"

    # Verify PR #23 cross-family + L27/L28 flip findings on conscription-override (story + technical)
    co_story = (out / "papers" / "conscription-override" / "index.html").read_text()
    for needle in ("Qwen3-8B", "Llama-3.1-8B", "21/24", "8/24", "23/24"):
        assert needle in co_story, f"Expected {needle!r} in conscription-override story"

    co_tech = (out / "papers" / "conscription-override" / "technical" / "index.html").read_text()
    for needle in (
        "Qwen3-8B",
        "Llama-3.1-8B-Instruct",
        "L28_reimpose_2.0x",
        "L27+L28_prefill_1.0x",
        "conscription_override_crossfamily.md",
        "thinking_generations.jsonl",
    ):
        assert needle in co_tech, f"Expected {needle!r} in conscription-override technical deep-cut"

    # Verify /catalog/ page renders models, filter buttons, badges, and key entries
    cat_html = catalog_page.read_text()
    for needle in (
        "google/gemma-2-9b-it",
        "Qwen/Qwen3-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "google/gemma-2-2b",
        "badge-causal",
        "badge-correlational",
        "badge-negative",
        "filter-btn",
        "f14816",
        "f2833",
        "f6758",
        "research/catalog.yaml",
    ):
        assert needle in cat_html, f"Expected {needle!r} in catalog/index.html"

    # Verify ledgers are clearly labeled as technical claims ledgers with transparent historical notes
    for page in ledger_pages:
        text = page.read_text()
        assert "TECHNICAL CLAIMS LEDGER" in text
    assert "Historical folder research/shame-axis/" in (out / "shame-axis" / "index.html").read_text()
    assert "Historical folder research/shame-axis/" in index_html

    # Verify flat Lab Notebook + elevated Model Circuit Catalog taxonomy on / and /papers/
    for needle in (
        "Model Circuit Catalog",
        "Lab Notebook",
        "Conversational Reflexes",
        "Narrative &amp; Implicit States",
        "Confirmatory Essay",
        "Active Scaling Study",
        "catalog/index.html#model-google-gemma-2-9b-it",
        "catalog/index.html#model-qwen-qwen3-8b",
        "catalog/index.html#model-meta-llama-llama-3-1-8b-instruct",
        "Ledgers &amp; Verification",
    ):
        assert needle in index_html, f"Expected Lab Notebook / Catalog element {needle!r} on index.html"
    assert "research line" not in index_html.lower()
    assert "research line" not in (out / "shame-axis" / "index.html").read_text().lower()

    papers_html = (out / "papers" / "index.html").read_text()
    for needle in (
        "Flat Lab Notebook",
        "Conversational Reflexes",
        "Narrative &amp; Implicit States",
        "Confirmatory Essay",
        "Active Scaling Study",
    ):
        assert needle in papers_html, f"Expected {needle!r} on papers/index.html"

    # Verify Absential v2 2B -> 9B -> 27B scaling + Wave 1 SAE/plateau follow-ups
    abs_story = (out / "papers" / "absentials" / "index.html").read_text()
    for needle in ("Gemma-2-9B (raw base)", "Gemma-2-27B", "21 of 24", "34.8%", "narrative-scale/index.html", "0.878"):
        assert needle in abs_story, f"Expected {needle!r} in absentials story"
    abs_tech = (out / "papers" / "absentials" / "technical" / "index.html").read_text()
    for needle in (
        "absential_v2_scaling_result.md",
        "g9b_it/results.json",
        "g9b_base/results.json",
        "g27b_it/results.json",
        "+0.233",
        "+0.413",
        "absential_v2_sae_9b_summary.json",
        "0.0104",
        "0.878",
    ):
        assert needle in abs_tech, f"Expected {needle!r} in absentials technical deep-cut"

    # Verify new Wave 1 Narrative Scale Synthesis essay & technical deep-cut (PR #31 & PR #32)
    ns_story = (out / "papers" / "narrative-scale" / "index.html").read_text()
    for needle in ("94&ndash;98%", "29 of 32", "17&times;", "0.88", "0.0%", "Neutral-Prior Paradox"):
        assert needle in ns_story, f"Expected {needle!r} in narrative-scale story"
    ns_tech = (out / "papers" / "narrative-scale" / "technical" / "index.html").read_text()
    for needle in (
        "+0.944",
        "0.0002",
        "0.9929",
        "0.878",
        "0.0104",
        "narrative_math_scale_revisit_9b_27b.md",
        "rg_scale_revisit_9b_27b.md",
        "g9b-l16-l28-rotate-law-l9-operator",
        "g27b-l17-l45-depth-rg-absential-plateau",
    ):
        assert needle in ns_tech, f"Expected {needle!r} in narrative-scale technical deep-cut"
    for needle in (
        "g9b-l16-l20-entity-absential-circuit",
        "g9b-l24-l36-domain-general-tension",
        "g9b-base-l18-l24-absential-split",
        "g27b-l16-l24-absential-circuit",
    ):
        assert needle in cat_html, f"Expected {needle!r} in catalog/index.html"

    # Verify Lab Feed top-nav, homepage latest-5 strip, and full /feed/ timeline page
    assert 'href="feed/index.html"' in index_html, "Missing feed link on homepage"
    home_feed_items = re.findall(r'<article class="feed-item feed-item-compact"', index_html)
    assert len(home_feed_items) == 5, f"Expected exactly 5 recent feed items on homepage, got {len(home_feed_items)}"
    assert "View full lab feed (" in index_html, "Missing full-feed CTA on homepage"

    feed_html = (out / "feed" / "index.html").read_text()
    full_feed_items = re.findall(r'<article class="feed-item"', feed_html)
    assert len(full_feed_items) >= 10, f"Expected >= 10 posts on /feed/, got {len(full_feed_items)}"
    for needle in (
        "Lab Feed &amp; Run Timeline",
        "research/feed.yaml",
        "2026-12-09-absential-2b-to-27b",
        "2026-12-09-relational-posture-v1",
        "2026-12-08-conscription-taxonomy-bridge",
        "2026-09-12-narrative-algebra-baselines-and-retractions",
        'data-kind="all"',
        'data-kind="nulls"',
        'class="nav-active">Feed</a>',
    ):
        assert needle in feed_html, f"Expected {needle!r} in feed/index.html"
